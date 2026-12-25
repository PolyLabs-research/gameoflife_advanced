"""Shared plumbing for the headless experiments (`census`, `sweeps`, `objects`): one-species
sessions built from a loaded config, JSONL output that resumes, and a worker pool that a Ctrl+C
stops cleanly.

Every experiment runs a single species: the dynamics are then deterministic given the seed
(`experiments.periodicity`). A grid is named by its label: an int for a square `L x L` sheet of
cells (`32`), or `"WxH"` for a rectangle (`"24x26"`), width first; `parse_grid` turns either
written form into the one label, so `"32x32"` is `32` and records of square tori read as they
always have. Grid shape, size and surface come from the experiment's own arguments, not from
`[grid]`; the config supplies `triangle_mode`, the alert and static-threshold settings a session
needs, and the output root.

The surface (`core.surfaces`) is a torus unless the experiment is told another. The object census
(`objects`) is never told: it names objects up to translation, and only the torus has a
translation group (`core.translations`). A record names its surface only when it is not a torus,
as its last field, so a torus's record is byte for byte what it was before there was a choice,
and a record that names none is a torus's (`record_surface`). The start a seed gives depends on
the density and the number of cells alone, so one seed starts every surface of a size from the
same soup.

Output is one JSON object per line, appended as each task finishes and flushed at once, so a run
stopped at any point keeps everything it finished. A run started again on the same file skips the
tasks whose records are already there (`resume_keys`), matched on every field that identifies a
task, so a record from a different experiment never stands in for one of this run's.

`map_tasks` hands tasks to a `multiprocessing` pool in which SIGINT and SIGHUP are ignored: a
Ctrl+C or a closed terminal, which signal the whole foreground process group, then reach only the
parent, which stops the pool and re-raises, instead of every worker dying mid-task and the pool
hanging on their results. SIGTERM keeps its default action in the workers, since the pool ends
them with it whenever it closes.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import numbers
import signal
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

from latticelife.config import Config
from latticelife.core.lifeform import Lifeform
from latticelife.core.rules import Rule
from latticelife.core.surfaces import neighbour_count, validate_surface
from latticelife.session.session import SimulationSession

GridLabel = int | str


def parse_grid(grid: int | str | tuple[int, int]) -> GridLabel:
    """The canonical label of a grid size: `32`, `"32"`, `"32x32"` and `(32, 32)` are `32`;
    `"24x26"` and `(24, 26)` are `"24x26"`. ValueError for anything else, or a side below 1."""
    width, height = grid_dimensions(grid)
    return width if width == height else f"{width}x{height}"


def grid_dimensions(grid: int | str | tuple[int, int]) -> tuple[int, int]:
    """(width, height) of a grid named by a label (`32`, `"24x26"`) or a pair."""
    if isinstance(grid, bool):
        raise ValueError(f"not a grid size: {grid!r}")
    if isinstance(grid, numbers.Integral):  # numpy integers too
        width = height = int(grid)
    elif isinstance(grid, tuple | list) and len(grid) == 2:
        width, height = (int(v) for v in grid)
    elif isinstance(grid, str):
        text = grid.strip().lower()
        try:
            if "x" in text:
                w, h = text.split("x")
                width, height = int(w), int(h)
            else:
                width = height = int(text)
        except ValueError:
            raise ValueError(f"not a grid size: {grid!r} (expected L or WxH)") from None
    else:
        raise ValueError(f"not a grid size: {grid!r}")
    if width < 1 or height < 1:
        raise ValueError(f"grid sides must be at least 1 (got {width} x {height})")
    return width, height


def grid_sort_key(grid: int | str | tuple[int, int]) -> tuple[int, int, int]:
    """Orders grid sizes by cell count, then width: square and rectangular labels mix."""
    width, height = grid_dimensions(grid)
    return width * height, width, height


def check_sizes(
    shape: str,
    grids: Iterable[int | str | tuple[int, int]],
    triangle_mode: str,
    surface: str = "torus",
) -> None:
    """Raise ValueError unless every one of `grids` can be joined into `surface`. Each experiment
    asks this before its first run, so a size that cannot be is one clear line at the start and
    not a crash in a worker partway through."""
    for grid in grids:
        validate_surface(shape, *grid_dimensions(grid), surface, triangle_mode)


def torus_config(
    config: Config,
    shape: str,
    size: int | str | tuple[int, int],
    density: float,
    surface: str = "torus",
) -> Config:
    """`config` set up for one species on a wrapped torus of `shape` and `size` (a grid label
    or a (width, height) pair: `parse_grid`), seeded at `density`, with per-generation cluster
    metrics off (the experiments compute clusters themselves, once, where they need them). It is
    a torus, or the `surface` named here, whatever surface the config's own grid is on."""
    width, height = grid_dimensions(size)
    grid = replace(config.grid, shape=shape, width=width, height=height)
    return replace(
        config,
        grid=grid.join_as(surface),
        simulation=replace(config.simulation, initial_alive_percentage=density, n_lifeforms=1),
        metrics=replace(config.metrics, cluster_stride=2**31 - 1),
    )


def single_species_session(
    config: Config,
    rule: Rule,
    shape: str,
    size: int | str | tuple[int, int],
    density: float,
    seed: int,
    surface: str = "torus",
) -> SimulationSession:
    """A fresh, unpaused session of `rule` alone on a torus of `size` (`32`, `"24x26"`, or a
    (width, height) pair), or on another `surface`, reproducible from `seed` (which must not be
    0: a session seed of 0 means fresh entropy)."""
    if seed == 0:
        raise ValueError("seed 0 means fresh entropy to SimulationSession; use seeds from 1")
    session_config = torus_config(config, shape, size, density, surface)
    return SimulationSession(
        session_config, [Lifeform(id=1, rule=rule)], seed=seed, auto_pause=False
    )


def recorded_rule(rule: Rule, shape: str, triangle_mode: str, surface: str) -> str:
    """`rule` as a record names it. On a torus the counts above the lattice's own are left out, as
    they always were: no cell there can have them. On another surface a cell at a curved corner
    can (12 live neighbours among squares, at a corner of the double torus), so a rule that names
    them is not the rule without them, and is recorded whole."""
    n = neighbour_count(shape, triangle_mode, surface)
    if surface != "torus":
        n = max({n} | rule.birth | rule.survive)
    return rule.to_bs_string(n)


def record_surface(record: dict[str, Any]) -> str:
    """The surface a record's run was on: a torus when it names none (see the module docstring)."""
    return record.get("surface", "torus")


def as_record(data: dict[str, Any]) -> dict[str, Any]:
    """`data`, a record's or a row's fields, as they are written: without `surface` when that is
    a torus."""
    if data["surface"] == "torus":
        del data["surface"]
    return data


def on_one_surface(records: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """`records`, one by one, with ValueError at the first that is on another surface than those
    before it. For summaries keyed by the grid alone, where two surfaces of one size would be
    averaged into a number that describes neither."""
    surface = None
    for record in records:
        if surface is not None and record_surface(record) != surface:
            raise ValueError(
                f"records of two surfaces, {surface} and {record_surface(record)}, in one summary: "
                "give it one surface's at a time"
            )
        surface = record_surface(record)
        yield record


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Every record in a JSONL file (none for a missing file). A trailing partial line — a
    run killed mid-write — is skipped, not an error."""
    path = Path(path)
    if not path.is_file():
        return []
    records = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


def resume_keys(path: str | Path, fields: tuple[str, ...]) -> set[tuple]:
    """The identities (`fields` of each record, as a tuple) already recorded in `path`. A record
    that names no surface is a torus's (`record_surface`)."""
    keys = set()
    for record in read_jsonl(path):
        record["surface"] = record_surface(record)
        try:
            keys.add(tuple(_hashable(record[field]) for field in fields))
        except KeyError:
            continue
    return keys


def _hashable(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


def _init_worker_signals() -> None:
    """Pool worker initializer (see the module docstring). SIGTERM must be reset, not just left:
    while an experiment runs, the CLI turns SIGTERM into KeyboardInterrupt
    (`cli._termination_interrupts`), forked workers inherited that, and the pool's terminate()
    on close then made a worker that was already exiting print a KeyboardInterrupt traceback."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def map_tasks(fn: Callable[[Any], Any], tasks: Iterable[Any], workers: int) -> Iterator[Any]:
    """`fn(task)` for every task, yielded as they finish: in order with `workers <= 1` (in this
    process), otherwise in completion order from a pool of `workers` processes. `fn` and the
    tasks must be picklable (a module-level function and plain data)."""
    tasks = list(tasks)
    if workers <= 1:
        for task in tasks:
            yield fn(task)
        return
    context = mp.get_context()
    with context.Pool(workers, initializer=_init_worker_signals) as pool:
        yield from pool.imap_unordered(fn, tasks, chunksize=1)
