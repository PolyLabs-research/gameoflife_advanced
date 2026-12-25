"""Damage spreading as a headless experiment: how far one flipped cell's effect spreads. For one
rule on one lattice, at each (grid size, initial density, seed), a soup is optionally run for
`warmup` generations, then copied, `flips` random cells of the copy are flipped, and both twins
are stepped side by side (`experiments.runner.run_damage_spreading`, the method discovery
scores rules with). The record holds the number of cells in which the twins differ at every
generation: a chaotic rule spreads the damage over a finite fraction of the grid, a frozen one
heals or keeps it local. The grid is a torus, or another surface when one is named.

Single species only, so the dynamics are deterministic: the twins step with copies of one random
stream (common random numbers) that has nothing to decide, and once they agree they agree for
ever, so `healed_at` is exact. Everything, the flipped cells included, is reproducible from the
seed.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from latticelife.config import Config
from latticelife.core.rules import Rule
from latticelife.experiments.harness import (
    GridLabel,
    append_jsonl,
    as_record,
    check_sizes,
    map_tasks,
    on_one_surface,
    parse_grid,
    recorded_rule,
    resume_keys,
    single_species_session,
)
from latticelife.experiments.runner import run_damage_spreading

RECORD_KEY: tuple[str, ...] = (
    "rule",
    "shape",
    "triangle_mode",
    "grid",
    "density",
    "seed",
    "steps",
    "flips",
    "warmup",
    "surface",
)


@dataclass(frozen=True)
class DamageRecord:
    rule: str
    shape: str
    triangle_mode: str | None
    grid: GridLabel
    density: float
    seed: int
    steps: int  # generations recorded after the flip, the flip's own generation included
    flips: int  # cells flipped in the copy
    warmup: int  # generations run before the flip
    cells: int
    differing: list[int]  # cells in which the twins differ at generations 0..steps-1
    final: float  # differing[-1] / cells
    peak: float  # max(differing) / cells
    healed_at: int | None  # first generation after the flip at which the twins agree again
    surface: str = "torus"

    def to_json(self) -> dict:
        return as_record(asdict(self))


@dataclass(frozen=True)
class DamageTask:
    config: Config
    rule: str
    shape: str
    grid: GridLabel
    density: float
    seed: int
    steps: int
    flips: int = 1
    warmup: int = 0
    surface: str = "torus"


def damage_point(task: DamageTask) -> DamageRecord:
    """One damage-spreading run (see the module docstring)."""
    if task.steps < 1:
        raise ValueError(f"steps must be at least 1 (got {task.steps})")
    if task.flips < 1 or task.warmup < 0:
        raise ValueError(f"need flips >= 1 and warmup >= 0 (got {task.flips}, {task.warmup})")
    rule = Rule.from_bs_string(task.rule)
    triangle_mode = task.config.grid.triangle_mode
    session = single_species_session(
        task.config, rule, task.shape, task.grid, task.density, task.seed, task.surface
    )
    for _ in range(task.warmup):
        session.step()
    cells = session.grid.n_cells
    h = run_damage_spreading(session, task.steps, session.spawn_rng(), flip_cells=task.flips)
    differing = [int(v) for v in np.rint(np.asarray(h) * cells)]
    healed_at = next((t for t in range(1, len(differing)) if differing[t] == 0), None)
    return DamageRecord(
        rule=recorded_rule(rule, task.shape, triangle_mode, task.surface),
        shape=task.shape,
        triangle_mode=triangle_mode if task.shape == "triangle" else None,
        grid=parse_grid(task.grid),
        density=task.density,
        seed=task.seed,
        steps=task.steps,
        flips=task.flips,
        warmup=task.warmup,
        cells=cells,
        differing=differing,
        final=differing[-1] / cells,
        peak=max(differing) / cells,
        healed_at=healed_at,
        surface=task.surface,
    )


def run_damage(
    config: Config,
    rule: Rule,
    shape: str,
    grids: Sequence[int | str],
    densities: Sequence[float],
    seeds: Sequence[int],
    steps: int,
    out_path: str,
    workers: int = 1,
    flips: int = 1,
    warmup: int = 0,
    surface: str = "torus",
) -> Iterator[DamageRecord]:
    """Every (grid, density, seed) not already recorded in `out_path`, appended to it as it
    finishes and yielded."""
    grids = [parse_grid(grid) for grid in grids]
    check_sizes(shape, grids, config.grid.triangle_mode, surface)
    rule_text = recorded_rule(rule, shape, config.grid.triangle_mode, surface)
    triangle_mode = config.grid.triangle_mode if shape == "triangle" else None
    run = (steps, flips, warmup, surface)  # what every task shares, last in RECORD_KEY too
    done = resume_keys(out_path, RECORD_KEY)
    tasks = [
        DamageTask(config, rule_text, shape, grid, float(density), seed, *run)
        for grid in grids
        for density in densities
        for seed in seeds
        if (rule_text, shape, triangle_mode, grid, float(density), seed, *run) not in done
    ]
    for record in map_tasks(damage_point, tasks, workers):
        append_jsonl(out_path, record.to_json())
        yield record


def summarise(records: Iterable[DamageRecord | dict]) -> dict:
    """Per grid size: runs, the mean final damage fraction, and the share that healed, for the
    records of one surface (ValueError for a mixture: the summary has no place to say which)."""
    by_grid: dict[str, list[dict]] = {}
    for data in on_one_surface(r if isinstance(r, dict) else r.to_json() for r in records):
        by_grid.setdefault(str(data["grid"]), []).append(data)
    return {
        grid: {
            "runs": len(rows),
            "mean_final": float(np.mean([r["final"] for r in rows])),
            "healed": sum(r["healed_at"] is not None for r in rows) / len(rows),
        }
        for grid, rows in by_grid.items()
    }


__all__ = [
    "RECORD_KEY",
    "DamageRecord",
    "DamageTask",
    "damage_point",
    "run_damage",
    "summarise",
]
