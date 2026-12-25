"""Density sweeps: for one rule on one lattice, the probability that a random soup at initial
density rho0 is still alive after `steps` generations, over a grid of densities, grid sizes
and seeds — the raw material for a phase diagram, its critical densities, and finite-size
scaling of those thresholds. The grid is a torus, or another surface when one is named.

Each run is a single species with exact cycle detection, so it stops early as soon as its
outcome is settled: when the grid is empty and the empty grid is absorbing (0 not in B), or when
a state repeats (then every later state, and the population at generation `steps - 1`, is
known: `rho_final` is read off the cycle). A run that does neither within `steps` generations
records `no_repeat_before = stopped_at`: no state among generations 0..stopped_at repeated, so
its transient + period exceeds `stopped_at`. That bounds the two together, not the transient
alone: the run may have settled long ago onto a cycle too long to close within the cap. Its
`survived` is still exact (it ran every generation). A rule with 0 in B is never cut short by
emptiness, since its empty grid fills with births; its `survived` is simply whether cells are
alive at the last planned generation.

Analysis helpers: `survival_table` turns records into P(survive) per (size, density);
`critical_densities` finds where P crosses 1/2 (there can be two: a soup too sparse to start and
one too dense to survive overcrowding both die); `fit_finite_size` fits
rho*(L) = rho_inf + a L^(-b) by a scan over b with a linear least-squares solve for the rest,
dependency-free and robust for the handful of sizes a sweep typically has.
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
    grid_sort_key,
    map_tasks,
    on_one_surface,
    parse_grid,
    recorded_rule,
    resume_keys,
    single_species_session,
)
from latticelife.experiments.periodicity import CycleDetector
from latticelife.session.session import SimulationSession

RECORD_KEY: tuple[str, ...] = (
    "rule",
    "shape",
    "triangle_mode",
    "grid",
    "density",
    "seed",
    "steps",
    "surface",
)


@dataclass(frozen=True)
class SweepRecord:
    rule: str
    shape: str
    triangle_mode: str | None
    grid: GridLabel  # 32 for a 32x32 torus, "24x26" for a rectangle
    density: float
    seed: int
    steps: int
    survived: bool  # cells alive at generation steps - 1
    extinction_step: int | None  # first generation with no live cell
    rho_final: float  # density at generation steps - 1
    period: int | None
    transient: int | None
    stopped_at: int  # the last generation actually stepped
    # Only for a run whose fate was not settled (no repeat, not absorbed into the empty grid):
    # no state among generations 0..no_repeat_before repeated, so transient + period exceeds it.
    no_repeat_before: int | None = None
    surface: str = "torus"

    def to_json(self) -> dict:
        return as_record(asdict(self))


@dataclass(frozen=True)
class SweepTask:
    config: Config
    rule: str
    shape: str
    grid: GridLabel
    density: float
    seed: int
    steps: int
    surface: str = "torus"


def sweep_session(session: SimulationSession, steps: int) -> dict:
    """Run `session` (one species) until its fate at generation `steps - 1` is settled (see the
    module docstring) and report it."""
    if steps < 1:
        raise ValueError(f"steps must be at least 1 (got {steps})")
    rule = session.lifeforms[0].rule
    absorbing_empty = 0 not in rule.birth
    total = session.grid.n_cells
    detector = CycleDetector()
    rho = [np.count_nonzero(session.grid.occupancy) / total]
    detector.observe(session.grid.occupancy, 0)
    extinction_step = 0 if rho[0] == 0 else None
    period = transient = None
    stopped_at = 0
    for step in range(1, steps):
        if absorbing_empty and rho[-1] == 0:
            break
        session.step()
        stopped_at = step
        rho.append(np.count_nonzero(session.grid.occupancy) / total)
        if extinction_step is None and rho[-1] == 0:
            extinction_step = step
        repeat = detector.observe(session.grid.occupancy, step)
        if repeat is not None:
            period, transient = repeat
            break
    last = steps - 1
    absorbed = absorbing_empty and rho[-1] == 0
    if last < len(rho):
        rho_final = rho[last]
    elif period is not None:
        rho_final = rho[transient + (last - transient) % period]
    else:
        rho_final = rho[-1]  # empty and absorbing: stays empty
    return {
        "survived": bool(rho_final > 0),
        "extinction_step": extinction_step,
        "rho_final": float(rho_final),
        "period": period,
        "transient": transient,
        "stopped_at": stopped_at,
        "no_repeat_before": None if period is not None or absorbed else stopped_at,
    }


def sweep_point(task: SweepTask) -> SweepRecord:
    rule = Rule.from_bs_string(task.rule)
    triangle_mode = task.config.grid.triangle_mode
    session = single_species_session(
        task.config, rule, task.shape, task.grid, task.density, task.seed, task.surface
    )
    return SweepRecord(
        rule=recorded_rule(rule, task.shape, triangle_mode, task.surface),
        shape=task.shape,
        triangle_mode=triangle_mode if task.shape == "triangle" else None,
        grid=parse_grid(task.grid),
        density=task.density,
        seed=task.seed,
        steps=task.steps,
        surface=task.surface,
        **sweep_session(session, task.steps),
    )


def run_sweep(
    config: Config,
    rule: Rule,
    shape: str,
    grids: Sequence[int | str],
    densities: Sequence[float],
    seeds: Sequence[int],
    steps: int,
    out_path: str,
    workers: int = 1,
    surface: str = "torus",
) -> Iterator[SweepRecord]:
    """Every (grid, density, seed) not already recorded in `out_path`, appended to it as it
    finishes and yielded. `grids` are sizes: `32`, or `"24x26"` for a rectangle."""
    grids = [parse_grid(grid) for grid in grids]
    check_sizes(shape, grids, config.grid.triangle_mode, surface)
    rule_text = recorded_rule(rule, shape, config.grid.triangle_mode, surface)
    triangle_mode = config.grid.triangle_mode if shape == "triangle" else None
    done = resume_keys(out_path, RECORD_KEY)
    tasks = [
        SweepTask(config, rule_text, shape, grid, float(density), seed, steps, surface)
        for grid in grids
        for density in densities
        for seed in seeds
        if (rule_text, shape, triangle_mode, grid, float(density), seed, steps, surface) not in done
    ]
    for record in map_tasks(sweep_point, tasks, workers):
        append_jsonl(out_path, record.to_json())
        yield record


def survival_table(
    records: Iterable[SweepRecord | dict],
) -> dict[GridLabel, list[tuple[float, float, int]]]:
    """Per grid size (by cell count), `(density, P(survive), runs)` sorted by density, for the
    records of one surface (ValueError for a mixture: the table has no place to say which)."""
    counts: dict[tuple[GridLabel, float], list[int]] = {}
    for data in on_one_surface(r if isinstance(r, dict) else r.to_json() for r in records):
        cell = counts.setdefault((parse_grid(data["grid"]), float(data["density"])), [0, 0])
        cell[0] += int(bool(data["survived"]))
        cell[1] += 1
    table: dict[GridLabel, list[tuple[float, float, int]]] = {}
    ordered = sorted(counts.items(), key=lambda item: (grid_sort_key(item[0][0]), item[0][1]))
    for (grid, density), (survived, runs) in ordered:
        table.setdefault(grid, []).append((density, survived / runs, runs))
    return table


def critical_densities(points: Sequence[tuple[float, float]]) -> list[float]:
    """The densities at which P(survive) crosses 1/2, by linear interpolation between
    neighbouring `(density, probability)` points (sorted by density). A point exactly at 1/2
    is a crossing itself."""
    crossings: list[float] = []
    ordered = sorted(points)
    for (d0, p0), (d1, p1) in zip(ordered, ordered[1:], strict=False):
        a, b = p0 - 0.5, p1 - 0.5
        if a == 0:
            crossings.append(d0)
        elif a * b < 0:
            crossings.append(d0 + (d1 - d0) * a / (a - b))
    if ordered and ordered[-1][1] == 0.5:
        crossings.append(ordered[-1][0])
    return crossings


@dataclass(frozen=True)
class FiniteSizeFit:
    rho_inf: float
    amplitude: float
    exponent: float
    residual: float  # sum of squared residuals


def fit_finite_size(
    sizes: Sequence[float], thresholds: Sequence[float], exponents: np.ndarray | None = None
) -> FiniteSizeFit:
    """Least-squares fit of rho*(L) = rho_inf + a L^(-b) to the thresholds measured at each
    torus size L, scanning b over `exponents` (default: 400 values from 0.02 to 6, log-spaced)
    and solving rho_inf and a exactly for each. Needs at least three sizes."""
    L = np.asarray(sizes, dtype=float)
    y = np.asarray(thresholds, dtype=float)
    if L.size < 3 or L.size != y.size:
        raise ValueError("finite-size scaling needs thresholds at three or more sizes")
    if exponents is None:
        exponents = np.geomspace(0.02, 6.0, 400)
    best: FiniteSizeFit | None = None
    for b in exponents:
        design = np.column_stack([np.ones_like(L), L ** (-b)])
        solution, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        residual = float(((design @ solution - y) ** 2).sum())
        if best is None or residual < best.residual:
            best = FiniteSizeFit(float(solution[0]), float(solution[1]), float(b), residual)
    assert best is not None
    return best
