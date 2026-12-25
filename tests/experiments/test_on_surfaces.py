"""The experiments on every surface: each run against a grid stepped by hand, records that name
their surface (and a torus's, which do not), resuming, and rows that never pool two surfaces."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from latticelife.config import DEFAULT_CONFIG_PATH, load_config
from latticelife.core.lattice import LatticeGrid
from latticelife.core.lifeform import Lifeform
from latticelife.core.rules import Rule
from latticelife.core.surfaces import (
    EXPERIMENT_SURFACES,
    SURFACES,
    neighbour_count,
    surface_adjacency,
    validate_surface,
)
from latticelife.experiments import census, damage, local, observables, series, sweeps
from latticelife.experiments.cost import measure_seconds_per_step
from latticelife.experiments.harness import (
    check_sizes,
    grid_dimensions,
    parse_grid,
    read_jsonl,
    single_species_session,
)

# (shape, triangle mode, a rule that leaves something behind from most soups)
LATTICES = [
    ("square", None, "B3/S23"),
    ("hexagon", None, "B2/S34"),
    ("triangle", "edge", "B23/S013"),
    ("triangle", "edge+vertex", "B46/S345"),
]
STEPS = 300
ALL_SURFACES = (*SURFACES, *EXPERIMENT_SURFACES)


def config_for(mode):
    config = load_config(DEFAULT_CONFIG_PATH)
    return (
        config if mode is None else replace(config, grid=replace(config.grid, triangle_mode=mode))
    )


def a_size(shape, mode, surface):
    """The smallest grid of 64 cells or more, as near square as can be, that `shape` cells can
    join into `surface`; None when there is none (hexagons make no sphere)."""
    for cells in range(64, 400):
        for height in range(math.isqrt(cells), 0, -1):
            if cells % height == 0:
                try:
                    validate_surface(shape, cells // height, height, surface, mode or "edge+vertex")
                except ValueError:
                    continue
                return parse_grid((cells // height, height))
    return None


EVERY_SURFACE = [
    pytest.param(shape, mode, rule, surface, size, id=f"{surface}-{mode or shape}")
    for surface in ALL_SURFACES
    for shape, mode, rule in LATTICES
    if (size := a_size(shape, mode, surface)) is not None
]


# --- each experiment against a grid stepped by hand ------------------------------------------


def soup(cells, density, seed):
    """The start `seed` gives a grid of so many cells, on any surface."""
    start = np.zeros(cells, dtype=np.int8)
    draws = np.random.default_rng(seed).spawn(1)[0]
    start[draws.choice(cells, size=int(cells * density), replace=False)] = 1
    return start


def states_by_hand(start, shape, mode, rule, surface, size, steps):
    """Which cells are live at generations 0..steps-1, from a `LatticeGrid` alone."""
    width, height = grid_dimensions(size)
    lifeforms = [Lifeform(1, Rule.from_bs_string(rule))]
    grid = LatticeGrid(
        lifeforms, shape, width, height, False, mode or "edge+vertex", surface=surface
    )
    grid.occupancy[:] = start
    rng = np.random.default_rng(0)  # one species: the draws decide nothing
    states = [grid.occupancy > 0]
    for _ in range(steps - 1):
        grid.step(rng)
        states.append(grid.occupancy > 0)
    return np.array(states)


def cycle_by_hand(states):
    """(period, transient) of the first state seen twice, or (None, None)."""
    seen = {}
    for generation, state in enumerate(states):
        key = state.tobytes()
        if key in seen:
            return generation - seen[key], seen[key]
        seen[key] = generation
    return None, None


@pytest.mark.parametrize(("shape", "mode", "rule", "surface", "size"), EVERY_SURFACE)
def test_a_sweep_and_a_census_are_the_run_made_by_hand(shape, mode, rule, surface, size):
    config = config_for(mode)
    width, height = grid_dimensions(size)
    for seed in (1, 2):
        start = soup(width * height, 0.4, seed)
        states = states_by_hand(start, shape, mode, rule, surface, size, STEPS)
        period, transient = cycle_by_hand(states)
        alive = states.any(axis=1)
        died = None if alive.all() else int(np.argmin(alive))

        swept = sweeps.sweep_point(
            sweeps.SweepTask(config, rule, shape, size, 0.4, seed, STEPS, surface)
        )
        assert swept.surface == surface and swept.survived == alive[-1]
        assert swept.extinction_step == died and swept.rho_final == states[-1].mean()
        assert observables.settling_time(swept) == transient
        if died is None:
            assert swept.period == period

        task = census.CensusTask(config, rule, shape, size, STEPS, seed, 0.4, 20, surface)
        found = census.classify_rule(task)
        assert found.surface == surface
        assert (found.period, found.transient) == (period, transient)
        assert found.rho_final == pytest.approx(states[-20:].mean())
        assert (found.outcome == "extinct") == (died is not None)


@pytest.mark.parametrize(("shape", "mode", "rule", "surface", "size"), EVERY_SURFACE)
def test_damage_is_two_runs_made_by_hand(shape, mode, rule, surface, size):
    width, height = grid_dimensions(size)
    cells = width * height
    task = damage.DamageTask(
        config_for(mode), rule, shape, size, 0.4, 3, 40, flips=3, warmup=2, surface=surface
    )
    record = damage.damage_point(task)
    # The session's second stream chooses the cells to flip, after its first has seeded it.
    session_rng = np.random.default_rng(3)
    session_rng.spawn(1)
    flipped = session_rng.spawn(1)[0].spawn(2)[0].choice(cells, size=3, replace=False)
    run = states_by_hand(soup(cells, 0.4, 3), shape, mode, rule, surface, size, 42)[2:]
    twin = run[0].copy()
    twin[flipped] ^= True
    other = states_by_hand(twin, shape, mode, rule, surface, size, 40)
    assert record.surface == surface and record.cells == cells
    assert record.differing == (run != other).sum(axis=1).tolist() and record.differing[0] == 3


@pytest.mark.parametrize(("shape", "mode", "rule", "surface", "size"), EVERY_SURFACE)
def test_local_transients_are_read_off_the_run_made_by_hand(shape, mode, rule, surface, size):
    config = config_for(mode)
    width, height = grid_dimensions(size)
    block = math.gcd(width, height)
    if surface in local.NO_SHEET:
        with pytest.raises(ValueError, match="not: its cells are only numbered"):
            local.local_point(
                local.LocalTask(config, rule, shape, size, 0.4, 1, STEPS, (1,), surface=surface)
            )
        return
    for seed in (1, 2):
        task = local.LocalTask(
            config, rule, shape, size, 0.4, seed, STEPS, (1, block), surface=surface
        )
        record = local.local_point(task)
        start = soup(width * height, 0.4, seed)
        states = states_by_hand(start, shape, mode, rule, surface, size, 2 * STEPS)
        period, transient = cycle_by_hand(states[:STEPS])
        assert record.surface == surface
        assert (record.period, record.transient) == (period, transient)
        if period is None:
            assert record.local is None
            continue
        unlike = states[: transient + 1] != states[period : period + transient + 1]
        for b in (1, block):
            shaped = unlike.reshape(-1, height // b, b, width // b, b).any(axis=(2, 4))
            by_block = shaped.reshape(transient + 1, -1).T
            expected = [int(np.flatnonzero(row)[-1]) + 1 if row.any() else 0 for row in by_block]
            assert record.local[str(b)] == expected


@pytest.mark.parametrize(("shape", "mode", "rule", "surface", "size"), EVERY_SURFACE)
def test_the_counts_are_those_made_by_hand_and_keep_their_identities(
    shape, mode, rule, surface, size
):
    width, height = grid_dimensions(size)
    cells = width * height
    counted = series.count_series(config_for(mode), rule, shape, size, 0.4, 1, 25, surface)
    states = states_by_hand(soup(cells, 0.4, 1), shape, mode, rule, surface, size, 25)
    adjacency = surface_adjacency(shape, width, height, surface, mode or "edge+vertex")
    neighbours = [[j for j in row if j >= 0] for row in adjacency.tolist()]
    degrees = np.array([len(row) for row in neighbours])
    most = max(neighbour_count(shape, mode or "edge+vertex", surface), max(degrees))
    assert len(counted) == 3 + 2 * (most + 1)
    born = died = 0
    for t, live in enumerate(states):
        if t:
            born += int((live & ~states[t - 1]).sum())
            died += int((states[t - 1] & ~live).sum())
        near = np.array([sum(live[j] for j in row) for row in neighbours])
        assert (counted["births"][t], counted["deaths"][t]) == (born, died)
        assert counted["live"][t] == live.sum() == counted["live"][0] + born - died
        for k in range(most + 1):
            assert counted[f"live_{k}"][t] == (live & (near == k)).sum()
            assert counted[f"dead_{k}"][t] == (~live & (near == k)).sum()
        # Each pair of neighbours seen from both ends, whatever the surface; and `degree` for each
        # live cell only where every cell has that many.
        seen = sum(k * (counted[f"live_{k}"][t] + counted[f"dead_{k}"][t]) for k in range(most + 1))
        assert seen == degrees[live].sum()
        if len(set(degrees)) == 1:
            assert seen == degrees[0] * counted["live"][t]


def test_the_counts_name_every_ordinary_count_on_a_grid_too_small_to_have_an_ordinary_cell():
    """So that the columns do not depend on the size: no square on a 4 x 2 sphere has more than 6
    neighbours, nor one of 5 in the hyperbolic plane more than 4."""
    config = config_for(None)
    sphere = series.count_series(config, "B3/S23", "square", "4x2", 0.5, 1, 2, "sphere")
    assert "live_8" in sphere and "live_9" not in sphere
    patch = series.count_series(config, "B3/S23", "square", "5x1", 0.5, 1, 2, "hyperbolic")
    assert "live_12" in patch and "live_13" not in patch


def test_every_cell_is_ordinary_where_the_docs_say_so():
    """The fourth identity of `series`, and the census's duality, rest on this."""
    alike = {"torus", "klein", "closed-hyperbolic"}
    edged = {"plane", "cylinder", "mobius", "hyperbolic"}
    for case in EVERY_SURFACE:
        shape, mode, _, surface, size = case.values
        adjacency = surface_adjacency(shape, *grid_dimensions(size), surface, mode or "edge+vertex")
        degrees = set((adjacency >= 0).sum(axis=1).tolist())
        ordinary = neighbour_count(shape, mode or "edge+vertex", surface)
        sides_only = shape == "hexagon" or mode == "edge"
        expected = surface in alike or (sides_only and surface not in edged)
        assert (degrees == {ordinary}) == expected, (shape, mode, surface)


@pytest.mark.parametrize(("surface", "mirrored"), [("klein", True), ("plane", False)])
def test_a_rule_and_its_dual_mirror_each_other_only_where_every_cell_is_alike(surface, mirrored):
    rule = Rule.from_bs_string("B3/S23")
    start = soup(64, 0.4, 1)
    run = states_by_hand(start, "square", None, "B3/S23", surface, 8, 10)
    dual = rule.complement(8).to_bs_string(8)
    other = states_by_hand(1 - start, "square", None, dual, surface, 8, 10)
    assert np.array_equal(run, ~other) == mirrored


def test_cost_is_measured_on_the_surface_it_is_asked_about():
    config = config_for(None)
    assert measure_seconds_per_step(config, "B3/S23", "square", 8, steps=3, surface="klein") > 0
    with pytest.raises(ValueError, match="even width"):
        measure_seconds_per_step(config, "B3/S23", "square", 9, steps=3, surface="sphere")


# --- records ---------------------------------------------------------------------------------

# Written by the code as it was before the experiments took a surface (commit 5908188). Projects
# that keep records rerun them and compare whole lines, so a torus's may never change by a byte.
WRITTEN_BEFORE = [
    '{"rule": "B3/S23", "shape": "square", "triangle_mode": null, "grid": "8x16", "density": 0.5, '
    '"seed": 1, "steps": 500, "survived": true, "extinction_step": null, "rho_final": 0.0390625, '
    '"period": 64, "transient": 173, "stopped_at": 237, "no_repeat_before": null}',
    '{"rule": "B2/S34", "shape": "hexagon", "triangle_mode": null, "grid": "8x16", "density": 0.5, '
    '"seed": 1, "steps": 500, "survived": true, "extinction_step": null, "rho_final": 0.0234375, '
    '"period": 4, "transient": 29, "stopped_at": 33, "no_repeat_before": null}',
    '{"rule": "B23/S013", "shape": "triangle", "triangle_mode": "edge", "grid": "8x16", '
    '"density": 0.5, "seed": 2, "steps": 500, "survived": true, "extinction_step": null, '
    '"rho_final": 0.140625, "period": 2, "transient": 18, "stopped_at": 20, '
    '"no_repeat_before": null}',
    '{"rule": "B4,6/S3,4,5,10", "shape": "triangle", "triangle_mode": "edge+vertex", '
    '"grid": "8x16", "density": 0.5, "seed": 2, "steps": 500, "survived": false, '
    '"extinction_step": 177, "rho_final": 0.0, "period": null, "transient": null, '
    '"stopped_at": 177, "no_repeat_before": null}',
    '{"rule": "B2/S34", "shape": "hexagon", "triangle_mode": null, "grid": 8, "steps": 200, '
    '"seed": 3, "density": 0.5, "outcome": "periodic", "period": 2, "transient": 46, '
    '"frozen_at": 179, "rho_final": 0.03125, "rho_min": 0.03125, "rho_max": 0.03125, '
    '"activity_final": 0.0, "changed_final": 0.212890625, "cluster_count": 1, '
    '"max_cluster_size": 2, "langton_lambda": 0.390625, "mean_field": [0.0, 0.300891], '
    '"dual": "B01456/S012356", "no_repeat_before": null}',
    '{"rule": "B3/S23", "shape": "square", "triangle_mode": null, "grid": 8, "density": 0.5, '
    '"seed": 1, "steps": 8, "flips": 2, "warmup": 1, "cells": 64, '
    '"differing": [2, 4, 2, 4, 10, 22, 26, 25], "final": 0.390625, "peak": 0.40625, '
    '"healed_at": null}',
    '{"rule": "B3/S23", "shape": "square", "triangle_mode": null, "grid": 8, "density": 0.5, '
    '"seed": 1, "steps": 500, "blocks": [4], "transient": 23, "period": 1, "stopped_at": 24, '
    '"local": {"4": [21, 23, 22, 22]}, "note": ""}',
]


def run_again(record, **surface):
    """The line written now for a stored record's task."""
    config = config_for(record["triangle_mode"])
    where = (config, record["rule"], record["shape"], record["grid"])
    if "outcome" in record:
        task = census.CensusTask(*where, record["steps"], record["seed"], 0.5, 16, **surface)
        return json.dumps(census.classify_rule(task).to_json())
    rest = (*where, record["density"], record["seed"], record["steps"])
    if "blocks" in record:
        task = local.LocalTask(*rest, tuple(record["blocks"]), **surface)
        return json.dumps(local.local_point(task).to_json())
    if "flips" in record:
        task = damage.DamageTask(*rest, record["flips"], record["warmup"], **surface)
        return json.dumps(damage.damage_point(task).to_json())
    return json.dumps(sweeps.sweep_point(sweeps.SweepTask(*rest, **surface)).to_json())


@pytest.mark.parametrize("line", WRITTEN_BEFORE)
def test_a_torus_record_is_what_it_always_was_and_any_other_ends_with_its_surface(line):
    record = json.loads(line)
    assert run_again(record) == line
    assert run_again(record, surface="torus") == line
    other = json.loads(run_again(record, surface="klein"))
    assert list(other) == [*record, "surface"] and other["surface"] == "klein"


def test_one_seed_starts_every_surface_of_a_size_from_the_same_soup():
    rule = Rule.from_bs_string("B3/S23")
    for surface in ALL_SURFACES:
        if a_size("square", None, surface) != 8:
            continue
        session = single_species_session(config_for(None), rule, "square", 8, 0.4, 5, surface)
        assert session.grid.surface == surface
        assert np.array_equal(session.grid.occupancy, soup(64, 0.4, 5))


def test_a_rule_is_recorded_with_every_count_that_can_matter_on_its_surface():
    """A square of the hyperbolic plane has 12 neighbours, and so have the squares at a corner of
    the double torus: there B3,12/S23 is not B3/S23. On a torus it is, and is written so."""
    config = config_for(None)
    for surface, grid, written in [
        ("torus", 8, "B3/S23"),
        ("double-torus", 8, "B3,12/S2,3"),
        ("hyperbolic", 8, "B3,12/S2,3"),
    ]:
        task = sweeps.SweepTask(config, "B3,12/S23", "square", grid, 0.5, 1, 5, surface)
        assert sweeps.sweep_point(task).rule == written
    task = census.CensusTask(config, "B3/S23", "square", 8, 5, 1, 0.5, 2, "hyperbolic")
    record = census.classify_rule(task)
    rule = Rule.from_bs_string("B3/S23")
    assert record.langton_lambda == census.langton_lambda(rule, 12)
    assert record.dual == rule.complement(12).to_bs_string(12)
    # No counts at all is a rule too.
    empty = sweeps.SweepTask(config, "B/S", "square", 8, 0.5, 1, 5, "klein")
    assert sweeps.sweep_point(empty).rule == "B/S"


def test_the_parity_rule_needs_its_higher_counts_on_a_double_torus():
    """Every cell the parity of its live neighbours: on squares that is B1357/S1357 wherever no
    cell has more than 8 neighbours, and at the double torus's corners some have 12."""
    adjacency = surface_adjacency("square", 12, 9, "double-torus")
    neighbours = np.where(adjacency >= 0, adjacency, 12 * 9)
    differ = 0
    for seed in range(1, 9):
        start = soup(12 * 9, 0.7, seed)
        parity = np.append(start, 0)[neighbours].sum(axis=1) % 2 == 1
        full, short = (
            states_by_hand(start, "square", None, rule, "double-torus", "12x9", 2)[1]
            for rule in ("B1,3,5,7,9,11/S1,3,5,7,9,11", "B1357/S1357")
        )
        assert np.array_equal(full, parity)
        differ += not np.array_equal(short, parity)
    assert differ


# --- running and resuming --------------------------------------------------------------------


def runs(out, **surface):
    """Each experiment's `run_*` on two sizes and one seed, by name."""
    config, rule = config_for(None), Rule.from_bs_string("B3/S23")
    where = (config, rule, "square")
    return {
        "sweep": lambda *grids: sweeps.run_sweep(*where, grids, [0.5], [1], 30, out, **surface),
        "damage": lambda *grids: damage.run_damage(*where, grids, [0.5], [1], 5, out, **surface),
        "local": lambda *grids: local.run_local(
            *where, grids, [0.5], [1], 30, out, blocks=(1,), **surface
        ),
        "census": lambda *grids: census.run_census(
            config, "square", [rule], grids, [1], 30, 0.5, out, **surface
        ),
    }


@pytest.mark.parametrize("name", ["sweep", "damage", "local", "census"])
def test_resuming_knows_a_torus_record_and_keeps_surfaces_apart(name, tmp_path):
    out = tmp_path / "records.jsonl"
    assert len(list(runs(out)[name](8, 10))) == 2
    before = out.read_text()
    assert "surface" not in before
    # A file from before there was a choice holds a torus's records: nothing of it runs again,
    # whether the torus is named or not.
    assert list(runs(out)[name](8, 10)) == list(runs(out, surface="torus")[name](8, 10)) == []
    # The same rule, grid and seed on another surface is another task.
    bottle = list(runs(out, surface="klein")[name](8, 10))
    assert [r.surface for r in bottle] == ["klein"] * 2
    assert list(runs(out, surface="klein")[name](8, 10)) == []
    assert len(list(runs(out, surface="mobius")[name](8))) == 1
    assert out.read_text().startswith(before)
    named = [r.get("surface") for r in read_jsonl(out)]
    assert named == [None, None, "klein", "klein", "mobius"]


@pytest.mark.parametrize("name", ["sweep", "damage", "local", "census"])
def test_a_size_the_surface_cannot_take_stops_a_run_before_it_starts(name, tmp_path):
    out = tmp_path / "records.jsonl"
    with pytest.raises(ValueError, match=r"even width \(got 9\)"):
        list(runs(out, surface="sphere")[name](8, 9))  # 8 would have run first
    with pytest.raises(ValueError, match="Unsupported surface: teapot"):
        list(runs(out, surface="teapot")[name](8))
    assert not out.exists()


def test_check_sizes_asks_about_every_size():
    check_sizes("hexagon", [8, "9x8"], "edge", "klein")
    check_sizes("hexagon", [8, "10x9"], "edge")
    with pytest.raises(ValueError, match="even width"):
        check_sizes("hexagon", [8, "9x8"], "edge")
    with pytest.raises(ValueError, match="cannot be joined into a sphere"):
        check_sizes("hexagon", [8], "edge", "sphere")


def test_local_transients_are_refused_where_there_is_no_sheet(tmp_path):
    out = tmp_path / "local.jsonl"
    with pytest.raises(ValueError, match="hyperbolic is not: its cells are only numbered"):
        list(runs(out, surface="hyperbolic")["local"](8))
    assert not out.exists()


# --- rows ------------------------------------------------------------------------------------


def record_on(surface, seed, **fields):
    """A sweep's and a damage run's fields in one record; a torus's names no surface."""
    record = {
        "rule": "B3/S23",
        "shape": "square",
        "triangle_mode": None,
        "grid": 16,
        "density": 0.5,
        "seed": seed,
        "steps": 100,
        "survived": True,
        "extinction_step": None,
        "period": 2,
        "transient": 10 * seed,
        "stopped_at": 10 * seed + 2,
        "no_repeat_before": None,
        "flips": 1,
        "warmup": 0,
        "cells": 256,
        "differing": [1, seed],
        "final": seed / 256,
        "healed_at": None,
        **fields,
    }
    return record if surface == "torus" else {**record, "surface": surface}


@pytest.mark.parametrize(
    "rows_of",
    [
        observables.median_transient,
        observables.event_times,
        lambda records: observables.event_times(records, "extinction"),
        observables.survival,
        observables.damage_spread,
        observables.damage_curves,
    ],
)
def test_rows_keep_surfaces_apart(rows_of):
    """One seed on two surfaces is two runs, whose results differ; neither is a contradiction, a
    repeat nor another sample of the other."""
    torus = [record_on("torus", seed) for seed in (1, 2, 3)]
    larger = [record_on("torus", 1, grid=20)]
    bottle = [
        record_on("klein", seed, transient=7, survived=False, differing=[1, 0], final=0.0)
        for seed in (1, 2)
    ]
    rows = rows_of([*bottle, *larger, *torus])
    assert [(r.surface, r.grid) for r in rows] == [("klein", 16), ("torus", 16), ("torus", 20)]
    alone = [*rows_of(bottle), *rows_of([*torus, *larger])]
    assert rows == alone
    named = [row.to_json() for row in rows]
    assert "surface" not in named[1] and list(named[0]) == [*named[1], "surface"]


def test_summaries_by_grid_alone_refuse_two_surfaces():
    torus, bottle = record_on("torus", 1), record_on("klein", 1)
    for summary in (sweeps.survival_table, damage.summarise):
        assert summary([bottle, bottle]) and summary([torus, {**torus, "surface": "torus"}])
        with pytest.raises(ValueError, match="two surfaces, torus and klein"):
            summary([torus, bottle])
