"""Closed hyperbolic surfaces (`core.closed_hyperbolic`): that each is the surface it should be,
with no edge and no special place; that it is a copy of the hyperbolic plane as far out as it says;
that the sizes listed are the ones there are; and that the update rule runs on it as it must."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from latticelife.cli import _build_parser
from latticelife.config import ConfigError, load_config, validate_config
from latticelife.core import closed_hyperbolic
from latticelife.core.closed_hyperbolic import (
    LARGEST,
    ClosedTiling,
    closed_sizes,
    closed_tiling,
    plane_like_steps,
)
from latticelife.core.hyperbolic import TILINGS, grow
from latticelife.core.lattice import LatticeGrid
from latticelife.core.lifeform import Lifeform
from latticelife.core.rules import Rule
from latticelife.core.surfaces import (
    EXPERIMENT_SURFACES,
    SURFACES,
    join,
    neighbour_count,
    shape_can_make,
    surface_adjacency,
    topology,
    validate_surface,
)

CLOSED = "closed-hyperbolic"
SHAPES = list(TILINGS)
# shape, triangle_mode
LATTICES = [
    ("square", "edge+vertex"),
    ("hexagon", "edge+vertex"),
    ("triangle", "edge"),
    ("triangle", "edge+vertex"),
]
# One small, one middling and one large size of each.
SOME_SIZES = {
    "square": (30, 3720, 19800),
    "hexagon": (12, 2640, 13104),
    "triangle": (56, 4060, 19208),
}


# --- what the surfaces are -----------------------------------------------------------------------


@pytest.mark.parametrize("shape", SHAPES)
def test_every_one_up_to_20000_cells_counts_up_right_and_no_two_cells_meet_twice(shape):
    """One piece, two sides, no edge, the same number of cells round every corner, Euler's number
    what that makes it; and every cell has its full number of neighbours in every neighbourhood,
    which it cannot when a cell is met in two places or meets itself."""
    p, q = TILINGS[shape]
    sizes = closed_sizes(shape, at_most=20_000)
    assert len([n for n in sizes if n >= 100]) >= 6
    for cells in sizes:
        found = topology(join(shape, cells, 1, CLOSED))
        assert (found.cells, found.pieces, found.edges, found.two_sided) == (cells, 1, 0, True)
        assert found.curved_corners == ((q, cells * p // q),)
        assert found.corners == Fraction(cells * p, q) and found.sides == Fraction(cells * p, 2)
        assert found.euler == cells * (1 - Fraction(p, 2) + Fraction(p, q))
        assert found.euler < 0 and found.euler % 2 == 0  # 2, less 2 for each hole
        for mode in [mode for other, mode in LATTICES if other == shape]:
            neighbours = surface_adjacency(shape, cells, 1, CLOSED, mode)
            assert neighbours.shape == (cells, neighbour_count(shape, mode, CLOSED))
            assert neighbours.min() >= 0  # -1 would be a neighbour missing
            assert (np.diff(neighbours, axis=1) > 0).all()  # in order, none twice
            assert (neighbours != np.arange(cells)[:, None]).all()


@pytest.mark.parametrize(("shape", "mode"), LATTICES)
def test_a_cell_has_as_many_neighbours_as_on_the_hyperbolic_plane(shape, mode):
    assert neighbour_count(shape, mode, CLOSED) == neighbour_count(shape, mode, "hyperbolic")
    assert shape_can_make(shape, CLOSED)


def test_56_triangles_are_kleins_quartic():
    """Three holes, 24 corners where 7 triangles meet, and 168 ways to turn it onto itself."""
    found = topology(join("triangle", 8, 7, CLOSED))
    assert found.euler == 2 - 2 * 3
    assert (found.cells, found.sides, found.corners) == (56, 84, 24)
    tiling = closed_tiling("triangle", 56)
    everywhere = list(product(range(56), range(3)))
    assert len(everywhere) == 168
    assert all(_laid(tiling, tiling, cell, side) is not None for cell, side in everywhere)


# --- laying one tiling over another --------------------------------------------------------------


def _laid(tiling, over, cell, side):
    """Lay `tiling` over `over`, side 0 of its cell 0 on side `side` of `cell`, and go on across
    every joined side: which cell of `over` each of its cells comes to lie on, and which side its
    side 0 is on. None when some cell would have to lie in two ways at once."""
    p = tiling.across.shape[1]
    across, back = tiling.across.tolist(), tiling.back.tolist()
    over_across, over_back = over.across.tolist(), over.back.tolist()
    place = {0: (cell, side)}
    waiting = [0]
    for here in waiting:  # grows as it goes
        lies_on, turned = place[here]
        for k in range(p):
            other = across[here][k]
            if other < 0:
                continue
            under = (k + turned) % p
            found = (over_across[lies_on][under], (over_back[lies_on][under] - back[here][k]) % p)
            if other not in place:
                place[other] = found
                waiting.append(other)
            elif place[other] != found:
                return None
    assert len(place) == len(across)
    on, turns = zip(*(place[i] for i in range(len(across))), strict=True)
    return np.array(on), np.array(turns)


@pytest.mark.parametrize("shape", SHAPES)
def test_every_cell_is_like_every_other_from_each_of_its_sides(shape):
    """The surface laid over itself with any side of any cell on any other fits, each cell on one
    of its own: so what is so round one cell is so round all."""
    p = TILINGS[shape][0]
    rng = np.random.default_rng(5)
    for cells in SOME_SIZES[shape]:
        tiling = closed_tiling(shape, cells)
        for _ in range(4):
            laid = _laid(tiling, tiling, int(rng.integers(cells)), int(rng.integers(p)))
            assert laid is not None and len(set(laid[0].tolist())) == cells


def _within(neighbours, start) -> np.ndarray:
    """How many steps each cell is from `start`, going from neighbour to neighbour."""
    steps = np.full(len(neighbours), -1)
    steps[start] = 0
    layer = [start]
    while layer:
        following = []
        for cell in layer:
            for other in neighbours[cell].tolist():
                if other >= 0 and steps[other] < 0:
                    steps[other] = steps[cell] + 1
                    following.append(other)
        layer = following
    return steps


@pytest.mark.parametrize(("shape", "mode"), LATTICES)
def test_it_is_a_copy_of_the_plane_as_far_out_as_it_says_and_no_further(shape, mode):
    """The hyperbolic patch laid over the surface from several cells: out to the stated number of
    steps no two of its cells lie on one, the cells they lie on are all those within as many steps
    on the surface, and one step further some two do lie on one."""
    patch_cells = 12_000
    patch = grow(shape, patch_cells)
    plane = surface_adjacency(shape, patch_cells, 1, "hyperbolic", mode)
    from_middle = _within(plane, 0)
    whole = (plane >= 0).sum(axis=1) == neighbour_count(shape, mode, "hyperbolic")
    rng = np.random.default_rng(7)
    for cells in SOME_SIZES[shape]:
        tiling = closed_tiling(shape, cells)
        neighbours = surface_adjacency(shape, cells, 1, CLOSED, mode)
        steps = plane_like_steps(shape, cells, mode)
        assert steps >= 1
        assert whole[from_middle < steps].all()  # the patch has all the cells it must
        for cell in (0, int(rng.integers(cells)), cells - 1):
            laid = _laid(patch, tiling, cell, int(rng.integers(TILINGS[shape][0])))
            assert laid is not None  # it fits: every corner is as on the plane
            under, _ = laid
            from_cell = _within(neighbours, cell)
            for k in range(1, steps + 1):
                ball = under[from_middle <= k]
                assert len(set(ball.tolist())) == ball.size
                assert set(ball.tolist()) == set(np.flatnonzero(from_cell <= k).tolist())
            wider = under[from_middle <= steps + 1]
            assert len(set(wider.tolist())) < wider.size


def test_how_far_out_each_is_like_the_plane():
    """What an experimenter reads off: these numbers, and that they do not grow steadily."""
    squares = {cells: plane_like_steps("square", cells) for cells in (30, 330, 1710, 3720, 8610)}
    assert squares == {30: 1, 330: 2, 1710: 3, 3720: 4, 8610: 3}
    assert plane_like_steps("triangle", 11_480) == 5
    assert plane_like_steps("triangle", 11_480, "edge") == 13
    assert plane_like_steps("Triangle", 11_480, "edge") == 13
    assert plane_like_steps("hexagon", 13_104) == 5


# --- against the same surfaces made another way --------------------------------------------------


def _by_two_by_two_matrices(shape, r, square_only):
    """Surfaces of the same kind from 2 x 2 matrices over the numbers 0 to r - 1, r a prime, as
    they are in books: all matrices with a determinant that is not 0 (or, `square_only`, is a
    square), a matrix and its multiples being one. x has to come round in p steps, y in q and
    x y in 2; the sides are the matrices, x goes to the next side of a cell, x y goes across.
    Every surface that some x and y give, each once for each way y can look (its trace squared
    over its determinant)."""
    p, q = TILINGS[shape]
    inverse = {a: pow(a, -1, r) for a in range(1, r)}
    squares = {a * a % r for a in range(1, r)}

    def one_of(matrix):
        lead = next(a for a in matrix if a)
        return tuple(a * inverse[lead] % r for a in matrix)

    def times(m, n):
        a, b, c, d = m
        e, f, g, h = n
        return one_of(
            ((a * e + b * g) % r, (a * f + b * h) % r, (c * e + d * g) % r, (c * f + d * h) % r)
        )

    def steps(m):
        turned, count = m, 1
        while turned != (1, 0, 0, 1):
            turned, count = times(turned, m), count + 1
        return count

    everything = sorted(
        {
            one_of((a, b, c, d))
            for a, b, c, d in product(range(r), repeat=4)
            if (a * d - b * c) % r and (not square_only or (a * d - b * c) % r in squares)
        }
    )
    index = {m: i for i, m in enumerate(everything)}
    x = next(m for m in everything if steps(m) == p)
    surfaces = {}
    for y in everything:
        a, b, c, d = y
        look = (a + d) ** 2 * inverse[(a * d - b * c) % r] % r
        if look in surfaces or steps(y) != q or steps(times(x, y)) != 2:
            continue
        cell_of, frames = {}, []
        for m in everything:
            if m not in cell_of:
                turned = m
                for side in range(p):
                    cell_of[turned] = (len(frames), side)
                    turned = times(turned, x)
                frames.append(m)
        over = times(x, y)
        joined = np.array([cell_of[times(m, over)] for m in sorted(cell_of, key=cell_of.get)])
        surfaces[look] = ClosedTiling(
            shape, joined[:, 0].reshape(-1, p), joined[:, 1].reshape(-1, p)
        )
    assert len(index) == p * len(frames)
    return list(surfaces.values())


@pytest.mark.parametrize(
    ("shape", "r", "square_only", "cells", "how_many"),
    [
        ("triangle", 7, True, 56, 1),
        ("triangle", 13, True, 364, 3),
        ("square", 5, False, 30, 1),
        ("square", 11, False, 330, 2),
        ("hexagon", 5, False, 20, 1),
        ("hexagon", 7, False, 56, 1),
        ("hexagon", 13, False, 364, 1),
    ],
)
def test_the_same_surface_comes_out_of_two_by_two_matrices(shape, r, square_only, cells, how_many):
    ours = closed_tiling(shape, cells)
    others = _by_two_by_two_matrices(shape, r, square_only)
    assert [other.n_cells for other in others] == [cells] * how_many
    assert sum(_laid(ours, other, 0, 0) is not None for other in others) == 1


# --- sizes ---------------------------------------------------------------------------------------


def _roots(q, modulus) -> list[int]:
    """The remainders that s = 4 cos(pi / q)^2 can be, from its equation (`_EQUATION`), found by
    trying them all; none for hexagons, where s is 2."""
    equation = [*closed_hyperbolic._EQUATION[q], 1]
    if len(equation) == 2:
        return []
    return [
        s for s in range(modulus) if sum(c * s**i for i, c in enumerate(equation)) % modulus == 0
    ]


@pytest.mark.parametrize("shape", SHAPES)
def test_the_sizes_listed_are_the_ones_a_search_finds(shape):
    """Every modulus up to 60, whose surfaces are more than 1300 cells well before that."""
    q = TILINGS[shape][1]
    found = set()
    for modulus in range(2, 61):
        for roots in [(), *((root,) for root in _roots(q, modulus))]:
            tiling = closed_hyperbolic._wrap_up(shape, modulus, roots, at_most=1300)
            if tiling is not None:
                found.add(tiling.n_cells)
    assert closed_sizes(shape, at_most=1300) == tuple(sorted(found))


@pytest.mark.parametrize("shape", ["square", "triangle"])
def test_of_surfaces_with_as_many_cells_the_one_most_like_the_plane_is_taken(shape):
    """Steps over corners count first, then, for triangles, steps over sides, then the number of
    cells within each number of steps."""
    several = 0
    for cells, (modulus, roots) in closed_hyperbolic._KNOWN[shape].items():
        if cells > 20_000 or len(roots) != 1:
            continue
        ways = {}
        for root in _roots(TILINGS[shape][1], modulus):
            tiling = closed_hyperbolic._wrap_up(shape, modulus, (root,))
            assert tiling.n_cells == cells
            over = (True, False) if shape == "triangle" else (True,)
            ways[root] = [closed_hyperbolic._like_the_plane(tiling, corners) for corners in over]
            touched = closed_hyperbolic._touched(tiling, corners=True)
            ways[root].append(closed_hyperbolic._ball_sizes(touched))
        assert ways[roots[0]] == max(ways.values()), cells
        if shape == "triangle":  # ... and best over sides too, but for the one size that is named
            best = max(way[1] for way in ways.values())
            assert (ways[roots[0]][1] == best) == (cells != 364)
        several += len(ways) > 1
    assert several >= 3


# Steps over corners, and over sides, that the surfaces above 20,000 cells are like the plane for,
# counted once by a separate program that places the plane's cells by their coordinates.
LARGE = {
    "square": {44730: 4, 51330: 5, 56730: 5, 61620: 5, 65610: 4, 81920: 5, 88110: 5},
    "triangle": {59640: (6, 13), 61152: (6, 15), 95284: (7, 16)},
}


def test_the_large_surfaces_listed_can_be_made_and_are_like_the_plane_as_far_as_they_were():
    """The tests above stop at 20,000 cells. A wrong root in the list beyond that would give another
    surface with as many cells but fewer steps, and nothing would complain; a wrong modulus would
    only be found by whoever asked for that size. Of the hexagons, which have no roots and are many,
    every sixth is made."""
    for shape, steps in LARGE.items():
        assert tuple(steps) == tuple(n for n in closed_sizes(shape) if n > 20_000)
    for cells, steps in LARGE["square"].items():
        assert plane_like_steps("square", cells) == steps, cells
    for cells, steps in LARGE["triangle"].items():
        ways = plane_like_steps("triangle", cells), plane_like_steps("triangle", cells, "edge")
        assert ways == steps, cells
    for cells in [n for n in closed_sizes("hexagon") if n > 20_000][::-6]:
        assert closed_tiling("hexagon", cells).n_cells == cells


@pytest.mark.parametrize(("shape", "mode"), LATTICES)
def test_the_sizes_listed_are_the_sizes_accepted(shape, mode):
    sizes = closed_sizes(shape, mode)
    assert sizes == tuple(sorted(set(sizes))) and sizes[-1] <= LARGEST
    assert closed_sizes(shape.upper(), mode, 400) == tuple(n for n in sizes if n <= 400)
    assert closed_sizes(shape, mode, at_most=sizes[0] - 1) == ()
    accepted = []
    for cells in range(1, 1000):
        try:
            validate_surface(shape, cells, 1, CLOSED, mode)
        except ValueError:
            continue
        accepted.append(cells)
    assert tuple(accepted) == closed_sizes(shape, mode, 999)
    # Any width and height with that many cells between them will do.
    a = surface_adjacency(shape, sizes[0] // 2, 2, CLOSED, mode)
    assert np.array_equal(a, surface_adjacency(shape, 1, sizes[0], CLOSED, mode))


@pytest.mark.parametrize(
    ("shape", "width", "height", "message"),
    [
        ("square", 50, 50, "2500 squares .* 5 at every corner .* are 1710 and 3720; width times"),
        ("triangle", 50, 50, "2500 triangles .* 7 at every corner .* are 364 and 3276;"),
        ("hexagon", 50, 51, "2550 hexagons .* 4 at every corner .* are 2500 and 2640;"),
        ("hexagon", 2, 2, "nearest there is here is 12;"),
        ("triangle", 1000, 1000, "nearest there is here is 95284;"),
        ("square", 30, 0, "at least 1"),
        ("pentagon", 5, 6, "Unsupported grid shape: pentagon"),
    ],
)
def test_a_refused_size_says_why_and_what_is_near(shape, width, height, message):
    with pytest.raises(ValueError, match=message):
        validate_surface(shape, width, height, CLOSED)
    with pytest.raises(ValueError, match=message):
        surface_adjacency(shape, width, height, CLOSED)


def test_the_other_functions_refuse_as_well():
    with pytest.raises(ValueError, match="1710 and 3720"):
        join("square", 50, 50, CLOSED)
    with pytest.raises(ValueError, match="1710 and 3720"):
        plane_like_steps("square", 2500)
    with pytest.raises(ValueError, match="Unsupported triangle neighborhood mode"):
        closed_sizes("triangle", "corner")
    with pytest.raises(ValueError, match="Unsupported grid shape"):
        closed_sizes("pentagon")


def test_a_modulus_that_loses_a_turn_gives_no_surface():
    """Counted by 2, a quarter turn of a square comes round in two steps, not four."""
    assert closed_hyperbolic._wrap_up("square", 2) is None
    assert closed_hyperbolic._wrap_up("hexagon", 2) is None
    assert closed_hyperbolic._wrap_up("triangle", 2).n_cells == 168  # no turn of 2 or 4 steps here


# --- how the cells are numbered ------------------------------------------------------------------


@pytest.mark.parametrize("shape", SHAPES)
def test_cells_are_numbered_outwards_and_always_the_same_way(shape):
    for cells in SOME_SIZES[shape]:
        tiling = closed_tiling(shape, cells)
        steps = _within(tiling.across, 0)
        assert (np.diff(steps) >= 0).all()
        inwards = tiling.across[1:, 0]  # each cell's side 0 is the one it was reached through
        assert (steps[inwards] == steps[1:] - 1).all() and (np.diff(inwards) >= 0).all()
        again = closed_tiling.__wrapped__(shape, cells)
        assert again is not tiling
        assert np.array_equal(again.across, tiling.across)
        assert np.array_equal(again.back, tiling.back)
        assert tiling.across.dtype == np.int32 and tiling.back.dtype == np.int8


def test_a_surface_is_shared_and_cannot_be_written_to():
    gluing = join("square", 330, 1, CLOSED)
    assert join("square", 330, 1, CLOSED) is gluing
    assert gluing.seams.size == gluing.seam_lines.size == gluing.seam_partners().size == 0
    fresh = closed_tiling.__wrapped__("square", 330)  # before anything else has had hold of it
    for array in (gluing.across, gluing.back, gluing.mirrored, fresh.across, fresh.back):
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 0


# --- running on it -------------------------------------------------------------------------------


def _grid(shape, cells, surface, mode, rule) -> LatticeGrid:
    lifeforms = [Lifeform(1, Rule.from_bs_string(rule))]
    return LatticeGrid(lifeforms, shape, cells, 1, True, mode, surface=surface)


RULES = {
    ("square", "edge+vertex"): "B34/S23",
    ("hexagon", "edge+vertex"): "B2/S34",
    ("triangle", "edge"): "B2/S12",
    ("triangle", "edge+vertex"): "B45/S3456",
}


@pytest.mark.parametrize(("shape", "mode"), LATTICES)
def test_life_on_it_is_counting_the_living_cells_that_touch(shape, mode):
    """The update against the rule as one would say it: the cells that touch are those reached by
    walking round each corner (squares, edge+vertex triangles) or across each side."""
    p, q = TILINGS[shape]
    cells = SOME_SIZES[shape][0] if shape != "hexagon" else 220
    tiling = closed_tiling(shape, cells)
    round_corners = shape == "square" or (shape, mode) == ("triangle", "edge+vertex")
    touching = []
    for cell in range(cells):
        near = set()
        for side in range(p):
            here, k = cell, side
            for _ in range(q if round_corners else 1):  # q steps lead back to the cell itself
                here, k = int(tiling.across[here, k]), int(tiling.back[here, k])
                near.add(here)
                k = (k + 1) % p
            assert here == cell or not round_corners
        touching.append(near - {cell})

    rule = Rule.from_bs_string(RULES[shape, mode])
    grid = _grid(shape, cells, CLOSED, mode, RULES[shape, mode])
    assert grid.surface == CLOSED
    alive = np.random.default_rng(11).random(cells) < 0.4
    grid.occupancy[:] = alive
    alive = alive.tolist()
    changed = 0
    for _ in range(25):
        counts = [sum(alive[j] for j in near) for near in touching]
        following = [
            count in (rule.survive if lives else rule.birth)
            for count, lives in zip(counts, alive, strict=True)
        ]
        grid.step(np.random.default_rng(0))
        assert (grid.occupancy == 1).tolist() == following
        changed += following != alive
        alive = following
    assert changed >= 3


@pytest.mark.parametrize(("shape", "mode"), LATTICES)
def test_what_a_cell_does_is_what_it_would_do_on_the_plane(shape, mode):
    """A soup on the surface, and the same soup unrolled onto a patch of the plane: the cell in
    the middle does the same for as long as the patch's edge has not been heard from. And one
    live cell alone has, for the stated number of generations, just the descendants it has on
    the plane, under the parity rule, which forgets nothing."""
    cells = SOME_SIZES[shape][1]
    steps = plane_like_steps(shape, cells, mode)
    patch = grow(shape, 12_000)
    under, _ = _laid(patch, closed_tiling(shape, cells), 17, 1)
    most = neighbour_count(shape, mode, CLOSED)
    odd = ",".join(str(n) for n in range(1, most + 1, 2))

    for rule, start in (
        (RULES[shape, mode], np.random.default_rng(2).random(cells) < 0.4),
        (f"B{odd}/S{odd}", np.arange(cells) == 17),
    ):
        closed = _grid(shape, cells, CLOSED, mode, rule)
        plane = _grid(shape, patch.n_cells, "hyperbolic", mode, rule)
        closed.occupancy[:] = start
        alone = np.count_nonzero(start) == 1
        plane.occupancy[:] = np.arange(patch.n_cells) == 0 if alone else start[under]
        for _ in range(steps):
            closed.step(np.random.default_rng(0))
            plane.step(np.random.default_rng(0))
            if alone:
                assert 0 < np.count_nonzero(closed.occupancy) == np.count_nonzero(plane.occupancy)
                assert closed.occupancy[under[plane.occupancy == 1]].all()
            else:
                assert closed.occupancy[17] == plane.occupancy[0]


# --- the app does not offer it -------------------------------------------------------------------


def test_the_app_and_its_configs_offer_nine_surfaces_and_refuse_this_one(capsys):
    assert len(SURFACES) == 9 and EXPERIMENT_SURFACES == (CLOSED,)
    assert not set(SURFACES) & set(EXPERIMENT_SURFACES)
    config = load_config(Path(__file__).parents[2] / "config" / "default.toml")
    grid = replace(config.grid, width=1710, height=1).join_as(CLOSED)
    with pytest.raises(ConfigError, match="grid.surface"):
        validate_config(replace(config, grid=grid))
    with pytest.raises(SystemExit):
        _build_parser().parse_args(["ui", "--surface", CLOSED])
    assert "invalid choice: 'closed-hyperbolic'" in capsys.readouterr().err
