"""Surfaces (`core.surfaces`): that each is what its name says, by counting and against the plain
torus; which sizes it can be made at; and that the update rule runs on it as it must."""

import numpy as np
import pytest

from latticelife.core import surfaces
from latticelife.core.geometries import build_adjacency, max_degree
from latticelife.core.lattice import LatticeGrid, clone_grid
from latticelife.core.lifeform import Lifeform
from latticelife.core.rules import Rule
from latticelife.core.surfaces import (
    SURFACES,
    corner_labels,
    join,
    neighbour_count,
    shape_can_make,
    surface_adjacency,
    topology,
    touches_at_corners,
    touching,
    validate_surface,
)

# shape, triangle_mode
LATTICES = [
    ("square", "edge+vertex"),
    ("hexagon", "edge+vertex"),
    ("triangle", "edge"),
    ("triangle", "edge+vertex"),
]
SHEETS = tuple(s for s in SURFACES if s != "hyperbolic")

# (Euler's number, two-sided, edges). For a surface in one piece these three settle which surface
# it is, so this table is what each name means.
COUNTS = {
    "plane": (1, True, 1),
    "cylinder": (0, True, 2),
    "mobius": (0, False, 1),
    "torus": (0, True, 0),
    "klein": (0, False, 0),
    "sphere": (2, True, 0),
    "projective": (1, False, 0),
    "double-torus": (-2, True, 0),
    "hyperbolic": (1, True, 1),  # a round patch: a disc, like the flat plane
}
# How many corners are curved, and how many cells meet there as a multiple of the flat number.
CURVED = {"sphere": (4, 1 / 2), "projective": (2, 1 / 2), "double-torus": (2, 2)}
FLAT_CORNER = {"square": 4, "hexagon": 3, "triangle": 6}


def _neighbour_sets(adjacency) -> list[set[int]]:
    return [{int(j) for j in row if j >= 0} for row in adjacency]


def _valid(surface, shape, mode, width, height) -> bool:
    try:
        validate_surface(shape, width, height, surface, mode)
    except ValueError:
        return False
    return True


def _some_sizes(surface, shape, mode, wanted=3):
    """The first few sizes from 18 x 10 up at which `surface` can be made."""
    sizes = ((w, h) for h in range(10, 13) for w in range(18, 26))
    return [size for size in sizes if _valid(surface, shape, mode, *size)][:wanted]


# --- what each surface is ------------------------------------------------------------------------


@pytest.mark.parametrize(("shape", "mode"), LATTICES)
@pytest.mark.parametrize(("surface", "wrap"), [("plane", False), ("torus", True)])
def test_joining_side_by_side_gives_the_plane_and_the_torus_there_always_were(
    shape, mode, surface, wrap
):
    """The general construction against `build_adjacency`, which knows nothing of it."""
    for width, height in [(6, 4), (8, 5) if shape == "hexagon" else (8, 6), (12, 10)]:
        joined = touching(join(shape, width, height, surface), touches_at_corners(shape, mode))
        plain = build_adjacency(shape, width, height, wrap, mode)
        assert _neighbour_sets(joined) == _neighbour_sets(plain)
        # ... and what a grid is handed is that very array.
        given = surface_adjacency(shape, width, height, surface, mode)
        assert np.array_equal(given, plain) and given.dtype == np.int32


@pytest.mark.parametrize("shape", FLAT_CORNER)
@pytest.mark.parametrize("surface", SURFACES)
def test_counting_shows_each_surface_is_what_it_is_called(surface, shape):
    if not shape_can_make(shape, surface):
        return
    sizes = _some_sizes(surface, shape, "edge+vertex")
    assert sizes
    for width, height in sizes:
        found = topology(join(shape, width, height, surface))
        assert (found.euler, found.two_sided, found.edges) == COUNTS[surface]
        assert found.pieces == 1 and found.cells == width * height
        if surface == "hyperbolic":
            [(meeting, _)] = found.curved_corners
            assert meeting == FLAT_CORNER[shape] + 1
        elif surface in CURVED:
            corners, share = CURVED[surface]
            assert found.curved_corners == ((FLAT_CORNER[shape] * share, corners),)
        else:
            assert found.curved_corners == ()


def _makes_the_surface(surface, shape, mode, width, height) -> bool:
    """Whether joining this sheet really gives `surface`, looking only at the result: its sides
    meet, no side is joined to its own cell, it counts up right, and no two cells meet in two
    separate places (every cell touches as many cells as its corners say)."""
    try:
        gluing = join(shape, width, height, surface)
    except ValueError:
        return False
    cells, sides = gluing.across.shape
    if (gluing.across == np.arange(cells)[:, None]).any():
        return False
    found = topology(gluing)
    if (found.euler, found.two_sided, found.edges) != COUNTS[surface] or found.pieces != 1:
        return False
    joined = (gluing.across >= 0).sum(axis=1)
    if touches_at_corners(shape, mode):
        label = corner_labels(gluing).reshape(-1)
        meeting = np.bincount(label, minlength=cells * sides)[label].reshape(cells, sides)
        # The others at each corner; a cell across a side is met at both ends of the side.
        expected = (meeting - 1).sum(axis=1) - joined
    else:
        expected = joined
    touched = touching(gluing, touches_at_corners(shape, mode))
    return bool(((touched >= 0).sum(axis=1) == expected).all())


@pytest.mark.parametrize(("shape", "mode"), LATTICES)
@pytest.mark.parametrize("surface", SHEETS[1:])  # a flat plane can be any size, as ever
def test_exactly_the_sizes_that_make_the_surface_are_accepted(surface, shape, mode):
    for height in range(1, 8):
        for width in range(1, 22):
            made = _makes_the_surface(surface, shape, mode, width, height)
            if (surface, mode, width, height) == ("sphere", "edge+vertex", 4, 1) and (
                shape == "triangle"
            ):
                # Four triangles do close up into a tetrahedron, but no other sheet one triangle
                # high works, so the smallest sphere allowed is the next one up.
                assert made
                made = False
            assert _valid(surface, shape, mode, width, height) == made, (width, height)


@pytest.mark.parametrize(("shape", "mode"), LATTICES)
@pytest.mark.parametrize("surface", SURFACES)
def test_neighbours_are_mutual_and_never_the_cell_itself(surface, shape, mode):
    if not shape_can_make(shape, surface):
        return
    for width, height in _some_sizes(surface, shape, mode, wanted=2):
        neighbours = surface_adjacency(shape, width, height, surface, mode)
        assert neighbours.shape[0] == width * height
        sets = _neighbour_sets(neighbours)
        for i, (row, near) in enumerate(zip(neighbours.tolist(), sets, strict=True)):
            assert i not in near
            assert len(near) == sum(j >= 0 for j in row)  # none listed twice
            assert all(i in sets[j] for j in near)


@pytest.mark.parametrize(("shape", "mode"), LATTICES)
@pytest.mark.parametrize("surface", SURFACES)
def test_neighbour_count_is_an_ordinary_cells(surface, shape, mode):
    """Away from edges and curved corners every cell has `neighbour_count` neighbours."""
    if not shape_can_make(shape, surface):
        return
    width, height = _some_sizes(surface, shape, mode, wanted=1)[0]
    gluing = join(shape, width, height, surface)
    label = corner_labels(gluing)
    meeting = np.bincount(label.reshape(-1), minlength=label.size)[label]
    usual = FLAT_CORNER[shape] + (surface == "hyperbolic")
    inside = (gluing.across >= 0).all(axis=1) & (meeting == usual).all(axis=1)
    degree = (surface_adjacency(shape, width, height, surface, mode) >= 0).sum(axis=1)
    assert inside.any()
    assert set(degree[inside].tolist()) == {neighbour_count(shape, mode, surface)}
    if surface != "hyperbolic":
        assert neighbour_count(shape, mode, surface) == max_degree(shape, mode)


# --- against the plain torus ---------------------------------------------------------------------
# A one-sided surface is covered twice over by a two-sided one, the sphere and the double torus are
# tied to a torus the same way but at their curved corners. So all of them can be checked against
# `build_adjacency`'s torus, cell by cell.


def _at_curved_corners(surface, shape, width, height) -> set[int]:
    gluing = join(shape, width, height, surface)
    label = corner_labels(gluing)
    meeting = np.bincount(label.reshape(-1), minlength=label.size)[label]
    return set(np.flatnonzero((meeting != FLAT_CORNER[shape]).any(axis=1)).tolist())


@pytest.mark.parametrize(("shape", "mode"), LATTICES)
def test_a_cylinder_is_a_torus_cut_along_a_row(shape, mode):
    width, height = 12, 8
    torus = _neighbour_sets(build_adjacency(shape, width, height, True, mode))
    cylinder = _neighbour_sets(surface_adjacency(shape, width, height, "cylinder", mode))
    for i, near in enumerate(torus):
        uncut = {j for j in near if abs(j // width - i // width) <= 1}
        assert cylinder[i] == uncut


@pytest.mark.parametrize(
    ("shape", "mode"), [lattice for lattice in LATTICES if lattice[0] != "hexagon"]
)
def test_a_sphere_is_a_torus_folded_by_a_half_turn(shape, mode):
    """The torus twice as tall covers the sphere twice: a half turn takes each cell to its other
    copy. Everywhere but at the four points the turn leaves in place, the neighbours agree."""
    width, height = 16, 9
    torus = _neighbour_sets(build_adjacency(shape, width, 2 * height, True, mode))
    sphere = _neighbour_sets(surface_adjacency(shape, width, height, "sphere", mode))

    def folded(cell):
        row, col = divmod(cell, width)
        if row >= height:  # the half turn about the corner of the sheet
            row, col = 2 * height - 1 - row, (-col if shape == "triangle" else -1 - col) % width
        return row * width + col

    if shape == "triangle" and height % 2:
        # The bottom line's corners lie half a side along, and the torus's own bottom row does
        # not meet its top row that way round: compare rows clear of the bottom fold.
        checked = range((height - 1) * width)
    else:
        checked = range(height * width)
    curved = _at_curved_corners("sphere", shape, width, height)
    assert len(curved) == 4 * FLAT_CORNER[shape] // 2
    for cell in checked:
        if cell not in curved:
            assert sphere[cell] == {folded(j) for j in torus[cell]}, cell


@pytest.mark.parametrize(("shape", "mode"), LATTICES)
def test_a_double_torus_is_a_torus_twice_over_but_at_the_ends_of_its_door(shape, mode):
    """Forget which of the two tori a cell is in, and its neighbours are the plain torus's: a
    walk through the door comes out at the same place in the other torus. Only at the two ends of
    the door do more cells meet."""
    width, height = 52, 12
    half = width // 2
    door = surfaces.double_torus_door(shape, width, height)
    assert door.split == half and door.length >= 8
    torus = _neighbour_sets(build_adjacency(shape, half, height, True, mode))
    double = _neighbour_sets(surface_adjacency(shape, width, height, "double-torus", mode))
    curved = _at_curved_corners("double-torus", shape, width, height)
    assert len(curved) == 2 * 2 * FLAT_CORNER[shape]
    crossed = 0
    for cell, near in enumerate(double):
        row, col = divmod(cell, width)
        plain = {(j // half, j % half) for j in torus[row * half + col % half]}
        if cell in curved and touches_at_corners(shape, mode):
            assert {(j // width, j % width % half) for j in near} >= plain
            continue
        assert {(j // width, j % width % half) for j in near} == plain
        crossed += any((j % width >= half) != (col >= half) for j in near)
    assert crossed >= 2 * door.length  # and the door is really there


def _run(state, shape, width, height, surface, mode, rule, steps) -> list[np.ndarray]:
    lifeforms = [Lifeform(1, Rule.from_bs_string(rule))]
    grid = LatticeGrid(lifeforms, shape, width, height, True, mode, surface=surface)
    grid.occupancy[:] = state
    states = [grid.occupancy.copy()]
    for _ in range(steps):
        grid.step(np.random.default_rng(0))
        states.append(grid.occupancy.copy())
    return states


@pytest.mark.parametrize(
    ("shape", "mode", "rule", "width", "height"),
    [
        ("square", "edge+vertex", "B3/S23", 21, 14),
        ("hexagon", "edge+vertex", "B2/S34", 21, 14),
        ("triangle", "edge", "B2/S12", 22, 12),
        ("triangle", "edge+vertex", "B4/S345", 22, 12),
    ],
)
@pytest.mark.parametrize(
    ("one_sided", "two_sided"),
    [("mobius", "cylinder"), ("klein", "torus"), ("projective", "sphere")],
)
def test_a_one_sided_surface_runs_as_its_two_sided_double(
    one_sided, two_sided, shape, mode, rule, width, height
):
    """Life on a one-sided surface is Life on the two-sided surface twice as wide, started with
    the sheet and beside it the sheet upside down: the Klein bottle on the plain torus, the
    Möbius strip on the cylinder, the projective plane on the sphere. Cell for cell, always."""
    if not shape_can_make(shape, one_sided):
        return

    def doubled(state):
        sheet = state.reshape(height, width)
        return np.concatenate([sheet, sheet[::-1]], axis=1).reshape(-1)

    start = (np.random.default_rng(3).random(width * height) < 0.4).astype(np.int8)
    once = _run(start, shape, width, height, one_sided, mode, rule, 40)
    twice = _run(doubled(start), shape, 2 * width, height, two_sided, mode, rule, 40)
    assert any((a != b).any() for a, b in zip(once, once[1:], strict=False))
    for state, double in zip(once, twice, strict=True):
        assert np.array_equal(doubled(state), double)


def test_a_glider_goes_through_the_door_into_the_other_torus():
    width, height = 52, 24
    half = width // 2
    door = surfaces.double_torus_door("square", width, height)
    row, col = door.row - 5, door.column - 2
    glider = [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]  # heads down and to the right
    start = np.zeros((height, width), dtype=np.int8)
    alone = np.zeros((height, half), dtype=np.int8)
    for r, c in glider:
        start[row + r, col + c] = alone[row + r, col + c] = 1

    on_double = _run(start.reshape(-1), "square", width, height, "double-torus", "", "B3/S23", 32)
    on_torus = _run(alone.reshape(-1), "square", half, height, "torus", "", "B3/S23", 32)
    for double, torus in zip(on_double, on_torus, strict=True):
        assert int(double.sum()) == 5
        both = double.reshape(height, 2, half).sum(axis=1)
        assert np.array_equal(both, torus.reshape(height, half))
    assert on_double[0].reshape(height, width)[:, half:].sum() == 0  # it set out in the first
    assert on_double[-1].reshape(height, width)[:, :half].sum() == 0  # and is now in the second


# --- sizes, and what is said about them ----------------------------------------------------------


@pytest.mark.parametrize(
    ("surface", "shape", "width", "height", "message"),
    [
        ("sphere", "square", 51, 50, r"even width \(got 51\).*fold"),
        ("sphere", "triangle", 50, 50, r"width that divides by 4 \(got 50\)"),
        ("mobius", "hexagon", 50, 50, r"hexagon Möbius strip needs an odd width \(got 50\)"),
        ("mobius", "triangle", 50, 51, "both even or both odd"),
        ("klein", "triangle", 51, 50, "even width and height"),
        ("cylinder", "hexagon", 51, 50, "even width"),
        ("double-torus", "hexagon", 51, 50, "even width"),
        ("sphere", "hexagon", 50, 50, "Hexagons cannot be joined into a sphere.*cannot be folded"),
        ("projective", "hexagon", 50, 50, "Hexagons cannot be joined into a projective plane"),
        ("double-torus", "square", 6, 50, r"square double torus must be at least 8 x 3"),
        (
            "klein",
            "triangle",
            4,
            4,
            r"triangle \(edge\+vertex\) Klein bottle must be at least 6 x 4",
        ),
        ("mobius", "square", 0, 5, "at least 1"),
        ("hyperbolic", "square", 5, 0, "at least 1"),
        ("torus", "hexagon", 51, 50, "wrapped hexagon grid needs an even width"),  # as ever
        ("teapot", "square", 50, 50, "Unsupported surface: teapot"),
    ],
)
def test_a_refused_size_says_why(surface, shape, width, height, message):
    with pytest.raises(ValueError, match=message):
        validate_surface(shape, width, height, surface)
    with pytest.raises(ValueError, match=message):
        surface_adjacency(shape, width, height, surface)


@pytest.mark.parametrize("shape", FLAT_CORNER)
def test_the_apps_default_size_works_wherever_the_parity_allows(shape):
    """50 x 50, the default, for every surface that takes an even sheet."""
    refused = {s for s in SURFACES if not _valid(s, shape, "edge+vertex", 50, 50)}
    assert (
        refused
        == {
            "square": set(),
            "hexagon": {"mobius", "sphere", "projective"},
            "triangle": {"sphere"},
        }[shape]
    )


# --- the lines where a sheet is joined -----------------------------------------------------------


@pytest.mark.parametrize("shape", FLAT_CORNER)
@pytest.mark.parametrize("surface", SHEETS)
def test_every_seam_side_has_a_partner_that_has_it(surface, shape):
    if not shape_can_make(shape, surface):
        return
    width, height = _some_sizes(surface, shape, "edge+vertex", wanted=1)[0]
    gluing = join(shape, width, height, surface)
    partner = gluing.seam_partners()
    lines = gluing.seam_lines
    assert gluing.seams.shape == partner.shape == lines.shape
    open_lines = {
        "plane": {surfaces.LEFT, surfaces.RIGHT, surfaces.TOP, surfaces.BOTTOM},
        "cylinder": {surfaces.TOP, surfaces.BOTTOM},
        "mobius": {surfaces.TOP, surfaces.BOTTOM},
    }.get(surface, set())
    assert set(lines[partner < 0].tolist()) == open_lines
    met = np.flatnonzero(partner >= 0)
    assert np.array_equal(partner[partner[met]], met)
    assert set(lines.tolist()) == (
        set(range(2 * surfaces.LINES)) if surface == "double-torus" else set(range(4))
    )


def test_which_lines_of_the_sheet_meet():
    left, right, top, bottom = surfaces.LEFT, surfaces.RIGHT, surfaces.TOP, surfaces.BOTTOM
    above, below, second = surfaces.DOOR_ABOVE, surfaces.DOOR_BELOW, surfaces.LINES
    around = {(left, right), (right, left)}
    expected = {
        "cylinder": around,
        "mobius": around,
        "torus": around | {(top, bottom), (bottom, top)},
        "klein": around | {(top, bottom), (bottom, top)},
        "projective": around | {(top, bottom), (bottom, top)},
        "sphere": around | {(top, top), (bottom, bottom)},
        "double-torus": {
            (a + torus, b + torus)
            for torus in (0, second)
            for a, b in around | {(top, bottom), (bottom, top)}
        }
        | {(above, below + second), (below + second, above)}
        | {(below, above + second), (above + second, below)},
    }
    for surface, meeting in expected.items():
        gluing = join("square", 24, 12, surface)
        partner = gluing.seam_partners()
        met = partner >= 0
        lines = gluing.seam_lines
        pairs = zip(lines[met].tolist(), lines[partner[met]].tolist(), strict=True)
        assert set(pairs) == meeting, surface


# --- the grid ------------------------------------------------------------------------------------


def test_a_grid_takes_the_named_surface_or_what_wrap_says():
    life = [Lifeform(1, Rule(birth={3}, survive={2, 3}))]
    assert LatticeGrid(life, "square", 8, 6, True).surface == "torus"
    assert LatticeGrid(life, "square", 8, 6, False).surface == "plane"
    klein = LatticeGrid(life, "square", 8, 6, True, surface="klein")
    assert klein.surface == "klein"
    assert np.array_equal(klein.adjacency, surface_adjacency("square", 8, 6, "klein"))
    named = LatticeGrid(life, "square", 8, 6, True, surface="plane")
    assert np.array_equal(named.adjacency, build_adjacency("square", 8, 6, False))
    twin = clone_grid(klein)
    assert twin.surface == "klein" and twin.adjacency is klein.adjacency


def test_joins_are_shared_and_cannot_be_written_to():
    gluing = join("square", 12, 10, "klein")
    assert join("square", 12, 10, "klein") is gluing
    for array in (gluing.across, gluing.back, gluing.mirrored, gluing.seams, gluing.seam_lines):
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 0
