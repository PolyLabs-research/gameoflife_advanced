"""Grid -> surface mapping (§6.14) in numpy: cell colours (F37), which cell each surface point
shows, its orientation (F35) and its neighbours, and the meshes. No GL context needed."""

import numpy as np
import pytest

from latticelife.core import surfaces
from latticelife.core.lattice import LatticeGrid
from latticelife.core.lifeform import Lifeform
from latticelife.core.rules import Rule
from latticelife.core.surfaces import surface_adjacency
from latticelife.ui import render
from latticelife.ui.torus import shapes
from latticelife.ui.torus.geometry import generate_torus_mesh
from latticelife.ui.torus.texture_mapper import (
    Block,
    block_links,
    block_window,
    cell_colors,
    lattice_cell,
    lattice_point,
    sheet_blocks,
    surface_cells,
)

CONWAY = Rule(birth={3}, survive={2, 3})
# (shape, width, height) that tile when wrapped.
WRAPPED_SIZES = [("square", 7, 5), ("hexagon", 8, 5), ("triangle", 8, 6)]
# Bounded grids may have any size; odd ones have no period that keeps hex column or triangle
# up/down parity, so a cell drawn a grid width or height away from its place loses its shape.
BOUNDED_SIZES = [
    ("square", 7, 5),
    ("hexagon", 7, 5),
    ("hexagon", 9, 6),
    ("hexagon", 8, 5),
    ("triangle", 7, 6),
    ("triangle", 8, 5),
    ("triangle", 7, 5),
]
TORUS_AND_PLANE = [(*size, "torus") for size in WRAPPED_SIZES]
TORUS_AND_PLANE += [(*size, "plane") for size in BOUNDED_SIZES]
# The other surfaces drawn in one piece, with sizes of each parity they can be made at.
OTHERS = [
    ("square", 7, 5, "cylinder"),
    ("hexagon", 8, 5, "cylinder"),
    ("triangle", 8, 5, "cylinder"),
    ("square", 8, 5, "mobius"),
    ("hexagon", 7, 6, "mobius"),
    ("triangle", 7, 5, "mobius"),
    ("triangle", 8, 6, "mobius"),
    ("square", 7, 6, "klein"),
    ("hexagon", 7, 5, "klein"),
    ("hexagon", 8, 5, "klein"),
    ("triangle", 8, 6, "klein"),
    ("square", 8, 5, "sphere"),
    ("triangle", 12, 6, "sphere"),
    ("triangle", 12, 7, "sphere"),
    ("square", 7, 6, "projective"),
    ("triangle", 8, 6, "projective"),
]
ALL_SIZES = TORUS_AND_PLANE + OTHERS
OPEN = ("plane", "cylinder", "mobius")


def _lifeforms(n: int) -> list[Lifeform]:
    return [Lifeform(id=i, rule=CONWAY) for i in range(1, n + 1)]


def test_cell_colors_use_the_grids_static_threshold_like_the_2d_view():
    """F37: the torus folded alive/static with a hard-coded threshold of 10."""
    lifeforms = _lifeforms(1)
    grid = LatticeGrid(lifeforms, "square", 4, 1, False, static_threshold=50)
    grid.occupancy[:] = 1
    grid.lifespans[:] = [5, 20, 40, 60]
    palette = render.build_palette(lifeforms)

    colors = cell_colors(grid, palette)

    expected = palette[render.occupancy_state(grid, palette)].reshape(1, 4, 3)
    np.testing.assert_array_equal(colors, expected)
    alive, static = palette[1], palette[2]
    np.testing.assert_array_equal(colors[0], [alive, alive, alive, static])


def test_cell_colors_are_laid_out_row_by_row():
    lifeforms = _lifeforms(2)
    grid = LatticeGrid(lifeforms, "hexagon", 4, 3, True)
    grid.occupancy[grid.width * 2 + 1] = 2  # row 2, column 1
    palette = render.build_palette(lifeforms)
    colors = cell_colors(grid, palette)
    assert colors.shape == (3, 4, 3)
    np.testing.assert_array_equal(colors[2, 1], palette[2])
    assert (colors.reshape(-1, 3) == palette[0]).all(axis=1).sum() == grid.n_cells - 1


def _random_points(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-6, 30, n), rng.uniform(-6, 30, n)


def test_hexagon_lookup_matches_the_2d_picking():
    xs, ys = _random_points()
    rows, cols = lattice_cell("hexagon", xs, ys)
    expected = [render._hex_at(x, y, 1.0) for x, y in zip(xs, ys, strict=True)]
    assert list(zip(rows.tolist(), cols.tolist(), strict=True)) == expected


def test_triangle_lookup_matches_the_2d_picking():
    # Lattice x is in half cells and y in rows; a 2D triangle of size 2 has those units as px
    # across and sqrt(3) px down.
    xs, ys = _random_points()
    rows, cols = lattice_cell("triangle", xs, ys)
    expected = [render._triangle_at(x, y * np.sqrt(3), 2.0) for x, y in zip(xs, ys, strict=True)]
    assert list(zip(rows.tolist(), cols.tolist(), strict=True)) == expected


def _surface_samples(shape, width, height, surface, n=900):
    """Flat cell index (-1 for none) at the centres of an n x n grid of surface points; sample
    [i, j] is at u = (j + 0.5) / n, v = (i + 0.5) / n."""
    centres = (np.arange(n) + 0.5) / n
    u, v = np.meshgrid(centres, centres)
    rows, cols = surface_cells(shape, width, height, surface, u, v)
    return np.where(rows >= 0, rows * width + cols, -1)


def _touching(cells: np.ndarray, surface: str) -> set[tuple[int, int]]:
    """Pairs of different cells shown in neighbouring samples. Across the seams only on a torus,
    whose opposite edges meet there the same way round."""
    pairs = set()
    for axis in (0, 1):
        a, b = cells, np.roll(cells, -1, axis=axis)
        if surface != "torus":
            a, b = (a[:-1], b[:-1]) if axis == 0 else (a[:, :-1], b[:, :-1])
        shown = (a != b) & (a >= 0) & (b >= 0)
        low, high = np.minimum(a, b)[shown], np.maximum(a, b)[shown]
        pairs |= set(zip(low.tolist(), high.tolist(), strict=True))
    return pairs


def _pairs(adjacency: np.ndarray) -> set[tuple[int, int]]:
    """Every neighbour pair of an adjacency array, smaller cell first."""
    rows = enumerate(adjacency.tolist())
    return {(min(i, j), max(i, j)) for i, row in rows for j in row if j >= 0}


def _square_edge_pairs(width: int, height: int, surface: str) -> set[tuple[int, int]]:
    """Square cells that share an edge (the 4 of the 8 Moore neighbours left, right, up, down)."""
    pairs = set()
    for r in range(height):
        for c in range(width):
            for r2, c2 in ((r, c + 1), (r + 1, c)):
                if surface == "torus":
                    r2, c2 = r2 % height, c2 % width
                elif r2 == height or c2 == width:
                    continue
                i, j = r * width + c, r2 * width + c2
                pairs.add((min(i, j), max(i, j)))
    return pairs


@pytest.mark.parametrize("shape, width, height, surface", ALL_SIZES)
def test_every_cell_appears_on_the_surface(shape, width, height, surface):
    cells = _surface_samples(shape, width, height, surface, n=400)
    assert set(cells.ravel().tolist()) - {-1} == set(range(width * height))
    if surface not in OPEN:  # a surface with no edge is covered with cells all over
        assert cells.min() >= 0


@pytest.mark.parametrize("shape, width, height, surface", ALL_SIZES)
def test_cells_touch_on_the_surface_only_where_they_are_neighbours(shape, width, height, surface):
    """The 3D view folded lattice cells onto the grid modulo its width and height from the grid's
    middle, so on a bounded hexagon grid of odd width half the columns had their half-cell
    shift inverted (triangles of odd width or height: up and down swapped), and the surface
    showed cells side by side that are not neighbours, and real neighbours apart."""
    cells = _surface_samples(shape, width, height, surface)
    touching = _touching(cells, surface)
    assert touching <= _pairs(surface_adjacency(shape, width, height, surface))
    if surface not in ("torus", "plane"):
        return  # pairs across the seams are not in `touching`; the shapes' closing is tested below
    # ... and every pair that shares an edge in the grid shares one on the surface.
    if shape == "square":
        edge_pairs = _square_edge_pairs(width, height, surface)
    else:
        edge_pairs = _pairs(surface_adjacency(shape, width, height, surface, "edge"))
    assert edge_pairs <= touching


@pytest.mark.parametrize("shape, width, height", [s for s in BOUNDED_SIZES if s[0] != "square"])
def test_a_bounded_grid_shows_every_cell_whole_with_the_background_beyond(shape, width, height):
    """A bounded grid is drawn like its 2D footprint: no edge cell is cut by a seam (all cells
    cover the same area), and the notches between edge hexagons or triangles show no cell."""
    cells = _surface_samples(shape, width, height, "plane")
    areas = np.bincount(cells[cells >= 0], minlength=width * height)
    assert areas.max() / areas.min() < 1.03
    assert 0.05 < (cells < 0).mean() < 0.2


@pytest.mark.parametrize("shape, width, height", WRAPPED_SIZES)
def test_a_wrapped_grid_meets_itself_at_the_seams(shape, width, height):
    """Past an edge are the cells of the opposite one."""
    [sheet] = sheet_blocks(shape, width, height, "torus")
    links = block_links(shape, width, height, "torus", sheet)
    rows, cols = np.nonzero(links[..., 0] >= 0)
    np.testing.assert_array_equal(links[rows, cols, 0], (cols - 1) % width)
    np.testing.assert_array_equal(links[rows, cols, 1], (rows - 1) % height)
    beyond = (rows == 0) | (rows == height + 1) | (cols == 0) | (cols == width + 1)
    # All of the places past the left and right edges, and those a level edge or more touches.
    assert beyond.sum() >= 2 * height + 2 * (width // 2 if shape == "triangle" else width)


@pytest.mark.parametrize("shape, width, height, surface", ALL_SIZES)
def test_surface_orientation_matches_the_2d_view(shape, width, height, surface):
    """F35: on the outer wall facing the camera (u = 0.5, v rising up the wall from 0.5), rows
    must run downward and columns to the right, as in 2D; the torus showed the grid mirrored."""
    [sheet] = sheet_blocks(shape, width, height, surface)
    v = np.linspace(0.2, 0.8, 61)
    rows_up_the_wall = lattice_point(shape, sheet, surface, np.full_like(v, 0.5), v)[1]
    assert np.all(np.diff(rows_up_the_wall) < 0)  # higher on screen = earlier row
    u = np.linspace(0.2, 0.8, 61)
    cols_rightwards = lattice_point(shape, sheet, surface, u, np.full_like(u, 0.5))[0]
    assert np.all(np.diff(cols_rightwards) > 0)


@pytest.mark.parametrize(
    "shape, width, height, surface, middle",
    [
        ("square", 10, 8, "torus", (4, 5)),
        ("square", 10, 8, "plane", (4, 5)),
        ("hexagon", 7, 5, "plane", (2, 3)),
        ("hexagon", 9, 5, "plane", (2, 4)),
        ("triangle", 7, 5, "plane", (2, 3)),
    ],
)
def test_the_middle_of_the_grid_faces_the_camera(shape, width, height, surface, middle):
    rows, cols = surface_cells(shape, width, height, surface, 0.501, 0.499)
    assert (int(rows), int(cols)) == middle


def test_mesh_lies_on_the_torus_with_unit_normals_and_uv_in_range():
    R, r = 1.0, 0.4
    vertices, indices = generate_torus_mesh(R, r, 16, 8)
    assert len(vertices) == 17 * 9
    assert indices.dtype == np.uint32 and len(indices) == 16 * 8 * 6
    assert indices.max() < len(vertices)
    pos = vertices["in_position"].astype(np.float64)
    ring = np.hypot(pos[:, 0], pos[:, 1]) - R
    np.testing.assert_allclose(ring**2 + pos[:, 2] ** 2, r**2, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(vertices["in_normal"], axis=1), 1.0, atol=1e-6)
    uv = vertices["in_uv"]
    assert uv.min() == 0.0 and uv.max() == 1.0


def test_v_rises_up_the_camera_facing_outer_wall():
    """The orientation contract `lattice_point` relies on: at theta = 0 (u = 0.5, the side a
    camera at azimuth 0 sees), v increases with height on the outer wall (cos phi > 0)."""
    vertices, _ = generate_torus_mesh(1.0, 0.4, 16, 32)
    front = (vertices["in_uv"][:, 0] == 0.5) & (vertices["in_normal"][:, 0] > 0.1)
    v = vertices["in_uv"][front, 1]
    z = vertices["in_position"][front, 2]
    wall = (v >= 0.5) & (v < 0.75)  # from the outer equator up to the top of the tube
    assert wall.sum() > 4
    assert np.all(np.diff(z[wall][np.argsort(v[wall])]) > 0)
    middle = (vertices["in_uv"] == 0.5).all(axis=1)  # the middle of the grid: facing +x
    np.testing.assert_allclose(vertices["in_position"][middle], [[1.4, 0.0, 0.0]], atol=1e-6)


def test_the_mesh_seams_are_at_the_back_of_the_ring_and_on_the_inner_equator():
    """Where uv starts over (u = 0 / 1, v = 0 / 1) is where the shader puts the grid's edges, so
    those must be the places a camera at azimuth 0 sees least of: the far side of the ring, and
    the inside of the tube."""
    R, r = 1.0, 0.4
    vertices, _ = generate_torus_mesh(R, r, 16, 8)
    pos = vertices["in_position"].astype(np.float64)
    u, v = vertices["in_uv"][:, 0], vertices["in_uv"][:, 1]
    at_u_seam = (u == 0) | (u == 1)
    np.testing.assert_allclose(pos[at_u_seam, 1], 0.0, atol=1e-6)
    assert np.all(pos[at_u_seam, 0] < 0)  # theta = pi: the back of the ring
    at_v_seam = (v == 0) | (v == 1)
    np.testing.assert_allclose(np.hypot(pos[at_v_seam, 0], pos[at_v_seam, 1]), R - r, atol=1e-6)
    np.testing.assert_allclose(pos[at_v_seam, 2], 0.0, atol=1e-6)  # phi = pi: inner equator


# --- the shapes in space -------------------------------------------------------------------------


def _whole_numbers(shape, x, y):
    """A lattice point in the coordinates the motions of `core.surfaces` are written in."""
    if shape == "hexagon":
        return 2 * x, y * 2 / np.sqrt(3)
    return (x, y + 0.5) if shape == "triangle" else (x, y)


@pytest.mark.parametrize("shape, width, height, surface", [s for s in OTHERS])
def test_a_shape_closes_up_exactly_where_the_sheet_is_joined(shape, width, height, surface):
    """Each point of the sheet's edge that a joining motion takes to another point of the edge is
    at the same place in space as that point, and every point of a joined edge has one. On
    hexagons and triangles the sheet is mirrored or folded a little off its middle, and the shapes
    were torn by up to half a cell there until the window they show was moved along with it."""
    [sheet] = sheet_blocks(shape, width, height, surface)
    place = shapes.shape_of(shape, width, height, surface, sheet)
    (x0, y0), (across, down) = block_window(shape, sheet, surface)
    left, top = _whole_numbers(shape, x0, y0)
    right, bottom = _whole_numbers(shape, x0 + across, y0 + down)
    along = np.linspace(0.013, 0.987, 41)
    edges = [(0 * along, along), (0 * along + 1, along)]
    if surface not in OPEN:
        edges += [(along, 0 * along), (along, 0 * along + 1)]
    motions = surfaces._words(surfaces._generators(surface, shape, width, height))
    for u, v in edges:
        x, y = left + u * (right - left), top + (1 - v) * (bottom - top)
        met = np.zeros(u.size, dtype=bool)
        for motion in motions:
            image_u = (motion.sx * x + motion.tx - left) / (right - left)
            image_v = 1 - (motion.sy * y + motion.ty - top) / (bottom - top)
            here = np.abs(np.maximum(np.abs(image_u - 0.5), np.abs(image_v - 0.5)) - 0.5) < 1e-9
            image = place(np.clip(image_u, 0, 1), np.clip(image_v, 0, 1))
            np.testing.assert_allclose(image[here], place(u, v)[here], atol=1e-9)
            met |= here
        assert met.all()


@pytest.mark.parametrize(
    "shape, width, height",
    [("square", 24, 12), ("square", 25, 11), ("hexagon", 26, 12), ("triangle", 28, 12)],
)
def test_the_double_torus_closes_up_and_its_doors_lips_meet(shape, width, height):
    """Its four blocks: each meets itself round its ring, the ones above and below meet at the top
    and bottom of the sheet and along the line of the door, and within the door each upper lip
    meets the other ring's lower lip, on one oval halfway between the rings."""
    blocks = sheet_blocks(shape, width, height, "double-torus")
    assert sum(block.cols * block.rows for block in blocks) == width * height
    first_above, first_below, second_above, second_below = (
        shapes.shape_of(shape, width, height, "double-torus", block) for block in blocks
    )
    along = np.linspace(0, 1, 401)
    door = surfaces.double_torus_door(shape, width, height)
    middle = door.column + door.length / 2 + shapes._DOOR_SHIFT[shape]
    for torus, (above, below) in enumerate(
        ((first_above, first_below), (second_above, second_below))
    ):
        for place in (above, below):
            np.testing.assert_allclose(
                place(0 * along, along), place(0 * along + 1, along), atol=1e-9
            )
        np.testing.assert_allclose(above(along, 0 * along + 1), below(along, 0 * along), atol=1e-9)
        columns = along * blocks[2 * torus].cols
        beyond = np.abs(columns - middle) >= door.length / 2
        assert 0.4 < beyond.mean() < 0.9
        upper, lower = above(along, 0 * along), below(along, 0 * along + 1)
        np.testing.assert_allclose(upper[beyond], lower[beyond], atol=1e-9)
        # The lips are apart, the upper one higher (the second ring is turned half round).
        part = (upper - lower)[~beyond][5:-5, 2]
        assert np.all(part > 0.05) if torus == 0 else np.all(part < -0.05)
    in_door = middle + (along - 0.5) * door.length
    for one, other, lip in ((first_above, second_below, 0), (first_below, second_above, 1)):
        here = one(in_door / door.split, 0 * along + lip)
        there = other(in_door / (width - door.split), 0 * along + 1 - lip)
        # (To 1e-6: at the very ends of the slit a rounding error is felt as its square root.)
        np.testing.assert_allclose(here, there, atol=1e-6)
        np.testing.assert_allclose(here[:, 1], 0, atol=1e-6)


@pytest.mark.parametrize("surface", [s for s in surfaces.SURFACES if s != "hyperbolic"])
def test_every_mesh_is_whole_and_fits_the_view(surface):
    width, height = 28, 12
    reach = 0.0
    for block in sheet_blocks("square", width, height, surface):
        vertices, indices = shapes.surface_mesh("square", width, height, surface, block)
        assert indices.dtype == np.uint32 and indices.size % 3 == 0
        assert indices.max() < len(vertices)
        position, normal = vertices["in_position"], vertices["in_normal"]
        assert np.isfinite(position).all()
        np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1.0, atol=1e-5)
        uv = vertices["in_uv"]
        assert uv.min() == 0.0 and uv.max() == 1.0
        reach = max(reach, float(np.linalg.norm(position, axis=1).max()))
    # As large as the torus, which the camera's default distance shows whole.
    assert 0.9 * shapes.REACH < reach <= shapes.REACH + 1e-5


def test_the_flat_plane_and_the_cylinder_are_drawn_to_scale():
    """On these two every cell really can be the same size: sides that are one unit on the sheet
    are the same length in space, whichever way they run."""
    for surface in ("plane", "cylinder"):
        for shape, size in (("square", (30, 20)), ("hexagon", (30, 20)), ("triangle", (30, 20))):
            sheet = Block(0, 0, *size)
            place = shapes.shape_of(shape, *size, surface, sheet)
            _, (across, down) = block_window(shape, sheet, surface)
            unit_across, unit_down = shapes._TRUE_UNITS[shape]
            u, v = 0.31, 0.44
            du, dv = 1e-4 / (across * unit_across), 1e-4 / (down * unit_down)
            sideways = np.linalg.norm(place(u + du, v) - place(u, v))
            upwards = np.linalg.norm(place(u, v + dv) - place(u, v))
            assert sideways == pytest.approx(upwards, rel=1e-6)


def test_the_hyperbolic_plane_has_no_shape():
    with pytest.raises(ValueError, match="hyperbolic surface has no shape in space"):
        shapes.surface_mesh("square", 8, 6, "hyperbolic", Block(0, 0, 8, 6))
