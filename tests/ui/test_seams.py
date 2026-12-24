"""What is said and drawn of the grid's surface (`ui.seams`): that the words agree with a count of
the surface itself, and the marks with the sides that are really joined."""

import numpy as np
import pygame
import pytest

from latticelife.core import surfaces
from latticelife.core.surfaces import (
    CELLS_ROUND_A_CORNER,
    SURFACES,
    cell_corners,
    join,
    shape_can_make,
    topology,
)
from latticelife.ui import render, seams
from latticelife.ui.seams import SeamRenderer, describe, seam_marks

SHAPES = list(CELLS_ROUND_A_CORNER)
AREA = pygame.Rect(316, 232, 868, 552)
SHEETS = [s for s in SURFACES if s != "hyperbolic"]


def _size(shape, surface):
    """A size every surface can be made at, but for a hexagon Möbius strip's odd width."""
    return (25, 12) if (shape, surface) == ("hexagon", "mobius") else (24, 12)


MADE = [(shape, s) for shape in SHAPES for s in SHEETS if shape_can_make(shape, s)]


# --- the words ------------------------------------------------------------------------------------


def test_labels_and_names_go_both_ways():
    assert [seams.surface_named(seams.surface_label(s)) for s in SURFACES] == list(SURFACES)


@pytest.mark.parametrize("shape, surface", MADE)
def test_the_line_of_text_says_what_counting_finds(shape, surface):
    found = topology(join(shape, *_size(shape, surface), surface))
    text = describe(shape, surface)
    assert text.startswith(seams.surface_label(surface))
    edges = {0: "no edge", 1: "one edge", 2: "two edges"}[found.edges]
    assert f"{edges}, {'two sides' if found.two_sided else 'one side'}" in text
    holes = (2 - found.euler) // 2 if found.two_sided and not found.edges else 0
    assert ("two holes" in text) == (holes == 2)
    if found.curved_corners:
        [(meeting, corners)] = found.curved_corners
        flat = CELLS_ROUND_A_CORNER[shape]
        assert f"curved at {corners} corners where {meeting} cells meet, not {flat}" in text
    else:
        assert "flat everywhere" in text
    assert ("same shade" in text) == (surface != "plane")
    assert "same shade" not in describe(shape, surface, marked=False)


@pytest.mark.parametrize("shape, around", [("square", 5), ("triangle", 7), ("hexagon", 4)])
def test_the_hyperbolic_plane_is_described_by_its_corners(shape, around):
    assert f"{around} cells meet at every corner" in describe(shape, "hyperbolic")


# --- the marks ------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape, surface", MADE)
def test_joined_sides_are_the_same_colour_and_open_ones_grey(shape, surface):
    width, height = _size(shape, surface)
    gluing = join(shape, width, height, surface)
    marks = seam_marks(shape, width, height, surface)
    partner = gluing.seam_partners()
    met = partner >= 0
    assert np.array_equal(marks.joined, met)
    assert np.array_equal(marks.colors[met], marks.colors[partner[met]])
    assert np.all(marks.colors[~met] == seams.EDGE_COLOR)
    # No other side has a joined side's colour, so a colour names one place. (Shades step by
    # less than one in 255 only on sheets far larger than this.)
    if met.any():
        _, times = np.unique(marks.colors[met], axis=0, return_counts=True)
        assert np.all(times == 2)


def test_shades_run_the_same_way_on_a_torus_and_opposite_ways_on_a_klein_bottle():
    def shades(surface, line):
        """Brightness down a side of the sheet."""
        gluing = join("square", 24, 12, surface)
        marks = seam_marks("square", 24, 12, surface)
        here = gluing.seam_lines == line
        down = np.argsort(marks.starts[here, 1] + marks.ends[here, 1])
        return marks.colors[here][down].astype(int).sum(axis=1)

    for surface, same_way in (("torus", True), ("klein", False)):
        left, right = shades(surface, surfaces.LEFT), shades(surface, surfaces.RIGHT)
        assert np.all(np.diff(left) > 0)
        assert np.array_equal(right, left if same_way else left[::-1])
    top = join("square", 24, 12, "sphere").seam_lines == surfaces.TOP
    folded = seam_marks("square", 24, 12, "sphere").colors[top]
    assert np.array_equal(folded, folded[::-1])


@pytest.mark.parametrize("shape, surface", MADE)
def test_curved_corners_are_marked_and_seams_through_the_sheet_told_apart(shape, surface):
    width, height = _size(shape, surface)
    marks = seam_marks(shape, width, height, surface)
    curved = topology(join(shape, width, height, surface)).curved_corners
    # Each is marked wherever on the sheet it is: at least once, and nowhere without one.
    assert len(marks.corners) >= sum(corners for _, corners in curved)
    assert (len(marks.corners) == 0) == (curved == ())
    assert marks.inner.any() == (surface == "double-torus")


def test_the_hyperbolic_plane_has_no_marks():
    assert seam_marks("square", 24, 12, "hyperbolic") is None


@pytest.mark.parametrize("shape", SHAPES)
def test_marks_go_where_the_cells_are_drawn(shape):
    """`GridLayout.points` puts the corners `core.surfaces` gives a cell on the ones it is drawn
    with."""
    layout = render.fit_grid(shape, 24, 12, AREA)
    cells = np.array([0, 1, 23, 24, 25, 130, 287])
    x, y = np.moveaxis(cell_corners(shape, *np.divmod(cells, 24)), -1, 0)
    px, py = layout.points(x, y)
    for i, cell in enumerate(cells.tolist()):
        drawn = sorted(layout.corners(*divmod(cell, 24)))
        placed = sorted(zip(px[i].tolist(), py[i].tolist(), strict=True))
        np.testing.assert_allclose(placed, drawn, atol=1e-6)


@pytest.mark.parametrize("shape, surface", MADE)
def test_the_marks_stay_close_to_the_grid_and_clear_of_its_middle(shape, surface):
    width, height = _size(shape, surface)
    layout = render.fit_grid(shape, width, height, AREA)
    screen = pygame.Surface((1200, 800))
    renderer = SeamRenderer()
    renderer.draw(screen, layout, surface)
    drawn = pygame.surfarray.array3d(screen).any(axis=2)
    assert drawn.any()
    near = layout.rect.inflate(2 * seams.REACH, 2 * seams.REACH)
    outside = drawn.copy()
    outside[near.left : near.right, near.top : near.bottom] = False
    assert not outside.any()
    if surface != "double-torus":
        size = int(layout.cell_size)
        middle = layout.rect.inflate(-4 * size, -4 * size)
        assert not drawn[middle.left : middle.right, middle.top : middle.bottom].any()


def test_the_picture_of_the_marks_is_kept_until_the_layout_or_surface_changes():
    screen = pygame.Surface((1200, 800))
    renderer = SeamRenderer()
    layout = render.fit_grid("square", 24, 12, AREA)
    renderer.draw(screen, layout, "klein")
    first = renderer._image
    renderer.draw(screen, layout, "klein")
    assert renderer._image is first
    renderer.draw(screen, layout, "torus")
    second = renderer._image
    assert second is not first
    renderer.draw(screen, render.fit_grid("square", 12, 12, AREA), "torus")
    assert renderer._image is not second
