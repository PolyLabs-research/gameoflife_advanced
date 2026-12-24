"""The hyperbolic plane in the 2D view (`ui.disc`): drawn and picked by one lookup."""

import numpy as np
import pygame
import pytest

from latticelife.core import hyperbolic
from latticelife.core.lattice import LatticeGrid
from latticelife.core.lifeform import Lifeform
from latticelife.core.rules import Rule
from latticelife.ui import render
from latticelife.ui.disc import DiscLayout

CONWAY = Rule(birth={3}, survive={2, 3})
BACKGROUND = (18, 18, 24)
AREA = pygame.Rect(316, 232, 868, 552)
SHAPES = list(hyperbolic.TILINGS)


def _grid(shape, width, height, n_species=10):
    """Every cell alive, in a colour none of its neighbours has (as near as ten colours allow)."""
    lifeforms = [Lifeform(i, CONWAY) for i in range(1, n_species + 1)]
    grid = LatticeGrid(lifeforms, shape, width, height, True, surface="hyperbolic")
    grid.occupancy[:] = np.arange(grid.n_cells) % n_species + 1
    grid.lifespans[:] = 1
    return grid, render.build_palette(lifeforms)


@pytest.mark.parametrize("shape", SHAPES)
def test_the_disc_fills_the_height_of_the_area_from_its_corner(shape):
    layout = render.fit_grid(shape, 50, 50, AREA, "hyperbolic")
    assert isinstance(layout, DiscLayout)
    assert layout.rect == pygame.Rect(316, 232, 552, 552)
    assert isinstance(render.fit_grid(shape, 50, 50, AREA, "klein"), render.GridLayout)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("size", [(1, 1), (3, 2), (20, 16), (50, 50)])
def test_a_cells_middle_picks_the_cell(shape, size):
    """For every cell at least a few pixels across; the others are too small to click."""
    width, height = size
    layout = render.fit_grid(shape, width, height, AREA, "hyperbolic")
    cells = render.rasterise(layout, 1)
    pixels = np.bincount(cells[cells >= 0], minlength=width * height)
    assert pixels[0] == pixels.max() or width * height < 10
    for index in np.flatnonzero(pixels >= 9).tolist():
        assert layout.cell_at(*layout.cell_center(*divmod(index, width))) == index
    assert layout.cell_at(AREA.left + 1, AREA.top + 1) is None  # outside the circle


@pytest.mark.parametrize("shape", SHAPES)
def test_a_small_patch_is_drawn_as_large_as_a_big_one(shape):
    for size in ((1, 1), (3, 3), (40, 40)):
        layout = render.fit_grid(shape, *size, AREA, "hyperbolic")
        xs, ys = np.nonzero(render.rasterise(layout, 1) >= 0)
        middle = (layout.diameter - 1) / 2
        assert np.hypot(xs - middle, ys - middle).max() > 0.49 * layout.diameter


@pytest.mark.parametrize("shape", SHAPES)
def test_every_drawn_pixel_shows_the_cell_a_click_there_picks(shape):
    """Away from the edges of cells, where the picture blends them."""
    grid, palette = _grid(shape, 20, 16)
    layout = render.fit_grid(shape, 20, 16, AREA, "hyperbolic")
    surface = pygame.Surface((1200, 800))
    surface.fill(BACKGROUND)
    render.GeometricRenderer(BACKGROUND).draw(surface, grid, palette, layout)
    pixels = pygame.surfarray.array3d(surface)

    cells = render.rasterise(layout, 1)
    inner = np.ones(cells.shape, dtype=bool)
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            inner &= np.roll(cells, (dx, dy), axis=(0, 1)) == cells
    inner[:3] = inner[-3:] = inner[:, :3] = inner[:, -3:] = False
    xs, ys = np.nonzero(inner)
    assert xs.size > 0.4 * cells.size
    rng = np.random.default_rng(0)
    seen = set()
    for i in rng.choice(xs.size, 3000, replace=False).tolist():
        x, y = layout.left + int(xs[i]), layout.top + int(ys[i])
        index = layout.cell_at(x, y)
        expected = BACKGROUND if index is None else tuple(palette[grid.occupancy[index]].tolist())
        shown = tuple(int(v) for v in pixels[x, y])
        assert np.abs(np.subtract(shown, expected)).max() <= 1, (x, y, index)
        seen.add(index)
    assert len(seen) > 20


def test_nothing_is_drawn_outside_the_disc_and_changes_repaint():
    grid, palette = _grid("square", 20, 16, n_species=1)
    layout = render.fit_grid("square", 20, 16, AREA, "hyperbolic")
    renderer = render.GeometricRenderer(BACKGROUND)
    surface = pygame.Surface((1200, 800))
    for alive in (1, 0):
        grid.occupancy[0] = alive
        surface.fill((1, 2, 3))
        renderer.draw(surface, grid, palette, layout)
        middle = tuple(int(v) for v in layout.cell_center(0, 0))
        assert tuple(surface.get_at(middle))[:3] == (
            render.ALIVE_COLORS[0] if alive else render.DEAD_CELL_COLOR
        )
        pixels = pygame.surfarray.array3d(surface)
        box = layout.rect
        pixels[box.left : box.right, box.top : box.bottom] = (1, 2, 3)
        assert np.all(pixels == (1, 2, 3))
