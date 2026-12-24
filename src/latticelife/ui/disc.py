"""Where a hyperbolic patch is drawn in the 2D view: the Poincare disc, with the middle cell in the
middle. Angles are true and every side is part of a circle, but distances shrink towards the rim,
which is infinitely far away: the cells there are as large as the middle one, only drawn smaller.

`DiscLayout` stands in for `render.GridLayout`: the renderer and the click picking ask it the same
questions, and it answers both with one lookup (`core.hyperbolic.cells_at`), so a click always
lands on the cell drawn under the pointer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pygame

from latticelife.core import hyperbolic


@lru_cache(maxsize=4)
def _patch_radius(shape: str, n: int) -> float:
    """How far from the middle of the disc the patch reaches."""
    patch = hyperbolic.grow(shape, n)
    corners = np.array(hyperbolic.tile(shape).corners)
    return float(np.abs(patch.place(np.arange(n), corners)).max())


@dataclass(frozen=True)
class DiscLayout:
    """A patch of `width` x `height` cells drawn `diameter` px across, with (left, top) the
    corner of the square round it. A small patch is enlarged to fill the circle."""

    shape: str
    width: int
    height: int
    diameter: int
    left: int
    top: int

    # The picture is sampled this many times a pixel each way and averaged down, so that the
    # cells too small to see near the rim blend instead of flickering in and out.
    samples = 2
    # A cell covering fewer samples than this has no outline: it would be all outline.
    min_outlined = 150

    @property
    def patch(self) -> hyperbolic.Patch:
        return hyperbolic.grow(self.shape, self.width * self.height)

    @property
    def pixel_size(self) -> tuple[int, int]:
        return self.diameter, self.diameter

    @property
    def rect(self) -> pygame.Rect:
        return pygame.Rect((self.left, self.top), self.pixel_size)

    @property
    def _scale(self) -> float:
        """Pixels per unit of the disc."""
        return self.diameter / 2 / _patch_radius(self.shape, self.width * self.height)

    def cells_at(self, fx, fy) -> np.ndarray:
        """The cell containing each point (fx, fy), in px from the layout's top-left corner, or
        -1 where there is none."""
        x = np.asarray(fx, dtype=np.float64) - self.diameter / 2
        y = np.asarray(fy, dtype=np.float64) - self.diameter / 2
        return hyperbolic.cells_at(self.patch, (x + 1j * y) / self._scale)

    def cell_at(self, x: float, y: float) -> int | None:
        """The cell drawn at window pixel (x, y), or None where no cell is."""
        i, j = math.floor(x) - self.left, math.floor(y) - self.top
        index = int(self.cells_at(np.array([i + 0.5]), np.array([j + 0.5]))[0])
        return index if index >= 0 else None

    def cell_center(self, row: int, col: int) -> tuple[float, float]:
        """Where the middle of cell `row * width + col` is drawn, in window pixels."""
        z = self.patch.place(np.array([row * self.width + col]), np.array([0j]))[0, 0]
        middle = self.diameter / 2
        return self.left + middle + z.real * self._scale, self.top + middle + z.imag * self._scale


def fit_disc(shape: str, width: int, height: int, area: pygame.Rect) -> DiscLayout:
    """The largest disc in `area`, at its top-left corner as a sheet would be."""
    diameter = max(1, min(area.width, area.height))
    return DiscLayout(shape, width, height, diameter, area.x, area.y)
