"""Showing which surface the grid is on: its name and what it is in a line of text, and in the 2D
view a mark along every side of the sheet that is joined to somewhere else.

Sides that are joined are drawn in the same colour and shade, so a place on one line is the same
place as the like-shaded one on another: on a torus the left and right edges run from dark to
light the same way, on a Klein bottle opposite ways, and each end of the sphere is shaded alike on
both sides of its fold. Each pair of lines has a hue of its own. A side with nothing beyond it is
grey. A dot marks a corner where the surface is curved, wherever on the sheet that corner is.

All of it is read off `core.surfaces.join`, the list the simulation itself is built from, so what
is drawn cannot disagree with what is run. The hyperbolic plane has no sheet and no seams.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pygame

from latticelife.core.hyperbolic import TILINGS
from latticelife.core.surfaces import (
    BOTTOM,
    CELLS_ROUND_A_CORNER,
    LEFT,
    LINES,
    RIGHT,
    SURFACES,
    cell_corners,
    curved_corners,
    join,
)
from latticelife.ui.render import GridLayout

SURFACE_LABELS: dict[str, str] = {
    "plane": "Flat plane",
    "cylinder": "Cylinder",
    "mobius": "Möbius strip",
    "torus": "Torus",
    "klein": "Klein bottle",
    "sphere": "Sphere",
    "projective": "Projective plane",
    "double-torus": "Double torus",
    "hyperbolic": "Hyperbolic plane",
}
if tuple(SURFACE_LABELS) != SURFACES:
    raise RuntimeError("every surface needs a label, in the order they are listed")

# What each surface is, as `core.surfaces.topology` counts it (the tests compare the two).
_KINDS = {
    "plane": "one edge, two sides",
    "cylinder": "two edges, two sides",
    "mobius": "one edge, one side",
    "torus": "no edge, two sides",
    "klein": "no edge, one side",
    "sphere": "no edge, two sides",
    "projective": "no edge, one side",
    "double-torus": "no edge, two sides, two holes",
}
# (how many curved corners, cells that meet there as a multiple of the flat number)
_CURVED = {"sphere": (4, 0.5), "projective": (2, 0.5), "double-torus": (2, 2)}

# Why V cannot show a surface in 3D, for the surfaces it cannot.
NO_SHAPE_IN_SPACE = {
    "hyperbolic": "No 3D view: no smooth surface in space is a true copy of the hyperbolic plane "
    "(Hilbert, 1901)."
}

EDGE_COLOR = (128, 130, 145)
CORNER_COLOR = (255, 255, 255)
CORNER_OUTLINE = (18, 18, 24)
# Dark and light ends of the hue each pair of lines is shaded in: amber, blue, pink, green,
# violet, teal. A single sheet uses the first two or three; a double torus all six.
SEAM_COLORS: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((146, 64, 14), (253, 230, 138)),
    ((30, 64, 175), (186, 230, 253)),
    ((157, 23, 77), (251, 207, 232)),
    ((22, 101, 52), (187, 247, 208)),
    ((91, 33, 182), (221, 214, 254)),
    ((17, 94, 89), (153, 246, 228)),
)
SEAM_WIDTH = 3
EDGE_WIDTH = 1
CORNER_RADIUS = 4
# How far a mark is drawn from the cells it belongs to, in px: outside the sheet, or just inside
# the cell where the seam runs through the sheet and each side of it has its own mark. Together
# with the corner dots it is how far the marks reach beyond the grid.
OUTSET = 3
INSET = 2
REACH = OUTSET + CORNER_RADIUS + 1


def surface_label(surface: str) -> str:
    return SURFACE_LABELS[surface]


def surface_named(label: str) -> str:
    return next(name for name, shown in SURFACE_LABELS.items() if shown == label)


def describe(shape: str, surface: str, marked: bool = True) -> str:
    """The surface in a line of text, for beside the grid. `marked`: the joined sides are marked
    on it (2D), so say what the marks mean."""
    label = SURFACE_LABELS[surface]
    flat = CELLS_ROUND_A_CORNER[shape]
    if surface == "hyperbolic":
        around = TILINGS[shape][1]
        return (
            f"{label}: {around} cells meet at every corner, not {flat}. All are the same size; "
            "the picture shrinks the far ones."
        )
    text = f"{label}: {_KINDS[surface]}, "
    if surface in _CURVED:
        corners, share = _CURVED[surface]
        text += f"curved at {corners} corners where {int(flat * share)} cells meet, not {flat}."
    else:
        text += "flat everywhere."
    if marked and surface != "plane":
        text += " Sides in the same shade are joined."
    return text


@dataclass(frozen=True)
class SeamMarks:
    """What to draw, in the whole-number coordinates of `core.surfaces.cell_corners`. Arrays are
    read-only."""

    starts: np.ndarray  # (n, 2) one end of each marked side
    ends: np.ndarray  # (n, 2) and the other
    centres: np.ndarray  # (n, 2) floats: the middle of the cell whose side it is
    colors: np.ndarray  # (n, 3) uint8
    joined: np.ndarray  # (n,) whether anything lies beyond it
    inner: np.ndarray  # (n,) whether the seam runs through the sheet, not round it
    corners: np.ndarray  # (k, 2) the sheet's points that are curved corners


def _shades(line: np.ndarray, along: np.ndarray, partner: np.ndarray) -> np.ndarray:
    """The colour of each joined side. A side and its partner take theirs from one of the two: the
    one on a left or top line or a door rather than a right or bottom line, and the one nearer
    the line's start when both are on one line. Its line gives the hue, its place along the line
    the shade."""
    far_line = np.isin(line % LINES, (RIGHT, BOTTOM))
    first = np.lexsort((along, line, far_line))
    rank = np.empty(line.size, dtype=np.int64)
    rank[first] = np.arange(line.size)
    lead = np.where(rank <= rank[partner], np.arange(line.size), partner)

    # A line's hue goes by the line it mostly meets, so that where three lines come together at
    # a corner of the sheet the odd side there does not bring in a hue of its own.
    hue_line = np.arange(int(line.max()) + 1)
    for name in np.unique(line):
        meets = np.bincount(line[partner[line == name]]).argmax()
        hue_line[name] = min(name, meets)
    hue = hue_line[line[lead]]

    colors = np.empty((line.size, 3))
    for i, name in enumerate(np.unique(hue)):
        dark, light = np.array(SEAM_COLORS[i % len(SEAM_COLORS)], dtype=float)
        here = hue == name
        place = along[lead[here]]
        span = np.ptp(place)
        share = (place - place.min()) / span if span else np.full(place.size, 0.5)
        colors[here] = dark + share[:, None] * (light - dark)
    return colors


@lru_cache(maxsize=8)
def seam_marks(shape: str, width: int, height: int, surface: str) -> SeamMarks | None:
    """The marks for a sheet of `width` x `height` cells on `surface`; None on the hyperbolic
    plane, which has no sheet."""
    if surface == "hyperbolic":
        return None
    gluing = join(shape, width, height, surface)
    sides = gluing.across.shape[1]
    cells, side = np.divmod(gluing.seams, sides)
    points = cell_corners(shape, *np.divmod(cells, width))
    index = np.arange(cells.size)
    starts, ends = points[index, side], points[index, (side + 1) % sides]
    middle = (starts + ends) / 2
    line = gluing.seam_lines
    partner = gluing.seam_partners()
    joined = partner >= 0
    upright = np.isin(line % LINES, (LEFT, RIGHT))
    colors = np.tile(np.array(EDGE_COLOR, dtype=float), (cells.size, 1))
    if joined.any():
        met = np.flatnonzero(joined)
        renumber = np.cumsum(joined) - 1
        along = np.where(upright, middle[:, 1], middle[:, 0])
        colors[met] = _shades(line[met], along[met], renumber[partner[met]])

    # The outer sides of the sheet are the first torus's left, the last one's right, and every
    # top and bottom; the rest run between cells of the sheet.
    rows, cols = np.divmod(cells, width)
    edge_points = np.concatenate([starts, ends])
    low, high = edge_points.min(axis=0), edge_points.max(axis=0)
    slack = np.array({"square": (0, 0), "hexagon": (2, 1), "triangle": (1, 0)}[shape])
    outer = ((middle <= low + slack) | (middle >= high - slack)).any(axis=1)

    where, corner = np.nonzero(curved_corners(gluing))
    curved = cell_corners(shape, *np.divmod(where, width))[np.arange(where.size), corner]
    marks = SeamMarks(
        starts=starts,
        ends=ends,
        centres=points.mean(axis=1),
        colors=np.rint(colors).astype(np.uint8),
        joined=joined,
        inner=~outer,
        corners=np.unique(curved, axis=0) if curved.size else np.zeros((0, 2), dtype=np.int64),
    )
    for array in vars(marks).values():
        array.setflags(write=False)
    return marks


class SeamRenderer:
    """Draws the marks round (and, on a double torus, across) a grid. They are painted once into
    an image of their own and blitted each frame, until the grid's layout or surface changes."""

    def __init__(self) -> None:
        self._key: tuple | None = None
        self._image: pygame.Surface | None = None

    def draw(self, surface: pygame.Surface, layout: GridLayout, on: str) -> None:
        key = (layout, on)
        if key != self._key:
            self._key = key
            self._image = self._paint(layout, on)
        if self._image is not None:
            surface.blit(self._image, (layout.left - REACH, layout.top - REACH))

    @staticmethod
    def _paint(layout: GridLayout, on: str) -> pygame.Surface | None:
        marks = seam_marks(layout.shape, layout.width, layout.height, on)
        if marks is None:
            return None
        width, height = layout.pixel_size
        image = pygame.Surface((width + 2 * REACH, height + 2 * REACH), pygame.SRCALPHA)
        origin = np.array([layout.left - REACH, layout.top - REACH])

        def on_image(points: np.ndarray) -> np.ndarray:
            return np.stack(layout.points(points[:, 0], points[:, 1]), axis=1) - origin

        starts, ends = on_image(marks.starts), on_image(marks.ends)
        # Outwards from the cell, at right angles to its side.
        along = ends - starts
        across = np.stack([along[:, 1], -along[:, 0]], axis=1)
        across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-9)
        away = (starts + ends) / 2 - on_image(marks.centres)
        across *= np.where((across * away).sum(axis=1) < 0, -1, 1)[:, None]
        shift = across * np.where(marks.inner, -INSET, OUTSET)[:, None]
        for i in range(len(starts)):
            pygame.draw.line(
                image,
                tuple(int(c) for c in marks.colors[i]),
                tuple(starts[i] + shift[i]),
                tuple(ends[i] + shift[i]),
                SEAM_WIDTH if marks.joined[i] else EDGE_WIDTH,
            )
        for x, y in on_image(marks.corners):
            pygame.draw.circle(image, CORNER_OUTLINE, (x, y), CORNER_RADIUS)
            pygame.draw.circle(image, CORNER_COLOR, (x, y), CORNER_RADIUS - 1)
        return image
