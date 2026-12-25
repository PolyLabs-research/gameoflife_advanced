"""A round patch of the hyperbolic plane, tiled by the same unit cells.

On a flat sheet 4 squares meet at every corner, 6 triangles or 3 hexagons. Let one more meet at
each (5 squares, 7 triangles, 4 hexagons) and the cells no longer lie flat: they tile the
hyperbolic plane, the plane that is curved the same negative amount everywhere. All its cells are
alike, the same size and with the same neighbourhood; only a flat picture of it has to draw the
far ones smaller. The number of cells within a distance grows exponentially with it, so in any
patch, however large, a good part of the cells are at the edge. (`core.closed_hyperbolic` has the
same tilings with no edge.)

`grow(shape, n)` gives the n cells nearest the middle cell, numbered outwards from it, joined
side to side (`across`, `back`: `core.surfaces.Gluing`'s arrays, no side ever mirrored).

Which cell is which is settled in whole numbers. The next cell out is laid against a side of the
patch, and then joined to every other cell it touches by walking round each of its corners: where
all the other cells of a corner are already there, the last of them lies against the new cell. No
two positions are ever compared to decide whether two cells are one. Positions are floating-point
numbers, used to say which cell is nearest and where to draw it. Cells equally far out are taken
in the order they were reached, with distances that agree to six figures counting as equal, so
that rounding does not choose between them.

Positions are in the Poincare disc, the unit disc of the complex plane, with y running down as on
the screen. A cell's frame (a, b) places it: a point w of a cell centred on the origin goes to
(a w + b) / (conj(b) w + conj(a)).
"""

from __future__ import annotations

import cmath
import heapq
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# (sides of a cell, cells that meet at each corner)
TILINGS: dict[str, tuple[int, int]] = {"square": (4, 5), "triangle": (3, 7), "hexagon": (6, 4)}
# The direction of corner 0 from the centre of the middle cell, which is drawn as on the flat
# sheet: a square with its corners at the diagonals, a triangle pointing up, a hexagon with a
# corner to the right.
_FIRST_CORNER = {"square": -3 * math.pi / 4, "triangle": -math.pi / 2, "hexagon": 0.0}

Frame = tuple[complex, complex]


@dataclass(frozen=True)
class Tile:
    """The regular cell of a tiling, centred on the origin of the disc."""

    sides: int
    around: int
    inradius: float  # hyperbolic distance from the centre to the middle of a side
    corners: tuple[complex, ...]  # clockwise as drawn; side k runs from corner k to corner k + 1
    # For each side k, the frame of the cell across it, laid so that its side 0 is this one's k.
    beyond: tuple[Frame, ...]


def _after(outer: Frame, inner: Frame) -> Frame:
    """The frame that places by `inner` first and then by `outer`."""
    a, b = outer
    c, d = inner
    return a * c + b * d.conjugate(), a * d + b * c.conjugate()


@lru_cache(maxsize=len(TILINGS))
def tile(shape: str) -> Tile:
    p, q = TILINGS[shape]
    inradius = math.acosh(math.cos(math.pi / q) / math.sin(math.pi / p))
    circumradius = math.acosh(1 / (math.tan(math.pi / p) * math.tan(math.pi / q)))
    first = _FIRST_CORNER[shape]
    reach = math.tanh(circumradius / 2)
    corners = tuple(cmath.rect(reach, first + 2 * math.pi * k / p) for k in range(p))

    def turn(angle: float) -> Frame:
        return cmath.rect(1.0, angle / 2), 0j

    out = (complex(math.cosh(inradius)), complex(math.sinh(inradius)))  # 2 * inradius to the right
    middle = [first + 2 * math.pi * (k + 0.5) / p for k in range(p)]  # towards side k
    beyond = tuple(
        _after(turn(middle[k]), _after(out, turn(math.pi - middle[0]))) for k in range(p)
    )
    return Tile(p, q, inradius, corners, beyond)


@dataclass(frozen=True)
class Patch:
    """The `n` cells nearest the middle one. Arrays are read-only."""

    shape: str
    across: np.ndarray  # (n, sides) int32: the cell across each side, -1 beyond the patch
    back: np.ndarray  # (n, sides) int8: which of that cell's sides it is
    frames: np.ndarray  # (n, 2) complex128: each cell's frame

    @property
    def n_cells(self) -> int:
        return self.across.shape[0]

    def place(self, cells: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Where the points `points` of the middle cell are in each of `cells`, in the disc:
        (cells, points) complex numbers."""
        a, b = self.frames[cells, 0][:, None], self.frames[cells, 1][:, None]
        w = np.asarray(points)[None, :]
        return (a * w + b) / (b.conj() * w + a.conj())


@lru_cache(maxsize=2)
def grow(shape: str, n: int) -> Patch:
    """The patch of the `n` cells nearest the middle cell (see the module docstring)."""
    if n < 1:
        raise ValueError(f"a patch has at least 1 cell (got {n})")
    cell_tile = tile(shape)
    p, q, beyond = cell_tile.sides, cell_tile.around, cell_tile.beyond
    across = [[-1] * p]
    back = [[0] * p]
    frames: list[Frame] = [(1 + 0j, 0j)]
    # Sides of the patch with nothing beyond them, nearest next cell first: (distance, order
    # reached, cell, side, the next cell's frame).
    waiting: list[tuple[float, int, int, int, Frame]] = []
    reached = 0

    def offer(cell: int) -> None:
        nonlocal reached
        for side in range(p):
            if across[cell][side] < 0:
                frame = _after(frames[cell], beyond[side])
                out = abs(frame[1])  # sinh(half the distance from the middle)
                heapq.heappush(waiting, (float(f"{out:.6g}"), reached, cell, side, frame))
                reached += 1

    def join(cell: int, side: int, other: int, other_side: int) -> None:
        across[cell][side], back[cell][side] = other, other_side
        across[other][other_side], back[other][other_side] = cell, side

    offer(0)
    while len(frames) < n:
        _, _, cell, side, frame = heapq.heappop(waiting)
        if across[cell][side] >= 0:  # the cell there was reached from another side first
            continue
        new = len(frames)
        across.append([-1] * p)
        back.append([0] * p)
        frames.append(frame)
        join(new, 0, cell, side)
        for turn in (1, -1):  # round the corner at the end of the last joined side, and on
            last = 0
            while True:
                following = (last + turn) % p
                if across[new][following] >= 0:
                    break
                other, other_side = across[new][last], back[new][last]
                for _ in range(q - 2):
                    step = (other_side - turn) % p
                    other, other_side = across[other][step], back[other][step]
                    if other < 0:
                        break
                if other < 0:  # a gap: the corner is still at the edge of the patch
                    break
                join(new, following, other, (other_side - turn) % p)
                last = following
        offer(new)

    patch = Patch(
        shape,
        np.array(across, dtype=np.int32),
        np.array(back, dtype=np.int8),
        np.array(frames, dtype=np.complex128),
    )
    for array in (patch.across, patch.back, patch.frames):
        array.setflags(write=False)
    return patch


def cells_at(patch: Patch, z: np.ndarray) -> np.ndarray:
    """The cell of `patch` that each point z of the disc lies in, or -1 for none (beyond the
    patch, or outside the disc). A regular tiling's cells are the points nearer their own centre
    than any other, so each point walks from cell to cell, always to the neighbour whose centre
    is nearest it, until its own cell's centre is nearer than any neighbour's."""
    cell_tile = tile(patch.shape)
    p = cell_tile.sides
    z = np.asarray(z, dtype=np.complex128)
    found = np.full(z.shape, -1, dtype=np.int64)
    index = np.flatnonzero(np.abs(z.reshape(-1)) < 1)
    w = z.reshape(-1)[index]  # each point as its current cell sees it
    cell = np.zeros(index.size, dtype=np.int64)
    a = np.array([frame[0] for frame in cell_tile.beyond])
    b = np.array([frame[1] for frame in cell_tile.beyond])
    centres = b / a.conj()
    # sinh^2(half the distance) from w to a point c is |w - c|^2 / ((1 - |w|^2)(1 - |c|^2)); the
    # factor of w is common to all.
    weight = 1 / (1 - np.abs(centres[0]) ** 2)
    # Turning a cell seen across its side 0 so that side t is where side 0 was.
    turns = np.exp(-2j * np.pi * np.arange(p) / p)
    flat = found.reshape(-1)
    while index.size:
        apart = np.abs(w[:, None] - centres) ** 2 * weight
        side = apart.argmin(axis=1)
        inside = np.abs(w) ** 2 <= apart[np.arange(index.size), side] * (1 + 1e-12)
        flat[index[inside]] = cell[inside]
        on = ~inside
        index, w, cell, side = index[on], w[on], cell[on], side[on]
        beyond = patch.across[cell, side]
        here = beyond >= 0
        index, w, cell, side, beyond = index[here], w[here], cell[here], side[here], beyond[here]
        # Undo the step across `side`: w is then as the next cell sees it with its side 0 there.
        w = (a[side].conj() * w - b[side]) / (a[side] - b[side].conj() * w)
        w = w / turns[patch.back[cell, side]]
        cell = beyond.astype(np.int64)
    return found
