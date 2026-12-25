"""Closed surfaces curved like the hyperbolic plane at every corner, with no edge anywhere.

Most of a patch of the hyperbolic plane (`core.hyperbolic`) is at its edge or near it, so what is
measured on one is mostly the edge's doing. Here the same tilings are wrapped up instead of cut
off: 5 squares, 7 triangles or 4 hexagons meet at every corner, every side is joined to another,
and there are only so many cells. Each surface has two sides and is in one piece, with one hole
more for every 10 squares, 28 triangles or 4 hexagons there are (56 triangles: 3 holes, Klein's
quartic).

How one is made. The turns that take the endless tiling to itself (about the middle of a cell,
about a corner, about the middle of a side) can be written as 3 x 3 matrices of whole numbers and
one number more, s = 4 cos(pi / q)^2, where q cells meet at a corner. s obeys an equation with whole
coefficients (`_EQUATION`), so adding and multiplying such numbers gives such numbers again. Now
keep only the remainders on dividing by some whole number, the modulus. That leaves finitely many
matrices, and where two turns have become the same, the places they lead to are one place of the
surface. One matrix stands for each side of each cell:

    the same cell       the p matrices reached from one another by turning about the cell's middle
    across the side     the matrix reached by a half turn about the side's middle

Every corner has its q cells, and nothing is folded or pinched, so long as no turn has been lost:
those about a cell, a corner and a side still take p, q and 2 steps to come round. `_wrap_up`
checks that they do. All of it is whole numbers; nothing is measured or rounded.

Every cell is like every other. A turn of the tiling is a turn of the surface too, and turns take
any side of any cell to any other, so there is no special place, as there is none on a torus.
(They are orientably regular maps of types {4, 5}, {3, 7} and {6, 4}.) One cell is therefore enough
to look at when asking how far out a surface is like the endless plane.

How far that is matters to whoever measures something here, and `plane_like_steps` says it: the
number of steps, from neighbour to neighbour, out to which there are exactly as many cells as on
the endless plane, none of them met twice by different ways round. For that many generations a
cell's state follows from the cells round it exactly as it would on the plane, and what starts in
one cell runs as on the plane. It grows only as the logarithm of the size, and not steadily: more
cells can be fewer steps.

Sizes. A surface like this exists only for certain numbers of cells. `_KNOWN` has one for each
number that a search of every modulus up to 200 found, up to `LARGEST` cells. Those are not all
there are, for there are other ways to make such surfaces than taking remainders. When several
surfaces have the same number of cells, the one listed is the one that is like the plane the
furthest out, counting first the steps that go over corners and then those that go over sides only,
and if that is a draw the one with the more cells within the first number of steps they differ at.
(For 364 triangles the two disagree: another surface is like the plane for 7 steps over sides, one
more than the one listed, but for 2 over corners, one less.)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from latticelife.core import hyperbolic
from latticelife.core.geometries import max_degree
from latticelife.core.hyperbolic import TILINGS

# 4 cos(pi / p)^2 for a cell of p sides: a whole number for all three.
_FOR_SIDES = {3: 1, 4: 2, 6: 3}
# The equation of s = 4 cos(pi / q)^2 when q cells meet at a corner, as its coefficients from that
# of 1 up, without the last, which is 1: s - 2 = 0, s^2 - 3 s + 1 = 0, s^3 - 5 s^2 + 6 s - 1 = 0.
_EQUATION = {4: (-2,), 5: (1, -3), 7: (-1, 6, -5)}

# The largest number of cells in `_KNOWN`'s lists.
LARGEST = 100_000
# Number of cells: (modulus, roots), as `_wrap_up` takes them.
_KNOWN: dict[str, dict[int, tuple[int, tuple[int, ...]]]] = {
    "square": {
        30: (5, (4,)),
        40: (4, ()),
        90: (3, ()),
        330: (11, (5,)),
        900: (6, ()),
        1280: (8, ()),
        1710: (19, (6,)),
        3720: (31, (20,)),
        3750: (5, ()),
        6090: (29, (7,)),
        8610: (41, (8,)),
        14400: (12, ()),
        14700: (7, ()),
        18750: (10, ()),
        19800: (55, (9,)),
        44730: (71, (64,)),
        51330: (59, (27,)),
        56730: (61, (19,)),
        61620: (79, (51,)),
        65610: (9, ()),
        81920: (16, ()),
        88110: (89, (81,)),
    },
    "triangle": {
        56: (7, (4,)),
        168: (2, ()),
        364: (13, (9,)),
        3276: (3, ()),
        4060: (29, (9,)),
        10752: (4, ()),
        11480: (41, (16,)),
        13244: (43, (21,)),
        19208: (7, (4, 4)),
        59640: (71, (6,)),
        61152: (91, (25,)),
        95284: (83, (59,)),
    },
}
# For hexagons s is the whole number 2, so the modulus is all there is to say.
# fmt: off
_HEXAGON_MODULI = {
    12: 3, 20: 5, 32: 4, 56: 7, 128: 8, 144: 6, 220: 11, 324: 9, 364: 13, 480: 10, 576: 12, 720: 15,
    816: 17, 1012: 23, 1024: 16, 1140: 19, 1344: 14, 1920: 20, 2016: 21, 2304: 24, 2500: 25,
    2640: 22, 3888: 18, 4060: 29, 4368: 26, 4960: 31, 5376: 28, 6720: 35, 7680: 40, 7920: 33,
    8192: 32, 8436: 37, 8640: 30, 8648: 47, 8748: 27, 11480: 41, 13104: 39, 13244: 43, 15552: 36,
    18432: 48, 19208: 49, 19440: 45, 19584: 34, 21120: 44, 21504: 56, 24192: 42, 24288: 46,
    24804: 53, 26400: 55, 27360: 38, 29376: 51, 29820: 71, 32412: 73, 34220: 59, 34560: 60,
    34944: 52, 37820: 61, 41040: 57, 43680: 65, 50116: 67, 54432: 63, 60000: 50, 61440: 80,
    62208: 72, 65536: 64, 68400: 95, 72864: 69, 73920: 77, 76048: 97, 78336: 68, 80640: 70,
    82160: 79, 84480: 88, 90000: 75, 95040: 66, 95284: 83, 96768: 84, 97440: 58, 97920: 85,
}
# fmt: on
_KNOWN["hexagon"] = {cells: (modulus, ()) for cells, modulus in _HEXAGON_MODULI.items()}


@dataclass(frozen=True)
class ClosedTiling:
    """Which side of which cell each side is joined to: `core.surfaces.Gluing`'s arrays, no side
    ever mirrored. Cells are numbered outwards from cell 0, by the fewest sides to cross from it,
    and side 0 of every other cell is the one it was first reached through. Read-only."""

    shape: str
    across: np.ndarray  # (cells, sides) int32
    back: np.ndarray  # (cells, sides) int8

    @property
    def n_cells(self) -> int:
        return self.across.shape[0]


def _turns(shape: str, modulus: int, roots: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The turn about a cell's middle from one of its sides to the next, clockwise, and the half
    turn about the middle of a side, as matrices of remainders by `modulus`.

    s is a number that is not whole, so each entry is itself a small square of whole numbers: what
    multiplying by the entry does to 1, s, s^2, ... `roots` can put something simpler in s's place,
    a number for which (s - root) (s - root) ... is 0: with one root, s is just that remainder. It
    has to be one that s's equation allows."""
    p, q = TILINGS[shape]
    equation = [*_EQUATION[q], 1]
    if roots:
        equation = [1]
        for root in roots:  # times (s - root)
            times_s, times_one = [0, *equation], [*equation, 0]
            equation = [a - root * b for a, b in zip(times_s, times_one, strict=True)]
    d = len(equation) - 1
    s = np.eye(d, k=1, dtype=np.int64)
    s[-1] = [-c for c in equation[:-1]]

    # The three mirrors all the tiling's symmetries come from: through a cell's middle and the
    # middle of a side, through its middle and a corner, and along the side. Each changes one
    # coordinate, by these multiples of the three (the 0 in the second stands for -s).
    changes = ((2, -_FOR_SIDES[p], 0), (-1, 2, 0), (0, -1, 2))
    mirrors = []
    for i, change in enumerate(changes):
        mirror = np.eye(3, dtype=np.int64)
        mirror[i] -= change
        mirrors.append(np.kron(mirror, np.eye(d, dtype=np.int64)))
    mirrors[1][d : 2 * d, 2 * d :] += s
    return mirrors[0] @ mirrors[1] % modulus, mirrors[0] @ mirrors[2] % modulus


def _steps_to_come_round(turn: np.ndarray, modulus: int) -> int:
    still = np.eye(len(turn), dtype=np.int64)
    turned, steps = turn, 1
    while not np.array_equal(turned, still):
        turned, steps = turned @ turn % modulus, steps + 1
    return steps


def _names(matrices: np.ndarray) -> np.ndarray:
    """Matrices of numbers from 0 to 255 as strings of bytes, one for each matrix, which numpy can
    sort and look up: two are the same string exactly when they are the same matrix."""
    size = matrices.shape[-1] ** 2
    flat = matrices.reshape(*matrices.shape[:-2], size).astype(np.uint8, order="C")
    return flat.view(f"S{size}")[..., 0]


def _wrap_up(
    shape: str, modulus: int, roots: tuple[int, ...] = (), at_most: int = LARGEST
) -> ClosedTiling | None:
    """The surface left by keeping only remainders by `modulus`, at most 256 (see the module
    docstring, and `_turns` for `roots`). None when a turn is lost, so that there is no surface,
    or when it would have more than `at_most` cells."""
    p, q = TILINGS[shape]
    turn, over = _turns(shape, modulus, roots)
    about_corner = np.linalg.matrix_power(turn, p - 1) @ over % modulus
    for motion, steps in ((turn, p), (about_corner, q), (over, 2)):
        if _steps_to_come_round(motion, modulus) != steps:
            return None
    # From side 0 of a cell to each of its sides, and to the side across each.
    to_side = np.stack([np.linalg.matrix_power(turn, k) % modulus for k in range(p)])
    to_beyond = to_side @ over % modulus

    # Layer by layer from the first cell. A cell is kept as the matrix of its side 0, and known by
    # the name that sorts first among those of all its sides.
    layer = np.eye(len(turn), dtype=np.int64)[None]
    layers = [layer]
    known = [np.sort(_names(layer[:, None] @ to_side % modulus), axis=1)[:, 0]]
    count = 1
    while len(layer):
        beyond = (layer[:, None] @ to_beyond % modulus).reshape(-1, *turn.shape)
        cells = np.sort(_names(beyond[:, None] @ to_side % modulus), axis=1)[:, 0]
        first = np.sort(np.unique(cells, return_index=True)[1])  # each once, in the order reached
        # A cell across a side is in this layer, in the one before it or in the next.
        first = first[~np.isin(cells[first], np.concatenate(known[-2:]))]
        layer = beyond[first]
        layers.append(layer)
        known.append(cells[first])
        count += len(layer)
        if count > at_most:
            return None

    side_zero = np.concatenate(layers)[:, None]
    here = _names(side_zero @ to_side % modulus).reshape(-1)
    there = _names(side_zero @ to_beyond % modulus).reshape(-1)
    order = np.argsort(here)
    across, back = np.divmod(order[np.searchsorted(here, there, sorter=order)], p)
    tiling = ClosedTiling(
        shape, across.reshape(-1, p).astype(np.int32), back.reshape(-1, p).astype(np.int8)
    )
    tiling.across.setflags(write=False)
    tiling.back.setflags(write=False)
    return tiling


def closed_sizes(
    shape: str, triangle_mode: str = "edge+vertex", at_most: int = LARGEST
) -> tuple[int, ...]:
    """The numbers of cells of `shape` there is a closed hyperbolic surface with, in increasing
    order, up to `at_most`; none is known here with more than `LARGEST`. On every one of them no
    two cells meet in two separate places and none meets itself, so that each cell has all the
    neighbours it would have on the plane, whichever neighbourhood `triangle_mode` gives
    triangles: 56 triangles are already enough for the 15 of edge+vertex."""
    max_degree(shape, triangle_mode)  # unknown shape / triangle mode -> ValueError
    return tuple(cells for cells in sorted(_KNOWN[shape.lower()]) if cells <= at_most)


def validate_size(shape: str, cells: int, triangle_mode: str = "edge+vertex") -> None:
    """Raise ValueError, naming the nearest numbers there are, if no closed hyperbolic surface with
    `cells` cells of `shape` is known here."""
    sizes = closed_sizes(shape, triangle_mode)
    if cells in sizes:
        return
    below = max((size for size in sizes if size < cells), default=None)
    above = min((size for size in sizes if size > cells), default=None)
    if below is None or above is None:
        nearest = f"The nearest there is here is {above if below is None else below}"
    else:
        nearest = f"The nearest there are here are {below} and {above}"
    around = TILINGS[shape.lower()][1]
    raise ValueError(
        f"{cells} {shape.lower()}s cannot be joined into a closed hyperbolic surface: {around} at "
        f"every corner only close up for certain numbers of cells. {nearest}; width times height "
        "has to come to one of these."
    )


@lru_cache(maxsize=4)
def closed_tiling(shape: str, cells: int) -> ClosedTiling:
    """The closed hyperbolic surface with `cells` cells of `shape`. Raises ValueError for a number
    `validate_size` rejects."""
    shape = shape.lower()
    validate_size(shape, cells)
    modulus, roots = _KNOWN[shape][cells]
    tiling = _wrap_up(shape, modulus, roots)
    if tiling is None or tiling.n_cells != cells:
        raise RuntimeError(f"the list of closed hyperbolic surfaces is wrong at {cells} {shape}s")
    return tiling


def _touched(tiling: ClosedTiling | hyperbolic.Patch, corners: bool) -> np.ndarray:
    """The cells each cell touches at a side, and with `corners` at a corner, as a row with one
    entry for each place: -1 where a patch ends, and the same cell twice if it is met in two."""
    if not corners:
        return tiling.across
    p, q = TILINGS[tiling.shape]
    # Across side k, then on round the corner that side starts at. The last cell there is the
    # one across the side before k, which has an entry of its own.
    cell, side = tiling.across, tiling.back
    met = [cell]
    for _ in range(q - 3):
        following = (side + 1) % p
        cell, side = (
            np.where(cell >= 0, tiling.across[cell, following], -1),
            tiling.back[cell, following],
        )
        met.append(cell)
    return np.concatenate(met, axis=1)


def _ball_sizes(touched: np.ndarray, start: int = 0) -> list[int]:
    """How many cells are within 0, 1, 2, ... steps of `start`, a step going to any cell touched:
    until there are no more cells, or for a patch while no cell at its edge has been passed."""
    seen = np.zeros(len(touched), dtype=bool)
    seen[start] = True
    layer = np.array([start])
    sizes = [1]
    while True:
        near = touched[layer]
        if (near < 0).any():
            return sizes
        near = np.unique(near)
        layer = near[~seen[near]]
        if not layer.size:
            return sizes
        seen[layer] = True
        sizes.append(sizes[-1] + layer.size)


def _like_the_plane(tiling: ClosedTiling, corners: bool) -> int:
    """`plane_like_steps` for any closed tiling, with or without steps over corners."""
    here = _ball_sizes(_touched(tiling, corners))
    patch = 1000
    while True:
        plane = _ball_sizes(_touched(hyperbolic.grow(tiling.shape, patch), corners))
        for steps, (ours, theirs) in enumerate(zip(here, plane, strict=False)):
            if ours != theirs:
                return steps - 1
        patch *= 4  # the patch's edge came first: compare with a wider one


@lru_cache(maxsize=256)
def plane_like_steps(shape: str, cells: int, triangle_mode: str = "edge+vertex") -> int:
    """The number of steps out to which the closed hyperbolic surface with `cells` cells of `shape`
    is a copy of the hyperbolic plane: round any of its cells there are exactly as many cells
    within 1, 2, ... that many steps as on the endless plane, and fewer within one step more. A
    step goes from a cell to any of its neighbours, over corners too where the lattice and
    `triangle_mode` make those neighbours. Raises ValueError for a number `validate_size`
    rejects."""
    shape = shape.lower()
    corners = max_degree(shape, triangle_mode) > TILINGS[shape][0]
    return _like_the_plane(closed_tiling(shape, cells), corners)
