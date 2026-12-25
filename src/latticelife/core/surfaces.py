"""Surfaces: how the sheet of cells is joined up, as data.

The sheet is `width` x `height` cells and every cell is one unit: all the same size, none ever
stretched, cut or folded. So a surface is nothing but a list of which side of which cell is
joined to which (`Gluing`), and everything else follows from that list: who a cell's neighbours
are, whether the surface has an edge, whether it has one side or two, and where it is curved.
The update rule (`core.lattice`) never knows which surface it runs on; it is handed an adjacency
array, as for every lattice shape.

    plane         not joined at all: a flat sheet with an edge (the older `wrap = false`)
    cylinder      left joined to right
    mobius        left joined to right upside down: one side, one edge
    torus         left to right and top to bottom (the older `wrap = true`)
    klein         a torus whose left and right are joined upside down: no edge, one side
    sphere        left joined to right, and the top and the bottom each folded shut on
                  themselves, as a pillowcase is: no edge, two sides, no hole
    projective    both pairs joined, each the other way round: no edge, one side
    double-torus  two tori side by side on the sheet, joined through a door: two holes
    hyperbolic    no sheet: a round patch of the plane in which one cell too many meets at every
                  corner (`core.hyperbolic`)

Curvature. Cells that cannot stretch can only curve a surface at a corner, where fewer cells meet
than on a flat sheet (4 squares, 6 triangles or 3 hexagons), or more. The first five surfaces are
flat everywhere, and but for where the sheet ends they are the only flat surfaces there are.
The sphere has four corners where half the usual number meet, the projective plane two, and the
double torus two where twice the usual number do; Gauss and Bonnet's theorem says there must be
some. On the hyperbolic plane every corner is one of them.

One more is for experiments only (`EXPERIMENT_SURFACES`; the app does not offer it, having no way to
draw it):

    closed-hyperbolic  the hyperbolic plane wrapped up so that it has no edge, with many holes
                       (`core.closed_hyperbolic`)

Most cells of a hyperbolic patch are at its edge or near it, so to measure what the curvature does
and not what the edge does takes this one. For both, `width` x `height` is only the number of cells.

Counting. `topology` counts the surface's corners, sides and cells after the joining, its edges,
and whether it has one side. For a surface in one piece those numbers settle which surface it is
(the classification of surfaces), so they are how the tests check that each one is what its name
says, on every lattice and over every size up to a bound.

Neighbours. Two cells are neighbours when they touch: at a side or a corner for squares and
edge+vertex triangles, at a side for hexagons and edge triangles. A neighbour counts once
however many places it touches in, and a cell is never its own neighbour. So a cell at a curved
corner has fewer neighbours than the rest (a square cell at a corner of the sphere has 6), or
more (12 at a corner of the double torus).

Sizes. A size is refused when the joined sides would not meet cell to cell, when a fold would run
through a side instead of between two (a unit cannot be folded), or when the sheet is so small
that two cells meet in two separate places. Hexagons cannot make the sphere or the projective
plane this way: the only points a sheet of them can fold about are the middles of its cells and
of its sides. A closed hyperbolic surface exists only for certain numbers of cells
(`closed_hyperbolic.closed_sizes`).

`plane` and `torus` are built by `core.geometries.build_adjacency`, exactly as before this module
existed. The coordinates here are whole numbers: a corner of a square cell is (column, row); for
triangles x counts half sides and y rows; for hexagons x counts half sides and y half heights,
with cell (0, 0)'s centre at the origin.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from latticelife.core import closed_hyperbolic, hyperbolic
from latticelife.core.geometries import build_adjacency, max_degree, validate_dimensions

SURFACES: tuple[str, ...] = (
    "plane",
    "cylinder",
    "mobius",
    "torus",
    "klein",
    "sphere",
    "projective",
    "double-torus",
    "hyperbolic",
)
# Surfaces everything here takes too, but that the app, the configs and `autorun` do not offer.
EXPERIMENT_SURFACES: tuple[str, ...] = ("closed-hyperbolic",)
# The surfaces that are no sheet: one cell more than on the flat lattice meets at every corner.
_HYPERBOLIC = ("hyperbolic", "closed-hyperbolic")

# How many cells meet at a corner of the flat lattice, and how many sides a cell has.
CELLS_ROUND_A_CORNER = {"square": 4, "hexagon": 3, "triangle": 6}
SIDES = {"square": 4, "hexagon": 6, "triangle": 3}

# The lines a side that is not joined to the cell beside it can lie on: the sheet's own four
# sides, and the two lips of the double torus's door (the cells above it, and those below). The
# second torus's are the same plus LINES.
LEFT, RIGHT, TOP, BOTTOM, DOOR_ABOVE, DOOR_BELOW = range(6)
LINES = 6

Point = tuple[int, int]


@dataclass(frozen=True)
class Motion:
    """A symmetry of the endless flat lattice, (x, y) -> (sx * x + tx, sy * y + ty), sx and sy
    being 1 or -1: a shift, a mirror image or a half turn."""

    sx: int
    sy: int
    tx: int
    ty: int

    @property
    def mirrors(self) -> bool:
        """Whether it turns the lattice over (a mirror image, rather than a shift or a turn)."""
        return self.sx * self.sy < 0

    def __call__(self, point: Point) -> Point:
        return self.sx * point[0] + self.tx, self.sy * point[1] + self.ty

    def then(self, other: Motion) -> Motion:
        """This motion followed by `other`."""
        return Motion(
            other.sx * self.sx,
            other.sy * self.sy,
            other.sx * self.tx + other.tx,
            other.sy * self.ty + other.ty,
        )

    def inverse(self) -> Motion:
        return Motion(self.sx, self.sy, -self.sx * self.tx, -self.sy * self.ty)


# (row step, column step, which side of that cell this side is) across each side of a cell, for
# each class of cell (a hexagon's column parity; a triangle's up or down), in the order
# `cell_corners` lists the corners: side k runs from corner k to corner k + 1.
_STEPS: dict[str, tuple[tuple[tuple[int, int, int], ...], ...]] = {
    "square": (((-1, 0, 2), (0, 1, 3), (1, 0, 0), (0, -1, 1)),),
    "hexagon": (
        ((0, 1, 3), (1, 0, 4), (0, -1, 5), (-1, -1, 0), (-1, 0, 1), (-1, 1, 2)),
        ((1, 1, 3), (1, 0, 4), (1, -1, 5), (0, -1, 0), (-1, 0, 1), (0, 1, 2)),
    ),
    "triangle": (
        ((0, 1, 2), (1, 0, 0), (0, -1, 1)),
        ((-1, 0, 1), (0, 1, 2), (0, -1, 0)),
    ),
}


def _cell_class(shape: str, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    if shape == "hexagon":
        return cols % 2
    if shape == "triangle":
        return (rows + cols) % 2
    return np.zeros_like(rows)


def beside(
    shape: str, rows: np.ndarray, cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What lies across each side of each cell on the endless flat lattice: its row, its column,
    and which of its sides that is, as three (n, sides) arrays."""
    rows, cols = np.asarray(rows), np.asarray(cols)
    steps = np.array(_STEPS[shape])[_cell_class(shape, rows, cols)]
    return rows[:, None] + steps[..., 0], cols[:, None] + steps[..., 1], steps[..., 2]


def cell_corners(shape: str, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Each cell's corners as an (n, sides, 2) array of whole-number (x, y) points, clockwise as
    the sheet is drawn (y runs down)."""
    r, c = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
    if shape == "square":
        points = ((c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1))
    elif shape == "hexagon":
        x, y = 3 * c, 2 * r + c % 2
        points = tuple(
            (x + dx, y + dy) for dx, dy in ((2, 0), (1, 1), (-1, 1), (-2, 0), (-1, -1), (1, -1))
        )
    elif shape == "triangle":
        up = (r + c) % 2 == 0
        points = (
            (np.where(up, c, c - 1), r),
            (c + 1, np.where(up, r + 1, r)),
            (np.where(up, c - 1, c), r + 1),
        )
    else:
        raise ValueError(f"Unsupported grid shape: {shape}")
    return np.stack([np.stack(np.broadcast_arrays(x, y), axis=-1) for x, y in points], axis=1)


@dataclass(frozen=True)
class Gluing:
    """Which side of which cell each side is joined to. Side k of a cell runs from its corner k to
    corner k + 1, clockwise. All arrays are (cells, sides) and read-only."""

    shape: str
    across: np.ndarray  # the cell on the other side, or -1 at an edge of the surface
    back: np.ndarray  # which of that cell's sides it is (0 where there is none)
    # Whether the two cells lie opposite ways up. Joined the ordinary way, the two cells run
    # along their common side in opposite directions; mirrored, in the same direction.
    mirrored: np.ndarray
    # The sides that are not joined to the cell beside them on the sheet, as cell * sides + side,
    # in increasing order: joined to somewhere else on the sheet, or to nothing.
    seams: np.ndarray
    # Which line of the sheet each of them lies on (LEFT, RIGHT, ...). Empty for the two
    # hyperbolic surfaces, which have no sheet.
    seam_lines: np.ndarray

    @property
    def n_cells(self) -> int:
        return self.across.shape[0]

    def seam_partners(self) -> np.ndarray:
        """For each of `seams`, the position in `seams` of the side it is joined to, or -1 at an
        edge. The partner of a seam side is always a seam side too."""
        per_cell = self.across.shape[1]
        cells, sides = np.divmod(self.seams, per_cell)
        other = self.across[cells, sides]
        partner = np.searchsorted(self.seams, other * per_cell + self.back[cells, sides])
        return np.where(other >= 0, partner, -1)


def corner_labels(gluing: Gluing) -> np.ndarray:
    """A (cells, sides) array naming the surface's corner at each corner of each cell: equal
    labels are one corner. The label is the smallest cell * sides + corner that meets there. Few
    cells meet at any corner, so passing the smallest label from cell to cell round the corner
    settles in a few rounds."""
    n, sides = gluing.across.shape
    label = np.arange(n * sides).reshape(n, sides)
    joined = gluing.across >= 0
    first = gluing.across * sides
    start = np.where(gluing.mirrored, gluing.back, (gluing.back + 1) % sides)
    end = np.where(gluing.mirrored, (gluing.back + 1) % sides, gluing.back)
    # The corner across side k from its start, corner k, and the one across side k - 1 from its
    # end, which is corner k too.
    along_next = np.where(joined, first + start, label)
    along_last = np.where(joined, first + end, np.roll(label, -1, axis=1))
    along_last = np.roll(along_last, 1, axis=1)
    while True:
        flat = label.reshape(-1)
        lowest = np.minimum(label, np.minimum(flat[along_next], flat[along_last]))
        if np.array_equal(lowest, label):
            return label
        label = lowest


def _pack_pairs(cells: np.ndarray, others: np.ndarray, n: int) -> np.ndarray:
    """An adjacency array (padded with -1) from (cell, neighbour) pairs: repeats dropped, a cell
    never its own neighbour, each row in increasing order."""
    keep = cells != others
    keys = np.unique(cells[keep].astype(np.int64) * n + others[keep])
    rows, neighbours = np.divmod(keys, n)
    degree = np.bincount(rows, minlength=n)
    first = np.cumsum(degree) - degree
    adjacency = np.full((n, max(int(degree.max(initial=0)), 1)), -1, dtype=np.int32)
    adjacency[rows, np.arange(keys.size) - first[rows]] = neighbours
    return adjacency


def touches_at_corners(shape: str, triangle_mode: str) -> bool:
    """Whether cells that share only a corner are neighbours on this lattice."""
    return shape == "square" or (shape == "triangle" and triangle_mode == "edge+vertex")


def touching(gluing: Gluing, corners: bool) -> np.ndarray:
    """The adjacency array of the joined surface: for each cell, the other cells it touches at a
    side, and with `corners` at a corner too, each once and in increasing order."""
    n, sides = gluing.across.shape
    if not corners:
        cells, side = np.nonzero(gluing.across >= 0)
        return _pack_pairs(cells, gluing.across[cells, side], n)
    label = corner_labels(gluing).reshape(-1)
    order = np.argsort(label, kind="stable")
    cell_of = order // sides
    _, first, count = np.unique(label[order], return_index=True, return_counts=True)
    cells, others = [], []
    for meeting in np.unique(count):  # corners where `meeting` cells meet, all at once
        members = cell_of[first[count == meeting][:, None] + np.arange(meeting)]
        for i in range(meeting):
            for j in range(meeting):
                if i != j:
                    cells.append(members[:, i])
                    others.append(members[:, j])
    if not cells:
        return np.full((n, 1), -1, dtype=np.int32)
    return _pack_pairs(np.concatenate(cells), np.concatenate(others), n)


@dataclass(frozen=True)
class Topology:
    """What a joined sheet is, by counting."""

    cells: int
    sides: int
    corners: int
    edges: int  # separate closed edges (a flat sheet has 1, a cylinder 2, a torus none)
    two_sided: bool
    pieces: int
    # (cells that meet there, how many such corners) for every corner away from an edge that is
    # not like the flat lattice's: where the surface is curved.
    curved_corners: tuple[tuple[int, int], ...]

    @property
    def euler(self) -> int:
        """Euler's number: 2 for a sphere, 0 for a torus, less for more holes."""
        return self.corners - self.sides + self.cells


def _pieces(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For n things and links a[i] - b[i] between them, the smallest member of each one's piece."""
    piece = np.arange(n)
    while True:
        lowest = np.minimum(piece[a], piece[b])
        updated = piece.copy()
        np.minimum.at(updated, piece[a], lowest)
        np.minimum.at(updated, piece[b], lowest)
        while not np.array_equal(updated[updated], updated):
            updated = updated[updated]
        if np.array_equal(updated, piece):
            return piece
        piece = updated


def curved_corners(gluing: Gluing) -> np.ndarray:
    """Where the surface is curved: a (cells, sides) array of how many cells meet at each cell's
    corner, for the corners where that is not the flat lattice's number, and 0 elsewhere. Corners
    on an edge are left out: fewer cells meet there because the surface ends."""
    label = corner_labels(gluing)
    meeting = np.bincount(label.reshape(-1), minlength=label.size)[label]
    open_cells, open_sides = np.nonzero(gluing.across < 0)
    sides = label.shape[1]
    on_edge = np.zeros(label.size, dtype=bool)
    on_edge[label[open_cells, open_sides]] = True
    on_edge[label[open_cells, (open_sides + 1) % sides]] = True
    flat = meeting == CELLS_ROUND_A_CORNER[gluing.shape]
    return np.where(flat | on_edge[label], 0, meeting)


def topology(gluing: Gluing) -> Topology:
    n, sides = gluing.across.shape
    label = corner_labels(gluing)
    joined = gluing.across >= 0
    open_cells, open_sides = np.nonzero(~joined)
    names = np.unique(label)

    # The edge: open sides, linked where they share a corner.
    start = np.searchsorted(names, label[open_cells, open_sides])
    end = np.searchsorted(names, label[open_cells, (open_sides + 1) % sides])
    edge_piece = _pieces(names.size, start, end)

    # Two-sided: cells can all be laid the same way up. Follow the joins in the double cover (each
    # cell once each way up): a cell and its reverse end up in one piece exactly when some path
    # of cells comes back to where it began the other way up.
    cells, side = np.nonzero(joined)
    other, turned = gluing.across[cells, side], gluing.mirrored[cells, side]
    cover = _pieces(
        2 * n,
        np.concatenate([cells, cells + n]),
        np.concatenate([other + n * turned, other + n * ~turned]),
    )
    # Each curved corner is there once for every cell that meets at it.
    curved, times = np.unique(curved_corners(gluing), return_counts=True)
    many = [(int(m), int(t) // int(m)) for m, t in zip(curved, times, strict=True) if m]
    return Topology(
        cells=n,
        sides=int(np.count_nonzero(joined)) // 2 + open_cells.size,
        corners=int(names.size),
        edges=int(np.unique(edge_piece[start]).size),
        two_sided=bool(np.all(cover[:n] != cover[n:])),
        pieces=int(np.unique(_pieces(n, cells, other)).size),
        curved_corners=tuple(many),
    )


# --- the sheet, and how each surface joins it ------------------------------------------------


@dataclass(frozen=True)
class Door:
    """The double torus's way through: a cut along the top of row `row`, `length` columns wide,
    starting at column `column` of each of the two tori, whose columns start at 0 and `split`."""

    split: int
    row: int
    column: int
    length: int


def double_torus_door(shape: str, width: int, height: int) -> Door:
    """Where the double torus is divided and where its door is: the two tori as near the same
    width as the lattice allows, the door halfway down and about a third as wide as a torus. On
    a small sheet it is wider for its size, up to half the torus: its two ends are curved corners,
    and no cell may touch both."""
    if shape == "square":
        split = width // 2
        length = max(split // 3, min(4, split // 2))
        return Door(split, height // 2, (split - length) // 2, length)
    split = 2 * (width // 4)  # both tori need an even width, and the door an even number of columns
    length = 2 * (max(split // 3, min(4, split // 2)) // 2)
    row = height // 2
    column = (split - length) // 2
    # A triangle's level sides start at corners, which on this row line are at columns of the
    # row's parity; a hexagon door has to start on an even column.
    column += (column - (row if shape == "triangle" else 0)) % 2
    return Door(split, row, column, length)


def _periods(shape: str, width: int, height: int) -> tuple[int, int]:
    return (3 * width, 2 * height) if shape == "hexagon" else (width, height)


def _shift(x: int, y: int) -> Motion:
    return Motion(1, 1, x, y)


def _upside_down(shape: str, width: int, height: int) -> Motion:
    """Left to right with the rows reversed, for the surfaces with one side. On hexagons the odd
    columns hang half a cell lower, so what the rows are reversed about depends on whether the
    shift takes an even column to an even one."""
    x, y = _periods(shape, width, height)
    about = y if shape != "hexagon" else y - 1 if width % 2 else y - 2
    return Motion(1, -1, x, about)


def _generators(surface: str, shape: str, width: int, height: int) -> tuple[Motion, ...]:
    """The motions of the endless flat lattice whose repeated use says which cells are one and
    the same on `surface`."""
    x, y = _periods(shape, width, height)
    if surface == "cylinder":
        return (_shift(x, 0),)
    if surface == "mobius":
        return (_upside_down(shape, width, height),)
    if surface == "torus":
        return _shift(x, 0), _shift(0, y)
    if surface == "klein":
        return _upside_down(shape, width, height), _shift(0, y)
    if surface == "sphere":
        # Half turns about a point of the top line and one of the bottom line fold each shut;
        # with the shift, the opposite point of each line is a fold too. The points have to be
        # corners of cells: on triangles those of the bottom line are at columns of its parity.
        bottom = height % 2 if shape == "triangle" else 0
        return _shift(x, 0), Motion(-1, -1, 0, 0), Motion(-1, -1, 2 * bottom, 2 * y)
    if surface == "projective":
        return _upside_down(shape, width, height), Motion(-1, 1, x, y)
    raise ValueError(f"no motions for {surface!r}")


def _words(generators: tuple[Motion, ...]) -> tuple[Motion, ...]:
    """Every motion two uses of the generators or their inverses can make, but for standing
    still: enough to bring any cell beside the sheet back onto it."""
    letters = [m for g in generators for m in (g, g.inverse())]
    words = dict.fromkeys(letters)
    words.update(dict.fromkeys(a.then(b) for a in letters for b in letters))
    words.pop(_shift(0, 0), None)
    return tuple(words)


class _CannotJoin(ValueError):
    """The sheet's sides do not meet cell to cell at this size."""


def _seam_lines(
    rows: np.ndarray,
    cols: np.ndarray,
    beside_rows: np.ndarray,
    beside_cols: np.ndarray,
    height: int,
    bounds: tuple[int, ...],
) -> np.ndarray:
    """The line each seam side lies on, from its cell and the place beside it. `bounds` are the
    columns where a torus begins, and the width."""
    torus = np.searchsorted(bounds, cols, side="right") - 1
    first, last = np.array(bounds)[torus], np.array(bounds)[torus + 1]
    door = np.where(beside_rows > rows, DOOR_ABOVE, DOOR_BELOW)
    line = np.where(beside_cols < first, LEFT, np.where(beside_cols >= last, RIGHT, door))
    line = np.where(beside_rows < 0, TOP, np.where(beside_rows >= height, BOTTOM, line))
    return line + LINES * torus


def _read_only(gluing: Gluing) -> Gluing:
    for name in ("across", "back", "mirrored", "seams", "seam_lines"):
        getattr(gluing, name).setflags(write=False)
    return gluing


def _join_sheet(surface: str, shape: str, width: int, height: int) -> Gluing:
    """The gluing of a sheet that is `width` x `height` cells, with no check of the size beyond
    refusing one whose sides do not meet (`_CannotJoin`)."""
    n, sides = width * height, SIDES[shape]
    rows, cols = np.divmod(np.arange(n), width)
    beside_row, beside_col, beside_side = beside(shape, rows, cols)
    on_sheet = (beside_row >= 0) & (beside_row < height) & (beside_col >= 0) & (beside_col < width)

    door = double_torus_door(shape, width, height) if surface == "double-torus" else None
    if door is None:
        joined_here = on_sheet
    else:
        second = cols[:, None] >= door.split
        same_torus = second == (beside_col >= door.split)
        in_door = np.zeros_like(on_sheet)
        for start in (door.column, door.split + door.column):
            # Sides on the line above row `door.row` that belong to one of the door's columns,
            # seen from below; the cells above it see the same sides from the other side.
            below = (cols >= start) & (cols < start + door.length) & (rows == door.row)
            in_door |= below[:, None] & (beside_row == door.row - 1)
            above = (beside_col >= start) & (beside_col < start + door.length)
            in_door |= above & (beside_row == door.row) & (rows == door.row - 1)[:, None]
        joined_here = on_sheet & same_torus & ~in_door

    across = np.where(joined_here, beside_row * width + beside_col, -1).astype(np.int32)
    back = np.where(joined_here, beside_side, 0).astype(np.int8)
    mirrored = np.zeros((n, sides), dtype=bool)
    seam_cells, seam_sides = np.nonzero(~joined_here)
    seams = seam_cells * sides + seam_sides
    seam_lines = _seam_lines(
        rows[seam_cells],
        cols[seam_cells],
        beside_row[seam_cells, seam_sides],
        beside_col[seam_cells, seam_sides],
        height,
        (0, width) if door is None else (0, door.split, width),
    )

    if surface != "plane":
        # What each seam side may be joined by, and to which group of sides. A plain sheet is one
        # group. On the double torus a side is joined to its own torus (groups 0 and 1), or, in
        # the door (groups 2 and 3), to the same place in the other torus's door: the two tori
        # look alike, so a side of one would fit the other just as well.
        if door is None:
            group = np.zeros(seam_cells.size, dtype=np.int64)
            joins = {0: (0, _words(_generators(surface, shape, width, height)))}
        else:
            x, y = _periods(shape, 1, height)
            group = (seam_cells % width >= door.split) + 2 * in_door[seam_cells, seam_sides]
            joins = {
                torus: (torus, _words((_shift(x * columns, 0), _shift(0, y))))
                for torus, columns in enumerate((door.split, width - door.split))
            }
            joins[2] = (3, (_shift(x * door.split, 0),))
            joins[3] = (2, (_shift(-x * door.split, 0),))
        corners = cell_corners(shape, rows[seam_cells], cols[seam_cells])
        index = np.arange(seam_cells.size)
        starts = map(tuple, corners[index, seam_sides].tolist())
        ends = map(tuple, corners[index, (seam_sides + 1) % sides].tolist())
        # Each seam side's group and its two ends, in the order its cell runs along it.
        named = list(zip(group.tolist(), starts, ends, strict=True))
        find = {name: i for i, name in enumerate(named)}
        partner = np.full(seam_cells.size, -1)
        turned = np.zeros(seam_cells.size, dtype=bool)
        for i, (own, p, q) in enumerate(named):
            other, motions = joins[own]
            for motion in motions:
                a, b = motion(p), motion(q)
                match = find.get((other, a, b) if motion.mirrors else (other, b, a))
                if match is not None:
                    partner[i], turned[i] = match, motion.mirrors
                    break
        lone = partner < 0
        if surface in ("cylinder", "mobius"):  # open at the top and the bottom
            beyond = beside_row[seam_cells, seam_sides]
            lone &= (beyond >= 0) & (beyond < height)
        met = partner >= 0
        if lone.any() or not np.array_equal(partner[partner[met]], index[met]):
            raise _CannotJoin(f"the sides of a {width} x {height} {shape} sheet do not meet")
        across[seam_cells[met], seam_sides[met]] = seam_cells[partner[met]]
        back[seam_cells[met], seam_sides[met]] = seam_sides[partner[met]]
        mirrored[seam_cells[met], seam_sides[met]] = turned[met]

    return _read_only(Gluing(shape, across, back, mirrored, seams, seam_lines))


# --- sizes, and the public functions -----------------------------------------------------------

# How each surface is spoken of in a message.
_CALLED = {
    "cylinder": "cylinder",
    "mobius": "Möbius strip",
    "klein": "Klein bottle",
    "sphere": "sphere",
    "projective": "projective plane",
    "double-torus": "double torus",
}
# The smallest width and height on which no two cells meet in two separate places. Triangles
# have one for each neighbourhood. The parity each surface needs comes on top.
_SMALLEST: dict[str, dict[str, tuple[int, int]]] = {
    "cylinder": {"square": (3, 1), "hexagon": (4, 1), "edge": (4, 1), "edge+vertex": (6, 1)},
    "mobius": {"square": (3, 1), "hexagon": (3, 1), "edge": (2, 1), "edge+vertex": (5, 1)},
    "klein": {"square": (3, 3), "hexagon": (3, 3), "edge": (2, 2), "edge+vertex": (6, 4)},
    "sphere": {"square": (4, 2), "edge": (4, 1), "edge+vertex": (8, 2)},
    "projective": {"square": (3, 3), "edge": (2, 2), "edge+vertex": (6, 4)},
    "double-torus": {"square": (8, 3), "hexagon": (8, 3), "edge": (8, 2), "edge+vertex": (16, 4)},
}


def surface_of(wrap: bool, surface: str | None) -> str:
    """The surface a grid is on: `surface` when it is named, else what the older on/off `wrap`
    stands for, a torus or a flat plane."""
    if surface is not None:
        return surface
    return "torus" if wrap else "plane"


def shape_can_make(shape: str, surface: str) -> bool:
    """Whether cells of `shape` can be joined into `surface` at any size."""
    return not (shape == "hexagon" and surface in ("sphere", "projective"))


def _parity_problem(surface: str, shape: str, width: int, height: int) -> str | None:
    """What is wrong with the parity of a sheet's size for `surface`, or None. The tests check
    these rules against joining every size there is up to a bound."""
    if shape == "hexagon":
        if surface == "mobius":
            if width % 2 == 0:
                return (
                    f"needs an odd width (got {width}): turned upside down, the right side only "
                    "fits the left when the first and last columns sit at the same height"
                )
        elif surface != "klein" and width % 2:
            return (
                f"needs an even width (got {width}): hex columns alternate, so an odd width "
                "breaks the pattern across the join"
            )
    if shape == "triangle":
        alternate = "triangles alternate up/down, so this size breaks the pattern across the join"
        if surface == "cylinder" and width % 2:
            return f"needs an even width (got {width}): {alternate}"
        if surface == "mobius" and (width + height) % 2:
            return (
                "needs a width and height that are both even or both odd "
                f"(got {width} x {height}): {alternate}"
            )
        if surface == "sphere" and width % 4:
            return (
                f"needs a width that divides by 4 (got {width}): its top and bottom are folded "
                "shut, and a fold has to be at a corner of a cell, not through a side"
            )
        if surface in ("klein", "projective", "double-torus") and (width % 2 or height % 2):
            return f"needs an even width and height (got {width} x {height}): {alternate}"
    if shape == "square" and surface == "sphere" and width % 2:
        return (
            f"needs an even width (got {width}): its top and bottom are folded shut, and a fold "
            "has to run between two cells, not through one"
        )
    return None


def validate_surface(
    shape: str, width: int, height: int, surface: str, triangle_mode: str = "edge+vertex"
) -> None:
    """Raise ValueError, with a message fit to show the user, if `width` x `height` cells of
    `shape` cannot be joined into `surface` (see the module docstring). As with
    `core.geometries.validate_dimensions`, which has the say on the plane and the torus, a size
    is refused and never rounded."""
    shape = shape.lower()
    if surface not in SURFACES + EXPERIMENT_SURFACES:
        raise ValueError(f"Unsupported surface: {surface}")
    if surface in ("plane", "torus", *_HYPERBOLIC):
        validate_dimensions(shape, width, height, surface == "torus", triangle_mode)
        if surface == "closed-hyperbolic":
            closed_hyperbolic.validate_size(shape, width * height, triangle_mode)
        return
    max_degree(shape, triangle_mode)  # unknown shape / triangle mode -> ValueError
    called = _CALLED[surface]
    if not shape_can_make(shape, surface):
        raise ValueError(
            f"Hexagons cannot be joined into a {called}: a sheet of them only folds about the "
            "middle of a cell or of a side, and a cell is one unit, which cannot be folded. Use "
            "squares or triangles."
        )
    if width < 1 or height < 1:
        raise ValueError(f"Grid width and height must be at least 1 (got {width} x {height}).")
    problem = _parity_problem(surface, shape, width, height)
    if problem is not None:
        raise ValueError(f"A {shape} {called} {problem}.")
    least_width, least_height = _SMALLEST[surface][triangle_mode if shape == "triangle" else shape]
    if width < least_width or height < least_height:
        cells = f"{shape} ({triangle_mode})" if shape == "triangle" else shape
        raise ValueError(
            f"A {cells} {called} must be at least {least_width} x {least_height} "
            f"(got {width} x {height}): on a smaller sheet two cells meet in two places."
        )


@lru_cache(maxsize=8)
def join(shape: str, width: int, height: int, surface: str) -> Gluing:
    """How the sides of `width` x `height` cells of `shape` are joined on `surface`. Raises
    ValueError for a size whose sides do not meet. (`validate_surface` refuses more: sheets that
    join but are too small, and those with a fold through a side.) The two hyperbolic surfaces
    have as many cells as the sheet would: the patch those nearest to the middle one."""
    if surface == "hyperbolic":
        tiling = hyperbolic.grow(shape, width * height)
    elif surface == "closed-hyperbolic":
        tiling = closed_hyperbolic.closed_tiling(shape, width * height)
    else:
        return _join_sheet(surface, shape, width, height)
    return _read_only(
        Gluing(
            shape,
            tiling.across,
            tiling.back,
            np.zeros(tiling.across.shape, dtype=bool),
            np.flatnonzero(tiling.across < 0),
            np.zeros(0, dtype=np.int64),
        )
    )


def surface_adjacency(
    shape: str, width: int, height: int, surface: str, triangle_mode: str = "edge+vertex"
) -> np.ndarray:
    """The adjacency array (`core.geometries`) of `width` x `height` cells of `shape` joined into
    `surface`, padded with -1. Raises ValueError for sizes `validate_surface` rejects. The plane
    and the torus are `build_adjacency`'s arrays; the others list each cell's neighbours in
    increasing order, and are shared between callers and read-only. A cell at a corner where
    more cells meet than usual can have more neighbours than `max_degree`, so the array can be
    wider."""
    shape = shape.lower()
    validate_surface(shape, width, height, surface, triangle_mode)
    if surface in ("plane", "torus"):
        return build_adjacency(shape, width, height, surface == "torus", triangle_mode)
    return _joined_adjacency(
        shape, width, height, surface, touches_at_corners(shape, triangle_mode)
    )


@lru_cache(maxsize=4)
def _joined_adjacency(
    shape: str, width: int, height: int, surface: str, corners: bool
) -> np.ndarray:
    adjacency = touching(join(shape, width, height, surface), corners)
    adjacency.setflags(write=False)
    return adjacency


def neighbour_count(shape: str, triangle_mode: str = "edge+vertex", surface: str = "torus") -> int:
    """How many neighbours an ordinary cell has on `surface`, away from any edge or curved corner:
    the largest count a rule there can sensibly name. It is the flat lattice's number on every
    surface but the two hyperbolic ones, where one cell more meets at every corner."""
    flat = max_degree(shape, triangle_mode)
    if surface not in _HYPERBOLIC or not touches_at_corners(shape, triangle_mode):
        return flat
    sides, around = hyperbolic.TILINGS[shape]
    return sides * (around - 2)  # one at each side, and around - 3 more at each corner
