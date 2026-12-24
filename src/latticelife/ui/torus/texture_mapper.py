"""Grid -> texture for the 3D view, and the numpy twin of the shader's cell lookup.

`cell_colors` gives the RGB texture the surface samples: one texel per cell, coloured through
`render.occupancy_state`, the same alive/static fold the 2D view uses (with the grid's own
static threshold), so both views always agree on what a cell looks like.

The sheet is drawn in blocks, rectangles of cells with nothing but their own neighbours inside: one
for the whole sheet, except on a double torus, which is cut into four along the line between its
tori and the line of its door. `block_window` is the stretch of the shape's lattice a block covers,
and `block_links` says which grid cell to show at each place of the lattice in and just beyond it:
past a side of the sheet, the cell that side is joined to (`core.surfaces.join`), or none at an
edge. The renderer hands both to the shader. `surface_cells` answers, in numpy, the question
`shaders.CELL_LOOKUP` answers per pixel: which cell does surface point (u, v) show? It is the
reference the GL tests check the shader against, and is documented in `shaders.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from latticelife.core.lattice import LatticeGrid
from latticelife.core.surfaces import beside, double_torus_door, join
from latticelife.ui import render

SQRT3 = np.sqrt(3.0)

# Surfaces with an edge at the left and right of the sheet, and at its top and bottom.
_OPEN_ACROSS = ("plane",)
_OPEN_DOWN = ("plane", "cylinder", "mobius")


def cell_colors(grid: LatticeGrid, palette: np.ndarray) -> np.ndarray:
    """(height, width, 3) uint8: cell (row, col)'s colour at [row, col]."""
    state = render.occupancy_state(grid, palette)
    return palette[state].reshape(grid.height, grid.width, 3)


@dataclass(frozen=True)
class Block:
    """`cols` x `rows` cells of the sheet from (first_row, first_col) on, drawn in one piece."""

    first_col: int
    first_row: int
    cols: int
    rows: int


def sheet_blocks(shape: str, width: int, height: int, surface: str) -> tuple[Block, ...]:
    """The blocks a sheet is drawn in. A double torus's are: the first torus above and below the
    line of the door, then the second."""
    if surface != "double-torus":
        return (Block(0, 0, width, height),)
    door = double_torus_door(shape, width, height)
    return tuple(
        Block(first, top, cols, rows)
        for first, cols in ((0, door.split), (door.split, width - door.split))
        for top, rows in ((0, door.row), (door.row, height - door.row))
    )


def block_window(
    shape: str, block: Block, surface: str
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The lattice rectangle `block` shows, in `lattice_cell`'s units: its corner (x, y) at u = 0,
    v = 1 (its first column and row), and its size (x across the columns, y down the rows).

    Where the sheet goes on or is joined, the rectangle ends on the average line of the cells'
    edges, one period from the other side: it cuts through the cells of a hexagon or triangle
    lattice there, and the rest of each is shown on the far side of the line. Where the sheet has
    an edge, the rectangle takes in the 2D view's whole footprint (`render._footprint_factors`),
    so every cell is whole, and there is nothing in the notches between the edge cells.

    The shapes in space mirror and fold the sheet about the middle and the ends of the rectangle.
    On triangles and hexagons the lines the sheet is really mirrored or folded about can lie a
    little to one side, so there the rectangle is moved along to them."""
    # In units of one column and one row: where the first cell's column and row begin, and how far
    # the cells reach past the average line at the start and at the end.
    if shape == "square":
        (x, dx, across), (y, dy, down) = (0.0, 1.0, (0.0, 0.0)), (0.0, 1.0, (0.0, 0.0))
    elif shape == "hexagon":  # x: 1.5 per column; y: sqrt 3 per row, odd columns half a row down
        x, dx, across = -0.75, 1.5, (0.25, 0.25)
        y, dy, down = -SQRT3 / 4, SQRT3, (SQRT3 / 4, SQRT3 / 4)
    elif shape == "triangle":  # x: half a cell per column; y: one per row
        (x, dx, across), (y, dy, down) = (-0.5, 1.0, (0.5, 0.5)), (-0.5, 1.0, (0.0, 0.0))
    else:
        raise ValueError(f"Unsupported grid shape: {shape}")
    if shape == "triangle" and surface in ("sphere", "projective"):
        x += 0.5  # the folds are at corners of cells, on a column's middle line
    if shape == "hexagon" and surface == "klein" and block.cols % 2 == 0:
        y -= SQRT3 / 4  # the rows are reversed about a cell's middle, not a side
    left, right = across if surface in _OPEN_ACROSS else (0.0, 0.0)
    top, bottom = down if surface in _OPEN_DOWN else (0.0, 0.0)
    origin = (x + dx * block.first_col - left, y + dy * block.first_row - top)
    return origin, (dx * block.cols + left + right, dy * block.rows + top + bottom)


def block_links(shape: str, width: int, height: int, surface: str, block: Block) -> np.ndarray:
    """(rows + 2, cols + 2, 2) int32: the (col, row) of the grid cell to show at each place from
    one before the block's first row and column to one past its last, or (-1, -1) for none."""
    rows = np.arange(block.first_row, block.first_row + block.rows)
    cols = np.arange(block.first_col, block.first_col + block.cols)
    links = np.full((block.rows + 2, block.cols + 2, 2), -1, dtype=np.int32)
    links[1:-1, 1:-1, 0], links[1:-1, 1:-1, 1] = np.meshgrid(cols, rows)

    row, col = (a.ravel() for a in np.meshgrid(rows, cols, indexing="ij"))
    beside_row, beside_col, _ = beside(shape, row, col)
    down, right = beside_row - block.first_row, beside_col - block.first_col
    beyond = (down < 0) | (down >= block.rows) | (right < 0) | (right >= block.cols)
    across = join(shape, width, height, surface).across[row * width + col]
    shown = beyond & (across >= 0)
    links[down[shown] + 1, right[shown] + 1] = np.stack(
        [across[shown] % width, across[shown] // width], axis=-1
    )
    return links


def lattice_point(shape: str, block: Block, surface: str, u, v) -> tuple[np.ndarray, np.ndarray]:
    """Surface coordinates -> a point (x, y) on the shape's unbounded lattice: columns run with u
    and rows against v."""
    (x0, y0), (span_x, span_y) = block_window(shape, block, surface)
    x = x0 + np.asarray(u, dtype=np.float64) * span_x
    y = y0 + (1.0 - np.asarray(v, dtype=np.float64)) * span_y
    return x, y


def lattice_cell(shape: str, x, y) -> tuple[np.ndarray, np.ndarray]:
    """(row, col) on the unbounded lattice of the cell containing lattice point (x, y).

    Square points are in cells from the grid's corner. Hexagon points are in units of the
    hexagon size with cell (0, 0)'s centre at the origin (`render._hex_at` with size 1). Triangle
    x is in half cells and y in rows, both from cell (0, 0)'s midpoint (`render._triangle_at`
    with x scaled by size/2 and y by size*sqrt(3)/2)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if shape == "square":
        return np.floor(y).astype(np.int64), np.floor(x).astype(np.int64)
    if shape == "hexagon":
        q0 = np.round(x / 1.5).astype(np.int64)
        best = np.full(x.shape, np.inf)
        rows = np.zeros(x.shape, dtype=np.int64)
        cols = np.zeros(x.shape, dtype=np.int64)
        for dq in (-1, 0, 1):
            q = q0 + dq
            shift = 0.5 * (q & 1)
            r0 = np.round(y / SQRT3 - shift).astype(np.int64)
            for dr in (-1, 0, 1):
                r = r0 + dr
                d2 = (x - 1.5 * q) ** 2 + (y - SQRT3 * (r + shift)) ** 2
                closer = d2 < best
                best = np.where(closer, d2, best)
                rows = np.where(closer, r, rows)
                cols = np.where(closer, q, cols)
        return rows, cols
    if shape == "triangle":
        rows = np.floor(y + 0.5).astype(np.int64)
        depth = y + 0.5 - rows
        c0 = np.floor(x).astype(np.int64)
        up = (rows + c0) % 2 == 0
        margin = np.where(up, depth, 1.0 - depth) - (x - c0)
        return rows, np.where(margin >= 0, c0, c0 + 1)
    raise ValueError(f"Unsupported grid shape: {shape}")


def surface_cells(
    shape: str, width: int, height: int, surface: str, u, v, block: Block | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(row, col) of the grid cell shown at surface coordinates (u, v) of `block` (default: the
    whole sheet's), or (-1, -1) where there is none: past an edge."""
    if block is None:
        (block,) = sheet_blocks(shape, width, height, surface)
    rows, cols = lattice_cell(shape, *lattice_point(shape, block, surface, u, v))
    links = block_links(shape, width, height, surface, block)
    down, right = rows - block.first_row + 1, cols - block.first_col + 1
    listed = (down >= 0) & (down < links.shape[0]) & (right >= 0) & (right < links.shape[1])
    shown = links[np.where(listed, down, 0), np.where(listed, right, 0)]
    return np.where(listed, shown[..., 1], -1), np.where(listed, shown[..., 0], -1)
