"""The surfaces in space: where the 3D view puts each point of the sheet.

A shape here takes surface coordinates (u, v), u across the sheet's columns and v up its rows,
each from 0 to 1, to a point of space, so that the sides the sheet is joined along
(`core.surfaces`) come out at the same place. It is a picture, not the geometry: every cell is
one unit whatever size it is drawn, and only the flat plane and the cylinder are drawn true to
scale.

    plane         a flat sheet
    cylinder      a tube, of its true proportions
    mobius        a band with half a twist
    torus         a ring (`geometry.generate_torus_mesh`)
    klein         the bottle: its neck passes through its own side, as it must in space
    sphere        a ball: the left half of the sheet is the front and the right half the back, sewn
                  together all round, with the four curved corners on the seam
    projective    Boy's surface, in R. Bryant and R. Kusner's form: it passes through itself, but
                  without a crease or a pinch anywhere
    double-torus  two rings joined by a neck, which is the door seen from outside

The hyperbolic plane is not here: no smooth surface in space is a true copy of the whole of it (D.
Hilbert, 1901).

Everything lies within `REACH` of the origin, which the camera's default distance shows whole. The
middle of the sheet (of its left half, on the sphere) faces a camera at azimuth 0, with columns
running to the right and rows down as in the 2D view, except on the Klein bottle, which stands
with its base down, and on the double torus, where the door joins the two rings side by side.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from latticelife.core.surfaces import Door, double_torus_door
from latticelife.ui.torus.geometry import VERTEX_DTYPE, generate_torus_mesh
from latticelife.ui.torus.texture_mapper import Block, block_window

# The torus's major and minor radius. Together they set how large the others are drawn.
MAJOR_RADIUS = 1.0
MINOR_RADIUS = 0.4
REACH = MAJOR_RADIUS + MINOR_RADIUS
MAJOR_SEGMENTS = 128
MINOR_SEGMENTS = 64
# Mesh segments across and up a shape given by a formula, and a block of the double torus.
SEGMENTS = (240, 160)
BLOCK_SEGMENTS = (128, 80)

Points = np.ndarray  # (..., 3)
Shape = Callable[[np.ndarray, np.ndarray], Points]


def _stack(x, y, z) -> Points:
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1).astype(np.float64)


def plane(u, v, aspect: float) -> Points:
    """A flat sheet `aspect` times as wide as it is high."""
    half = REACH / np.hypot(aspect, 1)
    return _stack(0 * u, (2 * u - 1) * half * aspect, (2 * v - 1) * half)


def cylinder(u, v, aspect: float) -> Points:
    """A tube whose way round is `aspect` times its height: nothing is stretched."""
    radius, half = aspect / (2 * np.pi), 0.5
    size = REACH / np.hypot(radius, half)
    angle = 2 * np.pi * (u - 0.5)
    return size * _stack(radius * np.cos(angle), radius * np.sin(angle), (2 * v - 1) * half)


def mobius(u, v, aspect: float) -> Points:
    """A band standing upright in front, that has turned half over by the time it is round the
    back, where one end meets the other upside down. A band too wide for its length would run
    into itself, so past that it is drawn narrower than it is."""
    angle = 2 * np.pi * (u - 0.5)
    half = min(np.pi / aspect, 0.62)
    across = (2 * v - 1) * half
    ring = 1 - across * np.sin(angle / 2)
    size = REACH / (1 + half)
    return size * _stack(ring * np.cos(angle), ring * np.sin(angle), across * np.cos(angle / 2))


def _klein_axis(t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The middle line of the bottle's tube and its radius, for t from 0 (the base) through pi (the
    shoulder) to 2 pi (the base again, from within)."""
    return 6 * np.cos(t) * (1 + np.sin(t)), 16 * np.sin(t), 4 * (1 - np.cos(t) / 2)


def _klein_pace(u: np.ndarray) -> np.ndarray:
    """How far along the bottle column position u is: evenly by length would crowd the narrow neck
    with cells much longer than wide, and evenly by width the wide body with the opposite, so it
    goes halfway between."""
    t = np.linspace(0, 2 * np.pi, 2001)
    x, y, radius = _klein_axis(t)
    step = np.hypot(np.diff(x), np.diff(y)) / np.sqrt((radius[1:] + radius[:-1]) / 2)
    along = np.concatenate([[0.0], np.cumsum(step)])
    return np.interp(u, along / along[-1], t)


# The middle of the bottle as `_klein_axis` draws it, and how far it reaches from there.
_KLEIN_MIDDLE = np.array([0.0, -0.22, 1.9])
_KLEIN_SIZE = 18.4


def klein(u, v) -> Points:
    """The bottle: a tube that narrows into a neck, bends back, goes in through its own side and
    opens out to meet its base from within, turned inside out."""
    t = _klein_pace(np.asarray(u, dtype=np.float64))
    angle = 2 * np.pi * (v - 0.5) + np.pi / 2
    x, y, radius = _klein_axis(t)
    body = t < np.pi
    x = x + radius * np.where(body, np.cos(t) * np.cos(angle), -np.cos(angle))
    y = y + np.where(body, radius * np.sin(t) * np.cos(angle), 0)
    return (_stack(radius * np.sin(angle), x, y) - _KLEIN_MIDDLE) * (REACH / _KLEIN_SIZE)


def _on_a_disc(x, y) -> np.ndarray:
    """The square -1..1 laid on the unit disc (as complex numbers), its edge on the rim and
    opposite points of the edge opposite each other."""
    return x * np.sqrt(1 - y**2 / 2) + 1j * y * np.sqrt(1 - x**2 / 2)


def sphere(u, v) -> Points:
    """A ball. Each half of the sheet is laid on a disc and the disc on a hemisphere; the back
    one is turned over, so that the halves meet all round the rim, the sheet's left and right
    edges with them, and the two halves of its top and of its bottom meet each other."""
    front = u <= 0.5
    w = _on_a_disc(4 * u - np.where(front, 1, 3), 2 * v - 1)
    out = np.abs(w)
    tilt = np.pi / 2 * out
    share = np.where(out > 1e-12, np.sin(tilt) / np.maximum(out, 1e-12), np.pi / 2)
    side = np.where(front, 1, -1)
    return REACH * _stack(side * np.cos(tilt), side * share * w.real, share * w.imag)


# The same for Boy's surface.
_BOY_MIDDLE = np.array([0.55, 0.0, 0.0])
_BOY_SIZE = 1.45


def projective(u, v) -> Points:
    """Boy's surface. The sheet is laid on a disc with opposite points of its edge opposite each
    other, and the disc goes to the surface so that opposite points of its rim meet."""
    w = _on_a_disc(2 * u - 1, 1 - 2 * v)
    below = w**6 + np.sqrt(5) * w**3 - 1
    a = -1.5 * (w * (1 - w**4) / below).imag
    b = -1.5 * (w * (1 + w**4) / below).real
    c = ((1 + w**6) / below).imag - 0.5
    size = a**2 + b**2 + c**2
    return (_stack(-c, a, b) / size[..., None] - _BOY_MIDDLE) * (REACH / _BOY_SIZE)


# The double torus: each ring's major and minor radius, half the gap between the rings, and the
# half width and half height of the neck where the two meet.
_RINGS, _RING_TUBE, _HALF_GAP = 0.42, 0.21, 0.07
_NECK = (0.30, 0.15)


def double_torus(
    column, row, second: bool, above: bool, door: Door, middle: float, width: int, height: int
) -> Points:
    """Two rings side by side, joined by a neck. `column` and `row` are places on the sheet in
    cells, on the second torus or the first, and above the door's line or below it (which says
    which lip a place on the line itself is on); `middle` is the column the middle of the first
    torus's door is at.

    The door faces the other ring, on the outside of its own. It is a slit, which J. Joukowsky's
    map w + 1/w = 2 z opens into a round hole without a crease; near the hole the ring is drawn
    out to the plane halfway between the two, where the hole's rim is one oval for both. The
    second ring is the first turned half round, and so is its part of the sheet: that is what
    makes the upper lip of one door meet the lower lip of the other, as they are joined."""
    start, columns = (door.split, width - door.split) if second else (0, door.split)
    turn = 2 * np.pi * (column - start - middle) / columns
    lift = 2 * np.pi * (door.row - row) / height
    if second:
        turn, lift, above = -turn, -lift, not above
    half_door = np.pi * door.length / columns
    outside = _RINGS + _RING_TUBE
    # Door-sized units, equal lengths across and up on the outside of the ring.
    z = turn / half_door + 1j * lift * _RING_TUBE / (outside * half_door)
    root = np.sqrt(z**2 - 1 + 0j)
    w = np.where(np.abs(z + root) >= np.abs(z - root), z + root, z - root)
    # On the slit itself both roots have length 1: take the one on this side of it.
    on_slit = np.abs(np.abs(w) - 1) < 1e-9
    w = np.where(on_slit & ((w.imag < 0) == above), w.conj(), w)
    # From 0 at the hole to 1 where it is no longer felt: before the ring's own joins, on the
    # inside of the tube and at the far side of the ring, whichever is nearer.
    over = 2 * np.pi * min(door.row, height - door.row) / height
    over *= _RING_TUBE / (outside * half_door)
    aside = max(1.0, 2 * np.pi * min(middle, columns - middle) / columns / half_door)
    limit = min(over + np.hypot(over, 1), aside + np.sqrt(aside**2 - 1))
    far = np.clip((np.abs(w) - 1) / max(limit - 1, 1e-9), 0, 1)
    ease = far * far * (3 - 2 * far)
    opened = (w + (0.35 + 0.65 * ease) / w) / 2
    turn = opened.real * half_door
    lift = opened.imag * outside * half_door / _RING_TUBE
    out = _RINGS + _RING_TUBE * np.cos(lift)
    x, y, up = -out * np.sin(turn), out * np.cos(turn) - outside - _HALF_GAP, np.sin(lift)
    pull = 1 - ease
    x = (1 - pull) * x - pull * _NECK[0] * (w.real / np.abs(w))
    up = (1 - pull) * _RING_TUBE * up + pull * _NECK[1] * (w.imag / np.abs(w))
    y = (1 - (1 - far) ** 2) * y
    points = _stack(x, y, up) * (REACH / (2 * outside + _HALF_GAP))
    return points * np.array([-1, -1, 1]) if second else points


# The shapes that depend on the sheet's proportions, and those that do not.
_BY_PROPORTION = {"plane": plane, "cylinder": cylinder, "mobius": mobius}
_ONE_SHAPE = {"klein": klein, "sphere": sphere, "projective": projective}

# Where a door's middle is from the middle of its columns, in columns: a line of level sides on
# triangles starts at a corner, half a column on from the edge of the sheet as `block_window` has
# it, and one of hexagon sides a sixth of a column back.
_DOOR_SHIFT = {"square": 0.0, "hexagon": -1 / 6, "triangle": 0.5}
# A lattice unit across and down (`texture_mapper.lattice_cell`), as lengths of the same scale.
_TRUE_UNITS = {"square": (1.0, 1.0), "hexagon": (1.0, 1.0), "triangle": (0.5, np.sqrt(3) / 2)}


def shape_of(shape: str, width: int, height: int, surface: str, block: Block) -> Shape:
    """The shape `block` of a sheet of `width` x `height` cells takes, in the block's own (u, v)."""
    if surface == "double-torus":
        door = double_torus_door(shape, width, height)
        middle = door.column + door.length / 2 + _DOOR_SHIFT[shape]
        second, above = block.first_col > 0, block.first_row == 0

        def two_rings(u, v) -> Points:
            column = block.first_col + u * block.cols
            row = block.first_row + (1 - v) * block.rows
            return double_torus(column, row, second, above, door, middle, width, height)

        return two_rings

    _, (across, down) = block_window(shape, block, surface)
    unit_across, unit_down = _TRUE_UNITS[shape]
    aspect = across * unit_across / (down * unit_down)
    if surface in _BY_PROPORTION:
        return lambda u, v: _BY_PROPORTION[surface](u, v, aspect)
    if surface == "sphere" and shape == "triangle" and height % 2:
        # On an odd number of rows the bottom is folded a column along from the top.
        return lambda u, v: sphere((u - (1 - v) / width) % 1.0, v)
    if surface in _ONE_SHAPE:
        return _ONE_SHAPE[surface]
    raise ValueError(f"the {surface} surface has no shape in space")


def _mesh(place: Shape, across: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (`geometry.VERTEX_DTYPE`) and triangle indices of `place` over a grid of the given
    u and v. The normals are taken a little inside the edges: at a curved corner on the edge
    itself the surface has none."""
    u, v = np.meshgrid(across, up, indexing="ij")
    step = 1e-3
    iu, iv = np.clip(u, 2 * step, 1 - 2 * step), np.clip(v, 2 * step, 1 - 2 * step)
    normal = np.cross(
        place(iu + step, iv) - place(iu - step, iv), place(iu, iv + step) - place(iu, iv - step)
    )
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-30)
    vertices = np.zeros(u.size, dtype=VERTEX_DTYPE)
    vertices["in_position"] = place(u, v).reshape(-1, 3)
    vertices["in_normal"] = normal.reshape(-1, 3)
    vertices["in_uv"] = np.stack([u, v], axis=-1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(across.size - 1), np.arange(up.size - 1), indexing="ij")
    corner = (i * up.size + j).ravel()
    right, above = corner + up.size, corner + 1
    indices = np.stack([corner, right, above, right, right + 1, above], axis=-1)
    return vertices, indices.astype(np.uint32).ravel()


def surface_mesh(
    shape: str, width: int, height: int, surface: str, block: Block
) -> tuple[np.ndarray, np.ndarray]:
    """The mesh one block of a sheet is drawn on: vertices and uint32 triangle indices, with uv
    running over the block."""
    if surface == "torus":
        return generate_torus_mesh(MAJOR_RADIUS, MINOR_RADIUS, MAJOR_SEGMENTS, MINOR_SEGMENTS)
    place = shape_of(shape, width, height, surface, block)
    if surface != "double-torus":
        across, up = (np.linspace(0, 1, n + 1) for n in SEGMENTS)
        return _mesh(place, across, up)
    # The mesh has to have a vertex at each end of the door, where the two lips part.
    door = double_torus_door(shape, width, height)
    middle = door.column + door.length / 2 + _DOOR_SHIFT[shape]
    left, right = ((middle + side * door.length / 2) / block.cols for side in (-1, 1))
    n = BLOCK_SEGMENTS[0] // 4
    across = np.concatenate(
        [np.linspace(0, left, n + 1), np.linspace(left, right, 2 * n + 1)[1:]]
        + [np.linspace(right, 1, n + 1)[1:]]
    )
    return _mesh(place, across, np.linspace(0, 1, BLOCK_SEGMENTS[1] + 1))
