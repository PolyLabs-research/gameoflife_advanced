"""Draws a grid's cells on its surface in 3D with moderngl (§6.14), into a framebuffer it is handed.

`TorusRenderer` draws every surface the 3D view has a shape for (`shapes.py`), the torus being the
one it is named after. It owns only the GL objects it creates (the program, the grid's texture,
and for each block of the sheet a mesh and a table of links) and works with any moderngl context
and target framebuffer — the app's offscreen view (`view.TorusView`) or a test's standalone
context. It never touches the window, and it expects its context to be current when its methods
run (`with ctx:` around them; `TorusView` does that). How cells map onto the surface is described
in `shaders.py`; `release()` frees everything it created and is safe to call twice.

Part of the `[torus]` optional extra: `ui/app.py` imports this package lazily, only inside its
V-toggle handler, so a missing `moderngl` install degrades to a status message.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import moderngl
import numpy as np

from latticelife.core.lattice import LatticeGrid
from latticelife.ui import render
from latticelife.ui.torus.camera import OrbitalCamera, gl_bytes
from latticelife.ui.torus.shaders import FRAGMENT_SHADER, SHAPE_CODES, VERTEX_SHADER
from latticelife.ui.torus.shapes import surface_mesh
from latticelife.ui.torus.texture_mapper import (
    Block,
    block_links,
    block_window,
    cell_colors,
    sheet_blocks,
)

# The texture units of the grid's colours and of a block's links.
_CELLS_UNIT, _LINKS_UNIT = 0, 1


@dataclass
class Piece:
    """One block of the sheet on the GPU: the mesh it is drawn on, its links, and the stretch of
    the lattice it shows."""

    links_origin: tuple[int, int]
    lattice_origin: tuple[float, float]
    lattice_span: tuple[float, float]
    objects: list = field(default_factory=list)  # every GL object, the vertex array last
    links: moderngl.Texture | None = None

    @property
    def vao(self) -> moderngl.VertexArray:
        return self.objects[-1]

    def release(self) -> None:
        while self.objects:
            self.objects.pop().release()
        self.links = None


class TorusRenderer:
    """The shader program, the grid's texture, and the pieces of its surface, on one moderngl
    context."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.program: moderngl.Program | None = None
        self.texture: moderngl.Texture | None = None
        self.pieces: list[Piece] = []
        self._drawn: tuple | None = None  # the sheet `pieces` are for
        try:
            self.program = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
            self.program["line_color"].value = tuple(c / 255 for c in render.GRID_LINE_COLOR)
            self.program["min_outline_px"].value = render.MIN_OUTLINE_SIZE
            self.program["cells"].value = _CELLS_UNIT
            self.program["links"].value = _LINKS_UNIT
        except Exception:
            self.release()  # nothing half-built stays allocated
            raise

    def update_cells(self, grid: LatticeGrid, palette: np.ndarray) -> None:
        """Upload the grid's current colours; the texture, and the pieces the surface is drawn in,
        follow the grid's size, shape and surface. ValueError for a surface with no shape in space
        (the hyperbolic plane)."""
        size = (grid.width, grid.height)
        sheet = (grid.shape, *size, grid.surface)
        if sheet != self._drawn:
            self._release_sheet()
            limit = self.ctx.info["GL_MAX_TEXTURE_SIZE"]
            if max(size) + 2 > limit:  # the links take one more place on each side
                raise ValueError(
                    f"a {grid.width} x {grid.height} grid exceeds this GPU's {limit}-cell limit"
                )
            self.texture = self.ctx.texture(size, 3, dtype="f1")
            for block in sheet_blocks(*sheet):
                self._add_piece(sheet, block)
            self.program["shape"].value = SHAPE_CODES[grid.shape]
            self._drawn = sheet
        self.texture.write(np.ascontiguousarray(cell_colors(grid, palette)).tobytes())

    def _add_piece(self, sheet: tuple[str, int, int, str], block: Block) -> None:
        shape, _, _, surface = sheet
        origin, span = block_window(shape, block, surface)
        piece = Piece((block.first_col - 1, block.first_row - 1), origin, span)
        self.pieces.append(piece)  # before anything is allocated, so that it is always freed
        vertices, indices = surface_mesh(*sheet, block)
        links = block_links(*sheet, block)
        piece.links = self.ctx.texture(
            (links.shape[1], links.shape[0]), 2, links.tobytes(), dtype="i4"
        )
        piece.objects.append(piece.links)
        vbo = self.ctx.buffer(vertices.tobytes())
        piece.objects.append(vbo)
        ibo = self.ctx.buffer(indices.tobytes())
        piece.objects.append(ibo)
        content = [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_uv")]
        piece.objects.append(self.ctx.vertex_array(self.program, content, ibo))

    def render(
        self,
        framebuffer: moderngl.Framebuffer,
        camera: OrbitalCamera,
        background: tuple[int, int, int] = (0, 0, 0),
    ) -> None:
        """Draw the surface over a `background` clear of `framebuffer` (which needs a depth
        attachment). The camera's aspect ratio is matched to the framebuffer first, so a resized
        target is never drawn stretched."""
        if self.texture is None:
            raise RuntimeError("update_cells() must run before render()")
        width, height = framebuffer.size
        camera.on_resize(width, height)
        framebuffer.use()
        self.ctx.viewport = (0, 0, width, height)
        framebuffer.clear(*(c / 255 for c in background), 1.0, depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)

        self.program["view"].write(gl_bytes(camera.view_matrix))
        self.program["projection"].write(gl_bytes(camera.projection_matrix))
        self.program["camera_position"].value = tuple(float(c) for c in camera.position)
        self.texture.use(_CELLS_UNIT)
        for piece in self.pieces:
            piece.links.use(_LINKS_UNIT)
            self.program["links_origin"].value = piece.links_origin
            self.program["lattice_origin"].value = piece.lattice_origin
            self.program["lattice_span"].value = piece.lattice_span
            piece.vao.render(moderngl.TRIANGLES)

    def _release_sheet(self) -> None:
        """Free what belongs to the sheet now drawn: its texture and pieces."""
        self._drawn = None
        while self.pieces:
            self.pieces.pop().release()
        if self.texture is not None:
            self.texture.release()
            self.texture = None

    def release(self) -> None:
        """Free every GL object this renderer created (the context is the caller's)."""
        self._release_sheet()
        if self.program is not None:
            self.program.release()
            self.program = None
