"""Render the README's images into docs/images without a display (SDL dummy driver): the app at
its 1200 x 800 window on each lattice and on two of the surfaces, the 3D view (the `[torus]` extra
and an OpenGL 3.3 driver; EGL works headless), the help overlay, an alert, a banner of the three
lattices drawn grid-only, and all the surfaces side by side. Every run is seeded, so running it
again reproduces the same images.

    uv run python scripts/screenshots.py            # all of them
    uv run python scripts/screenshots.py banner ui-torus
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from latticelife.config import DEFAULT_CONFIG_PATH, Config, load_config
from latticelife.core.lifeform import Lifeform
from latticelife.core.rules import Rule
from latticelife.core.surfaces import SURFACES, validate_surface
from latticelife.session.session import SimulationSession
from latticelife.ui import render
from latticelife.ui.app import BACKGROUND_COLOR, CHART_AXIS_COLOR, App, FontManager
from latticelife.ui.seams import surface_label

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "docs" / "images"

# The banner: three square tiles, one lattice each, on the app's background.
TILE = 392
GAP = 12
# Grid sizes whose drawn footprint is about square (render._footprint_factors), all even so
# they wrap.
BANNER_TILES = (
    ("square", 64, 64, ("B3/S23", "B36/S23", "B3/S238")),
    ("hexagon", 40, 34, ("B2/S34", "B24/S34", "B2/S345")),
    ("triangle", 80, 46, ("B34/S345", "B45/S3456", "B4/S345")),
)
# The surfaces, three to a row: the sheet's size in square cells, and the 3D camera at (azimuth,
# elevation, distance). The hyperbolic plane is drawn as its disc.
SURFACE_TILE = (392, 340)
SURFACE_TILES: dict[str, tuple[int, int, tuple[float, float, float] | None]] = {
    "plane": (54, 36, (0.45, 0.3, 3.7)),
    "cylinder": (72, 36, (0.6, 0.45, 3.6)),
    "mobius": (100, 34, (2.6, 0.6, 3.5)),
    "torus": (72, 30, (0.7, 0.6, 3.5)),
    "klein": (72, 36, (0.55, 0.3, 3.6)),
    "sphere": (72, 36, (0.75, 0.35, 3.7)),
    "projective": (54, 54, (0.95, 0.35, 3.5)),
    "double-torus": (92, 34, (0.3, 0.8, 3.1)),
    "hyperbolic": (40, 40, None),
}
LIFE_RULES = ("B3/S23", "B36/S23", "B3/S238")
HYPERBOLIC_RULES = ("B34/S23", "B35/S345", "B345/S23")
SEED = 11


def _lifeforms(rules: Sequence[str]) -> list[Lifeform]:
    return [Lifeform(id=i, rule=Rule.from_bs_string(r)) for i, r in enumerate(rules, start=1)]


def _configure(
    config: Config,
    shape: str,
    width: int,
    height: int,
    n_species: int,
    *,
    seed: int = SEED,
    density: float | None = None,
    surface: str = "torus",
) -> Config:
    grid = replace(config.grid, shape=shape, width=width, height=height).join_as(surface)
    validate_surface(shape, width, height, surface, grid.triangle_mode)
    simulation = replace(config.simulation, n_lifeforms=n_species, seed=seed)
    if density is not None:
        simulation = replace(simulation, initial_alive_percentage=density)
    return replace(config, grid=grid, simulation=simulation)


def _app_shot(
    config: Config,
    lifeforms: list[Lifeform],
    generations: int,
    path: Path,
    *,
    torus: tuple[float, float, float] | None = None,
    hints: bool = False,
) -> None:
    """The whole window after `generations` steps (fewer if an alert pauses the run). `torus`
    switches to the 3D view with the camera at (azimuth, elevation, distance)."""
    app = App(config)
    try:
        app._replace_session(config, lifeforms)
        app.settings_panel.set_lifeforms(lifeforms)
        app.session.run(generations)
        if torus is not None:
            app._toggle_view_mode()
            if app.torus_view is None:
                raise RuntimeError(app.torus_status or "3D view unavailable")
            camera = app.torus_view.camera
            camera.auto_rotate = False
            camera.azimuth, camera.elevation, camera.distance = torus
        app.hints_visible = hints
        app._draw()
        pygame.display.flip()
        pygame.image.save(app.screen, str(path))
    finally:
        app.close()
        pygame.quit()


def banner(config: Config, path: Path) -> None:
    pygame.init()
    pygame.display.set_mode((1, 1))  # the renderers' surfaces need a display format
    try:
        surface = pygame.Surface((len(BANNER_TILES) * TILE + (len(BANNER_TILES) - 1) * GAP, TILE))
        surface.fill(BACKGROUND_COLOR)
        for i, (shape, width, height, rules) in enumerate(BANNER_TILES):
            lifeforms = _lifeforms(rules)
            session = SimulationSession(
                _configure(config, shape, width, height, len(lifeforms)),
                lifeforms,
                auto_pause=False,
            )
            session.run(120)
            palette = render.build_palette(lifeforms)
            area = pygame.Rect(i * (TILE + GAP), 0, TILE, TILE)
            fitted = render.fit_grid(shape, width, height, area)
            drawn_w, drawn_h = fitted.pixel_size
            layout = render.GridLayout(
                shape,
                width,
                height,
                fitted.cell_size,
                area.x + (TILE - drawn_w) // 2,
                area.y + (TILE - drawn_h) // 2,
            )
            if shape == "square":
                render.render_square(
                    surface, session.grid, palette, layout.cell_size, layout.left, layout.top
                )
            else:
                render.GeometricRenderer(BACKGROUND_COLOR).draw(
                    surface, session.grid, palette, layout
                )
        pygame.image.save(surface, str(path))
    finally:
        pygame.quit()


def surfaces(config: Config, path: Path) -> None:
    """Every surface with three species on it, each under its name."""
    from latticelife.ui.torus.view import TorusView, create_offscreen_context  # the [torus] extra

    pygame.init()
    pygame.display.set_mode((1, 1))
    tile_w, tile_h = SURFACE_TILE
    rows = -(-len(SURFACES) // 3)
    picture = pygame.Surface((3 * tile_w + 2 * GAP, rows * tile_h + (rows - 1) * GAP))
    picture.fill(BACKGROUND_COLOR)
    font = FontManager().get("base")
    ctx = create_offscreen_context()
    try:
        for i, surface in enumerate(SURFACES):
            width, height, camera = SURFACE_TILES[surface]
            lifeforms = _lifeforms(HYPERBOLIC_RULES if camera is None else LIFE_RULES)
            session = SimulationSession(
                _configure(config, "square", width, height, len(lifeforms), surface=surface),
                lifeforms,
                auto_pause=False,
            )
            session.run(70)
            palette = render.build_palette(lifeforms)
            corner = (i % 3 * (tile_w + GAP), i // 3 * (tile_h + GAP))
            label = font.render(surface_label(surface), True, CHART_AXIS_COLOR)
            area = pygame.Rect(corner, SURFACE_TILE)
            area = pygame.Rect(area.x, area.y + 20, area.width, area.height - 20)
            if camera is None:
                layout = render.fit_grid("square", width, height, area.inflate(0, -16), surface)
                layout = replace(layout, left=area.centerx - layout.diameter // 2)
                render.GeometricRenderer(BACKGROUND_COLOR).draw(
                    picture, session.grid, palette, layout
                )
            else:
                view = TorusView(BACKGROUND_COLOR, ctx=ctx)
                view.camera.auto_rotate = False
                view.camera.azimuth, view.camera.elevation, view.camera.distance = camera
                view.draw(picture, area, session.grid, palette)
                view.release()
            picture.blit(label, label.get_rect(midtop=(area.centerx, corner[1] + 2)))
        pygame.image.save(picture, str(path))
    finally:
        ctx.release()
        pygame.quit()


def ui_square(config: Config, path: Path) -> None:
    _app_shot(
        _configure(config, "square", 50, 50, 2),
        _lifeforms(("B3/S23", "B36/S23")),
        80,
        path,
    )


def ui_hexagon(config: Config, path: Path) -> None:
    _app_shot(
        _configure(config, "hexagon", 50, 50, 3),
        _lifeforms(("B2/S34", "B24/S34", "B2/S345")),
        100,
        path,
    )


def ui_triangle(config: Config, path: Path) -> None:
    _app_shot(
        _configure(config, "triangle", 60, 50, 3),
        _lifeforms(("B34/S345", "B45/S3456", "B4/S345")),
        100,
        path,
    )


def ui_torus(config: Config, path: Path) -> None:
    _app_shot(
        _configure(config, "hexagon", 50, 50, 3),
        _lifeforms(("B2/S34", "B24/S34", "B2/S345")),
        100,
        path,
        torus=(0.7, 0.45, 3.4),
    )


def ui_double_torus(config: Config, path: Path) -> None:
    _app_shot(
        _configure(config, "square", 60, 40, 2, surface="double-torus"),
        _lifeforms(("B3/S23", "B36/S23")),
        90,
        path,
    )


def ui_hyperbolic(config: Config, path: Path) -> None:
    _app_shot(
        _configure(config, "square", 50, 50, 3, surface="hyperbolic"),
        _lifeforms(HYPERBOLIC_RULES),
        80,
        path,
    )


def ui_help(config: Config, path: Path) -> None:
    _app_shot(
        _configure(config, "square", 50, 50, 1),
        _lifeforms(("B3/S23",)),
        40,
        path,
        hints=True,
    )


def ui_alert(config: Config, path: Path) -> None:
    # Nothing is born and everything survives on a grid over the stasis occupancy: the stasis
    # alert fires at once and pauses the run.
    frozen = Lifeform(id=1, rule=Rule(birth=set(), survive=set(range(9))))
    _app_shot(_configure(config, "square", 50, 50, 1, density=0.85), [frozen], 5, path)


SHOTS: dict[str, Callable[[Config, Path], None]] = {
    "banner": banner,
    "surfaces": surfaces,
    "ui-square": ui_square,
    "ui-hexagon": ui_hexagon,
    "ui-triangle": ui_triangle,
    "ui-torus": ui_torus,
    "ui-double-torus": ui_double_torus,
    "ui-hyperbolic": ui_hyperbolic,
    "ui-help": ui_help,
    "ui-alert": ui_alert,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", help=f"which images (default all): {', '.join(SHOTS)}")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)
    if unknown := [name for name in args.names if name not in SHOTS]:
        parser.error(f"unknown image(s): {', '.join(unknown)}; choose from {', '.join(SHOTS)}")

    config = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name in args.names or SHOTS:
        path = args.out / f"{name}.png"
        try:
            SHOTS[name](config, path)
        except Exception as exc:  # one failing shot (no OpenGL, say) must not cost the rest
            print(f"  {name}: FAILED ({exc})")
            failed += 1
            continue
        print(f"  {name}: {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
