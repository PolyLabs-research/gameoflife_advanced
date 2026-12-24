"""Surfaces through the real App: the hyperbolic disc is edited where it is drawn, the joined
sides are marked round the grid, the strip says what the surface is, and V knows which surfaces
have a shape in space."""

import sys
import types
from dataclasses import replace

import numpy as np
import pygame
import pytest

from latticelife.core.surfaces import SURFACES
from latticelife.session.alerts import Alert, AlertKind
from latticelife.ui import render, seams
from latticelife.ui.app import CHART_AXIS_COLOR


@pytest.fixture
def fake_3d(monkeypatch):
    """Stands in for the 3D view, so that no OpenGL is needed."""

    class View:
        dragging = False

        def __init__(self, background, ctx=None):
            self.drawn = []

        def draw(self, surface, area, grid, palette):
            self.drawn.append(grid.surface)

        def handle_event(self, event, area):
            return False

        def release(self):
            pass

    context = lambda: types.SimpleNamespace(release=lambda: None)  # noqa: E731
    module = types.SimpleNamespace(TorusView=View, create_offscreen_context=context)
    monkeypatch.setitem(sys.modules, "latticelife.ui.torus.view", module)


def _strip_text(app) -> np.ndarray:
    """Where the status strip holds text of the note's colour."""
    strip = pygame.surfarray.array3d(app.screen.subsurface(app._status_strip())).astype(int)
    return np.all(np.abs(strip - CHART_AXIS_COLOR) <= 30, axis=-1)


@pytest.mark.parametrize("shape", ["square", "hexagon", "triangle"])
def test_a_click_toggles_the_cell_of_the_disc_drawn_under_it(make_app, ui, shape):
    app = make_app(grid={"shape": shape, "width": 20, "height": 16, "surface": "hyperbolic"})
    app.session.paused = True
    grid = app.session.grid
    grid.occupancy[:] = 0
    u = ui(app)
    u.frame()
    layout = app._grid_layout()
    for index in (0, 1, 3, 9):
        x, y = layout.cell_center(*divmod(index, 20))
        point = (round(x), round(y))
        u.click(point)
        assert np.flatnonzero(grid.occupancy).tolist() == [index]
        assert tuple(app.screen.get_at(point))[:3] == render.ALIVE_COLORS[0]
        u.click(point)
        assert not grid.occupancy.any()
    u.click((layout.left + 2, layout.top + 2))  # in the corner, outside the circle
    assert not grid.occupancy.any()


def test_the_sides_that_are_joined_are_marked_in_the_window(make_app, ui):
    """Left and right of a torus alike, of a Klein bottle upside down; nothing over the panel or
    the chart."""
    for surface in ("torus", "klein"):
        app = make_app(grid={"surface": surface})
        app.session.paused = True
        ui(app).frame()
        layout = app._grid_layout()
        box = layout.rect
        rows = [box.top + round((r + 0.5) * box.height / 50) for r in range(50)]
        left = [app.screen.get_at((box.left - seams.OUTSET, y))[:3] for y in rows]
        right = [app.screen.get_at((box.right + seams.OUTSET - 1, y))[:3] for y in rows]
        assert len(set(left)) == 50
        assert right == (left if surface == "torus" else left[::-1])
        assert box.left - seams.REACH > app.layout.panel_width
        assert box.top - seams.REACH > app.layout.chart_rect().bottom


def test_the_strip_says_what_the_surface_is_until_an_alert_needs_it(make_app, ui):
    app = make_app(grid={"surface": "klein"})
    app.session.paused = True
    u = ui(app)
    u.frame()
    assert _strip_text(app).sum() > 100
    app.session.alert = Alert(AlertKind.STASIS, "Stasis")
    u.frame()
    assert _strip_text(app).sum() < 20


def test_new_draws_rules_for_the_surfaces_neighbour_count(make_app, ui):
    app = make_app(grid={"surface": "hyperbolic", "width": 10, "height": 10})
    u = ui(app)
    named = set()
    for _ in range(40):
        u.key(pygame.K_n, "n")
        rule = app.lifeforms[0].rule
        named |= rule.birth | rule.survive
        assert app.session.grid.surface == "hyperbolic"
    assert named == set(range(13))  # 0 to 12 neighbours


@pytest.mark.parametrize("surface", [s for s in SURFACES if s != "hyperbolic"])
def test_v_shows_every_surface_that_has_a_shape(make_app, ui, fake_3d, surface):
    app = make_app(grid={"surface": surface})
    u = ui(app)
    u.key(pygame.K_v, "v")
    u.frame()
    assert app.view_mode == "3D" and app.torus_view.drawn[-1] == surface


def test_v_says_why_there_is_no_3d_view_of_the_hyperbolic_plane(make_app, ui, fake_3d):
    app = make_app(grid={"surface": "hyperbolic"})
    u = ui(app)
    u.key(pygame.K_v, "v")
    assert app.view_mode == "2D" and app.torus_view is None
    assert "No 3D view" in app.torus_status and "Hilbert" in app.torus_status


def test_applying_the_hyperbolic_plane_in_3d_goes_back_to_2d(make_app, ui, fake_3d):
    app = make_app()
    u = ui(app)
    u.key(pygame.K_v, "v")
    assert app.view_mode == "3D"
    config = replace(app.config, grid=app.config.grid.join_as("hyperbolic"))
    app._apply_settings(config, app.lifeforms)
    u.frame()
    assert app.view_mode == "2D" and app.torus_view is None
    assert "No 3D view" in app.torus_status
    # The disc is drawn that very frame.
    layout = app._grid_layout()
    middle = tuple(round(v) for v in layout.cell_center(0, 0))
    assert tuple(app.screen.get_at(middle))[:3] != (18, 18, 24)
