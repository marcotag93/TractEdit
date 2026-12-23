# -*- coding: utf-8 -*-
"""Essential unit tests for 3D covert info, picking math, and hover highlights."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import vtk
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QMainWindow, QTreeWidget, QTreeWidgetItem, QWidget
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

from tractedit_pkg.mesh.covert_info import (
    SceneTarget,
    display_to_world,
    format_target_plain,
    format_target_tooltip_html,
    halo_color_for,
    mesh_hierarchy_path,
    point_to_polyline_screen_distance,
    polydata_area_mm2,
    polyline_length_mm,
    polyline_screen_candidates,
    screen_aabb_contains,
    world_to_display,
)
from tractedit_pkg.ui.scene_hover import MOVE_DEADZONE_PX, SceneHoverController


def _vtk_camera_context(parallel: bool = False):
    renderer = vtk.vtkRenderer()
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(True)
    window.SetSize(400, 300)
    window.AddRenderer(renderer)
    camera = renderer.GetActiveCamera()
    camera.SetPosition(0.0, 0.0, 100.0)
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    camera.SetViewUp(0.0, 1.0, 0.0)
    camera.SetClippingRange(1.0, 500.0)
    if parallel:
        camera.ParallelProjectionOn()
        camera.SetParallelScale(30.0)
    else:
        camera.ParallelProjectionOff()
        camera.SetViewAngle(30.0)

    aspect = 400.0 / 300.0
    vtk_mat = camera.GetCompositeProjectionTransformMatrix(aspect, -1.0, 1.0)
    mat = np.array(
        [[vtk_mat.GetElement(r, c) for c in range(4)] for r in range(4)],
        dtype=np.float64,
    )
    viewport = (0.0, 0.0, 1.0, 1.0)
    win_size = (400, 300)
    cam_pos = np.asarray(camera.GetPosition(), dtype=np.float64)
    view_dir = np.asarray(camera.GetDirectionOfProjection(), dtype=np.float64)
    return renderer, window, mat, viewport, win_size, cam_pos, view_dir


def test_covert_info_module_has_no_top_level_pyqt6_import():
    source_path = (
        Path(__file__).resolve().parents[1]
        / "tractedit_pkg"
        / "mesh"
        / "covert_info.py"
    )
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("PyQt6")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("PyQt6")


def test_mesh_hierarchy_path_handles_nesting_and_cycles():
    layers = {
        "root": {"display_name": "Brain.obj", "parent_id": None},
        "mid": {"display_name": "Left_Hemi", "parent_id": "root"},
        "leaf": {"display_name": "Hippocampus", "parent_id": "mid"},
        "cyc_a": {"display_name": "A", "parent_id": "cyc_b"},
        "cyc_b": {"display_name": "B", "parent_id": "cyc_a"},
    }
    assert mesh_hierarchy_path(layers, "root") == ("Brain.obj",)
    assert mesh_hierarchy_path(layers, "leaf") == (
        "Brain.obj",
        "Left_Hemi",
        "Hippocampus",
    )
    assert mesh_hierarchy_path(layers, "missing") == ()
    assert set(mesh_hierarchy_path(layers, "cyc_a")) == {"A", "B"}


def test_polyline_length_and_polydata_area_calculations():
    pts = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [3.0, 4.0, 12.0]])
    assert polyline_length_mm(pts) == pytest.approx(17.0)
    assert polyline_length_mm(np.array([[1.0, 2.0, 3.0]])) == 0.0

    # Two right triangles forming a 4 x 3 rectangle -> exact area 12.0 mm^2.
    coords = np.array(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 3.0, 0.0], [0.0, 3.0, 0.0]],
        dtype=np.float64,
    )
    vtk_pts = vtk.vtkPoints()
    vtk_pts.SetData(numpy_to_vtk(coords, deep=True))
    polys = vtk.vtkCellArray()
    polys.SetData(
        numpy_to_vtkIdTypeArray(np.array([0, 3, 6], dtype=np.int64), deep=True),
        numpy_to_vtkIdTypeArray(np.array([0, 1, 2, 0, 2, 3], dtype=np.int64), deep=True),
    )
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(vtk_pts)
    polydata.SetPolys(polys)
    assert polydata_area_mm2(polydata) == pytest.approx(12.0)


@pytest.mark.parametrize("parallel", [False, True])
def test_world_display_projection_matches_vtk_and_round_trips(parallel):
    renderer, _window, mat, viewport, win_size, _, _ = _vtk_camera_context(parallel=parallel)
    test_points = np.array(
        [
            [0.0, 0.0, 0.0],
            [12.5, -7.25, 10.0],
            [-18.0, 14.0, -25.0],
        ],
        dtype=np.float64,
    )
    disp, depth01, w = world_to_display(test_points, mat, viewport, win_size)
    assert np.all(w > 0.0)
    for idx, pt in enumerate(test_points):
        renderer.SetWorldPoint(float(pt[0]), float(pt[1]), float(pt[2]), 1.0)
        renderer.WorldToDisplay()
        expected = renderer.GetDisplayPoint()
        assert disp[idx, 0] == pytest.approx(expected[0], abs=1e-3)
        assert disp[idx, 1] == pytest.approx(expected[1], abs=1e-3)
        assert depth01[idx] == pytest.approx(expected[2], abs=1e-5)

        unprojected = display_to_world(
            float(disp[idx, 0]),
            float(disp[idx, 1]),
            float(depth01[idx]),
            mat,
            viewport,
            win_size,
        )
        assert unprojected is not None
        np.testing.assert_allclose(unprojected, pt, atol=1e-4)


def test_polyline_screen_distance_hit_miss_and_near_plane_straddle():
    _, _window, mat, viewport, win_size, cam_pos, view_dir = _vtk_camera_context(parallel=False)
    line = np.array([[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64)
    disp_mid, _, _ = world_to_display(np.array([[0.0, 0.0, 0.0]]), mat, viewport, win_size)
    cx, cy = float(disp_mid[0, 0]), float(disp_mid[0, 1])

    assert screen_aabb_contains((-10, 10, 0, 0, 0, 0), (cx, cy), mat, viewport, win_size, 5.0)
    assert not screen_aabb_contains((-10, 10, 0, 0, 0, 0), (0.0, 0.0), mat, viewport, win_size, 1.0)

    hit = point_to_polyline_screen_distance(
        line, (cx, cy + 3.0), mat, viewport, win_size, cam_pos, view_dir
    )
    assert hit is not None
    dist_px, depth_mm, world_hit = hit
    assert dist_px == pytest.approx(3.0, abs=1e-3)
    assert depth_mm == pytest.approx(100.0, abs=1e-3)
    np.testing.assert_allclose(world_hit, [0.0, 0.0, 0.0], atol=1e-3)

    # Segment crossing behind camera (z=150 behind cam at z=100) must not crash or NaN.
    straddling = np.array([[0.0, 0.0, 150.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    straddle_hit = point_to_polyline_screen_distance(
        straddling, (cx, cy), mat, viewport, win_size, cam_pos, view_dir
    )
    assert straddle_hit is not None
    assert np.isfinite(straddle_hit[0]) and np.isfinite(straddle_hit[1])


def test_polyline_screen_candidates_ranks_front_layer_before_closer_back_segment():
    _, _window, mat, viewport, win_size, cam_pos, view_dir = _vtk_camera_context(parallel=False)
    disp_origin, _, _ = world_to_display(np.array([[0.0, 0.0, 0.0]]), mat, viewport, win_size)
    cx, cy = float(disp_origin[0, 0]), float(disp_origin[0, 1])

    # Back segment passes directly under cursor (y=0, z=-20); front segment sits ~2px away (y=0.3, z=10).
    wrapped = np.array(
        [
            [-10.0, 0.3, 10.0],
            [10.0, 0.3, 10.0],
            [10.0, 0.0, -20.0],
            [-10.0, 0.0, -20.0],
        ],
        dtype=np.float64,
    )
    candidates = polyline_screen_candidates(
        wrapped, (cx, cy), mat, viewport, win_size, cam_pos, view_dir, max_dist_px=12.0
    )
    assert len(candidates) == 2
    front_dist, front_depth, front_world, front_proj = candidates[0]
    back_dist, back_depth, _, _ = candidates[1]
    assert front_depth == pytest.approx(90.0, abs=1e-2)
    assert back_depth == pytest.approx(120.0, abs=1e-2)
    assert back_dist < front_dist <= 12.0
    assert front_world[2] == pytest.approx(10.0, abs=1e-2)
    disp_front, _, _ = world_to_display(np.array([front_world]), mat, viewport, win_size)
    assert front_proj[0] == pytest.approx(float(disp_front[0, 0]), abs=1e-2)
    assert front_proj[1] == pytest.approx(float(disp_front[0, 1]), abs=1e-2)
    assert (
        polyline_screen_candidates(
            wrapped, (0.0, 0.0), mat, viewport, win_size, cam_pos, view_dir, max_dist_px=2.0
        )
        == []
    )


def test_tooltip_formatting_escapes_html_and_picks_contrasting_halo():
    target = SceneTarget(
        kind="mesh_polyline",
        mesh_id="m1",
        item_id="p1",
        name="<SLF>&\"1\"",
        hierarchy=("Brain.obj", "Left <H>", "Polylines"),
        color=(0.98, 0.98, 0.98),
        metrics=("42 vertices · 18.4 mm",),
    )
    html_dark = format_target_tooltip_html(target, is_dark=True)
    html_light = format_target_tooltip_html(target, is_dark=False, show_hint=False)
    assert "&lt;SLF&gt;&amp;&quot;1&quot;" in html_dark
    assert "<SLF>" not in html_dark
    assert "Double-click to locate" in html_dark
    assert "Double-click to locate" not in html_light
    assert "Brain.obj › Left &lt;H&gt; › Polylines" in html_dark
    assert format_target_plain(target) == 'Polyline: <SLF>&"1" (Brain.obj › Left <H> › Polylines)'

    # White line gets cyan halo; dark line gets light halo.
    assert halo_color_for((0.98, 0.98, 0.98))[2] > halo_color_for((0.98, 0.98, 0.98))[0]
    assert halo_color_for((0.1, 0.1, 0.8))[0] > 0.85


def test_build_target_info_includes_cortical_overlay_readout_only_on_vertex_pick():
    from tractedit_pkg.mesh.covert_info import build_target_info

    mw = SimpleNamespace(
        mesh_layers={
            "m1": {
                "id": "m1",
                "display_name": "sub-01_lh.pial",
                "point_count": 3,
                "polygon_count": 1,
                "coordinate_system": "RAS",
                "color": (0.8, 0.8, 0.8),
                "cortical_overlay": np.zeros((3, 4), dtype=np.uint8),
                "cortical_overlay_info": {
                    "kind": "parcellation",
                    "name": "lh.aparc.annot",
                    "metric_label": "lh.aparc",
                    "unit": "",
                    "colormap": "viridis",
                    "hemisphere": "LH",
                    "label_indices": np.array([0, 1, 2], dtype=np.int64),
                    "label_names": {0: "precentral", 1: "pars<opercularis>", 2: "unknown"},
                },
            }
        }
    )
    # Tree hover (no vertex_id) keeps standard mesh metrics only.
    tree_target = build_target_info(mw, "mesh", "m1", "m1")
    assert len(tree_target.metrics) == 2

    # 3D vertex hover prepends the parcel readout and escapes HTML safely.
    hit_target = build_target_info(mw, "mesh", "m1", "m1", vertex_id=1)
    assert hit_target.metrics[0] == "LH · pars<opercularis>"
    html = format_target_tooltip_html(hit_target, is_dark=True)
    assert "LH · pars&lt;opercularis&gt;" in html
    assert "<opercularis>" not in html


def test_nearest_cell_vertex_uses_world_ras_metric_across_arbitrary_affines():
    pts = vtk.vtkPoints()
    pts.SetData(
        numpy_to_vtk(
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), deep=True
        )
    )
    cells = vtk.vtkCellArray()
    cells.SetData(3, numpy_to_vtkIdTypeArray(np.array([0, 1, 2], dtype=np.int64), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)

    # Sheared affine where local-space and world-RAS nearest vertices differ.
    sheared = np.array(
        [[1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    hit_world = (sheared @ np.array([0.1, 0.55, 0.0, 1.0]))[:3]
    assert SceneHoverController._nearest_cell_vertex(poly, 0, hit_world, sheared) == 1

    # LPS flips X and Y: local vertex 1=(1,0,0) maps to world (-1,0,0).
    lps = np.diag([-1.0, -1.0, 1.0, 1.0])
    assert (
        SceneHoverController._nearest_cell_vertex(poly, 0, np.array([-0.9, 0.0, 0.0]), lps) == 1
    )


def test_view_menu_exposes_3d_hover_info_toggle(qapp):
    from .test_information_architecture import _make_ia_window

    window, _ = _make_ia_window()
    try:
        toggled = []
        window._toggle_hover_info_3d = lambda checked: toggled.append(checked)
        assert hasattr(window, "hover_info_action")
        assert window.hover_info_action.isCheckable()
        assert window.hover_info_action.isChecked()

        view_menu = window.menuBar().actions()[2].menu()
        assert window.hover_info_action in view_menu.actions()

        window.hover_info_action.trigger()
        assert toggled == [False]
        assert not window.hover_info_action.isChecked()
    finally:
        window.close()


def test_hover_controller_deadzone_locate_and_commit_guard(qapp):
    mw = QMainWindow()
    tree = QTreeWidget(mw)
    search = SimpleNamespace(text=MagicMock(return_value="xyz"), clear=MagicMock())
    vtk_widget = QWidget(mw)
    vtk_widget.resize(200, 200)

    root = QTreeWidgetItem(tree, ["Meshes"])
    mesh_item = QTreeWidgetItem(root, ["Brain.obj"])
    mesh_item.setData(0, Qt.ItemDataRole.UserRole, {"type": "mesh", "id": "m1"})
    poly_group = QTreeWidgetItem(mesh_item, ["Polylines (1)"])
    poly_item = QTreeWidgetItem(poly_group, ["Sulcus A"])
    poly_item.setData(
        0,
        Qt.ItemDataRole.UserRole,
        {"type": "mesh_polyline", "id": "m1", "component": "p1"},
    )
    root.setExpanded(False)
    mesh_item.setExpanded(False)
    poly_group.setExpanded(False)
    poly_item.setHidden(True)

    def clear_search():
        search.text.return_value = ""
        poly_item.setHidden(False)

    search.clear.side_effect = clear_search

    scene = vtk.vtkRenderer()
    mw.data_tree_widget = tree
    mw.data_dock_widget = None
    mw.data_panel_manager = SimpleNamespace(
        search=search,
        on_data_item_selected=MagicMock(),
    )
    mw.mesh_layers = {
        "m1": {
            "id": "m1",
            "display_name": "Brain.obj",
            "visible": True,
            "opacity": 1.0,
            "color": (0.8, 0.8, 0.8),
            "point_count": 3,
            "polygon_count": 1,
            "coordinate_system": "RAS",
            "source_bounds": (0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
            "source_to_ras": np.eye(4),
            "presentation": {"surface": {"enabled": True}},
        }
    }
    mw.standalone_polylines = []
    mw._session_busy = False
    mw._shutdown_requested = False
    mw._mesh_commit_active = False
    mw._data_panel_update_pending = False
    mw.mesh_polyline_manager = SimpleNamespace(
        active=False,
        io_busy=False,
        actors={},
        _record=lambda m, i: None,
    )
    mw.vtk_panel = SimpleNamespace(
        scene=scene,
        render_window=None,
        vtk_widget=vtk_widget,
        mesh_actors={"m1": vtk.vtkActor()},
        _is_interacting=False,
        _is_render_window_ready=lambda _rw: False,
        _release_mesh_component=lambda _a: None,
        update_status=MagicMock(),
    )

    controller = SceneHoverController(mw)
    try:
        controller.attach_vtk_widget(vtk_widget)
        controller.attach_tree(tree)
        assert vtk_widget.hasMouseTracking()
        assert tree.hasMouseTracking()

        target = SceneTarget(
            kind="mesh_polyline",
            mesh_id="m1",
            item_id="p1",
            name="Sulcus A",
            hierarchy=("Brain.obj", "Polylines"),
            color=(1.0, 0.0, 0.0),
            metrics=("10 vertices · 5.0 mm",),
        )
        assert controller.locate_in_data_panel(target)
        assert search.clear.called
        assert root.isExpanded() and mesh_item.isExpanded() and poly_group.isExpanded()
        assert tree.currentItem() is poly_item
        assert poly_item.isSelected()

        # Deadzone suppresses hover reset for tiny cursor tremor; large move clears it.
        controller._hover_target = target
        controller._hover_source = "3d"
        controller._shown_pos = QPoint(50, 50)
        small_move = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(50 + MOVE_DEADZONE_PX - 1, 50),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        controller.eventFilter(vtk_widget, small_move)
        assert controller._hover_target is target

        big_move = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(50 + MOVE_DEADZONE_PX + 10, 50),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        controller.eventFilter(vtk_widget, big_move)
        assert controller._hover_target is None
        assert controller._dwell_timer.isActive()

        # _mesh_commit_active guards sync_tree_selection from adding actors mid-transaction.
        mw._mesh_commit_active = True
        controller.sync_tree_selection(allow_mesh_ping=True, render=False)
        assert not controller.highlight_actors()

        # locate_in_data_panel clears search when only an ancestor row is hidden.
        search.clear.reset_mock()
        search.text.return_value = "other"
        mesh_item.setHidden(True)
        poly_item.setHidden(False)

        def clear_ancestor_search():
            search.text.return_value = ""
            mesh_item.setHidden(False)

        search.clear.side_effect = clear_ancestor_search
        assert controller.locate_in_data_panel(target)
        assert search.clear.called
        assert not mesh_item.isHidden()

        # KeyPress and RightButton clear active 3D hover with render=True.
        from PyQt6.QtGui import QKeyEvent

        rendered_flags: list[bool] = []
        orig_clear = controller.clear_hover

        def spy_clear(*, render: bool = True):
            rendered_flags.append(render)
            orig_clear(render=False)

        controller.clear_hover = spy_clear
        controller._hover_target = target
        controller._hover_source = "3d"
        controller.eventFilter(
            vtk_widget,
            QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier),
        )
        assert rendered_flags == [True]

        controller._hover_target = target
        controller._hover_source = "3d"
        controller.eventFilter(
            vtk_widget,
            QMouseEvent(
                QEvent.Type.MouseButtonPress,
                QPointF(10.0, 10.0),
                Qt.MouseButton.RightButton,
                Qt.MouseButton.RightButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        assert rendered_flags == [True, True]

        # Moving over empty tree viewport space clears active tree hover.
        tree.resize(200, 300)
        controller.clear_hover = orig_clear
        controller._hover_target = target
        controller._hover_source = "tree"
        empty_move = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(5.0, 280.0),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        assert tree.itemAt(empty_move.position().toPoint()) is None
        controller.eventFilter(tree.viewport(), empty_move)
        assert controller._hover_target is None
        assert controller._hover_source is None
    finally:
        controller.close()
        mw.close()
