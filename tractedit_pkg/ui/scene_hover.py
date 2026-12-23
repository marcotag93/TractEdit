# -*- coding: utf-8 -*-
"""Bidirectional 3D hover info, highlight overlays, and Data Panel locate."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import vtk
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QItemSelectionModel, QObject, QPoint, Qt, QTimer
from PyQt6.QtWidgets import QAbstractItemView, QApplication, QToolTip

from ..mesh.covert_info import (
    SceneTarget,
    build_target_info,
    display_to_world,
    format_target_plain,
    format_target_tooltip_html,
    halo_color_for,
    polyline_screen_candidates,
    screen_aabb_contains,
)
from ..mesh.overlays import mesh_geometry_key, mesh_ras_bounds
from ..render_batch import request_render
from ..utils import iter_tree_items

if TYPE_CHECKING:
    from ..main_window import MainWindow

logger = logging.getLogger(__name__)

HOVER_DWELL_MS = 300
MOVE_DEADZONE_PX = 6
PING_DURATION_MS = 1200
MAX_SELECTION_HIGHLIGHTS = 32
MAX_HOVER_LOCATOR_CELLS = 1_500_000
MAX_CACHED_LOCATORS = 24
HOVER_INFO_SETTINGS_KEY = "view/hover_info_3d"
_MESH_HIGHLIGHT_COLOR = (0.267, 0.796, 0.843)
_TOOLTIP_DURATION_MS = 15000


class SceneHoverController(QObject):
    """Manage 3D hover tooltips, bidirectional highlights, and 3D-to-tree locate."""

    def __init__(self, main_window: "MainWindow") -> None:
        super().__init__(main_window)
        self.mw = main_window
        self._enabled: bool = True
        self._vtk_widget: Any = None
        self._tree_widget: Any = None
        self._tree_viewport: Any = None

        self._dwell_timer = QTimer(self)
        self._dwell_timer.setSingleShot(True)
        self._dwell_timer.setInterval(HOVER_DWELL_MS)
        self._dwell_timer.timeout.connect(self._on_dwell_timeout)

        self._ping_timer = QTimer(self)
        self._ping_timer.setSingleShot(True)
        self._ping_timer.setInterval(PING_DURATION_MS)
        self._ping_timer.timeout.connect(self._on_ping_timeout)

        self._pending_pos: QPoint | None = None
        self._shown_pos: QPoint | None = None
        self._hover_target: SceneTarget | None = None
        self._hover_source: str | None = None
        self._selection_targets: tuple[SceneTarget, ...] = ()
        self._ping_target: SceneTarget | None = None
        self._last_selected_mesh_id: str | None = None
        self._tooltip_html: str = ""

        self._active_signature: tuple[Any, ...] = ()
        self._highlight_actors: list[vtk.vtkActor] = []
        self._area_cache: dict[tuple[str, int], float] = {}
        self._bounds_cache: dict[tuple[str, int, tuple[int, ...]], tuple[float, ...]] = {}

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        value = bool(enabled)
        if self._enabled == value:
            return
        self._enabled = value
        if not value:
            self.clear_hover(render=True)

    def attach_vtk_widget(self, widget: Any) -> None:
        if widget is None or widget is self._vtk_widget:
            return
        self._detach_vtk_widget()
        self._vtk_widget = widget
        widget.setMouseTracking(True)
        widget.installEventFilter(self)

    def attach_tree(self, tree: Any) -> None:
        if tree is None or tree is self._tree_widget:
            return
        self._detach_tree()
        self._tree_widget = tree
        tree.setMouseTracking(True)
        tree.itemEntered.connect(self._on_tree_item_entered)
        viewport = tree.viewport()
        if viewport is not None:
            self._tree_viewport = viewport
            viewport.installEventFilter(self)

    def _detach_vtk_widget(self) -> None:
        if self._vtk_widget is not None and not sip.isdeleted(self._vtk_widget):
            try:
                self._vtk_widget.removeEventFilter(self)
            except RuntimeError:
                pass
        self._vtk_widget = None

    def _detach_tree(self) -> None:
        if self._tree_viewport is not None and not sip.isdeleted(self._tree_viewport):
            try:
                self._tree_viewport.removeEventFilter(self)
            except RuntimeError:
                pass
        if self._tree_widget is not None and not sip.isdeleted(self._tree_widget):
            try:
                self._tree_widget.itemEntered.disconnect(self._on_tree_item_entered)
            except (TypeError, RuntimeError):
                pass
        self._tree_viewport = None
        self._tree_widget = None

    def _has_pickable_content(self) -> bool:
        return bool(
            getattr(self.mw, "mesh_layers", None)
            or getattr(self.mw, "standalone_polylines", None)
        )

    def _can_interact_3d(self, *, ignore_interacting: bool = False) -> bool:
        mw = self.mw
        if (
            getattr(mw, "_session_busy", False)
            or getattr(mw, "_shutdown_requested", False)
            or getattr(mw, "_mesh_commit_active", False)
        ):
            return False
        panel = getattr(mw, "vtk_panel", None)
        if panel is None or (
            not ignore_interacting and getattr(panel, "_is_interacting", False)
        ):
            return False
        poly_mgr = getattr(mw, "mesh_polyline_manager", None)
        if poly_mgr is not None and (poly_mgr.active or poly_mgr.io_busy):
            return False
        return self._has_pickable_content()

    def eventFilter(self, watched: Any, event: QEvent) -> bool:
        kind = event.type()
        if watched is self._tree_viewport:
            if kind in (QEvent.Type.Leave, QEvent.Type.Hide):
                if self._hover_source == "tree":
                    self.set_tree_hover(None, render=True)
            elif (
                kind == QEvent.Type.MouseMove
                and self._hover_source == "tree"
                and self._tree_widget is not None
                and not sip.isdeleted(self._tree_widget)
                and self._tree_widget.itemAt(event.position().toPoint()) is None
            ):
                self.set_tree_hover(None, render=True)
            return False

        if watched is not self._vtk_widget:
            return False

        if kind == QEvent.Type.MouseMove:
            if event.buttons() != Qt.MouseButton.NoButton:
                self.clear_hover(render=False)
                return False
            if not self._enabled or not self._can_interact_3d():
                self.clear_hover(render=False)
                return False
            if (
                QApplication.activePopupWidget() is not None
                or QApplication.activeModalWidget() is not None
            ):
                self.clear_hover(render=False)
                return False
            pos = event.position().toPoint()
            if (
                self._hover_source == "3d"
                and self._shown_pos is not None
                and (pos - self._shown_pos).manhattanLength() <= MOVE_DEADZONE_PX
            ):
                return False
            if self._hover_source == "3d":
                self.clear_hover(render=True)
            self._pending_pos = pos
            self._dwell_timer.start()
            return False

        if kind == QEvent.Type.MouseButtonDblClick:
            if (
                event.button() == Qt.MouseButton.LeftButton
                and event.modifiers() == Qt.KeyboardModifier.NoModifier
                and self._can_interact_3d(ignore_interacting=True)
            ):
                self.clear_hover(render=False)
                target = self.pick_at(event.position().toPoint(), for_click=True)
                if target is not None and self.locate_in_data_panel(target):
                    return True
            return False

        if kind in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.Wheel,
            QEvent.Type.Leave,
            QEvent.Type.KeyPress,
            QEvent.Type.FocusOut,
            QEvent.Type.Hide,
        ):
            self._dwell_timer.stop()
            self._pending_pos = None
            if self._hover_source == "3d":
                render = kind in (
                    QEvent.Type.Leave,
                    QEvent.Type.FocusOut,
                    QEvent.Type.Hide,
                    QEvent.Type.KeyPress,
                ) or (
                    kind == QEvent.Type.MouseButtonPress
                    and event.button() == Qt.MouseButton.RightButton
                )
                self.clear_hover(render=render)
            return False

        return False

    def _on_dwell_timeout(self) -> None:
        pos = self._pending_pos
        self._pending_pos = None
        if (
            pos is None
            or not self._enabled
            or not self._can_interact_3d()
            or self._vtk_widget is None
            or sip.isdeleted(self._vtk_widget)
            or QApplication.activePopupWidget() is not None
            or QApplication.activeModalWidget() is not None
        ):
            return
        target = self.pick_at(pos, for_click=False)
        if target is None:
            if self._hover_source == "3d":
                self.clear_hover(render=True)
            return
        self._hover_target = target
        self._hover_source = "3d"
        self._shown_pos = QPoint(pos)
        self._show_tooltip(pos, target)
        self._sync_highlights(render=True)

    def _show_tooltip(self, pos: QPoint, target: SceneTarget) -> None:
        theme = getattr(self.mw, "theme_manager", None)
        is_dark = bool(theme.is_dark_theme()) if theme is not None else True
        html = format_target_tooltip_html(target, is_dark=is_dark, show_hint=True)
        self._tooltip_html = html
        if self._vtk_widget is not None and not sip.isdeleted(self._vtk_widget):
            global_pos = self._vtk_widget.mapToGlobal(pos + QPoint(14, 16))
            QToolTip.showText(
                global_pos,
                html,
                self._vtk_widget,
                self._vtk_widget.rect(),
                _TOOLTIP_DURATION_MS,
            )

    def _hide_tooltip(self) -> None:
        if self._tooltip_html:
            self._tooltip_html = ""
            QToolTip.hideText()

    def clear_hover(self, *, render: bool = True) -> None:
        self._dwell_timer.stop()
        self._pending_pos = None
        self._shown_pos = None
        self._hide_tooltip()
        changed = self._hover_target is not None
        self._hover_target = None
        self._hover_source = None
        if changed:
            self._sync_highlights(render=render)

    def _on_ping_timeout(self) -> None:
        if self._ping_target is not None:
            self._ping_target = None
            self._sync_highlights(render=True)

    def _trigger_mesh_ping(self, target: SceneTarget, *, render: bool = True) -> None:
        self._ping_target = target
        self._ping_timer.start()
        self._sync_highlights(render=render)

    def _on_tree_item_entered(self, item: Any, _column: int) -> None:
        mw = self.mw
        if (
            getattr(mw, "_mesh_commit_active", False)
            or getattr(mw, "_session_busy", False)
            or getattr(mw, "_shutdown_requested", False)
        ):
            return
        poly_mgr = getattr(mw, "mesh_polyline_manager", None)
        if poly_mgr is not None and poly_mgr.active:
            return
        target = self._target_from_tree_item(item)
        self.set_tree_hover(target, render=True)

    def set_tree_hover(self, target: SceneTarget | None, *, render: bool = True) -> None:
        if target is None:
            if self._hover_source == "tree":
                self._hover_target = None
                self._hover_source = None
                self._sync_highlights(render=render)
            return
        if self._hover_source == "3d":
            self._dwell_timer.stop()
            self._hide_tooltip()
            self._shown_pos = None
        if self._hover_source == "tree" and self._hover_target is not None:
            if self._hover_target.key == target.key:
                return
        self._hover_target = target
        self._hover_source = "tree"
        self._sync_highlights(render=render)

    def _target_from_tree_item(self, item: Any) -> SceneTarget | None:
        if item is None or sip.isdeleted(item):
            return None
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(data, dict):
            return None
        itype = data.get("type")
        if itype == "mesh":
            mesh_id = data.get("id")
            if not self._is_mesh_visible(mesh_id):
                return None
            return build_target_info(self.mw, "mesh", mesh_id, mesh_id)
        if itype in ("mesh_polyline", "mesh_polygon", "standalone_polyline"):
            mesh_id = None if itype == "standalone_polyline" else data.get("id")
            identity = data.get("component")
            if not self._is_annotation_visible(mesh_id, identity):
                return None
            return build_target_info(
                self.mw,
                itype,
                mesh_id,
                identity,
                area_cache=self._area_cache,
            )
        return None

    def sync_tree_selection(
        self,
        *,
        allow_mesh_ping: bool = False,
        render: bool = True,
    ) -> None:
        mw = self.mw
        if getattr(mw, "_mesh_commit_active", False) or getattr(
            mw, "_shutdown_requested", False
        ):
            return
        tree = getattr(mw, "data_tree_widget", None)
        if tree is None or sip.isdeleted(tree):
            return
        items = tree.selectedItems()
        selected_annotations: list[SceneTarget] = []
        selected_mesh_id: str | None = None
        for item in items:
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if not isinstance(data, dict):
                continue
            itype = data.get("type")
            if itype == "mesh" and len(items) == 1:
                selected_mesh_id = data.get("id")
            elif itype in ("mesh_polyline", "mesh_polygon", "standalone_polyline"):
                if len(selected_annotations) >= MAX_SELECTION_HIGHLIGHTS:
                    continue
                target = self._target_from_tree_item(item)
                if target is not None:
                    selected_annotations.append(target)

        self._selection_targets = tuple(selected_annotations)
        previous_mesh_id = self._last_selected_mesh_id
        self._last_selected_mesh_id = selected_mesh_id

        if (
            allow_mesh_ping
            and selected_mesh_id is not None
            and selected_mesh_id != previous_mesh_id
            and tree.hasFocus()
            and self._is_mesh_visible(selected_mesh_id)
        ):
            target = build_target_info(mw, "mesh", selected_mesh_id, selected_mesh_id)
            if target is not None:
                self._trigger_mesh_ping(target, render=render)
                return

        if (
            self._ping_target is not None
            and self._ping_target.kind == "mesh"
            and self._ping_target.mesh_id != selected_mesh_id
        ):
            self._ping_timer.stop()
            self._ping_target = None

        self._sync_highlights(render=render)

    def locate_in_data_panel(self, target: SceneTarget) -> bool:
        mw = self.mw
        tree = getattr(mw, "data_tree_widget", None)
        dp_mgr = getattr(mw, "data_panel_manager", None)
        if tree is None or dp_mgr is None or sip.isdeleted(tree):
            return False

        dock = getattr(mw, "data_dock_widget", None)
        if dock is not None and not sip.isdeleted(dock):
            if not dock.isVisible():
                dock.show()
            dock.raise_()

        if getattr(mw, "_data_panel_update_pending", False):
            mw._perform_data_panel_update(refresh_selection=False)

        if target.kind == "mesh":
            expected = {"type": "mesh", "id": target.mesh_id}
        elif target.kind == "standalone_polyline":
            expected = {
                "type": "standalone_polyline",
                "id": target.item_id,
                "component": target.item_id,
            }
        else:
            expected = {
                "type": target.kind,
                "id": target.mesh_id,
                "component": target.item_id,
            }

        def find_item():
            for row in iter_tree_items(tree):
                if row.data(0, Qt.ItemDataRole.UserRole) == expected:
                    return row
            return None

        item = find_item()
        if item is None:
            return False

        def is_hidden_in_tree(node) -> bool:
            cur = node
            while cur is not None:
                if cur.isHidden():
                    return True
                cur = cur.parent()
            return False

        if is_hidden_in_tree(item):
            search = getattr(dp_mgr, "search", None)
            if search is not None and search.text():
                search.clear()
                item = find_item()
                if item is None:
                    return False

        parent = item.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()

        tree.setCurrentItem(item, 0, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        tree.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
        dp_mgr.on_data_item_selected()

        if target.kind == "mesh":
            self._trigger_mesh_ping(target, render=True)

        panel = getattr(mw, "vtk_panel", None)
        if panel is not None:
            panel.update_status(f"Located {format_target_plain(target)}")
        return True

    # ------------------------------------------------------------------
    # 3D Depth-Aware Picking (Polyline > Surface Polygon > Mesh)
    # ------------------------------------------------------------------

    def _is_mesh_visible(self, mesh_id: str | None) -> bool:
        if mesh_id is None:
            return False
        layer = getattr(self.mw, "mesh_layers", {}).get(mesh_id)
        if layer is None or not layer["visible"]:
            return False
        panel = getattr(self.mw, "vtk_panel", None)
        if panel is None or mesh_id not in getattr(panel, "mesh_actors", {}):
            return False
        return bool(layer["opacity"] > 0 and layer["presentation"]["surface"]["enabled"])

    def _is_annotation_visible(self, mesh_id: str | None, identity: str | None) -> bool:
        if not identity:
            return False
        poly_mgr = getattr(self.mw, "mesh_polyline_manager", None)
        if poly_mgr is None:
            return False
        record = poly_mgr._record(mesh_id, identity)
        if record is None or not record.get("visible", False):
            return False
        if mesh_id is not None:
            layer = getattr(self.mw, "mesh_layers", {}).get(mesh_id)
            if layer is None or not layer.get("visible", False):
                return False
        actor = poly_mgr.actors.get(identity)
        return actor is not None and bool(actor.GetVisibility())

    def _camera_context(self, position: QPoint):
        panel = getattr(self.mw, "vtk_panel", None)
        if panel is None:
            return None
        scene = getattr(panel, "scene", None)
        rw = getattr(panel, "render_window", None)
        widget = getattr(panel, "vtk_widget", None)
        if scene is None or rw is None or widget is None:
            return None
        camera = scene.GetActiveCamera()
        if camera is None:
            return None
        rw_w, rw_h = rw.GetSize()
        if rw_w <= 0 or rw_h <= 0:
            return None
        w_w, w_h = max(1, widget.width()), max(1, widget.height())
        dx = float(position.x()) * rw_w / w_w
        dy = float(w_h - position.y() - 1) * rw_h / w_h
        dpr = max(1.0, rw_w / w_w)

        viewport = tuple(float(v) for v in scene.GetViewport())
        aspect = float(scene.GetTiledAspectRatio())
        if not np.isfinite(aspect) or aspect <= 0.0:
            vp_w = max(1.0, (viewport[2] - viewport[0]) * rw_w)
            vp_h = max(1.0, (viewport[3] - viewport[1]) * rw_h)
            aspect = vp_w / vp_h
        vtk_mat = camera.GetCompositeProjectionTransformMatrix(aspect, -1.0, 1.0)
        mat = np.array(
            [[vtk_mat.GetElement(r, c) for c in range(4)] for r in range(4)],
            dtype=np.float64,
        )
        cam_pos = np.asarray(camera.GetPosition(), dtype=np.float64)
        view_dir = np.asarray(camera.GetDirectionOfProjection(), dtype=np.float64)
        norm = float(np.linalg.norm(view_dir))
        if norm <= 0.0:
            return None
        view_dir = view_dir / norm
        return {
            "panel": panel,
            "scene": scene,
            "rw": rw,
            "dx": dx,
            "dy": dy,
            "dpr": dpr,
            "window_size": (int(rw_w), int(rw_h)),
            "viewport": viewport,
            "matrix": mat,
            "cam_pos": cam_pos,
            "view_dir": view_dir,
        }

    @staticmethod
    def _sample_zbuffer(
        ctx: dict[str, Any],
        dx: float | None = None,
        dy: float | None = None,
    ) -> tuple[float | None, bool]:
        rw = ctx["rw"]
        if not isinstance(rw, vtk.vtkRenderWindow):
            return None, False
        try:
            if rw.GetNeverRendered():
                return None, False
            sample_x = ctx["dx"] if dx is None else float(dx)
            sample_y = ctx["dy"] if dy is None else float(dy)
            ix = int(round(sample_x))
            iy = int(round(sample_y))
            rw_w, rw_h = ctx["window_size"]
            if not (0 <= ix < rw_w and 0 <= iy < rw_h):
                return None, False
            arr = vtk.vtkFloatArray()
            ok = rw.GetZbufferData(ix, iy, ix, iy, arr)
            if not ok or arr.GetNumberOfTuples() != 1:
                return None, False
            z = float(arr.GetValue(0))
            if not np.isfinite(z):
                return None, False
            if z >= 1.0 - 1e-6:
                return None, True
            if z <= 1e-6:
                return None, False
            world = display_to_world(
                sample_x, sample_y, z, ctx["matrix"], ctx["viewport"], ctx["window_size"]
            )
            if world is None:
                return None, False
            depth_mm = float(np.dot(world - ctx["cam_pos"], ctx["view_dir"]))
            return depth_mm, False
        except (RuntimeError, ValueError, TypeError, AttributeError):
            return None, False

    def _polyline_bounds(self, identity: str, points: np.ndarray) -> tuple[float, ...]:
        key = (identity, id(points), points.shape)
        cached = self._bounds_cache.get(key)
        if cached is not None:
            return cached
        lo = points.min(axis=0)
        hi = points.max(axis=0)
        bounds = (
            float(lo[0]), float(hi[0]),
            float(lo[1]), float(hi[1]),
            float(lo[2]), float(hi[2]),
        )
        if len(self._bounds_cache) >= 2048:
            self._bounds_cache.clear()
        self._bounds_cache[key] = bounds
        return bounds

    def _is_mesh_translucent(self, panel: Any, mesh_id: str, layer: dict[str, Any]) -> bool:
        if layer["opacity"] < 0.99:
            return True
        pres = getattr(panel, "_mesh_texture_presentations", {}).get(mesh_id)
        return bool(pres is not None and pres.enabled and pres.has_transparency)

    def _get_or_build_mesh_locator(
        self,
        poly_mgr: Any,
        mesh_id: str,
        layer: dict[str, Any],
    ):
        polydata = layer["polydata"]
        n_cells = int(polydata.GetNumberOfCells())
        if n_cells <= 0:
            return None
        locators = getattr(poly_mgr, "_locators", None)
        if locators is None:
            return None
        cache_key = mesh_geometry_key(layer) + (polydata.GetMTime(),)
        cached = locators.get(mesh_id)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        if n_cells <= MAX_HOVER_LOCATOR_CELLS and len(locators) < MAX_CACHED_LOCATORS:
            locator = vtk.vtkStaticCellLocator()
            locator.SetDataSet(polydata)
            locator.BuildLocator()
            locators[mesh_id] = (cache_key, locator)
            return locator
        return None

    @staticmethod
    def _nearest_cell_vertex(
        polydata: vtk.vtkPolyData,
        cell_id: int,
        hit_pt: np.ndarray,
        source_to_ras: np.ndarray | None,
    ) -> int | None:
        if cell_id < 0 or cell_id >= polydata.GetNumberOfCells():
            return None
        cell = polydata.GetCell(cell_id)
        if cell is None:
            return None
        pt_ids = cell.GetPointIds()
        count = pt_ids.GetNumberOfIds()
        if count <= 0:
            return None
        mat = None
        if source_to_ras is not None:
            candidate = np.asarray(source_to_ras, dtype=np.float64)
            if candidate.shape == (4, 4) and not np.array_equal(candidate, np.eye(4)):
                mat = candidate
        hx, hy, hz = float(hit_pt[0]), float(hit_pt[1]), float(hit_pt[2])
        best_pid: int | None = None
        best_dist = float("inf")
        for idx in range(count):
            pid = int(pt_ids.GetId(idx))
            px, py, pz = polydata.GetPoint(pid)
            if mat is not None:
                wx = mat[0, 0] * px + mat[0, 1] * py + mat[0, 2] * pz + mat[0, 3]
                wy = mat[1, 0] * px + mat[1, 1] * py + mat[1, 2] * pz + mat[1, 3]
                wz = mat[2, 0] * px + mat[2, 1] * py + mat[2, 2] * pz + mat[2, 3]
            else:
                wx, wy, wz = px, py, pz
            dist = (wx - hx) ** 2 + (wy - hy) ** 2 + (wz - hz) ** 2
            if dist < best_dist:
                best_dist = dist
                best_pid = pid
        return best_pid

    def _has_non_mesh_3d_props(self, panel: Any) -> bool:
        """Return True if any non-mesh/non-annotation 3D prop can write to the Z-buffer."""
        scene = getattr(panel, "scene", None)
        get_props = getattr(scene, "GetViewProps", None)
        if not callable(get_props):
            return False
        known: set[int] = set()
        for actor in getattr(panel, "mesh_actors", {}).values():
            if actor is not None:
                known.add(id(actor))
        for components in getattr(panel, "_mesh_component_actors", {}).values():
            for actor in components.values():
                if actor is not None:
                    known.add(id(actor))
        poly_mgr = getattr(self.mw, "mesh_polyline_manager", None)
        if poly_mgr is not None:
            for actor in getattr(poly_mgr, "actors", {}).values():
                if actor is None:
                    continue
                known.add(id(actor))
                markers = getattr(actor, "polyline_markers", None)
                if markers is not None:
                    known.add(id(markers))
                patch = getattr(actor, "patch", None)
                if patch is not None:
                    known.add(id(patch))
        for actor in self._highlight_actors:
            known.add(id(actor))
        props = get_props()
        props.InitTraversal()
        prop = props.GetNextProp()
        while prop is not None:
            if (
                isinstance(prop, vtk.vtkProp3D)
                and prop.GetVisibility()
                and id(prop) not in known
            ):
                return True
            prop = props.GetNextProp()
        return False

    def _pick_meshes(
        self,
        ctx: dict[str, Any],
        candidate_ids: list[str],
        *,
        opaque_only: bool = False,
        display_xy: tuple[float, float] | None = None,
    ) -> tuple[str, float, int | None] | None:
        if not candidate_ids:
            return None
        panel = ctx["panel"]
        poly_mgr = getattr(self.mw, "mesh_polyline_manager", None)
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.0005)
        picker.PickFromListOn()
        targets: dict[vtk.vtkActor, str] = {}
        for mesh_id in candidate_ids:
            layer = self.mw.mesh_layers.get(mesh_id)
            actor = panel.mesh_actors.get(mesh_id)
            if layer is None or actor is None:
                continue
            if opaque_only and self._is_mesh_translucent(panel, mesh_id, layer):
                continue
            if layer["polydata"].GetNumberOfCells() <= 0:
                continue
            proxy = vtk.vtkActor()
            pres = getattr(panel, "_mesh_texture_presentations", {}).get(mesh_id)
            mapper = pres.uniform_mapper if pres is not None else actor.GetMapper()
            if mapper is None or mapper.GetInput() is not layer["polydata"]:
                mapper = vtk.vtkPolyDataMapper()
                mapper.SetInputData(layer["polydata"])
            proxy.SetMapper(mapper)
            proxy.SetUserMatrix(actor.GetMatrix())
            picker.AddPickList(proxy)
            locator = self._get_or_build_mesh_locator(poly_mgr, mesh_id, layer)
            if locator is not None:
                picker.AddLocator(locator)
            targets[proxy] = mesh_id
        if not targets:
            return None
        pick_x, pick_y = (
            (ctx["dx"], ctx["dy"])
            if display_xy is None
            else (float(display_xy[0]), float(display_xy[1]))
        )
        if not picker.Pick(pick_x, pick_y, 0.0, ctx["scene"]):
            return None
        if picker.GetCellId() < 0:
            return None
        hit_id = targets.get(picker.GetActor())
        if hit_id is None:
            return None
        hit_pt = np.asarray(picker.GetPickPosition(), dtype=np.float64)
        if not np.isfinite(hit_pt).all():
            return None
        depth_mm = float(np.dot(hit_pt - ctx["cam_pos"], ctx["view_dir"]))
        vertex_id: int | None = None
        hit_layer = self.mw.mesh_layers.get(hit_id)
        if hit_layer is not None and "cortical_overlay" in hit_layer:
            vertex_id = self._nearest_cell_vertex(
                hit_layer["polydata"],
                int(picker.GetCellId()),
                hit_pt,
                hit_layer.get("source_to_ras"),
            )
            if vertex_id is None:
                pid = int(picker.GetPointId())
                if 0 <= pid < hit_layer.get("point_count", 0):
                    vertex_id = pid
        return hit_id, depth_mm, vertex_id

    def pick_at(self, position: QPoint, *, for_click: bool = False) -> SceneTarget | None:
        """Pick visible 3D target with priority Polyline > Surface Polygon > Mesh."""
        ctx = self._camera_context(position)
        if ctx is None:
            return None

        mw = self.mw
        panel = ctx["panel"]
        poly_mgr = getattr(mw, "mesh_polyline_manager", None)
        cursor_xy = (ctx["dx"], ctx["dy"])
        mat = ctx["matrix"]
        viewport = ctx["viewport"]
        win_size = ctx["window_size"]
        cam_pos = ctx["cam_pos"]
        view_dir = ctx["view_dir"]
        dpr = ctx["dpr"]

        zbuf_cache: dict[tuple[int, int], tuple[float | None, bool]] = {}

        def sample_zbuf_at(xy: tuple[float, float]) -> tuple[float | None, bool]:
            key = (int(round(xy[0])), int(round(xy[1])))
            cached = zbuf_cache.get(key)
            if cached is None:
                cached = self._sample_zbuffer(ctx, xy[0], xy[1])
                zbuf_cache[key] = cached
            return cached

        zbuf_depth, zbuf_is_bg = sample_zbuf_at(cursor_xy)
        has_non_mesh_3d = self._has_non_mesh_3d_props(panel)

        candidate_meshes: list[str] = []
        opaque_meshes: list[tuple[str, tuple[float, ...]]] = []
        translucent_meshes: list[tuple[str, tuple[float, ...]]] = []
        any_translucent_mesh = False
        for mesh_id, layer in getattr(mw, "mesh_layers", {}).items():
            if not self._is_mesh_visible(mesh_id):
                continue
            bounds = mesh_ras_bounds(layer)
            translucent = self._is_mesh_translucent(panel, mesh_id, layer)
            if translucent:
                translucent_meshes.append((mesh_id, bounds))
            else:
                opaque_meshes.append((mesh_id, bounds))
            if screen_aabb_contains(bounds, cursor_xy, mat, viewport, win_size, 2.0 * dpr):
                candidate_meshes.append(mesh_id)
                if translucent:
                    any_translucent_mesh = True

        opaque_pick_cache: dict[tuple[int, int], tuple[str, float, int | None] | None] = {}
        cursor_key = (int(round(cursor_xy[0])), int(round(cursor_xy[1])))

        def is_occluded(depth_mm: float, hit_xy: tuple[float, float]) -> bool:
            if not opaque_meshes:
                return False
            hit_opaque = [
                mid
                for mid, bounds in opaque_meshes
                if screen_aabb_contains(bounds, hit_xy, mat, viewport, win_size, 2.0 * dpr)
            ]
            if not hit_opaque:
                return False
            translucent_at_hit = any(
                screen_aabb_contains(bounds, hit_xy, mat, viewport, win_size, 2.0 * dpr)
                for _, bounds in translucent_meshes
            )
            if not translucent_at_hit:
                zb_depth, zb_bg = sample_zbuf_at(hit_xy)
                if zb_bg:
                    return False
                if zb_depth is not None:
                    zb_tol = max(2.0, 0.008 * max(abs(zb_depth), 1.0))
                    if depth_mm <= zb_depth + zb_tol:
                        return False
                    if not has_non_mesh_3d:
                        return True
            key = (int(round(hit_xy[0])), int(round(hit_xy[1])))
            if key not in opaque_pick_cache:
                opaque_pick_cache[key] = self._pick_meshes(
                    ctx, hit_opaque, opaque_only=True, display_xy=hit_xy
                )
            hit = opaque_pick_cache[key]
            if hit is None:
                return False
            surf = hit[1]
            tol = max(2.0, 0.008 * max(abs(surf), 1.0))
            return depth_mm > surf + tol

        # Priority 1: Polylines (mesh-owned and standalone)
        if poly_mgr is not None:
            best_line: tuple[float, float, str | None, str] | None = None
            for mesh_id, record in poly_mgr.iter_records():
                if "region" in record:
                    continue
                identity = record["id"]
                if not self._is_annotation_visible(mesh_id, identity):
                    continue
                points = np.asarray(record["points"], dtype=np.float64)
                tol_px = max(8.0, float(record.get("line_width", 3.0)) * 0.5 + 5.0) * dpr
                bounds = self._polyline_bounds(identity, points)
                if not screen_aabb_contains(bounds, cursor_xy, mat, viewport, win_size, tol_px):
                    continue
                candidates = polyline_screen_candidates(
                    points, cursor_xy, mat, viewport, win_size, cam_pos, view_dir, tol_px
                )
                for dist_px, depth_mm, _, proj_xy in candidates:
                    if is_occluded(depth_mm, proj_xy):
                        continue
                    if best_line is None or (depth_mm, dist_px) < (best_line[0], best_line[1]):
                        best_line = (depth_mm, dist_px, mesh_id, identity)
                    break
            if best_line is not None:
                depth_mm, _, mesh_id, identity = best_line
                kind = "standalone_polyline" if mesh_id is None else "mesh_polyline"
                return build_target_info(mw, kind, mesh_id, identity, depth=depth_mm)

        # Priority 2: Closed Surface Polygons (patch interior + boundary edge)
        if poly_mgr is not None:
            best_poly: tuple[float, str, str] | None = None
            picker = vtk.vtkCellPicker()
            picker.SetTolerance(0.0005)
            picker.PickFromListOn()
            patch_targets: dict[vtk.vtkActor, tuple[str, str]] = {}
            for mesh_id, record in poly_mgr.iter_records():
                if "region" not in record or mesh_id is None:
                    continue
                identity = record["id"]
                if not self._is_annotation_visible(mesh_id, identity):
                    continue
                actor = poly_mgr.actors.get(identity)
                patch = getattr(actor, "patch", None)
                if patch is not None and patch.GetMapper() is not None:
                    p_bounds = patch.GetBounds()
                    if screen_aabb_contains(p_bounds, cursor_xy, mat, viewport, win_size, 2.0 * dpr):
                        proxy = vtk.vtkActor()
                        proxy.SetMapper(patch.GetMapper())
                        proxy.SetUserMatrix(patch.GetMatrix())
                        picker.AddPickList(proxy)
                        patch_targets[proxy] = (mesh_id, identity)
                points = np.asarray(record["points"], dtype=np.float64)
                tol_px = max(7.0, float(record.get("line_width", 3.0)) * 0.5 + 4.0) * dpr
                if screen_aabb_contains(
                    self._polyline_bounds(identity, points),
                    cursor_xy,
                    mat,
                    viewport,
                    win_size,
                    tol_px,
                ):
                    edge_candidates = polyline_screen_candidates(
                        points, cursor_xy, mat, viewport, win_size, cam_pos, view_dir, tol_px
                    )
                    for _, depth_mm, _, proj_xy in edge_candidates:
                        if not is_occluded(depth_mm, proj_xy):
                            if best_poly is None or depth_mm < best_poly[0]:
                                best_poly = (depth_mm, mesh_id, identity)
                            break
            if patch_targets and picker.Pick(ctx["dx"], ctx["dy"], 0.0, ctx["scene"]):
                if picker.GetCellId() >= 0:
                    picked = patch_targets.get(picker.GetActor())
                    if picked is not None:
                        hit_pt = np.asarray(picker.GetPickPosition(), dtype=np.float64)
                        if np.isfinite(hit_pt).all():
                            depth_mm = float(np.dot(hit_pt - cam_pos, view_dir))
                            if not is_occluded(depth_mm, cursor_xy):
                                if best_poly is None or depth_mm < best_poly[0]:
                                    best_poly = (depth_mm, picked[0], picked[1])
            if best_poly is not None:
                depth_mm, mesh_id, identity = best_poly
                return build_target_info(
                    mw,
                    "mesh_polygon",
                    mesh_id,
                    identity,
                    depth=depth_mm,
                    area_cache=self._area_cache,
                )

        # Priority 3: Visible Meshes / Sub-meshes
        if not candidate_meshes:
            return None
        if zbuf_is_bg and not any_translucent_mesh and not for_click:
            return None
        if cursor_key in opaque_pick_cache and not any_translucent_mesh:
            mesh_hit = opaque_pick_cache[cursor_key]
        else:
            mesh_hit = self._pick_meshes(ctx, candidate_meshes, opaque_only=False)
        if mesh_hit is None:
            return None
        mesh_id, depth_mm, vertex_id = mesh_hit
        return build_target_info(
            mw, "mesh", mesh_id, mesh_id, depth=depth_mm, vertex_id=vertex_id
        )

    # ------------------------------------------------------------------
    # Non-Destructive 3D Highlight Actors
    # ------------------------------------------------------------------

    def highlight_actors(self) -> tuple[vtk.vtkActor, ...]:
        return tuple(self._highlight_actors)

    def _effective_targets(self) -> tuple[SceneTarget, ...]:
        targets: list[SceneTarget] = []
        seen: set[tuple[str, str | None, str]] = set()
        if self._hover_target is not None:
            candidates: tuple[SceneTarget, ...] = (self._hover_target,)
        else:
            candidates = (
                *((self._ping_target,) if self._ping_target is not None else ()),
                *self._selection_targets,
            )
        for target in candidates:
            if target.key in seen:
                continue
            if target.kind == "mesh":
                if not self._is_mesh_visible(target.mesh_id):
                    continue
            elif not self._is_annotation_visible(target.mesh_id, target.item_id):
                continue
            seen.add(target.key)
            targets.append(target)
        return tuple(targets)

    def _signature_for(self, targets: tuple[SceneTarget, ...]) -> tuple[Any, ...]:
        poly_mgr = getattr(self.mw, "mesh_polyline_manager", None)
        sig: list[Any] = []
        for target in targets:
            if target.kind == "mesh":
                layer = self.mw.mesh_layers.get(target.mesh_id)
                bounds = mesh_ras_bounds(layer) if layer is not None else None
                sig.append((target.key, bounds))
            else:
                record = (
                    poly_mgr._record(target.mesh_id, target.item_id)
                    if poly_mgr is not None
                    else None
                )
                width = record.get("line_width", 3.0) if record is not None else 3.0
                color = record.get("color", target.color) if record is not None else target.color
                sig.append((target.key, width, color))
        return tuple(sig)

    def _create_highlight_actors(self, target: SceneTarget) -> list[vtk.vtkActor]:
        if target.kind == "mesh":
            layer = self.mw.mesh_layers.get(target.mesh_id)
            if layer is None:
                return []
            outline = vtk.vtkOutlineSource()
            outline.SetBounds(mesh_ras_bounds(layer))
            outline.Update()
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(outline.GetOutput())
            mapper.ScalarVisibilityOff()
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.PickableOff()
            actor.UseBoundsOff()
            prop = actor.GetProperty()
            prop.SetColor(*_MESH_HIGHLIGHT_COLOR)
            prop.SetLineWidth(2.0)
            prop.LightingOff()
            return [actor]

        poly_mgr = getattr(self.mw, "mesh_polyline_manager", None)
        if poly_mgr is None:
            return []
        source_actor = poly_mgr.actors.get(target.item_id)
        record = poly_mgr._record(target.mesh_id, target.item_id)
        if source_actor is None or record is None or source_actor.GetMapper() is None:
            return []
        line_data = source_actor.GetMapper().GetInput()
        if line_data is None:
            return []

        halo_rgb = halo_color_for(record["color"])
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(line_data)
        mapper.ScalarVisibilityOff()
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0, -1.5)
        halo = vtk.vtkActor()
        halo.SetMapper(mapper)
        halo.PickableOff()
        halo.UseBoundsOff()
        prop = halo.GetProperty()
        prop.SetColor(*halo_rgb)
        prop.SetLineWidth(min(14.0, float(record.get("line_width", 3.0)) + 4.0))
        prop.LightingOff()
        created = [halo]

        if target.kind == "mesh_polygon":
            patch = getattr(source_actor, "patch", None)
            if patch is not None and patch.GetMapper() is not None:
                patch_data = patch.GetMapper().GetInput()
                if patch_data is not None:
                    p_mapper = vtk.vtkPolyDataMapper()
                    p_mapper.SetInputData(patch_data)
                    p_mapper.ScalarVisibilityOff()
                    p_mapper.SetResolveCoincidentTopologyToPolygonOffset()
                    p_mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-1.5, -1.5)
                    p_actor = vtk.vtkActor()
                    p_actor.SetMapper(p_mapper)
                    p_actor.PickableOff()
                    p_actor.UseBoundsOff()
                    p_prop = p_actor.GetProperty()
                    p_prop.SetColor(*halo_rgb)
                    p_prop.SetOpacity(0.22)
                    p_prop.LightingOff()
                    created.append(p_actor)
        return created

    def _release_highlight_actors(self) -> bool:
        if not self._highlight_actors:
            return False
        panel = getattr(self.mw, "vtk_panel", None)
        scene = getattr(panel, "scene", None) if panel is not None else None
        for actor in self._highlight_actors:
            if scene is not None:
                try:
                    scene.RemoveActor(actor)
                except (RuntimeError, ValueError, AttributeError):
                    pass
            if panel is not None:
                try:
                    panel._release_mesh_component(actor)
                except (RuntimeError, ValueError, AttributeError):
                    pass
        self._highlight_actors.clear()
        return True

    def _sync_highlights(self, *, render: bool = True) -> None:
        panel = getattr(self.mw, "vtk_panel", None)
        scene = getattr(panel, "scene", None) if panel is not None else None
        if panel is None or scene is None:
            self._highlight_actors.clear()
            self._active_signature = ()
            return
        targets = self._effective_targets()
        signature = self._signature_for(targets)
        if signature == self._active_signature:
            return
        had_actors = self._release_highlight_actors()
        added = False
        for target in targets:
            for actor in self._create_highlight_actors(target):
                scene.AddActor(actor)
                self._highlight_actors.append(actor)
                added = True
        self._active_signature = signature
        if render and (had_actors or added):
            rw = getattr(panel, "render_window", None)
            if rw is not None and panel._is_render_window_ready(rw):
                request_render(panel, rw)

    # ------------------------------------------------------------------
    # Lifecycle & Invalidation Hooks
    # ------------------------------------------------------------------

    def refresh_highlights(self, *, render: bool = False) -> None:
        self._sync_highlights(render=render)

    def on_mesh_removed(self, mesh_id: str) -> None:
        if self._hover_target is not None and self._hover_target.mesh_id == mesh_id:
            self._dwell_timer.stop()
            self._hide_tooltip()
            self._hover_target = None
            self._hover_source = None
        if self._ping_target is not None and self._ping_target.mesh_id == mesh_id:
            self._ping_timer.stop()
            self._ping_target = None
        if self._last_selected_mesh_id == mesh_id:
            self._last_selected_mesh_id = None
        self._selection_targets = tuple(
            t for t in self._selection_targets if t.mesh_id != mesh_id
        )
        self._sync_highlights(render=False)

    def on_annotation_removed(self, identity: str) -> None:
        self._area_cache = {k: v for k, v in self._area_cache.items() if k[0] != identity}
        self._bounds_cache = {k: v for k, v in self._bounds_cache.items() if k[0] != identity}
        if self._hover_target is not None and self._hover_target.item_id == identity:
            self._dwell_timer.stop()
            self._hide_tooltip()
            self._hover_target = None
            self._hover_source = None
        self._selection_targets = tuple(
            t for t in self._selection_targets if t.item_id != identity
        )
        self._sync_highlights(render=False)

    def clear_all(self, *, render: bool = False) -> None:
        self._dwell_timer.stop()
        self._ping_timer.stop()
        self._pending_pos = None
        self._shown_pos = None
        self._hide_tooltip()
        self._hover_target = None
        self._hover_source = None
        self._ping_target = None
        self._selection_targets = ()
        self._last_selected_mesh_id = None
        self._area_cache.clear()
        self._bounds_cache.clear()
        had = self._release_highlight_actors()
        self._active_signature = ()
        if render and had:
            panel = getattr(self.mw, "vtk_panel", None)
            rw = getattr(panel, "render_window", None) if panel is not None else None
            if panel is not None and rw is not None and panel._is_render_window_ready(rw):
                request_render(panel, rw)

    def close(self) -> None:
        self.clear_all(render=False)
        self._detach_vtk_widget()
        self._detach_tree()
