# -*- coding: utf-8 -*-

"""
Context menu builders and region visibility actions for the data panel.

Decomposes context menu dispatch by tree item type, parameterizes Logic Mode
and hemisphere folder menus, and unifies region visibility toggling.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Sequence

from PyQt6.QtCore import QItemSelectionModel, QModelIndex, QPersistentModelIndex, Qt
from PyQt6.QtGui import QAction, QActionGroup
from PyQt6.QtWidgets import QColorDialog, QMessageBox

from ...mesh.model import mesh_subtree_postorder
from ...mesh.presentation import MESH_COMPONENT_LABELS
from ...render_batch import batch_render, defer_render, request_render
from ...utils import signals_blocked
from .tree import classify_region_hemisphere

if TYPE_CHECKING:
    from ...main_window import MainWindow

logger = logging.getLogger(__name__)

_MESH_CONTEXT_TYPES = (
    "mesh",
    "mesh_component",
    "mesh_group",
    "mesh_information",
    "mesh_polygon",
    "mesh_polygons",
    "mesh_polyline",
    "mesh_polylines",
    "surface_mapping",
    "surface_mapping_control",
)
_HEMISPHERE_FOLDERS = (
    ("Left Hemisphere", "left", "Left"),
    ("Right Hemisphere", "right", "Right"),
    ("Bilateral/Other", "other", "Bilateral"),
)
_HEMISPHERE_NAMES = {
    "left": "Left Hemisphere",
    "right": "Right Hemisphere",
    "other": "Bilateral/Other",
}


class DataPanelMenusMixin:
    """Mixin implementing context menus and region/ODF helpers for DataPanelManager."""

    mw: "MainWindow"

    def _new_menu(self):
        from .. import data_panel as _dp_mod

        return _dp_mod.QMenu(self.mw)

    def _build_logic_mode_submenu(
        self,
        menu,
        options: Sequence[tuple[str, bool, Callable[[], None]]],
    ) -> None:
        """Build an exclusive QActionGroup 'Logic Mode' submenu."""
        logic_menu = menu.addMenu("Logic Mode")
        logic_group = QActionGroup(logic_menu)
        logic_group.setExclusive(True)
        for label, is_checked, callback in options:
            action = QAction(label, logic_menu)
            action.setCheckable(True)
            action.setChecked(is_checked)
            action.triggered.connect(lambda _checked=False, cb=callback: cb())
            logic_group.addAction(action)
            logic_menu.addAction(action)

    def on_data_panel_context_menu(self, position, tree=None) -> None:
        """Grouped Logic Modes with Radio Buttons."""
        mw = self.mw

        tree = mw.data_tree_widget if tree is None else tree
        item = tree.itemAt(position)
        if not item:
            return

        item_data = item.data(0, Qt.ItemDataRole.UserRole)
        item_type = item_data.get("type") if isinstance(item_data, dict) else None

        menu = self._new_menu()
        try:
            if tree is mw.data_tree_widget:
                if not tree.preserve_context_selection(item):
                    tree.setCurrentItem(item, 0, QItemSelectionModel.SelectionFlag.ClearAndSelect)
                targets = self._context_targets(tree, item_type)
            else:
                targets = []
            if len(targets) > 1:
                self._add_batch_actions(menu, item_type, targets)
            else:
                self._add_item_actions(menu, item, item_type, item_data)
            if tree is mw.data_tree_widget:
                scope = tree.selection_scope(item)
                if scope:
                    if menu.actions():
                        menu.addSeparator()
                    index = QPersistentModelIndex(tree.indexFromItem(item))
                    for label, select in (("Select All", True), ("Deselect All", False)):
                        action = menu.addAction(label)
                        action.setEnabled(any(row.isSelected() != select for row in scope))
                        action.triggered.connect(
                            lambda _, state=select: tree.select_scope(
                                tree.itemFromIndex(QModelIndex(index)), state
                            ) if index.isValid() else None
                        )
            if menu.actions():
                tree.model().modelAboutToBeReset.connect(menu.close)
                menu.exec(tree.viewport().mapToGlobal(position))
        finally:
            menu.deleteLater()

    def _add_item_actions(self, menu, item, item_type, item_data):
        if item_type in ("bundle", "trx_groups") and self.mw.original_file_extension == ".trx":
            mw = self.mw
            action = menu.addAction(
                "Create Group from Selection...", self.tractogram_data.create_group
            )
            action.setEnabled(
                not mw._session_busy and not mw._shutdown_requested
                and not mw.visible_indices.isdisjoint(mw.selected_streamline_indices)
            )
            return
        if item_type == "tractogram_array":
            self._add_tractogram_array_actions(menu, item_data)
            self._add_group_actions(menu, [item_data])
            return

        if item_type == "image":
            self._add_image_actions(menu)
            return

        if item_type in ("standalone_polyline", "standalone_polylines"):
            self._add_standalone_polyline_actions(menu, item_data)
            return

        if item_type in _MESH_CONTEXT_TYPES:
            self._add_mesh_actions(menu, item_data)
            return

        if item_type == "roi":
            self._add_roi_actions(menu, item_data)
            return

        if item_type == "odf_tunnel":
            self._add_odf_tunnel_actions(menu)
            return

        if item_type == "odf_data":
            self._add_odf_data_actions(menu)
            return

        if item_type == "parcellation":
            self._add_parcellation_actions(menu)
            return

        item_text = item.text(0)
        if item_text.startswith("Connected Regions"):
            self._add_connected_regions_actions(menu)
            return

        for prefix, hemisphere, display_label in _HEMISPHERE_FOLDERS:
            if item_text.startswith(prefix):
                self._add_hemisphere_actions(menu, hemisphere, display_label)
                return

        if item_type == "parcellation_region":
            self._add_parcellation_region_actions(menu, item_data)

    @staticmethod
    def _context_targets(tree, item_type):
        types = {item_type}
        if item_type in ("mesh_polyline", "standalone_polyline"):
            types = {"mesh_polyline", "standalone_polyline"}
        return [
            data for row in tree.selectedItems()
            if isinstance(data := row.data(0, Qt.ItemDataRole.UserRole), dict)
            and data.get("type") in types
        ]

    def _add_batch_actions(self, menu, kind, targets):
        mw = self.mw
        if mw._session_busy or mw._shutdown_requested:
            return
        if kind == "roi":
            self._add_roi_actions(menu, targets[0], targets)
        elif kind == "parcellation_region":
            self._add_parcellation_region_actions(menu, targets[0], targets)
        elif kind == "tractogram_array":
            def inspect():
                for data in targets:
                    key = (data["association"], data["group"], data["name"])
                    self.tractogram_data.inspect_array(self.tractogram_data.fields.get(key))
            menu.addAction("Inspect values...", inspect)
            self._add_group_actions(menu, targets)
        elif kind == "mesh" and mw.mesh_manager._can_mutate():
            manager = mw.mesh_manager
            keys = [data["id"] for data in targets]
            textured = [key for key in keys if "texture" in mw.mesh_layers[key]
                        and mw.mesh_layers[key]["presentation"]["surface"]["enabled"]]
            if textured:
                reload_action = menu.addAction(
                    "Reload Texture...", lambda: manager.reload_selected_textures(textured)
                )
                reload_action.setEnabled(not manager.texture_busy)
            menu.addAction("Change Color...", lambda: self._choose_group_color(
                keys, mw.mesh_layers.get, manager.set_color
            ))
            menu.addAction("Fit meshes in view", lambda: self._fit_selection(
                mw.vtk_panel.mesh_scene_manager.mesh_bounds(key) for key in keys
            ))
            if any(mw.mesh_layers[key].get("parent_id") for key in keys):
                def move():
                    try:
                        manager.set_parents(keys, None)
                    except (ValueError, RuntimeError, MemoryError) as error:
                        logger.exception("Could not move selected meshes")
                        QMessageBox.warning(mw, "Move meshes", str(error))
                menu.addAction("Move to top level", move)
            count = len(manager.removal_order(keys))
            label = (f"Remove meshes ({count})" if count == len(keys)
                     else f"Remove meshes and descendants ({count})")
            menu.addAction(
                label,
                lambda: (
                    manager.remove_selected(keys)
                    if self._confirm_remove_meshes(keys)
                    else None
                ),
            )
        elif kind in ("mesh_polyline", "standalone_polyline", "mesh_polygon"):
            manager = mw.mesh_polyline_manager
            if not mw.mesh_manager._can_mutate():
                return
            keys = [
                (None if data["type"] == "standalone_polyline" else data["id"],
                 data["component"])
                for data in targets
            ]
            noun = "surface polygons" if kind == "mesh_polygon" else "polylines"
            menu.addAction(f"Fit {noun} in view", lambda: self._fit_selection(
                bounds.ravel() for key in keys
                if (bounds := manager.annotation_bounds(*key)) is not None
            ))
            if manager.active or manager.io_busy:
                return
            def finish_color_batch():
                hover = getattr(mw, "scene_hover_controller", None)
                if hover is not None:
                    hover.refresh_highlights(render=False)
                mw._update_data_panel_display()

            menu.addAction("Change Color...", lambda: self._choose_group_color(
                keys, lambda key: manager._record(*key),
                lambda key, color: manager.set_color(
                    *key, color, refresh_tree=False, refresh_highlights=False
                ),
                after=finish_color_batch,
            ))
            menu.addAction(f"Rename {noun}...", lambda: self._apply_to_each(
                keys, lambda key: manager.rename(*key)
            ))
            menu.addAction(f"Export {noun}...", lambda: manager.export_selected(keys))

            def remove():
                for key in keys:
                    manager.remove(*key, refresh=False)
                mw.mesh_manager._refresh_tree()
                request_render(mw.vtk_panel, mw.vtk_panel.render_window)
            menu.addAction(f"Remove {noun} ({len(keys)})", remove)

    @staticmethod
    def _apply_to_each(keys, apply):
        for key in keys:
            apply(key)

    def _choose_group_color(self, keys, lookup, apply, *, after=None):
        records = [(key, lookup(key)) for key in keys]
        color = QColorDialog.getColor(parent=self.mw)
        if (not color.isValid() or not self.mw.mesh_manager._can_mutate()
                or any(record is None or lookup(key) is not record for key, record in records)):
            return
        previous = []
        try:
            with defer_render(self.mw.vtk_panel):
                for key, record in records:
                    previous.append((key, record.get("color", (1.0, 0.0, 0.0))))
                    apply(key, (color.redF(), color.greenF(), color.blueF()))
                if after is not None:
                    after()
        except (RuntimeError, ValueError, MemoryError) as error:
            for key, old in reversed(previous):
                apply(key, old)
            if after is not None:
                after()
            QMessageBox.warning(self.mw, "Change Color", str(error))

    def _fit_selection(self, bounds):
        import vtk

        box = vtk.vtkBoundingBox()
        for extent in bounds:
            if extent is not None:
                box.AddBounds(extent)
        if box.IsValid():
            panel = self.mw.vtk_panel
            combined = [0.0] * 6
            box.GetBounds(combined)
            panel.scene.ResetCamera(combined)
            panel.scene.ResetCameraClippingRange()
            request_render(panel, panel.render_window)

    def _add_tractogram_array_actions(self, menu, item_data: dict) -> None:
        self.tractogram_data.select(item_data)
        action = menu.addAction("Inspect values...")
        action.triggered.connect(self.tractogram_data.inspect_values)

    def _add_group_actions(self, menu, targets):
        names = tuple(data["name"] for data in targets if data["association"] == "membership")
        if names and not self.mw._session_busy and not self.mw._shutdown_requested:
            panel = self.tractogram_data
            menu.addAction("Select Group Members", lambda: panel.use_groups(names, filter_view=False))
            menu.addAction("Filter by Group", lambda: panel.use_groups(names, filter_view=True))
            label = "Delete Group..." if len(names) == 1 else "Delete Groups..."
            menu.addAction(label, lambda: panel.delete_groups(names))

    def _add_image_actions(self, menu) -> None:
        mw = self.mw
        if getattr(mw, "_session_busy", False) or getattr(
            mw, "_shutdown_requested", False
        ):
            return
        image = mw.anatomical_mmap_image
        if image is not None and len(image.source_shape) == 4:
            volume_action = menu.addAction("Select volume...")
            volume_action.triggered.connect(self.select_image_volume)
            if image.source_shape[3] == 3:
                rgb_action = menu.addAction("Display as RGB")
                rgb_action.setCheckable(True)
                rgb_action.setChecked(image.rgb)
                rgb_action.triggered.connect(
                    lambda checked: self._change_image_display(
                        image.volume_index, checked
                    )
                )
        from ..viewport_menu import add_anatomical_display_actions

        panel = getattr(mw, "vtk_panel", None)
        if panel is not None and getattr(panel, "slice_manager", None) is not None:
            if menu.actions():
                menu.addSeparator()
            add_anatomical_display_actions(menu, mw, include_planes=False)

    def _add_standalone_polyline_actions(self, menu, item_data: dict) -> None:
        mw = self.mw
        if not mw.mesh_manager._can_mutate():
            return
        mw.mesh_polyline_manager.add_menu_actions(menu, item_data)

    def _add_mesh_actions(self, menu, item_data: dict) -> None:
        mw = self.mw
        mesh_id = item_data.get("id")
        if (
            mesh_id not in mw.mesh_layers
            or mw._session_busy
            or mw._shutdown_requested
        ):
            return
        if mw.mesh_polyline_manager.add_menu_actions(menu, item_data):
            return
        mapping_node = item_data["type"] in (
            "surface_mapping", "surface_mapping_control",
        )
        mw.surface_mapping_manager.add_menu_actions(
            menu, mesh_id, mapping_node=mapping_node,
        )
        if mapping_node:
            return
        component = item_data.get(
            "component", "surface" if item_data["type"] == "mesh" else None
        )
        if component == "surface":
            from ..cortical_overlay import add_overlay_actions

            add_overlay_actions(menu, mw, mesh_id)
        if component == "texture":
            load_action = menu.addAction("Load/Replace Texture...")
            load_action.setEnabled(mw.mesh_manager.can_load_texture(mesh_id))
            load_action.triggered.connect(
                lambda: mw.mesh_manager.load_texture(mesh_id)
            )
        if "texture" in mw.mesh_layers[mesh_id] or component == "texture":
            reload_action = menu.addAction("Reload Texture...")
            reload_action.setEnabled(
                not mw.mesh_manager.texture_busy
                and mw.mesh_manager._can_mutate()
                and mw.mesh_layers[mesh_id]["presentation"]["surface"]["enabled"]
            )
            reload_action.triggered.connect(
                lambda: mw.mesh_manager.request_texture(mesh_id, True, retry=True)
            )
        if component in MESH_COMPONENT_LABELS:
            color_action = menu.addAction("Change Color...")
            color_action.triggered.connect(
                lambda: mw.mesh_manager.change_color(mesh_id, component)
            )
        fit_action = menu.addAction("Fit mesh in view")
        fit_action.triggered.connect(lambda: mw.mesh_manager.fit(mesh_id))
        if item_data["type"] == "mesh":
            contours = mw.vtk_panel.mesh_scene_manager
            action = menu.addAction("Show contours on anatomical slices")
            action.setCheckable(True)
            action.setChecked(mesh_id in contours.slice_contours)
            action.toggled.connect(lambda enabled: contours.set_slice_contours(mesh_id, enabled))
            if mw.mesh_layers[mesh_id].get("parent_id") is not None:
                top_action = menu.addAction("Move to top level")
                top_action.triggered.connect(
                    lambda: self._set_mesh_parent(mesh_id, None)
                )
        descendants = len(mesh_subtree_postorder(mw.mesh_layers, mesh_id)) - 1
        remove_action = menu.addAction(
            f"Remove mesh and descendants ({descendants})"
            if descendants else "Remove mesh"
        )
        remove_action.triggered.connect(
            lambda: (
                mw.mesh_manager.remove(mesh_id)
                if self._confirm_remove_meshes([mesh_id])
                else None
            )
        )

    def _add_roi_actions(self, menu, item_data, targets=None):
        mw = self.mw
        paths = [data["path"] for data in targets or [item_data]]
        states = [mw.roi_states.setdefault(
            path, {"select": False, "include": False, "exclude": False}
        ) for path in paths]
        self._selection_logic_menu(menu, states, (
            ("None (Reset)", "none"),
            ("Select (Show Intersecting)", "select"),
            ("Include (Filter to Intersecting)", "include"),
            ("Exclude (Filter Out Intersecting)", "exclude"),
        ), lambda mode: mw.roi_manager.set_roi_logic_modes(paths, mode))
        if len(paths) > 1:
            menu.addAction("Include any selected ROI (OR group)",
                           lambda: mw.roi_manager.group_includes(paths))
        if len(paths) == 2 and mw.visible_indices:
            menu.addAction("Crop between ROIs as geometry-only TCK...",
                           lambda: mw.roi_manager.export_crop(paths))
        criterion_menu = menu.addMenu("Intersection criterion")
        for label, criterion in (("Pass through", None), ("Either end", "either"),
                                 ("Both ends", "both")):
            action = criterion_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(all(s.get("endpoints") == criterion for s in states))
            action.triggered.connect(
                lambda checked=False, value=criterion: mw.roi_manager.set_endpoint_criterion(paths, value)
            )
        menu.addSeparator()
        menu.addAction("Save ROI As...", lambda: self._apply_to_each(
            paths, mw.roi_manager.save_roi_action
        ))
        menu.addAction("Rename ROI...", lambda: self._apply_to_each(paths, mw._rename_roi_action))
        if len(paths) == 1:
            menu.addAction("Change Color...", lambda: mw.roi_manager.change_roi_color_action(paths[0]))
            menu.addAction(
                "Remove ROI Layer",
                lambda: (
                    mw._remove_roi_layer_action(paths[0])
                    if self._confirm_remove_rois([paths[0]])
                    else None
                ),
            )
        else:
            menu.addAction("Change Color...", lambda: self._choose_group_color(
                paths, mw.roi_layers.get, mw.roi_manager.set_roi_color
            ))
            menu.addAction(
                f"Remove ROI Layers ({len(paths)})",
                lambda: (
                    mw.roi_manager.remove_roi_layers(paths)
                    if self._confirm_remove_rois(paths)
                    else None
                ),
            )

    def _confirm_remove_rois(self, paths: list[str]) -> bool:
        mw = self.mw
        existing = [path for path in paths if path in mw.roi_layers]
        if not existing:
            return False
        if len(existing) == 1:
            name = mw.roi_layers[existing[0]].get("display_name") or existing[0]
            text = (
                f"Remove ROI layer '{name}'?\n"
                "This action cannot be undone and clears undo history for this ROI."
            )
        else:
            text = (
                f"Remove {len(existing)} selected ROI layers?\n"
                "This action cannot be undone and clears undo history for these ROIs."
            )
        choice = QMessageBox.question(
            mw,
            "Confirm Remove ROI",
            text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return choice == QMessageBox.StandardButton.Yes

    def _confirm_remove_meshes(self, mesh_ids: list[str]) -> bool:
        mw = self.mw
        order = mw.mesh_manager.removal_order(mesh_ids)
        if not order:
            return False
        selected = [key for key in mesh_ids if key in mw.mesh_layers]
        selected_set = set(selected)
        unselected_descendants = max(0, len(order) - len(selected_set))
        child_meshes = sum(
            1
            for key in order
            if mw.mesh_layers[key].get("parent_id") in selected_set
        )
        annotations = sum(
            len(mw.mesh_layers[key].get("polylines", ()))
            for key in order
            if key in mw.mesh_layers
        )
        # Keep removing plain leaf meshes without children or annotations instant.
        if unselected_descendants == 0 and child_meshes == 0 and annotations == 0:
            return True
        target_label = (
            f"'{mw.mesh_layers[selected[0]]['display_name']}'"
            if len(selected) == 1
            else f"{len(selected)} selected meshes"
        )
        if unselected_descendants == 0 and child_meshes > 0:
            child_summary = (
                f"{child_meshes} child mesh{'es' if child_meshes != 1 else ''}"
            )
            prompt = (
                f"Remove {target_label} (including {child_summary}) and "
                f"{annotations} associated annotation"
                f"{'s' if annotations != 1 else ''}?"
                if annotations
                else f"Remove {target_label} (including {child_summary})?"
            )
        else:
            details = []
            if unselected_descendants:
                details.append(
                    f"{unselected_descendants} child mesh"
                    f"{'es' if unselected_descendants != 1 else ''}"
                )
            if annotations:
                details.append(
                    f"{annotations} associated annotation"
                    f"{'s' if annotations != 1 else ''}"
                )
            prompt = f"Remove {target_label} along with {' and '.join(details)}?"
        choice = QMessageBox.question(
            mw,
            "Confirm Remove Mesh",
            f"{prompt}\nThis action cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return choice == QMessageBox.StandardButton.Yes

    def _selection_logic_menu(self, menu, states, modes, apply):
        options = []
        for label, mode in modes:
            checked = (all(not any(state.get(key) for key in ("select", "include", "exclude"))
                           for state in states) if mode == "none"
                       else all(state.get(mode) for state in states))
            options.append((label, checked, lambda m=mode: apply(m)))
        self._build_logic_mode_submenu(menu, options)


    def _add_odf_tunnel_actions(self, menu) -> None:
        mw = self.mw

        remove_tunnel_action = QAction("Remove Tunnel View", mw)
        remove_tunnel_action.setStatusTip("Remove the ODF tunnel visualization")
        remove_tunnel_action.triggered.connect(self._remove_odf_tunnel_view)
        menu.addAction(remove_tunnel_action)


    def _add_odf_data_actions(self, menu) -> None:
        mw = self.mw

        menu.addAction(mw.view_odf_tunnel_action)
        menu.addAction(mw.view_odf_slices_action)
        grid_menu = menu.addMenu(mw.odf_grid_menu.title())
        grid_menu.addActions(mw.odf_grid_menu.actions())
        grid_menu.setEnabled(mw.odf_grid_menu.isEnabled())

        menu.addSeparator()

        remove_odf_action = QAction("Remove ODF Data", mw)
        remove_odf_action.setStatusTip("Remove ODF data and tunnel visualization")
        remove_odf_action.triggered.connect(mw._remove_odf_data)
        menu.addAction(remove_odf_action)


    def _add_parcellation_actions(self, menu) -> None:
        mw = self.mw

        recalc_action = QAction("Calculate Intersection", mw)
        recalc_action.setStatusTip(
            "Recalculate parcellation intersections based on current visible streamlines"
        )
        recalc_action.triggered.connect(
            lambda: mw.connectivity_manager.recalculate_all_intersections()
        )
        menu.addAction(recalc_action)

        menu.addSeparator()

        remove_action = QAction("Remove Parcellation", mw)
        remove_action.setStatusTip("Remove all parcellation data and free cache")
        remove_action.triggered.connect(
            lambda: mw.connectivity_manager.remove_parcellation()
        )
        menu.addAction(remove_action)


    def _add_connected_regions_actions(self, menu) -> None:
        mw = self.mw

        show_all_action = QAction("Show All Regions", mw)
        show_all_action.triggered.connect(lambda: self._toggle_regions(True))
        menu.addAction(show_all_action)

        hide_all_action = QAction("Hide All Regions", mw)
        hide_all_action.triggered.connect(lambda: self._toggle_regions(False))
        menu.addAction(hide_all_action)

        menu.addSeparator()

        clear_filters_action = QAction("Clear All Region Filters", mw)
        clear_filters_action.triggered.connect(self._clear_all_region_filters)
        menu.addAction(clear_filters_action)


    def _add_hemisphere_actions(
        self, menu, hemisphere: str, display_label: str
    ) -> None:
        mw = self.mw

        show_all_action = QAction(f"Show All {display_label} Regions", mw)
        show_all_action.triggered.connect(
            lambda: self._toggle_regions(True, hemisphere=hemisphere)
        )
        menu.addAction(show_all_action)

        hide_all_action = QAction(f"Hide All {display_label} Regions", mw)
        hide_all_action.triggered.connect(
            lambda: self._toggle_regions(False, hemisphere=hemisphere)
        )
        menu.addAction(hide_all_action)


    def _add_parcellation_region_actions(self, menu, item_data, targets=None):
        mw = self.mw
        labels = [data["label"] for data in targets or [item_data]]
        states = [mw.parcellation_region_states.get(label, {}) for label in labels]
        manager = mw.connectivity_manager
        self._selection_logic_menu(menu, states, (
            ("None (Remove Filter)", "none"),
            ("Include (Keep Intersecting)", "include"),
            ("Exclude (Remove Intersecting)", "exclude"),
        ), lambda mode: manager.set_region_logic_modes(labels, mode))
        menu.addSeparator()
        save_action = menu.addAction("Save Region As...", lambda: self._apply_to_each(
            labels, manager.save_region_as_nifti
        ))
        save_action.setStatusTip("Save each selected region as a NIfTI file")

    def _toggle_regions(
        self, visible: bool, hemisphere: str | None = None
    ) -> None:
        """Toggle visibility of all or hemisphere-filtered parcellation regions."""
        mw = self.mw

        if not hasattr(mw, "parcellation_connected_labels"):
            return

        connected_labels = getattr(mw, "parcellation_connected_labels", set())
        if not connected_labels:
            return

        if not hasattr(mw, "parcellation_region_visibility"):
            mw.parcellation_region_visibility = {}

        if hemisphere is None:
            target_labels = [int(label) for label in connected_labels]
        else:
            target_labels = []
            for label in connected_labels:
                label_name = mw.parcellation_labels.get(int(label), f"Region_{label}")
                if classify_region_hemisphere(label_name) == hemisphere:
                    target_labels.append(int(label))
            if not target_labels:
                return

        for label in target_labels:
            mw.parcellation_region_visibility[label] = visible
            mw._toggle_parcellation_region(label, visible, batch_mode=True)

        if mw.data_tree_widget:
            with signals_blocked(mw.data_tree_widget):
                mw._update_data_panel_display()

        status = "shown" if visible else "hidden"
        count = len(target_labels)
        if hemisphere is None:
            mw.vtk_panel.update_status(f"All {count} regions {status}")
        else:
            hemisphere_name = _HEMISPHERE_NAMES.get(hemisphere, hemisphere)
            mw.vtk_panel.update_status(f"{hemisphere_name}: {count} regions {status}")

    def _toggle_all_regions(self, visible: bool) -> None:
        """Toggles visibility of all connected parcellation regions."""
        self._toggle_regions(visible)

    def _toggle_hemisphere_regions(self, hemisphere: str, visible: bool) -> None:
        """Toggles visibility of parcellation regions in a specific hemisphere."""
        self._toggle_regions(visible, hemisphere=hemisphere)

    def _clear_all_region_filters(self) -> None:
        """Clears all parcellation region include/exclude filters."""
        mw = self.mw

        had_filters = bool(getattr(mw, "parcellation_region_states", None))
        mw.parcellation_region_states = {}
        if had_filters:
            mark_dirty = getattr(mw, "_mark_dirty", None)
            if callable(mark_dirty):
                mark_dirty()

        mw.roi_manager._apply_filters_with_skip_protection()

        # Update data panel with signals blocked
        if mw.data_tree_widget:
            with signals_blocked(mw.data_tree_widget):
                mw._update_data_panel_display()

        mw.vtk_panel.update_status("All region filters cleared")

    @batch_render(lambda self: self.mw.vtk_panel)
    def _remove_odf_tunnel_view(self) -> None:
        """
        Removes only the ODF tunnel visualization, keeping the ODF data loaded.

        This allows users to remove the tunnel view without losing the ODF data,
        enabling them to re-enable the tunnel view later from the View menu.
        """
        mw = self.mw

        try:
            # Remove the ODF actor from the scene
            if mw.vtk_panel:
                mw.vtk_panel.remove_odf_actor()

            # Reset visibility state
            mw.odf_tunnel_is_visible = False

            # Sync the menu action state
            with signals_blocked(mw.view_odf_tunnel_action):
                mw.view_odf_tunnel_action.setChecked(False)

            # Update the data panel
            mw._update_data_panel_display()

            if mw.vtk_panel:
                mw.vtk_panel.update_status("ODF Tunnel View removed")

        except (ValueError, RuntimeError, AttributeError) as e:
            logger.error(f"Error removing ODF tunnel view: {e}", exc_info=True)
