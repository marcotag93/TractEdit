# -*- coding: utf-8 -*-

"""
Data panel tree builder mixin and helper functions.

Constructs and updates the QTreeWidget hierarchy for tractograms, anatomical
images, ROIs, meshes, ODFs, and FreeSurfer parcellations while preserving
expansion, selection, and scroll state across debounced rebuilds.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, List, Set, Tuple

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QItemSelectionModel, Qt, QTimer
from PyQt6.QtGui import QBrush, QColor, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import QApplication, QLineEdit, QStyle, QTreeWidgetItem

from ...mesh.model import validate_mesh_forest
from ...trx_groups import groups_for_window
from ..length_filter import length_filter_label
from ...utils import format_tuple, iter_tree_items as _tree_items, signals_blocked

if TYPE_CHECKING:
    from ...main_window import MainWindow

logger = logging.getLogger(__name__)


def _tree_item_key(item):
    """Disambiguate mapping rows that share the same UserRole payload."""
    data = item.data(0, Qt.ItemDataRole.UserRole)
    if not isinstance(data, dict):
        return item.text(0)
    key = tuple(sorted(data.items()))
    if data.get("type") == "surface_mapping_control":
        path = []
        parent = item.parent()
        while parent is not None:
            path.append(parent.indexOfChild(item))
            parent_data = parent.data(0, Qt.ItemDataRole.UserRole) or {}
            if parent_data.get("type") != "surface_mapping_control":
                break
            item, parent = parent, parent.parent()
        key += (("row", tuple(reversed(path))),)
    return key


def _selection_key(item):
    if isinstance(item.data(0, Qt.ItemDataRole.UserRole), dict):
        return _tree_item_key(item)
    path = []
    while item is not None:
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(data, dict):
            path.append(_tree_item_key(item))
            break
        path.append(item.text(0))
        item = item.parent()
    return ("path", tuple(reversed(path)))


def classify_region_hemisphere(label_name: str) -> str:
    """
    Classifies a FreeSurfer region name into hemisphere.

    Args:
        label_name: The region name from FreeSurfer parcellation.

    Returns:
        'left', 'right', or 'other'
    """
    name_lower = label_name.lower()

    # Left hemisphere indicators
    if any(x in name_lower for x in ["left-", "ctx-lh-", "-lh-", "lh-", "lh_"]):
        return "left"

    # Right hemisphere indicators
    if any(x in name_lower for x in ["right-", "ctx-rh-", "-rh-", "rh-", "rh_"]):
        return "right"

    # Bilateral/midline/other structures
    return "other"


def image_volume_label(mw: "MainWindow") -> str:
    """Return the volume/RGB suffix for a 4D anatomical image, or empty string."""
    image = mw.anatomical_mmap_image
    if image is None or len(getattr(image, "source_shape", ())) != 4:
        return ""
    if image.rgb:
        return " | RGB"
    return f" | Volume {image.volume_index + 1}/{image.source_shape[3]}"


_IMAGE_ALIGNMENT_OPTIONS = (
    (
        True,
        "World RAS",
        "Reslice oblique slices along canonical World RAS axes (no voxel resampling).",
    ),
    (
        False,
        "Native Voxel Grid",
        "Slice directly along the image's native voxel grid axes.",
    ),
)


def _format_image_alignment_label(world_ras: bool) -> str:
    mode = "World RAS" if world_ras else "Native Voxel Grid"
    return f"Slice alignment · {mode}"


def _sync_image_alignment_node(node: QTreeWidgetItem, world_ras: bool) -> None:
    node.setText(0, _format_image_alignment_label(world_ras))
    for index in range(node.childCount()):
        child = node.child(index)
        data = child.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(data, dict) or data.get("type") != "image_alignment_option":
            continue
        opt = bool(data.get("world_ras"))
        label = "World RAS" if opt else "Native Voxel Grid"
        is_active = opt == bool(world_ras)
        child.setText(0, f"{'●' if is_active else '○'} {label}")
        font = child.font(0)
        font.setBold(is_active)
        child.setFont(0, font)


def _obliquity_angle_deg(affine: np.ndarray) -> float | None:
    linear = np.asarray(affine, dtype=np.float64)[:3, :3]
    norms = np.linalg.norm(linear, axis=0)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
        return None
    unit = linear / norms
    cosines = np.clip(np.abs(unit).max(axis=0), 0.0, 1.0)
    return float(np.degrees(np.arccos(cosines)).max())


class DataPanelTreeMixin:
    """Mixin implementing debounced tree construction for DataPanelManager."""

    mw: "MainWindow"

    def update_data_panel_display(self) -> None:
        """
        Updates the QTreeWidget in the data panel dock.

        Uses debouncing to prevent expensive rebuilds during rapid-fire calls.
        Multiple calls within 100ms are coalesced into a single update.
        """
        mw = self.mw
        if not mw.data_tree_widget:
            return

        # Initialize debounce timer on first use
        if mw._data_panel_debounce_timer is None:
            mw._data_panel_debounce_timer = QTimer(mw)
            mw._data_panel_debounce_timer.setSingleShot(True)
            mw._data_panel_debounce_timer.timeout.connect(
                mw._perform_data_panel_update
            )

        # Mark that an update is pending and restart the timer
        mw._data_panel_update_pending = True
        mw._data_panel_debounce_timer.start(100)  # 100ms debounce delay

    def perform_data_panel_update(self, *, refresh_selection: bool = False) -> None:
        """
        Performs the actual data panel update (debounced).

        This is called by the debounce timer after the delay expires.
        Blocks signals during rebuild to prevent cascading itemChanged events.
        Delegates tree construction to focused sub-methods for maintainability.
        """
        mw = self.mw
        if not mw._data_panel_update_pending:
            return

        mw._data_panel_update_pending = False

        if not mw.data_tree_widget:
            return

        # Block signals during rebuild to prevent cascading callbacks
        focused = QApplication.focusWidget()
        restore_length_focus = (
            focused
            if focused is not None
            and (
                focused is self.length_filter
                or self.length_filter.isAncestorOf(focused)
            )
            else None
        )
        restore_cursor = (
            restore_length_focus.cursorPosition()
            if isinstance(restore_length_focus, QLineEdit)
            else None
        )
        blocked = mw.data_tree_widget.blockSignals(True)
        updates_enabled = mw.data_tree_widget.updatesEnabled()
        auto_scroll = mw.data_tree_widget.hasAutoScroll()
        mw.data_tree_widget.setUpdatesEnabled(False)
        mw.data_tree_widget.setAutoScroll(False)
        try:
            tree = mw.data_tree_widget
            self._restore_search_view()
            current = tree.currentItem()
            current_key = _selection_key(current) if current is not None else None
            selected = {_selection_key(item) for item in tree.selectedItems()}
            expansion = {
                _selection_key(item): item.isExpanded() for item in _tree_items(tree)
                if item.data(0, Qt.ItemDataRole.UserRole) or item.text(0) == "Meshes"
            }
            scroll = (
                tree.verticalScrollBar().value(),
                tree.horizontalScrollBar().value(),
            )

            # Save expansion state before clearing
            expanded_items = set()
            for i in range(mw.data_tree_widget.topLevelItemCount()):
                item = mw.data_tree_widget.topLevelItem(i)
                if item.text(0) != "Meshes":
                    self._collect_expanded_items(item, "", expanded_items)

            self.length_filter.detach()
            mw.data_tree_widget.clear()
            mw._pending_expanded_items = expanded_items

            # Build each section of the data panel tree
            self._build_tractogram_tree_item()
            self._build_image_tree_item()
            self._build_roi_tree_items()
            mw._build_mesh_tree_items()
            mw.mesh_polyline_manager.build_tree(mw.data_tree_widget, None)
            self._build_odf_tree_item()
            self._build_parcellation_tree_item()

            mw.data_tree_widget.resizeColumnToContents(0)

            # Restore expansion state
            if mw._pending_expanded_items:
                for i in range(mw.data_tree_widget.topLevelItemCount()):
                    item = mw.data_tree_widget.topLevelItem(i)
                    if item.text(0) != "Meshes":
                        self._restore_expanded_items(
                            item, "", mw._pending_expanded_items
                        )
                mw._pending_expanded_items = set()
            restored_expansion = []
            for item in _tree_items(tree):
                key = _selection_key(item)
                if key == current_key:
                    tree.setCurrentItem(item, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
                if key in selected:
                    item.setSelected(True)
                if key in expansion:
                    restored_expansion.append((item, expansion[key]))
            for item, is_expanded in restored_expansion:
                item.setExpanded(is_expanded)
            self.intersection.setVisible(mw.parcellation_data is not None)
            self.roi_mode.hide()
            self.apply_search()
            self.length_filter.sync()
            mw.data_tree_widget.doItemsLayout()
            mw.data_tree_widget.verticalScrollBar().setValue(scroll[0])
            mw.data_tree_widget.horizontalScrollBar().setValue(scroll[1])
        finally:
            mw.data_tree_widget.setAutoScroll(auto_scroll)
            mw.data_tree_widget.setUpdatesEnabled(updates_enabled)
            mw.data_tree_widget.blockSignals(blocked)

        if (
            restore_length_focus is not None
            and self.length_filter.isVisible()
            and restore_length_focus.isEnabled()
        ):
            restore_length_focus.setFocus()
            if restore_cursor is not None:
                restore_length_focus.setCursorPosition(restore_cursor)

        # Force visual update to ensure checkbox states are immediately reflected
        if mw.data_tree_widget.viewport():
            mw.data_tree_widget.viewport().update()
        if (
            refresh_selection
            or mw.mesh_layers
            or selected
            or self.inspected_mesh_id is not None
        ):
            self.on_data_item_selected(update_drawing_target=False)

    def build_mesh_tree_items(self) -> None:
        """Build surface items using UUID identity, independently of file names."""
        mw = self.mw
        if not mw.mesh_layers:
            return
        validate_mesh_forest(mw.mesh_layers)
        root = QTreeWidgetItem(mw.data_tree_widget, ["Meshes"])
        root.setIcon(0, mw._tree_icon(QStyle.StandardPixmap.SP_DirIcon))
        items = {}
        for mesh_id, layer in mw.mesh_layers.items():
            item = QTreeWidgetItem([layer["display_name"]])
            items[mesh_id] = item
            item.setIcon(0, mw._tree_icon(QStyle.StandardPixmap.SP_FileIcon))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setData(0, Qt.ItemDataRole.UserRole, {"type": "mesh", "id": mesh_id})
            item.setCheckState(
                0,
                Qt.CheckState.Checked if layer["visible"] else Qt.CheckState.Unchecked,
            )
            provenance = layer["coordinate_provenance"]
            item.setToolTip(
                0,
                f"Path: {layer['path']}\nPoints: {layer['point_count']}\n"
                f"Polygons: {layer['polygon_count']}\nStrips: {layer['strip_count']}\n"
                f"Coordinates: {layer['coordinate_system']} (mm)\n"
                f"Choice: {provenance['choice']}\n"
                f"File SPACE: {provenance['metadata']['declarations']}",
            )
        for mesh_id, layer in mw.mesh_layers.items():
            parent_id = layer.get("parent_id")
            parent = root if parent_id is None else items[parent_id]
            parent.addChild(items[mesh_id])
        for mesh_id, item in items.items():
            mw.mesh_polyline_manager.build_tree(item, mesh_id)
        root.setExpanded(True)

    def _build_tractogram_tree_item(self) -> None:
        """Builds the Tractogram section of the data panel tree."""
        mw = self.mw
        if mw.tractogram_data is None:
            return

        tractogram_header = QTreeWidgetItem(mw.data_tree_widget, ["Tractogram"])
        tractogram_header.setIcon(0, mw._tree_icon(QStyle.StandardPixmap.SP_DirIcon))

        bundle_name = (
            os.path.basename(mw.original_trk_path)
            if mw.original_trk_path
            else "Loaded Bundle"
        )

        bundle_item = QTreeWidgetItem(tractogram_header, [bundle_name])
        bundle_item.setFlags(bundle_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        bundle_state = (
            Qt.CheckState.Checked if mw.bundle_is_visible else Qt.CheckState.Unchecked
        )
        bundle_item.setCheckState(0, bundle_state)
        bundle_item.setData(0, Qt.ItemDataRole.UserRole, {"type": "bundle"})

        count = len(mw.visible_indices)
        ext = (
            mw.original_file_extension.upper()
            if mw.original_file_extension
            else "TRK"
        )
        dims = "N/A"
        if mw.tractogram_reference_grid is not None:
            dims = format_tuple(mw.tractogram_reference_grid.shape, precision=0)
        elif mw.original_trk_header and "dimensions" in mw.original_trk_header:
            dims = format_tuple(mw.original_trk_header["dimensions"], precision=0)

        tooltip_text = f"Type: {ext}\nCount: {count}\nDimensions: {dims}"
        bundle_item.setToolTip(0, tooltip_text)

        sampled = getattr(mw, "sampled_scalar_names", ())
        if mw.original_file_extension != ".trx":
            self.tractogram_data.build_information(bundle_item)
            if sampled:
                self.tractogram_data.build_sampled_fields(bundle_item, sampled)
        source_scalars = [name for name in (mw.scalar_data_per_point or {}) if name not in sampled]
        if mw.original_file_extension == ".trx":
            self.tractogram_data.build_tree(bundle_item)
        elif source_scalars:
            scalars_root = QTreeWidgetItem(bundle_item, ["Scalars"])
            scalars_root.setIcon(0, mw._tree_icon(QStyle.StandardPixmap.SP_DirIcon))
            for scalar_name in source_scalars:
                scalar_item = QTreeWidgetItem(scalars_root, [scalar_name])
                if scalar_name == mw.active_scalar_name:
                    font = scalar_item.font(0)
                    font.setBold(True)
                    scalar_item.setFont(0, font)

        length_item = QTreeWidgetItem(bundle_item, [length_filter_label(mw.length_bounds)])
        length_item.setData(0, Qt.ItemDataRole.UserRole, {"type": "length_filter"})
        self.length_filter.attach(length_item)
        if mw.original_file_extension == ".trx" and (
            groups_for_window(mw) or mw.trx_group_filter
        ):
            self.tractogram_data.attach_group_filter(bundle_item)
        bundle_item.setExpanded(True)
        tractogram_header.setExpanded(True)

    def _build_image_information_items(
        self, parent: QTreeWidgetItem, *, insert_index: int | None = None
    ) -> QTreeWidgetItem:
        """Build the collapsible Information sub-tree for the anatomical image."""
        import nibabel as nib
        from ...visualization import coordinates

        mw = self.mw
        data = mw.anatomical_image_data
        affine = getattr(mw, "anatomical_image_affine", None)
        mmap_image = getattr(mw, "anatomical_mmap_image", None)
        ref_grid = getattr(mw, "anatomical_reference_grid", None)
        panel = getattr(mw, "vtk_panel", None)
        display = getattr(panel, "slice_manager", None) if panel is not None else None

        info = QTreeWidgetItem(["Information"])
        if insert_index is None:
            parent.addChild(info)
        else:
            parent.insertChild(insert_index, info)

        shape = data.shape
        is_rgb = data.ndim == 4 and shape[-1] == 3
        rows: list[tuple[str, str]] = [
            (f"Dimensions: {shape[0]} × {shape[1]} × {shape[2]}", ""),
        ]
        if mmap_image is not None and len(getattr(mmap_image, "source_shape", ())) == 4:
            vol_count = mmap_image.source_shape[3]
            vol_desc = (
                f"{vol_count} (RGB)"
                if mmap_image.rgb
                else f"{vol_count} (active: {mmap_image.volume_index + 1})"
            )
            rows.append((f"Volumes: {vol_desc}", ""))

        spatial_unit = "mm"
        if ref_grid is not None and getattr(ref_grid, "xyzt_units", None):
            unit = ref_grid.xyzt_units[0]
            if unit and unit != "unknown":
                spatial_unit = unit

        if affine is not None:
            voxel_sizes = nib.affines.voxel_sizes(affine)
            rows.append(
                (
                    f"Voxel size: {voxel_sizes[0]:.2f} × {voxel_sizes[1]:.2f} × "
                    f"{voxel_sizes[2]:.2f} {spatial_unit}",
                    f"Voxel size ({spatial_unit}): "
                    f"{voxel_sizes[0]:.6g} × {voxel_sizes[1]:.6g} × {voxel_sizes[2]:.6g}",
                )
            )

        rows.append((f"Data type: {data.dtype} ({'RGB' if is_rgb else 'scalar'})", ""))

        if affine is not None:
            axcodes = "".join(nib.aff2axcodes(affine))
            if coordinates.is_axis_aligned_affine(affine):
                orient_text = f"Orientation: {axcodes} · Axis-aligned"
                orient_tip = (
                    "Canonical voxel axes are aligned with scanner World RAS axes."
                )
            else:
                angle = _obliquity_angle_deg(affine)
                suffix = (
                    f"Oblique ({angle:.1f}°)"
                    if angle is not None and angle >= 0.05
                    else "Oblique"
                )
                orient_text = f"Orientation: {axcodes} · {suffix}"
                orient_tip = (
                    "Image acquisition grid is oblique relative to World RAS."
                )
            rows.append((orient_text, orient_tip))

            lo, hi = coordinates.volume_ras_bounds(shape[:3], affine, half_voxel=False)
            bounds_text = "; ".join(
                f"{axis} [{lo[i]:.2f}, {hi[i]:.2f}]" for i, axis in enumerate("XYZ")
            )
            bounds_tip = "Volume bounds in World RAS (mm):\n" + "; ".join(
                f"{axis} [{lo[i]:.17g}, {hi[i]:.17g}]" for i, axis in enumerate("XYZ")
            )
            rows.append((f"Bounds RAS (mm): {bounds_text}", bounds_tip))

        if not is_rgb and display is not None:
            full_range = display.intensity_ranges.get("Min/Max")
            if full_range is not None:
                low, high = full_range
                rows.append(
                    (
                        f"Intensity range: {low:.4g} – {high:.4g}",
                        f"Min: {low:.17g}\nMax: {high:.17g}",
                    )
                )

        for text, tooltip in rows:
            row_item = QTreeWidgetItem(info, [text])
            if tooltip:
                row_item.setToolTip(0, tooltip)

        metadata = QTreeWidgetItem(info, ["Header"])
        header = getattr(ref_grid, "_nifti_header", None) if ref_grid is not None else None
        header_rows: list[tuple[str, str]] = []
        if header is not None:
            xform_labels = getattr(nib.nifti1.xform_codes, "label", {})
            for key in ("qform_code", "sform_code"):
                code = int(header[key])
                code_name = xform_labels.get(code)
                val_text = f"{code} ({code_name})" if code_name else str(code)
                header_rows.append((f"{key}: {val_text}", ""))
            units = header.get_xyzt_units()
            header_rows.append((f"xyzt_units: {units[0]}, {units[1]}", ""))
            header_rows.append((f"datatype: {header.get_data_dtype()}", ""))
            pixdim = np.asarray(header["pixdim"])
            pixdim_str = np.array2string(pixdim, precision=3, suppress_small=True)
            header_rows.append((f"pixdim: {pixdim_str}", f"pixdim: {pixdim!r}"))
            raw_descrip = bytes(header["descrip"]).split(b"\x00", 1)[0]
            descrip = raw_descrip.decode("utf-8", errors="replace").strip()
            if descrip:
                header_rows.append((f"descrip: {descrip}", descrip))
        if affine is not None:
            aff_short = np.array2string(affine, precision=3, suppress_small=True)
            aff_full = np.array2string(affine, threshold=affine.size)
            header_rows.append((f"affine: {aff_short}", f"affine:\n{aff_full}"))
        if not header_rows:
            header_rows.append(("No header metadata available", ""))

        for text, tooltip in header_rows:
            item = QTreeWidgetItem(metadata, [text])
            item.setToolTip(0, tooltip or text)

        pending = [(info, ())]
        while pending:
            item, path = pending.pop()
            item.setData(
                0,
                Qt.ItemDataRole.UserRole,
                {"type": "image_information", "row": path},
            )
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            pending.extend(
                (item.child(index), (*path, index))
                for index in range(item.childCount())
            )
        return info

    def _build_image_alignment_items(self, parent: QTreeWidgetItem) -> QTreeWidgetItem:
        """Build the collapsible Slice alignment selector under the anatomical image."""
        from ...visualization import coordinates

        mw = self.mw
        panel = getattr(mw, "vtk_panel", None)
        display = getattr(panel, "slice_manager", None) if panel is not None else None
        world_ras = bool(display.world_ras_slices) if display is not None else True
        affine = getattr(mw, "anatomical_image_affine", None)

        alignment_item = QTreeWidgetItem(
            parent, [_format_image_alignment_label(world_ras)]
        )
        alignment_item.setFlags(
            alignment_item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable
        )
        alignment_item.setData(
            0, Qt.ItemDataRole.UserRole, {"type": "image_alignment"}
        )
        if affine is not None and coordinates.is_axis_aligned_affine(affine):
            alignment_tip = (
                "Choose World RAS or Native Voxel Grid slicing.\n"
                "This volume is axis-aligned, so both modes share the same native grid."
            )
        else:
            alignment_tip = (
                "Choose World RAS reslicing or Native Voxel Grid slicing.\n"
                "Click to expand."
            )
        alignment_item.setToolTip(0, alignment_tip)

        for opt_world_ras, _label, tip in _IMAGE_ALIGNMENT_OPTIONS:
            opt_item = QTreeWidgetItem(alignment_item, [""])
            opt_item.setFlags(opt_item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            opt_item.setData(
                0,
                Qt.ItemDataRole.UserRole,
                {"type": "image_alignment_option", "world_ras": opt_world_ras},
            )
            opt_item.setToolTip(0, tip)

        _sync_image_alignment_node(alignment_item, world_ras)
        return alignment_item

    def _build_image_tree_item(self) -> None:
        """Builds the Anatomical Image section of the data panel tree."""
        mw = self.mw
        if mw.anatomical_image_data is None:
            return

        image_header = QTreeWidgetItem(mw.data_tree_widget, ["Anatomical Image"])
        image_header.setIcon(0, mw._tree_icon(QStyle.StandardPixmap.SP_DirIcon))

        image_name = (
            os.path.basename(mw.anatomical_image_path)
            if mw.anatomical_image_path
            else "Loaded Image"
        )

        volume_label = mw._image_volume_label()
        image_item = QTreeWidgetItem(image_header, [image_name + volume_label])
        image_item.setFlags(image_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        image_state = (
            Qt.CheckState.Checked if mw.image_is_visible else Qt.CheckState.Unchecked
        )
        image_item.setCheckState(0, image_state)
        image_item.setData(0, Qt.ItemDataRole.UserRole, {"type": "image"})
        shape_str = format_tuple(mw.anatomical_image_data.shape, precision=0)
        hint = (
            "\nRight-click for volume, RGB, and display options."
            if volume_label
            else "\nRight-click for display options."
        )
        image_item.setToolTip(
            0, f"Path: {mw.anatomical_image_path}\nShape: {shape_str}{hint}"
        )
        self._build_image_information_items(image_item)
        self._build_image_alignment_items(image_item)
        image_item.setExpanded(True)
        image_header.setExpanded(True)

    def _restore_search_view(self) -> None:
        saved, self._search_view = self._search_view, []
        for item, expanded in saved:
            if not sip.isdeleted(item):
                data = item.data(0, Qt.ItemDataRole.UserRole)
                hidden = (
                    isinstance(data, dict)
                    and data.get("type") == "trx_group_filter"
                    and not self.mw.trx_group_filter
                )
                item.setHidden(hidden)
                item.setExpanded(expanded)

    def apply_search(self) -> None:
        tree = self.mw.data_tree_widget
        query = self.search.text().strip().casefold()

        def visit(item, parent_matches):
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if (
                isinstance(data, dict)
                and data.get("type") == "trx_group_filter"
                and not self.mw.trx_group_filter
            ):
                item.setHidden(True)
                return False
            matches = parent_matches or query in item.text(0).casefold()
            if isinstance(data, dict) and data.get("type") == "parcellation_region":
                matches = matches or query == str(data["label"])
            child_matches = False
            self._search_view.append((item, item.isExpanded()))
            for i in range(item.childCount()):
                if visit(item.child(i), matches):
                    child_matches = True
            item.setHidden(not (matches or child_matches))
            if child_matches and not matches:
                item.setExpanded(True)
            return matches or child_matches

        with signals_blocked(tree):
            self._restore_search_view()
            count = tree.topLevelItemCount()
            found = False
            if query:
                for i in range(count):
                    if visit(tree.topLevelItem(i), False):
                        found = True
        self.empty_hint.setText(
            "No matching data" if count else "Open a file from File or drop it here to begin."
        )
        self.empty_hint.setVisible(not count or bool(query and not found))

    def _build_roi_tree_items(self) -> None:
        """Builds the ROI Layers section of the data panel tree."""
        mw = self.mw
        if not mw.roi_layers:
            return

        roi_root_item = QTreeWidgetItem(mw.data_tree_widget, ["ROI Layers"])
        roi_root_item.setIcon(0, mw._tree_icon(QStyle.StandardPixmap.SP_DirIcon))

        for path, roi_info in mw.roi_layers.items():
            roi_name = roi_info.get("display_name", os.path.basename(path))

            state_str = ""
            if path in mw.roi_states:
                if mw.roi_states[path].get("select"):
                    state_str = " [SELECT]"
                elif mw.roi_states[path].get("include"):
                    state_str = " [INCLUDE]"
                elif mw.roi_states[path].get("exclude"):
                    state_str = " [EXCLUDE]"
                state = mw.roi_states[path]
                if state.get("or_group"):
                    state_str += f" [OR {state['or_group']}]"
                if state.get("endpoints"):
                    state_str += f" [{state['endpoints'].upper()} END(S)]"

            display_text = f"{roi_name}{state_str}"
            roi_item = QTreeWidgetItem(roi_root_item, [display_text])

            # Color indicator
            roi_color = roi_info.get("color", (1.0, 0.0, 0.0))
            pixmap = QPixmap(16, 16)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)

            c_r = int(roi_color[0] * 255)
            c_g = int(roi_color[1] * 255)
            c_b = int(roi_color[2] * 255)
            color = QColor(c_r, c_g, c_b)

            painter.setBrush(QBrush(color))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(2, 2, 12, 12)
            painter.end()

            roi_item.setIcon(0, QIcon(pixmap))

            roi_item.setFlags(roi_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            is_visible = mw.roi_visibility.get(path, True)
            roi_state = Qt.CheckState.Checked if is_visible else Qt.CheckState.Unchecked
            roi_item.setCheckState(0, roi_state)
            roi_item.setData(0, Qt.ItemDataRole.UserRole, {"type": "roi", "path": path})

            shape_str = format_tuple(roi_info["data"].shape, precision=0)
            roi_item.setToolTip(0, f"Path: {path}\nShape: {shape_str}")

        roi_root_item.setExpanded(True)

    def _build_odf_tree_item(self) -> None:
        """Builds the ODF Data section of the data panel tree."""
        mw = self.mw
        if mw.odf_data is None:
            return

        odf_header = QTreeWidgetItem(mw.data_tree_widget, ["ODF Data"])
        odf_header.setIcon(0, mw._tree_icon(QStyle.StandardPixmap.SP_DirIcon))

        odf_name = os.path.basename(mw.odf_path) if mw.odf_path else "Loaded ODF"

        odf_file_item = QTreeWidgetItem(odf_header, [odf_name])
        odf_file_item.setData(0, Qt.ItemDataRole.UserRole, {"type": "odf_data"})
        shape_str = format_tuple(mw.odf_data.shape, precision=0)
        odf_file_item.setToolTip(
            0,
            f"Path: {mw.odf_path}\n"
            f"Shape: {shape_str}\n"
            f"SH Order: {mw.odf_sh_order}\n"
            f"SH Basis: {mw.odf_basis_type}",
        )

        # ODF Tunnel View item (checkable for visibility toggle)
        if mw.vtk_panel and (
            mw.vtk_panel.odf_actor is not None
            or getattr(mw, "_session_deferred_odf", False)
        ):
            tunnel_item = QTreeWidgetItem(odf_header, ["ODF Tunnel View"])
            tunnel_item.setFlags(tunnel_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            tunnel_state = (
                Qt.CheckState.Checked
                if mw.odf_tunnel_is_visible
                else Qt.CheckState.Unchecked
            )
            tunnel_item.setCheckState(0, tunnel_state)
            tunnel_item.setData(0, Qt.ItemDataRole.UserRole, {"type": "odf_tunnel"})
            tunnel_item.setToolTip(
                0,
                "Toggle visibility of the ODF Tunnel View.\nRight-click to remove.",
            )

        odf_header.setExpanded(True)

    def _build_parcellation_tree_item(self) -> None:
        """Builds the FreeSurfer Parcellation section of the data panel tree."""
        mw = self.mw
        if mw.parcellation_data is None:
            return

        parcellation_header = QTreeWidgetItem(
            mw.data_tree_widget, ["FreeSurfer Parcellation"]
        )
        parcellation_header.setIcon(0, mw._tree_icon(QStyle.StandardPixmap.SP_DirIcon))

        parc_name = (
            os.path.basename(mw.parcellation_path)
            if mw.parcellation_path
            else "Loaded Parcellation"
        )

        parc_item = QTreeWidgetItem(parcellation_header, [parc_name])
        parc_item.setFlags(parc_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)

        parc_visible = mw._parcellation_overlay_visible
        parc_state = Qt.CheckState.Checked if parc_visible else Qt.CheckState.Unchecked
        parc_item.setCheckState(0, parc_state)
        parc_item.setData(0, Qt.ItemDataRole.UserRole, {"type": "parcellation"})

        shape_str = format_tuple(mw.parcellation_data.shape, precision=0)
        if mw._parcellation_label_count is None:
            mw._parcellation_label_count = np.count_nonzero(
                np.unique(mw.parcellation_data)
            )
        n_labels = mw._parcellation_label_count
        parc_item.setToolTip(
            0,
            f"Path: {mw.parcellation_path}\n"
            f"Shape: {shape_str}\n"
            f"Total Labels: {n_labels}",
        )

        # Connected Regions submenu — organized by hemisphere
        connected_labels = mw.parcellation_connected_labels
        if connected_labels:
            self._build_connected_regions_tree(parc_item, connected_labels)

        parc_item.setExpanded(True)
        parcellation_header.setExpanded(True)

    def _build_connected_regions_tree(
        self,
        parent_item: QTreeWidgetItem,
        connected_labels: Set[int],
    ) -> None:
        """Builds the Connected Regions sub-tree under a parcellation item."""
        mw = self.mw
        connected_item = QTreeWidgetItem(
            parent_item, [f"Connected Regions ({len(connected_labels)})"]
        )
        connected_item.setIcon(0, mw._tree_icon(QStyle.StandardPixmap.SP_DirIcon))

        main_labels = mw.parcellation_main_labels

        # Classify regions by hemisphere
        left_regions: List[Tuple[int, str]] = []
        right_regions: List[Tuple[int, str]] = []
        other_regions: List[Tuple[int, str]] = []

        for label in connected_labels:
            label_name = mw.parcellation_labels.get(int(label), f"Region_{label}")
            hemisphere = classify_region_hemisphere(label_name)
            if hemisphere == "left":
                left_regions.append((label, label_name))
            elif hemisphere == "right":
                right_regions.append((label, label_name))
            else:
                other_regions.append((label, label_name))

        left_regions.sort(key=lambda x: x[1].lower())
        right_regions.sort(key=lambda x: x[1].lower())
        other_regions.sort(key=lambda x: x[1].lower())

        # Build hemisphere folders
        hemisphere_data = [
            ("Left Hemisphere", left_regions),
            ("Right Hemisphere", right_regions),
            ("Bilateral/Other", other_regions),
        ]
        for folder_name, regions in hemisphere_data:
            if not regions:
                continue
            folder = QTreeWidgetItem(
                connected_item, [f"{folder_name} ({len(regions)})"]
            )
            folder.setIcon(0, mw._tree_icon(QStyle.StandardPixmap.SP_DirIcon))
            self._add_region_items(folder, regions, main_labels)
            folder.setExpanded(False)

        connected_item.setExpanded(False)

    def _add_region_items(
        self,
        parent_item: QTreeWidgetItem,
        regions: List[Tuple[int, str]],
        main_labels: Set[int],
    ) -> None:
        """Adds individual region items to a hemisphere folder."""
        mw = self.mw
        parc_states = mw.parcellation_region_states

        for label, label_name in regions:
            display_name = label_name
            state = parc_states.get(int(label), {})
            if state.get("include"):
                display_name = f"{label_name} [INC]"
            elif state.get("exclude"):
                display_name = f"{label_name} [EXC]"

            region_item = QTreeWidgetItem(parent_item, [display_name])
            region_item.setFlags(region_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)

            has_actor = int(label) in main_labels
            region_visible = mw.parcellation_region_visibility.get(
                int(label), has_actor
            )
            region_state = (
                Qt.CheckState.Checked if region_visible else Qt.CheckState.Unchecked
            )
            region_item.setCheckState(0, region_state)

            region_item.setData(
                0,
                Qt.ItemDataRole.UserRole,
                {"type": "parcellation_region", "label": int(label)},
            )

            actor_status = "Active (has actor)" if has_actor else "On-demand"
            region_item.setToolTip(
                0,
                f"Label ID: {label}\nStatus: {actor_status}\nToggle to show/hide",
            )

    def _collect_expanded_items(
        self, item: QTreeWidgetItem, path: str, expanded_set: set
    ) -> None:
        """Recursively collects paths of expanded items."""
        # Build path using first part of item text (before any brackets/tags)
        item_text = item.text(0).split(" [")[0].split(" (")[0]
        current_path = f"{path}/{item_text}" if path else item_text

        if item.isExpanded():
            expanded_set.add(current_path)

        for i in range(item.childCount()):
            self._collect_expanded_items(item.child(i), current_path, expanded_set)

    def _restore_expanded_items(
        self, item: QTreeWidgetItem, path: str, expanded_set: set
    ) -> None:
        """Recursively restores expansion state of items."""
        # Build path using first part of item text (before any brackets/tags)
        item_text = item.text(0).split(" [")[0].split(" (")[0]
        current_path = f"{path}/{item_text}" if path else item_text

        if current_path in expanded_set:
            item.setExpanded(True)

        for i in range(item.childCount()):
            self._restore_expanded_items(item.child(i), current_path, expanded_set)

    def refresh_image_alignment_items(self) -> None:
        """Sync Slice alignment tree labels in-place without rebuilding the tree."""
        mw = self.mw
        tree = getattr(mw, "data_tree_widget", None)
        panel = getattr(mw, "vtk_panel", None)
        display = getattr(panel, "slice_manager", None) if panel is not None else None
        if tree is None or display is None:
            return
        world_ras = bool(display.world_ras_slices)
        with signals_blocked(tree):
            for item in _tree_items(tree):
                metadata = item.data(0, Qt.ItemDataRole.UserRole)
                if (
                    isinstance(metadata, dict)
                    and metadata.get("type") == "image_alignment"
                ):
                    _sync_image_alignment_node(item, world_ras)
                    return

    def refresh_image_volume_label(self) -> None:
        """Update the image entry without losing tree selection or expansion."""
        mw = self.mw
        tree = mw.data_tree_widget
        with signals_blocked(tree):
            for index in range(tree.topLevelItemCount()):
                parent = tree.topLevelItem(index)
                for child_index in range(parent.childCount()):
                    item = parent.child(child_index)
                    metadata = item.data(0, Qt.ItemDataRole.UserRole)
                    if isinstance(metadata, dict) and metadata.get("type") == "image":
                        name = os.path.basename(mw.anatomical_image_path)
                        item.setText(0, name + mw._image_volume_label())
                        item.setToolTip(
                            0,
                            f"Path: {mw.anatomical_image_path}\n"
                            f"Shape: {mw.anatomical_image_data.shape}\n"
                            "Right-click for volume, RGB, and display options.",
                        )
                        for sub_idx in range(item.childCount()):
                            sub = item.child(sub_idx)
                            sub_meta = sub.data(0, Qt.ItemDataRole.UserRole)
                            if (
                                isinstance(sub_meta, dict)
                                and sub_meta.get("type") == "image_information"
                                and sub_meta.get("row") == ()
                            ):
                                info_expanded = sub.isExpanded()
                                header_expanded = (
                                    sub.child(sub.childCount() - 1).isExpanded()
                                    if sub.childCount() > 0
                                    else False
                                )
                                item.takeChild(sub_idx)
                                rebuilt = self._build_image_information_items(
                                    item, insert_index=sub_idx
                                )
                                rebuilt.setExpanded(info_expanded)
                                if rebuilt.childCount() > 0:
                                    rebuilt.child(rebuilt.childCount() - 1).setExpanded(
                                        header_expanded
                                    )
                                break
                        return
