"""Cortical overlay presentation on a detached mapper input."""

import math
import struct
import xml.etree.ElementTree as ET
from xml.parsers.expat import ExpatError
import zlib

import nibabel as nib
import numpy as np
from PyQt6.QtCore import QSignalBlocker
from PyQt6.QtGui import QAction, QActionGroup
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonCore import VTK_UNSIGNED_CHAR, vtkWindow

from ..file_dialogs import choose_input
from ..mesh_io.cortical_overlay import (
    CORTICAL_COLORMAPS,
    CORTICAL_COLORMAP_LABELS,
    CorticalOverlayData,
    compute_scalar_range,
    infer_overlay_preset,
    overlay_mapper,
    read_overlay_data,
)
from ..workers import run_bundle_calculation

_OVERLAY_FILTER = (
    "Cortical overlay (*.curv *.sulc *.thickness *.annot *.label.gii *.shape.gii *.func.gii)"
)


def _scalar_overlay_values(layer) -> np.ndarray | None:
    if "cortical_overlay" not in layer:
        return None
    overlay = layer["cortical_overlay"]
    if isinstance(overlay, np.ndarray) and overlay.ndim == 1:
        return overlay
    if isinstance(overlay, str):
        array = layer["polydata"].GetPointData().GetArray(overlay)
        if array is not None and array.GetNumberOfComponents() == 1:
            return vtk_to_numpy(array)
    return None


def _info_from_data(data: CorticalOverlayData) -> dict:
    info: dict = {
        "kind": data.kind,
        "name": data.name,
        "metric_label": data.metric_label,
        "unit": data.unit,
        "colormap": data.colormap,
        "hemisphere": data.hemisphere,
    }
    if data.kind == "scalar":
        info["raw_range"] = data.raw_range
        info["auto_range"] = data.auto_range
        info["scalar_range"] = data.auto_range
        info["manual_range"] = False
    else:
        info["label_indices"] = data.label_indices
        info["label_names"] = data.label_names
    return info


def _scalar_info(layer, values: np.ndarray) -> dict:
    existing = layer.get("cortical_overlay_info")
    if (
        isinstance(existing, dict)
        and existing.get("kind") == "scalar"
        and existing.get("colormap") in CORTICAL_COLORMAPS
        and existing.get("scalar_range") is not None
    ):
        return existing
    overlay = layer["cortical_overlay"]
    source_name = overlay if isinstance(overlay, str) else "Overlay"
    colormap, metric_label, unit, hemi = infer_overlay_preset(source_name)
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    raw_range = (
        (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    )
    auto_range = (
        compute_scalar_range(finite, symmetric_zero=(colormap == "coolwarm"))
        if finite.size
        else raw_range
    )
    return {
        "kind": "scalar",
        "name": source_name,
        "metric_label": metric_label,
        "unit": unit,
        "colormap": colormap,
        "hemisphere": hemi,
        "raw_range": raw_range,
        "auto_range": auto_range,
        "scalar_range": auto_range,
        "manual_range": False,
    }


class _ScalarRangeDialog(QDialog):
    """Adjust scalar display bounds for the active cortical overlay."""

    def __init__(
        self,
        title: str,
        current_range: tuple[float, float],
        auto_range: tuple[float, float],
        raw_range: tuple[float, float],
        *,
        manual_range: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._initial_range = (float(current_range[0]), float(current_range[1]))
        self._auto_range = auto_range
        self._raw_range = raw_range
        self.manual_range = bool(manual_range)
        self._preset: str | None = None if self.manual_range else "auto"
        self._edited = False

        layout = QVBoxLayout(self)
        summary = QLabel(
            f"Raw range: [{raw_range[0]:.4g}, {raw_range[1]:.4g}] · "
            f"Auto 2–98%: [{auto_range[0]:.4g}, {auto_range[1]:.4g}]"
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)

        span = abs(raw_range[1] - raw_range[0])
        mag = max(
            abs(raw_range[0]), abs(raw_range[1]),
            abs(current_range[0]), abs(current_range[1]), 0.0,
        )
        scale_ref = span if span > 0 else mag
        decimals = (
            max(4, min(10, int(math.ceil(-math.log10(scale_ref))) + 3))
            if math.isfinite(scale_ref) and 0 < scale_ref < 1.0
            else 4
        )
        bound = min(max(1e9, mag * 10.0), 1e300) if math.isfinite(mag) else 1e9
        step = (
            max(span / 100.0, 10.0 ** (-decimals))
            if math.isfinite(span) and span > 0
            else 0.01
        )
        form = QFormLayout()
        self.min_spin = QDoubleSpinBox(self)
        self.max_spin = QDoubleSpinBox(self)
        for spin, val in ((self.min_spin, current_range[0]), (self.max_spin, current_range[1])):
            spin.setDecimals(decimals)
            spin.setRange(-bound, bound)
            spin.setSingleStep(step)
            spin.setValue(float(val))
            spin.valueChanged.connect(self._on_spin_changed)
        form.addRow("Min:", self.min_spin)
        form.addRow("Max:", self.max_spin)
        layout.addLayout(form)

        self.error_label = QLabel(self)
        self.error_label.hide()
        layout.addWidget(self.error_label)

        presets = QHBoxLayout()
        auto_btn = QPushButton("Auto (2–98%)", self)
        auto_btn.clicked.connect(self._apply_auto)
        full_btn = QPushButton("Full Min/Max", self)
        full_btn.clicked.connect(self._apply_full)
        presets.addWidget(auto_btn)
        presets.addWidget(full_btn)
        layout.addLayout(presets)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self._validate()

    def _apply_auto(self) -> None:
        with QSignalBlocker(self.min_spin), QSignalBlocker(self.max_spin):
            self.min_spin.setValue(float(self._auto_range[0]))
            self.max_spin.setValue(float(self._auto_range[1]))
        self.manual_range = False
        self._preset = "auto"
        self._edited = False
        self._validate()

    def _apply_full(self) -> None:
        with QSignalBlocker(self.min_spin), QSignalBlocker(self.max_spin):
            self.min_spin.setValue(float(self._raw_range[0]))
            self.max_spin.setValue(float(self._raw_range[1]))
        self.manual_range = True
        self._preset = "full"
        self._edited = False
        self._validate()

    def _on_spin_changed(self) -> None:
        self.manual_range = True
        self._preset = None
        self._edited = True
        self._validate()

    def _validate(self) -> None:
        valid = self.min_spin.value() <= self.max_spin.value()
        ok_btn = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setEnabled(valid)
        if valid:
            self.error_label.hide()
        else:
            self.error_label.setText("Minimum must be less than or equal to maximum.")
            self.error_label.show()

    def selected_range(self) -> tuple[float, float]:
        if not self.manual_range:
            return self._auto_range
        if self._preset == "full":
            return self._raw_range
        if not self._edited:
            return self._initial_range
        return (float(self.min_spin.value()), float(self.max_spin.value()))


def _texture_loading(mw, mesh_id: str) -> bool:
    status = getattr(mw.mesh_manager, "texture_status", None)
    return callable(status) and status(mesh_id) == "loading"


def add_overlay_actions(menu, mw, mesh_id):
    layer = mw.mesh_layers[mesh_id]
    if "texture" in layer or _texture_loading(mw, mesh_id):
        return
    mesh = layer["polydata"]
    fields = mesh.GetPointData()
    names = []
    for i in range(fields.GetNumberOfArrays()):
        array = fields.GetArray(i)
        name = fields.GetArrayName(i)
        if not array or not name or array == fields.GetNormals():
            continue
        components = array.GetNumberOfComponents()
        if components == 1 or (
            components in (3, 4) and array.GetDataType() == VTK_UNSIGNED_CHAR
        ):
            names.append(name)

    def commit(overlay, info):
        if (
            mw.mesh_layers.get(mesh_id) is not layer
            or not mw.mesh_manager._can_mutate()
            or "texture" in layer
            or _texture_loading(mw, mesh_id)
        ):
            return
        try:
            if overlay is None:
                mapper = overlay_mapper(mesh, None)
            elif isinstance(info, dict) and info.get("kind") == "scalar":
                mapper = overlay_mapper(
                    mesh,
                    overlay,
                    colormap=info["colormap"],
                    scalar_range=info["scalar_range"],
                )
            else:
                mapper = overlay_mapper(mesh, overlay)
        except ValueError as error:
            QMessageBox.warning(mw, "Cortical overlay", str(error))
            return
        actor = mw.vtk_panel.mesh_actors[mesh_id]
        previous_mapper = actor.GetMapper()
        actor.SetMapper(mapper)
        if previous_mapper is not None and previous_mapper is not mapper:
            window = getattr(mw.vtk_panel, "render_window", None)
            if isinstance(window, vtkWindow):
                previous_mapper.ReleaseGraphicsResources(window)
            previous_mapper.RemoveAllInputs()
        if overlay is None:
            layer.pop("cortical_overlay", None)
            layer.pop("cortical_overlay_info", None)
        else:
            layer["cortical_overlay"] = overlay
            if info is None:
                layer.pop("cortical_overlay_info", None)
            else:
                layer["cortical_overlay_info"] = info
        mw._mark_dirty()
        sync_transparency = getattr(mw.vtk_panel, "_sync_mesh_transparency", None)
        if callable(sync_transparency):
            sync_transparency()
        mw.vtk_panel._render_all()

    def show(mode):
        overlay = None
        info = None
        if mode == "file":
            path, _ = choose_input(
                QFileDialog.getOpenFileName,
                mw, "Overlay for " + layer["display_name"], "",
                _OVERLAY_FILTER,
            )
            if not path:
                return
            try:
                loaded = run_bundle_calculation(
                    mw, "Loading cortical overlay...", "_cortical_overlay_worker",
                    lambda cancelled: read_overlay_data(path, layer["point_count"]),
                )
            except (OSError, EOFError, ValueError, IndexError, TypeError, KeyError,
                    struct.error, zlib.error, ET.ParseError, ExpatError,
                    nib.filebasedimages.ImageFileError) as error:
                QMessageBox.warning(mw, "Cortical overlay", str(error))
                return
            if loaded is None:
                return
            overlay = loaded.values
            info = _info_from_data(loaded)
        elif mode == "embedded":
            name, ok = QInputDialog.getItem(mw, "Surface scalars", "Point array", names, 0, False)
            if not ok:
                return
            overlay = name
            arr = fields.GetArray(name)
            if arr is not None and arr.GetNumberOfComponents() == 1:
                raw = vtk_to_numpy(arr)
                finite = np.asarray(raw, dtype=np.float64)
                finite = finite[np.isfinite(finite)]
                if finite.size:
                    cmap, metric_label, unit, hemi = infer_overlay_preset(name)
                    auto_range = compute_scalar_range(
                        finite, symmetric_zero=(cmap == "coolwarm")
                    )
                    info = {
                        "kind": "scalar",
                        "name": name,
                        "metric_label": metric_label,
                        "unit": unit,
                        "colormap": cmap,
                        "hemisphere": hemi,
                        "raw_range": (float(finite.min()), float(finite.max())),
                        "auto_range": auto_range,
                        "scalar_range": auto_range,
                        "manual_range": False,
                    }
        elif "cortical_overlay" not in layer:
            return
        commit(overlay, info)

    def set_colormap(cmap: str):
        values = _scalar_overlay_values(layer)
        if values is None:
            return
        info = dict(_scalar_info(layer, values))
        info["colormap"] = cmap
        try:
            auto_range = compute_scalar_range(values, symmetric_zero=(cmap == "coolwarm"))
        except ValueError as error:
            QMessageBox.warning(mw, "Cortical overlay", str(error))
            return
        info["auto_range"] = auto_range
        if not info.get("manual_range", False):
            info["scalar_range"] = auto_range
        commit(layer["cortical_overlay"], info)

    def edit_scalar_range():
        values = _scalar_overlay_values(layer)
        if values is None:
            return
        overlay_before = layer["cortical_overlay"]
        info = dict(_scalar_info(layer, values))
        dialog = _ScalarRangeDialog(
            f"Scalar range — {info['metric_label']}",
            info["scalar_range"],
            info["auto_range"],
            info["raw_range"],
            manual_range=info.get("manual_range", False),
            parent=mw,
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            info["scalar_range"] = dialog.selected_range()
            info["manual_range"] = dialog.manual_range
        finally:
            dialog.deleteLater()
        if (
            mw.mesh_layers.get(mesh_id) is not layer
            or layer.get("cortical_overlay") is not overlay_before
        ):
            return
        commit(overlay_before, info)

    menu.addAction("Load cortical overlay...", lambda: show("file"))
    if names:
        menu.addAction("Display vertex array...", lambda: show("embedded"))
    scalar_values = _scalar_overlay_values(layer)
    if scalar_values is not None:
        scalar_info = _scalar_info(layer, scalar_values)
        cmap_menu = menu.addMenu("Overlay colormap")
        cmap_group = QActionGroup(cmap_menu)
        cmap_group.setExclusive(True)
        for cmap in CORTICAL_COLORMAPS:
            action = QAction(CORTICAL_COLORMAP_LABELS[cmap], cmap_menu)
            action.setCheckable(True)
            action.setChecked(scalar_info["colormap"] == cmap)
            action.triggered.connect(lambda _checked=False, name=cmap: set_colormap(name))
            cmap_group.addAction(action)
            cmap_menu.addAction(action)
        menu.addAction("Overlay scalar range...", edit_scalar_range)
    menu.addAction("Use uniform surface colour", lambda: show("clear"))
