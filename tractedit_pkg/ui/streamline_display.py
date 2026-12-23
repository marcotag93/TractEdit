"""Streamline geometry controls and external scalar map import."""

from pathlib import Path
import struct
import zlib

import nibabel as nib
import numpy as np
from PyQt6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from ..file_dialogs import choose_input
from ..streamline_maps import sample_scalar_map
from ..workers import run_bundle_calculation


def sample_map(mw):
    if (
        mw.tractogram_data is None
        or getattr(mw, "_session_busy", False)
        or getattr(mw, "_shutdown_requested", False)
    ):
        return
    path, _ = choose_input(
        QFileDialog.getOpenFileName,
        mw, "Sample registered scalar map", "", "NIfTI scalar map (*.nii *.nii.gz)"
    )
    if (
        not path
        or mw.tractogram_data is None
        or getattr(mw, "_session_busy", False)
        or getattr(mw, "_shutdown_requested", False)
    ):
        return
    lines = mw.tractogram_data
    try:
        values = run_bundle_calculation(
            mw, "Sampling scalar map…", "_sample_map_worker",
            lambda cancelled: sample_scalar_map(path, lines, cancelled),
        )
    except (OSError, ValueError, RuntimeError, KeyError, struct.error, zlib.error,
            nib.filebasedimages.ImageFileError, nib.spatialimages.HeaderDataError,
            np.linalg.LinAlgError, EOFError, MemoryError) as error:
        QMessageBox.warning(mw, "Sample scalar map", str(error))
        return
    if values is None:
        return
    fields = dict(mw.scalar_data_per_point or {})
    filename = Path(path).name
    lower = filename.lower()
    if lower.endswith(".nii.gz"):
        stem = filename[:-7]
    elif lower.endswith(".nii"):
        stem = filename[:-4]
    else:
        stem = filename
    stem = "".join(c if c.isalnum() or c in "_-" else "_" for c in stem) or "map"
    existing = {key.casefold() for key in fields}
    name = stem
    number = 1
    while name.casefold() in existing or name.casefold() == "_tractedit_bboxes":
        number += 1
        name = f"{stem}_{number}"
    fields[name] = values
    mw.scalar_data_per_point = fields
    mw.sampled_scalar_names.add(name)
    if mw.active_scalar_name is None:
        mw.active_scalar_name = name
        mw.scalar_range_initialized = False
    mw._mark_dirty()
    mw._update_data_panel_display()
    mw._update_action_states()
    mw.vtk_panel.update_status(f"Sampled {name}. Select its per-vertex array to inspect or colour.")


def add_geometry_controls(menu, mw):
    def thickness():
        if mw.tractogram_data is None:
            return
        manager = mw.vtk_panel.streamlines_manager
        scale, ok = QInputDialog.getDouble(
            mw, "Streamline thickness", "Width / radius multiplier",
            manager.width_scale, 0.1, 20., 2,
        )
        if ok and scale != manager.width_scale:
            manager.width_scale = scale
            mw._mark_dirty()
            mw.vtk_panel.update_main_streamlines_actor(force=True)

    def slab():
        if mw.tractogram_data is None:
            return
        panel = mw.vtk_panel
        manager = panel.streamlines_manager
        choices = ["Off", "Sagittal", "Coronal", "Axial"]
        current = manager.slab_axis
        name, ok = QInputDialog.getItem(
            mw, "Slice slab", "Clip around current slice",
            choices, 0 if current is None else current + 1, False,
        )
        if not ok:
            return
        axis = choices.index(name) - 1
        new_axis = axis if axis >= 0 else None
        new_width = manager.slab_half_width
        if new_axis is not None:
            if panel.axial_slice_actor is None:
                return
            width, ok = QInputDialog.getDouble(
                mw, "Slice slab", "Half-width on each side (mm)",
                manager.slab_half_width, 0.01, 1000., 2,
            )
            if not ok:
                return
            new_width = width
        if new_axis == manager.slab_axis and new_width == manager.slab_half_width:
            return
        manager.slab_half_width = new_width
        manager.slab_axis = new_axis
        manager.update_slab()
        mw._mark_dirty()
        panel._render_all()

    mw.streamline_thickness_action = menu.addAction("Thickness…", thickness)
    mw.streamline_thickness_action.setEnabled(False)
    mw.slice_slab_action = menu.addAction("Slice slab…", slab)
    mw.slice_slab_action.setEnabled(False)
