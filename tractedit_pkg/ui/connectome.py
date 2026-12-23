"""Interactive atlas lookup and connectivity matrix controls."""

import numpy as np
from PyQt6.QtCore import QAbstractTableModel, Qt
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QLabel, QMessageBox, QPushButton, QTableView, QVBoxLayout,
)

from ..file_dialogs import choose_input
from ..logic.connectivity.atlas_lut import read_atlas_lut
from ..logic.connectivity.edge_analysis import edge_matrix, radial_labels
from ..logic.connectivity.manager import _gather_endpoints
from ..tractogram_arrays import collect_arrays
from ..workers import run_bundle_calculation


def load_atlas_lut(mw):
    atlas = mw.parcellation_data
    if atlas is None:
        return
    path, _ = choose_input(
        QFileDialog.getOpenFileName,
        mw, "Atlas lookup table", "", "Lookup tables (*.csv *.tsv *.txt *.lut)",
    )
    if not path or mw.parcellation_data is not atlas:
        return
    try:
        names, colors = read_atlas_lut(path)
    except (ValueError, OSError) as error:
        QMessageBox.warning(mw, "Atlas lookup table", str(error))
        return
    mw.parcellation_labels.update(names)
    mw.custom_atlas_colors = {**getattr(mw, "custom_atlas_colors", {}), **colors}
    mw.parcellation_label_colors.update(colors)
    for label, region_actor in mw.parcellation_region_actors.items():
        if label in colors:
            region_actor.GetProperty().SetColor(*(v / 255 for v in colors[label][:3]))
    deferred = getattr(mw, "_session_deferred_regions", None)
    if isinstance(deferred, dict):
        for label, presentation in deferred.items():
            if label in colors:
                presentation["color"] = tuple(v / 255 for v in colors[label][:3])
    mw.vtk_panel._render_all()
    mw._mark_dirty()
    mw._update_data_panel_display()


class MatrixModel(QAbstractTableModel):
    def __init__(self, matrix, names, parent):
        super().__init__(parent)
        self.matrix = matrix
        self.names = names

    def rowCount(self, parent):
        return 0 if parent.isValid() else len(self.names)

    def columnCount(self, parent):
        return self.rowCount(parent)

    def headerData(self, section, orientation, role):
        if role == Qt.ItemDataRole.DisplayRole:
            return self.names[section]

    def data(self, index, role):
        if index.isValid() and role == Qt.ItemDataRole.DisplayRole:
            return format(self.matrix[index.row(), index.column()], ".7g")


def explore_matrix(mw):
    if (
        mw.tractogram_data is None
        or mw.parcellation_data is None
        or mw.parcellation_affine is None
    ):
        return
    manager = mw.connectivity_manager
    owner = manager._endpoint_cache_owner()
    options = QDialog(mw)
    options.finished.connect(options.deleteLater)
    options.setWindowTitle("Explore connectivity")
    form = QFormLayout(options)
    metric = QComboBox()
    metric.addItem("Streamline count", ("count", None))
    fields = [a for a in collect_arrays(mw) if a.association in ("point", "streamline")
              and a.components == 1 and a.dtype.kind in "fiu"]
    for index, array in enumerate(fields):
        mode = "mean" if array.association == "point" else "sum"
        metric.addItem(f"{mode.title()} of {array.name} ({array.association})", (mode, index))
    form.addRow("Edge statistic", metric)
    radius = QComboBox()
    for value in (0, 2, 3, 4):
        radius.addItem(f"{value} mm", value)
    form.addRow("Radial endpoint search", radius)
    wm = QCheckBox("Reassign FreeSurfer white matter (IDs 2 and 41)")
    wm.setEnabled(False)
    radius.currentIndexChanged.connect(lambda index: wm.setEnabled(index > 0))
    form.addRow(wm)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(options.accept)
    buttons.rejected.connect(options.reject)
    form.addRow(buttons)
    if not options.exec() or manager._endpoint_cache_owner() != owner:
        return
    distance = radius.currentData()
    excluded = (2, 41) if distance and wm.isChecked() else ()
    mode, index = metric.currentData()
    statistic = metric.currentText()
    visible = np.fromiter(mw.visible_indices, dtype=np.int64)
    if manager._ensure_endpoint_labels(visible) is None:
        return
    cached = mw.parcellation_visible_indices
    rows = np.isin(cached, visible) & (mw._parcellation_endpoint_labels_computed[cached] == 1)
    ids = cached[rows]
    starts, ends = mw.parcellation_start_labels[rows], mw.parcellation_end_labels[rows]
    atlas, affine, lines = mw.parcellation_data, mw.parcellation_affine.copy(), mw.tractogram_data
    field = fields[index].values if index is not None else None

    def calculate(cancelled):
        first, last = starts, ends
        if distance and len(ids):
            _, a, b = _gather_endpoints(lines, ids)
            labels = radial_labels(atlas, affine, np.concatenate((a, b)),
                                   np.concatenate((first, last)), distance, excluded, cancelled)
            if labels is None:
                return None
            first, last = np.split(labels, 2)
        result = edge_matrix(first, last, ids, field, mode, cancelled)
        return (*result, first, last) if result is not None else None

    try:
        result = run_bundle_calculation(mw, "Computing connectivity...", "_connectome_worker", calculate)
    except (ValueError, IndexError, MemoryError, np.linalg.LinAlgError) as error:
        QMessageBox.warning(mw, "Connectivity", str(error))
        return
    if result is None or manager._endpoint_cache_owner() != owner:
        return
    labels, matrix, first, last = result
    if not len(labels):
        QMessageBox.information(mw, "Connectivity", "No labelled endpoints.")
        return
    names = [mw.parcellation_labels.get(int(key), f"Region_{key}") for key in labels]
    dialog = QDialog(mw)
    dialog.finished.connect(dialog.deleteLater)
    dialog.setWindowTitle(statistic)
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel("Click an edge to keep its visible streamlines in 3D. Undo restores visibility."))
    table = QTableView()
    table.setModel(MatrixModel(matrix, names, table))
    layout.addWidget(table)

    def isolate(cell):
        if owner != manager._endpoint_cache_owner():
            dialog.reject()
            return
        i, j = labels[cell.row()], labels[cell.column()]
        hits = ids[((first == i) & (last == j)) | ((first == j) & (last == i))]
        keep = mw.visible_indices.intersection(hits.tolist())
        if not keep:
            return
        removed = mw.visible_indices - keep
        if removed:
            mw.state_manager.save_streamline_deletion_for_undo(removed)
            mw.manual_visible_indices.difference_update(removed)
            mw.roi_manager.apply_logic_filters(recalculate_skip=True)
            mw._update_action_states()
        dialog.accept()

    table.clicked.connect(isolate)
    export = QPushButton("Export matrix...")
    export.clicked.connect(lambda: manager.export_connectivity_matrix({
        "matrix": matrix, "labels": labels.tolist(), "label_names": names,
        "n_streamlines": len(ids), "n_regions": len(labels), "statistic": statistic,
        "radius_mm": distance, "excluded_labels": list(excluded) if distance else [],
    }))
    layout.addWidget(export)
    dialog.resize(760, 500)
    dialog.exec()
