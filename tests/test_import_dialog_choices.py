"""Coordinate choices at the mesh and polyline import boundaries."""

import pytest
from PyQt6.QtWidgets import QDialog, QDialogButtonBox

from tractedit_pkg.mesh.model import mesh_space_metadata
from tractedit_pkg.ui.mesh_import_dialog import MeshImportDialog
from tractedit_pkg.ui.polyline_csv_dialog import PolylineImportDialog


@pytest.fixture(scope="module")
def app(qapp):
    return qapp


def test_obj_prompts_for_coordinates_before_import(app):
    dialog = MeshImportDialog(mesh_space_metadata("obj_file", None))
    assert "Choose" in dialog.coordinate_combo.currentText()
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Rejected
    dialog.coordinate_combo.setCurrentIndex(dialog.coordinate_combo.findData("LPS"))
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.coordinates["coordinate_system"] == "LPS"


def test_mesh_dialog_override_formats_empty_invalid_metadata(app):
    dialog = MeshImportDialog(mesh_space_metadata("vtp_field_data", ()))
    dialog.coordinate_combo.setCurrentIndex(dialog.coordinate_combo.findData("RAS"))
    message = dialog.message_label.text()
    assert "metadata invalid:" in message
    assert "metadata :" not in message


def test_csv_requires_readable_preview_and_coordinate_choice(app, monkeypatch):
    monkeypatch.setattr(PolylineImportDialog, "_start_preview", lambda *_: None)
    dialog = PolylineImportDialog(None, ("points.csv",))
    ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert not ok.isEnabled()
    dialog._show_preview((["1,2,3"], None, ""))
    assert not ok.isEnabled()
    dialog.space_combo.setCurrentIndex(dialog.space_combo.findData("RAS"))
    assert ok.isEnabled()
    dialog._show_preview(([], None, "Cannot read file"))
    assert not ok.isEnabled()
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Rejected
    dialog._show_preview((["1,2,3"], None, ""))
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.options()["space"] == "RAS"
