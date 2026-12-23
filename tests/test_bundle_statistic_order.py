from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from tractedit_pkg.file_io import bundle_stats


def test_centroid_uses_original_id_order_and_handles_missing_path(monkeypatch):
    line = np.asfortranarray([[0., 0., 0.], [1., 0., 0.]])
    window = SimpleNamespace(
        vtk_panel=Mock(), original_trk_affine=np.eye(4), original_trk_path=None,
        original_trk_header={}, original_file_extension=".trk",
        tractogram_data={1: line, 8: line[::-1]}, visible_indices={8, 1},
    )
    save_dialog = Mock(return_value=("", ""))
    monkeypatch.setattr(bundle_stats.file_io.QFileDialog, "getSaveFileName", save_dialog)
    finalize = bundle_stats._finalize_statistic_save
    result = Mock(wraps=finalize)
    monkeypatch.setattr(bundle_stats, "_finalize_statistic_save", result)

    bundle_stats.calculate_and_save_statistic(window, "centroid")

    centroid = result.call_args.args[1]
    np.testing.assert_array_equal(centroid[[0, -1]], line)
    assert save_dialog.call_args.args[2] == "tractogram_centroid.trk"


def test_medoid_warning_describes_visible_streamline_limit(monkeypatch):
    window = SimpleNamespace(
        vtk_panel=Mock(), original_trk_affine=np.eye(4),
        original_trk_header={}, original_file_extension=".trk",
        tractogram_data=range(200_000), visible_indices=range(100_001),
    )
    warning = Mock()
    monkeypatch.setattr(bundle_stats.file_io.QMessageBox, "warning", warning)

    bundle_stats.calculate_and_save_statistic(window, "medoid")

    warning.assert_called_once()
    message = warning.call_args.args[2]
    assert "100,001 visible streamlines" in message
    assert "up to 100,000 visible streamlines" in message


def test_medoid_accepts_100000_visible_streamlines(monkeypatch):
    window = SimpleNamespace(
        vtk_panel=Mock(), original_trk_affine=np.eye(4),
        original_trk_header={}, original_file_extension=".trk",
        tractogram_data=range(200_000), visible_indices=range(100_000),
    )
    worker = Mock()
    monkeypatch.setattr(
        bundle_stats.file_io, "MedoidCalculationThread", Mock(return_value=worker)
    )
    monkeypatch.setattr(bundle_stats.file_io, "QProgressDialog", Mock())
    warning = Mock()
    monkeypatch.setattr(bundle_stats.file_io.QMessageBox, "warning", warning)

    bundle_stats.calculate_and_save_statistic(window, "medoid")

    warning.assert_not_called()
    worker.start.assert_called_once()


def test_centroid_honors_cancellation_for_single_streamline():
    line = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    assert bundle_stats._compute_centroid_math(
        [line], ids=[0], cancelled=lambda: True
    ) is None
