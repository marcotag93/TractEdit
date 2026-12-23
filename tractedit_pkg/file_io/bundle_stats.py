import os
import numpy as np
import nibabel as nib
import logging
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import QProgressDialog
from ..workers import CancellableWorkerThread, run_bundle_calculation
from typing import Any, Callable, List, Optional
from tractedit_pkg._numba_aot import (
    resample_streamline as _resample_streamline_numba,
    compute_centroid as _compute_centroid_numba,
)
from .bundle_math import (
    MEDOID_SAMPLING_THRESHOLD,
    MEDOID_SAMPLE_SIZE,
    _MEDOID_DISTANCE_BATCH,
    _MEDOID_MAX_STREAMLINES,
    CENTROID_MAX_STREAMLINES,
    _legacy_medoid_sample_indices,
    _historical_mdf_distance,
    _historical_mdf_row_total,
    _refine_historical_medoid_candidates,
    _compute_medoid_totals,
    _compute_centroid_math,
)
from .bundle_gui import _validate_save_prerequisites
from .tractogram import (
    _main_window_reference_grid,
    _prepare_trk_header,
    _prepare_tck_header,
    _prepare_trx_header,
)
from .anatomical import _status_updater
from .. import file_io

logger = logging.getLogger(__name__)


class MedoidCalculationThread(CancellableWorkerThread):
    """
    Background thread to calculate medoid without freezing the GUI.
    Allows for responsive cancellation and progress updates.
    """

    progress = pyqtSignal(int, str)  # Signal to update progress (percent, message)
    result_ready = pyqtSignal(int)  # Signal when done (medoid index, -1 if cancelled)
    error = pyqtSignal(str)  # Signal if an error occurs

    def __init__(self, streamlines: List[np.ndarray], nb_points: int = 100):
        super().__init__()
        self.streamlines = streamlines
        self.nb_points = nb_points

    def _publish_result(self, index: int) -> None:
        self._result_pending = True
        self.result_ready.emit(index)

    def _publish_error(self, message: str) -> None:
        self._result_pending = True
        self.error.emit(message)

    def run(self):
        try:
            n = len(self.streamlines)
            if n == 0:
                self._publish_result(-1)
                return
            if n == 1:
                self._publish_result(0)
                return

            # Prepare data for batch processing (0-10%)
            self.progress.emit(0, "Preparing streamlines...")

            # Convert streamlines to ArraySequence for efficient flat data access
            as_streamlines = nib.streamlines.ArraySequence(self.streamlines)
            flat_data = np.ascontiguousarray(as_streamlines._data.astype(np.float64))
            offsets = np.ascontiguousarray(as_streamlines._offsets.astype(np.int64))
            lengths = np.ascontiguousarray(as_streamlines._lengths.astype(np.int64))

            if self.is_cancelled:
                self._publish_result(-1)
                return

            # Batch Resampling with parallel Numba (10-40%)
            self.progress.emit(10, "Batch resampling (parallel)...")
            resampled = file_io._resample_batch_numba(
                flat_data, offsets, lengths, self.nb_points
            )

            if self.is_cancelled:
                self._publish_result(-1)
                return

            sample_indices = None
            if n > file_io.MEDOID_SAMPLING_THRESHOLD:
                sample_size = min(file_io.MEDOID_SAMPLE_SIZE, n // 3)
                self.progress.emit(
                    40,
                    f"Computing distances (sampling {sample_size} of {n})...",
                )
                sample_indices = _legacy_medoid_sample_indices(n, sample_size)
            else:
                self.progress.emit(40, "Computing distance matrix...")

            def report_progress(batch_start, total):
                percent = 40 + int(45 * batch_start / total)
                self.progress.emit(
                    percent,
                    f"Computing distances ({batch_start:,}/{total:,})...",
                )

            total_dists = _compute_medoid_totals(
                resampled,
                sample_indices=sample_indices,
                cancel_check=self._cancelled.is_set,
                progress_callback=report_progress,
            )
            if total_dists is None:
                self._publish_result(-1)
                return

            status = (
                "Finding approximate medoid..."
                if sample_indices is not None
                else "Finding medoid..."
            )
            self.progress.emit(85, status)

            # Find Medoid (85-100%)
            medoid_idx = int(np.argmin(total_dists))

            self.progress.emit(100, "Done")
            self._publish_result(medoid_idx)

        except (ValueError, IndexError, TypeError, MemoryError) as e:
            self._publish_error(str(e))


def _finalize_statistic_save(
    main_window: Any, result_streamline: np.ndarray, method: str
) -> None:
    """
    Helper to save the calculated statistic (centroid/medoid) to a file.
    """
    method_ui = method.capitalize()
    status_updater = _status_updater(main_window)

    try:
        # Prepare for Saving
        affine = main_window.original_trk_affine

        new_tractogram = nib.streamlines.Tractogram(
            [result_streamline], affine_to_rasmm=affine
        )

        # Get Save Path
        original_path = main_window.original_trk_path or "tractogram.trk"
        base, ext = os.path.splitext(original_path)
        suggested_name = f"{base}_{method}{ext}"

        file_filter = "TrackVis TRK Files (*.trk);;TCK Files (*.tck);;TRX Files (*.trx)"
        output_path, _ = file_io.QFileDialog.getSaveFileName(
            main_window, f"Save {method_ui} As", suggested_name, file_filter
        )

        if not output_path:
            status_updater(f"{method_ui} save cancelled.")
            return

        _, out_ext = os.path.splitext(output_path)

        # Save Logic
        header = {}
        reference_grid = _main_window_reference_grid(main_window)
        if out_ext.lower() == ".trk":
            header = _prepare_trk_header(
                main_window.original_trk_header,
                1,
                main_window.anatomical_image_affine,
                reference_grid=reference_grid,
            )
        elif out_ext.lower() == ".tck":
            header = _prepare_tck_header(main_window.original_trk_header, 1)
        elif out_ext.lower() == ".trx":
            header = _prepare_trx_header(
                main_window.original_trk_header,
                1,
                anatomical_img_affine=main_window.anatomical_image_affine,
                reference_grid=reference_grid,
            )

        file_io._save_tractogram_file(new_tractogram, header, output_path, out_ext.lower())
        status_updater(f"{method_ui} saved: {os.path.basename(output_path)}")

    except (OSError, ValueError, TypeError) as e:
        logger.error(f"Failed to save {method}: {e}", exc_info=True)
        file_io.QMessageBox.critical(main_window, "Error", f"Failed to save {method}:\n{e}")
        status_updater(f"Error saving {method}.")


def calculate_and_save_statistic(main_window: Any, method: str) -> None:
    """
    Calculates and saves a statistic (centroid or medoid) of the visible streamlines.
    Unifies logic for calculate_and_save_centroid and calculate_and_save_medoid
    while preserving UX and logic.

    Args:
        main_window: The main application window instance.
        method: 'centroid' or 'medoid'.
    """
    method = method.lower()
    if method not in ["centroid", "medoid"]:
        logger.error(f"Invalid method for statistic calculation: {method}")
        return

    status_updater = _status_updater(main_window)

    # Validation
    if not _validate_save_prerequisites(main_window):
        return
    visible_count = len(main_window.visible_indices)
    if not visible_count:
        file_io.QMessageBox.warning(
            main_window,
            "Calculation Error",
            f"No visible streamlines to calculate {method}.",
        )
        return

    if method == "medoid" and visible_count > _MEDOID_MAX_STREAMLINES:
        file_io.QMessageBox.warning(
            main_window,
            "Medoid Calculation Limit",
            f"The current bundle has {visible_count:,} visible streamlines.\n"
            f"Medoid calculation supports up to {_MEDOID_MAX_STREAMLINES:,} "
            "visible streamlines. Use filters to reduce the visible set and try again.",
        )
        status_updater("Medoid calculation aborted (too many streamlines).")
        return

    tractogram_data = main_window.tractogram_data
    if method == "centroid":
        status_updater("Calculating centroid...")
        ids = np.fromiter(main_window.visible_indices, dtype=np.int64,
                          count=len(main_window.visible_indices))

        def calculate(cancelled):
            ids.sort()
            return _compute_centroid_math(tractogram_data, ids=ids, cancelled=cancelled)

        try:
            result_streamline = run_bundle_calculation(
                main_window, "Calculating centroid...", "_centroid_thread", calculate
            )
            if result_streamline is None:
                status_updater("Centroid calculation cancelled.")
                return
            _finalize_statistic_save(main_window, result_streamline, method)
        except (ValueError, IndexError, TypeError, MemoryError) as e:
            logger.error(f"Failed to calculate centroid: {e}", exc_info=True)
            file_io.QMessageBox.critical(
                main_window, "Error", f"Failed to calculate centroid:\n{e}"
            )
            status_updater("Error calculating centroid.")

    elif method == "medoid":
        visible_streamlines = [tractogram_data[i] for i in sorted(main_window.visible_indices)]
        # Setup Progress Dialog
        progress = file_io.QProgressDialog("Initializing...", "Cancel", 0, 100, main_window)
        progress.setWindowTitle("TractEdit - Medoid Calculation")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.show()

        # Create Thread
        thread = file_io.MedoidCalculationThread(visible_streamlines)
        thread.trx_owner = getattr(main_window, "trx_file_reference", None)
        thread.progress_dialog = progress
        generation = file_io._register_background_worker(
            main_window,
            "_medoid_thread",
            "_medoid_generation",
            thread,
        )

        def on_progress(val, msg):
            if (
                file_io._worker_is_current(
                    main_window,
                    "_medoid_thread",
                    "_medoid_generation",
                    thread,
                    generation,
                )
                and not progress.wasCanceled()
            ):
                progress.setValue(val)
                progress.setLabelText(msg)

        def on_result(idx):
            if not file_io._worker_is_current(
                main_window,
                "_medoid_thread",
                "_medoid_generation",
                thread,
                generation,
            ):
                progress.close()
                visible_streamlines.clear()
                thread.complete_result()
                file_io._release_finished_worker(main_window, "_medoid_thread", thread)
                QTimer.singleShot(0, lambda: file_io._release_deferred_trx_owners(main_window))
                return
            thread.begin_result()
            try:
                progress.close()
                if idx == -1:
                    status_updater("Medoid calculation cancelled.")
                else:
                    result_streamline = visible_streamlines[idx]
                    _finalize_statistic_save(main_window, result_streamline, method)
            finally:
                result_streamline = None
                visible_streamlines.clear()
                thread.complete_result()
                file_io._release_finished_worker(main_window, "_medoid_thread", thread)
                QTimer.singleShot(0, lambda: file_io._release_deferred_trx_owners(main_window))

        def on_error(msg):
            if not file_io._worker_is_current(
                main_window,
                "_medoid_thread",
                "_medoid_generation",
                thread,
                generation,
            ):
                progress.close()
                visible_streamlines.clear()
                thread.complete_result()
                file_io._release_finished_worker(main_window, "_medoid_thread", thread)
                QTimer.singleShot(0, lambda: file_io._release_deferred_trx_owners(main_window))
                return
            thread.begin_result()
            try:
                progress.close()
                file_io.QMessageBox.critical(
                    main_window, "Error", f"Medoid calculation failed:\n{msg}"
                )
            finally:
                visible_streamlines.clear()
                thread.complete_result()
                file_io._release_finished_worker(main_window, "_medoid_thread", thread)
                QTimer.singleShot(0, lambda: file_io._release_deferred_trx_owners(main_window))

        def on_thread_finished():
            """Clean up after QThread has fully stopped."""
            file_io._release_finished_worker(main_window, "_medoid_thread", thread)
            file_io._release_deferred_trx_owners(main_window)

        thread.progress.connect(on_progress)
        thread.result_ready.connect(on_result, type=Qt.ConnectionType.QueuedConnection)
        thread.error.connect(on_error)
        # QThread's built-in finished fires after run() has fully exited
        thread.finished.connect(
            on_thread_finished, type=Qt.ConnectionType.QueuedConnection
        )
        progress.canceled.connect(thread.cancel)

        thread.start()
