# -*- coding: utf-8 -*-
"""Session worker thread and modal save/open orchestration."""

from __future__ import annotations

import logging
from pathlib import Path
import threading
import time

from PyQt6.QtCore import QEventLoop, Qt, pyqtSignal

from .. import session_manager
from ...file_dialogs import choose_input, remember_input_directory
from ...render_batch import defer_render, request_render
from ...session.io import (
    SessionCancelled,
    SessionError,
    checkpoint,
    timestamped_path,
)
from ...session.state import SOURCE_FIELDS
from ...workers import CancellableWorkerThread, create_progress_dialog, run_modal_worker

logger = logging.getLogger(__name__)
SAVE_FILE_FILTER = "TractEdit sessions (*.tractedit-session)"
OPEN_FILE_FILTER = "TractEdit sessions (*.tractedit-session *.tractedit-session-*)"

_ROLE_LABELS = {
    "tractogram": "tractogram",
    "anatomy": "anatomy",
    "parcellation": "parcellation",
    "odf": "ODF",
}


def _missing_source_lines(document, missing_sources: dict) -> list[str]:
    mesh_names = {
        "mesh:" + record["id"]: record["display_name"]
        for record in document.get("state", {}).get("mesh_layers", [])
        if isinstance(record, dict) and "id" in record and "display_name" in record
    }
    lines = []
    for role, info in missing_sources.items():
        filename = info.get("filename") or Path(info.get("original_path", role)).name
        if role in _ROLE_LABELS:
            label = _ROLE_LABELS[role]
        elif role in mesh_names:
            display = mesh_names[role]
            label = "mesh" if display == filename else f"mesh: {display}"
        elif role.startswith("mesh_mtl:"):
            label = "material library"
        elif role.startswith("mesh_image:"):
            label = "texture image"
        else:
            label = role
        suffix = (
            " — content has changed (SHA-256 mismatch)"
            if info.get("reason") == "content has changed (SHA-256 mismatch)"
            else ""
        )
        lines.append(f"- {filename} ({label}){suffix}")
    return lines


def _format_missing_message(lines: list[str], *, partial_loaded: bool) -> str:
    header = (
        "Some session files could not be found and were skipped:"
        if partial_loaded
        else "Could not restore session because all required source files are missing or changed:"
    )
    return header + "\n\n" + "\n".join(lines)


class SessionWorker(CancellableWorkerThread):
    """One cancellable operation; no Qt widgets or VTK work in run()."""

    progress = pyqtSignal(str)

    def __init__(self, operation):
        super().__init__()
        self.operation = operation
        self.result = None
        self.error = None
        self.loader = None
        self._last_progress = 0.0
        self._lock = threading.Lock()
        self._loaders = set()
        self._thread_local = threading.local()

    @property
    def cancelled(self):
        return self.is_cancelled

    def abort_loaders(self):
        with self._lock:
            loaders = list(self._loaders)
            single = self.loader
        if single is not None and single not in loaders:
            loaders.append(single)
        for loader in loaders:
            loader.cancel()

    def cancel(self):
        super().cancel()
        self.abort_loaders()

    def set_loader(self, loader):
        should_cancel = False
        with self._lock:
            previous = getattr(self._thread_local, "loader", None)
            if loader is None:
                if previous is not None:
                    self._loaders.discard(previous)
                    self._thread_local.loader = None
                self.loader = next(iter(self._loaders), None)
            else:
                if previous is not None and previous is not loader:
                    self._loaders.discard(previous)
                self._loaders.add(loader)
                self._thread_local.loader = loader
                self.loader = loader
                should_cancel = self.cancelled
        if loader is not None and should_cancel:
            loader.cancel()

    def report(self, message):
        now = time.monotonic()
        with self._lock:
            if now - self._last_progress < 0.05:
                return
            self._last_progress = now
        self.progress.emit(message)

    def run(self):
        try:
            self.result = self.operation(self)
        except Exception as error:
            self.error = error


class SessionManager:
    """Own dialog flow; scene data and the active session path live on MainWindow."""

    def __init__(self, main_window):
        self.mw = main_window

    def _idle(self, *, except_worker=None):
        mw = self.mw
        if (
            getattr(mw, "_session_busy", False)
            or getattr(getattr(mw, "mesh_polyline_manager", None), "io_busy", False)
            or getattr(mw, "_mesh_commit_active", False)
            or getattr(mw, "_mesh_loader_thread", None) is not None
            or getattr(getattr(mw, "mesh_manager", None), "texture_busy", False)
            or any(
                worker.isRunning()
                or getattr(worker, "has_pending_result", False)
                or getattr(worker, "is_consuming_result", False)
                for worker in getattr(mw, "_background_workers", []) if worker is not except_worker
            )
        ):
            raise SessionError("Wait for the current operation to finish")
        if mw.vtk_panel.is_drawing_active:
            raise SessionError(
                "Finish the current ROI drawing before saving or opening a session"
            )

    def _run(self, title, operation, discard_result=None, *, trx_owner=None):
        mw = self.mw
        worker = session_manager.SessionWorker(operation)
        if trx_owner is not None:
            worker.trx_owner = trx_owner
            mw._background_workers.append(worker)
        dialog = create_progress_dialog(
            mw, title, factory=session_manager.QProgressDialog
        )
        dialog.setAutoClose(False)
        dialog.canceled.connect(worker.cancel)
        worker.progress.connect(dialog.setLabelText, Qt.ConnectionType.QueuedConnection)
        mw._session_busy = True
        enabled = mw.isEnabled()
        mw.setEnabled(False)
        try:
            dialog.setEnabled(True)
            run_modal_worker(worker, dialog)
            if worker.error is not None:
                raise worker.error
            if worker.cancelled and discard_result is not None:
                discard_result(worker.result)
                raise SessionCancelled()
            return worker.result
        finally:
            dialog.close()
            dialog.deleteLater()
            mw.setEnabled(enabled)
            mw._session_busy = False
            if trx_owner is not None:
                from ...file_io import _release_deferred_trx_owners

                mw._background_workers.remove(worker)
                _release_deferred_trx_owners(mw)
            worker.deleteLater()

    def save(self, *, quick: bool = False):
        try:
            if self.mw.mesh_polyline_manager.active:
                raise SessionError(
                    "Finish or cancel the current polyline before saving a session"
                )
            self._idle()
            base = getattr(self.mw, "session_path", None)
            overwrite = False
            if quick and base and Path(base).parent.is_dir():
                destination = Path(base)
                overwrite = True
            else:
                suggestion = timestamped_path(base or "session.tractedit-session")
                chosen, _ = session_manager.QFileDialog.getSaveFileName(
                    self.mw,
                    "Save Session",
                    str(suggestion),
                    SAVE_FILE_FILTER,
                )
                if not chosen:
                    return False
                selected = Path(chosen)
                destination = (
                    selected
                    if selected.name == suggestion.name and not selected.exists()
                    else timestamped_path(chosen)
                )
            state = session_manager.capture_state(self.mw)
            views = session_manager.capture_views(self.mw)
            session_manager.validate_state(state)
            session_manager.validate_views(views)

            def operation(worker):
                def cancelled():
                    return worker.cancelled

                sources = session_manager.associate_sources(
                    self.mw, cancelled, worker.report, worker.set_loader
                )
                document = {"sources": sources, "state": state, "views": views}
                if overwrite:
                    session_manager.write_session(
                        destination,
                        document,
                        cancelled,
                        worker.report,
                        overwrite=True,
                    )
                else:
                    session_manager.write_session(
                        destination, document, cancelled, worker.report
                    )
                return str(destination)

            self.mw.session_path = self._run("Saving session...", operation)
            for key, identity in state["roi_ids"].items():
                self.mw.roi_layers[key]["session_id"] = identity
            mark_clean = getattr(self.mw, "_mark_clean", None)
            if callable(mark_clean):
                mark_clean()
            add_recent = getattr(self.mw, "_add_recent_file", None)
            if callable(add_recent):
                add_recent(self.mw.session_path)
            verb = "Session quick-saved" if overwrite else "Session saved"
            self.mw.vtk_panel.update_status(
                f"{verb}: {Path(self.mw.session_path).name}"
            )
            return True
        except SessionCancelled:
            return False
        except Exception as error:
            logger.exception("Session save failed")
            session_manager.QMessageBox.critical(self.mw, "Session Error", str(error))
            return False

    def open(self, path=None):
        candidate = None
        scene_dialog = None
        retire_previous = False
        locked = False
        sources = {}
        try:
            if self.mw.mesh_polyline_manager.active:
                raise SessionError(
                    "Finish or cancel the current polyline before opening a session"
                )
            mapping = getattr(self.mw, "surface_mapping_manager", None)
            self._idle(except_worker=getattr(mapping, "_worker", None))
            if path is None:
                path, _ = choose_input(
                    session_manager.QFileDialog.getOpenFileName,
                    self.mw, "Open Session", "", OPEN_FILE_FILTER
                )
            if not path:
                return False
            save_first = False
            if (
                any(
                    getattr(self.mw, field) is not None
                    for _, field in SOURCE_FIELDS.values()
                )
                or self.mw.roi_layers
                or self.mw.mesh_layers
                or self.mw.standalone_polylines
            ):
                choice = session_manager.QMessageBox.question(
                    self.mw,
                    "Replace Current Session",
                    "Save the current session before opening another?",
                    session_manager.QMessageBox.StandardButton.Save
                    | session_manager.QMessageBox.StandardButton.Discard
                    | session_manager.QMessageBox.StandardButton.Cancel,
                    session_manager.QMessageBox.StandardButton.Cancel,
                )
                if choice == session_manager.QMessageBox.StandardButton.Cancel:
                    return False
                save_first = choice == session_manager.QMessageBox.StandardButton.Save

            if mapping is not None:
                mapping.stop_for_restore()
            self._idle()
            # TOCTOU recheck after the modal prompt above.
            if self.mw.mesh_polyline_manager.active:
                raise SessionError("Finish the current polyline before opening a session")
            if save_first and not self.save():
                return False

            def operation(worker):
                current = session_manager.read_session(
                    path, lambda: worker.cancelled, worker.report, verify=False
                )
                session_manager.resolve_session_sources(
                    current,
                    path,
                    lambda: worker.cancelled,
                    worker.report,
                    allow_partial=True,
                )
                missing = dict(getattr(current, "missing_sources", {}))
                if missing:
                    missing_lines = _missing_source_lines(current, missing)
                    session_manager.prune_missing_sources(current, missing)
                    current._mesh_validated = False
                    current._verified_intsets = {}
                    if not session_manager.has_restorable_content(current):
                        return (
                            current,
                            {},
                            missing,
                            _format_missing_message(missing_lines, partial_loaded=False),
                        )
                    missing_notice = _format_missing_message(
                        missing_lines, partial_loaded=True
                    )
                else:
                    missing_notice = None
                current._trusted_for_prepare = True
                prepared_doc, prepared_sources = session_manager.prepare_session(
                    current, worker
                )
                return prepared_doc, prepared_sources, missing, missing_notice

            document, sources, missing, missing_notice = self._run(
                "Opening session...",
                operation,
                discard_result=lambda result: session_manager.dispose_sources(
                    result[1]
                ),
            )
            if missing and not session_manager.has_restorable_content(document):
                session_manager.QMessageBox.critical(
                    self.mw, "Missing Session Files", missing_notice
                )
                return False
            from ...main_window import MainWindow

            previous_enabled = self.mw.isEnabled()
            locked = True
            self.mw._session_busy = True
            self.mw.setEnabled(False)
            scene_dialog = session_manager.QProgressDialog(
                "Preparing scene...", "Cancel", 0, 0, self.mw
            )
            scene_dialog.setWindowTitle("TractEdit")
            scene_dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
            scene_dialog.setAutoClose(False)
            scene_dialog.setAutoReset(False)
            scene_dialog.setMinimumDuration(0)
            scene_dialog.setEnabled(True)
            scene_dialog.show()

            last_progress = 0.0

            def scene_progress(message):
                nonlocal last_progress
                now = time.monotonic()
                if now - last_progress >= 0.05:
                    scene_dialog.setLabelText(message)
                    session_manager.QApplication.processEvents()
                    last_progress = now

            candidate = MainWindow()
            candidate._session_busy = True
            with defer_render(candidate.vtk_panel):
                session_manager.populate_window(
                    candidate,
                    document,
                    sources,
                    cancelled=scene_dialog.wasCanceled,
                    progress=scene_progress,
                    restore_post_show=False,
                )
                candidate.session_path = str(Path(path).resolve())
                candidate.show()
                session_manager.restore_mesh_tree(candidate, document["views"])
                session_manager.restore_cameras(candidate, document["views"])
                candidate.vtk_panel.update_status(
                    f"Session partially restored ({len(missing)} missing): {Path(path).name}"
                    if missing
                    else f"Session restored: {Path(path).name}"
                )
                candidate.vtk_panel._render_all()
                request_render(candidate.vtk_panel, candidate.vtk_panel.render_window)
            checkpoint(scene_dialog.wasCanceled)
            if self.mw.appimage_integration.working:
                scene_dialog.setLabelText("Waiting for desktop integration...")
                loop = QEventLoop()
                self.mw.appimage_integration.idle.connect(loop.quit)
                scene_dialog.canceled.connect(loop.quit)
                if (
                    self.mw.appimage_integration.working
                    and not scene_dialog.wasCanceled()
                ):
                    loop.exec()
                checkpoint(scene_dialog.wasCanceled)
            scene_dialog.close()
            candidate._session_busy = False
            candidate._update_action_states()
            app = session_manager.QApplication.instance()
            app._tractedit_session_window = candidate
            if getattr(app, "_initial_window", None) is self.mw:
                app.release_initial_window()
            candidate = None
            self.mw.hide()
            try:
                self.mw._cleanup_resources()
                self.mw._cleanup_vtk()
            except Exception:
                logger.exception("Could not fully retire the previous session window")
            retire_previous = True
            restored_window = app._tractedit_session_window
            remember_input_directory(restored_window.settings, path)
            mark_clean = getattr(restored_window, "_mark_clean", None)
            if callable(mark_clean):
                mark_clean()
            add_recent = getattr(restored_window, "_add_recent_file", None)
            if callable(add_recent):
                add_recent(restored_window.session_path)
            restored_window.update_notifier.start()
            restored_window.appimage_integration.start()
            if missing_notice:
                session_manager.QMessageBox.critical(
                    restored_window, "Missing Session Files", missing_notice
                )
            return True
        except SessionCancelled:
            return False
        except Exception as error:
            logger.exception("Session restore failed")
            if scene_dialog is not None:
                scene_dialog.close()
            session_manager.QMessageBox.critical(self.mw, "Session Error", str(error))
            return False
        finally:
            if scene_dialog is not None:
                scene_dialog.close()
                scene_dialog.deleteLater()
            if candidate is not None:
                try:
                    candidate.hide()
                    candidate._cleanup_resources()
                    candidate._cleanup_vtk()
                except Exception:
                    logger.exception("Could not fully dispose the candidate session")
                finally:
                    candidate.deleteLater()
            try:
                session_manager.dispose_sources(sources)
            finally:
                if retire_previous:
                    self.mw.deleteLater()
                elif locked:
                    self.mw._session_busy = False
                    self.mw.setEnabled(previous_enabled)
