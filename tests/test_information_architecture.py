# -*- coding: utf-8 -*-
"""Unit tests for the 6-menu IA, dirty state, Quick-Save, Recent, and file drops."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QMimeData, QPointF, QSettings, QUrl, Qt
from PyQt6.QtGui import QAction, QCloseEvent, QDragEnterEvent, QDropEvent, QKeySequence
from PyQt6.QtWidgets import QMainWindow, QMenu, QMessageBox

from tractedit_pkg.file_drop import (
    MAX_RECENT_FILES,
    RECENT_FILES_SETTINGS_KEY,
    add_recent_path,
    classify_dropped_paths,
    is_supported_drop_path,
    normalize_recent_paths,
    probe_vtp_kind,
    recent_file_kind,
)
from tractedit_pkg.logic.state_manager import ActionType, retain_polyline_history
from tractedit_pkg.main_window import MainWindow
from tractedit_pkg.session.io import SessionError, read_session, write_session
from tractedit_pkg.ui.actions import ActionsManager
from tractedit_pkg.ui.data_panel.menus import DataPanelMenusMixin
from tractedit_pkg.visualization.vtk_panel import VTKPanel


def _make_ia_window():
    window = QMainWindow()
    window.MAX_ODF_STREAMLINES = 1000
    for attr in (
        "_open_session",
        "_save_session",
        "_quick_save_session",
        "_open_recent_file",
        "_clear_recent_files",
        "_trigger_load_streamlines",
        "_trigger_load_mesh",
        "_trigger_load_anatomical_image",
        "_trigger_load_odf",
        "_toggle_odf_tunnel",
        "_toggle_parcellation_overlay",
        "_close_bundle",
        "_trigger_clear_anatomical_image",
        "_trigger_load_roi",
        "_trigger_new_roi",
        "_trigger_clear_all_rois",
        "_trigger_clear_all_data",
        "_trigger_save_streamlines",
        "_trigger_save_selected",
        "_trigger_screenshot",
        "_trigger_export_html",
        "_trigger_calculate_centroid",
        "_trigger_calculate_medoid",
        "_trigger_open_surface_mapping",
        "_trigger_save_density_map",
        "_set_geometry_mode",
        "_perform_undo",
        "_perform_redo",
        "_perform_invert_selection",
        "_set_color_mode",
        "_perform_reset_camera",
        "_set_theme_light",
        "_set_theme_dark",
        "_set_theme_system",
        "_toggle_auto_fill",
        "_show_about_dialog",
    ):
        setattr(window, attr, MagicMock())

    window.mesh_manager = MagicMock()
    window.mesh_manager.can_load_texture.return_value = False
    window.mesh_manager.texture_busy = False
    window.mesh_polyline_manager = MagicMock()
    window.mesh_polyline_manager.can_import.return_value = False
    window.mesh_polyline_manager.active = False
    window.mesh_polyline_manager.io_busy = False
    window.connectivity_manager = MagicMock()
    window.drawing_modes_manager = MagicMock()
    window.state_manager = MagicMock()
    window.roi_manager = SimpleNamespace(commit_filters=MagicMock())
    window.data_dock_widget = None
    window.recent_files = []
    window.update_notifier = SimpleNamespace(
        dismiss_tip=lambda: None,
        check_action=QAction("Check", window),
        release_action=QAction("Release", window),
        auto_action=QAction("Auto", window),
    )
    window.appimage_integration = SimpleNamespace(
        dismiss_tip=lambda: None,
        menu_separator=QAction(window),
        integrate_action=QAction("Integrate", window),
        remove_action=QAction("Remove", window),
    )
    window.data_panel_manager = SimpleNamespace(
        length_filter=SimpleNamespace(_measuring_apply=False),
        update_mesh_items=MagicMock(),
        update_polyline_properties=MagicMock(),
    )
    window.tractogram_data = None
    window.odf_data = None
    window.selected_streamline_indices = set()
    window._inversion_active = False
    window.scalar_data_per_point = None
    window.scalar_display = None
    window.anatomical_image_data = None
    window.mesh_layers = {}
    window.standalone_polylines = []
    window._mesh_loader_thread = None
    window._session_busy = False
    window._shutdown_requested = False
    window._background_workers = []
    window.roi_layers = {}
    window.parcellation_data = None
    window.unified_undo_stack = []
    window.unified_redo_stack = []

    manager = ActionsManager(window)
    manager.create_actions()
    manager.create_menus()
    manager.update_action_states()
    return window, manager


# ---------------------------------------------------------------------------
# Pure-Python file_drop & recent-file helpers
# ---------------------------------------------------------------------------


def test_classify_dropped_paths_and_vtp_probing(tmp_path: Path):
    bundle_trk = tmp_path / "af.trk"
    bundle_trk.write_bytes(b"trk")
    anat = tmp_path / "T1w.nii.gz"
    anat.write_bytes(b"nii")
    roi = tmp_path / "roi.nii"
    roi.write_bytes(b"roi")
    mesh_obj = tmp_path / "lh.obj"
    mesh_obj.write_text("v 0 0 0\n", encoding="ascii")
    csv_line = tmp_path / "trace.csv"
    csv_line.write_text("0,0,0\n1,1,1\n", encoding="ascii")
    session = tmp_path / "work.tractedit-session"
    session.write_bytes(b"zip")
    legacy_session = tmp_path / "work.tractedit-session-20260401_120000_000001"
    legacy_session.write_bytes(b"zip")
    fake_session_txt = tmp_path / "work.tractedit-session-notes.txt"
    fake_session_txt.write_text("hi", encoding="ascii")
    ignored = tmp_path / "notes.txt"
    ignored.write_text("hi", encoding="ascii")
    subdir = tmp_path / "folder"
    subdir.mkdir()

    mesh_vtp = tmp_path / "surface.vtp"
    mesh_vtp.write_text(
        '<VTKFile type="PolyData"><PolyData>'
        '<Piece NumberOfPoints="3" NumberOfLines="0" NumberOfPolys="1">'
        "</Piece></PolyData></VTKFile>",
        encoding="ascii",
    )
    lines_vtp = tmp_path / "fibers.vtp"
    lines_vtp.write_text(
        '<VTKFile type="PolyData"><PolyData>'
        '<Piece NumberOfPoints="4" NumberOfLines="2" NumberOfPolys="0">'
        "</Piece></PolyData></VTKFile>",
        encoding="ascii",
    )

    assert probe_vtp_kind(str(mesh_vtp)) == "mesh"
    assert probe_vtp_kind(str(lines_vtp)) == "bundle"
    assert is_supported_drop_path(str(bundle_trk))
    assert is_supported_drop_path(str(session))
    assert is_supported_drop_path(str(legacy_session))
    assert not is_supported_drop_path(str(fake_session_txt))
    assert not is_supported_drop_path(str(ignored))

    dropped = classify_dropped_paths(
        [
            str(anat),
            str(anat),  # duplicate
            str(roi),
            str(bundle_trk),
            str(lines_vtp),
            str(mesh_obj),
            str(mesh_vtp),
            str(csv_line),
            str(session),
            str(legacy_session),
            str(fake_session_txt),
            str(ignored),
            str(subdir),
        ]
    )
    assert dropped.sessions == [
        str(session.resolve()),
        str(legacy_session.resolve()),
    ]
    assert dropped.nifti == [str(anat.resolve()), str(roi.resolve())]
    assert dropped.bundles == [str(bundle_trk.resolve()), str(lines_vtp.resolve())]
    assert dropped.meshes == [str(mesh_obj.resolve()), str(mesh_vtp.resolve())]
    assert dropped.polylines == [str(csv_line.resolve())]
    assert dropped.unsupported == [
        str(fake_session_txt.resolve()),
        str(ignored.resolve()),
    ]
    assert dropped.supported_count == 9


def test_recent_file_list_deduplicates_moves_to_front_and_caps(tmp_path: Path):
    files = [str(tmp_path / f"item_{i}.trk") for i in range(MAX_RECENT_FILES + 3)]
    recent: list[str] = []
    for path in files:
        recent = add_recent_path(recent, path)
    assert len(recent) == MAX_RECENT_FILES
    assert Path(recent[0]) == Path(files[-1]).resolve()

    reopened = files[5]
    recent = add_recent_path(recent, reopened)
    assert len(recent) == MAX_RECENT_FILES
    assert Path(recent[0]) == Path(reopened).resolve()
    assert len({os.path.normcase(p) for p in recent}) == MAX_RECENT_FILES
    assert normalize_recent_paths(["", "  ", files[0], files[0]]) == [files[0]]
    assert recent_file_kind("work.tractedit-session") == "Session"
    assert recent_file_kind("work.tractedit-session-20260401_120000_000001") == "Session"
    assert recent_file_kind("t1w.nii.gz") == "Image"
    assert recent_file_kind("cortex.obj") == "Mesh"
    assert recent_file_kind("bundle.trx") == "Bundle"
    assert recent_file_kind("nonexistent_surface.vtp") == "VTP"


# ---------------------------------------------------------------------------
# Atomic Quick-Save Session overwrite contract
# ---------------------------------------------------------------------------


def test_write_session_overwrite_replaces_atomically_and_protects_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dest = tmp_path / "work.tractedit-session"
    doc_v1 = {"sources": {}, "state": {"tag": 1}, "views": {"zoom": 1.0}}
    doc_v2 = {"sources": {}, "state": {"tag": 2}, "views": {"zoom": 2.5}}

    write_session(dest, doc_v1)
    assert read_session(dest, verify=False)["state"]["tag"] == 1

    with pytest.raises(FileExistsError):
        write_session(dest, doc_v2, overwrite=False)

    write_session(dest, doc_v2, overwrite=True)
    reloaded = read_session(dest, verify=False)
    assert reloaded["state"]["tag"] == 2
    assert reloaded["views"]["zoom"] == 2.5

    # Missing source file on disk must not crash samefile() with FileNotFoundError.
    doc_missing_src = {
        "sources": {
            "tractogram": {
                "path": str((tmp_path / "moved_away.trk").resolve()),
                "size": 10,
                "sha256": "0" * 64,
            }
        },
        "state": {"tag": 3},
        "views": {},
    }
    write_session(dest, doc_missing_src, overwrite=True)
    assert read_session(dest, verify=False)["state"]["tag"] == 3

    # Refuses overwriting a declared source even when overwrite=True.
    doc_conflict = {
        "sources": {
            "tractogram": {
                "path": str(dest.resolve()),
                "size": dest.stat().st_size,
                "sha256": "0" * 64,
            }
        },
        "state": {},
        "views": {},
    }
    with pytest.raises(SessionError, match="overwrite a source file"):
        write_session(dest, doc_conflict, overwrite=True)

    # Refuses overwriting a symbolic link when overwrite=True.
    link_path = tmp_path / "linked.tractedit-session"
    try:
        os.symlink(dest, link_path)
    except OSError:
        monkeypatch.setattr(
            "tractedit_pkg.session.io.os.path.islink",
            lambda p: Path(p) == link_path,
        )
    with pytest.raises(SessionError, match="symbolic link"):
        write_session(link_path, doc_v2, overwrite=True)


# ---------------------------------------------------------------------------
# 6-Menu Information Architecture & Action States
# ---------------------------------------------------------------------------


def test_odf_file_menu_reuses_view_actions(qapp):
    window, manager = _make_ia_window()
    try:
        window._remove_odf_data = MagicMock()
        window.vtk_panel = MagicMock()
        menu = QMenu(window)
        panel = DataPanelMenusMixin()
        panel.mw = window
        panel._add_item_actions(menu, None, "odf_data", {})
        tunnel, slices = menu.actions()[:2]
        assert not menu.actions()[2].isEnabled()
        assert slices is window.view_odf_slices_action
        assert tunnel is window.view_odf_tunnel_action
        window.odf_data = window.anatomical_image_data = object()
        manager.update_action_states()
        assert slices.isEnabled() and not tunnel.isEnabled()
        menu.clear()
        panel._add_item_actions(menu, None, "odf_data", {})
        grid = menu.actions()[2].menu()
        assert grid.isEnabled() and grid.actions() == window.odf_grid_menu.actions()
        adaptive, standard, high, very_high = grid.actions()
        assert adaptive.isChecked()
        for action, mode in ((standard, "standard"), (high, "high"),
                             (very_high, "very_high"), (adaptive, "adaptive")):
            action.trigger()
            window.vtk_panel.set_odf_grid_density.assert_called_with(mode)
            assert [a for a in grid.actions() if a.isChecked()] == [action]
        slices.trigger()
        window.vtk_panel.set_odf_slice_overlay.assert_called_once_with(True)
        window.tractogram_data = []
        manager.update_action_states()
        assert tunnel.isEnabled()
        tunnel.trigger()
        window._toggle_odf_tunnel.assert_called_once()
    finally:
        window.close()


def test_six_menu_information_architecture_and_mnemonics(qapp):
    window, manager = _make_ia_window()
    try:
        top_menus = [a.text().replace("&", "") for a in window.menuBar().actions()]
        assert top_menus == ["File", "Edit", "View", "Analysis", "Shortcuts", "Help"]

        file_menu = window.menuBar().actions()[0].menu()
        file_actions = file_menu.actions()

        # Load Mesh stays top-level in File with unique 'M' mnemonic (CI smoke contract).
        assert window.load_mesh_action in file_actions
        assert window.load_roi_action in file_actions
        assert window.new_roi_action in file_actions
        assert window.save_selected_action in file_actions
        m_mnemonics = [a.text() for a in file_actions if "&M" in a.text() or "&m" in a.text()]
        assert m_mnemonics == ["Load &Mesh..."]

        def _mnemonics(actions):
            letters = []
            for action in actions:
                text = action.text().replace("&&", "")
                idx = text.find("&")
                if idx != -1 and idx + 1 < len(text):
                    letters.append(text[idx + 1].lower())
            return letters

        file_mnemonics = _mnemonics(file_actions)
        assert len(file_mnemonics) == len(set(file_mnemonics))

        # Submenus keep secondary imports, exports, and destructive clears isolated.
        assert window.load_parcellation_action in window.import_menu.actions()
        assert window.load_odf_action in window.import_menu.actions()
        assert window.load_texture_action in window.import_menu.actions()
        assert window.import_polyline_csv_action in window.import_menu.actions()
        assert window.import_surface_polygon_action in window.import_menu.actions()

        assert window.save_density_map_action in window.export_menu.actions()
        assert window.screenshot_action in window.export_menu.actions()
        assert window.export_html_action in window.export_menu.actions()

        assert window.close_bundle_action in window.clear_menu.actions()
        assert window.clear_bg_image_action in window.clear_menu.actions()
        assert window.clear_all_rois_action in window.clear_menu.actions()
        assert window.clear_all_data_action in window.clear_menu.actions()
        assert window.clear_all_data_action not in file_actions

        # Quick-Save shortcut & action placement.
        assert window.quick_save_session_action in file_actions
        assert window.quick_save_session_action.shortcut() == QKeySequence("Ctrl+Alt+S")

        # Edit menu absorbs Selection (+ Invert Selection) and Auto-fill Voxels.
        edit_actions = window.menuBar().actions()[1].menu().actions()
        for action in (
            window.undo_action,
            window.redo_action,
            window.invert_select_action,
            window.delete_select_action,
            window.clear_select_action,
            window.commit_filters_action,
            window.increase_radius_action,
            window.decrease_radius_action,
            window.hide_sphere_action,
            window.auto_fill_action,
        ):
            assert action in edit_actions
        edit_mnemonics = _mnemonics(edit_actions)
        assert len(edit_mnemonics) == len(set(edit_mnemonics))

        # View menu absorbs Reset Camera and Theme.
        view_actions = window.menuBar().actions()[2].menu().actions()
        assert window.view_odf_slices_action in view_actions
        assert not window.view_odf_slices_action.isEnabled()
        assert not window.view_odf_slices_action.isChecked()
        assert window.reset_camera_action in view_actions
        view_submenu_titles = [
            a.text().replace("&", "") for a in view_actions if a.menu() is not None
        ]
        assert "Theme" in view_submenu_titles

        # Analysis menu hosts scientific calculations and Surface Mapping.
        analysis_actions = window.menuBar().actions()[3].menu().actions()
        for action in (
            window.calc_centroid_action,
            window.calc_medoid_action,
            window.compute_connectivity_action,
            window.recalc_parcellation_action,
            window.open_surface_mapping_action,
        ):
            assert action in analysis_actions

        # Shortcuts menu remains a read-only reference list including Quick-Save.
        shortcuts_actions = window.menuBar().actions()[4].menu().actions()
        non_sections = [a for a in shortcuts_actions if not a.isSeparator()]
        assert non_sections and all(not a.isEnabled() for a in non_sections)
        assert any("Ctrl + Alt + S" in a.text() for a in non_sections)

        # Help menu exposes Online Documentation and Cite TractEdit above updates.
        help_actions = window.menuBar().actions()[5].menu().actions()
        assert window.documentation_action in help_actions
        assert window.cite_action in help_actions
        assert help_actions.index(window.documentation_action) < help_actions.index(
            window.update_notifier.check_action
        )
        assert help_actions.index(window.cite_action) < help_actions.index(
            window.update_notifier.check_action
        )
        help_mnemonics = _mnemonics(help_actions)
        assert len(help_mnemonics) == len(set(help_mnemonics))

        # Action state gating for Invert Selection, Surface Mapping, and Parcellation Intersection.
        assert not window.invert_select_action.isEnabled()
        assert not window.open_surface_mapping_action.isEnabled()
        assert not window.recalc_parcellation_action.isEnabled()

        window.tractogram_data = [object()]
        window.selected_streamline_indices = {0}
        window.mesh_layers = {"m1": {"display_name": "lh.pial"}}
        window.parcellation_data = object()
        manager.update_action_states()
        assert window.invert_select_action.isEnabled()
        assert window.open_surface_mapping_action.isEnabled()
        assert window.recalc_parcellation_action.isEnabled()

        # Recent menu updates dynamically and strips missing/cleared entries.
        window.recent_files = [r"C:\data\study.tractedit-session", r"C:\data\af.trx"]
        manager.update_recent_files_menu()
        recent_labels = [a.text() for a in window.recent_files_menu.actions() if not a.isSeparator()]
        assert len(recent_labels) == 3
        assert "[Session]" in recent_labels[0]
        assert "[Bundle]" in recent_labels[1]
        assert recent_labels[-1] == "Clear Recent"
    finally:
        window.close()


# ---------------------------------------------------------------------------
# Dirty State Machine, Window Title, and Confirm Quit (Option 2A)
# ---------------------------------------------------------------------------


def test_dirty_state_undo_cursor_and_window_title(qapp):
    class _DirtyWindow(QMainWindow):
        _update_window_title = MainWindow._update_window_title
        _mark_dirty = MainWindow._mark_dirty
        _mark_clean = MainWindow._mark_clean
        _record_undoable_edit = MainWindow._record_undoable_edit
        _record_history_step = MainWindow._record_history_step

        def __init__(self):
            super().__init__()
            self.session_path = None
            self._dirty = False
            self._clean_undo_offset = 0
            self._update_window_title()

    win = _DirtyWindow()
    try:
        assert not win._dirty
        assert not win.isWindowModified()
        assert win.windowTitle() == "TractEdit GUI - Interactive Editor[*]"

        # Undoable edit -> dirty; undo back to clean point -> clean again.
        win._record_undoable_edit()
        assert win._dirty and win.isWindowModified()
        win._record_history_step(undo=True)
        assert not win._dirty and not win.isWindowModified()

        # Save point, undo past save point, then new edit branches away -> stays dirty.
        win._mark_clean()
        win._record_history_step(undo=True)
        assert win._dirty
        win._record_undoable_edit()
        assert win._dirty and win._clean_undo_offset is None
        win._record_history_step(undo=True)
        assert win._dirty

        # Mark clean with session path updates window title while preserving prefix.
        win.session_path = str(Path("/tmp/sub01.tractedit-session"))
        win._mark_clean()
        assert not win._dirty and not win.isWindowModified()
        assert win.windowTitle().startswith("TractEdit GUI - Interactive Editor — sub01.tractedit-session")
    finally:
        win.close()


def test_close_event_clean_closes_immediately_and_dirty_offers_save_discard_cancel(
    qapp, monkeypatch
):
    class _CloseHarness(QMainWindow):
        closeEvent = MainWindow.closeEvent

        def __init__(self):
            super().__init__()
            self._session_busy = False
            self._shutdown_requested = False
            self._pending_update_handoff = None
            self._dirty = False
            self.session_path = None
            self.tractogram_data = [object()]  # read-only data loaded
            self.anatomical_image_data = None
            self.mesh_layers = {}
            self.standalone_polylines = []
            self.vtk_panel = SimpleNamespace(update_status=lambda *_: None)
            self.update_notifier = SimpleNamespace(working=False, close=lambda: None)
            self.appimage_integration = SimpleNamespace(working=False, close=lambda: None)
            self.cleaned = False

        def _cancel_background_workers(self, wait_ms: int = 0) -> bool:
            return True

        def _cleanup_resources(self) -> None:
            self.cleaned = True

        def _cleanup_vtk(self) -> None:
            pass

    monkeypatch.setattr("sys.platform", "win32")

    # 1. Clean read-only window closes without raising any prompt.
    prompted = []
    monkeypatch.setattr(
        "tractedit_pkg.main_window.QMessageBox",
        lambda *a, **k: prompted.append(True),
    )
    clean_win = _CloseHarness()
    event = QCloseEvent()
    clean_win.closeEvent(event)
    assert event.isAccepted()
    assert clean_win.cleaned
    assert prompted == []

    # 2. Dirty window prompts Save / Discard / Cancel with Cancel as default & escape.
    recorded = {}

    def make_box(return_choice):
        class _Box:
            Icon = QMessageBox.Icon
            StandardButton = QMessageBox.StandardButton

            def __init__(self, parent=None):
                self._buttons = {}

            def setWindowTitle(self, title):
                recorded["title"] = title

            def setText(self, text):
                recorded["text"] = text

            def setIcon(self, icon):
                pass

            def setStandardButtons(self, buttons):
                recorded["buttons"] = buttons

            def button(self, btn):
                mock_btn = MagicMock()
                self._buttons[btn] = mock_btn
                return mock_btn

            def setDefaultButton(self, btn):
                recorded["default"] = btn

            def setEscapeButton(self, btn):
                recorded["escape"] = btn

            def exec(self):
                return return_choice

        return _Box

    # Cancel aborts close.
    monkeypatch.setattr(
        "tractedit_pkg.main_window.QMessageBox",
        make_box(QMessageBox.StandardButton.Cancel),
    )
    dirty_win = _CloseHarness()
    dirty_win._dirty = True
    ev_cancel = QCloseEvent()
    dirty_win.closeEvent(ev_cancel)
    assert not ev_cancel.isAccepted()
    assert not dirty_win.cleaned
    assert recorded["default"] == QMessageBox.StandardButton.Cancel
    assert recorded["escape"] == QMessageBox.StandardButton.Cancel

    # Save Session aborts close if save returns False, closes if save returns True.
    save_calls = []

    class _FakeSessionMgr:
        result = False

        def __init__(self, mw):
            self.mw = mw

        def save(self, *, quick=False):
            save_calls.append(quick)
            return self.result

    monkeypatch.setattr(
        "tractedit_pkg.main_window.QMessageBox",
        make_box(QMessageBox.StandardButton.Save),
    )
    monkeypatch.setattr(
        "tractedit_pkg.logic.session_manager.SessionManager", _FakeSessionMgr
    )
    dirty_win.session_path = "/tmp/active.tractedit-session"
    ev_save_fail = QCloseEvent()
    dirty_win.closeEvent(ev_save_fail)
    assert not ev_save_fail.isAccepted()
    assert save_calls == [True]

    _FakeSessionMgr.result = True
    ev_save_ok = QCloseEvent()
    dirty_win.closeEvent(ev_save_ok)
    assert ev_save_ok.isAccepted()
    assert dirty_win.cleaned

    # Discard closes immediately without invoking SessionManager.save.
    save_calls.clear()
    monkeypatch.setattr(
        "tractedit_pkg.main_window.QMessageBox",
        make_box(QMessageBox.StandardButton.Discard),
    )
    discard_win = _CloseHarness()
    discard_win._dirty = True
    ev_discard = QCloseEvent()
    discard_win.closeEvent(ev_discard)
    assert ev_discard.isAccepted()
    assert discard_win.cleaned
    assert save_calls == []


def test_vtk_ctrl_alt_s_routes_to_quick_save_not_save_as(
    qapp, monkeypatch: pytest.MonkeyPatch
):
    class _FakeInteractor:
        def __init__(self, key="s", ctrl=1, shift=0, alt=0):
            self._key = key
            self._ctrl = ctrl
            self._shift = shift
            self._alt = alt

        def GetKeySym(self):
            return self._key

        def GetControlKey(self):
            return self._ctrl

        def GetShiftKey(self):
            return self._shift

        def GetAltKey(self):
            return self._alt

        def SetKeyCode(self, _code):
            pass

    panel = object.__new__(VTKPanel)
    panel.scene = object()
    panel.interactor = None
    quick = MagicMock()
    save_as = MagicMock()
    invert = MagicMock()
    select = MagicMock()
    panel._handle_save_shortcut = save_as
    panel.selection_manager = SimpleNamespace(
        invert_selection=invert, handle_streamline_selection=select
    )
    quick_enabled = True
    panel.main_window = SimpleNamespace(
        _quick_save_session=quick,
        _perform_undo=MagicMock(),
        _perform_redo=MagicMock(),
        quick_save_session_action=SimpleNamespace(isEnabled=lambda: quick_enabled),
        anatomical_image_data=None,
        tractogram_data=[object()],
        state_manager=MagicMock(),
    )

    # VTK 9.2.6 QVTKRenderWindowInteractor leaves GetAltKey() == 0; Alt comes from Qt.
    monkeypatch.setattr(
        "tractedit_pkg.visualization.vtk_panel.QApplication.keyboardModifiers",
        lambda: Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier,
    )
    panel.key_press_callback(_FakeInteractor("s", ctrl=1, alt=0), "KeyPressEvent")
    quick.assert_called_once()
    save_as.assert_not_called()

    # When Quick-Save is disabled, Ctrl+Alt+S must not fall through to Save As.
    quick.reset_mock()
    quick_enabled = False
    panel.key_press_callback(_FakeInteractor("s", ctrl=1, alt=0), "KeyPressEvent")
    quick.assert_not_called()
    save_as.assert_not_called()

    # Alt+S / Alt+I must not trigger selection tools.
    monkeypatch.setattr(
        "tractedit_pkg.visualization.vtk_panel.QApplication.keyboardModifiers",
        lambda: Qt.KeyboardModifier.AltModifier,
    )
    interactor = _FakeInteractor("s", ctrl=0, alt=0)
    panel.interactor = interactor
    panel.key_press_callback(interactor, "KeyPressEvent")
    panel.key_press_callback(_FakeInteractor("i", ctrl=0, alt=0), "KeyPressEvent")
    select.assert_not_called()
    invert.assert_not_called()


def test_drag_enter_and_drop_event_routing(qapp, tmp_path: Path):
    class _DropHarness(QMainWindow):
        _can_accept_file_drop = MainWindow._can_accept_file_drop
        dragEnterEvent = MainWindow.dragEnterEvent
        dropEvent = MainWindow.dropEvent

        def __init__(self):
            super().__init__()
            self._session_busy = False
            self._shutdown_requested = False
            self._mesh_commit_active = False
            self._mesh_loader_thread = None
            self._loader_thread = None
            self._image_loader_thread = None
            self._polyline_io_thread = None
            self._background_workers = []
            self._pending_drop_bundle = None
            self._pending_drop_meshes = []
            self._pending_drop_polylines = []
            self.mesh_manager = SimpleNamespace(
                _loading_selected=False, texture_busy=False
            )
            self.mesh_polyline_manager = SimpleNamespace(active=False, io_busy=False)
            self.vtk_panel = SimpleNamespace(is_drawing_active=False)
            self.received = []

        def _handle_dropped_paths(self, paths):
            self.received.extend(paths)

    trk = tmp_path / "bundle.trk"
    trk.write_bytes(b"trk")
    unsupported = tmp_path / "readme.txt"
    unsupported.write_text("x", encoding="ascii")

    win = _DropHarness()
    try:
        mime_ok = QMimeData()
        mime_ok.setUrls([QUrl.fromLocalFile(str(trk))])
        ev_enter = QDragEnterEvent(
            QPointF(10, 10).toPoint(),
            Qt.DropAction.CopyAction,
            mime_ok,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.dragEnterEvent(ev_enter)
        assert ev_enter.isAccepted()

        mime_bad = QMimeData()
        mime_bad.setUrls([QUrl.fromLocalFile(str(unsupported))])
        ev_bad = QDragEnterEvent(
            QPointF(10, 10).toPoint(),
            Qt.DropAction.CopyAction,
            mime_bad,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.dragEnterEvent(ev_bad)
        assert not ev_bad.isAccepted()

        # Pending drop queue or active mesh selection dialog blocks overlapping drops.
        win._pending_drop_meshes.append(str(trk))
        assert not win._can_accept_file_drop()
        win._pending_drop_meshes.clear()
        win.mesh_manager._loading_selected = True
        assert not win._can_accept_file_drop()
        win.mesh_manager._loading_selected = False

        ev_drop = QDropEvent(
            QPointF(10, 10),
            Qt.DropAction.CopyAction,
            mime_ok,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.dropEvent(ev_drop)
        assert ev_drop.isAccepted()
        assert win.received == []  # Deferred out of dropEvent.
        qapp.processEvents()
        assert len(win.received) == 1
        assert Path(win.received[0]) == trk
    finally:
        win.close()


def test_pending_drop_queue_drains_bundle_then_meshes_then_polylines(qapp, tmp_path):
    class _QueueHarness(QMainWindow):
        _clear_pending_drops = MainWindow._clear_pending_drops
        _drain_pending_drops = MainWindow._drain_pending_drops
        _schedule_pending_drops = lambda self: self.scheduled.append(True)

        def __init__(self):
            super().__init__()
            self._shutdown_requested = False
            self._session_busy = False
            self._mesh_commit_active = False
            self._image_loader_thread = None
            self._loader_thread = None
            self._mesh_loader_thread = None
            self._polyline_io_thread = None
            self.settings = None
            self._pending_drop_bundle = str(tmp_path / "b.trk")
            self._pending_drop_meshes = [str(tmp_path / "m.obj")]
            self._pending_drop_polylines = [str(tmp_path / "p.csv")]
            self.scheduled = []
            self.events = []
            self.mesh_manager = SimpleNamespace(
                _loading_selected=False,
                _load_selected=lambda it, parent: self.events.append(
                    ("meshes", list(it), parent)
                ),
            )
            self.mesh_polyline_manager = SimpleNamespace(
                active=False,
                io_busy=False,
                import_paths=lambda paths: self.events.append(("polylines", list(paths))),
            )

    from tractedit_pkg import main_window as mw_mod

    win = _QueueHarness()
    orig_load = mw_mod.file_io.load_streamlines_file
    orig_remember = mw_mod.remember_input_directory
    try:
        mw_mod.file_io.load_streamlines_file = lambda _w, file_path: win.events.append(
            ("bundle", file_path)
        )
        mw_mod.remember_input_directory = lambda *a, **k: None

        # Active mesh selection dialog defers draining without dispatching.
        win.mesh_manager._loading_selected = True
        win._drain_pending_drops()
        assert win.events == []
        assert len(win.scheduled) == 1
        win.mesh_manager._loading_selected = False

        # Step 1: bundle drains first and reschedules remaining items.
        win._drain_pending_drops()
        assert win.events == [("bundle", str(tmp_path / "b.trk"))]
        assert len(win.scheduled) == 2

        # Step 2: meshes drain next and reschedule polylines.
        win._drain_pending_drops()
        assert win.events[-1] == ("meshes", [str(tmp_path / "m.obj")], None)
        assert len(win.scheduled) == 3

        # Step 3: polylines drain last.
        win._drain_pending_drops()
        assert win.events[-1] == ("polylines", [str(tmp_path / "p.csv")])
        assert len(win.scheduled) == 3

        # Session busy clears stale pending drops instead of leaving them queued.
        win._pending_drop_bundle = str(tmp_path / "stale.trk")
        win._pending_drop_meshes = [str(tmp_path / "stale.obj")]
        win._pending_drop_polylines = [str(tmp_path / "stale.csv")]
        win._session_busy = True
        win._drain_pending_drops()
        assert win._pending_drop_bundle is None
        assert win._pending_drop_meshes == []
        assert win._pending_drop_polylines == []
    finally:
        mw_mod.file_io.load_streamlines_file = orig_load
        mw_mod.remember_input_directory = orig_remember
        win.close()


def test_retain_polyline_history_invalidates_clean_undo_offset_on_drop(qapp):
    class _HistoryWindow(QMainWindow):
        _update_window_title = MainWindow._update_window_title
        _record_undoable_edit = MainWindow._record_undoable_edit
        _record_history_step = MainWindow._record_history_step
        _mark_clean = MainWindow._mark_clean

        def __init__(self):
            super().__init__()
            self.session_path = None
            self._dirty = False
            self._clean_undo_offset = 0
            self.unified_undo_stack = []
            self.unified_redo_stack = []

    win = _HistoryWindow()
    try:
        win.unified_undo_stack.append({"action_type": ActionType.POLYLINE_EDIT})
        win._mark_clean()
        win.unified_undo_stack.append({"action_type": ActionType.STREAMLINE_DELETION})
        win._record_undoable_edit()
        assert win._dirty and win._clean_undo_offset == 1

        # Dropping the streamline edit must invalidate the offset so undoing the
        # saved polyline cannot reset _dirty back to False.
        retain_polyline_history(win)
        assert len(win.unified_undo_stack) == 1
        assert win._clean_undo_offset is None
        win._record_history_step(undo=True)
        assert win._dirty
    finally:
        win.close()


def test_settings_recent_resilience_and_drop_toctou(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    class _RecentHarness(QMainWindow):
        _load_settings = MainWindow._load_settings
        _save_recent_files = MainWindow._save_recent_files
        _remove_recent_file = MainWindow._remove_recent_file
        _open_recent_file = MainWindow._open_recent_file
        _can_accept_file_drop = MainWindow._can_accept_file_drop
        _handle_dropped_paths = MainWindow._handle_dropped_paths

        def __init__(self, settings):
            super().__init__()
            self.settings = settings
            self.auto_fill_voxels = False
            self.auto_fill_action = None
            self.recent_files = []
            self.actions_manager = SimpleNamespace(update_recent_files_menu=MagicMock())
            self._session_busy = False
            self._shutdown_requested = False
            self._mesh_commit_active = False
            self._mesh_loader_thread = None
            self._loader_thread = None
            self._image_loader_thread = None
            self._polyline_io_thread = None
            self._background_workers = []
            self._pending_drop_bundle = None
            self._pending_drop_meshes = []
            self._pending_drop_polylines = []
            self.mesh_manager = SimpleNamespace(
                _loading_selected=False, texture_busy=False
            )
            self.mesh_polyline_manager = SimpleNamespace(active=False, io_busy=False)
            self.vtk_panel = SimpleNamespace(
                is_drawing_active=False, update_status=MagicMock()
            )
            self.anatomical_image_data = object()
            self.image_loader_manager = MagicMock()
            self.connectivity_manager = MagicMock()

    settings = QSettings(str(tmp_path / "recent.ini"), QSettings.Format.IniFormat)
    settings.setValue(RECENT_FILES_SETTINGS_KEY, 42)  # corrupted non-iterable
    win = _RecentHarness(settings)
    try:
        win._load_settings()
        assert win.recent_files == []

        # Single-string QSettings value loads cleanly.
        existing = tmp_path / "keep.trk"
        existing.write_bytes(b"trk")
        settings.setValue(RECENT_FILES_SETTINGS_KEY, str(existing))
        win._load_settings()
        assert win.recent_files == [str(existing)]

        # Opening a missing recent file removes it from the list.
        missing = str(tmp_path / "gone.trk")
        win.recent_files = [missing, str(existing)]
        monkeypatch.setattr("tractedit_pkg.main_window.QMessageBox.warning", lambda *a: None)
        win._open_recent_file(missing)
        assert win.recent_files == [str(existing)]

        # TOCTOU: if app becomes busy during the NIfTI role prompt, drop aborts.
        nifti = tmp_path / "roi.nii.gz"
        nifti.write_bytes(b"nii")

        def busy_prompt(_paths):
            win._session_busy = True
            return "roi"

        win._prompt_nifti_drop_role = busy_prompt
        win._handle_dropped_paths([str(nifti)])
        win.image_loader_manager.load_roi_files.assert_not_called()
    finally:
        win.close()


def test_help_links_and_about_dialog_surface_website_urls(
    qapp, monkeypatch: pytest.MonkeyPatch
):
    from tractedit_pkg import __version__

    window, _ = _make_ia_window()
    window.vtk_panel = SimpleNamespace(update_status=MagicMock())
    opened: list[str] = []
    allow_open = True

    def fake_open_url(qurl: QUrl) -> bool:
        opened.append(qurl.toString())
        return allow_open

    monkeypatch.setattr(
        "tractedit_pkg.ui.actions.QDesktopServices.openUrl", fake_open_url
    )
    try:
        window.documentation_action.trigger()
        window.cite_action.trigger()
        assert opened == [
            f"https://tractedit.org/{__version__}/guides/first/",
            "https://tractedit.org/about/#citation",
        ]
        window.vtk_panel.update_status.assert_not_called()

        allow_open = False
        window.cite_action.trigger()
        window.vtk_panel.update_status.assert_called_once_with(
            "Could not open browser. Visit: https://tractedit.org/about/#citation"
        )
    finally:
        window.close()

    captured: dict[str, object] = {}

    class _FakeMsgBox:
        StandardButton = QMessageBox.StandardButton

        def __init__(self, parent=None):
            pass

        def setWindowTitle(self, title):
            captured["title"] = title

        def setIconPixmap(self, _pm):
            pass

        def setTextFormat(self, fmt):
            captured["format"] = fmt

        def setTextInteractionFlags(self, flags):
            captured["flags"] = flags

        def setText(self, text):
            captured["text"] = text

        def setStandardButtons(self, _btns):
            pass

        def exec(self):
            return QMessageBox.StandardButton.Ok

    monkeypatch.setattr("tractedit_pkg.main_window.QMessageBox", _FakeMsgBox)
    MainWindow._show_about_dialog(SimpleNamespace())
    assert captured["format"] == Qt.TextFormat.RichText
    assert captured["flags"] == Qt.TextInteractionFlag.TextBrowserInteraction
    text = str(captured["text"])
    assert 'href="https://tractedit.org"' in text
    assert 'href="https://doi.org/10.1088/1741-2552/ae9346"' in text
    assert 'href="https://tractedit.org/about/#citation"' in text
    assert 'href="https://github.com/marcotag93/TractEdit"' in text
