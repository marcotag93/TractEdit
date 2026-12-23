# -*- coding: utf-8 -*-
"""Unit tests for UI shortcut, scalar slider, and color-mode contracts."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSlider,
    QToolBar,
    QTreeWidget,
    QVBoxLayout,
    QWidget,
)

from tractedit_pkg.logic.scalar_manager import ScalarManager
from tractedit_pkg.logic.state_manager import StateManager
from tractedit_pkg.main_window import MainWindow
from tractedit_pkg.ui.actions import ActionsManager
from tractedit_pkg.utils import ColorMode
from tractedit_pkg.visualization.vtk_panel import VTKPanel


def _make_actions_window():
    window = QMainWindow()
    window.MAX_ODF_STREAMLINES = 1000
    window.save_calls = 0

    def record_save():
        window.save_calls += 1

    window._trigger_save_streamlines = record_save
    window._trigger_save_selected = MagicMock()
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
        "_toggle_data_panel",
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
    window.scalar_data_per_point = None
    window.scalar_display = None
    window.anatomical_image_data = None
    window.mesh_layers = {}
    window.standalone_polylines = {}
    window._mesh_loader_thread = None
    window._session_busy = False
    window._shutdown_requested = False
    window._background_workers = []
    window.roi_layers = {}
    window.parcellation_data = None
    window.unified_undo_stack = []
    window.unified_redo_stack = []

    actions = ActionsManager(window)
    actions.create_actions()
    actions.create_menus()
    return window, actions


def test_ctrl_s_triggers_save_action_without_breaking_text_inputs(qapp):
    window, actions = _make_actions_window()
    assert window.save_file_action.shortcut() == QKeySequence(
        QKeySequence.StandardKey.Save
    )

    central = QWidget(window)
    layout = QVBoxLayout(central)
    tree = QTreeWidget(central)
    line_edit = QLineEdit(central)
    spinbox = QDoubleSpinBox(central)
    spinbox.setRange(0.0, 100.0)
    spinbox.setValue(1.5)
    layout.addWidget(tree)
    layout.addWidget(line_edit)
    layout.addWidget(spinbox)
    window.setCentralWidget(central)

    toolbar = QToolBar("Tools", window)
    tb_button = QPushButton("Tool", toolbar)
    toolbar.addWidget(tb_button)
    window.addToolBar(toolbar)

    window.tractogram_data = [object()]
    actions.update_action_states()
    assert window.save_file_action.isEnabled()

    window.show()
    window.activateWindow()
    qapp.processEvents()
    try:
        # Normal typing in QLineEdit and QDoubleSpinBox must remain intact.
        line_edit.setFocus()
        qapp.processEvents()
        QTest.keyClicks(line_edit, "sS12.5")
        assert line_edit.text() == "sS12.5"
        assert window.save_calls == 0

        spinbox.setFocus()
        qapp.processEvents()
        QTest.keyClick(spinbox, Qt.Key.Key_Up)
        assert spinbox.value() == pytest.approx(2.5)
        assert window.save_calls == 0

        # Ctrl+S saves from Data Panel tree, toolbar, QLineEdit and QDoubleSpinBox.
        for expected, widget in enumerate((tree, tb_button, line_edit, spinbox), 1):
            widget.setFocus()
            qapp.processEvents()
            QTest.keyClick(widget, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
            assert window.save_calls == expected

        # Pending length-filter measurement disables save_file_action (and Ctrl+S).
        window.data_panel_manager.length_filter._measuring_apply = True
        actions.update_action_states()
        assert not window.save_file_action.isEnabled()
        tree.setFocus()
        qapp.processEvents()
        QTest.keyClick(tree, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
        assert window.save_calls == 4

        window.data_panel_manager.length_filter._measuring_apply = False
        actions.update_action_states()
        assert window.save_file_action.isEnabled()
    finally:
        window.close()


def test_vtk_handle_save_shortcut_respects_disabled_save_action():
    panel = SimpleNamespace(
        main_window=SimpleNamespace(
            tractogram_data=[object()],
            save_file_action=SimpleNamespace(isEnabled=lambda: False),
            _trigger_save_streamlines=MagicMock(),
        ),
        update_status=MagicMock(),
        update_radius_actor=MagicMock(),
    )

    VTKPanel._handle_save_shortcut(panel)
    panel.main_window._trigger_save_streamlines.assert_not_called()
    panel.update_radius_actor.assert_not_called()

    panel.main_window.tractogram_data = None
    VTKPanel._handle_save_shortcut(panel)
    panel.update_status.assert_called_once_with(
        "Save shortcut (Ctrl+S): No streamlines loaded to save."
    )


def _make_scalar_rig():
    min_slider = QSlider(Qt.Orientation.Horizontal)
    max_slider = QSlider(Qt.Orientation.Horizontal)
    min_slider.setRange(0, 1000)
    max_slider.setRange(0, 1000)
    min_slider.setSingleStep(10)
    max_slider.setSingleStep(10)
    min_slider.setPageStep(100)
    max_slider.setPageStep(100)
    min_slider.setValue(200)
    max_slider.setValue(500)

    min_spinbox = QDoubleSpinBox()
    max_spinbox = QDoubleSpinBox()
    for spinbox in (min_spinbox, max_spinbox):
        spinbox.setDecimals(4)
        spinbox.setRange(0.0, 1.0)
    min_spinbox.setValue(0.2)
    max_spinbox.setValue(0.5)

    mw = SimpleNamespace(
        scalar_data_min=0.0,
        scalar_data_max=1.0,
        scalar_min_val=0.2,
        scalar_max_val=0.5,
        scalar_min_slider=min_slider,
        scalar_max_slider=max_slider,
        scalar_min_spinbox=min_spinbox,
        scalar_max_spinbox=max_spinbox,
        current_color_mode=ColorMode.SCALAR,
        vtk_panel=MagicMock(),
    )
    manager = ScalarManager(mw)
    min_slider.valueChanged.connect(
        lambda val: manager.slider_value_changed(val, min_slider)
    )
    max_slider.valueChanged.connect(
        lambda val: manager.slider_value_changed(val, max_slider)
    )
    min_slider.sliderReleased.connect(manager.trigger_vtk_update)
    max_slider.sliderReleased.connect(manager.trigger_vtk_update)
    return mw, manager


def test_scalar_slider_drag_crossover_updates_peer_without_bounce_back(qapp):
    mw, _ = _make_scalar_rig()

    # Drag min past max: peer max value, slider and spinbox must advance together.
    mw.scalar_min_slider.setSliderDown(True)
    mw.scalar_min_slider.setValue(750)
    assert mw.scalar_min_val == pytest.approx(0.75)
    assert mw.scalar_max_val == pytest.approx(0.75)
    assert mw.scalar_max_slider.value() == 750
    assert mw.scalar_max_spinbox.value() == pytest.approx(0.75)
    mw.vtk_panel.update_main_streamlines_actor.assert_not_called()

    mw.vtk_panel.streamlines_manager.update_scalar_range.assert_called_with(0.75, 0.75)

    # Releasing a dragged slider emits sliderReleased once via setSliderDown(False).
    mw.scalar_min_slider.setSliderDown(False)
    assert mw.scalar_min_val == pytest.approx(0.75)
    assert mw.scalar_max_val == pytest.approx(0.75)
    assert mw.scalar_min_slider.value() == 750
    assert mw.scalar_max_slider.value() == 750
    mw.vtk_panel.streamlines_manager.update_scalar_range.assert_called_with(0.75, 0.75)

    # Drag max below min: peer min value, slider and spinbox must follow down.
    mw.scalar_max_slider.setSliderDown(True)
    mw.scalar_max_slider.setValue(300)
    assert mw.scalar_min_val == pytest.approx(0.30)
    assert mw.scalar_max_val == pytest.approx(0.30)
    assert mw.scalar_min_slider.value() == 300
    assert mw.scalar_min_spinbox.value() == pytest.approx(0.30)
    mw.vtk_panel.update_main_streamlines_actor.assert_not_called()

    mw.scalar_max_slider.setSliderDown(False)
    assert mw.scalar_min_val == pytest.approx(0.30)
    assert mw.scalar_max_val == pytest.approx(0.30)
    mw.vtk_panel.streamlines_manager.update_scalar_range.assert_called_with(0.30, 0.30)


def test_scalar_slider_keyboard_commits_immediately_and_preserves_order(qapp):
    mw, _ = _make_scalar_rig()

    # Arrow key step commits immediately without needing sliderReleased.
    QTest.keyClick(mw.scalar_min_slider, Qt.Key.Key_Right)
    assert mw.scalar_min_slider.value() == 210
    assert mw.scalar_min_val == pytest.approx(0.21)
    assert mw.scalar_min_val <= mw.scalar_max_val
    mw.vtk_panel.streamlines_manager.update_scalar_range.assert_called_with(0.21, 0.5)

    # Pushing min past max with End keeps min <= max and updates VTK.
    QTest.keyClick(mw.scalar_min_slider, Qt.Key.Key_End)
    assert mw.scalar_min_val == pytest.approx(1.0)
    assert mw.scalar_max_val == pytest.approx(1.0)
    assert mw.scalar_max_slider.value() == 1000
    assert mw.scalar_max_spinbox.value() == pytest.approx(1.0)
    mw.vtk_panel.streamlines_manager.update_scalar_range.assert_called_with(1.0, 1.0)

    # Pushing max below min with Home keeps min <= max and updates VTK.
    QTest.keyClick(mw.scalar_max_slider, Qt.Key.Key_Home)
    assert mw.scalar_min_val == pytest.approx(0.0)
    assert mw.scalar_max_val == pytest.approx(0.0)
    assert mw.scalar_min_slider.value() == 0
    assert mw.scalar_min_spinbox.value() == pytest.approx(0.0)
    mw.vtk_panel.streamlines_manager.update_scalar_range.assert_called_with(0.0, 0.0)


def test_scalar_slider_subtick_crossover_preserves_min_le_max(qapp):
    mw, _ = _make_scalar_rig()
    mw.scalar_max_val = 0.4996
    mw.scalar_max_spinbox.setValue(0.4996)

    mw.scalar_min_slider.setSliderDown(True)
    mw.scalar_min_slider.setValue(500)
    assert mw.scalar_min_val == pytest.approx(0.5)
    assert mw.scalar_max_val == pytest.approx(0.5)
    assert mw.scalar_max_spinbox.value() == pytest.approx(0.5)


def test_color_mode_actions_and_close_bundle_stay_synchronized(qapp):
    window, _ = _make_actions_window()
    assert window.color_orientation_action.isChecked()
    assert not window.color_default_action.isChecked()

    # set_color_mode on empty tractogram preserves the active color mode radio button.
    window.current_color_mode = ColorMode.ORIENTATION
    window.vtk_panel = None
    sm = StateManager(window)
    sm.set_color_mode(ColorMode.DEFAULT)
    assert window.color_orientation_action.isChecked()
    assert not window.color_default_action.isChecked()

    window.current_color_mode = ColorMode.DEFAULT
    sm.set_color_mode(ColorMode.ORIENTATION)
    assert window.color_default_action.isChecked()

    # _close_bundle resets both current_color_mode and menu radio to ORIENTATION.
    fake = SimpleNamespace(
        tractogram_data=[object()],
        _length_worker=None,
        _visibility_version=0,
        _tractogram_data_version=0,
        _close_trx_file=MagicMock(),
        odf_manager=MagicMock(),
        unified_undo_stack=[],
        unified_redo_stack=[],
        current_color_mode=ColorMode.LOCAL_TANGENT,
        color_default_action=window.color_default_action,
        color_orientation_action=window.color_orientation_action,
        geo_lines_action=window.geo_lines_action,
        scalar_toolbar=None,
        connectivity_manager=MagicMock(),
        vtk_panel=None,
        surface_mapping_manager=MagicMock(),
        _update_bundle_info_display=MagicMock(),
        _update_action_states=MagicMock(),
        _update_data_panel_display=MagicMock(),
        _clear_image_state=MagicMock(),
        roi_layers={},
        roi_visibility={},
        roi_opacities={},
        roi_states={},
        roi_intersection_cache={},
        roi_highlight_indices=set(),
        selected_streamline_indices=set(),
        _inversion_active=False,
        _inversion_keeper_indices=set(),
    )
    window.color_local_tangent_action.setChecked(True)
    MainWindow._close_bundle(fake, keep_image=True)
    assert fake.current_color_mode == ColorMode.ORIENTATION
    assert fake.color_orientation_action.isChecked()
    assert not window.color_local_tangent_action.isChecked()
    assert not fake.color_default_action.isChecked()
    window.close()


def test_local_tangent_action_and_scalar_rejection(qapp, monkeypatch):
    from tractedit_pkg.logic import state_manager

    window, actions = _make_actions_window()
    assert not window.color_local_tangent_action.isEnabled()
    window.current_color_mode = ColorMode.ORIENTATION
    window.tractogram_data = [object()]
    window.vtk_panel = MagicMock()
    window.scalar_toolbar = MagicMock()
    window.active_scalar_name = None
    window._set_color_mode = StateManager(window).set_color_mode
    actions.update_action_states()
    assert window.color_local_tangent_action.isEnabled()
    window.color_scalar_action.setEnabled(True)
    monkeypatch.setattr(state_manager.QMessageBox, "warning", MagicMock())

    window.color_local_tangent_action.trigger()
    assert window.current_color_mode == ColorMode.LOCAL_TANGENT
    assert window.color_local_tangent_action.isChecked()
    assert not window.color_orientation_action.isChecked()
    window.scalar_toolbar.setVisible.assert_called_with(False)
    window.vtk_panel.update_main_streamlines_actor.assert_called_once()

    window.color_scalar_action.trigger()
    assert window.current_color_mode == ColorMode.LOCAL_TANGENT
    assert window.color_local_tangent_action.isChecked()
    assert not window.color_scalar_action.isChecked()
    window.close()


def test_opacity_slider_keeps_stable_label_width_and_clears_disabled_tooltip(qapp):
    from PyQt6.QtWidgets import QLabel
    from tractedit_pkg.ui.toolbars import _OpacitySlider

    label = QLabel("Opacity")
    slider = _OpacitySlider(label)
    slider.setRange(0, 100)
    slider.setEnabled(True)
    slider.setProperty("opacityTarget", "Surface")
    slider.setToolTip("cortex.obj")
    slider.setValue(100)
    assert label.text() == "Surface opacity 100%"
    width_100 = label.minimumWidth()
    assert width_100 > 0

    slider.setValue(5)
    assert label.text() == "Surface opacity 5%"
    assert label.minimumWidth() == width_100

    slider.setEnabled(False)
    assert label.text() == "Opacity"
    assert label.minimumWidth() == 0
    assert slider.toolTip() == ""


def test_histogram_and_point_id_navigation_guard_edge_cases(qapp):
    import numpy as np
    from PyQt6.QtWidgets import QSpinBox
    from tractedit_pkg.ui.tractogram_data import DataInspector, _Histogram

    hist = _Histogram()
    hist.counts = np.array([1, 3, 2], dtype=np.int64)
    hist.resize(120, 90)
    hist.grab()
    hist.resize(8, 8)
    hist.grab()

    spin = QSpinBox()
    spin.setRange(0, 20)
    fake = SimpleNamespace(
        model=SimpleNamespace(
            ids=[4, 9],
            point_id=9,
            beginResetModel=lambda: None,
            endResetModel=lambda: None,
        ),
        point_id=spin,
    )
    spin.setValue(1)
    DataInspector.refresh_points(fake)
    assert fake.model.point_id == 4 and spin.value() == 4

    fake.model.point_id = None
    spin.setValue(6)
    DataInspector.refresh_points(fake)
    assert fake.model.point_id == 9 and spin.value() == 9


def test_update_dialog_clears_stale_default_button_on_state_change(qapp):
    from tractedit_pkg.ui.update_dialog import UpdateDialog
    from tractedit_pkg.updater.models import ReleasePlan, UpdateState

    dialog = UpdateDialog()
    plan = ReleasePlan(
        tag="v3.10.0",
        version="3.10.0",
        release_url="https://github.com/marcotag93/TractEdit/releases/tag/v3.10.0",
        asset=None,
        checksums_asset=None,
        in_app_supported=True,
    )
    dialog.set_state(UpdateState.AVAILABLE, current_version="3.6.4", plan=plan)
    assert dialog.download_button.isDefault()

    dialog.set_state(UpdateState.READY_TO_RESTART, current_version="3.6.4", plan=plan)
    assert dialog.later_button.isDefault()
    assert not dialog.download_button.isDefault()

    dialog.set_state(UpdateState.HANDING_OFF, current_version="3.6.4", plan=plan)
    assert not any(btn.isDefault() for btn in dialog.findChildren(QPushButton))
    dialog.close()


def test_data_panel_pill_splitter_hover_and_theme_sync(qapp):
    from PyQt6.QtCore import QEvent, QPointF
    from PyQt6.QtGui import QHoverEvent
    from tractedit_pkg.ui.data_panel.controller import _PillSplitter, _PillSplitterHandle
    from tractedit_pkg.ui.theme_manager import ThemeManager, ThemeMode

    splitter = _PillSplitter(Qt.Orientation.Vertical)
    top = QTreeWidget()
    bottom = QTreeWidget()
    splitter.addWidget(top)
    splitter.addWidget(bottom)
    splitter.resize(260, 300)
    splitter.show()
    qapp.processEvents()

    handle = splitter.handle(1)
    assert isinstance(handle, _PillSplitterHandle)
    assert not handle._hovered and not handle._pressed

    center = QPointF(handle.rect().center())
    QApplication.sendEvent(handle, QHoverEvent(QEvent.Type.HoverEnter, center, center, center))
    assert handle._hovered
    assert not handle.grab().isNull()

    QApplication.sendEvent(handle, QHoverEvent(QEvent.Type.HoverLeave, center, center, center))
    assert not handle._hovered

    manager = ThemeManager.__new__(ThemeManager)
    manager.mw = SimpleNamespace(
        data_tree_widget=top,
        data_panel_manager=SimpleNamespace(mesh_inspector=bottom, data_splitter=splitter),
    )
    for mode, expected_dark in ((ThemeMode.DARK, True), (ThemeMode.LIGHT, False)):
        manager._current_mode = mode
        manager._update_data_panel_styles()
        assert splitter._is_dark is expected_dark
        expected_qss = ThemeManager.tree_style(expected_dark)
        assert top.styleSheet() == expected_qss
        assert bottom.styleSheet() == expected_qss
        assert not handle.grab().isNull()
    splitter.close()


def test_update_scalar_range_marks_scalar_bar_modified_and_handles_missing_lut():
    import numpy as np
    import vtk
    from tractedit_pkg.visualization.streamlines import StreamlinesManager, _gather_points

    lut = vtk.vtkLookupTable()
    lut.SetTableRange(0.0, 1.0)
    lut.Build()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SelectColorArray("values")
    mapper.SetLookupTable(lut)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    bar = vtk.vtkScalarBarActor()
    bar.SetLookupTable(lut)
    panel = SimpleNamespace(
        streamlines_actor=actor,
        scalar_bar_actor=bar,
        render_window=MagicMock(),
    )
    mgr = StreamlinesManager(panel)
    before = bar.GetMTime()
    mgr.update_scalar_range(0.2, 0.8)
    assert lut.GetTableRange() == pytest.approx((0.2, 0.8))
    assert mapper.GetScalarRange() == pytest.approx((0.2, 0.8))
    assert bar.GetMTime() > before

    actor.SetMapper(None)
    mgr.update_scalar_range(0.1, 0.9)

    tractogram = SimpleNamespace(
        _data=np.arange(15, dtype=np.float32).reshape(5, 3),
        _offsets=np.array([0, 2, 3], dtype=np.uint64),
        _lengths=np.array([2, 1, 2], dtype=np.uint64),
    )
    pts, offs = _gather_points(
        tractogram,
        np.array([2, 0], dtype=np.int64),
        np.array([2, 2], dtype=np.uint64),
    )
    np.testing.assert_array_equal(offs, [0, 2, 4])
    np.testing.assert_array_equal(pts, tractogram._data[[3, 4, 0, 1]])


def test_progress_dialogs_set_explicit_window_title(qapp):
    import ast
    from pathlib import Path
    from tractedit_pkg.workers import create_progress_dialog

    dialog = create_progress_dialog(None, "Working...")
    try:
        assert dialog.windowTitle() == "TractEdit"
    finally:
        dialog.close()

    pkg_root = Path(__file__).resolve().parents[1] / "tractedit_pkg"
    missing = []
    for path in sorted(pkg_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            calls_progress = any(
                isinstance(child, ast.Call)
                and (
                    (
                        isinstance(child.func, ast.Name)
                        and child.func.id == "QProgressDialog"
                    )
                    or (
                        isinstance(child.func, ast.Attribute)
                        and child.func.attr == "QProgressDialog"
                    )
                )
                for child in ast.walk(node)
            )
            if not calls_progress:
                continue
            sets_title = any(
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and child.func.attr == "setWindowTitle"
                for child in ast.walk(node)
            )
            if not sets_title:
                missing.append(f"{path.relative_to(pkg_root)}:{node.name}")
    assert missing == []


def test_anatomical_slice_alignment_menu_labels_and_interpolation_callback(qapp):
    from PyQt6.QtWidgets import QMenu
    from tractedit_pkg.ui.viewport_menu import add_viewport_menus

    calls = []
    display = SimpleNamespace(
        window_level=(100.0, 50.0),
        intensity_ranges={"Auto": (0.0, 100.0)},
        linear=True,
        world_ras_slices=True,
        show_planes={"axial": True, "coronal": True, "sagittal": True},
        show_crosshairs=True,
        set_interpolation=lambda linear: calls.append(("interp", linear)),
        set_world_ras_slices=lambda enabled: calls.append(("world_ras", enabled)),
        set_anatomical_slice_visibility=lambda visible: calls.append(("vis", visible)),
    )
    mw = SimpleNamespace(
        image_is_visible=True,
        vtk_panel=SimpleNamespace(
            viewport_layout="Standard",
            slice_manager=display,
            scene=MagicMock(),
            _render_all=MagicMock(),
        ),
    )
    menu = QMenu()
    add_viewport_menus(menu, mw)
    anat_menu = next(
        a.menu() for a in menu.actions() if a.text() == "Anatomical Display"
    )
    anat_menu.aboutToShow.emit()
    align_menu = next(
        a.menu() for a in anat_menu.actions() if a.text() == "Slice Alignment"
    )
    labels = [a.text() for a in align_menu.actions()]
    assert labels == ["World RAS", "Native Voxel Grid"]
    interp_menu = next(
        a.menu() for a in anat_menu.actions() if a.text() == "Interpolation"
    )
    nearest_action = next(a for a in interp_menu.actions() if a.text() == "Nearest")
    nearest_action.trigger()
    assert ("interp", False) in calls


def test_data_panel_anatomical_information_alignment_and_context_menu(qapp):
    import nibabel as nib
    import numpy as np
    from PyQt6.QtGui import QIcon
    from PyQt6.QtWidgets import QMenu
    from tractedit_pkg.file_io.anatomical import AnatomicalImageMetadata
    from tractedit_pkg.reference_grid import ReferenceGrid
    from tractedit_pkg.ui.data_panel.controller import DataPanelManager, _DataTreeWidget

    angle = np.deg2rad(15.0)
    affine = np.array(
        [
            [1.0, 0.0, 0.0, -10.0],
            [0.0, np.cos(angle), -np.sin(angle), -20.0],
            [0.0, np.sin(angle), np.cos(angle), -30.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    data = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    img = nib.Nifti1Image(data, affine)
    img.set_sform(affine, code=1)
    img.set_qform(affine, code=1)
    ref_grid = ReferenceGrid(
        affine=affine,
        shape=data.shape,
        provenance="test",
        xyzt_units=("mm", "sec"),
        _nifti_header=img.header,
    )

    calls = []
    mw = QMainWindow()
    mw.anatomical_image_data = data
    mw.anatomical_image_affine = affine
    mw.anatomical_image_path = "/tmp/sub-01_T1w.nii.gz"
    mw.anatomical_mmap_image = AnatomicalImageMetadata(
        shape=data.shape, source_shape=data.shape
    )
    mw.anatomical_reference_grid = ref_grid
    mw.image_is_visible = True
    mw._session_busy = False
    mw._shutdown_requested = False
    mw._tree_icon = lambda *_args: QIcon()
    mw._image_volume_label = lambda: ""
    manager = DataPanelManager(mw)
    mw.data_panel_manager = manager

    def set_world_ras(enabled):
        display.world_ras_slices = bool(enabled)
        calls.append(("world_ras", bool(enabled)))
        manager.refresh_image_alignment_items()

    display = SimpleNamespace(
        window_level=(100.0, 50.0),
        intensity_ranges={"Auto": (5.0, 110.0), "Min/Max": (0.0, 119.0)},
        linear=True,
        world_ras_slices=True,
        show_planes={"axial": True, "coronal": True, "sagittal": True},
        show_crosshairs=True,
        set_window_preset=lambda preset: calls.append(("preset", preset)),
        set_interpolation=lambda linear: calls.append(("interp", linear)),
        set_world_ras_slices=set_world_ras,
    )
    mw.vtk_panel = SimpleNamespace(slice_manager=display)

    tree = _DataTreeWidget(mw)
    mw.data_tree_widget = tree
    manager._build_image_tree_item()

    header = tree.topLevelItem(0)
    assert header.text(0) == "Anatomical Image"
    image_item = header.child(0)
    assert image_item.text(0) == "sub-01_T1w.nii.gz"
    assert image_item.isExpanded()
    assert image_item.childCount() == 2

    info_item = image_item.child(0)
    align_item = image_item.child(1)
    assert info_item.text(0) == "Information"
    assert not info_item.isExpanded()
    info_texts = [info_item.child(i).text(0) for i in range(info_item.childCount())]
    assert any(t == "Dimensions: 4 × 5 × 6" for t in info_texts)
    assert any(t.startswith("Voxel size: 1.00 × 1.00 × 1.00 mm") for t in info_texts)
    assert any(t == "Data type: float32 (scalar)" for t in info_texts)
    assert any("RAS · Oblique (15.0°)" in t for t in info_texts)
    assert any(t.startswith("Bounds RAS (mm):") for t in info_texts)
    assert any(t.startswith("Intensity range: 0 – 119") for t in info_texts)
    header_item = info_item.child(info_item.childCount() - 1)
    assert header_item.text(0) == "Header"
    header_texts = [
        header_item.child(i).text(0) for i in range(header_item.childCount())
    ]
    assert any(t.startswith("sform_code: 1") for t in header_texts)
    assert any(t.startswith("affine:") for t in header_texts)

    # Non-data sub-rows are excluded from Select All / multiselection scope.
    assert tree.selection_scope(image_item) == [image_item]
    assert tree.selection_scope(info_item) == []
    assert tree.selection_scope(align_item) == []

    # Slice alignment expands on click and switches mode on option click.
    assert align_item.text(0) == "Slice alignment · World RAS"
    assert not align_item.isExpanded()
    opt_world = align_item.child(0)
    opt_native = align_item.child(1)
    assert opt_world.text(0) == "● World RAS"
    assert opt_world.font(0).bold()
    assert opt_native.text(0) == "○ Native Voxel Grid"
    assert not opt_native.font(0).bold()

    manager.on_data_panel_item_clicked(align_item, 0)
    assert align_item.isExpanded()
    manager.on_data_panel_item_clicked(opt_native, 0)
    assert ("world_ras", False) in calls
    assert align_item.text(0) == "Slice alignment · Native Voxel Grid"
    assert opt_world.text(0) == "○ World RAS"
    assert not opt_world.font(0).bold()
    assert opt_native.text(0) == "● Native Voxel Grid"
    assert opt_native.font(0).bold()

    # Right-click context menu exposes display controls for 3D and 4D images.
    menu_3d = QMenu()
    manager._add_image_actions(menu_3d)
    submenu_titles = [a.text() for a in menu_3d.actions() if a.menu() is not None]
    assert submenu_titles == [
        "Window/Level (Shift + drag in 2D)",
        "Interpolation",
        "Slice Alignment",
    ]
    align_menu = next(
        a.menu() for a in menu_3d.actions() if a.text() == "Slice Alignment"
    )
    world_action = next(a for a in align_menu.actions() if a.text() == "World RAS")
    world_action.trigger()
    assert ("world_ras", True) in calls
    assert align_item.text(0) == "Slice alignment · World RAS"

    mw.anatomical_mmap_image = AnatomicalImageMetadata(
        shape=data.shape, source_shape=(4, 5, 6, 3), volume_index=0, rgb=False
    )
    menu_4d = QMenu()
    manager._add_image_actions(menu_4d)
    action_texts_4d = [a.text() for a in menu_4d.actions() if not a.isSeparator()]
    assert "Select volume..." in action_texts_4d
    assert "Display as RGB" in action_texts_4d
    assert "Window/Level (Shift + drag in 2D)" in action_texts_4d
    assert "Interpolation" in action_texts_4d
    assert "Slice Alignment" in action_texts_4d


def test_worker_release_and_actions_ignore_deleted_qt_window(qapp):
    from PyQt6 import sip
    from PyQt6.QtCore import QCoreApplication, QEvent
    from PyQt6.QtWidgets import QWidget

    from tractedit_pkg.workers import (
        CancellableWorkerThread,
        release_background_worker,
        release_finished_worker,
        worker_is_current,
    )

    window = QWidget()
    update_called = []
    window._update_action_states = lambda: update_called.append(True)
    window._background_workers = []
    worker = CancellableWorkerThread()
    window._loader_thread = worker
    window._bundle_load_generation = 1
    window._background_workers.append(worker)
    actions = ActionsManager(window)

    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
    assert sip.isdeleted(window)

    assert not worker_is_current(
        window, "_loader_thread", "_bundle_load_generation", worker, 1
    )
    release_finished_worker(window, "_loader_thread", worker)
    release_background_worker(window, "_loader_thread", worker)
    actions.update_action_states()
    assert not update_called


def test_data_panel_rebuild_preserves_collapsed_groups_when_shown(qapp):
    from uuid import uuid4
    import numpy as np
    from PyQt6.QtGui import QIcon
    from tractedit_pkg.ui.data_panel.controller import DataPanelManager, _DataTreeWidget
    from tractedit_pkg.utils import iter_tree_items

    mw = QMainWindow()
    mw._data_panel_update_pending = False
    mw._pending_expanded_items = set()
    mw.tractogram_data = None
    mw.anatomical_image_data = None
    mw.roi_layers = {}
    mw.odf_data = None
    mw.parcellation_data = np.array([[[1]]], dtype=np.int16)
    mw.parcellation_path = "/tmp/aparc.nii.gz"
    mw._parcellation_overlay_visible = True
    mw._parcellation_label_count = 1
    mw.parcellation_connected_labels = {1}
    mw.parcellation_main_labels = set()
    mw.parcellation_labels = {1: "lh_area_0001"}
    mw.parcellation_region_states = {}
    mw.parcellation_region_visibility = {}
    root_id = str(uuid4())
    child_id = str(uuid4())
    provenance = {"choice": "from_file", "metadata": {"declarations": ("RAS",)}}
    mw.mesh_layers = {
        root_id: {
            "id": root_id,
            "display_name": "root.vtp",
            "path": "/tmp/root.vtp",
            "visible": True,
            "parent_id": None,
            "point_count": 3,
            "polygon_count": 1,
            "strip_count": 0,
            "coordinate_system": "RAS",
            "coordinate_provenance": provenance,
        },
        child_id: {
            "id": child_id,
            "display_name": "child.vtp",
            "path": "/tmp/child.vtp",
            "visible": True,
            "parent_id": root_id,
            "point_count": 3,
            "polygon_count": 1,
            "strip_count": 0,
            "coordinate_system": "RAS",
            "coordinate_provenance": provenance,
        },
    }
    mw._tree_icon = lambda *_args: QIcon()
    mw.mesh_polyline_manager = SimpleNamespace(build_tree=lambda *_args: None)

    manager = DataPanelManager(mw)
    manager._search_view = []
    manager.search = QLineEdit()
    manager.empty_hint = QWidget()
    manager.empty_hint.setText = lambda _text: None
    manager.intersection = QWidget()
    manager.roi_mode = QWidget()
    manager.length_filter = SimpleNamespace(
        detach=lambda: None,
        sync=lambda: None,
        isVisible=lambda: False,
        isAncestorOf=lambda _widget: False,
    )
    manager.inspected_mesh_id = None
    manager.on_data_item_selected = MagicMock()
    mw.data_panel_manager = manager
    mw._build_mesh_tree_items = manager.build_mesh_tree_items

    tree = _DataTreeWidget(mw)
    mw.data_tree_widget = tree
    mw.setCentralWidget(tree)
    mw.resize(320, 420)
    mw.show()
    qapp.processEvents()

    def rebuild():
        mw._data_panel_update_pending = True
        manager.perform_data_panel_update()
        qapp.processEvents()

    def find_mesh(mesh_id):
        return next(
            item
            for item in iter_tree_items(tree)
            if item.data(0, Qt.ItemDataRole.UserRole) == {"type": "mesh", "id": mesh_id}
        )

    def find_text(prefix):
        return next(item for item in iter_tree_items(tree) if item.text(0).startswith(prefix))

    try:
        rebuild()
        assert tree.hasAutoScroll()

        # 1. Collapsed Meshes group stays collapsed when its child mesh is current.
        root_item = find_mesh(root_id)
        tree.setCurrentItem(root_item)
        root_item.parent().setExpanded(False)
        rebuild()
        rebuilt_root = find_mesh(root_id)
        assert tree.currentItem() is rebuilt_root
        assert rebuilt_root.isSelected()
        assert not rebuilt_root.parent().isExpanded()
        assert tree.hasAutoScroll()

        # 2. Collapsed parent mesh stays collapsed when its child mesh is current.
        rebuilt_root.parent().setExpanded(True)
        child_item = find_mesh(child_id)
        tree.setCurrentItem(child_item)
        rebuilt_root.setExpanded(False)
        rebuild()
        rebuilt_child = find_mesh(child_id)
        assert tree.currentItem() is rebuilt_child
        assert not rebuilt_child.parent().isExpanded()
        assert rebuilt_child.parent().parent().isExpanded()

        # 3. Collapsed parcellation folder stays collapsed when a region is current.
        region_item = find_text("lh_area_0001")
        tree.setCurrentItem(region_item)
        find_text("Left Hemisphere").setExpanded(False)
        find_text("Connected Regions").setExpanded(False)
        rebuild()
        assert tree.currentItem() is find_text("lh_area_0001")
        assert not find_text("Left Hemisphere").isExpanded()
        assert not find_text("Connected Regions").isExpanded()
        assert tree.hasAutoScroll()
    finally:
        mw.close()
