# -*- coding: utf-8 -*-
"""Integration tests for shared native-grid anatomical slicers."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import vtk
from fury import window

from tests.conftest import vtk_matrix_to_numpy as _vtk_matrix_to_numpy
from tractedit_pkg.visualization.vtk_panel import VTKPanel
from tractedit_pkg.visualization.scale_bar import ScaleBarManager


def test_anatomical_views_share_pipeline_and_keep_oblique_affine():
    data = np.arange(7 * 8 * 9, dtype=np.float32).reshape(7, 8, 9)
    affine = np.array(
        [
            [0.77, -0.16, 0.04, -33.0],
            [0.18, 0.69, -0.11, 14.0],
            [-0.02, 0.12, 1.08, 22.0],
            [0.00, 0.00, 0.00, 1.00],
        ]
    )
    panel = VTKPanel.__new__(VTKPanel)
    panel.main_window = SimpleNamespace(
        anatomical_image_data=data,
        anatomical_image_affine=affine,
        anatomical_mmap_image=None,
        image_opacity=0.35,
    )
    panel.scene = window.Scene()
    panel.axial_scene = window.Scene()
    panel.coronal_scene = window.Scene()
    panel.sagittal_scene = window.Scene()
    panel.axial_overlay_renderer = window.Scene()
    panel.coronal_overlay_renderer = window.Scene()
    panel.sagittal_overlay_renderer = window.Scene()
    panel.current_slice_indices = {"x": None, "y": None, "z": None}
    panel.image_extents = {"x": None, "y": None, "z": None}
    panel.mmap_image_extents = {"x": None, "y": None, "z": None}
    panel.roi_slice_actors = {}
    panel.scale_bar_manager = Mock()
    panel.clear_anatomical_slices = lambda reset_state=False: None
    panel._create_or_update_crosshairs = lambda: None
    panel._setup_ortho_cameras = lambda: None
    panel._initialize_3d_camera = lambda: None
    panel._render_all = lambda: None
    panel.update_status = lambda *_args, **_kwargs: None

    panel.update_anatomical_slices()

    slicers = (
        panel.axial_slice_actor,
        panel.coronal_slice_actor,
        panel.sagittal_slice_actor,
        panel.axial_slice_actor_2d,
        panel.coronal_slice_actor_2d,
        panel.sagittal_slice_actor_2d,
    )
    algorithms = [slicer.GetMapper().GetInputAlgorithm() for slicer in slicers]
    assert all(algorithm is algorithms[0] for algorithm in algorithms[1:])
    assert all(slicer.GetMapper().GetNumberOfThreads() == 1 for slicer in slicers)
    np.testing.assert_array_equal(panel.axial_slice_actor.resliced_array(), data)

    mirror_x = np.diag([-1.0, 1.0, 1.0, 1.0])
    for slicer in (
        panel.axial_slice_actor,
        panel.coronal_slice_actor,
        panel.sagittal_slice_actor,
        panel.sagittal_slice_actor_2d,
    ):
        np.testing.assert_allclose(_vtk_matrix_to_numpy(slicer.GetUserMatrix()), affine)
    for slicer in (panel.axial_slice_actor_2d, panel.coronal_slice_actor_2d):
        np.testing.assert_allclose(
            _vtk_matrix_to_numpy(slicer.GetUserMatrix()), mirror_x @ affine
        )
        np.testing.assert_allclose(slicer.GetScale(), (1.0, 1.0, 1.0))

    for slicer in (
        panel.axial_slice_actor,
        panel.coronal_slice_actor,
        panel.sagittal_slice_actor,
    ):
        assert slicer.GetProperty().GetOpacity() == 0.35
    for slicer in (
        panel.axial_slice_actor_2d,
        panel.coronal_slice_actor_2d,
        panel.sagittal_slice_actor_2d,
    ):
        assert slicer.GetProperty().GetOpacity() == 1.0

    display = panel.slice_manager
    display.set_window_preset("Min/Max")
    for slicer in slicers:
        assert slicer.GetInput().GetNumberOfScalarComponents() == 1
        assert slicer.GetProperty().GetColorWindow() == data.max() - data.min()
        assert slicer.GetProperty().GetColorLevel() == (data.max() + data.min()) / 2
    display.linear = True
    display.set_window_preset("FA 0–1")
    for slicer in slicers:
        assert slicer.GetInterpolate()
        assert slicer.GetProperty().GetColorWindow() == 1
        assert slicer.GetProperty().GetColorLevel() == 0.5
    display.show_planes["coronal"] = False
    display.set_anatomical_slice_visibility(False)
    display.set_anatomical_slice_visibility(True)
    assert not panel.coronal_slice_actor.GetVisibility()
    assert panel.coronal_slice_actor_2d.GetVisibility()
    assert panel.axial_slice_actor.GetVisibility()


def test_scale_bar_tracks_physical_length_on_resize_and_clamp():
    windows = [vtk.vtkRenderWindow() for _ in range(3)]
    scenes = [vtk.vtkRenderer() for _ in windows]
    for window_, scene in zip(windows, scenes):
        window_.SetSize(400, 200)
        window_.AddRenderer(scene)
    cameras = [scene.GetActiveCamera() for scene in scenes]
    manager = ScaleBarManager()
    manager.initialize(*scenes, *cameras)
    try:
        cameras[0].SetParallelScale(10000)
        bar = manager._scale_bars["axial"]
        for height in (200, 400):
            windows[0].SetSize(400, height)
            x1 = bar._line_source.GetPoint1()[0]
            x2 = bar._line_source.GetPoint2()[0]
            assert bar._text_actor.GetInput() == f"{(x2 - x1) * 20000 / height:g} mm"
    finally:
        manager.clear()


def test_clear_anatomical_slices_resets_navigation_picker_and_affine_cache():
    from tractedit_pkg.visualization.slice_manager import SliceManager

    panel = SimpleNamespace(
        scene=None,
        axial_scene=None,
        coronal_scene=None,
        sagittal_scene=None,
        scale_bar_manager=Mock(),
        _clear_crosshairs=Mock(),
        _remove_slice_from_stacks=Mock(),
        _render_all=Mock(),
        current_slice_indices={"x": 0, "y": 0, "z": 0},
        image_shape_vox=(4, 4, 4),
        image_extents={"x": (0, 3), "y": (0, 3), "z": (0, 3)},
        mmap_image_shape=None,
        mmap_image_extents={"x": None, "y": None, "z": None},
    )
    manager = SliceManager(panel)
    old_picker = manager._navigation_picker
    manager._affine_key = b"cached"
    manager._inverse_affine = np.eye(4)
    manager._intensity_stats_cache = (np.zeros((2, 2, 2)), (0.0, 1.0), (0.0, 1.0))

    manager.clear_anatomical_slices(reset_state=True)

    assert manager._navigation_picker is not old_picker
    assert manager._affine_key is None
    assert manager._inverse_affine is None
    assert manager._intensity_stats_cache is None


def test_compute_scalar_intensity_ranges_matches_naive_across_layouts():
    from tractedit_pkg.image_volume import compute_scalar_intensity_ranges

    def _naive(arr):
        finite = arr[np.isfinite(arr)]
        if finite.size > 0:
            img_min, img_max = map(float, np.percentile(finite, (5, 99)))
            img_max = img_max + (img_max - img_min) / 5.0
        else:
            img_min, img_max = 0.0, 1.0
        value_range = (
            (img_min - 1.0, img_max + 1.0)
            if img_max <= img_min
            else (float(img_min), float(img_max))
        )
        full_range = (
            (float(finite.min()), float(finite.max()))
            if finite.size > 0 and finite.min() < finite.max()
            else value_range
        )
        return value_range, full_range

    rng = np.random.default_rng(7)
    base = rng.normal(loc=100.0, scale=25.0, size=(8, 9, 10)).astype(np.float32)
    mixed = base.copy()
    mixed[0, 0, 0] = np.nan
    mixed[1, 2, 3] = np.inf
    mixed[2, 3, 4] = -np.inf

    cases = [
        np.asfortranarray(base),
        np.ascontiguousarray(base),
        base[::2, ::2, :],
        np.full((4, 4, 4), 5.0, dtype=np.float32),
        np.empty((0, 4, 4), dtype=np.float32),
        np.full((3, 3, 3), np.nan, dtype=np.float32),
        np.asfortranarray(mixed),
    ]
    for arr in cases:
        assert compute_scalar_intensity_ranges(arr) == _naive(arr)


def test_update_anatomical_slices_zero_copy_fortran_and_uses_seeded_stats_cache(
    monkeypatch,
):
    from tractedit_pkg import image_volume

    data = np.asfortranarray(
        np.arange(7 * 8 * 9, dtype=np.float32).reshape(7, 8, 9)
    )
    affine = np.array(
        [
            [0.77, -0.16, 0.04, -33.0],
            [0.18, 0.69, -0.11, 14.0],
            [-0.02, 0.12, 1.08, 22.0],
            [0.00, 0.00, 0.00, 1.00],
        ]
    )
    seeded = image_volume.compute_scalar_intensity_ranges(data)

    panel = VTKPanel.__new__(VTKPanel)
    panel.main_window = SimpleNamespace(
        anatomical_image_data=data,
        anatomical_image_affine=affine,
        anatomical_mmap_image=None,
        image_opacity=0.5,
        image_is_visible=True,
        roi_layers={},
    )
    panel.scene = window.Scene()
    panel.axial_scene = window.Scene()
    panel.coronal_scene = window.Scene()
    panel.sagittal_scene = window.Scene()
    panel.axial_overlay_renderer = window.Scene()
    panel.coronal_overlay_renderer = window.Scene()
    panel.sagittal_overlay_renderer = window.Scene()
    panel.current_slice_indices = {"x": None, "y": None, "z": None}
    panel.image_extents = {"x": None, "y": None, "z": None}
    panel.mmap_image_extents = {"x": None, "y": None, "z": None}
    panel.roi_slice_actors = {}
    panel.scale_bar_manager = Mock()
    panel.clear_anatomical_slices = lambda reset_state=False: (
        panel.slice_manager.clear_anatomical_slices(reset_state=reset_state)
    )
    panel._create_or_update_crosshairs = lambda: None
    panel._setup_ortho_cameras = lambda: None
    panel._initialize_3d_camera = lambda: None
    panel._render_all = lambda: None
    panel.update_status = lambda *_args, **_kwargs: None
    panel._remove_slice_from_stacks = lambda *_args, **_kwargs: None
    panel.scene_manager = SimpleNamespace(
        reorient_ortho_cameras=lambda: None,
        clear_crosshairs=lambda: None,
        update_axial_camera=lambda *_args, **_kwargs: None,
        update_coronal_camera=lambda *_args, **_kwargs: None,
        update_sagittal_camera=lambda *_args, **_kwargs: None,
    )

    display = panel.slice_manager
    display.seed_intensity_stats(data, seeded)

    calls = 0

    def _fail_if_called(_arr):
        nonlocal calls
        calls += 1
        raise AssertionError("Expected seeded intensity range cache hit")

    monkeypatch.setattr(
        image_volume, "compute_scalar_intensity_ranges", _fail_if_called
    )

    panel.update_anatomical_slices()
    assert calls == 0
    assert np.shares_memory(panel.axial_slice_actor.resliced_array(), data)
    np.testing.assert_array_equal(panel.axial_slice_actor.resliced_array(), data)
    assert display.intensity_ranges["Auto"] == seeded[0]
    assert display.intensity_ranges["Min/Max"] == seeded[1]

    display.set_world_ras_slices(False)
    display.set_world_ras_slices(True)
    assert calls == 0
    assert np.shares_memory(panel.axial_slice_actor.resliced_array(), data)


def test_anatomical_loader_thread_precomputes_intensity_ranges(tmp_path):
    import nibabel as nib
    from tractedit_pkg.file_io.anatomical import AnatomicalImageLoaderThread
    from tractedit_pkg.image_volume import compute_scalar_intensity_ranges

    scalar_path = tmp_path / "scalar.nii.gz"
    scalar_arr = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    nib.save(nib.Nifti1Image(scalar_arr, np.eye(4)), str(scalar_path))

    results = []
    loader = AnatomicalImageLoaderThread(str(scalar_path))
    loader.finished.connect(results.append)
    loader.run()
    assert len(results) == 1
    assert results[0]["intensity_ranges"] == compute_scalar_intensity_ranges(
        results[0]["data"]
    )

    rgb_path = tmp_path / "rgb.nii.gz"
    rgb_arr = np.zeros((4, 5, 6, 3), dtype=np.uint8)
    nib.save(nib.Nifti1Image(rgb_arr, np.eye(4)), str(rgb_path))

    rgb_results = []
    rgb_loader = AnatomicalImageLoaderThread(str(rgb_path), rgb=True)
    rgb_loader.finished.connect(rgb_results.append)
    rgb_loader.run()
    assert len(rgb_results) == 1
    assert rgb_results[0]["intensity_ranges"] is None
