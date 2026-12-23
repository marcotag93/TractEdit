# -*- coding: utf-8 -*-
"""Regression tests for native-grid rendering of oblique images."""

import numpy as np
import pytest
import vtk
from fury import window

from tests.conftest import vtk_matrix_to_numpy as _vtk_matrix_to_numpy
from tractedit_pkg.visualization.actors import (
    ResliceSliceActor,
    apply_slicer_affine,
    create_reslice_slicer_actor,
    create_slicer_actor,
)
from tractedit_pkg.visualization.coordinates import (
    camera_frame_from_affine,
    is_axis_aligned_affine,
    translate_camera_to_plane,
    volume_ras_bounds,
    world_ras_step_sizes,
)
from tractedit_pkg.visualization.scene_manager import SceneManager
from tractedit_pkg.visualization.slice_manager import SliceManager


@pytest.fixture(
    params=[
        np.array(
            [
                [0.70, 0.00, 0.00, -12.0],
                [0.00, 0.70, 0.00, -18.0],
                [0.00, 0.00, 0.70, 9.0],
                [0.00, 0.00, 0.00, 1.0],
            ]
        ),
        np.array(
            [
                [0.77, -0.16, 0.04, -33.0],
                [0.18, 0.69, -0.11, 14.0],
                [-0.02, 0.12, 1.08, 22.0],
                [0.00, 0.00, 0.00, 1.0],
            ]
        ),
        np.array(
            [
                [0.62, 0.05, -0.09, 38.0],
                [-0.08, 0.83, 0.13, -21.0],
                [0.04, -0.11, 1.16, 7.0],
                [0.00, 0.00, 0.00, 1.0],
            ]
        ),
    ],
    ids=["01-axis-aligned", "02-oblique", "03-oblique-shear"],
)
def image_affine(request) -> np.ndarray:
    return request.param


def test_native_slicer_preserves_voxels_and_uses_full_affine(image_affine):
    data = np.arange(7 * 8 * 9, dtype=np.float32).reshape(7, 8, 9)

    slicer = create_slicer_actor(data, image_affine, (0.0, float(data.max())))

    assert slicer is not None
    np.testing.assert_array_equal(slicer.resliced_array(), data)
    np.testing.assert_allclose(
        _vtk_matrix_to_numpy(slicer.GetUserMatrix()), image_affine, atol=1e-12
    )


def test_slicer_copy_shares_pipeline_and_restores_radiological_matrix(image_affine):
    data = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    base = create_slicer_actor(data, image_affine, (0.0, float(data.max())))
    copied = base.copy()

    apply_slicer_affine(copied, image_affine, radiological=True)

    assert (
        copied.GetMapper().GetInputAlgorithm()
        is base.GetMapper().GetInputAlgorithm()
    )
    radiological = np.diag([-1.0, 1.0, 1.0, 1.0]) @ image_affine
    np.testing.assert_allclose(
        _vtk_matrix_to_numpy(copied.GetUserMatrix()), radiological, atol=1e-12
    )
    np.testing.assert_allclose(
        _vtk_matrix_to_numpy(base.GetUserMatrix()), image_affine, atol=1e-12
    )


def test_axis_aligned_camera_frames_match_existing_views():
    affine = np.diag([0.7, 0.8, 1.2, 1.0])

    axial = camera_frame_from_affine(affine, 2, 1, 1, radiological=True)
    coronal = camera_frame_from_affine(affine, 1, -1, 2, radiological=True)
    sagittal = camera_frame_from_affine(affine, 0, 1, 2)
    three_d = camera_frame_from_affine(affine, 1, 1, 2)

    np.testing.assert_allclose(axial, ([0, 0, 1], [0, 1, 0]), atol=1e-12)
    np.testing.assert_allclose(coronal, ([0, -1, 0], [0, 0, 1]), atol=1e-12)
    np.testing.assert_allclose(sagittal, ([1, 0, 0], [0, 0, 1]), atol=1e-12)
    np.testing.assert_allclose(three_d, ([0, 1, 0], [0, 0, 1]), atol=1e-12)


def test_oblique_camera_frame_is_orthonormal_and_plane_aligned(image_affine):
    direction, view_up = camera_frame_from_affine(
        image_affine, 2, 1, 1, radiological=True
    )
    displayed_affine = np.diag([-1.0, 1.0, 1.0, 1.0]) @ image_affine
    expected_normal = np.cross(displayed_affine[:3, 0], displayed_affine[:3, 1])
    if np.dot(expected_normal, displayed_affine[:3, 2]) < 0:
        expected_normal *= -1
    expected_normal /= np.linalg.norm(expected_normal)

    np.testing.assert_allclose(direction, expected_normal, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(direction), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(view_up), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.dot(direction, view_up), 0.0, atol=1e-12)


def test_camera_translation_preserves_pan_zoom_and_distance():
    position = np.array([7.0, -5.0, 40.0])
    focal_point = np.array([4.0, 2.0, 3.0])
    plane_point = np.array([11.0, 13.0, 17.0])
    normal = np.array([0.2, -0.3, 0.9])
    normal /= np.linalg.norm(normal)

    new_position, new_focal = translate_camera_to_plane(
        position, focal_point, plane_point, normal
    )

    np.testing.assert_allclose(new_position - new_focal, position - focal_point)
    np.testing.assert_allclose(
        np.dot(plane_point - new_focal, normal), 0.0, atol=1e-12
    )
    shift = new_focal - focal_point
    np.testing.assert_allclose(
        shift, normal * np.dot(plane_point - focal_point, normal)
    )


@pytest.mark.parametrize(
    ("affine", "kwargs"),
    [
        (np.eye(3), {}),
        (np.full((4, 4), np.nan), {}),
        (np.eye(4), {"slice_axis": 3}),
        (np.eye(4), {"view_up_axis": 3}),
        (np.eye(4), {"slice_axis": 1, "view_up_axis": 1}),
        (np.eye(4), {"view_sign": 0}),
        (np.diag([1.0, 1.0, 0.0, 1.0]), {}),
    ],
)
def test_camera_frame_rejects_invalid_geometry(affine, kwargs):
    parameters = {
        "slice_axis": 2,
        "view_sign": 1,
        "view_up_axis": 1,
        **kwargs,
    }
    with pytest.raises(ValueError):
        camera_frame_from_affine(affine, **parameters)


def test_slicer_affine_rejects_invalid_matrix():
    data = np.zeros((2, 2, 2), dtype=np.float32)
    slicer = create_slicer_actor(data, np.eye(4), (0.0, 1.0))

    with pytest.raises(ValueError):
        apply_slicer_affine(slicer, np.eye(3))
    assert create_slicer_actor(data, np.eye(3), (0.0, 1.0)) is None


def test_camera_translation_rejects_zero_normal():
    with pytest.raises(ValueError):
        translate_camera_to_plane(np.ones(3), np.zeros(3), np.ones(3), np.zeros(3))


def test_scene_manager_camera_follows_oblique_slice_without_losing_state():
    data = np.arange(7 * 8 * 9, dtype=np.float32).reshape(7, 8, 9)
    affine = np.array(
        [
            [0.77, -0.16, 0.04, -33.0],
            [0.18, 0.69, -0.11, 14.0],
            [-0.02, 0.12, 1.08, 22.0],
            [0.00, 0.00, 0.00, 1.00],
        ]
    )
    slicer = create_slicer_actor(
        data, affine, (0.0, float(data.max())), radiological=True
    )
    slicer.display_extent(0, 6, 0, 7, 3, 3)
    scene = window.Scene()
    scene.add(slicer)
    panel = type("Panel", (), {})()
    panel.main_window = type("MainWindow", (), {"anatomical_image_affine": affine})()
    panel.axial_scene = scene
    panel.coronal_scene = window.Scene()
    panel.sagittal_scene = window.Scene()
    panel.axial_slice_actor = slicer
    panel.axial_slice_actor_2d = slicer
    panel.coronal_slice_actor = None
    panel.coronal_slice_actor_2d = None
    panel.sagittal_slice_actor = None
    panel.sagittal_slice_actor_2d = None
    manager = SceneManager(panel)

    manager.update_axial_camera(reset_zoom_pan=True)

    camera = scene.GetActiveCamera()
    expected_direction, expected_up = camera_frame_from_affine(
        affine, 2, 1, 1, radiological=True
    )
    position = np.asarray(camera.GetPosition())
    focal = np.asarray(camera.GetFocalPoint())
    np.testing.assert_allclose(
        (position - focal) / camera.GetDistance(), expected_direction
    )
    np.testing.assert_allclose(camera.GetViewUp(), expected_up)

    in_plane_pan = expected_up * 2.5
    camera.SetPosition(*(position + in_plane_pan))
    camera.SetFocalPoint(*(focal + in_plane_pan))
    camera.SetParallelScale(17.25)
    old_position = np.asarray(camera.GetPosition())
    old_focal = np.asarray(camera.GetFocalPoint())
    old_distance = camera.GetDistance()
    slicer.display_extent(0, 6, 0, 7, 5, 5)

    manager.update_axial_camera(reset_zoom_pan=False)

    new_position = np.asarray(camera.GetPosition())
    new_focal = np.asarray(camera.GetFocalPoint())
    np.testing.assert_allclose(new_position - new_focal, old_position - old_focal)
    np.testing.assert_allclose(camera.GetDistance(), old_distance)
    np.testing.assert_allclose(camera.GetParallelScale(), 17.25)
    np.testing.assert_allclose(
        np.dot(np.asarray(slicer.GetCenter()) - new_focal, expected_direction),
        0.0,
        atol=1e-6,
    )


def test_initialize_3d_camera_aligns_with_scanner_ras(image_affine):
    data = np.arange(7 * 8 * 9, dtype=np.float32).reshape(7, 8, 9)
    axial = create_slicer_actor(data, image_affine, (0.0, float(data.max())))
    coronal = axial.copy()
    sagittal = axial.copy()
    apply_slicer_affine(coronal, image_affine)
    apply_slicer_affine(sagittal, image_affine)
    axial.display_extent(0, 6, 0, 7, 4, 4)
    coronal.display_extent(0, 6, 4, 4, 0, 8)
    sagittal.display_extent(3, 3, 0, 7, 0, 8)

    scene = window.Scene()
    scene.add(axial)
    scene.add(coronal)
    scene.add(sagittal)
    panel = type("Panel", (), {})()
    panel.scene = scene
    panel.coronal_slice_actor = coronal
    panel.main_window = type("MainWindow", (), {"anatomical_image_affine": image_affine})()

    SliceManager(panel).initialize_3d_camera()

    camera = scene.GetActiveCamera()
    position = np.asarray(camera.GetPosition(), dtype=np.float64)
    focal = np.asarray(camera.GetFocalPoint(), dtype=np.float64)
    bounds = coronal.GetBounds()
    expected_distance = max(abs(bounds[1] - bounds[0]), abs(bounds[5] - bounds[4])) * 2.0

    np.testing.assert_allclose(camera.GetViewUp(), (0.0, 0.0, 1.0), atol=1e-12)
    np.testing.assert_allclose(
        (position - focal) / camera.GetDistance(), (0.0, 1.0, 0.0), atol=1e-12
    )
    np.testing.assert_allclose(camera.GetDistance(), expected_distance, atol=1e-9)


def test_initialize_3d_camera_handles_zero_extent_coronal_slice():
    data = np.ones((1, 5, 1), dtype=np.float32)
    affine = np.eye(4)
    coronal = create_slicer_actor(data, affine, (0.0, 1.0))
    coronal.display_extent(0, 0, 2, 2, 0, 0)

    scene = window.Scene()
    scene.add(coronal)
    panel = type("Panel", (), {})()
    panel.scene = scene
    panel.coronal_slice_actor = coronal
    panel.main_window = type("MainWindow", (), {"anatomical_image_affine": affine})()

    SliceManager(panel).initialize_3d_camera()

    camera = scene.GetActiveCamera()
    assert camera.GetDistance() > 0.0
    assert np.all(np.isfinite(camera.GetPosition()))
    np.testing.assert_allclose(camera.GetViewUp(), (0.0, 0.0, 1.0), atol=1e-12)


def test_axis_aligned_detection_ras_bounds_and_steps():
    diag = np.diag([0.5, 0.75, 1.25, 1.0])
    diag[:3, 3] = (-10.0, 20.0, -5.0)
    assert is_axis_aligned_affine(diag)
    assert not is_axis_aligned_affine(np.diag([-0.5, 0.75, 1.25, 1.0]))
    oblique = diag.copy()
    oblique[1, 2] = 0.2
    oblique[2, 1] = -0.2
    assert not is_axis_aligned_affine(oblique)
    assert not is_axis_aligned_affine(np.full((4, 4), np.nan))

    lo, hi = volume_ras_bounds((5, 7, 9), diag, half_voxel=False)
    np.testing.assert_allclose(lo, (-10.0, 20.0, -5.0))
    np.testing.assert_allclose(hi, (-8.0, 24.5, 5.0))
    lo_h, hi_h = volume_ras_bounds((5, 7, 9), diag, half_voxel=True)
    np.testing.assert_allclose(lo_h, (-10.25, 19.625, -5.625))
    np.testing.assert_allclose(hi_h, (-7.75, 24.875, 5.625))
    np.testing.assert_allclose(world_ras_step_sizes(diag), (0.5, 0.75, 1.25))


def test_reslice_slicer_shares_pipeline_and_clips_3d_bounds(image_affine):
    data = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    base = create_reslice_slicer_actor(data, image_affine, (0.0, float(data.max())))
    assert isinstance(base, ResliceSliceActor)
    copied = base.copy()
    apply_slicer_affine(copied, image_affine, radiological=True)

    assert copied.GetMapper().GetInputAlgorithm() is base.GetMapper().GetInputAlgorithm()
    assert base.GetMapper().GetNumberOfThreads() == 1
    assert copied.GetMapper().GetNumberOfThreads() == 1
    assert base.GetMapper().GetResampleToScreenPixels() == 1
    assert copied.GetMapper().GetResampleToScreenPixels() == 1
    assert base.GetMapper().GetAutoAdjustImageQuality() == 0
    assert base.GetMapper().GetImageSampleFactor() == 1
    base.set_interactive_quality(True)
    assert base.GetMapper().GetAutoAdjustImageQuality() == 1
    assert base.GetMapper().GetImageSampleFactor() == 2
    base.set_interactive_quality(False)
    assert base.GetMapper().GetAutoAdjustImageQuality() == 0
    assert base.GetMapper().GetImageSampleFactor() == 1
    assert base.GetMapper().GetBackground() == 0
    np.testing.assert_array_equal(base.resliced_array(), data)
    np.testing.assert_allclose(
        _vtk_matrix_to_numpy(base.GetUserMatrix()), image_affine, atol=1e-12
    )
    np.testing.assert_allclose(
        _vtk_matrix_to_numpy(copied.GetUserMatrix()),
        np.diag([-1.0, 1.0, 1.0, 1.0]) @ image_affine,
        atol=1e-12,
    )

    lo, hi = volume_ras_bounds(data.shape, image_affine, half_voxel=True)
    base.set_clipping_bounds(lo, hi)
    assert base.GetMapper().GetBackground() == 1
    assert base.GetMapper().GetClippingPlanes().GetNumberOfItems() == 6
    base.SetInterpolate(True)
    assert base.GetInterpolate()


def test_world_ras_mode_reslices_oblique_and_keeps_axis_aligned_native(image_affine):
    from unittest.mock import Mock
    from tractedit_pkg.visualization.vtk_panel import VTKPanel

    data = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    panel = VTKPanel.__new__(VTKPanel)
    panel.main_window = type(
        "MainWindow",
        (),
        {
            "anatomical_image_data": data,
            "anatomical_image_affine": image_affine,
            "anatomical_mmap_image": None,
            "image_opacity": 1.0,
            "image_is_visible": True,
            "roi_layers": {},
        },
    )()
    panel.scene = window.Scene()
    for view in ("axial", "coronal", "sagittal"):
        setattr(panel, f"{view}_scene", window.Scene())
        setattr(panel, f"{view}_overlay_renderer", window.Scene())
        setattr(panel, f"{view}_slice_actor", None)
        setattr(panel, f"{view}_slice_actor_2d", None)
        setattr(panel, f"{view}_crosshair_actor", None)
    panel.current_slice_indices = dict.fromkeys("xyz")
    panel.image_extents = dict.fromkeys("xyz")
    panel.mmap_image_extents = dict.fromkeys("xyz")
    panel.roi_slice_actors = {}
    panel.scale_bar_manager = Mock()
    panel._clear_crosshairs = lambda: None
    panel._create_or_update_crosshairs = lambda: None
    panel._render_all = lambda: None
    panel.update_status = lambda *_args, **_kwargs: None
    panel.scene_manager = SceneManager(panel)

    panel.update_anatomical_slices()

    if is_axis_aligned_affine(image_affine):
        assert not panel.slice_manager.is_reslice_active()
        assert not isinstance(panel.axial_slice_actor, ResliceSliceActor)
        assert not panel.slice_manager.linear
    else:
        assert panel.slice_manager.is_reslice_active()
        assert isinstance(panel.axial_slice_actor, ResliceSliceActor)
        assert panel.axial_slice_actor.GetMapper().GetBackground() == 0
        assert panel.slice_manager.linear
        assert panel.axial_slice_actor.GetInterpolate()
        for view in ("axial", "coronal", "sagittal"):
            mapper = getattr(panel, f"{view}_slice_actor_2d").GetMapper()
            assert mapper.GetResampleToScreenPixels() == 1
            assert mapper.GetAutoAdjustImageQuality() == 0
            assert mapper.GetImageSampleFactor() == 1
        np.testing.assert_allclose(
            panel.sagittal_scene.GetActiveCamera().GetViewUp(),
            (0.0, 0.0, 1.0),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            panel.axial_scene.GetActiveCamera().GetViewUp(),
            (0.0, 1.0, 0.0),
            atol=1e-12,
        )
        panel.slice_manager.set_world_ras_slices(False)
        assert not panel.slice_manager.is_reslice_active()
        assert not panel.slice_manager.linear
        expected_dir, expected_up = camera_frame_from_affine(
            image_affine, 0, 1, 2, radiological=False
        )
        np.testing.assert_allclose(
            panel.sagittal_scene.GetActiveCamera().GetViewUp(),
            expected_up,
            atol=1e-12,
        )
        # Moving in Native mode must not jump back to a stale RAS point when re-enabling World RAS.
        panel.set_slice_indices(x=1, y=2, z=5)
        expected_ras = (image_affine @ np.array([1.0, 2.0, 5.0, 1.0]))[:3]
        panel.slice_manager.set_world_ras_slices(True)
        assert panel.slice_manager.is_reslice_active()
        assert panel.slice_manager.linear
        np.testing.assert_allclose(
            panel.slice_manager.current_ras_point, expected_ras, atol=1e-6
        )
        # Explicit user interpolation choice survives Slice Alignment toggles.
        panel.slice_manager.set_interpolation(False)
        assert not panel.slice_manager.linear
        panel.slice_manager.set_world_ras_slices(False)
        panel.slice_manager.set_world_ras_slices(True)
        assert not panel.slice_manager.linear

        # Switching Slice Alignment preserves 3D camera pose and 2D zoom/pan.
        cam_3d = panel.scene.GetActiveCamera()
        cam_3d.SetPosition(12.0, -45.0, 33.0)
        cam_3d.SetFocalPoint(1.0, 2.0, 3.0)
        cam_3d.SetViewUp(0.0, 0.0, 1.0)
        saved_3d = (cam_3d.GetPosition(), cam_3d.GetFocalPoint(), cam_3d.GetViewUp())
        cam_ax = panel.axial_scene.GetActiveCamera()
        cam_ax.SetParallelScale(27.5)
        panel.slice_manager.set_world_ras_slices(False)
        np.testing.assert_allclose(cam_3d.GetPosition(), saved_3d[0], atol=1e-9)
        np.testing.assert_allclose(cam_3d.GetFocalPoint(), saved_3d[1], atol=1e-9)
        np.testing.assert_allclose(cam_ax.GetParallelScale(), 27.5, atol=1e-9)
        panel.slice_manager.set_world_ras_slices(True)
        np.testing.assert_allclose(cam_3d.GetPosition(), saved_3d[0], atol=1e-9)
        np.testing.assert_allclose(cam_ax.GetParallelScale(), 27.5, atol=1e-9)


def test_world_ras_move_slice_stays_inside_oblique_volume():
    from unittest.mock import Mock
    from tractedit_pkg.visualization.vtk_panel import VTKPanel

    angle = np.deg2rad(30.0)
    affine = np.array(
        [
            [1.0, 0.0, 0.0, -5.0],
            [0.0, np.cos(angle), -np.sin(angle), -5.0],
            [0.0, np.sin(angle), np.cos(angle), -5.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    inv_affine = np.linalg.inv(affine)
    data = np.ones((11, 11, 11), dtype=np.float32)

    panel = VTKPanel.__new__(VTKPanel)
    panel.main_window = type(
        "MainWindow",
        (),
        {
            "anatomical_image_data": data,
            "anatomical_image_affine": affine,
            "anatomical_mmap_image": None,
            "image_opacity": 1.0,
            "image_is_visible": True,
            "roi_layers": {},
        },
    )()
    panel.scene = window.Scene()
    for view in ("axial", "coronal", "sagittal"):
        setattr(panel, f"{view}_scene", window.Scene())
        setattr(panel, f"{view}_overlay_renderer", window.Scene())
        setattr(panel, f"{view}_slice_actor", None)
        setattr(panel, f"{view}_slice_actor_2d", None)
        setattr(panel, f"{view}_crosshair_actor", None)
    panel.current_slice_indices = dict.fromkeys("xyz")
    panel.image_extents = dict.fromkeys("xyz")
    panel.mmap_image_extents = dict.fromkeys("xyz")
    panel.roi_slice_actors = {}
    panel.scale_bar_manager = Mock()
    panel._clear_crosshairs = lambda: None
    panel._create_or_update_crosshairs = lambda: None
    panel._render_all = lambda: None
    panel.update_status = lambda *_args, **_kwargs: None
    panel.scene_manager = SceneManager(panel)

    panel.update_anatomical_slices()
    # Start near an anterior corner where the AABB extends far past the oblique box.
    corner_ras = (affine @ np.array([5.0, 10.0, 5.0, 1.0]))[:3]
    panel.set_slices_from_ras(corner_ras)
    for _ in range(30):
        panel.move_slice("z", 1)
    vox = (inv_affine @ np.append(panel.slice_manager.current_ras_point, 1.0))[:3]
    assert np.all((vox >= -1e-6) & (vox <= 10.0 + 1e-6))


def test_oblique_roi_over_axis_aligned_anatomy_uses_coplanar_reslice():
    from unittest.mock import Mock
    from tractedit_pkg.visualization.vtk_panel import VTKPanel

    anat_affine = np.eye(4, dtype=np.float64)
    angle = np.deg2rad(25.0)
    roi_affine = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, np.cos(angle), -np.sin(angle), 0.0],
            [0.0, np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    data = np.ones((9, 9, 9), dtype=np.float32)
    roi = np.zeros((9, 9, 9), dtype=np.uint8)
    roi[3:6, 3:6, 3:6] = 1

    panel = VTKPanel.__new__(VTKPanel)
    panel.main_window = type(
        "MainWindow",
        (),
        {
            "anatomical_image_data": data,
            "anatomical_image_affine": anat_affine,
            "anatomical_mmap_image": None,
            "image_opacity": 1.0,
            "image_is_visible": True,
            "roi_layers": {
                "oblique_roi": {
                    "data": roi,
                    "affine": roi_affine,
                    "inv_affine": np.linalg.inv(roi_affine),
                    "T_main_to_roi": np.linalg.inv(roi_affine) @ anat_affine,
                    "color": (1.0, 0.0, 0.0),
                }
            },
            "roi_opacities": {"oblique_roi": 0.5},
            "roi_visibility": {"oblique_roi": True},
        },
    )()
    panel.scene = window.Scene()
    for view in ("axial", "coronal", "sagittal"):
        setattr(panel, f"{view}_scene", window.Scene())
        setattr(panel, f"{view}_overlay_renderer", window.Scene())
        setattr(panel, f"{view}_slice_actor", None)
        setattr(panel, f"{view}_slice_actor_2d", None)
        setattr(panel, f"{view}_crosshair_actor", None)
    panel.current_slice_indices = dict.fromkeys("xyz")
    panel.image_extents = dict.fromkeys("xyz")
    panel.mmap_image_extents = dict.fromkeys("xyz")
    panel.roi_slice_actors = {}
    panel.sphere_params_per_roi = {}
    panel.rectangle_params_per_roi = {}
    panel.scale_bar_manager = Mock()
    panel._clear_crosshairs = lambda: None
    panel._create_or_update_crosshairs = lambda: None
    panel._render_all = lambda: None
    panel.update_status = lambda *_args, **_kwargs: None
    panel.scene_manager = SceneManager(panel)

    panel.update_anatomical_slices()
    assert not panel.slice_manager.is_reslice_active()
    panel.add_roi_layer("oblique_roi", roi, roi_affine, render=False)
    roi_ax = panel.roi_slice_actors["oblique_roi"]["axial_2d"]
    assert isinstance(roi_ax, ResliceSliceActor)
    mapper = roi_ax.GetMapper()
    assert mapper.GetResampleToScreenPixels() == 1
    assert mapper.GetAutoAdjustImageQuality() == 0
    assert mapper.GetImageSampleFactor() == 1

    panel.set_slice_indices(z=6)
    np.testing.assert_allclose(roi_ax._slice_plane.GetOrigin()[2], 6.0, atol=1e-6)


def test_world_slab_rasterizer_matches_exact_anisotropic_tilted_voxels():
    from tractedit_pkg.visualization.drawing.rasterizer import (
        _fill_world_polygon,
        _world_rectangle_geometry,
        _world_slab_half_thickness,
    )

    angle = np.deg2rad(30.0)
    rot = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(angle), -np.sin(angle)],
            [0.0, np.sin(angle), np.cos(angle)],
        ]
    )
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rot @ np.diag([1.0, 1.0, 5.0])
    affine[:3, 3] = [-10.0, -10.0, -25.0]
    inv_affine = np.linalg.inv(affine)
    shape = (21, 21, 13)

    center_ras = (affine @ np.array([10.0, 10.0, 6.0, 1.0]))[:3]
    start = center_ras + np.array([-4.0, -4.0, 0.0])
    end = center_ras + np.array([4.0, 4.0, 0.0])

    geom = _world_rectangle_geometry(start, end, affine, inv_affine, shape, "axial")
    assert geom is not None
    w_min, w_max, corners, voxels = geom
    assert corners.shape == (4, 3)
    expected_half = _world_slab_half_thickness(affine, 2)
    np.testing.assert_allclose(w_max[2] - w_min[2], 2.0 * expected_half, atol=1e-9)

    # Brute-force reference over the full 3D grid must match sparse O(L^2) result identically.
    grid = np.indices(shape).reshape(3, -1).T
    world = grid @ affine[:3, :3].T + affine[:3, 3]
    expected_mask = np.all(
        (world >= w_min - 1e-12) & (world <= w_max + 1e-12), axis=1
    )
    expected_voxels = set(map(tuple, grid[expected_mask]))
    actual_voxels = set(map(tuple, voxels))
    assert actual_voxels == expected_voxels
    assert len(actual_voxels) > 20

    # Auto-fill world polygon must also fill the same slab without holes.
    roi_data = np.zeros(shape, dtype=np.uint8)
    poly_world = np.array(
        [
            [start[0], start[1], center_ras[2]],
            [end[0], start[1], center_ras[2]],
            [end[0], end[1], center_ras[2]],
            [start[0], end[1], center_ras[2]],
        ]
    )
    poly_vox = (inv_affine @ np.column_stack([poly_world, np.ones(4)]).T).T[:, :3]
    assert _fill_world_polygon(roi_data, poly_world, poly_vox, affine, shape, "axial")
    assert int(np.count_nonzero(roi_data)) > 20


def test_html_export_reslices_world_ras_when_active():
    from types import SimpleNamespace
    from tractedit_pkg.visualization import html_export

    angle = np.deg2rad(20.0)
    affine = np.array(
        [
            [1.0, 0.0, 0.0, -5.0],
            [0.0, np.cos(angle), -np.sin(angle), -5.0],
            [0.0, np.sin(angle), np.cos(angle), -5.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    data = np.arange(7 * 8 * 9, dtype=np.float32).reshape(7, 8, 9)
    ras_point = (affine @ np.array([3.0, 4.0, 4.0, 1.0]))[:3]
    slice_mgr = SimpleNamespace(
        is_reslice_active=lambda: True,
        current_ras_point=ras_point,
        linear=True,
    )
    mw = SimpleNamespace(
        anatomical_image_data=data,
        anatomical_image_affine=affine,
        vtk_panel=SimpleNamespace(
            current_slice_indices={"x": 3, "y": 4, "z": 4},
            slice_manager=slice_mgr,
        ),
    )

    slices, positions = html_export._capture_slice_images(
        mw, {"image_quality": 90, "max_slice_size": 128}
    )
    assert set(slices) == {"axial", "coronal", "sagittal"}
    # Axial quad corners must lie strictly on world-RAS Z == ras_point[2].
    ax_corners = np.asarray(positions["axial"]["corners"])
    np.testing.assert_allclose(ax_corners[:, 2], ras_point[2], atol=1e-9)
    co_corners = np.asarray(positions["coronal"]["corners"])
    np.testing.assert_allclose(co_corners[:, 1], ras_point[1], atol=1e-9)
    sa_corners = np.asarray(positions["sagittal"]["corners"])
    np.testing.assert_allclose(sa_corners[:, 0], ras_point[0], atol=1e-9)
