from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import vtk

from tractedit_pkg import streamline_maps


@pytest.mark.parametrize("packed", [True, False])
def test_streamline_orientation_modes_color_same_geometry(packed):
    from vtk.util.numpy_support import vtk_to_numpy

    from tractedit_pkg.utils import ColorMode
    from tractedit_pkg.visualization.streamlines import StreamlinesManager

    lines = [
        np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=np.float32),
        np.array([[2, 0, 0], [2, 0, 1], [2, 0, 0]], dtype=np.float32),
    ]
    window = SimpleNamespace(
        tractogram_data=nib.streamlines.ArraySequence(lines) if packed else lines,
        visible_indices={0, 1}, render_stride=1, current_color_mode=ColorMode.ORIENTATION,
    )
    manager = StreamlinesManager(SimpleNamespace(main_window=window))
    expected = [
        [[180, 180, 0]] * 3 + [[0, 0, 0]] * 3,
        [[255, 0, 0], [180, 180, 0], [0, 255, 0], [0, 0, 255], [0, 0, 0], [0, 0, 255]],
    ]
    for mode_name, colors in zip(("ORIENTATION", "LOCAL_TANGENT"), expected, strict=True):
        window.current_color_mode = ColorMode[mode_name]
        params = manager.get_streamline_actor_params()
        mesh = manager._build_polydata_direct(
            params["_flat_points"], params["_subset_lengths"], params["_dst_offsets"],
            params["colors"], params["_num_streamlines"],
        )
        np.testing.assert_array_equal(vtk_to_numpy(mesh.GetPointData().GetScalars()), colors)
        np.testing.assert_array_equal(vtk_to_numpy(mesh.GetPoints().GetData()), np.concatenate(lines))
        np.testing.assert_array_equal(window._rendered_streamline_indices, [0, 1])


def test_local_dec_boundaries_and_partial_chunks(monkeypatch):
    monkeypatch.setattr(streamline_maps, "_CHUNK", 3)
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0],
                       [9, 9, 9], [2, 0, 0], [2, 0, 1]], dtype=np.float32)
    rgb = streamline_maps.local_tangent_colors(points, np.array([0, 4, 4, 5, 7]))
    np.testing.assert_array_equal(rgb, [
        [255, 0, 0], [180, 180, 0], [255, 0, 0], [180, 180, 0],
        [0, 0, 0], [0, 0, 255], [0, 0, 255],
    ])


def test_sampling_scaled_oblique_map_in_original_point_order(tmp_path, monkeypatch):
    monkeypatch.setattr(streamline_maps, "_CHUNK", 2)
    affine = np.array([[2, .5, 0, 8], [0, 0, -2, 6], [0, 4, 0, -4], [0, 0, 0, 1]])
    x, y, z = np.indices((4, 4, 4))
    image = nib.Nifti1Image((x + 2*y + 4*z).astype(np.int16), affine)
    image.header.set_slope_inter(2, 3)
    path = tmp_path / "map.nii.gz"
    nib.save(image, path)
    voxels = [[[0, 0, 0], [1, 1, 1]], [[3, 3, 3]], [[1.5, 1, .5], [4, 1, 0]]]
    lines = nib.streamlines.ArraySequence([nib.affines.apply_affine(affine, v) for v in voxels])
    values = streamline_maps.sample_scalar_map(path, lines[[2, 0]], lambda: False)
    np.testing.assert_allclose(values[0][:, 0], [14, np.nan])
    np.testing.assert_allclose(values[1][:, 0], [3, 17])
    assert streamline_maps.sample_scalar_map(path, lines, lambda: True) is None


def test_native_slab_uses_inverse_affine_normal_and_releases_planes():
    from tractedit_pkg.visualization.streamlines import StreamlinesManager

    affine = np.array([[2, 1, 0, 8], [0, 3, 0, 6], [0, 0, 4, -4], [0, 0, 0, 1]])
    actor = vtk.vtkActor()
    mapper = vtk.vtkPolyDataMapper()
    actor.SetMapper(mapper)
    panel = SimpleNamespace(
        streamlines_actor=actor, axial_slice_actor=object(),
        main_window=SimpleNamespace(anatomical_image_affine=affine),
        slice_manager=SimpleNamespace(is_reslice_active=lambda: False, current_ras_point=None),
        current_slice_indices={"x": 1, "y": 2, "z": 3},
    )
    manager = StreamlinesManager(panel)
    manager.slab_axis = 0
    manager.update_slab()
    for voxel in ([1, 0, 0], [1, 3, 2]):
        point = nib.affines.apply_affine(affine, voxel)
        for plane in manager.slab_planes:
            np.testing.assert_allclose(plane.EvaluateFunction(point), manager.slab_half_width)
    assert mapper.GetNumberOfClippingPlanes() == 2
    manager.slab_axis = None
    manager.update_slab()
    assert mapper.GetNumberOfClippingPlanes() == 0


def test_dec_colors_handle_nonfinite_coordinates_without_warning():
    import warnings

    points = np.array(
        [[0, 0, 0], [np.nan, 0, 0], [1, 0, 0], [np.inf, 0, 0], [0, 1, 0]],
        dtype=np.float32,
    )
    offsets = np.array([0, 3, 5], dtype=np.int64)
    lengths = np.array([3, 2], dtype=np.int64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        end_rgb = streamline_maps.endpoint_colors(points, offsets, lengths)
        loc_rgb = streamline_maps.local_tangent_colors(points, offsets)
    assert not caught
    np.testing.assert_array_equal(end_rgb[:3], [[255, 0, 0]] * 3)
    np.testing.assert_array_equal(end_rgb[3:], [[0, 0, 0]] * 2)
    np.testing.assert_array_equal(loc_rgb, [[0, 0, 0], [255, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])


def test_sample_scalar_map_handles_noncompact_uint64_sequence(tmp_path):
    path = tmp_path / "FA.NII"
    data = np.arange(8, dtype=np.int16).reshape(2, 2, 2)
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)
    seq = nib.streamlines.ArraySequence([
        np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32),
        np.array([[1, 1, 1]], dtype=np.float32),
    ])
    seq._offsets = np.array([2, 0], dtype=np.uint64)
    seq._lengths = np.array([1, 2], dtype=np.uint64)
    values = streamline_maps.sample_scalar_map(path, seq, lambda: False)
    np.testing.assert_allclose(values[0][:, 0], [7.0])
    np.testing.assert_allclose(values[1][:, 0], [0.0, 4.0])
    path.unlink()


def test_update_slab_handles_missing_origin_and_indices_safely():
    from tractedit_pkg.visualization.streamlines import StreamlinesManager

    actor = vtk.vtkActor()
    mapper = vtk.vtkPolyDataMapper()
    actor.SetMapper(mapper)
    panel = SimpleNamespace(
        streamlines_actor=actor,
        axial_slice_actor=object(),
        main_window=SimpleNamespace(anatomical_image_affine=np.eye(4)),
        slice_manager=SimpleNamespace(is_reslice_active=lambda: True, current_ras_point=None),
        current_slice_indices={"x": None, "y": None, "z": None},
    )
    manager = StreamlinesManager(panel)
    manager.slab_axis = 2
    manager.update_slab()
    assert mapper.GetNumberOfClippingPlanes() == 0
    panel.slice_manager.is_reslice_active = lambda: False
    manager.update_slab()
    assert mapper.GetNumberOfClippingPlanes() == 0
