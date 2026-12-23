"""Essential unit tests for TractEdit's offline HTML export."""

from __future__ import annotations

import ast
import base64
import gzip
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from tractedit_pkg.streamline_maps import local_tangent_colors
from tractedit_pkg.utils import ColorMode
from tractedit_pkg.visualization import coordinates, html_export


def _make_window(
    *,
    streamlines=None,
    anat_data=None,
    anat_affine=None,
    slice_mgr=None,
    color_mode=ColorMode.ORIENTATION,
):
    panel = SimpleNamespace(
        current_slice_indices={"x": 2, "y": 3, "z": 4},
        slice_manager=slice_mgr,
        sphere_params_per_roi={},
        rectangle_params_per_roi={},
    )
    return SimpleNamespace(
        tractogram_data=streamlines,
        visible_indices=set(range(len(streamlines or []))),
        bundle_is_visible=True,
        bundle_opacity=0.9,
        current_color_mode=color_mode,
        active_scalar_name=None,
        scalar_data_per_point={},
        data_per_streamline={},
        scalar_display=None,
        scalar_min_val=0.0,
        scalar_max_val=1.0,
        original_trk_path="/data/AF_left.trk",
        anatomical_image_data=anat_data,
        anatomical_image_affine=anat_affine,
        anatomical_image_path="/data/T1w.nii.gz" if anat_data is not None else None,
        image_is_visible=True,
        image_opacity=1.0,
        vtk_panel=panel,
        roi_layers={},
        roi_visibility={},
        mesh_layers={},
        standalone_polylines=[],
    )


def test_default_options_exclude_rois_and_validate_volume_budgets():
    assert html_export.DEFAULT_OPTIONS["include_rois"] is False
    for key in ("max_volume_dim", "max_volume_voxels", "max_reslice_size"):
        with pytest.raises(ValueError, match=key):
            html_export._validate_options({**html_export.DEFAULT_OPTIONS, key: 0})
        with pytest.raises(ValueError, match=key):
            html_export._validate_options({**html_export.DEFAULT_OPTIONS, key: True})


def test_streamline_color_modes_orientation_local_tangent_and_scalar():
    curve = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]],
        dtype=np.float32,
    )
    seq = nib.streamlines.ArraySequence([curve])

    # Endpoint DEC
    win_orient = _make_window(streamlines=seq, color_mode=ColorMode.ORIENTATION)
    _, orient_colors = html_export._subsample_streamlines(
        win_orient, {"max_streamlines": 10, "streamline_step": 1, "max_streamline_points": 16}
    )
    assert orient_colors == [[147, 147, 147]]

    # Per-vertex local tangent DEC computed before subsampling
    win_local = _make_window(streamlines=seq, color_mode=ColorMode.LOCAL_TANGENT)
    lines, local_colors = html_export._subsample_streamlines(
        win_local, {"max_streamlines": 10, "streamline_step": 2, "max_streamline_points": 16}
    )
    expected_all = local_tangent_colors(curve, np.array([0, len(curve)], dtype=np.int64))
    assert len(lines[0]) == 3  # indices 0, 2, 3
    assert local_colors[0] == expected_all[[0, 2, 3]].tolist()

    # Scalar per-point with DataArray component and NaN vertex
    win_scalar = _make_window(streamlines=seq, color_mode=ColorMode.SCALAR)
    vals = nib.streamlines.ArraySequence(
        [np.array([[0.0, 0.0], [0.5, 0.5], [np.nan, np.nan], [1.0, 1.0]], dtype=np.float32)]
    )
    win_scalar.active_scalar_name = "FA"
    win_scalar.scalar_data_per_point = {"FA": vals}
    win_scalar.scalar_display = {"association": "point", "component": 1, "colormap": "viridis"}
    win_scalar.scalar_min_val = 0.0
    win_scalar.scalar_max_val = 1.0
    _, scalar_colors = html_export._subsample_streamlines(
        win_scalar, {"max_streamlines": 10, "streamline_step": 1, "max_streamline_points": 16}
    )
    assert len(scalar_colors[0]) == 4
    assert scalar_colors[0][2] == [128, 128, 128]
    assert scalar_colors[0][0] != scalar_colors[0][3]
    meta = html_export._streamline_display_metadata(win_scalar)
    assert meta["color_mode"] == "scalar"
    assert meta["scalar_legend"]["title"] == "FA · component 2"
    assert len(meta["scalar_legend"]["stops"]) == 9
    assert meta["bundle_info"] == {
        "source_streamlines": 1,
        "visible_streamlines": 1,
        "vertices": 4,
        "coordinates": "RAS (mm)",
    }
    assert html_export._streamline_display_metadata(win_orient)["color_mode"] == "orientation"
    assert html_export._streamline_display_metadata(win_local)["color_mode"] == "local_tangent"
    win_default = _make_window(streamlines=seq, color_mode=ColorMode.DEFAULT)
    assert html_export._streamline_display_metadata(win_default)["color_mode"] == "default"


def test_capture_anatomical_volume_world_ras_native_grid_and_downsampling():
    angle = np.deg2rad(18.0)
    affine = np.array(
        [
            [1.5, 0.0, 0.0, -12.0],
            [0.0, 2.0 * np.cos(angle), -2.0 * np.sin(angle), -20.0],
            [0.0, 2.0 * np.sin(angle), 2.0 * np.cos(angle), -15.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    data = np.linspace(10.0, 210.0, 12 * 10 * 8, dtype=np.float32).reshape(12, 10, 8)
    ras_pt = coordinates.voxel_to_world([5, 4, 3], affine)

    # World RAS active on oblique volume + downsampling preserves exact half-voxel RAS bounds
    mgr_world = SimpleNamespace(
        is_reslice_active=lambda: True,
        current_ras_point=ras_pt,
        linear=True,
        window_level=(100.0, 110.0),
        intensity_ranges={"Auto": (20.0, 200.0), "Min/Max": (10.0, 210.0)},
        show_planes={"axial": True, "coronal": False, "sagittal": True},
        show_crosshairs=True,
    )
    win = _make_window(anat_data=data, anat_affine=affine, slice_mgr=mgr_world)
    vol = html_export._capture_anatomical_volume(
        win, {"max_volume_dim": 6, "max_volume_voxels": 500, "max_reslice_size": 64}
    )
    assert vol is not None
    assert vol["is_oblique"] is True
    assert vol["slice_mode"] == "world_ras"
    assert vol["linear"] is True
    assert vol["show_planes"] == {"axial": True, "coronal": False, "sagittal": True}
    assert max(vol["shape"]) <= 6
    assert vol["source_shape"] == [12, 10, 8]
    assert vol["info"]["dtype"] == "float32"
    assert vol["info"]["axcodes"] == "RAS"
    assert vol["info"]["obliquity_deg"] == pytest.approx(18.0, abs=0.2)
    assert vol["info"]["intensity_range"] == [10.0, 210.0]
    np.testing.assert_allclose(vol["info"]["voxel_size"], [1.5, 2.0, 2.0], atol=1e-6)
    raw = gzip.decompress(base64.b64decode(vol["data_gzip_b64"]))
    assert len(raw) == int(np.prod(vol["shape"]))

    # Half-voxel RAS corners must match the full-resolution source exactly.
    src_min, src_max = coordinates.volume_ras_bounds(data.shape, affine, half_voxel=True)
    exp_min, exp_max = coordinates.volume_ras_bounds(
        tuple(vol["shape"]), np.asarray(vol["affine"]), half_voxel=True
    )
    np.testing.assert_allclose(exp_min, src_min, atol=1e-9)
    np.testing.assert_allclose(exp_max, src_max, atol=1e-9)

    # Native Voxel Grid active on the same oblique volume
    mgr_native = SimpleNamespace(
        is_reslice_active=lambda: False,
        current_ras_point=None,
        linear=False,
        window_level=(100.0, 110.0),
        intensity_ranges={"Auto": (20.0, 200.0), "Min/Max": (10.0, 210.0)},
        show_planes={"axial": True, "coronal": True, "sagittal": True},
        show_crosshairs=False,
    )
    win.vtk_panel.slice_manager = mgr_native
    win.vtk_panel.current_slice_indices = {"x": None, "y": 4, "z": 3}
    vol_native = html_export._capture_anatomical_volume(win, html_export.DEFAULT_OPTIONS)
    assert vol_native is not None
    assert vol_native["slice_mode"] == "native_voxel"
    assert vol_native["linear"] is False
    assert vol_native["show_crosshairs"] is False
    assert vol_native["voxel_index"] == [6, 4, 3]


def test_capture_anatomical_volume_rgb_preserves_channels():
    rgb = np.zeros((8, 6, 4, 3), dtype=np.float32)
    rgb[..., 0] = 0.2
    rgb[..., 1] = 0.6
    rgb[..., 2] = 1.0
    win = _make_window(anat_data=rgb, anat_affine=np.eye(4))
    vol = html_export._capture_anatomical_volume(
        win, {"max_volume_dim": 4, "max_volume_voxels": 1000, "max_reslice_size": 64}
    )
    assert vol is not None
    assert vol["channels"] == 3
    assert vol["window_level"] is None
    arr = np.frombuffer(
        gzip.decompress(base64.b64decode(vol["data_gzip_b64"])), dtype=np.uint8
    ).reshape(*vol["shape"], 3)
    np.testing.assert_allclose(arr[0, 0, 0], [51, 153, 255], atol=2)


def test_capture_camera_gating_and_html_offline_xss_contracts(tmp_path):
    seq = nib.streamlines.ArraySequence(
        [np.array([[0.0, 0.0, 0.0], [5.0, 10.0, 2.0]], dtype=np.float32)]
    )
    win = _make_window(streamlines=seq)
    win.original_trk_path = "/tmp/bad</script><img src=x>.trk"

    # Without live rendered actors, camera capture returns None (deterministic mock contract).
    assert html_export._capture_camera(win) is None

    # With a live actor and finite vtkCamera-like object, exact pose is captured.
    fake_cam = SimpleNamespace(
        GetPosition=lambda: (1.0, 80.0, 2.0),
        GetFocalPoint=lambda: (1.0, 2.0, 2.0),
        GetViewUp=lambda: (0.0, 0.0, 2.0),
        GetViewAngle=lambda: 30.0,
        GetParallelProjection=lambda: 1,
        GetParallelScale=lambda: 25.0,
    )
    win.vtk_panel.streamlines_actor = object()
    win.vtk_panel.scene = SimpleNamespace(GetActiveCamera=lambda: fake_cam)
    cam = html_export._capture_camera(win)
    assert cam is not None
    assert cam["parallel_projection"] is True
    assert cam["view_up"] == [0.0, 0.0, 1.0]

    out = tmp_path / "viewer.html"
    assert html_export.export_to_html(win, str(out))
    text = out.read_text(encoding="utf-8")
    assert "http://" not in text
    assert "https://" not in text
    assert "gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,false)" in text
    assert "</script><img" not in text
    assert "#1a1a2e" not in text
    assert "#e94560" not in text
    assert 'id="rois"' not in text
    assert 'id="scene-title"' not in text
    assert 'id="bundle-color"' in text
    assert 'data-theme="dark"' in text


def test_html_export_modules_have_no_top_level_pyqt6_import():
    for module_path in (
        Path(html_export.__file__),
        Path(html_export.__file__).with_name("_html_template.py"),
    ):
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not alias.name.startswith("PyQt6") for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("PyQt6")
