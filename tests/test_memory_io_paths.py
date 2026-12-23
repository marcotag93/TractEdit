"""Unit tests for streaming TDI, VTK CSR save, ArraySequence subsets & textures."""

from collections import Counter
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from nibabel.streamlines import ArraySequence
from vtkmodules.util import numpy_support
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkIOImage import vtkPNGWriter

from tractedit_pkg import file_io, mesh_texture
from tractedit_pkg.file_io import density_map
from tractedit_pkg.file_io.tractogram import _create_vtk_polydata_from_tractogram
from tractedit_pkg.reference_grid import ReferenceGrid
from tractedit_pkg.session import io as session_io
from tractedit_pkg.session import state as session_state
from tractedit_pkg.session.mesh_texture import (
    prepare_saved_textures,
    texture_configuration,
)


def _naive_tdi(points: np.ndarray, grid: ReferenceGrid) -> np.ndarray:
    voxels = nib.affines.apply_affine(np.linalg.inv(grid.affine), points)
    indices = np.rint(voxels).astype(np.int64)
    shape = grid.shape
    valid = (
        (indices[:, 0] >= 0) & (indices[:, 0] < shape[0])
        & (indices[:, 1] >= 0) & (indices[:, 1] < shape[1])
        & (indices[:, 2] >= 0) & (indices[:, 2] < shape[2])
    )
    counts = np.zeros(shape, dtype=np.int32)
    np.add.at(counts, tuple(indices[valid].T), 1)
    return counts


def _make_gapped_sequence(arrays):
    parts = []
    offsets = []
    lengths = []
    cursor = 0
    for idx, arr in enumerate(arrays):
        if idx > 0:
            parts.append(np.full((2, arr.shape[1]), -999.0, dtype=arr.dtype))
            cursor += 2
        offsets.append(cursor)
        lengths.append(len(arr))
        parts.append(arr)
        cursor += len(arr)
    seq = ArraySequence()
    seq._data = np.concatenate(parts, axis=0)
    seq._offsets = np.asarray(offsets, dtype=np.intp)
    seq._lengths = np.asarray(lengths, dtype=np.intp)
    return seq


def test_streaming_tdi_matches_naive_across_chunks_subsets_and_sparse_fallback(
    monkeypatch,
):
    rng = np.random.default_rng(42)
    raw = [
        rng.uniform(-2.0, 14.0, size=(length, 3)).astype(np.float32)
        for length in (1, 7, 13, 5, 19, 4, 11)
    ]
    seq = ArraySequence(raw)
    gapped = _make_gapped_sequence(raw)
    affine = np.array(
        [
            [1.5, 0.2, 0.0, -1.0],
            [0.0, 1.2, -0.1, 0.5],
            [0.0, 0.0, 2.0, -2.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    grid = ReferenceGrid(affine=affine, shape=(12, 14, 10), provenance="test")

    monkeypatch.setattr(density_map, "_TDI_CHUNK_POINTS", 9)

    for source in (seq, gapped, raw):
        for subset in (None, {0, 2, 4, 6}, {5, 1}):
            selected = raw if subset is None else [raw[i] for i in sorted(subset)]
            expected_pts = np.concatenate(selected, axis=0)
            expected_counts = _naive_tdi(expected_pts, grid)

            _, counts = density_map.density_image_from_streamlines(
                source, grid, subset
            )
            np.testing.assert_array_equal(counts, expected_counts)

            ref_grid = density_map.density_grid_from_points(
                expected_pts, provenance="test"
            )
            stream_grid = density_map.density_grid_from_streamlines(
                source, subset, provenance="test"
            )
            assert stream_grid.shape == ref_grid.shape
            np.testing.assert_array_equal(stream_grid.affine, ref_grid.affine)

    # Exercise the sparse unique fallback when span exceeds _BINCOUNT_MAX_BINS.
    monkeypatch.setattr(density_map, "_BINCOUNT_MAX_BINS", 8)
    expected_all = _naive_tdi(np.concatenate(raw, axis=0), grid)
    _, sparse_counts = density_map.density_image_from_streamlines(seq, grid)
    np.testing.assert_array_equal(sparse_counts, expected_all)


def test_streaming_tdi_cancellation_and_empty_error():
    seq = ArraySequence(
        [np.ones((5, 3), dtype=np.float32), np.full((5, 3), 2.0, dtype=np.float32)]
    )
    grid = ReferenceGrid(affine=np.eye(4), shape=(4, 4, 4), provenance="test")

    with pytest.raises(density_map.DensityCalculationCancelled):
        density_map.density_image_from_streamlines(
            seq, grid, cancel_check=lambda: True
        )

    with pytest.raises(ValueError, match="No valid streamlines"):
        density_map.density_image_from_streamlines(seq, grid, set())


def test_streaming_tdi_handles_3d_ndarray_and_generator_indices():
    uniform = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]],
        ],
        dtype=np.float32,
    )
    grid = ReferenceGrid(affine=np.eye(4), shape=(4, 4, 4), provenance="test")
    _, counts = density_map.density_image_from_streamlines(uniform, grid)
    assert counts[0, 0, 0] == 1
    assert counts[1, 1, 1] == 1
    assert counts[2, 2, 2] == 2

    seq = ArraySequence(list(uniform))
    _, gen_counts = density_map.density_image_from_streamlines(
        seq, grid, (i for i in (1,))
    )
    assert gen_counts[0, 0, 0] == 0
    assert gen_counts[2, 2, 2] == 2


def test_vtk_csr_polydata_matches_streamlines_and_metadata():
    lines = [
        np.array([[0, 0, 0], [1, 2, 3]], dtype=np.float64),
        np.array([[4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=np.float64),
    ]
    gapped = _make_gapped_sequence(lines)
    scalars = ArraySequence(
        [
            np.array([[0.1], [0.2]], dtype=np.float32),
            np.array([[0.3], [0.4], [0.5]], dtype=np.float32),
        ]
    )
    dps = {"weight": np.array([[10.0], [20.0]], dtype=np.float32)}
    tractogram = nib.streamlines.Tractogram(
        gapped,
        data_per_point={"fa": scalars},
        data_per_streamline=dps,
        affine_to_rasmm=np.eye(4),
    )

    poly = _create_vtk_polydata_from_tractogram(tractogram, float_points=True)
    assert poly.GetNumberOfPoints() == 5
    assert poly.GetNumberOfLines() == 2
    assert poly.GetLines().IsValid()
    pts = numpy_support.vtk_to_numpy(poly.GetPoints().GetData())
    assert pts.dtype == np.float32
    np.testing.assert_allclose(pts, np.concatenate(lines, axis=0))
    offsets = numpy_support.vtk_to_numpy(poly.GetLines().GetOffsetsArray())
    conn = numpy_support.vtk_to_numpy(poly.GetLines().GetConnectivityArray())
    np.testing.assert_array_equal(offsets, [0, 2, 5])
    np.testing.assert_array_equal(conn, [0, 1, 2, 3, 4])
    fa = numpy_support.vtk_to_numpy(poly.GetPointData().GetArray("fa"))
    np.testing.assert_allclose(fa, [0.1, 0.2, 0.3, 0.4, 0.5])
    weight = numpy_support.vtk_to_numpy(poly.GetCellData().GetArray("weight"))
    np.testing.assert_allclose(weight, [10.0, 20.0])

    empty_poly = _create_vtk_polydata_from_tractogram(
        nib.streamlines.Tractogram(ArraySequence(), affine_to_rasmm=np.eye(4))
    )
    assert empty_poly.GetNumberOfPoints() == 0
    assert empty_poly.GetNumberOfLines() == 0


def test_prepare_tractogram_preserves_array_sequence_and_subsets():
    lines = [
        np.array([[i, 0, 0], [i, 1, 0], [i, 2, 0]], dtype=np.float32)
        for i in range(5)
    ]
    seq = ArraySequence(lines)
    scalars = ArraySequence(
        [np.full((3, 1), float(i), dtype=np.float32) for i in range(5)]
    )
    dps = {"score": np.arange(5, dtype=np.float32)}

    # Full selection reuses packed _data without copying.
    full_window = SimpleNamespace(
        tractogram_data=seq,
        visible_indices={0, 1, 2, 3, 4},
        original_trk_affine=np.eye(4),
        scalar_data_per_point={"fa": scalars},
        data_per_streamline=dps,
    )
    full_result = file_io._prepare_tractogram_and_affine(full_window)
    assert isinstance(full_result.streamlines, ArraySequence)
    assert full_result.streamlines._data is seq._data

    # Fragmented subset packs into a contiguous ArraySequence.
    sub_window = SimpleNamespace(
        tractogram_data=seq,
        visible_indices={4, 1, 3},
        original_trk_affine=np.eye(4),
        scalar_data_per_point={"fa": scalars},
        data_per_streamline=dps,
    )
    sub_result = file_io._prepare_tractogram_and_affine(sub_window)
    assert isinstance(sub_result.streamlines, ArraySequence)
    assert len(sub_result.streamlines) == 3
    for actual, idx in zip(sub_result.streamlines, (1, 3, 4), strict=True):
        np.testing.assert_array_equal(actual, lines[idx])
    for actual, idx in zip(sub_result.data_per_point["fa"], (1, 3, 4), strict=True):
        np.testing.assert_array_equal(actual, np.full((3, 1), float(idx)))
    np.testing.assert_array_equal(
        sub_result.data_per_streamline["score"], [[1.0], [3.0], [4.0]]
    )
    # 1D per-point scalars must not mutate the source sequence's _data shape in place.
    scalars_1d = ArraySequence(
        [np.full(3, float(i), dtype=np.float32) for i in range(5)]
    )
    orig_shape = scalars_1d._data.shape
    full_1d = SimpleNamespace(
        tractogram_data=seq,
        visible_indices={0, 1, 2, 3, 4},
        original_trk_affine=np.eye(4),
        scalar_data_per_point={"fa1d": scalars_1d},
        data_per_streamline=None,
    )
    res_1d = file_io._prepare_tractogram_and_affine(full_1d)
    assert scalars_1d._data.shape == orig_shape
    assert res_1d.data_per_point["fa1d"]._data is scalars_1d._data


def test_subset_array_sequence_rejects_nonmonotonic_fast_path():
    from tractedit_pkg.file_io.bundle_gui import _subset_array_sequence

    lines = [
        np.full((2, 3), float(i), dtype=np.float32)
        for i in range(4)
    ]
    seq = ArraySequence(lines)

    permuted = _subset_array_sequence(seq, np.array([0, 2, 1, 3], dtype=np.intp))
    assert permuted._data is not seq._data
    for actual, expected_idx in zip(permuted, (0, 2, 1, 3), strict=True):
        np.testing.assert_array_equal(actual, lines[expected_idx])

    duplicated = _subset_array_sequence(seq, np.array([0, 0, 2, 3], dtype=np.intp))
    for actual, expected_idx in zip(duplicated, (0, 0, 2, 3), strict=True):
        np.testing.assert_array_equal(actual, lines[expected_idx])


def test_content_digest_c_contiguous_matches_noncontiguous():
    arr = np.arange(24, dtype=np.float32).reshape(4, 6)
    fortran = np.asfortranarray(arr)
    assert arr.flags.c_contiguous
    assert not fortran.flags.c_contiguous
    assert session_state._content_digest(arr, lambda: False) == (
        session_state._content_digest(fortran, lambda: False)
    )


def test_prepare_saved_textures_avoids_redundant_hashing(tmp_path, monkeypatch):
    def write_png(path, rgb):
        image = vtkImageData()
        image.SetDimensions(2, 2, 1)
        image.AllocateScalars(3, 3)
        scalars = image.GetPointData().GetScalars()
        for i in range(4):
            scalars.SetTuple3(i, *rgb)
        writer = vtkPNGWriter()
        writer.SetInputData(image)
        writer.SetFileName(str(path))
        writer.Write()

    png_a = tmp_path / "a.png"
    png_b = tmp_path / "b.png"
    write_png(png_a, (200, 10, 10))
    write_png(png_b, (10, 200, 10))
    mtl = tmp_path / "surf.mtl"
    mtl.write_text("newmtl m1\nmap_Kd a.png\n", encoding="ascii")
    obj = tmp_path / "surf.obj"
    obj.write_text(
        "mtllib surf.mtl\nusemtl m1\n"
        "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
        "vt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n",
        encoding="ascii",
    )
    original = mesh_texture.prepare_obj_textures(obj, gl_maximum=16384)
    config, assets = texture_configuration(original, True)

    reads = Counter()
    real_fp = session_io.fingerprint

    def counting_fp(source, *args):
        reads[str(source)] += 1
        return real_fp(source, *args)

    monkeypatch.setattr(session_io, "fingerprint", counting_fp)

    # Lower TOCTOU full-hash threshold so the image exercises the large-file stamp path.
    monkeypatch.setattr(mesh_texture.obj, "_TOCTOU_FULL_HASH_LIMIT", 1)

    prepare_saved_textures(
        obj,
        config,
        assets,
        gl_maximum=16384,
        budgets=mesh_texture.DEFAULT_BUDGETS,
        image_overrides={"m1": str(png_b)},
    )
    assert reads[str(png_b.resolve())] == 1
    assert reads[str(mtl.resolve())] == 1

    reads.clear()
    prepare_saved_textures(
        obj,
        config,
        assets,
        gl_maximum=16384,
        budgets=mesh_texture.DEFAULT_BUDGETS,
        refresh=True,
    )
    assert reads[str(png_a.resolve())] == 1
    assert reads[str(mtl.resolve())] == 1
