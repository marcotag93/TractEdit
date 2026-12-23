"""Track density on a scanner-RAS reference grid."""

import nibabel as nib
import numpy as np

from ..reference_grid import ReferenceGrid

_TDI_CHUNK_POINTS = 262_144
_BINCOUNT_MAX_BINS = 2_097_152


class DensityCalculationCancelled(Exception):
    """Raised when a streaming TDI calculation is cancelled."""


def _check_cancel(cancel_check) -> None:
    if cancel_check is not None and cancel_check():
        raise DensityCalculationCancelled()


def _iter_point_chunks(
    streamlines,
    indices=None,
    *,
    chunk_points: int = _TDI_CHUNK_POINTS,
    cancel_check=None,
):
    if isinstance(streamlines, np.ndarray) and streamlines.ndim == 2 and indices is None:
        for start in range(0, len(streamlines), chunk_points):
            _check_cancel(cancel_check)
            yield streamlines[start : start + chunk_points]
        return

    if (
        hasattr(streamlines, "_data")
        and hasattr(streamlines, "_offsets")
        and hasattr(streamlines, "_lengths")
    ):
        data = streamlines._data
        all_offsets = np.asarray(streamlines._offsets, dtype=np.int64)
        all_lengths = np.asarray(streamlines._lengths, dtype=np.int64)
        if indices is None:
            starts = all_offsets
            lengths = all_lengths
        else:
            if isinstance(indices, np.ndarray):
                idx_arr = np.sort(indices.astype(np.int64, copy=False))
            else:
                count = len(indices) if hasattr(indices, "__len__") else -1
                idx_arr = np.fromiter(indices, dtype=np.int64, count=count)
                idx_arr.sort()
            if len(idx_arr) == 0:
                return
            starts = all_offsets[idx_arr]
            lengths = all_lengths[idx_arr]
        if len(lengths) == 0:
            return
        if np.any(lengths == 0):
            nonzero = lengths > 0
            starts = starts[nonzero]
            lengths = lengths[nonzero]
            if len(lengths) == 0:
                return
        contiguous = len(starts) == 1 or bool(
            np.all(starts[1:] == starts[:-1] + lengths[:-1])
        )
        if contiguous:
            span_start = int(starts[0])
            span_end = int(starts[-1] + lengths[-1])
            for pos in range(span_start, span_end, chunk_points):
                _check_cancel(cancel_check)
                yield data[pos : min(pos + chunk_points, span_end)]
            return
        offsets = np.empty(len(lengths) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
        total_points = int(offsets[-1])
        for first in range(0, total_points, chunk_points):
            _check_cancel(cancel_check)
            stop = min(first + chunk_points, total_points)
            line = int(offsets.searchsorted(first, side="right")) - 1
            end = int(offsets.searchsorted(stop))
            steps = np.ones(stop - first, dtype=np.int64)
            steps[0] = starts[line] + first - offsets[line]
            boundaries = offsets[line + 1 : end] - first
            steps[boundaries] = (
                starts[line + 1 : end]
                - starts[line : end - 1]
                - lengths[line : end - 1]
                + 1
            )
            np.cumsum(steps, out=steps)
            yield data[steps]
        return

    selected = range(len(streamlines)) if indices is None else sorted(indices)
    pending = []
    pending_count = 0
    for idx in selected:
        _check_cancel(cancel_check)
        sl = streamlines[idx]
        if sl is None or len(sl) == 0:
            continue
        arr = np.asarray(sl)
        if len(arr) >= chunk_points:
            if pending:
                yield pending[0] if len(pending) == 1 else np.concatenate(
                    pending, axis=0
                )
                pending.clear()
                pending_count = 0
            for start in range(0, len(arr), chunk_points):
                _check_cancel(cancel_check)
                yield arr[start : start + chunk_points]
            continue
        if pending and pending_count + len(arr) > chunk_points:
            yield pending[0] if len(pending) == 1 else np.concatenate(pending, axis=0)
            pending.clear()
            pending_count = 0
        pending.append(arr)
        pending_count += len(arr)
    if pending:
        _check_cancel(cancel_check)
        yield pending[0] if len(pending) == 1 else np.concatenate(pending, axis=0)


def density_grid_from_points(points, *, provenance):
    lower = np.min(points, axis=0)
    upper = np.max(points, axis=0)
    lower -= 5.0
    upper += 5.0
    shape = tuple(np.ceil((upper - lower) / np.ones(3)).astype(int))
    affine = np.eye(4)
    affine[:3, 3] = lower
    return ReferenceGrid(affine=affine, shape=shape, provenance=provenance)


def density_grid_from_streamlines(
    streamlines, indices=None, *, provenance, cancel_check=None
):
    lower = None
    upper = None
    for chunk in _iter_point_chunks(
        streamlines, indices, cancel_check=cancel_check
    ):
        if len(chunk) == 0:
            continue
        chunk_min = np.min(chunk, axis=0)
        chunk_max = np.max(chunk, axis=0)
        if lower is None:
            lower = chunk_min.copy()
            upper = chunk_max.copy()
        else:
            lower = np.minimum(lower, chunk_min)
            upper = np.maximum(upper, chunk_max)
    if lower is None:
        return None
    lower -= 5.0
    upper += 5.0
    shape = tuple(np.ceil((upper - lower) / np.ones(3)).astype(int))
    affine = np.eye(4)
    affine[:3, 3] = lower
    return ReferenceGrid(affine=affine, shape=shape, provenance=provenance)


def _accumulate_density(chunks, reference_grid, cancel_check=None):
    shape = reference_grid.shape
    affine = reference_grid.affine
    scale = {"meter": 1000.0, "micron": 0.001}.get(reference_grid.xyzt_units[0])
    if scale is not None:
        affine = affine.copy()
        affine[:3] *= scale
    inv_affine = np.linalg.inv(affine)
    sx, sy, sz = int(shape[0]), int(shape[1]), int(shape[2])
    counts = np.zeros(shape, dtype=np.int32)
    counts_flat = counts.ravel()
    has_points = False
    for chunk in chunks:
        _check_cancel(cancel_check)
        if len(chunk) == 0:
            continue
        has_points = True
        voxels = nib.affines.apply_affine(inv_affine, chunk)
        indices = np.rint(voxels).astype(np.int64)
        ix = indices[:, 0]
        iy = indices[:, 1]
        iz = indices[:, 2]
        valid = (
            (ix >= 0) & (ix < sx)
            & (iy >= 0) & (iy < sy)
            & (iz >= 0) & (iz < sz)
        )
        if not np.any(valid):
            continue
        flat_idx = (ix[valid] * sy + iy[valid]) * sz + iz[valid]
        lo = int(flat_idx.min())
        hi = int(flat_idx.max())
        if hi - lo < _BINCOUNT_MAX_BINS:
            binned = np.bincount(flat_idx - lo if lo else flat_idx)
            counts_flat[lo : lo + len(binned)] += binned.astype(
                np.int32, copy=False
            )
        else:
            unique_idx, unique_counts = np.unique(flat_idx, return_counts=True)
            counts_flat[unique_idx] += unique_counts.astype(np.int32, copy=False)
    return reference_grid.create_nifti(counts.astype(np.float32)), counts, has_points


def density_image(points, reference_grid, *, cancel_check=None):
    points_arr = np.asarray(points)
    chunks = _iter_point_chunks(points_arr, cancel_check=cancel_check)
    nifti_img, counts, _ = _accumulate_density(
        chunks, reference_grid, cancel_check=cancel_check
    )
    return nifti_img, counts


def density_image_from_streamlines(
    streamlines, reference_grid, indices=None, *, cancel_check=None
):
    chunks = _iter_point_chunks(
        streamlines, indices, cancel_check=cancel_check
    )
    nifti_img, counts, has_points = _accumulate_density(
        chunks, reference_grid, cancel_check=cancel_check
    )
    if not has_points:
        raise ValueError("No valid streamlines found in current view.")
    return nifti_img, counts
