"""Shared numerical routines for representative streamlines."""

from typing import Callable, Optional

import numpy as np

from .._numba_aot import resample_streamline as _resample_streamline_numba
from .. import file_io


MEDOID_SAMPLING_THRESHOLD = 20000  # Exact medoid up to this count; above uses sampling
MEDOID_SAMPLE_SIZE = 2000  # Samples for approximate medoid (higher = more accurate)
_MEDOID_MAX_STREAMLINES = 100_000

# Batch size for distance computation — controls cancellation granularity.
# Each batch is dispatched in parallel, then cancellation is checked.
_MEDOID_DISTANCE_BATCH = 5000

# Retained for callers that import the former synchronous centroid limit.
CENTROID_MAX_STREAMLINES = 500_000


def _legacy_medoid_sample_indices(count: int, sample_size: int) -> np.ndarray:
    """Return the historical seeded sample without mutating global RNG state."""
    random_state = np.random.RandomState(42)
    return random_state.choice(count, sample_size, replace=False).astype(np.int64)


def _historical_mdf_distance(
    resampled: np.ndarray, first: int, second: int
) -> float:
    """Replay the former row kernel's arithmetic for one pair."""
    points = resampled.shape[1]
    direct = 0.0
    for point in range(points):
        dx = resampled[first, point, 0] - resampled[second, point, 0]
        dy = resampled[first, point, 1] - resampled[second, point, 1]
        dz = resampled[first, point, 2] - resampled[second, point, 2]
        direct += np.sqrt(dx * dx + dy * dy + dz * dz)
    direct /= points
    flipped = 0.0
    for point in range(points):
        other = points - 1 - point
        dx = resampled[first, point, 0] - resampled[second, other, 0]
        dy = resampled[first, point, 1] - resampled[second, other, 1]
        dz = resampled[first, point, 2] - resampled[second, other, 2]
        flipped += np.sqrt(dx * dx + dy * dy + dz * dz)
    flipped /= points
    return direct if direct < flipped else flipped


def _historical_mdf_row_total(
    resampled: np.ndarray, row_index: int, sample_indices: Optional[np.ndarray]
) -> float:
    """Use one bounded row and NumPy's historical row reduction."""
    from .._numba_aot import historical_mdf_row

    sampled = sample_indices is not None
    columns = (np.ascontiguousarray(sample_indices, dtype=np.int64) if sampled
               else np.empty(0, dtype=np.int64))
    row = np.empty(len(columns) if sampled else len(resampled), dtype=np.float64)
    historical_mdf_row(resampled, row_index, columns, sampled, row)
    return float(np.sum(row))


def _refine_historical_medoid_candidates(
    resampled: np.ndarray,
    totals: np.ndarray,
    sample_indices: Optional[np.ndarray],
    batch_size: int,
    cancel_check: Optional[Callable[[], bool]],
) -> Optional[np.ndarray]:
    """Re-evaluate every row whose summation error could change the winner."""
    if not len(totals) or not np.all(np.isfinite(totals)):
        return totals
    maximum = float(np.max(np.abs(totals)))
    if maximum == 0:
        return totals

    # Both reductions sum nonnegative, identical pair distances. Gamma bounds
    # each positive floating sum; the factor four covers both summation trees
    # and the final merge of at most eight private worker arrays.
    terms = (len(resampled) if sample_indices is None else len(sample_indices))
    batches = (len(resampled) + batch_size - 1) // batch_size
    additions = terms + batches + resampled.shape[1] + 40
    unit_roundoff = np.finfo(np.float64).eps / 2
    gamma = additions * unit_roundoff / (1 - additions * unit_roundoff)
    radius = (4 * gamma + 16 * unit_roundoff) * maximum
    candidates = np.flatnonzero(totals <= float(np.min(totals)) + 2 * radius)
    if len(candidates) == 1:
        return totals
    run_start = None
    refined_runs = {}
    if len(candidates) > 16:
        # Consecutive bit-identical streamlines have identical historical
        # distance rows: every other index is on the same side of the run,
        # and all within-run distances are zero. Reuse that exact row sum.
        run_start = np.empty(len(resampled), dtype=np.int64)
        first = 0
        for index in range(len(resampled)):
            if index and not np.array_equal(
                resampled[index], resampled[index - 1]
            ):
                first = index
            run_start[index] = first
    for index in candidates:
        if cancel_check is not None and cancel_check():
            return None
        representative = int(run_start[index]) if run_start is not None else int(index)
        if representative not in refined_runs:
            refined_runs[representative] = _historical_mdf_row_total(
                resampled, representative, sample_indices
            )
        totals[index] = refined_runs[representative]
    return totals


def _compute_medoid_totals(
    resampled: np.ndarray,
    sample_indices: Optional[np.ndarray] = None,
    batch_size: int = _MEDOID_DISTANCE_BATCH,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Optional[np.ndarray]:
    """Compute exact or sampled MDF row totals with bounded working memory."""
    from tractedit_pkg._numba_aot import compute_sampled_mdf_totals_chunk
    from tractedit_pkg._numba_aot._parallel_wrappers import (
        accumulate_mdf_totals_range,
        parallel_chunks_range,
    )

    resampled = np.ascontiguousarray(resampled, dtype=np.float64)
    count = len(resampled)
    totals = np.zeros(count, dtype=np.float64)
    if batch_size < 1:
        raise ValueError("Medoid batch size must be positive.")

    if sample_indices is not None:
        sample_indices = np.ascontiguousarray(sample_indices, dtype=np.int64)

    for batch_start in range(0, count, batch_size):
        if cancel_check is not None and cancel_check():
            return None
        batch_end = min(batch_start + batch_size, count)
        if progress_callback is not None:
            progress_callback(batch_start, count)
        if sample_indices is None:
            totals += accumulate_mdf_totals_range(resampled, batch_start, batch_end)
        else:
            parallel_chunks_range(
                compute_sampled_mdf_totals_chunk,
                batch_start,
                batch_end,
                resampled,
                sample_indices,
                totals,
            )
    return file_io._refine_historical_medoid_candidates(
        resampled, totals, sample_indices, batch_size, cancel_check
    )


def _compute_centroid_math(streamlines, nb_points=100, ids=None, cancelled=None):
    """Accumulate aligned resampled fibers in original ID order."""
    from .._numba_aot import (
        accumulate_aligned, accumulate_centroid_chunk, accumulate_centroid_chunk_f64,
    )

    if ids is None:
        ids = np.arange(len(streamlines), dtype=np.int64)
    else:
        ids = np.ascontiguousarray(ids, dtype=np.int64)
    if not len(ids):
        return None

    def resample(index):
        line = np.ascontiguousarray(streamlines[index], dtype=np.float64)
        return _resample_streamline_numba(line, nb_points)

    if cancelled and cancelled():
        return None
    ref = resample(ids[0])
    total = ref.copy()
    data = getattr(streamlines, "_data", None)
    if (data is not None and data.ndim == 2 and data.shape[1] == 3
            and data.flags.c_contiguous and data.dtype in (np.float32, np.float64)
            and hasattr(streamlines, "_offsets") and hasattr(streamlines, "_lengths")):
        if ids.min() < 0 or ids.max() >= len(streamlines):
            raise IndexError("Centroid streamline ID is outside the tractogram.")
        kernel = (accumulate_centroid_chunk if data.dtype == np.float32
                  else accumulate_centroid_chunk_f64)
        offsets = np.ascontiguousarray(streamlines._offsets, dtype=np.int64)
        lengths = np.ascontiguousarray(streamlines._lengths, dtype=np.int64)
        for start in range(1, len(ids), 1024):
            if cancelled and cancelled():
                return None
            end = min(start + 1024, len(ids))
            kernel(data, offsets, lengths, ids, ref, total, start, end)
    else:
        for index in ids[1:]:
            if cancelled and cancelled():
                return None
            accumulate_aligned(ref, resample(index), total)
    return total / len(ids)
