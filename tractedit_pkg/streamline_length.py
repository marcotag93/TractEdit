"""Physical lengths along the original scanner-RAS polylines, in millimetres."""

import math

import numpy as np


_BLOCK_POINTS = 65536


def validate_length_bounds(bounds):
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2 or not any(
        value is not None for value in bounds
    ):
        raise ValueError("Specify a minimum or maximum streamline length.")
    minimum, maximum = bounds
    for bound in (minimum, maximum):
        if bound is not None and (
            type(bound) not in (int, float)
            or not math.isfinite(bound)
            or bound < 0
            or math.copysign(1.0, bound) < 0
        ):
            raise ValueError("Enter a finite, non-negative length.")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError("Minimum must be less than or equal to maximum.")


def _segment_lengths(points):
    delta = np.subtract(points[1:], points[:-1], dtype=np.float64)
    return np.sqrt(np.einsum("ij,ij->i", delta, delta))


def measure_lengths(streamlines, checkpoint=lambda: None):
    """Measure validated input in bounded blocks, respecting gaps between lines."""
    result = np.zeros(len(streamlines), dtype=np.float64)
    offsets = getattr(streamlines, "_offsets", None)
    start = 0
    while start < len(result):
        checkpoint()
        stop = start + 1
        if offsets is not None:
            first = int(offsets[start])
            stop = start + max(
                1, int(offsets[start:].searchsorted(first + _BLOCK_POINTS, side="left"))
            )
            if stop > start + 1 and (
                int(offsets[stop - 1]) + int(streamlines._lengths[stop - 1])
                > first + _BLOCK_POINTS
            ):
                stop -= 1
            counts = streamlines._lengths[start:stop]
            last = int(offsets[stop - 1]) + int(counts[-1])
            if 0 < last - first <= _BLOCK_POINTS and np.all(counts > 0) and (
                np.all(offsets[start + 1:stop] - offsets[start:stop - 1] == counts[:-1])
            ):
                # Break inter-line segments before reducing each polyline.
                ends = np.cumsum(counts, dtype=np.intp) - 1
                distances = np.empty(last - first, dtype=np.float64)
                distances[:-1] = _segment_lengths(streamlines._data[first:last])
                distances[ends] = 0
                starts = (offsets[start:stop] - first).astype(np.intp, copy=False)
                result[start:stop] = np.add.reduceat(distances, starts)
                start = stop
                continue
        for line_id in range(start, stop):
            checkpoint()
            line = streamlines[line_id]
            for index in range(0, len(line) - 1, _BLOCK_POINTS):
                checkpoint()
                points = line[index:index + _BLOCK_POINTS + 1]
                result[line_id] += _segment_lengths(points).sum()
        start = stop
    return result


def matching_ids(lengths, bounds):
    minimum, maximum = bounds
    if maximum is None:
        return np.flatnonzero(lengths >= minimum)
    mask = lengths <= maximum
    if minimum is not None:
        mask &= lengths >= minimum
    return np.flatnonzero(mask)
