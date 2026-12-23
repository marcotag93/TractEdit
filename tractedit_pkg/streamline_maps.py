"""Local streamline directions and scalar sampling in scanner RAS millimetres."""

import nibabel as nib
import numpy as np
from nibabel.streamlines import ArraySequence
from scipy.ndimage import map_coordinates


_CHUNK = 262_144


def endpoint_colors(points, offsets, lengths):
    """Repeat each streamline's endpoint DEC colour at its vertices."""
    starts = offsets[:-1]
    stops = offsets[1:]
    if not lengths.all():
        nonempty = lengths > 0
        starts, stops, lengths = starts[nonempty], stops[nonempty], lengths[nonempty]
    directions = points[stops - 1] - points[starts]
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    valid = np.isfinite(norms) & (norms > 0)
    colors = np.where(valid, np.abs(directions) / np.where(valid, norms, 1.0), 0.0)
    return np.repeat((colors * 255).astype(np.uint8), lengths, axis=0)


def local_tangent_colors(points, offsets):
    """Compute one-sided endpoint and centred interior DEC within each line."""
    colors = np.empty((len(points), 3), dtype=np.uint8)
    for start in range(0, len(points), _CHUNK):
        stop = min(start + _CHUNK, len(points))
        ids = np.arange(start, stop)
        before = np.maximum(ids - 1, 0)
        after = np.minimum(ids + 1, len(points) - 1)
        boundaries = offsets[offsets.searchsorted(start):offsets.searchsorted(stop, 'right')]
        first = boundaries[boundaries < stop] - start
        last = boundaries[boundaries > start] - start - 1
        before[first] = ids[first]
        after[last] = ids[last]
        directions = np.abs(points[after] - points[before])
        norm = np.linalg.norm(directions, axis=1, keepdims=True)
        valid = np.isfinite(norm) & (norm > 0)
        directions = np.where(valid, directions / np.where(valid, norm, 1.0), 0.0)
        colors[start:stop] = np.rint(directions * 255)
    return colors


def point_sequence(values, lengths):
    sequence = ArraySequence()
    sequence._data = values.reshape(-1, 1)
    sequence._lengths = np.asarray(lengths, dtype=np.intp)
    sequence._offsets = sequence._lengths.cumsum() - sequence._lengths
    if len(values) != sequence._lengths.sum():
        raise ValueError("Sample count does not match tractogram vertices")
    return sequence


def sample_scalar_map(path, lines, cancelled):
    image = nib.load(path, mmap=False)
    if (not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image))
            or len(image.shape) != 3 or any(dim <= 0 for dim in image.shape)
            or image.get_data_dtype().kind not in "iuf"):
        raise ValueError("Select a real-valued 3D scalar NIfTI map.")
    scale = {"meter": 1000., "mm": 1., "micron": 0.001, "unknown": 1.}
    affine = image.affine.copy()
    affine[:3] *= scale.get(image.header.get_xyzt_units()[0], 1.0)
    if not np.isfinite(affine).all() or not np.allclose(affine[3], [0, 0, 0, 1]):
        raise ValueError("Invalid NIfTI spatial affine.")
    inverse = np.linalg.inv(affine)
    if cancelled():
        return None
    data = np.asanyarray(image.dataobj)
    if data.dtype == np.float16:
        data = data.astype(np.float32)
    if hasattr(lines, "_lengths"):
        lengths = np.asarray(lines._lengths, dtype=np.int64)
        offsets = np.asarray(lines._offsets, dtype=np.int64)
        ends = lengths.cumsum(dtype=np.int64)
        compact = np.array_equal(offsets, ends - lengths)
    else:
        lengths = np.asarray([len(line) for line in lines], dtype=np.int64)
        ends = lengths.cumsum(dtype=np.int64)
        lines = ArraySequence(lines)
        offsets = np.asarray(lines._offsets, dtype=np.int64)
        compact = True
    values = np.empty(int(ends[-1]) if len(ends) else 0, dtype=np.float64)
    for start in range(0, len(values), _CHUNK):
        if cancelled():
            return None
        stop = min(start + _CHUNK, len(values))
        if compact:
            points = lines._data[start:stop]
        else:
            ids = np.arange(start, stop, dtype=np.int64)
            rows = ends.searchsorted(ids, side="right")
            points = lines._data[offsets[rows] + ids - (ends[rows] - lengths[rows])]
        voxels = nib.affines.apply_affine(inverse, points)
        map_coordinates(data, voxels.T, output=values[start:stop], order=1,
                        mode="constant", cval=np.nan, prefilter=False)
    return point_sequence(values, lengths)
