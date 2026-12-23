"""Atlas labels and symmetric endpoint connection counts."""

import nibabel as nib
import numpy as np


def _atlas_labels(values):
    values = np.asarray(values)
    if values.dtype.kind == "f":
        if not np.isfinite(values).all():
            raise ValueError("Parcellation labels must be finite.")
        values = np.rint(values)
    elif values.dtype.kind not in "biu":
        raise ValueError("Parcellation labels must be real numbers.")
    if values.size and not np.can_cast(values.dtype, np.int32, casting="safe"):
        limits = np.iinfo(np.int32)
        if values.min().item() < limits.min or values.max().item() > limits.max:
            raise ValueError("Parcellation labels exceed the int32 range.")
    return values


def read_atlas(dataobj, block_bytes=4 * 1024 * 1024) -> np.ndarray:
    """Read a file proxy sequentially into the native kernel's final layout."""
    if not isinstance(dataobj, nib.arrayproxy.ArrayProxy) or len(dataobj.shape) != 3:
        return np.asarray(_atlas_labels(dataobj), dtype=np.int32, order="C")
    from nibabel.openers import ImageOpener

    shape = dataobj.shape
    axis = 2 if dataobj.order == "F" else 0
    plane_size = int(np.prod(shape)) // shape[axis]
    # Scaling can promote stored integers to float64. A single plane is the
    # minimum sequential unit, even if an unusually large plane exceeds budget.
    width = max(
        1, block_bytes // (plane_size * max(8, dataobj.dtype.itemsize))
    )
    result = np.empty(shape, dtype=np.int32, order="C")
    spec = (shape, dataobj.dtype, dataobj.offset, dataobj.slope, dataobj.inter)
    # One explicitly scoped stream avoids repeated decompression for .nii.gz.
    with ImageOpener(dataobj.file_like) as stream:
        proxy = nib.arrayproxy.ArrayProxy(stream, spec, mmap=False, order=dataobj.order)
        for start in range(0, shape[axis], width):
            slices = [slice(None)] * 3
            slices[axis] = slice(start, min(start + width, shape[axis]))
            slices = tuple(slices)
            result[slices] = _atlas_labels(proxy[slices])
    return result


def count_connections(start_labels, end_labels, nonzero_labels):
    n_labels = len(nonzero_labels)
    matrix = np.zeros((n_labels, n_labels), dtype=np.int32)
    paired = (start_labels > 0) & (end_labels > 0)
    starts = np.searchsorted(nonzero_labels, start_labels[paired])
    ends = np.searchsorted(nonzero_labels, end_labels[paired])
    np.add.at(matrix, (starts, ends), 1)
    off_diagonal = starts != ends
    np.add.at(matrix, (ends[off_diagonal], starts[off_diagonal]), 1)
    return matrix
