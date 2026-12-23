"""Endpoint assignment and symmetric edge statistics in scanner RAS."""

import numpy as np
from nibabel.affines import apply_affine
from scipy.spatial import cKDTree


def radial_labels(atlas, affine, points, direct, radius, excluded, cancelled):
    from ... import _numba_aot

    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Radial search radius must be a non-negative finite number.")
    excluded_list = [int(v) for v in excluded]
    excluded_set = set(excluded_list)
    kernel = getattr(_numba_aot, "compute_radial_labels_chunk", None)
    labels = np.array(direct, dtype=np.int32, order="C", copy=True)
    if kernel is not None and (not excluded_set or excluded_set == {2, 41}):
        atlas_i32 = np.ascontiguousarray(atlas, dtype=np.int32)
        points = np.ascontiguousarray(points, dtype=np.float64)
        affine = np.ascontiguousarray(affine, dtype=np.float64)
        inverse = np.linalg.inv(affine)
        extent = float(radius) * np.linalg.norm(inverse[:3, :3], axis=1)
        for start in range(0, len(points), 8192):
            if cancelled():
                return None
            stop = min(start + 8192, len(points))
            block = points[start:stop]
            voxels = np.ascontiguousarray(apply_affine(inverse, block))
            kernel(block, voxels, affine, extent, atlas_i32, float(radius), bool(excluded_set),
                   labels[start:stop], 0, len(block))
        return labels
    missing = (labels <= 0) | np.isin(labels, excluded_list)
    labels[missing] = 0
    if not missing.any():
        return labels
    targets = np.asarray(points)[missing]
    best = np.full(len(targets), np.nextafter(float(radius), np.inf))
    assigned = np.zeros(len(targets), dtype=labels.dtype)
    # Bound voxel-centre/tree storage independently of the size of the atlas.
    width = max(1, 262144 // max(1, atlas.shape[1] * atlas.shape[2]))
    for start in range(0, atlas.shape[0], width):
        if cancelled():
            return None
        slab = atlas[start:start + width]
        indices = np.argwhere((slab > 0) & ~np.isin(slab, excluded_list))
        if not len(indices):
            continue
        indices[:, 0] += start
        centres = apply_affine(affine, indices)
        lo, hi = centres.min(axis=0) - radius, centres.max(axis=0) + radius
        rows = np.flatnonzero(((targets >= lo) & (targets <= hi)).all(axis=1))
        if not len(rows):
            continue
        tree = cKDTree(centres)
        limit = np.nextafter(float(radius), np.inf)
        distances, nearest = tree.query(targets[rows], k=2, distance_upper_bound=limit)
        hit = distances[:, 0] <= radius
        rows, distances, nearest = rows[hit], distances[hit], nearest[hit]
        candidate = atlas[tuple(indices[nearest[:, 0]].T)]
        for tie in np.flatnonzero(distances[:, 0] == distances[:, 1]):
            tied = tree.query_ball_point(targets[rows[tie]], np.nextafter(distances[tie, 0], np.inf))
            offsets = centres[tied] - targets[rows[tie]]
            squared = np.einsum("ij,ij->i", offsets, offsets)
            closest = np.asarray(tied)[squared == squared.min()]
            candidate[tie] = atlas[tuple(indices[closest].T)].min()
        distance = distances[:, 0]
        better = (distance < best[rows]) | ((distance == best[rows]) & (candidate < assigned[rows]))
        best[rows[better]] = distance[better]
        assigned[rows[better]] = candidate[better]
    labels[missing] = assigned
    return labels


def edge_matrix(starts, ends, ids, field, mode, cancelled):
    labels = np.union1d(starts, ends)
    labels = labels[labels > 0]
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int32 if mode == "count" else float)
    counts = np.zeros_like(matrix, dtype=np.int64) if mode == "mean" else None
    field_array = np.asarray(field) if mode == "sum" else None
    for offset in range(0, len(ids), 8192):
        if cancelled():
            return None
        block = slice(offset, offset + 8192)
        valid = (starts[block] > 0) & (ends[block] > 0)
        rows = ids[block][valid]
        i, j = np.searchsorted(labels, [starts[block][valid], ends[block][valid]])
        if mode == "mean":
            values = np.empty(len(rows), dtype=np.float64)
            keep = np.zeros(len(rows), dtype=bool)
            for idx, row in enumerate(rows):
                arr = np.asarray(field[int(row)], dtype=np.float64)
                if np.isinf(arr).any():
                    raise ValueError("The chosen field contains invalid streamline weights.")
                finite = arr[np.isfinite(arr)]
                if finite.size:
                    values[idx] = float(np.mean(finite, dtype=np.float64))
                    keep[idx] = True
            if not keep.all():
                i, j, values = i[keep], j[keep], values[keep]
        elif mode == "sum":
            values = field_array[rows].reshape(-1).astype(float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("The chosen field contains invalid streamline weights.")
        else:
            values = np.ones(len(rows), dtype=np.int32)
        i, j = np.minimum(i, j), np.maximum(i, j)
        np.add.at(matrix, (i, j), values)
        if counts is not None:
            np.add.at(counts, (i, j), 1)
    if counts is not None:
        np.divide(matrix, counts, out=matrix, where=counts > 0)
    for row in range(1, len(labels)):
        matrix[row, :row] = matrix[:row, row]
    return labels, matrix
