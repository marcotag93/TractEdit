"""Nearest labelled voxel centre within a physical sphere."""

import numpy as np


def compute_radial_labels_chunk(points, voxel_points, affine, extent, atlas,
                                radius, exclude_wm, labels, start, stop):
    dim0 = atlas.shape[0]
    dim1 = atlas.shape[1]
    dim2 = atlas.shape[2]
    e0 = extent[0]
    e1 = extent[1]
    e2 = extent[2]
    radius_sq = radius * radius
    for row in range(start, stop):
        label = labels[row]
        if label > 0 and not (exclude_wm and (label == 2 or label == 41)):
            continue
        labels[row] = 0
        px = points[row, 0]
        py = points[row, 1]
        pz = points[row, 2]
        cx = voxel_points[row, 0]
        cy = voxel_points[row, 1]
        cz = voxel_points[row, 2]
        if not (
            np.isfinite(px) and np.isfinite(py) and np.isfinite(pz)
            and np.isfinite(cx) and np.isfinite(cy) and np.isfinite(cz)
        ):
            continue
        lo0_f = np.ceil(cx - e0 - 1e-9)
        hi0_f = np.floor(cx + e0 + 1e-9)
        lo1_f = np.ceil(cy - e1 - 1e-9)
        hi1_f = np.floor(cy + e1 + 1e-9)
        lo2_f = np.ceil(cz - e2 - 1e-9)
        hi2_f = np.floor(cz + e2 + 1e-9)
        if (
            hi0_f < 0.0 or lo0_f > dim0 - 1
            or hi1_f < 0.0 or lo1_f > dim1 - 1
            or hi2_f < 0.0 or lo2_f > dim2 - 1
        ):
            continue
        lo0 = 0 if lo0_f < 0.0 else int(lo0_f)
        hi0 = dim0 - 1 if hi0_f > dim0 - 1 else int(hi0_f)
        lo1 = 0 if lo1_f < 0.0 else int(lo1_f)
        hi1 = dim1 - 1 if hi1_f > dim1 - 1 else int(hi1_f)
        lo2 = 0 if lo2_f < 0.0 else int(lo2_f)
        hi2 = dim2 - 1 if hi2_f > dim2 - 1 else int(hi2_f)
        if lo0 > hi0 or lo1 > hi1 or lo2 > hi2:
            continue
        best = radius_sq
        for i in range(lo0, hi0 + 1):
            for j in range(lo1, hi1 + 1):
                for k in range(lo2, hi2 + 1):
                    candidate = atlas[i, j, k]
                    if candidate <= 0 or (exclude_wm and (candidate == 2 or candidate == 41)):
                        continue
                    dx = affine[0, 0] * i + affine[0, 1] * j + affine[0, 2] * k + affine[0, 3] - px
                    dy = affine[1, 0] * i + affine[1, 1] * j + affine[1, 2] * k + affine[1, 3] - py
                    dz = affine[2, 0] * i + affine[2, 1] * j + affine[2, 2] * k + affine[2, 3] - pz
                    squared = dx * dx + dy * dy + dz * dz
                    if squared < best or (squared == best and (labels[row] == 0 or candidate < labels[row])):
                        best = squared
                        labels[row] = candidate
