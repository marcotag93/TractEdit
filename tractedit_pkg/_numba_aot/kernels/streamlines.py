# -*- coding: utf-8 -*-

"""Streamline, ROI, MDF, and parcellation AOT kernels for TractEdit."""

from __future__ import annotations

import numpy as np
from numba.pycc import CC
from numba.extending import register_jitable


@register_jitable
def _clip_axis(start, delta, lower, upper, enter, leave):
    """Clip [enter, leave] along one axis of an axis-aligned box."""
    if not np.isfinite(delta):
        return 1.0, 0.0
    if delta == 0.0:
        if not (lower <= start <= upper):
            return 1.0, 0.0
        return enter, leave
    first = (lower - start) / delta
    last = (upper - start) / delta
    if first > last:
        first, last = last, first
    if first > enter:
        enter = first
    if last < leave:
        leave = last
    return enter, leave


@register_jitable
def _clip_segment(sx, sy, sz, dx, dy, dz, lx, ly, lz, ux, uy, uz):
    """Return the segment parameter interval inside an axis-aligned box."""
    enter, leave = _clip_axis(sx, dx, lx, ux, 0.0, 1.0)
    if enter > leave:
        return enter, leave
    enter, leave = _clip_axis(sy, dy, ly, uy, enter, leave)
    if enter > leave:
        return enter, leave
    return _clip_axis(sz, dz, lz, uz, enter, leave)


@register_jitable
def _clip_oriented_axis(start, delta, lower, upper, enter, leave):
    if not (np.isfinite(start) and np.isfinite(delta)):
        return 1.0, 0.0
    if abs(delta) < 1e-15:
        if not (lower <= start <= upper):
            return 1.0, 0.0
        return enter, leave
    first = (lower - start) / delta
    last = (upper - start) / delta
    if not (np.isfinite(first) and np.isfinite(last)):
        return 1.0, 0.0
    if first > last:
        first, last = last, first
    if first > enter:
        enter = first
    if last < leave:
        leave = last
    return enter, leave


def register_streamline_kernels(compiler: CC) -> None:
    """Register streamline, ROI, MDF, and endpoint-labeling AOT kernels."""

    # -- Streamline resampling ------------------------------------------

    @register_jitable
    def resample_into(streamline, result, cum_dists):
        nb_points = len(result)
        n_pts = streamline.shape[0]

        if n_pts == 0:
            raise ValueError("Cannot resample an empty streamline.")
        for point_index in range(n_pts):
            for axis in range(3):
                if not np.isfinite(streamline[point_index, axis]):
                    raise ValueError("Streamline coordinates must be finite.")

        if n_pts == 1:
            for i in range(nb_points):
                result[i, 0] = streamline[0, 0]
                result[i, 1] = streamline[0, 1]
                result[i, 2] = streamline[0, 2]
            return

        # Cumulative arc-length distances
        cum_dists[0] = 0.0
        for i in range(1, n_pts):
            dx = np.float64(streamline[i, 0]) - np.float64(streamline[i - 1, 0])
            dy = np.float64(streamline[i, 1]) - np.float64(streamline[i - 1, 1])
            dz = np.float64(streamline[i, 2]) - np.float64(streamline[i - 1, 2])
            cum_dists[i] = cum_dists[i - 1] + np.sqrt(dx * dx + dy * dy + dz * dz)

        total_length = cum_dists[n_pts - 1]
        if total_length == 0:
            for i in range(nb_points):
                result[i, 0] = streamline[0, 0]
                result[i, 1] = streamline[0, 1]
                result[i, 2] = streamline[0, 2]
            return

        # Interpolate at uniform arc-length intervals
        for i in range(nb_points):
            target_dist = total_length * i / (nb_points - 1)

            # Binary search: cum_dists is monotonically non-decreasing,
            # find the first index where cum_dists >= target_dist.
            lo = 0
            hi = n_pts - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if cum_dists[mid] < target_dist:
                    lo = mid + 1
                else:
                    hi = mid
            # seg_idx is the segment start: one before the found index
            seg_idx = lo - 1 if lo > 0 else 0

            seg_start = cum_dists[seg_idx]
            seg_end = cum_dists[seg_idx + 1] if seg_idx + 1 < n_pts else seg_start
            seg_len = seg_end - seg_start

            t = (target_dist - seg_start) / seg_len if seg_len > 0 else 0.0

            result[i, 0] = np.float64(streamline[seg_idx, 0]) + t * (
                np.float64(streamline[seg_idx + 1, 0]) - np.float64(streamline[seg_idx, 0])
            )
            result[i, 1] = np.float64(streamline[seg_idx, 1]) + t * (
                np.float64(streamline[seg_idx + 1, 1]) - np.float64(streamline[seg_idx, 1])
            )
            result[i, 2] = np.float64(streamline[seg_idx, 2]) + t * (
                np.float64(streamline[seg_idx + 1, 2]) - np.float64(streamline[seg_idx, 2])
            )

    @compiler.export(
        "resample_streamline",
        "float64[:,::1](float64[:,::1], int64)",
    )
    def resample_streamline(streamline, nb_points):
        """Resample a streamline to *nb_points* using linear interpolation."""
        if nb_points < 2:
            raise ValueError("Resampling requires at least two output points.")
        result = np.empty((nb_points, 3), dtype=np.float64)
        resample_into(streamline, result, np.empty(len(streamline), dtype=np.float64))
        return result

    # -- ROI-streamline intersection ------------------------------------

    @compiler.export(
        "check_streamline_roi_intersection",
        "boolean(float64[:,::1], float64[:,::1], float64[::1],"
        " uint8[:,:,::1], int64[::1])",
    )
    @register_jitable
    def check_streamline_roi_intersection(streamline, R, T, roi_data, dims):
        """Traverse original segments in voxel coordinates, clipped to the grid."""
        dim0 = dims[0]
        dim1 = dims[1]
        dim2 = dims[2]
        if dim0 <= 0 or dim1 <= 0 or dim2 <= 0:
            return False
        upper0 = dim0 - 0.5
        upper1 = dim1 - 0.5
        upper2 = dim2 - 0.5
        previous_valid = False
        previous_cell_valid = False
        px = 0.0
        py = 0.0
        pz = 0.0
        prev_ix = 0
        prev_iy = 0
        prev_iz = 0

        for i in range(len(streamline)):
            sx = streamline[i, 0]
            sy = streamline[i, 1]
            sz = streamline[i, 2]
            cx = sx * R[0, 0] + sy * R[1, 0] + sz * R[2, 0] + T[0]
            cy = sx * R[0, 1] + sy * R[1, 1] + sz * R[2, 1] + T[1]
            cz = sx * R[0, 2] + sy * R[1, 2] + sz * R[2, 2] + T[2]
            if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(cz)):
                previous_valid = False
                previous_cell_valid = False
                continue

            cell_valid = (
                -1e15 < cx < 1e15 and -1e15 < cy < 1e15 and -1e15 < cz < 1e15
            )
            ix = 0
            iy = 0
            iz = 0
            if cell_valid:
                ix = int(np.rint(cx))
                iy = int(np.rint(cy))
                iz = int(np.rint(cz))
                if 0 <= ix < dim0 and 0 <= iy < dim1 and 0 <= iz < dim2:
                    if roi_data[ix, iy, iz]:
                        return True

            if previous_valid and not (
                previous_cell_valid
                and cell_valid
                and abs(ix - prev_ix) + abs(iy - prev_iy) + abs(iz - prev_iz) <= 1
            ):
                dx = cx - px
                dy = cy - py
                dz = cz - pz
                enter, leave = _clip_segment(
                    px, py, pz, dx, dy, dz,
                    -0.5, -0.5, -0.5, upper0, upper1, upper2,
                )
                if enter < leave:
                    c0 = px + enter * dx
                    if dx == 0.0:
                        cell0 = int(np.rint(c0))
                        t0 = np.inf
                        step0 = 0
                    else:
                        cell0 = int(np.floor(c0 + 0.5))
                        if cell0 < 0:
                            cell0 = 0
                        elif cell0 >= dim0:
                            cell0 = dim0 - 1
                        step0 = 1 if dx > 0.0 else -1
                        t0 = (cell0 + 0.5 * step0 - px) / dx

                    c1 = py + enter * dy
                    if dy == 0.0:
                        cell1 = int(np.rint(c1))
                        t1 = np.inf
                        step1 = 0
                    else:
                        cell1 = int(np.floor(c1 + 0.5))
                        if cell1 < 0:
                            cell1 = 0
                        elif cell1 >= dim1:
                            cell1 = dim1 - 1
                        step1 = 1 if dy > 0.0 else -1
                        t1 = (cell1 + 0.5 * step1 - py) / dy

                    c2 = pz + enter * dz
                    if dz == 0.0:
                        cell2 = int(np.rint(c2))
                        t2 = np.inf
                        step2 = 0
                    else:
                        cell2 = int(np.floor(c2 + 0.5))
                        if cell2 < 0:
                            cell2 = 0
                        elif cell2 >= dim2:
                            cell2 = dim2 - 1
                        step2 = 1 if dz > 0.0 else -1
                        t2 = (cell2 + 0.5 * step2 - pz) / dz

                    while (
                        0 <= cell0 < dim0
                        and 0 <= cell1 < dim1
                        and 0 <= cell2 < dim2
                    ):
                        next_t = t0 if t0 < t1 else t1
                        if t2 < next_t:
                            next_t = t2
                        if next_t > enter and roi_data[cell0, cell1, cell2]:
                            return True
                        if next_t >= leave:
                            break
                        if t0 == next_t:
                            cell0 += step0
                            t0 = (cell0 + 0.5 * step0 - px) / dx
                        if t1 == next_t:
                            cell1 += step1
                            t1 = (cell1 + 0.5 * step1 - py) / dy
                        if t2 == next_t:
                            cell2 += step2
                            t2 = (cell2 + 0.5 * step2 - pz) / dz
                        if next_t > enter:
                            enter = next_t

            px = cx
            py = cy
            pz = cz
            prev_ix = ix
            prev_iy = iy
            prev_iz = iz
            previous_valid = True
            previous_cell_valid = cell_valid

        return False

    @compiler.export(
        "check_roi_intersection_chunk",
        "void(float32[:,::1], int64[::1], int64[::1], int64[::1], float64[:,::1],"
        " float64[::1], uint8[:,:,::1], int64[::1], boolean[::1], int64, int64)",
    )
    @compiler.export(
        "check_roi_intersection_chunk_f64",
        "void(float64[:,::1], int64[::1], int64[::1], int64[::1], float64[:,::1],"
        " float64[::1], uint8[:,:,::1], int64[::1], boolean[::1], int64, int64)",
    )
    def check_roi_intersection_chunk(data, offsets, lengths, ids, R, T, mask,
                                     dims, hits, start_i, end_i):
        for i in range(start_i, end_i):
            index = ids[i]
            start = offsets[index]
            hits[i] = check_streamline_roi_intersection(
                data[start:start + lengths[index]], R, T, mask, dims
            )

    # -- Centroid with MDF alignment ------------------------------------

    @compiler.export("accumulate_aligned", "void(float64[:,::1], float64[:,::1], float64[:,::1])")
    @register_jitable
    def accumulate_aligned(ref, s, centroid):
        nb_points = len(ref)
        # Direct distance
        d_direct = 0.0
        for k in range(nb_points):
            dx = ref[k, 0] - s[k, 0]
            dy = ref[k, 1] - s[k, 1]
            dz = ref[k, 2] - s[k, 2]
            d_direct += np.sqrt(dx * dx + dy * dy + dz * dz)
        d_direct /= nb_points

        # Flipped distance
        d_flipped = 0.0
        for k in range(nb_points):
            flipped_k = nb_points - 1 - k
            dx = ref[k, 0] - s[flipped_k, 0]
            dy = ref[k, 1] - s[flipped_k, 1]
            dz = ref[k, 2] - s[flipped_k, 2]
            d_flipped += np.sqrt(dx * dx + dy * dy + dz * dz)
        d_flipped /= nb_points

        # Accumulate the better-aligned version
        if d_flipped < d_direct:
            for k in range(nb_points):
                flipped_k = nb_points - 1 - k
                centroid[k, 0] += s[flipped_k, 0]
                centroid[k, 1] += s[flipped_k, 1]
                centroid[k, 2] += s[flipped_k, 2]
        else:
            for k in range(nb_points):
                centroid[k, 0] += s[k, 0]
                centroid[k, 1] += s[k, 1]
                centroid[k, 2] += s[k, 2]

    @compiler.export(
        "accumulate_centroid_chunk",
        "void(float32[:,::1], int64[::1], int64[::1], int64[::1], float64[:,::1],"
        " float64[:,::1], int64, int64)",
    )
    @compiler.export(
        "accumulate_centroid_chunk_f64",
        "void(float64[:,::1], int64[::1], int64[::1], int64[::1], float64[:,::1],"
        " float64[:,::1], int64, int64)",
    )
    def accumulate_centroid_chunk(data, offsets, lengths, ids, ref, total, start, end):
        sampled = np.empty_like(ref)
        distances = np.empty(0, dtype=np.float64)
        for i in range(start, end):
            index = ids[i]
            offset = offsets[index]
            line = data[offset:offset + lengths[index]]
            if len(line) > len(distances):
                distances = np.empty(len(line), dtype=np.float64)
            resample_into(line, sampled, distances)
            accumulate_aligned(ref, sampled, total)

    @compiler.export(
        "compute_centroid",
        "float64[:,::1](float64[:,:,::1])",
    )
    def compute_centroid(resampled):
        """Compute the mean streamline (centroid) with MDF alignment.

        Each streamline is compared to the reference (first streamline)
        in both direct and flipped orientation.  The closer alignment
        is accumulated to produce the average.
        """
        n = resampled.shape[0]
        nb_points = resampled.shape[1]

        if n == 0:
            return np.zeros((nb_points, 3), dtype=np.float64)

        ref = resampled[0]
        centroid = np.zeros((nb_points, 3), dtype=np.float64)

        # Seed with the reference streamline
        for k in range(nb_points):
            centroid[k, 0] = ref[k, 0]
            centroid[k, 1] = ref[k, 1]
            centroid[k, 2] = ref[k, 2]

        # Align and accumulate remaining streamlines
        for i in range(1, n):
            s = resampled[i]

            accumulate_aligned(ref, s, centroid)

        # Average
        for k in range(nb_points):
            centroid[k, 0] /= n
            centroid[k, 1] /= n
            centroid[k, 2] /= n

        return centroid

    # -- Bounding-box computation ---------------------------------------

    @compiler.export(
        "compute_bboxes_chunk",
        "void(float32[:,::1], int64[::1], int64[::1],"
        " float32[:,:,::1], int64, int64)",
    )
    def compute_bboxes_chunk(flat_data, offsets, lengths, bboxes, start_i, end_i):
        """Compute bounding boxes for streamlines in [start_i, end_i)."""
        for i in range(start_i, end_i):
            start = offsets[i]
            length = lengths[i]

            if length == 0:
                continue

            first_idx = start
            min_x = flat_data[first_idx, 0]
            max_x = flat_data[first_idx, 0]
            min_y = flat_data[first_idx, 1]
            max_y = flat_data[first_idx, 1]
            min_z = flat_data[first_idx, 2]
            max_z = flat_data[first_idx, 2]
            valid = np.isfinite(min_x) and np.isfinite(min_y) and np.isfinite(min_z)

            for j in range(1, length):
                idx = start + j
                x = flat_data[idx, 0]
                y = flat_data[idx, 1]
                z = flat_data[idx, 2]

                if not np.isfinite(x) or not np.isfinite(y) or not np.isfinite(z):
                    valid = False
                    continue

                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
                if z < min_z:
                    min_z = z
                if z > max_z:
                    max_z = z

            if valid:
                bboxes[i, 0, 0] = min_x
                bboxes[i, 0, 1] = min_y
                bboxes[i, 0, 2] = min_z
                bboxes[i, 1, 0] = max_x
                bboxes[i, 1, 1] = max_y
                bboxes[i, 1, 2] = max_z
            else:
                bboxes[i, 0, 0] = np.nan
                bboxes[i, 0, 1] = np.nan
                bboxes[i, 0, 2] = np.nan
                bboxes[i, 1, 0] = np.nan
                bboxes[i, 1, 1] = np.nan
                bboxes[i, 1, 2] = np.nan

    @compiler.export(
        "validate_streamlines_chunk",
        "void(float32[:,::1], int64[::1], int64[::1],"
        " uint8[::1], int64, int64)",
    )
    def validate_streamlines_chunk(flat_data, offsets, lengths, status, start_i, end_i):
        """Mark non-finite and zero-length streamlines in a packed buffer."""
        for i in range(start_i, end_i):
            start = offsets[i]
            length = lengths[i]
            if length <= 1:
                status[i] = 2
                continue

            first_x = flat_data[start, 0]
            first_y = flat_data[start, 1]
            first_z = flat_data[start, 2]
            if (
                not np.isfinite(first_x)
                or not np.isfinite(first_y)
                or not np.isfinite(first_z)
            ):
                status[i] = 1
                continue

            for j in range(1, length):
                index = start + j
                x = flat_data[index, 0]
                y = flat_data[index, 1]
                z = flat_data[index, 2]
                if not np.isfinite(x) or not np.isfinite(y) or not np.isfinite(z):
                    status[i] = 1
                    break

    # -- Batch sphere intersection --------------------------------------

    @compiler.export(
        "check_sphere_chunk",
        "void(float64[:,::1], int64[::1], float64[::1], float64,"
        " boolean[::1], int64, int64)",
    )
    def check_sphere_chunk(data, offsets, center, radius_sq, results, start_i, end_i):
        """Check sphere intersection for streamlines in [start_i, end_i)."""
        for i in range(start_i, end_i):
            start_idx = offsets[i]
            end_idx = offsets[i + 1]
            n_pts = end_idx - start_idx

            if n_pts <= 0:
                continue

            found = False

            # Fast path: check vertices
            for p in range(start_idx, end_idx):
                dx = data[p, 0] - center[0]
                dy = data[p, 1] - center[1]
                dz = data[p, 2] - center[2]
                if dx * dx + dy * dy + dz * dz < radius_sq:
                    found = True
                    break

            # Precise path: check segments
            if not found:
                for p in range(start_idx, end_idx - 1):
                    p1x = data[p, 0]
                    p1y = data[p, 1]
                    p1z = data[p, 2]
                    p2x = data[p + 1, 0]
                    p2y = data[p + 1, 1]
                    p2z = data[p + 1, 2]

                    seg_x = p2x - p1x
                    seg_y = p2y - p1y
                    seg_z = p2z - p1z

                    pc_x = center[0] - p1x
                    pc_y = center[1] - p1y
                    pc_z = center[2] - p1z

                    seg_len_sq = seg_x * seg_x + seg_y * seg_y + seg_z * seg_z
                    if seg_len_sq == 0:
                        continue

                    t = (pc_x * seg_x + pc_y * seg_y + pc_z * seg_z) / seg_len_sq
                    if t < 0:
                        t = 0.0
                    elif t > 1:
                        t = 1.0

                    cx = p1x + t * seg_x - center[0]
                    cy = p1y + t * seg_y - center[1]
                    cz = p1z + t * seg_z - center[2]

                    if cx * cx + cy * cy + cz * cz < radius_sq:
                        found = True
                        break

            results[i] = found

    # -- Batch box intersection -----------------------------------------

    @compiler.export(
        "check_box_chunk",
        "void(float64[:,::1], int64[::1], float64[::1], float64[::1],"
        " boolean[::1], int64, int64)",
    )
    def check_box_chunk(data, offsets, box_min, box_max, results, start_i, end_i):
        """Check box intersection for streamlines in [start_i, end_i)."""
        bmin0 = box_min[0]
        bmin1 = box_min[1]
        bmin2 = box_min[2]
        bmax0 = box_max[0]
        bmax1 = box_max[1]
        bmax2 = box_max[2]
        for i in range(start_i, end_i):
            start_idx = offsets[i]
            end_idx = offsets[i + 1]

            if end_idx <= start_idx:
                continue

            for j in range(start_idx, end_idx):
                x = data[j, 0]
                y = data[j, 1]
                z = data[j, 2]
                if (
                    x >= bmin0
                    and x <= bmax0
                    and y >= bmin1
                    and y <= bmax1
                    and z >= bmin2
                    and z <= bmax2
                ):
                    results[i] = True
                    break
                if j > start_idx:
                    px = data[j - 1, 0]
                    py = data[j - 1, 1]
                    pz = data[j - 1, 2]
                    enter, leave = _clip_segment(
                        px, py, pz, x - px, y - py, z - pz,
                        bmin0, bmin1, bmin2, bmax0, bmax1, bmax2,
                    )
                    if enter <= leave:
                        results[i] = True
                        break

    @compiler.export(
        "check_oriented_box_chunk",
        "void(float64[:,::1], int64[::1], float64[:,::1], float64[::1],"
        " float64[::1], float64[::1], boolean[::1], int64, int64)",
    )
    def check_oriented_box_chunk(
        data,
        offsets,
        R,
        T,
        box_min,
        box_max,
        results,
        start_i,
        end_i,
    ):
        """Check segment intersection with a voxel-oriented box."""
        for i in range(start_i, end_i):
            start_idx = offsets[i]
            end_idx = offsets[i + 1]
            if end_idx <= start_idx:
                continue

            px = py = pz = 0.0
            previous_valid = False
            found = False
            for point in range(start_idx, end_idx):
                x, y, z = data[point, 0], data[point, 1], data[point, 2]
                cx = x * R[0, 0] + y * R[1, 0] + z * R[2, 0] + T[0]
                cy = x * R[0, 1] + y * R[1, 1] + z * R[2, 1] + T[1]
                cz = x * R[0, 2] + y * R[1, 2] + z * R[2, 2] + T[2]
                if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(cz)):
                    previous_valid = False
                    continue
                if (box_min[0] <= cx <= box_max[0]
                        and box_min[1] <= cy <= box_max[1]
                        and box_min[2] <= cz <= box_max[2]):
                    found = True
                    break
                if previous_valid:
                    dx, dy, dz = cx - px, cy - py, cz - pz
                    enter, leave = _clip_oriented_axis(
                        px, dx, box_min[0], box_max[0], 0.0, 1.0
                    )
                    if enter <= leave:
                        enter, leave = _clip_oriented_axis(
                            py, dy, box_min[1], box_max[1], enter, leave
                        )
                    if enter <= leave:
                        enter, leave = _clip_oriented_axis(
                            pz, dz, box_min[2], box_max[2], enter, leave
                        )
                    if enter <= leave:
                        found = True
                        break
                px, py, pz = cx, cy, cz
                previous_valid = True
            results[i] = found

    # -- Batch resampling -----------------------------------------------

    @compiler.export(
        "resample_batch_chunk",
        "void(float64[:,::1], int64[::1], int64[::1], int64,"
        " float64[:,:,::1], int64, int64)",
    )
    def resample_batch_chunk(
        flat_data, offsets, lengths, nb_points, result, start_i, end_i
    ):
        """Resample streamlines in [start_i, end_i) into *result*."""
        for i in range(start_i, end_i):
            start = offsets[i]
            length = lengths[i]

            if length <= 1:
                if length == 1:
                    for k in range(nb_points):
                        result[i, k, 0] = flat_data[start, 0]
                        result[i, k, 1] = flat_data[start, 1]
                        result[i, k, 2] = flat_data[start, 2]
                else:
                    for k in range(nb_points):
                        result[i, k, 0] = 0.0
                        result[i, k, 1] = 0.0
                        result[i, k, 2] = 0.0
                continue

            # Cumulative distances
            cum_dists = np.zeros(length, dtype=np.float64)
            for j in range(1, length):
                idx = start + j
                idx_prev = start + j - 1
                dx = flat_data[idx, 0] - flat_data[idx_prev, 0]
                dy = flat_data[idx, 1] - flat_data[idx_prev, 1]
                dz = flat_data[idx, 2] - flat_data[idx_prev, 2]
                cum_dists[j] = cum_dists[j - 1] + np.sqrt(dx * dx + dy * dy + dz * dz)

            total_length = cum_dists[length - 1]

            if total_length == 0.0:
                for k in range(nb_points):
                    result[i, k, 0] = flat_data[start, 0]
                    result[i, k, 1] = flat_data[start, 1]
                    result[i, k, 2] = flat_data[start, 2]
                continue

            for k in range(nb_points):
                target_dist = total_length * k / (nb_points - 1)

                # Binary search: cum_dists is monotonically non-decreasing,
                # find the first index where cum_dists >= target_dist.
                lo = 0
                hi = length - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if cum_dists[mid] < target_dist:
                        lo = mid + 1
                    else:
                        hi = mid
                # seg_idx is the segment start: one before the found index
                seg_idx = lo - 1 if lo > 0 else 0

                seg_start_dist = cum_dists[seg_idx]
                seg_end_dist = (
                    cum_dists[seg_idx + 1] if seg_idx + 1 < length else seg_start_dist
                )
                seg_len = seg_end_dist - seg_start_dist

                if seg_len > 0:
                    t = (target_dist - seg_start_dist) / seg_len
                else:
                    t = 0.0

                p0 = start + seg_idx
                p1 = start + seg_idx + 1 if seg_idx + 1 < length else p0

                result[i, k, 0] = flat_data[p0, 0] + t * (
                    flat_data[p1, 0] - flat_data[p0, 0]
                )
                result[i, k, 1] = flat_data[p0, 1] + t * (
                    flat_data[p1, 1] - flat_data[p0, 1]
                )
                result[i, k, 2] = flat_data[p0, 2] + t * (
                    flat_data[p1, 2] - flat_data[p0, 2]
                )

    @compiler.export(
        "historical_mdf_row",
        "void(float64[:,:,::1], int64, int64[::1], boolean, float64[::1])",
    )
    def historical_mdf_row(resampled, index, columns, sampled, row):
        points = resampled.shape[1]
        for k in range(len(row)):
            other = columns[k] if sampled else k
            if index == other:
                row[k] = 0.0
                continue
            first, second = index, other
            if not sampled and first > second:
                first, second = second, first
            direct = flipped = 0.0
            for p in range(points):
                dx = resampled[first, p, 0] - resampled[second, p, 0]
                dy = resampled[first, p, 1] - resampled[second, p, 1]
                dz = resampled[first, p, 2] - resampled[second, p, 2]
                direct += np.sqrt(dx * dx + dy * dy + dz * dz)
                q = points - 1 - p
                dx = resampled[first, p, 0] - resampled[second, q, 0]
                dy = resampled[first, p, 1] - resampled[second, q, 1]
                dz = resampled[first, p, 2] - resampled[second, q, 2]
                flipped += np.sqrt(dx * dx + dy * dy + dz * dz)
            direct /= points
            flipped /= points
            row[k] = direct if direct < flipped else flipped

    @compiler.export(
        "accumulate_mdf_totals_chunk",
        "void(float64[:,:,::1], float64[::1], int64, int64)",
    )
    def accumulate_mdf_totals_chunk(resampled, totals, start_i, end_i):
        """Accumulate upper-triangle MDF distances into private totals."""
        n = resampled.shape[0]
        nb_points = resampled.shape[1]

        for i in range(start_i, end_i):
            for j in range(i + 1, n):
                d_direct = 0.0
                d_flipped = 0.0
                for point in range(nb_points):
                    flipped_point = nb_points - 1 - point
                    dx = resampled[i, point, 0] - resampled[j, point, 0]
                    dy = resampled[i, point, 1] - resampled[j, point, 1]
                    dz = resampled[i, point, 2] - resampled[j, point, 2]
                    d_direct += np.sqrt(dx * dx + dy * dy + dz * dz)
                    dx = resampled[i, point, 0] - resampled[j, flipped_point, 0]
                    dy = resampled[i, point, 1] - resampled[j, flipped_point, 1]
                    dz = resampled[i, point, 2] - resampled[j, flipped_point, 2]
                    d_flipped += np.sqrt(dx * dx + dy * dy + dz * dz)
                distance = min(d_direct, d_flipped) / nb_points
                totals[i] += distance
                totals[j] += distance

    @compiler.export(
        "compute_sampled_mdf_totals_chunk",
        "void(float64[:,:,::1], int64[::1], float64[::1], int64, int64)",
    )
    def compute_sampled_mdf_totals_chunk(
        resampled, sample_indices, totals, start_i, end_i
    ):
        """Compute one sampled MDF total per row without a distance matrix."""
        nb_points = resampled.shape[1]

        for i in range(start_i, end_i):
            total = 0.0
            for sample_index in sample_indices:
                if i == sample_index:
                    continue
                d_direct = 0.0
                d_flipped = 0.0
                for point in range(nb_points):
                    flipped_point = nb_points - 1 - point
                    dx = resampled[i, point, 0] - resampled[sample_index, point, 0]
                    dy = resampled[i, point, 1] - resampled[sample_index, point, 1]
                    dz = resampled[i, point, 2] - resampled[sample_index, point, 2]
                    d_direct += np.sqrt(dx * dx + dy * dy + dz * dz)
                    dx = (
                        resampled[i, point, 0]
                        - resampled[sample_index, flipped_point, 0]
                    )
                    dy = (
                        resampled[i, point, 1]
                        - resampled[sample_index, flipped_point, 1]
                    )
                    dz = (
                        resampled[i, point, 2]
                        - resampled[sample_index, flipped_point, 2]
                    )
                    d_flipped += np.sqrt(dx * dx + dy * dy + dz * dz)
                total += min(d_direct, d_flipped) / nb_points
            totals[i] = total

    # -- Endpoint labeling ----------------------------------------------
    from .radial import compute_radial_labels_chunk

    compiler.export(
        "compute_radial_labels_chunk",
        "void(float64[:,::1], float64[:,::1], float64[:,::1], float64[::1],"
        " int32[:,:,::1], float64, boolean, int32[::1], int64, int64)",
    )(compute_radial_labels_chunk)

    @compiler.export(
        "compute_labels_chunk",
        "void(float64[:,::1], float64[:,::1], float64[:,::1],"
        " float64[::1], int32[:,:,::1], int64[::1],"
        " int32[::1], int32[::1], int64, int64)",
    )
    def compute_labels_chunk(
        start_points,
        end_points,
        inv_3x3,
        inv_offset,
        parcellation,
        dims,
        start_labels,
        end_labels,
        start_i,
        end_i,
    ):
        """Label endpoints for streamlines in [start_i, end_i)."""
        for i in range(start_i, end_i):
            # Transform start point to voxel coordinates
            sx = (
                inv_3x3[0, 0] * start_points[i, 0]
                + inv_3x3[0, 1] * start_points[i, 1]
                + inv_3x3[0, 2] * start_points[i, 2]
                + inv_offset[0]
            )
            sy = (
                inv_3x3[1, 0] * start_points[i, 0]
                + inv_3x3[1, 1] * start_points[i, 1]
                + inv_3x3[1, 2] * start_points[i, 2]
                + inv_offset[1]
            )
            sz = (
                inv_3x3[2, 0] * start_points[i, 0]
                + inv_3x3[2, 1] * start_points[i, 1]
                + inv_3x3[2, 2] * start_points[i, 2]
                + inv_offset[2]
            )

            vx_s = int(np.round(sx))
            vy_s = int(np.round(sy))
            vz_s = int(np.round(sz))

            if 0 <= vx_s < dims[0] and 0 <= vy_s < dims[1] and 0 <= vz_s < dims[2]:
                start_labels[i] = parcellation[vx_s, vy_s, vz_s]
            else:
                start_labels[i] = 0

            # Transform end point to voxel coordinates
            ex = (
                inv_3x3[0, 0] * end_points[i, 0]
                + inv_3x3[0, 1] * end_points[i, 1]
                + inv_3x3[0, 2] * end_points[i, 2]
                + inv_offset[0]
            )
            ey = (
                inv_3x3[1, 0] * end_points[i, 0]
                + inv_3x3[1, 1] * end_points[i, 1]
                + inv_3x3[1, 2] * end_points[i, 2]
                + inv_offset[1]
            )
            ez = (
                inv_3x3[2, 0] * end_points[i, 0]
                + inv_3x3[2, 1] * end_points[i, 1]
                + inv_3x3[2, 2] * end_points[i, 2]
                + inv_offset[2]
            )

            vx_e = int(np.round(ex))
            vy_e = int(np.round(ey))
            vz_e = int(np.round(ez))

            if 0 <= vx_e < dims[0] and 0 <= vy_e < dims[1] and 0 <= vz_e < dims[2]:
                end_labels[i] = parcellation[vx_e, vy_e, vz_e]
            else:
                end_labels[i] = 0
