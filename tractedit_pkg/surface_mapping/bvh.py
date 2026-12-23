"""Flat triangle hierarchy for the intersection broad phase."""

import numpy as np
from scipy.spatial import cKDTree

from .models import QUERY_CHUNK_ITEMS, _check_cancel
from .queries import candidate_blocks


class SegmentCandidates:
    leaf_size = 8

    def __init__(self, geometry, cancel):
        self.geometry = geometry
        count = len(geometry.triangles)
        self.boxes = np.empty((count, 12))
        self.rows = np.empty(QUERY_CHUNK_ITEMS, dtype=np.int64)
        for start in range(0, count, QUERY_CHUNK_ITEMS):
            _check_cancel(cancel)
            block = slice(start, start + QUERY_CHUNK_ITEMS)
            points = geometry.points_ras[geometry.triangles[block]]
            lo, hi = points.min(axis=1), points.max(axis=1)
            # Relaxed barycentrics and dominant-axis coplanar projection.
            tol = geometry.barycentric_tolerances[block].sum(axis=1)[:, None]
            pad = (hi - lo) * tol + 2 * geometry.epsilon_mm
            self.boxes[block] = np.column_stack((lo, hi, lo - pad, hi + pad))
        centres = self.boxes[:, :3] * 0.5 + self.boxes[:, 3:6] * 0.5
        self.order = np.asarray(cKDTree(centres, leafsize=self.leaf_size).indices,
                                dtype=np.int64)
        n = (count + self.leaf_size - 1) // self.leaf_size
        leaves = 1 << (n - 1).bit_length()
        self.nodes = np.empty((2 * leaves, 6))
        self.nodes[:, :3] = np.inf
        self.nodes[:, 3:] = -np.inf
        starts = np.arange(0, count, self.leaf_size)
        self.nodes[leaves:leaves + n, :3] = np.minimum.reduceat(
            self.boxes[self.order, 6:9], starts, axis=0
        )
        self.nodes[leaves:leaves + n, 3:] = np.maximum.reduceat(
            self.boxes[self.order, 9:], starts, axis=0
        )
        while leaves > 1:
            _check_cancel(cancel)
            children = self.nodes[leaves:2 * leaves]
            parents = self.nodes[leaves // 2:leaves]
            parents[:, :3] = np.minimum(children[::2, :3], children[1::2, :3])
            parents[:, 3:] = np.maximum(children[::2, 3:], children[1::2, 3:])
            leaves //= 2

    def segments(self, points, cancel):
        from .._numba_aot import bvh_segments

        offsets = np.empty(len(points), dtype=np.int64)
        epsilon = self.geometry.epsilon_mm
        first = 0
        while first < len(points) - 1:
            _check_cancel(cancel)
            offsets[first] = 0
            rows = self.rows
            stop = bvh_segments(points, epsilon, self.nodes, self.boxes, self.order,
                                self.leaf_size, first, offsets, rows)
            # Preserve the locator's boundary semantics for tolerance-only candidates.
            if offsets[first + 1] < 0:
                p, q = points[first:first + 2]
                yield first, candidate_blocks(self.geometry, np.minimum(p, q) - epsilon,
                                              np.maximum(p, q) + epsilon, cancel)
            else:
                compact = rows[:offsets[stop]].copy()
                for i in np.flatnonzero(np.diff(offsets[first:stop + 1])) + first:
                    yield int(i), iter((compact[offsets[i]:offsets[i + 1]],))
            first = stop
