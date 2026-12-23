"""Crop the intervening segment of a streamline between two ROI boundaries."""

import nibabel as nib
import numpy as np


def _box_intervals(points, lower, upper):
    starts = points[:-1]
    delta = np.diff(points, axis=0)
    moving = delta != 0
    valid = np.all(moving | ((starts >= lower) & (starts <= upper)), axis=1)
    divisor = np.where(moving, delta, 1)
    a = (lower - starts) / divisor
    b = (upper - starts) / divisor
    enter = np.maximum(0, np.where(moving, np.minimum(a, b), -np.inf).max(axis=1))
    leave = np.minimum(1, np.where(moving, np.maximum(a, b), np.inf).min(axis=1))
    return np.flatnonzero(valid & (enter < leave)), enter, leave


class CropROI:
    def __init__(self, layer, sphere=None, rectangle=None):
        self.inverse = layer["inv_affine"]
        self.sphere = sphere
        self.mask = None
        self.world_box = False
        if sphere:
            return
        if rectangle:
            if "world_min" in rectangle and "world_max" in rectangle:
                self.world_box = True
                self.lower = np.asarray(rectangle["world_min"], dtype=np.float64)
                self.upper = np.asarray(rectangle["world_max"], dtype=np.float64)
            else:
                self.lower = np.asarray(rectangle["voxel_min"], dtype=np.float64) - 0.5
                self.upper = np.asarray(rectangle["voxel_max"], dtype=np.float64) + 0.5
        else:
            self.mask = np.asarray(layer["data"]) > 0
            occupied = [np.flatnonzero(self.mask.any(axis=axes))
                        for axes in ((1, 2), (0, 2), (0, 1))]
            self.lower = np.array([a[0] if a.size else 0 for a in occupied]) - 0.5
            self.upper = np.array([a[-1] if a.size else -1 for a in occupied]) + 0.5

    def intervals(self, points):
        if self.sphere:
            start = points[:-1] - self.sphere["center"]
            delta = np.diff(points, axis=0)
            a = np.einsum("ij,ij->i", delta, delta)
            b = np.einsum("ij,ij->i", start, delta)
            c = np.einsum("ij,ij->i", start, start) - self.sphere["radius"] ** 2
            disc = b * b - a * c
            for i in np.flatnonzero((a > 0) & (disc > 0)):
                root = np.sqrt(disc[i])
                lo = max(0, (-b[i] - root) / a[i])
                hi = min(1, (-b[i] + root) / a[i])
                if lo < hi:
                    yield i + lo, i + hi
            return

        if self.world_box:
            ids, enter, leave = _box_intervals(points, self.lower, self.upper)
            for i in ids:
                yield i + enter[i], i + leave[i]
            return

        voxels = nib.affines.apply_affine(self.inverse, points)
        ids, enter, leave = _box_intervals(voxels, self.lower, self.upper)
        for i in ids:
            lo, hi = enter[i], leave[i]
            if self.mask is None:
                yield i + lo, i + hi
                continue
            start = voxels[i]
            delta = voxels[i + 1] - start
            ends = start + np.outer([lo, hi], delta)
            low, high = ends.min(axis=0), ends.max(axis=0)
            cuts = [lo, hi]
            for axis in np.flatnonzero(delta):
                planes = np.arange(np.ceil(low[axis] - .5), high[axis] - .5) + .5
                times = (planes - start[axis]) / delta[axis]
                cuts.extend(times[(times > lo) & (times < hi)])
            cuts = np.unique(cuts)
            mid = (cuts[:-1] + cuts[1:]) / 2
            ijk = np.floor(start + np.outer(mid, delta) + .5).astype(np.intp)
            valid = np.all((ijk >= 0) & (ijk < self.mask.shape), axis=1)
            valid[valid] = self.mask[tuple(ijk[valid].T)]
            for k in np.flatnonzero(valid):
                yield i + cuts[k], i + cuts[k + 1]


def crop_between(points, first, second):
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2 or not np.isfinite(points).all():
        return None
    points = points[np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]]
    if len(points) < 2:
        return None
    visits = []
    for roi in (first, second):
        span = None
        for lo, hi in roi.intervals(points):
            if span is not None and lo > span[1] + 1e-9:
                return None
            span = (lo if span is None else span[0], hi)
        if span is None:
            return None
        visits.append(span)
    left, right = sorted(visits)
    lo, hi = left[1], right[0]
    if lo >= hi:
        return None

    def interpolate(t):
        i = min(int(t), len(points) - 2)
        return points[i] + (t - i) * (points[i + 1] - points[i])

    return np.vstack((interpolate(lo), points[int(lo) + 1:int(np.ceil(hi))], interpolate(hi)))
