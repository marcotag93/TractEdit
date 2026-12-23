# -*- coding: utf-8 -*-

"""
ROI Manager for TractEdit application.

Handles ROI-related operations including:
- Computing ROI-streamline intersections
- Fast sphere and rectangle intersection updates
- Applying logic filters (include/exclude)
- ROI actions (rename, color change, save, remove)
"""

# ============================================================================
# Imports
# ============================================================================

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Optional, Set

import numpy as np
import nibabel as nib
from PyQt6.QtWidgets import (
    QApplication,
    QColorDialog,
    QInputDialog,
    QFileDialog,
    QMessageBox,
)

from ..workers import run_bundle_calculation
from ..reference_grid import mask_image
from ..render_batch import batch_render
from ..streamline_length import matching_ids
from ..utils import AUTO_SKIP_THRESHOLD
from ..file_dialogs import nifti_save_path
from ..transactional_io import transactional_save

if TYPE_CHECKING:
    from ..main_window import MainWindow

logger = logging.getLogger(__name__)


# ============================================================================
# AOT-compiled functions (imported from pre-compiled extension)
# ============================================================================


# _check_streamline_roi_intersection — AOT-compiled (see _numba_aot/build_aot.py)
from tractedit_pkg._numba_aot import (  # noqa: E402
    check_streamline_roi_intersection as _check_streamline_roi_intersection,
)


# ============================================================================
# Pure ROI Intersection Helpers (shared by ROIManager and session restore)
# ============================================================================


def _compute_voxel_roi_intersection(
    streamlines,
    bboxes: Optional[np.ndarray],
    roi_data: np.ndarray,
    roi_affine: np.ndarray,
    inv_affine: np.ndarray,
    cancelled=lambda: False,
):
    """Run broad-phase AABB + narrow-phase AOT DDA voxel intersection."""
    if bboxes is None:
        bboxes = np.array(
            [[np.min(sl, axis=0), np.max(sl, axis=0)] for sl in streamlines]
        )
    foreground = roi_data > 0
    occupied = [
        np.flatnonzero(foreground.any(axis=axes))
        for axes in ((1, 2), (0, 2), (0, 1))
    ]
    if not occupied[0].size:
        return set(), None, bboxes

    if roi_data.dtype == np.uint8:
        roi_data_c = np.ascontiguousarray(roi_data)
    else:
        roi_data_c = np.ascontiguousarray(foreground).view(np.uint8)
    del foreground

    v_min = np.array([axis[0] for axis in occupied]) - 0.5
    v_max = np.array([axis[-1] for axis in occupied]) + 0.5

    corners_vox = np.array(
        [
            [v_min[0], v_min[1], v_min[2]],
            [v_min[0], v_min[1], v_max[2]],
            [v_min[0], v_max[1], v_min[2]],
            [v_min[0], v_max[1], v_max[2]],
            [v_max[0], v_min[1], v_min[2]],
            [v_max[0], v_min[1], v_max[2]],
            [v_max[0], v_max[1], v_min[2]],
            [v_max[0], v_max[1], v_max[2]],
        ]
    )

    corners_world = nib.affines.apply_affine(roi_affine, corners_vox)
    roi_world_min = np.min(corners_world, axis=0) - 2.0
    roi_world_max = np.max(corners_world, axis=0) + 2.0

    overlap_mask = np.all(
        bboxes[:, 1] >= roi_world_min, axis=1
    ) & np.all(bboxes[:, 0] <= roi_world_max, axis=1)
    candidate_indices = np.where(overlap_mask)[0]

    intersecting: Set[int] = set()
    T = np.ascontiguousarray(inv_affine[:3, 3], dtype=np.float64)
    # The compiled kernel multiplies world row vectors by R.
    R = np.ascontiguousarray(inv_affine[:3, :3].T, dtype=np.float64)
    dims_arr = np.array(roi_data.shape[:3], dtype=np.int64)

    data = getattr(streamlines, "_data", None)
    if (
        data is not None
        and data.ndim == 2
        and data.shape[1] == 3
        and data.flags.c_contiguous
        and data.dtype in (np.float32, np.float64)
        and hasattr(streamlines, "_offsets")
        and hasattr(streamlines, "_lengths")
    ):
        from .._numba_aot import (
            check_roi_intersection_chunk,
            check_roi_intersection_chunk_f64,
        )
        from .._numba_aot._parallel_wrappers import parallel_chunks

        kernel = (
            check_roi_intersection_chunk
            if data.dtype == np.float32
            else check_roi_intersection_chunk_f64
        )
        offsets = np.ascontiguousarray(streamlines._offsets, dtype=np.int64)
        lengths = np.ascontiguousarray(streamlines._lengths, dtype=np.int64)
        for start in range(0, len(candidate_indices), 16384):
            if cancelled():
                return None
            ids = np.ascontiguousarray(
                candidate_indices[start : start + 16384], dtype=np.int64
            )
            hits = np.empty(len(ids), dtype=np.bool_)
            parallel_chunks(
                kernel, len(ids), data, offsets, lengths, ids, R, T,
                roi_data_c, dims_arr, hits,
            )
            intersecting.update(ids[hits].tolist())
    else:
        for idx in candidate_indices:
            if cancelled():
                return None
            sl = np.ascontiguousarray(streamlines[idx], dtype=np.float64)
            if _check_streamline_roi_intersection(sl, R, T, roi_data_c, dims_arr):
                intersecting.add(int(idx))
    return intersecting, len(candidate_indices), bboxes


def _compute_endpoint_roi_intersection(
    lines,
    roi_data: np.ndarray,
    inv_affine: np.ndarray,
    criterion: str,
    sphere,
    box,
    cancelled=lambda: False,
) -> Optional[Set[int]]:
    from .connectivity.manager import _gather_endpoints

    def contains(points):
        points = np.asarray(points, dtype=np.float64)
        if sphere:
            delta = points - sphere["center"]
            return np.einsum("ij,ij->i", delta, delta) < sphere["radius"] ** 2
        voxels = nib.affines.apply_affine(inv_affine, points)
        if box:
            if "world_min" in box and "world_max" in box:
                return np.all(
                    (points >= np.asarray(box["world_min"], dtype=np.float64))
                    & (points <= np.asarray(box["world_max"], dtype=np.float64)),
                    axis=1,
                )
            return np.all(
                (voxels >= np.asarray(box["voxel_min"]) - 0.5)
                & (voxels <= np.asarray(box["voxel_max"]) + 0.5),
                axis=1,
            )
        inside = np.all(
            (voxels >= -0.5) & (voxels < np.asarray(roi_data.shape) - 0.5), axis=1
        )
        ijk = np.clip(
            np.floor(voxels[inside] + 0.5).astype(np.intp),
            0,
            np.asarray(roi_data.shape, dtype=np.intp) - 1,
        )
        inside[inside] = roi_data[tuple(ijk.T)] > 0
        return inside

    matched: Set[int] = set()
    for start in range(0, len(lines), 16384):
        if cancelled():
            return None
        ids = np.arange(start, min(start + 16384, len(lines)))
        positions, first, last = _gather_endpoints(lines, ids)
        if len(positions):
            a, b = contains(first), contains(last)
            hits = a & b if criterion == "both" else a | b
            matched.update(ids[positions][hits].tolist())
    return matched


def _compute_analytic_roi_intersection(
    streamlines,
    bboxes: Optional[np.ndarray],
    roi_affine: np.ndarray,
    sphere_params,
    rectangle_params,
) -> Optional[Set[int]]:
    if bboxes is None or not streamlines:
        return None
    from .._numba_aot._parallel_wrappers import (
        batch_check_box_intersection,
        batch_check_oriented_box_intersection,
        batch_check_sphere_intersection,
    )
    from ..visualization.selection import _prepare_batch_data_fast

    def run_narrow(lower, upper, kernel, *args):
        overlap = np.all(bboxes[:, 1] >= lower, axis=1) & np.all(
            bboxes[:, 0] <= upper, axis=1
        )
        candidates = np.flatnonzero(overlap)
        if not len(candidates):
            return set()
        data, offsets, valid = _prepare_batch_data_fast(streamlines, candidates)
        if not len(data):
            return set()
        hits = kernel(data, offsets, *args)
        return set(candidates[valid & hits].tolist())

    if sphere_params:
        center = np.asarray(sphere_params.get("center"), dtype=np.float64)
        radius = float(sphere_params.get("radius", 0.0))
        if center.shape == (3,) and np.all(np.isfinite(center)) and radius > 0:
            return run_narrow(
                center - radius,
                center + radius,
                batch_check_sphere_intersection,
                np.ascontiguousarray(center, dtype=np.float64),
                radius * radius,
            )

    if rectangle_params:
        world_min = rectangle_params.get("world_min")
        world_max = rectangle_params.get("world_max")
        if world_min is not None and world_max is not None:
            lo = np.ascontiguousarray(world_min, dtype=np.float64)
            hi = np.ascontiguousarray(world_max, dtype=np.float64)
            return run_narrow(lo, hi, batch_check_box_intersection, lo, hi)
        voxel_min = rectangle_params.get("voxel_min")
        voxel_max = rectangle_params.get("voxel_max")
        if voxel_min is not None and voxel_max is not None:
            vmin = np.asarray(voxel_min, dtype=np.float64) - 0.5
            vmax = np.asarray(voxel_max, dtype=np.float64) + 0.5
            corners = np.array(
                [
                    [x, y, z]
                    for x in (vmin[0], vmax[0])
                    for y in (vmin[1], vmax[1])
                    for z in (vmin[2], vmax[2])
                ]
            )
            world_corners = (
                np.asarray(roi_affine) @ np.column_stack((corners, np.ones(8))).T
            ).T[:, :3]
            world_to_voxel = np.linalg.inv(roi_affine)
            linear = np.ascontiguousarray(world_to_voxel[:3, :3].T, dtype=np.float64)
            offset = np.ascontiguousarray(world_to_voxel[:3, 3], dtype=np.float64)
            return run_narrow(
                world_corners.min(axis=0),
                world_corners.max(axis=0),
                batch_check_oriented_box_intersection,
                linear,
                offset,
                np.ascontiguousarray(vmin),
                np.ascontiguousarray(vmax),
            )
    return None


def compute_roi_intersection_data(
    streamlines,
    bboxes: Optional[np.ndarray],
    roi_layer: Mapping,
    roi_state: Optional[Mapping],
    *,
    sphere_params=None,
    rectangle_params=None,
    cancelled=lambda: False,
) -> Optional[Set[int]]:
    """Compute ROI streamline membership off the GUI thread."""
    if not streamlines:
        return set()
    roi_data = roi_layer["data"]
    roi_affine = roi_layer["affine"]
    inv_affine = roi_layer.get("inv_affine")
    if inv_affine is None:
        inv_affine = np.linalg.inv(roi_affine)

    criterion = roi_state.get("endpoints") if isinstance(roi_state, Mapping) else None
    if criterion:
        return _compute_endpoint_roi_intersection(
            streamlines, roi_data, inv_affine, criterion,
            sphere_params, rectangle_params, cancelled,
        )

    analytic = _compute_analytic_roi_intersection(
        streamlines, bboxes, roi_affine, sphere_params, rectangle_params
    )
    if analytic is not None:
        return None if cancelled() else analytic

    result = _compute_voxel_roi_intersection(
        streamlines, bboxes, roi_data, roi_affine, inv_affine, cancelled
    )
    return None if result is None else result[0]


# ============================================================================
# ROI Manager Class
# ============================================================================


class ROIManager:
    """
    Manages ROI operations and streamline intersection logic.

    This class handles:
    - Computing ROI-streamline intersections (broad and narrow phase)
    - Fast updates for sphere and rectangle ROIs during interaction
    - Logic mode management (select, include, exclude)
    - Applying filters based on ROI logic modes
    - ROI actions (color change, rename, save, remove)
    """

    def __init__(self, main_window: "MainWindow") -> None:
        """
        Initialize the ROI manager.

        Args:
            main_window: Reference to the parent MainWindow instance.
        """
        self.mw = main_window
        self._length_filter_cache: Optional[
            tuple[tuple[object, int, tuple], Set[int]]
        ] = None

    def export_crop(self, paths):
        from ..roi_crop import CropROI, crop_between
        from ..transactional_io import staged_output

        mw = self.mw
        if len(paths) != 2 or not mw.visible_indices:
            return
        destination, _ = QFileDialog.getSaveFileName(
            mw, "Export geometry between two ROIs", "cropped.tck", "Geometry only (*.tck)"
        )
        if not destination:
            return
        if not destination.lower().endswith(".tck"):
            destination += ".tck"
        lines = mw.tractogram_data
        if lines is None or any(path not in mw.roi_layers for path in paths):
            return
        panel = mw.vtk_panel
        inputs = [(mw.roi_layers[path], panel.sphere_params_per_roi.get(path),
                   panel.rectangle_params_per_roi.get(path)) for path in paths]
        ids = sorted(mw.visible_indices)
        try:
            with staged_output(destination) as staged:
                def calculate(cancelled):
                    first, second = (CropROI(*params) for params in inputs)
                    count = 0

                    def streamlines():
                        nonlocal count
                        count = 0
                        for idx in ids:
                            if cancelled():
                                raise InterruptedError("Crop cancelled")
                            cropped = crop_between(lines[idx], first, second)
                            if cropped is not None:
                                count += 1
                                yield cropped

                    tract = nib.streamlines.LazyTractogram(streamlines, affine_to_rasmm=np.eye(4))
                    nib.streamlines.TckFile(tract).save(str(staged))
                    return count

                count = run_bundle_calculation(mw, "Cropping streamlines...", "_crop_thread", calculate)
                if count is None:
                    raise InterruptedError("Crop cancelled")
                if not count:
                    raise ValueError("No visible streamline has one separate visit to each ROI.")
        except InterruptedError:
            return
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(mw, "Crop streamlines", str(error))
            return
        panel.update_status(f"Saved {count} cropped streamlines.")

    def commit_filters(self) -> None:
        mw = self.mw
        removed = mw.manual_visible_indices.difference(mw.visible_indices)
        if removed:
            mw.state_manager.save_streamline_deletion_for_undo(removed)
            mw.manual_visible_indices.difference_update(removed)
            self.apply_logic_filters()
            mw._update_action_states()

    def _length_matching_ids(self, lengths: np.ndarray, bounds) -> Set[int]:
        key = (
            getattr(self.mw, "_tractogram_data_version", None),
            id(lengths),
            tuple(bounds),
        )
        cached = self._length_filter_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        matched = set(matching_ids(lengths, bounds).tolist())
        self._length_filter_cache = (key, matched)
        return matched

    def compute_roi_intersection(self, roi_path: str) -> bool:
        """
        Computes intersections using a Broad Phase (Bounding Box) filter
        followed by a Narrow Phase (Voxel Grid) check.
        """
        mw = self.mw

        if not mw.tractogram_data or roi_path not in mw.roi_layers:
            return False

        criterion = getattr(mw, "roi_states", {}).get(roi_path, {}).get("endpoints")
        if criterion:
            return self._compute_endpoint_intersection(roi_path, criterion)

        parametric = self._compute_parametric_intersection(roi_path)
        if parametric is not None:
            mw.roi_intersection_cache[roi_path] = parametric
            mw.vtk_panel.update_status(f"Intersection done. Found {len(parametric)}.")
            return True

        streamlines = mw.tractogram_data
        bboxes = mw.streamline_bboxes
        layer = mw.roi_layers[roi_path]
        roi_data = layer["data"]
        roi_affine = layer["affine"]
        inv_affine = layer["inv_affine"]
        mw.vtk_panel.update_status(
            f"Computing intersection: {os.path.basename(roi_path)}..."
        )
        mw.vtk_panel.update_progress_bar(0, len(streamlines), visible=True)

        def calculate(cancelled):
            nonlocal bboxes
            result = _compute_voxel_roi_intersection(
                streamlines, bboxes, roi_data, roi_affine, inv_affine, cancelled
            )
            if result is None:
                return None
            intersecting, n_candidates, bboxes = result
            return intersecting, n_candidates

        try:
            if len(streamlines) >= 1024 or roi_data.size >= 1000000:
                result = run_bundle_calculation(
                    mw, "Computing ROI intersection...", "_roi_intersection_thread",
                    calculate, cancellable=False,
                )
            else:
                result = calculate(lambda: False)
            if result is None or mw.roi_layers.get(roi_path) is not layer:
                return False
            intersecting, n_candidates = result
            mw.streamline_bboxes = bboxes
            mw.roi_intersection_cache[roi_path] = intersecting
            if n_candidates is None:
                mw.vtk_panel.update_status("ROI is empty. Found 0.")
            else:
                mw.vtk_panel.update_status(
                    f"Intersection done. Found {len(intersecting)} "
                    f"(Candidates: {n_candidates})."
                )
            return True

        except (ValueError, IndexError, TypeError, RuntimeError) as e:
            logger.warning(f"Intersection Error: {e}")
            mw.vtk_panel.update_status("Intersection failed.")
            return False

        finally:
            mw.vtk_panel.update_progress_bar(0, 0, visible=False)

    def _compute_endpoint_intersection(self, path, criterion):
        from .connectivity.manager import _gather_endpoints

        mw = self.mw
        lines = mw.tractogram_data
        layer = mw.roi_layers[path]
        panel = mw.vtk_panel
        sphere = getattr(panel, "sphere_params_per_roi", {}).get(path)
        box = getattr(panel, "rectangle_params_per_roi", {}).get(path)

        def calculate(cancelled):
            return _compute_endpoint_roi_intersection(
                lines, layer["data"], layer["inv_affine"], criterion,
                sphere, box, cancelled,
            )

        hits = (run_bundle_calculation(mw, "Checking ROI endpoints...", "_roi_intersection_thread",
                                       calculate, cancellable=False)
                if len(lines) >= 16384 else calculate(lambda: False))
        if hits is None or mw.tractogram_data is not lines or mw.roi_layers.get(path) is not layer:
            return False
        mw.roi_intersection_cache[path] = hits
        return True

    def _refresh_endpoint_edit(self, path):
        if not self.mw.roi_states.get(path, {}).get("endpoints"):
            return False
        if self.compute_roi_intersection(path):
            self.update_roi_visual_selection()
            self.apply_logic_filters()
        return True

    def _compute_parametric_intersection(self, roi_name: str) -> Optional[Set[int]]:
        """Return live analytic ROI membership, or None for voxel-mask ROIs."""
        mw = self.mw
        panel = mw.vtk_panel
        if panel is None:
            return None

        sphere_registry = getattr(panel, "sphere_params_per_roi", None)
        sphere_params = (
            sphere_registry.get(roi_name)
            if isinstance(sphere_registry, Mapping)
            else None
        )
        if sphere_params:
            center = np.asarray(sphere_params.get("center"), dtype=np.float64)
            radius = float(sphere_params.get("radius", 0.0))
            if center.shape == (3,) and np.all(np.isfinite(center)) and radius > 0:
                return panel._find_streamlines_in_radius(center, radius, check_all=True)

        rectangle_registry = getattr(panel, "rectangle_params_per_roi", None)
        rectangle_params = (
            rectangle_registry.get(roi_name)
            if isinstance(rectangle_registry, Mapping)
            else None
        )
        if rectangle_params:
            world_min = rectangle_params.get("world_min")
            world_max = rectangle_params.get("world_max")
            if world_min is not None and world_max is not None:
                return panel.selection_manager.find_streamlines_in_box(
                    np.asarray(world_min, dtype=np.float64),
                    np.asarray(world_max, dtype=np.float64),
                    check_all=True,
                )
            voxel_min = rectangle_params.get("voxel_min")
            voxel_max = rectangle_params.get("voxel_max")
            if voxel_min is not None and voxel_max is not None:
                affine = mw.roi_layers[roi_name]["affine"]
                return panel._find_streamlines_in_oriented_box(
                    affine,
                    np.asarray(voxel_min, dtype=np.int64),
                    np.asarray(voxel_max, dtype=np.int64),
                    check_all=True,
                )

        return None

    def update_sphere_roi_intersection(
        self, roi_name: str, center: np.ndarray, radius: float
    ) -> None:
        """
        Fast update of ROI intersection for spherical ROIs during interaction.
        Bypasses the slow voxel grid check and uses geometric distance check.
        """
        mw = self.mw

        if not mw.vtk_panel:
            return

        if self._refresh_endpoint_edit(roi_name):
            return

        # Fast Geometric Check
        intersecting_indices = mw.vtk_panel._find_streamlines_in_radius(
            center, radius, check_all=True
        )

        # Update Cache
        mw.roi_intersection_cache[roi_name] = intersecting_indices

        # Apply Filters
        if mw.roi_states.get(roi_name, {}).get("select"):
            self.update_roi_visual_selection()
        self.apply_logic_filters()

    def update_rectangle_roi_intersection(
        self,
        roi_name: str,
        min_point: Optional[np.ndarray] = None,
        max_point: Optional[np.ndarray] = None,
    ) -> None:
        """
        Fast update of ROI intersection for rectangular ROIs during interaction.
        """
        mw = self.mw

        if not mw.vtk_panel:
            return

        if self._refresh_endpoint_edit(roi_name):
            return
        intersecting_indices = self._compute_parametric_intersection(roi_name)
        if intersecting_indices is None:
            if min_point is not None and max_point is not None:
                intersecting_indices = (
                    mw.vtk_panel.selection_manager.find_streamlines_in_box(
                        min_point, max_point, check_all=True
                    )
                )
            elif not self.compute_roi_intersection(roi_name):
                return
            else:
                intersecting_indices = mw.roi_intersection_cache[roi_name]

        # Update Cache
        mw.roi_intersection_cache[roi_name] = intersecting_indices

        # Apply Filters
        if mw.roi_states.get(roi_name, {}).get("select"):
            self.update_roi_visual_selection()
        self.apply_logic_filters()

    def set_roi_logic_mode(self, roi_path: str, mode: str) -> None:
        """
        Sets the logic mode for an ROI, ensuring mutual exclusivity.
        Modes: 'none', 'select', 'include', 'exclude'
        """
        self.set_roi_logic_modes([roi_path], mode)

    def set_roi_logic_modes(self, paths, mode):
        paths = [path for path in paths if path in self.mw.roi_states]
        if paths:
            before = {path: self.mw.roi_states[path].copy() for path in paths}
            for path in paths:
                self._update_roi_logic_mode(path, mode)
            if any(self.mw.roi_states[path] != before[path] for path in paths):
                mark_dirty = getattr(self.mw, "_mark_dirty", None)
                if callable(mark_dirty):
                    mark_dirty()
            self.update_roi_visual_selection()
            self._apply_filters_with_skip_protection()
            self.mw._update_data_panel_display()

    def set_endpoint_criterion(self, paths, criterion):
        mw = self.mw
        changed = False
        for path in paths:
            if path not in mw.roi_states:
                continue
            state = mw.roi_states[path]
            if state.get("endpoints") == criterion:
                continue
            previous = state.pop("endpoints", None)
            if criterion:
                state["endpoints"] = criterion
            if mw.tractogram_data:
                if not self.compute_roi_intersection(path):
                    state.pop("endpoints", None)
                    if previous:
                        state["endpoints"] = previous
                    continue
            else:
                mw.roi_intersection_cache.pop(path, None)
            changed = True
        if changed:
            mark_dirty = getattr(mw, "_mark_dirty", None)
            if callable(mark_dirty):
                mark_dirty()
        self.update_roi_visual_selection()
        self._apply_filters_with_skip_protection()
        mw._update_data_panel_display()

    def group_includes(self, paths):
        paths = [path for path in paths if path in self.mw.roi_states]
        if len(paths) < 2:
            return
        for path in paths:
            if path not in self.mw.roi_intersection_cache and not self.compute_roi_intersection(path):
                return
        group = 1 + max((s.get("or_group", 0) for s in self.mw.roi_states.values()), default=0)
        for path in paths:
            self._update_roi_logic_mode(path, "include")
            self.mw.roi_states[path]["or_group"] = group
        self.update_roi_visual_selection()
        mark_dirty = getattr(self.mw, "_mark_dirty", None)
        if callable(mark_dirty):
            mark_dirty()
        self._apply_filters_with_skip_protection()
        self.mw._update_data_panel_display()

    def _update_roi_logic_mode(self, roi_path, mode):
        mw = self.mw

        mw.roi_states[roi_path].pop("or_group", None)
        # Reset all flags
        for f in ["select", "include", "exclude"]:
            mw.roi_states[roi_path][f] = False

        # Set new flag (unless mode is 'none')
        if mode != "none":
            mw.roi_states[roi_path][mode] = True

            # Compute intersection if needed
            if roi_path not in mw.roi_intersection_cache:
                success = self.compute_roi_intersection(roi_path)
                if not success:
                    mw.roi_states[roi_path][mode] = False  # Revert on failure

    def update_roi_visual_selection(self) -> None:
        """Updates the visual highlight for ROIs with 'select' mode active."""
        mw = self.mw

        active_selects = [p for p, s in mw.roi_states.items() if s["select"]]
        combined: Set[int] = set()
        for p in active_selects:
            combined.update(mw.roi_intersection_cache.get(p, set()))
        mw.roi_highlight_indices = combined
        if mw.vtk_panel:
            mw.vtk_panel.streamlines_manager.update_roi_highlight_actor()

    def apply_logic_filters(self, *, recalculate_skip: bool = False) -> None:
        """Applies include/exclude logic filters to streamline visibility."""
        mw = self.mw

        if not hasattr(mw, "manual_visible_indices"):
            mw.manual_visible_indices = (
                set(range(len(mw.tractogram_data))) if mw.tractogram_data else set()
            )

        # Collect active filters first to avoid unnecessary work
        active_includes = [p for p, s in mw.roi_states.items() if s["include"]]
        active_excludes = [p for p, s in mw.roi_states.items() if s["exclude"]]

        # Collect parcellation filters
        parc_states = getattr(mw, "parcellation_region_states", {})
        parc_cache = getattr(mw, "parcellation_region_intersection_cache", {})
        parc_includes = [
            label for label, state in parc_states.items() if state.get("include")
        ]
        parc_excludes = [
            label for label, state in parc_states.items() if state.get("exclude")
        ]
        connectivity_manager = vars(mw).get("connectivity_manager")
        length_bounds = vars(mw).get("length_bounds")

        # OPTIMIZATION: Only copy if we have filters to apply
        has_filters = (
            active_includes or active_excludes or parc_includes or parc_excludes
            or length_bounds is not None
        )

        if has_filters:
            # Copy only when modification is needed
            if length_bounds is not None:
                final_indices = mw.manual_visible_indices.intersection(
                    self._length_matching_ids(mw.streamline_lengths_mm, length_bounds)
                )
            else:
                self._length_filter_cache = None
                final_indices = mw.manual_visible_indices.copy()

            # Apply ROI Includes
            groups = {}
            for p in active_includes:
                roi_indices = mw.roi_intersection_cache.get(p, set())
                group = mw.roi_states[p].get("or_group")
                if group:
                    groups.setdefault(group, set()).update(roi_indices)
                else:
                    final_indices.intersection_update(roi_indices)
            for members in groups.values():
                final_indices.intersection_update(members)

            # Apply ROI Excludes
            for p in active_excludes:
                excl = mw.roi_intersection_cache.get(p, set())
                final_indices.difference_update(excl)

            if (
                connectivity_manager is not None
                and (parc_includes or parc_excludes)
                and connectivity_manager.ensure_region_intersections(
                    parc_includes + parc_excludes,
                    final_indices,
                )
            ):
                parc_cache = mw.parcellation_region_intersection_cache

            # Apply Parcellation Region Includes
            for label in parc_includes:
                region_indices = parc_cache.get(label, set())
                final_indices.intersection_update(region_indices)

            # Apply Parcellation Region Excludes
            for label in parc_excludes:
                excl = parc_cache.get(label, set())
                final_indices.difference_update(excl)
        else:
            self._length_filter_cache = None
            # No filters active, use manual state directly (no copy needed)
            final_indices = mw.manual_visible_indices

        if vars(mw).get("trx_group_filter"):
            final_indices = final_indices.intersection(mw.trx_group_filter_ids)
        mw.visible_indices = final_indices
        mw._visibility_version += 1
        mapping = getattr(mw, "surface_mapping_manager", None)
        selected = getattr(mw, "selected_streamline_indices", None)
        if selected and not selected.issubset(final_indices):
            selected.intersection_update(final_indices)
            if mapping is not None:
                mapping.selection_changed()
            if mw.vtk_panel and not final_indices:
                mw.vtk_panel.update_highlight()
            mw._update_action_states()
        if (getattr(mw, "_inversion_active", False) is True
                and not mw._inversion_keeper_indices.issubset(final_indices)):
            mw._inversion_keeper_indices.intersection_update(final_indices)
            if not mw._inversion_keeper_indices:
                mw._inversion_active = False
            if mw.vtk_panel:
                mw.vtk_panel.streamlines_manager.update_invert_contour()
        if mapping is not None:
            mapping.visibility_changed()

        # Invalidate visible array cache since visibility changed
        if mw.vtk_panel and hasattr(mw.vtk_panel, "selection_manager"):
            mw.vtk_panel.selection_manager.invalidate_visible_cache()

        # Handle empty result - show warning but allow recovery
        if not final_indices and mw.tractogram_data:
            logger.warning(
                "All streamlines filtered out. Remove filters to restore visibility."
            )
            if mw.vtk_panel:
                mw.vtk_panel.update_status(
                    "No streamlines match current filters - remove filters to restore"
                )

        if recalculate_skip:
            mw._auto_calculate_skip_level(update_actor=False, notify=True)
        if mw.vtk_panel:
            mw.vtk_panel.update_main_streamlines_actor()
        mw._update_bundle_info_display()

    @batch_render(lambda self: self.mw.vtk_panel)
    def _apply_filters_with_skip_protection(self) -> None:
        """Applies logic filters with automatic skip/stride recalculation.

        For tractograms at or above AUTO_SKIP_THRESHOLD, the
        user's manual skip-disable override is cleared before rebuilding
        the actor at the stride selected for the filtered set.
        """
        mw = self.mw

        if mw.tractogram_data is not None:
            try:
                total = len(mw.tractogram_data)
            except TypeError:
                total = 0

            if total >= AUTO_SKIP_THRESHOLD:
                mw._skip_user_disabled = False
                if hasattr(mw, "_skip_user_override"):
                    mw._skip_user_override = False

        self.apply_logic_filters(recalculate_skip=True)

    @batch_render(lambda self: self.mw.vtk_panel)
    def change_roi_color_action(self, path: str) -> None:
        """Opens a color picker and updates the ROI layer color."""
        color = QColorDialog.getColor()
        if color.isValid():
            self.set_roi_color(path, (color.redF(), color.greenF(), color.blueF()))

    def set_roi_color(self, path, color):
        mw = self.mw
        if path in mw.roi_layers:
            mw.roi_layers[path]["color"] = color
            if mw.vtk_panel:
                mw.vtk_panel.set_roi_layer_color(path, color)
                mw.vtk_panel.update_status(f"Updated color for {os.path.basename(path)}")
            mw._update_data_panel_display()

    def rename_roi_action(self, old_path: str) -> None:
        """Renames an ROI layer."""
        mw = self.mw

        try:
            if old_path not in mw.roi_layers:
                old_identity = os.path.normcase(
                    os.path.abspath(os.path.normpath(old_path))
                )
                matching_path = next(
                    (
                        path
                        for path in mw.roi_layers
                        if os.path.normcase(os.path.abspath(os.path.normpath(path)))
                        == old_identity
                    ),
                    None,
                )
                if matching_path is None:
                    logger.warning(f"ROI not found: {old_path}")
                    return
                old_path = matching_path

            current_name = os.path.basename(old_path)
            new_name, ok = QInputDialog.getText(
                mw, "Rename ROI", "Enter new name:", text=current_name
            )

            if not ok or not new_name.strip() or new_name == current_name:
                return

            old_dir = os.path.dirname(old_path) if os.path.dirname(old_path) else ""
            new_path = os.path.normpath(
                os.path.join(old_dir, new_name) if old_dir else new_name
            )

            new_identity = os.path.normcase(os.path.abspath(new_path))
            has_collision = any(
                path != old_path
                and os.path.normcase(os.path.abspath(os.path.normpath(path)))
                == new_identity
                for path in mw.roi_layers
            )
            if has_collision:
                QMessageBox.warning(
                    mw,
                    "Rename ROI",
                    f"An ROI named '{new_name}' already exists.",
                )
                return

            if new_path == old_path:
                return

            # History uses layer keys, so a destination retained by another
            # layer's history must not become an alias for this layer.
            for stack_name in ("unified_undo_stack", "unified_redo_stack"):
                for action in getattr(mw, stack_name, ()):
                    history_path = action.get("roi_name")
                    if (
                        history_path
                        and history_path != old_path
                        and os.path.normcase(os.path.abspath(os.path.normpath(history_path)))
                        == new_identity
                    ):
                        QMessageBox.warning(
                            mw,
                            "Rename ROI",
                            f"The name '{new_name}' is still referenced by another ROI's history.",
                        )
                        return

            layer_data = mw.roi_layers[old_path]
            layer_data["display_name"] = new_name

            mw.roi_layers[new_path] = layer_data
            mw.roi_layers.pop(old_path)

            if old_path in mw.roi_visibility:
                mw.roi_visibility[new_path] = mw.roi_visibility.pop(old_path)
            if old_path in mw.roi_opacities:
                mw.roi_opacities[new_path] = mw.roi_opacities.pop(old_path)
            if old_path in mw.roi_states:
                mw.roi_states[new_path] = mw.roi_states.pop(old_path)
            if old_path in mw.roi_intersection_cache:
                mw.roi_intersection_cache[new_path] = mw.roi_intersection_cache.pop(
                    old_path
                )

            if mw.vtk_panel:
                actor_mappings = (
                    mw.vtk_panel.roi_slice_actors,
                    mw.vtk_panel.sphere_params_per_roi,
                    mw.vtk_panel.rectangle_params_per_roi,
                )
                for mapping in actor_mappings:
                    if old_path in mapping:
                        mapping[new_path] = mapping.pop(old_path)

            for stack_name in ("unified_undo_stack", "unified_redo_stack"):
                for action in getattr(mw, stack_name, ()):
                    if action.get("roi_name") == old_path:
                        action["roi_name"] = new_path

            if mw.current_drawing_roi == old_path:
                mw.current_drawing_roi = new_path

            if mw.vtk_panel:
                mw.vtk_panel.update_status(f"Renamed: {current_name} -> {new_name}")

            mark_dirty = getattr(mw, "_mark_dirty", None)
            if callable(mark_dirty):
                mark_dirty()
            mw._update_data_panel_display()
            mw._update_bundle_info_display()

        except (KeyError, ValueError, AttributeError, RuntimeError) as e:
            logger.error(f"Error renaming ROI: {e}", exc_info=True)
            QMessageBox.warning(mw, "Rename Error", f"Failed to rename ROI: {e}")

    def save_roi_action(self, roi_path: str) -> None:
        """Saves the specified ROI to a NIfTI file."""
        mw = self.mw

        if roi_path not in mw.roi_layers:
            QMessageBox.warning(mw, "Save Error", "ROI not found.")
            return

        roi_layer = mw.roi_layers[roi_path]
        roi_data = roi_layer["data"]
        roi_affine = roi_layer["affine"]

        # Use display_name if available (set by rename), otherwise use path basename
        default_name = roi_layer.get("display_name", os.path.basename(roi_path))

        # Ensure proper NIfTI extension
        if not default_name.endswith((".nii", ".nii.gz")):
            default_name += ".nii.gz"

        save_path, _ = QFileDialog.getSaveFileName(
            mw, "Save ROI", default_name, "NIfTI Files (*.nii *.nii.gz)"
        )
        save_path = nifti_save_path(save_path, mw)

        if not save_path:
            return

        try:
            image = mask_image(roi_data, roi_affine, roi_layer.get("spatial"))
            transactional_save(save_path, lambda path: nib.save(image, path))
            if mw.vtk_panel:
                mw.vtk_panel.update_status(f"Saved ROI to: {save_path}")
        except (OSError, ValueError) as e:
            logger.error(f"Error saving ROI: {e}", exc_info=True)
            QMessageBox.critical(mw, "Save Error", f"Failed to save ROI: {e}")

    @batch_render(lambda self: self.mw.vtk_panel)
    def remove_roi_layer_action(self, path: str) -> None:
        """Removes a specific ROI layer."""
        self.remove_roi_layers([path])

    def remove_roi_layers(self, paths):
        mw = self.mw
        removed = [path for path in paths if path in mw.roi_layers]
        if not removed:
            return
        for path in removed:
            self._remove_roi_layer(path)
        mark_dirty = getattr(mw, "_mark_dirty", None)
        if callable(mark_dirty):
            mark_dirty()
        mw._update_action_states()
        self._apply_filters_with_skip_protection()
        mw._update_data_panel_display()
        mw._update_bundle_info_display()
        if mw.vtk_panel:
            label = os.path.basename(removed[0]) if len(removed) == 1 else str(len(removed))
            mw.vtk_panel.update_status(f"Removed ROI: {label}")

    def _remove_roi_layer(self, path):
        mw = self.mw

        # Remove from VTK
        if mw.vtk_panel:
            mw.vtk_panel.remove_roi_layer(path)

        # Remove from data structures
        del mw.roi_layers[path]
        for name in ("sphere_params_per_roi", "rectangle_params_per_roi"):
            getattr(mw.vtk_panel, name, {}).pop(path, None)

        # Removal cannot be undone. Drop only this layer's obsolete snapshots
        # before its key can be reused, retaining other actions and their order.
        for stack_name in ("unified_undo_stack", "unified_redo_stack"):
            stack = getattr(mw, stack_name, None)
            if stack is not None:
                stack[:] = [action for action in stack if action.get("roi_name") != path]
        if path in mw.roi_visibility:
            del mw.roi_visibility[path]

        if path in mw.roi_opacities:
            del mw.roi_opacities[path]

        if path in mw.roi_states:
            del mw.roi_states[path]

        if path in mw.roi_intersection_cache:
            del mw.roi_intersection_cache[path]

        # Check if we need to reset drawing modes
        was_current_drawing_roi = mw.current_drawing_roi == path

        if mw.current_drawing_roi == path:
            mw.current_drawing_roi = None

        # Reset all drawing modes if:
        # 1. No ROIs left, OR
        # 2. The current drawing ROI was removed and any drawing mode is active
        should_reset_drawing = False
        if not mw.roi_layers:
            should_reset_drawing = True
        elif was_current_drawing_roi:
            # Check if any drawing mode is active
            is_any_mode_active = (
                getattr(mw, "is_drawing_mode", False)
                or getattr(mw, "is_eraser_mode", False)
                or getattr(mw, "is_sphere_mode", False)
                or getattr(mw, "is_rectangle_mode", False)
            )
            if is_any_mode_active:
                should_reset_drawing = True

        if should_reset_drawing and hasattr(mw, "drawing_modes_manager"):
            mw.drawing_modes_manager.reset_all_drawing_modes()
