# -*- coding: utf-8 -*-

"""
Pure NumPy rasterization helpers and mixin for 2D/3D ROI drawing.

Keeps voxel rasterization, coordinate projection, and polygon fill logic
isolated from VTK scene management and Qt cursor handling.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Tuple

import numpy as np


def _world_ras_step_sizes(affine: np.ndarray) -> np.ndarray:
    """Return nominal millimetre step sizes along world RAS X, Y, Z."""
    linear = np.asarray(affine, dtype=np.float64)[:3, :3]
    norms = np.linalg.norm(np.linalg.inv(linear), axis=0)
    return 1.0 / np.maximum(norms, np.finfo(np.float64).eps)


def _world_slab_half_thickness(affine: np.ndarray, axis: int) -> float:
    """Return half the world-RAS extent of one voxel along axis."""
    linear = np.asarray(affine, dtype=np.float64)[:3, :3]
    return 0.5 * float(np.sum(np.abs(linear[axis])))


def _world_slab_voxels(
    roi_affine: np.ndarray,
    axis: int,
    plane_coord: float,
    half_thickness: float,
    v_lo: np.ndarray,
    v_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate voxels in [v_lo, v_hi] within plane_coord +/- half_thickness in O(L^2)."""
    linear = np.asarray(roi_affine, dtype=np.float64)[:3, :3]
    offset = np.asarray(roi_affine, dtype=np.float64)[:3, 3]
    k_axis = int(np.argmax(np.abs(linear[axis])))
    u_axis, v_axis = (idx for idx in range(3) if idx != k_axis)
    a_u = float(linear[axis, u_axis])
    a_v = float(linear[axis, v_axis])
    a_k = float(linear[axis, k_axis])
    t_axis = float(offset[axis])

    gu, gv = np.meshgrid(
        np.arange(v_lo[u_axis], v_hi[u_axis] + 1, dtype=np.int64),
        np.arange(v_lo[v_axis], v_hi[v_axis] + 1, dtype=np.int64),
        indexing="ij",
    )
    uu = gu.ravel()
    vv = gv.ravel()
    rhs = plane_coord - t_axis - a_u * uu - a_v * vv
    k_a = (rhs - half_thickness) / a_k
    k_b = (rhs + half_thickness) / a_k
    if a_k < 0.0:
        k_a, k_b = k_b, k_a
    k_lo = np.maximum(np.ceil(k_a - 1e-12).astype(np.int64), int(v_lo[k_axis]))
    k_hi = np.minimum(np.floor(k_b + 1e-12).astype(np.int64), int(v_hi[k_axis]))
    valid = k_lo <= k_hi
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.int64), np.empty((0, 3), dtype=np.float64)

    uu_v = uu[valid]
    vv_v = vv[valid]
    lo_v = k_lo[valid]
    counts = k_hi[valid] - lo_v + 1
    total = int(counts.sum())
    idx = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    starts = np.empty(len(counts), dtype=np.int64)
    starts[0] = 0
    if len(counts) > 1:
        np.cumsum(counts[:-1], out=starts[1:])
    kk = lo_v[idx] + (np.arange(total, dtype=np.int64) - starts[idx])

    voxels = np.empty((total, 3), dtype=np.int64)
    voxels[:, u_axis] = uu_v[idx]
    voxels[:, v_axis] = vv_v[idx]
    voxels[:, k_axis] = kk
    world = voxels @ linear.T + offset
    in_slab = np.abs(world[:, axis] - plane_coord) <= half_thickness + 1e-12
    return voxels[in_slab], world[in_slab]


def _roi_uses_world_reslice(panel: Any, roi_name: str | None) -> bool:
    """Return True when the target ROI is displayed on world-RAS reslice planes."""
    slice_mgr = getattr(panel, "slice_manager", None)
    if slice_mgr is None:
        return False
    if slice_mgr.is_reslice_active():
        return True
    if (
        roi_name is not None
        and getattr(slice_mgr, "world_ras_slices", False)
        and getattr(panel, "axial_slice_actor", None) is not None
    ):
        mw = getattr(panel, "main_window", None)
        anat_affine = getattr(mw, "anatomical_image_affine", None) if mw else None
        roi_layers = getattr(mw, "roi_layers", None) if mw else None
        layer = roi_layers.get(roi_name) if isinstance(roi_layers, dict) else None
        if anat_affine is not None and layer is not None and "affine" in layer:
            from ..coordinates import is_axis_aligned_affine

            return is_axis_aligned_affine(anat_affine) and not is_axis_aligned_affine(
                layer["affine"]
            )
    return False

if TYPE_CHECKING:
    from .vtk_panel import VTKPanel

logger = logging.getLogger(__name__)


def _clear_roi_for_shape(roi_data: np.ndarray) -> None:
    """Clear the old positive ROI, preserving legacy behavior for other dtypes."""
    if roi_data.dtype == np.uint8:
        # All nonzero uint8 values are positive. The old bounding box therefore
        # contained every nonzero voxel, so clearing the array is equivalent.
        roi_data.fill(0)
        return

    old_nonzero = np.argwhere(roi_data > 0)
    if len(old_nonzero):
        old_min = old_nonzero.min(axis=0)
        old_max = old_nonzero.max(axis=0)
        roi_data[
            old_min[0] : old_max[0] + 1,
            old_min[1] : old_max[1] + 1,
            old_min[2] : old_max[2] + 1,
        ] = 0


def _rasterize_world_sphere(
    roi_data: np.ndarray,
    center_voxel: np.ndarray,
    radius_world: float,
    affine: np.ndarray,
    shape: Tuple[int, ...],
    fill_value: int,
) -> bool:
    """Rasterize a world-space sphere into an arbitrary voxel grid."""
    linear = affine[:3, :3]
    inverse_linear = np.linalg.inv(linear)
    half_extents = radius_world * np.linalg.norm(inverse_linear, axis=1)
    minimum = np.floor(center_voxel - half_extents).astype(int)
    maximum = np.ceil(center_voxel + half_extents).astype(int)
    minimum = np.maximum(minimum, 0)
    maximum = np.minimum(maximum, np.asarray(shape[:3]) - 1)
    if np.any(minimum > maximum):
        return False

    dx = (
        np.arange(minimum[0], maximum[0] + 1, dtype=float)[:, None, None]
        - center_voxel[0]
    )
    dy = (
        np.arange(minimum[1], maximum[1] + 1, dtype=float)[None, :, None]
        - center_voxel[1]
    )
    dz = (
        np.arange(minimum[2], maximum[2] + 1, dtype=float)[None, None, :]
        - center_voxel[2]
    )
    distance_squared = np.zeros(tuple(maximum - minimum + 1), dtype=float)
    for row in linear:
        world_component = row[0] * dx + row[1] * dy + row[2] * dz
        distance_squared += world_component * world_component

    roi_patch = roi_data[
        minimum[0] : maximum[0] + 1,
        minimum[1] : maximum[1] + 1,
        minimum[2] : maximum[2] + 1,
    ]
    sphere_mask = distance_squared <= radius_world**2
    if not np.any(sphere_mask):
        return False
    roi_patch[sphere_mask] = fill_value
    return True


def _rectangle_grid_geometry(
    voxel_points: np.ndarray,
    affine: np.ndarray,
    shape: Tuple[int, ...],
    view_type: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return inclusive voxel bounds and world corners for a drawn rectangle."""
    if len(voxel_points) < 2:
        return None

    axis = {"sagittal": 0, "coronal": 1, "axial": 2}.get(view_type)
    if axis is None:
        return None

    first = np.rint(voxel_points[0]).astype(np.int64)
    second = np.rint(voxel_points[1]).astype(np.int64)
    plane_index = int(np.rint((voxel_points[0, axis] + voxel_points[1, axis]) / 2))
    first[axis] = plane_index
    second[axis] = plane_index
    minimum = np.maximum(np.minimum(first, second), 0)
    maximum = np.minimum(np.maximum(first, second), np.asarray(shape[:3]) - 1)
    if np.any(minimum > maximum):
        return None
    plane_index = int(minimum[axis])

    if axis == 2:
        corners_voxel = np.array(
            [
                [minimum[0], minimum[1], plane_index],
                [maximum[0], minimum[1], plane_index],
                [maximum[0], maximum[1], plane_index],
                [minimum[0], maximum[1], plane_index],
            ],
            dtype=float,
        )
    elif axis == 1:
        corners_voxel = np.array(
            [
                [minimum[0], plane_index, minimum[2]],
                [maximum[0], plane_index, minimum[2]],
                [maximum[0], plane_index, maximum[2]],
                [minimum[0], plane_index, maximum[2]],
            ],
            dtype=float,
        )
    else:
        corners_voxel = np.array(
            [
                [plane_index, minimum[1], minimum[2]],
                [plane_index, maximum[1], minimum[2]],
                [plane_index, maximum[1], maximum[2]],
                [plane_index, minimum[1], maximum[2]],
            ],
            dtype=float,
        )

    homogeneous = np.column_stack((corners_voxel, np.ones(4)))
    corners_world = (affine @ homogeneous.T).T[:, :3]
    return minimum, maximum, corners_world


def _world_rectangle_geometry(
    start_ras: np.ndarray,
    end_ras: np.ndarray,
    roi_affine: np.ndarray,
    roi_inv_affine: np.ndarray,
    shape: Tuple[int, ...],
    view_type: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Return world bounds, 4 world corners and voxel indices for a world-RAS rectangle."""
    axis = {"sagittal": 0, "coronal": 1, "axial": 2}.get(view_type)
    if axis is None:
        return None
    start = np.asarray(start_ras, dtype=np.float64)
    end = np.asarray(end_ras, dtype=np.float64)
    plane_coord = float((start[axis] + end[axis]) / 2.0)
    half_thickness = _world_slab_half_thickness(roi_affine, axis)

    world_min = np.minimum(start, end)
    world_max = np.maximum(start, end)
    world_min[axis] = plane_coord - half_thickness
    world_max[axis] = plane_coord + half_thickness

    if axis == 2:
        corners_world = np.array(
            [
                [world_min[0], world_min[1], plane_coord],
                [world_max[0], world_min[1], plane_coord],
                [world_max[0], world_max[1], plane_coord],
                [world_min[0], world_max[1], plane_coord],
            ],
            dtype=np.float64,
        )
    elif axis == 1:
        corners_world = np.array(
            [
                [world_min[0], plane_coord, world_min[2]],
                [world_max[0], plane_coord, world_min[2]],
                [world_max[0], plane_coord, world_max[2]],
                [world_min[0], plane_coord, world_max[2]],
            ],
            dtype=np.float64,
        )
    else:
        corners_world = np.array(
            [
                [plane_coord, world_min[1], world_min[2]],
                [plane_coord, world_max[1], world_min[2]],
                [plane_coord, world_max[1], world_max[2]],
                [plane_coord, world_min[1], world_max[2]],
            ],
            dtype=np.float64,
        )

    box_corners = np.array(
        [
            [x, y, z, 1.0]
            for x in (world_min[0], world_max[0])
            for y in (world_min[1], world_max[1])
            for z in (world_min[2], world_max[2])
        ],
        dtype=np.float64,
    )
    vox_corners = (roi_inv_affine @ box_corners.T).T[:, :3]
    v_lo = np.maximum(np.floor(vox_corners.min(axis=0)).astype(int) - 1, 0)
    v_hi = np.minimum(
        np.ceil(vox_corners.max(axis=0)).astype(int) + 1, np.asarray(shape[:3]) - 1
    )
    if np.any(v_lo > v_hi):
        return None

    voxels, world = _world_slab_voxels(
        roi_affine, axis, plane_coord, half_thickness, v_lo, v_hi
    )
    if len(voxels):
        in_box = np.all(
            (world >= world_min - 1e-12) & (world <= world_max + 1e-12), axis=1
        )
        voxels = voxels[in_box]
    if len(voxels) == 0:
        center_ras = (world_min + world_max) / 2.0
        center_vox = np.rint((roi_inv_affine @ np.append(center_ras, 1.0))[:3]).astype(
            np.int64
        )
        if np.all((center_vox >= v_lo) & (center_vox <= v_hi)):
            voxels = center_vox.reshape(1, 3)
        else:
            return None
    return world_min, world_max, corners_world, voxels


def _fill_world_polygon(
    roi_data: np.ndarray,
    world_points: np.ndarray,
    vox_points_float: np.ndarray,
    roi_affine: np.ndarray,
    shape: Tuple[int, ...],
    view_type: str,
) -> bool:
    """Fill a polygon drawn on a world-RAS slice into an oblique ROI volume."""
    if len(world_points) < 3:
        return False
    axis = {"sagittal": 0, "coronal": 1, "axial": 2}.get(view_type)
    if axis is None:
        return False
    plane_axes = tuple(idx for idx in range(3) if idx != axis)
    plane_coord = float(np.mean(world_points[:, axis]))
    half_thickness = _world_slab_half_thickness(roi_affine, axis)

    v_lo = np.maximum(np.floor(vox_points_float.min(axis=0)).astype(int) - 1, 0)
    v_hi = np.minimum(
        np.ceil(vox_points_float.max(axis=0)).astype(int) + 1, np.asarray(shape[:3]) - 1
    )
    if np.any(v_lo > v_hi):
        return False

    voxels, world = _world_slab_voxels(
        roi_affine, axis, plane_coord, half_thickness, v_lo, v_hi
    )
    if len(voxels) == 0:
        return False

    px = world[:, plane_axes[0]]
    py = world[:, plane_axes[1]]
    poly = world_points[:, plane_axes]
    inside = np.zeros(px.shape, dtype=bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cross = ((yi > py) != (yj > py)) & (
            px < (xj - xi) * (py - yi) / (yj - yi + 1e-10) + xi
        )
        inside ^= cross
        j = i
    if not np.any(inside):
        return False

    chosen = voxels[inside]
    roi_data[chosen[:, 0], chosen[:, 1], chosen[:, 2]] = 1
    return True


def _display_points_to_voxel(
    points: np.ndarray,
    roi_inv_affine: np.ndarray,
    actor_obj: Any = None,
) -> np.ndarray:
    """Convert 2D-displayed world point(s) to continuous voxel coordinates."""
    points_arr = np.asarray(points, dtype=float)
    single_point = points_arr.ndim == 1
    pts_2d = points_arr.reshape(1, 3) if single_point else points_arr
    homog_points = np.hstack([pts_2d, np.ones((len(pts_2d), 1))])

    if actor_obj is None:
        # Fallback to affine (RAS+ data — inv_affine gives correct voxel indices)
        vox_points = np.dot(roi_inv_affine, homog_points.T).T[:, :3]
    else:
        import vtk

        matrix = actor_obj.GetMatrix()
        inv_matrix = vtk.vtkMatrix4x4()
        inv_matrix.DeepCopy(matrix)
        inv_matrix.Invert()

        mat_np = np.zeros((4, 4))
        for r in range(4):
            for c in range(4):
                mat_np[r, c] = inv_matrix.GetElement(r, c)

        model_points = np.dot(mat_np, homog_points.T).T[:, :3]

        # Get image data for spacing/origin
        mapper = actor_obj.GetMapper()
        image_data = mapper.GetInput()

        if not image_data or not isinstance(image_data, vtk.vtkImageData):
            try:
                conn = mapper.GetInputConnection(0, 0)
                if conn:
                    producer = conn.GetProducer()
                    if hasattr(producer, "GetInputConnection"):
                        input_conn = producer.GetInputConnection(0, 0)
                        if input_conn:
                            image_data = input_conn.GetProducer().GetOutput()
            except (AttributeError, RuntimeError):
                logger.debug("Failed to traverse VTK pipeline for image data.")

        if image_data and isinstance(image_data, vtk.vtkImageData):
            spacing = image_data.GetSpacing()
            origin = image_data.GetOrigin()
            vox_points = (model_points - np.array(origin)) / np.array(spacing)
        else:
            vox_points = model_points

    return vox_points[0] if single_point else vox_points


def _fill_polygon(
    roi_data: np.ndarray,
    vox_points_float: np.ndarray,
    shape: Tuple[int, ...],
    view_type: str,
) -> bool:
    """Fills the interior of the drawn polygon using ray casting."""
    if len(vox_points_float) < 3:
        return False

    # Determine indices (columns) for 2D plane
    const_axis = 2  # Default axial
    plane_axes = (0, 1)

    if view_type == "axial":
        const_axis = 2
        plane_axes = (0, 1)
    elif view_type == "coronal":
        const_axis = 1
        plane_axes = (0, 2)
    elif view_type == "sagittal":
        const_axis = 0
        plane_axes = (1, 2)

    # Get the slice index (average of all points in const axis)
    const_val = int(np.round(np.mean(vox_points_float[:, const_axis])))
    if const_val < 0 or const_val >= shape[const_axis]:
        return False

    # Get 2D polygon vertices
    poly = vox_points_float[:, plane_axes]

    # Bounding Box
    min_x = int(np.floor(np.min(poly[:, 0])))
    max_x = int(np.ceil(np.max(poly[:, 0])))
    min_y = int(np.floor(np.min(poly[:, 1])))
    max_y = int(np.ceil(np.max(poly[:, 1])))

    min_x = max(0, min_x)
    max_x = min(shape[plane_axes[0]] - 1, max_x)
    min_y = max(0, min_y)
    max_y = min(shape[plane_axes[1]] - 1, max_y)

    # Create grid points
    x_range = np.arange(min_x, max_x + 1)
    y_range = np.arange(min_y, max_y + 1)

    if len(x_range) == 0 or len(y_range) == 0:
        return False

    xx, yy = np.meshgrid(x_range, y_range)
    points = np.vstack((xx.flatten(), yy.flatten())).T

    if len(points) == 0:
        return False

    # Ray Casting Algorithm (Vectorized)
    path = poly
    n_vertices = len(path)
    j = n_vertices - 1

    x = points[:, 0]
    y = points[:, 1]

    mask = np.zeros(len(points), dtype=bool)

    for i in range(n_vertices):
        xi, yi = path[i]
        xj, yj = path[j]

        # Intersection condition
        # 1. Edge must cross the horizontal ray line (yi > y) != (yj > y)
        # 2. Intersection x-coordinate must be less than point x (ray to the right)
        intersect = ((yi > y) != (yj > y)) & (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-10) + xi
        )

        mask ^= intersect
        j = i

    # Reshape mask back to grid shape (rows=y, cols=x)
    mask_grid = mask.reshape(len(y_range), len(x_range))

    # Transpose to match (X, Y) indexing for ROI data assignment
    mask_transposed = mask_grid.T

    # Build slicing tuple
    slices = [slice(None)] * 3
    slices[const_axis] = const_val
    slices[plane_axes[0]] = slice(min_x, max_x + 1)
    slices[plane_axes[1]] = slice(min_y, max_y + 1)

    # Fill
    roi_patch = roi_data[tuple(slices)]
    roi_patch[mask_transposed] = 1

    return True


class DrawingRasterizerMixin:
    """Mixin implementing voxel rasterization methods for DrawingManager."""

    panel: "VTKPanel"

    def _world_to_voxel_points(
        self,
        roi_name: str,
        roi_inv_affine: np.ndarray,
        shape: Tuple[int, ...],
        view_type: str,
    ) -> np.ndarray:
        """Convert world points to voxel coordinates."""
        actor_key = f"{view_type}_2d"
        roi_actors = self.panel.roi_slice_actors.get(roi_name)
        actor_obj = roi_actors[actor_key] if roi_actors and actor_key in roi_actors else None
        points_world = np.array(self.panel.drawing_preview_points)
        return _display_points_to_voxel(points_world, roi_inv_affine, actor_obj)

    def _rasterize_sphere(
        self,
        roi_name: str,
        roi_data: np.ndarray,
        vox_points_float: np.ndarray,
        shape: Tuple[int, ...],
        view_type: str,
    ) -> bool:
        """Rasterize a sphere ROI."""
        if len(vox_points_float) < 2:
            return False

        center_vox = vox_points_float[0]
        radius_world = np.linalg.norm(
            self.panel.drawing_preview_points[0] - self.panel.drawing_preview_points[1]
        )

        # Remove any existing 3D rectangle actor
        if roi_name in self.panel.roi_slice_actors:
            old_rect = self.panel.roi_slice_actors[roi_name].get("rectangle_3d")
            if old_rect:
                self.panel.scene.rm(old_rect)
                self.panel.roi_slice_actors[roi_name]["rectangle_3d"] = None
            old_pts = self.panel.roi_slice_actors[roi_name].get("rectangle_points")
            if old_pts is not None:
                self.panel.roi_slice_actors[roi_name]["rectangle_points"] = None

        # Clear rectangle params
        self.panel.rectangle_params_per_roi.pop(roi_name, None)

        _clear_roi_for_shape(roi_data)

        roi_affine = self.panel.main_window.roi_layers[roi_name]["affine"]
        _rasterize_world_sphere(
            roi_data,
            center_vox,
            radius_world,
            roi_affine,
            shape,
            1,
        )

        center_to_store = self.panel.drawing_preview_points[0].copy()
        if view_type in ["axial", "coronal"]:
            center_to_store[0] = -center_to_store[0]

        self.panel.sphere_params_per_roi[roi_name] = {
            "center": center_to_store,
            "radius": radius_world,
            "roi_name": roi_name,
            "view_type": view_type,
        }

        return True

    def _rasterize_rectangle(
        self,
        roi_name: str,
        roi_data: np.ndarray,
        vox_points_float: np.ndarray,
        shape: Tuple[int, ...],
        view_type: str,
    ) -> bool:
        """Rasterize a rectangle ROI."""
        # Remove any existing 3D sphere actor and source
        if roi_name in self.panel.roi_slice_actors:
            old_sphere = self.panel.roi_slice_actors[roi_name].get("sphere_3d")
            if old_sphere:
                self.panel.scene.rm(old_sphere)
                self.panel.roi_slice_actors[roi_name]["sphere_3d"] = None
            old_src = self.panel.roi_slice_actors[roi_name].get("sphere_source")
            if old_src is not None:
                self.panel.roi_slice_actors[roi_name]["sphere_source"] = None

        # Clear sphere params
        self.panel.sphere_params_per_roi.pop(roi_name, None)

        if len(vox_points_float) < 2:
            return False

        roi_layer = self.panel.main_window.roi_layers[roi_name]
        roi_affine = roi_layer["affine"]
        reslice_active = _roi_uses_world_reslice(self.panel, roi_name)

        # Store params with 3D-corrected coordinates
        start_to_store = self.panel.drawing_preview_points[0].copy()
        end_to_store = self.panel.drawing_preview_points[1].copy()
        if view_type in ["axial", "coronal"]:
            start_to_store[0] = -start_to_store[0]
            end_to_store[0] = -end_to_store[0]

        if reslice_active:
            world_geom = _world_rectangle_geometry(
                start_to_store,
                end_to_store,
                roi_affine,
                roi_layer["inv_affine"],
                shape,
                view_type,
            )
            if world_geom is None:
                return False
            world_min, world_max, corners_world, voxels = world_geom
            _clear_roi_for_shape(roi_data)
            roi_data[voxels[:, 0], voxels[:, 1], voxels[:, 2]] = 1
            self.panel.rectangle_params_per_roi[roi_name] = {
                "start": start_to_store,
                "end": end_to_store,
                "view_type": view_type,
                "world_min": world_min,
                "world_max": world_max,
                "corners": corners_world,
            }
            return True

        geometry = _rectangle_grid_geometry(
            vox_points_float, roi_affine, shape, view_type
        )
        if geometry is None:
            return False
        min_v, max_v, corners_world = geometry

        _clear_roi_for_shape(roi_data)

        roi_data[
            min_v[0] : max_v[0] + 1,
            min_v[1] : max_v[1] + 1,
            min_v[2] : max_v[2] + 1,
        ] = 1

        self.panel.rectangle_params_per_roi[roi_name] = {
            "start": start_to_store,
            "end": end_to_store,
            "view_type": view_type,
            "voxel_min": min_v.copy(),
            "voxel_max": max_v.copy(),
            "corners": corners_world,
        }

        return True

    def _rasterize_freehand(
        self,
        roi_data: np.ndarray,
        vox_points_float: np.ndarray,
        shape: Tuple[int, ...],
        view_type: str,
        *,
        roi_name: str | None = None,
    ) -> bool:
        """Rasterize freehand drawing (pencil/eraser)."""
        all_indices = []

        if len(vox_points_float) == 1:
            all_indices.append(vox_points_float)
        else:
            for i in range(len(vox_points_float) - 1):
                p0 = vox_points_float[i]
                p1 = vox_points_float[i + 1]
                dist = np.linalg.norm(p1 - p0)
                n_steps = int(np.ceil(dist * 10))

                MAX_STEPS = 100000
                if n_steps > MAX_STEPS:
                    logger.debug(
                        f"Ignoring draw stroke with excessive distance: {dist}"
                    )
                    continue

                if n_steps > 0:
                    try:
                        segment_points = np.linspace(p0, p1, num=n_steps + 1)
                        all_indices.append(segment_points)
                    except (ValueError, MemoryError) as e:
                        logger.debug(f"Skipping invalid segment: {e}")
                        continue

        if not all_indices:
            return False

        full_path = np.vstack(all_indices)
        brush_size = getattr(self.panel.main_window, "draw_brush_size", 1)
        reslice_active = _roi_uses_world_reslice(self.panel, roi_name)
        if brush_size > 1 and reslice_active:
            roi_layer = (
                self.panel.main_window.roi_layers.get(roi_name)
                if roi_name is not None
                else None
            )
            if roi_layer is not None:
                axis = {"sagittal": 0, "coronal": 1, "axial": 2}.get(view_type)
                if axis is not None:
                    in_plane = [idx for idx in range(3) if idx != axis]
                    steps = _world_ras_step_sizes(roi_layer["affine"])
                    lower = -((brush_size - 1) // 2)
                    upper = (brush_size // 2) + 1
                    ras_offsets = []
                    for da in range(lower, upper):
                        for db in range(lower, upper):
                            vec = np.zeros(3, dtype=np.float64)
                            vec[in_plane[0]] = da * steps[in_plane[0]]
                            vec[in_plane[1]] = db * steps[in_plane[1]]
                            ras_offsets.append(vec)
                    vox_offsets = (
                        roi_layer["inv_affine"][:3, :3] @ np.asarray(ras_offsets).T
                    ).T
                    full_path = (
                        full_path[:, np.newaxis, :] + vox_offsets[np.newaxis, :, :]
                    ).reshape(-1, 3)

        indices = np.round(full_path).astype(int)

        valid_mask = (
            (indices[:, 0] >= 0)
            & (indices[:, 0] < shape[0])
            & (indices[:, 1] >= 0)
            & (indices[:, 1] < shape[1])
            & (indices[:, 2] >= 0)
            & (indices[:, 2] < shape[2])
        )
        valid_indices = indices[valid_mask]

        if len(valid_indices) == 0:
            return False

        # Apply native-grid brush expansion when not already expanded in world RAS.
        if brush_size > 1 and not reslice_active:
            valid_indices = self._expand_brush(
                valid_indices, shape, view_type, brush_size
            )

        if len(valid_indices) == 0:
            return False

        # Get current values
        current_values = roi_data[
            valid_indices[:, 0], valid_indices[:, 1], valid_indices[:, 2]
        ]

        is_eraser = getattr(self.panel, "is_eraser_mode", False)

        foreground = current_values > 0
        changed = valid_indices[foreground if is_eraser else ~foreground]
        if len(changed) == 0:
            return False
        roi_data[tuple(changed.T)] = 0 if is_eraser else 1
        return True

    def _expand_brush(
        self,
        valid_indices: np.ndarray,
        shape: Tuple[int, ...],
        view_type: str,
        brush_size: int,
    ) -> np.ndarray:
        """Expand indices based on brush size."""
        lower = -((brush_size - 1) // 2)
        upper = (brush_size // 2) + 1
        r_full = range(lower, upper)
        r_flat = range(0, 1)

        rx, ry, rz = r_full, r_full, r_full

        if view_type == "axial":
            rz = r_flat
        elif view_type == "coronal":
            ry = r_flat
        elif view_type == "sagittal":
            rx = r_flat

        offsets = []
        for dx in rx:
            for dy in ry:
                for dz in rz:
                    offsets.append([dx, dy, dz])
        offsets = np.array(offsets)

        expanded_indices = valid_indices[:, np.newaxis, :] + offsets[np.newaxis, :, :]
        valid_indices = expanded_indices.reshape(-1, 3)

        valid_mask = (
            (valid_indices[:, 0] >= 0)
            & (valid_indices[:, 0] < shape[0])
            & (valid_indices[:, 1] >= 0)
            & (valid_indices[:, 1] < shape[1])
            & (valid_indices[:, 2] >= 0)
            & (valid_indices[:, 2] < shape[2])
        )
        return valid_indices[valid_mask]

    def _rasterize_sphere_at_position(
        self,
        roi_name: str,
        roi_data: np.ndarray,
        center_w: np.ndarray,
        radius_w: float,
        shape: Tuple[int, ...],
        view_type: str,
        fill_val: int,
    ) -> None:
        """Rasterize a sphere at the given world position."""
        roi_layer = self.panel.main_window.roi_layers[roi_name]
        roi_inv_affine = roi_layer["inv_affine"]

        actor_key = f"{view_type}_2d"
        roi_actors = self.panel.roi_slice_actors.get(roi_name)
        actor_obj = roi_actors[actor_key] if roi_actors and actor_key in roi_actors else None

        center_vox = _display_points_to_voxel(center_w, roi_inv_affine, actor_obj)

        _rasterize_world_sphere(
            roi_data,
            center_vox,
            radius_w,
            roi_layer["affine"],
            shape,
            fill_val,
        )

    def _fill_polygon(
        self,
        roi_name: str,
        roi_data: np.ndarray,
        vox_points_float: np.ndarray,
        shape: Tuple[int, ...],
        view_type: str,
    ) -> bool:
        """Fills the interior of the drawn polygon using ray casting."""
        panel = getattr(self, "panel", None)
        if (
            panel is not None
            and _roi_uses_world_reslice(panel, roi_name)
            and panel.drawing_preview_points
        ):
            world_points = np.asarray(panel.drawing_preview_points, dtype=np.float64).copy()
            if view_type in ("axial", "coronal"):
                world_points[:, 0] = -world_points[:, 0]
            roi_affine = panel.main_window.roi_layers[roi_name]["affine"]
            return _fill_world_polygon(
                roi_data, world_points, vox_points_float, roi_affine, shape, view_type
            )
        return _fill_polygon(roi_data, vox_points_float, shape, view_type)
