# -*- coding: utf-8 -*-

"""
Anatomical slice and 2D navigation manager for TractEdit visualization.

Declares the explicit axis/orientation/radiological-flip specification for the
three orthogonal 2D views and manages anatomical slice actors, slice indices,
RAS-to-voxel navigation, and slow slice UI updates.
"""

# ============================================================================
# Imports
# ============================================================================

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np
import vtk

from ..render_batch import batch_render
from . import coordinates
from .actors import ResliceSliceActor

if TYPE_CHECKING:
    from .vtk_panel import VTKPanel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OrthoViewSpec:
    """Explicit plane orientation, radiological mirror, and camera spec."""

    name: str
    axis: str
    slice_axis: int
    view_sign: int
    view_up_axis: int
    radiological: bool


ORTHO_VIEW_SPECS: Tuple[OrthoViewSpec, ...] = (
    OrthoViewSpec(
        name="axial",
        axis="z",
        slice_axis=2,
        view_sign=1,
        view_up_axis=1,
        radiological=True,
    ),
    OrthoViewSpec(
        name="coronal",
        axis="y",
        slice_axis=1,
        view_sign=-1,
        view_up_axis=2,
        radiological=True,
    ),
    OrthoViewSpec(
        name="sagittal",
        axis="x",
        slice_axis=0,
        view_sign=1,
        view_up_axis=2,
        radiological=False,
    ),
)


_WORLD_NORMALS = {
    "axial": (0.0, 0.0, 1.0),
    "coronal": (0.0, 1.0, 0.0),
    "sagittal": (1.0, 0.0, 0.0),
}


def _vtk_panel_module():
    from . import vtk_panel

    return vtk_panel


def _slice_extent_for_axis(
    x_ext: Tuple[int, int],
    y_ext: Tuple[int, int],
    z_ext: Tuple[int, int],
    slice_axis: int,
    slice_index: int,
) -> Tuple[int, int, int, int, int, int]:
    """Build a 6-element display extent fixing one voxel axis to slice_index."""
    extent = [x_ext[0], x_ext[1], y_ext[0], y_ext[1], z_ext[0], z_ext[1]]
    extent[2 * slice_axis] = slice_index
    extent[2 * slice_axis + 1] = slice_index
    return tuple(extent)


# ============================================================================
# Slice Manager Class
# ============================================================================


class SliceManager:
    """Manages anatomical slice actors and 2D/3D slice navigation."""

    def __init__(self, vtk_panel: "VTKPanel") -> None:
        self.panel = vtk_panel
        self._affine_key = None
        self._inverse_affine = None
        self._navigation_picker = vtk.vtkCellPicker()
        self._navigation_picker.SetTolerance(0.005)
        self.window_level = None
        self.intensity_ranges = {}
        self._intensity_stats_cache = None
        self.linear = False
        self._linear_user_override = False
        self.world_ras_slices = True
        self.current_ras_point: Optional[np.ndarray] = None
        self._ras_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._ras_clip_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._ras_steps: Optional[np.ndarray] = None
        self.show_planes = {spec.name: True for spec in ORTHO_VIEW_SPECS}
        self.show_crosshairs = True

    def uses_world_ras_reslice(self, affine: Optional[np.ndarray] = None) -> bool:
        """Return True when anatomical slices should reslice along world RAS."""
        if not self.world_ras_slices:
            return False
        if affine is None:
            mw = getattr(self.panel, "main_window", None)
            affine = getattr(mw, "anatomical_image_affine", None) if mw else None
        if affine is None:
            return False
        return not coordinates.is_axis_aligned_affine(affine)

    def is_reslice_active(self) -> bool:
        """Return True when the live anatomical actors use world-RAS reslicing."""
        return isinstance(
            getattr(self.panel, "axial_slice_actor", None), ResliceSliceActor
        )

    def slice_plane_origin(self, radiological: bool = False) -> Optional[np.ndarray]:
        """Return the current world-RAS plane origin in displayed coordinates."""
        if self.current_ras_point is None:
            return None
        origin = self.current_ras_point.copy()
        if radiological:
            origin[0] = -origin[0]
        return origin

    @staticmethod
    def _apply_reslice_plane(
        actor_obj: ResliceSliceActor,
        ras_point: np.ndarray,
        view_name: str,
        radiological: bool,
    ) -> None:
        origin = (
            (-float(ras_point[0]), float(ras_point[1]), float(ras_point[2]))
            if radiological
            else (float(ras_point[0]), float(ras_point[1]), float(ras_point[2]))
        )
        actor_obj.set_slice_plane(origin, _WORLD_NORMALS[view_name])

    @batch_render(lambda self: self.panel)
    def set_world_ras_slices(self, enabled: bool) -> None:
        """Switch between world-RAS reslicing and native voxel-grid slicing."""
        enabled = bool(enabled)
        if self.world_ras_slices == enabled:
            return
        was_reslice = self.is_reslice_active()
        self.world_ras_slices = enabled
        panel = self.panel
        mw = getattr(panel, "main_window", None)
        if mw is None or mw.anatomical_image_data is None:
            return

        saved_wl = self.window_level
        saved_ras = (
            self.current_ras_point.copy()
            if was_reslice and self.current_ras_point is not None
            else None
        )
        if (
            saved_ras is None
            and mw.anatomical_image_affine is not None
            and all(panel.current_slice_indices.get(a) is not None for a in "xyz")
        ):
            saved_ras = coordinates.voxel_to_world(
                [
                    panel.current_slice_indices["x"],
                    panel.current_slice_indices["y"],
                    panel.current_slice_indices["z"],
                ],
                mw.anatomical_image_affine,
            )

        self.update_anatomical_slices(preserve_view=True)
        if saved_wl is not None and self.window_level is not None:
            self.window_level = saved_wl
            self.apply_image_properties()

        if saved_ras is not None:
            if self.is_reslice_active():
                self._update_reslice_point(
                    saved_ras, {"x": True, "y": True, "z": True}
                )
            else:
                new_x, new_y, new_z = self._ras_to_clamped_voxel(saved_ras)
                panel.set_slice_indices(x=new_x, y=new_y, z=new_z)

        scene_mgr = getattr(panel, "scene_manager", None)
        if scene_mgr is not None and hasattr(scene_mgr, "reorient_ortho_cameras"):
            scene_mgr.reorient_ortho_cameras()

        for key, layer in getattr(mw, "roi_layers", {}).items():
            old_actors = panel.roi_slice_actors.get(key)
            panel.add_roi_layer(key, layer["data"], layer["affine"], render=False)
            if old_actors and panel.roi_slice_actors.get(key) is not old_actors:
                panel._remove_actor_set(old_actors)

        panel._update_slow_slice_components(render=False)
        panel._render_all()
        data_panel = getattr(mw, "data_panel_manager", None)
        if data_panel is not None and hasattr(
            data_panel, "refresh_image_alignment_items"
        ):
            data_panel.refresh_image_alignment_items()

    def seed_intensity_stats(self, image_data: np.ndarray, stats) -> None:
        """Cache precomputed (auto_range, full_range) for image_data."""
        if stats is not None and image_data is not None:
            self._intensity_stats_cache = (image_data, stats[0], stats[1])

    def set_interpolation(self, linear: bool) -> None:
        self.linear = bool(linear)
        self._linear_user_override = True
        self.apply_image_properties()
        self.panel._render_all()

    def apply_image_properties(self) -> None:
        for spec in ORTHO_VIEW_SPECS:
            for suffix in ("_slice_actor", "_slice_actor_2d"):
                image = getattr(self.panel, spec.name + suffix, None)
                if image is None:
                    continue
                image.SetInterpolate(self.linear)
                if self.window_level is not None:
                    width, level = self.window_level
                    image.GetProperty().SetColorWindow(width)
                    image.GetProperty().SetColorLevel(level)

    def set_window_level(self, width: float, level: float) -> None:
        if (self.window_level is None or not np.isfinite(width) or width <= 0
                or not np.isfinite(level) or self.window_level == (width, level)):
            return
        self.window_level = (width, level)
        self.apply_image_properties()
        self.panel._render_all()

    def set_window_preset(self, preset: str) -> None:
        if preset in self.intensity_ranges:
            low, high = self.intensity_ranges[preset]
            self.set_window_level(high - low, (high + low) / 2)

    def set_anatomical_slice_visibility(self, visible: bool) -> None:
        """Sets visibility for anatomical slices and associated crosshairs."""
        panel = self.panel
        for suffix in ("_slice_actor", "_slice_actor_2d", "_crosshair_actor"):
            for spec in ORTHO_VIEW_SPECS:
                act = getattr(panel, f"{spec.name}{suffix}", None)
                if act:
                    enabled = True
                    if suffix == "_slice_actor":
                        enabled = self.show_planes[spec.name]
                    elif suffix == "_crosshair_actor":
                        enabled = self.show_crosshairs
                    act.SetVisibility(visible and enabled)

        for stack in getattr(panel, "_slice_stacks_2d", {}).values():
            panel._update_stack_active_layer(stack)
        panel._render_all()

    def initialize_3d_camera(self) -> None:
        """Position the 3D camera to frame the anatomical image properly.

        Lets VTK compute optimal centering from all slice actor bounds,
        then overrides the viewing angle to an anterior-facing coronal view
        in scanner-RAS coordinates.
        """
        panel = self.panel
        if not panel.scene or not panel.coronal_slice_actor:
            return

        # Let VTK center on the visible geometry (all 3 slice actors)
        panel.scene.reset_camera()

        cam = panel.scene.GetActiveCamera()
        fp = cam.GetFocalPoint()

        # Compute camera distance from the image extent
        bounds = panel.coronal_slice_actor.GetBounds()
        extent_x = abs(bounds[1] - bounds[0])
        extent_z = abs(bounds[5] - bounds[4])
        max_extent = max(extent_x, extent_z)
        distance = max_extent * 2.0 if max_extent > 0.0 else cam.GetDistance()

        # Anterior-facing view aligned with scanner RAS.
        cam.SetPosition(fp[0], fp[1] + distance, fp[2])
        cam.SetViewUp(0.0, 0.0, 1.0)

        panel.scene.reset_clipping_range()

    @batch_render(lambda self: self.panel)
    def update_anatomical_slices(self, preserve_view: bool = False) -> None:
        """Creates or updates the FURY slicer actors for anatomical image."""
        panel = self.panel
        vp_mod = _vtk_panel_module()
        if not panel.scene:
            return
        if not panel.main_window or panel.main_window.anatomical_image_data is None:
            panel.clear_anatomical_slices()
            return

        image_data = panel.main_window.anatomical_image_data
        affine = panel.main_window.anatomical_image_affine

        # Basic checks
        if image_data is None or affine is None or image_data.ndim < 3:
            logger.error("Invalid image data or affine provided for slices.")
            panel.clear_anatomical_slices()
            return

        # Preserve F-contiguous float32 so VTK swapaxes(0, 2) stays zero-copy.
        source_image_data = image_data
        if image_data.dtype != np.float32 or not (
            image_data.flags["C_CONTIGUOUS"] or image_data.flags["F_CONTIGUOUS"]
        ):
            image_data = np.ascontiguousarray(image_data, dtype=np.float32)

        # Get dimensions and extents
        shape = image_data.shape[:3]

        panel.image_shape_vox = shape
        panel.image_extents["x"] = (0, shape[0] - 1)
        panel.image_extents["y"] = (0, shape[1] - 1)
        panel.image_extents["z"] = (0, shape[2] - 1)

        # Store full-resolution shape from mmap image if available
        mmap_img = getattr(panel.main_window, "anatomical_mmap_image", None)
        if mmap_img is not None:
            mmap_shape = mmap_img.shape
            panel.mmap_image_shape = mmap_shape
            panel.mmap_image_extents["x"] = (0, mmap_shape[0] - 1)
            panel.mmap_image_extents["y"] = (0, mmap_shape[1] - 1)
            panel.mmap_image_extents["z"] = (0, mmap_shape[2] - 1)
            logger.info(
                f"Mmap image available: full-res shape {mmap_shape}, "
                f"display shape {shape}"
            )
        else:
            panel.mmap_image_shape = None
            panel.mmap_image_extents = {"x": None, "y": None, "z": None}

        # Initialize or keep current slice indices
        for axis_idx, axis in enumerate(("x", "y", "z")):
            if (
                panel.current_slice_indices[axis] is None
                or panel.current_slice_indices[axis] > panel.image_extents[axis][1]
            ):
                panel.current_slice_indices[axis] = shape[axis_idx] // 2

        current_x = panel.current_slice_indices["x"]
        current_y = panel.current_slice_indices["y"]
        current_z = panel.current_slice_indices["z"]
        x_extent = panel.image_extents["x"]
        y_extent = panel.image_extents["y"]
        z_extent = panel.image_extents["z"]

        # Clear existing slicer actors
        panel.clear_anatomical_slices(reset_state=False)

        try:
            if image_data.ndim == 4 and image_data.shape[-1] == 3:
                value_range = (0.0, 255.0)
                self.window_level = None
                self.intensity_ranges = {}
            else:
                cached = self._intensity_stats_cache
                if cached is not None and (
                    cached[0] is source_image_data or cached[0] is image_data
                ):
                    value_range, full_range = cached[1], cached[2]
                else:
                    from ..image_volume import compute_scalar_intensity_ranges

                    value_range, full_range = compute_scalar_intensity_ranges(
                        image_data
                    )
                    self._intensity_stats_cache = (
                        source_image_data,
                        value_range,
                        full_range,
                    )
                self.intensity_ranges = {
                    "Auto": value_range, "Min/Max": full_range, "FA 0–1": (0., 1.),
                }
                low, high = value_range
                self.window_level = (high - low, (high + low) / 2)

            # Get opacity from MainWindow state
            slicer_opacity = getattr(panel.main_window, "image_opacity", 1.0)
            interpolation_mode = "nearest"
            reslice_mode = self.uses_world_ras_reslice(affine)
            if not self._linear_user_override:
                self.linear = bool(reslice_mode)
            self._ras_bounds = coordinates.volume_ras_bounds(
                shape, affine, half_voxel=False
            )
            self._ras_clip_bounds = coordinates.volume_ras_bounds(
                shape, affine, half_voxel=True
            )
            self._ras_steps = coordinates.world_ras_step_sizes(affine)
            if preserve_view and self.current_ras_point is not None:
                ras_min, ras_max = self._ras_bounds
                self.current_ras_point = np.clip(
                    self.current_ras_point, ras_min, ras_max
                )
            else:
                self.current_ras_point = coordinates.voxel_to_world(
                    [current_x, current_y, current_z], affine
                )

            if reslice_mode:
                panel.axial_slice_actor = vp_mod.create_reslice_slicer_actor(
                    image_data,
                    affine,
                    value_range,
                    slicer_opacity,
                    interpolation_mode,
                )
            else:
                # One native-grid pipeline is shared by all anatomical views.
                panel.axial_slice_actor = vp_mod.create_slicer_actor(
                    image_data,
                    affine,
                    value_range,
                    slicer_opacity,
                    interpolation_mode,
                )
            if panel.axial_slice_actor is None:
                raise RuntimeError("Could not create anatomical slicer actor.")
            if not reslice_mode and self.window_level is not None:
                # Bypass FURY's RGB lookup so clipped intensities remain available.
                base = panel.axial_slice_actor
                base.input_connection(base.output.GetInputAlgorithm())
            panel.coronal_slice_actor = panel.axial_slice_actor.copy()
            panel.sagittal_slice_actor = panel.axial_slice_actor.copy()
            panel.axial_slice_actor_2d = panel.axial_slice_actor.copy()
            panel.coronal_slice_actor_2d = panel.axial_slice_actor.copy()
            panel.sagittal_slice_actor_2d = panel.axial_slice_actor.copy()
            self.apply_image_properties()

            for spec in ORTHO_VIEW_SPECS:
                actor_3d = getattr(panel, f"{spec.name}_slice_actor")
                actor_2d = getattr(panel, f"{spec.name}_slice_actor_2d")
                for actor_obj in (actor_3d, actor_2d):
                    mapper = actor_obj.GetMapper()
                    if mapper is not None and hasattr(mapper, "SetNumberOfThreads"):
                        # Avoid vtkMultiThreader thread spawns on 2D slice updates.
                        mapper.SetNumberOfThreads(1)
                vp_mod.apply_slicer_affine(actor_3d, affine)
                vp_mod.apply_slicer_affine(
                    actor_2d, affine, radiological=spec.radiological
                )
                actor_2d.GetProperty().SetOpacity(1.0)

            for spec in ORTHO_VIEW_SPECS:
                actor_3d = getattr(panel, f"{spec.name}_slice_actor")
                actor_2d = getattr(panel, f"{spec.name}_slice_actor_2d")
                if reslice_mode:
                    actor_3d.set_interactive_quality(True)
                    actor_2d.set_interactive_quality(False)
                    self._apply_reslice_plane(
                        actor_3d, self.current_ras_point, spec.name, False
                    )
                    self._apply_reslice_plane(
                        actor_2d,
                        self.current_ras_point,
                        spec.name,
                        spec.radiological,
                    )
                else:
                    extent = _slice_extent_for_axis(
                        x_extent,
                        y_extent,
                        z_extent,
                        spec.slice_axis,
                        panel.current_slice_indices[spec.axis],
                    )
                    actor_3d.display_extent(*extent)
                    actor_2d.display_extent(*extent)
                panel.scene.add(actor_3d)
                if getattr(panel, f"{spec.name}_scene", None):
                    panel._add_slice_to_stack(spec.name, actor_2d, 0)

            # Create crosshair actors
            panel._create_or_update_crosshairs()
            self.set_anatomical_slice_visibility(
                getattr(panel.main_window, "image_is_visible", True)
            )

        except TypeError as te:
            error_msg = f"TypeError during slice actor creation/display: {te}"
            logger.error(error_msg, exc_info=True)
            if preserve_view:
                panel.clear_anatomical_slices(reset_state=False)
                raise
            vp_mod.QMessageBox.critical(
                panel.main_window, "Slice Actor TypeError", error_msg
            )
            panel.clear_anatomical_slices()
        except (RuntimeError, ValueError, AttributeError) as e:
            error_msg = f"Error during anatomical slice actor creation/addition: {e}"
            logger.error(error_msg, exc_info=True)
            if preserve_view:
                panel.clear_anatomical_slices(reset_state=False)
                raise
            vp_mod.QMessageBox.critical(
                panel.main_window, "Slice Actor Error", error_msg
            )
            panel.clear_anatomical_slices()

        if not preserve_view:
            panel._setup_ortho_cameras()
            panel._initialize_3d_camera()

        # Initialize scale bars for 2D views
        try:
            panel.scale_bar_manager.initialize(
                axial_renderer=panel.axial_overlay_renderer,
                coronal_renderer=panel.coronal_overlay_renderer,
                sagittal_renderer=panel.sagittal_overlay_renderer,
                axial_camera=panel.axial_scene.GetActiveCamera(),
                coronal_camera=panel.coronal_scene.GetActiveCamera(),
                sagittal_camera=panel.sagittal_scene.GetActiveCamera(),
            )
            panel.scale_bar_manager.update_all()
        except (RuntimeError, ValueError, AttributeError) as e:
            logger.warning(f"Failed to initialize scale bars: {e}")

        # Final render
        panel._render_all()
        panel.update_status(f"Slice View: X={current_x} Y={current_y} Z={current_z}")

    def clear_anatomical_slices(self, reset_state: bool = True) -> None:
        """Removes anatomical slice actors from all active scenes and resets slice state."""
        panel = self.panel
        panel._clear_crosshairs()

        actors_to_remove = [
            act
            for suffix in ("_slice_actor", "_slice_actor_2d")
            for spec in ORTHO_VIEW_SPECS
            if (act := getattr(panel, f"{spec.name}{suffix}", None)) is not None
        ]

        scenes_to_check = [
            s
            for s in (
                panel.scene,
                *(getattr(panel, f"{spec.name}_scene", None) for spec in ORTHO_VIEW_SPECS),
            )
            if s is not None
        ]

        scene_changed = False

        for slice_actor in actors_to_remove:
            panel._remove_slice_from_stacks(slice_actor)
            for scene in scenes_to_check:
                try:
                    scene.rm(slice_actor)
                    scene_changed = True
                except (ValueError, AttributeError):
                    pass
                except RuntimeError as e:
                    logger.error(f"Error removing slice actor: {e}", exc_info=True)

        # Reset actor references
        for suffix in ("_slice_actor", "_slice_actor_2d"):
            for spec in ORTHO_VIEW_SPECS:
                setattr(panel, f"{spec.name}{suffix}", None)

        if getattr(getattr(panel, "streamlines_manager", None), "slab_planes", ()):
            panel.streamlines_manager.update_slab()

        # Clear scale bars and release cached picker actor references
        panel.scale_bar_manager.clear()
        self._navigation_picker = vtk.vtkCellPicker()
        self._navigation_picker.SetTolerance(0.005)

        if reset_state:
            self._affine_key = None
            self._inverse_affine = None
            self.current_ras_point = None
            self._ras_bounds = None
            self._ras_clip_bounds = None
            self._ras_steps = None
            self.window_level = None
            self.intensity_ranges = {}
            self._intensity_stats_cache = None
            self.linear = False
            self._linear_user_override = False
            panel.current_slice_indices = {"x": None, "y": None, "z": None}
            panel.image_shape_vox = None
            panel.image_extents = {"x": None, "y": None, "z": None}
            panel.mmap_image_shape = None
            panel.mmap_image_extents = {"x": None, "y": None, "z": None}

        if scene_changed:
            panel._render_all()

    def set_anatomical_opacity(self, value: float) -> None:
        """Sets the opacity of the anatomical slices."""
        panel = self.panel
        for spec in ORTHO_VIEW_SPECS:
            act = getattr(panel, f"{spec.name}_slice_actor", None)
            if act:
                act.GetProperty().SetOpacity(value)
        panel.render_window.Render()

    @batch_render(lambda self: self.panel)
    def move_slice(self, axis: str, direction: int) -> None:
        """Moves the specified slice ('x', 'y', 'z') by 'direction' (+1 or -1)."""
        panel = self.panel
        if (
            not panel.image_shape_vox
            or axis not in panel.current_slice_indices
            or panel.current_slice_indices[axis] is None
        ):
            return

        axis_map = {"x": 0, "y": 1, "z": 2}
        axis_index = axis_map[axis]

        if (
            self.is_reslice_active()
            and self.current_ras_point is not None
            and self._ras_bounds is not None
            and self._ras_steps is not None
        ):
            ras_min, ras_max = self._ras_bounds
            seg_bounds = self._world_axis_segment_bounds(
                self.current_ras_point, axis_index
            )
            axis_min, axis_max = (
                seg_bounds
                if seg_bounds is not None
                else (float(ras_min[axis_index]), float(ras_max[axis_index]))
            )
            step = float(self._ras_steps[axis_index])
            current_coord = float(self.current_ras_point[axis_index])
            new_coord = float(
                np.clip(
                    current_coord + direction * step,
                    axis_min,
                    axis_max,
                )
            )
            if abs(new_coord - current_coord) <= 1e-9:
                panel.update_status(
                    f"Slice View: Reached {axis.upper()} limit "
                    f"({panel.current_slice_indices[axis]})."
                )
                return
            new_point = self.current_ras_point.copy()
            new_point[axis_index] = new_coord
            self._update_reslice_point(
                new_point,
                {"x": axis == "x", "y": axis == "y", "z": axis == "z"},
            )
            panel._update_slow_slice_components()
            return

        current_index = panel.current_slice_indices[axis]
        max_index = panel.image_shape_vox[axis_index] - 1

        new_index = max(0, min(current_index + direction, max_index))

        if new_index == current_index:
            panel.update_status(
                f"Slice View: Reached {axis.upper()} limit ({new_index})."
            )
            return

        panel.set_slice_indices(**{axis: new_index})
        panel._update_slow_slice_components()

    def _update_reslice_point(
        self,
        ras_point: np.ndarray,
        slice_moved: dict[str, bool],
        *,
        voxel_override: Optional[dict[str, int]] = None,
    ) -> None:
        """Move world-RAS slice planes, ROIs, crosshairs and 2D cameras."""
        panel = self.panel
        point = np.asarray(ras_point, dtype=np.float64)
        if self._ras_bounds is not None:
            point = np.clip(point, self._ras_bounds[0], self._ras_bounds[1])
        self.current_ras_point = point

        if voxel_override is not None:
            panel.current_slice_indices = dict(voxel_override)
        else:
            vx, vy, vz = self._ras_to_clamped_voxel(point)
            panel.current_slice_indices = {"x": vx, "y": vy, "z": vz}

        try:
            for spec in reversed(ORTHO_VIEW_SPECS):
                if slice_moved.get(spec.axis, False):
                    self._apply_reslice_plane(
                        getattr(panel, f"{spec.name}_slice_actor"),
                        point,
                        spec.name,
                        False,
                    )
                    act_2d = getattr(panel, f"{spec.name}_slice_actor_2d", None)
                    if act_2d:
                        self._apply_reslice_plane(
                            act_2d, point, spec.name, spec.radiological
                        )

            roi_mgr = getattr(panel, "roi_scene_manager", None)
            if roi_mgr is not None:
                roi_mgr.update_reslice_planes(point, slice_moved)

            panel._create_or_update_crosshairs()

            if slice_moved.get("x", False):
                panel._update_sagittal_camera()
            if slice_moved.get("y", False):
                panel._update_coronal_camera()
            if slice_moved.get("z", False):
                panel._update_axial_camera()

            panel._render_all()
        except (RuntimeError, ValueError, KeyError, AttributeError) as e:
            logger.error(f"Error updating world-RAS slices: {e}", exc_info=True)

    def set_slice_indices(
        self, x: Optional[int] = None, y: Optional[int] = None, z: Optional[int] = None
    ) -> None:
        """Sets slice indices and updates anatomical slices, ROIs, and crosshairs."""
        panel = self.panel
        if (
            not panel.image_shape_vox
            or not panel.axial_slice_actor
            or not panel.coronal_slice_actor
            or not panel.sagittal_slice_actor
        ):
            return

        current = panel.current_slice_indices

        new_x = x if x is not None else current["x"]
        new_y = y if y is not None else current["y"]
        new_z = z if z is not None else current["z"]

        new_x = max(panel.image_extents["x"][0], min(new_x, panel.image_extents["x"][1]))
        new_y = max(panel.image_extents["y"][0], min(new_y, panel.image_extents["y"][1]))
        new_z = max(panel.image_extents["z"][0], min(new_z, panel.image_extents["z"][1]))

        if new_x == current["x"] and new_y == current["y"] and new_z == current["z"]:
            return

        if self.is_reslice_active():
            affine = panel.main_window.anatomical_image_affine
            ras_point = coordinates.voxel_to_world([new_x, new_y, new_z], affine)
            self._update_reslice_point(
                ras_point,
                {"x": True, "y": True, "z": True},
                voxel_override={"x": new_x, "y": new_y, "z": new_z},
            )
            return

        panel.current_slice_indices = {"x": new_x, "y": new_y, "z": new_z}
        affine = getattr(panel.main_window, "anatomical_image_affine", None)
        if affine is not None:
            self.current_ras_point = coordinates.voxel_to_world(
                [new_x, new_y, new_z], affine
            )

        try:
            x_ext = panel.image_extents["x"]
            y_ext = panel.image_extents["y"]
            z_ext = panel.image_extents["z"]
            new_vals = {"x": new_x, "y": new_y, "z": new_z}
            slice_moved = {"x": False, "y": False, "z": False}

            for spec in reversed(ORTHO_VIEW_SPECS):
                val = new_vals[spec.axis]
                if val != current[spec.axis]:
                    extent = _slice_extent_for_axis(
                        x_ext, y_ext, z_ext, spec.slice_axis, val
                    )
                    getattr(panel, f"{spec.name}_slice_actor").display_extent(*extent)
                    act_2d = getattr(panel, f"{spec.name}_slice_actor_2d", None)
                    if act_2d:
                        act_2d.display_extent(*extent)
                    slice_moved[spec.axis] = True

            # Update all ROI slicers (native and resliced oblique ROIs)
            panel.roi_scene_manager.update_slice_extents(
                slice_moved, new_x, new_y, new_z
            )
            if self.current_ras_point is not None:
                update_reslice = getattr(
                    panel.roi_scene_manager, "update_reslice_planes", None
                )
                if callable(update_reslice):
                    update_reslice(self.current_ras_point, slice_moved)

            panel._create_or_update_crosshairs()

            # Update 2D cameras for moved slices
            if slice_moved["x"]:
                panel._update_sagittal_camera()
            if slice_moved["y"]:
                panel._update_coronal_camera()
            if slice_moved["z"]:
                panel._update_axial_camera()

            panel._render_all()

        except (RuntimeError, ValueError, KeyError, AttributeError) as e:
            logger.error(f"Error in set_slice_indices: {e}", exc_info=True)

    def update_slow_slice_components(self, *, render: bool = True) -> None:
        """Updates status text and RAS coordinates after a drag-navigate finishes."""
        panel = self.panel

        def _set_ras_display(coords):
            scalar_mgr = getattr(panel.main_window, "scalar_manager", None)
            if scalar_mgr is not None:
                scalar_mgr.update_ras_coordinate_display(coords)
            elif hasattr(panel.main_window, "update_ras_coordinate_display"):
                panel.main_window.update_ras_coordinate_display(coords)

        if (
            panel.main_window is None
            or any(value is None for value in panel.current_slice_indices.values())
            or not panel.image_extents["x"]
        ):
            if panel.main_window:
                _set_ras_display(None)
            return

        c = panel.current_slice_indices

        if self.is_reslice_active() and self.current_ras_point is not None:
            rx, ry, rz = self.current_ras_point
            status_msg = (
                f"World RAS: R={rx:.1f} A={ry:.1f} S={rz:.1f} mm  "
                f"(Voxel: X={c['x']}/{panel.image_extents['x'][1]} "
                f"Y={c['y']}/{panel.image_extents['y'][1]} "
                f"Z={c['z']}/{panel.image_extents['z'][1]})"
            )
        else:
            status_msg = (
                f"Slice View: X={c['x']}/{panel.image_extents['x'][1]}  "
                f"Y={c['y']}/{panel.image_extents['y'][1]}  "
                f"Z={c['z']}/{panel.image_extents['z'][1]}"
            )
        panel.update_status(status_msg, render=render)

        try:
            main_affine = panel.main_window.anatomical_image_affine
            if self.is_reslice_active() and self.current_ras_point is not None:
                _set_ras_display(self.current_ras_point)
            elif main_affine is not None:
                world_coord = panel._voxel_to_world(
                    [c["x"], c["y"], c["z"]], main_affine
                )
                _set_ras_display(world_coord)
            else:
                _set_ras_display(None)
        except (ValueError, IndexError, np.linalg.LinAlgError, AttributeError) as e:
            logger.error(f"Error updating RAS coordinate display: {e}")
            _set_ras_display(None)

    def _cached_inverse_affine(self, affine: np.ndarray) -> np.ndarray:
        matrix = np.asarray(affine, dtype=np.float64)
        key = matrix.tobytes()
        if key != self._affine_key:
            self._inverse_affine = np.linalg.inv(matrix)
            self._affine_key = key
        return self._inverse_affine

    def _world_axis_segment_bounds(
        self, point: np.ndarray, axis_index: int
    ) -> Optional[Tuple[float, float]]:
        """Return the [min, max] world-RAS range along axis_index inside the volume."""
        panel = self.panel
        affine = getattr(panel.main_window, "anatomical_image_affine", None)
        if affine is None or not panel.image_shape_vox:
            return None
        inv_affine = self._cached_inverse_affine(affine)
        v0 = (inv_affine @ np.append(point, 1.0))[:3]
        dv = inv_affine[:3, axis_index]
        t_min, t_max = -np.inf, np.inf
        for k in range(3):
            lo, hi = 0.0, float(panel.image_shape_vox[k] - 1)
            step = float(dv[k])
            if abs(step) <= 1e-12:
                if v0[k] < lo - 1e-6 or v0[k] > hi + 1e-6:
                    return None
                continue
            a = (lo - v0[k]) / step
            b = (hi - v0[k]) / step
            if a > b:
                a, b = b, a
            if a > t_min:
                t_min = a
            if b < t_max:
                t_max = b
        if not (np.isfinite(t_min) and np.isfinite(t_max)) or t_min > t_max:
            return None
        base = float(point[axis_index])
        return base + t_min, base + t_max

    def _ras_to_clamped_voxel(self, ras_coords) -> Tuple[int, int, int]:
        """Convert RAS world coordinates to integer voxel indices clamped to extents."""
        panel = self.panel
        inv_affine = self._cached_inverse_affine(
            panel.main_window.anatomical_image_affine
        )
        voxel_pos_float = panel._world_to_voxel(ras_coords, inv_affine)
        clamped = [
            max(
                panel.image_extents[axis][0],
                min(int(round(voxel_pos_float[idx])), panel.image_extents[axis][1]),
            )
            for idx, axis in enumerate(("x", "y", "z"))
        ]
        return clamped[0], clamped[1], clamped[2]

    @batch_render(lambda self: self.panel)
    def set_slices_from_ras(self, ras_coords: np.ndarray) -> None:
        """Moves the slice crosshairs to the specified RAS coordinate."""
        panel = self.panel
        if (
            panel.main_window is None
            or panel.main_window.anatomical_image_affine is None
            or not all(panel.image_extents.values())
            or panel.image_extents["x"] is None
        ):
            panel.update_status(
                "Error: Cannot set slices from RAS, no anatomical image loaded."
            )
            return

        try:
            if self.is_reslice_active():
                self._update_reslice_point(
                    np.asarray(ras_coords, dtype=np.float64),
                    {"x": True, "y": True, "z": True},
                )
                panel._update_slow_slice_components()
                return
            new_x, new_y, new_z = self._ras_to_clamped_voxel(ras_coords)
            panel.set_slice_indices(x=new_x, y=new_y, z=new_z)
            panel._update_slow_slice_components()
        except (ValueError, IndexError, np.linalg.LinAlgError, TypeError) as e:
            panel.update_status(f"Error setting slice from RAS: {e}")
            logger.error("Error setting slice from RAS:", exc_info=True)

    def navigate_2d_view(self, obj: vtk.vtkObject, event_id: str) -> None:
        """Picks the 3D coordinate from a 2D view and updates the slice indices."""
        panel = self.panel
        if (
            panel.main_window is None
            or panel.main_window.anatomical_image_data is None
            or None in panel.current_slice_indices.values()
        ):
            panel.is_navigating_2d = False  # avoid freeze
            return

        interactor = obj
        if not interactor:
            return
        display_pos = interactor.GetEventPosition()

        picker = self._navigation_picker
        renderer = interactor.GetRenderWindow().GetRenderers().GetFirstRenderer()
        if not renderer:
            return

        picker.Pick(display_pos[0], display_pos[1], 0, renderer)

        if picker.GetCellId() < 0:
            return

        world_pos = list(picker.GetPickPosition())

        matched_spec = next(
            (
                spec
                for spec in ORTHO_VIEW_SPECS
                if interactor == getattr(panel, f"{spec.name}_interactor", None)
            ),
            None,
        )
        # Reverse the X mirror composed into the 2D radiological actor matrix.
        if matched_spec is not None and matched_spec.radiological:
            world_pos[0] = -world_pos[0]

        try:
            if self.is_reslice_active() and self.current_ras_point is not None:
                target_ras = np.asarray(world_pos, dtype=np.float64)
                moved = {"x": True, "y": True, "z": True}
                if matched_spec is not None:
                    target_ras[matched_spec.slice_axis] = self.current_ras_point[
                        matched_spec.slice_axis
                    ]
                    moved[matched_spec.axis] = False
                self._update_reslice_point(target_ras, moved)
                return
            new_x, new_y, new_z = self._ras_to_clamped_voxel(world_pos)
            target = {"x": new_x, "y": new_y, "z": new_z}
            if matched_spec is not None:
                target[matched_spec.axis] = panel.current_slice_indices[matched_spec.axis]
            panel.set_slice_indices(**target)
        except (ValueError, IndexError, np.linalg.LinAlgError, RuntimeError) as e:
            logger.error("Error during 2D window click navigation:", exc_info=True)
            panel.update_status("Error navigating with click.")
