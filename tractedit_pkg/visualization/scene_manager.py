# -*- coding: utf-8 -*-

"""
Scene manager for TractEdit visualization.

Manages the 4-view camera states, crosshair updates, and scene
initialization for the axial, coronal, sagittal, and 3D views.
"""

# ============================================================================
# Imports
# ============================================================================

import logging
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np
import vtk
from fury import window, actor

from . import actors
from . import coordinates

if TYPE_CHECKING:
    from .vtk_panel import VTKPanel

logger = logging.getLogger(__name__)


# ============================================================================
# Scene Manager Class
# ============================================================================


class SceneManager:
    """
    Manages camera states, crosshair updates, and scene initialization.

    Handles the 4-view layout (1x 3D, 3x 2D orthogonal views) camera
    configuration and coordinate-synchronized crosshair visualization.
    """

    def __init__(self, vtk_panel: "VTKPanel") -> None:
        """
        Initialize the scene manager.

        Args:
            vtk_panel: Reference to the parent VTKPanel instance.
        """
        self.vtk_panel = vtk_panel

    # =========================================================================
    # Camera Management
    # =========================================================================

    def setup_ortho_cameras(self) -> None:
        """Sets the cameras for the 2D views to be orthogonal."""
        vp = self.vtk_panel
        if not vp.axial_scene or not vp.coronal_scene or not vp.sagittal_scene:
            return

        try:
            # Call with reset=True for initial setup
            self.update_axial_camera(reset_zoom_pan=True)
            self.update_coronal_camera(reset_zoom_pan=True)
            self.update_sagittal_camera(reset_zoom_pan=True)
        except (RuntimeError, ValueError, AttributeError) as e:
            logger.error(f"Error setting up ortho cameras: {e}")

    def update_axial_camera(self, reset_zoom_pan: bool = False) -> None:
        """Updates the axial 2D camera to follow its slice."""
        vp = self.vtk_panel
        if not vp.axial_scene:
            return
        try:
            slicer_actor = vp.axial_slice_actor_2d or vp.axial_slice_actor
            self._update_slice_camera(
                vp.axial_scene,
                slicer_actor,
                slice_axis=2,
                view_sign=1,
                view_up_axis=1,
                radiological=True,
                reset_zoom_pan=reset_zoom_pan,
            )
        except (RuntimeError, ValueError, AttributeError) as e:
            logger.error(f"Error updating axial camera: {e}")

    def update_coronal_camera(self, reset_zoom_pan: bool = False) -> None:
        """Updates the coronal 2D camera to follow its slice."""
        vp = self.vtk_panel
        if not vp.coronal_scene:
            return
        try:
            slicer_actor = vp.coronal_slice_actor_2d or vp.coronal_slice_actor
            self._update_slice_camera(
                vp.coronal_scene,
                slicer_actor,
                slice_axis=1,
                view_sign=-1,
                view_up_axis=2,
                radiological=True,
                reset_zoom_pan=reset_zoom_pan,
            )
        except (RuntimeError, ValueError, AttributeError) as e:
            logger.error(f"Error updating coronal camera: {e}")

    def update_sagittal_camera(self, reset_zoom_pan: bool = False) -> None:
        """Updates the sagittal 2D camera to follow its slice."""
        vp = self.vtk_panel
        if not vp.sagittal_scene:
            return
        try:
            slicer_actor = vp.sagittal_slice_actor_2d or vp.sagittal_slice_actor
            cam = self._update_slice_camera(
                vp.sagittal_scene,
                slicer_actor,
                slice_axis=0,
                view_sign=1,
                view_up_axis=2,
                radiological=False,
                reset_zoom_pan=reset_zoom_pan,
            )

            # Keep the crosshair in the overlay outside the clipping planes.
            near, far = cam.GetClippingRange()
            cam.SetClippingRange(near * 0.01, far * 100)

            # Don't reset clipping range on overlay - it shares the camera
            if (
                hasattr(vp, "sagittal_overlay_renderer")
                and vp.sagittal_overlay_renderer
            ):
                vp.sagittal_overlay_renderer.SetActiveCamera(cam)
        except (RuntimeError, ValueError, AttributeError) as e:
            logger.error(f"Error updating sagittal camera: {e}")

    def _update_slice_camera(
        self,
        scene: window.Scene,
        slicer_actor: Optional[vtk.vtkActor],
        slice_axis: int,
        view_sign: int,
        view_up_axis: int,
        radiological: bool,
        reset_zoom_pan: bool,
    ) -> vtk.vtkCamera:
        """Orient or translate one orthographic camera in displayed RAS space."""
        vp = self.vtk_panel
        slice_mgr = getattr(vp, "slice_manager", None)
        reslice_active = bool(
            slice_mgr is not None and slice_mgr.is_reslice_active()
        )
        if reslice_active:
            affine = np.eye(4)
        else:
            affine = getattr(vp.main_window, "anatomical_image_affine", None)
            if affine is None:
                affine = np.eye(4)
        direction, view_up = coordinates.camera_frame_from_affine(
            affine,
            slice_axis,
            view_sign,
            view_up_axis,
            radiological=radiological,
        )

        cam = scene.GetActiveCamera()
        cam.SetParallelProjection(1)
        if reset_zoom_pan or slicer_actor is None:
            if (
                reslice_active
                and slicer_actor is not None
                and slice_mgr._ras_clip_bounds is not None
            ):
                lo, hi = slice_mgr._ras_clip_bounds
                plane_pt = slice_mgr.slice_plane_origin(radiological=radiological)
                x_min, x_max = (
                    (-float(hi[0]), -float(lo[0]))
                    if radiological
                    else (float(lo[0]), float(hi[0]))
                )
                bounds = [
                    x_min,
                    x_max,
                    float(lo[1]),
                    float(hi[1]),
                    float(lo[2]),
                    float(hi[2]),
                ]
                coord = (
                    float(plane_pt[slice_axis])
                    if plane_pt is not None
                    else 0.5 * (bounds[2 * slice_axis] + bounds[2 * slice_axis + 1])
                )
                bounds[2 * slice_axis] = coord
                bounds[2 * slice_axis + 1] = coord
                scene.ResetCamera(bounds)
            else:
                scene.reset_camera()
            cam.SetParallelProjection(1)
            focal_point = np.asarray(cam.GetFocalPoint())
            distance = cam.GetDistance()
            cam.SetPosition(*(focal_point + direction * distance))
            cam.SetFocalPoint(*focal_point)
            cam.SetViewUp(*view_up)
        else:
            plane_point = (
                slice_mgr.slice_plane_origin(radiological=radiological)
                if reslice_active
                else None
            )
            if plane_point is None:
                plane_point = slicer_actor.GetCenter()
            new_position, new_focal = coordinates.translate_camera_to_plane(
                cam.GetPosition(),
                cam.GetFocalPoint(),
                plane_point,
                direction,
            )
            if np.linalg.norm(new_focal - np.asarray(cam.GetFocalPoint())) > 1e-6:
                cam.SetPosition(*new_position)
                cam.SetFocalPoint(*new_focal)

        scene.reset_clipping_range()
        overlay = getattr(vp, "_odf_slice_overlay", None)
        if overlay is not None:
            overlay.ensure_clipping_range(("sagittal", "coronal", "axial")[slice_axis])
        return cam

    def reorient_ortho_cameras(self) -> None:
        """Re-align 2D cameras to the active slice mode while preserving zoom and pan."""
        from .slice_manager import ORTHO_VIEW_SPECS

        vp = self.vtk_panel
        slice_mgr = getattr(vp, "slice_manager", None)
        reslice_active = bool(
            slice_mgr is not None and slice_mgr.is_reslice_active()
        )
        if reslice_active:
            affine = np.eye(4)
        else:
            affine = getattr(vp.main_window, "anatomical_image_affine", None)
            if affine is None:
                affine = np.eye(4)

        for spec in ORTHO_VIEW_SPECS:
            scene = getattr(vp, f"{spec.name}_scene", None)
            slicer_actor = getattr(vp, f"{spec.name}_slice_actor_2d", None) or getattr(
                vp, f"{spec.name}_slice_actor", None
            )
            if scene is None or slicer_actor is None:
                continue
            try:
                direction, view_up = coordinates.camera_frame_from_affine(
                    affine,
                    spec.slice_axis,
                    spec.view_sign,
                    spec.view_up_axis,
                    radiological=spec.radiological,
                )
                cam = scene.GetActiveCamera()
                old_scale = cam.GetParallelScale()
                old_distance = max(float(cam.GetDistance()), 1.0)
                old_focal = np.asarray(cam.GetFocalPoint(), dtype=np.float64)
                plane_point = (
                    slice_mgr.slice_plane_origin(radiological=spec.radiological)
                    if reslice_active
                    else None
                )
                if plane_point is None:
                    plane_point = np.asarray(slicer_actor.GetCenter(), dtype=np.float64)
                new_focal = (
                    old_focal
                    + np.dot(plane_point - old_focal, direction) * direction
                )
                cam.SetParallelProjection(1)
                cam.SetFocalPoint(*new_focal)
                cam.SetPosition(*(new_focal + direction * old_distance))
                cam.SetViewUp(*view_up)
                if old_scale > 0:
                    cam.SetParallelScale(old_scale)
                scene.reset_clipping_range()
                overlay_2d = getattr(vp, "_odf_slice_overlay", None)
                if overlay_2d is not None:
                    overlay_2d.ensure_clipping_range(spec.name)
                if spec.name == "sagittal":
                    near, far = cam.GetClippingRange()
                    cam.SetClippingRange(near * 0.01, far * 100)
                    overlay = getattr(vp, "sagittal_overlay_renderer", None)
                    if overlay is not None:
                        overlay.SetActiveCamera(cam)
            except (RuntimeError, ValueError, AttributeError) as e:
                logger.error(f"Error reorienting {spec.name} camera: {e}")

    def reset_2d_view(self, view_type: str) -> None:
        """
        Resets the camera for a specific 2D view and re-renders it.

        Args:
            view_type: One of "axial", "coronal", or "sagittal".
        """
        vp = self.vtk_panel
        try:
            if view_type == "axial":
                self.update_axial_camera(reset_zoom_pan=True)
                if vp.axial_render_window:
                    vp.axial_render_window.Render()

            elif view_type == "coronal":
                self.update_coronal_camera(reset_zoom_pan=True)
                if vp.coronal_render_window:
                    vp.coronal_render_window.Render()

            elif view_type == "sagittal":
                self.update_sagittal_camera(reset_zoom_pan=True)
                if vp.sagittal_render_window:
                    vp.sagittal_render_window.Render()

        except (RuntimeError, ValueError, AttributeError) as e:
            logger.error(f"Error resetting 2D view ({view_type}): {e}")

    # =========================================================================
    # Crosshair Management
    # =========================================================================

    def clear_crosshairs(self) -> None:
        """Removes the 2D crosshair actors from their scenes."""
        vp = self.vtk_panel

        # Remove from main scenes
        actor_scene_pairs = [
            (vp.axial_crosshair_actor, vp.axial_scene),
            (vp.coronal_crosshair_actor, vp.coronal_scene),
        ]
        for act, scn in actor_scene_pairs:
            if scn and act:
                try:
                    scn.rm(act)
                except (ValueError, AttributeError):
                    pass
                except (RuntimeError, AttributeError) as e:
                    logger.error(f"Error removing crosshair actor: {e}")

        # Remove sagittal crosshair from overlay renderer
        if (
            hasattr(vp, "sagittal_overlay_renderer")
            and vp.sagittal_overlay_renderer
            and vp.sagittal_crosshair_actor
        ):
            try:
                vp.sagittal_overlay_renderer.RemoveActor(vp.sagittal_crosshair_actor)
            except (RuntimeError, AttributeError) as e:
                logger.error(f"Error removing sagittal crosshair actor: {e}")

        vp.axial_crosshair_actor = None
        vp.coronal_crosshair_actor = None
        vp.sagittal_crosshair_actor = None
        vp.crosshair_lines = {}
        vp.crosshair_appenders = {}

    def create_or_update_crosshairs(self) -> None:
        """Creates or updates the 2D crosshair actors based on current slice indices."""
        vp = self.vtk_panel

        if (
            vp.main_window is None
            or vp.main_window.anatomical_image_data is None
            or any(vp.current_slice_indices.get(axis) is None for axis in "xyz")
        ):
            self.clear_crosshairs()
            return

        try:
            # Get current state
            x, y, z = (
                vp.current_slice_indices["x"],
                vp.current_slice_indices["y"],
                vp.current_slice_indices["z"],
            )
            x_min, x_max = vp.image_extents["x"]
            y_min, y_max = vp.image_extents["y"]
            z_min, z_max = vp.image_extents["z"]

            slice_mgr = getattr(vp, "slice_manager", None)
            if (
                slice_mgr is not None
                and slice_mgr.is_reslice_active()
                and slice_mgr.current_ras_point is not None
                and slice_mgr._ras_bounds is not None
            ):
                rx, ry, rz = slice_mgr.current_ras_point
                ras_min, ras_max = slice_mgr._ras_bounds
                ax_line_x_p1 = np.array([rx, ras_min[1], rz])
                ax_line_x_p2 = np.array([rx, ras_max[1], rz])
                ax_line_y_p1 = np.array([ras_min[0], ry, rz])
                ax_line_y_p2 = np.array([ras_max[0], ry, rz])

                co_line_x_p1 = np.array([rx, ry, ras_min[2]])
                co_line_x_p2 = np.array([rx, ry, ras_max[2]])
                co_line_z_p1 = np.array([ras_min[0], ry, rz])
                co_line_z_p2 = np.array([ras_max[0], ry, rz])

                sa_line_y_p1 = np.array([rx, ras_min[1], rz])
                sa_line_y_p2 = np.array([rx, ras_max[1], rz])
                sa_line_z_p1 = np.array([rx, ry, ras_min[2]])
                sa_line_z_p2 = np.array([rx, ry, ras_max[2]])
            else:
                # Define line endpoints in WORLD coordinates
                main_affine = vp.main_window.anatomical_image_affine

                # Axial View (X-Y plane):
                ax_line_x_p1 = coordinates.voxel_to_world([x, y_min, z], main_affine)
                ax_line_x_p2 = coordinates.voxel_to_world([x, y_max, z], main_affine)
                ax_line_y_p1 = coordinates.voxel_to_world([x_min, y, z], main_affine)
                ax_line_y_p2 = coordinates.voxel_to_world([x_max, y, z], main_affine)

                # Coronal View (X-Z plane):
                co_line_x_p1 = coordinates.voxel_to_world([x, y, z_min], main_affine)
                co_line_x_p2 = coordinates.voxel_to_world([x, y, z_max], main_affine)
                co_line_z_p1 = coordinates.voxel_to_world([x_min, y, z], main_affine)
                co_line_z_p2 = coordinates.voxel_to_world([x_max, y, z], main_affine)

                # Sagittal View (Y-Z plane):
                sa_line_y_p1 = coordinates.voxel_to_world([x, y_min, z], main_affine)
                sa_line_y_p2 = coordinates.voxel_to_world([x, y_max, z], main_affine)
                sa_line_z_p1 = coordinates.voxel_to_world([x, y, z_min], main_affine)
                sa_line_z_p2 = coordinates.voxel_to_world([x, y, z_max], main_affine)

            # Check if actors need to be created
            if vp.axial_crosshair_actor is None:
                self._create_crosshair_actors()

            # Update the line source endpoints
            # Convert numpy arrays to tuples for VTK compatibility
            vp.crosshair_lines["ax_x"].SetPoint1(tuple(ax_line_x_p1))
            vp.crosshair_lines["ax_x"].SetPoint2(tuple(ax_line_x_p2))
            vp.crosshair_lines["ax_y"].SetPoint1(tuple(ax_line_y_p1))
            vp.crosshair_lines["ax_y"].SetPoint2(tuple(ax_line_y_p2))

            vp.crosshair_lines["co_x"].SetPoint1(tuple(co_line_x_p1))
            vp.crosshair_lines["co_x"].SetPoint2(tuple(co_line_x_p2))
            vp.crosshair_lines["co_z"].SetPoint1(tuple(co_line_z_p1))
            vp.crosshair_lines["co_z"].SetPoint2(tuple(co_line_z_p2))

            vp.crosshair_lines["sa_y"].SetPoint1(tuple(sa_line_y_p1))
            vp.crosshair_lines["sa_y"].SetPoint2(tuple(sa_line_y_p2))
            vp.crosshair_lines["sa_z"].SetPoint1(tuple(sa_line_z_p1))
            vp.crosshair_lines["sa_z"].SetPoint2(tuple(sa_line_z_p2))

            # Force pipeline update and mark actors as modified
            for key in ["ax_x", "ax_y", "co_x", "co_z", "sa_y", "sa_z"]:
                vp.crosshair_lines[key].Update()
            for key in ["axial", "coronal", "sagittal"]:
                vp.crosshair_appenders[key].Update()

            if vp.axial_crosshair_actor:
                vp.axial_crosshair_actor.Modified()
            if vp.coronal_crosshair_actor:
                vp.coronal_crosshair_actor.Modified()
            if vp.sagittal_crosshair_actor:
                vp.sagittal_crosshair_actor.Modified()

        except (RuntimeError, ValueError, AttributeError) as e:
            logger.error(f"Error creating/updating crosshairs:", exc_info=True)
            self.clear_crosshairs()

    def _create_crosshair_actors(self) -> None:
        """Creates the crosshair actors for all three views."""
        vp = self.vtk_panel

        for plane, line_names in (
            ("axial", ("ax_x", "ax_y")),
            ("coronal", ("co_x", "co_z")),
            ("sagittal", ("sa_y", "sa_z")),
        ):
            appender = vtk.vtkAppendPolyData()
            vp.crosshair_appenders[plane] = appender
            for name in line_names:
                line = vtk.vtkLineSource()
                vp.crosshair_lines[name] = line
                appender.AddInputConnection(line.GetOutputPort())
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(appender.GetOutputPort())
            actor = vtk.vtkActor()
            setattr(vp, f"{plane}_crosshair_actor", actor)
            actor.SetMapper(mapper)
            actor.SetVisibility(
                bool(getattr(vp.main_window, "image_is_visible", True))
                and bool(getattr(vp.slice_manager, "show_crosshairs", True))
            )
            prop = actor.GetProperty()
            prop.SetColor(1, 1, 0)
            prop.SetLineWidth(1.0)
            prop.SetOpacity(0.8)
            if plane == "sagittal":
                prop.SetLighting(False)
                vp.sagittal_overlay_renderer.AddActor(actor)
            else:
                mapper.SetResolveCoincidentTopologyToPolygonOffset()
                mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-1, -1)
                actor.SetScale(-1, 1, 1)
                getattr(vp, f"{plane}_scene").add(actor)

    # =========================================================================
    # Scene UI Creation
    # =========================================================================

    def create_scene_ui(self) -> None:
        """Creates the initial UI elements (Axes, Text) within the VTK scene."""
        vp = self.vtk_panel

        # Status Text Actor
        vp.status_text_actor = actors.create_status_text_actor()
        vp.scene.add(vp.status_text_actor)

        # Instruction Text Actor
        vp.instruction_text_actor = actors.create_instruction_text_actor()
        vp.instruction_text_actor.SetVisibility(
            getattr(vp.main_window, "tractogram_data", None) is not None
        )
        vp.scene.add(vp.instruction_text_actor)

        # Axes Actor
        vp.axes_actor = actors.create_axes_actor()
        vp.axes_widget = actors.create_orientation_widget(
            vp.axes_actor, vp.interactor, viewport=(0.85, 0.85, 1.0, 1.0)
        )

        # 3D Orientation Cube
        try:
            cube_actor = actors.create_orientation_cube()
            vp.orientation_widget = actors.create_orientation_widget(
                cube_actor, vp.interactor
            )
        except (RuntimeError, ValueError, AttributeError) as e:
            logger.warning(f"Could not create 3D orientation cube: {e}")

        # 2D Orientation Labels
        self.create_2d_orientation_labels()

    def create_2d_orientation_labels(self) -> None:
        """Creates the A/P/L/R/S/I labels for the 2D ortho views."""
        vp = self.vtk_panel

        # Clear any existing labels
        for label_actor in vp.orientation_labels:
            for plane in ("axial", "coronal", "sagittal"):
                scene = getattr(vp, f"{plane}_scene")
                if scene:
                    try:
                        scene.rm(label_actor)
                    except (ValueError, RuntimeError):
                        logger.debug("Failed to remove label actor from %s scene.", plane)
        vp.orientation_labels = []

        # Axial View (A/P, R/L)
        self._add_2d_label("A", vp.axial_scene, (0.5, 0.98), v_align="Top")
        self._add_2d_label("P", vp.axial_scene, (0.5, 0.02), v_align="Bottom")
        self._add_2d_label("L", vp.axial_scene, (0.98, 0.5), h_align="Right")
        self._add_2d_label("R", vp.axial_scene, (0.02, 0.5), h_align="Left")

        # Coronal View (S/I, R/L)
        self._add_2d_label("S", vp.coronal_scene, (0.5, 0.98), v_align="Top")
        self._add_2d_label("I", vp.coronal_scene, (0.5, 0.02), v_align="Bottom")
        self._add_2d_label("L", vp.coronal_scene, (0.98, 0.5), h_align="Right")
        self._add_2d_label("R", vp.coronal_scene, (0.02, 0.5), h_align="Left")

        # Sagittal View (S/I, A/P)
        self._add_2d_label("S", vp.sagittal_scene, (0.5, 0.98), v_align="Top")
        self._add_2d_label("I", vp.sagittal_scene, (0.5, 0.02), v_align="Bottom")
        self._add_2d_label("A", vp.sagittal_scene, (0.98, 0.5), h_align="Right")
        self._add_2d_label("P", vp.sagittal_scene, (0.02, 0.5), h_align="Left")

    def _add_2d_label(
        self,
        text: str,
        scene: window.Scene,
        pos: Tuple[float, float],
        h_align: str = "Center",
        v_align: str = "Center",
    ) -> None:
        """
        Helper function to create and add a single 2D text label.

        Args:
            text: Label text.
            scene: FURY scene to add the label to.
            pos: Normalized display position.
            h_align: Horizontal alignment.
            v_align: Vertical alignment.
        """
        text_actor = actors.create_2d_label_actor(
            text, pos, h_align=h_align, v_align=v_align
        )
        scene.add(text_actor)
        self.vtk_panel.orientation_labels.append(text_actor)
