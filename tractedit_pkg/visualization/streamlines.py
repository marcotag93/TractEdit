# -*- coding: utf-8 -*-

"""
Streamlines manager for TractEdit visualization.

Handles streamline visualization including actor creation, color mapping,
scalar bar management, and highlight actors for selected streamlines.
"""

# ============================================================================
# Imports
# ============================================================================

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, Set

import numpy as np
import vtk
from fury import actor
from vtk.util import numpy_support

from ..render_batch import request_render
from ..render_sampling import sample_render_ids
from ..streamline_maps import endpoint_colors, local_tangent_colors
from ..utils import ColorMode, MAX_HIGHLIGHT_STREAMLINES
from ..tractogram_arrays import DataArray, active_array, configure_component_lut

if TYPE_CHECKING:
    from .vtk_panel import VTKPanel

logger = logging.getLogger(__name__)


# ============================================================================
# Streamlines Manager Class
# ============================================================================


def _gather_points(tractogram, subset_indices, subset_lengths):
    subset_lengths = np.asarray(subset_lengths, dtype=np.int64)
    offsets = np.empty(len(subset_lengths) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(subset_lengths, out=offsets[1:])
    starts = np.asarray(tractogram._offsets[subset_indices], dtype=np.int64)
    points = np.empty((offsets[-1], 3), dtype=np.float32)
    chunk_size = 262_144
    for first in range(0, len(points), chunk_size):
        stop = min(first + chunk_size, len(points))
        line = offsets.searchsorted(first, side="right") - 1
        end = offsets.searchsorted(stop)
        # Within each streamline the source index advances by one.
        steps = np.ones(stop - first, dtype=np.int64)
        steps[0] = starts[line] + first - offsets[line]
        boundaries = offsets[line + 1:end] - first
        steps[boundaries] = (
            starts[line + 1:end] - starts[line:end - 1] - subset_lengths[line:end - 1] + 1
        )
        np.cumsum(steps, out=steps)
        points[first:stop] = tractogram._data[steps]
    return points, offsets


def _scalar_range(vmin, vmax):
    return (vmin - 0.5, vmax + 0.5) if vmin == vmax else (vmin, vmax)


def _configure_color_mapper(mapper, lut=None):
    mapper.ScalarVisibilityOn()
    mapper.SetScalarModeToUsePointFieldData()
    if lut is None:
        mapper.SelectColorArray("colors")
    else:
        mapper.SelectColorArray("values")
        mapper.SetColorModeToMapScalars()
        mapper.SetLookupTable(lut)
        mapper.SetScalarRange(lut.GetTableRange())
        mapper.UseLookupTableScalarRangeOn()
        mapper.InterpolateScalarsBeforeMappingOn()
    mapper.Update()


class StreamlinesManager:
    """
    Manages streamline visualization operations.

    Handles actor creation, color mapping, scalar bar display,
    and highlight actors for selected streamlines.
    """

    def __init__(self, vtk_panel: "VTKPanel") -> None:
        """
        Initialize the streamlines manager.

        Args:
            vtk_panel: Reference to the parent VTKPanel instance.
        """
        self.panel = vtk_panel
        self.width_scale = 1.0
        self.slab_axis = None
        self.slab_half_width = 2.0
        self.slab_planes = ()

    def update_slab(self):
        panel = self.panel
        slices = panel.slice_manager
        if self.slab_axis is None or panel.axial_slice_actor is None:
            planes = ()
        else:
            axis = self.slab_axis
            origin = slices.current_ras_point
            normal = np.eye(3)[axis]
            if not slices.is_reslice_active():
                affine = panel.main_window.anatomical_image_affine
                indices = [panel.current_slice_indices[key] for key in "xyz"]
                if affine is None or any(v is None for v in indices):
                    origin = None
                else:
                    origin = affine[:3, :3] @ indices + affine[:3, 3]
                    normal = np.linalg.inv(affine[:3, :3])[axis]
                    normal /= np.linalg.norm(normal)
            if origin is None:
                planes = ()
            else:
                planes = self.slab_planes or (vtk.vtkPlane(), vtk.vtkPlane())
                for plane, sign in zip(planes, (1, -1)):
                    plane.SetNormal(*(sign * normal))
                    plane.SetOrigin(*(origin - sign * self.slab_half_width * normal))
        if planes is not self.slab_planes:
            for name in ("streamlines_actor", "highlight_actor", "roi_highlight_actor",
                         "invert_contour_actor"):
                actor_obj = getattr(panel, name, None)
                mapper = actor_obj.GetMapper() if actor_obj is not None else None
                if mapper is not None:
                    for plane in self.slab_planes:
                        mapper.RemoveClippingPlane(plane)
                    for plane in planes:
                        mapper.AddClippingPlane(plane)
            self.slab_planes = planes

    def _clip_actor(self, actor_obj):
        mapper = actor_obj.GetMapper() if actor_obj is not None else None
        if mapper is None:
            return
        for plane in self.slab_planes:
            mapper.AddClippingPlane(plane)

    def update_highlight(self) -> None:
        """Updates the actor for highlighted/selected streamlines."""
        if not self.panel.scene:
            return

        # Check prerequisites early
        if (
            not self.panel.main_window
            or not hasattr(self.panel.main_window, "selected_streamline_indices")
            or not self.panel.main_window.tractogram_data
        ):
            # Remove any existing highlight actor
            if self.panel.highlight_actor is not None:
                try:
                    self.panel.scene.rm(self.panel.highlight_actor)
                except (ValueError, AttributeError):
                    pass
                self.panel.highlight_actor = None
            if self.panel.main_window:
                self.panel.main_window._update_action_states()
            return

        selected_indices: Set[int] = self.panel.main_window.selected_streamline_indices

        # EARLY EXIT: If selection is empty, just remove existing actor and return
        if not selected_indices:
            if self.panel.highlight_actor is not None:
                try:
                    self.panel.scene.rm(self.panel.highlight_actor)
                except (ValueError, AttributeError):
                    pass
                self.panel.highlight_actor = None
            if self.panel.main_window:
                self.panel.main_window._update_action_states()
            return

        # SAFETY GUARD: Building a VTK highlight actor allocates a flat point
        # buffer that scales with |selection| × avg_points_per_streamline.
        if len(selected_indices) > MAX_HIGHLIGHT_STREAMLINES:
            logger.warning(
                "update_highlight skipped: selection size %d exceeds "
                "MAX_HIGHLIGHT_STREAMLINES=%d. Highlight actor not built.",
                len(selected_indices),
                MAX_HIGHLIGHT_STREAMLINES,
            )
            if self.panel.main_window:
                self.panel.main_window._update_action_states()
            return

        # Safely Remove Existing Highlight Actor
        if self.panel.highlight_actor is not None:
            try:
                self.panel.scene.rm(self.panel.highlight_actor)
            except (ValueError, AttributeError):
                pass
            except (RuntimeError, AttributeError) as e:
                logger.error(
                    f"  Error removing highlight actor: {e}. Proceeding cautiously."
                )
            finally:
                self.panel.highlight_actor = None

        tractogram = self.panel.main_window.tractogram_data

        # Create new actor only if there's a valid selection
        if selected_indices:
            tractogram_len = len(tractogram)
            valid_indices_arr = np.array(
                [idx for idx in selected_indices if 0 <= idx < tractogram_len],
                dtype=np.int64,
            )

            if len(valid_indices_arr) == 0:
                if self.panel.main_window:
                    self.panel.main_window._update_action_states()
                return

            # Build highlight actor - use vectorized VTK polydata path when
            # ArraySequence internals are available (same approach as the main
            # actor fast path), falling back to FURY actor.line() otherwise.
            has_array_sequence = (
                hasattr(tractogram, "_data")
                and hasattr(tractogram, "_offsets")
                and hasattr(tractogram, "_lengths")
            )

            try:
                if has_array_sequence:
                    # FAST PATH: Vectorized VTK polydata construction.
                    # Bypasses FURY's Python-loop actor.line() entirely
                    src_data = tractogram._data
                    src_offsets = tractogram._offsets
                    src_lengths = tractogram._lengths

                    # Gather lengths via vectorized fancy indexing (no loop)
                    hl_lengths = src_lengths[valid_indices_arr]

                    # Filter out zero-length streamlines
                    valid_mask = hl_lengths > 0
                    hl_indices = valid_indices_arr[valid_mask]
                    hl_lengths = hl_lengths[valid_mask]

                    if len(hl_indices) == 0:
                        if self.panel.main_window:
                            self.panel.main_window._update_action_states()
                        return

                    # Compute cumulative destination offsets (N+1 entries)
                    dst_offsets_arr = np.empty(len(hl_lengths) + 1, dtype=np.int64)
                    dst_offsets_arr[0] = 0
                    np.cumsum(hl_lengths, out=dst_offsets_arr[1:])
                    total_points = int(dst_offsets_arr[-1])

                    # Allocate flat output buffer and copy only the selected
                    # streamlines' data via sequential contiguous memcpy.
                    # This is faster than scatter-gather for typical selection sizes
                    flat_points = np.empty((total_points, 3), dtype=np.float32)
                    src_starts = src_offsets[hl_indices].astype(np.int64)
                    dst_starts = dst_offsets_arr[:-1].astype(np.int64)
                    sub_lengths = hl_lengths.astype(np.int64)
                    for i in range(len(hl_indices)):
                        s = int(src_starts[i])
                        d = int(dst_starts[i])
                        n = int(sub_lengths[i])
                        flat_points[d : d + n] = src_data[s : s + n]

                    # Build VTK polydata (yellow) and actor directly
                    poly_data = self._build_polydata_direct(
                        flat_points,
                        hl_lengths,
                        dst_offsets_arr,
                        (1.0, 1.0, 0.0),  # yellow
                        len(hl_indices),
                    )
                    hl_mapper = vtk.vtkPolyDataMapper()
                    hl_mapper.SetInputData(poly_data)
                    _configure_color_mapper(hl_mapper)
                    hl_actor = vtk.vtkActor()
                    hl_actor.SetMapper(hl_mapper)
                    hl_actor.GetProperty().SetLineWidth(6)
                    hl_actor.GetProperty().SetOpacity(1.0)
                    self.panel.highlight_actor = hl_actor

                else:
                    # SLOW PATH: FURY fallback for non-ArraySequence data
                    selected_sl_data_list = []
                    for idx in valid_indices_arr:
                        try:
                            sl = tractogram[idx]
                            if sl is not None and len(sl) > 0:
                                selected_sl_data_list.append(
                                    sl.astype(np.float32, copy=False)
                                )
                        except (IndexError, ValueError, TypeError):
                            logger.debug(
                                "Failed to extract streamline at index %d.", idx
                            )

                    if not selected_sl_data_list:
                        if self.panel.main_window:
                            self.panel.main_window._update_action_states()
                        return

                    self.panel.highlight_actor = actor.line(
                        selected_sl_data_list,
                        colors=(1, 1, 0),
                        linewidth=6,
                        opacity=1.0,
                    )

                self._clip_actor(self.panel.highlight_actor)
                self.panel.scene.add(self.panel.highlight_actor)

                if (
                    self.panel.main_window
                    and not self.panel.main_window.bundle_is_visible
                ):
                    self.panel.highlight_actor.SetVisibility(0)

                if self.panel.highlight_actor:
                    try:
                        mapper = self.panel.highlight_actor.GetMapper()
                        if mapper:
                            mapper.SetResolveCoincidentTopologyToPolygonOffset()
                            mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(
                                -1, -15
                            )
                    except (RuntimeError, AttributeError) as e:
                        logger.warning(
                            f"Warning: Could not apply mapper offset to highlight_actor: {e}"
                        )

            except (RuntimeError, ValueError, AttributeError) as e:
                logger.error(f"Error creating highlight actor:", exc_info=True)
                self.panel.highlight_actor = None

        # Update UI action states
        if self.panel.main_window:
            self.panel.main_window._update_action_states()

    def update_roi_highlight_actor(self) -> None:
        """
        Updates the Red highlight actor based on ROI 'Select' indices.
        """
        if not self.panel.scene:
            return

        # Remove existing
        if self.panel.roi_highlight_actor:
            try:
                self.panel.scene.rm(self.panel.roi_highlight_actor)
            except (ValueError, RuntimeError):
                logger.debug("Failed to remove ROI highlight actor from scene.")
            self.panel.roi_highlight_actor = None

        if not self.panel.main_window or not self.panel.main_window.tractogram_data:
            return

        indices = getattr(self.panel.main_window, "roi_highlight_indices", set())
        if not indices:
            return
        self._build_overlay_streamlines_actor(
            "roi_highlight_actor", indices, (1, 0, 0), linewidth=4
        )

    def update_invert_contour(self) -> None:
        """Rebuild the cyan keeper contour for an active inversion."""
        if not self.panel.scene:
            return
        if self.panel.invert_contour_actor is not None:
            try:
                self.panel.scene.rm(self.panel.invert_contour_actor)
            except (ValueError, AttributeError):
                pass
            self.panel.invert_contour_actor = None

        mw = self.panel.main_window
        if mw and mw._inversion_keeper_indices and mw._inversion_active and mw.tractogram_data:
            self._build_overlay_streamlines_actor(
                "invert_contour_actor", mw._inversion_keeper_indices,
                (0.020, 0.722, 0.800), linewidth=8, inversion=True,
            )

    def _build_overlay_streamlines_actor(
        self, actor_attr, indices, color, linewidth, *, inversion=False
    ):
        tractogram = self.panel.main_window.tractogram_data
        tractogram_len = len(tractogram)

        if len(indices) > MAX_HIGHLIGHT_STREAMLINES:
            return

        valid_indices_arr = np.array(
            [idx for idx in indices if 0 <= idx < tractogram_len], dtype=np.int64
        )

        if len(valid_indices_arr) == 0:
            return

        try:
            if all(hasattr(tractogram, name) for name in ("_data", "_offsets", "_lengths")):
                lengths = tractogram._lengths[valid_indices_arr]
                nonempty = lengths > 0
                lengths = lengths[nonempty]
                if not len(lengths):
                    return
                points, offsets = _gather_points(
                    tractogram, valid_indices_arr[nonempty], lengths
                )
            else:
                lines = []
                for idx in valid_indices_arr:
                    line = tractogram[idx]
                    if line is not None and len(line):
                        lines.append(line)
                if not lines:
                    return
                lengths = np.array([len(line) for line in lines])
                offsets = np.r_[0, lengths.cumsum()]
                points = np.concatenate(lines)
            polydata = self._build_polydata_direct(
                points, lengths, offsets, color, len(lengths)
            )
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(polydata)
            _configure_color_mapper(mapper)
            overlay = vtk.vtkActor()
            overlay.SetMapper(mapper)
            overlay.GetProperty().SetLineWidth(linewidth)
            setattr(self.panel, actor_attr, overlay)
            self._clip_actor(overlay)
            self.panel.scene.add(overlay)
            mapper = overlay.GetMapper()
            if mapper:
                mapper.SetResolveCoincidentTopologyToPolygonOffset()
                mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2, -20)
            if inversion and not self.panel.main_window.bundle_is_visible:
                overlay.SetVisibility(0)
            request_render(self.panel, self.panel.render_window)
        except (RuntimeError, ValueError, AttributeError) as e:
            logger.error("Error creating %s: %s", actor_attr, e)
            if inversion:
                setattr(self.panel, actor_attr, None)

    def update_scalar_range(self, vmin, vmax):
        actor = self.panel.streamlines_actor
        if actor is None:
            return
        mapper = actor.GetMapper()
        if mapper is None or mapper.GetArrayName() != "values":
            return
        lut = mapper.GetLookupTable()
        if lut is None:
            return
        limits = _scalar_range(vmin, vmax)
        lut.SetTableRange(*limits)
        mapper.SetScalarRange(*limits)
        if self.panel.scalar_bar_actor is not None:
            self.panel.scalar_bar_actor.Modified()
        request_render(self.panel, self.panel.render_window)

    def update_scalar_bar(self, lut: vtk.vtkLookupTable, title: str) -> None:
        """Creates or updates the scalar bar actor with improved UX, title positioning, and precision."""
        if not self.panel.scene:
            return

        if self.panel.scalar_bar_actor is None:
            self.panel.scalar_bar_actor = vtk.vtkScalarBarActor()
            self.panel.scalar_bar_actor.SetOrientationToVertical()

            # Size and Positioning
            self.panel.scalar_bar_actor.SetWidth(0.04)
            self.panel.scalar_bar_actor.SetHeight(0.35)

            # Position: (X, Y) normalized viewport coordinates
            self.panel.scalar_bar_actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
            self.panel.scalar_bar_actor.SetPosition(0.94, 0.32)

            # Typography
            title_prop = vtk.vtkTextProperty()
            title_prop.SetColor(0.9, 0.9, 0.9)
            title_prop.SetFontSize(16)
            title_prop.SetFontFamilyToArial()
            title_prop.ItalicOn()
            title_prop.ShadowOn()
            title_prop.SetJustificationToRight()

            # Label Styling
            label_prop = vtk.vtkTextProperty()
            label_prop.SetColor(0.8, 0.8, 0.8)
            label_prop.SetFontSize(10)
            label_prop.SetFontFamilyToArial()
            label_prop.ShadowOff()

            self.panel.scalar_bar_actor.SetTitleTextProperty(title_prop)
            self.panel.scalar_bar_actor.SetLabelTextProperty(label_prop)

            # Formatting
            self.panel.scalar_bar_actor.SetNumberOfLabels(5)
            self.panel.scalar_bar_actor.SetLabelFormat("%-.4g")
            self.panel.scalar_bar_actor.UnconstrainedFontSizeOn()
            self.panel.scalar_bar_actor.SetTextPositionToPrecedeScalarBar()
            self.panel.scene.add(self.panel.scalar_bar_actor)

        # Update Data
        self.panel.scalar_bar_actor.SetLookupTable(lut)
        self.panel.scalar_bar_actor.SetTitle(title + "\n")
        self.panel.scalar_bar_actor.SetVisibility(1)
        self.panel.scalar_bar_actor.Modified()

    def get_streamline_actor_params(self) -> Dict[str, Any]:
        """
        Determines parameters for the main streamlines actor using STRIDE.

        Optimized to avoid double-copying data by using simple lists instead
        of rebuilding ArraySequence containers. Uses ArraySequence internals
        for batch extraction when available.

        Returns:
            Dictionary with streamline visualization parameters.
        """
        # Get opacity from MainWindow state
        current_opacity = getattr(self.panel.main_window, "bundle_opacity", 1.0)

        # Default parameters
        params: Dict[str, Any] = {
            "colors": (0.8, 0.8, 0.8),
            "opacity": current_opacity,
            "linewidth": self.width_scale,
        }

        if not self.panel.main_window or not self.panel.main_window.tractogram_data:
            return params

        tractogram = self.panel.main_window.tractogram_data
        visible_indices = self.panel.main_window.visible_indices

        if not visible_indices:
            self.panel.main_window._rendered_streamline_indices = np.empty(
                0, dtype=np.int64
            )
            params["streamlines_list"] = []
            return params

        # Apply STRIDE (Skip Logic)
        mw = self.panel.main_window
        stride = mw.render_stride
        skip_percent = getattr(mw, "render_skip_percent", 0)
        override = getattr(mw, "_session_render_override", None)
        if override is not None and override[:3] == (mw._visibility_version, stride, skip_percent):
            subset_indices = override[3]
        else:
            mw._session_render_override = None
            visible_indices_arr = np.fromiter(
                visible_indices, dtype=np.int64, count=len(visible_indices)
            )
            subset_indices = sample_render_ids(visible_indices_arr, stride, skip_percent)

        if len(subset_indices) == 0:
            params["streamlines_list"] = []
            return params

        # FAST PATH: Vectorized batch extraction using AOT kernel
        has_array_sequence = (
            hasattr(tractogram, "_data")
            and hasattr(tractogram, "_offsets")
            and hasattr(tractogram, "_lengths")
        )

        if has_array_sequence:
            src_lengths = tractogram._lengths

            # Gather lengths for the subset (vectorized fancy indexing)
            subset_lengths = src_lengths[subset_indices]

            # Filter out zero-length streamlines
            valid_mask = subset_lengths > 0
            subset_indices = subset_indices[valid_mask]
            mw._rendered_streamline_indices = subset_indices
            subset_lengths = subset_lengths[valid_mask]

            if len(subset_indices) == 0:
                params["streamlines_list"] = []
                return params

            flat_points_f32, dst_offsets = _gather_points(
                tractogram, subset_indices, subset_lengths
            )

            # Store flat buffer + metadata for direct VTK construction
            params["_flat_points"] = flat_points_f32
            params["_subset_lengths"] = subset_lengths
            params["_dst_offsets"] = dst_offsets
            params["_num_streamlines"] = len(subset_indices)
            params["_subset_indices"] = subset_indices

            lengths = subset_lengths
        else:
            # SLOW PATH: Fall back to individual indexing
            mw._rendered_streamline_indices = subset_indices.copy()
            visible_streamlines_list = [
                tractogram[i].astype(np.float32, copy=False) for i in subset_indices
            ]

            params["streamlines_list"] = visible_streamlines_list

        # Coloring Logic
        current_mode = self.panel.main_window.current_color_mode

        if current_mode in (ColorMode.ORIENTATION, ColorMode.LOCAL_TANGENT):
            if "_flat_points" not in params:
                lengths = np.asarray([len(line) for line in visible_streamlines_list])
                params["_flat_points"] = np.concatenate(visible_streamlines_list)
                params["_subset_lengths"] = lengths
                params["_dst_offsets"] = np.r_[0, lengths.cumsum()]
                params["_num_streamlines"] = len(lengths)
            points, offsets = params["_flat_points"], params["_dst_offsets"]
            if current_mode == ColorMode.ORIENTATION:
                params["colors"] = endpoint_colors(points, offsets, params["_subset_lengths"])
            else:
                params["colors"] = local_tangent_colors(points, offsets)
            params["opacity"] = current_opacity

        elif current_mode == ColorMode.SCALAR:
            active_scalar = self.panel.main_window.active_scalar_name
            scalar_seq = None
            is_per_streamline = False
            field = active_array(self.panel.main_window)

            # Try generic dictionary
            if field is not None:
                scalar_seq = field
                is_per_streamline = field.association == "streamline"
            elif (
                self.panel.main_window.scalar_data_per_point
                and active_scalar in self.panel.main_window.scalar_data_per_point
            ):
                scalar_seq = self.panel.main_window.scalar_data_per_point[active_scalar]

            # Try TRX 'Data Per Vertex' (dpv)
            elif (
                hasattr(tractogram, "data_per_vertex")
                and active_scalar in tractogram.data_per_vertex
            ):
                scalar_seq = tractogram.data_per_vertex[active_scalar]

            # Try TRX 'Data Per Streamline' (dps)
            elif (
                hasattr(tractogram, "data_per_streamline")
                and active_scalar in tractogram.data_per_streamline
            ):
                scalar_seq = tractogram.data_per_streamline[active_scalar]
                is_per_streamline = True

            if scalar_seq is not None:
                try:
                    flat_scalars = None

                    if is_per_streamline and "_flat_points" not in params:
                        lengths = [len(sl) for sl in visible_streamlines_list]

                    if isinstance(scalar_seq, DataArray):
                        display = self.panel.main_window.scalar_display
                        flat_scalars = scalar_seq.gather(
                            subset_indices, display["component"]
                        )
                        if is_per_streamline:
                            flat_scalars = np.repeat(flat_scalars, lengths)
                        flat_scalars = np.where(
                            np.isfinite(flat_scalars), flat_scalars, np.nan
                        )
                    elif is_per_streamline:
                        # Extract values for the subset
                        subset_values = [scalar_seq[i] for i in subset_indices]

                        # Repeat value N times for each streamline
                        flat_scalars = np.repeat(subset_values, lengths)
                        finite = np.isfinite(flat_scalars)
                        if not finite.all():
                            flat_scalars = np.where(finite, flat_scalars, np.nan)
                    else:
                        subset_arrays = [scalar_seq[i] for i in subset_indices]
                        flat_scalars = np.concatenate(subset_arrays)
                        if flat_scalars.ndim > 1:
                            flat_scalars = flat_scalars.reshape(len(flat_scalars), -1)[:, 0]
                        finite = np.isfinite(flat_scalars)
                        if not finite.all():
                            flat_scalars = np.where(finite, flat_scalars, np.nan)

                    # Vectorized Color Mapping
                    vmin = self.panel.main_window.scalar_min_val
                    vmax = self.panel.main_window.scalar_max_val

                    # Create LUT
                    lut = vtk.vtkLookupTable()
                    lut.SetTableRange(*_scalar_range(vmin, vmax))
                    if field is not None:
                        configure_component_lut(lut, display["colormap"])
                    else:
                        lut.SetHueRange(0.667, 0.0)  # Blue to Red
                        lut.Build()

                    scalar_dtype = np.float64 if field is not None else np.float32
                    vtk_scalars = numpy_support.numpy_to_vtk(
                        flat_scalars.astype(scalar_dtype),
                        deep=True,
                    )

                    if "_flat_points" not in params:
                        lengths = np.array([len(sl) for sl in visible_streamlines_list])
                        params["_flat_points"] = np.concatenate(visible_streamlines_list)
                        params["_subset_lengths"] = lengths
                        params["_dst_offsets"] = np.r_[0, lengths.cumsum()]
                        params["_num_streamlines"] = len(lengths)
                    params["scalars"] = vtk_scalars
                    params["lut"] = lut
                    params["opacity"] = current_opacity

                except (ValueError, IndexError, TypeError, RuntimeError) as e:
                    logger.error(
                        f"Error during vectorized scalar calculation: {e}",
                        exc_info=True,
                    )
                    params["colors"] = (0.5, 0.5, 0.5)

        return params

    def _build_polydata_direct(
        self,
        flat_points: np.ndarray,
        lengths: np.ndarray,
        dst_offsets: np.ndarray,
        colors: Any,
        num_streamlines: int,
    ) -> "vtk.vtkPolyData":
        """Build vtkPolyData directly from flat arrays, bypassing FURY.

        Constructs the VTK rendering data structure using fully vectorized
        numpy operations.

        Args:
            flat_points: ``(TotalPoints, 3)`` float32 array of all vertices.
            lengths: ``(N,)`` array of per-streamline point counts.
            dst_offsets: ``(N+1,)`` cumulative offset array (int64).
            colors: Per-point colors as ``(TotalPoints, 3)`` float32 or
                uint8 array, or a uniform RGB tuple ``(r, g, b)`` with
                values in [0, 1].
            num_streamlines: Number of streamlines (used for validation).

        Returns:
            Fully configured ``vtkPolyData`` with points, lines, and
            per-point color scalars.
        """
        total_points = len(flat_points)

        # Points
        vtk_points = vtk.vtkPoints()
        vtk_points.SetData(
            numpy_support.numpy_to_vtk(
                np.ascontiguousarray(flat_points, dtype=np.float32),
                deep=True,
                array_type=vtk.VTK_FLOAT,
            )
        )

        # Cell array (fully vectorized) 
        # Connectivity is identity: [0, 1, 2, ..., total_points - 1]
        connectivity = np.arange(total_points, dtype=np.int64)
        offsets = np.ascontiguousarray(dst_offsets, dtype=np.int64)

        vtk_offsets = numpy_support.numpy_to_vtk(
            offsets, deep=True, array_type=vtk.VTK_ID_TYPE
        )
        vtk_conn = numpy_support.numpy_to_vtk(
            connectivity, deep=True, array_type=vtk.VTK_ID_TYPE
        )

        cell_array = vtk.vtkCellArray()
        cell_array.SetData(vtk_offsets, vtk_conn)

        # Assemble PolyData
        poly_data = vtk.vtkPolyData()
        poly_data.SetPoints(vtk_points)
        poly_data.SetLines(cell_array)

        if isinstance(colors, vtk.vtkDataArray):
            colors.SetName("values")
            poly_data.GetPointData().SetScalars(colors)
            return poly_data

        # Colors
        # Handle three input formats:
        #   - tuple (r, g, b) float [0,1] → uniform color for all points
        #   - ndarray float32 [0,1]       → per-point, needs 255× conversion
        #   - ndarray uint8 [0,255]        → per-point, ready to use
        if isinstance(colors, tuple):
            color_arr = np.empty((total_points, 3), dtype=np.uint8)
            color_arr[:] = [int(c * 255) for c in colors]
        elif isinstance(colors, np.ndarray) and colors.dtype == np.uint8:
            color_arr = np.ascontiguousarray(colors)
        elif isinstance(colors, np.ndarray):
            color_arr = (np.ascontiguousarray(colors) * 255).astype(np.uint8)
        else:
            # Fallback: default grey
            color_arr = np.full((total_points, 3), 204, dtype=np.uint8)

        vtk_colors = numpy_support.numpy_to_vtk(
            color_arr, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR
        )
        vtk_colors.SetName("colors")
        poly_data.GetPointData().SetScalars(vtk_colors)

        return poly_data

    def update_main_streamlines_actor(
        self, force: bool = False, *, loading: bool = False
    ) -> None:
        """
        Recreates the main actor using the skipped/strided dataset.
        Handles both Line and Tube visualization.

        Uses a rebuild guard to skip redundant rebuilds when no tracked
        state has changed (visibility, stride, color mode, scalar,
        tube mode, opacity).

        Args:
            force: If True, bypasses the rebuild guard and forces a full
                   actor rebuild regardless of cached state.
        """
        try:
            if not self.panel.scene:
                if loading:
                    raise RuntimeError("Scene unavailable during bundle load.")
                return

            # Rebuild guard: skip if nothing changed
            if not force and self.panel.main_window:
                mw = self.panel.main_window
                current_state = (
                    mw._visibility_version,
                    (mw.render_stride, getattr(mw, "render_skip_percent", 0)),
                    mw.current_color_mode,
                    mw.active_scalar_name,
                    getattr(mw, "render_as_tubes", False),
                    getattr(mw, "bundle_opacity", 1.0),
                    self.width_scale,
                )
                cached_state = (
                    mw._last_visibility_version,
                    mw._last_render_sampling,
                    mw._last_color_mode,
                    mw._last_active_scalar,
                    mw._last_tube_mode,
                    mw._last_bundle_opacity,
                    getattr(mw, "_last_width_scale", 1.0),
                )
                if current_state == cached_state and self.panel.streamlines_actor is not None:
                    logger.debug(
                        "Rebuild guard: skipping redundant actor rebuild "
                        "(visibility_version=%d, stride=%d)",
                        mw._visibility_version,
                        mw.render_stride,
                    )
                    return  # Nothing changed, skip rebuild

                # Update cache for next comparison
                (
                    mw._last_visibility_version,
                    mw._last_render_sampling,
                    mw._last_color_mode,
                    mw._last_active_scalar,
                    mw._last_tube_mode,
                    mw._last_bundle_opacity,
                    mw._last_width_scale,
                ) = current_state

            # Remove old actor
            if self.panel.streamlines_actor is not None:
                self.panel.scene.rm(self.panel.streamlines_actor)
                self.panel.streamlines_actor = None

            if not self.panel.main_window or not self.panel.main_window.tractogram_data:
                if self.panel.scalar_bar_actor:
                    self.panel.scalar_bar_actor.SetVisibility(0)
                request_render(self.panel, self.panel.render_window)
                return

            # Get Params (includes subsampled list and flat buffer metadata)
            params = self.get_streamline_actor_params()
            sl_list = params.get("streamlines_list", [])

            current_mode = self.panel.main_window.current_color_mode
            active_scalar = self.panel.main_window.active_scalar_name

            if current_mode == ColorMode.SCALAR and "lut" in params and active_scalar:
                display = getattr(self.panel.main_window, "scalar_display", None)
                if display is not None:
                    active_scalar = (
                        f"{active_scalar} · component {display['component'] + 1}"
                    )
                self.update_scalar_bar(params["lut"], active_scalar)
            else:
                if self.panel.scalar_bar_actor:
                    self.panel.scalar_bar_actor.SetVisibility(0)

            num_streamlines = params.get("_num_streamlines", len(sl_list))
            if not num_streamlines:
                if loading:
                    raise ValueError("No drawable streamlines in the loaded bundle.")
                request_render(self.panel, self.panel.render_window)
                return

            # Determine rendering mode
            use_tubes = getattr(self.panel.main_window, "render_as_tubes", False)
            has_flat_buffer = "_flat_points" in params

            # Visual properties
            colors = params.get("scalars", params.get("colors", (0.8, 0.8, 0.8)))
            opacity = params.get("opacity", 0.5)
            line_width = params.get("linewidth", 2)

            # Large dataset flag for tube radius only (line width stays
            # constant to avoid visual quality shifts when the rendered
            # count crosses a threshold during deletions/undo).
            LARGE_DATASET_THRESHOLD = 19000
            is_large_dataset = num_streamlines > LARGE_DATASET_THRESHOLD

            try:
                if has_flat_buffer and not use_tubes:
                    # ==========================================================
                    # FAST PATH: Direct VTK construction (bypasses FURY)
                    # ==========================================================
                    flat_points = params["_flat_points"]
                    lengths = params["_subset_lengths"]
                    dst_offsets = params["_dst_offsets"]
                    n_sl = params["_num_streamlines"]

                    poly_data = self._build_polydata_direct(
                        flat_points, lengths, dst_offsets, colors, n_sl
                    )

                    # Build mapper (matching FURY's internal pattern)
                    mapper = vtk.vtkPolyDataMapper()
                    mapper.SetInputData(poly_data)
                    _configure_color_mapper(mapper, params.get("lut"))

                    # Build actor
                    self.panel.streamlines_actor = vtk.vtkActor()
                    self.panel.streamlines_actor.SetMapper(mapper)
                    self.panel.streamlines_actor.GetProperty().SetLineWidth(
                        line_width
                    )
                    self.panel.streamlines_actor.GetProperty().SetOpacity(opacity)

                elif use_tubes:
                    tube_radius = (0.15 if not is_large_dataset else 0.10) * self.width_scale

                    if has_flat_buffer:
                        # ======================================================
                        # FAST PATH: Direct VTK tube construction (bypasses FURY)
                        # ======================================================
                        flat_points = params["_flat_points"]
                        lengths = params["_subset_lengths"]
                        dst_offsets = params["_dst_offsets"]
                        n_sl = params["_num_streamlines"]

                        # Build line polydata using existing vectorized builder
                        poly_data = self._build_polydata_direct(
                            flat_points, lengths, dst_offsets, colors, n_sl
                        )

                        # Apply tube filter (C++ geometry generation)
                        tube_filter = vtk.vtkTubeFilter()
                        tube_filter.SetInputData(poly_data)
                        tube_filter.SetNumberOfSides(9)
                        tube_filter.SetRadius(tube_radius)
                        tube_filter.CappingOn()
                        tube_filter.Update()

                        # Build mapper
                        mapper = vtk.vtkPolyDataMapper()
                        mapper.SetInputConnection(
                            tube_filter.GetOutputPort()
                        )
                        _configure_color_mapper(mapper, params.get("lut"))

                        # Build actor
                        self.panel.streamlines_actor = vtk.vtkActor()
                        self.panel.streamlines_actor.SetMapper(mapper)
                        prop = self.panel.streamlines_actor.GetProperty()
                        prop.SetInterpolationToPhong()
                        prop.BackfaceCullingOn()
                        prop.SetOpacity(opacity)

                    else:
                        # ======================================================
                        # SLOW PATH: FURY fallback (non-ArraySequence data)
                        # ======================================================
                        self.panel.streamlines_actor = actor.streamtube(
                            sl_list,
                            colors=colors,
                            opacity=opacity,
                            linewidth=tube_radius,
                            lod=False,
                        )
                else:
                    # ==========================================================
                    # SLOW PATH: Line rendering via FURY (fallback)
                    # ==========================================================
                    self.panel.streamlines_actor = actor.line(
                        sl_list,
                        colors=colors,
                        opacity=opacity,
                        linewidth=line_width,
                        lod=False,
                    )
            except (RuntimeError, ValueError, AttributeError) as e:
                if loading:
                    raise
                logger.error(
                    f"Error creating streamline actor (Tubes={use_tubes}): {e}"
                )
                self.panel.update_status(f"Error rendering streamlines: {e}")
                return

            if not use_tubes:
                self.panel.streamlines_actor.GetProperty().SetRenderLinesAsTubes(True)
            self._clip_actor(self.panel.streamlines_actor)
            self.panel.scene.add(self.panel.streamlines_actor)

            # Apply visibility toggle
            if not self.panel.main_window.bundle_is_visible:
                self.panel.streamlines_actor.SetVisibility(0)

            self.update_highlight()
            if not loading:
                request_render(self.panel, self.panel.render_window)

        except (RuntimeError, ValueError, IndexError, AttributeError, TypeError) as e:
            if loading:
                raise
            logger.error(f"Error in update_main_streamlines_actor: {e}", exc_info=True)
            self.panel.update_status("Error updating visualization.")
