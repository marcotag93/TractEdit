# -*- coding: utf-8 -*-

"""
ODF manager for TractEdit.

Handles loading spherical-harmonic ODF volumes, computing and toggling the ODF
tunnel glyph view, and resetting ODF state on removal or bundle closure.
"""

from __future__ import annotations

import logging
import struct
import zlib
from typing import TYPE_CHECKING

import numpy as np

from ..render_batch import batch_render, request_render
from ..render_sampling import sample_render_ids
from ..utils import signals_blocked

if TYPE_CHECKING:
    from ..main_window import MainWindow

logger = logging.getLogger(__name__)


def _mw_mod():
    """Return the main_window module so existing monkeypatch targets remain active."""
    from .. import main_window

    return main_window


class ODFManager:
    """Manages ODF SH data and tunnel glyph rendering for MainWindow."""

    def __init__(self, main_window: "MainWindow") -> None:
        self.mw = main_window

    def reset_odf_state(self) -> None:
        """Clear all ODF data fields and reset the ODF tunnel menu action."""
        mw = self.mw
        worker = getattr(mw, "_odf_load_worker", None)
        if worker is not None:
            worker.cancel()
        mw.odf_data = None
        slices_action = getattr(mw, "view_odf_slices_action", None)
        if slices_action is not None:
            with signals_blocked(slices_action):
                slices_action.setChecked(False)
                slices_action.setEnabled(False)
        grid_menu = getattr(mw, "odf_grid_menu", None)
        if grid_menu is not None:
            grid_menu.setEnabled(False)
        panel = getattr(mw, "vtk_panel", None)
        if panel is not None and getattr(panel, "_odf_slice_overlay", None) is not None:
            panel.set_odf_slice_overlay(False)
        mw.odf_affine = None
        mw.odf_path = None
        assoc_cache = getattr(mw, "_session_source_associations", None)
        if isinstance(assoc_cache, dict):
            assoc_cache.pop("odf", None)
        mw.odf_sh_order = 0
        mw.odf_basis_type = "tournier07"
        mw.odf_sphere = None
        mw.odf_basis_matrix = None
        mw.odf_tunnel_sphere = None
        mw.odf_tunnel_basis = None
        mw.odf_tunnel_is_visible = False
        mw._odf_tunnel_indices = None
        mw._odf_tunnel_source = None
        mw._session_deferred_odf = False
        mw._session_deferred_odf_owner = None
        if getattr(mw, "view_odf_tunnel_action", None) is not None:
            with signals_blocked(mw.view_odf_tunnel_action):
                mw.view_odf_tunnel_action.setChecked(False)
                mw.view_odf_tunnel_action.setEnabled(False)

    def trigger_load_odf(self) -> None:
        """Loads a NIfTI file as ODF spherical harmonic coefficients."""
        mw = self.mw
        mw_mod = _mw_mod()

        file_path, selected_filter = mw_mod.choose_input(
            mw_mod.QFileDialog.getOpenFileName,
            mw,
            "Load ODF (SH Coefficients)",
            "",
            "MRtrix3 / Tournier07 (*.nii *.nii.gz);;Descoteaux07 (*.nii *.nii.gz)",
        )
        if not file_path:
            return

        from ..session.io import SessionCancelled, checkpoint, source_stamp
        from ..session.state import build_source_association
        from ..workers import run_bundle_calculation

        seed_association = isinstance(getattr(mw, "_session_source_associations", None), dict)

        basis_type = (
            "descoteaux07"
            if (selected_filter or "").startswith("Descoteaux07")
            else "tournier07"
        )

        def prepare(cancelled):
            try:
                before_stamp = source_stamp(file_path)
            except OSError:
                before_stamp = None
            data, affine, sh_order = mw_mod.odf_utils.load_odf_coefficients(
                file_path, cancelled
            )
            sphere = mw_mod.odf_utils.generate_symmetric_sphere(radius=1.0, subdivisions=3)
            basis = mw_mod.odf_utils.compute_sh_basis(
                sphere.vertices, sh_order, basis_type=basis_type
            )
            checkpoint(cancelled)
            tunnel_sphere = mw_mod.odf_utils.generate_symmetric_sphere(
                radius=1.0, subdivisions=2
            )
            tunnel_basis = mw_mod.odf_utils.compute_sh_basis(
                tunnel_sphere.vertices, sh_order, basis_type=basis_type
            )
            association = None
            if seed_association and before_stamp is not None:
                try:
                    association = build_source_association(
                        file_path, [data, affine], before_stamp=before_stamp,
                        cancelled=cancelled,
                    )
                except SessionCancelled:
                    raise
                except Exception:
                    association = None
                    logger.debug("ODF source association unavailable.", exc_info=True)
            return (data, affine, sh_order, sphere, basis, tunnel_sphere,
                    tunnel_basis, association)

        try:
            result = run_bundle_calculation(
                mw, "Loading ODF data...", "_odf_load_worker", prepare
            )
            if result is None:
                return
            (data, affine, sh_order, sphere, basis, tunnel_sphere,
             tunnel_basis, association) = result
            mw.vtk_panel.remove_odf_actor()
            self.reset_odf_state()
            mw.odf_data = data
            mw.odf_affine = affine
            mw.odf_path = file_path
            if association is not None:
                mw._session_source_associations["odf"] = association
            mw.odf_sh_order = sh_order
            mw.odf_basis_type = basis_type
            mw.odf_sphere = sphere
            mw.odf_basis_matrix = basis
            mw.odf_tunnel_sphere = tunnel_sphere
            mw.odf_tunnel_basis = tunnel_basis

            mw.vtk_panel.update_status(
                f"ODF Loaded (Order {sh_order}). Ready for Tunnel View."
            )
            if getattr(mw, "session_path", None):
                mark_dirty = getattr(mw, "_mark_dirty", None)
                if callable(mark_dirty):
                    mark_dirty()
            mw._update_action_states()
            mw._update_data_panel_display()

        except SessionCancelled:
            return
        except ValueError as e:
            mw_mod.QMessageBox.warning(mw, "ODF Error", str(e))
        except (
            OSError,
            TypeError,
            MemoryError,
            EOFError,
            struct.error,
            zlib.error,
            mw_mod.nib.filebasedimages.ImageFileError,
            mw_mod.nib.spatialimages.HeaderDataError,
        ) as e:
            logger.error(f"Error loading ODF: {e}", exc_info=True)
            mw_mod.QMessageBox.critical(
                mw, "Load Error", f"Could not load ODF file:\n{e}"
            )

    def toggle_odf_tunnel(self, checked: bool) -> None:
        """Computes the mask and updates the VTK actor with progress indication."""
        mw = self.mw
        mw_mod = _mw_mod()

        if checked and getattr(mw, "_session_deferred_odf", False):
            mw._toggle_odf_tunnel_visibility(True)
            return
        if not checked:
            mw.odf_tunnel_is_visible = False
            if mw.vtk_panel:
                mw.vtk_panel.remove_odf_actor()
            mw._update_data_panel_display()
            return

        if mw.odf_data is None or mw.tractogram_data is None:
            return

        visible_ids = np.fromiter(mw.visible_indices, dtype=np.int64, count=len(mw.visible_indices))
        visible_ids.sort()
        strided_indices = sample_render_ids(
            visible_ids, mw.render_stride, getattr(mw, "render_skip_percent", 0)
        )
        if len(strided_indices) > mw.MAX_ODF_STREAMLINES:
            mw_mod.QMessageBox.warning(
                mw,
                "Performance Warning",
                f"Too many streamlines selected ({len(strided_indices)}).\n"
                f"Limit is {mw.MAX_ODF_STREAMLINES}. \n\n"
                f"Tip: Increase the 'Skip %' or use ROIs to reduce the count.",
            )
            mw.view_odf_tunnel_action.setChecked(False)
            return

        current_streamlines = [mw.tractogram_data[i] for i in strided_indices]
        mw.vtk_panel.update_status("Computing Tunnel View...")

        # Initialize Progress Bar (4 steps total)
        # 1. Mask Creation, 2. Mask Application, 3. SH Projection, 4. Rendering
        TOTAL_STEPS = 4
        mw.vtk_panel.update_progress_bar(0, TOTAL_STEPS, visible=True)
        mw_mod.QApplication.processEvents()

        try:
            tunnel_sphere = mw.odf_tunnel_sphere
            tunnel_basis = mw.odf_tunnel_basis

            mw.vtk_panel.update_progress_bar(1, TOTAL_STEPS, visible=True)
            mw_mod.QApplication.processEvents()

            odf_amplitudes, cropped_affine = mw_mod.odf_utils.build_tunnel_odf_amplitudes(
                mw.odf_data,
                current_streamlines,
                mw.odf_affine,
                tunnel_basis,
                dilation_iter=1,
            )

            mw.vtk_panel.update_progress_bar(2, TOTAL_STEPS, visible=True)
            mw_mod.QApplication.processEvents()

            extent = None
            if odf_amplitudes is not None:
                shape = odf_amplitudes.shape
                extent = (0, shape[0] - 1, 0, shape[1] - 1, 0, shape[2] - 1)

            # Update Progress -> 75%
            mw.vtk_panel.update_progress_bar(3, TOTAL_STEPS, visible=True)
            mw_mod.QApplication.processEvents()

            mw.vtk_panel.update_odf_actor(
                odf_amplitudes, tunnel_sphere, cropped_affine, extent=extent
            )

            # Update Progress -> 100% and Hide
            mw.vtk_panel.update_progress_bar(TOTAL_STEPS, TOTAL_STEPS, visible=True)
            mw_mod.QApplication.processEvents()

            # Mark tunnel as visible and update data panel
            mw._odf_tunnel_indices = np.asarray(strided_indices, dtype=np.int64)
            mw._odf_tunnel_source = (
                id(mw.odf_data),
                id(mw.tractogram_data),
                np.asarray(mw.odf_affine, dtype=np.float64).tobytes(),
            )
            mw.odf_tunnel_is_visible = True
            mw._update_data_panel_display()

        except MemoryError:
            logger.error("Insufficient memory for ODF Tunnel View", exc_info=True)
            mw.vtk_panel.update_status("Insufficient memory for Tunnel View.")
            mw.view_odf_tunnel_action.setChecked(False)
            mw.odf_tunnel_is_visible = False
        except (RuntimeError, ValueError, IndexError, TypeError) as e:
            logger.error(f"Error computing Tunnel View: {e}", exc_info=True)
            mw.vtk_panel.update_status("Error generating Tunnel View.")
            mw.view_odf_tunnel_action.setChecked(False)
            mw.odf_tunnel_is_visible = False
        finally:
            mw.vtk_panel.update_progress_bar(0, 0, visible=False)

    def toggle_odf_tunnel_visibility(self, visible: bool) -> None:
        """
        Toggles the visibility of the ODF tunnel actor without recomputing.

        Args:
            visible: True to show, False to hide the ODF tunnel.
        """
        mw = self.mw
        if visible and getattr(mw, "_session_deferred_odf", False):
            from .session_manager import materialize_session_odf

            if not materialize_session_odf(mw):
                with signals_blocked(mw.view_odf_tunnel_action):
                    mw.view_odf_tunnel_action.setChecked(False)
                mw._update_data_panel_display()
                return
        if not mw.vtk_panel or not mw.vtk_panel.odf_actor:
            return

        try:
            mw.vtk_panel.odf_actor.SetVisibility(visible)
            mw.odf_tunnel_is_visible = visible

            # Sync the menu action state
            with signals_blocked(mw.view_odf_tunnel_action):
                mw.view_odf_tunnel_action.setChecked(visible)

            status = "shown" if visible else "hidden"
            mw.vtk_panel.update_status(f"ODF Tunnel {status}", render=False)
            if mw.vtk_panel.render_window:
                request_render(mw.vtk_panel, mw.vtk_panel.render_window)

        except (ValueError, RuntimeError) as e:
            logger.error(f"Error toggling ODF tunnel visibility: {e}", exc_info=True)

    @batch_render(lambda self: self.mw.vtk_panel)
    def remove_odf_data(self) -> None:
        """
        Removes the ODF data and tunnel actor from the scene.

        Clears all ODF-related data and updates the UI accordingly.
        """
        mw = self.mw
        try:
            had_odf = mw.odf_data is not None
            if mw.vtk_panel:
                mw.vtk_panel.remove_odf_actor()

            self.reset_odf_state()

            if had_odf and getattr(mw, "session_path", None):
                mark_dirty = getattr(mw, "_mark_dirty", None)
                if callable(mark_dirty):
                    mark_dirty()

            mw._update_data_panel_display()
            mw._update_action_states()

            if mw.vtk_panel:
                mw.vtk_panel.update_status("ODF data removed")

        except (ValueError, RuntimeError, AttributeError) as e:
            logger.error(f"Error removing ODF data: {e}", exc_info=True)
