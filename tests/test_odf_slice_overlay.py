from types import SimpleNamespace

import numpy as np
import pytest
import vtk
from PyQt6.QtCore import QObject

from vtk.util.numpy_support import vtk_to_numpy

from tractedit_pkg.odf_utils import compute_sh_basis, generate_symmetric_sphere
from tractedit_pkg.visualization.odf_slice import ODFSliceOverlay, slice_glyphs
from tractedit_pkg.visualization.slice_manager import ORTHO_VIEW_SPECS


@pytest.mark.parametrize("convention", ["tournier07", "descoteaux07"])
def test_oblique_profile_uses_scanner_directions_and_odf_grid(convention):
    anatomy = np.array([[0, -2, .5, 6], [1, .2, 0, 4], [1, 0, 2, 8], [0, 0, 0, 1.]])
    center = anatomy[:3, 3]
    data = np.zeros((2, 3, 4, 6))
    data[1, 2, 3] = [4, .1, -.2, .3, -.4, .5]
    affine = np.eye(4)
    affine[:3, 3] = center - [1, 2, 3]
    directions = generate_symmetric_sphere(subdivisions=2).vertices
    basis = compute_sh_basis(directions, 2, convention)
    vertices, = slice_glyphs(data, affine, directions, basis, anatomy, (1, 1, 1),
                             ORTHO_VIEW_SPECS[0], 0)
    vertices[:, 0] *= -1
    offsets = vertices - center
    assert np.linalg.matrix_rank(offsets) == 3
    radius = np.linalg.norm(offsets, axis=1)
    amplitudes = compute_sh_basis(offsets, 2, convention) @ data[1, 2, 3]
    np.testing.assert_allclose(radius / radius.max(), amplitudes / amplitudes.max(),
                               atol=1e-6)


def test_world_slice_bounded_and_clipped_to_anatomy():
    anatomy = np.eye(4)
    anatomy[0, 1] = .5
    data = np.ones((120, 80, 2, 1), dtype=np.float32)
    data[60:, :, :, :] = np.nan
    directions = generate_symmetric_sphere(subdivisions=2).vertices
    vertices = slice_glyphs(data, np.eye(4), directions, compute_sh_basis(directions, 0),
                            anatomy, (50, 80, 2), ORTHO_VIEW_SPECS[0], .7,
                            (np.zeros(3), np.array([180., 180., 1.])))
    assert 0 < len(vertices) <= 33 ** 2
    centers = vertices.mean(axis=1)
    centers[:, 0] *= -1
    np.testing.assert_allclose(centers[:, 2], .7)
    assert np.all(centers[:, 0] < 60)
    native_x = centers[:, 0] - .5 * centers[:, 1]
    assert np.all((native_x >= -.5) & (native_x < 49.5))


def test_grid_density_and_radiological_zoom():
    data = np.ones((101, 101, 1, 1), dtype=np.float32)
    directions = np.array([[0., 0., 1.], [0., 0., -1.]])
    args = (data, np.eye(4), directions, np.ones((2, 1)), np.eye(4),
            data.shape[:3], ORTHO_VIEW_SPECS[0], 0)
    view = ((-75., 30., 0.), (0., 0., -1.), (0., 1., 0.), 5., 2.)
    for mode, side in (("standard", 33), ("high", 49), ("very_high", 65)):
        assert len(slice_glyphs(*args, density=mode, view=view)) == side ** 2
    centers = slice_glyphs(*args, view=view).mean(axis=1)
    assert len(centers) == 21 * 11
    np.testing.assert_allclose(centers.min(axis=0), [-85., 25., 0.])
    np.testing.assert_allclose(centers.max(axis=0), [-65., 35., 0.])


def test_overlay_defers_navigation_and_reuses_unmoved_planes(qapp):
    mw = QObject()
    mw.odf_data = np.ones((9, 9, 9, 1))
    mw.odf_affine = mw.anatomical_image_affine = np.eye(4)
    mw.odf_tunnel_sphere = generate_symmetric_sphere(subdivisions=2)
    mw.odf_tunnel_basis = compute_sh_basis(mw.odf_tunnel_sphere.vertices, 0)
    panel = SimpleNamespace(
        main_window=mw, viewport_layout="Standard", is_navigating_2d=True,
        slice_manager=SimpleNamespace(is_reslice_active=lambda: False),
        image_shape_vox=(9, 9, 9), current_slice_indices=dict.fromkeys("xyz", 4),
        _is_render_window_ready=lambda window: False,
    )
    for spec in ORTHO_VIEW_SPECS:
        setattr(panel, spec.name + "_slice_actor_2d", vtk.vtkImageSlice())
        setattr(panel, spec.name + "_overlay_renderer", vtk.vtkRenderer())
        setattr(panel, spec.name + "_render_window", None)
    overlay = ODFSliceOverlay(panel, "standard")
    overlay.schedule()
    overlay.refresh()
    assert not overlay.actors
    panel.is_navigating_2d = False
    overlay.refresh()
    assert len(overlay.actors) == 3
    axial = overlay.actors["axial"]
    assert not axial.GetPickable()
    mesh = axial.GetMapper().GetInput()
    sphere = mw.odf_tunnel_sphere
    assert mesh.GetNumberOfPolys() == 81 * len(sphere.faces)
    colors = vtk_to_numpy(mesh.GetPointData().GetScalars())
    np.testing.assert_array_equal(colors[:len(sphere.vertices)],
                                  np.rint(255 * np.abs(sphere.vertices)))
    normals = vtk_to_numpy(mesh.GetPointData().GetNormals())[:len(sphere.vertices)]
    mirrored = sphere.vertices * [-1, 1, 1]
    assert np.all(np.sum(normals * mirrored, axis=1) > .95)
    overlay.schedule()
    assert not overlay.pending
    panel.current_slice_indices["y"] = 6
    overlay.schedule()
    assert set(overlay.pending) == {"coronal"}
    assert "coronal" not in overlay.actors
    assert overlay.actors["axial"] is axial
    panel.viewport_layout = "3D"
    overlay.schedule()
    assert not overlay.actors and not overlay.pending
    overlay.clear()
    assert not overlay.timer.isActive()

    panel.viewport_layout = "axial"
    for spec in ORTHO_VIEW_SPECS:
        window = vtk.vtkRenderWindow()
        window.AddRenderer(getattr(panel, spec.name + "_overlay_renderer"))
        setattr(panel, spec.name + "_render_window", window)
    camera = panel.axial_overlay_renderer.GetActiveCamera()
    camera.SetFocalPoint(-4, 4, 4)
    camera.SetPosition(-4, 4, 20)
    camera.SetParallelScale(4)
    adaptive = ODFSliceOverlay(panel)
    adaptive.schedule()
    adaptive.refresh()
    previous = adaptive.actors["axial"]
    camera.SetParallelScale(2)
    panel.axial_render_window.InvokeEvent("EndEvent")
    assert adaptive.actors["axial"] is previous
    assert set(adaptive.pending) == {"axial"}
    adaptive.refresh()
    assert adaptive.actors["axial"] is not previous
    adaptive.clear()
    panel.axial_render_window.InvokeEvent("EndEvent")
    assert not adaptive.pending


def test_slice_glyphs_handles_invalid_inputs_and_empty_overlaps():
    data = np.ones((4, 4, 4, 6), dtype=np.float32)
    data[0, 0, 0, 2] = np.nan
    data[1, 1, 1, 3] = np.inf
    directions = generate_symmetric_sphere(subdivisions=1).vertices
    basis = compute_sh_basis(directions, 2, "tournier07")
    args = (data, np.eye(4), directions, basis, np.eye(4), (4, 4, 4),
            ORTHO_VIEW_SPECS[0], 0)

    with pytest.raises(ValueError, match="density"):
        slice_glyphs(*args, density="bogus")

    empty_nan = slice_glyphs(
        data, np.eye(4), directions, basis, np.eye(4), (4, 4, 4),
        ORTHO_VIEW_SPECS[0], np.nan,
    )
    assert empty_nan.shape == (0, len(directions), 3)

    # Degenerate or non-finite adaptive view falls back to full slice bounds.
    bad_view = ((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), 5.0, float("nan"))
    verts = slice_glyphs(*args, density="adaptive", view=bad_view)
    assert len(verts) == 15  # 4x4 slice minus the single NaN voxel at (0,0,0)

    # Non-overlapping ODF affine short-circuits cleanly.
    shifted = np.eye(4)
    shifted[:3, 3] = [100.0, 100.0, 100.0]
    outside = slice_glyphs(
        data, shifted, directions, basis, np.eye(4), (4, 4, 4),
        ORTHO_VIEW_SPECS[0], 0,
    )
    assert outside.shape == (0, len(directions), 3)


def test_overlay_guards_toctou_drawing_nan_view_and_clipping(qapp):
    mw = QObject()
    mw.odf_data = np.ones((5, 5, 5, 1), dtype=np.float32)
    mw.odf_affine = np.diag([5.0, 5.0, 5.0, 1.0])
    mw.anatomical_image_affine = np.eye(4)
    mw.odf_tunnel_sphere = generate_symmetric_sphere(subdivisions=1)
    mw.odf_tunnel_basis = compute_sh_basis(mw.odf_tunnel_sphere.vertices, 0)
    panel = SimpleNamespace(
        main_window=mw, viewport_layout="axial", is_navigating_2d=False,
        is_drawing_active=True,
        slice_manager=SimpleNamespace(
            is_reslice_active=lambda: False, current_ras_point=None, _ras_bounds=None
        ),
        image_shape_vox=(11, 11, 11),
        current_slice_indices={"x": 5, "y": 5, "z": 5},
        _is_render_window_ready=lambda window: False,
    )
    for spec in ORTHO_VIEW_SPECS:
        setattr(panel, spec.name + "_slice_actor_2d", vtk.vtkImageSlice())
        renderer = vtk.vtkRenderer()
        setattr(panel, spec.name + "_overlay_renderer", renderer)
        setattr(panel, spec.name + "_render_window", None)

    cam = panel.axial_overlay_renderer.GetActiveCamera()
    cam.SetParallelProjection(1)
    cam.SetFocalPoint(-5.0, 5.0, 5.0)
    cam.SetPosition(-5.0, 5.0, 29.0)
    cam.SetViewUp(0.0, 1.0, 0.0)
    cam.SetClippingRange(23.5, 24.5)  # tighter than +/-2.15 mm glyph radius

    overlay = ODFSliceOverlay(panel, "adaptive")
    overlay.schedule()
    overlay.refresh()
    assert not overlay.actors  # deferred during active 2D ROI drawing

    panel.is_drawing_active = False
    overlay.refresh()
    assert "axial" in overlay.actors
    near, far = cam.GetClippingRange()
    assert near <= 21.5 and far >= 26.5

    # NaN aspect ratio must normalize to None so repeated EndEvents do not loop.
    panel.axial_overlay_renderer.GetTiledAspectRatio = lambda: float("nan")
    overlay.schedule()
    overlay.refresh()
    overlay.schedule()
    assert not overlay.pending

    # TOCTOU: data cleared between schedule() and refresh() must not crash.
    panel.current_slice_indices["z"] = 6
    overlay.schedule()
    assert "axial" in overlay.pending
    mw.odf_data = None
    overlay.refresh()
    assert not overlay.actors and not overlay.pending

    # Missing slice index is ignored safely.
    mw.odf_data = np.ones((5, 5, 5, 1), dtype=np.float32)
    panel.current_slice_indices["z"] = None
    overlay.schedule()
    assert not overlay.pending
    overlay.clear()


def test_odf_reset_and_action_states_guard_missing_panel(qapp):
    from unittest.mock import MagicMock
    from PyQt6.QtGui import QAction
    from PyQt6.QtWidgets import QMainWindow
    from tractedit_pkg.logic.odf_manager import ODFManager

    mw = QMainWindow()
    mw.vtk_panel = None
    mw.odf_data = np.ones((2, 2, 2, 1), dtype=np.float32)
    mw.view_odf_slices_action = QAction("Show ODF on 2D Slices", mw)
    mw.view_odf_slices_action.setCheckable(True)
    mw.view_odf_slices_action.setChecked(True)
    mw.view_odf_slices_action.setEnabled(True)
    mw.odf_grid_menu = mw.menuBar().addMenu("2D ODF Grid Density")
    mw.odf_grid_menu.setEnabled(True)

    # Must not crash when vtk_panel is None.
    ODFManager(mw).reset_odf_state()
    assert not mw.view_odf_slices_action.isChecked()
    assert not mw.view_odf_slices_action.isEnabled()
    assert not mw.odf_grid_menu.isEnabled()

    # Clears active overlay even if action was already unchecked.
    panel = SimpleNamespace(
        _odf_slice_overlay=object(),
        set_odf_slice_overlay=MagicMock(),
    )
    mw.vtk_panel = panel
    ODFManager(mw).reset_odf_state()
    panel.set_odf_slice_overlay.assert_called_once_with(False)
    mw.close()
    qapp.processEvents()
