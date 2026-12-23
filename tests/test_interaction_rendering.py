# -*- coding: utf-8 -*-
"""Interaction restores actor shading without opening a render context."""

from unittest.mock import Mock

import pytest
import vtk

from tractedit_pkg.visualization.vtk_panel import VTKPanel


@pytest.fixture
def panel():
    result = VTKPanel.__new__(VTKPanel)
    result._is_interacting = False
    result._interaction_streamline_property = None
    result._fast_update_rate = 30.0
    result._original_desired_update_rate = 0.0001
    result._mesh_render_settings = None
    result._set_mesh_interaction_preview = Mock()
    result._is_render_window_ready = Mock(return_value=True)
    result.render_window = Mock()
    result.streamlines_actor = vtk.vtkActor()
    return result


@pytest.mark.parametrize(
    "interpolation", [vtk.VTK_FLAT, vtk.VTK_GOURAUD, vtk.VTK_PHONG]
)
def test_interaction_restores_original_shading(panel, interpolation):
    prop = panel.streamlines_actor.GetProperty()
    prop.SetInterpolation(interpolation)
    for _ in range(3):
        panel._enable_fast_render()
        assert prop.GetInterpolation() == vtk.VTK_FLAT
        panel.render_window.SetMultiSamples.assert_called_with(0)
        panel._enable_fast_render()
        panel._disable_fast_render()
        assert prop.GetInterpolation() == interpolation
        assert panel._interaction_streamline_property is None
        panel.render_window.SetMultiSamples.assert_called_with(4)
        panel.render_window.SetDesiredUpdateRate.assert_called_with(0.0001)


def test_interaction_does_not_overwrite_replacement_shading(panel):
    original = panel.streamlines_actor.GetProperty()
    original.SetInterpolationToPhong()
    panel._enable_fast_render()
    panel.streamlines_actor = vtk.vtkActor()
    replacement = panel.streamlines_actor.GetProperty()
    replacement.SetInterpolationToFlat()
    panel._disable_fast_render()
    assert original.GetInterpolation() == vtk.VTK_PHONG
    assert replacement.GetInterpolation() == vtk.VTK_FLAT


@pytest.mark.parametrize("parallel", [False, True])
def test_wheel_3d_single_render_matches_vtk_dolly_and_debounces_mesh(panel, parallel):
    renderer = vtk.vtkRenderer()
    camera = renderer.GetActiveCamera()
    camera.SetPosition(0.0, 0.0, 100.0)
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    camera.SetParallelProjection(int(parallel))
    camera.SetParallelScale(50.0)

    style = vtk.vtkInteractorStyleTrackballCamera()
    style.SetCurrentRenderer(renderer)
    style.FindPokedRenderer = Mock()

    interactor = Mock()
    interactor.GetEventPosition.return_value = (10, 10)
    interactor.GetLightFollowCamera.return_value = True
    interactor.GetEnabled.return_value = True
    interactor.GetEnableRender.return_value = True

    mesh_actor = vtk.vtkActor()
    mesh_actor.SetVisibility(1)
    mesh_actor.GetProperty().SetOpacity(1.0)

    timer = Mock()
    panel.interactor = interactor
    panel.mesh_actors = {"m1": mesh_actor}
    panel._mesh_component_actors = {}
    panel._mesh_interaction_timer = timer

    panel._wheel_3d(style, "MouseWheelForwardEvent")
    assert panel._is_interacting is True
    assert panel.render_window.Render.call_count == 0
    assert interactor.Render.call_count == 1
    assert timer.start.call_args.args == (350,)
    if parallel:
        assert camera.GetParallelScale() == pytest.approx(50.0 / 1.21)
    else:
        assert camera.GetPosition()[2] == pytest.approx(100.0 / 1.21)

    panel._wheel_3d(style, "MouseWheelBackwardEvent")
    assert interactor.Render.call_count == 2
    if parallel:
        assert camera.GetParallelScale() == pytest.approx(50.0)
    else:
        assert camera.GetPosition()[2] == pytest.approx(100.0)


def test_wheel_3d_without_mesh_renders_once_and_preserves_active_drag(panel):
    renderer = vtk.vtkRenderer()
    camera = renderer.GetActiveCamera()
    camera.SetPosition(0.0, 0.0, 100.0)
    camera.SetFocalPoint(0.0, 0.0, 0.0)

    style = vtk.vtkInteractorStyleTrackballCamera()
    style.SetCurrentRenderer(renderer)
    style.FindPokedRenderer = Mock()

    interactor = Mock()
    interactor.GetEventPosition.return_value = (10, 10)
    interactor.GetLightFollowCamera.return_value = False
    interactor.GetEnabled.return_value = True
    interactor.GetEnableRender.return_value = True

    timer = Mock()
    panel.interactor = interactor
    panel.mesh_actors = {}
    panel._mesh_component_actors = {}
    panel._mesh_interaction_timer = timer

    panel._wheel_3d(style, "MouseWheelForwardEvent")
    assert panel._is_interacting is False
    assert panel.render_window.Render.call_count == 0
    assert interactor.Render.call_count == 1
    assert timer.start.call_count == 0

    # Active drag keeps fast-render state untouched while still dollying once.
    panel._is_interacting = True
    style.GetState = Mock(return_value=vtk.VTKIS_ROTATE)
    panel._wheel_3d(style, "MouseWheelBackwardEvent")
    assert panel._is_interacting is True
    assert interactor.Render.call_count == 2
    assert timer.start.call_count == 0
    assert camera.GetPosition()[2] == pytest.approx(100.0)
