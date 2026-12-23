# -*- coding: utf-8 -*-

"""
Tests for the ROIManager logic filter operations.

Covers include/exclude filter application, parcellation region filters,
and the interaction between multiple simultaneous filters.
"""

from unittest.mock import MagicMock, PropertyMock
import numpy as np
import pytest

from tractedit_pkg.logic.roi_manager import ROIManager


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def mock_main_window(make_mock_main_window):
    """Creates a mock MainWindow with ROI-related state."""
    mw = make_mock_main_window()

    # Core streamline state
    mw.tractogram_data.__len__ = MagicMock(return_value=10)
    mw.manual_visible_indices = set(range(10))
    mw.visible_indices = set(range(10))

    # Parcellation state
    mw.parcellation_region_states = {}
    mw.parcellation_region_intersection_cache = {}

    return mw


@pytest.fixture
def roi_manager(mock_main_window):
    """Creates an ROIManager bound to a mock MainWindow."""
    return ROIManager(mock_main_window)


# ============================================================================
# Logic Filter Tests
# ============================================================================


class TestApplyLogicFilters:
    """Tests for the apply_logic_filters method."""

    def test_or_groups_intersect_with_other_groups_and_exclusions(self, roi_manager, mock_main_window):
        mw = mock_main_window
        mw.roi_states = {
            key: {"include": True, "exclude": False, "select": False, "or_group": group}
            for key, group in (("a", 1), ("b", 1), ("c", 2), ("d", 2))
        }
        mw.roi_states["e"] = {"include": False, "exclude": True, "select": False}
        mw.roi_intersection_cache = {
            "a": {1, 2}, "b": {3, 4}, "c": {1, 3}, "d": {2, 5}, "e": {2}
        }
        roi_manager.apply_logic_filters()
        assert mw.visible_indices == {1, 3}
        assert mw.manual_visible_indices == set(range(10))

    def test_no_filters_uses_manual_visible(
        self, roi_manager, mock_main_window
    ):
        """Without filters, visible_indices equals manual_visible_indices."""
        mock_main_window.manual_visible_indices = {0, 1, 2, 3}

        roi_manager.apply_logic_filters()

        assert mock_main_window.visible_indices == {0, 1, 2, 3}

    def test_include_filter_intersects(self, roi_manager, mock_main_window):
        """Include filter keeps only intersecting streamlines."""
        mock_main_window.manual_visible_indices = {0, 1, 2, 3, 4}
        mock_main_window.selected_streamline_indices = {2, 4}
        mock_main_window._inversion_active = True
        mock_main_window._inversion_keeper_indices = {0, 1}
        mock_main_window.roi_states = {
            "roi_a": {"select": False, "include": True, "exclude": False}
        }
        mock_main_window.roi_intersection_cache = {
            "roi_a": {1, 2, 3, 7}  # Only 1, 2, 3 overlap with manual
        }

        roi_manager.apply_logic_filters()

        assert mock_main_window.visible_indices == {1, 2, 3}
        assert mock_main_window.selected_streamline_indices == {2}
        assert mock_main_window._inversion_keeper_indices == {1}

    def test_filter_exits_inversion_when_all_keepers_hidden(
        self, roi_manager, mock_main_window
    ):
        """Filtering out every inversion keeper clears inversion mode cleanly."""
        mock_main_window.manual_visible_indices = {0, 1, 2, 3}
        mock_main_window.selected_streamline_indices = {2, 3}
        mock_main_window._inversion_active = True
        mock_main_window._inversion_keeper_indices = {0}
        mock_main_window.roi_states = {
            "roi_a": {"select": False, "include": True, "exclude": False}
        }
        mock_main_window.roi_intersection_cache = {"roi_a": {1, 2, 3}}

        roi_manager.apply_logic_filters()

        assert mock_main_window._inversion_active is False
        assert mock_main_window._inversion_keeper_indices == set()
        assert mock_main_window.selected_streamline_indices == {2, 3}
        streamlines_mgr = mock_main_window.vtk_panel.streamlines_manager
        streamlines_mgr.update_invert_contour.assert_called_once()

    def test_analytic_roi_updates_select_highlight(
        self, roi_manager, mock_main_window
    ):
        """Sphere and rectangle updates refresh ROI select highlights."""
        mock_main_window.roi_states = {
            "sphere": {"select": True, "include": False, "exclude": False},
            "rect": {"select": True, "include": False, "exclude": False},
        }
        mock_main_window.vtk_panel._find_streamlines_in_radius.return_value = {1, 2}
        mock_main_window.vtk_panel.sphere_params_per_roi = {}
        mock_main_window.vtk_panel.rectangle_params_per_roi = {}
        sel_mgr = mock_main_window.vtk_panel.selection_manager
        sel_mgr.find_streamlines_in_box.return_value = {3}

        roi_manager.update_sphere_roi_intersection("sphere", np.zeros(3), 5.0)
        assert mock_main_window.roi_highlight_indices == {1, 2}

        roi_manager.update_rectangle_roi_intersection("rect", np.zeros(3), np.ones(3))
        assert mock_main_window.roi_highlight_indices == {1, 2, 3}

    def test_exclude_filter_removes(self, roi_manager, mock_main_window):
        """Exclude filter removes intersecting streamlines."""
        mock_main_window.manual_visible_indices = {0, 1, 2, 3, 4}
        mock_main_window.roi_states = {
            "roi_a": {"select": False, "include": False, "exclude": True}
        }
        mock_main_window.roi_intersection_cache = {
            "roi_a": {2, 3}
        }

        roi_manager.apply_logic_filters()

        assert mock_main_window.visible_indices == {0, 1, 4}

    def test_include_then_exclude(self, roi_manager, mock_main_window):
        """Include followed by exclude applies both filters."""
        mock_main_window.manual_visible_indices = set(range(10))
        mock_main_window.roi_states = {
            "roi_inc": {"select": False, "include": True, "exclude": False},
            "roi_exc": {"select": False, "include": False, "exclude": True},
        }
        mock_main_window.roi_intersection_cache = {
            "roi_inc": {0, 1, 2, 3, 4, 5},  # Keep only 0-5
            "roi_exc": {4, 5},  # Then remove 4, 5
        }

        roi_manager.apply_logic_filters()

        assert mock_main_window.visible_indices == {0, 1, 2, 3}

    def test_multiple_includes_intersect(self, roi_manager, mock_main_window):
        """Multiple include filters intersect (AND logic)."""
        mock_main_window.manual_visible_indices = set(range(10))
        mock_main_window.roi_states = {
            "roi_a": {"select": False, "include": True, "exclude": False},
            "roi_b": {"select": False, "include": True, "exclude": False},
        }
        mock_main_window.roi_intersection_cache = {
            "roi_a": {0, 1, 2, 3},
            "roi_b": {2, 3, 4, 5},
        }

        roi_manager.apply_logic_filters()

        # Intersection of {0,1,2,3} and {2,3,4,5} = {2,3}
        assert mock_main_window.visible_indices == {2, 3}

    def test_commit_filters_replays_only_new_deletions(self, roi_manager, mock_main_window):
        from tractedit_pkg.logic.state_manager import StateManager

        mw = mock_main_window
        mw.state_manager = StateManager(mw)
        mw.roi_manager = roi_manager
        mw.unified_undo_stack = []
        mw.unified_redo_stack = []
        mw.manual_visible_indices = {0, 2, 4}
        mw.roi_states = {"r": {"include": True, "select": False, "exclude": False}}
        mw.roi_intersection_cache = {"r": {0, 4}}
        roi_manager.apply_logic_filters()
        roi_manager.commit_filters()
        assert mw.manual_visible_indices == {0, 4}
        mw.roi_states.clear()
        mw.state_manager.perform_undo()
        assert mw.visible_indices == {0, 2, 4}
        mw.state_manager.perform_redo()
        assert mw.visible_indices == {0, 4}

    def test_select_mode_does_not_filter(self, roi_manager, mock_main_window):
        """Select mode does not affect visibility."""
        mock_main_window.manual_visible_indices = set(range(10))
        mock_main_window.roi_states = {
            "roi_a": {"select": True, "include": False, "exclude": False}
        }
        mock_main_window.roi_intersection_cache = {
            "roi_a": {0, 1, 2}
        }

        roi_manager.apply_logic_filters()

        assert mock_main_window.visible_indices == set(range(10))

    def test_empty_include_cache_clears_all(
        self, roi_manager, mock_main_window
    ):
        """Include filter with empty cache results in no visible streamlines."""
        mock_main_window.manual_visible_indices = set(range(10))
        mock_main_window.roi_states = {
            "roi_a": {"select": False, "include": True, "exclude": False}
        }
        mock_main_window.roi_intersection_cache = {
            "roi_a": set()  # No intersections
        }

        roi_manager.apply_logic_filters()

        assert mock_main_window.visible_indices == set()

    def test_filters_do_not_mutate_manual_visible(
        self, roi_manager, mock_main_window
    ):
        """Filters should not modify manual_visible_indices."""
        original_manual = {0, 1, 2, 3, 4}
        mock_main_window.manual_visible_indices = original_manual.copy()
        mock_main_window.roi_states = {
            "roi_a": {"select": False, "include": False, "exclude": True}
        }
        mock_main_window.roi_intersection_cache = {
            "roi_a": {2, 3}
        }

        roi_manager.apply_logic_filters()

        assert mock_main_window.manual_visible_indices == original_manual

    def test_length_filter_caches_matching_ids_until_bounds_change_or_clear(
        self, roi_manager, mock_main_window, monkeypatch
    ):
        """Length filter caches matching IDs and drops cache when cleared."""
        import tractedit_pkg.logic.roi_manager as roi_manager_mod

        calls = []
        original = roi_manager_mod.matching_ids

        def counting_matching_ids(lengths, bounds):
            calls.append(bounds)
            return original(lengths, bounds)

        monkeypatch.setattr(roi_manager_mod, "matching_ids", counting_matching_ids)
        mock_main_window.manual_visible_indices = set(range(10))
        mock_main_window._tractogram_data_version = 1
        mock_main_window.streamline_lengths_mm = np.arange(10, dtype=np.float64)
        mock_main_window.length_bounds = (2.0, 5.0)

        roi_manager.apply_logic_filters()
        roi_manager.apply_logic_filters()
        assert mock_main_window.visible_indices == {2, 3, 4, 5}
        assert len(calls) == 1

        mock_main_window.length_bounds = (4.0, 6.0)
        roi_manager.apply_logic_filters()
        assert mock_main_window.visible_indices == {4, 5, 6}
        assert len(calls) == 2

        mock_main_window.length_bounds = None
        roi_manager.apply_logic_filters()
        assert mock_main_window.visible_indices == set(range(10))
        assert roi_manager._length_filter_cache is None


# ============================================================================
# Parcellation Filter Tests
# ============================================================================


class TestParcellationFilters:
    """Tests for parcellation region include/exclude filters."""

    def test_parcellation_include(self, roi_manager, mock_main_window):
        """Parcellation include filters streamlines by region."""
        mock_main_window.manual_visible_indices = set(range(10))
        mock_main_window.parcellation_region_states = {
            42: {"include": True, "exclude": False}
        }
        mock_main_window.parcellation_region_intersection_cache = {
            42: {0, 1, 2}
        }

        roi_manager.apply_logic_filters()

        assert mock_main_window.visible_indices == {0, 1, 2}

    def test_parcellation_exclude(self, roi_manager, mock_main_window):
        """Parcellation exclude removes streamlines from visibility."""
        mock_main_window.manual_visible_indices = set(range(10))
        mock_main_window.parcellation_region_states = {
            42: {"include": False, "exclude": True}
        }
        mock_main_window.parcellation_region_intersection_cache = {
            42: {0, 1, 2}
        }

        roi_manager.apply_logic_filters()

        expected = set(range(3, 10))
        assert mock_main_window.visible_indices == expected

    def test_combined_roi_and_parcellation_filters(
        self, roi_manager, mock_main_window
    ):
        """ROI and parcellation filters combine correctly."""
        mock_main_window.manual_visible_indices = set(range(10))
        mock_main_window.roi_states = {
            "roi_a": {"select": False, "include": True, "exclude": False}
        }
        mock_main_window.roi_intersection_cache = {
            "roi_a": {0, 1, 2, 3, 4, 5}
        }
        mock_main_window.parcellation_region_states = {
            42: {"include": False, "exclude": True}
        }
        mock_main_window.parcellation_region_intersection_cache = {
            42: {4, 5}
        }

        roi_manager.apply_logic_filters()

        # ROI include keeps 0-5, parcellation exclude removes 4,5
        assert mock_main_window.visible_indices == {0, 1, 2, 3}


def test_roi_opacity_updates_props_with_analytic_geometry_present():
    from types import SimpleNamespace
    from unittest.mock import Mock

    import vtk
    from tractedit_pkg.visualization.roi_actors import ROISceneManager

    actors = {
        "sphere_3d": vtk.vtkActor(), "sphere_source": vtk.vtkSphereSource(),
        "rectangle_points": vtk.vtkPoints(), "axial_2d": vtk.vtkImageSlice(),
    }
    panel = SimpleNamespace(roi_slice_actors={"roi": actors}, _render_all=Mock())
    ROISceneManager(panel).set_roi_opacity("roi", 0.25)
    for name in ("sphere_3d", "axial_2d"):
        assert actors[name].GetProperty().GetOpacity() == 0.25
    panel._render_all.assert_called_once_with()


def test_failed_roi_registration_leaves_no_orphaned_visibility_or_opacity(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import tractedit_pkg.logic.image_loader as image_loader

    window = SimpleNamespace(
        anatomical_image_affine=np.eye(4),
        anatomical_image_path="anat.nii.gz",
        roi_layers={},
        roi_visibility={},
        roi_opacities={},
        vtk_panel=None,
    )
    fake_mw_mod = SimpleNamespace(
        nib=SimpleNamespace(io_orientation=lambda _: np.array([[0, 1], [1, 1], [2, 1]])),
        QMessageBox=Mock(),
        QApplication=Mock(),
    )
    monkeypatch.setattr(image_loader, "_mw_mod", lambda: fake_mw_mod)

    singular = np.zeros((4, 4), dtype=np.float64)
    singular[3, 3] = 1.0
    image_loader.ImageLoaderManager(window)._register_loaded_rois(
        [(np.ones((2, 2, 2), dtype=np.uint8), singular, "bad_roi.nii.gz")],
        interactive=False,
    )

    assert not window.roi_layers
    assert not window.roi_visibility
    assert not window.roi_opacities


def test_endpoint_criterion_boundary_clip_and_missing_path():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from tractedit_pkg.logic.roi_manager import ROIManager

    mask = np.zeros((4, 4, 4), dtype=np.uint8)
    mask[3, 1, 1] = 1
    # Endpoint sits 1e-16 inside upper half-voxel boundary (3.5 - 1e-16) where +0.5 rounds to 4.0.
    line = np.array([[0.0, 1.0, 1.0], [np.nextafter(3.5, 0.0), 1.0, 1.0]], dtype=np.float64)
    mw = SimpleNamespace(
        vtk_panel=SimpleNamespace(
            sphere_params_per_roi={},
            rectangle_params_per_roi={},
            streamlines_manager=SimpleNamespace(update_roi_highlight_actor=Mock()),
            update_main_streamlines_actor=Mock(),
        ),
        roi_states={"r": {"include": True, "select": False, "exclude": False}},
        roi_layers={"r": {"data": mask, "inv_affine": np.eye(4)}},
        roi_intersection_cache={"r": {0}},
        tractogram_data=[line],
        manual_visible_indices={0},
        visible_indices={0},
        _visibility_version=0,
        _update_bundle_info_display=Mock(),
        _update_data_panel_display=Mock(),
        _auto_calculate_skip_level=Mock(),
    )
    mgr = ROIManager(mw)
    mgr.set_endpoint_criterion(["missing", "r"], "either")
    assert mw.roi_intersection_cache["r"] == {0}

    mw.tractogram_data = None
    mgr.set_endpoint_criterion(["r"], "both")
    assert "r" not in mw.roi_intersection_cache
    assert mw.roi_states["r"]["endpoints"] == "both"


def test_crop_between_tolerates_adjacent_segment_float_jitter():
    from tractedit_pkg.roi_crop import CropROI, crop_between

    mask_a = np.zeros((6, 3, 3), dtype=np.uint8)
    mask_a[1:3, 1, 1] = 1
    mask_b = np.zeros((6, 3, 3), dtype=np.uint8)
    mask_b[4, 1, 1] = 1
    roi_a = CropROI({"data": mask_a, "inv_affine": np.eye(4)})
    roi_b = CropROI({"data": mask_b, "inv_affine": np.eye(4)})
    # Vertex sits 1e-15 past the voxel boundary between [1] and [2] of roi_a.
    line = np.array(
        [[0.0, 1.0, 1.0], [1.5 + 1e-15, 1.0, 1.0], [5.0, 1.0, 1.0]],
        dtype=np.float64,
    )
    cropped = crop_between(line, roi_a, roi_b)
    assert cropped is not None
    np.testing.assert_allclose(cropped[0], [2.5, 1.0, 1.0])
    np.testing.assert_allclose(cropped[-1], [3.5, 1.0, 1.0])
