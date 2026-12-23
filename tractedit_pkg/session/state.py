# -*- coding: utf-8 -*-
"""Explicit session state contracts and scientific source preparation."""

from __future__ import annotations

from dataclasses import fields
import hashlib
from pathlib import Path
from typing import Any, NotRequired, TypedDict
import uuid

import numpy as np

from .io import (
    BLOCK_BYTES,
    SessionError,
    checkpoint,
    checked_fingerprint,
    source_stamp,
)
from .mesh import (
    MESH_FIELDS,
    mesh_geometry_values,
    mesh_attribute_values,
    mesh_source_id,
    validate_mesh_records,
    validate_polyline_containers,
)

STATE_FIELDS = (
    "manual_visible_indices",
    "visible_indices",
    "selected_streamline_indices",
    "_inversion_active",
    "_inversion_keeper_indices",
    "selection_radius_3d",
    "render_stride",
    "_skip_user_disabled",
    "bundle_opacity",
    "image_opacity",
    "roi_layers",
    "roi_opacities",
    "roi_visibility",
    "roi_states",
    "bundle_is_visible",
    "image_is_visible",
    "render_as_tubes",
    "active_scalar_name",
    "scalar_min_val",
    "scalar_max_val",
    "scalar_data_min",
    "scalar_data_max",
    "scalar_range_initialized",
    "is_drawing_mode",
    "is_eraser_mode",
    "is_sphere_mode",
    "is_rectangle_mode",
    "current_drawing_roi",
    "manual_roi_counter",
    "draw_brush_size",
    "auto_fill_voxels",
    "parcellation_labels",
    "parcellation_region_visibility",
    "parcellation_main_labels",
    "parcellation_label_colors",
    "parcellation_region_states",
    "parcellation_connected_labels",
    "_parcellation_overlay_visible",
    "odf_tunnel_is_visible",
)
SOURCE_FIELDS = {
    "tractogram": ("original_trk_path", "tractogram_data"),
    "anatomy": ("anatomical_image_path", "anatomical_image_data"),
    "parcellation": ("parcellation_path", "parcellation_data"),
    "odf": ("odf_path", "odf_data"),
}


class SessionRoi(TypedDict):
    data: np.ndarray
    affine: np.ndarray
    color: NotRequired[tuple[float, float, float]]
    display_name: NotRequired[str]
    session_id: NotRequired[str]


class SessionHistoryAction(TypedDict):
    action_type: str
    roi_name: NotRequired[str]
    deleted_indices: NotRequired[set[int]]
    voxel_indices: NotRequired[np.ndarray]
    voxel_values: NotRequired[np.ndarray]
    data_snapshot: NotRequired[np.ndarray]
    sphere_params: NotRequired[dict[str, Any] | None]
    rectangle_params: NotRequired[dict[str, Any] | None]


def _validate_parameters(spheres, rectangles):
    for params in spheres:
        if not isinstance(params, dict):
            raise SessionError("Invalid sphere parameters")
        center = np.asarray(params.get("center"))
        radius = params.get("radius")
        if (
            center.shape != (3,)
            or center.dtype.kind not in "iuf"
            or not np.isfinite(center).all()
            or not isinstance(radius, (int, float))
            or not np.isfinite(radius)
            or radius <= 0
        ):
            raise SessionError("Invalid analytic sphere")
    for params in rectangles:
        if not isinstance(params, dict):
            raise SessionError("Invalid rectangle parameters")
        for name, shape in (
            ("start", (3,)),
            ("end", (3,)),
            ("corners", (8, 3)),
            ("voxel_min", (3,)),
            ("voxel_max", (3,)),
            ("world_min", (3,)),
            ("world_max", (3,)),
        ):
            if name not in ("start", "end") and name not in params:
                continue
            array = np.asarray(params.get(name))
            valid_shape = array.shape == shape or (
                name == "corners" and array.shape == (4, 3)
            )
            if (
                not valid_shape
                or array.dtype.kind not in "iuf"
                or not np.isfinite(array).all()
            ):
                raise SessionError("Invalid analytic rectangle")
        if params.get("view_type", "axial") not in ("axial", "coronal", "sagittal"):
            raise SessionError("Invalid rectangle view")


def capture_state(mw) -> dict[str, Any]:
    """Capture borrowed arrays while the caller prevents scene mutations."""
    state = {name: getattr(mw, name) for name in STATE_FIELDS}
    if getattr(mw, "odf_basis_type", None) == "descoteaux07" and mw.odf_data is not None:
        state["odf_basis_type"] = mw.odf_basis_type
    if getattr(mw, "custom_atlas_colors", None):
        state["custom_atlas_colors"] = mw.custom_atlas_colors.copy()
    if vars(mw).get("authored_trx_groups"):
        state["authored_trx_groups"] = mw.authored_trx_groups.copy()
    if vars(mw).get("deleted_trx_groups"):
        state["deleted_trx_groups"] = mw.deleted_trx_groups.copy()
    if vars(mw).get("trx_group_filter"):
        state["trx_group_filter"] = mw.trx_group_filter
    if vars(mw).get("length_bounds") is not None:
        state["length_bounds"] = mw.length_bounds
    if getattr(mw, "scalar_display", None) is not None:
        state["scalar_display"] = dict(mw.scalar_display)
    sampled = getattr(mw, "sampled_scalar_names", ())
    if sampled:
        state["sampled_maps"] = {
            name: mw.scalar_data_per_point[name]._data.reshape(-1) for name in sorted(sampled)
        }
    manager = getattr(mw.vtk_panel, "streamlines_manager", None)
    if (
        mw.tractogram_data is not None
        and manager is not None
        and (manager.width_scale != 1.0 or manager.slab_axis is not None)
    ):
        state["streamline_style"] = (manager.width_scale, manager.slab_axis, manager.slab_half_width)
    selection = anatomical_display_selection(mw)
    if selection is not None:
        state["anatomical_display"] = selection
    state["current_color_mode"] = mw.current_color_mode.name
    state["history"] = {
        name: [
            dict(action, action_type=action["action_type"].name)
            for action in getattr(mw, name)
            if action["action_type"].name != "POLYLINE_EDIT"
        ]
        for name in ("unified_undo_stack", "unified_redo_stack")
    }
    panel = mw.vtk_panel
    state["sphere_params"] = panel.sphere_params_per_roi
    state["rectangle_params"] = panel.rectangle_params_per_roi
    state["odf_tunnel_indices"] = (
        getattr(mw, "_odf_tunnel_indices", None)
        if panel.odf_actor is not None
        or mw.odf_tunnel_is_visible
        or getattr(mw, "_session_deferred_odf", False)
        else None
    )
    if panel.odf_actor is not None and state["odf_tunnel_indices"] is None:
        raise SessionError("Rebuild the ODF tunnel once before saving this session")
    if state["odf_tunnel_indices"] is not None:
        owner = (
            id(mw.odf_data),
            id(mw.tractogram_data),
            np.asarray(mw.odf_affine, dtype=np.float64).tobytes(),
        )
        if getattr(mw, "_odf_tunnel_source", None) != owner:
            raise SessionError(
                "ODF inputs have changed; rebuild the tunnel before saving"
            )
    state["rendered_indices"] = (
        getattr(mw, "_rendered_streamline_indices", np.empty(0, dtype=np.int64))
        if mw.tractogram_data is not None
        else np.empty(0, dtype=np.int64)
    )
    ids = {}
    for key, layer in mw.roi_layers.items():
        ids[key] = layer.get("session_id", str(uuid.uuid4()))
    state["roi_ids"] = ids
    state["streamline_count"] = (
        len(mw.tractogram_data) if mw.tractogram_data is not None else 0
    )
    from ..mesh_io.cortical_overlay import copy_overlay_info

    state["mesh_layers"] = [
        {**{field: layer[field] for field in MESH_FIELDS + ("texture", "polylines", "cortical_overlay")
            if field in layer},
         **(
             {"cortical_overlay_info": copy_overlay_info(layer["cortical_overlay_info"])}
             if "cortical_overlay" in layer and "cortical_overlay_info" in layer else {}
         ),
         "parent_id": layer.get("parent_id"),
         "presentation": {key: dict(value)
                          for key, value in layer["presentation"].items()}}
        for layer in getattr(mw, "mesh_layers", {}).values()
    ]
    if getattr(mw, "standalone_polylines", None):
        state["standalone_polylines"] = [
            dict(record) for record in mw.standalone_polylines
        ]
    from .surface_mapping import capture_recipe

    recipe = capture_recipe(getattr(mw, "surface_mapping_manager", None))
    if recipe is not None:
        state["surface_mapping_recipe"] = recipe
    other = getattr(getattr(mw, "surface_mapping_manager", None), "other_meshes", {})
    recipes = [r for mapping in other.values() if (r := capture_recipe(mapping)) is not None]
    if recipes:
        state["other_surface_mapping_recipes"] = recipes
    return state


def _indices(values, count, name, verified_intsets=None):
    if isinstance(values, set):
        receipt = verified_intsets.get(id(values)) if verified_intsets else None
        if receipt is not None and receipt[0] == len(values):
            valid = receipt[0] == 0 or (receipt[1] >= 0 and receipt[2] < count)
        else:
            valid = all(
                (type(v) is int or isinstance(v, np.integer)) and 0 <= v < count
                for v in values
            )
    elif isinstance(values, np.ndarray):
        valid = values.ndim == 1 and values.dtype.kind in "iu"
        valid = valid and (
            values.size == 0 or (values.min() >= 0 and values.max() < count)
        )
    else:
        valid = False
    if not valid:
        raise SessionError(f"Invalid streamline indices: {name}")


def validate_state(
    state, *, verified_intsets=None, skip_mesh_validation: bool = False
):
    """Reject invalid references before any data reaches native consumers."""
    from ..reference_grid import validate_volume_geometry
    from ..utils import ColorMode

    required = set(STATE_FIELDS) | {
        "current_color_mode",
        "history",
        "sphere_params",
        "rectangle_params",
        "odf_tunnel_indices",
        "rendered_indices",
        "roi_ids",
        "streamline_count",
    }
    if not isinstance(state, dict) or set(state) - {
        "mesh_layers", "surface_mapping_recipe", "standalone_polylines",
        "sampled_maps", "streamline_style", "custom_atlas_colors", "odf_basis_type",
        "authored_trx_groups", "deleted_trx_groups", "trx_group_filter",
        "anatomical_display", "scalar_display", "length_bounds", "other_surface_mapping_recipes",
    } != required:
        raise SessionError("Invalid session state fields")
    if state.get("odf_basis_type", "tournier07") not in ("descoteaux07", "tournier07"):
        raise SessionError("Invalid ODF basis")
    if "custom_atlas_colors" in state:
        colors = state["custom_atlas_colors"]
        if not isinstance(colors, dict) or any(
            type(key) is not int or not -(2**31) <= key < 2**31
            or not isinstance(value, tuple) or len(value) != 4
            or any(type(c) is not int or not 0 <= c <= 255 for c in value)
            for key, value in colors.items()
        ):
            raise SessionError("Invalid atlas lookup colours")
    if "sampled_maps" in state:
        maps = state["sampled_maps"]
        if not isinstance(maps, dict) or not maps or any(
            not isinstance(name, str) or not name or name.casefold() == "_tractedit_bboxes"
            or any(not (c.isalnum() or c in "_-") for c in name)
            or not isinstance(values, np.ndarray) or values.ndim != 1
            or values.dtype.kind != "f" for name, values in maps.items()
        ):
            raise SessionError("Invalid sampled scalar maps")
    if "streamline_style" in state:
        style = state["streamline_style"]
        if not isinstance(style, (tuple, list)) or len(style) != 3:
            raise SessionError("Invalid streamline style")
        scale, axis, width = style
        if (type(scale) not in (int, float) or not 0.1 <= scale <= 20
                or axis is not None and (type(axis) is not int or axis not in range(3))
                or type(width) not in (int, float) or not 0.01 <= width <= 1000):
            raise SessionError("Invalid streamline thickness or slab")
    if "length_bounds" in state:
        from ..streamline_length import validate_length_bounds

        try:
            validate_length_bounds(state["length_bounds"])
        except (ValueError, OverflowError) as error:
            raise SessionError(str(error)) from error
    if "scalar_display" in state:
        from ..tractogram_arrays import validate_scalar_display

        try:
            validate_scalar_display(state["scalar_display"])
        except ValueError as error:
            raise SessionError(str(error)) from error
    if "anatomical_display" in state:
        from ..image_volume import validate_display_selection

        try:
            validate_display_selection(state["anatomical_display"])
        except ValueError as error:
            raise SessionError(str(error)) from error
    if not skip_mesh_validation:
        validate_mesh_records(state.get("mesh_layers", []))
        validate_polyline_containers(state)
    for name in (
        "_inversion_active",
        "_skip_user_disabled",
        "bundle_is_visible",
        "image_is_visible",
        "render_as_tubes",
        "scalar_range_initialized",
        "is_drawing_mode",
        "is_eraser_mode",
        "is_sphere_mode",
        "is_rectangle_mode",
        "auto_fill_voxels",
        "_parcellation_overlay_visible",
        "odf_tunnel_is_visible",
    ):
        if type(state[name]) is not bool:
            raise SessionError(f"Invalid boolean setting: {name}")
    for name in (
        "scalar_min_val",
        "scalar_max_val",
        "scalar_data_min",
        "scalar_data_max",
    ):
        if not isinstance(state[name], (int, float)) or not np.isfinite(state[name]):
            raise SessionError("Invalid scalar range")
    if state["scalar_min_val"] > state["scalar_max_val"]:
        raise SessionError("Reversed scalar range")
    for name in ("draw_brush_size", "manual_roi_counter"):
        if type(state[name]) is not int or state[name] < 0:
            raise SessionError(f"Invalid integer setting: {name}")
    count = state["streamline_count"]
    if type(count) is not int or count < 0:
        raise SessionError("Invalid streamline count")
    if {"authored_trx_groups", "deleted_trx_groups", "trx_group_filter"} & state.keys():
        from ..trx_groups import valid_group_name

        groups = state.get("authored_trx_groups", {})
        names = state.get("trx_group_filter", ())
        deleted = state.get("deleted_trx_groups", set())
        if (
            not isinstance(deleted, set)
            or any(not isinstance(name, str) or not name for name in deleted)
            or ("deleted_trx_groups" in state and not deleted)
        ):
            raise SessionError("Invalid deleted TRX groups")
        if not isinstance(groups, dict):
            raise SessionError("Invalid TRX group inventory")
        for name, ids in groups.items():
            if (
                not valid_group_name(name)
                or not isinstance(ids, np.ndarray)
                or ids.ndim != 1
                or ids.dtype.kind not in "iu"
                or not ids.size
                or int(ids[0]) < 0
                or int(ids[-1]) >= count
                or np.any(ids[1:] <= ids[:-1])
            ):
                raise SessionError("Invalid authored TRX group")
        if (
            len({name.casefold() for name in groups}) != len(groups)
            or not isinstance(names, (tuple, list))
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
            or not (groups or names or deleted)
        ):
            raise SessionError("Invalid TRX group names")
    from .surface_mapping import validate_recipe

    validate_recipe(state.get("surface_mapping_recipe"), state)
    if "other_surface_mapping_recipes" in state:
        from .surface_mapping import validate_other_recipes
        validate_other_recipes(state)
    for name in (
        "manual_visible_indices",
        "visible_indices",
        "selected_streamline_indices",
        "_inversion_keeper_indices",
        "rendered_indices",
    ):
        _indices(state[name], count, name, verified_intsets)
    for name in (
        "manual_visible_indices",
        "visible_indices",
        "selected_streamline_indices",
        "_inversion_keeper_indices",
    ):
        if not isinstance(state[name], set):
            raise SessionError("Expected an index set")
    if not isinstance(state["rendered_indices"], np.ndarray):
        raise SessionError("Expected ordered rendering indices")
    if not state["visible_indices"] <= state["manual_visible_indices"]:
        raise SessionError("Visible fibers must survive manual deletions")
    visible = state["visible_indices"]
    if not all(index in visible for index in state["rendered_indices"].tolist()):
        raise SessionError("Rendered fibers are not visible")
    if state["odf_tunnel_indices"] is not None:
        _indices(state["odf_tunnel_indices"], count, "ODF tunnel", verified_intsets)
        if len(state["odf_tunnel_indices"]) > 26000:
            raise SessionError("ODF tunnel exceeds the application limit")
    if state["odf_tunnel_is_visible"] and state["odf_tunnel_indices"] is None:
        raise SessionError("Visible ODF tunnel has no construction inputs")
    if state["current_color_mode"] not in ColorMode.__members__:
        raise SessionError("Unknown color mode")
    if type(state["render_stride"]) is not int or state["render_stride"] < 1:
        raise SessionError("Invalid render stride")
    for name in ("selection_radius_3d", "draw_brush_size"):
        if not isinstance(state[name], (int, float)) or state[name] <= 0:
            raise SessionError(f"Invalid {name}")
    for name in ("bundle_opacity", "image_opacity"):
        if not isinstance(state[name], (int, float)) or not 0 <= state[name] <= 1:
            raise SessionError(f"Invalid {name}")
    layers = state["roi_layers"]
    if not isinstance(layers, dict) or any(
        not isinstance(k, str) or not k.strip() for k in layers
    ):
        raise SessionError("Invalid ROI names")
    if set(state["roi_ids"]) != set(layers) or len(
        set(state["roi_ids"].values())
    ) != len(layers):
        raise SessionError("Invalid ROI identities")
    for name in (
        "roi_opacities",
        "roi_visibility",
        "roi_states",
        "sphere_params",
        "rectangle_params",
    ):
        if not isinstance(state[name], dict) or set(state[name]) - set(layers):
            raise SessionError(f"Unknown ROI in {name}")
    if (
        state["current_drawing_roi"] is not None
        and state["current_drawing_roi"] not in layers
    ):
        raise SessionError("Unknown active ROI")
    for modes_by_layer in (state["roi_states"], state["parcellation_region_states"]):
        if not isinstance(modes_by_layer, dict):
            raise SessionError("Invalid layer filters")
        for modes in modes_by_layer.values():
            if (
                not isinstance(modes, dict)
                or set(modes) - ({"include", "exclude", "select", "endpoints", "or_group"}
                                 if modes_by_layer is state["roi_states"]
                                 else {"include", "exclude", "select"})
                or any(type(modes[k]) is not bool for k in ("include", "exclude", "select") if k in modes)
                or ("endpoints" in modes and modes["endpoints"] not in ("either", "both"))
                or ("or_group" in modes and (type(modes["or_group"]) is not int
                                             or modes["or_group"] < 1 or not modes.get("include")))
            ):
                raise SessionError("Invalid layer filter flags")
    for flags in (state["roi_visibility"], state["parcellation_region_visibility"]):
        if not isinstance(flags, dict) or any(
            type(value) is not bool for value in flags.values()
        ):
            raise SessionError("Invalid layer visibility")
    for name in (
        "parcellation_labels",
        "parcellation_label_colors",
        "parcellation_region_states",
        "parcellation_region_visibility",
    ):
        if not isinstance(state[name], dict) or any(
            not isinstance(label, (int, np.integer)) or not -(2**31) <= label < 2**31
            for label in state[name]
        ):
            raise SessionError("Invalid parcellation labels")
    modes = ("is_drawing_mode", "is_eraser_mode", "is_sphere_mode", "is_rectangle_mode")
    if sum(bool(state[name]) for name in modes) > 1:
        raise SessionError("Conflicting editing modes")
    for key, layer in layers.items():
        if not isinstance(layer, dict) or not {"data", "affine"} <= set(layer):
            raise SessionError("Invalid ROI layer")
        validate_volume_geometry(layer["data"], layer["affine"], "Session ROI")
        if any(size == 0 for size in layer["data"].shape):
            raise SessionError("Empty ROI grid")
        color = np.asarray(layer.get("color", (1, 0, 0)))
        if (
            color.shape != (3,)
            or not np.isfinite(color).all()
            or np.any((color < 0) | (color > 1))
        ):
            raise SessionError("Invalid ROI color")
        opacity = state["roi_opacities"].get(key, 1)
        if not isinstance(opacity, (int, float)) or not 0 <= opacity <= 1:
            raise SessionError("Invalid ROI opacity")
    _validate_parameters(
        state["sphere_params"].values(), state["rectangle_params"].values()
    )
    history = state["history"]
    if set(history) != {"unified_undo_stack", "unified_redo_stack"}:
        raise SessionError("Invalid history stacks")
    for actions in history.values():
        if not isinstance(actions, list) or len(actions) > 20:
            raise SessionError("Invalid history length")
        for action in actions:
            if action.get("action_type") == "STREAMLINE_DELETION":
                _indices(
                    action.get("deleted_indices"), count, "history", verified_intsets
                )
            elif action.get("action_type") == "ROI_MODIFICATION":
                key = action.get("roi_name")
                if key not in layers:
                    raise SessionError("History refers to an unknown ROI")
                data = layers[key]["data"]
                sphere, rectangle = (
                    action.get("sphere_params"),
                    action.get("rectangle_params"),
                )
                _validate_parameters(
                    [] if sphere is None else [sphere],
                    [] if rectangle is None else [rectangle],
                )
                if "data_snapshot" in action:
                    snapshot = action["data_snapshot"]
                    if (
                        not isinstance(snapshot, np.ndarray)
                        or snapshot.shape != data.shape
                        or snapshot.dtype != data.dtype
                    ):
                        raise SessionError("Invalid ROI history snapshot")
                else:
                    indices, values = (
                        action.get("voxel_indices"),
                        action.get("voxel_values"),
                    )
                    _indices(indices, data.size, "ROI history")
                    if (
                        not isinstance(indices, np.ndarray)
                        or action.get("data_shape", data.shape) != data.shape
                    ):
                        raise SessionError("Invalid ROI patch shape")
                    if (
                        not isinstance(values, np.ndarray)
                        or values.shape != indices.shape
                        or values.dtype != data.dtype
                    ):
                        raise SessionError("Invalid ROI history patch")
            else:
                raise SessionError("Unknown history action")


def _same(first, second, cancelled):
    checkpoint(cancelled)
    if isinstance(first, np.ndarray) or isinstance(second, np.ndarray):
        first, second = np.asarray(first), np.asarray(second)
        if first.shape != second.shape or first.dtype != second.dtype:
            return False
        iterator = np.nditer(
            [first, second],
            flags=["external_loop", "buffered", "zerosize_ok"],
            order="C",
            buffersize=262144,
        )
        for left, right in iterator:
            checkpoint(cancelled)
            if left.tobytes() != right.tobytes():
                return False
        return True
    if hasattr(first, "_data") and hasattr(first, "_lengths"):
        if not hasattr(second, "_data") or not _same(
            first._lengths, second._lengths, cancelled
        ):
            return False
        if (
            _same(first._offsets, second._offsets, cancelled)
            and first._data.shape == second._data.shape
        ):
            return _same(first._data, second._data, cancelled)
        return all(_same(a, b, cancelled) for a, b in zip(first, second))
    if isinstance(first, dict):
        return (
            isinstance(second, dict)
            and first.keys() == second.keys()
            and all(_same(first[k], second[k], cancelled) for k in first)
        )
    if hasattr(first, "__dataclass_fields__"):
        return type(first) is type(second) and all(
            _same(getattr(first, f.name), getattr(second, f.name), cancelled)
            for f in fields(first)
            if f.name != "provenance"
        )
    if isinstance(first, (tuple, list)):
        return (
            type(first) is type(second)
            and len(first) == len(second)
            and all(_same(a, b, cancelled) for a, b in zip(first, second))
        )
    return first == second


def anatomical_display_selection(mw):
    image = getattr(mw, "anatomical_mmap_image", None)
    if image is not None and len(getattr(image, "source_shape", ())) == 4:
        return {"volume_index": image.volume_index, "rgb": image.rgb}
    return None


def load_source(
    role, path, cancelled, progress, set_loader=lambda loader: None,
    *, anatomical_display=None,
):
    """Run existing scientific loaders without touching the live window."""
    if mesh_source_id(role) is not None:
        from ..mesh_io import MeshLoadCancelled, load_mesh
        from .io import SessionCancelled

        progress(f"Loading surface: {Path(path).name}")
        try:
            return load_mesh(path, cancel_check=cancelled)
        except MeshLoadCancelled as error:
            raise SessionCancelled() from error
    if role not in SOURCE_FIELDS:
        raise SessionError(f"Unknown source role: {role}")
    from PyQt6.QtCore import Qt
    from .. import file_io

    if role in ("tractogram", "anatomy"):
        cls = (
            file_io.StreamlineLoaderThread
            if role == "tractogram"
            else file_io.AnatomicalImageLoaderThread
        )
        loader = cls(path, **(anatomical_display or {})) if role == "anatomy" else cls(path)
        loader._seed_association = False
        result, errors = [], []
        loader.finished.connect(result.append, Qt.ConnectionType.DirectConnection)
        loader.error.connect(errors.append, Qt.ConnectionType.DirectConnection)
        loader.progress.connect(
            lambda percent, text: progress(text), Qt.ConnectionType.DirectConnection
        )
        set_loader(loader)
        try:
            checkpoint(cancelled)
            loader.run()
            checkpoint(cancelled)
            if errors or not result:
                raise SessionError(errors[0] if errors else f"Could not load {path}")
            payload = result[0]
            if role == "tractogram":
                loader.take_trx_owner(payload)
            else:
                loader.take_result(payload)
            return payload
        finally:
            loader.discard_pending_result()
            set_loader(None)
            loader = None
    if role == "odf":
        from ..odf_utils import load_odf_coefficients

        data, affine, _ = load_odf_coefficients(path, cancelled)
        return {"data": data, "affine": affine, "path": path}
    import nibabel as nib
    from ..logic.connectivity import _read_atlas_c_int32
    from ..reference_grid import mask_spatial_metadata, validate_volume_geometry

    image = nib.load(path)
    validate_volume_geometry(image.dataobj, image.affine, "Parcellation")
    data = _read_atlas_c_int32(image.dataobj)
    checkpoint(cancelled)
    return {"data": data, "affine": image.affine, "path": path,
            "spatial": mask_spatial_metadata(image)}


def dispose_sources(sources):
    for role, result in sources.items():
        owner = result.get("trx_obj")
        if owner is not None:
            owner.close()
            result["trx_obj"] = None
        mmap = result.get("mmap_image")
        if mmap is not None:
            mmap.clear_cache()
            result["mmap_image"] = None
        if mesh_source_id(role) is not None:
            result.pop("polydata", None)
            result.pop("texture_preparation", None)
            result.pop("_restored_layer", None)


def associate_sources(mw, cancelled, progress, set_loader=lambda loader: None):
    """Prove external files still reproduce the live immutable scientific inputs."""
    records = {}
    cache = getattr(mw, "_session_source_associations", {})
    for identity, layer in getattr(mw, "mesh_layers", {}).items():
        if identity != layer["id"]:
            raise SessionError("Mesh registry UUID does not match its layer")
        role, path = "mesh:" + identity, layer["path"]
        record, stamp = checked_fingerprint(path, cancelled, progress)
        if "texture" in layer and record["sha256"] != layer.get("source_sha256"):
            raise SessionError("OBJ changed since texture preparation; reload the mesh")
        if layer.get("source_sha256", record["sha256"]) != record["sha256"] or any(
            line["region"]["digest"] != record["sha256"]
            for line in layer.get("polylines", ()) if "region" in line
        ):
            raise SessionError("Mesh source changed since loading")
        signature = _content_digest(_source_values(mw, role), cancelled)
        if cache.get(role) != (record, signature):
            result = load_source(role, path, cancelled, progress, set_loader)
            try:
                expected_values = [
                    mesh_geometry_values(result["polydata"]),
                    result["space_metadata"],
                    mesh_attribute_values(result["polydata"]),
                ]
                if not _same(
                    _source_values(mw, role),
                    expected_values,
                    cancelled,
                ):
                    raise SessionError(
                        f"The {role} source no longer reproduces the loaded data: "
                        f"{path}"
                    )
            finally:
                dispose_sources({role: result})
        if source_stamp(path) != stamp:
            raise SessionError(f"Source changed during session save: {path}")
        records[role] = record
        cache[role] = (record.copy(), signature)
        if "texture" in layer:
            from .mesh_texture import verify_texture_assets

            records.update(verify_texture_assets(layer, cancelled, progress))
    for role, (path_name, data_name) in SOURCE_FIELDS.items():
        if getattr(mw, data_name) is None:
            continue
        path = getattr(mw, path_name)
        if not path:
            raise SessionError(f"No source file for {role}")
        record, stamp = checked_fingerprint(path, cancelled, progress)
        progress(f"Checking loaded {role} data...")
        signature = _content_digest(_source_values(mw, role), cancelled)
        if cache.get(role) == (record, signature):
            if source_stamp(path) != stamp:
                raise SessionError(f"Source changed during session save: {path}")
            records[role] = record
            continue
        options = {}
        if role == "anatomy":
            selection = anatomical_display_selection(mw)
            if selection is not None:
                options["anatomical_display"] = selection
        result = load_source(
            role, str(Path(path).resolve()), cancelled, progress, set_loader, **options
        )
        try:
            pairs = [
                (
                    getattr(mw, data_name),
                    result["streamlines" if role == "tractogram" else "data"],
                )
            ]
            if role == "tractogram":
                pairs.extend(
                    [
                        (_source_point_fields(mw), result.get("scalars") or {}),
                        (
                            mw.data_per_streamline or {},
                            result.get("data_per_streamline") or {},
                        ),
                        (mw.original_trk_header, result.get("header")),
                        (mw.original_trk_affine, result.get("affine")),
                        (mw.tractogram_reference_grid, result.get("reference_grid")),
                    ]
                )
                owner = mw.trx_file_reference
                loaded_owner = result.get("trx_obj")
                for field in ("groups", "data_per_group"):
                    pairs.append(
                        (
                            getattr(owner, field, {}) or {},
                            getattr(loaded_owner, field, {}) or {},
                        )
                    )
            else:
                affine_name = (
                    "anatomical_image_affine" if role == "anatomy" else role + "_affine"
                )
                pairs.append((getattr(mw, affine_name), result["affine"]))
                if role == "anatomy":
                    pairs.append(
                        (mw.anatomical_reference_grid, result["reference_grid"])
                    )
            if not all(_same(a, b, cancelled) for a, b in pairs):
                raise SessionError(
                    f"The {role} source no longer reproduces the loaded data: {path}"
                )
            if source_stamp(path) != stamp:
                raise SessionError(f"Source changed during session save: {path}")
            records[role] = record
            cache[role] = (record.copy(), signature)
        finally:
            dispose_sources({role: result})
    mw._session_source_associations = cache
    return records


def _source_point_fields(mw):
    sampled = getattr(mw, "sampled_scalar_names", ())
    return {name: values for name, values in (mw.scalar_data_per_point or {}).items()
            if name not in sampled}


def _source_values(mw, role):
    """Exactly the immutable input values compared by associate_sources."""
    identity = mesh_source_id(role)
    if identity is not None:
        layer = mw.mesh_layers[identity]
        values = [
            mesh_geometry_values(layer["polydata"]),
            layer["coordinate_provenance"]["metadata"],
            mesh_attribute_values(layer["polydata"]),
        ]
        return values
    values = [getattr(mw, SOURCE_FIELDS[role][1])]
    if role == "tractogram":
        values.extend(
            [
                _source_point_fields(mw),
                mw.data_per_streamline or {},
                mw.original_trk_header,
                mw.original_trk_affine,
                mw.tractogram_reference_grid,
                getattr(mw.trx_file_reference, "groups", {}) or {},
                getattr(mw.trx_file_reference, "data_per_group", {}) or {},
            ]
        )
    else:
        values.append(
            getattr(
                mw, "anatomical_image_affine" if role == "anatomy" else role + "_affine"
            )
        )
        if role == "anatomy":
            values.append(mw.anatomical_reference_grid)
            selection = anatomical_display_selection(mw)
            if selection is not None:
                values.append(selection)
    return values


def source_values_from_payload(role: str, payload: dict[str, Any]) -> list[Any]:
    """Return immutable scientific values matching _source_values for a loaded payload."""
    if role == "mesh" or mesh_source_id(role) is not None:
        return [
            mesh_geometry_values(payload["polydata"]),
            payload["space_metadata"],
            mesh_attribute_values(payload["polydata"]),
        ]
    if role == "tractogram":
        owner = payload.get("trx_obj")
        return [
            payload["streamlines"],
            payload.get("scalars") or {},
            payload.get("data_per_streamline") or {},
            payload.get("header"),
            payload.get("affine"),
            payload.get("reference_grid"),
            getattr(owner, "groups", {}) or {},
            getattr(owner, "data_per_group", {}) or {},
        ]
    values = [payload["data"], payload["affine"]]
    if role == "anatomy":
        values.append(payload["reference_grid"])
        image = payload.get("mmap_image")
        if image is not None and len(getattr(image, "source_shape", ())) == 4:
            values.append({"volume_index": image.volume_index, "rgb": image.rgb})
    return values


def build_source_association(
    path: str,
    values: list[Any],
    *,
    before_stamp: tuple[int, ...] | None = None,
    record: dict[str, Any] | None = None,
    cancelled=lambda: False,
) -> tuple[dict[str, Any], str] | None:
    """Compute a verified (record, signature) pair without reloading from disk."""
    resolved = str(Path(path).resolve(strict=True))
    if record is None:
        record, stamp = checked_fingerprint(resolved, cancelled)
        if before_stamp is not None and stamp != before_stamp:
            return None
    else:
        record = {**record, "path": resolved}
        stamp = before_stamp if before_stamp is not None else source_stamp(resolved)
        if source_stamp(resolved) != stamp:
            return None
    signature = _content_digest(values, cancelled)
    if source_stamp(resolved) != stamp:
        return None
    return (record.copy(), signature)


def _content_digest(value, cancelled):
    """Bounded content proof, including in-place edits without version increments."""
    digest = hashlib.sha256()

    def token(value):
        data = repr(value).encode("utf8")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)

    def visit(item):
        checkpoint(cancelled)
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise SessionError("Object arrays cannot identify scientific sources")
            token(("array", item.shape, item.dtype.descr))
            if item.nbytes:
                if item.flags.c_contiguous:
                    raw = memoryview(item).cast("B")
                    for offset in range(0, len(raw), BLOCK_BYTES):
                        checkpoint(cancelled)
                        digest.update(raw[offset : offset + BLOCK_BYTES])
                else:
                    row_bytes = (item.size // item.shape[0]) * item.dtype.itemsize
                    if row_bytes <= 16 * 1024 * 1024:
                        rows = max(1, (4 * 1024 * 1024) // max(1, row_bytes))
                        for start in range(0, item.shape[0], rows):
                            checkpoint(cancelled)
                            slab = np.ascontiguousarray(item[start : start + rows])
                            digest.update(memoryview(slab).cast("B"))
                    else:
                        for chunk in np.nditer(
                            item,
                            flags=["external_loop", "buffered", "zerosize_ok"],
                            order="C",
                            buffersize=262144,
                        ):
                            checkpoint(cancelled)
                            digest.update(
                                memoryview(chunk).cast("B")
                                if chunk.flags.c_contiguous
                                else chunk.tobytes()
                            )
        elif hasattr(item, "_data") and hasattr(item, "_lengths"):
            token("ArraySequence")
            visit(item._lengths)
            visit(item._offsets)
            visit(item._data)
        elif isinstance(item, dict):
            token(("dict", len(item)))
            for key, entry in item.items():
                token(key)
                visit(entry)
        elif hasattr(item, "__dataclass_fields__"):
            token(type(item).__qualname__)
            for field in fields(item):
                if field.name != "provenance":
                    token(field.name)
                    visit(getattr(item, field.name))
        elif isinstance(item, (list, tuple)):
            token((type(item).__name__, len(item)))
            for entry in item:
                visit(entry)
        else:
            token((type(item).__name__, item))

    visit(value)
    return digest.hexdigest()


def _has_active_filters(states_map: dict[Any, Any]) -> bool:
    return any(
        isinstance(modes, dict) and (modes.get("include") or modes.get("exclude"))
        for modes in states_map.values()
    )


def has_restorable_content(document: dict[str, Any]) -> bool:
    """Return True when a session still contains at least one loadable layer."""
    if document.get("sources"):
        return True
    state = document.get("state")
    return isinstance(state, dict) and bool(state.get("standalone_polylines"))


def prune_missing_sources(document: dict[str, Any], missing_roles) -> bool:
    """Drop unresolved sources and dependent state so surviving layers load cleanly."""
    from .mesh_texture import texture_asset_role, texture_references

    missing = set(missing_roles)
    if not missing:
        return False
    sources = document["sources"]
    state = document["state"]
    views = document["views"]
    verified = getattr(document, "verified_sources", None)
    filters_invalidated = False

    if "tractogram" in missing:
        state.pop("length_bounds", None)
        state.pop("authored_trx_groups", None)
        state.pop("deleted_trx_groups", None)
        state.pop("trx_group_filter", None)
        state.pop("sampled_maps", None)
        state.pop("streamline_style", None)
        state["streamline_count"] = 0
        state["manual_visible_indices"] = set()
        state["visible_indices"] = set()
        state["selected_streamline_indices"] = set()
        state["_inversion_active"] = False
        state["_inversion_keeper_indices"] = set()
        state["rendered_indices"] = np.empty(0, dtype=np.int64)
        state["active_scalar_name"] = None
        state.pop("scalar_display", None)
        if state.get("current_color_mode") == "SCALAR":
            state["current_color_mode"] = "DEFAULT"
        state["odf_tunnel_indices"] = None
        state["odf_tunnel_is_visible"] = False
        state.pop("surface_mapping_recipe", None)
        state.pop("other_surface_mapping_recipes", None)
        for stack_name in ("unified_undo_stack", "unified_redo_stack"):
            state["history"][stack_name] = [
                action
                for action in state["history"][stack_name]
                if action.get("action_type") != "STREAMLINE_DELETION"
            ]

    if "anatomy" in missing:
        if _has_active_filters(state.get("roi_states", {})):
            filters_invalidated = True
        state.pop("anatomical_display", None)
        if "streamline_style" in state and state["streamline_style"][1] is not None:
            scale, _, width = state["streamline_style"]
            if scale == 1.0:
                state.pop("streamline_style", None)
            else:
                state["streamline_style"] = (scale, None, width)
        state["roi_layers"] = {}
        state["roi_ids"] = {}
        state["roi_opacities"] = {}
        state["roi_visibility"] = {}
        state["roi_states"] = {}
        state["sphere_params"] = {}
        state["rectangle_params"] = {}
        state["current_drawing_roi"] = None
        state["is_drawing_mode"] = False
        state["is_eraser_mode"] = False
        state["is_sphere_mode"] = False
        state["is_rectangle_mode"] = False
        for stack_name in ("unified_undo_stack", "unified_redo_stack"):
            state["history"][stack_name] = [
                action
                for action in state["history"][stack_name]
                if action.get("action_type") != "ROI_MODIFICATION"
            ]
        views["slices"] = {"x": None, "y": None, "z": None}
        views["slice_actors"] = {}
        views["roi_actors"] = {}

    if "parcellation" in missing:
        if _has_active_filters(state.get("parcellation_region_states", {})):
            filters_invalidated = True
        state.pop("custom_atlas_colors", None)
        state["parcellation_labels"] = {}
        state["parcellation_region_visibility"] = {}
        state["parcellation_main_labels"] = set()
        state["parcellation_label_colors"] = {}
        state["parcellation_region_states"] = {}
        state["parcellation_connected_labels"] = set()
        state["_parcellation_overlay_visible"] = False
        views["regions"] = {}

    if "odf" in missing:
        state.pop("odf_basis_type", None)
        state["odf_tunnel_indices"] = None
        state["odf_tunnel_is_visible"] = False

    missing_mesh_ids = {
        mid for role in missing if (mid := mesh_source_id(role)) is not None
    }
    missing_texture_roles = {role for role in missing if texture_asset_role(role)}
    records = state.get("mesh_layers", [])
    if missing_mesh_ids:
        parent_of = {record["id"]: record.get("parent_id") for record in records}
        surviving = []
        for record in records:
            if record["id"] in missing_mesh_ids:
                continue
            pid = record.get("parent_id")
            seen: set[str] = set()
            while pid in missing_mesh_ids and pid not in seen:
                seen.add(pid)
                pid = parent_of.get(pid)
            if pid in missing_mesh_ids:
                pid = None
            if "parent_id" in record or pid is not None:
                record["parent_id"] = pid
            surviving.append(record)
        state["mesh_layers"] = surviving
        contours = [key for key in views.pop("slice_contour_meshes", ()) if key not in missing_mesh_ids]
        if contours:
            views["slice_contour_meshes"] = contours
        recipe = state.get("surface_mapping_recipe")
        if isinstance(recipe, dict) and recipe.get("mesh_id") in missing_mesh_ids:
            state.pop("surface_mapping_recipe", None)
        if "other_surface_mapping_recipes" in state:
            recipes = [r for r in state.pop("other_surface_mapping_recipes")
                       if r["mesh_id"] not in missing_mesh_ids]
            if recipes:
                state["other_surface_mapping_recipes"] = recipes
        mesh_tree = views.get("mesh_tree")
        if isinstance(mesh_tree, dict):
            mesh_tree["items"] = {
                key: value
                for key, value in mesh_tree["items"].items()
                if key not in missing_mesh_ids
            }
            if mesh_tree.get("current") in missing_mesh_ids:
                mesh_tree["current"] = None
            if "components" in mesh_tree:
                mesh_tree["components"] = {
                    key: value
                    for key, value in mesh_tree["components"].items()
                    if key[0] not in missing_mesh_ids
                }
                current_component = mesh_tree.get("current_component")
                if (
                    current_component is not None
                    and current_component[0] in missing_mesh_ids
                ):
                    mesh_tree["current_component"] = None
            if "annotations" in mesh_tree:
                mesh_tree["annotations"] = {
                    key: value
                    for key, value in mesh_tree["annotations"].items()
                    if key[0] not in missing_mesh_ids
                }
                if not mesh_tree["annotations"]:
                    mesh_tree.pop("annotations", None)

    if missing_mesh_ids or missing_texture_roles:
        for record in state.get("mesh_layers", []):
            if "texture" in record and (
                texture_references(record["texture"]) & missing_texture_roles
            ):
                record.pop("texture")
        live_texture_roles: set[str] = set()
        for record in state.get("mesh_layers", []):
            if "texture" in record:
                live_texture_roles.update(texture_references(record["texture"]))
        for role in list(sources):
            if texture_asset_role(role) and role not in live_texture_roles:
                sources.pop(role, None)
                if isinstance(verified, dict):
                    verified.pop(role, None)

    for role in missing:
        sources.pop(role, None)
        if isinstance(verified, dict):
            verified.pop(role, None)

    if filters_invalidated and "tractogram" in sources:
        state["visible_indices"] = set(state["manual_visible_indices"])
        state["rendered_indices"] = np.empty(0, dtype=np.int64)
        if hasattr(document, "filters_recomputed"):
            document.filters_recomputed = True

    if missing & set(SOURCE_FIELDS):
        views["tree"] = {}
        views["tree_current"] = None

    return True
