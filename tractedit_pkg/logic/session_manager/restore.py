# -*- coding: utf-8 -*-
"""Session source preparation, candidate window population and deferred restores."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextvars
import logging
from pathlib import Path
import threading

import numpy as np
from PyQt6.QtCore import QByteArray, QItemSelectionModel
from PyQt6.QtWidgets import QSplitter

from .. import session_manager
from ...mesh import process as mesh_process
from ...mesh.process import (
    prepare_textures_in_process as _default_prepare_textures_in_process,
)
from ...render_batch import batch_render
from ...session.io import (
    SessionCancelled,
    SessionError,
    checked_fingerprint,
    checkpoint,
    source_stamp,
    validate_sources,
)
from ...session.mesh import restored_mesh_layer, validate_mesh_document
from ...session.mesh_texture import texture_asset_role, texture_references
from ...session.state import (
    SOURCE_FIELDS,
    STATE_FIELDS,
    build_source_association,
    load_source as _default_load_source,
    source_values_from_payload,
    validate_state as _default_validate_state,
)

logger = logging.getLogger(__name__)


def _roi_has_active_filter(roi_states, key) -> bool:
    flags = roi_states.get(key)
    return bool(
        isinstance(flags, dict)
        and (flags.get("include") or flags.get("exclude") or flags.get("select"))
    )


def _run_stage_tasks(tasks, worker, *, max_workers: int, allow_parallel: bool = True):
    """Run independent preparation tasks with cooperative abort and full cleanup."""
    if not tasks:
        return {}
    if not allow_parallel or len(tasks) == 1:
        return {key: fn(lambda: worker.cancelled) for key, fn in tasks}

    abort = threading.Event()
    results = {}
    errors = {}
    lock = threading.Lock()

    def task_cancelled() -> bool:
        return bool(worker.cancelled) or abort.is_set()

    def run_one(key, fn):
        try:
            value = fn(task_cancelled)
        except BaseException as error:
            abort.set()
            abort_loaders = getattr(worker, "abort_loaders", None)
            if callable(abort_loaders):
                abort_loaders()
            with lock:
                errors[key] = error
            return
        with lock:
            results[key] = value

    with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
        futures = [
            pool.submit(contextvars.copy_context().run, run_one, key, fn)
            for key, fn in tasks
        ]
        for future in futures:
            future.result()

    if worker.cancelled:
        raise SessionCancelled()
    if errors:
        for key, _ in tasks:
            if key in errors and not isinstance(errors[key], SessionCancelled):
                raise errors[key]
        for key, _ in tasks:
            if key in errors:
                raise errors[key]
    return results


def _update_odf_tunnel_actor(mw, amplitudes, affine):
    extent = (
        None
        if amplitudes is None
        else tuple(v for n in amplitudes.shape[:3] for v in (0, n - 1))
    )
    mw.vtk_panel.update_odf_actor(
        amplitudes, mw.odf_tunnel_sphere, affine, extent=extent
    )
    if amplitudes is not None and mw.vtk_panel.odf_actor is None:
        raise SessionError("Could not build ODF actor")


def _build_region_contour(mw, label, presentation, bounds):
    from fury import actor

    if bounds is None:
        bounds = mw.connectivity_manager.region_bounds()
    mask, placement = session_manager.region_contour_input(
        mw.parcellation_data, mw.parcellation_affine, label, bounds,
    )
    region = actor.contour_from_roi(
        mask,
        affine=placement,
        color=presentation["color"],
        opacity=presentation["opacity"],
    )
    if region is None:
        raise SessionError(f"Could not build region {label}")
    return region, bounds


def prepare_session(document, worker):
    """Load and verify every dependency, disposing partial results on failure."""
    if not isinstance(document, dict) or set(document) != {"sources", "state", "views"}:
        raise SessionError("Invalid session document")
    trusted = bool(getattr(document, "_trusted_for_prepare", False))
    mesh_validated = bool(trusted and getattr(document, "_mesh_validated", False))
    if session_manager.validate_state is _default_validate_state:
        session_manager.validate_state(
            document["state"],
            verified_intsets=getattr(document, "_verified_intsets", None) if trusted else None,
            skip_mesh_validation=mesh_validated,
        )
    else:
        session_manager.validate_state(document["state"])
    session_manager.validate_views(document["views"])
    validate_sources(document["sources"])
    if not mesh_validated:
        validate_mesh_document(document)
    sources = {}
    sources_lock = threading.Lock()

    def cancelled():
        return worker.cancelled

    try:
        with mesh_process.isolated_worker_pool(max_workers=2):
            verified_sources = getattr(document, "verified_sources", {})
            has_visible_regions = bool(document["views"]["regions"]) and (
                "tractogram" not in document["sources"]
                or any(
                    presentation["visible"] and presentation["attached"]
                    for presentation in document["views"]["regions"].values()
                )
            )
            verified_texture_stamps = {}
            load_roles = []
            for role, record in document["sources"].items():
                if texture_asset_role(role):
                    receipt = verified_sources.get(role)
                    stamp = source_stamp(record["path"])
                    if receipt != (record, stamp):
                        actual, stamp = checked_fingerprint(
                            record["path"], cancelled, worker.report
                        )
                        if actual != record:
                            raise SessionError(f"Source has changed: {record['path']}")
                    if source_stamp(record["path"]) != stamp:
                        raise SessionError(f"Source changed during restore: {record['path']}")
                    verified_texture_stamps[role] = stamp
                else:
                    load_roles.append((role, record))

            def make_source_task(role, record):
                def load_one(task_cancelled):
                    receipt = verified_sources.get(role)
                    stamp = source_stamp(record["path"])
                    if receipt != (record, stamp):
                        actual, stamp = checked_fingerprint(
                            record["path"], task_cancelled, worker.report
                        )
                        if actual != record:
                            raise SessionError(f"Source has changed: {record['path']}")
                    options = {}
                    if role == "anatomy" and "anatomical_display" in document["state"]:
                        options["anatomical_display"] = document["state"]["anatomical_display"]
                    payload = session_manager.load_source(
                        role, record["path"], task_cancelled, worker.report,
                        worker.set_loader, **options,
                    )
                    with sources_lock:
                        sources[role] = payload
                    if source_stamp(record["path"]) != stamp:
                        raise SessionError(f"Source changed during restore: {record['path']}")
                    if role in SOURCE_FIELDS:
                        association = build_source_association(
                            record["path"],
                            source_values_from_payload(role, payload),
                            before_stamp=stamp,
                            record=record,
                            cancelled=task_cancelled,
                        )
                        if association is not None:
                            payload["_session_association"] = association
                    if role == "parcellation" and has_visible_regions:
                        payload["_region_bounds"] = session_manager.region_contour_bounds(
                            payload["data"], payload["affine"]
                        )
                    if role == "odf":
                        from ... import odf_utils

                        order = odf_utils.calculate_sh_order(payload["data"].shape[-1])
                        payload["order"] = order
                        payload["basis_type"] = document["state"].get(
                            "odf_basis_type", "tournier07"
                        )
                        for name, subdivisions in (("sphere", 3), ("tunnel_sphere", 2)):
                            payload[name] = odf_utils.generate_symmetric_sphere(
                                radius=1.0, subdivisions=subdivisions
                            )
                            payload[name + "_basis"] = odf_utils.compute_sh_basis(
                                payload[name].vertices, order, basis_type=payload["basis_type"]
                            )
                    return payload

                return load_one

            parallel_sources = (
                len(load_roles) > 1
                and session_manager.load_source is _default_load_source
            )
            _run_stage_tasks(
                [(role, make_source_task(role, record)) for role, record in load_roles],
                worker,
                max_workers=4,
                allow_parallel=parallel_sources,
            )

            # Fast structural checks and mesh layer assembly before parallel post-prep.
            mesh_layers_state = document["state"].get("mesh_layers", [])
            components = document["views"].get("mesh_tree", {}).get("components", {})
            for record in mesh_layers_state:
                result = sources["mesh:" + record["id"]]
                layer = restored_mesh_layer(result, record)
                result["_restored_layer"] = layer
                source_record = document["sources"]["mesh:" + record["id"]]
                if "verified_geometry_sha256" in result:
                    if result["verified_geometry_sha256"] != source_record["sha256"]:
                        raise SessionError(
                            f"Mesh source changed during restore: {result['path']}"
                        )
                if (layer["id"], "information") in components and (
                    ((layer["id"], "information_strips") in components)
                    != bool(layer["strip_count"])
                ):
                    raise SessionError("Mesh information tree does not match its source")

            count = (
                len(sources["tractogram"]["streamlines"]) if "tractogram" in sources else 0
            )
            if count != document["state"]["streamline_count"]:
                raise SessionError("Tractogram count does not match the session")
            if "length_bounds" in document["state"] and "tractogram" not in sources:
                raise SessionError("Length filtering requires its tractogram")
            if document["state"]["roi_layers"] and "anatomy" not in sources:
                raise SessionError("ROI editing requires its anatomical reference")
            if "anatomical_display" in document["state"] and "anatomy" not in sources:
                raise SessionError("Volume selection requires its anatomical source")
            if "anatomy" in sources:
                shape = sources["anatomy"]["data"].shape
                for axis, size in zip("xyz", shape):
                    index = document["views"]["slices"][axis]
                    if index is None or index >= size:
                        raise SessionError("Slice is outside the anatomical preview")
            if "sampled_maps" in document["state"]:
                from ...streamline_maps import point_sequence

                if "tractogram" not in sources:
                    raise SessionError("Sampled maps require a tractogram")
                bundle = sources["tractogram"]
                fields = dict(bundle.get("scalars") or {})
                for name, values in document["state"]["sampled_maps"].items():
                    if name in fields:
                        raise SessionError("Sampled map collides with source metadata")
                    try:
                        fields[name] = point_sequence(values, bundle["streamlines"]._lengths)
                    except ValueError as error:
                        raise SessionError(str(error)) from error
                bundle["scalars"] = fields
            scalar = document["state"]["active_scalar_name"]
            display = document["state"].get("scalar_display")
            scalar_source = "data_per_streamline" if (
                display is not None and display["association"] == "streamline"
            ) else "scalars"
            fields = sources.get("tractogram", {}).get(scalar_source, {})
            if scalar is not None and scalar not in fields:
                raise SessionError("Unknown active scalar")
            if display is not None:
                from ...tractogram_arrays import DataArray

                if scalar is None or display["component"] >= DataArray(
                    display["association"], scalar, fields[scalar]
                ).components:
                    raise SessionError("Unknown scalar component")
            if document["state"]["odf_tunnel_indices"] is not None and "odf" not in sources:
                raise SessionError("Missing ODF source")
            if document["views"]["regions"] and "parcellation" not in sources:
                raise SessionError("Missing parcellation source")
            if set(document["views"]["roi_actors"]) - set(document["state"]["roi_layers"]):
                raise SessionError("Unknown ROI presentation")

            # Stage B: independent post-load CPU/worker tasks.
            stage_b_tasks = []

            for record in mesh_layers_state:
                def make_mesh_post_task(rec):
                    def run_mesh_post(task_cancelled):
                        result = sources["mesh:" + rec["id"]]
                        layer = result["_restored_layer"]
                        source_record = document["sources"]["mesh:" + rec["id"]]
                        association = build_source_association(
                            source_record["path"],
                            source_values_from_payload("mesh:" + rec["id"], result),
                            before_stamp=result.get("source_stamp"),
                            record=source_record,
                            cancelled=task_cancelled,
                        )
                        if association is not None:
                            result["_session_association"] = association
                        regions = [
                            line["region"]
                            for line in rec.get("polylines", ())
                            if "region" in line
                        ]
                        if regions:
                            from ...mesh.polygon import load_surface

                            def check():
                                checkpoint(task_cancelled)

                            surface = load_surface(
                                layer, check, verified_digest=source_record["sha256"],
                            )
                            for region in regions:
                                surface.verify_region(region, check)
                            result["territory_surface"] = surface
                        if layer["visible"]:
                            for component in ("boundary_edges", "surface_normals"):
                                if layer["presentation"][component]["enabled"]:
                                    from ...mesh_io import MeshLoadCancelled
                                    from ...mesh.overlays import prepare_display_overlay

                                    worker.report(
                                        f"Preparing {component.replace('_', ' ')}: "
                                        f"{rec['display_name']}"
                                    )
                                    try:
                                        data = prepare_display_overlay(
                                            layer["polydata"], component, task_cancelled,
                                        )
                                    except MeshLoadCancelled as error:
                                        raise SessionCancelled() from error
                                    result.setdefault("overlay_preparation", {})[component] = data

                    return run_mesh_post

                stage_b_tasks.append((f"mesh_post:{record['id']}", make_mesh_post_task(record)))

            textured_records = [
                record for record in mesh_layers_state
                if (
                    (configuration := record.get("texture")) is not None
                    and configuration["enabled"]
                    and record["visible"]
                    and record.get("presentation", {}).get("surface", {}).get("enabled", True)
                )
            ]
            if textured_records:
                def run_textures(task_cancelled):
                    from dataclasses import replace
                    from ...mesh_texture import MeshTextureCache, MeshTextureCancelled

                    prepare_textures = mesh_process.prepare_textures_in_process
                    use_default_textures = (
                        prepare_textures is _default_prepare_textures_in_process
                    )
                    texture_cache = MeshTextureCache()

                    def prepare_one(record, budgets, check_cancelled):
                        configuration = record["texture"]
                        result = sources["mesh:" + record["id"]]
                        assets = {
                            role: document["sources"][role]
                            for role in texture_references(configuration)
                        }
                        worker.report(f"Preparing texture: {record['display_name']}")
                        obj_index = None
                        if (
                            "obj_texture_index" in result
                            and "source_stamp" in result
                            and "source_sha256" in result
                        ):
                            obj_index = {
                                "path": result["path"],
                                "stamp": result["source_stamp"],
                                "sha256": result["source_sha256"],
                                "size": result["source_stamp"][2],
                                "index": result["obj_texture_index"],
                            }
                        extra_kwargs = {}
                        if obj_index is not None:
                            extra_kwargs["obj_index"] = obj_index
                        if use_default_textures:
                            verified_stamps = {
                                (asset["path"], asset["sha256"]): verified_texture_stamps[role]
                                for role, asset in assets.items()
                                if role in verified_texture_stamps
                            }
                            if verified_stamps:
                                extra_kwargs["verified_stamps"] = verified_stamps
                        try:
                            return prepare_textures(
                                Path(result["path"]),
                                gl_maximum=budgets.max_dimension,
                                budgets=budgets,
                                cancel_check=check_cancelled,
                                saved=(configuration, assets),
                                **extra_kwargs,
                            )
                        except MeshTextureCancelled as error:
                            raise SessionCancelled() from error

                    chunk_size = 2 if (use_default_textures and len(textured_records) > 1) else 1
                    for start in range(0, len(textured_records), chunk_size):
                        batch = textured_records[start:start + chunk_size]
                        budgets = replace(
                            texture_cache.budgets,
                            global_cache_bytes=max(
                                1,
                                texture_cache.budgets.global_cache_bytes
                                - texture_cache.nbytes,
                            ),
                        )
                        if len(batch) == 1:
                            rec = batch[0]
                            prepared = prepare_one(rec, budgets, task_cancelled)
                            texture_cache.store(rec["id"], prepared, active=True)
                            sources["mesh:" + rec["id"]]["texture_preparation"] = prepared
                        else:
                            batch_abort = threading.Event()
                            batch_results = {}
                            batch_errors = {}
                            batch_lock = threading.Lock()

                            def batch_cancelled():
                                return task_cancelled() or batch_abort.is_set()

                            def run_one(rec):
                                try:
                                    value = prepare_one(rec, budgets, batch_cancelled)
                                except BaseException as error:
                                    batch_abort.set()
                                    with batch_lock:
                                        batch_errors[rec["id"]] = error
                                    return
                                with batch_lock:
                                    batch_results[rec["id"]] = value

                            with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                                futures = [
                                    pool.submit(
                                        contextvars.copy_context().run, run_one, rec
                                    )
                                    for rec in batch
                                ]
                                for future in futures:
                                    future.result()

                            if task_cancelled():
                                raise SessionCancelled()
                            if batch_errors:
                                for rec in batch:
                                    err = batch_errors.get(rec["id"])
                                    if err is not None and not isinstance(err, SessionCancelled):
                                        raise err
                                for rec in batch:
                                    if rec["id"] in batch_errors:
                                        raise batch_errors[rec["id"]]
                            for rec in batch:
                                prepared = batch_results[rec["id"]]
                                texture_cache.store(rec["id"], prepared, active=True)
                                sources["mesh:" + rec["id"]]["texture_preparation"] = prepared

                stage_b_tasks.append(("textures", run_textures))

            if "length_bounds" in document["state"]:
                def run_lengths(task_cancelled):
                    from ...streamline_length import measure_lengths

                    worker.report("Measuring streamline lengths…")
                    bundle = sources["tractogram"]
                    bundle["lengths_mm"] = measure_lengths(
                        bundle["streamlines"], lambda: checkpoint(task_cancelled)
                    )

                stage_b_tasks.append(("lengths", run_lengths))

            if "tractogram" in sources and count > 0:
                active_roi_keys = [
                    key for key in document["state"]["roi_layers"]
                    if _roi_has_active_filter(document["state"]["roi_states"], key)
                ]
                if active_roi_keys:
                    bundle = sources["tractogram"]
                    roi_cache = {}
                    roi_cache_lock = threading.Lock()
                    bundle["_roi_intersection_cache"] = roi_cache

                    for key in active_roi_keys:
                        def make_roi_task(roi_key):
                            def run_roi(task_cancelled):
                                from ..roi_manager import compute_roi_intersection_data

                                worker.report(
                                    f"Computing ROI filter: {Path(roi_key).name}..."
                                )
                                hits = compute_roi_intersection_data(
                                    bundle["streamlines"],
                                    bundle.get("bboxes"),
                                    document["state"]["roi_layers"][roi_key],
                                    document["state"]["roi_states"].get(roi_key),
                                    sphere_params=document["state"]["sphere_params"].get(roi_key),
                                    rectangle_params=document["state"]["rectangle_params"].get(roi_key),
                                    cancelled=task_cancelled,
                                )
                                checkpoint(task_cancelled)
                                if hits is None:
                                    raise SessionCancelled()
                                with roi_cache_lock:
                                    roi_cache[roi_key] = hits

                            return run_roi

                        stage_b_tasks.append((f"roi:{key}", make_roi_task(key)))

            if "odf" in sources:
                indices = document["state"]["odf_tunnel_indices"]
                if indices is not None and document["state"]["odf_tunnel_is_visible"]:
                    def run_odf_tunnel(task_cancelled):
                        from ... import odf_utils

                        checkpoint(task_cancelled)
                        worker.report("Reconstructing ODF tunnel...")
                        odf = sources["odf"]
                        streamlines = [
                            sources["tractogram"]["streamlines"][int(i)] for i in indices
                        ]
                        odf["tunnel"] = odf_utils.build_tunnel_odf_amplitudes(
                            odf["data"],
                            streamlines,
                            odf["affine"],
                            odf["tunnel_sphere_basis"],
                            dilation_iter=1,
                        )

                    stage_b_tasks.append(("odf_tunnel", run_odf_tunnel))

            _run_stage_tasks(stage_b_tasks, worker, max_workers=4, allow_parallel=True)
            checkpoint(cancelled)
            return document, sources
    except BaseException:
        session_manager.dispose_sources(sources)
        raise


@batch_render(lambda mw: mw.vtk_panel)
def populate_window(
    mw,
    document,
    sources,
    cancelled=lambda: False,
    progress=lambda text: None,
    *,
    restore_post_show: bool = True,
):
    """Build a hidden candidate window; the previous scene remains untouched."""
    from copy import deepcopy
    from ...utils import ColorMode, signals_blocked
    from ..state_manager import ActionType

    state, views = document["state"], document["views"]
    checkpoint(cancelled)
    for name in STATE_FIELDS:
        setattr(mw, name, state[name])
    mw.render_skip_percent = min(99, views["skip_value"]) if views["skip_checked"] else 0
    mw.scalar_display = state.get("scalar_display")
    mw.custom_atlas_colors = state.get("custom_atlas_colors", {}).copy()
    mw.sampled_scalar_names = set(state.get("sampled_maps", ()))
    if "streamline_style" in state:
        manager = mw.vtk_panel.streamlines_manager
        manager.width_scale, manager.slab_axis, manager.slab_half_width = state["streamline_style"]
    if "tractogram" in sources:
        data = sources["tractogram"]
        mapping = {
            "tractogram_data": "streamlines",
            "streamline_bboxes": "bboxes",
            "original_trk_header": "header",
            "original_trk_affine": "affine",
            "original_trk_path": "path",
            "original_file_extension": "ext",
            "tractogram_reference_grid": "reference_grid",
            "scalar_data_per_point": "scalars",
            "data_per_streamline": "data_per_streamline",
        }
        for attribute, key in mapping.items():
            setattr(mw, attribute, data.get(key))
        mw.trx_file_reference = data.pop("trx_obj", None)
        if {"authored_trx_groups", "deleted_trx_groups", "trx_group_filter"} & state.keys():
            from ...trx_groups import group_members, groups_for_window

            authored = state.get("authored_trx_groups", {})
            deleted = state.get("deleted_trx_groups", set())
            if not deleted <= groups_for_window(mw).keys():
                raise SessionError("Deleted TRX group missing from source tractogram")
            mw.deleted_trx_groups = deleted.copy()
            source_names = {name.casefold() for name in groups_for_window(mw)}
            if any(name.casefold() in source_names for name in authored):
                raise SessionError("Authored TRX group conflicts with a source group")
            mw.authored_trx_groups = {
                name: np.array(ids, copy=True) for name, ids in authored.items()
            }
            mw.trx_group_filter = tuple(state.get("trx_group_filter", ()))
            try:
                mw.trx_group_filter_ids = group_members(
                    groups_for_window(mw), mw.trx_group_filter, len(mw.tractogram_data)
                )
            except (KeyError, ValueError) as error:
                raise SessionError("Invalid TRX group filter") from error
        association = data.pop("_session_association", None)
        if association is not None:
            mw._session_source_associations["tractogram"] = association
        if "length_bounds" in state:
            mw.length_bounds = tuple(state["length_bounds"])
            mw.streamline_lengths_mm = data["lengths_mm"]
        precomputed_rois = data.pop("_roi_intersection_cache", None)
        if precomputed_rois:
            mw.roi_intersection_cache.update(precomputed_rois)
    if "anatomy" in sources:
        data = sources["anatomy"]
        mw.anatomical_image_data = data["data"]
        mw.anatomical_image_affine = data["affine"]
        mw.anatomical_image_path = data["path"]
        mw.anatomical_reference_grid = data["reference_grid"]
        mw.anatomical_mmap_image = data.pop("mmap_image", None)
        association = data.pop("_session_association", None)
        if association is not None:
            mw._session_source_associations["anatomy"] = association
    if "parcellation" in sources:
        mw._parcellation_label_count = None
        mw.parcellation_spatial = sources["parcellation"].get("spatial")
    for role in ("parcellation", "odf"):
        if role in sources:
            for key in ("data", "affine", "path"):
                setattr(mw, role + "_" + key, sources[role][key])
            association = sources[role].pop("_session_association", None)
            if association is not None:
                mw._session_source_associations[role] = association
    if "parcellation" in sources:
        precomputed_bounds = sources["parcellation"].pop("_region_bounds", None)
        if precomputed_bounds is not None:
            key = (
                getattr(mw, "_parcellation_data_version", 0),
                id(mw.parcellation_data),
                np.asarray(mw.parcellation_affine, dtype=np.float64).tobytes(),
            )
            mw.connectivity_manager._region_bounds_cache = (key, precomputed_bounds)
    mw.current_color_mode = ColorMode[state["current_color_mode"]]
    for name, actions in state["history"].items():
        setattr(
            mw,
            name,
            [
                dict(action, action_type=ActionType[action["action_type"]])
                for action in actions
            ],
        )
    panel = mw.vtk_panel
    mw.standalone_polylines = deepcopy(state.get("standalone_polylines", []))
    mw.mesh_polyline_manager.restore(None)
    for record in state.get("mesh_layers", []):
        progress(f"Building surface: {record['display_name']}")
        checkpoint(cancelled)
        result = sources["mesh:" + record["id"]]
        layer = result.pop("_restored_layer", None)
        if layer is None:
            layer = restored_mesh_layer(result, record)
        mw.mesh_layers[layer["id"]] = layer
        association = result.pop("_session_association", None)
        if association is not None:
            mw._session_source_associations["mesh:" + layer["id"]] = association
        panel.add_mesh_layer(layer, render=False)
        surface = result.pop("territory_surface", None)
        if surface is None:
            mw.mesh_polyline_manager.restore(layer["id"])
        else:
            mw.mesh_polyline_manager.polygon_editor().cache[layer["id"]] = surface
            mw.mesh_polyline_manager.restore(layer["id"], verified_surface=surface)
        for component, data in result.pop("overlay_preparation", {}).items():
            checkpoint(cancelled)
            panel.publish_mesh_overlay(layer, component, data, render=False)
        if "texture" in record:
            layer["texture_assets"] = {
                role: document["sources"][role].copy()
                for role in texture_references(record["texture"])
            }
            mw.mesh_manager.restore_texture(
                layer, result.pop("texture_preparation", None),
            )
        result.pop("polydata")
    panel.sphere_params_per_roi = state["sphere_params"]
    panel.rectangle_params_per_roi = state["rectangle_params"]
    for key, layer in mw.roi_layers.items():
        layer["session_id"] = state["roi_ids"][key]
        layer["inv_affine"] = np.linalg.inv(layer["affine"])
        layer["T_main_to_roi"] = layer["inv_affine"] @ mw.anatomical_image_affine
    viewport = views.get("viewport")
    panel.slice_manager.world_ras_slices = (
        viewport.get("world_ras_slices", False) if viewport is not None else False
    )
    if mw.anatomical_image_data is not None:
        progress("Building anatomical views...")
        checkpoint(cancelled)
        if "anatomy" in sources:
            panel.slice_manager.seed_intensity_stats(
                mw.anatomical_image_data, sources["anatomy"].get("intensity_ranges")
            )
        panel.current_slice_indices = dict(views["slices"])
        panel.update_anatomical_slices()
        if panel.axial_slice_actor is None or panel.axial_slice_actor_2d is None:
            raise SessionError("Could not build anatomical slice actors")
        if (
            viewport is not None
            and "ras_point" in viewport
            and panel.slice_manager.is_reslice_active()
        ):
            panel.slice_manager._update_reslice_point(
                np.asarray(viewport["ras_point"], dtype=np.float64),
                {"x": True, "y": True, "z": True},
                voxel_override=dict(views["slices"]),
            )
        for key, layer in mw.roi_layers.items():
            progress(f"Building ROI: {key}")
            checkpoint(cancelled)
            panel.add_roi_layer(key, layer["data"], layer["affine"], render=False)
            if key not in panel.roi_slice_actors:
                raise SessionError(f"Could not build ROI actors: {key}")
    for name, presentation in views["slice_actors"].items():
        actor = getattr(panel, name)
        if actor is None:
            raise SessionError("Missing anatomical actor")
        actor.SetVisibility(presentation["visible"])
        actor.GetProperty().SetOpacity(presentation["opacity"])
    for key, actors in views["roi_actors"].items():
        for name, presentation in actors.items():
            actor = panel.roi_slice_actors.get(key, {}).get(name)
            if actor is None:
                raise SessionError(f"Missing ROI actor: {key}/{name}")
            actor.SetVisibility(presentation["visible"])
            actor.GetProperty().SetOpacity(presentation["opacity"])
    for key in mw.roi_layers:
        checkpoint(cancelled)
        if (
            mw.tractogram_data is not None
            and _roi_has_active_filter(mw.roi_states, key)
            and key not in mw.roi_intersection_cache
            and not mw.roi_manager.compute_roi_intersection(key)
        ):
            raise SessionError(f"Could not restore ROI filtering: {key}")
    filters_recomputed = getattr(document, "filters_recomputed", False)
    if not filters_recomputed:
        mw._session_render_override = (
            mw._visibility_version + 1,
            mw.render_stride,
            mw.render_skip_percent,
            state["rendered_indices"],
        )
    mw.roi_manager.apply_logic_filters()
    if not filters_recomputed and mw.visible_indices != state["visible_indices"]:
        raise SessionError("Restored filters do not reproduce the saved visible fibers")
    if mw.visible_indices and panel.streamlines_actor is None:
        raise SessionError("Could not build streamline actor")
    if mw._inversion_active:
        panel.streamlines_manager.update_invert_contour()
    mw.roi_manager.update_roi_visual_selection()
    if "odf" in sources:
        checkpoint(cancelled)
        odf = sources["odf"]
        mw.odf_sh_order = odf["order"]
        mw.odf_basis_type = odf["basis_type"]
        mw.odf_sphere = odf["sphere"]
        mw.odf_basis_matrix = odf["sphere_basis"]
        mw.odf_tunnel_sphere = odf["tunnel_sphere"]
        mw.odf_tunnel_basis = odf["tunnel_sphere_basis"]
        mw._odf_tunnel_indices = state["odf_tunnel_indices"]
        mw._odf_tunnel_source = (
            id(mw.odf_data),
            id(mw.tractogram_data),
            np.asarray(mw.odf_affine, dtype=np.float64).tobytes(),
        )
        mw._session_deferred_odf = (
            mw._odf_tunnel_indices is not None and not mw.odf_tunnel_is_visible
        )
        mw._session_deferred_odf_owner = deferred_odf_owner(mw)
        if mw._odf_tunnel_indices is not None and not mw._session_deferred_odf:
            amplitudes, affine = odf.pop("tunnel")
            _update_odf_tunnel_actor(mw, amplitudes, affine)
            if panel.odf_actor is not None:
                panel.odf_actor.SetVisibility(mw.odf_tunnel_is_visible)
    if views["regions"]:
        mw._session_deferred_regions = {}
        bounds = None
        for label, presentation in views["regions"].items():
            if mw.tractogram_data is not None and not (
                presentation["visible"] and presentation["attached"]
            ):
                mw._session_deferred_regions[label] = dict(presentation)
                continue
            progress(f"Building parcellation region: {label}")
            checkpoint(cancelled)
            region, bounds = _build_region_contour(mw, label, presentation, bounds)
            mw.parcellation_region_actors[label] = region
            region.SetVisibility(presentation["visible"])
            if presentation["attached"]:
                panel.scene.add(region)
        mw._parcellation_overlay_cached = True
        mw._parcellation_overlay_cache_key = (
            (mw.connectivity_manager._endpoint_cache_owner(), mw._visibility_version)
            if mw.tractogram_data is not None
            else None
        )
    radius = views["radius"]
    if radius is not None:
        panel._ensure_radius_actor_exists(radius["radius"], radius["center"])
        panel.radius_actor.SetVisibility(radius["visible"])
    for name, visible in views["crosshairs"].items():
        actor = getattr(panel, name, None)
        if actor is not None:
            actor.SetVisibility(visible)
    with signals_blocked(
        mw.skip_checkbox,
        mw.skip_spinbox,
        mw.brush_size_slider,
        mw.sphere_radius_spinbox,
    ):
        mw.skip_checkbox.setChecked(views["skip_checked"])
        mw.skip_spinbox.setValue(views["skip_value"])
        mw.skip_spinbox.setEnabled(views["skip_checked"])
        mw.brush_size_slider.setValue(mw.draw_brush_size)
        mw.sphere_radius_spinbox.setValue(views["sphere_radius"])
    panel.brush_size = mw.draw_brush_size
    mw.drawing_modes_manager.reset_all_drawing_modes()
    for field, method, action in (
        ("is_drawing_mode", "toggle_draw_mode", "draw_mode_action"),
        ("is_eraser_mode", "toggle_erase_mode", "erase_mode_action"),
        ("is_sphere_mode", "toggle_sphere_mode", "sphere_mode_action"),
        ("is_rectangle_mode", "toggle_rectangle_mode", "rectangle_mode_action"),
    ):
        if state[field]:
            getattr(mw.drawing_modes_manager, method)(True)
            with signals_blocked(getattr(mw, action)):
                getattr(mw, action).setChecked(True)
    checked_actions = {
        "geo_lines_action": not mw.render_as_tubes,
        "geo_tubes_action": mw.render_as_tubes,
        "color_default_action": mw.current_color_mode == ColorMode.DEFAULT,
        "color_orientation_action": mw.current_color_mode == ColorMode.ORIENTATION,
        "color_local_tangent_action": mw.current_color_mode == ColorMode.LOCAL_TANGENT,
        "color_scalar_action": mw.current_color_mode == ColorMode.SCALAR,
        "view_odf_tunnel_action": mw.odf_tunnel_is_visible,
        "view_parcellation_action": mw._parcellation_overlay_visible,
        "auto_fill_action": mw.auto_fill_voxels,
    }
    for name, checked in checked_actions.items():
        with signals_blocked(getattr(mw, name)):
            getattr(mw, name).setChecked(checked)
    mw.scalar_manager.update_scalar_range_widgets()
    mw._update_action_states()
    mw._update_bundle_info_display()
    mw._data_panel_update_pending = True
    mw._perform_data_panel_update()
    if getattr(mw, "_data_panel_debounce_timer", None) is not None:
        mw._data_panel_debounce_timer.stop()
    mw._data_panel_update_pending = False
    with signals_blocked(mw.data_tree_widget):
        for key, item in session_manager._tree_items(mw.data_tree_widget):
            if key == views["tree_current"]:
                mw.data_tree_widget.setCurrentItem(item, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
            if key in views["tree"]:
                expanded, selected = views["tree"][key]
                item.setExpanded(expanded)
                item.setSelected(selected)
    if restore_post_show:
        session_manager.restore_mesh_tree(mw, views)
    with signals_blocked(mw.opacity_slider, mw.sphere_radius_spinbox):
        mw.opacity_slider.setEnabled(views["opacity_control"][0])
        mw.opacity_slider.setValue(views["opacity_control"][1])
        mw.sphere_radius_spinbox.setValue(views["sphere_radius"])
    mw.current_drawing_roi = state["current_drawing_roi"]
    mw.restoreGeometry(QByteArray.fromHex(views["geometry"].encode("ascii")))
    mw.restoreState(QByteArray.fromHex(views["layout"].encode("ascii")))
    viewport = views.get("viewport")
    if viewport is not None:
        panel.set_viewport_layout(viewport["layout"])
        display = panel.slice_manager
        display.show_planes.update(viewport["planes"])
        display.show_crosshairs = viewport["crosshairs"]
        display.linear = viewport["linear"]
        display._linear_user_override = True
        if display.window_level is not None and viewport["window_level"] is not None:
            display.window_level = tuple(viewport["window_level"])
        display.apply_image_properties()
    splitters = mw.central_widget.findChildren(QSplitter)
    if viewport is None:
        splitters = [widget for widget in splitters if widget is not panel.top_splitter]
    for splitter, sizes in zip(splitters, views["splitters"]):
        splitter.setSizes(sizes)
    if restore_post_show:
        session_manager.restore_cameras(mw, views)
    for key in views.get("slice_contour_meshes", ()):
        panel.mesh_scene_manager.set_slice_contours(key, True)
    from ...session.surface_mapping import restore_recipe

    manager = mw.surface_mapping_manager
    for recipe in state.get("other_surface_mapping_recipes", ()):
        manager._activate_mesh(recipe["mesh_id"])
        restore_recipe(manager, recipe)
    recipe = state.get("surface_mapping_recipe")
    if recipe is not None:
        manager._activate_mesh(recipe["mesh_id"])
    restore_recipe(manager, recipe)
    checkpoint(cancelled)


def deferred_odf_owner(mw):
    return (
        id(mw.odf_data),
        id(mw.tractogram_data),
        np.asarray(mw.odf_affine, dtype=np.float64).tobytes(),
        getattr(mw, "_tractogram_data_version", 0),
    )


def materialize_session_odf(mw):
    """Restore the saved hidden tunnel, using its original streamline IDs."""
    if not getattr(mw, "_session_deferred_odf", False):
        return True
    try:
        if mw._session_deferred_odf_owner != deferred_odf_owner(mw):
            raise SessionError("ODF inputs changed; recreate the tunnel")
        from ... import odf_utils

        def operation(worker):
            lines = [mw.tractogram_data[int(i)] for i in mw._odf_tunnel_indices]
            checkpoint(lambda: worker.cancelled)
            result = odf_utils.build_tunnel_odf_amplitudes(
                mw.odf_data,
                lines,
                mw.odf_affine,
                mw.odf_tunnel_basis,
                dilation_iter=1,
            )
            checkpoint(lambda: worker.cancelled)
            return result

        amplitudes, affine = session_manager.SessionManager(mw)._run(
            "Restoring ODF tunnel...", operation, discard_result=lambda result: None
        )
        _update_odf_tunnel_actor(mw, amplitudes, affine)
        mw._session_deferred_odf = False
        return True
    except SessionCancelled:
        return False
    except Exception as error:
        logger.exception("Deferred ODF restore failed")
        session_manager.QMessageBox.critical(mw, "Session Error", str(error))
        return False


def materialize_session_regions(mw, labels):
    """Build requested saved meshes on the Qt thread; publish only on success."""
    pending = getattr(mw, "_session_deferred_regions", {})
    labels = [label for label in labels if label in pending]
    if not labels:
        return True
    if not mw.connectivity_manager.is_parcellation_overlay_cache_current():
        mw._session_deferred_regions = {}
        return False

    staged = {}
    bounds = None
    try:
        for label in labels:
            region, bounds = _build_region_contour(mw, label, pending[label], bounds)
            region.SetVisibility(True)
            staged[label] = region
        mw.parcellation_region_actors.update(staged)
        for label in labels:
            pending.pop(label)
        return True
    except Exception as error:
        logger.exception("Deferred parcellation restore failed")
        session_manager.QMessageBox.critical(mw, "Session Error", str(error))
        return False
