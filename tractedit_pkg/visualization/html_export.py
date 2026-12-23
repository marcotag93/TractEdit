"""Bounded, offline HTML export for TractEdit visualizations.

The exported scene is intended for visual sharing. Streamlines and ROI meshes
may be reduced to keep the single-file artifact safe for a web browser.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import logging
import os
from typing import TYPE_CHECKING, Any, Optional

import nibabel as nib
import numpy as np

from ..reference_grid import validate_volume_geometry
from ..streamline_maps import local_tangent_colors
from ..tractogram_arrays import DataArray, _PALETTES, active_array
from ..transactional_io import staged_output
from ..utils import ColorMode
from ._html_template import HTML_TEMPLATE

if TYPE_CHECKING:
    from ..main_window import MainWindow

logger = logging.getLogger(__name__)
MESH_EXCLUSION_NOTE = "Visible surface meshes are excluded from this HTML export."
POLYLINE_EXCLUSION_NOTE = "Polyline annotations are excluded from this HTML export."

DEFAULT_OPTIONS = {
    "max_streamlines": 2500,
    "streamline_step": 2,
    "max_streamline_points": 256,
    "image_quality": 85,
    "max_slice_size": 512,
    "max_volume_dim": 192,
    "max_volume_voxels": 4_500_000,
    "max_reslice_size": 256,
    "include_slices": True,
    "include_rois": False,
    "max_rois": 64,
    "max_roi_triangles": 20_000,
    "max_total_roi_triangles": 50_000,
    "max_roi_voxels": 4_000_000,
}


def export_to_html(
    main_window: "MainWindow",
    output_path: str,
    options: Optional[dict[str, Any]] = None,
) -> bool:
    """Export the current bounded visualization to one offline HTML file."""
    opts = {**DEFAULT_OPTIONS, **(options or {})}

    try:
        _validate_options(opts)
        data = _collect_visualization_data(main_window, opts)
        if not any(
            (data["streamlines"], data["slices"], data.get("volume"), data["rois"])
        ):
            logger.warning("No visible data to export.")
            return False

        with staged_output(output_path) as staged_path:
            with open(staged_path, "w", encoding="utf-8") as output_file:
                output_file.write(_generate_html(data, opts))
    except (OSError, ValueError, KeyError, AttributeError, RuntimeError) as error:
        logger.error("HTML export failed: %s", error, exc_info=True)
        return False

    logger.info("HTML export complete: %s", output_path)
    return True


def _validate_options(options: dict[str, Any]) -> None:
    for name in (
        "max_streamlines",
        "streamline_step",
        "max_streamline_points",
        "max_slice_size",
        "max_volume_dim",
        "max_volume_voxels",
        "max_reslice_size",
        "max_rois",
        "max_roi_triangles",
        "max_total_roi_triangles",
        "max_roi_voxels",
    ):
        value = options.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"HTML export option {name!r} must be a positive integer.")
    if options["max_streamline_points"] < 2:
        raise ValueError("HTML export requires at least two points per streamline.")
    if options["max_roi_voxels"] < 27:
        raise ValueError("HTML export requires a ROI voxel budget of at least 27.")


def _collect_visualization_data(
    main_window: "MainWindow", options: dict[str, Any]
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "streamlines": [],
        "streamline_colors": [],
        "slices": {},
        "slice_positions": {},
        "volume": None,
        "rois": [],
        "camera": None,
        "metadata": {},
    }

    visible_indices = getattr(main_window, "visible_indices", set())
    if (
        getattr(main_window, "tractogram_data", None) is not None
        and visible_indices
        and getattr(main_window, "bundle_is_visible", True)
    ):
        streamlines, colors = _subsample_streamlines(main_window, options)
        data["streamlines"] = streamlines
        data["streamline_colors"] = colors
        data["metadata"]["num_streamlines"] = len(streamlines)
        data["metadata"]["total_streamlines"] = len(visible_indices)
        data["metadata"].update(_streamline_display_metadata(main_window))

    if (
        options.get("include_slices", True)
        and getattr(main_window, "vtk_panel", None)
        and getattr(main_window, "image_is_visible", True)
    ):
        volume = _capture_anatomical_volume(main_window, options)
        if volume is not None:
            data["volume"] = volume
            anat_path = getattr(main_window, "anatomical_image_path", None)
            if isinstance(anat_path, (str, os.PathLike)) and str(anat_path):
                data["metadata"]["anatomy_name"] = os.path.basename(str(anat_path))

    roi_layers = getattr(main_window, "roi_layers", {})
    if options.get("include_rois", False) and roi_layers:
        data["rois"] = _collect_roi_data(main_window, options)
        data["metadata"]["num_rois"] = len(data["rois"])

    data["camera"] = _capture_camera(main_window)
    data["metadata"]["theme"] = _capture_theme(main_window)

    if any(
        layer["visible"] for layer in getattr(main_window, "mesh_layers", {}).values()
    ):
        data["metadata"]["surface_meshes_excluded"] = True
    if getattr(main_window, "standalone_polylines", None) or any(
        layer.get("polylines")
        for layer in getattr(main_window, "mesh_layers", {}).values()
    ):
        data["metadata"]["polyline_annotations_excluded"] = True

    return data


def _default_hue_palette() -> np.ndarray:
    """Return the 256-entry blue-to-red HSV palette matching VTK SetHueRange(0.667, 0)."""
    t = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    h6 = (0.667 * (1.0 - t)) * 6.0
    sector = np.floor(h6).astype(np.int64) % 6
    frac = h6 - np.floor(h6)
    rgb = np.zeros((256, 3), dtype=np.float64)
    for idx in range(6):
        mask = sector == idx
        if not np.any(mask):
            continue
        f = frac[mask]
        if idx == 0:
            rgb[mask] = np.column_stack((np.ones_like(f), f, np.zeros_like(f)))
        elif idx == 1:
            rgb[mask] = np.column_stack((1.0 - f, np.ones_like(f), np.zeros_like(f)))
        elif idx == 2:
            rgb[mask] = np.column_stack((np.zeros_like(f), np.ones_like(f), f))
        elif idx == 3:
            rgb[mask] = np.column_stack((np.zeros_like(f), 1.0 - f, np.ones_like(f)))
        elif idx == 4:
            rgb[mask] = np.column_stack((f, np.zeros_like(f), np.ones_like(f)))
        else:
            rgb[mask] = np.column_stack((np.ones_like(f), np.zeros_like(f), 1.0 - f))
    return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _resolve_scalar_context(
    main_window: "MainWindow",
) -> Optional[dict[str, Any]]:
    """Resolve active scalar source, palette, and display bounds without VTK."""
    if getattr(main_window, "current_color_mode", None) != ColorMode.SCALAR:
        return None
    active_scalar = getattr(main_window, "active_scalar_name", None)
    if not active_scalar:
        return None
    tractogram = getattr(main_window, "tractogram_data", None)
    field = active_array(main_window)
    scalar_seq = None
    is_per_streamline = False
    component = 0
    colormap = None
    title = str(active_scalar)

    if field is not None:
        scalar_seq = field
        is_per_streamline = field.association == "streamline"
        display = getattr(main_window, "scalar_display", None) or {}
        component = int(display.get("component", 0))
        colormap = display.get("colormap")
        title = f"{active_scalar} \u00b7 component {component + 1}"
    else:
        per_point = getattr(main_window, "scalar_data_per_point", None)
        if per_point and active_scalar in per_point:
            scalar_seq = per_point[active_scalar]
        elif (
            tractogram is not None
            and hasattr(tractogram, "data_per_vertex")
            and active_scalar in tractogram.data_per_vertex
        ):
            scalar_seq = tractogram.data_per_vertex[active_scalar]
        elif (
            tractogram is not None
            and hasattr(tractogram, "data_per_streamline")
            and active_scalar in tractogram.data_per_streamline
        ):
            scalar_seq = tractogram.data_per_streamline[active_scalar]
            is_per_streamline = True

    if scalar_seq is None:
        return None

    vmin = float(getattr(main_window, "scalar_min_val", 0.0))
    vmax = float(getattr(main_window, "scalar_max_val", 1.0))
    if not (np.isfinite(vmin) and np.isfinite(vmax)):
        vmin, vmax = 0.0, 1.0
    if vmin == vmax:
        vmin, vmax = vmin - 0.5, vmax + 0.5
    elif vmin > vmax:
        vmin, vmax = vmax, vmin

    if colormap in _PALETTES:
        palette = np.frombuffer(_PALETTES[colormap], dtype=np.uint8).reshape(256, 3)
    else:
        palette = _default_hue_palette()

    return {
        "seq": scalar_seq,
        "is_per_streamline": is_per_streamline,
        "component": component,
        "vmin": vmin,
        "vmax": vmax,
        "palette": palette,
        "title": title,
    }


def _map_scalars_to_rgb(
    values: np.ndarray, vmin: float, vmax: float, palette: np.ndarray
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = np.isfinite(arr)
    span = max(vmax - vmin, 1e-12)
    norm = np.clip((np.where(finite, arr, vmin) - vmin) / span, 0.0, 1.0)
    idx = np.rint(norm * 255.0).astype(np.int64)
    colors = palette[idx].copy()
    if not finite.all():
        colors[~finite] = (128, 128, 128)
    return colors


def _streamline_display_metadata(main_window: "MainWindow") -> dict[str, Any]:
    meta: dict[str, Any] = {}
    bundle_path = getattr(main_window, "original_trk_path", None)
    if isinstance(bundle_path, (str, os.PathLike)) and str(bundle_path):
        meta["bundle_name"] = os.path.basename(str(bundle_path))

    raw_opacity = getattr(main_window, "bundle_opacity", 1.0)
    if (
        isinstance(raw_opacity, (int, float))
        and not isinstance(raw_opacity, bool)
        and np.isfinite(raw_opacity)
    ):
        meta["bundle_opacity"] = float(np.clip(raw_opacity, 0.0, 1.0))
    else:
        meta["bundle_opacity"] = 1.0

    mode = getattr(main_window, "current_color_mode", ColorMode.ORIENTATION)
    if mode == ColorMode.LOCAL_TANGENT:
        meta["color_mode"] = "local_tangent"
        meta["color_mode_label"] = "Local Orientation (DEC)"
    elif mode == ColorMode.SCALAR:
        ctx = _resolve_scalar_context(main_window)
        if ctx is not None:
            meta["color_mode"] = "scalar"
            meta["color_mode_label"] = f"Scalar \u00b7 {ctx['title']}"
            pal = ctx["palette"]
            stop_idx = np.linspace(0, 255, 9, dtype=np.int64)
            meta["scalar_legend"] = {
                "title": ctx["title"],
                "vmin": ctx["vmin"],
                "vmax": ctx["vmax"],
                "stops": [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in pal[stop_idx]],
            }
        else:
            meta["color_mode"] = "orientation"
            meta["color_mode_label"] = "Orientation (Endpoints)"
    elif mode == ColorMode.DEFAULT:
        meta["color_mode"] = "default"
        meta["color_mode_label"] = "Greyscale"
    else:
        meta["color_mode"] = "orientation"
        meta["color_mode_label"] = "Orientation (Endpoints)"

    tractogram = getattr(main_window, "tractogram_data", None)
    if tractogram is not None:
        lengths = getattr(tractogram, "_lengths", None)
        vertices = (
            int(lengths.sum(dtype=np.int64))
            if lengths is not None
            else sum(len(line) for line in tractogram)
        )
        ext = str(getattr(main_window, "original_file_extension", "") or "").lower()
        if not ext and isinstance(bundle_path, (str, os.PathLike)):
            ext = os.path.splitext(str(bundle_path))[1].lower()
        coords = (
            "RAS (mm), assumed; source convention unverified"
            if ext in (".vtk", ".vtp")
            else "RAS (mm)"
        )
        meta["bundle_info"] = {
            "source_streamlines": len(tractogram),
            "visible_streamlines": len(getattr(main_window, "visible_indices", ())),
            "vertices": vertices,
            "coordinates": coords,
        }
    return meta


def _subsample_streamlines(
    main_window: "MainWindow", options: dict[str, Any]
) -> tuple[list[list[list[float]]], list[Any]]:
    """Return a deterministic, endpoint-preserving bounded subset."""
    max_streamlines = options.get("max_streamlines", 2500)
    point_step = options.get("streamline_step", 2)
    max_points = options.get("max_streamline_points", 256)
    visible_indices = sorted(main_window.visible_indices)

    if len(visible_indices) > max_streamlines:
        positions = np.linspace(
            0, len(visible_indices) - 1, max_streamlines, dtype=np.int64
        )
        selected_indices = [visible_indices[position] for position in positions]
    else:
        selected_indices = visible_indices

    color_mode = getattr(main_window, "current_color_mode", ColorMode.ORIENTATION)
    scalar_ctx = _resolve_scalar_context(main_window) if color_mode == ColorMode.SCALAR else None

    streamlines: list[list[list[float]]] = []
    colors: list[Any] = []
    for index in selected_indices:
        original = np.asarray(main_window.tractogram_data[index])
        if original.ndim != 2 or original.shape[1] != 3 or len(original) < 2:
            continue

        point_indices = np.arange(0, len(original), point_step, dtype=np.int64)
        if point_indices[-1] != len(original) - 1:
            point_indices = np.append(point_indices, len(original) - 1)
        if len(point_indices) > max_points:
            keep = np.linspace(0, len(point_indices) - 1, max_points, dtype=np.int64)
            point_indices = point_indices[keep]
        streamline = original[point_indices]
        streamlines.append(streamline.tolist())

        if color_mode == ColorMode.DEFAULT:
            colors.append([204, 204, 204])
        elif color_mode == ColorMode.LOCAL_TANGENT:
            offsets = np.array([0, len(original)], dtype=np.int64)
            vert_rgb = local_tangent_colors(
                np.asarray(original, dtype=np.float32), offsets
            )
            colors.append(vert_rgb[point_indices].astype(int).tolist())
        elif scalar_ctx is not None:
            try:
                seq = scalar_ctx["seq"]
                comp = scalar_ctx["component"]
                if isinstance(seq, DataArray):
                    vals = seq.gather([index], comp)
                else:
                    vals = np.asarray(seq[index])
                    if not scalar_ctx["is_per_streamline"] and vals.ndim > 1:
                        vals = vals.reshape(len(vals), -1)[:, 0]
                if scalar_ctx["is_per_streamline"]:
                    rgb = _map_scalars_to_rgb(
                        np.asarray(vals).reshape(-1)[:1],
                        scalar_ctx["vmin"],
                        scalar_ctx["vmax"],
                        scalar_ctx["palette"],
                    )
                    colors.append(rgb[0].astype(int).tolist())
                else:
                    vals_1d = np.asarray(vals).reshape(-1)
                    rgb = _map_scalars_to_rgb(
                        vals_1d[point_indices],
                        scalar_ctx["vmin"],
                        scalar_ctx["vmax"],
                        scalar_ctx["palette"],
                    )
                    colors.append(rgb.astype(int).tolist())
            except (IndexError, ValueError, TypeError):
                colors.append([128, 128, 128])
        else:
            direction = np.abs(original[-1] - original[0]).astype(np.float64)
            norm = np.linalg.norm(direction)
            if np.isfinite(norm) and norm > 0:
                direction /= norm
                colors.append(np.rint(direction * 255).astype(int).tolist())
            else:
                colors.append([200, 200, 200])

    return streamlines, colors


def _capture_theme(main_window: "MainWindow") -> str:
    theme_mgr = getattr(main_window, "theme_manager", None)
    is_dark_fn = getattr(theme_mgr, "is_dark_theme", None)
    if callable(is_dark_fn):
        try:
            return "dark" if bool(is_dark_fn()) else "light"
        except Exception:
            return "dark"
    return "dark"


def _capture_camera(main_window: "MainWindow") -> Optional[dict[str, Any]]:
    """Capture the live 3D VTK camera only when exported scene actors exist."""
    panel = getattr(main_window, "vtk_panel", None)
    if panel is None:
        return None
    has_live_exported_actor = (
        getattr(panel, "streamlines_actor", None) is not None
        or getattr(panel, "axial_slice_actor", None) is not None
    )
    if not has_live_exported_actor:
        return None
    scene = getattr(panel, "scene", None)
    get_cam = getattr(scene, "GetActiveCamera", None)
    if not callable(get_cam):
        return None
    cam = get_cam()
    if cam is None:
        return None
    try:
        pos = np.asarray(cam.GetPosition(), dtype=np.float64)
        fp = np.asarray(cam.GetFocalPoint(), dtype=np.float64)
        up = np.asarray(cam.GetViewUp(), dtype=np.float64)
        view_angle = float(cam.GetViewAngle())
        parallel = bool(cam.GetParallelProjection())
        parallel_scale = float(cam.GetParallelScale())
    except (AttributeError, TypeError, ValueError):
        return None
    if (
        pos.shape != (3,)
        or fp.shape != (3,)
        or up.shape != (3,)
        or not (np.all(np.isfinite(pos)) and np.all(np.isfinite(fp)) and np.all(np.isfinite(up)))
        or not np.isfinite(view_angle)
        or not np.isfinite(parallel_scale)
    ):
        return None
    dist = float(np.linalg.norm(pos - fp))
    up_norm = float(np.linalg.norm(up))
    if dist <= 1e-6 or up_norm <= 1e-6:
        return None
    return {
        "position": pos.tolist(),
        "focal_point": fp.tolist(),
        "view_up": (up / up_norm).tolist(),
        "view_angle": view_angle,
        "parallel_projection": parallel,
        "parallel_scale": parallel_scale,
    }


def _bounded_volume_shape(
    src_shape: tuple[int, int, int], max_dim: int, max_voxels: int
) -> tuple[int, int, int]:
    scale = min(1.0, float(max_dim) / float(max(src_shape)))
    target = tuple(max(1, min(d, int(round(d * scale)))) for d in src_shape)
    total = target[0] * target[1] * target[2]
    if total > max_voxels:
        scale *= (float(max_voxels) / float(total)) ** (1.0 / 3.0)
        target = tuple(max(1, min(d, int(round(d * scale)))) for d in src_shape)
        while target[0] * target[1] * target[2] > max_voxels:
            largest = int(np.argmax(target))
            if target[largest] <= 1:
                break
            mutable = list(target)
            mutable[largest] -= 1
            target = (mutable[0], mutable[1], mutable[2])
    return target


def _capture_anatomical_volume(
    main_window: "MainWindow", options: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """Pack a bounded, affine-exact anatomical volume for 3D and 2D browser slicing."""
    image_data = getattr(main_window, "anatomical_image_data", None)
    affine = getattr(main_window, "anatomical_image_affine", None)
    if image_data is None or affine is None:
        return None
    validate_volume_geometry(image_data, affine, "Anatomical image", allow_rgb=True)

    from ..image_volume import compute_scalar_intensity_ranges, rgb_display_values
    from . import coordinates

    affine_f64 = np.asarray(affine, dtype=np.float64)
    src_shape = (int(image_data.shape[0]), int(image_data.shape[1]), int(image_data.shape[2]))
    max_dim = int(options.get("max_volume_dim", DEFAULT_OPTIONS["max_volume_dim"]))
    max_voxels = int(options.get("max_volume_voxels", DEFAULT_OPTIONS["max_volume_voxels"]))
    max_reslice = int(options.get("max_reslice_size", DEFAULT_OPTIONS["max_reslice_size"]))
    target_shape = _bounded_volume_shape(src_shape, max_dim, max_voxels)

    ratios = np.array(
        [src_shape[i] / target_shape[i] for i in range(3)], dtype=np.float64
    )
    sub_to_src = np.eye(4, dtype=np.float64)
    sub_to_src[0, 0], sub_to_src[1, 1], sub_to_src[2, 2] = ratios
    sub_to_src[:3, 3] = 0.5 * (ratios - 1.0)
    export_affine = affine_f64 @ sub_to_src
    inv_export_affine = np.linalg.inv(export_affine)

    panel = getattr(main_window, "vtk_panel", None)
    slice_mgr = getattr(panel, "slice_manager", None)

    is_rgb = image_data.ndim == 4 and image_data.shape[-1] == 3
    wl_u8: Optional[list[float]] = None
    auto_wl_u8: Optional[list[float]] = None
    enc_range: Optional[list[float]] = None
    intensity_range: Optional[list[float]] = None

    if is_rgb:
        rgb_src = rgb_display_values(image_data)
        if target_shape != src_shape:
            from scipy.ndimage import zoom

            factors = tuple(target_shape[i] / src_shape[i] for i in range(3))
            channels = [
                np.rint(
                    np.clip(
                        zoom(
                            rgb_src[..., ch].astype(np.float32),
                            factors,
                            order=1,
                            mode="nearest",
                            grid_mode=True,
                            prefilter=False,
                        ),
                        0.0,
                        255.0,
                    )
                ).astype(np.uint8)
                for ch in range(3)
            ]
            vol_u8 = np.ascontiguousarray(np.stack(channels, axis=-1), dtype=np.uint8)
        else:
            vol_u8 = np.ascontiguousarray(rgb_src, dtype=np.uint8)
        channels_count = 3
    else:
        ranges = getattr(slice_mgr, "intensity_ranges", None) or {}
        if "Auto" in ranges and "Min/Max" in ranges:
            auto_range = tuple(float(v) for v in ranges["Auto"])
            full_range = tuple(float(v) for v in ranges["Min/Max"])
        else:
            auto_range, full_range = compute_scalar_intensity_ranges(image_data)
        auto_lo, auto_hi = auto_range
        full_lo, full_hi = full_range

        active_wl = getattr(slice_mgr, "window_level", None)
        if (
            active_wl is not None
            and len(active_wl) == 2
            and np.isfinite(active_wl[0])
            and np.isfinite(active_wl[1])
            and float(active_wl[0]) > 0.0
        ):
            w_val, l_val = float(active_wl[0]), float(active_wl[1])
        else:
            w_val = max(auto_hi - auto_lo, 1e-6)
            l_val = 0.5 * (auto_hi + auto_lo)

        wl_lo, wl_hi = l_val - 0.5 * w_val, l_val + 0.5 * w_val
        base_lo = min(auto_lo, wl_lo)
        base_hi = max(auto_hi, wl_hi)
        margin = 0.1 * max(base_hi - base_lo, 1e-6)
        enc_lo = max(full_lo, base_lo - margin) if full_lo < base_lo else base_lo
        enc_hi = min(full_hi, base_hi + margin) if full_hi > base_hi else base_hi
        if not np.isfinite(enc_lo) or not np.isfinite(enc_hi) or enc_hi <= enc_lo:
            enc_lo, enc_hi = base_lo, base_lo + max(base_hi - base_lo, 1.0)
        span = enc_hi - enc_lo

        if target_shape != src_shape:
            from scipy.ndimage import zoom

            src_f32 = np.asarray(image_data, dtype=np.float32)
            if not np.isfinite(src_f32).all():
                src_f32 = np.where(np.isfinite(src_f32), src_f32, float(enc_lo))
            factors = tuple(target_shape[i] / src_shape[i] for i in range(3))
            resampled = zoom(
                src_f32,
                factors,
                order=1,
                mode="nearest",
                grid_mode=True,
                prefilter=False,
            )
            scaled = np.clip((resampled - enc_lo) / span, 0.0, 1.0)
            vol_u8 = np.ascontiguousarray(np.rint(scaled * 255.0), dtype=np.uint8)
        else:
            src_f32 = np.asarray(image_data, dtype=np.float32)
            finite = np.isfinite(src_f32)
            scaled = np.where(
                finite, np.clip((src_f32 - enc_lo) / span, 0.0, 1.0), 0.0
            )
            vol_u8 = np.ascontiguousarray(np.rint(scaled * 255.0), dtype=np.uint8)

        wl_u8 = [float(w_val / span * 255.0), float((l_val - enc_lo) / span * 255.0)]
        auto_w = max(auto_hi - auto_lo, 1e-6)
        auto_l = 0.5 * (auto_hi + auto_lo)
        auto_wl_u8 = [
            float(auto_w / span * 255.0),
            float((auto_l - enc_lo) / span * 255.0),
        ]
        enc_range = [float(enc_lo), float(enc_hi)]
        intensity_range = [float(full_lo), float(full_hi)]
        channels_count = 1

    current = getattr(panel, "current_slice_indices", None) or {}
    src_idx = []
    for i, axis in enumerate(("x", "y", "z")):
        raw_val = current.get(axis)
        idx_val = src_shape[i] // 2 if raw_val is None else int(raw_val)
        src_idx.append(int(np.clip(idx_val, 0, src_shape[i] - 1)))

    is_oblique = not coordinates.is_axis_aligned_affine(affine_f64)
    reslice_active = bool(
        slice_mgr is not None
        and callable(getattr(slice_mgr, "is_reslice_active", None))
        and slice_mgr.is_reslice_active()
    )
    slice_mode = "world_ras" if (is_oblique and reslice_active) else "native_voxel"

    if (
        reslice_active
        and getattr(slice_mgr, "current_ras_point", None) is not None
    ):
        ras_point = np.asarray(slice_mgr.current_ras_point, dtype=np.float64)
    else:
        ras_point = coordinates.voxel_to_world(src_idx, affine_f64)

    export_vox_float = coordinates.world_to_voxel(ras_point.tolist(), inv_export_affine)
    export_vox = [
        int(np.clip(int(round(float(export_vox_float[i]))), 0, target_shape[i] - 1))
        for i in range(3)
    ]

    ras_min, ras_max = coordinates.volume_ras_bounds(
        target_shape, export_affine, half_voxel=True
    )
    ras_steps = coordinates.world_ras_step_sizes(export_affine)

    if slice_mgr is not None and hasattr(slice_mgr, "linear"):
        linear = bool(slice_mgr.linear)
    else:
        linear = bool(slice_mode == "world_ras")

    raw_planes = getattr(slice_mgr, "show_planes", None) or {}
    show_planes = {
        name: bool(raw_planes.get(name, True))
        for name in ("axial", "coronal", "sagittal")
    }
    show_crosshairs = bool(getattr(slice_mgr, "show_crosshairs", True))
    raw_opacity = getattr(main_window, "image_opacity", 1.0)
    opacity = (
        float(np.clip(raw_opacity, 0.0, 1.0))
        if isinstance(raw_opacity, (int, float))
        and not isinstance(raw_opacity, bool)
        and np.isfinite(raw_opacity)
        else 1.0
    )

    compressed = gzip.compress(vol_u8.tobytes(), compresslevel=6)
    encoded = base64.b64encode(compressed).decode("ascii")

    ref_grid = getattr(main_window, "anatomical_reference_grid", None)
    spatial_unit = "mm"
    if ref_grid is not None and getattr(ref_grid, "xyzt_units", None):
        unit = ref_grid.xyzt_units[0]
        if unit and unit != "unknown":
            spatial_unit = str(unit)
    voxel_sizes = [float(v) for v in nib.affines.voxel_sizes(affine_f64)]
    axcodes = "".join(nib.aff2axcodes(affine_f64))
    obliquity_deg = 0.0
    if is_oblique:
        linear_3x3 = affine_f64[:3, :3]
        col_norms = np.linalg.norm(linear_3x3, axis=0)
        if np.all(np.isfinite(col_norms)) and np.all(col_norms > 0.0):
            cosines = np.clip(np.abs(linear_3x3 / col_norms).max(axis=0), 0.0, 1.0)
            obliquity_deg = float(np.degrees(np.arccos(cosines)).max())
    src_ras_lo, src_ras_hi = coordinates.volume_ras_bounds(
        src_shape, affine_f64, half_voxel=False
    )
    anat_info: dict[str, Any] = {
        "voxel_size": voxel_sizes,
        "spatial_unit": spatial_unit,
        "dtype": str(image_data.dtype),
        "axcodes": axcodes,
        "obliquity_deg": obliquity_deg,
        "source_ras_bounds": [src_ras_lo.tolist(), src_ras_hi.tolist()],
        "intensity_range": intensity_range,
    }
    mmap_image = getattr(main_window, "anatomical_mmap_image", None)
    if mmap_image is not None and len(getattr(mmap_image, "source_shape", ())) == 4:
        vol_count = int(mmap_image.source_shape[3])
        anat_info["volume_desc"] = (
            f"{vol_count} (RGB)"
            if getattr(mmap_image, "rgb", False)
            else f"{vol_count} (active: {int(getattr(mmap_image, 'volume_index', 0)) + 1})"
        )

    return {
        "shape": list(target_shape),
        "source_shape": list(src_shape),
        "channels": channels_count,
        "affine": export_affine.tolist(),
        "inv_affine": inv_export_affine.tolist(),
        "is_oblique": is_oblique,
        "slice_mode": slice_mode,
        "linear": linear,
        "voxel_index": export_vox,
        "ras_point": ras_point.tolist(),
        "ras_bounds": [ras_min.tolist(), ras_max.tolist()],
        "ras_steps": ras_steps.tolist(),
        "window_level": wl_u8,
        "auto_wl_u8": auto_wl_u8,
        "enc_range": enc_range,
        "show_planes": show_planes,
        "show_crosshairs": show_crosshairs,
        "opacity": opacity,
        "max_reslice_size": max_reslice,
        "info": anat_info,
        "data_gzip_b64": encoded,
    }


def _slice_plane_corners(
    affine: np.ndarray,
    shape: tuple[int, int, int],
    axis: int,
    index: int,
) -> list[list[float]]:
    lower = np.full(3, -0.5, dtype=np.float64)
    upper = np.asarray(shape, dtype=np.float64) - 0.5
    if axis == 2:
        voxels = np.array(
            [
                [lower[0], lower[1], index],
                [upper[0], lower[1], index],
                [upper[0], upper[1], index],
                [lower[0], upper[1], index],
            ]
        )
    elif axis == 1:
        voxels = np.array(
            [
                [lower[0], index, lower[2]],
                [upper[0], index, lower[2]],
                [upper[0], index, upper[2]],
                [lower[0], index, upper[2]],
            ]
        )
    else:
        voxels = np.array(
            [
                [index, lower[1], lower[2]],
                [index, upper[1], lower[2]],
                [index, upper[1], upper[2]],
                [index, lower[1], upper[2]],
            ]
        )
    return nib.affines.apply_affine(affine, voxels).tolist()


def _slice_to_data_url(
    slice_data: np.ndarray,
    image_quality: int,
    max_size: int,
    window_range: Optional[tuple[float, float]] = None,
) -> str:
    from PIL import Image

    array = np.asarray(slice_data, dtype=np.float32)
    row_step = max(1, int(np.ceil(array.shape[0] / max_size)))
    column_step = max(1, int(np.ceil(array.shape[1] / max_size)))
    array = array[::row_step, ::column_step]
    if array.ndim == 3 and array.shape[-1] == 3:
        array = np.where(np.isfinite(array), array, 0.0)
        pixels = np.rint(np.clip(array, 0, 255)).astype(np.uint8)
    else:
        finite = np.isfinite(array)
        if window_range is not None and window_range[1] > window_range[0]:
            lower, upper = float(window_range[0]), float(window_range[1])
            scaled = np.clip((array - lower) / (upper - lower), 0.0, 1.0)
        elif finite.any():
            values = array[finite]
            lower, upper = np.percentile(values, (1.0, 99.0))
            if upper <= lower:
                lower = float(values.min())
                upper = float(values.max())
            if upper > lower:
                scaled = np.clip((array - lower) / (upper - lower), 0.0, 1.0)
            else:
                scaled = np.zeros_like(array)
        else:
            scaled = np.zeros_like(array)
        scaled[~finite] = 0.0
        pixels = np.rint(scaled * 255).astype(np.uint8)

    buffer = io.BytesIO()
    Image.fromarray(pixels).save(
        buffer,
        format="JPEG",
        quality=int(np.clip(image_quality, 1, 100)),
    )
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _reslice_world_ras_plane(
    image_data: np.ndarray,
    inv_affine: np.ndarray,
    ras_min: np.ndarray,
    ras_max: np.ndarray,
    steps: np.ndarray,
    ras_point: np.ndarray,
    axis: int,
    u_axis: int,
    v_axis: int,
    max_size: int,
    order: int,
) -> tuple[np.ndarray, list[list[float]]]:
    """Resample one orthogonal world-RAS plane and return (image, quad_corners)."""
    from scipy.ndimage import map_coordinates

    span_u = max(float(ras_max[u_axis] - ras_min[u_axis]), 1e-6)
    span_v = max(float(ras_max[v_axis] - ras_min[v_axis]), 1e-6)
    nu = max(1, min(max_size, int(np.ceil(span_u / float(steps[u_axis])))))
    nv = max(1, min(max_size, int(np.ceil(span_v / float(steps[v_axis])))))
    us = float(ras_min[u_axis]) + (np.arange(nu, dtype=np.float64) + 0.5) * (span_u / nu)
    vs = float(ras_min[v_axis]) + (np.arange(nv, dtype=np.float64) + 0.5) * (span_v / nv)
    vv, uu = np.meshgrid(vs, us, indexing="ij")

    world = np.empty((nv * nu, 3), dtype=np.float64)
    world[:, u_axis] = uu.ravel()
    world[:, v_axis] = vv.ravel()
    world[:, axis] = float(ras_point[axis])
    vox = (world @ inv_affine[:3, :3].T + inv_affine[:3, 3]).T

    if image_data.ndim == 4:
        channels = [
            map_coordinates(
                np.asarray(image_data[..., ch], dtype=np.float32)
                if order
                else image_data[..., ch],
                vox,
                order=order,
                mode="constant",
                cval=0.0,
            ).reshape(nv, nu)
            for ch in range(image_data.shape[-1])
        ]
        plane = np.stack(channels, axis=-1)
    else:
        src = np.asarray(image_data, dtype=np.float32) if order else image_data
        plane = map_coordinates(
            src, vox, order=order, mode="constant", cval=0.0
        ).reshape(nv, nu)

    corners = []
    for u_val, v_val in (
        (ras_min[u_axis], ras_min[v_axis]),
        (ras_max[u_axis], ras_min[v_axis]),
        (ras_max[u_axis], ras_max[v_axis]),
        (ras_min[u_axis], ras_max[v_axis]),
    ):
        pt = [0.0, 0.0, 0.0]
        pt[u_axis] = float(u_val)
        pt[v_axis] = float(v_val)
        pt[axis] = float(ras_point[axis])
        corners.append(pt)
    return plane, corners


def _capture_slice_images(
    main_window: "MainWindow", options: dict[str, Any]
) -> tuple[dict[str, str], dict[str, Any]]:
    """Encode current anatomical planes without mutating or rendering the GUI."""
    image_data = getattr(main_window, "anatomical_image_data", None)
    affine = getattr(main_window, "anatomical_image_affine", None)
    if image_data is None or affine is None:
        return {}, {}
    validate_volume_geometry(image_data, affine, "Anatomical image", allow_rgb=True)
    if image_data.ndim == 4:
        from ..image_volume import rgb_display_values

        image_data = rgb_display_values(image_data)

    shape = tuple(int(value) for value in image_data.shape[:3])
    current = getattr(main_window.vtk_panel, "current_slice_indices", {})
    indices = {
        "sagittal": int(current.get("x", shape[0] // 2)),
        "coronal": int(current.get("y", shape[1] // 2)),
        "axial": int(current.get("z", shape[2] // 2)),
    }
    indices["sagittal"] = int(np.clip(indices["sagittal"], 0, shape[0] - 1))
    indices["coronal"] = int(np.clip(indices["coronal"], 0, shape[1] - 1))
    indices["axial"] = int(np.clip(indices["axial"], 0, shape[2] - 1))

    slice_mgr = getattr(getattr(main_window, "vtk_panel", None), "slice_manager", None)
    window_range: Optional[tuple[float, float]] = None
    active_wl = getattr(slice_mgr, "window_level", None)
    if (
        active_wl is not None
        and len(active_wl) == 2
        and np.isfinite(active_wl[0])
        and np.isfinite(active_wl[1])
        and float(active_wl[0]) > 0.0
    ):
        w_val, l_val = float(active_wl[0]), float(active_wl[1])
        window_range = (l_val - 0.5 * w_val, l_val + 0.5 * w_val)
    if (
        slice_mgr is not None
        and callable(getattr(slice_mgr, "is_reslice_active", None))
        and slice_mgr.is_reslice_active()
        and getattr(slice_mgr, "current_ras_point", None) is not None
    ):
        from . import coordinates

        affine_f64 = np.asarray(affine, dtype=np.float64)
        inv_affine = np.linalg.inv(affine_f64)
        ras_min, ras_max = coordinates.volume_ras_bounds(
            shape, affine_f64, half_voxel=True
        )
        steps = coordinates.world_ras_step_sizes(affine_f64)
        ras_point = np.asarray(slice_mgr.current_ras_point, dtype=np.float64)
        order = 1 if getattr(slice_mgr, "linear", False) else 0
        max_size = options.get("max_slice_size", 512)
        quality = options.get("image_quality", 85)
        slices: dict[str, str] = {}
        positions: dict[str, Any] = {}
        for name, axis, u_axis, v_axis in (
            ("axial", 2, 0, 1),
            ("coronal", 1, 0, 2),
            ("sagittal", 0, 1, 2),
        ):
            plane, corners = _reslice_world_ras_plane(
                image_data,
                inv_affine,
                ras_min,
                ras_max,
                steps,
                ras_point,
                axis,
                u_axis,
                v_axis,
                max_size,
                order,
            )
            slices[name] = _slice_to_data_url(
                plane, quality, max_size, window_range=window_range
            )
            positions[name] = {
                "corners": corners,
                "index": indices[name],
                "ras_coord": float(ras_point[axis]),
            }
        return slices, positions

    planes = {
        "axial": np.asarray(image_data[:, :, indices["axial"]]).swapaxes(0, 1),
        "coronal": np.asarray(image_data[:, indices["coronal"], :]).swapaxes(0, 1),
        "sagittal": np.asarray(image_data[indices["sagittal"], :, :]).swapaxes(0, 1),
    }
    axes = {"axial": 2, "coronal": 1, "sagittal": 0}
    slices = {
        name: _slice_to_data_url(
            plane,
            options.get("image_quality", 85),
            options.get("max_slice_size", 512),
            window_range=window_range,
        )
        for name, plane in planes.items()
    }
    positions = {
        name: {
            "corners": _slice_plane_corners(
                np.asarray(affine, dtype=np.float64),
                shape,
                axes[name],
                indices[name],
            ),
            "index": indices[name],
        }
        for name in planes
    }
    return slices, positions


def _foreground_bounds(
    data: np.ndarray,
    block_bytes: int = 4 * 1024 * 1024,
) -> tuple[np.ndarray, np.ndarray] | None:
    lower = np.asarray(data.shape, dtype=np.int64)
    upper = np.full(3, -1, dtype=np.int64)
    plane_voxels = max(1, int(data.shape[1]) * int(data.shape[2]))
    block_width = max(1, block_bytes // plane_voxels)
    for start in range(0, data.shape[0], block_width):
        stop = min(start + block_width, data.shape[0])
        foreground = np.asarray(data[start:stop]) > 0
        occupied = (
            np.flatnonzero(np.any(foreground, axis=(1, 2))),
            np.flatnonzero(np.any(foreground, axis=(0, 2))),
            np.flatnonzero(np.any(foreground, axis=(0, 1))),
        )
        if occupied[0].size:
            lower[0] = min(lower[0], start + occupied[0][0])
            upper[0] = max(upper[0], start + occupied[0][-1])
        for axis in (1, 2):
            if occupied[axis].size:
                lower[axis] = min(lower[axis], occupied[axis][0])
                upper[axis] = max(upper[axis], occupied[axis][-1])
    if np.any(upper < lower):
        return None
    return lower, upper + 1


def _bounded_roi_mask(
    data: np.ndarray,
    max_voxels: int,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    if max_voxels < 27:
        raise ValueError("A padded ROI surface requires at least 27 voxels.")
    bounds = _foreground_bounds(data)
    if bounds is None:
        return None
    lower, upper = bounds
    shape = upper - lower
    step = 1
    while np.prod((shape + step - 1) // step + 2) > max_voxels:
        step += 1
    coarse_shape = (shape + step - 1) // step
    mask = np.zeros(tuple(coarse_shape + 2), dtype=np.uint8)

    # Source tiles bound temporary predicates and index arrays. Every positive
    # voxel marks its containing coarse cell, regardless of stride residue.
    tile_budget = 100_000
    tile_z = min(int(shape[2]), tile_budget)
    tile_y = min(int(shape[1]), max(1, tile_budget // tile_z))
    tile_x = min(int(shape[0]), max(1, tile_budget // (tile_y * tile_z)))
    for x in range(int(lower[0]), int(upper[0]), tile_x):
        for y in range(int(lower[1]), int(upper[1]), tile_y):
            for z in range(int(lower[2]), int(upper[2]), tile_z):
                source = data[
                    x : min(x + tile_x, int(upper[0])),
                    y : min(y + tile_y, int(upper[1])),
                    z : min(z + tile_z, int(upper[2])),
                ]
                occupied = np.nonzero(np.asarray(source) > 0)
                if occupied[0].size:
                    mask[
                        (occupied[0] + x - lower[0]) // step + 1,
                        (occupied[1] + y - lower[1]) // step + 1,
                        (occupied[2] + z - lower[2]) // step + 1,
                    ] = 1
    voxel_to_source = np.eye(4)
    voxel_to_source[:3, :3] *= step
    voxel_to_source[:3, 3] = lower - (step + 1) / 2
    return mask, voxel_to_source, step


def _polydata_triangles(polydata: Any) -> tuple[np.ndarray, np.ndarray]:
    from vtk.util.numpy_support import vtk_to_numpy

    if polydata.GetNumberOfPoints() == 0 or polydata.GetNumberOfPolys() == 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
    points = vtk_to_numpy(polydata.GetPoints().GetData())
    polygons = polydata.GetPolys()
    connectivity = vtk_to_numpy(polygons.GetConnectivityArray())
    offsets = vtk_to_numpy(polygons.GetOffsetsArray())
    lengths = np.diff(offsets)
    if len(lengths) and not np.all(lengths == 3):
        raise ValueError("ROI surface contains non-triangular cells.")
    return points, connectivity.reshape(-1, 3)


def _build_roi_mesh(
    roi_data: np.ndarray,
    affine: np.ndarray,
    max_triangles: int,
    max_voxels: int,
) -> dict[str, Any] | None:
    """Build a bounded surface mesh from the physical ROI voxel support."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk

    crop = _bounded_roi_mask(np.asarray(roi_data), max_voxels)
    if crop is None:
        return None
    mask, voxel_to_source, voxel_stride = crop

    image = vtk.vtkImageData()
    image.SetDimensions(*mask.shape)
    scalars = numpy_to_vtk(
        np.ascontiguousarray(mask, dtype=np.uint8).ravel(order="F"),
        deep=True,
    )
    image.GetPointData().SetScalars(scalars)

    surface = vtk.vtkFlyingEdges3D()
    surface.SetInputData(image)
    surface.SetValue(0, 0.5)
    surface.ComputeNormalsOff()
    surface.Update()

    triangulate = vtk.vtkTriangleFilter()
    triangulate.SetInputConnection(surface.GetOutputPort())
    triangulate.Update()
    polydata = triangulate.GetOutput()
    initial_triangles = polydata.GetNumberOfPolys()
    if initial_triangles == 0 or polydata.GetNumberOfPoints() == 0:
        raise ValueError("Occupied ROI produced no surface for HTML export.")
    decimated = voxel_stride > 1 or initial_triangles > max_triangles
    if initial_triangles > max_triangles:
        reduction = 1.0 - (max_triangles / initial_triangles)
        simplify = vtk.vtkQuadricDecimation()
        simplify.SetInputData(polydata)
        simplify.SetTargetReduction(float(np.clip(reduction, 0.0, 0.999)))
        simplify.Update()
        if simplify.GetOutput().GetNumberOfPolys() > 0:
            polydata = simplify.GetOutput()

    points, triangles = _polydata_triangles(polydata)
    if len(triangles) == 0:
        raise ValueError("Occupied ROI surface disappeared during simplification.")
    if len(triangles) > max_triangles:
        keep = np.linspace(0, len(triangles) - 1, max_triangles, dtype=np.int64)
        triangles = triangles[keep]
        decimated = True

    used_points = np.unique(triangles)
    remap = np.full(len(points), -1, dtype=np.int64)
    remap[used_points] = np.arange(len(used_points), dtype=np.int64)
    points = points[used_points]
    triangles = remap[triangles]

    world_points = nib.affines.apply_affine(affine @ voxel_to_source, points)
    return {
        "points": world_points.tolist(),
        "triangles": triangles.astype(np.int64, copy=False).tolist(),
        "decimated": decimated,
        "voxel_stride": voxel_stride,
        "occupied_cell_aggregation": voxel_stride > 1,
    }


def _roi_color(layer: dict[str, Any]) -> list[int]:
    color = np.asarray(layer.get("color", (1.0, 0.0, 0.0)), dtype=np.float64)
    if color.shape[0] < 3 or not np.all(np.isfinite(color[:3])):
        raise ValueError("ROI color must contain three finite values.")
    return np.rint(np.clip(color[:3], 0.0, 1.0) * 255).astype(int).tolist()


def _collect_roi_data(
    main_window: "MainWindow", options: dict[str, Any]
) -> list[dict[str, Any]]:
    visible_names = [
        name
        for name in main_window.roi_layers
        if getattr(main_window, "roi_visibility", {}).get(name, True)
    ]
    if len(visible_names) > options.get("max_rois", 64):
        raise ValueError(
            f"HTML export has {len(visible_names)} visible ROIs; "
            f"the configured limit is {options.get('max_rois', 64)}."
        )

    panel = getattr(main_window, "vtk_panel", None)
    sphere_params = getattr(panel, "sphere_params_per_roi", {})
    rectangle_params = getattr(panel, "rectangle_params_per_roi", {})
    remaining_triangles = options.get("max_total_roi_triangles", 50_000)
    per_roi_limit = options.get("max_roi_triangles", 20_000)
    max_roi_voxels = options.get("max_roi_voxels", 4_000_000)
    rois: list[dict[str, Any]] = []

    for name in visible_names:
        layer = main_window.roi_layers[name]
        data = np.asarray(layer["data"])
        affine = np.asarray(layer["affine"], dtype=np.float64)
        validate_volume_geometry(data, affine, f"ROI {name!r}")
        color = _roi_color(layer)
        if name in sphere_params:
            params = sphere_params[name]
            center = np.asarray(params["center"], dtype=np.float64)
            radius = float(params["radius"])
            if center.shape != (3,) or not np.all(np.isfinite(center)):
                raise ValueError(f"ROI {name!r} has an invalid sphere center.")
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError(f"ROI {name!r} has an invalid sphere radius.")
            rois.append(
                {
                    "name": name,
                    "type": "sphere",
                    "center": center.tolist(),
                    "radius": radius,
                    "color": color,
                }
            )
            continue

        if (
            name in rectangle_params
            and rectangle_params[name].get("corners") is not None
        ):
            params = rectangle_params[name]
            corners = np.asarray(params["corners"], dtype=np.float64)
            if corners.shape != (4, 3) or not np.all(np.isfinite(corners)):
                raise ValueError(f"ROI {name!r} has invalid rectangle corners.")
            rois.append(
                {
                    "name": name,
                    "type": "polygon",
                    "corners": corners.tolist(),
                    "color": color,
                }
            )
            continue

        if remaining_triangles < 1:
            raise ValueError("Visible ROI surfaces exceed the HTML triangle budget.")
        mesh = _build_roi_mesh(
            data,
            affine,
            min(per_roi_limit, remaining_triangles),
            max_roi_voxels,
        )
        if mesh is None:
            continue
        remaining_triangles -= len(mesh["triangles"])
        rois.append(
            {
                "name": name,
                "type": "mesh",
                "color": color,
                **mesh,
            }
        )

    return rois


def _json_for_script(value: Any) -> str:
    return (
        json.dumps(value, separators=(",", ":"), allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _generate_html(data: dict[str, Any], options: dict[str, Any]) -> str:
    """Return a dependency-free WebGL document containing the scene payload."""
    del options
    metadata = data.get("metadata") or {}
    theme = "light" if metadata.get("theme") == "light" else "dark"
    notes: list[str] = []
    if metadata.get("surface_meshes_excluded"):
        notes.append(f'<p class="note">{MESH_EXCLUSION_NOTE}</p>')
    if metadata.get("polyline_annotations_excluded"):
        notes.append(f'<p class="note">{POLYLINE_EXCLUSION_NOTE}</p>')
    template = _HTML_TEMPLATE.replace("__THEME__", theme).replace(
        "<!--EXCLUSION_NOTES-->", "".join(notes)
    )
    return template.replace("__SCENE_DATA__", _json_for_script(data))


_HTML_TEMPLATE = HTML_TEMPLATE
