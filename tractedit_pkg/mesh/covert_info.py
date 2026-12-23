# -*- coding: utf-8 -*-
"""Pure-Python 3D covert info, screen-space picking math, and formatting."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Any, Literal

import numpy as np

TargetKind = Literal["mesh", "mesh_polyline", "mesh_polygon", "standalone_polyline"]

_KIND_LABELS: dict[TargetKind, str] = {
    "mesh": "Mesh",
    "mesh_polyline": "Polyline",
    "mesh_polygon": "Surface Polygon",
    "standalone_polyline": "Polyline",
}

_CLIP_W_EPS = 1e-6


@dataclass(frozen=True, slots=True)
class SceneTarget:
    """Identifies one pickable 3D mesh, polyline, or surface polygon."""

    kind: TargetKind
    mesh_id: str | None
    item_id: str
    name: str
    hierarchy: tuple[str, ...]
    color: tuple[float, float, float]
    metrics: tuple[str, ...]
    depth: float = 0.0

    @property
    def key(self) -> tuple[TargetKind, str | None, str]:
        return (self.kind, self.mesh_id, self.item_id)


def mesh_hierarchy_path(mesh_layers: dict[str, Any], mesh_id: str) -> tuple[str, ...]:
    """Return display names from root mesh down to ``mesh_id`` with cycle guard."""
    path: list[str] = []
    seen: set[str] = set()
    current: str | None = mesh_id
    while current is not None and current not in seen:
        layer = mesh_layers.get(current)
        if layer is None:
            break
        seen.add(current)
        path.append(str(layer.get("display_name") or current))
        current = layer.get("parent_id")
    path.reverse()
    return tuple(path)


def polyline_length_mm(points: np.ndarray) -> float:
    """Compute Euclidean arc length of an ordered 3D polyline in scanner RAS mm."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] != 3:
        return 0.0
    diffs = np.diff(pts, axis=0)
    lengths = np.linalg.norm(diffs, axis=1)
    finite = lengths[np.isfinite(lengths)]
    return float(finite.sum()) if finite.size else 0.0


def polydata_area_mm2(polydata: Any) -> float | None:
    """Compute total triangle area (mm^2) of a vtkPolyData patch in pure NumPy."""
    if polydata is None:
        return None
    n_polys = polydata.GetNumberOfPolys()
    if n_polys <= 0:
        return 0.0
    vtk_pts = polydata.GetPoints()
    if vtk_pts is None or vtk_pts.GetNumberOfPoints() < 3:
        return 0.0
    from vtk.util.numpy_support import vtk_to_numpy

    points = np.asarray(vtk_to_numpy(vtk_pts.GetData()), dtype=np.float64)
    polys = polydata.GetPolys()
    offsets = np.asarray(vtk_to_numpy(polys.GetOffsetsArray()), dtype=np.int64)
    conn = np.asarray(vtk_to_numpy(polys.GetConnectivityArray()), dtype=np.int64)
    if offsets.size < 2:
        return 0.0
    counts = np.diff(offsets)
    if np.all(counts == 3):
        tris = points[conn.reshape(-1, 3)]
        cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        return float(0.5 * np.linalg.norm(cross, axis=1).sum())
    area = 0.0
    for idx in range(len(counts)):
        n_verts = int(counts[idx])
        if n_verts < 3:
            continue
        start = int(offsets[idx])
        ring = points[conn[start : start + n_verts]]
        v0 = ring[0]
        cross = np.cross(ring[1:-1] - v0, ring[2:] - v0)
        area += float(0.5 * np.linalg.norm(cross, axis=1).sum())
    return area


def halo_color_for(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """Choose a crisp, high-contrast halo color for a polyline or polygon color."""
    r, g, b = (float(c) for c in rgb)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    if luminance > 0.80:
        return (0.15, 0.78, 0.90)
    return (0.94, 0.98, 1.0)


def world_to_display(
    points: np.ndarray,
    composite_matrix: np.ndarray,
    viewport: tuple[float, float, float, float],
    window_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (N, 3) world RAS points into VTK display (x, y), depth01, and clip w."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.size == 0:
        empty_xy = np.empty((0, 2), dtype=np.float64)
        empty_1d = np.empty((0,), dtype=np.float64)
        return empty_xy, empty_1d, empty_1d
    mat = np.asarray(composite_matrix, dtype=np.float64)
    homog = np.empty((pts.shape[0], 4), dtype=np.float64)
    homog[:, :3] = pts
    homog[:, 3] = 1.0
    clip = homog @ mat.T
    w = clip[:, 3]
    safe_w = np.where(np.abs(w) > _CLIP_W_EPS, w, 1.0)
    ndc = clip[:, :3] / safe_w[:, None]
    vx0, vy0, vx1, vy1 = viewport
    rw, rh = float(window_size[0]), float(window_size[1])
    disp = np.empty((pts.shape[0], 2), dtype=np.float64)
    disp[:, 0] = (vx0 + (ndc[:, 0] + 1.0) * 0.5 * (vx1 - vx0)) * rw
    disp[:, 1] = (vy0 + (ndc[:, 1] + 1.0) * 0.5 * (vy1 - vy0)) * rh
    depth01 = (ndc[:, 2] + 1.0) * 0.5
    return disp, depth01, w


def display_to_world(
    display_x: float,
    display_y: float,
    z_buffer: float,
    composite_matrix: np.ndarray,
    viewport: tuple[float, float, float, float],
    window_size: tuple[int, int],
) -> np.ndarray | None:
    """Unproject a VTK display coordinate and [0, 1] depth value to world RAS."""
    vx0, vy0, vx1, vy1 = viewport
    rw, rh = float(window_size[0]), float(window_size[1])
    span_x = (vx1 - vx0) * rw
    span_y = (vy1 - vy0) * rh
    if span_x <= 0.0 or span_y <= 0.0:
        return None
    ndc_x = ((display_x - vx0 * rw) / span_x) * 2.0 - 1.0
    ndc_y = ((display_y - vy0 * rh) / span_y) * 2.0 - 1.0
    ndc_z = float(z_buffer) * 2.0 - 1.0
    try:
        inv_mat = np.linalg.inv(np.asarray(composite_matrix, dtype=np.float64))
    except np.linalg.LinAlgError:
        return None
    world = inv_mat @ np.array([ndc_x, ndc_y, ndc_z, 1.0], dtype=np.float64)
    if not np.isfinite(world).all() or abs(world[3]) <= _CLIP_W_EPS:
        return None
    return world[:3] / world[3]


def screen_aabb_contains(
    bounds_3d: tuple[float, float, float, float, float, float],
    cursor_xy: tuple[float, float],
    composite_matrix: np.ndarray,
    viewport: tuple[float, float, float, float],
    window_size: tuple[int, int],
    margin_px: float = 0.0,
) -> bool:
    """Fast 8-corner 2D screen AABB test; returns True conservatively if behind near plane."""
    if bounds_3d is None or len(bounds_3d) != 6:
        return False
    x0, x1, y0, y1, z0, z1 = bounds_3d
    if x0 > x1 or y0 > y1 or z0 > z1:
        return False
    corners = np.array(
        [
            (x, y, z)
            for x in (x0, x1)
            for y in (y0, y1)
            for z in (z0, z1)
        ],
        dtype=np.float64,
    )
    disp, _, w = world_to_display(corners, composite_matrix, viewport, window_size)
    if np.all(w <= _CLIP_W_EPS):
        return False
    if np.any(w <= _CLIP_W_EPS):
        return True
    cx, cy = cursor_xy
    return bool(
        disp[:, 0].min() - margin_px <= cx <= disp[:, 0].max() + margin_px
        and disp[:, 1].min() - margin_px <= cy <= disp[:, 1].max() + margin_px
    )


def _project_polyline_segments(
    points_3d: np.ndarray,
    cursor_xy: tuple[float, float],
    composite_matrix: np.ndarray,
    viewport: tuple[float, float, float, float],
    window_size: tuple[int, int],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
] | None:
    """Project and near-clip polyline segments, returning screen distances and lerp params."""
    pts = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] < 2:
        return None
    mat = np.asarray(composite_matrix, dtype=np.float64)
    homog = np.empty((pts.shape[0], 4), dtype=np.float64)
    homog[:, :3] = pts
    homog[:, 3] = 1.0
    clip = homog @ mat.T
    c0, c1 = clip[:-1], clip[1:]
    w0, w1 = c0[:, 3], c1[:, 3]
    p0, p1 = pts[:-1], pts[1:]

    front0 = w0 > _CLIP_W_EPS
    front1 = w1 > _CLIP_W_EPS
    valid = front0 | front1
    if not np.any(valid):
        return None
    if not np.all(valid):
        c0, c1 = c0[valid], c1[valid]
        w0, w1 = w0[valid], w1[valid]
        p0, p1 = p0[valid], p1[valid]
        front0, front1 = front0[valid], front1[valid]

    straddle = front0 != front1
    if np.any(straddle):
        c0 = c0.copy()
        c1 = c1.copy()
        p0 = p0.copy()
        p1 = p1.copy()
        w0 = w0.copy()
        w1 = w1.copy()
        s_idx = np.flatnonzero(straddle)
        t = (_CLIP_W_EPS - w0[s_idx]) / (w1[s_idx] - w0[s_idx])
        t = np.clip(t, 0.0, 1.0)
        c_mid = c0[s_idx] + t[:, None] * (c1[s_idx] - c0[s_idx])
        p_mid = p0[s_idx] + t[:, None] * (p1[s_idx] - p0[s_idx])
        clip_a = ~front0[s_idx]
        idx_a = s_idx[clip_a]
        idx_b = s_idx[~clip_a]
        if idx_a.size:
            c0[idx_a] = c_mid[clip_a]
            p0[idx_a] = p_mid[clip_a]
            w0[idx_a] = c0[idx_a, 3]
        if idx_b.size:
            c1[idx_b] = c_mid[~clip_a]
            p1[idx_b] = p_mid[~clip_a]
            w1[idx_b] = c1[idx_b, 3]

    ndc0 = c0[:, :3] / w0[:, None]
    ndc1 = c1[:, :3] / w1[:, None]
    vx0, vy0, vx1, vy1 = viewport
    rw, rh = float(window_size[0]), float(window_size[1])
    sx = (vx1 - vx0) * rw * 0.5
    sy = (vy1 - vy0) * rh * 0.5
    ox = vx0 * rw + sx
    oy = vy0 * rh + sy

    s0x = ox + ndc0[:, 0] * sx
    s0y = oy + ndc0[:, 1] * sy
    s1x = ox + ndc1[:, 0] * sx
    s1y = oy + ndc1[:, 1] * sy

    dx = s1x - s0x
    dy = s1y - s0y
    seg_len_sq = dx * dx + dy * dy
    cx, cy = float(cursor_xy[0]), float(cursor_xy[1])
    px_off = cx - s0x
    py_off = cy - s0y
    safe_denom = np.where(seg_len_sq > 1e-12, seg_len_sq, 1.0)
    u = np.where(
        seg_len_sq > 1e-12,
        np.clip((px_off * dx + py_off * dy) / safe_denom, 0.0, 1.0),
        0.0,
    )
    proj_x = s0x + u * dx
    proj_y = s0y + u * dy
    dist_sq = (cx - proj_x) ** 2 + (cy - proj_y) ** 2
    return p0, p1, w0, w1, u, proj_x, proj_y, dist_sq


def point_to_polyline_screen_distance(
    points_3d: np.ndarray,
    cursor_xy: tuple[float, float],
    composite_matrix: np.ndarray,
    viewport: tuple[float, float, float, float],
    window_size: tuple[int, int],
    cam_pos: np.ndarray,
    view_dir: np.ndarray,
) -> tuple[float, float, np.ndarray] | None:
    """Find closest 2D screen distance (px), camera-axis depth (mm), and world hit point."""
    projected = _project_polyline_segments(
        points_3d, cursor_xy, composite_matrix, viewport, window_size
    )
    if projected is None:
        return None
    p0, p1, w0, w1, u, _proj_x, _proj_y, dist_sq = projected
    if not np.any(np.isfinite(dist_sq)):
        return None
    best = int(np.nanargmin(dist_sq))
    min_dist = float(np.sqrt(dist_sq[best]))

    u_best = float(u[best])
    inv_w0 = 1.0 / float(w0[best])
    inv_w1 = 1.0 / float(w1[best])
    denom_w = (1.0 - u_best) * inv_w0 + u_best * inv_w1
    u_world = (u_best * inv_w1) / denom_w if denom_w > 0.0 else u_best
    world_hit = p0[best] + u_world * (p1[best] - p0[best])
    depth_mm = float(np.dot(world_hit - cam_pos, view_dir))
    return min_dist, depth_mm, world_hit


def polyline_screen_candidates(
    points_3d: np.ndarray,
    cursor_xy: tuple[float, float],
    composite_matrix: np.ndarray,
    viewport: tuple[float, float, float, float],
    window_size: tuple[int, int],
    cam_pos: np.ndarray,
    view_dir: np.ndarray,
    max_dist_px: float,
    *,
    max_layers: int = 4,
) -> list[tuple[float, float, np.ndarray, tuple[float, float]]]:
    """Return depth-ordered polyline hits within ``max_dist_px`` with projected screen coords."""
    if max_dist_px < 0.0:
        return []
    projected = _project_polyline_segments(
        points_3d, cursor_xy, composite_matrix, viewport, window_size
    )
    if projected is None:
        return []
    p0, p1, w0, w1, u, proj_x, proj_y, dist_sq = projected
    cand = np.flatnonzero(np.isfinite(dist_sq) & (dist_sq <= max_dist_px * max_dist_px))
    if cand.size == 0:
        return []

    u_c = u[cand]
    inv_w0 = 1.0 / w0[cand]
    inv_w1 = 1.0 / w1[cand]
    denom_w = (1.0 - u_c) * inv_w0 + u_c * inv_w1
    u_world = np.where(denom_w > 0.0, (u_c * inv_w1) / np.where(denom_w > 0.0, denom_w, 1.0), u_c)
    world_hits = p0[cand] + u_world[:, None] * (p1[cand] - p0[cand])
    depths = (world_hits - cam_pos) @ view_dir
    cand_dist_sq = dist_sq[cand]
    finite = np.isfinite(depths)
    if not np.any(finite):
        return []
    if not np.all(finite):
        cand = cand[finite]
        world_hits = world_hits[finite]
        depths = depths[finite]
        cand_dist_sq = cand_dist_sq[finite]

    # Cluster front-to-back depth layers and keep the closest 2D hit per layer.
    order = np.argsort(depths, kind="mergesort")
    chosen: list[int] = []
    layer_anchor = float(depths[order[0]])
    best_in_layer = int(order[0])
    best_layer_dist = float(cand_dist_sq[best_in_layer])
    for pos in order[1:]:
        idx = int(pos)
        depth = float(depths[idx])
        layer_tol = max(2.0, 0.008 * max(abs(layer_anchor), 1.0))
        if depth - layer_anchor <= layer_tol:
            d2 = float(cand_dist_sq[idx])
            if d2 < best_layer_dist:
                best_in_layer = idx
                best_layer_dist = d2
        else:
            chosen.append(best_in_layer)
            if len(chosen) >= max_layers:
                break
            layer_anchor = depth
            best_in_layer = idx
            best_layer_dist = float(cand_dist_sq[idx])
    else:
        chosen.append(best_in_layer)

    best_2d = int(np.argmin(cand_dist_sq))
    if best_2d not in chosen:
        chosen.append(best_2d)

    return [
        (
            float(np.sqrt(cand_dist_sq[idx])),
            float(depths[idx]),
            world_hits[idx],
            (float(proj_x[cand[idx]]), float(proj_y[cand[idx]])),
        )
        for idx in chosen
    ]


def build_target_info(
    mw: Any,
    kind: TargetKind,
    mesh_id: str | None,
    item_id: str,
    *,
    depth: float = 0.0,
    area_cache: dict[tuple[str, int], float] | None = None,
    vertex_id: int | None = None,
) -> SceneTarget | None:
    """Build a display-ready SceneTarget without mutating workspace data."""
    mesh_layers = getattr(mw, "mesh_layers", {})
    if kind == "mesh":
        layer = mesh_layers.get(item_id)
        if layer is None:
            return None
        path = mesh_hierarchy_path(mesh_layers, item_id)
        hierarchy = path[:-1]
        metrics = [
            f"{layer['point_count']:,} vertices · {layer['polygon_count']:,} polygons",
            f"Space: {layer['coordinate_system']} (mm)",
        ]
        if vertex_id is not None and "cortical_overlay" in layer:
            from ..mesh_io.cortical_overlay import format_vertex_overlay_readout

            readout = format_vertex_overlay_readout(layer, vertex_id)
            if readout:
                metrics.insert(0, readout)
        color = tuple(float(c) for c in layer.get("color", (0.8, 0.8, 0.8)))
        return SceneTarget(
            kind="mesh",
            mesh_id=item_id,
            item_id=item_id,
            name=str(layer["display_name"]),
            hierarchy=hierarchy,
            color=color,
            metrics=tuple(metrics),
            depth=depth,
        )

    manager = getattr(mw, "mesh_polyline_manager", None)
    record = manager._record(mesh_id, item_id) if manager is not None else None
    if record is None:
        return None
    points = np.asarray(record["points"], dtype=np.float64)
    color = tuple(float(c) for c in record.get("color", (1.0, 0.75, 0.0)))

    if kind == "mesh_polygon":
        parent_path = mesh_hierarchy_path(mesh_layers, mesh_id) if mesh_id else ()
        hierarchy = (*parent_path, "Surface polygons")
        region = record.get("region", {})
        faces = region.get("faces", ())
        n_tris = len(faces)
        boundary_verts = max(0, len(points) - 1)
        perimeter = polyline_length_mm(points)
        area: float | None = None
        actor = manager.actors.get(item_id) if manager is not None else None
        patch = getattr(actor, "patch", None)
        if patch is not None and patch.GetMapper() is not None:
            patch_data = patch.GetMapper().GetInput()
            if patch_data is not None:
                cache_key = (item_id, int(patch_data.GetMTime()))
                if area_cache is not None and cache_key in area_cache:
                    area = area_cache[cache_key]
                else:
                    area = polydata_area_mm2(patch_data)
                    if area is not None and area_cache is not None:
                        area_cache[cache_key] = area
        summary = f"{n_tris:,} triangles"
        if area is not None:
            summary += f" · {area:.1f} mm²"
        metrics = (summary, f"Boundary: {boundary_verts:,} vertices · {perimeter:.1f} mm")
        return SceneTarget(
            kind="mesh_polygon",
            mesh_id=mesh_id,
            item_id=item_id,
            name=str(record["name"]),
            hierarchy=hierarchy,
            color=color,
            metrics=metrics,
            depth=depth,
        )

    length_mm = polyline_length_mm(points)
    if kind == "mesh_polyline" and mesh_id is not None:
        hierarchy = (*mesh_hierarchy_path(mesh_layers, mesh_id), "Polylines")
    else:
        hierarchy = ("Polylines",)
    metrics = (f"{len(points):,} vertices · {length_mm:.1f} mm",)
    return SceneTarget(
        kind=kind,
        mesh_id=mesh_id,
        item_id=item_id,
        name=str(record["name"]),
        hierarchy=hierarchy,
        color=color,
        metrics=metrics,
        depth=depth,
    )


def format_target_plain(target: SceneTarget) -> str:
    """Format compact plain-text summary for status messages and accessibility."""
    if target.kind == "mesh" and target.hierarchy:
        label = "Sub-mesh"
    else:
        label = _KIND_LABELS[target.kind]
    if target.hierarchy:
        crumb = " › ".join(target.hierarchy)
        return f"{label}: {target.name} ({crumb})"
    return f"{label}: {target.name}"


def format_target_tooltip_html(
    target: SceneTarget,
    *,
    is_dark: bool = True,
    show_hint: bool = True,
) -> str:
    """Render an escaped, theme-consistent, WCAG AA-compliant tooltip card."""
    primary = "#dddddd" if is_dark else "#1e1e1e"
    secondary = "#b8c0c8" if is_dark else "#454b52"
    badge_bg = "#3a4048" if is_dark else "#e3e7ec"
    badge_fg = "#e6edf3" if is_dark else "#1f2328"
    hint_fg = "#a8b2bc" if is_dark else "#525860"

    r, g, b = (max(0, min(255, round(c * 255))) for c in target.color)
    swatch_hex = f"#{r:02x}{g:02x}{b:02x}"
    kind_label = (
        "Sub-mesh"
        if target.kind == "mesh" and target.hierarchy
        else _KIND_LABELS[target.kind]
    )
    swatch_char = "━" if target.kind in ("mesh_polyline", "standalone_polyline") else "■"

    lines = [
        f"<div style='color:{primary}; white-space:nowrap;'>"
        f"<span style='color:{swatch_hex}; font-weight:bold;'>{swatch_char}</span>&nbsp;"
        f"<b>{escape(target.name)}</b>&nbsp;&nbsp;"
        f"<span style='background-color:{badge_bg}; color:{badge_fg}; "
        f"font-size:10px;'>&nbsp;{escape(kind_label)}&nbsp;</span>"
        f"</div>"
    ]
    if target.hierarchy:
        crumb = " › ".join(escape(part) for part in target.hierarchy)
        lines.append(
            f"<div style='color:{secondary}; font-size:11px; margin-top:2px;'>{crumb}</div>"
        )
    for metric in target.metrics:
        lines.append(
            f"<div style='color:{secondary}; font-size:11px; margin-top:1px;'>"
            f"{escape(metric)}</div>"
        )
    if show_hint:
        lines.append(
            f"<div style='color:{hint_fg}; font-size:10px; margin-top:4px;'>"
            "Double-click to locate · Right-click for actions</div>"
        )
    return "".join(lines)
