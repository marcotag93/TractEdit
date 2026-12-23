"""Direction-colored spherical harmonic glyphs for the anatomical slice views."""

import logging
import weakref

import numpy as np
from PyQt6.QtCore import QTimer
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

from ..render_batch import request_render
from ..workers import is_qt_deleted
from .slice_manager import ORTHO_VIEW_SPECS


_GRID_INTERVALS = {"adaptive": 32, "standard": 32, "high": 48, "very_high": 64}


def _valid_view(view):
    if view is None:
        return None
    focal, direction, up, scale, aspect = view
    focal = tuple(float(v) for v in focal)
    direction = tuple(float(v) for v in direction)
    up = tuple(float(v) for v in up)
    scale = float(scale)
    aspect = float(aspect)
    if not (
        np.all(np.isfinite((*focal, *direction, *up, scale, aspect)))
        and scale > 0.0
        and aspect > 0.0
    ):
        return None
    return focal, direction, up, scale, aspect


def _visible_grid_bounds(view, grid, spec, position):
    checked = _valid_view(view)
    if checked is None:
        return None
    focal, direction, up, scale, aspect = checked
    ray = np.asarray(direction, dtype=np.float64)
    ray_norm = np.linalg.norm(ray)
    if ray_norm < 1e-12:
        return None
    ray = ray / ray_norm
    right = np.cross(ray, up)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-12:
        return None
    right /= right_norm
    vertical = np.cross(right, ray)
    corners = (np.asarray(focal, dtype=np.float64)
               + np.array([[-1], [1], [-1], [1]]) * scale * aspect * right
               + np.array([[-1], [-1], [1], [1]]) * scale * vertical)
    if spec.radiological:
        corners[:, 0] *= -1
        ray = ray.copy()
        ray[0] *= -1
    inverse = np.linalg.inv(grid)
    corners = corners @ inverse[:3, :3].T + inverse[:3, 3]
    ray = inverse[:3, :3] @ ray
    axis = spec.slice_axis
    if abs(ray[axis]) < 1e-12:
        return None
    corners += (position - corners[:, axis, None]) * (ray / ray[axis])
    return corners.min(axis=0), corners.max(axis=0)


def slice_glyphs(data, odf_affine, directions, basis, anatomy, shape,
                 spec, position, ras_bounds=None, *, density="adaptive", view=None):
    """Evaluate the full SH surface at sample centers on the anatomical plane."""
    if density not in _GRID_INTERVALS:
        raise ValueError(f"Unsupported 2D ODF grid density: {density!r}")
    if not np.isfinite(position):
        return np.empty((0, len(directions), 3))
    axis = spec.slice_axis
    axes = [i for i in range(3) if i != axis]
    if ras_bounds is None:
        grid = anatomy
        low, high = np.zeros(3), np.asarray(shape) - 1
    else:
        grid = np.eye(4)
        low, high = ras_bounds

    vectors = grid[:3, axes].T
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0):
        raise ValueError("Anatomical plane axes must be finite and non-degenerate.")
    sine = np.linalg.norm(np.cross(vectors[0] / lengths[0], vectors[1] / lengths[1]))
    if not np.isfinite(sine) or sine <= 0:
        raise ValueError("Anatomical plane axes must be linearly independent.")
    if density == "adaptive" and view is not None:
        bounds = _visible_grid_bounds(view, grid, spec, position)
        if bounds is not None:
            low = np.maximum(low, bounds[0])
            high = np.minimum(high, bounds[1])
            if np.any(high[axes] < low[axes]):
                return np.empty((0, len(directions), 3))
    spans = (high[axes] - low[axes]) * lengths
    voxel_spacing = float(np.min(np.linalg.norm(odf_affine[:3, :3], axis=0)))
    spacing = max(voxel_spacing, float(spans.max()) / _GRID_INTERVALS[density])
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("ODF voxel spacing must be finite and positive.")
    ticks = []
    for i, length, span in zip(axes, lengths, spans):
        count = int(span / spacing) + 1
        offsets = np.arange(count) - (count - 1) / 2
        ticks.append((low[i] + high[i]) / 2 + offsets * spacing / length)
    xy = np.meshgrid(*ticks, indexing="ij")
    points = np.empty((xy[0].size, 3))
    points[:, axis] = position
    points[:, axes] = np.column_stack([v.ravel() for v in xy])
    centers = points @ grid[:3, :3].T + grid[:3, 3]
    if ras_bounds is not None:
        inv = np.linalg.inv(anatomy)
        ijk = centers @ inv[:3, :3].T + inv[:3, 3]
        centers = centers[((ijk >= -.5) & (ijk < np.asarray(shape) - .5)).all(axis=1)]
        if not len(centers):
            return np.empty((0, len(directions), 3))

    inv = np.linalg.inv(odf_affine)
    vox = np.floor(centers @ inv[:3, :3].T + inv[:3, 3] + .5)
    inside = ((vox >= 0) & (vox < data.shape[:3])).all(axis=1)
    if not np.any(inside):
        return np.empty((0, len(directions), 3))
    coeffs = data[tuple(vox[inside].astype(np.intp).T)]
    finite_coeffs = np.all(np.isfinite(coeffs), axis=1)
    if not np.any(finite_coeffs):
        return np.empty((0, len(directions), 3))
    inside_centers = centers[inside][finite_coeffs]
    coeffs = np.asarray(coeffs[finite_coeffs], dtype=np.float64)
    basis_f64 = np.asarray(basis, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        radii = np.maximum(0., coeffs @ basis_f64.T)
    peaks = radii.max(axis=1)
    valid = np.isfinite(peaks) & (peaks > 0)
    if not np.any(valid):
        return np.empty((0, len(directions), 3))
    radii = radii[valid] / peaks[valid, None] * (.43 * spacing * sine)
    vertices = inside_centers[valid, None, :] + radii[:, :, None] * directions
    if spec.radiological:
        vertices[:, :, 0] *= -1
    return vertices


def _glyph_actor(vertices, sphere, mirrored):
    count, samples, _ = vertices.shape
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(vertices.reshape(-1, 3).astype(np.float32), deep=True))
    faces = sphere.faces
    a, b, c = sphere.vertices[faces[0]]
    inward = np.dot(np.cross(b - a, c - a), a) < 0
    if inward != mirrored:
        faces = faces[:, ::-1]
    indices = (np.arange(count, dtype=np.int64)[:, None, None] * samples + faces).ravel()
    triangles = vtk.vtkCellArray()
    triangles.SetData(3, numpy_to_vtkIdTypeArray(indices, deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(triangles)
    rgb = np.rint(255 * np.abs(sphere.vertices)).astype(np.uint8)
    poly.GetPointData().SetScalars(numpy_to_vtk(np.tile(rgb, (count, 1)), deep=True))
    normals = vtk.vtkTriangleMeshPointNormals()
    normals.SetInputData(poly)
    normals.Update()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(normals.GetOutput())
    mapper.SetColorModeToDirectScalars()
    mapper.StaticOn()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.PickableOff()
    actor.UseBoundsOff()
    actor.GetProperty().SetInterpolationToPhong()
    actor.GetProperty().SetAmbient(.35)
    actor.GetProperty().SetDiffuse(.65)
    return actor


class ODFSliceOverlay:
    def __init__(self, panel, density="adaptive"):
        if density not in _GRID_INTERVALS:
            raise ValueError(f"Unsupported 2D ODF grid density: {density!r}")
        self.panel = panel
        self.density = density
        self.timer = QTimer(panel.main_window)
        self.timer.setSingleShot(True)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.refresh)
        self.keys = {}
        self.pending = {}
        self.actors = {}
        self.observers = []
        if density == "adaptive":
            overlay_ref = weakref.ref(self)

            def _on_end(*_):
                overlay = overlay_ref()
                if overlay is not None:
                    overlay.schedule()

            for spec in ORTHO_VIEW_SPECS:
                window = getattr(panel, spec.name + "_render_window", None)
                if window is not None:
                    tag = window.AddObserver("EndEvent", _on_end)
                    self.observers.append((window, tag))

    def _remove(self, name):
        actor = self.actors.pop(name, None)
        if actor is not None:
            renderer = getattr(self.panel, name + "_overlay_renderer", None)
            if renderer is not None:
                renderer.RemoveActor(actor)
            mapper = actor.GetMapper()
            if mapper is not None:
                window = getattr(self.panel, name + "_render_window", None)
                if (
                    isinstance(window, vtk.vtkWindow)
                    and self.panel._is_render_window_ready(window)
                ):
                    mapper.ReleaseGraphicsResources(window)
                mapper.RemoveAllInputs()

    def ensure_clipping_range(self, name):
        """Expand the shared 2D camera clipping range if glyphs extend past it."""
        actor = self.actors.get(name)
        if actor is None:
            return
        renderer = getattr(self.panel, name + "_overlay_renderer", None)
        if renderer is None:
            return
        camera = renderer.GetActiveCamera()
        mapper = actor.GetMapper()
        poly = mapper.GetInput() if mapper is not None else None
        if camera is None or poly is None or poly.GetNumberOfPoints() == 0:
            return
        xmin, xmax, ymin, ymax, zmin, zmax = poly.GetBounds()
        pos = np.asarray(camera.GetPosition(), dtype=np.float64)
        direction = np.asarray(camera.GetDirectionOfProjection(), dtype=np.float64)
        bounds_lo = np.array([xmin, ymin, zmin], dtype=np.float64) - pos
        bounds_hi = np.array([xmax, ymax, zmax], dtype=np.float64) - pos
        p0 = bounds_lo * direction
        p1 = bounds_hi * direction
        d_min = float(np.minimum(p0, p1).sum())
        d_max = float(np.maximum(p0, p1).sum())
        if not (np.isfinite(d_min) and np.isfinite(d_max)) or d_max <= 1e-3:
            return
        near, far = camera.GetClippingRange()
        margin = max(0.5, 0.05 * (d_max - d_min))
        new_near = min(near, max(1e-3, d_min - margin))
        new_far = max(far, d_max + margin)
        if new_near < near or new_far > far:
            camera.SetClippingRange(new_near, new_far)

    def clear(self, render=False):
        for window, tag in self.observers:
            window.RemoveObserver(tag)
        self.observers.clear()
        if not is_qt_deleted(self.timer):
            self.timer.stop()
        self.pending.clear()
        self.keys.clear()
        for name in tuple(self.actors):
            self._remove(name)
            if render:
                self._render(name)

    def _render(self, name):
        window = getattr(self.panel, name + "_render_window", None)
        if self.panel._is_render_window_ready(window):
            request_render(self.panel, window)

    def _is_data_ready(self, mw):
        panel = self.panel
        return (
            mw is not None
            and not is_qt_deleted(mw)
            and not getattr(mw, "_shutdown_requested", False)
            and mw.odf_data is not None
            and mw.odf_affine is not None
            and mw.odf_tunnel_sphere is not None
            and mw.odf_tunnel_basis is not None
            and mw.anatomical_image_affine is not None
            and panel.image_shape_vox is not None
        )

    def schedule(self):
        panel = self.panel
        mw = getattr(panel, "main_window", None)
        if mw is None or is_qt_deleted(mw) or getattr(mw, "_shutdown_requested", False):
            return
        slices = panel.slice_manager
        world = slices.is_reslice_active()
        ready = self._is_data_ready(mw)
        ras_point = getattr(slices, "current_ras_point", None) if world else None
        ras_bounds = getattr(slices, "_ras_bounds", None) if world else None
        for spec in ORTHO_VIEW_SPECS:
            name = spec.name
            image = getattr(panel, name + "_slice_actor_2d", None)
            visible = getattr(panel, "viewport_layout", "Standard") in (
                "Standard", "2 × 2", name
            )
            position = None
            if ready and visible and image and image.GetVisibility():
                if world:
                    if ras_point is not None and ras_bounds is not None:
                        position = float(ras_point[spec.slice_axis])
                else:
                    idx = panel.current_slice_indices.get(spec.axis)
                    if idx is not None:
                        position = float(idx)
            if position is None or not np.isfinite(position):
                self._remove(name)
                self.keys.pop(name, None)
                self.pending.pop(name, None)
                continue
            plane = (
                id(image), id(mw.odf_data), id(mw.odf_affine),
                id(mw.odf_tunnel_basis), id(mw.anatomical_image_affine),
                world, position,
            )
            view = None
            if self.density == "adaptive":
                renderer = getattr(panel, name + "_overlay_renderer", None)
                camera = renderer.GetActiveCamera() if renderer is not None else None
                if camera is not None:
                    view = _valid_view((
                        camera.GetFocalPoint(), camera.GetDirectionOfProjection(),
                        camera.GetViewUp(), camera.GetParallelScale(),
                        renderer.GetTiledAspectRatio(),
                    ))
            key = (plane, view)
            if self.keys.get(name) != key:
                previous = self.keys.get(name)
                self.keys[name] = key
                if previous is None or previous[0] != plane:
                    self._remove(name)
                self.pending[name] = (spec, position, world, view)
                if not is_qt_deleted(self.timer):
                    self.timer.start()
        if not self.pending and not is_qt_deleted(self.timer):
            self.timer.stop()

    def refresh(self):
        panel = self.panel
        mw = getattr(panel, "main_window", None)
        if mw is None or is_qt_deleted(mw) or getattr(mw, "_shutdown_requested", False):
            self.pending.clear()
            return
        if panel.is_navigating_2d or getattr(panel, "is_drawing_active", False):
            if not is_qt_deleted(self.timer):
                self.timer.start()
            return
        pending, self.pending = self.pending, {}
        if not self._is_data_ready(mw):
            for name in tuple(self.actors):
                self._remove(name)
                self._render(name)
            self.keys.clear()
            return
        slices = panel.slice_manager
        for name, (spec, position, world, view) in pending.items():
            image = getattr(panel, name + "_slice_actor_2d", None)
            visible = getattr(panel, "viewport_layout", "Standard") in (
                "Standard", "2 × 2", name
            )
            ras_bounds = getattr(slices, "_ras_bounds", None) if world else None
            if (
                not (visible and image and image.GetVisibility())
                or (world and ras_bounds is None)
            ):
                self._remove(name)
                self.keys.pop(name, None)
                continue
            try:
                sphere = mw.odf_tunnel_sphere
                vertices = slice_glyphs(
                    mw.odf_data, mw.odf_affine, sphere.vertices, mw.odf_tunnel_basis,
                    mw.anatomical_image_affine, panel.image_shape_vox, spec, position,
                    ras_bounds, density=self.density, view=view,
                )
                self._remove(name)
                if len(vertices):
                    renderer = getattr(panel, name + "_overlay_renderer", None)
                    if renderer is not None:
                        actor = _glyph_actor(vertices, sphere, spec.radiological)
                        renderer.AddActor(actor)
                        self.actors[name] = actor
                        self.ensure_clipping_range(name)
                self._render(name)
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                logging.getLogger(__name__).exception("Could not display %s ODF profiles", name)
