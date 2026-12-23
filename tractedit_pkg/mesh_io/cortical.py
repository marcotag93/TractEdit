"""Read native cortical surfaces into scanner RAS millimetres."""

import gzip
import struct
from xml.parsers import expat
from xml.parsers.expat import ExpatError
import zlib

import nibabel as nib
import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

from ..mesh.model import mesh_space_metadata
from .validation import MeshLoadError, _validate_polydata

_VOLGEOM_CENTER_KEYS = ("VolGeomC_R", "VolGeomC_A", "VolGeomC_S")
_XFORMSPACE_LABELS = {
    3: "Talairach (talairach.xfm)",
    4: "MNI152",
}


def _clean_meta_str(value) -> str | None:
    if isinstance(value, (bytes, bytearray)):
        text = value.decode("utf-8", errors="replace").strip()
    elif isinstance(value, str):
        text = value.strip()
    else:
        return None
    return text or None


def _parse_volgeom_center(meta) -> tuple[float, float, float] | None:
    coords = []
    for key in _VOLGEOM_CENTER_KEYS:
        value = meta.get(key)
        if value is None:
            return None
        try:
            offset = float(value)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(offset):
            return None
        coords.append(offset)
    return (coords[0], coords[1], coords[2])


def _has_nonzero_volgeom_center(meta) -> bool:
    for key in _VOLGEOM_CENTER_KEYS:
        value = meta.get(key)
        if value is None:
            continue
        try:
            offset = float(value)
        except (TypeError, ValueError):
            return True
        if not np.isfinite(offset) or offset != 0.0:
            return True
    return False


def _gifti_transform(points_arr) -> tuple[np.ndarray, dict | None]:
    system = points_arr.coordsys
    if system is None:
        raise MeshLoadError("GIFTI must be in subject anatomical space.")
    affine = np.asarray(system.xform, dtype=np.float64)
    if affine.shape == (16,):
        affine = affine.reshape(4, 4)
    if affine.shape != (4, 4):
        raise MeshLoadError("Invalid cortical surface transform.")
    if system.xformspace in (0, 1, 2):
        return affine, None
    # Keep vertices in native subject space when xform targets a template.
    if system.dataspace in (1, 2):
        aux = None
        if np.isfinite(affine).all() and not np.allclose(affine, np.eye(4)):
            aux = {
                "xformspace": int(system.xformspace),
                "xformspace_label": _XFORMSPACE_LABELS.get(
                    int(system.xformspace), f"space {int(system.xformspace)}"
                ),
                "matrix": tuple(map(float, affine.ravel())),
            }
        return np.eye(4, dtype=np.float64), aux
    meta = points_arr.meta or {}
    if (
        system.dataspace == 0
        and system.xformspace == 3
        and "VolGeomWidth" in meta
        and meta.get("GeometricType") == "Anatomical"
        and not _has_nonzero_volgeom_center(meta)
        and np.isfinite(affine).all()
        and np.array_equal(affine[3], [0, 0, 0, 1])
        and not np.allclose(affine, np.eye(4))
    ):
        aux = {
            "xformspace": int(system.xformspace),
            "xformspace_label": _XFORMSPACE_LABELS[3],
            "matrix": tuple(map(float, affine.ravel())),
        }
        return np.eye(4, dtype=np.float64), aux
    raise MeshLoadError("GIFTI must be in subject anatomical space.")


def _gifti_affine(points_arr) -> np.ndarray:
    affine, _ = _gifti_transform(points_arr)
    return affine


def _extract_gifti_metadata(image, points_arr, auxiliary_transform: dict | None) -> dict:
    p_meta = points_arr.meta or {}
    i_meta = image.meta or {}

    def _get(key: str) -> str | None:
        return _clean_meta_str(p_meta.get(key)) or _clean_meta_str(i_meta.get(key))

    result: dict = {}
    hemisphere = _get("AnatomicalStructurePrimary")
    if hemisphere:
        result["hemisphere"] = hemisphere
    surface_layer = _get("AnatomicalStructureSecondary")
    if surface_layer:
        result["surface_layer"] = surface_layer
    geometric_type = _get("GeometricType")
    if geometric_type:
        result["geometric_type"] = geometric_type
    c_ras = _parse_volgeom_center(p_meta)
    if c_ras is not None:
        result["c_ras"] = c_ras
    source_volume = _get("VolGeomFilename") or _get("Name")
    if source_volume:
        result["source_volume"] = source_volume
    if auxiliary_transform is not None:
        result["auxiliary_transform"] = auxiliary_transform
    return result


def _extract_freesurfer_metadata(info: dict, cras: np.ndarray) -> dict:
    result: dict = {"c_ras": (float(cras[0]), float(cras[1]), float(cras[2]))}
    filename = _clean_meta_str(info.get("filename"))
    if filename:
        result["source_volume"] = filename
    volume = info.get("volume")
    if volume is not None:
        try:
            dims = tuple(int(v) for v in volume)
            if len(dims) == 3 and all(d > 0 for d in dims):
                result["volume_dims"] = dims
        except (TypeError, ValueError):
            pass
    voxelsize = info.get("voxelsize")
    if voxelsize is not None:
        try:
            vox = tuple(float(v) for v in voxelsize)
            if len(vox) == 3 and all(np.isfinite(v) and v > 0 for v in vox):
                result["voxel_size"] = vox
        except (TypeError, ValueError):
            pass
    return result


def _apply_affine_3d(affine: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    pts = np.asarray(vertices, dtype=np.float64)
    if np.array_equal(affine, np.eye(4)):
        return pts
    rzs = affine[:3, :3]
    out = np.empty_like(pts)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    # Explicit 3D linear combination avoids OpenBLAS thread-pool deadlocks.
    out[:, 0] = x * rzs[0, 0] + y * rzs[0, 1] + z * rzs[0, 2] + affine[0, 3]
    out[:, 1] = x * rzs[1, 0] + y * rzs[1, 1] + z * rzs[1, 2] + affine[1, 3]
    out[:, 2] = x * rzs[2, 0] + y * rzs[2, 1] + z * rzs[2, 2] + affine[2, 3]
    return out


def _check_self_contained_gifti(path, error_cls, message: str) -> None:
    """Reject ExternalFileBinary GIFTI tags before nibabel opens external paths."""
    parser = expat.ParserCreate()

    def _on_start(name: str, attrs: dict[str, str]) -> None:
        if name == "DataArray" and attrs.get("Encoding") == "ExternalFileBinary":
            raise error_cls(message)

    parser.StartElementHandler = _on_start
    with open(path, "rb") as raw:
        head = raw.read(2)
        raw.seek(0)
        stream = gzip.GzipFile(fileobj=raw) if head == b"\x1f\x8b" else raw
        try:
            while chunk := stream.read(65536):
                parser.Parse(chunk, False)
            parser.Parse(b"", True)
        finally:
            if stream is not raw:
                stream.close()


def read_cortical_surface(path, cancel_check):
    if path.name.lower().endswith(".surf.gii"):
        try:
            _check_self_contained_gifti(
                path, MeshLoadError, "Use a self-contained GIFTI surface."
            )
            image = nib.load(path)
        except MeshLoadError:
            raise
        except (
            OSError, EOFError, ValueError, TypeError, KeyError, zlib.error,
            ExpatError, nib.filebasedimages.ImageFileError,
        ) as error:
            raise MeshLoadError(f"Could not read GIFTI surface: {error}") from error
        if not isinstance(image, nib.gifti.GiftiImage):
            raise MeshLoadError("Expected a valid GIFTI surface image.")
        external = nib.gifti.util.gifti_encoding_codes["External"]
        if any(array.encoding == external for array in image.darrays):
            raise MeshLoadError("Use a self-contained GIFTI surface.")
        point_arrays = image.get_arrays_from_intent("NIFTI_INTENT_POINTSET")
        tri_arrays = image.get_arrays_from_intent("NIFTI_INTENT_TRIANGLE")
        if len(point_arrays) != 1 or len(tri_arrays) != 1:
            raise MeshLoadError("GIFTI surface requires one pointset and one triangle array.")
        points_arr, triangles = point_arrays[0], tri_arrays[0]
        affine, auxiliary_transform = _gifti_transform(points_arr)
        vertices, faces = points_arr.data, triangles.data
        source = "gifti_surface"
        cortical_metadata = _extract_gifti_metadata(image, points_arr, auxiliary_transform)
    else:
        try:
            vertices, faces, info = nib.freesurfer.read_geometry(str(path), read_metadata=True)
        except (OSError, EOFError, ValueError, TypeError, struct.error) as error:
            raise MeshLoadError(f"Could not read FreeSurfer surface: {error}") from error
        if str(info.get("valid", "")).split()[:1] != ["1"]:
            raise MeshLoadError("FreeSurfer surface lacks valid volume geometry.")
        try:
            directions = np.column_stack([info[key] for key in ("xras", "yras", "zras")])
            cras = np.asarray(info["cras"], dtype=np.float64)
        except (KeyError, ValueError, TypeError) as error:
            raise MeshLoadError("FreeSurfer surface lacks complete volume axes.") from error
        if directions.shape != (3, 3) or cras.shape != (3,):
            raise MeshLoadError("Invalid FreeSurfer surface volume geometry.")
        # Scanner and tkregister affines share voxel sizes and volume centre.
        tkr_axes_inverse = np.array([[-1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
        affine = np.eye(4, dtype=np.float64)
        affine[:3, :3] = directions @ tkr_axes_inverse
        affine[:3, 3] = cras
        source = "freesurfer_surface"
        cortical_metadata = _extract_freesurfer_metadata(info, cras)
    if affine.shape != (4, 4):
        raise MeshLoadError("Invalid cortical surface transform.")
    try:
        metadata = mesh_space_metadata(source, ("RAS",), applied_affine=affine.ravel())
    except ValueError as error:
        raise MeshLoadError(str(error)) from error
    if (vertices is None or faces is None or vertices.ndim != 2
            or vertices.shape[1] != 3 or vertices.dtype.kind not in "iuf"
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
            or not faces.size or faces.min() < 0 or faces.max() >= len(vertices)):
        raise MeshLoadError("Invalid cortical surface points or triangles.")
    points_ras = _apply_affine_3d(affine, vertices)
    points = vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(points_ras), deep=True))
    cells = vtkCellArray()
    cells.SetData(3, numpy_to_vtkIdTypeArray(
        np.ascontiguousarray(faces, dtype=np.int64).ravel(), deep=True
    ))
    mesh = vtkPolyData()
    mesh.SetPoints(points)
    mesh.SetPolys(cells)
    bounds = _validate_polydata(mesh, cancel_check, allow_zero_area=True)
    result = {
        "path": str(path), "polydata": mesh, "point_count": len(vertices),
        "polygon_count": len(faces), "strip_count": 0, "source_bounds": bounds,
        "space_metadata": metadata,
    }
    if cortical_metadata:
        result["cortical_metadata"] = cortical_metadata
    return result
