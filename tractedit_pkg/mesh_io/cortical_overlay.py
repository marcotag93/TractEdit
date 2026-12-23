"""Per-vertex FreeSurfer and GIFTI cortical measurements."""

from dataclasses import dataclass
import math
from pathlib import Path
import re
import threading
from typing import Any, Literal

import nibabel as nib
import numpy as np

from ..tractogram_arrays import _PALETTES
from .cortical import _check_self_contained_gifti

CORTICAL_COLORMAPS = ("grayscale", "coolwarm", "viridis", "hot")
CORTICAL_COLORMAP_LABELS = {
    "grayscale": "Grayscale",
    "coolwarm": "CoolWarm",
    "viridis": "Viridis",
    "hot": "Hot",
}
DEFAULT_CLIP_PERCENTILES = (2.0, 98.0)
_MIN_CLIP_VERTICES = 16
_MAX_LABEL_ENTRIES = 65536
_MAX_LABEL_TEXT_BYTES = 2 * 1024 * 1024
_OVERLAY_INFO_COMMON_KEYS = frozenset({
    "kind", "name", "metric_label", "unit", "colormap", "hemisphere",
})
_SCALAR_OVERLAY_INFO_KEYS = _OVERLAY_INFO_COMMON_KEYS | frozenset({
    "raw_range", "auto_range", "scalar_range", "manual_range",
})
_PARCELLATION_OVERLAY_INFO_KEYS = _OVERLAY_INFO_COMMON_KEYS | frozenset({
    "label_indices", "label_names",
})
_LUT_RGB_CACHE: dict[str, np.ndarray] = {}
_LUT_CACHE_LOCK = threading.Lock()

_HEMI_LEFT_RE = re.compile(
    r"(?:hemi[-_]l(?:h)?(?:[^a-z0-9]|$)|(?:^|[._\-/\\])lh(?:[._\-]|$)"
    r"|(?:^|[._\-])l\.(?:curv|sulc|thickness|annot|label|shape|func|pial|white|surf))"
)
_HEMI_RIGHT_RE = re.compile(
    r"(?:hemi[-_]r(?:h)?(?:[^a-z0-9]|$)|(?:^|[._\-/\\])rh(?:[._\-]|$)"
    r"|(?:^|[._\-])r\.(?:curv|sulc|thickness|annot|label|shape|func|pial|white|surf))"
)
_HEMI_HCP_LEFT_RE = re.compile(r"(?:^|[._\-/\\])L\.")
_HEMI_HCP_RIGHT_RE = re.compile(r"(?:^|[._\-/\\])R\.")
_PARCEL_HEMI_PREFIX_RE = re.compile(
    r"^(?:ctx[-_])?(?:lh|rh|l|r)[._\-\s]", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class CorticalOverlayData:
    """Validated per-vertex cortical overlay array with presentation metadata."""

    values: np.ndarray
    kind: Literal["scalar", "parcellation"]
    name: str
    metric_label: str
    unit: str
    colormap: str
    hemisphere: str | None = None
    label_indices: np.ndarray | None = None
    label_names: dict[int, str] | None = None
    raw_range: tuple[float, float] | None = None
    auto_range: tuple[float, float] | None = None


def _hemisphere_short(structure: str | None) -> str | None:
    if not structure or not isinstance(structure, str):
        return None
    lowered = structure.strip().lower()
    if "left" in lowered:
        return "LH"
    if "right" in lowered:
        return "RH"
    return None


def _infer_hemisphere(source_name: str | None, meta: dict | None = None) -> str | None:
    if isinstance(meta, dict):
        hemi = _hemisphere_short(meta.get("AnatomicalStructurePrimary"))
        if hemi:
            return hemi
    if not source_name:
        return None
    base_name = Path(source_name).name
    lowered = base_name.lower()
    if _HEMI_LEFT_RE.search(lowered) or _HEMI_HCP_LEFT_RE.search(base_name):
        return "LH"
    if _HEMI_RIGHT_RE.search(lowered) or _HEMI_HCP_RIGHT_RE.search(base_name):
        return "RH"
    return None


def _clean_metric_stem(source_name: str) -> str:
    name = Path(source_name).name
    lowered = name.lower()
    for suffix in (".shape.gii", ".func.gii", ".label.gii", ".annot"):
        if lowered.endswith(suffix):
            return name[: -len(suffix)] or name
    return name


def infer_overlay_preset(
    source_name: str, meta: dict | None = None
) -> tuple[str, str, str, str | None]:
    """Infer (colormap, metric_label, unit, hemisphere) from filename and header."""
    name = Path(source_name).name
    lowered = name.lower()
    meta_name = ""
    if isinstance(meta, dict):
        raw_meta_name = meta.get("Name")
        if isinstance(raw_meta_name, str):
            meta_name = raw_meta_name.strip()
    token = f"{lowered} {meta_name.lower()}"
    hemi = _infer_hemisphere(name, meta)

    if lowered.endswith(".curv") or "curv" in token:
        return ("grayscale", "Curvature", "mm⁻¹", hemi)
    if lowered.endswith(".sulc") or "sulc" in token:
        return ("coolwarm", "Sulcal depth", "mm", hemi)
    if lowered.endswith(".thickness") or "thickness" in token:
        return ("viridis", "Thickness", "mm", hemi)
    label = (
        meta_name
        if meta_name and meta_name.lower() != "node label"
        else _clean_metric_stem(name)
    )
    if any(key in token for key in ("density", "heatmap", "contribution", "tdi")):
        return ("hot", label, "", hemi)
    return ("viridis", label, "", hemi)


def _finite_number(value: Any) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        numeric = float(value)
    except OverflowError:
        return None
    return numeric if math.isfinite(numeric) else None


def compute_scalar_range(
    values,
    *,
    percentiles: tuple[float, float] | None = DEFAULT_CLIP_PERCENTILES,
    symmetric_zero: bool = False,
) -> tuple[float, float]:
    """Compute robust scalar display bounds, optionally zero-centered."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise ValueError("Overlay array contains no finite scalar values.")
    raw_min = float(finite.min())
    raw_max = float(finite.max())
    if percentiles is not None:
        if not isinstance(percentiles, (tuple, list)) or len(percentiles) != 2:
            raise ValueError("Invalid percentile range.")
        p_low = _finite_number(percentiles[0])
        p_high = _finite_number(percentiles[1])
        if p_low is None or p_high is None or not (0.0 <= p_low < p_high <= 100.0):
            raise ValueError("Invalid percentile range.")
        if finite.size >= _MIN_CLIP_VERTICES:
            low, high = (float(v) for v in np.percentile(finite, (p_low, p_high)))
            if not (np.isfinite(low) and np.isfinite(high) and low < high):
                low, high = raw_min, raw_max
        else:
            low, high = raw_min, raw_max
    else:
        low, high = raw_min, raw_max
    if symmetric_zero and raw_min < 0.0 < raw_max:
        bound = max(abs(low), abs(high))
        if bound <= 0.0:
            bound = max(abs(raw_min), abs(raw_max))
        low, high = -bound, bound
    return (float(low), float(high))


def _colormap_rgb(colormap: str) -> np.ndarray:
    with _LUT_CACHE_LOCK:
        cached = _LUT_RGB_CACHE.get(colormap)
    if cached is not None:
        return cached
    if colormap == "grayscale":
        ramp = np.linspace(0.0, 1.0, 256, dtype=np.float64)
        rgb = np.column_stack((ramp, ramp, ramp))
    elif colormap == "viridis":
        rgb = np.frombuffer(_PALETTES["viridis"], dtype=np.uint8).reshape(256, 3) / 255.0
    elif colormap == "coolwarm":
        from vtkmodules.vtkRenderingCore import vtkColorTransferFunction

        ctf = vtkColorTransferFunction()
        ctf.SetColorSpaceToDiverging()
        ctf.AddRGBPoint(0.0, 0.230, 0.299, 0.754)
        ctf.AddRGBPoint(1.0, 0.706, 0.016, 0.150)
        rgb = np.array([ctf.GetColor(i / 255.0) for i in range(256)], dtype=np.float64)
    elif colormap == "hot":
        t = np.linspace(0.0, 1.0, 256, dtype=np.float64)
        r = np.clip(t / 0.365079, 0.0, 1.0)
        g = np.clip((t - 0.365079) / (0.746032 - 0.365079), 0.0, 1.0)
        b = np.clip((t - 0.746032) / (1.0 - 0.746032), 0.0, 1.0)
        rgb = np.column_stack((r, g, b))
    else:
        raise ValueError(f"Unsupported cortical colormap: {colormap}")
    rgb.flags.writeable = False
    with _LUT_CACHE_LOCK:
        _LUT_RGB_CACHE.setdefault(colormap, rgb)
        return _LUT_RGB_CACHE[colormap]


def build_cortical_lut(colormap: str, low: float, high: float):
    """Build a 256-entry neuroimaging vtkLookupTable for scalar cortical overlays."""
    from vtkmodules.vtkCommonCore import vtkLookupTable

    if colormap not in CORTICAL_COLORMAPS:
        raise ValueError(f"Unsupported cortical colormap: {colormap}")
    low_f = _finite_number(low)
    high_f = _finite_number(high)
    if low_f is None or high_f is None or low_f > high_f:
        raise ValueError("Invalid scalar display range.")
    rgb = _colormap_rgb(colormap)
    lut = vtkLookupTable()
    lut.SetNumberOfTableValues(len(rgb))
    lut.Build()
    for index, color in enumerate(rgb):
        lut.SetTableValue(index, float(color[0]), float(color[1]), float(color[2]), 1.0)
    lut.SetTableRange(low_f, high_f)
    lut.SetNanColor(0.5, 0.5, 0.5, 1.0)
    return lut


def validate_overlay(overlay, point_count=None):
    if isinstance(overlay, str):
        if not overlay or len(overlay) > 4096:
            raise ValueError("Invalid vertex array name.")
        return
    if not isinstance(overlay, np.ndarray) or not (
        (overlay.ndim == 1 and overlay.dtype == np.float32 and np.isfinite(overlay).all())
        or (overlay.ndim == 2 and overlay.shape[1] == 4 and overlay.dtype == np.uint8)
    ):
        raise ValueError("Invalid cortical overlay array.")
    if point_count is not None and len(overlay) != point_count:
        raise ValueError("Overlay must contain one value per mesh vertex.")


def _valid_scalar_pair(value: Any) -> bool:
    if not isinstance(value, tuple) or len(value) != 2:
        return False
    low = _finite_number(value[0])
    high = _finite_number(value[1])
    return low is not None and high is not None and low <= high


def copy_overlay_info(info: dict[str, Any]) -> dict[str, Any]:
    """Return a snapshot copy of cortical_overlay_info safe for session capture."""
    copied = dict(info)
    if isinstance(copied.get("label_names"), dict):
        copied["label_names"] = dict(copied["label_names"])
    return copied


def validate_overlay_info(info: Any, overlay: Any, point_count: int | None = None) -> None:
    """Validate bounded cortical overlay presentation metadata for session I/O."""
    if not isinstance(info, dict):
        raise ValueError("Invalid cortical overlay metadata.")
    kind = info.get("kind")
    if kind == "scalar":
        expected_keys = _SCALAR_OVERLAY_INFO_KEYS
    elif kind == "parcellation":
        expected_keys = _PARCELLATION_OVERLAY_INFO_KEYS
    else:
        raise ValueError("Invalid cortical overlay metadata kind.")
    if set(info) != expected_keys:
        raise ValueError("Invalid cortical overlay metadata fields.")
    if (
        not isinstance(info["name"], str)
        or len(info["name"]) > 4096
        or not isinstance(info["metric_label"], str)
        or not info["metric_label"]
        or len(info["metric_label"]) > 4096
        or not isinstance(info["unit"], str)
        or len(info["unit"]) > 64
        or info["colormap"] not in CORTICAL_COLORMAPS
        or info["hemisphere"] not in (None, "LH", "RH")
    ):
        raise ValueError("Invalid cortical overlay metadata values.")
    if kind == "scalar":
        if not (
            isinstance(overlay, str)
            or (
                isinstance(overlay, np.ndarray)
                and overlay.ndim == 1
                and overlay.dtype == np.float32
            )
        ):
            raise ValueError("Scalar overlay metadata requires a scalar cortical overlay.")
        if (
            not _valid_scalar_pair(info["raw_range"])
            or not _valid_scalar_pair(info["auto_range"])
            or not _valid_scalar_pair(info["scalar_range"])
            or type(info["manual_range"]) is not bool
        ):
            raise ValueError("Invalid scalar cortical overlay range metadata.")
        return
    if not (
        isinstance(overlay, np.ndarray)
        and overlay.ndim == 2
        and overlay.shape[1] == 4
        and overlay.dtype == np.uint8
    ):
        raise ValueError("Parcellation metadata requires an RGBA cortical overlay.")
    label_indices = info["label_indices"]
    if (
        not isinstance(label_indices, np.ndarray)
        or label_indices.ndim != 1
        or label_indices.dtype.kind not in "iu"
        or len(label_indices) != len(overlay)
        or (point_count is not None and len(label_indices) != point_count)
    ):
        raise ValueError("Invalid parcellation label indices.")
    label_names = info["label_names"]
    if not isinstance(label_names, dict) or len(label_names) > _MAX_LABEL_ENTRIES:
        raise ValueError("Invalid parcellation label names.")
    total_bytes = 0
    for key, label in label_names.items():
        if (
            type(key) is not int
            or not -(2**63) <= key < 2**63
            or not isinstance(label, str)
            or len(label) > 4096
        ):
            raise ValueError("Invalid parcellation label entry.")
        total_bytes += len(label.encode("utf-8"))
        if total_bytes > _MAX_LABEL_TEXT_BYTES:
            raise ValueError("Parcellation label names exceed session limits.")


def validate_overlay_for_mesh(
    mesh, overlay, overlay_info: dict[str, Any] | None = None
) -> None:
    """Validate overlay compatibility with a mesh without building a throwaway mapper."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonCore import VTK_UNSIGNED_CHAR

    validate_overlay(overlay, mesh.GetNumberOfPoints())
    if overlay_info is not None:
        validate_overlay_info(overlay_info, overlay, point_count=mesh.GetNumberOfPoints())
    if isinstance(overlay, str):
        scalars = mesh.GetPointData().GetArray(overlay)
        if (
            scalars is None
            or scalars.GetNumberOfTuples() != mesh.GetNumberOfPoints()
            or scalars.GetNumberOfComponents() not in (1, 3, 4)
            or (
                scalars.GetNumberOfComponents() in (3, 4)
                and scalars.GetDataType() != VTK_UNSIGNED_CHAR
            )
        ):
            raise ValueError("Invalid embedded vertex array.")
        if (
            isinstance(overlay_info, dict)
            and overlay_info.get("kind") == "scalar"
            and scalars.GetNumberOfComponents() != 1
        ):
            raise ValueError("Invalid embedded scalar vertex array.")
        if scalars.GetNumberOfComponents() == 1 and not (
            isinstance(overlay_info, dict) and overlay_info.get("kind") == "scalar"
        ):
            compute_scalar_range(vtk_to_numpy(scalars))


def overlay_mapper(
    mesh,
    overlay,
    *,
    colormap: str = "viridis",
    scalar_range: tuple[float, float] | None = None,
    clip_percentiles: tuple[float, float] | None = DEFAULT_CLIP_PERCENTILES,
):
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonCore import VTK_UNSIGNED_CHAR
    from vtkmodules.vtkCommonDataModel import vtkPolyData
    from vtkmodules.vtkRenderingCore import vtkPolyDataMapper

    display = vtkPolyData()
    display.ShallowCopy(mesh)
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(display)
    if overlay is None:
        mapper.ScalarVisibilityOff()
        return mapper
    validate_overlay(overlay, mesh.GetNumberOfPoints())
    fields = display.GetPointData()
    if isinstance(overlay, str):
        scalars = fields.GetArray(overlay)
        if (
            scalars is None
            or scalars.GetNumberOfTuples() != mesh.GetNumberOfPoints()
            or scalars.GetNumberOfComponents() not in (1, 3, 4)
            or (
                scalars.GetNumberOfComponents() in (3, 4)
                and scalars.GetDataType() != VTK_UNSIGNED_CHAR
            )
        ):
            raise ValueError("Invalid embedded vertex array.")
        fields.SetActiveScalars(overlay)
    else:
        scalars = numpy_to_vtk(overlay, deep=True)
        fields.SetScalars(scalars)
    if scalars.GetNumberOfComponents() == 1:
        if scalar_range is not None:
            if not isinstance(scalar_range, (tuple, list)) or len(scalar_range) != 2:
                raise ValueError("Invalid scalar display range.")
            low = _finite_number(scalar_range[0])
            high = _finite_number(scalar_range[1])
            if low is None or high is None or low > high:
                raise ValueError("Invalid scalar display range.")
        else:
            raw = overlay if isinstance(overlay, np.ndarray) else vtk_to_numpy(scalars)
            low, high = compute_scalar_range(
                raw,
                percentiles=clip_percentiles,
                symmetric_zero=(colormap == "coolwarm"),
            )
        lut = build_cortical_lut(colormap, low, high)
        mapper.SetColorModeToMapScalars()
        mapper.SetLookupTable(lut)
        mapper.SetScalarRange(low, high)
        mapper.UseLookupTableScalarRangeOn()
        mapper.InterpolateScalarsBeforeMappingOn()
        mapper._has_vertex_transparency = False
    else:
        mapper.SetColorModeToDirectScalars()
        if scalars.GetNumberOfComponents() == 4:
            rgba_arr = overlay if isinstance(overlay, np.ndarray) else vtk_to_numpy(scalars)
            mapper._has_vertex_transparency = bool(np.any(rgba_arr[:, 3] < 255))
        else:
            mapper._has_vertex_transparency = False
    mapper.ScalarVisibilityOn()
    return mapper


def read_overlay_data(path, point_count) -> CorticalOverlayData:
    """Read FreeSurfer or GIFTI cortical overlay with colour, label and preset info."""
    path = Path(path)
    lower_name = path.name.lower()
    if path.suffix.lower() == ".annot":
        values, table, names = nib.freesurfer.read_annot(str(path))
        if (
            table is None
            or table.ndim != 2
            or table.shape[1] < 4
            or np.any((table[:, :4] < 0) | (table[:, :4] > 255))
        ):
            raise ValueError("Annotation file lacks a valid RGBA colour table.")
        if len(table) + 1 > _MAX_LABEL_ENTRIES:
            raise ValueError("Annotation colour table exceeds supported label limit.")
        palette = {i: (*row[:3], 255 - row[3]) for i, row in enumerate(table)}
        palette[-1] = (128, 128, 128, 255)
        label_names: dict[int, str] = {-1: "unknown"}
        for idx, raw_name in enumerate(names or ()):
            if idx >= len(table):
                break
            decoded = (
                raw_name.decode("utf-8", errors="replace").strip()
                if isinstance(raw_name, (bytes, bytearray))
                else str(raw_name).strip()
            )
            label_names[idx] = (decoded[:4096] if decoded else f"Label {idx}")
        meta = None
    elif lower_name.endswith(".label.gii"):
        _check_self_contained_gifti(
            path, ValueError, "Use a self-contained GIFTI label overlay."
        )
        try:
            image = nib.load(path)
        except KeyError as error:
            raise ValueError(f"Invalid GIFTI label metadata: {error}") from error
        if not isinstance(image, nib.gifti.GiftiImage):
            raise ValueError("Expected a valid GIFTI label overlay.")
        external = nib.gifti.util.gifti_encoding_codes["External"]
        if any(array.encoding == external for array in image.darrays):
            raise ValueError("Use a self-contained GIFTI label overlay.")
        arrays = image.get_arrays_from_intent("NIFTI_INTENT_LABEL")
        if len(arrays) != 1 or image.labeltable is None:
            raise ValueError("GIFTI label overlay requires one label array and colour table.")
        values = np.asarray(arrays[0].data)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.ndim != 1 or values.dtype.kind not in "iuf":
            raise ValueError("GIFTI label overlay requires a single 1D numeric label array.")
        if len(image.labeltable.labels) > _MAX_LABEL_ENTRIES:
            raise ValueError("GIFTI label table exceeds supported label limit.")
        palette = {}
        label_names = {}
        for label in image.labeltable.labels:
            rgba = np.asarray(label.rgba, dtype=float)
            if not np.all(np.isfinite(rgba) & (rgba >= 0) & (rgba <= 1)):
                raise ValueError("Invalid GIFTI label colour.")
            key = int(label.key)
            if not -(2**63) <= key < 2**63:
                raise ValueError("GIFTI label key is out of supported range.")
            palette[key] = np.rint(255 * rgba)
            label_text = (label.label or "").strip() if isinstance(label.label, str) else ""
            label_names[key] = (label_text[:4096] if label_text else f"Label {key}")
        meta = {**(image.meta or {}), **(arrays[0].meta or {})}
    elif lower_name.endswith((".shape.gii", ".func.gii")):
        _check_self_contained_gifti(
            path, ValueError, "Use a self-contained GIFTI scalar overlay."
        )
        try:
            image = nib.load(path)
        except KeyError as error:
            raise ValueError(f"Invalid GIFTI scalar metadata: {error}") from error
        if not isinstance(image, nib.gifti.GiftiImage):
            raise ValueError("Expected a valid GIFTI scalar overlay.")
        external = nib.gifti.util.gifti_encoding_codes["External"]
        if any(array.encoding == external for array in image.darrays):
            raise ValueError("Use a self-contained GIFTI scalar overlay.")
        if len(image.darrays) != 1:
            raise ValueError("GIFTI scalar overlay requires a single scalar data array.")
        arr = image.darrays[0]
        disallowed = {
            nib.nifti1.intent_codes[code]
            for code in ("NIFTI_INTENT_POINTSET", "NIFTI_INTENT_TRIANGLE", "NIFTI_INTENT_LABEL")
        }
        if arr.intent in disallowed:
            raise ValueError("GIFTI scalar overlay requires a continuous scalar array.")
        values = np.asarray(arr.data)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.ndim != 1 or values.dtype.kind not in "iuf":
            raise ValueError("GIFTI scalar overlay requires a single 1D numeric scalar array.")
        palette = None
        label_names = None
        meta = {**(image.meta or {}), **(arr.meta or {})}
    else:
        values = nib.freesurfer.read_morph_data(str(path))
        palette = None
        label_names = None
        meta = None

    if values.shape != (point_count,):
        raise ValueError("Overlay must contain one finite value per mesh vertex.")
    if palette is None:
        values = np.ascontiguousarray(values, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Overlay must contain one finite value per mesh vertex.")
        colormap, metric_label, unit, hemi = infer_overlay_preset(path.name, meta)
        raw_range = (float(values.min()), float(values.max()))
        auto_range = compute_scalar_range(
            values, symmetric_zero=(colormap == "coolwarm")
        )
        return CorticalOverlayData(
            values=values,
            kind="scalar",
            name=path.name,
            metric_label=metric_label,
            unit=unit,
            colormap=colormap,
            hemisphere=hemi,
            raw_range=raw_range,
            auto_range=auto_range,
        )
    if not np.isfinite(values).all():
        raise ValueError("Overlay must contain one finite value per mesh vertex.")
    keys, inverse = np.unique(values, return_inverse=True)
    if any(key not in palette for key in keys):
        raise ValueError("Overlay references an undefined label.")
    rgba = np.asarray([palette[key] for key in keys], dtype=np.uint8)[inverse]
    label_indices = np.ascontiguousarray(np.rint(values), dtype=np.int64)
    if sum(len(v.encode("utf-8")) for v in label_names.values()) > _MAX_LABEL_TEXT_BYTES:
        raise ValueError("Overlay label names exceed supported text limit.")
    hemi = _infer_hemisphere(path.name, meta)
    return CorticalOverlayData(
        values=rgba,
        kind="parcellation",
        name=path.name,
        metric_label=_clean_metric_stem(path.name),
        unit="",
        colormap="viridis",
        hemisphere=hemi,
        label_indices=label_indices,
        label_names=label_names,
    )


def read_overlay(path, point_count):
    return read_overlay_data(path, point_count).values


def _format_scalar_value(value: float) -> str:
    if not np.isfinite(value):
        return "NaN"
    if value == 0.0 or abs(value) >= 0.01:
        return f"{value:.2f}"
    return f"{value:.4g}"


def format_vertex_overlay_readout(layer: dict[str, Any], vertex_id: int) -> str | None:
    """Format a concise per-vertex parcel or scalar readout for 3D hover info."""
    if vertex_id is None or vertex_id < 0 or vertex_id >= layer.get("point_count", 0):
        return None
    if "cortical_overlay" not in layer:
        return None
    overlay = layer["cortical_overlay"]
    info = layer.get("cortical_overlay_info")
    if isinstance(info, dict) and info.get("kind") == "parcellation":
        label_indices = info.get("label_indices")
        label_names = info.get("label_names")
        if label_indices is None or vertex_id >= len(label_indices):
            return None
        key = int(label_indices[vertex_id])
        region = (
            label_names.get(key) if isinstance(label_names, dict) else None
        ) or f"Label {key}"
        cortical_meta = layer.get("cortical_metadata") or {}
        hemi = (
            info.get("hemisphere")
            or _hemisphere_short(cortical_meta.get("hemisphere"))
            or _infer_hemisphere(layer.get("display_name"))
        )
        if hemi and not _PARCEL_HEMI_PREFIX_RE.match(region):
            return f"{hemi} · {region}"
        return region
    scalar_val: float | None = None
    if isinstance(overlay, np.ndarray) and overlay.ndim == 1 and vertex_id < len(overlay):
        scalar_val = float(overlay[vertex_id])
    elif isinstance(overlay, str):
        polydata = layer.get("polydata")
        if polydata is not None:
            arr = polydata.GetPointData().GetArray(overlay)
            if (
                arr is not None
                and arr.GetNumberOfComponents() == 1
                and vertex_id < arr.GetNumberOfTuples()
            ):
                scalar_val = float(arr.GetTuple1(vertex_id))
    if scalar_val is None:
        return None
    label = (
        info.get("metric_label")
        if isinstance(info, dict) and info.get("metric_label")
        else (overlay if isinstance(overlay, str) else "Overlay")
    )
    unit = info.get("unit", "") if isinstance(info, dict) else ""
    formatted = _format_scalar_value(scalar_val)
    return f"{label}: {formatted} {unit}" if unit else f"{label}: {formatted}"
