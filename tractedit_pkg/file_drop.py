# -*- coding: utf-8 -*-
"""Pure-Python file classification for drag-and-drop and recent-file lists."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Literal, Sequence

from . import SESSION_EXTENSION

MAX_RECENT_FILES = 10
RECENT_FILES_SETTINGS_KEY = "recent/files"

BUNDLE_SUFFIXES = (".trk", ".tck", ".trx", ".vtk")
NIFTI_SUFFIXES = (".nii.gz", ".nii")
MESH_SUFFIXES = (".obj", ".ply", ".pial", ".white", ".surf.gii")
POLYLINE_SUFFIXES = (".csv",)
VTP_SUFFIX = ".vtp"

_VTP_PROBE_BYTES = 65536
_VTP_POLYS_RE = re.compile(rb'NumberOf(?:Polys|Strips)\s*=\s*["\'](\d+)["\']')
_VTP_LINES_RE = re.compile(rb'NumberOfLines\s*=\s*["\'](\d+)["\']')
_LEGACY_SESSION_RE = re.compile(rf"{re.escape(SESSION_EXTENSION)}-[^./\\]+$")


@dataclass
class DroppedFiles:
    """Categorized local file paths extracted from a drop event."""

    sessions: list[str] = field(default_factory=list)
    nifti: list[str] = field(default_factory=list)
    bundles: list[str] = field(default_factory=list)
    meshes: list[str] = field(default_factory=list)
    polylines: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)

    @property
    def supported_count(self) -> int:
        return (
            len(self.sessions)
            + len(self.nifti)
            + len(self.bundles)
            + len(self.meshes)
            + len(self.polylines)
        )

    @property
    def has_supported(self) -> bool:
        return self.supported_count > 0


def _lower_path(path: str) -> str:
    return str(path).strip().lower()


def _is_session_path(low_path: str) -> bool:
    return low_path.endswith(SESSION_EXTENSION) or bool(
        _LEGACY_SESSION_RE.search(low_path)
    )


def is_supported_drop_path(path: str) -> bool:
    """Return True if the filename has a supported TractEdit drop extension."""
    low = _lower_path(path)
    return (
        _is_session_path(low)
        or low.endswith(NIFTI_SUFFIXES)
        or low.endswith(BUNDLE_SUFFIXES)
        or low.endswith(MESH_SUFFIXES)
        or low.endswith(POLYLINE_SUFFIXES)
        or low.endswith(VTP_SUFFIX)
    )


def probe_vtp_kind(path: str) -> Literal["mesh", "bundle"]:
    """Inspect a VTP header to distinguish surface meshes from tractograms."""
    try:
        with open(path, "rb") as stream:
            head = stream.read(_VTP_PROBE_BYTES)
    except OSError:
        return "bundle"
    poly_counts = [int(match.group(1)) for match in _VTP_POLYS_RE.finditer(head)]
    if any(count > 0 for count in poly_counts):
        return "mesh"
    line_counts = [int(match.group(1)) for match in _VTP_LINES_RE.finditer(head)]
    if any(count > 0 for count in line_counts):
        return "bundle"
    return "bundle"


def classify_dropped_paths(
    paths: Sequence[str], *, check_exists: bool = True
) -> DroppedFiles:
    """Classify and deduplicate local file paths for multi-file drag-and-drop."""
    result = DroppedFiles()
    seen: set[str] = set()
    for raw in paths:
        if not raw:
            continue
        path = os.path.abspath(str(raw))
        key = os.path.normcase(path)
        if key in seen:
            continue
        seen.add(key)
        if check_exists and not os.path.isfile(path):
            continue
        low = path.lower()
        if _is_session_path(low):
            result.sessions.append(path)
        elif low.endswith(NIFTI_SUFFIXES):
            result.nifti.append(path)
        elif low.endswith(BUNDLE_SUFFIXES):
            result.bundles.append(path)
        elif low.endswith(MESH_SUFFIXES):
            result.meshes.append(path)
        elif low.endswith(POLYLINE_SUFFIXES):
            result.polylines.append(path)
        elif low.endswith(VTP_SUFFIX):
            if check_exists and probe_vtp_kind(path) == "mesh":
                result.meshes.append(path)
            else:
                result.bundles.append(path)
        else:
            result.unsupported.append(path)
    return result


def recent_file_kind(path: str) -> str:
    """Return a concise category label for an entry in Open Recent."""
    low = _lower_path(path)
    if _is_session_path(low):
        return "Session"
    if low.endswith(NIFTI_SUFFIXES):
        return "Image"
    if low.endswith(MESH_SUFFIXES):
        return "Mesh"
    if low.endswith(BUNDLE_SUFFIXES):
        return "Bundle"
    if low.endswith(VTP_SUFFIX):
        return "VTP"
    return "File"


def normalize_recent_paths(
    paths: Sequence[str], *, limit: int = MAX_RECENT_FILES
) -> list[str]:
    """Deduplicate and cap persisted recent file paths."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        if not isinstance(raw, str) or not raw.strip():
            continue
        normalized = str(Path(raw.strip()))
        key = os.path.normcase(os.path.abspath(normalized))
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(normalized)
        if len(cleaned) >= limit:
            break
    return cleaned


def add_recent_path(
    existing: Sequence[str], path: str, *, limit: int = MAX_RECENT_FILES
) -> list[str]:
    """Prepend a path to the recent list, moving duplicates to the front."""
    if not isinstance(path, str) or not path.strip():
        return normalize_recent_paths(existing, limit=limit)
    resolved = str(Path(path.strip()).resolve())
    return normalize_recent_paths([resolved, *existing], limit=limit)
