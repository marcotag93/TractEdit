# -*- coding: utf-8 -*-
"""Versioned, non-executable session archives and source verification."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from datetime import datetime
import json
import math
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
import threading
from typing import Any, Callable, TypedDict
import unicodedata
import zipfile

import numpy as np

from .. import SESSION_EXTENSION, __version__
from ..transactional_io import staged_new_output, staged_output
from .mesh import MAX_MESH_LAYERS, mesh_source_id, validate_mesh_document
from .mesh_texture import MAX_TEXTURE_ASSETS, texture_asset_role

FORMAT = "tractedit-session"
SCHEMA_VERSION = 19


def _has_roi_criteria(state):
    modes = state.get("roi_states") if isinstance(state, dict) else None
    return isinstance(modes, dict) and any(
        isinstance(flags, dict) and ("or_group" in flags or "endpoints" in flags)
        for flags in modes.values()
    )


def _has_slice_contours(views, state):
    if not isinstance(views, dict) or "slice_contour_meshes" not in views:
        return False
    ids = views["slice_contour_meshes"]
    meshes = {record["id"] for record in state.get("mesh_layers", [])}
    if (not isinstance(ids, list) or not ids or any(type(key) is not str for key in ids)
            or len(set(ids)) != len(ids) or set(ids) - meshes):
        raise SessionError("Invalid slice contour mesh IDs")
    return True


BLOCK_BYTES = 4 * 1024 * 1024
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_ARRAY_BYTES = 2 * 1024**3
MAX_PAYLOAD_BYTES = 8 * 1024**3
MAX_MEMBERS = 10000
MAX_SEARCH_DEPTH = 6
MAX_SEARCH_ENTRIES = 10000
_SKIP_SEARCH_DIRS = frozenset(
    {".git", "__pycache__", "node_modules", ".venv", ".svn", ".hg"}
)
TIMESTAMP_PATTERN = r"\d{8}_\d{6}_\d{6}(?:_\d+)?"


def timestamped_path(path: str) -> Path:
    """Choose a new local-time session name without accumulating timestamps."""
    base = Path(path)
    if base.name.endswith(SESSION_EXTENSION):
        stem = base.name[: -len(SESSION_EXTENSION)]
        stem = re.sub(rf"_{TIMESTAMP_PATTERN}$", "", stem)
    else:
        stem = re.sub(
            rf"{re.escape(SESSION_EXTENSION)}-{TIMESTAMP_PATTERN}$", "", base.name
        )
    stem = stem or "session"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    candidate = base.with_name(f"{stem}_{stamp}{SESSION_EXTENSION}")
    sequence = 1
    while candidate.exists():
        candidate = base.with_name(f"{stem}_{stamp}_{sequence}{SESSION_EXTENSION}")
        sequence += 1
    return candidate


class SessionError(ValueError):
    """An invalid or unreproducible session."""


class SessionCancelled(Exception):
    """Cooperative cancellation before publication."""


class SourceResolutionError(SessionError):
    """Sources that could not be verified, with the already decoded document."""

    def __init__(self, document, issues, missing=None):
        self.document = document
        self.issues = issues
        self.missing = missing or {}
        super().__init__("Cannot verify session sources: " + "; ".join(issues.values()))


class VerifiedDocument(dict):
    """Ephemeral verification receipts; never serialized as session settings."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.verified_sources = {}
        self.missing_sources = {}
        self.resolution_mode = None
        self.filters_recomputed = False
        self._verified_intsets = {}
        self._mesh_validated = False
        self._trusted_for_prepare = False


def source_stamp(path):
    stat = Path(path).stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def checked_fingerprint(path, cancelled=lambda: False, progress=lambda text: None):
    before = source_stamp(path)
    record = fingerprint(path, cancelled, progress)
    if source_stamp(path) != before:
        raise SessionError(f"Source changed while verifying: {path}")
    return record, before


class SourceRecord(TypedDict):
    path: str
    size: int
    sha256: str


class SessionDocument(TypedDict):
    sources: dict[str, SourceRecord]
    state: dict[str, Any]
    views: dict[str, Any]


def checkpoint(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise SessionCancelled()


def fingerprint(
    path: str,
    cancelled: Callable[[], bool] = lambda: False,
    progress: Callable[[str], None] = lambda message: None,
) -> SourceRecord:
    """Hash a stable regular file with bounded temporary memory."""
    source = Path(path).resolve(strict=True)
    if not source.is_file():
        raise SessionError(f"Source is not a regular file: {source}")
    digest = hashlib.sha256()
    buffer = bytearray(BLOCK_BYTES)
    view = memoryview(buffer)
    with source.open("rb") as stream:
        before = os.fstat(stream.fileno())
        count = 0
        while True:
            checkpoint(cancelled)
            read_count = stream.readinto(buffer)
            if not read_count:
                break
            digest.update(view[:read_count])
            count += read_count
            progress(f"Verifying {source.name}: {count}/{before.st_size} bytes")
        after = os.fstat(stream.fileno())
    current = source.stat()

    def identity(stat):
        return stat.st_size, stat.st_mtime_ns, stat.st_ino

    if identity(before) != identity(after) or identity(after) != identity(current):
        raise SessionError(f"Source changed while reading: {source}")
    return {"path": str(source), "size": count, "sha256": digest.hexdigest()}


def validate_sources(sources):
    fixed_roles = {
        "tractogram",
        "anatomy",
        "parcellation",
        "odf",
    }
    if (
        not isinstance(sources, dict)
        or len(sources) > len(fixed_roles) + MAX_MESH_LAYERS + MAX_TEXTURE_ASSETS
        or any(
            role not in fixed_roles and mesh_source_id(role) is None
            and not texture_asset_role(role) for role in sources
        )
    ):
        raise SessionError("Invalid source table")
    for record in sources.values():
        if not isinstance(record, dict) or set(record) != {"path", "size", "sha256"}:
            raise SessionError("Invalid source record")
        if (
            not isinstance(record["path"], str)
            or not (
                PurePosixPath(record["path"]).is_absolute()
                or PureWindowsPath(record["path"]).is_absolute()
            )
            or type(record["size"]) is not int
            or record["size"] < 0
            or not isinstance(record["sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None
        ):
            raise SessionError("Session sources must use absolute paths")


def _source_filename(record_path: str) -> tuple[str, bool]:
    original = PureWindowsPath(record_path)
    windows_path = original.is_absolute()
    if not windows_path:
        original = PurePosixPath(record_path)
    return original.name, windows_path


def _normalize_filename(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def _index_session_directory(
    directory: Path, cancelled: Callable[[], bool]
) -> tuple[dict[str, list[Path]], dict[str, list[Path]]]:
    exact: dict[str, list[Path]] = {}
    folded: dict[str, list[Path]] = {}
    queue: deque[tuple[Path, int]] = deque([(directory, 0)])
    visited = 0
    while queue and visited < MAX_SEARCH_ENTRIES:
        checkpoint(cancelled)
        current, depth = queue.popleft()
        try:
            with os.scandir(current) as scanner:
                entries = sorted(scanner, key=lambda entry: entry.name)
        except OSError:
            continue
        for entry in entries:
            visited += 1
            if visited & 255 == 0:
                checkpoint(cancelled)
            try:
                if entry.is_dir(follow_symlinks=False):
                    if depth < MAX_SEARCH_DEPTH and entry.name not in _SKIP_SEARCH_DIRS:
                        queue.append((Path(entry.path), depth + 1))
                elif entry.is_file(follow_symlinks=True):
                    item = Path(entry.path)
                    exact.setdefault(entry.name, []).append(item)
                    folded.setdefault(_normalize_filename(entry.name), []).append(item)
            except OSError:
                continue
            if visited >= MAX_SEARCH_ENTRIES:
                break
    return exact, folded


def _verify_candidate(
    candidate: Path,
    record: SourceRecord,
    hash_cache: dict[tuple[str, tuple], SourceRecord],
    cancelled: Callable[[], bool],
    progress: Callable[[str], None],
    *,
    cache_lock: threading.Lock | None = None,
    inflight: dict[tuple[str, tuple], threading.Event] | None = None,
):
    checkpoint(cancelled)
    try:
        resolved = candidate.resolve(strict=True)
        if not resolved.is_file():
            return None, None
        stamp = source_stamp(resolved)
        if stamp[2] != record["size"]:
            return None, "content has changed (SHA-256 mismatch)"
        key = (str(resolved), stamp)
        if cache_lock is None:
            actual = hash_cache.get(key)
            if actual is None:
                actual, stamp = checked_fingerprint(resolved, cancelled, progress)
                hash_cache[(str(resolved), stamp)] = actual
        else:
            actual = None
            while actual is None:
                checkpoint(cancelled)
                with cache_lock:
                    actual = hash_cache.get(key)
                    if actual is not None:
                        break
                    waiter = inflight.get(key) if inflight is not None else None
                    if waiter is None:
                        owner = threading.Event()
                        if inflight is not None:
                            inflight[key] = owner
                        waiter = None
                if waiter is not None:
                    while not waiter.wait(0.02):
                        checkpoint(cancelled)
                    with cache_lock:
                        actual = hash_cache.get(key)
                    if actual is not None:
                        break
                    stamp = source_stamp(resolved)
                    if stamp[2] != record["size"]:
                        return None, "content has changed (SHA-256 mismatch)"
                    key = (str(resolved), stamp)
                    continue
                computed = None
                computed_stamp = None
                try:
                    computed, computed_stamp = checked_fingerprint(
                        resolved, cancelled, progress
                    )
                finally:
                    with cache_lock:
                        if computed is not None:
                            hash_cache[(str(resolved), computed_stamp)] = computed
                        if inflight is not None and inflight.get(key) is owner:
                            inflight.pop(key, None)
                        owner.set()
                actual, stamp = computed, computed_stamp
        if (actual["size"], actual["sha256"]) != (record["size"], record["sha256"]):
            return None, "content has changed (SHA-256 mismatch)"
        return (actual, stamp), None
    except OSError as error:
        return None, str(error)


def _merge_reason(current: str, update: str | None) -> str:
    if update is None or current == "content has changed (SHA-256 mismatch)":
        return current
    return update


def resolve_session_sources(
    document,
    session_path,
    cancelled=lambda: False,
    progress=lambda text: None,
    *,
    allow_partial=False,
):
    """Resolve identical sources: original paths first, then session folder tree."""
    validate_sources(document["sources"])
    sources = document["sources"]
    if not sources:
        if isinstance(document, VerifiedDocument):
            document.verified_sources = {}
            document.missing_sources = {}
            document.resolution_mode = "original"
        return document
    directory = Path(session_path).resolve().parent
    hash_cache: dict[tuple[str, tuple], SourceRecord] = {}
    meta = {role: _source_filename(record["path"]) for role, record in sources.items()}

    # Stage 1: verify original absolute paths.
    stage1: dict[str, tuple[SourceRecord, tuple]] = {}
    stage1_reasons: dict[str, str] = {}
    stage1_roles: list[str] = []
    for role in sources:
        _, windows_path = meta[role]
        # Never interpret another OS's absolute path against the local cwd/drive.
        if windows_path == (os.name == "nt"):
            stage1_roles.append(role)
        else:
            stage1_reasons[role] = "missing or changed"

    if len(stage1_roles) == 1:
        role = stage1_roles[0]
        match, reason = _verify_candidate(
            Path(sources[role]["path"]),
            sources[role],
            hash_cache,
            cancelled,
            progress,
        )
        if match is not None:
            stage1[role] = match
        else:
            stage1_reasons[role] = reason or "missing or changed"
    elif len(stage1_roles) > 1:
        cache_lock = threading.Lock()
        progress_lock = threading.Lock()
        inflight: dict[tuple[str, tuple], threading.Event] = {}
        abort = threading.Event()

        def stage_cancelled() -> bool:
            return bool(cancelled()) or abort.is_set()

        def stage_progress(text: str) -> None:
            with progress_lock:
                progress(text)

        def verify_role(role: str):
            try:
                return _verify_candidate(
                    Path(sources[role]["path"]),
                    sources[role],
                    hash_cache,
                    stage_cancelled,
                    stage_progress,
                    cache_lock=cache_lock,
                    inflight=inflight,
                )
            except BaseException:
                abort.set()
                raise

        workers = min(4, len(stage1_roles))
        first_error = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {role: pool.submit(verify_role, role) for role in stage1_roles}
            for role in stage1_roles:
                try:
                    match, reason = futures[role].result()
                except SessionCancelled as error:
                    abort.set()
                    if first_error is None:
                        first_error = error
                except Exception as error:
                    abort.set()
                    if first_error is None or isinstance(first_error, SessionCancelled):
                        first_error = error
                else:
                    if match is not None:
                        stage1[role] = match
                    else:
                        stage1_reasons[role] = reason or "missing or changed"
        if first_error is not None:
            raise first_error

    if len(stage1) == len(sources):
        document["sources"] = {role: match[0] for role, match in stage1.items()}
        if isinstance(document, VerifiedDocument):
            document.verified_sources = {
                role: (match[0].copy(), match[1]) for role, match in stage1.items()
            }
            document.missing_sources = {}
            document.resolution_mode = "original"
        return document

    # Stage 2: reconstruct the session tree by filename inside the session folder.
    stage2: dict[str, tuple[SourceRecord, tuple]] = {}
    stage2_reasons: dict[str, str] = {}
    dir_index = None
    for role, record in sources.items():
        filename, _ = meta[role]
        tried: set[str] = set()
        reason = "missing or changed"
        direct = directory / filename
        tried.add(os.path.normcase(os.path.abspath(direct)))
        matched, update = _verify_candidate(
            direct, record, hash_cache, cancelled, progress
        )
        if matched is None:
            reason = _merge_reason(reason, update)
            if dir_index is None:
                dir_index = _index_session_directory(directory, cancelled)
            exact_map, folded_map = dir_index
            for candidate in (
                *exact_map.get(filename, ()),
                *folded_map.get(_normalize_filename(filename), ()),
            ):
                norm = os.path.normcase(os.path.abspath(candidate))
                if norm in tried:
                    continue
                tried.add(norm)
                matched, update = _verify_candidate(
                    candidate, record, hash_cache, cancelled, progress
                )
                if matched is not None:
                    break
                reason = _merge_reason(reason, update)
        if matched is not None:
            stage2[role] = matched
        else:
            stage2_reasons[role] = reason

    if len(stage2) == len(sources):
        document["sources"] = {role: match[0] for role, match in stage2.items()}
        if isinstance(document, VerifiedDocument):
            document.verified_sources = {
                role: (match[0].copy(), match[1]) for role, match in stage2.items()
            }
            document.missing_sources = {}
            document.resolution_mode = "session_folder"
        return document

    # Stage 3: prioritize session-folder matches, fall back to original paths.
    resolved, verified, issues, missing = {}, {}, {}, {}
    for role, record in sources.items():
        filename, _ = meta[role]
        if role in stage2:
            actual, stamp = stage2[role]
            resolved[role] = actual
            verified[role] = (actual.copy(), stamp)
        elif role in stage1:
            actual, stamp = stage1[role]
            resolved[role] = actual
            verified[role] = (actual.copy(), stamp)
        else:
            r2 = stage2_reasons.get(role, "missing or changed")
            r1 = stage1_reasons.get(role, "missing or changed")
            reason = (
                "content has changed (SHA-256 mismatch)"
                if "content has changed (SHA-256 mismatch)" in (r2, r1)
                else r2 if r2 != "missing or changed" else r1
            )
            issues[role] = f"{role}: {record['path']} — {reason}"
            missing[role] = {
                "role": role,
                "filename": filename,
                "original_path": record["path"],
                "reason": reason,
            }
    document["sources"] = {**sources, **resolved}
    if isinstance(document, VerifiedDocument):
        document.verified_sources = verified
        document.missing_sources = missing
        document.resolution_mode = "partial" if issues else "mixed"
    if issues and not allow_partial:
        raise SourceResolutionError(document, issues, missing)
    return document


def _numeric(array: np.ndarray) -> None:
    if array.dtype.kind not in "biufc" or array.dtype.hasobject or array.ndim > 8:
        raise SessionError(
            "Only numeric arrays of at most eight dimensions are allowed"
        )


class _CheckedWriter:
    def __init__(self, stream, cancelled):
        self.stream = stream
        self.cancelled = cancelled

    def write(self, data):
        view = memoryview(data).cast("B")
        for start in range(0, len(view), BLOCK_BYTES):
            checkpoint(self.cancelled)
            self.stream.write(view[start : start + BLOCK_BYTES])
        return len(view)


def _validate_trx_groups(document):
    from ..trx_groups import valid_group_name

    state = document["state"]
    source = document["sources"].get("tractogram")
    if not source or Path(source["path"]).suffix.lower() != ".trx":
        raise SessionError("TRX groups require their source tractogram")
    groups = state.get("authored_trx_groups", {})
    names = state.get("trx_group_filter", ())
    deleted = state.get("deleted_trx_groups", set())
    if not isinstance(deleted, set) or any(
        not isinstance(name, str) or not name for name in deleted
    ) or ("deleted_trx_groups" in state and not deleted):
        raise SessionError("Invalid deleted TRX groups")
    count = state.get("streamline_count")
    if not isinstance(groups, dict) or type(count) is not int or count < 0:
        raise SessionError("Invalid TRX group inventory")
    for name, ids in groups.items():
        if (not valid_group_name(name) or not isinstance(ids, np.ndarray)
                or ids.ndim != 1 or ids.dtype.kind not in "iu" or not ids.size
                or int(ids[0]) < 0 or int(ids[-1]) >= count
                or np.any(ids[1:] <= ids[:-1])):
            raise SessionError("Invalid authored TRX group")
    if (len({name.casefold() for name in groups}) != len(groups)
            or not isinstance(names, (tuple, list))
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names) or not (groups or names or deleted)):
        raise SessionError("Invalid TRX group names")


def _validate_length_filter(document):
    from ..streamline_length import validate_length_bounds

    if "tractogram" not in document["sources"]:
        raise SessionError("Length filtering requires its tractogram")
    try:
        validate_length_bounds(document["state"]["length_bounds"])
    except (ValueError, OverflowError) as error:
        raise SessionError(str(error)) from error


def write_session(
    path,
    document,
    cancelled=lambda: False,
    progress=lambda text: None,
    *,
    overwrite: bool = False,
):
    """Publish one complete archive, leaving an existing destination on failure."""
    if overwrite and os.path.islink(path):
        raise SessionError("A session cannot overwrite a symbolic link")
    destination = Path(path).resolve()
    validate_sources(document["sources"])
    validate_mesh_document(document)
    state, views = document.get("state"), document.get("views")
    has_meshes = isinstance(state, dict) and bool(state.get("mesh_layers"))
    schema = 2
    if has_meshes:
        schema = (
            8 if any("polylines" in r for r in state["mesh_layers"])
            else 6 if any("bounding_box" in r.get("presentation", {})
                                  for r in state["mesh_layers"])
            else 5 if any("presentation" in r for r in state["mesh_layers"])
            or "components" in views["mesh_tree"]
            else 4 if any("texture" in r for r in state["mesh_layers"]) else 3
        )
    if isinstance(state, dict) and (
        "standalone_polylines" in state or any(
            any("line_width" in line for line in layer.get("polylines", []))
            for layer in state.get("mesh_layers", [])
        )
    ):
        schema = 9
    if has_meshes:
        hierarchical = any(r.get("parent_id") is not None for r in state["mesh_layers"])
        if hierarchical:
            schema = 10
        records = [
            dict(record, parent_id=record.get("parent_id")) if hierarchical else
            {key: value for key, value in record.items() if key != "parent_id"}
            for record in state["mesh_layers"]
        ]
        state = dict(state, mesh_layers=records)
        document = dict(document, state=state)
    has_regions = has_meshes and any(
        "region" in line for layer in state["mesh_layers"] for line in layer.get("polylines", ())
    )
    if has_regions:
        schema = 12
    if has_meshes or schema == 9:
        validate_mesh_document(document, schema)
    if isinstance(state, dict) and "surface_mapping_recipe" in state:
        from .surface_mapping import validate_recipe

        validate_recipe(state["surface_mapping_recipe"], state)
        if not has_meshes or "tractogram" not in document["sources"]:
            raise SessionError("Surface mapping recipes require mesh and tractogram sources")
        schema = max(schema, 7)
        validate_mesh_document(document, schema)
    if isinstance(state, dict) and "scalar_display" in state:
        from ..tractogram_arrays import validate_scalar_display

        try:
            validate_scalar_display(state["scalar_display"])
        except ValueError as error:
            raise SessionError(str(error)) from error
        schema = max(schema, 11)
    if isinstance(state, dict) and "length_bounds" in state:
        _validate_length_filter(document)
        schema = 13
        if has_meshes:
            validate_mesh_document(document, schema)
    if isinstance(state, dict) and "other_surface_mapping_recipes" in state:
        from .surface_mapping import validate_other_recipes
        validate_other_recipes(state)
        if "tractogram" not in document["sources"]:
            raise SessionError("Multi-mesh mapping requires a tractogram")
        schema = 14
    contours = _has_slice_contours(views, state)
    if _has_roi_criteria(state) or contours:
        schema = 14
    if isinstance(state, dict) and ("sampled_maps" in state or "streamline_style" in state):
        schema = 15
    if isinstance(state, dict) and ("authored_trx_groups" in state or "trx_group_filter" in state):
        schema = 16
    if isinstance(state, dict) and "deleted_trx_groups" in state:
        schema = 17
    if schema >= 16:
        _validate_trx_groups(document)
    if isinstance(state, dict) and "odf_basis_type" in state:
        if state["odf_basis_type"] != "descoteaux07" or "odf" not in document["sources"]:
            raise SessionError("Invalid ODF basis or missing ODF source")
        schema = 18
    if has_meshes and any("cortical_overlay_info" in r for r in state["mesh_layers"]):
        schema = 19
        validate_mesh_document(document, schema)
    payload = {k: v for k, v in document.items() if k != "sources"}
    if not has_meshes:
        if isinstance(state, dict):
            payload["state"] = {k: v for k, v in state.items() if k != "mesh_layers"}
        if isinstance(views, dict):
            payload["views"] = {k: v for k, v in views.items() if k != "mesh_tree"}
    for record in document["sources"].values():
        source = Path(record["path"])
        if destination == source or (
            destination.exists()
            and source.exists()
            and os.path.samefile(destination, source)
        ):
            raise SessionError("A session cannot overwrite a source file")
    stage_context = staged_output if overwrite else staged_new_output
    with stage_context(destination) as staged:
        with zipfile.ZipFile(
            staged, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
        ) as archive:
            counter = 0
            payload_bytes = 0

            def encode(value):
                nonlocal counter, payload_bytes
                checkpoint(cancelled)
                if isinstance(value, np.ndarray):
                    _numeric(value)
                    if value.nbytes > MAX_ARRAY_BYTES or counter >= MAX_MEMBERS - 1:
                        raise SessionError("Session array or member limit exceeded")
                    payload_bytes += value.nbytes + 256
                    if payload_bytes > MAX_PAYLOAD_BYTES:
                        raise SessionError("Session payload limit exceeded")
                    name = f"arrays/{counter}.npy"
                    counter += 1
                    progress(f"Writing {name}")
                    with archive.open(name, "w", force_zip64=True) as stream:
                        np.lib.format.write_array(
                            _CheckedWriter(stream, cancelled), value, allow_pickle=False
                        )
                    return {"array": name}
                if isinstance(value, np.generic):
                    return encode(value.item())
                if isinstance(value, dict):
                    return {
                        "mapping": [[encode(k), encode(v)] for k, v in value.items()]
                    }
                if isinstance(value, (set, tuple)):
                    kind = "set" if isinstance(value, set) else "tuple"
                    if kind == "set" and all(
                        type(v) is int or isinstance(v, np.integer) for v in value
                    ):
                        try:
                            packed = np.fromiter(
                                value, dtype=np.int64, count=len(value)
                            )
                        except OverflowError:
                            pass
                        else:
                            return {"intset": encode(packed)}
                    return {kind: [encode(v) for v in value]}
                if isinstance(value, list):
                    return [encode(v) for v in value]
                if value is None or type(value) in (str, int, bool):
                    return value
                if type(value) is float and math.isfinite(value):
                    return value
                raise SessionError(f"Unsupported session value: {type(value).__name__}")

            manifest = {
                "format": FORMAT,
                "schema": schema,
                "application_version": __version__,
                "conventions": (
                    "RASmm; ROI>0; Descoteaux07; native-reference-grid"
                    if isinstance(state, dict) and state.get("odf_basis_type") == "descoteaux07"
                    else "RASmm; ROI>0; MRtrix3/Tournier; native-reference-grid"
                ),
                "sources": document["sources"],
                "payload": encode(payload),
            }
            data = json.dumps(manifest, ensure_ascii=False, allow_nan=False).encode(
                "utf8"
            )
            if len(data) > MAX_MANIFEST_BYTES:
                raise SessionError("Session manifest is too large")
            if (
                sum(entry.file_size for entry in archive.infolist()) + len(data)
                > MAX_PAYLOAD_BYTES
            ):
                raise SessionError("Session payload limit exceeded")
            archive.writestr("manifest.json", data)
        checkpoint(cancelled)


def read_session(
    path,
    cancelled=lambda: False,
    progress=lambda text: None,
    *,
    verify=True,
):
    """Validate an archive before decoding bounded, non-pickled arrays."""
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        physical_size = Path(path).stat().st_size
        if (
            len(entries) > MAX_MEMBERS
            or sum(entry.file_size for entry in entries) > MAX_PAYLOAD_BYTES
        ):
            raise SessionError("Session payload or member limit exceeded")
        names = [entry.filename for entry in entries]
        name_set = set(names)
        if len(names) != len(name_set) or "manifest.json" not in name_set:
            raise SessionError("Duplicate members or missing manifest")
        for entry in entries:
            name = entry.filename
            valid_array = (
                name.startswith("arrays/")
                and name.endswith(".npy")
                and name[7:-4].isdigit()
            )
            if name != "manifest.json" and not valid_array:
                raise SessionError(f"Invalid archive member: {name}")
            if (
                entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or entry.flag_bits & 1
            ):
                raise SessionError("Unsupported compression or encryption")
            if valid_array and entry.file_size > MAX_ARRAY_BYTES + 65536:
                raise SessionError("Session array limit exceeded")
            if (
                entry.compress_type == zipfile.ZIP_STORED
                and entry.compress_size != entry.file_size
            ):
                raise SessionError("Invalid stored member size")
        if archive.getinfo("manifest.json").file_size > MAX_MANIFEST_BYTES:
            raise SessionError("Session manifest is too large")

        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise SessionError("Duplicate JSON key")
                result[key] = value
            return result

        with archive.open("manifest.json") as stream:
            payload = stream.read(MAX_MANIFEST_BYTES + 1)
        if len(payload) > MAX_MANIFEST_BYTES:
            raise SessionError("Session manifest is too large")
        manifest = json.loads(payload, object_pairs_hook=pairs)
        if (
            not isinstance(manifest, dict)
            or manifest.get("format") != FORMAT
            or type(manifest.get("schema")) is not int
            or not 1 <= manifest["schema"] <= SCHEMA_VERSION
        ):
            raise SessionError("Unsupported session format or schema version")
        if manifest["schema"] == 1 and (
            any(entry.compress_type != zipfile.ZIP_STORED for entry in entries)
            or sum(entry.file_size for entry in entries) > physical_size
        ):
            raise SessionError("Invalid legacy stored archive")
        application_version = manifest.get("application_version")
        if not isinstance(application_version, str) or not application_version:
            raise SessionError("Invalid application version metadata")
        validate_sources(manifest.get("sources"))
        used = {"manifest.json"}
        verified_intsets: dict[int, tuple[int, int, int]] = {}

        def decode(value, depth=0):
            checkpoint(cancelled)
            if depth > 40:
                raise SessionError("Session nesting limit exceeded")

            def descend(v):
                return decode(v, depth + 1)

            if isinstance(value, list):
                return [descend(v) for v in value]
            if not isinstance(value, dict):
                if isinstance(value, float) and not math.isfinite(value):
                    raise SessionError("Nonfinite session setting")
                return value
            if len(value) != 1:
                raise SessionError("Invalid value encoding")
            kind, body = next(iter(value.items()))
            if kind == "array":
                if body not in name_set or body in used or body == "manifest.json":
                    raise SessionError("Invalid array reference")
                used.add(body)
                progress(f"Reading {body}")
                with archive.open(body) as stream:
                    version = np.lib.format.read_magic(stream)
                    if version not in ((1, 0), (2, 0)):
                        raise SessionError("Unsupported NumPy header")
                    width = 2 if version == (1, 0) else 4
                    start = stream.tell()
                    if int.from_bytes(stream.read(width), "little") > 10000:
                        raise SessionError("Session array header limit exceeded")
                    stream.seek(start)
                    if version == (1, 0):
                        shape, fortran, dtype = np.lib.format.read_array_header_1_0(
                            stream
                        )
                    else:
                        shape, fortran, dtype = np.lib.format.read_array_header_2_0(
                            stream
                        )
                    if dtype.kind not in "biufc" or dtype.hasobject or len(shape) > 8:
                        raise SessionError("Unsafe array dtype or dimensions")
                    size = math.prod(shape) * dtype.itemsize
                    if size != archive.getinfo(body).file_size - stream.tell():
                        raise SessionError("Array shape does not match its payload")
                    if size > MAX_ARRAY_BYTES:
                        raise SessionError("Session array limit exceeded")
                    result = np.empty(shape, dtype=dtype, order="F" if fortran else "C")
                    target = memoryview(result.ravel(order="K")).cast("B")
                    for start in range(0, size, BLOCK_BYTES):
                        checkpoint(cancelled)
                        block = stream.read(min(BLOCK_BYTES, size - start))
                        if len(block) != min(BLOCK_BYTES, size - start):
                            raise SessionError("Truncated array")
                        target[start : start + len(block)] = block
                    if stream.read(1):
                        raise SessionError("Trailing array payload")
                    return result
            if kind in ("mapping", "tuple", "set") and not isinstance(body, list):
                raise SessionError("Invalid session container")
            if kind == "mapping":
                result = {}
                for key, item in body:
                    key = descend(key)
                    if key in result:
                        raise SessionError("Duplicate mapping key")
                    result[key] = descend(item)
                return result
            if kind == "tuple":
                return tuple(descend(v) for v in body)
            if kind == "set":
                return set(descend(v) for v in body)
            if kind == "intset":
                array = descend(body)
                if (
                    not isinstance(array, np.ndarray)
                    or array.ndim != 1
                    or array.dtype != np.int64
                ):
                    raise SessionError("Invalid index set")
                result = set(array.tolist())
                if array.size:
                    verified_intsets[id(result)] = (
                        len(result), int(array.min()), int(array.max())
                    )
                else:
                    verified_intsets[id(result)] = (0, 0, -1)
                return result
            raise SessionError("Unknown value encoding")

        try:
            document = decode(manifest["payload"])
        except SessionError:
            raise
        except (TypeError, ValueError) as error:
            raise SessionError("Invalid session payload") from error
        if name_set != used or not isinstance(document, dict):
            raise SessionError("Unreferenced archive members or invalid document")
        document = VerifiedDocument(document)
        document._verified_intsets = verified_intsets
        document["sources"] = manifest["sources"]
        state = document.get("state", {})
        if not isinstance(state, dict):
            if manifest["schema"] > 2:
                raise SessionError("Invalid session state")
            state = {}
        validate_mesh_document(document, manifest["schema"])
        document._mesh_validated = True
        multi_mesh = "other_surface_mapping_recipes" in state
        if multi_mesh:
            from .surface_mapping import validate_other_recipes
            validate_other_recipes(state)
            if "tractogram" not in document["sources"]:
                raise SessionError("Multi-mesh mapping requires a tractogram")
        contours = _has_slice_contours(document.get("views"), state)
        has_groups = "authored_trx_groups" in state or "trx_group_filter" in state
        has_group_deletions = "deleted_trx_groups" in state
        has_overlay_info = isinstance(state, dict) and any(
            isinstance(r, dict) and "cortical_overlay_info" in r
            for r in state.get("mesh_layers", [])
        )
        if has_overlay_info != (manifest["schema"] == 19):
            raise SessionError("Cortical overlay metadata requires session schema 19")
        if manifest["schema"] < 19 and ("odf_basis_type" in state) != (manifest["schema"] == 18):
            raise SessionError("Explicit ODF basis requires session schema 18")
        if "odf_basis_type" in state and (
            state["odf_basis_type"] != "descoteaux07" or "odf" not in document["sources"]
        ):
            raise SessionError("Invalid ODF basis or missing ODF source")
        if manifest["schema"] < 18 and has_group_deletions != (manifest["schema"] == 17):
            raise SessionError("TRX group deletions require session schema 17")
        if manifest["schema"] < 17 and has_groups != (manifest["schema"] == 16):
            raise SessionError("TRX group edits require session schema 16")
        if has_groups or has_group_deletions:
            _validate_trx_groups(document)
        if manifest["schema"] < 16 and ("sampled_maps" in state or "streamline_style" in state) != (manifest["schema"] == 15):
            raise SessionError("Streamline maps and geometry settings require session schema 15")
        if manifest["schema"] < 15 and (_has_roi_criteria(state) or multi_mesh or contours) != (manifest["schema"] == 14):
            raise SessionError("Dissection settings require session schema 14")
        if manifest["schema"] < 14 and ("length_bounds" in state) != (manifest["schema"] == 13):
            raise SessionError("Streamline length filtering requires session schema 13")
        if "length_bounds" in state:
            _validate_length_filter(document)
        if manifest["schema"] < 12 and ("scalar_display" in state) != (manifest["schema"] == 11):
            raise SessionError("Scalar component display requires session schema 11")
        if "scalar_display" in state:
            from ..tractogram_arrays import validate_scalar_display

            try:
                validate_scalar_display(state["scalar_display"])
            except ValueError as error:
                raise SessionError(str(error)) from error
        if "surface_mapping_recipe" in state:
            from .surface_mapping import validate_recipe

            if (
                manifest["schema"] < 7
                or "tractogram" not in document["sources"]
            ):
                raise SessionError("Surface mapping recipes require session schema 7 and sources")
            validate_recipe(state["surface_mapping_recipe"], state)
        elif manifest["schema"] == 7:
            raise SessionError("Missing schema 7 surface mapping recipe")
        if manifest["schema"] == 8:
            from ..mesh.polylines import normalize_legacy_polylines

            state["mesh_layers"] = [
                dict(layer, polylines=normalize_legacy_polylines(layer["polylines"]))
                if "polylines" in layer else layer
                for layer in state.get("mesh_layers", [])
            ]
        if manifest["schema"] < 10 and isinstance(state, dict):
            for record in state.get("mesh_layers", []):
                record["parent_id"] = None
        if (
            isinstance(document.get("state"), dict)
            and "streamline_count" in document["state"]
        ):
            document["state"].setdefault("mesh_layers", [])
            if isinstance(document.get("views"), dict):
                document["views"].setdefault(
                    "mesh_tree", {"items": {}, "current": None, "expanded": True}
                )
        if verify:
            resolve_session_sources(document, path, cancelled, progress)
        return document
