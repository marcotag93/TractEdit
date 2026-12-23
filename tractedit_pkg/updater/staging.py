# -*- coding: utf-8 -*-
"""Updater staging directories, orphan cleanup, and atomic status records."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Iterable, Mapping

from .models import InstallContext, InstallKind, UpdateStatusRecord


STATE_DIR_ENV_VAR = "TRACTEDIT_UPDATER_STATE_DIR"
STATUS_FILENAME = "update-status.json"
_VALID_STATUSES = frozenset(
    {"pending", "succeeded", "failed", "cancelled", "rolled_back"}
)


def _is_inside(candidate: Path, parent: Path | None) -> bool:
    if parent is None:
        return False
    try:
        candidate.resolve().relative_to(parent.resolve())
        return True
    except (OSError, ValueError):
        return False


def _validate_basename(filename: str) -> str:
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or filename in (".", "..")
        or ".." in filename
    ):
        raise ValueError(f"Unsafe staging filename: {filename!r}")
    return filename


def updater_state_dir(
    context: InstallContext | None = None,
    *,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
) -> Path:
    """Return dedicated updater cache/state directory outside install/_MEIPASS."""
    mapping = os.environ if env is None else env
    override = mapping.get(STATE_DIR_ENV_VAR, "").strip()
    if override:
        base = Path(override)
    else:
        active_platform = (
            context.platform
            if context is not None
            else (sys.platform if platform is None else platform)
        )
        if active_platform == "win32":
            local_app = mapping.get("LOCALAPPDATA", "").strip()
            root = (
                Path(local_app)
                if local_app
                else Path.home() / "AppData" / "Local"
            )
            base = root / "TractEdit" / "updater"
        elif active_platform == "darwin":
            base = Path.home() / "Library" / "Caches" / "TractEdit" / "updater"
        else:
            xdg_cache = mapping.get("XDG_CACHE_HOME", "").strip()
            root = (
                Path(xdg_cache)
                if xdg_cache and Path(xdg_cache).is_absolute()
                else Path.home() / ".cache"
            )
            base = root / "tractedit" / "updater"

    meipass_raw = getattr(sys, "_MEIPASS", None)
    meipass = Path(meipass_raw) if meipass_raw else None
    if _is_inside(base, meipass):
        raise ValueError(
            f"Updater state directory must not reside inside _MEIPASS: {base}"
        )
    if (
        context is not None
        and context.kind != InstallKind.SOURCE
        and context.kind != InstallKind.LINUX_APPIMAGE
        and _is_inside(base, context.install_root)
    ):
        raise ValueError(
            f"Updater state directory must not reside inside installation root: {base}"
        )
    return base


def asset_staging_dir(
    context: InstallContext,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Return the download staging directory for the target installation kind."""
    if context.kind == InstallKind.LINUX_APPIMAGE and context.target_path is not None:
        return context.target_path.parent
    return updater_state_dir(context, env=env)


def part_path_for(staging_dir: Path, filename: str) -> Path:
    """Return temporary partial-download path for filename inside staging_dir."""
    safe = _validate_basename(filename)
    return staging_dir / f".{safe}.part"


def staged_asset_path(
    context: InstallContext,
    staging_dir: Path,
    filename: str,
) -> Path:
    """Return the verified staged path before handoff swaps or executes it."""
    safe = _validate_basename(filename)
    if context.kind == InstallKind.LINUX_APPIMAGE:
        return staging_dir / f".{safe}.staged"
    return staging_dir / safe


def status_file_path(state_dir: Path) -> Path:
    """Return path to update-status.json inside state_dir."""
    return state_dir / STATUS_FILENAME


def utc_now_iso() -> str:
    """Return compact UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_status_record(path: Path, record: UpdateStatusRecord) -> None:
    """Write UpdateStatusRecord atomically using sibling temp + os.replace."""
    if record.status not in _VALID_STATUSES:
        raise ValueError(f"Unknown update status: {record.status!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked status file: {path}")
    payload = (
        json.dumps(asdict(record), indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=".update-status-",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def read_status_record(path: Path) -> UpdateStatusRecord | None:
    """Read UpdateStatusRecord, returning None when absent or malformed."""
    try:
        if path.is_symlink() or not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None
    if not isinstance(raw, dict):
        return None
    status = raw.get("status")
    if status not in _VALID_STATUSES:
        return None
    try:
        return UpdateStatusRecord(
            status=status,
            from_version=str(raw.get("from_version", "")),
            to_version=str(raw.get("to_version", "")),
            kind=str(raw.get("kind", "")),
            timestamp_utc=str(raw.get("timestamp_utc", "")),
            message=str(raw.get("message", "")),
            log_path=str(raw.get("log_path", "")),
            asset_path=str(raw.get("asset_path", "")),
            consumed=bool(raw.get("consumed", False)),
        )
    except (TypeError, ValueError):
        return None


def mark_status_consumed(path: Path) -> UpdateStatusRecord | None:
    """Mark an existing status record as consumed and persist atomically."""
    record = read_status_record(path)
    if record is None or record.consumed:
        return record
    updated = UpdateStatusRecord(
        status=record.status,
        from_version=record.from_version,
        to_version=record.to_version,
        kind=record.kind,
        timestamp_utc=record.timestamp_utc,
        message=record.message,
        log_path=record.log_path,
        asset_path=record.asset_path,
        consumed=True,
    )
    write_status_record(path, updated)
    return updated


def cleanup_bundle_backup(bundle: Path) -> None:
    if bundle.suffix != ".app" or bundle.is_symlink() or not bundle.is_dir():
        return
    backup = bundle.with_name(bundle.name + ".bak")
    if backup.is_dir() and not backup.is_symlink():
        shutil.rmtree(backup)


def cleanup_stale_files(
    directories: Iterable[Path],
    *,
    remove_parts: bool = True,
    remove_baks: bool = False,
    min_age_seconds: float = 0.0,
) -> list[Path]:
    """Remove stale .part or completed .bak remnants safely without following links."""
    removed: list[Path] = []
    now = time.time()
    seen: set[Path] = set()
    for directory in directories:
        try:
            resolved_dir = directory.resolve()
        except OSError:
            continue
        if resolved_dir in seen or not resolved_dir.is_dir():
            continue
        seen.add(resolved_dir)
        try:
            entries = list(resolved_dir.iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_symlink() or not entry.is_file():
                    continue
                name = entry.name
                is_part = (
                    remove_parts
                    and name.startswith(".")
                    and name.endswith(".part")
                )
                is_bak = remove_baks and name.endswith(".bak") and "TractEdit" in name
                if not (is_part or is_bak):
                    continue
                if (
                    min_age_seconds > 0
                    and (now - entry.stat().st_mtime) < min_age_seconds
                ):
                    continue
                entry.unlink()
                removed.append(entry)
            except OSError:
                continue
    return removed
