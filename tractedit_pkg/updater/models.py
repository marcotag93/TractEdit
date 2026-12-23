# -*- coding: utf-8 -*-
"""Immutable data models for the Qt-free in-app updater core."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class InstallKind(str, Enum):
    """Detected TractEdit installation layout."""

    WINDOWS_INNO = "windows_inno"
    WINDOWS_PORTABLE = "windows_portable"
    LINUX_APPIMAGE = "linux_appimage"
    LINUX_DEB = "linux_deb"
    MACOS_APP_BUNDLE = "macos_app_bundle"
    SOURCE = "source"


class UpdateState(str, Enum):
    """State machine for in-app update download, verification, and handoff."""

    IDLE = "idle"
    CHECKING = "checking"
    AVAILABLE = "available"
    DOWNLOADING_CHECKSUMS = "downloading_checksums"
    DOWNLOADING_ASSET = "downloading_asset"
    VERIFYING = "verifying"
    READY_TO_RESTART = "ready_to_restart"
    HANDING_OFF = "handing_off"
    CANCELLED = "cancelled"
    FAILED = "failed"
    FALLBACK_BROWSER = "fallback_browser"


@dataclass(frozen=True)
class InstallManifest:
    """Validated contents of Windows .tractedit-install.json."""

    schema_version: int
    installer: str
    app_id: str
    version: str
    arch: str
    scope: str


@dataclass(frozen=True)
class InstallContext:
    """Resolved installation context and in-app update eligibility."""

    kind: InstallKind
    platform: str
    arch: str
    executable: Path
    install_root: Path
    can_in_app_update: bool
    reason: str = ""
    requires_elevation: bool = False
    manifest: InstallManifest | None = None
    appimage_registered: bool = False
    target_path: Path | None = None


@dataclass(frozen=True)
class ReleaseAsset:
    """Single published GitHub Release asset."""

    name: str
    download_url: str
    size: int
    state: str = "uploaded"
    content_type: str = ""
    sha256: str = ""


@dataclass(frozen=True)
class ReleasePlan:
    """Decision plan derived from a GitHub Release API response."""

    tag: str
    version: str
    release_url: str
    asset: ReleaseAsset | None
    checksums_asset: ReleaseAsset | None
    in_app_supported: bool
    fallback_reason: str = ""


@dataclass(frozen=True)
class VerificationReport:
    """Result of cryptographic and format checks on a downloaded package."""

    ok: bool
    sha256: str
    expected_sha256: str
    format_ok: bool
    detail: str = ""
    signature_verified: bool | None = None


@dataclass(frozen=True)
class HandoffSpec:
    """Detached helper launch specification for applying a verified update."""

    kind: InstallKind
    target_version: str
    command: tuple[str, ...]
    env: dict[str, str]
    script_path: Path | None
    staged_asset: Path
    status_path: Path
    log_path: Path | None
    working_dir: Path
    requires_elevation: bool = False
    fallback_command: str = ""


@dataclass(frozen=True)
class UpdateStatusRecord:
    """Persistent status record written before/after an update handoff."""

    status: str
    from_version: str
    to_version: str
    kind: str
    timestamp_utc: str
    message: str = ""
    log_path: str = ""
    asset_path: str = ""
    consumed: bool = False
