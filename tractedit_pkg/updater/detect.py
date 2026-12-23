# -*- coding: utf-8 -*-
"""Deterministic detection of TractEdit installation layout (Qt-free)."""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import platform as platform_mod
import plistlib
import re
import subprocess
import sys
import tempfile
from typing import Callable, Mapping

from .. import linux_appimage_integration as appimage_core
from .models import InstallContext, InstallKind, InstallManifest


INNO_APP_ID = "{C7C6BD8E-6F52-430E-B8BB-CB82DA0F1AA9}"
INSTALL_MANIFEST_FILENAME = ".tractedit-install.json"
MACOS_BUNDLE_ID = "com.tractedit.app"
DEB_PACKAGE_NAME = "tractedit"
_MAX_MANIFEST_BYTES = 64 * 1024
_GUID_RE = re.compile(
    r"^\{[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-"
    r"[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\}$"
)


def normalize_arch(machine: str | None = None) -> str:
    """Normalize CPU architecture strings across Windows, Linux, and macOS."""
    raw = (platform_mod.machine() if machine is None else machine).strip().lower()
    if raw in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if raw in ("arm64", "aarch64"):
        return "arm64"
    return raw or "unknown"


def read_install_manifest(
    path: Path,
) -> tuple[InstallManifest | None, str]:
    """Read and validate .tractedit-install.json without raising on corrupt input."""
    try:
        if path.is_symlink():
            return None, "Install manifest must not be a symbolic link."
        if not path.is_file():
            return None, ""
        size = path.stat().st_size
        if size <= 0 or size > _MAX_MANIFEST_BYTES:
            return None, "Install manifest size is invalid."
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError) as exc:
        return None, f"Could not parse install manifest: {exc}"

    if not isinstance(raw, dict):
        return None, "Install manifest root must be a JSON object."

    schema_version = raw.get("schema_version")
    installer = raw.get("installer")
    app_id = raw.get("app_id")
    version = raw.get("version")
    arch = raw.get("arch")
    scope = raw.get("scope")

    if (
        type(schema_version) is not int
        or schema_version != 1
        or installer != "inno_setup"
        or not isinstance(app_id, str)
        or not _GUID_RE.fullmatch(app_id)
        or not isinstance(version, str)
        or not version.strip()
        or arch != "x64"
        or scope not in ("user", "machine")
    ):
        return None, "Install manifest fields are missing or invalid."

    return (
        InstallManifest(
            schema_version=schema_version,
            installer=installer,
            app_id=app_id.upper(),
            version=version.strip(),
            arch=arch,
            scope=scope,
        ),
        "",
    )


def parse_install_manifest(path: Path) -> InstallManifest | None:
    """Return a validated InstallManifest or None if missing/malformed."""
    manifest, _ = read_install_manifest(path)
    return manifest


def _is_dir_writable(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    statvfs = getattr(os, "statvfs", None)
    st_rdonly = getattr(os, "ST_RDONLY", 0)
    if statvfs is not None and st_rdonly:
        try:
            if statvfs(directory).f_flag & st_rdonly:
                return False
        except OSError:
            return False
    try:
        fd, probe = tempfile.mkstemp(dir=directory, prefix=".tractedit-write-probe-")
    except OSError:
        return False
    try:
        os.close(fd)
    finally:
        try:
            os.unlink(probe)
        except OSError:
            pass
    return True


def _default_windows_inno_registry_lookup(app_id: str) -> Path | None:
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except ImportError:
        return None
    subkey = (
        rf"Software\Microsoft\Windows\CurrentVersion\Uninstall\{app_id}_is1"
    )
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as key:
            value, _ = winreg.QueryValueEx(key, "InstallLocation")
            if isinstance(value, str) and value.strip():
                return Path(value.strip())
    except OSError:
        return None
    return None


def _default_dpkg_query(package_name: str) -> str | None:
    try:
        result = subprocess.run(
            ["dpkg-query", "-W", "-f=${Status}", package_name],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _paths_match(left: Path, right: Path) -> bool:
    try:
        return os.path.normcase(str(left.resolve())) == os.path.normcase(
            str(right.resolve())
        )
    except OSError:
        return os.path.normcase(str(left)) == os.path.normcase(str(right))


def _detect_windows(
    exe_path: Path,
    arch: str,
    *,
    registry_lookup: Callable[[str], Path | None],
    writable_checker: Callable[[Path], bool],
) -> InstallContext:
    install_root = exe_path.parent
    manifest_path = install_root / INSTALL_MANIFEST_FILENAME
    manifest, manifest_error = read_install_manifest(manifest_path)

    if manifest_error:
        return InstallContext(
            kind=InstallKind.WINDOWS_PORTABLE,
            platform="win32",
            arch=arch,
            executable=exe_path,
            install_root=install_root,
            can_in_app_update=False,
            reason=(
                "Installation metadata is invalid; "
                "update manually from GitHub Releases."
            ),
        )

    is_inno = manifest is not None and manifest.app_id == INNO_APP_ID
    if not is_inno and manifest is None:
        reg_location = registry_lookup(INNO_APP_ID)
        if reg_location is not None and _paths_match(reg_location, install_root):
            is_inno = True

    if not is_inno:
        return InstallContext(
            kind=InstallKind.WINDOWS_PORTABLE,
            platform="win32",
            arch=arch,
            executable=exe_path,
            install_root=install_root,
            can_in_app_update=False,
            reason=(
                "Portable ZIP installations are updated manually from GitHub Releases."
            ),
        )

    if arch != "x86_64":
        return InstallContext(
            kind=InstallKind.WINDOWS_INNO,
            platform="win32",
            arch=arch,
            executable=exe_path,
            install_root=install_root,
            can_in_app_update=False,
            reason=f"In-app Windows updates require x64 (detected {arch}).",
            manifest=manifest,
            target_path=install_root,
        )

    writable = writable_checker(install_root)
    if not writable:
        return InstallContext(
            kind=InstallKind.WINDOWS_INNO,
            platform="win32",
            arch=arch,
            executable=exe_path,
            install_root=install_root,
            can_in_app_update=False,
            reason=(
                "The installation folder is not writable; update manually from "
                "GitHub Releases."
            ),
            manifest=manifest,
            target_path=install_root,
        )

    return InstallContext(
        kind=InstallKind.WINDOWS_INNO,
        platform="win32",
        arch=arch,
        executable=exe_path,
        install_root=install_root,
        can_in_app_update=True,
        manifest=manifest,
        target_path=install_root,
    )


def _is_appimage_registered(image: Path, env: Mapping[str, str]) -> bool:
    data_home = appimage_core.resolve_xdg_data_home(env)
    desktop_path = data_home / "applications" / appimage_core.DESKTOP_FILENAME
    if not desktop_path.is_file():
        return False
    try:
        entries = appimage_core.parse_desktop_entry(
            desktop_path.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError):
        return False
    registered = appimage_core.extract_registered_executable(entries)
    return registered is not None and _paths_match(registered, image)


def _detect_linux(
    exe_path: Path,
    arch: str,
    env: Mapping[str, str],
    *,
    dpkg_query: Callable[[str], str | None],
    writable_checker: Callable[[Path], bool],
) -> InstallContext:
    raw_image = env.get("APPIMAGE", "").strip()
    raw_appdir = env.get("APPDIR", "").strip()
    if raw_image and raw_appdir:
        image_path = Path(raw_image)
        appdir_path = Path(raw_appdir)
        ctx = appimage_core.detect_appimage_context(env, platform="linux")
        valid_appimage = ctx is not None or (
            image_path.is_file() and appdir_path.is_dir()
        )
        if valid_appimage:
            resolved_image = ctx.image if ctx is not None else image_path.resolve()
            registered = _is_appimage_registered(resolved_image, env)
            if arch != "x86_64":
                return InstallContext(
                    kind=InstallKind.LINUX_APPIMAGE,
                    platform="linux",
                    arch=arch,
                    executable=exe_path,
                    install_root=resolved_image.parent,
                    can_in_app_update=False,
                    reason=(
                        f"In-app AppImage updates require x86_64 (detected {arch})."
                    ),
                    appimage_registered=registered,
                    target_path=resolved_image,
                )
            writable = writable_checker(resolved_image.parent)
            if not writable:
                return InstallContext(
                    kind=InstallKind.LINUX_APPIMAGE,
                    platform="linux",
                    arch=arch,
                    executable=exe_path,
                    install_root=resolved_image.parent,
                    can_in_app_update=False,
                    reason=(
                        "The AppImage directory is read-only or not writable; "
                        "update manually from GitHub Releases."
                    ),
                    appimage_registered=registered,
                    target_path=resolved_image,
                )
            return InstallContext(
                kind=InstallKind.LINUX_APPIMAGE,
                platform="linux",
                arch=arch,
                executable=exe_path,
                install_root=resolved_image.parent,
                can_in_app_update=True,
                appimage_registered=registered,
                target_path=resolved_image,
            )

    posix_exe = PurePosixPath(exe_path.as_posix())
    in_opt_tractedit = posix_exe.parts[:3] == ("/", "opt", "tractedit")
    if in_opt_tractedit:
        status = dpkg_query(DEB_PACKAGE_NAME)
        if status == "install ok installed":
            can_update = arch == "x86_64"
            reason = (
                ""
                if can_update
                else f"In-app DEB updates require amd64/x86_64 (detected {arch})."
            )
            return InstallContext(
                kind=InstallKind.LINUX_DEB,
                platform="linux",
                arch=arch,
                executable=exe_path,
                install_root=Path("/opt/tractedit"),
                can_in_app_update=can_update,
                reason=reason,
                requires_elevation=True,
                target_path=Path("/usr/bin/tractedit"),
            )

    return InstallContext(
        kind=InstallKind.SOURCE,
        platform="linux",
        arch=arch,
        executable=exe_path,
        install_root=exe_path.parent,
        can_in_app_update=False,
        reason=(
            "This Linux installation layout does not support in-app updates; "
            "download the latest release from GitHub."
        ),
    )


def _find_macos_app_bundle(exe_path: Path) -> Path | None:
    parts = exe_path.parts
    for index in range(len(parts) - 2):
        if (
            parts[index].endswith(".app")
            and parts[index + 1] == "Contents"
            and parts[index + 2] == "MacOS"
        ):
            return Path(*parts[: index + 1])
    return None


def _read_macos_bundle_id(bundle_path: Path) -> str | None:
    plist_path = bundle_path / "Contents" / "Info.plist"
    if not plist_path.is_file() or plist_path.is_symlink():
        return None
    try:
        data = plistlib.loads(plist_path.read_bytes())
    except (OSError, ValueError, plistlib.InvalidFileException):
        return None
    bundle_id = data.get("CFBundleIdentifier")
    return bundle_id if isinstance(bundle_id, str) else None


def _detect_macos(
    exe_path: Path,
    arch: str,
    *,
    writable_checker: Callable[[Path], bool],
) -> InstallContext:
    bundle = _find_macos_app_bundle(exe_path)
    if bundle is None or _read_macos_bundle_id(bundle) != MACOS_BUNDLE_ID:
        return InstallContext(
            kind=InstallKind.SOURCE,
            platform="darwin",
            arch=arch,
            executable=exe_path,
            install_root=exe_path.parent,
            can_in_app_update=False,
            reason=(
                "Not running from a valid TractEdit.app bundle; "
                "update manually from GitHub Releases."
            ),
        )

    bundle_posix = bundle.as_posix()
    exe_posix = exe_path.as_posix()
    if "/AppTranslocation/" in bundle_posix or "/AppTranslocation/" in exe_posix:
        return InstallContext(
            kind=InstallKind.MACOS_APP_BUNDLE,
            platform="darwin",
            arch=arch,
            executable=exe_path,
            install_root=bundle,
            can_in_app_update=False,
            reason=(
                "TractEdit is running from macOS App Translocation. "
                "Move TractEdit.app to Applications to enable in-app updates."
            ),
            target_path=bundle,
        )

    if arch != "arm64":
        return InstallContext(
            kind=InstallKind.MACOS_APP_BUNDLE,
            platform="darwin",
            arch=arch,
            executable=exe_path,
            install_root=bundle,
            can_in_app_update=False,
            reason=(
                f"In-app macOS updates require Apple Silicon (arm64); "
                f"detected {arch}."
            ),
            target_path=bundle,
        )

    parent_writable = writable_checker(bundle.parent)
    if bundle_posix.startswith("/Volumes/") and not parent_writable:
        return InstallContext(
            kind=InstallKind.MACOS_APP_BUNDLE,
            platform="darwin",
            arch=arch,
            executable=exe_path,
            install_root=bundle,
            can_in_app_update=False,
            reason=(
                "TractEdit is running from a read-only disk image (/Volumes). "
                "Copy TractEdit.app to Applications first."
            ),
            target_path=bundle,
        )

    return InstallContext(
        kind=InstallKind.MACOS_APP_BUNDLE,
        platform="darwin",
        arch=arch,
        executable=exe_path,
        install_root=bundle,
        can_in_app_update=True,
        requires_elevation=not parent_writable,
        target_path=bundle,
    )


def detect_install_context(
    env: Mapping[str, str] | None = None,
    executable: str | Path | None = None,
    platform: str | None = None,
    machine: str | None = None,
    *,
    frozen: bool | None = None,
    registry_lookup: Callable[[str], Path | None] | None = None,
    dpkg_query: Callable[[str], str | None] | None = None,
    writable_checker: Callable[[Path], bool] | None = None,
) -> InstallContext:
    """Inspect the runtime environment and classify update capability."""
    active_env = os.environ if env is None else env
    active_platform = sys.platform if platform is None else platform
    active_arch = normalize_arch(machine)
    exe_path = Path(sys.executable if executable is None else executable)
    is_frozen = getattr(sys, "frozen", False) if frozen is None else frozen

    if not is_frozen:
        return InstallContext(
            kind=InstallKind.SOURCE,
            platform=active_platform,
            arch=active_arch,
            executable=exe_path,
            install_root=exe_path.parent,
            can_in_app_update=False,
            reason=(
                "Running from a Python source/environment install; "
                "update via GitHub Releases or pip."
            ),
        )

    check_writable = _is_dir_writable if writable_checker is None else writable_checker
    if active_platform == "win32":
        lookup = (
            _default_windows_inno_registry_lookup
            if registry_lookup is None
            else registry_lookup
        )
        return _detect_windows(
            exe_path,
            active_arch,
            registry_lookup=lookup,
            writable_checker=check_writable,
        )
    if active_platform.startswith("linux"):
        query_fn = _default_dpkg_query if dpkg_query is None else dpkg_query
        return _detect_linux(
            exe_path,
            active_arch,
            active_env,
            dpkg_query=query_fn,
            writable_checker=check_writable,
        )
    if active_platform == "darwin":
        return _detect_macos(
            exe_path,
            active_arch,
            writable_checker=check_writable,
        )

    return InstallContext(
        kind=InstallKind.SOURCE,
        platform=active_platform,
        arch=active_arch,
        executable=exe_path,
        install_root=exe_path.parent,
        can_in_app_update=False,
        reason=f"Unsupported platform for in-app updates: {active_platform}.",
    )
