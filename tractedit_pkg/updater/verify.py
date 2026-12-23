# -*- coding: utf-8 -*-
"""Cryptographic SHA-256, disk-space, and package sanity verification."""

from __future__ import annotations

import hashlib
import hmac
from pathlib import Path
import re
import shutil
import subprocess
from typing import Callable

from .assets import parse_version
from .detect import DEB_PACKAGE_NAME
from .models import InstallKind, VerificationReport


_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CHECKSUM_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})  ([^\r\n]+)$")
_HASH_CHUNK_BYTES = 1024 * 1024


class UpdateCancelledError(RuntimeError):
    """Raised when cooperative verification is cancelled."""


class DiskSpaceError(ValueError):
    """Raised when free disk space is below the safety threshold."""


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse '<64-hex>  <filename>' manifests strictly without path traversal."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Checksums manifest is empty.")

    entries: dict[str, str] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        match = _CHECKSUM_LINE_RE.fullmatch(raw_line)
        if match is None:
            raise ValueError(f"Malformed checksum line {line_no}.")
        digest = match.group(1).lower()
        filename = match.group(2)
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or filename in (".", "..")
            or ".." in filename
            or filename != filename.strip()
            or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in filename)
        ):
            raise ValueError(f"Unsafe filename in checksum manifest: {filename!r}")
        if filename in entries:
            raise ValueError(f"Duplicate filename in checksum manifest: {filename}")
        entries[filename] = digest

    if not entries:
        raise ValueError("Checksums manifest contains no entries.")
    return entries


def compute_file_sha256(
    path: Path,
    *,
    chunk_size: int = _HASH_CHUNK_BYTES,
    cancel_check: Callable[[], bool] | None = None,
) -> str:
    """Compute lowercase SHA-256 hex digest in bounded memory chunks."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular file for SHA-256 verification: {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            if cancel_check is not None and cancel_check():
                raise UpdateCancelledError("Verification cancelled.")
            block = handle.read(chunk_size)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest().lower()


def verify_file_sha256(
    path: Path,
    expected_hex: str,
    *,
    cancel_check: Callable[[], bool] | None = None,
) -> bool:
    """Return True iff file SHA-256 matches expected_hex in constant time."""
    if not isinstance(expected_hex, str) or not _HEX64_RE.fullmatch(expected_hex):
        raise ValueError("Expected SHA-256 digest must be 64 hexadecimal characters.")
    actual = compute_file_sha256(path, cancel_check=cancel_check)
    return hmac.compare_digest(actual, expected_hex.lower())


def check_disk_space(
    target_dir: Path,
    required_bytes: int,
    *,
    multiplier: float = 2.5,
    disk_usage_fn: Callable[[Path], object] = shutil.disk_usage,
) -> None:
    """Verify sufficient free disk space before starting a download."""
    if required_bytes <= 0:
        raise ValueError("Asset size must be positive.")
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = disk_usage_fn(probe)
    free_bytes = int(getattr(usage, "free"))
    needed_bytes = int(required_bytes * multiplier)
    if free_bytes < needed_bytes:
        need_mb = needed_bytes / (1024 * 1024)
        free_mb = free_bytes / (1024 * 1024)
        raise DiskSpaceError(
            f"Not enough free disk space in {probe}: "
            f"need {need_mb:.1f} MiB, available {free_mb:.1f} MiB."
        )


def _read_magic(path: Path, size: int) -> bytes:
    with path.open("rb") as handle:
        return handle.read(size)


def verify_package_format(
    path: Path,
    kind: InstallKind,
    *,
    expected_version: str = "",
    current_version: str = "",
    expected_arch: str = "x86_64",
    subprocess_run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> tuple[bool, str]:
    """Run non-executing format sanity checks specific to the package kind."""
    if path.is_symlink() or not path.is_file():
        return False, "Downloaded package is not a regular file."
    if path.stat().st_size <= 0:
        return False, "Downloaded package is empty."

    if kind == InstallKind.WINDOWS_INNO:
        if _read_magic(path, 2) != b"MZ":
            return False, "Downloaded Windows installer lacks a valid PE (MZ) header."
        return True, "Valid Windows PE executable header."

    if kind == InstallKind.LINUX_APPIMAGE:
        if _read_magic(path, 4) != b"\x7fELF":
            return False, "Downloaded AppImage lacks a valid ELF header."
        return True, "Valid Linux ELF AppImage header."

    if kind == InstallKind.LINUX_DEB:
        try:
            proc = subprocess_run(
                [
                    "dpkg-deb",
                    "--showformat=${Package}\n${Version}\n${Architecture}\n",
                    "--show",
                    str(path),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"Could not inspect DEB metadata with dpkg-deb: {exc}"
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            return False, f"dpkg-deb rejected package: {detail or proc.returncode}"
        fields = proc.stdout.splitlines()
        if len(fields) < 3:
            return False, "Incomplete DEB metadata from dpkg-deb."
        pkg_name, pkg_ver, pkg_arch = (f.strip() for f in fields[:3])
        if pkg_name != DEB_PACKAGE_NAME:
            return False, f"Unexpected DEB Package name: {pkg_name!r}"
        expected_deb_arch = "amd64" if expected_arch == "x86_64" else expected_arch
        if pkg_arch != expected_deb_arch:
            return False, f"Unexpected DEB Architecture: {pkg_arch!r}"
        try:
            parsed_pkg = parse_version(pkg_ver)
        except ValueError:
            return False, f"Unrecognized DEB Version: {pkg_ver!r}"
        if expected_version and parsed_pkg != parse_version(expected_version):
            return False, (
                f"DEB Version {pkg_ver!r} does not match expected {expected_version!r}."
            )
        if current_version and parsed_pkg <= parse_version(current_version):
            return False, (
                f"DEB Version {pkg_ver!r} is not newer than {current_version!r}."
            )
        return True, f"Valid DEB metadata ({pkg_name} {pkg_ver} {pkg_arch})."

    if kind == InstallKind.MACOS_APP_BUNDLE:
        try:
            proc = subprocess_run(
                ["hdiutil", "verify", str(path)],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"Could not verify DMG with hdiutil: {exc}"
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            return False, f"hdiutil verify failed: {detail or proc.returncode}"
        return True, "Valid macOS DMG image."

    return False, f"Unsupported installation kind for verification: {kind.value}"


def verify_downloaded_asset(
    path: Path,
    expected_sha256: str,
    kind: InstallKind,
    *,
    expected_version: str = "",
    current_version: str = "",
    expected_arch: str = "x86_64",
    signature_verifier: Callable[[Path], bool] | None = None,
    subprocess_run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    cancel_check: Callable[[], bool] | None = None,
) -> VerificationReport:
    """Verify SHA-256 digest, package format, and optional cryptographic signature."""
    if not isinstance(expected_sha256, str) or not _HEX64_RE.fullmatch(
        expected_sha256
    ):
        return VerificationReport(
            ok=False,
            sha256="",
            expected_sha256=str(expected_sha256),
            format_ok=False,
            detail="Expected SHA-256 digest is malformed.",
        )

    normalized_expected = expected_sha256.lower()
    actual = compute_file_sha256(path, cancel_check=cancel_check)
    if not hmac.compare_digest(actual, normalized_expected):
        return VerificationReport(
            ok=False,
            sha256=actual,
            expected_sha256=normalized_expected,
            format_ok=False,
            detail=(
                "SHA-256 integrity check failed; the downloaded file was rejected."
            ),
        )

    if cancel_check is not None and cancel_check():
        raise UpdateCancelledError("Verification cancelled.")

    format_ok, detail = verify_package_format(
        path,
        kind,
        expected_version=expected_version,
        current_version=current_version,
        expected_arch=expected_arch,
        subprocess_run=subprocess_run,
    )
    if not format_ok:
        return VerificationReport(
            ok=False,
            sha256=actual,
            expected_sha256=normalized_expected,
            format_ok=False,
            detail=detail,
        )

    signature_verified: bool | None = None
    if signature_verifier is not None:
        signature_verified = bool(signature_verifier(path))
        if not signature_verified:
            return VerificationReport(
                ok=False,
                sha256=actual,
                expected_sha256=normalized_expected,
                format_ok=True,
                detail="Cryptographic signature verification failed.",
                signature_verified=False,
            )

    return VerificationReport(
        ok=True,
        sha256=actual,
        expected_sha256=normalized_expected,
        format_ok=True,
        detail=detail,
        signature_verified=signature_verified,
    )
