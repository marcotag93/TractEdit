# -*- coding: utf-8 -*-
"""Aggregate release package SHA-256 checksums into a single manifest."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import sys
import tempfile
import tomllib


_SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_CHECKSUM_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})  ([^\r\n/\\]+)$")


def expected_release_filenames(version: str) -> tuple[str, ...]:
    """Return the five official versioned release filenames."""
    clean = version.removeprefix("v").strip()
    if not _SEMVER_RE.fullmatch(clean):
        raise ValueError(f"Invalid semantic version: {version!r}")
    return (
        f"TractEdit-{clean}-macos-arm64.dmg",
        f"TractEdit-{clean}-windows-x64-portable.zip",
        f"TractEdit-{clean}-windows-x64-setup.exe",
        f"TractEdit-{clean}-x86_64.AppImage",
        f"TractEdit_{clean}_amd64.deb",
    )


def read_project_version(pyproject_path: Path) -> str:
    """Read [tool.poetry].version from pyproject.toml."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    version = data.get("tool", {}).get("poetry", {}).get("version", "")
    if not isinstance(version, str) or not _SEMVER_RE.fullmatch(version):
        raise ValueError(f"Could not read semantic version from {pyproject_path}")
    return version


def compute_sha256(path: Path) -> str:
    """Stream a regular file and return its lowercase hex SHA-256 digest."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular release file: {path}")
    if path.stat().st_size <= 0:
        raise ValueError(f"Release file is empty: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest().lower()


def parse_single_checksum_file(path: Path) -> tuple[str, str]:
    """Parse a single-entry '<64-hex>  <filename>' checksum sidecar file."""
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(lines) != 1:
        raise ValueError(f"Expected one checksum entry in {path}, found {len(lines)}")
    match = _CHECKSUM_LINE_RE.fullmatch(lines[0])
    if match is None:
        raise ValueError(f"Malformed checksum line in {path}: {lines[0]!r}")
    return match.group(1).lower(), match.group(2)


def _locate_asset(input_dir: Path, filename: str) -> Path | None:
    direct = input_dir / filename
    if direct.exists():
        return direct
    matches = sorted(
        candidate
        for candidate in input_dir.rglob(filename)
        if candidate.is_file() and not candidate.is_symlink()
    )
    if len(matches) > 1:
        raise ValueError(f"Ambiguous duplicate release files for {filename}: {matches}")
    return matches[0] if matches else None


def _verify_sidecar(asset_path: Path, expected_digest: str) -> None:
    candidates = [asset_path.with_name(f"{asset_path.name}.sha256")]
    if asset_path.name.endswith(".AppImage"):
        candidates.append(asset_path.parent / "AppImage.sha256")
    for sidecar in candidates:
        if not sidecar.is_file() or sidecar.is_symlink():
            continue
        recorded_digest, recorded_name = parse_single_checksum_file(sidecar)
        if recorded_name != asset_path.name:
            raise ValueError(
                f"Sidecar {sidecar} references {recorded_name!r}, "
                f"expected {asset_path.name!r}"
            )
        if recorded_digest != expected_digest:
            raise ValueError(
                f"Sidecar SHA-256 mismatch for {asset_path.name}: "
                f"sidecar={recorded_digest}, actual={expected_digest}"
            )


def generate_release_checksums(
    input_dir: Path,
    version: str,
    *,
    output_path: Path | None = None,
    allow_partial: bool = False,
) -> tuple[Path, dict[str, str]]:
    """Compute and write TractEdit-<ver>-checksums.sha256 atomically."""
    clean_version = version.removeprefix("v").strip()
    expected_names = expected_release_filenames(clean_version)
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    digests: dict[str, str] = {}
    missing: list[str] = []
    for filename in sorted(expected_names):
        found = _locate_asset(input_dir, filename)
        if found is None:
            missing.append(filename)
            continue
        digest = compute_sha256(found)
        _verify_sidecar(found, digest)
        digests[filename] = digest

    if missing and not allow_partial:
        raise ValueError(
            "Missing required release assets: " + ", ".join(missing)
        )
    if not digests:
        raise ValueError(f"No release assets found in {input_dir}")

    destination = (
        output_path
        if output_path is not None
        else input_dir / f"TractEdit-{clean_version}-checksums.sha256"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(
        f"{digests[name]}  {name}\n" for name in sorted(digests)
    ).encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=".checksums-",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, destination)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return destination, digests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate TractEdit-<ver>-checksums.sha256 for GitHub Releases."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing downloaded release artifacts.",
    )
    parser.add_argument(
        "--version",
        default="",
        help="Release semantic version (defaults to pyproject.toml).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output manifest path "
            "(defaults to <input-dir>/TractEdit-<ver>-checksums.sha256)."
        ),
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow generating a manifest when only a subset of assets is present.",
    )
    args = parser.parse_args(argv)

    version = args.version.strip()
    if not version:
        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        version = read_project_version(pyproject)

    destination, digests = generate_release_checksums(
        args.input_dir,
        version,
        output_path=args.output,
        allow_partial=args.allow_partial,
    )
    print(f"Wrote {destination} ({len(digests)} entries):")
    for name in sorted(digests):
        print(f"{digests[name]}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
