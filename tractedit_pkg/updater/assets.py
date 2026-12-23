# -*- coding: utf-8 -*-
"""GitHub release payload parsing, asset matching, and URL allowlisting."""

from __future__ import annotations

import re
from typing import Collection
from urllib.parse import urlsplit

from .models import InstallContext, InstallKind, ReleaseAsset, ReleasePlan


RELEASES_URL = "https://github.com/marcotag93/TractEdit/releases"
API_URL = "https://api.github.com/repos/marcotag93/TractEdit/releases/latest"
ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset(
    {
        "api.github.com",
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)
MAX_RESPONSE_BYTES = 1024 * 1024
MAX_CHECKSUMS_BYTES = 64 * 1024
MAX_ASSET_BYTES = 1024 * 1024 * 1024

_VERSION_RE = re.compile(
    r"^v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$"
)
_DIGEST_SHA256_RE = re.compile(r"^sha256:([0-9a-fA-F]{64})$")


def parse_github_digest(value: object) -> str:
    """Parse GitHub Release asset 'digest' ('sha256:<64-hex>') or return ''."""
    if not isinstance(value, str):
        return ""
    match = _DIGEST_SHA256_RE.fullmatch(value.strip())
    return match.group(1).lower() if match is not None else ""


def parse_version(value: object) -> tuple[int, int, int]:
    """Parse strict semantic version 'vX.Y.Z' or 'X.Y.Z'."""
    if not isinstance(value, str) or not _VERSION_RE.fullmatch(value):
        raise ValueError("Unrecognized release version.")
    return tuple(int(part) for part in value.removeprefix("v").split("."))


def expected_asset_name(
    kind: InstallKind,
    version: str,
    arch: str,
) -> str | None:
    """Return the exact release asset filename for an updatable install kind."""
    clean = version.removeprefix("v")
    if kind == InstallKind.WINDOWS_INNO and arch == "x86_64":
        return f"TractEdit-{clean}-windows-x64-setup.exe"
    if kind == InstallKind.LINUX_APPIMAGE and arch == "x86_64":
        return f"TractEdit-{clean}-x86_64.AppImage"
    if kind == InstallKind.LINUX_DEB and arch == "x86_64":
        return f"TractEdit_{clean}_amd64.deb"
    if kind == InstallKind.MACOS_APP_BUNDLE and arch == "arm64":
        return f"TractEdit-{clean}-macos-arm64.dmg"
    return None


def checksums_asset_name(version: str) -> str:
    """Return the official checksums manifest filename for a release."""
    return f"TractEdit-{version.removeprefix('v')}-checksums.sha256"


def validate_download_url(
    url: object,
    *,
    allowed_hosts: Collection[str] = ALLOWED_DOWNLOAD_HOSTS,
    allow_http_hosts: Collection[str] = (),
) -> str:
    """Validate that a download or redirect URL stays within the allowlist."""
    if not isinstance(url, str) or not url:
        raise ValueError("Download URL is missing.")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        raise ValueError(
            "Download URL contains illegal whitespace or control characters."
        )

    parsed = urlsplit(url)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Download URL must not embed credentials.")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("Download URL is missing a hostname.")

    normalized_allowed = {item.lower() for item in allowed_hosts}
    normalized_http = {item.lower() for item in allow_http_hosts}
    if host not in normalized_allowed:
        raise ValueError(f"Download host is not allowed: {host}")

    scheme = parsed.scheme.lower()
    if scheme == "https":
        return url
    if scheme == "http" and host in normalized_http:
        return url
    raise ValueError(f"Download URL must use HTTPS (got {scheme!r}).")


def has_platform_manual_asset(assets: list[object], platform: str) -> bool:
    """Check whether any uploaded package exists for the current OS."""
    if platform == "win32":
        suffixes = (".zip", ".exe")
    elif platform == "darwin":
        suffixes = (".dmg",)
    elif platform.startswith("linux"):
        suffixes = (".deb", ".appimage")
    else:
        suffixes = ()
    if not suffixes:
        return False
    return any(
        isinstance(asset, dict)
        and asset.get("state") == "uploaded"
        and isinstance(asset.get("size"), int)
        and not isinstance(asset.get("size"), bool)
        and asset["size"] > 0
        and isinstance(asset.get("name"), str)
        and asset["name"].lower().endswith(suffixes)
        for asset in assets
    )


def _find_exact_asset(
    assets: list[object],
    target_name: str,
    *,
    max_bytes: int,
    allowed_hosts: Collection[str],
    allow_http_hosts: Collection[str],
) -> ReleaseAsset | None:
    for item in assets:
        if not isinstance(item, dict):
            continue
        if item.get("name") != target_name:
            continue
        if item.get("state") != "uploaded":
            continue
        size = item.get("size")
        if type(size) is not int or size <= 0 or size > max_bytes:
            return None
        url = item.get("browser_download_url")
        try:
            validated_url = validate_download_url(
                url,
                allowed_hosts=allowed_hosts,
                allow_http_hosts=allow_http_hosts,
            )
        except ValueError:
            return None
        content_type = item.get("content_type")
        return ReleaseAsset(
            name=target_name,
            download_url=validated_url,
            size=size,
            state="uploaded",
            content_type=content_type if isinstance(content_type, str) else "",
            sha256=parse_github_digest(item.get("digest")),
        )
    return None


def validate_release_payload(
    payload: object, platform: str
) -> tuple[str, list[object]]:
    """Validate a GitHub Release API payload and return (tag_name, assets)."""
    if not isinstance(payload, dict):
        raise ValueError("Invalid release response.")
    if payload.get("draft") is not False or payload.get("prerelease") is not False:
        raise ValueError("No published stable release is available.")
    tag = payload.get("tag_name")
    parse_version(tag)
    assets = payload.get("assets")
    if not isinstance(assets, list) or not has_platform_manual_asset(assets, platform):
        raise ValueError("No release package is available for this platform yet.")
    return tag, assets


def plan_release_update(
    payload: object,
    current_version: str,
    context: InstallContext,
    *,
    allowed_hosts: Collection[str] = ALLOWED_DOWNLOAD_HOSTS,
    allow_http_hosts: Collection[str] = (),
) -> ReleasePlan | None:
    """Build a ReleasePlan for a newer stable release, or None if up to date."""
    tag, assets = validate_release_payload(payload, context.platform)
    if parse_version(tag) <= parse_version(current_version):
        return None

    version = tag.removeprefix("v")
    release_url = f"{RELEASES_URL}/tag/{tag}"

    if not context.can_in_app_update:
        return ReleasePlan(
            tag=tag,
            version=version,
            release_url=release_url,
            asset=None,
            checksums_asset=None,
            in_app_supported=False,
            fallback_reason=context.reason,
        )

    target_name = expected_asset_name(context.kind, version, context.arch)
    if target_name is None:
        return ReleasePlan(
            tag=tag,
            version=version,
            release_url=release_url,
            asset=None,
            checksums_asset=None,
            in_app_supported=False,
            fallback_reason=(
                "No automatic package format matches this installation; "
                "update manually from GitHub Releases."
            ),
        )

    checksums_name = checksums_asset_name(version)
    checksums_asset = _find_exact_asset(
        assets,
        checksums_name,
        max_bytes=MAX_CHECKSUMS_BYTES,
        allowed_hosts=allowed_hosts,
        allow_http_hosts=allow_http_hosts,
    )
    asset = _find_exact_asset(
        assets,
        target_name,
        max_bytes=MAX_ASSET_BYTES,
        allowed_hosts=allowed_hosts,
        allow_http_hosts=allow_http_hosts,
    )
    if asset is None:
        return ReleasePlan(
            tag=tag,
            version=version,
            release_url=release_url,
            asset=None,
            checksums_asset=checksums_asset,
            in_app_supported=False,
            fallback_reason=(
                f"Release {tag} does not include {target_name} within safety limits; "
                "download manually from GitHub Releases."
            ),
        )

    if checksums_asset is None and not asset.sha256:
        return ReleasePlan(
            tag=tag,
            version=version,
            release_url=release_url,
            asset=None,
            checksums_asset=None,
            in_app_supported=False,
            fallback_reason=(
                f"Release {tag} does not publish a SHA-256 digest or "
                f"{checksums_name} manifest; download manually from GitHub Releases."
            ),
        )

    return ReleasePlan(
        tag=tag,
        version=version,
        release_url=release_url,
        asset=asset,
        checksums_asset=checksums_asset,
        in_app_supported=True,
    )
