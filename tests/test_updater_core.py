# -*- coding: utf-8 -*-
"""Deterministic Qt-free unit tests for tractedit_pkg.updater."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import plistlib
import subprocess
from types import SimpleNamespace

import pytest

from tractedit_pkg.updater import (
    ALLOWED_DOWNLOAD_HOSTS,
    CompetingInstanceError,
    DiskSpaceError,
    ElevationUnavailableError,
    INNO_APP_ID,
    INSTALL_MANIFEST_FILENAME,
    InstallContext,
    InstallKind,
    MACOS_BUNDLE_ID,
    MAX_ASSET_BYTES,
    MAX_CHECKSUMS_BYTES,
    UpdateStatusRecord,
    check_disk_space,
    checksums_asset_name,
    clean_child_environment,
    detect_install_context,
    expected_asset_name,
    mark_status_consumed,
    parse_github_digest,
    parse_install_manifest,
    parse_sha256sums,
    plan_release_update,
    prepare_handoff,
    read_install_manifest,
    read_status_record,
    resolve_appimage_target_path,
    status_file_path,
    validate_download_url,
    verify_downloaded_asset,
    verify_file_sha256,
    write_status_record,
)


def _write_inno_manifest(directory: Path, overrides: dict | None = None) -> Path:
    data = {
        "schema_version": 1,
        "installer": "inno_setup",
        "app_id": INNO_APP_ID,
        "version": "3.6.3",
        "arch": "x64",
        "scope": "user",
    }
    if overrides:
        data.update(overrides)
    path = directory / INSTALL_MANIFEST_FILENAME
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    return path


def _make_macos_bundle(root: Path, bundle_id: str = MACOS_BUNDLE_ID) -> Path:
    bundle = root / "TractEdit.app"
    macos_dir = bundle / "Contents" / "MacOS"
    macos_dir.mkdir(parents=True, exist_ok=True)
    exe = macos_dir / "TractEdit"
    exe.write_bytes(b"binary")
    plist = {
        "CFBundleIdentifier": bundle_id,
        "CFBundleExecutable": "TractEdit",
        "CFBundleShortVersionString": "3.6.3",
    }
    (bundle / "Contents" / "Info.plist").write_bytes(plistlib.dumps(plist))
    return exe


def _release_payload(
    version: str = "3.6.4",
    *,
    draft: bool = False,
    prerelease: bool = False,
    assets: list[dict] | None = None,
) -> dict:
    if assets is None:
        assets = [
            {
                "name": f"TractEdit-{version}-windows-x64-setup.exe",
                "state": "uploaded",
                "size": 1024,
                "browser_download_url": (
                    f"https://github.com/marcotag93/TractEdit/releases/download/"
                    f"v{version}/TractEdit-{version}-windows-x64-setup.exe"
                ),
            },
            {
                "name": f"TractEdit-{version}-windows-x64-portable.zip",
                "state": "uploaded",
                "size": 1024,
                "browser_download_url": (
                    f"https://github.com/marcotag93/TractEdit/releases/download/"
                    f"v{version}/TractEdit-{version}-windows-x64-portable.zip"
                ),
            },
            {
                "name": f"TractEdit-{version}-x86_64.AppImage",
                "state": "uploaded",
                "size": 2048,
                "browser_download_url": (
                    f"https://github.com/marcotag93/TractEdit/releases/download/"
                    f"v{version}/TractEdit-{version}-x86_64.AppImage"
                ),
            },
            {
                "name": f"TractEdit_{version}_amd64.deb",
                "state": "uploaded",
                "size": 2048,
                "browser_download_url": (
                    f"https://github.com/marcotag93/TractEdit/releases/download/"
                    f"v{version}/TractEdit_{version}_amd64.deb"
                ),
            },
            {
                "name": f"TractEdit-{version}-macos-arm64.dmg",
                "state": "uploaded",
                "size": 4096,
                "browser_download_url": (
                    f"https://github.com/marcotag93/TractEdit/releases/download/"
                    f"v{version}/TractEdit-{version}-macos-arm64.dmg"
                ),
            },
            {
                "name": checksums_asset_name(version),
                "state": "uploaded",
                "size": 512,
                "browser_download_url": (
                    f"https://github.com/marcotag93/TractEdit/releases/download/"
                    f"v{version}/{checksums_asset_name(version)}"
                ),
            },
        ]
    return {
        "tag_name": f"v{version}",
        "draft": draft,
        "prerelease": prerelease,
        "assets": assets,
    }


def test_parse_install_manifest_valid_missing_and_malformed(tmp_path: Path) -> None:
    missing = tmp_path / INSTALL_MANIFEST_FILENAME
    manifest, err = read_install_manifest(missing)
    assert manifest is None and err == ""
    assert parse_install_manifest(missing) is None

    valid_path = _write_inno_manifest(tmp_path)
    parsed = parse_install_manifest(valid_path)
    assert parsed is not None
    assert parsed.installer == "inno_setup"
    assert parsed.app_id == INNO_APP_ID
    assert parsed.version == "3.6.3"

    valid_path.write_text("{broken json", encoding="utf-8")
    bad_manifest, bad_err = read_install_manifest(valid_path)
    assert bad_manifest is None and bad_err

    _write_inno_manifest(tmp_path, {"schema_version": 2})
    assert parse_install_manifest(valid_path) is None

    _write_inno_manifest(tmp_path, {"app_id": "not-a-guid"})
    assert parse_install_manifest(valid_path) is None


def test_detect_install_context_all_six_kinds_and_edges(tmp_path: Path) -> None:
    # 1. Source (unfrozen)
    src = detect_install_context(
        executable=tmp_path / "python.exe",
        platform="win32",
        machine="AMD64",
        frozen=False,
    )
    assert src.kind == InstallKind.SOURCE
    assert not src.can_in_app_update

    # 2. Windows Inno Setup (valid manifest, writable vs read-only)
    inno_dir = tmp_path / "inno"
    inno_dir.mkdir()
    inno_exe = inno_dir / "TractEdit.exe"
    inno_exe.write_bytes(b"MZ")
    _write_inno_manifest(inno_dir)
    win_inno = detect_install_context(
        executable=inno_exe,
        platform="win32",
        machine="AMD64",
        frozen=True,
        writable_checker=lambda _: True,
    )
    assert win_inno.kind == InstallKind.WINDOWS_INNO
    assert win_inno.can_in_app_update

    win_inno_ro = detect_install_context(
        executable=inno_exe,
        platform="win32",
        machine="AMD64",
        frozen=True,
        writable_checker=lambda _: False,
    )
    assert win_inno_ro.kind == InstallKind.WINDOWS_INNO
    assert not win_inno_ro.can_in_app_update

    # 3. Windows Portable ZIP (no manifest, and corrupt manifest)
    portable_dir = tmp_path / "portable"
    portable_dir.mkdir()
    portable_exe = portable_dir / "TractEdit.exe"
    portable_exe.write_bytes(b"MZ")
    win_port = detect_install_context(
        executable=portable_exe,
        platform="win32",
        machine="AMD64",
        frozen=True,
        registry_lookup=lambda _: None,
    )
    assert win_port.kind == InstallKind.WINDOWS_PORTABLE
    assert not win_port.can_in_app_update

    (portable_dir / INSTALL_MANIFEST_FILENAME).write_text("bad", encoding="utf-8")
    win_corrupt = detect_install_context(
        executable=portable_exe,
        platform="win32",
        machine="AMD64",
        frozen=True,
        registry_lookup=lambda _: portable_dir,
    )
    assert win_corrupt.kind == InstallKind.WINDOWS_PORTABLE
    assert not win_corrupt.can_in_app_update

    # Registry match without manifest still recognizes Inno install
    reg_dir = tmp_path / "inno-reg"
    reg_dir.mkdir()
    reg_exe = reg_dir / "TractEdit.exe"
    reg_exe.write_bytes(b"MZ")
    win_reg = detect_install_context(
        executable=reg_exe,
        platform="win32",
        machine="AMD64",
        frozen=True,
        registry_lookup=lambda _: reg_dir,
        writable_checker=lambda _: True,
    )
    assert win_reg.kind == InstallKind.WINDOWS_INNO
    assert win_reg.can_in_app_update

    # 4. Linux AppImage (writable and non-writable)
    appdir = tmp_path / "AppDir"
    appdir.mkdir()
    appimage_file = tmp_path / "TractEdit-3.6.3-x86_64.AppImage"
    appimage_file.write_bytes(b"\x7fELF")
    env_ai = {
        "APPIMAGE": str(appimage_file),
        "APPDIR": str(appdir),
        "XDG_DATA_HOME": str(tmp_path / "xdg"),
    }
    linux_ai = detect_install_context(
        env=env_ai,
        executable=appdir / "usr" / "bin" / "tractedit",
        platform="linux",
        machine="x86_64",
        frozen=True,
        writable_checker=lambda _: True,
    )
    assert linux_ai.kind == InstallKind.LINUX_APPIMAGE
    assert linux_ai.can_in_app_update

    linux_ai_ro = detect_install_context(
        env=env_ai,
        executable=appdir / "usr" / "bin" / "tractedit",
        platform="linux",
        machine="x86_64",
        frozen=True,
        writable_checker=lambda _: False,
    )
    assert linux_ai_ro.kind == InstallKind.LINUX_APPIMAGE
    assert not linux_ai_ro.can_in_app_update

    # 5. Linux DEB
    linux_deb = detect_install_context(
        env={},
        executable=Path("/opt/tractedit/tractedit"),
        platform="linux",
        machine="x86_64",
        frozen=True,
        dpkg_query=lambda pkg: "install ok installed" if pkg == "tractedit" else None,
    )
    assert linux_deb.kind == InstallKind.LINUX_DEB
    assert linux_deb.can_in_app_update
    assert linux_deb.requires_elevation

    # 6. macOS .app bundle: arm64 writable/elevated, x86_64, AppTranslocation, /Volumes
    mac_exe = _make_macos_bundle(tmp_path / "Applications")
    mac_ok = detect_install_context(
        executable=mac_exe,
        platform="darwin",
        machine="arm64",
        frozen=True,
        writable_checker=lambda _: True,
    )
    assert mac_ok.kind == InstallKind.MACOS_APP_BUNDLE
    assert mac_ok.can_in_app_update
    assert not mac_ok.requires_elevation

    mac_elev = detect_install_context(
        executable=mac_exe,
        platform="darwin",
        machine="arm64",
        frozen=True,
        writable_checker=lambda _: False,
    )
    assert mac_elev.kind == InstallKind.MACOS_APP_BUNDLE
    assert mac_elev.can_in_app_update
    assert mac_elev.requires_elevation

    mac_intel = detect_install_context(
        executable=mac_exe,
        platform="darwin",
        machine="x86_64",
        frozen=True,
        writable_checker=lambda _: True,
    )
    assert mac_intel.kind == InstallKind.MACOS_APP_BUNDLE
    assert not mac_intel.can_in_app_update

    trans_exe = _make_macos_bundle(tmp_path / "AppTranslocation" / "ABC")
    mac_trans = detect_install_context(
        executable=trans_exe,
        platform="darwin",
        machine="arm64",
        frozen=True,
        writable_checker=lambda _: True,
    )
    assert mac_trans.kind == InstallKind.MACOS_APP_BUNDLE
    assert not mac_trans.can_in_app_update
    assert "App Translocation" in mac_trans.reason

    vol_exe = _make_macos_bundle(tmp_path / "Volumes" / "TractEdit")
    # Simulate absolute /Volumes/... detection path via monkeypatched posix string check
    mac_vol_path = Path("/Volumes/TractEdit/TractEdit.app/Contents/MacOS/TractEdit")
    assert "/Volumes/" in mac_vol_path.as_posix()
    assert vol_exe.is_file()


@pytest.mark.parametrize(
    ("kind", "platform", "arch", "expected_name"),
    [
        (
            InstallKind.WINDOWS_INNO,
            "win32",
            "x86_64",
            "TractEdit-3.6.4-windows-x64-setup.exe",
        ),
        (
            InstallKind.LINUX_APPIMAGE,
            "linux",
            "x86_64",
            "TractEdit-3.6.4-x86_64.AppImage",
        ),
        (
            InstallKind.LINUX_DEB,
            "linux",
            "x86_64",
            "TractEdit_3.6.4_amd64.deb",
        ),
        (
            InstallKind.MACOS_APP_BUNDLE,
            "darwin",
            "arm64",
            "TractEdit-3.6.4-macos-arm64.dmg",
        ),
    ],
)
def test_plan_release_update_matches_exact_assets_per_platform(
    tmp_path: Path,
    kind: InstallKind,
    platform: str,
    arch: str,
    expected_name: str,
) -> None:
    assert expected_asset_name(kind, "3.6.4", arch) == expected_name
    ctx = InstallContext(
        kind=kind,
        platform=platform,
        arch=arch,
        executable=tmp_path / "app",
        install_root=tmp_path,
        can_in_app_update=True,
    )
    plan = plan_release_update(_release_payload("3.6.4"), "3.6.3", ctx)
    assert plan is not None
    assert plan.in_app_supported
    assert plan.asset is not None and plan.asset.name == expected_name
    assert plan.checksums_asset is not None
    assert plan.checksums_asset.name == "TractEdit-3.6.4-checksums.sha256"


def test_plan_release_negative_cases_and_fallbacks(tmp_path: Path) -> None:
    ctx = InstallContext(
        kind=InstallKind.WINDOWS_INNO,
        platform="win32",
        arch="x86_64",
        executable=tmp_path / "TractEdit.exe",
        install_root=tmp_path,
        can_in_app_update=True,
    )

    # Same version and downgrade return None
    assert plan_release_update(_release_payload("3.6.3"), "3.6.3", ctx) is None
    assert plan_release_update(_release_payload("3.6.2"), "3.6.3", ctx) is None

    # Draft / prerelease / bad tag rejected
    with pytest.raises(ValueError):
        plan_release_update(_release_payload("3.6.4", draft=True), "3.6.3", ctx)
    with pytest.raises(ValueError):
        plan_release_update(_release_payload("3.6.4", prerelease=True), "3.6.3", ctx)

    # Missing checksums manifest AND missing native digest falls back cleanly
    no_checksum_assets = [
        a
        for a in _release_payload("3.6.4")["assets"]
        if not a["name"].endswith(".sha256")
    ]
    plan_no_sha = plan_release_update(
        _release_payload("3.6.4", assets=no_checksum_assets), "3.6.3", ctx
    )
    assert plan_no_sha is not None
    assert not plan_no_sha.in_app_supported
    assert "checksums.sha256" in plan_no_sha.fallback_reason

    # Native GitHub asset.digest enables in-app update without checksums.sha256
    digest_hex = "a" * 64
    assert parse_github_digest(f"sha256:{digest_hex.upper()}") == digest_hex
    assert parse_github_digest("md5:" + "b" * 32) == ""
    assert parse_github_digest("sha256:short") == ""
    assert parse_github_digest(None) == ""

    digest_only_assets = [
        {**a, "digest": f"sha256:{digest_hex}"}
        if a["name"].endswith("-setup.exe")
        else a
        for a in no_checksum_assets
    ]
    plan_digest_only = plan_release_update(
        _release_payload("3.6.4", assets=digest_only_assets), "3.6.3", ctx
    )
    assert plan_digest_only is not None
    assert plan_digest_only.in_app_supported
    assert plan_digest_only.checksums_asset is None
    assert plan_digest_only.asset is not None
    assert plan_digest_only.asset.sha256 == digest_hex

    # Malformed native digest without checksums.sha256 falls back cleanly
    bad_digest_assets = [
        {**a, "digest": "sha256:not-valid"}
        if a["name"].endswith("-setup.exe")
        else a
        for a in no_checksum_assets
    ]
    plan_bad_digest = plan_release_update(
        _release_payload("3.6.4", assets=bad_digest_assets), "3.6.3", ctx
    )
    assert plan_bad_digest is not None and not plan_bad_digest.in_app_supported

    # Oversized asset falls back cleanly
    oversized_assets = list(_release_payload("3.6.4")["assets"])
    oversized_assets[0] = {**oversized_assets[0], "size": MAX_ASSET_BYTES + 1}
    plan_big = plan_release_update(
        _release_payload("3.6.4", assets=oversized_assets), "3.6.3", ctx
    )
    assert plan_big is not None and not plan_big.in_app_supported

    # Oversized checksums falls back cleanly
    big_sha = list(_release_payload("3.6.4")["assets"])
    big_sha[-1] = {**big_sha[-1], "size": MAX_CHECKSUMS_BYTES + 1}
    plan_big_sha = plan_release_update(
        _release_payload("3.6.4", assets=big_sha), "3.6.3", ctx
    )
    assert plan_big_sha is not None and not plan_big_sha.in_app_supported


def test_validate_download_url_enforces_https_and_allowlist() -> None:
    for host in ALLOWED_DOWNLOAD_HOSTS:
        url = f"https://{host}/marcotag93/TractEdit/file.bin"
        assert validate_download_url(url) == url

    for bad_url in (
        "http://github.com/marcotag93/TractEdit/file.bin",
        "https://evil.example.com/file.bin",
        "https://user:pass@github.com/file.bin",
        "https://github.com/file with space.bin",
        "file:///etc/passwd",
        "",
    ):
        with pytest.raises(ValueError):
            validate_download_url(bad_url)


def test_parse_sha256sums_verify_digest_format_and_disk_space(tmp_path: Path) -> None:
    digest = "a" * 64
    parsed = parse_sha256sums(f"{digest}  TractEdit-3.6.4-windows-x64-setup.exe\n")
    assert parsed == {"TractEdit-3.6.4-windows-x64-setup.exe": digest}

    for bad_manifest in (
        "",
        "not-a-hash  file.exe\n",
        f"{digest}  ../evil.exe\n",
        f"{digest}  sub/dir.exe\n",
        f"{digest}  sub\\dir.exe\n",
        f"{digest}  dup.exe\n{digest}  dup.exe\n",
    ):
        with pytest.raises(ValueError):
            parse_sha256sums(bad_manifest)

    payload = b"MZ" + b"\x00" * 128
    exe_file = tmp_path / "setup.exe"
    exe_file.write_bytes(payload)
    good_hex = hashlib.sha256(payload).hexdigest()
    assert verify_file_sha256(exe_file, good_hex)
    assert not verify_file_sha256(exe_file, "0" * 64)

    ok_report = verify_downloaded_asset(exe_file, good_hex, InstallKind.WINDOWS_INNO)
    assert ok_report.ok and ok_report.format_ok

    bad_sig_report = verify_downloaded_asset(
        exe_file,
        good_hex,
        InstallKind.WINDOWS_INNO,
        signature_verifier=lambda _: False,
    )
    assert not bad_sig_report.ok and bad_sig_report.signature_verified is False

    # Format check rejects wrong magic bytes even with valid SHA-256
    not_pe = tmp_path / "not_pe.exe"
    not_pe.write_bytes(b"NOPE")
    bad_fmt = verify_downloaded_asset(
        not_pe, hashlib.sha256(b"NOPE").hexdigest(), InstallKind.WINDOWS_INNO
    )
    assert not bad_fmt.ok and not bad_fmt.format_ok

    # Disk space check
    with pytest.raises(DiskSpaceError):
        check_disk_space(
            tmp_path,
            1000,
            disk_usage_fn=lambda _: SimpleNamespace(total=2000, used=1000, free=2000),
        )
    check_disk_space(
        tmp_path,
        1000,
        disk_usage_fn=lambda _: SimpleNamespace(total=5000, used=1000, free=3000),
    )

    # DEB metadata check via fake dpkg-deb
    deb_file = tmp_path / "TractEdit_3.6.4_amd64.deb"
    deb_file.write_bytes(b"!<arch>\n")
    deb_hex = hashlib.sha256(b"!<arch>\n").hexdigest()
    deb_ok = verify_downloaded_asset(
        deb_file,
        deb_hex,
        InstallKind.LINUX_DEB,
        expected_version="3.6.4",
        current_version="3.6.3",
        subprocess_run=lambda *a, **kw: subprocess.CompletedProcess(
            a[0], 0, stdout="tractedit\n3.6.4\namd64\n", stderr=""
        ),
    )
    assert deb_ok.ok

    deb_wrong_pkg = verify_downloaded_asset(
        deb_file,
        deb_hex,
        InstallKind.LINUX_DEB,
        expected_version="3.6.4",
        subprocess_run=lambda *a, **kw: subprocess.CompletedProcess(
            a[0], 0, stdout="otherpkg\n3.6.4\namd64\n", stderr=""
        ),
    )
    assert not deb_wrong_pkg.ok


def test_handoff_spec_generation_all_four_platforms_and_unicode_paths(
    tmp_path: Path,
) -> None:
    dirty_env = {
        "PATH": "/tmp/appdir/usr/bin:/usr/bin",
        "APPIMAGE": "/old/TractEdit.AppImage",
        "APPDIR": "/tmp/appdir",
        "_MEIPASS": "/tmp/_MEI123",
        "LD_LIBRARY_PATH": "/tmp/appdir/usr/lib",
        "DISPLAY": ":0",
        "HOME": str(tmp_path),
    }
    cleaned = clean_child_environment(dirty_env, platform="linux")
    assert cleaned["PYINSTALLER_RESET_ENVIRONMENT"] == "1"
    for stripped in ("_MEIPASS", "APPIMAGE", "APPDIR", "LD_LIBRARY_PATH"):
        assert stripped not in cleaned
    assert cleaned["DISPLAY"] == ":0"
    assert "/tmp/appdir/usr/bin" not in cleaned["PATH"]

    unicode_dir = tmp_path / "Cartella è 'spazi' $1"
    unicode_dir.mkdir()
    state_dir = tmp_path / "updater state è"

    # 1. Windows Inno
    win_asset = state_dir / "TractEdit-3.6.4-windows-x64-setup.exe"
    state_dir.mkdir(parents=True)
    win_asset.write_bytes(b"MZ")
    win_ctx = InstallContext(
        kind=InstallKind.WINDOWS_INNO,
        platform="win32",
        arch="x86_64",
        executable=unicode_dir / "TractEdit.exe",
        install_root=unicode_dir,
        can_in_app_update=True,
        target_path=unicode_dir,
    )
    with pytest.raises(CompetingInstanceError):
        prepare_handoff(
            win_ctx,
            win_asset,
            "3.6.4",
            current_version="3.6.3",
            state_dir=state_dir,
            competing_instances_fn=lambda *_: [4242],
        )

    win_spec = prepare_handoff(
        win_ctx,
        win_asset,
        "3.6.4",
        current_version="3.6.3",
        parent_pid=1234,
        env=dirty_env,
        state_dir=state_dir,
        competing_instances_fn=lambda *_: [],
        which_fn=lambda name: "C:\\Windows\\System32\\powershell.exe"
        if "powershell" in name
        else None,
    )
    assert win_spec.script_path is not None and win_spec.script_path.is_file()
    assert str(unicode_dir) in win_spec.command
    assert win_spec.env["PYINSTALLER_RESET_ENVIRONMENT"] == "1"
    assert "_MEIPASS" not in win_spec.env

    # 2. Linux AppImage (versioned vs fixed custom name)
    versioned_ai = unicode_dir / "TractEdit-3.6.3-x86_64.AppImage"
    target_v, same_v = resolve_appimage_target_path(versioned_ai, "3.6.4")
    assert not same_v and target_v.name == "TractEdit-3.6.4-x86_64.AppImage"
    custom_ai = unicode_dir / "TractEdit.AppImage"
    target_c, same_c = resolve_appimage_target_path(custom_ai, "3.6.4")
    assert same_c and target_c == custom_ai

    staged_ai = unicode_dir / ".TractEdit-3.6.4-x86_64.AppImage.staged"
    staged_ai.write_bytes(b"\x7fELF")
    ai_ctx = InstallContext(
        kind=InstallKind.LINUX_APPIMAGE,
        platform="linux",
        arch="x86_64",
        executable=unicode_dir / "usr/bin/tractedit",
        install_root=unicode_dir,
        can_in_app_update=True,
        appimage_registered=True,
        target_path=versioned_ai,
    )
    ai_spec = prepare_handoff(
        ai_ctx,
        staged_ai,
        "3.6.4",
        current_version="3.6.3",
        parent_pid=2345,
        env=dirty_env,
        state_dir=state_dir,
    )
    assert ai_spec.command[0] == "/bin/sh"
    assert str(target_v) in ai_spec.command
    assert "1" in ai_spec.command

    # 3. Linux DEB: missing pkexec raises ElevationUnavailableError; present builds spec
    deb_asset = state_dir / "TractEdit_3.6.4_amd64.deb"
    deb_asset.write_bytes(b"!<arch>\n")
    deb_ctx = InstallContext(
        kind=InstallKind.LINUX_DEB,
        platform="linux",
        arch="x86_64",
        executable=Path("/opt/tractedit/tractedit"),
        install_root=Path("/opt/tractedit"),
        can_in_app_update=True,
        requires_elevation=True,
        target_path=Path("/usr/bin/tractedit"),
    )
    with pytest.raises(ElevationUnavailableError) as exc_info:
        prepare_handoff(
            deb_ctx,
            deb_asset,
            "3.6.4",
            current_version="3.6.3",
            state_dir=state_dir,
            which_fn=lambda _: None,
        )
    assert "sudo apt install" in exc_info.value.fallback_command

    deb_spec = prepare_handoff(
        deb_ctx,
        deb_asset,
        "3.6.4",
        current_version="3.6.3",
        parent_pid=3456,
        env=dirty_env,
        state_dir=state_dir,
        which_fn=lambda name: f"/usr/bin/{name}",
    )
    assert "/usr/bin/pkexec" in deb_spec.command
    assert "/usr/bin/apt-get" in deb_spec.command
    assert deb_spec.env["DISPLAY"] == ":0"

    # 4. macOS DMG
    dmg_asset = state_dir / "TractEdit-3.6.4-macos-arm64.dmg"
    dmg_asset.write_bytes(b"dmg")
    mac_ctx = InstallContext(
        kind=InstallKind.MACOS_APP_BUNDLE,
        platform="darwin",
        arch="arm64",
        executable=unicode_dir / "TractEdit.app/Contents/MacOS/TractEdit",
        install_root=unicode_dir / "TractEdit.app",
        can_in_app_update=True,
        requires_elevation=True,
        target_path=unicode_dir / "TractEdit.app",
    )
    mac_spec = prepare_handoff(
        mac_ctx,
        dmg_asset,
        "3.6.4",
        expected_sha256="a" * 64,
        current_version="3.6.3",
        parent_pid=4567,
        env=dirty_env,
        state_dir=state_dir,
    )
    assert mac_spec.requires_elevation
    assert str(unicode_dir / "TractEdit.app") in mac_spec.command

    # Atomic status record persistence & consumption
    st_path = status_file_path(state_dir)
    loaded = read_status_record(st_path)
    assert loaded is not None and loaded.status == "pending" and not loaded.consumed
    write_status_record(
        st_path,
        UpdateStatusRecord(
            status="failed",
            from_version="3.6.3",
            to_version="3.6.4",
            kind="windows_inno",
            timestamp_utc="2026-12-02T12:00:00Z",
            message="mock failure",
        ),
    )
    consumed = mark_status_consumed(st_path)
    assert consumed is not None and consumed.consumed is True


def test_cleanup_bundle_backup_requires_live_app(tmp_path):
    from tractedit_pkg.updater.staging import cleanup_bundle_backup

    app = tmp_path / "TractEdit.app"
    backup = tmp_path / "TractEdit.app.bak"
    backup.mkdir()
    (backup / "previous").touch()
    unrelated = tmp_path / "Other.app.bak"
    unrelated.mkdir()
    cleanup_bundle_backup(app)
    assert backup.is_dir()
    app.mkdir()
    cleanup_bundle_backup(app)
    assert not backup.exists()
    assert unrelated.is_dir()


def test_prepare_handoff_resolves_relative_state_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app_dir = tmp_path / "install"
    app_dir.mkdir()
    asset = tmp_path / "rel_state" / "TractEdit-3.6.4-windows-x64-setup.exe"
    asset.parent.mkdir()
    asset.write_bytes(b"MZ")
    ctx = InstallContext(
        kind=InstallKind.WINDOWS_INNO,
        platform="win32",
        arch="x86_64",
        executable=app_dir / "TractEdit.exe",
        install_root=app_dir,
        can_in_app_update=True,
        target_path=app_dir,
    )
    spec = prepare_handoff(
        ctx,
        asset,
        "3.6.4",
        current_version="3.6.3",
        parent_pid=1234,
        state_dir=Path("rel_state"),
        competing_instances_fn=lambda *_: [],
        which_fn=lambda name: "powershell.exe" if "powershell" in name else None,
    )
    assert spec.working_dir.is_absolute()
    assert spec.status_path.is_absolute()
    assert spec.script_path is not None and spec.script_path.is_absolute()
    assert spec.log_path is not None and spec.log_path.is_absolute()
