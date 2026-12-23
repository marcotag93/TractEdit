# -*- coding: utf-8 -*-
"""Detached platform update handoff helpers (Windows, AppImage, DEB, macOS)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
from typing import Callable, Mapping

from .models import HandoffSpec, InstallContext, InstallKind, UpdateStatusRecord
from .staging import (
    status_file_path,
    updater_state_dir,
    utc_now_iso,
    write_status_record,
)


DEFAULT_WAIT_TIMEOUT_S = 30
_STANDARD_APPIMAGE_RE = re.compile(
    r"^TractEdit-(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)-x86_64\.AppImage$"
)
_STRIP_ENV_KEYS = (
    "_MEIPASS",
    "_MEIPASS2",
    "APPIMAGE",
    "APPDIR",
    "ARGV0",
    "OWD",
    "GIO_LAUNCHED_DESKTOP_FILE",
    "GIO_LAUNCHED_DESKTOP_FILE_PID",
)


class HandoffError(RuntimeError):
    """Raised when preparing or spawning an external update helper fails."""


class CompetingInstanceError(HandoffError):
    """Raised on Windows when another TractEdit process runs from the install dir."""

    def __init__(self, pids: list[int]) -> None:
        self.pids = list(pids)
        joined = ", ".join(str(pid) for pid in self.pids)
        super().__init__(
            f"Close other running TractEdit windows before updating (PID: {joined})."
        )


class ElevationUnavailableError(HandoffError):
    """Raised on Linux DEB when pkexec or package tools are unavailable."""

    def __init__(
        self,
        message: str,
        *,
        asset_path: Path,
        fallback_command: str,
    ) -> None:
        self.asset_path = asset_path
        self.fallback_command = fallback_command
        super().__init__(message)


def clean_child_environment(
    env: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
) -> dict[str, str]:
    """Return a clean environment for detached helpers and relaunched processes."""
    active_platform = sys.platform if platform is None else platform
    cleaned = dict(os.environ if env is None else env)
    appdir = cleaned.get("APPDIR", "")
    meipass = cleaned.get("_MEIPASS", "") or getattr(sys, "_MEIPASS", "")

    for key in _STRIP_ENV_KEYS:
        cleaned.pop(key, None)
    cleaned["PYINSTALLER_RESET_ENVIRONMENT"] = "1"

    if active_platform != "win32":
        orig_ld = cleaned.pop("LD_LIBRARY_PATH_ORIG", None)
        if orig_ld is not None:
            if orig_ld:
                cleaned["LD_LIBRARY_PATH"] = orig_ld
            else:
                cleaned.pop("LD_LIBRARY_PATH", None)
        else:
            cleaned.pop("LD_LIBRARY_PATH", None)

        strip_roots = [root for root in (appdir, meipass) if root]
        if strip_roots:
            path_sep = ";" if active_platform == "win32" else ":"
            for key in ("PATH", "XDG_DATA_DIRS"):
                raw = cleaned.get(key)
                if not raw:
                    continue
                kept = [
                    entry
                    for entry in raw.split(path_sep)
                    if entry and not _path_in_roots(entry, strip_roots)
                ]
                if kept:
                    cleaned[key] = path_sep.join(kept)
                else:
                    cleaned.pop(key, None)

    return cleaned


def _path_in_roots(entry: str, roots: list[str]) -> bool:
    norm_entry = entry.rstrip("/\\")
    for root in roots:
        norm_root = root.rstrip("/\\")
        if norm_entry == norm_root or norm_entry.startswith(norm_root + "/"):
            return True
    return False


def resolve_appimage_target_path(
    current_image: Path,
    target_version: str,
) -> tuple[Path, bool]:
    """Return (target_path, same_name) preserving user-chosen AppImage naming."""
    clean_ver = target_version.removeprefix("v")
    if _STANDARD_APPIMAGE_RE.fullmatch(current_image.name):
        return (
            current_image.with_name(f"TractEdit-{clean_ver}-x86_64.AppImage"),
            False,
        )
    return current_image, True


def find_competing_windows_instances(
    install_root: Path,
    current_pid: int | None = None,
) -> list[int]:
    """Return PIDs of other running processes executing inside install_root."""
    if sys.platform != "win32":
        return []
    own_pid = os.getpid() if current_pid is None else current_pid
    try:
        resolved_root = os.path.normcase(str(install_root.resolve())).rstrip("\\")
    except OSError:
        resolved_root = os.path.normcase(str(install_root)).rstrip("\\")
    prefix = resolved_root + "\\"

    th32cs_snapprocess = 0x00000002
    process_query_limited = 0x1000

    class _ProcessEntry32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_void_p),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessEntry32W),
    ]
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessEntry32W),
    ]
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    invalid_handle = ctypes.c_void_p(-1).value
    snapshot = kernel32.CreateToolhelp32Snapshot(th32cs_snapprocess, 0)
    if snapshot == invalid_handle or not snapshot:
        return []

    competing: list[int] = []
    try:
        entry = _ProcessEntry32W()
        entry.dwSize = ctypes.sizeof(_ProcessEntry32W)
        if not kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
            return []
        while True:
            pid = int(entry.th32ProcessID)
            if pid > 0 and pid != own_pid:
                handle = kernel32.OpenProcess(process_query_limited, False, pid)
                if handle:
                    try:
                        buf = ctypes.create_unicode_buffer(1024)
                        size = wintypes.DWORD(len(buf))
                        if kernel32.QueryFullProcessImageNameW(
                            handle, 0, buf, ctypes.byref(size)
                        ):
                            exe = os.path.normcase(buf.value)
                            if exe.startswith(prefix):
                                competing.append(pid)
                    finally:
                        kernel32.CloseHandle(handle)
            if not kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                break
    finally:
        kernel32.CloseHandle(snapshot)

    return sorted(set(competing))


_WINDOWS_HELPER_PS1 = r"""#Requires -Version 5.1
param(
    [Parameter(Mandatory = $true)][int]$ParentPid,
    [Parameter(Mandatory = $true)][string]$InstallerPath,
    [Parameter(Mandatory = $true)][string]$InstallDir,
    [Parameter(Mandatory = $true)][string]$ExePath,
    [Parameter(Mandatory = $true)][string]$StatusPath,
    [Parameter(Mandatory = $true)][string]$LogPath,
    [Parameter(Mandatory = $true)][string]$FromVersion,
    [Parameter(Mandatory = $true)][string]$ToVersion,
    [int]$WaitTimeoutSeconds = 30
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Write-UpdateStatus {
    param(
        [string]$Status,
        [string]$Message,
        [string]$AssetPathValue
    )
    $dir = Split-Path -Parent $StatusPath
    if ($dir -and -not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
    $record = [ordered]@{
        asset_path    = $AssetPathValue
        consumed      = $false
        from_version  = $FromVersion
        kind          = 'windows_inno'
        log_path      = $LogPath
        message       = $Message
        status        = $Status
        timestamp_utc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
        to_version    = $ToVersion
    }
    $json = ($record | ConvertTo-Json -Depth 4) -replace "`r`n", "`n"
    $tmp = "$StatusPath.tmp.$([guid]::NewGuid().ToString('N'))"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($tmp, $json + "`n", $utf8NoBom)
    Move-Item -LiteralPath $tmp -Destination $StatusPath -Force
}

$deadline = (Get-Date).AddSeconds($WaitTimeoutSeconds)
while ($true) {
    $parent = Get-Process -Id $ParentPid -ErrorAction SilentlyContinue
    if (-not $parent) {
        break
    }
    if ((Get-Date) -ge $deadline) {
        Write-UpdateStatus -Status 'failed' `
            -Message "Timed out waiting for TractEdit (PID $ParentPid) to exit." `
            -AssetPathValue $InstallerPath
        exit 1
    }
    Start-Sleep -Milliseconds 200
}

$cleanDir = $InstallDir.TrimEnd('\')
$cleanLog = $LogPath.TrimEnd('\')
$argList = @(
    '/SILENT',
    '/CLOSEAPPLICATIONS',
    '/NORESTART',
    "/DIR=`"$cleanDir`"",
    "/LOG=`"$cleanLog`""
)

try {
    $proc = Start-Process -FilePath $InstallerPath `
        -ArgumentList $argList -Wait -PassThru
    $exitCode = [int]$proc.ExitCode
} catch {
    Write-UpdateStatus -Status 'failed' `
        -Message "Failed to start installer: $($_.Exception.Message)" `
        -AssetPathValue $InstallerPath
    exit 1
}

if ($exitCode -ne 0) {
    Write-UpdateStatus -Status 'failed' `
        -Message "Installer exited with code $exitCode." `
        -AssetPathValue $InstallerPath
    exit $exitCode
}

Write-UpdateStatus -Status 'succeeded' `
    -Message "Updated TractEdit from $FromVersion to $ToVersion." `
    -AssetPathValue ''

Remove-Item -LiteralPath $InstallerPath -Force -ErrorAction SilentlyContinue

$env:PYINSTALLER_RESET_ENVIRONMENT = '1'
Remove-Item Env:_MEIPASS -ErrorAction SilentlyContinue
Remove-Item Env:_MEIPASS2 -ErrorAction SilentlyContinue

if (Test-Path -LiteralPath $ExePath -PathType Leaf) {
    Start-Process -FilePath $ExePath -WorkingDirectory $InstallDir | Out-Null
}
exit 0
"""


_POSIX_STATUS_HELPER = r"""write_status() {
  _status="$1"
  _msg="$2"
  _asset="$3"
  _ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ" 2>/dev/null || echo "")
  mkdir -p "$(dirname "$STATUS_PATH")"
  _tmp=$(mktemp "${STATUS_PATH}.tmp.XXXXXXXX")
  if [ "$UPDATE_KIND" = "macos_app_bundle" ]; then
    /usr/bin/osascript -l JavaScript - "$_status" "$FROM_VER" "$TO_VER" \
      "$UPDATE_KIND" "$_ts" "$_msg" "$LOG_PATH" "$_asset" > "$_tmp" <<'JXA'
function run(args) {
  return JSON.stringify({
    status: args[0], from_version: args[1], to_version: args[2], kind: args[3],
    timestamp_utc: args[4], message: args[5], log_path: args[6],
    asset_path: args[7], consumed: false
  });
}
JXA
  elif command -v python3 >/dev/null 2>&1; then
    python3 - "$_tmp" "$_status" "$FROM_VER" "$TO_VER" \
      "$UPDATE_KIND" "$_ts" "$_msg" "$LOG_PATH" "$_asset" <<'PY'
import json
import sys
from pathlib import Path

tmp, status, from_v, to_v, kind, ts, msg, log_p, asset_p = sys.argv[1:10]
payload = {
    "asset_path": asset_p,
    "consumed": False,
    "from_version": from_v,
    "kind": kind,
    "log_path": log_p,
    "message": msg,
    "status": status,
    "timestamp_utc": ts,
    "to_version": to_v,
}
Path(tmp).write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
PY
  else
    _esc() {
      printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g' | tr '\n\r' '  '
    }
    cat > "$_tmp" <<EOF
{
  "asset_path": "$(_esc "$_asset")",
  "consumed": false,
  "from_version": "$(_esc "$FROM_VER")",
  "kind": "$(_esc "$UPDATE_KIND")",
  "log_path": "$(_esc "$LOG_PATH")",
  "message": "$(_esc "$_msg")",
  "status": "$(_esc "$_status")",
  "timestamp_utc": "$(_esc "$_ts")",
  "to_version": "$(_esc "$TO_VER")"
}
EOF
  fi
  mv -f "$_tmp" "$STATUS_PATH"
}

wait_for_parent() {
  _elapsed=0
  _max_steps=$((WAIT_TIMEOUT * 5))
  while kill -0 "$PARENT_PID" 2>/dev/null; do
    if [ "$_elapsed" -ge "$_max_steps" ]; then
      return 1
    fi
    sleep 0.2
    _elapsed=$((_elapsed + 1))
  done
  return 0
}
"""


_APPIMAGE_HELPER_SH = (
    "#!/bin/sh\n"
    "set -eu\n\n"
    'PARENT_PID="$1"\n'
    'STAGED_FILE="$2"\n'
    'CURRENT_IMAGE="$3"\n'
    'TARGET_IMAGE="$4"\n'
    'WAS_REGISTERED="$5"\n'
    'STATUS_PATH="$6"\n'
    'LOG_PATH="$7"\n'
    'FROM_VER="$8"\n'
    'TO_VER="$9"\n'
    'WAIT_TIMEOUT="${10:-30}"\n'
    'UPDATE_KIND="linux_appimage"\n\n'
    + _POSIX_STATUS_HELPER
    + r"""
mkdir -p "$(dirname "$LOG_PATH")"
exec >> "$LOG_PATH" 2>&1

if ! wait_for_parent; then
  write_status "failed" \
    "Timed out waiting for TractEdit (PID $PARENT_PID) to exit." "$STAGED_FILE"
  exit 1
fi

chmod 0755 "$STAGED_FILE"

if command -v timeout >/dev/null 2>&1; then
  if ! env -u APPIMAGE -u APPDIR -u _MEIPASS -u _MEIPASS2 -u LD_LIBRARY_PATH \
    PYINSTALLER_RESET_ENVIRONMENT=1 APPIMAGE_EXTRACT_AND_RUN=1 \
    timeout 15 "$STAGED_FILE" --version >/dev/null 2>&1; then
    rm -f "$STAGED_FILE"
    write_status "failed" "New AppImage failed self-check (--version)." ""
    exit 1
  fi
else
  if ! env -u APPIMAGE -u APPDIR -u _MEIPASS -u _MEIPASS2 -u LD_LIBRARY_PATH \
    PYINSTALLER_RESET_ENVIRONMENT=1 APPIMAGE_EXTRACT_AND_RUN=1 \
    "$STAGED_FILE" --version >/dev/null 2>&1; then
    rm -f "$STAGED_FILE"
    write_status "failed" "New AppImage failed self-check (--version)." ""
    exit 1
  fi
fi

BACKUP_FILE="${CURRENT_IMAGE}.bak"
if [ -e "$CURRENT_IMAGE" ]; then
  mv -f "$CURRENT_IMAGE" "$BACKUP_FILE"
fi

if ! mv -f "$STAGED_FILE" "$TARGET_IMAGE"; then
  if [ -e "$BACKUP_FILE" ]; then
    mv -f "$BACKUP_FILE" "$CURRENT_IMAGE" || true
  fi
  write_status "rolled_back" \
    "Failed to promote new AppImage; restored previous version." ""
  exit 1
fi

if [ "$WAS_REGISTERED" = "1" ]; then
  env -u APPIMAGE -u APPDIR -u _MEIPASS -u _MEIPASS2 -u LD_LIBRARY_PATH \
    PYINSTALLER_RESET_ENVIRONMENT=1 \
    "$TARGET_IMAGE" --register-file-types || true
fi

write_status "succeeded" "Updated TractEdit AppImage from $FROM_VER to $TO_VER." ""
rm -f "$BACKUP_FILE" || true

unset APPIMAGE APPDIR _MEIPASS _MEIPASS2 LD_LIBRARY_PATH ARGV0 OWD
export PYINSTALLER_RESET_ENVIRONMENT=1
nohup "$TARGET_IMAGE" >/dev/null 2>&1 &
exit 0
"""
)


_DEB_HELPER_SH = (
    "#!/bin/sh\n"
    "set -eu\n\n"
    'PARENT_PID="$1"\n'
    'DEB_PATH="$2"\n'
    'STATUS_PATH="$3"\n'
    'LOG_PATH="$4"\n'
    'FROM_VER="$5"\n'
    'TO_VER="$6"\n'
    'LAUNCHER_PATH="$7"\n'
    'PKEXEC_BIN="$8"\n'
    'APT_GET_BIN="$9"\n'
    'DPKG_BIN="${10:-}"\n'
    'DPKG_QUERY_BIN="${11:-dpkg-query}"\n'
    'WAIT_TIMEOUT="${12:-30}"\n'
    'UPDATE_KIND="linux_deb"\n\n'
    + _POSIX_STATUS_HELPER
    + r"""
mkdir -p "$(dirname "$LOG_PATH")"
exec >> "$LOG_PATH" 2>&1

if ! wait_for_parent; then
  write_status "failed" \
    "Timed out waiting for TractEdit (PID $PARENT_PID) to exit." "$DEB_PATH"
  exit 1
fi

rc=0
if [ -n "$APT_GET_BIN" ]; then
  "$PKEXEC_BIN" "$APT_GET_BIN" install -y -- "$DEB_PATH" || rc=$?
elif [ -n "$DPKG_BIN" ]; then
  "$PKEXEC_BIN" "$DPKG_BIN" -i -- "$DEB_PATH" || rc=$?
else
  write_status "failed" "Neither apt-get nor dpkg is available." "$DEB_PATH"
  exit 1
fi

if [ "$rc" -eq 126 ] || [ "$rc" -eq 127 ]; then
  write_status "cancelled" "Administrator authorization was cancelled." "$DEB_PATH"
  exit 0
fi

if [ "$rc" -ne 0 ] && [ -n "$APT_GET_BIN" ] && [ -n "$DPKG_BIN" ]; then
  rc=0
  "$PKEXEC_BIN" "$DPKG_BIN" -i -- "$DEB_PATH" || rc=$?
  if [ "$rc" -eq 126 ] || [ "$rc" -eq 127 ]; then
    write_status "cancelled" "Administrator authorization was cancelled." "$DEB_PATH"
    exit 0
  fi
fi

if [ "$rc" -ne 0 ]; then
  write_status "failed" "Package installation failed with exit code $rc." "$DEB_PATH"
  exit "$rc"
fi

INSTALLED_VER=$("$DPKG_QUERY_BIN" -W -f='${Version}' tractedit 2>/dev/null || true)
if [ "$INSTALLED_VER" != "$TO_VER" ]; then
  write_status "failed" \
    "Expected tractedit version $TO_VER, observed '$INSTALLED_VER'." "$DEB_PATH"
  exit 1
fi

write_status "succeeded" "Updated TractEdit DEB package from $FROM_VER to $TO_VER." ""
rm -f "$DEB_PATH" || true

unset _MEIPASS _MEIPASS2 APPIMAGE APPDIR LD_LIBRARY_PATH
export PYINSTALLER_RESET_ENVIRONMENT=1
if [ -x "$LAUNCHER_PATH" ]; then
  nohup "$LAUNCHER_PATH" >/dev/null 2>&1 &
fi
exit 0
"""
)


_MACOS_HELPER_SH = (
    "#!/bin/sh\n"
    "set -eu\n\n"
    'PARENT_PID="$1"\n'
    'DMG_PATH="$2"\n'
    'APP_PATH="$3"\n'
    'NEEDS_ELEVATION="$4"\n'
    'STATUS_PATH="$5"\n'
    'LOG_PATH="$6"\n'
    'FROM_VER="$7"\n'
    'TO_VER="$8"\n'
    'EXPECTED_SHA256="$9"\n'
    'WAIT_TIMEOUT="${10:-30}"\n'
    'UPDATE_KIND="macos_app_bundle"\n'
    + _POSIX_STATUS_HELPER
    + r"""
mkdir -p "$(dirname "$LOG_PATH")"
exec >> "$LOG_PATH" 2>&1

if ! wait_for_parent; then
  write_status "failed" \
    "Timed out waiting for TractEdit (PID $PARENT_PID) to exit." "$DMG_PATH"
  exit 1
fi

install_script=$(cat <<'INSTALL'
set -eu
dmg=$1
app=$2
version=$3
expected=$4
umask 077
work=$(mktemp -d "$(dirname "$app")/.tractedit-update.XXXXXXXX")
mount="$work/mount"
mounted=0
cleanup() {
  if [ "$mounted" -eq 1 ]; then
    hdiutil detach "$mount" || {
      lsof -nP +f -- "$mount" || true
      hdiutil detach -force "$mount" || return
    }
  fi
  rm -rf "$work"
}
trap cleanup EXIT
cp -c "$dmg" "$work/update.dmg" || cp "$dmg" "$work/update.dmg"
digest=$(/usr/bin/shasum -a 256 < "$work/update.dmg")
[ "${digest%% *}" = "$expected" ] || exit 1
mkdir "$mount"
hdiutil attach "$work/update.dmg" -readonly -nobrowse -mountpoint "$mount"
mounted=1
src="$mount/TractEdit.app"
plist="$src/Contents/Info.plist"
plist_value() {
  /usr/libexec/PlistBuddy -c "Print :$1" "$plist"
}
[ "$(plist_value CFBundleIdentifier)" = "com.tractedit.app" ]
[ "$(plist_value CFBundleShortVersionString)" = "$version" ]
exe=$(plist_value CFBundleExecutable)
case "$exe" in ""|*/*|.|..) exit 1 ;; esac
[ -f "$src/Contents/MacOS/$exe" ] && [ -x "$src/Contents/MacOS/$exe" ] || exit 1
ditto "$src" "$work/new.app"
backup="${app}.bak"
[ -d "$app" ] && [ ! -L "$app" ] || exit 1
rm -rf "$backup"
mv "$app" "$backup"
if ! mv "$work/new.app" "$app"; then
  mv "$backup" "$app" || exit 1
  exit 72
fi
rm -rf "$backup" || true
INSTALL
)
rc=0
if [ "$NEEDS_ELEVATION" = "1" ]; then
  result=$(osascript - "$install_script" "$DMG_PATH" "$APP_PATH" "$TO_VER" "$EXPECTED_SHA256" <<'APPLESCRIPT'
on run argv
  set cmd to "/bin/sh -c " & quoted form of (item 1 of argv) & " tractedit"
  repeat with i from 2 to (count of argv)
    set cmd to cmd & " " & quoted form of (item i of argv)
  end repeat
  try
    do shell script cmd with administrator privileges
  on error errmsg number errnum
    if errnum is -128 then return "cancelled"
    if errnum is 72 then return "rolled_back"
    error errmsg number errnum
  end try
end run
APPLESCRIPT
  ) || rc=$?
  if [ "$result" = "rolled_back" ]; then rc=72; fi
  if [ "$result" = "cancelled" ]; then
    write_status "cancelled" "Administrator authorization was cancelled." "$DMG_PATH"
    exit 0
  fi
else
  /bin/sh -c "$install_script" tractedit "$DMG_PATH" "$APP_PATH" "$TO_VER" "$EXPECTED_SHA256" || rc=$?
fi
case "$rc" in
  0) ;;
  72) write_status "rolled_back" "Restored the previous TractEdit.app." "$DMG_PATH"; exit 1 ;;
  *) write_status "failed" "TractEdit.app installation failed. See diagnostic log." "$DMG_PATH"; exit 1 ;;
esac
rm -f "$DMG_PATH" || true
write_status "succeeded" "Updated TractEdit.app from $FROM_VER to $TO_VER." ""

unset _MEIPASS _MEIPASS2 APPIMAGE APPDIR LD_LIBRARY_PATH
export PYINSTALLER_RESET_ENVIRONMENT=1
open -n "$APP_PATH" || true
exit 0
"""
)


def _write_script(path: Path, content: str, *, executable: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise HandoffError(f"Refusing to overwrite symlinked helper script: {path}")
    path.write_bytes(content.encode("utf-8"))
    if executable and os.name != "nt":
        path.chmod(stat.S_IRWXU)


def prepare_handoff(
    context: InstallContext,
    staged_asset: Path,
    target_version: str,
    *,
    current_version: str,
    parent_pid: int | None = None,
    expected_sha256: str = "",
    env: Mapping[str, str] | None = None,
    state_dir: Path | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    competing_instances_fn: Callable[[Path, int | None], list[int]] | None = None,
    wait_timeout_s: int = DEFAULT_WAIT_TIMEOUT_S,
) -> HandoffSpec:
    """Create the detached platform helper script and launch specification."""
    if not context.can_in_app_update:
        raise HandoffError(
            context.reason or "In-app updates are not supported for this install."
        )
    if staged_asset.is_symlink() or not staged_asset.is_file():
        raise HandoffError(f"Verified update package is missing: {staged_asset}")

    resolved_asset = staged_asset.resolve()
    pid = os.getpid() if parent_pid is None else parent_pid
    clean_to = target_version.removeprefix("v")
    clean_from = current_version.removeprefix("v")
    active_state_dir = (
        updater_state_dir(context, env=env) if state_dir is None else state_dir
    ).resolve()
    active_state_dir.mkdir(parents=True, exist_ok=True)
    status_path = status_file_path(active_state_dir)
    child_env = clean_child_environment(env, platform=context.platform)

    if context.kind == InstallKind.WINDOWS_INNO:
        checker = (
            find_competing_windows_instances
            if competing_instances_fn is None
            else competing_instances_fn
        )
        competing = checker(context.install_root, pid)
        if competing:
            raise CompetingInstanceError(competing)

        ps_exe = (
            which_fn("powershell.exe")
            or which_fn("powershell")
            or which_fn("pwsh")
            or "powershell.exe"
        )
        script_path = active_state_dir / "apply-update.ps1"
        log_path = active_state_dir / "inno-update.log"
        _write_script(script_path, _WINDOWS_HELPER_PS1, executable=False)
        command = (
            ps_exe,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-WindowStyle",
            "Hidden",
            "-File",
            str(script_path),
            "-ParentPid",
            str(pid),
            "-InstallerPath",
            str(resolved_asset),
            "-InstallDir",
            str(context.install_root),
            "-ExePath",
            str(context.executable),
            "-StatusPath",
            str(status_path),
            "-LogPath",
            str(log_path),
            "-FromVersion",
            clean_from,
            "-ToVersion",
            clean_to,
            "-WaitTimeoutSeconds",
            str(wait_timeout_s),
        )
        spec = HandoffSpec(
            kind=context.kind,
            target_version=clean_to,
            command=command,
            env=child_env,
            script_path=script_path,
            staged_asset=resolved_asset,
            status_path=status_path,
            log_path=log_path,
            working_dir=active_state_dir,
            requires_elevation=False,
        )

    elif context.kind == InstallKind.LINUX_APPIMAGE:
        if context.target_path is None:
            raise HandoffError("Missing current AppImage path.")
        target_image, _ = resolve_appimage_target_path(context.target_path, clean_to)
        script_path = active_state_dir / "apply-appimage-update.sh"
        log_path = active_state_dir / "appimage-update.log"
        _write_script(script_path, _APPIMAGE_HELPER_SH, executable=True)
        command = (
            "/bin/sh",
            str(script_path),
            str(pid),
            str(resolved_asset),
            str(context.target_path),
            str(target_image),
            "1" if context.appimage_registered else "0",
            str(status_path),
            str(log_path),
            clean_from,
            clean_to,
            str(wait_timeout_s),
        )
        spec = HandoffSpec(
            kind=context.kind,
            target_version=clean_to,
            command=command,
            env=child_env,
            script_path=script_path,
            staged_asset=resolved_asset,
            status_path=status_path,
            log_path=log_path,
            working_dir=active_state_dir,
            requires_elevation=False,
        )

    elif context.kind == InstallKind.LINUX_DEB:
        fallback_cmd = f'sudo apt install "{resolved_asset}"'
        pkexec_bin = which_fn("pkexec")
        apt_get_bin = which_fn("apt-get") or ""
        dpkg_bin = which_fn("dpkg") or ""
        dpkg_query_bin = which_fn("dpkg-query") or "dpkg-query"
        if not pkexec_bin or (not apt_get_bin and not dpkg_bin):
            raise ElevationUnavailableError(
                "Polkit (pkexec) or apt-get/dpkg is unavailable for graphical "
                f"installation. Install the verified package manually:\n{fallback_cmd}",
                asset_path=resolved_asset,
                fallback_command=fallback_cmd,
            )
        launcher = str(context.target_path or Path("/usr/bin/tractedit"))
        script_path = active_state_dir / "apply-deb-update.sh"
        log_path = active_state_dir / "deb-update.log"
        _write_script(script_path, _DEB_HELPER_SH, executable=True)
        command = (
            "/bin/sh",
            str(script_path),
            str(pid),
            str(resolved_asset),
            str(status_path),
            str(log_path),
            clean_from,
            clean_to,
            launcher,
            pkexec_bin,
            apt_get_bin,
            dpkg_bin,
            dpkg_query_bin,
            str(wait_timeout_s),
        )
        spec = HandoffSpec(
            kind=context.kind,
            target_version=clean_to,
            command=command,
            env=child_env,
            script_path=script_path,
            staged_asset=resolved_asset,
            status_path=status_path,
            log_path=log_path,
            working_dir=active_state_dir,
            requires_elevation=True,
            fallback_command=fallback_cmd,
        )

    elif context.kind == InstallKind.MACOS_APP_BUNDLE:
        if context.target_path is None:
            raise HandoffError("Missing current TractEdit.app bundle path.")
        script_path = active_state_dir / "apply-macos-update.sh"
        log_path = active_state_dir / "macos-update.log"
        if len(expected_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in expected_sha256
        ):
            raise HandoffError("Missing or invalid verified DMG checksum.")
        _write_script(script_path, _MACOS_HELPER_SH, executable=True)
        command = (
            "/bin/sh",
            str(script_path),
            str(pid),
            str(resolved_asset),
            str(context.target_path),
            "1" if context.requires_elevation else "0",
            str(status_path),
            str(log_path),
            clean_from,
            clean_to,
            expected_sha256,
            str(wait_timeout_s),
        )
        spec = HandoffSpec(
            kind=context.kind,
            target_version=clean_to,
            command=command,
            env=child_env,
            script_path=script_path,
            staged_asset=resolved_asset,
            status_path=status_path,
            log_path=log_path,
            working_dir=active_state_dir,
            requires_elevation=context.requires_elevation,
        )

    else:
        raise HandoffError(f"Unsupported update install kind: {context.kind.value}")

    write_status_record(
        status_path,
        UpdateStatusRecord(
            status="pending",
            from_version=clean_from,
            to_version=clean_to,
            kind=context.kind.value,
            timestamp_utc=utc_now_iso(),
            message=f"Prepared update handoff to {clean_to}.",
            log_path=str(spec.log_path or ""),
            asset_path=str(resolved_asset),
            consumed=False,
        ),
    )
    return spec


def launch_detached(
    spec: HandoffSpec,
    *,
    popen_fn: Callable[..., subprocess.Popen] = subprocess.Popen,
) -> int:
    """Spawn the prepared update helper in a detached session without a shell."""
    kwargs: dict[str, object] = {
        "env": dict(spec.env),
        "cwd": str(spec.working_dir),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        flags = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        )
        kwargs["creationflags"] = flags
    else:
        kwargs["start_new_session"] = True

    proc = popen_fn(list(spec.command), **kwargs)
    return int(proc.pid)
