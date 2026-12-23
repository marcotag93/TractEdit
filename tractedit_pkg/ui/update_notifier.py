# -*- coding: utf-8 -*-
"""Optional, asynchronous update checks and verified in-app updates."""

from __future__ import annotations

import hmac
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import TYPE_CHECKING, BinaryIO

from PyQt6.QtCore import QEvent, QObject, QPoint, Qt, QThread, QTimer, QUrl
from PyQt6.QtGui import QAction, QDesktopServices
from PyQt6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QToolButton,
)

from .. import __version__
from ..updater import assets as updater_assets
from ..updater import detect as updater_detect
from ..updater import handoff as updater_handoff
from ..updater import staging as updater_staging
from ..updater import verify as updater_verify
from ..updater.models import (
    InstallContext,
    InstallKind,
    ReleasePlan,
    UpdateState,
    VerificationReport,
)
from .update_dialog import UpdateDialog

if TYPE_CHECKING:
    from ..main_window import MainWindow


logger = logging.getLogger(__name__)

RELEASES_URL = updater_assets.RELEASES_URL
API_URL = updater_assets.API_URL
ALLOWED_DOWNLOAD_HOSTS = updater_assets.ALLOWED_DOWNLOAD_HOSTS
ALLOW_HTTP_HOSTS: frozenset[str] = frozenset()
CHECK_INTERVAL = 24 * 60 * 60
MAX_RESPONSE_BYTES = updater_assets.MAX_RESPONSE_BYTES
MAX_CHECKSUMS_BYTES = updater_assets.MAX_CHECKSUMS_BYTES
MAX_ASSET_BYTES = updater_assets.MAX_ASSET_BYTES
MAX_REDIRECTS = 5
DOWNLOAD_INACTIVITY_TIMEOUT_MS = 30_000
_STREAM_READ_CHUNK_BYTES = 64 * 1024
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})


def _version_tuple(value: str) -> tuple[int, int, int]:
    return updater_assets.parse_version(value)


def _release_tag(payload: object) -> str:
    tag, _ = updater_assets.validate_release_payload(payload, sys.platform)
    return tag


class _VerifyWorker(QThread):
    """Run SHA-256 and package sanity verification off the GUI thread."""

    def __init__(
        self,
        path: Path,
        expected_sha256: str,
        kind: InstallKind,
        *,
        expected_version: str,
        current_version: str,
        expected_arch: str,
        recheck: bool = False,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._path = path
        self._expected_sha256 = expected_sha256
        self._kind = kind
        self._recheck = recheck
        self._expected_version = expected_version
        self._current_version = current_version
        self._expected_arch = expected_arch
        self._cancel_event = threading.Event()
        self.report: VerificationReport | None = None
        self.cancelled = False
        self.error = ""

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            if self._recheck:
                digest = updater_verify.compute_file_sha256(
                    self._path, cancel_check=self._cancel_event.is_set
                )
                matches = hmac.compare_digest(digest, self._expected_sha256)
                self.report = VerificationReport(
                    ok=matches, sha256=digest, expected_sha256=self._expected_sha256,
                    format_ok=matches, detail="" if matches else "Staged package SHA-256 mismatch.",
                )
                return
            self.report = updater_verify.verify_downloaded_asset(
                self._path,
                self._expected_sha256,
                self._kind,
                expected_version=self._expected_version,
                current_version=self._current_version,
                expected_arch=self._expected_arch,
                cancel_check=self._cancel_event.is_set,
            )
        except updater_verify.UpdateCancelledError:
            self.cancelled = True
        except (OSError, ValueError, RuntimeError) as exc:
            self.error = str(exc)


class UpdateNotifier(QObject):
    """Own update checks, verified in-app downloads, and non-modal update UI."""

    def __init__(
        self,
        main_window: "MainWindow",
        *,
        install_context: InstallContext | None = None,
    ) -> None:
        super().__init__(main_window)
        self.mw = main_window
        self._install_context = install_context
        self._network: QNetworkAccessManager | None = None
        self._reply: QNetworkReply | None = None
        self._manual = False
        self._closed = False
        self._body = bytearray()
        self._failure = ""
        self._dialog_dismissed = False
        self._notified_tag = ""
        self._tip_pending = False
        self._tip: QFrame | None = None
        self._tip_label: QLabel | None = None
        self._tip_close: QToolButton | None = None
        self._tag = ""

        self.state: UpdateState = UpdateState.IDLE
        self._plan: ReleasePlan | None = None
        self._dialog: UpdateDialog | None = None
        self._download_reply: QNetworkReply | None = None
        self._download_stage = ""
        self._download_failure = ""
        self._download_cancelled = False
        self._redirect_count = 0
        self._checksums_body = bytearray()
        self._expected_sha256 = ""
        self._part_path: Path | None = None
        self._part_handle: BinaryIO | None = None
        self._staged_path: Path | None = None
        self._staged_tag = ""
        self._staged_sha256 = ""
        self._downloaded_bytes = 0
        self._expected_asset_size = 0
        self._last_progress_update = 0.0
        self._verify_worker: _VerifyWorker | None = None
        self._status_notice: QMessageBox | None = None

        self.mw.installEventFilter(self)

        self.check_action = QAction("Check for Updates...", self)
        self.check_action.triggered.connect(lambda: self.check(manual=True))
        self.release_action = QAction("Install TractEdit...", self)
        self.release_action.setVisible(False)
        self.release_action.triggered.connect(self._activate_release_action)
        self.auto_action = QAction("Automatically Check for Updates", self)
        self.auto_action.setCheckable(True)
        self.auto_action.setChecked(
            self.mw.settings.value("updates/enabled", True, type=bool)
        )
        self.auto_action.setStatusTip(
            "Contact GitHub at most once a day; no research data is sent"
        )
        self.auto_action.toggled.connect(self._set_enabled)

        self._schedule = QTimer(self)
        self._schedule.setSingleShot(True)
        self._schedule.setTimerType(Qt.TimerType.PreciseTimer)
        self._schedule.timeout.connect(self._automatic_check)
        self._timeout = QTimer(self)
        self._timeout.setSingleShot(True)
        self._timeout.timeout.connect(self._timed_out)
        self._download_timeout = QTimer(self)
        self._download_timeout.setSingleShot(True)
        self._download_timeout.timeout.connect(self._download_timed_out)

    @property
    def working(self) -> bool:
        """Return True while background verification worker is active or draining."""
        return self._verify_worker is not None

    def _get_install_context(self) -> InstallContext:
        if self._install_context is None:
            self._install_context = updater_detect.detect_install_context()
        return self._install_context

    def _ensure_network(self) -> QNetworkAccessManager:
        if self._network is None:
            self._network = QNetworkAccessManager(self)
        return self._network

    def start(self) -> None:
        if self._closed:
            return
        if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            QTimer.singleShot(0, self._check_previous_update_status)
        if self.auto_action.isChecked():
            self._schedule.start(5000)

    def _check_previous_update_status(self) -> None:
        if self._closed:
            return
        try:
            context = self._get_install_context()
            state_dir = updater_staging.updater_state_dir(context)
            staging_dirs = [state_dir]
            if (
                context.kind == InstallKind.LINUX_APPIMAGE
                and context.target_path is not None
            ):
                staging_dirs.append(context.target_path.parent)
            status_path = updater_staging.status_file_path(state_dir)
            record = updater_staging.read_status_record(status_path)
            remove_baks = record is None or record.status == "succeeded"
            updater_staging.cleanup_stale_files(
                staging_dirs,
                remove_parts=True,
                remove_baks=remove_baks,
            )
            if (
                record is not None and not record.consumed and record.status == "succeeded"
                and record.kind == InstallKind.MACOS_APP_BUNDLE.value
                and context.kind == InstallKind.MACOS_APP_BUNDLE
                and record.to_version == __version__
                and context.target_path is not None
            ):
                try:
                    updater_staging.cleanup_bundle_backup(context.target_path)
                except OSError as exc:
                    logger.debug("Could not remove previous app bundle: %s", exc)
            if record is None or record.consumed:
                return
            if record.status in ("pending", "failed", "rolled_back"):
                updater_staging.mark_status_consumed(status_path)
                outcome = (
                    "has no final status" if record.status == "pending"
                    else f"did not complete ({record.status})"
                )
                lines = [f"The previous update to TractEdit {record.to_version} {outcome}."]
                if record.message:
                    lines.append(record.message)
                if record.log_path:
                    lines.append(f"Diagnostic log: {record.log_path}")
                if record.asset_path and Path(record.asset_path).is_file():
                    lines.append(f"Downloaded package: {record.asset_path}")
                lines.append(f"Releases page: {RELEASES_URL}")
                self._show_status_notice("\n".join(lines))
            elif record.status in ("succeeded", "cancelled"):
                updater_staging.mark_status_consumed(status_path)
        except (OSError, ValueError) as exc:
            logger.debug("Skipped previous update status inspection: %s", exc)

    def _show_status_notice(self, text: str) -> None:
        if self._closed:
            return
        if self._status_notice is None:
            self._status_notice = QMessageBox(self.mw)
            self._status_notice.setWindowTitle("TractEdit Update")
            self._status_notice.setTextFormat(Qt.TextFormat.PlainText)
            self._status_notice.setWindowModality(Qt.WindowModality.NonModal)
            self._status_notice.addButton(QMessageBox.StandardButton.Close)
        self._status_notice.setText(text)
        self._status_notice.show()

    def _set_enabled(self, enabled: bool) -> None:
        self.mw.settings.setValue("updates/enabled", enabled)
        if enabled:
            self.start()
        else:
            self._schedule.stop()
            if self._reply is not None and not self._manual:
                self._reply.abort()

    def _automatic_check(self) -> None:
        if not self._closed and self.auto_action.isChecked():
            self.check()
            self._schedule.start(CHECK_INTERVAL * 1000)

    def check(self, manual: bool = False) -> None:
        if self._closed or self._reply is not None:
            return
        if self.state in (
            UpdateState.DOWNLOADING_CHECKSUMS,
            UpdateState.DOWNLOADING_ASSET,
            UpdateState.VERIFYING,
            UpdateState.HANDING_OFF,
        ):
            if manual and self._dialog is not None:
                self._dialog.show()
                self._dialog.raise_()
            return
        if not manual:
            if not self.auto_action.isChecked():
                return
            try:
                last_check = float(self.mw.settings.value("updates/last_check", 0))
            except (TypeError, ValueError):
                last_check = 0
            elapsed = time.time() - last_check
            if 0 <= elapsed < CHECK_INTERVAL:
                return

        self._manual = manual
        self._dialog_dismissed = False
        self._failure = ""
        self._body.clear()
        self.state = UpdateState.CHECKING
        self.mw.settings.setValue("updates/last_check", time.time())
        self.check_action.setEnabled(False)
        self.check_action.setText("Checking for Updates...")
        network = self._ensure_network()
        request = QNetworkRequest(QUrl(API_URL))
        request.setRawHeader(b"Accept", b"application/vnd.github+json")
        request.setRawHeader(b"User-Agent", f"TractEdit/{__version__}".encode())
        request.setAttribute(
            QNetworkRequest.Attribute.RedirectPolicyAttribute,
            QNetworkRequest.RedirectPolicy.SameOriginRedirectPolicy,
        )
        self._reply = network.get(request)
        self._reply.setReadBufferSize(MAX_RESPONSE_BYTES + 1)
        self._reply.readyRead.connect(self._read_response)
        self._reply.finished.connect(self._finished)
        self._timeout.start(8000)

    def _read_response(self) -> None:
        if self._reply is None or self._failure:
            return
        remaining = MAX_RESPONSE_BYTES - len(self._body) + 1
        chunk = self._reply.read(remaining)
        if chunk:
            self._body.extend(bytes(chunk))
        if len(self._body) > MAX_RESPONSE_BYTES:
            self._failure = "The release response is too large."
            if not self._reply.isFinished():
                self._reply.abort()

    def _timed_out(self) -> None:
        if self._reply is not None:
            self._failure = "The connection timed out."
            self._reply.abort()

    def _finished(self) -> None:
        self._timeout.stop()
        reply = self._reply
        if reply is None:
            return
        if not self._failure and reply.error() == QNetworkReply.NetworkError.NoError:
            self._read_response()
        self._reply = None
        self.check_action.setEnabled(not self._closed)
        self.check_action.setText("Check for Updates...")
        try:
            if self._closed or (not self._manual and not self.auto_action.isChecked()):
                self.state = UpdateState.IDLE
                return
            status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
            if self._failure:
                raise ValueError(self._failure)
            if reply.error() != QNetworkReply.NetworkError.NoError or status != 200:
                raise ValueError("GitHub could not be reached or rejected the request.")
            payload = json.loads(self._body)
            tag = _release_tag(payload)
            if _version_tuple(tag) <= _version_tuple(__version__):
                self.state = UpdateState.IDLE
                if self._manual:
                    self._show_message(
                        "No newer stable release is available.\n"
                        f"Installed version: {__version__}",
                        header="TractEdit is up to date",
                    )
                return
            plan = updater_assets.plan_release_update(
                payload,
                __version__,
                self._get_install_context(),
                allowed_hosts=ALLOWED_DOWNLOAD_HOSTS,
                allow_http_hosts=ALLOW_HTTP_HOSTS,
            )
            self._show_update(tag, plan=plan)
        except (ValueError, UnicodeError, RecursionError) as exc:
            self.state = UpdateState.IDLE
            if self._manual:
                self._show_message(
                    f"Unable to check for updates.\n{exc}",
                    header="Unable to check for updates",
                )
        finally:
            self._body.clear()
            reply.deleteLater()

    def _show_update(
        self,
        tag: str,
        *,
        plan: ReleasePlan | None = None,
    ) -> None:
        self._tag = tag
        version = tag.removeprefix("v")
        if plan is None:
            plan = ReleasePlan(
                tag=tag,
                version=version,
                release_url=f"{RELEASES_URL}/tag/{tag}",
                asset=None,
                checksums_asset=None,
                in_app_supported=False,
                fallback_reason=(
                    "Open the GitHub Releases page to download this release."
                ),
            )
        self._plan = plan
        already_ready = (
            self._staged_path is not None
            and self._staged_tag == tag
            and self._staged_path.is_file()
        )
        if plan.in_app_supported:
            if already_ready:
                self.state = UpdateState.READY_TO_RESTART
                action_text = f"Restart to Update to v{version}..."
            else:
                self.state = UpdateState.AVAILABLE
                action_text = f"Install TractEdit v{version}..."
        else:
            self.state = UpdateState.FALLBACK_BROWSER
            action_text = f"Install TractEdit v{version}..."

        description = f"TractEdit {version} available"
        self.release_action.setText(action_text)
        self.release_action.setStatusTip(description)
        self.release_action.setVisible(True)
        if self._manual:
            self.show_update_dialog()
        else:
            ignored = self.mw.settings.value("updates/ignored_version", "")
            if ignored != version and self._notified_tag != tag:
                self._tip_pending = True
                self._show_update_tip()

    def _activate_release_action(self) -> None:
        if self._plan is not None and self._plan.in_app_supported:
            self.show_update_dialog()
            return
        self._open_release()

    def _ensure_dialog(self) -> UpdateDialog:
        if self._dialog is None:
            dialog = UpdateDialog(self.mw)
            dialog.download_requested.connect(self.start_download)
            dialog.cancel_requested.connect(self.cancel_download)
            dialog.restart_requested.connect(self.restart_and_update)
            dialog.later_requested.connect(self.defer_restart)
            dialog.release_notes_requested.connect(self._open_release)
            dialog.ignore_requested.connect(self._ignore_version)
            dialog.finished.connect(self._dismiss_dialog)
            self._dialog = dialog
        return self._dialog

    def _sync_dialog(
        self,
        *,
        header_text: str = "",
        status_text: str = "",
        detail_text: str = "",
    ) -> None:
        if self._dialog is None:
            return
        context = self._get_install_context()
        self._dialog.set_state(
            self.state,
            current_version=__version__,
            plan=self._plan,
            header_text=header_text,
            status_text=status_text,
            detail_text=detail_text,
            macos_gatekeeper_note=context.kind == InstallKind.MACOS_APP_BUNDLE,
        )

    def show_update_dialog(self) -> None:
        """Display the unified non-modal update dialog for the active release plan."""
        if self._closed:
            return
        self._dialog_dismissed = False
        dialog = self._ensure_dialog()
        plan = self._plan
        if self.state == UpdateState.READY_TO_RESTART and plan is not None:
            status = (
                f"TractEdit {plan.version} has been downloaded and verified (SHA-256). "
                "Restart TractEdit to install the update."
            )
        elif plan is not None and plan.in_app_supported:
            size_mb = plan.asset.size / (1024 * 1024) if plan.asset else 0.0
            status = (
                f"Ready to download {plan.asset.name} ({size_mb:.1f} MB) and verify "
                "its SHA-256 checksum before restarting."
                if plan.asset is not None
                else "Ready to download the verified release package."
            )
        elif plan is not None:
            status = (
                plan.fallback_reason
                or "In-app installation is unavailable for this installation. "
                "Open the GitHub Releases page to download manually."
            )
        else:
            status = "No update release plan is currently active."
        self._sync_dialog(status_text=status)
        dialog.show()
        dialog.raise_()

    def start_download(self) -> None:
        """Download checksums (when published), stream asset, and verify SHA-256."""
        if self._closed or self._download_reply is not None or self.working:
            return
        plan = self._plan
        if (
            plan is None
            or not plan.in_app_supported
            or plan.asset is None
            or (plan.checksums_asset is None and not plan.asset.sha256)
        ):
            self.state = UpdateState.FALLBACK_BROWSER
            self._open_release()
            return

        if (
            self._staged_path is not None
            and self._staged_tag == plan.tag
            and self._staged_path.is_file()
        ):
            self.state = UpdateState.READY_TO_RESTART
            self.show_update_dialog()
            return

        context = self._get_install_context()
        try:
            staging_dir = updater_staging.asset_staging_dir(context)
            staging_dir.mkdir(parents=True, exist_ok=True)
            updater_verify.check_disk_space(staging_dir, plan.asset.size)
            updater_staging.cleanup_stale_files([staging_dir], remove_parts=True)
        except (OSError, ValueError) as exc:
            self._fail_download(str(exc))
            return

        self._ensure_dialog()
        self._download_cancelled = False
        self._download_failure = ""
        self._expected_sha256 = ""
        self._checksums_body.clear()
        self._downloaded_bytes = 0
        self._expected_asset_size = plan.asset.size
        self._redirect_count = 0
        self._dialog.show()
        if plan.checksums_asset is not None:
            self.state = UpdateState.DOWNLOADING_CHECKSUMS
            self._sync_dialog(status_text="Downloading SHA-256 checksums manifest...")
            self._start_download_request(plan.checksums_asset.download_url, "checksums")
        else:
            self._begin_asset_download(plan.asset.sha256)

    def _start_download_request(self, url: str, stage: str) -> None:
        try:
            validated = updater_assets.validate_download_url(
                url,
                allowed_hosts=ALLOWED_DOWNLOAD_HOSTS,
                allow_http_hosts=ALLOW_HTTP_HOSTS,
            )
        except ValueError as exc:
            self._fail_download(str(exc))
            return

        self._download_stage = stage
        self._download_failure = ""
        network = self._ensure_network()
        request = QNetworkRequest(QUrl(validated))
        request.setRawHeader(b"User-Agent", f"TractEdit/{__version__}".encode())
        request.setAttribute(
            QNetworkRequest.Attribute.RedirectPolicyAttribute,
            QNetworkRequest.RedirectPolicy.ManualRedirectPolicy,
        )
        reply = network.get(request)
        if stage == "checksums":
            reply.setReadBufferSize(MAX_CHECKSUMS_BYTES + 1)
        else:
            reply.setReadBufferSize(256 * 1024)
        self._download_reply = reply
        reply.readyRead.connect(self._on_download_ready_read)
        reply.finished.connect(self._on_download_finished)
        self._download_timeout.start(DOWNLOAD_INACTIVITY_TIMEOUT_MS)

    def _on_download_ready_read(self) -> None:
        reply = self._download_reply
        if reply is None or self._download_failure or self._download_cancelled:
            return
        status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        if status in _REDIRECT_STATUS_CODES:
            return
        self._download_timeout.start(DOWNLOAD_INACTIVITY_TIMEOUT_MS)

        if self._download_stage == "checksums":
            remaining = MAX_CHECKSUMS_BYTES - len(self._checksums_body) + 1
            chunk = reply.read(remaining)
            if chunk:
                self._checksums_body.extend(bytes(chunk))
            if len(self._checksums_body) > MAX_CHECKSUMS_BYTES:
                self._download_failure = "Checksums manifest exceeds 64 KiB limit."
                if not reply.isFinished():
                    reply.abort()
            return

        if self._download_stage == "asset":
            self._drain_asset_reply(reply)

    def _drain_asset_reply(self, reply: QNetworkReply) -> None:
        while True:
            chunk = reply.read(_STREAM_READ_CHUNK_BYTES)
            if not chunk:
                break
            raw = bytes(chunk)
            if not raw:
                break
            self._downloaded_bytes += len(raw)
            if self._downloaded_bytes > MAX_ASSET_BYTES:
                self._download_failure = (
                    "Downloaded package exceeds 1 GiB safety limit."
                )
                if not reply.isFinished():
                    reply.abort()
                return
            if self._part_handle is not None:
                try:
                    self._part_handle.write(raw)
                except OSError as exc:
                    self._download_failure = f"Disk write failed: {exc}"
                    if not reply.isFinished():
                        reply.abort()
                    return
        now = time.monotonic()
        if self._dialog is not None and (now - self._last_progress_update) >= 0.05:
            self._last_progress_update = now
            self._dialog.set_progress(
                self._downloaded_bytes, self._expected_asset_size
            )

    def _download_timed_out(self) -> None:
        if self._download_reply is not None:
            self._download_failure = "The download connection timed out."
            self._download_reply.abort()

    def _resolve_redirect_target(self, reply: QNetworkReply) -> str:
        target = reply.attribute(
            QNetworkRequest.Attribute.RedirectionTargetAttribute
        )
        if isinstance(target, QUrl) and not target.isEmpty():
            return reply.url().resolved(target).toString()
        raw_loc = (
            bytes(reply.rawHeader(b"Location"))
            .decode("utf-8", errors="ignore")
            .strip()
        )
        if not raw_loc:
            return ""
        return reply.url().resolved(QUrl(raw_loc)).toString()

    def _on_download_finished(self) -> None:
        self._download_timeout.stop()
        reply = self._download_reply
        if reply is None:
            return
        stage = self._download_stage
        status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        if (
            not self._download_failure
            and not self._download_cancelled
            and status not in _REDIRECT_STATUS_CODES
            and reply.error() == QNetworkReply.NetworkError.NoError
        ):
            self._on_download_ready_read()

        self._download_reply = None
        try:
            if self._closed or self._download_cancelled:
                self._cleanup_partial_download()
                if not self._closed:
                    self.state = UpdateState.CANCELLED
                    self._sync_dialog(status_text="Update download cancelled.")
                return

            if status in _REDIRECT_STATUS_CODES:
                target_url = self._resolve_redirect_target(reply)
                if not target_url:
                    self._fail_download("Redirect response was missing a Location URL.")
                    return
                if self._redirect_count >= MAX_REDIRECTS:
                    self._fail_download(
                        "Too many HTTP redirects while downloading update."
                    )
                    return
                self._redirect_count += 1
                self._start_download_request(target_url, stage)
                return

            if self._download_failure:
                self._fail_download(self._download_failure)
                return

            if reply.error() != QNetworkReply.NetworkError.NoError or status != 200:
                self._fail_download(
                    f"Download failed (HTTP {status or 'network error'})."
                )
                return

            if stage == "checksums":
                self._handle_checksums_complete()
            elif stage == "asset":
                self._handle_asset_complete()
        finally:
            reply.deleteLater()

    def _begin_asset_download(self, expected_sha256: str) -> None:
        plan = self._plan
        if plan is None or plan.asset is None:
            self._fail_download("Update plan is no longer valid.")
            return
        try:
            self._expected_sha256 = expected_sha256
            context = self._get_install_context()
            staging_dir = updater_staging.asset_staging_dir(context)
            staging_dir.mkdir(parents=True, exist_ok=True)
            part_path = updater_staging.part_path_for(staging_dir, plan.asset.name)
            part_path.unlink(missing_ok=True)
            self._part_path = part_path
            self._part_handle = part_path.open("wb")
        except OSError as exc:
            self._fail_download(str(exc))
            return

        self._redirect_count = 0
        self._downloaded_bytes = 0
        self._last_progress_update = 0.0
        self.state = UpdateState.DOWNLOADING_ASSET
        self._sync_dialog(status_text="Downloading update package...")
        if self._dialog is not None:
            self._dialog.set_progress(0, plan.asset.size)
        self._start_download_request(plan.asset.download_url, "asset")

    def _handle_checksums_complete(self) -> None:
        plan = self._plan
        if plan is None or plan.asset is None:
            self._fail_download("Update plan is no longer valid.")
            return
        try:
            text = self._checksums_body.decode("utf-8")
            checksums = updater_verify.parse_sha256sums(text)
            expected = checksums.get(plan.asset.name)
            if not expected:
                raise ValueError(
                    f"Checksums manifest does not list {plan.asset.name}."
                )
            if plan.asset.sha256 and not hmac.compare_digest(
                expected, plan.asset.sha256
            ):
                raise ValueError(
                    "SHA-256 mismatch between checksums manifest and GitHub "
                    f"release digest for {plan.asset.name}."
                )
        except (ValueError, UnicodeError) as exc:
            self._fail_download(str(exc))
            return

        self._begin_asset_download(expected)

    def _close_part_handle(self) -> None:
        if self._part_handle is not None:
            try:
                self._part_handle.flush()
                self._part_handle.close()
            except OSError:
                pass
            self._part_handle = None

    def _cleanup_partial_download(self) -> None:
        self._close_part_handle()
        if self._part_path is not None:
            try:
                self._part_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._part_path = None

    def _handle_asset_complete(self) -> None:
        self._close_part_handle()
        plan = self._plan
        part_path = self._part_path
        if plan is None or plan.asset is None or part_path is None:
            self._fail_download("Downloaded update file is missing.")
            return
        if self._downloaded_bytes <= 0:
            self._fail_download("Downloaded update file is empty.")
            return

        if self._dialog is not None:
            self._dialog.set_progress(
                self._downloaded_bytes, self._expected_asset_size
            )
        context = self._get_install_context()
        self.state = UpdateState.VERIFYING
        self._sync_dialog(
            status_text="Verifying SHA-256 integrity and package format..."
        )

        self._start_verification(part_path, self._expected_sha256, plan, context)

    def _start_verification(
        self, path: Path, digest: str, plan: ReleasePlan, context: InstallContext,
        *, restart: bool = False,
    ) -> None:
        worker = _VerifyWorker(
            path,
            digest,
            context.kind,
            expected_version=plan.version,
            current_version=__version__,
            expected_arch=context.arch,
            recheck=restart,
            parent=self,
        )
        self._verify_worker = worker
        worker.finished.connect(
            self._on_restart_verified if restart else self._on_verify_finished,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.start()

    def _on_verify_finished(self) -> None:
        worker = self._verify_worker
        self._verify_worker = None
        if worker is None:
            return
        try:
            if self._closed or self._download_cancelled or worker.cancelled:
                self._cleanup_partial_download()
                if not self._closed:
                    self.state = UpdateState.CANCELLED
                    self._sync_dialog(status_text="Update verification cancelled.")
                return

            if worker.error or worker.report is None or not worker.report.ok:
                detail = worker.error or (
                    worker.report.detail if worker.report else "Verification failed."
                )
                self._fail_download(detail)
                return

            plan = self._plan
            part_path = self._part_path
            if plan is None or plan.asset is None or part_path is None:
                self._fail_download("Verified update file is missing.")
                return

            context = self._get_install_context()
            staging_dir = updater_staging.asset_staging_dir(context)
            final_path = updater_staging.staged_asset_path(
                context, staging_dir, plan.asset.name
            )
            try:
                os.replace(part_path, final_path)
            except OSError as exc:
                self._fail_download(f"Could not finalize staged package: {exc}")
                return

            self._part_path = None
            self._staged_path = final_path
            self._staged_tag = plan.tag
            self._staged_sha256 = worker.report.sha256
            self.state = UpdateState.READY_TO_RESTART
            self.release_action.setText(f"Restart to Update to v{plan.version}...")
            self.release_action.setVisible(True)
            self._sync_dialog(
                status_text=(
                    f"TractEdit {plan.version} has been verified (SHA-256). "
                    "Restart TractEdit now or later to finish installing."
                )
            )
        finally:
            worker.deleteLater()

    def _fail_download(self, message: str) -> None:
        self._cleanup_partial_download()
        self.state = UpdateState.FAILED
        self._download_stage = ""
        if self._dialog is not None:
            self._sync_dialog(
                status_text=(
                    f"Update could not be prepared: {message}\n"
                    "You can retry or download the release manually from GitHub."
                )
            )
            self._dialog.show()

    def cancel_download(self) -> None:
        """Abort any active download or verification and remove partial files."""
        self._download_cancelled = True
        self._download_timeout.stop()
        if self._download_reply is not None:
            if not self._download_reply.isFinished():
                self._download_reply.abort()
        rechecking_restart = (
            self._verify_worker is not None and self._verify_worker._recheck
        )
        if self._verify_worker is not None:
            self._verify_worker.cancel()
        self._cleanup_partial_download()
        if not self._closed:
            if rechecking_restart and self._staged_path is not None:
                self.state = UpdateState.READY_TO_RESTART
                self._sync_dialog(status_text="Update restart cancelled.")
            else:
                self.state = UpdateState.CANCELLED
                self._sync_dialog(status_text="Update download cancelled.")

    def defer_restart(self) -> None:
        """Hide the update dialog while keeping the verified update ready in Help."""
        if self._plan is not None and self.state == UpdateState.READY_TO_RESTART:
            self.release_action.setText(
                f"Restart to Update to v{self._plan.version}..."
            )
            self.release_action.setVisible(True)
        if self._dialog is not None:
            self._dialog.hide()

    def restart_and_update(self) -> bool:
        """Start asynchronous verification before requesting a clean restart."""
        if (
            self._closed
            or self.state != UpdateState.READY_TO_RESTART
            or self._plan is None
            or self._staged_path is None
            or self.working
        ):
            return False

        self.state = UpdateState.VERIFYING
        self._download_cancelled = False
        self._sync_dialog(status_text="Rechecking staged update before restart...")
        self._start_verification(
            self._staged_path, self._staged_sha256, self._plan,
            self._get_install_context(), restart=True,
        )
        return True

    def _on_restart_verified(self) -> None:
        worker = self._verify_worker
        self._verify_worker = None
        if worker is None:
            return
        worker.deleteLater()
        if self._closed or self._download_cancelled or worker.cancelled:
            return
        if worker.error or worker.report is None or not worker.report.ok:
            self._staged_path = None
            self._staged_tag = ""
            self._staged_sha256 = ""
            self.release_action.setText(f"Install TractEdit v{self._plan.version}...")
            self._fail_download(worker.error or (
                worker.report.detail if worker.report else "Verification failed."
            ))
            return
        self._request_verified_restart()

    def _request_verified_restart(self) -> bool:
        self.state = UpdateState.READY_TO_RESTART
        context = self._get_install_context()
        try:
            spec = updater_handoff.prepare_handoff(
                context,
                self._staged_path,
                self._plan.version,
                current_version=__version__,
                expected_sha256=self._staged_sha256,
            )
        except updater_handoff.CompetingInstanceError as exc:
            self._sync_dialog(status_text=str(exc))
            return False
        except updater_handoff.ElevationUnavailableError as exc:
            self._sync_dialog(
                status_text=(
                    "Graphical administrator elevation (pkexec) is not available "
                    "on this session. Install the verified package manually:"
                ),
                detail_text=exc.fallback_command,
            )
            return False
        except (updater_handoff.HandoffError, OSError) as exc:
            self._fail_download(str(exc))
            return False

        self.state = UpdateState.HANDING_OFF
        if self._dialog is not None:
            self._dialog.hide()
        request_restart = getattr(self.mw, "request_update_restart", None)
        if not callable(request_restart) or not request_restart(spec):
            try:
                updater_staging.mark_status_consumed(spec.status_path)
            except (OSError, ValueError) as exc:
                logger.warning("Could not dismiss pending update status: %s", exc)
            self.state = UpdateState.READY_TO_RESTART
            self.release_action.setText(
                f"Restart to Update to v{self._plan.version}..."
            )
            self.release_action.setVisible(True)
            return False
        return True

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.WindowActivate and self._tip_pending:
            QTimer.singleShot(0, self._show_update_tip)
        if event.type() == QEvent.Type.Resize and self._tip is not None:
            self._position_tip()
        return super().eventFilter(watched, event)

    def _show_update_tip(self) -> None:
        integration = getattr(self.mw, "appimage_integration", None)
        if (
            self._closed
            or not self._tip_pending
            or not self.mw.isActiveWindow()
            or self.mw.isMinimized()
            or (integration is not None and integration.is_tip_visible)
        ):
            return
        if self._tip is None:
            self._tip = QFrame(self.mw)
            self._tip.setObjectName("updateTip")
            self._tip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._tip.setFrameShape(QFrame.Shape.StyledPanel)
            self._tip.setAutoFillBackground(True)
            layout = QHBoxLayout(self._tip)
            layout.setContentsMargins(10, 8, 6, 8)
            layout.setSpacing(8)
            self._tip_label = QLabel(self._tip)
            self._tip_label.setWordWrap(True)
            layout.addWidget(self._tip_label, 1)
            self._tip_update = QToolButton(self._tip)
            self._tip_update.setText("Update…")
            self._tip_update.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self._tip_update.setAccessibleName("Open update dialog")
            self._tip_update.setToolTip("Open update options")
            self._tip_update.clicked.connect(self.dismiss_tip)
            self._tip_update.clicked.connect(self.release_action.trigger)
            layout.addWidget(self._tip_update)
            self._tip_close = QToolButton(self._tip)
            self._tip_close.setText("×")
            self._tip_close.setAutoRaise(True)
            self._tip_close.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self._tip_close.setAccessibleName("Dismiss update notification")
            self._tip_close.setToolTip("Dismiss update notification")
            self._tip_close.clicked.connect(self.dismiss_tip)
            layout.addWidget(self._tip_close, 0, Qt.AlignmentFlag.AlignTop)
            QFrame.setTabOrder(self._tip_update, self._tip_close)
        self._tip_label.setText(
            f"TractEdit {self._tag.removeprefix('v')} available.\n"
            f"See Help → {self.release_action.text()}"
        )
        self._position_tip()
        self._tip.show()
        self._tip.raise_()
        self._notified_tag = self._tag
        self._tip_pending = False

    @property
    def is_tip_visible(self) -> bool:
        return self._tip is not None and self._tip.isVisible()

    def dismiss_tip(self) -> None:
        self._tip_pending = False
        if self._tag:
            self._notified_tag = self._tag
        if self.is_tip_visible:
            self._tip.hide()
            integration = getattr(self.mw, "appimage_integration", None)
            if integration is not None and integration._tip_pending:
                QTimer.singleShot(0, integration._show_tip)

    def _position_tip(self) -> None:
        self._tip.setFixedWidth(min(320, max(1, self.mw.width() - 16)))
        self._tip.adjustSize()
        menu_bar = self.mw.menuBar()
        help_menu = getattr(self.mw, "help_menu", None)
        position = (
            menu_bar.actionGeometry(help_menu.menuAction()).bottomLeft()
            if help_menu is not None
            else QPoint(0, menu_bar.height())
        )
        anchor = menu_bar.mapTo(self.mw, position)
        self._tip.move(
            max(8, min(anchor.x(), self.mw.width() - self._tip.width() - 8)),
            max(0, min(anchor.y() + 6, self.mw.height() - self._tip.height())),
        )

    def _open_release(self) -> None:
        url = (
            self._plan.release_url
            if self._plan is not None
            else f"{RELEASES_URL}/tag/{self._tag}"
        )
        if not QDesktopServices.openUrl(QUrl(url)):
            self._dialog_dismissed = False
            self._show_message(
                f"Could not open the browser.\nVisit {RELEASES_URL}",
                header="Could not open browser",
            )

    def _ignore_version(self) -> None:
        self.mw.settings.setValue(
            "updates/ignored_version", self._tag.removeprefix("v")
        )
        self._tip_pending = False
        if self._dialog is not None:
            self._dialog.close()

    def _show_message(
        self,
        text: str,
        *,
        header: str = "",
    ) -> None:
        if self._closed:
            return
        dialog = self._ensure_dialog()
        dialog.set_state(
            UpdateState.IDLE,
            current_version=__version__,
            plan=None,
            header_text=header or "Check for Updates",
            status_text=text,
        )
        if not self._dialog_dismissed:
            dialog.show()
            dialog.raise_()

    def _dismiss_dialog(self) -> None:
        self._dialog_dismissed = True

    def close(self) -> None:
        self._closed = True
        self._schedule.stop()
        self._timeout.stop()
        self._download_timeout.stop()
        if self._reply is not None:
            self._reply.abort()
        if self._download_reply is not None:
            self._download_cancelled = True
            if not self._download_reply.isFinished():
                self._download_reply.abort()
        if self._verify_worker is not None:
            self._verify_worker.cancel()
        self._cleanup_partial_download()
        self._tip_pending = False
        if self._tip is not None:
            self._tip.hide()
        if self._dialog is not None:
            self._dialog.close()
        if self._status_notice is not None:
            self._status_notice.close()
