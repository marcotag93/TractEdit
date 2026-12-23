"""Release notifications without network access or scientific GUI startup."""

import json
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QEventLoop, QObject, QSettings, QTimer, QUrl, pyqtSignal
from PyQt6.QtNetwork import (
    QHostAddress,
    QNetworkAccessManager,
    QNetworkReply,
    QNetworkRequest,
    QTcpServer,
)
from PyQt6.QtWidgets import QMainWindow

from tractedit_pkg.ui import update_notifier as updates


class Reply(QObject):
    readyRead = pyqtSignal()
    finished = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.data = b""
        self.status = 200
        self.aborted = False
        self.done = False

    def setReadBufferSize(self, size):
        self.buffer_size = size

    def read(self, size):
        if not self.data:
            return None
        result, self.data = self.data[:size], self.data[size:]
        return result

    def error(self):
        if self.aborted:
            return QNetworkReply.NetworkError.OperationCanceledError
        return QNetworkReply.NetworkError.NoError

    def attribute(self, key):
        return self.status

    def isFinished(self):
        return self.done

    def abort(self):
        self.aborted = True
        self.complete()

    def complete(self, payload=None):
        if payload is not None:
            self.data = json.dumps(payload).encode()
        self.done = True
        self.finished.emit()


@pytest.fixture(scope="module")
def app(qapp):
    return qapp


@pytest.fixture
def notifier(app, tmp_path, monkeypatch):
    monkeypatch.setattr(updates.sys, "platform", "win32")
    monkeypatch.setattr(updates, "__version__", "3.9.0")
    monkeypatch.setattr(updates.time, "time", lambda: 1_000_000)
    window = QMainWindow()
    window.settings = QSettings(
        str(tmp_path / "updates.ini"), QSettings.Format.IniFormat
    )
    reply = Reply()
    requests = []

    def get(request):
        requests.append(request)
        return reply

    monkeypatch.setattr(
        updates, "QNetworkAccessManager", lambda parent: SimpleNamespace(get=get)
    )
    controller = updates.UpdateNotifier(window)
    messages = []
    monkeypatch.setattr(controller, "_show_message", lambda text, **kwargs: messages.append(text))
    yield controller, reply, requests, messages
    controller.close()
    window.close()
    window.deleteLater()
    app.processEvents()


def release(tag="v3.10.0"):
    return {
        "tag_name": tag,
        "draft": False,
        "prerelease": False,
        "assets": [
            {"name": "TractEdit-windows-x64.zip", "state": "uploaded", "size": 10}
        ],
    }


def test_real_qt_reply_can_be_read_again_at_end_of_response(notifier):
    controller, fake_reply, requests, messages = notifier
    server = QTcpServer(controller)
    assert server.listen(QHostAddress.SpecialAddress.LocalHost, 0)

    def accept_connection():
        connection = server.nextPendingConnection()

        def respond():
            connection.readAll()
            connection.write(
                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n"
                b"Connection: close\r\n\r\n{}"
            )
            connection.disconnectFromHost()

        connection.readyRead.connect(respond)

    server.newConnection.connect(accept_connection)
    network = QNetworkAccessManager(controller)
    url = QUrl(f"http://127.0.0.1:{server.serverPort()}/release")
    reply = network.get(QNetworkRequest(url))
    controller._reply = reply
    errors = []

    def read_available():
        try:
            controller._read_response()
        except Exception as exc:
            errors.append(exc)

    reply.readyRead.connect(read_available)
    loop = QEventLoop()
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(loop.quit)
    reply.finished.connect(loop.quit)
    timeout.start(2000)
    if not reply.isFinished():
        loop.exec()
    timeout.stop()
    try:
        assert reply.isFinished()
        assert reply.error() == QNetworkReply.NetworkError.NoError
        assert not errors
        assert controller._body == b"{}"
        controller._read_response()
        assert controller._body == b"{}"
    finally:
        controller._reply = None
        reply.abort()
        reply.deleteLater()
        server.close()


def test_finished_after_response_was_already_consumed(notifier):
    controller, reply, requests, messages = notifier
    controller.check(manual=True)
    reply.data = json.dumps(release("v3.9.0")).encode()
    reply.readyRead.emit()
    reply.done = True
    controller._finished()
    assert "No newer stable release" in messages[-1]
    assert controller._reply is None
    assert controller.check_action.isEnabled()


def test_checks_default_on_and_daily_but_manual_check_bypasses(notifier):
    controller, reply, requests, messages = notifier
    assert controller.auto_action.isChecked()
    controller.auto_action.setChecked(False)
    controller.start()
    controller.check()
    assert not controller._schedule.isActive()
    assert requests == []
    controller.auto_action.setChecked(True)
    controller._automatic_check()
    assert len(requests) == 1
    assert requests[0].url().toString() == updates.API_URL
    assert not controller.check_action.isEnabled()
    controller.check(manual=True)
    assert len(requests) == 1
    reply.complete(release("v3.8.0"))
    controller.check()
    assert len(requests) == 1
    assert messages == []
    controller.auto_action.setChecked(False)
    controller.check_action.trigger()
    assert len(requests) == 2
    reply.complete(release("v3.9.0"))
    assert "No newer stable release" in messages[-1]


@pytest.mark.parametrize("enabled", [False, True])
def test_automatic_check_preference_survives_reopening(notifier, enabled):
    controller, reply, requests, messages = notifier
    controller.auto_action.setChecked(False)
    controller.auto_action.setChecked(enabled)
    controller.close()
    controller.mw.settings.sync()
    window = QMainWindow()
    window.settings = QSettings(
        controller.mw.settings.fileName(), QSettings.Format.IniFormat
    )
    reopened = updates.UpdateNotifier(window)
    try:
        assert reopened.auto_action.isChecked() is enabled
        reopened.start()
        assert reopened._schedule.isActive() is enabled
        assert requests == []
    finally:
        reopened.close()
        window.close()
        window.deleteLater()


def test_new_release_ignore_and_manual_override(notifier, monkeypatch):
    controller, reply, requests, messages = notifier
    controller.check(manual=True)
    reply.complete(release())
    assert controller.release_action.isVisible()
    assert controller._dialog is not None
    assert "3.10.0" in controller._dialog.header_label.text()
    assert not controller._dialog.open_release_button.isHidden()
    assert controller._dialog.download_button.isHidden()
    urls = []
    monkeypatch.setattr(
        updates.QDesktopServices,
        "openUrl",
        lambda url: urls.append(url.toString()) or True,
    )
    controller._dialog.open_release_button.click()
    assert urls == [f"{updates.RELEASES_URL}/tag/v3.10.0"]
    controller._ignore_version()
    assert controller.release_action.isVisible()
    assert controller.mw.settings.value("updates/ignored_version") == "3.10.0"
    controller.auto_action.setChecked(True)
    controller.mw.settings.setValue("updates/last_check", 0)
    controller.check()
    reply.complete(release())
    assert controller.release_action.isVisible()
    controller.check(manual=True)
    reply.complete(release())
    assert controller.release_action.isVisible()
    assert "3.10.0" in controller._dialog.header_label.text()
    assert not controller._dialog.isHidden()


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("failure", ["http", "timeout", "malformed", "oversized"])
def test_failures_are_silent_unless_requested(notifier, manual, failure):
    controller, reply, requests, messages = notifier
    controller.auto_action.setChecked(True)
    controller.check(manual=manual)
    if failure == "http":
        reply.status = 403
        reply.complete()
    elif failure == "timeout":
        controller._timeout.timeout.emit()
    elif failure == "malformed":
        reply.data = b"not JSON"
        reply.complete()
    else:
        reply.data = b"x" * (updates.MAX_RESPONSE_BYTES + 1)
        reply.readyRead.emit()
        assert reply.aborted
    assert controller._reply is None
    assert controller.check_action.isEnabled()
    assert not controller._timeout.isActive()
    assert bool(messages) == manual
    if manual:
        assert "Unable to check" in messages[-1]


@pytest.mark.parametrize("operation", ["disable", "close"])
def test_cancellation_has_no_late_notification(notifier, operation):
    controller, reply, requests, messages = notifier
    controller.auto_action.setChecked(True)
    controller.check()
    if operation == "disable":
        controller.auto_action.setChecked(False)
    else:
        controller.close()
    assert reply.aborted
    assert not controller._schedule.isActive()
    assert controller._reply is None
    reply.finished.emit()
    assert messages == []
    assert not controller.release_action.isVisible()


@pytest.mark.parametrize(
    "change",
    [
        {"tag_name": "v3.10.0rc1"},
        {"tag_name": "https://example.com"},
        {"tag_name": None},
        {"draft": True},
        {"prerelease": True},
        {"assets": []},
        {"assets": [{"name": "source.zip", "state": "new", "size": 10}]},
    ],
)
def test_invalid_or_unpublished_releases_are_rejected(change, monkeypatch):
    monkeypatch.setattr(updates.sys, "platform", "win32")
    payload = release()
    payload.update(change)
    with pytest.raises(ValueError):
        updates._release_tag(payload)


def _wait_for(app, predicate, timeout_ms=4000):
    loop = QEventLoop()
    timer = QTimer()
    timer.setInterval(15)
    elapsed = [0]

    def tick():
        elapsed[0] += 15
        if predicate() or elapsed[0] >= timeout_ms:
            timer.stop()
            loop.quit()

    timer.timeout.connect(tick)
    timer.start()
    if not predicate():
        loop.exec()
    app.processEvents()
    assert predicate()


def _start_local_update_server(parent, routes):
    server = QTcpServer(parent)
    assert server.listen(QHostAddress.SpecialAddress.LocalHost, 0)

    def accept():
        while server.hasPendingConnections():
            conn = server.nextPendingConnection()
            if conn is None:
                break
            _bind_connection(conn)

    def _bind_connection(conn):
        buf = bytearray()

        def respond():
            buf.extend(bytes(conn.readAll()))
            if b"\r\n\r\n" not in buf:
                return
            conn.readyRead.disconnect(respond)
            first_line = buf.split(b"\r\n", 1)[0].decode("ascii", errors="ignore")
            parts = first_line.split(" ")
            path = parts[1] if len(parts) > 1 else "/"
            entry = routes.get(path)
            if callable(entry):
                entry(conn)
                return
            if entry is None:
                body = b"not found"
                conn.write(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\n"
                    b"Connection: close\r\n\r\n" + body
                )
                conn.disconnectFromHost()
                return
            status, headers, body = entry
            header_lines = [f"HTTP/1.1 {status} OK"]
            for key, val in headers.items():
                header_lines.append(f"{key}: {val}")
            header_lines.append(f"Content-Length: {len(body)}")
            header_lines.append("Connection: close")
            raw = ("\r\n".join(header_lines) + "\r\n\r\n").encode("ascii") + body
            conn.write(raw)
            conn.flush()
            conn.disconnected.connect(conn.deleteLater)
            conn.disconnectFromHost()

        conn.readyRead.connect(respond)
        if conn.bytesAvailable() > 0:
            respond()

    server.newConnection.connect(accept)
    return server


def test_in_app_download_verify_later_cancel_and_sha_mismatch(
    app, tmp_path, monkeypatch
):
    import hashlib
    from tractedit_pkg.updater.models import InstallContext, InstallKind, UpdateState

    install_dir = tmp_path / "install"
    install_dir.mkdir()
    state_dir = tmp_path / "updater_state"
    monkeypatch.setenv("TRACTEDIT_UPDATER_STATE_DIR", str(state_dir))
    monkeypatch.setattr(updates.sys, "platform", "win32")
    monkeypatch.setattr(updates, "__version__", "3.9.0")
    monkeypatch.setattr(updates, "ALLOWED_DOWNLOAD_HOSTS", frozenset({"127.0.0.1"}))
    monkeypatch.setattr(updates, "ALLOW_HTTP_HOSTS", frozenset({"127.0.0.1"}))

    asset_name = "TractEdit-3.10.0-windows-x64-setup.exe"
    checksums_name = "TractEdit-3.10.0-checksums.sha256"
    good_payload = b"MZ" + b"payload-data" * 1024
    good_sha = hashlib.sha256(good_payload).hexdigest()

    routes = {}
    window = QMainWindow()
    window.settings = QSettings(
        str(tmp_path / "inapp.ini"), QSettings.Format.IniFormat
    )
    server = _start_local_update_server(window, routes)
    base = f"http://127.0.0.1:{server.serverPort()}"
    monkeypatch.setattr(updates, "API_URL", f"{base}/latest")

    release_json = json.dumps(
        {
            "tag_name": "v3.10.0",
            "draft": False,
            "prerelease": False,
            "assets": [
                {
                    "name": asset_name,
                    "state": "uploaded",
                    "size": len(good_payload),
                    "browser_download_url": f"{base}/asset",
                },
                {
                    "name": checksums_name,
                    "state": "uploaded",
                    "size": 128,
                    "browser_download_url": f"{base}/checksums",
                },
            ],
        }
    ).encode("utf-8")

    routes["/latest"] = (200, {"Content-Type": "application/json"}, release_json)
    routes["/checksums"] = (
        200,
        {"Content-Type": "text/plain"},
        f"{good_sha}  {asset_name}\n".encode("utf-8"),
    )
    routes["/asset"] = (200, {"Content-Type": "application/octet-stream"}, good_payload)

    ctx = InstallContext(
        kind=InstallKind.WINDOWS_INNO,
        platform="win32",
        arch="x86_64",
        executable=install_dir / "TractEdit.exe",
        install_root=install_dir,
        can_in_app_update=True,
        target_path=install_dir,
    )
    controller = updates.UpdateNotifier(window, install_context=ctx)
    try:
        # 1. Valid download -> SHA-256 verification -> READY_TO_RESTART -> Later
        controller.check(manual=True)
        _wait_for(app, lambda: controller.state == UpdateState.AVAILABLE)
        controller.start_download()
        _wait_for(app, lambda: controller.state == UpdateState.READY_TO_RESTART)
        assert controller._staged_path is not None and controller._staged_path.is_file()
        assert controller._part_path is None
        controller.defer_restart()
        assert "Restart to Update to v3.10.0" in controller.release_action.text()
        assert not controller._dialog.isVisible()

        staged = controller._staged_path
        staged.write_bytes(b"MZ" + b"x" * (len(good_payload) - 2))
        assert controller.restart_and_update()
        _wait_for(app, lambda: controller.state == UpdateState.FAILED)
        assert not (state_dir / "update-status.json").exists()
        assert controller._staged_path is None
        assert controller._staged_sha256 == ""

        # 2. SHA-256 mismatch rejects payload and deletes temporary file
        staged.unlink()
        controller._staged_path = None
        controller._staged_tag = ""
        controller.state = UpdateState.AVAILABLE
        routes["/asset"] = (
            200,
            {"Content-Type": "application/octet-stream"},
            b"MZ" + b"tampered-bytes",
        )
        controller.start_download()
        _wait_for(app, lambda: controller.state == UpdateState.FAILED)
        assert controller._staged_path is None
        assert not list(state_dir.glob("*.part"))

        # 3. Disallowed redirect host is rejected and does not stage file
        routes["/asset"] = (
            302,
            {"Location": "https://evil.example.com/payload.exe"},
            b"",
        )
        controller.state = UpdateState.AVAILABLE
        controller.start_download()
        _wait_for(app, lambda: controller.state == UpdateState.FAILED)
        assert controller._staged_path is None
        assert not list(state_dir.glob("*.part"))

        # 4. Cancellation mid-download aborts cleanly and removes .part
        stalled = []

        def stall_asset(conn):
            conn.write(
                b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n"
                b"Connection: close\r\n\r\nMZpartial"
            )
            conn.flush()
            stalled.append(conn)

        routes["/asset"] = stall_asset
        controller.state = UpdateState.AVAILABLE
        controller.start_download()
        _wait_for(
            app,
            lambda: controller.state == UpdateState.DOWNLOADING_ASSET
            and controller._downloaded_bytes > 0,
        )
        controller.cancel_download()
        _wait_for(
            app,
            lambda: controller.state == UpdateState.CANCELLED
            and controller._download_reply is None,
        )
        assert not list(state_dir.glob("*.part"))
        for conn in stalled:
            conn.abort()

        # 5. Missing checksums falls back cleanly to browser release page
        routes["/latest"] = (
            200,
            {"Content-Type": "application/json"},
            json.dumps(
                {
                    "tag_name": "v3.10.1",
                    "draft": False,
                    "prerelease": False,
                    "assets": [
                        {
                            "name": "TractEdit-3.10.1-windows-x64-setup.exe",
                            "state": "uploaded",
                            "size": 100,
                            "browser_download_url": f"{base}/asset",
                        }
                    ],
                }
            ).encode("utf-8"),
        )
        opened = []
        monkeypatch.setattr(
            updates.QDesktopServices,
            "openUrl",
            lambda url: opened.append(url.toString()) or True,
        )
        controller.check(manual=True)
        _wait_for(app, lambda: controller.state == UpdateState.FALLBACK_BROWSER)
        controller.release_action.trigger()
        assert opened == [f"{updates.RELEASES_URL}/tag/v3.10.1"]

        # 6. Native GitHub asset.digest verifies directly without checksums.sha256
        routes.pop("/checksums", None)
        routes["/asset"] = (
            200,
            {"Content-Type": "application/octet-stream"},
            good_payload,
        )
        routes["/latest"] = (
            200,
            {"Content-Type": "application/json"},
            json.dumps(
                {
                    "tag_name": "v3.10.2",
                    "draft": False,
                    "prerelease": False,
                    "assets": [
                        {
                            "name": "TractEdit-3.10.2-windows-x64-setup.exe",
                            "state": "uploaded",
                            "size": len(good_payload),
                            "browser_download_url": f"{base}/asset",
                            "digest": f"sha256:{good_sha}",
                        }
                    ],
                }
            ).encode("utf-8"),
        )
        controller.check(manual=True)
        _wait_for(app, lambda: controller.state == UpdateState.AVAILABLE)
        assert controller._plan is not None
        assert controller._plan.checksums_asset is None
        assert controller._plan.asset.sha256 == good_sha
        controller.start_download()
        _wait_for(app, lambda: controller.state == UpdateState.READY_TO_RESTART)
        assert controller._staged_path is not None and controller._staged_path.is_file()
        controller._staged_path.unlink()
        controller._staged_path = None
        controller._staged_tag = ""

        # 7. Conflict between checksums.sha256 and native digest fails before download
        asset_v3 = "TractEdit-3.10.3-windows-x64-setup.exe"
        routes["/checksums"] = (
            200,
            {"Content-Type": "text/plain"},
            f"{'b' * 64}  {asset_v3}\n".encode("utf-8"),
        )
        routes["/latest"] = (
            200,
            {"Content-Type": "application/json"},
            json.dumps(
                {
                    "tag_name": "v3.10.3",
                    "draft": False,
                    "prerelease": False,
                    "assets": [
                        {
                            "name": asset_v3,
                            "state": "uploaded",
                            "size": len(good_payload),
                            "browser_download_url": f"{base}/asset",
                            "digest": f"sha256:{good_sha}",
                        },
                        {
                            "name": "TractEdit-3.10.3-checksums.sha256",
                            "state": "uploaded",
                            "size": 128,
                            "browser_download_url": f"{base}/checksums",
                        },
                    ],
                }
            ).encode("utf-8"),
        )
        controller.check(manual=True)
        _wait_for(app, lambda: controller.state == UpdateState.AVAILABLE)
        controller.start_download()
        _wait_for(app, lambda: controller.state == UpdateState.FAILED)
        assert controller._staged_path is None
    finally:
        controller.close()
        server.close()
        window.close()
        window.deleteLater()
        app.processEvents()
        assert not controller._schedule.isActive()
        assert not controller._timeout.isActive()
        assert not controller._download_timeout.isActive()
        assert controller._download_reply is None
        assert controller._dialog is None or not controller._dialog.isVisible()


def test_cancel_during_restart_recheck_restores_ready_state(app, tmp_path):
    from types import SimpleNamespace
    from tractedit_pkg.updater.models import UpdateState

    window = QMainWindow()
    window.settings = QSettings(
        str(tmp_path / "cancel_recheck.ini"), QSettings.Format.IniFormat
    )
    controller = updates.UpdateNotifier(window)
    cancelled = []
    try:
        staged = tmp_path / "setup.exe"
        staged.write_bytes(b"MZ")
        controller._staged_path = staged
        controller.state = UpdateState.VERIFYING
        controller._verify_worker = SimpleNamespace(
            _recheck=True,
            cancel=lambda: cancelled.append(True),
        )
        controller.cancel_download()
        assert cancelled == [True]
        assert controller.state == UpdateState.READY_TO_RESTART
        assert controller._staged_path == staged
    finally:
        controller._verify_worker = None
        controller.close()
        window.close()
        window.deleteLater()
        app.processEvents()


def test_update_tip_buttons_are_keyboard_focusable_without_stealing_focus(
    app, tmp_path
):
    from PyQt6.QtCore import Qt

    window = QMainWindow()
    window.settings = QSettings(
        str(tmp_path / "tip_focus.ini"), QSettings.Format.IniFormat
    )
    controller = updates.UpdateNotifier(window)
    try:
        window.show()
        app.setActiveWindow(window)
        app.processEvents()
        controller._tag = "v3.10.0"
        controller._tip_pending = True
        controller._show_update_tip()
        assert controller._tip is not None
        assert controller._tip.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert controller._tip_update.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert controller._tip_close.focusPolicy() == Qt.FocusPolicy.StrongFocus
    finally:
        controller.close()
        window.close()
        window.deleteLater()
        app.processEvents()
