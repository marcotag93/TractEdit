# -*- coding: utf-8 -*-
"""Non-modal dialog for TractEdit in-app update download and restart."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..updater.models import ReleasePlan, UpdateState


def _format_megabytes(byte_count: int) -> str:
    return f"{byte_count / (1024 * 1024):.1f} MB"


class UpdateDialog(QDialog):
    """Compact non-modal update dialog compatible with Light, Dark and System themes."""

    download_requested = pyqtSignal()
    cancel_requested = pyqtSignal()
    restart_requested = pyqtSignal()
    later_requested = pyqtSignal()
    release_notes_requested = pyqtSignal()
    ignore_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("updateDialog")
        self.setWindowTitle("Update TractEdit")
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setMinimumWidth(410)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        self.header_label = QLabel(self)
        self.header_label.setWordWrap(True)
        font = self.header_label.font()
        font.setBold(True)
        self.header_label.setFont(font)
        layout.addWidget(self.header_label)

        self.status_label = QLabel(self)
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status_label)

        self.detail_label = QLabel(self)
        self.detail_label.setWordWrap(True)
        self.detail_label.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.detail_label.setVisible(False)
        layout.addWidget(self.detail_label)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)

        self.release_notes_button = QPushButton("Release Notes", self)
        self.release_notes_button.clicked.connect(self.release_notes_requested.emit)
        buttons.addWidget(self.release_notes_button)

        self.ignore_button = QPushButton("Ignore this version", self)
        self.ignore_button.clicked.connect(self.ignore_requested.emit)
        buttons.addWidget(self.ignore_button)

        buttons.addStretch(1)

        self.later_button = QPushButton("Later", self)
        self.later_button.clicked.connect(self.later_requested.emit)
        buttons.addWidget(self.later_button)

        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        buttons.addWidget(self.cancel_button)

        self.open_release_button = QPushButton("Open Release Page...", self)
        self.open_release_button.clicked.connect(self.release_notes_requested.emit)
        buttons.addWidget(self.open_release_button)

        self.download_button = QPushButton("Download and Install", self)
        self.download_button.clicked.connect(self.download_requested.emit)
        buttons.addWidget(self.download_button)

        self.restart_button = QPushButton("Restart and Update Now", self)
        self.restart_button.clicked.connect(self.restart_requested.emit)
        buttons.addWidget(self.restart_button)

        self.close_button = QPushButton("Close", self)
        self.close_button.clicked.connect(self.close)
        buttons.addWidget(self.close_button)

        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        layout.addLayout(buttons)

    def set_state(
        self,
        state: UpdateState,
        *,
        current_version: str,
        plan: ReleasePlan | None,
        header_text: str = "",
        status_text: str = "",
        detail_text: str = "",
        macos_gatekeeper_note: bool = False,
    ) -> None:
        """Synchronize visible controls and messaging for the current updater state."""
        version = plan.version if plan is not None else ""
        if header_text:
            self.header_label.setText(header_text)
        elif version:
            self.header_label.setText(
                f"TractEdit {version} is available (installed: {current_version})"
            )
        else:
            self.header_label.setText(f"TractEdit {current_version}")

        lines = [status_text] if status_text else []
        if macos_gatekeeper_note and state in (
            UpdateState.AVAILABLE,
            UpdateState.READY_TO_RESTART,
        ):
            lines.append(
                "Note: Because TractEdit is not notarized with an Apple Developer ID, "
                "macOS Gatekeeper may ask you to confirm opening the updated app once."
            )
        self.status_label.setText("\n\n".join(lines))

        self.detail_label.setText(detail_text)
        self.detail_label.setVisible(bool(detail_text))

        downloading = state in (
            UpdateState.DOWNLOADING_CHECKSUMS,
            UpdateState.DOWNLOADING_ASSET,
            UpdateState.VERIFYING,
        )
        self.progress_bar.setVisible(downloading)
        if state in (UpdateState.DOWNLOADING_CHECKSUMS, UpdateState.VERIFYING):
            self.progress_bar.setRange(0, 0)
        elif state == UpdateState.DOWNLOADING_ASSET:
            if self.progress_bar.maximum() == 0:
                self.progress_bar.setRange(0, 100)

        in_app_ready = plan is not None and plan.in_app_supported
        self.download_button.setVisible(
            in_app_ready
            and state
            in (UpdateState.AVAILABLE, UpdateState.CANCELLED, UpdateState.FAILED)
        )
        self.open_release_button.setVisible(
            plan is not None
            and state in (UpdateState.FALLBACK_BROWSER, UpdateState.FAILED)
        )
        self.cancel_button.setVisible(downloading)
        self.restart_button.setVisible(state == UpdateState.READY_TO_RESTART)
        self.later_button.setVisible(state == UpdateState.READY_TO_RESTART)
        self.ignore_button.setVisible(
            plan is not None
            and state in (UpdateState.AVAILABLE, UpdateState.FALLBACK_BROWSER)
        )

        self.release_notes_button.setVisible(
            plan is not None
            and state
            not in (
                UpdateState.IDLE,
                UpdateState.FALLBACK_BROWSER,
                UpdateState.FAILED,
                UpdateState.HANDING_OFF,
            )
        )
        self.release_notes_button.setText("Release Notes")
        self.close_button.setVisible(
            state
            in (
                UpdateState.IDLE,
                UpdateState.AVAILABLE,
                UpdateState.CANCELLED,
                UpdateState.FAILED,
                UpdateState.FALLBACK_BROWSER,
            )
        )
        for button in self.findChildren(QPushButton):
            button.setDefault(False)
        for button in (self.download_button, self.later_button, self.open_release_button,
                       self.close_button, self.cancel_button):
            if not button.isHidden():
                button.setDefault(True)
                break
        self.setMaximumWidth(max(560, self.layout().minimumSize().width()))
        self.adjustSize()

    def set_progress(self, received_bytes: int, total_bytes: int) -> None:
        """Update the progress bar and download size readout."""
        if total_bytes > 0:
            percent = min(100, max(0, int((received_bytes * 100) / total_bytes)))
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(percent)
            self.status_label.setText(
                "Downloading update package... "
                f"{_format_megabytes(received_bytes)} / "
                f"{_format_megabytes(total_bytes)}"
            )
        else:
            self.progress_bar.setRange(0, 0)
            self.status_label.setText(
                f"Downloading update package... {_format_megabytes(received_bytes)}"
            )
