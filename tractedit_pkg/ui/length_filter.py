"""Tractogram length filter dropdown in the Data Panel."""

import numpy as np
from PyQt6.QtCore import QEvent, QLocale, QSize, QTimer, Qt
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import workers
from ..streamline_length import measure_lengths, validate_length_bounds
from ..utils import signals_blocked

_SLIDER_STEPS = 1000


class _LengthWorker(workers.CancellableWorkerThread):
    def __init__(self, mw):
        super().__init__(mw)
        self.streamlines = mw.tractogram_data
        self.trx_owner = mw.trx_file_reference
        self.tractogram_version = mw._tractogram_data_version
        self._result_pending = True
        self.lengths = None
        self.error = None

    def discard_pending_result(self):
        self.complete_result()
        self.streamlines = None
        self.trx_owner = None

    def run(self):
        def checkpoint():
            if self.is_cancelled:
                raise InterruptedError()

        try:
            self.lengths = measure_lengths(self.streamlines, checkpoint)
        except InterruptedError:
            pass
        except Exception as error:
            self.error = str(error) or type(error).__name__
        finally:
            self.streamlines = None


def _number(value):
    if value == 0:
        value = 0
    return str(value).removesuffix(".0")


def _format_slider_mm(value):
    rounded = round(float(value), 2)
    return _number(0 if rounded == 0 else rounded)


def length_filter_label(bounds):
    if bounds is None:
        return "Streamline length"
    minimum, maximum = bounds
    if minimum is None:
        interval = f"≤ {_number(maximum)}"
    elif maximum is None:
        interval = f"≥ {_number(minimum)}"
    else:
        interval = f"{_number(minimum)}–{_number(maximum)}"
    return f"Streamline length · {interval} mm"


class LengthFilterPanel(QWidget):
    def __init__(self, mw, parent, tree):
        super().__init__(parent)
        self.mw = mw
        self._host_parent = parent
        self._tree = tree
        self._root_item = None
        self._row_item = None
        self.version = None
        self._range = None
        self._range_cache = None
        self._pending_bounds = None
        self._measuring_apply = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 4, 4, 4)
        layout.setSpacing(4)

        self.minimum = QLineEdit()
        self.maximum = QLineEdit()
        self.min_slider = QSlider(Qt.Orientation.Horizontal)
        self.max_slider = QSlider(Qt.Orientation.Horizontal)
        for label_text, field, slider, default_pos, accessible in (
            ("Min (mm)", self.minimum, self.min_slider, 0, "Minimum length slider"),
            ("Max (mm)", self.maximum, self.max_slider, _SLIDER_STEPS, "Maximum length slider"),
        ):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)
            label = QLabel(label_text)
            label.setBuddy(field)
            field.setPlaceholderText("No limit")
            field.setMinimumWidth(48)
            field.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
            )
            field.returnPressed.connect(self.apply)
            row.addWidget(label)
            row.addWidget(field, 1)
            layout.addLayout(row)

            slider.setRange(0, _SLIDER_STEPS)
            slider.setValue(default_pos)
            slider.setEnabled(False)
            slider.setAccessibleName(accessible)
            layout.addWidget(slider)

        self.min_slider.valueChanged.connect(
            lambda pos: self._on_slider_changed(True, pos)
        )
        self.max_slider.valueChanged.connect(
            lambda pos: self._on_slider_changed(False, pos)
        )
        self.min_slider.sliderReleased.connect(self._on_slider_released)
        self.max_slider.sliderReleased.connect(self._on_slider_released)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 2, 0, 0)
        buttons.setSpacing(4)
        self.apply_button = QPushButton("Apply")
        self.clear_button = QPushButton("Clear")
        for button in (self.apply_button, self.clear_button):
            button.setMinimumWidth(44)
            button.setFixedHeight(24)
            button.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
            )
        self.apply_button.clicked.connect(self.apply)
        self.clear_button.clicked.connect(self.clear)
        buttons.addWidget(self.apply_button, 1)
        buttons.addWidget(self.clear_button, 1)
        layout.addLayout(buttons)

        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.hide()
        layout.addWidget(self.message)

        self.visible_count = QLabel()
        layout.addWidget(self.visible_count)

        self._tree.model().modelAboutToBeReset.connect(self.detach)
        self._tree.viewport().installEventFilter(self)
        self.hide()

    def attach(self, root_item: QTreeWidgetItem) -> None:
        self.detach()
        row_item = QTreeWidgetItem(root_item)
        row_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        row_item.setData(0, Qt.ItemDataRole.UserRole, {"type": "length_filter_panel"})
        host = QWidget()
        host_layout = QVBoxLayout(host)
        host_layout.setContentsMargins(0, 0, 0, 0)
        host_layout.setSpacing(0)
        host_layout.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setParent(host)
        host_layout.addWidget(self)
        self.show()
        self._tree.setItemWidget(row_item, 0, host)
        self._root_item = root_item
        self._row_item = row_item
        self.sync()

    def detach(self) -> None:
        if self._row_item is None:
            return
        row_item = self._row_item
        self._row_item = None
        self._root_item = None
        self.hide()
        self.setParent(self._host_parent)
        self._tree.removeItemWidget(row_item, 0)

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Resize and self._row_item is not None:
            self._update_size_hint()
        return super().eventFilter(watched, event)

    def _update_size_hint(self) -> None:
        if self._row_item is None:
            return
        host = self._tree.itemWidget(self._row_item, 0)
        if host is None:
            return
        depth, parent = 0, self._row_item.parent()
        while parent is not None:
            depth += 1
            parent = parent.parent()
        rect = self._tree.visualItemRect(self._row_item)
        left = (
            rect.left() + self._tree.horizontalScrollBar().value()
            if rect.isValid() and rect.left() + self._tree.horizontalScrollBar().value() >= 0
            else (depth + 1) * self._tree.indentation()
        )
        width = max(112, self._tree.viewport().width() - left - 6)
        self.setFixedWidth(width)
        layout = self.layout()
        height = (
            layout.totalHeightForWidth(width)
            if layout.hasHeightForWidth()
            else layout.sizeHint().height()
        )
        height = max(24, height + 6)
        self.setFixedHeight(height)
        host.setFixedHeight(height)
        self._row_item.setSizeHint(0, QSize(0, height))
        if not self._tree.signalsBlocked():
            self._tree.scheduleDelayedItemsLayout()

    def _set_message(self, text: str) -> None:
        self.message.setText(text)
        self.message.setVisible(bool(text))
        self._update_size_hint()

    def _length_range(self):
        lengths = self.mw.streamline_lengths_mm
        if lengths is None or len(lengths) == 0:
            return None
        key = (self.mw._tractogram_data_version, id(lengths))
        if self._range_cache is not None and self._range_cache[0] == key:
            return self._range_cache[1]
        bounds = (float(np.min(lengths)), float(np.max(lengths)))
        self._range_cache = (key, bounds)
        return bounds

    def _sync_sliders(self) -> None:
        bounds = self._length_range()
        self._range = bounds
        if bounds is None:
            with signals_blocked(self.min_slider, self.max_slider):
                self.min_slider.setValue(0)
                self.max_slider.setValue(_SLIDER_STEPS)
            self.min_slider.setEnabled(False)
            self.max_slider.setEnabled(False)
            return
        low, high = bounds
        span = high - low
        enabled = span > 0 and not self._measuring_apply
        self.min_slider.setEnabled(enabled)
        self.max_slider.setEnabled(enabled)
        minimum, maximum = self.mw.length_bounds or (None, None)
        if span <= 0:
            min_pos, max_pos = 0, _SLIDER_STEPS
        else:
            min_pos = (
                0
                if minimum is None
                else max(0, min(_SLIDER_STEPS, int(round(((minimum - low) / span) * _SLIDER_STEPS))))
            )
            max_pos = (
                _SLIDER_STEPS
                if maximum is None
                else max(0, min(_SLIDER_STEPS, int(round(((maximum - low) / span) * _SLIDER_STEPS))))
            )
            if min_pos > max_pos:
                max_pos = min_pos
        with signals_blocked(self.min_slider, self.max_slider):
            self.min_slider.setValue(min_pos)
            self.max_slider.setValue(max_pos)

    def _on_slider_changed(self, is_min: bool, pos: int) -> None:
        if self._range is None:
            return
        low, high = self._range
        span = high - low
        if span <= 0:
            return
        mm = low + (pos / _SLIDER_STEPS) * span
        slider = self.min_slider if is_min else self.max_slider
        if is_min:
            self.minimum.setText("" if pos <= 0 else _format_slider_mm(mm))
            if pos > self.max_slider.value():
                with signals_blocked(self.max_slider):
                    self.max_slider.setValue(pos)
                self.maximum.setText("" if pos >= _SLIDER_STEPS else _format_slider_mm(mm))
        else:
            self.maximum.setText("" if pos >= _SLIDER_STEPS else _format_slider_mm(mm))
            if pos < self.min_slider.value():
                with signals_blocked(self.min_slider):
                    self.min_slider.setValue(pos)
                self.minimum.setText("" if pos <= 0 else _format_slider_mm(mm))
        if not slider.isSliderDown():
            self.apply()

    def _on_slider_released(self) -> None:
        if self._range is not None:
            self.apply()

    def sync(self) -> None:
        mw = self.mw
        if self.version != mw._tractogram_data_version:
            self.version = mw._tractogram_data_version
            self._pending_bounds = None
            for field, value in zip(
                (self.minimum, self.maximum), mw.length_bounds or (None, None)
            ):
                field.setText("" if value is None else _number(value))
            self._set_message("")
            self._set_measuring(False)
        self.visible_count.setText(f"{len(mw.visible_indices):,} visible")
        self._sync_sliders()
        if self._root_item is not None and self._row_item is not None:
            host = self._tree.itemWidget(self._row_item, 0)
            if host is not None:
                host.setVisible(self._root_item.isExpanded())
        self._update_size_hint()

    def select(self) -> None:
        self.sync()
        if self._root_item is not None and not self._root_item.isExpanded():
            with signals_blocked(self._tree):
                self._root_item.setExpanded(True)
            host = self._tree.itemWidget(self._row_item, 0)
            if host is not None:
                host.setVisible(True)
            self._update_size_hint()
            self._tree.doItemsLayout()

    def open(self) -> None:
        self.sync()
        self._tree.doItemsLayout()
        self._update_size_hint()
        if self._row_item is not None:
            self._tree.scrollToItem(self._row_item)
        if (
            self.mw.tractogram_data is not None
            and self.mw.streamline_lengths_mm is None
        ):
            self._start_worker(None)

    def close_dropdown(self) -> None:
        if self._row_item is not None:
            host = self._tree.itemWidget(self._row_item, 0)
            if host is not None:
                host.hide()
            self._tree.doItemsLayout()

    def _set_measuring(self, measuring: bool) -> None:
        changed = self._measuring_apply != measuring
        self._measuring_apply = measuring
        for control in (self.minimum, self.maximum, self.apply_button):
            control.setEnabled(not measuring)
        if measuring:
            self.min_slider.setEnabled(False)
            self.max_slider.setEnabled(False)
        else:
            self._sync_sliders()
        if changed and hasattr(self.mw, "_update_action_states"):
            self.mw._update_action_states()

    def _commit(self, bounds) -> None:
        mw = self.mw
        self._set_message("")
        if bounds != mw.length_bounds:
            mw.length_bounds = bounds
            mark_dirty = getattr(mw, "_mark_dirty", None)
            if callable(mark_dirty):
                mark_dirty()
            mw.roi_manager._apply_filters_with_skip_protection()
            self.visible_count.setText(f"{len(mw.visible_indices):,} visible")
            self._sync_sliders()
            mw._update_data_panel_display()
        else:
            self._sync_sliders()

    def clear(self) -> None:
        worker = getattr(self.mw, "_length_worker", None)
        if worker is not None:
            worker.cancel()
        self._pending_bounds = None
        self.minimum.clear()
        self.maximum.clear()
        self._set_measuring(False)
        self._commit(None)

    def _start_worker(self, pending_bounds) -> None:
        mw = self.mw
        existing = getattr(mw, "_length_worker", None)
        if (
            existing is not None
            and getattr(existing, "tractogram_version", None) == mw._tractogram_data_version
            and not existing.is_cancelled
            and (existing.isRunning() or existing.has_pending_result)
        ):
            if pending_bounds is not None:
                self._pending_bounds = pending_bounds
                self._set_message("Measuring streamline lengths…")
                self._set_measuring(True)
            return

        worker = _LengthWorker(mw)
        generation = workers.register_background_worker(
            mw, "_length_worker", "_length_generation", worker,
        )
        self._pending_bounds = pending_bounds
        self._set_message("Measuring streamline lengths…")
        if pending_bounds is not None:
            self._set_measuring(True)
        else:
            self._sync_sliders()

        def finished():
            if worker.isRunning():
                QTimer.singleShot(10, finished)
                return
            try:
                if (
                    mw.tractogram_data is not None
                    and worker.tractogram_version == mw._tractogram_data_version
                    and not mw._shutdown_requested
                    and workers.worker_is_current(
                        mw, "_length_worker", "_length_generation", worker, generation
                    )
                ):
                    pending = self._pending_bounds
                    self._pending_bounds = None
                    self._set_measuring(False)
                    if worker.error is not None:
                        self._set_message(worker.error)
                    else:
                        mw.streamline_lengths_mm = worker.lengths
                        self._set_message("")
                        self._sync_sliders()
                        if pending is not None:
                            self._commit(pending)
            finally:
                worker.discard_pending_result()
                workers.release_background_worker(mw, "_length_worker", worker)
                workers.release_deferred_trx_owners(mw)
                worker.deleteLater()

        worker.finished.connect(finished, Qt.ConnectionType.QueuedConnection)
        worker.start()
        mw._update_action_states()

    def apply(self) -> None:
        mw = self.mw
        if mw.tractogram_data is None or self.version != mw._tractogram_data_version:
            return
        locale = self.locale()
        locale.setNumberOptions(QLocale.NumberOption.RejectGroupSeparator)
        bounds = []
        try:
            for field in (self.minimum, self.maximum):
                raw = field.text().strip()
                if raw:
                    value, ok = locale.toDouble(raw)
                    if not ok:
                        value = float(raw)
                    bounds.append(value)
                else:
                    bounds.append(None)
            if bounds == [None, None]:
                self.clear()
                return
            validate_length_bounds(bounds)
        except (ValueError, OverflowError):
            self._set_message(
                "Enter non-negative numbers with minimum less than or equal to maximum."
            )
            return
        if mw.streamline_lengths_mm is not None:
            self._commit(tuple(bounds))
            return
        self._start_worker(tuple(bounds))
