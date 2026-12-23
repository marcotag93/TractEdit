# -*- coding: utf-8 -*-

"""
Toolbars manager for TractEdit UI.

Handles creation of toolbars, status bar, and central widget setup.
"""

# ============================================================================
# Imports
# ============================================================================

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PyQt6.QtWidgets import (
    QFrame,
    QToolBar,
    QWidget,
    QHBoxLayout,
    QLabel,
    QCheckBox,
    QSpinBox,
    QSlider,
    QToolButton,
    QDoubleSpinBox,
    QSpacerItem,
    QSizePolicy,
    QLineEdit,
)
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QAction, QIcon, QPixmap, QImage

from .elided_label import ElidedLabel
from .theme_manager import ThemeManager
from ..utils import get_asset_path

if TYPE_CHECKING:
    from ..main_window import MainWindow

logger = logging.getLogger(__name__)


# ============================================================================
# Constants
# ============================================================================

# Constant for slider precision
SLIDER_PRECISION = 1000


# ============================================================================
# Toolbars Manager Class
# ============================================================================


def _separator() -> QFrame:
    frame = QFrame()
    frame.setFrameShape(QFrame.Shape.VLine)
    frame.setFrameShadow(QFrame.Shadow.Sunken)
    return frame


class _OpacitySlider(QSlider):
    def __init__(self, label: QLabel):
        super().__init__(Qt.Orientation.Horizontal)
        self.label = label

    def _update_label(self):
        target = self.property("opacityTarget")
        if target and self.isEnabled():
            text = f"{target} opacity {self.value()}%"
            min_width = self.label.fontMetrics().horizontalAdvance(
                f"{target} opacity 100%"
            )
            self.label.setMinimumWidth(min_width)
        else:
            text = "Opacity"
            self.label.setMinimumWidth(0)
            if not self.isEnabled():
                self.setToolTip("")
        self.label.setText(text)
        self.setAccessibleName(text)

    def sliderChange(self, change):
        super().sliderChange(change)
        if change == self.SliderChange.SliderValueChange:
            self._update_label()

    def event(self, event):
        handled = super().event(event)
        if event.type() == QEvent.Type.EnabledChange or (
            event.type() == QEvent.Type.DynamicPropertyChange
            and event.propertyName() == b"opacityTarget"
        ):
            self._update_label()
        return handled


class ToolbarsManager:
    """
    Manages toolbar and status bar creation for the main window.

    This class handles:
    - Creating the main toolbar with skip/density controls
    - Creating the scalar range toolbar
    - Setting up the status bar
    - Setting up the central widget with VTK panel
    """

    def __init__(self, main_window: "MainWindow") -> None:
        """
        Initialize the toolbars manager.

        Args:
            main_window: Reference to the parent MainWindow instance.
        """
        self.mw = main_window

    def _get_button_style_default(self) -> str:
        """Returns the default button style from theme manager."""
        manager = getattr(self.mw, "theme_manager", None)
        return manager.get_button_style_default() if manager else ThemeManager.button_style(False)

    def create_main_toolbar(self) -> None:
        """Creates the main toolbar with skip, opacity, and drawing controls."""
        mw = self.mw

        mw.main_toolbar = QToolBar("Main Tools", mw)
        mw.main_toolbar.setObjectName("MainToolbar")
        mw.addToolBar(Qt.ToolBarArea.TopToolBarArea, mw.main_toolbar)

        # Container for Toolbar Widgets
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)

        # Skip / Density Control
        mw.skip_checkbox = QCheckBox()
        mw.skip_checkbox.setChecked(False)
        mw.skip_checkbox.toggled.connect(mw._on_skip_toggled)
        layout.addWidget(mw.skip_checkbox)

        # Skip label - natural width to keep it attached to the spinbox
        skip_label = QLabel("Skip %: ")
        layout.addWidget(skip_label)

        # Skip spinbox with fixed width for consistent layout
        mw.skip_spinbox = QSpinBox()
        mw.skip_spinbox.setRange(0, 99)
        mw.skip_spinbox.setValue(0)
        mw.skip_spinbox.setToolTip(
            "Percentage of streamlines to skip for rendering (0 = Show All, 99 = Show 1%)"
        )
        mw.skip_spinbox.setEnabled(False)
        mw.skip_spinbox.setFixedWidth(75)
        mw.skip_spinbox.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        mw.skip_spinbox.editingFinished.connect(mw._on_skip_changed)
        layout.addWidget(mw.skip_spinbox)

        # Spacer
        layout.addSpacing(5)
        layout.addWidget(_separator())
        layout.addSpacing(5)

        # Opacity Control
        mw.opacity_label = QLabel("Opacity")
        layout.addWidget(mw.opacity_label)

        mw.opacity_slider = _OpacitySlider(mw.opacity_label)
        mw.opacity_label.setBuddy(mw.opacity_slider)
        mw.opacity_slider.setRange(0, 100)
        mw.opacity_slider.setValue(100)
        mw.opacity_slider.setFixedWidth(120)
        mw.opacity_slider.setEnabled(False)
        mw.opacity_slider.valueChanged.connect(mw._on_opacity_slider_changed)
        layout.addWidget(mw.opacity_slider)

        # Drawing Mode Buttons
        layout.addSpacing(10)
        self._add_drawing_mode_buttons(layout)

        # Sphere Radius Control (visible only when sphere mode is active)
        self._add_sphere_radius_control(layout)

        # Brush Size Control
        layout.addSpacing(5)
        layout.addWidget(_separator())
        layout.addSpacing(5)

        mw.brush_label = QLabel("Brush:")
        mw.brush_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(mw.brush_label)

        # Brush size value label
        mw.brush_size_label = QLabel(f"{mw.draw_brush_size}")
        mw.brush_size_label.setStyleSheet(mw.theme_manager.brush_value_style())
        layout.addWidget(mw.brush_size_label)

        # Brush size slider
        mw.brush_size_slider = QSlider(Qt.Orientation.Horizontal)
        mw.brush_size_slider.setRange(1, 10)
        mw.brush_size_slider.setValue(mw.draw_brush_size)
        mw.brush_size_slider.setToolTip("Brush size: 1-10 voxels")
        mw.brush_size_slider.setFixedWidth(100)
        mw.brush_size_slider.valueChanged.connect(mw._on_brush_size_changed)
        mw.brush_size_slider.setStyleSheet(mw.theme_manager.get_slider_style())
        layout.addWidget(mw.brush_size_slider)

        for control in (mw.brush_label, mw.brush_size_label, mw.brush_size_slider):
            control.setEnabled(mw.draw_mode_action.isEnabled())
            mw.draw_mode_action.enabledChanged.connect(control.setEnabled)

        # Add stretch to push items to the left
        layout.addStretch()

        # Add container to toolbar
        mw.main_toolbar.addWidget(container)

    def _add_drawing_mode_buttons(self, layout: QHBoxLayout) -> None:
        """Adds drawing mode buttons to the toolbar layout."""
        mw = self.mw

        # Get theme-aware button style
        button_style = self._get_button_style_default()

        modes = (
            ("draw", self._create_pencil_icon),
            ("erase", self._create_eraser_icon),
            ("sphere", self._create_sphere_icon),
            ("rectangle", self._create_rectangle_icon),
        )
        for mode, create_icon in modes:
            button = QToolButton()
            setattr(mw, f"{mode}_mode_button", button)
            action = getattr(mw, f"{mode}_mode_action")
            action.setIcon(create_icon())
            button.setDefaultAction(action)
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            button.setStyleSheet(button_style)
            layout.addWidget(button)

    def _add_sphere_radius_control(self, layout: QHBoxLayout) -> None:
        """
        Adds the sphere radius control to the toolbar.

        Creates a container with a label and spinbox for precise radius input.
        The container is initially hidden and shown only when sphere mode is active.
        """
        mw = self.mw

        # Container widget for sphere radius controls
        mw.sphere_radius_container = QWidget()
        radius_layout = QHBoxLayout(mw.sphere_radius_container)
        radius_layout.setContentsMargins(0, 0, 0, 0)
        radius_layout.setSpacing(5)

        # Separator
        separator = _separator()
        radius_layout.addWidget(separator)
        radius_layout.addSpacing(10)

        # Label
        radius_label = QLabel("Radius:")
        radius_label.setStyleSheet("font-weight: bold;")
        radius_layout.addWidget(radius_label)

        # Spinbox for radius value
        mw.sphere_radius_spinbox = QDoubleSpinBox()
        mw.sphere_radius_spinbox.setRange(0.5, 100.0)
        mw.sphere_radius_spinbox.setSingleStep(0.5)
        mw.sphere_radius_spinbox.setValue(5.0)
        mw.sphere_radius_spinbox.setSuffix(" mm")
        mw.sphere_radius_spinbox.setDecimals(1)
        mw.sphere_radius_spinbox.setToolTip(
            "Set sphere radius in mm.\n"
            "Ctrl+Scroll over 2D views also adjusts radius."
        )
        mw.sphere_radius_spinbox.setFixedWidth(90)
        mw.sphere_radius_spinbox.setStyleSheet(mw.theme_manager.get_spinbox_style())
        # Preview on value change, apply on editing finished
        mw.sphere_radius_spinbox.valueChanged.connect(mw._on_sphere_radius_preview)
        mw.sphere_radius_spinbox.editingFinished.connect(mw._on_sphere_radius_changed)
        radius_layout.addWidget(mw.sphere_radius_spinbox)

        # Add container to main layout
        layout.addWidget(mw.sphere_radius_container)
        mw.sphere_radius_container.setVisible(False)

    def _is_dark_theme(self) -> bool:
        """Checks if the current theme is dark."""
        if getattr(self.mw, "theme_manager", None) is not None:
            return self.mw.theme_manager.is_dark_theme()
        return False

    def _create_themed_icon(self, asset_name: str) -> QIcon:
        """
        Creates a theme-aware icon from the given asset.

        For dark themes, the icon is inverted to ensure visibility.
        For light themes, the original icon is used.

        Args:
            asset_name: Name of the icon file in the assets folder.

        Returns:
            QIcon: Themed icon suitable for the current theme.
        """
        icon_path = get_asset_path(asset_name)
        pixmap = QPixmap(icon_path)

        if pixmap.isNull():
            logger.warning(f"Could not load icon from {icon_path}")
            return QIcon()

        if self._is_dark_theme():
            # Convert to QImage and use Qt's optimized inversion
            # InvertRgb mode inverts only RGB values, preserving alpha channel
            image = pixmap.toImage()
            image.invertPixels(QImage.InvertMode.InvertRgb)
            pixmap = QPixmap.fromImage(image)

        return QIcon(pixmap)

    def _create_pencil_icon(self) -> QIcon:
        """Loads the pencil icon from the assets folder with theme awareness."""
        return self._create_themed_icon("pencil.png")

    def _create_eraser_icon(self) -> QIcon:
        """Loads the eraser icon from the assets folder with theme awareness."""
        return self._create_themed_icon("eraser.png")

    def _create_sphere_icon(self) -> QIcon:
        """Loads the sphere icon from the assets folder with theme awareness."""
        return self._create_themed_icon("sphere.png")

    def _create_rectangle_icon(self) -> QIcon:
        """Loads the rectangle icon from the assets folder with theme awareness."""
        return self._create_themed_icon("rectangle.png")

    def create_scalar_toolbar(self) -> None:
        """Creates the toolbar for scalar range adjustment with sliders."""
        mw = self.mw

        mw.scalar_toolbar = QToolBar("Scalar Range", mw)
        mw.scalar_toolbar.setObjectName("ScalarToolbar")

        # Spinboxes for precise input/display
        mw.scalar_min_spinbox = QDoubleSpinBox(mw)
        mw.scalar_min_spinbox.setDecimals(3)
        mw.scalar_min_spinbox.setSingleStep(0.1)
        mw.scalar_min_spinbox.setRange(-1e9, 1e9)
        mw.scalar_min_spinbox.setToolTip("Min scalar value")

        mw.scalar_max_spinbox = QDoubleSpinBox(mw)
        mw.scalar_max_spinbox.setDecimals(3)
        mw.scalar_max_spinbox.setSingleStep(0.1)
        mw.scalar_max_spinbox.setRange(-1e9, 1e9)
        mw.scalar_max_spinbox.setToolTip("Max scalar value")

        # Sliders for interactive dragging
        mw.scalar_min_slider = QSlider(Qt.Orientation.Horizontal, mw)
        mw.scalar_min_slider.setRange(0, SLIDER_PRECISION)
        mw.scalar_min_slider.setToolTip("Drag to adjust min scalar value")

        mw.scalar_max_slider = QSlider(Qt.Orientation.Horizontal, mw)
        mw.scalar_max_slider.setRange(0, SLIDER_PRECISION)
        mw.scalar_max_slider.setValue(SLIDER_PRECISION)
        mw.scalar_max_slider.setToolTip("Drag to adjust max scalar value")

        # Reset Button
        mw.scalar_reset_button = QAction("Reset", mw)
        mw.scalar_reset_button.setStatusTip("Reset scalar range to data min/max")

        # Layout
        toolbar_widget = QWidget(mw)
        layout = QHBoxLayout(toolbar_widget)
        layout.setContentsMargins(5, 0, 5, 0)

        layout.addWidget(QLabel(" Min: "))
        layout.addWidget(mw.scalar_min_spinbox, 1)
        layout.addWidget(mw.scalar_min_slider, 3)

        layout.addSpacerItem(
            QSpacerItem(10, 0, QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Ignored)
        )

        layout.addWidget(QLabel(" Max: "))
        layout.addWidget(mw.scalar_max_spinbox, 1)
        layout.addWidget(mw.scalar_max_slider, 3)

        mw.scalar_toolbar.addWidget(toolbar_widget)
        mw.scalar_toolbar.addSeparator()
        mw.scalar_toolbar.addAction(mw.scalar_reset_button)

        mw.addToolBar(Qt.ToolBarArea.TopToolBarArea, mw.scalar_toolbar)
        mw.scalar_toolbar.setVisible(False)

        # Connect Signals
        mw.scalar_min_slider.valueChanged.connect(
            lambda val: mw.scalar_manager.slider_value_changed(val, mw.scalar_min_slider)
        )
        mw.scalar_max_slider.valueChanged.connect(
            lambda val: mw.scalar_manager.slider_value_changed(val, mw.scalar_max_slider)
        )
        mw.scalar_min_slider.sliderReleased.connect(mw.scalar_manager.trigger_vtk_update)
        mw.scalar_max_slider.sliderReleased.connect(mw.scalar_manager.trigger_vtk_update)
        mw.scalar_min_spinbox.editingFinished.connect(
            lambda: mw.scalar_manager.spinbox_value_changed(mw.scalar_min_spinbox)
        )
        mw.scalar_max_spinbox.editingFinished.connect(
            lambda: mw.scalar_manager.spinbox_value_changed(mw.scalar_max_spinbox)
        )
        mw.scalar_reset_button.triggered.connect(mw._reset_scalar_range)

    def setup_status_bar(self) -> None:
        """
        Creates and configures the status bar with permanent widgets for
        bundle/image info and interactive RAS coordinate display.
        """
        mw = self.mw

        # Create Container Widget
        mw.permanent_status_widget = QWidget(mw)
        layout = QHBoxLayout(mw.permanent_status_widget)
        layout.setContentsMargins(0, 0, 5, 0)
        layout.setSpacing(10)

        # Data Info Label
        mw.data_info_label = ElidedLabel()
        mw.data_info_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        mw.data_info_label.setText(" No data loaded ")
        mw.data_info_label.setObjectName("dataInfo")
        layout.addWidget(mw.data_info_label, 1)

        # RAS Coordinate Display
        mw.ras_label = QLabel("RAS: ", mw)
        mw.ras_label.setToolTip(
            "Current RAS coordinates. Enter values (e.g., '10.5, -5, 20') and press Enter."
        )
        layout.addWidget(mw.ras_label, 0)

        mw.ras_coordinate_input = QLineEdit("--, --, --", mw)
        mw.ras_coordinate_input.setToolTip(
            "Current RAS coordinates. Enter values (e.g., '10.5, -5, 20') and press Enter."
        )
        mw.ras_coordinate_input.setMinimumWidth(150)
        mw.ras_coordinate_input.setMaximumWidth(180)
        mw.ras_coordinate_input.setObjectName("rasCoordinates")
        layout.addWidget(mw.ras_coordinate_input, 0)

        # Add Container to Status Bar
        mw.status_bar = mw.statusBar()
        mw.status_bar.addPermanentWidget(mw.permanent_status_widget, 1)

        # Connect Signal for Manual Entry
        mw.ras_coordinate_input.returnPressed.connect(mw._on_ras_coordinate_entered)

    def setup_central_widget(self) -> None:
        """Sets up the main central widget which will contain the VTK panel."""
        from ..visualization import VTKPanel

        mw = self.mw

        mw.central_widget = QWidget()
        mw.setCentralWidget(mw.central_widget)
        mw.vtk_panel = VTKPanel(parent_widget=mw.central_widget, main_window_ref=mw)
