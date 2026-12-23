"""Check that both effective palettes generate complete Qt stylesheet rules."""

import re

import pytest

from tractedit_pkg.ui.theme_manager import ThemeManager, ThemeMode, _tokens


@pytest.mark.parametrize("mode", [ThemeMode.LIGHT, ThemeMode.DARK])
def test_generated_stylesheets_have_complete_rules(mode):
    manager = ThemeManager.__new__(ThemeManager)
    manager._current_mode = mode
    dark = manager.is_dark_theme()
    styles = (
        manager._application_stylesheet(dark),
        manager.tree_style(dark), manager.get_button_style_default(),
        manager.get_button_style_active(), manager.get_slider_style(),
        manager.get_spinbox_style(), manager.get_progress_bar_style(),
        manager.get_progress_dialog_style(), manager.brush_value_style(),
    )
    for stylesheet in (
        manager.get_button_style_default(), manager.get_button_style_active(),
        manager.get_slider_style(), manager.get_spinbox_style(),
        manager.get_progress_dialog_style(),
    ):
        assert ":focus" in stylesheet and ":disabled" in stylesheet
    assert ":disabled" in manager.brush_value_style()
    tree_qss = manager.tree_style(dark)
    assert "QTreeWidget:focus" in tree_qss
    assert "QTreeWidget#loadedDataTree:focus" not in tree_qss
    assert "outline: 0;" in tree_qss
    assert f"border-top: 2px solid {_tokens(dark)['focus']};" in tree_qss
    rule = r"[^{}]+\{(?:\s*[\w-]+:\s*[^{};]+;)+\s*\}"
    for stylesheet in styles:
        assert re.fullmatch(rf"(?:{rule}\s*)+", stylesheet), stylesheet


@pytest.mark.parametrize("is_dark", [False, True])
def test_macos_stylesheet_covers_toolbar_and_preserves_dock_buttons(is_dark):
    rule = r"[^{}]+\{(?:\s*[\w-]+:\s*[^{};]+;)+\s*\}"
    mac_style = ThemeManager._application_stylesheet(is_dark, is_macos=True)
    other_style = ThemeManager._application_stylesheet(is_dark, is_macos=False)
    assert re.fullmatch(rf"(?:{rule}\s*)+", mac_style), mac_style
    assert "QToolBar {" in mac_style and "QToolBar QLabel {" in mac_style
    assert "QStatusBar {" in mac_style and "titlebar-close-icon: none" not in mac_style
    assert "QToolBar {" not in other_style
    for style in (mac_style, other_style):
        assert "titlebar-close-icon: none" not in style
        assert "titlebar-normal-icon: none" not in style


def _relative_luminance(color):
    channels = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        for c in channels
    ]
    return sum(c * weight for c, weight in zip(linear, (0.2126, 0.7152, 0.0722)))


@pytest.mark.parametrize("dark", [False, True])
def test_theme_contrast(dark):
    tokens = _tokens(dark)
    icon = "#ffffff" if dark else "#000000"
    pairs = (
        ("accent", "window", 4.5), ("disabled", "base", 4.5),
        ("#ffffff", "highlight", 4.5), ("#ffffff", "selection", 4.5),
        ("#ffffff", "selection_hover", 4.5), ("progress_text", "progress_fill", 4.5),
        ("progress_text", "progress_background", 4.5),
        ("progress_fill", "progress_background", 3), ("accent", "groove", 3),
        (icon, "active", 3), (icon, "active_hover", 3),
        ("active", "window", 3), ("active_hover", "window", 3),
        ("highlight", "base", 3), ("selection", "base", 3),
        ("focus", "active", 3), ("focus", "groove", 3),
        ("focus", "base", 3), ("focus", "header_bg", 3),
        ("text", "header_bg", 4.5),
        ("border", "button_hover", 3), ("border", "button_checked", 3),
    )
    for foreground, background, minimum in pairs:
        values = [_relative_luminance(tokens.get(key, key)) for key in (foreground, background)]
        ratio = (max(values) + 0.05) / (min(values) + 0.05)
        assert ratio >= minimum, (foreground, background, ratio)


@pytest.mark.parametrize("dark", [False, True])
def test_splitter_colors_match_theme_tokens(dark):
    tokens = _tokens(dark)
    assert ThemeManager.splitter_colors(dark) == (
        tokens["window"],
        tokens["hairline"],
        tokens["grip"],
        tokens["focus"],
    )
