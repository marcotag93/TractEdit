"""Shared directory preference for the application's data pickers."""

import os


_LAST_OPEN_DIRECTORY = "files/lastOpenDirectory"


def remember_input_directory(settings, path):
    if settings is not None:
        settings.setValue(_LAST_OPEN_DIRECTORY, os.path.dirname(os.path.abspath(path)))


def nifti_save_path(path, parent):
    if not path or path.lower().endswith((".nii", ".nii.gz")):
        return path
    path += ".nii.gz"
    if os.path.lexists(path):
        from PyQt6.QtWidgets import QMessageBox

        answer = QMessageBox.question(
            parent, "Replace file?", f"{path} already exists. Replace it?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return ""
    return path


def choose_input(picker, parent, title, directory, filters):
    settings = getattr(getattr(parent, "mw", parent), "settings", None)
    if settings is not None:
        previous = settings.value(_LAST_OPEN_DIRECTORY, "")
        if isinstance(previous, str) and os.path.isdir(previous):
            directory = previous
    paths, selected_filter = picker(parent, title, directory, filters)
    if paths:
        first = paths if isinstance(paths, str) else paths[0]
        remember_input_directory(settings, first)
    return paths, selected_filter
