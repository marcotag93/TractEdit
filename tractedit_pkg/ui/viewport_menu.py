"""View menu controls for the anatomical image and the 3D camera."""


LAYOUTS = ("Standard", "2 × 2", "3D", "axial", "coronal", "sagittal")
CAMERA_DIRECTIONS = {
    "Anterior (A)": (0, 1, 0), "Posterior (P)": (0, -1, 0),
    "Left (L)": (-1, 0, 0), "Right (R)": (1, 0, 0),
    "Superior (S)": (0, 0, 1), "Inferior (I)": (0, 0, -1),
}


def _add_choice(parent, label, callback, checked=None):
    action = parent.addAction(label)
    if checked is not None:
        action.setCheckable(True)
        action.setChecked(checked)
    action.triggered.connect(callback)
    return action


def add_anatomical_display_actions(menu, mw, *, include_planes: bool = True):
    """Populate anatomical Window/Level, Interpolation, and Slice Alignment actions."""
    panel = getattr(mw, "vtk_panel", None)
    display = getattr(panel, "slice_manager", None) if panel is not None else None
    if display is None:
        return

    presets = menu.addMenu("Window/Level (Shift + drag in 2D)")
    presets.setEnabled(display.window_level is not None)
    for preset in display.intensity_ranges:
        _add_choice(presets, preset, lambda _, p=preset: display.set_window_preset(p))

    sampling = menu.addMenu("Interpolation")
    for label, linear in (("Nearest", False), ("Linear", True)):
        _add_choice(
            sampling,
            label,
            lambda _, l=linear: display.set_interpolation(l),
            display.linear == linear,
        )

    alignment = menu.addMenu("Slice Alignment")
    for label, world_ras in (
        ("World RAS", True),
        ("Native Voxel Grid", False),
    ):
        _add_choice(
            alignment,
            label,
            lambda _, w=world_ras: display.set_world_ras_slices(w),
            display.world_ras_slices == world_ras,
        )

    if not include_planes:
        return

    menu.addSeparator()

    def toggle(visible, plane=None):
        if plane is None:
            display.show_crosshairs = visible
        else:
            display.show_planes[plane] = visible
        display.set_anatomical_slice_visibility(mw.image_is_visible)

    for plane, visible in display.show_planes.items():
        _add_choice(
            menu,
            f"{plane.capitalize()} plane in 3D",
            lambda on, p=plane: toggle(on, p),
            visible,
        )
    _add_choice(menu, "Crosshairs in 2D", toggle, display.show_crosshairs)


def add_viewport_menus(menu, mw):
    layout = menu.addMenu("Viewport Layout")
    camera = menu.addMenu("3D Camera")
    image = menu.addMenu("Anatomical Display")

    def layout_actions():
        layout.clear()
        panel = mw.vtk_panel
        for name in LAYOUTS:
            _add_choice(
                layout,
                name.capitalize() if name.islower() else name,
                lambda _, n=name: panel.set_viewport_layout(n),
                panel.viewport_layout == name,
            )

    def camera_actions():
        camera.clear()
        panel = mw.vtk_panel
        for label, direction in CAMERA_DIRECTIONS.items():
            _add_choice(
                camera, label, lambda _, d=direction: panel.set_camera_direction(d)
            )
        camera.addSeparator()
        parallel = bool(panel.scene.GetActiveCamera().GetParallelProjection())
        for label, mode in (("Perspective", False), ("Orthographic", True)):
            _add_choice(
                camera,
                label,
                lambda _, m=mode: panel.set_parallel_projection(m),
                parallel == mode,
            )

    def image_actions():
        image.clear()
        add_anatomical_display_actions(image, mw, include_planes=True)

    layout.aboutToShow.connect(layout_actions)
    camera.aboutToShow.connect(camera_actions)
    image.aboutToShow.connect(image_actions)
