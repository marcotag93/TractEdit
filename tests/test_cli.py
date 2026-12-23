"""Regression tests for the TractEdit command-line interface."""

import sys
from unittest.mock import Mock

import pytest

import main as tractedit_main
from tractedit_pkg import __version__
from tractedit_pkg.cli import build_argument_parser, gui_document_paths


@pytest.mark.parametrize("document", ["T1.nii", "T1 scan.NII.GZ"])
def test_gui_image_document(document):
    assert gui_document_paths(document, None) == (None, document)
    with pytest.raises(ValueError):
        gui_document_paths(document, "other.nii")


@pytest.mark.parametrize("extension", ["trk", "trx", "tck", "vtk", "vtp", "OBJ", "tractedit-session", "nii", "NII.GZ"])
def test_open_with_document_argument(extension):
    document = rf"C:\Dati MRI\Fascicolo è 01.{extension}"
    args = build_argument_parser().parse_args([document])
    expected = (None, document) if extension in {"nii", "NII.GZ"} else (document, None)
    assert gui_document_paths(args.bundle, args.anat) == expected


def test_gui_bundle_with_explicit_reference_and_generic_gzip():
    assert gui_document_paths("AF.trk", "T1.nii.gz") == ("AF.trk", "T1.nii.gz")
    assert gui_document_paths("archive.gz", None) == ("archive.gz", None)


def test_obj_document_uses_interactive_mesh_loader(tmp_path, monkeypatch):
    from tractedit_pkg.main_window import MainWindow, file_io

    path = tmp_path / "Superficie è 01.OBJ"
    path.touch()
    window = Mock()
    load_streamlines = Mock()
    monkeypatch.setattr(file_io, "load_streamlines_file", load_streamlines)

    MainWindow.load_initial_files(window, *gui_document_paths(str(path), None))

    window.mesh_manager.load.assert_called_once_with(str(path))
    window.settings.setValue.assert_called_once_with("files/lastOpenDirectory", str(tmp_path))
    load_streamlines.assert_not_called()


@pytest.mark.parametrize("options", [
    ["--anat", "T1.nii"], ["--load-roi", "roi.nii"],
    ["--roi", "1", "2", "3"], ["--radius", "2"],
    ["--convert-to", "out.trk"], ["--density-map", "out.nii"],
])
def test_session_rejects_additional_inputs_and_exports(monkeypatch, capsys, options):
    monkeypatch.setattr(sys, "argv", ["tractedit", "MRI è.TRACTEDIT-SESSION", *options])
    with pytest.raises(SystemExit) as error:
        tractedit_main.main()
    assert error.value.code == 2
    assert "Open a saved session on its own" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["-v", "-V", "--version"])
def test_version_flags_exit_cleanly_and_print_current_version(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["tractedit", flag])

    with pytest.raises(SystemExit) as exc_info:
        tractedit_main.main()

    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert f"Version: {__version__}" in out
    assert "https://tractedit.org" in out
    assert "<marco.tagliaferri@unitn.it>  <marco.tagliaferri93@gmail.com>" in out


def test_help_output_includes_documentation_reference_url():
    help_text = build_argument_parser().format_help()
    assert "https://tractedit.org/reference/" in help_text


def test_conversion_uses_anatomical_grid_in_scanner_ras(tmp_path, monkeypatch):
    import nibabel as nib
    import numpy as np

    source = tmp_path / "source.tck"
    output = tmp_path / "converted.trk"
    reference = tmp_path / "reference.nii"
    affine = np.diag([-2., 3., 4., 1.])
    affine[0, 3] = 12.
    points = np.array([[10., 3., 4.], [8., 6., 8.]], dtype=np.float32)
    nib.streamlines.save(nib.streamlines.Tractogram(
        [points], affine_to_rasmm=np.eye(4)
    ), str(source))
    nib.save(nib.Nifti1Image(np.zeros((7, 8, 9), dtype=np.uint8), affine), reference)
    monkeypatch.setattr(sys, "argv", [
        "tractedit", str(source), "--anat", str(reference), "--convert-to", str(output),
    ])
    with pytest.raises(SystemExit) as result:
        tractedit_main.main()
    assert result.value.code == 0
    converted = nib.streamlines.load(str(output))
    np.testing.assert_array_equal(converted.header["dimensions"], [7, 8, 9])
    np.testing.assert_allclose(converted.header["voxel_to_rasmm"], affine)
    np.testing.assert_allclose(converted.streamlines[0], points, atol=1e-5)


def test_conversion_rejects_missing_anatomical_reference_early(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source.tck"
    source.write_bytes(b"not read")
    output = tmp_path / "converted.trk"
    missing = tmp_path / "missing.nii.gz"
    monkeypatch.setattr(sys, "argv", [
        "tractedit", str(source), "--anat", str(missing), "--convert-to", str(output),
    ])
    with pytest.raises(SystemExit) as result:
        tractedit_main.main()
    assert result.value.code == 1
    assert not output.exists()
    assert "Anatomical reference not found" in capsys.readouterr().err


def test_filtered_headless_outputs(tmp_path, monkeypatch):
    import json
    import nibabel as nib
    import numpy as np

    source = tmp_path / "source.tck"
    roi = tmp_path / "waypoint.nii"
    atlas = tmp_path / "atlas.nii"
    lines = [np.array([[0, y, 0], [4, y, 0]], dtype=np.float32) for y in range(3)]
    nib.streamlines.save(nib.streamlines.Tractogram(lines, affine_to_rasmm=np.eye(4)), str(source))
    mask = np.zeros((5, 3, 1), dtype=np.int16)
    mask[2, :, 0] = [1, -1, 1]
    nib.save(nib.Nifti1Image(mask, np.eye(4)), roi)
    labels = np.zeros_like(mask)
    labels[0] = 3
    labels[-1] = 7
    nib.save(nib.Nifti1Image(labels, np.eye(4)), atlas)

    def run(*options):
        monkeypatch.setattr(sys, "argv", ["tractedit", str(source), *map(str, options)])
        with pytest.raises(SystemExit) as result:
            tractedit_main.main()
        assert result.value.code == 0

    out = tmp_path / "report.json"
    run("--include-roi", roi, "--min-length", 4, "--stats-json", out)
    assert json.loads(out.read_text()) == dict(
        input_streamlines=3, n_streamlines=2, length_min_mm=4, length_max_mm=4, length_mean_mm=4,
    )
    run("--exclude-roi", roi, "--atlas", atlas, "--connectivity-out", out)
    matrix = json.loads(out.read_text())
    assert matrix["labels"] == [3, 7]
    assert matrix["matrix"] == [[0, 1], [1, 0]]
    bundle = tmp_path / "result.trk"
    run("--medoid", bundle)
    np.testing.assert_array_equal(nib.streamlines.load(str(bundle)).streamlines[0], lines[1])
    run("--include-roi", roi, "--centroid", bundle)
    centroid = nib.streamlines.load(str(bundle)).streamlines[0]
    assert centroid.shape == (100, 3)
    np.testing.assert_allclose(centroid[:, 1], 1)
    run("--exclude-roi", roi, "--convert-to", bundle)
    restored = nib.streamlines.load(str(bundle)).streamlines
    assert len(restored) == 1
    np.testing.assert_array_equal(restored[0], lines[1])
    run("--exclude-roi", roi, "--density-map", out.with_suffix(".nii"), "--anat", atlas)
    expected = np.zeros_like(mask)
    expected[[0, 4], 1, 0] = 1
    np.testing.assert_array_equal(nib.load(out.with_suffix(".nii")).dataobj, expected)


def test_verify_session_requires_matching_sources(tmp_path, monkeypatch):
    from tractedit_pkg.session.io import fingerprint, write_session

    source = tmp_path / "source.tck"
    source.write_bytes(b"first")
    session = tmp_path / "work.tractedit-session"
    write_session(session, {"sources": {"tractogram": fingerprint(source)}, "state": {}, "views": {}})
    monkeypatch.setattr(sys, "argv", ["tractedit", "--verify-session", str(session)])
    with pytest.raises(SystemExit) as verified:
        tractedit_main.main()
    assert verified.value.code == 0
    source.write_bytes(b"other")
    with pytest.raises(SystemExit) as changed:
        tractedit_main.main()
    assert changed.value.code == 1


def test_headless_trx_batch_and_overwrite_guards(tmp_path, monkeypatch, capsys):
    import json
    import nibabel as nib
    import numpy as np
    import trx.trx_file_memmap as tbx
    from tractedit_pkg.reference_grid import ReferenceGrid

    source_trx = tmp_path / "bundle.trx"
    lines = [np.array([[0, y, 0], [4, y, 0]], dtype=np.float32) for y in range(3)]
    grid = ReferenceGrid(affine=np.eye(4), shape=(6, 6, 2), provenance="test")
    trx_obj = tbx.TrxFile.from_lazy_tractogram(
        nib.streamlines.Tractogram(lines, affine_to_rasmm=np.eye(4)),
        grid.trx_reference(nb_vertices=6, nb_streamlines=3),
    )
    trx_obj.groups["g1"] = np.array([0, 2], dtype=np.uint64).reshape(-1, 1)
    try:
        tbx.save(trx_obj, str(source_trx))
    finally:
        trx_obj.close()

    stats_out = tmp_path / "stats.json"
    medoid_out = tmp_path / "medoid.trk"
    for opts in (["--stats-json", stats_out], ["--medoid", medoid_out]):
        monkeypatch.setattr(sys, "argv", ["tractedit", str(source_trx), *map(str, opts)])
        with pytest.raises(SystemExit) as result:
            tractedit_main.main()
        assert result.value.code == 0
    assert json.loads(stats_out.read_text())["n_streamlines"] == 3
    np.testing.assert_array_equal(
        nib.streamlines.load(str(medoid_out)).streamlines[0], lines[1]
    )

    # Unfiltered --density-map must not overwrite --anat.
    anat = tmp_path / "anat.nii"
    nib.save(nib.Nifti1Image(np.zeros((6, 6, 2), dtype=np.uint8), np.eye(4)), anat)
    before_bytes = anat.read_bytes()
    monkeypatch.setattr(
        sys, "argv", ["tractedit", str(source_trx), "--anat", str(anat), "--density-map", str(anat)]
    )
    with pytest.raises(SystemExit) as overwrite_err:
        tractedit_main.main()
    assert overwrite_err.value.code == 1
    assert anat.read_bytes() == before_bytes
    assert "overwrite an input" in capsys.readouterr().err

    # Existing output with a missing filter ROI must not fail inside samefile().
    missing_roi = tmp_path / "missing_roi.nii"
    monkeypatch.setattr(
        sys, "argv",
        ["tractedit", str(source_trx), "--include-roi", str(missing_roi), "--stats-json", str(stats_out)],
    )
    with pytest.raises(SystemExit) as missing_err:
        tractedit_main.main()
    assert missing_err.value.code == 1
    assert "samefile" not in capsys.readouterr().err
