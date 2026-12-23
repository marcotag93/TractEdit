"""Small archive contracts independent of Qt and VTK."""

import json
import errno
import re
import zipfile

import numpy as np
import pytest

from tractedit_pkg.session.io import (
    SessionCancelled,
    SessionError,
    SourceResolutionError,
    fingerprint,
    read_session,
    resolve_session_sources,
    timestamped_path,
    write_session,
)


def test_numeric_round_trip_preserves_values_order_and_types(tmp_path):
    path = timestamped_path(str(tmp_path / "work"))
    values = np.array([0.25, -0.0, np.nan, np.inf, 256], dtype=np.float64)
    document = {
        "sources": {},
        "state": {"roi": values, "ids": {7, 2}, "history": [{"tuple": (2, 3)}]},
        "views": {4: True},
    }
    write_session(path, document)
    restored = read_session(path)
    assert restored["state"]["roi"].tobytes() == values.tobytes()
    assert restored["state"]["ids"] == {2, 7}
    assert restored["state"]["history"] == [{"tuple": (2, 3)}]
    assert restored["views"] == {4: True}


def test_numpy_integer_set_uses_compact_array_encoding(tmp_path):
    path = tmp_path / "numpy_indices.tractedit-session"
    values = {np.int64(1), np.uint32(3)}
    write_session(path, {"sources": {}, "state": values, "views": {}})
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert '"intset"' in json.dumps(manifest["payload"])
    assert read_session(path)["state"] == {1, 3}


def test_integer_set_outside_int64_range_keeps_its_value(tmp_path):
    path = tmp_path / "large_integer.tractedit-session"
    value = np.uint64(2**63)
    write_session(path, {"sources": {}, "state": {value}, "views": {}})
    assert read_session(path)["state"] == {2**63}


def test_timestamp_precedes_extension_and_does_not_accumulate(tmp_path):
    first = timestamped_path(str(tmp_path / "work.tractedit-session"))
    first.touch()
    second = timestamped_path(str(first))
    expected = r"work_\d{8}_\d{6}_\d{6}(?:_\d+)?\.tractedit-session"
    assert re.fullmatch(expected, first.name)
    assert re.fullmatch(expected, second.name)
    assert first != second

    legacy = timestamped_path(
        str(tmp_path / "work.tractedit-session-20260924_143025_123456")
    )
    assert re.fullmatch(expected, legacy.name)


def test_publication_never_overwrites_existing_file(tmp_path):
    path = tmp_path / "existing"
    path.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        write_session(path, {"sources": {}, "state": {}, "views": {}})
    assert path.read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "prefix", ["/home/user/", "/Users/user/", "C:\\data\\", "\\\\server\\share\\"]
)
@pytest.mark.parametrize("schema", [1, 2])
@pytest.mark.parametrize("nested", [False, True])
def test_relocate_source_from_another_os(tmp_path, prefix, schema, nested):
    directory = tmp_path / "data" if nested else tmp_path
    directory.mkdir(exist_ok=True)
    source = directory / "fascio è 01.trk"
    source.write_bytes(b"source geometry")
    record = fingerprint(source)
    record["path"] = prefix + source.name
    path = tmp_path / "portable.tractedit-session"
    original = tmp_path / "original.tractedit-session"
    write_session(
        original, {"sources": {"tractogram": record}, "state": {}, "views": {}}
    )
    with zipfile.ZipFile(original) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert "relative_sources" not in manifest
    manifest["schema"] = schema
    if nested:
        # Legacy archives carrying relative_sources still open cleanly.
        manifest["relative_sources"] = {"tractogram": "data/" + source.name}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
    assert read_session(path)["sources"]["tractogram"] == fingerprint(source)
    source.write_bytes(b"changed content")
    with pytest.raises(SessionError, match="changed"):
        read_session(path)


@pytest.mark.parametrize("existing", [False, True])
def test_publication_without_hardlinks(tmp_path, monkeypatch, existing):
    from tractedit_pkg import transactional_io

    def unsupported(*args):
        raise OSError(errno.EOPNOTSUPP, "Hard links unsupported")

    monkeypatch.setattr(transactional_io.os, "link", unsupported)
    path = tmp_path / "session è.tractedit-session"
    if existing:
        path.write_bytes(b"keep")
        with pytest.raises(FileExistsError):
            write_session(path, {"sources": {}, "state": {}, "views": {}})
        assert path.read_bytes() == b"keep"
    else:
        write_session(path, {"sources": {}, "state": {}, "views": {}})
        assert read_session(path)["state"] == {}
    assert list(tmp_path.iterdir()) == [path]


def test_cancellation_removes_partial_archive(tmp_path):
    path = tmp_path / "cancelled"
    with pytest.raises(SessionCancelled):
        write_session(
            path, {"sources": {}, "state": {}, "views": {}}, cancelled=lambda: True
        )
    assert list(tmp_path.iterdir()) == []


def test_source_changed_without_size_change_is_rejected(tmp_path):
    source = tmp_path / "input"
    source.write_bytes(b"original")
    path = tmp_path / "session"
    write_session(
        path,
        {"sources": {"tractogram": fingerprint(str(source))}, "state": {}, "views": {}},
    )
    source.write_bytes(b"modified")
    with pytest.raises(SessionError, match="changed"):
        read_session(path)


def test_object_arrays_never_serialize(tmp_path):
    path = tmp_path / "session"
    with pytest.raises(SessionError, match="numeric"):
        write_session(
            path, {"sources": {}, "state": {"bad": np.array([object()])}, "views": {}}
        )
    assert not path.exists()


@pytest.mark.parametrize("name", ["../outside", "/absolute", "arrays/../0.npy"])
def test_unsafe_members_are_rejected(tmp_path, name):
    path = tmp_path / "bad"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({}))
        archive.writestr(name, b"bad")
    with pytest.raises(SessionError, match="Invalid archive member"):
        read_session(path)


def test_duplicate_archive_members_are_rejected(tmp_path):
    path = tmp_path / "duplicate"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", "{}")
        with pytest.warns(UserWarning):
            archive.writestr("manifest.json", "{}")
    with pytest.raises(SessionError, match="Duplicate"):
        read_session(path)


def test_forged_array_shape_rejected_before_allocation(tmp_path, monkeypatch):
    import io

    path = tmp_path / "forged"
    valid = tmp_path / "valid"
    write_session(valid, {"sources": {}, "state": np.zeros(1), "views": {}})
    with zipfile.ZipFile(valid) as archive:
        manifest = archive.read("manifest.json")
    buffer = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buffer, {"descr": "<f8", "fortran_order": False, "shape": (10**12,)}
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", manifest)
        archive.writestr("arrays/0.npy", buffer.getvalue())
    monkeypatch.setattr(
        np, "empty", lambda *a, **kw: pytest.fail("Allocated forged shape")
    )
    with pytest.raises(SessionError, match="shape"):
        read_session(path)


def test_schema_version_rejected(tmp_path):
    path = tmp_path / "future"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "manifest.json", json.dumps({"format": "tractedit-session", "schema": 999})
        )
    with pytest.raises(SessionError, match="schema"):
        read_session(path)


def test_app_version_is_provenance_not_a_restore_requirement(tmp_path):
    original = tmp_path / "original"
    changed = tmp_path / "changed"
    write_session(original, {"sources": {}, "state": {"value": 7}, "views": {}})
    with zipfile.ZipFile(original) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    manifest["application_version"] = "99.0.0"
    with zipfile.ZipFile(changed, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))

    assert read_session(changed)["state"] == {"value": 7}


def test_source_destination_alias_rejected(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"data")
    with pytest.raises(SessionError, match="overwrite"):
        write_session(
            path,
            {
                "sources": {"tractogram": fingerprint(str(path))},
                "state": {},
                "views": {},
            },
        )
    assert path.read_bytes() == b"data"


def test_moved_session_alone_restores_via_original_paths(tmp_path, monkeypatch):
    from tractedit_pkg.session import io as session_io

    origin = tmp_path / "origin"
    origin.mkdir()
    tract = origin / "bundle.trk"
    anat = origin / "t1w.nii.gz"
    tract.write_bytes(b"tractogram-bytes")
    anat.write_bytes(b"anatomy-bytes")
    archive = origin / "work.tractedit-session"
    write_session(
        archive,
        {
            "sources": {
                "tractogram": fingerprint(str(tract)),
                "anatomy": fingerprint(str(anat)),
            },
            "state": {},
            "views": {},
        },
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    moved = elsewhere / archive.name
    archive.rename(moved)
    monkeypatch.setattr(
        session_io,
        "_index_session_directory",
        lambda *a, **kw: pytest.fail("Original-path restore scanned session folder"),
    )
    restored = read_session(moved)
    assert restored.resolution_mode == "original"
    assert restored["sources"]["tractogram"]["path"] == str(tract.resolve())
    assert restored["sources"]["anatomy"]["path"] == str(anat.resolve())


def test_packaged_folder_reconstructs_nested_tree_by_filename(tmp_path):
    origin = tmp_path / "origin"
    (origin / "a").mkdir(parents=True)
    (origin / "b").mkdir(parents=True)
    tract = origin / "bundle.trk"
    anat = origin / "a" / "volume.nii.gz"
    parc = origin / "b" / "volume.nii.gz"
    tract.write_bytes(b"tract-payload")
    anat.write_bytes(b"anat-alpha-payload")
    parc.write_bytes(b"parc-beta-payload-2")
    archive = origin / "pack.tractedit-session"
    write_session(
        archive,
        {
            "sources": {
                "tractogram": fingerprint(str(tract)),
                "anatomy": fingerprint(str(anat)),
                "parcellation": fingerprint(str(parc)),
            },
            "state": {},
            "views": {},
        },
    )
    shared = tmp_path / "shared"
    (shared / "dwi").mkdir(parents=True)
    (shared / "left").mkdir(parents=True)
    (shared / "right").mkdir(parents=True)
    copied_session = shared / archive.name
    copied_session.write_bytes(archive.read_bytes())
    copied_tract = shared / "dwi" / "bundle.trk"
    copied_anat = shared / "right" / "volume.nii.gz"
    copied_parc = shared / "left" / "volume.nii.gz"
    copied_tract.write_bytes(tract.read_bytes())
    copied_anat.write_bytes(anat.read_bytes())
    copied_parc.write_bytes(parc.read_bytes())
    tract.unlink()
    anat.unlink()
    parc.unlink()

    restored = read_session(copied_session)
    assert restored.resolution_mode == "session_folder"
    assert restored["sources"]["tractogram"]["path"] == str(copied_tract.resolve())
    assert restored["sources"]["anatomy"]["path"] == str(copied_anat.resolve())
    assert restored["sources"]["parcellation"]["path"] == str(copied_parc.resolve())


def test_partial_resolution_prioritizes_session_folder_and_reports_missing(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    tract = origin / "bundle.trk"
    anat = origin / "anatomy.nii.gz"
    odf = origin / "odf.nii.gz"
    tract.write_bytes(b"tract-data")
    anat.write_bytes(b"anat-data")
    odf.write_bytes(b"odf-data")
    archive = origin / "partial.tractedit-session"
    write_session(
        archive,
        {
            "sources": {
                "tractogram": fingerprint(str(tract)),
                "anatomy": fingerprint(str(anat)),
                "odf": fingerprint(str(odf)),
            },
            "state": {},
            "views": {},
        },
    )
    folder = tmp_path / "folder"
    folder.mkdir()
    moved = folder / archive.name
    archive.rename(moved)
    local_tract = folder / "bundle.trk"
    local_tract.write_bytes(tract.read_bytes())
    odf.unlink()

    decoded = read_session(moved, verify=False)
    resolve_session_sources(decoded, moved, allow_partial=True)
    assert decoded.resolution_mode == "partial"
    assert decoded["sources"]["tractogram"]["path"] == str(local_tract.resolve())
    assert decoded["sources"]["anatomy"]["path"] == str(anat.resolve())
    assert set(decoded.missing_sources) == {"odf"}
    assert decoded.missing_sources["odf"]["filename"] == "odf.nii.gz"

    with pytest.raises(SourceResolutionError) as exc_info:
        read_session(moved)
    assert set(exc_info.value.missing) == {"odf"}


def test_size_mismatch_skips_full_hash_and_reports_mismatch(tmp_path, monkeypatch):
    from tractedit_pkg.session import io as session_io

    source = tmp_path / "bundle.trk"
    source.write_bytes(b"original-bytes")
    archive = tmp_path / "work.tractedit-session"
    write_session(
        archive,
        {"sources": {"tractogram": fingerprint(str(source))}, "state": {}, "views": {}},
    )
    source.write_bytes(b"much-longer-changed-payload")
    monkeypatch.setattr(
        session_io,
        "checked_fingerprint",
        lambda *a, **kw: pytest.fail("Hashed file despite mismatched size"),
    )
    with pytest.raises(SourceResolutionError, match="SHA-256"):
        read_session(archive)


def test_cross_os_unicode_nfd_nfc_filename_matches_in_session_folder(tmp_path):
    import unicodedata

    nfc_name = unicodedata.normalize("NFC", "fascio è 01.trk")
    nfd_name = unicodedata.normalize("NFD", "fascio è 01.trk")
    source = tmp_path / nfc_name
    source.write_bytes(b"unicode-tract")
    record = fingerprint(str(source))
    record["path"] = "/Users/macos_user/data/" + nfd_name
    archive = tmp_path / "macos_origin.tractedit-session"
    write_session(archive, {"sources": {"tractogram": record}, "state": {}, "views": {}})
    restored = read_session(archive)
    assert restored.resolution_mode == "session_folder"
    assert source.samefile(restored["sources"]["tractogram"]["path"])


def test_roi_criteria_session_round_trip(tmp_path):
    source = tmp_path / "bundle.trk"
    source.write_bytes(b"tract-data")
    archive = tmp_path / "dissection.tractedit-session"
    modes = {"select": False, "include": True, "exclude": False,
             "endpoints": "either", "or_group": 3}
    state = {"roi_states": {"left": modes}, "length_bounds": (1., 25.)}
    write_session(archive, {"sources": {"tractogram": fingerprint(str(source))},
                            "state": state, "views": {}})
    with zipfile.ZipFile(archive) as zf:
        assert json.loads(zf.read("manifest.json"))["schema"] == 14
    assert read_session(archive)["state"] == state


def test_length_bounds_session_schema_and_validation(tmp_path):
    from tractedit_pkg.mesh.model import mesh_space_metadata, resolve_mesh_coordinates

    tract = tmp_path / "bundle.trk"
    tract.write_bytes(b"tract-data")
    archive = tmp_path / "length.tractedit-session"
    tract_record = fingerprint(str(tract))

    write_session(
        archive,
        {
            "sources": {"tractogram": tract_record},
            "state": {"length_bounds": (5.0, 20.0)},
            "views": {},
        },
    )
    with zipfile.ZipFile(archive) as zf:
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["schema"] == 13
    restored = read_session(archive)
    assert restored["state"]["length_bounds"] == (5.0, 20.0)

    with pytest.raises(SessionError, match="tractogram"):
        write_session(
            tmp_path / "no_tract.tractedit-session",
            {"sources": {}, "state": {"length_bounds": (5.0, None)}, "views": {}},
        )
    with pytest.raises(SessionError, match="non-negative"):
        write_session(
            tmp_path / "neg_zero.tractedit-session",
            {
                "sources": {"tractogram": tract_record},
                "state": {"length_bounds": (-0.0, None)},
                "views": {},
            },
        )

    mesh_file = tmp_path / "surface.obj"
    mesh_file.write_bytes(b"v 0 0 0\n")
    mesh_id = "12345678-1234-5678-1234-567812345678"
    coords = resolve_mesh_coordinates(mesh_space_metadata("obj_file", None), "RAS")
    legacy_mesh = {
        "id": mesh_id,
        "display_name": "surface.obj",
        "coordinate_system": coords["coordinate_system"],
        "coordinate_provenance": coords["coordinate_provenance"],
        "source_to_ras": coords["source_to_ras"],
        "visible": True,
        "opacity": 1.0,
        "color": np.array([0.8, 0.8, 0.8], dtype=np.float64),
    }
    with pytest.raises(SessionError, match="schema 6"):
        write_session(
            tmp_path / "legacy_mesh_len.tractedit-session",
            {
                "sources": {
                    "tractogram": tract_record,
                    f"mesh:{mesh_id}": fingerprint(str(mesh_file)),
                },
                "state": {
                    "mesh_layers": [legacy_mesh],
                    "length_bounds": (5.0, 20.0),
                },
                "views": {
                    "mesh_tree": {
                        "items": {mesh_id: (True, False)},
                        "current": None,
                        "expanded": False,
                    }
                },
            },
        )

    bad_schema = tmp_path / "bad_schema.tractedit-session"
    manifest["schema"] = 2
    with zipfile.ZipFile(bad_schema, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
    with pytest.raises(SessionError, match="schema 13"):
        read_session(bad_schema)


def test_validate_other_recipes_handles_explicit_none_primary():
    from tractedit_pkg.session.surface_mapping import validate_other_recipes
    from tractedit_pkg.surface_mapping import ALGORITHM_VERSION

    mesh_id = "12345678-1234-5678-1234-567812345678"
    recipe = {
        "mesh_id": mesh_id,
        "algorithm_version": ALGORITHM_VERSION,
        "parameters": {
            "mode": "endpoint_proximity",
            "scope": "visible",
            "max_distance_mm": 2.0,
        },
        "streamline_ids": np.array([0], dtype=np.int64),
        "display": {
            "visible": True,
            "markers_enabled": True,
            "qc_enabled": False,
            "map_enabled": False,
            "density_enabled": False,
            "endpoint_enabled": True,
            "intersections_enabled": False,
        },
    }
    state = {
        "streamline_count": 1,
        "mesh_layers": [{"id": mesh_id}],
        "surface_mapping_recipe": None,
        "other_surface_mapping_recipes": [recipe],
    }
    validate_other_recipes(state)


def test_descoteaux_session_round_trip(tmp_path):
    source = tmp_path / "odf.nii"
    source.write_bytes(b"ODF coefficients")
    path = tmp_path / "odf.tractedit-session"
    document = {"state": {"odf_basis_type": "descoteaux07"}, "views": {},
                "sources": {"odf": fingerprint(source)}}
    write_session(path, document)
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["schema"] == 18
        assert "Descoteaux07" in manifest["conventions"]
    assert read_session(path)["state"] == document["state"]


def test_cortical_overlay_info_session_schema_19_and_validation(tmp_path):
    import uuid
    from tractedit_pkg.mesh.model import mesh_space_metadata, resolve_mesh_coordinates
    from tractedit_pkg.mesh.presentation import MESH_TREE_COMPONENTS, default_mesh_presentation

    mesh_src = tmp_path / "lh.pial"
    mesh_src.write_bytes(b"mesh bytes")
    mesh_id = str(uuid.uuid4())
    meta = mesh_space_metadata("freesurfer_surface", ("RAS",), applied_affine=np.eye(4).ravel())
    coords = resolve_mesh_coordinates(meta, "from_file")
    base_record = {
        **coords,
        "id": mesh_id,
        "display_name": "lh.pial",
        "visible": True,
        "opacity": 1.0,
        "color": (0.8, 0.8, 0.8),
        "presentation": default_mesh_presentation(),
    }
    mesh_tree = {
        "items": {mesh_id: (False, False)},
        "current": None,
        "expanded": True,
        "components": {(mesh_id, comp): (False, False) for comp in MESH_TREE_COMPONENTS},
        "current_component": None,
    }

    parc_info = {
        "kind": "parcellation",
        "name": "lh.aparc.annot",
        "metric_label": "lh.aparc",
        "unit": "",
        "colormap": "viridis",
        "hemisphere": "LH",
        "label_indices": np.array([0, 1, -1], dtype=np.int64),
        "label_names": {0: "precentral", 1: "parsopercularis", -1: "unknown"},
    }
    rgba = np.array([[10, 20, 30, 255], [40, 50, 60, 255], [128, 128, 128, 255]], dtype=np.uint8)
    doc = {
        "sources": {f"mesh:{mesh_id}": fingerprint(mesh_src)},
        "state": {
            "mesh_layers": [
                {**base_record, "cortical_overlay": rgba, "cortical_overlay_info": parc_info}
            ]
        },
        "views": {"mesh_tree": mesh_tree},
    }
    session_path = tmp_path / "cortical_s19.tractedit-session"
    write_session(session_path, doc)
    with zipfile.ZipFile(session_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["schema"] == 19
        assert "MRtrix3/Tournier" in manifest["conventions"]
    decoded = read_session(session_path)
    restored_info = decoded["state"]["mesh_layers"][0]["cortical_overlay_info"]
    assert restored_info["label_names"] == parc_info["label_names"]
    np.testing.assert_array_equal(restored_info["label_indices"], parc_info["label_indices"])

    # Coexistence with Descoteaux07 ODF preserves schema 19 and Descoteaux07 convention.
    odf_src = tmp_path / "odf.nii"
    odf_src.write_bytes(b"ODF coefficients")
    combo_doc = {
        "sources": {
            f"mesh:{mesh_id}": fingerprint(mesh_src),
            "odf": fingerprint(odf_src),
        },
        "state": {
            "odf_basis_type": "descoteaux07",
            "mesh_layers": [
                {
                    **base_record,
                    "cortical_overlay": np.array([1.0, 2.0, 3.0], dtype=np.float32),
                    "cortical_overlay_info": {
                        "kind": "scalar",
                        "name": "lh.thickness",
                        "metric_label": "Thickness",
                        "unit": "mm",
                        "colormap": "hot",
                        "hemisphere": "LH",
                        "raw_range": (1.0, 3.0),
                        "auto_range": (1.0, 3.0),
                        "scalar_range": (1.2, 2.8),
                        "manual_range": True,
                    },
                }
            ],
        },
        "views": {"mesh_tree": mesh_tree},
    }
    combo_path = tmp_path / "combo_s19.tractedit-session"
    write_session(combo_path, combo_doc)
    with zipfile.ZipFile(combo_path) as archive:
        combo_manifest = json.loads(archive.read("manifest.json"))
        assert combo_manifest["schema"] == 19
        assert "Descoteaux07" in combo_manifest["conventions"]
    combo_decoded = read_session(combo_path)
    assert combo_decoded["state"]["odf_basis_type"] == "descoteaux07"
    assert combo_decoded["state"]["mesh_layers"][0]["cortical_overlay_info"]["manual_range"] is True

    # Schema 19 gating rejects downgraded schema with metadata and schema 19 without metadata.
    downgraded = tmp_path / "bad_s6.tractedit-session"
    with zipfile.ZipFile(session_path) as src_zip, zipfile.ZipFile(
        downgraded, "w", compression=zipfile.ZIP_DEFLATED
    ) as dst_zip:
        for entry in src_zip.infolist():
            raw = src_zip.read(entry.filename)
            if entry.filename == "manifest.json":
                bad_manifest = json.loads(raw)
                bad_manifest["schema"] = 6
                raw = json.dumps(bad_manifest).encode("utf8")
            dst_zip.writestr(entry.filename, raw)
    with pytest.raises(SessionError, match="schema 19"):
        read_session(downgraded)

    plain_path = tmp_path / "plain_s6.tractedit-session"
    plain_doc = {
        "sources": {f"mesh:{mesh_id}": fingerprint(mesh_src)},
        "state": {"mesh_layers": [base_record]},
        "views": {"mesh_tree": mesh_tree},
    }
    write_session(plain_path, plain_doc)
    upgraded = tmp_path / "bad_s19.tractedit-session"
    with zipfile.ZipFile(plain_path) as src_zip, zipfile.ZipFile(
        upgraded, "w", compression=zipfile.ZIP_DEFLATED
    ) as dst_zip:
        for entry in src_zip.infolist():
            raw = src_zip.read(entry.filename)
            if entry.filename == "manifest.json":
                bad_manifest = json.loads(raw)
                bad_manifest["schema"] = 19
                raw = json.dumps(bad_manifest).encode("utf8")
            dst_zip.writestr(entry.filename, raw)
    with pytest.raises(SessionError, match="schema 19"):
        read_session(upgraded)

    # Large JSON ints never crash read_session with TypeError/OverflowError.
    tampered_ok = tmp_path / "huge_20.tractedit-session"
    tampered_ovf = tmp_path / "huge_400.tractedit-session"
    for dst_path, huge in (
        (tampered_ok, "100000000000000000000"),
        (tampered_ovf, "1" + "0" * 400),
    ):
        with zipfile.ZipFile(combo_path) as src_zip, zipfile.ZipFile(
            dst_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as dst_zip:
            for entry in src_zip.infolist():
                raw = src_zip.read(entry.filename)
                if entry.filename == "manifest.json":
                    raw = raw.decode("utf8").replace("[1.2, 2.8]", f"[0, {huge}]").encode("utf8")
                dst_zip.writestr(entry.filename, raw)
    assert read_session(tampered_ok, verify=False)["state"]["mesh_layers"][0][
        "cortical_overlay_info"
    ]["scalar_range"] == (0, 10**20)
    with pytest.raises(SessionError):
        read_session(tampered_ovf, verify=False)

    # Hierarchy (parent_id) + partial prune of overlay mesh + embedded scalar round-trip.
    from tractedit_pkg.session.mesh import validate_mesh_document
    from tractedit_pkg.session.state import prune_missing_sources

    child_src = tmp_path / "lh.white"
    child_src.write_bytes(b"child bytes")
    child_id = str(uuid.uuid4())
    hier_doc = {
        "sources": {
            f"mesh:{mesh_id}": fingerprint(mesh_src),
            f"mesh:{child_id}": fingerprint(child_src),
        },
        "state": {
            "mesh_layers": [
                {
                    **base_record,
                    "parent_id": None,
                    "cortical_overlay": "embedded_curv",
                    "cortical_overlay_info": combo_doc["state"]["mesh_layers"][0][
                        "cortical_overlay_info"
                    ],
                },
                {**base_record, "id": child_id, "parent_id": mesh_id, "display_name": "lh.white"},
            ]
        },
        "views": {
            "mesh_tree": {
                "items": {mesh_id: (True, False), child_id: (False, False)},
                "current": None,
                "expanded": True,
                "components": {
                    (mid, comp): (False, False)
                    for mid in (mesh_id, child_id)
                    for comp in MESH_TREE_COMPONENTS
                },
                "current_component": None,
            }
        },
    }
    hier_path = tmp_path / "hier_s19.tractedit-session"
    write_session(hier_path, hier_doc)
    hier_decoded = read_session(hier_path)
    assert hier_decoded["state"]["mesh_layers"][0]["cortical_overlay"] == "embedded_curv"
    assert hier_decoded["state"]["mesh_layers"][1]["parent_id"] == mesh_id
    prune_missing_sources(hier_decoded, {f"mesh:{mesh_id}"})
    validate_mesh_document(hier_decoded)
    assert len(hier_decoded["state"]["mesh_layers"]) == 1
    assert hier_decoded["state"]["mesh_layers"][0]["parent_id"] is None
    resaved = tmp_path / "after_prune.tractedit-session"
    write_session(resaved, hier_decoded)
    with zipfile.ZipFile(resaved) as archive:
        assert json.loads(archive.read("manifest.json"))["schema"] == 6
