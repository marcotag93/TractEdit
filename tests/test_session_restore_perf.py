"""Unit tests for session restore performance and IPC contracts."""

from pathlib import Path
import multiprocessing
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from tractedit_pkg.mesh import process as mesh_process
from tractedit_pkg.mesh.polygon import Surface
from tractedit_pkg.mesh_io import MeshLoadCancelled, MeshLoadError, load_mesh
from tractedit_pkg.mesh_texture import DEFAULT_BUDGETS, image_cost
from tractedit_pkg.session import io as session_io, state as session_state


def test_content_digest_f_contiguous_fast_path_detects_single_voxel_edit():
    arr_c = np.arange(4 * 5 * 6 * 3, dtype=np.float32).reshape(4, 5, 6, 3)
    arr_f = np.asfortranarray(arr_c)
    assert arr_f.flags.f_contiguous and not arr_f.flags.c_contiguous

    first = session_state._content_digest({"data": arr_f}, lambda: False)
    assert first == session_state._content_digest({"data": arr_c}, lambda: False)

    arr_f[2, 3, 4, 1] += 0.25
    mutated = session_state._content_digest({"data": arr_f}, lambda: False)
    assert mutated != first

    arr_f[2, 3, 4, 1] -= 0.25
    assert session_state._content_digest({"data": arr_f}, lambda: False) == first

    non_contig = arr_f[::2, :, :, :]
    assert not non_contig.flags.c_contiguous and not non_contig.flags.f_contiguous
    sliced_before = session_state._content_digest({"data": non_contig}, lambda: False)
    arr_f[2, 1, 1, 0] += 1.0
    assert session_state._content_digest({"data": non_contig}, lambda: False) != sliced_before


def test_parallel_stage1_deduplicates_shared_paths_and_honors_cancel(tmp_path, monkeypatch):
    file_a = tmp_path / "a.bin"
    file_b = tmp_path / "b.bin"
    file_a.write_bytes(b"payload-alpha")
    file_b.write_bytes(b"payload-beta")
    rec_a = session_io.fingerprint(file_a)
    rec_b = session_io.fingerprint(file_b)

    sources = {
        "tractogram": dict(rec_a),
        "anatomy": dict(rec_b),
        "parcellation": dict(rec_a),
        "odf": dict(rec_b),
    }

    calls = []
    real_checked = session_io.checked_fingerprint

    def tracked(path, cancelled=lambda: False, progress=lambda text: None):
        calls.append(str(Path(path).resolve()))
        return real_checked(path, cancelled, progress)

    monkeypatch.setattr(session_io, "checked_fingerprint", tracked)
    doc = session_io.VerifiedDocument(
        {"sources": dict(sources), "state": {}, "views": {}}
    )
    resolved = session_io.resolve_session_sources(
        doc, tmp_path / "demo.tractedit-session"
    )
    assert resolved["sources"] == sources
    assert set(resolved.verified_sources) == set(sources)
    assert len(calls) == 2

    with pytest.raises(session_io.SessionCancelled):
        session_io.resolve_session_sources(
            session_io.VerifiedDocument(
                {"sources": dict(sources), "state": {}, "views": {}}
            ),
            tmp_path / "demo.tractedit-session",
            cancelled=lambda: True,
        )


def test_surface_graph_is_lazy_until_shortest_path_query():
    surface = Surface(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]],
    )
    surface.digest = "a" * 64
    assert surface._graph is None

    region = {
        "loop": np.array([0, 1, 2, 0]),
        "faces": np.array([0]),
        "digest": surface.digest,
    }
    surface.verify_region(region, lambda: None)
    assert surface._graph is None

    assert surface.path(0, 2) == [0, 2]
    assert surface._graph is not None


def test_mesh_process_shm_roundtrip_and_fallback(tmp_path, monkeypatch):
    # Create an OBJ large enough to exceed _SHM_MIN_BYTES (4096 bytes).
    lines = []
    for i in range(200):
        lines.append(f"v {float(i)} {float(i % 13)} {float(i % 7)}\n")
    for i in range(1, 198):
        lines.append(f"f {i} {i + 1} {i + 2}\n")
    obj_path = tmp_path / "grid.obj"
    obj_path.write_text("".join(lines), encoding="utf-8")
    loaded = load_mesh(obj_path)

    shm_dir = tmp_path / "shm_mesh"
    shm_dir.mkdir()
    handles = []
    try:
        mesh_process._write_result(loaded, shm_dir, shm_handles=handles)
        assert handles
        restored = mesh_process._restore_result(shm_dir, lambda: False)
    finally:
        mesh_process._close_shm_handles(handles, unlink=True)
    assert restored["point_count"] == loaded["point_count"]
    assert restored["polygon_count"] == loaded["polygon_count"]

    # Texture SharedMemory round-trip with both face_uv and RGBA pixels > 4 KB.
    pixels = np.zeros((64, 64, 4), dtype=np.uint8)
    pixels[:, :, 0] = 200
    pixels[:, :, 3] = 255
    pixels[0, 0, 3] = 128
    pixels.flags.writeable = False
    face_uv = np.ones(5000, dtype=np.uint8)
    face_uv[0] = 0
    face_uv.flags.writeable = False
    asset_path = (tmp_path / "tex.png").resolve()
    asset_path.write_bytes(b"placeholder")
    asset = session_io.fingerprint(asset_path)
    img_key = str(asset_path).lower() if sys.platform == "win32" else str(asset_path)
    costs = image_cost(64, 64, 4)
    tex_result = {
        "source": session_io.fingerprint(obj_path),
        "materials": {
            "m": {
                "name": "m",
                "library": None,
                "image_key": img_key,
                "diffuse_map": {
                    "path": "tex.png",
                    "scale": (1.0, 1.0, 1.0),
                    "offset": (0.0, 0.0, 0.0),
                    "clamp": False,
                },
                "diffuse_color": (1.0, 1.0, 1.0),
                "unavailable_reason": None,
            }
        },
        "images": {
            img_key: {
                "asset": asset,
                "pixels": pixels,
                "has_transparency": True,
                "resident_estimate_bytes": costs["resident_estimate_bytes"],
                "temporary_cpu_bytes": costs["temporary_cpu_bytes"],
            }
        },
        "libraries": (),
        "diagnostics": (),
        "costs": {
            "decoded_cpu_bytes": pixels.nbytes,
            "temporary_cpu_bytes": costs["temporary_cpu_bytes"],
            "resident_estimate_bytes": costs["resident_estimate_bytes"],
        },
        "face_layout": {
            "m": {"face_count": 5000, "corner_count": 15000, "complete_uv": False}
        },
        "face_uv": face_uv,
    }
    tex_dir = tmp_path / "shm_tex"
    tex_dir.mkdir()
    tex_handles = []
    try:
        mesh_process._write_texture_result(tex_result, tex_dir, shm_handles=tex_handles)
        assert len(tex_handles) == 2
        restored_tex = mesh_process._restore_texture_result(
            tex_dir, lambda: False, DEFAULT_BUDGETS, 16384
        )
    finally:
        mesh_process._close_shm_handles(tex_handles, unlink=True)
    np.testing.assert_array_equal(restored_tex["face_uv"], face_uv)
    restored_pixels = restored_tex["images"][img_key]["pixels"]
    np.testing.assert_array_equal(restored_pixels, pixels)
    assert restored_pixels.flags.owndata and not restored_pixels.flags.writeable

    # Fallback to .npy when SharedMemory raises OSError.
    def fail_shm(*args, **kwargs):
        raise OSError("no shm")

    monkeypatch.setattr(mesh_process, "SharedMemory", fail_shm)
    fb_dir = tmp_path / "fb_mesh"
    fb_dir.mkdir()
    fb_handles = []
    mesh_process._write_result(loaded, fb_dir, shm_handles=fb_handles)
    assert fb_handles == []
    assert list(fb_dir.glob("*.npy"))
    fb_restored = mesh_process._restore_result(fb_dir, lambda: False)
    assert fb_restored["polygon_count"] == loaded["polygon_count"]


def test_obj_index_large_face_uv_staged_to_file_not_dropped(tmp_path):
    large_uv = bytes([1, 0]) * 40000
    assert len(large_uv) > 65536
    uv_file = tmp_path / "obj-face-uv.bin"
    uv_file.write_bytes(large_uv)
    staged = {
        "path": str(tmp_path / "mesh.obj"),
        "stamp": (0, 0, 100),
        "sha256": "a" * 64,
        "size": 100,
        "index": {
            "reference_lines": (),
            "face_layout": {},
            "face_uv_bytes": None,
            "face_uv_file": "obj-face-uv.bin",
        },
    }
    materialized = mesh_process._materialize_obj_index(staged, tmp_path)
    assert "face_uv_file" not in materialized["index"]
    assert materialized["index"]["face_uv_bytes"] == large_uv


def test_isolated_worker_pool_reuses_worker_and_retires_cleanly(tmp_path):
    obj_a = tmp_path / "a.obj"
    obj_b = tmp_path / "b.obj"
    content = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    obj_a.write_text(content, encoding="utf-8")
    obj_b.write_text(content, encoding="utf-8")

    before_children = {child.pid for child in multiprocessing.active_children()}
    with mesh_process.isolated_worker_pool(max_workers=2) as pool:
        first = load_mesh(obj_a, cancel_check=lambda: False)
        assert len(pool._idle) == 1
        first_pid = pool._idle[0].process.pid
        second = load_mesh(obj_b, cancel_check=lambda: False)
        assert len(pool._idle) == 1
        assert pool._idle[0].process.pid == first_pid
    assert first["polygon_count"] == 1
    assert second["polygon_count"] == 1
    assert {child.pid for child in multiprocessing.active_children()} == before_children


def test_parallel_stage1_waiters_reuse_inflight_digest_without_rehashing(
    tmp_path, monkeypatch
):
    shared = tmp_path / "shared.bin"
    shared.write_bytes(b"payload-shared")
    rec = session_io.fingerprint(shared)
    sources = {
        role: dict(rec) for role in ("tractogram", "anatomy", "parcellation", "odf")
    }

    calls = 0
    calls_lock = threading.Lock()
    entered = threading.Event()
    real_checked = session_io.checked_fingerprint

    def slow_checked(path, cancelled=lambda: False, progress=lambda text: None):
        nonlocal calls
        with calls_lock:
            calls += 1
        entered.set()
        time.sleep(0.05)
        return real_checked(path, cancelled, progress)

    monkeypatch.setattr(session_io, "checked_fingerprint", slow_checked)
    doc = session_io.VerifiedDocument(
        {"sources": dict(sources), "state": {}, "views": {}}
    )
    resolved = session_io.resolve_session_sources(
        doc, tmp_path / "demo.tractedit-session"
    )
    assert entered.is_set()
    assert set(resolved.verified_sources) == set(sources)
    assert calls == 1


def test_isolated_worker_pool_propagates_cancellation_without_double_close(tmp_path):
    obj_path = tmp_path / "tri.obj"
    obj_path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")

    before_children = {child.pid for child in multiprocessing.active_children()}
    with mesh_process.isolated_worker_pool(max_workers=1) as pool:
        loaded = load_mesh(obj_path, cancel_check=lambda: False)
        assert loaded["polygon_count"] == 1
        assert len(pool._idle) == 1

        # Trigger cancellation inside slot.run_job (not before pool.run)
        # so slot.terminate() runs in run_job and _release() sees it again.
        ticks = 0

        def cancel_in_pool():
            nonlocal ticks
            ticks += 1
            return ticks >= 2

        with pytest.raises(MeshLoadCancelled):
            mesh_process.load_obj_in_process(
                obj_path, 1, cancel_check=cancel_in_pool
            )

        # Worker slot terminate() is idempotent and dead idle pipes yield MeshLoadError.
        loaded_again = load_mesh(obj_path, cancel_check=lambda: False)
        assert loaded_again["polygon_count"] == 1
        slot = pool._idle[0]
        slot.req_send.close()
        with pytest.raises(MeshLoadError):
            mesh_process.load_obj_in_process(obj_path, 1, cancel_check=lambda: False)
        slot.terminate()
        slot.terminate()
    assert {child.pid for child in multiprocessing.active_children()} == before_children


def test_non_gui_modules_do_not_import_pyqt6():
    pkg_root = Path(__file__).resolve().parent.parent
    code = (
        "import sys;"
        f"sys.path.insert(0, {str(pkg_root)!r});"
        "import tractedit_pkg.session.io,"
        " tractedit_pkg.session.state,"
        " tractedit_pkg.session.mesh_texture,"
        " tractedit_pkg.mesh.process,"
        " tractedit_pkg.mesh.polygon,"
        " tractedit_pkg.mesh_io.vtk_vtp,"
        " tractedit_pkg.trx_groups;"
        "assert 'PyQt6' not in sys.modules, 'PyQt6 leaked'"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
