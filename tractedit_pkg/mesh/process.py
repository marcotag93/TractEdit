"""Isolate native OBJ reads and transfer owned arrays without geometry pickling."""

from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
import contextvars
import json
import math
import multiprocessing
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from typing import TYPE_CHECKING

import numpy as np

from ..process_isolation import run_isolated_process, start_process
from ..data_contracts import MeshLoadResult, MeshTexturePreparation
from ..mesh_io import MeshLoadError, _check_cancel, _read_mesh

if TYPE_CHECKING:
    from vtkmodules.vtkCommonCore import vtkAbstractArray
    from ..mesh_texture import MeshTextureBudgets


_TRANSFER_BYTES = 4 * 1024 * 1024
_SHM_MIN_BYTES = 4096
_SHM_READY_MARKER = "__shm_ready__"
_SHM_LOCK = threading.Lock()
_OWNED_SHM_NAMES: set[str] = set()


def _unregister_shm_posix(shm: SharedMemory) -> None:
    if os.name == "nt":
        return
    name = getattr(shm, "_name", None)
    if not name:
        return
    try:
        from multiprocessing import resource_tracker

        resource_tracker.unregister(name, "shared_memory")
    except Exception:
        pass


def _save_shm_array(array: np.ndarray, shm_handles: list) -> dict | None:
    contiguous = np.ascontiguousarray(array)
    nbytes = int(contiguous.nbytes)
    if nbytes < _SHM_MIN_BYTES:
        return None
    try:
        shm = SharedMemory(create=True, size=nbytes)
    except (OSError, ValueError):
        return None
    with _SHM_LOCK:
        _OWNED_SHM_NAMES.add(shm.name)
    target = memoryview(shm.buf)[:nbytes]
    source = memoryview(contiguous).cast("B")
    try:
        for start in range(0, nbytes, _TRANSFER_BYTES):
            target[start:start + _TRANSFER_BYTES] = source[start:start + _TRANSFER_BYTES]
    except BaseException:
        target.release()
        source.release()
        _release_shm(shm, unlink=True)
        raise
    target.release()
    source.release()
    shm_handles.append(shm)
    return {
        "name": shm.name,
        "shape": list(contiguous.shape),
        "dtype": contiguous.dtype.str,
        "nbytes": nbytes,
    }


def _open_shm_array(descriptor) -> tuple[SharedMemory, np.ndarray]:
    if (
        not isinstance(descriptor, dict)
        or not isinstance(descriptor.get("name"), str)
        or not descriptor["name"]
        or not isinstance(descriptor.get("shape"), list)
        or any(type(dim) is not int or dim < 0 for dim in descriptor["shape"])
        or not isinstance(descriptor.get("dtype"), str)
        or type(descriptor.get("nbytes")) is not int
        or descriptor["nbytes"] < 0
    ):
        raise ValueError("Invalid shared memory descriptor")
    dtype = np.dtype(descriptor["dtype"])
    if dtype.hasobject or dtype.kind not in "biufc":
        raise ValueError("Unsupported shared memory dtype")
    shape = tuple(descriptor["shape"])
    nbytes = descriptor["nbytes"]
    if math.prod(shape) * dtype.itemsize != nbytes:
        raise ValueError("Shared memory byte size mismatch")
    shm = SharedMemory(name=descriptor["name"], create=False)
    try:
        if shm.size < nbytes:
            raise ValueError("Shared memory segment too small")
        array = np.ndarray(shape, dtype=dtype, buffer=shm.buf[:nbytes])
    except BaseException:
        _release_shm(shm, unlink=False)
        raise
    return shm, array


def _release_shm(shm: SharedMemory, *, unlink: bool = False) -> None:
    name = shm.name
    try:
        shm.close()
    except (OSError, BufferError):
        pass
    if os.name == "nt":
        if unlink:
            with _SHM_LOCK:
                _OWNED_SHM_NAMES.discard(name)
        return
    if unlink:
        with _SHM_LOCK:
            _OWNED_SHM_NAMES.discard(name)
        try:
            shm.unlink()
        except FileNotFoundError:
            _unregister_shm_posix(shm)
        except OSError:
            pass
    else:
        with _SHM_LOCK:
            owned = name in _OWNED_SHM_NAMES
        if not owned:
            _unregister_shm_posix(shm)


def _close_shm_handles(handles: list[SharedMemory], *, unlink: bool = False) -> None:
    for shm in handles:
        _release_shm(shm, unlink=unlink)
    handles.clear()


def _unlink_shm_names(names: list[str]) -> None:
    if os.name == "nt":
        return
    for name in names:
        try:
            shm = SharedMemory(name=name, create=False)
        except (FileNotFoundError, OSError):
            continue
        _release_shm(shm, unlink=True)


def _wait_shm_ack(shm_ack) -> None:
    while not shm_ack.wait(0.05):
        pass


def _write_result(
    result: MeshLoadResult, directory: Path, *, shm_handles: list | None = None
) -> None:
    from vtkmodules.util.numpy_support import vtk_to_numpy

    arrays = []

    def save(array: "vtkAbstractArray") -> int:
        index = len(arrays)
        record = {
            "name": array.GetName(),
            "type": array.GetDataType(),
            "components": array.GetNumberOfComponents(),
        }
        if array.IsA("vtkStringArray"):
            record["strings"] = [
                array.GetValue(i) for i in range(array.GetNumberOfValues())
            ]
        else:
            values = vtk_to_numpy(array)
            shm_desc = (
                _save_shm_array(values, shm_handles)
                if shm_handles is not None
                else None
            )
            if shm_desc is not None:
                record["shm"] = shm_desc
            else:
                np.save(directory / f"{index}.npy", values, allow_pickle=False)
        arrays.append(record)
        return index

    data = result["polydata"]
    document = {
        "result": {
            key: value for key, value in result.items()
            if key not in ("polydata", "obj_texture_index")
        },
        "points": save(data.GetPoints().GetData()),
        "cells": [
            (save(cells.GetOffsetsArray()), save(cells.GetConnectivityArray()))
            for cells in (
                data.GetPolys(), data.GetStrips(), data.GetLines(), data.GetVerts()
            )
        ],
        "attributes": [],
        "arrays": arrays,
    }
    for attributes in (data.GetPointData(), data.GetCellData(), data.GetFieldData()):
        active = {}
        if attributes.IsA("vtkDataSetAttributes"):
            for role in range(attributes.NUM_ATTRIBUTES):
                array = attributes.GetAbstractAttribute(role)
                if array is not None:
                    active[role] = array.GetName()
        document["attributes"].append({
            "arrays": [save(attributes.GetAbstractArray(i))
                       for i in range(attributes.GetNumberOfArrays())],
            "active": active,
        })
    (directory / "result.json").write_text(json.dumps(document), encoding="utf-8")


def _read_obj_body(
    source: str,
    face_count: int,
    directory: str,
    channel=None,
    *,
    shm_handles: list | None = None,
) -> bool:
    folder = Path(directory)
    try:
        def progress(value, message):
            if channel is not None:
                channel.send((value, message))

        result = _read_mesh(
            Path(source), face_count,
            **({"progress": progress} if channel is not None else {}),
        )
        progress(80, "Transferring surface data...")
        if shm_handles is not None:
            _write_result(result, folder, shm_handles=shm_handles)
        else:
            _write_result(result, folder)
        return True
    except Exception as error:
        if shm_handles is not None:
            _close_shm_handles(shm_handles, unlink=True)
        (folder / "error.json").write_text(
            json.dumps(str(error)[:4096]), encoding="utf-8"
        )
        return False


def _read_obj(
    source: str, face_count: int, directory: str, channel=None, *, shm_ack=None
) -> None:
    shm_handles: list[SharedMemory] = []
    try:
        ok = _read_obj_body(
            source,
            face_count,
            directory,
            channel=channel,
            shm_handles=shm_handles if shm_ack is not None else None,
        )
        if ok and shm_handles and shm_ack is not None and channel is not None:
            channel.send((_SHM_READY_MARKER, [h.name for h in shm_handles]))
            _wait_shm_ack(shm_ack)
    finally:
        _close_shm_handles(shm_handles, unlink=True)
        if channel is not None:
            channel.close()


def _restore_result(
    directory: Path, cancel_check: Callable[[], bool]
) -> MeshLoadResult:
    from vtkmodules.util.numpy_support import create_vtk_array, vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkPoints, vtkStringArray
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

    document = json.loads((directory / "result.json").read_text(encoding="utf-8"))

    def restore(index: int) -> "vtkAbstractArray":
        _check_cancel(cancel_check)
        record = document["arrays"][index]
        if "strings" in record:
            array = vtkStringArray()
            array.SetNumberOfComponents(record["components"])
            for value in record["strings"]:
                array.InsertNextValue(value)
        elif "shm" in record:
            shm, source = _open_shm_array(record["shm"])
            values = None
            try:
                array = create_vtk_array(record["type"])
                array.SetNumberOfComponents(record["components"])
                array.SetNumberOfTuples(source.shape[0])
                step = max(1, _TRANSFER_BYTES // max(1, source.dtype.itemsize))
                target = vtk_to_numpy(array).reshape(-1)
                values = source.reshape(-1)
                for start in range(0, source.size, step):
                    _check_cancel(cancel_check)
                    target[start:start + step] = values[start:start + step]
            finally:
                values = None
                source = None
                _release_shm(shm, unlink=False)
        else:
            source = np.load(
                directory / f"{index}.npy", mmap_mode="r", allow_pickle=False
            )
            try:
                array = create_vtk_array(record["type"])
                array.SetNumberOfComponents(record["components"])
                array.SetNumberOfTuples(source.shape[0])
                step = max(1, _TRANSFER_BYTES // source.dtype.itemsize)
                target = vtk_to_numpy(array).reshape(-1)
                values = source.reshape(-1)
                for start in range(0, source.size, step):
                    _check_cancel(cancel_check)
                    target[start:start + step] = values[start:start + step]
            finally:
                source._mmap.close()
        if record["name"] is not None:
            array.SetName(record["name"])
        return array

    data = vtkPolyData()
    points = vtkPoints()
    points.SetData(restore(document["points"]))
    data.SetPoints(points)
    for setter, (offsets, indices) in zip(
        (data.SetPolys, data.SetStrips, data.SetLines, data.SetVerts), document["cells"]
    ):
        cells = vtkCellArray()
        cells.SetData(restore(offsets), restore(indices))
        setter(cells)
    for attributes, record in zip(
        (data.GetPointData(), data.GetCellData(), data.GetFieldData()),
        document["attributes"],
    ):
        for index in record["arrays"]:
            attributes.AddArray(restore(index))
        for role, name in record["active"].items():
            attributes.SetActiveAttribute(name, int(role))
    result = document["result"]
    result["source_bounds"] = tuple(result["source_bounds"])
    result["space_metadata"]["declarations"] = tuple(
        result["space_metadata"]["declarations"]
    )
    result["polydata"] = data
    _check_cancel(cancel_check)
    return result


def _overlay_record(polydata) -> MeshLoadResult:
    from .model import mesh_space_metadata

    return {
        "path": "", "polydata": polydata,
        "point_count": polydata.GetNumberOfPoints(),
        "polygon_count": polydata.GetNumberOfPolys(),
        "strip_count": polydata.GetNumberOfStrips(),
        "source_bounds": polydata.GetBounds(),
        "space_metadata": mesh_space_metadata("vtp_field_data", None),
    }


def _prepare_overlay_body(
    directory: str, component: str, *, shm_handles: list | None = None
) -> bool:
    from .overlays import prepare_mesh_overlay

    folder = Path(directory)
    try:
        source = _restore_result(folder / "input", lambda: False)["polydata"]
        result = prepare_mesh_overlay(source, component)
        if shm_handles is not None:
            _write_result(_overlay_record(result.polydata), folder / "output", shm_handles=shm_handles)
        else:
            _write_result(_overlay_record(result.polydata), folder / "output")
        (folder / "faces.json").write_text(json.dumps(result.face_count), "utf-8")
        return True
    except Exception as error:
        if shm_handles is not None:
            _close_shm_handles(shm_handles, unlink=True)
        (folder / "error.json").write_text(
            json.dumps(str(error)[:4096] or "Insufficient memory for mesh overlay"),
            "utf-8",
        )
        return False


def _prepare_overlay(
    directory: str, component: str, channel=None, *, shm_ack=None
) -> None:
    shm_handles: list[SharedMemory] = []
    try:
        ok = _prepare_overlay_body(
            directory,
            component,
            shm_handles=shm_handles if shm_ack is not None else None,
        )
        if ok and shm_handles and shm_ack is not None and channel is not None:
            channel.send((_SHM_READY_MARKER, [h.name for h in shm_handles]))
            _wait_shm_ack(shm_ack)
    finally:
        _close_shm_handles(shm_handles, unlink=True)
        if channel is not None:
            channel.close()


def _texture_message(message: str, limit: int = 2048) -> str:
    return str(message).encode("utf-8")[:limit].decode("utf-8", errors="ignore")


def _write_texture_result(
    result: MeshTexturePreparation,
    directory: Path,
    *,
    shm_handles: list | None = None,
) -> None:
    document = {**result, "images": {}}
    if "face_uv" in result:
        shm_desc = (
            _save_shm_array(result["face_uv"], shm_handles)
            if shm_handles is not None
            else None
        )
        if shm_desc is not None:
            document["face_uv_shm"] = shm_desc
        else:
            np.save(directory / "face-uv.npy", result["face_uv"], allow_pickle=False)
        document["face_uv"] = result["face_uv"].size
    for index, (key, image) in enumerate(result["images"].items()):
        entry = {
            name: value for name, value in image.items() if name != "pixels"
        }
        shm_desc = (
            _save_shm_array(image["pixels"], shm_handles)
            if shm_handles is not None
            else None
        )
        if shm_desc is not None:
            entry["shm"] = shm_desc
        else:
            np.save(directory / f"image-{index}.npy", image["pixels"], allow_pickle=False)
        document["images"][key] = entry
    (directory / "texture.json").write_text(json.dumps(document), encoding="utf-8")


def _materialize_obj_index(obj_index: dict | None, folder: Path) -> dict | None:
    if obj_index is None:
        return None
    data = obj_index.get("index")
    if isinstance(data, dict) and "face_uv_file" in data:
        uv_path = folder / data["face_uv_file"]
        updated = {key: value for key, value in data.items() if key != "face_uv_file"}
        updated["face_uv_bytes"] = uv_path.read_bytes()
        return {**obj_index, "index": updated}
    return obj_index


def _prepare_textures_body(
    source, gl_maximum, budgets, replacements, directory, channel, saved=None,
    image_overrides=None, refresh=False, obj_index=None, verified_stamps=None,
    shm_handles=None,
):
    from ..mesh_texture import MeshTextureCache, MeshTextureError, prepare_obj_textures

    folder = Path(directory)
    started = time.perf_counter()

    def report(phase):
        channel.send((phase, time.perf_counter() - started))

    def resolve(reference, base):
        return replacements.get((base, reference))

    try:
        report("child_ready")
        resolved_index = _materialize_obj_index(obj_index, folder)
        if saved is None:
            result = prepare_obj_textures(
                source, gl_maximum=gl_maximum, budgets=budgets,
                resolver=resolve, cache=MeshTextureCache(budgets), progress=report,
                image_overrides=image_overrides, _obj_index=resolved_index,
            )
        else:
            from ..session.mesh_texture import prepare_saved_textures

            result = prepare_saved_textures(
                source, saved[0], saved[1], gl_maximum=gl_maximum,
                budgets=budgets, progress=report,
                image_overrides=image_overrides, refresh=refresh,
                _obj_index=resolved_index, verified_stamps=verified_stamps,
            )
        report("write")
        if shm_handles is not None:
            _write_texture_result(result, folder, shm_handles=shm_handles)
        else:
            _write_texture_result(result, folder)
        report("written")
        return True
    except Exception as error:
        if shm_handles is not None:
            _close_shm_handles(shm_handles, unlink=True)
        code = error.code if isinstance(error, MeshTextureError) else (
            "texture_memory" if isinstance(error, MemoryError) else "texture_worker"
        )
        (folder / "texture-error.json").write_text(
            json.dumps({"code": code, "message": _texture_message(error)}),
            encoding="utf-8",
        )
        return False


def _prepare_textures(
    source, gl_maximum, budgets, replacements, directory, channel, saved=None,
    image_overrides=None, refresh=False, obj_index=None, verified_stamps=None,
    shm_ack=None,
):
    shm_handles: list[SharedMemory] = []
    try:
        ok = _prepare_textures_body(
            source, gl_maximum, budgets, replacements, directory, channel,
            saved=saved, image_overrides=image_overrides, refresh=refresh,
            obj_index=obj_index, verified_stamps=verified_stamps,
            shm_handles=shm_handles if shm_ack is not None else None,
        )
        if ok and shm_handles and shm_ack is not None:
            channel.send((_SHM_READY_MARKER, [h.name for h in shm_handles]))
            _wait_shm_ack(shm_ack)
    finally:
        _close_shm_handles(shm_handles, unlink=True)
        channel.close()


_DEFAULT_READ_OBJ = _read_obj
_DEFAULT_PREPARE_OVERLAY = _prepare_overlay
_DEFAULT_PREPARE_TEXTURES = _prepare_textures


class _PoolChannel:
    def __init__(self, resp_send):
        self._resp_send = resp_send

    def send(self, payload):
        self._resp_send.send(("progress", payload))

    def close(self):
        pass


def _pooled_worker_loop(req_recv, resp_send) -> None:
    channel = _PoolChannel(resp_send)
    try:
        while True:
            try:
                command = req_recv.recv()
            except (EOFError, OSError):
                break
            if not command or command[0] == "shutdown":
                break
            _, kind, args, kwargs = command
            shm_handles: list[SharedMemory] = []
            try:
                if kind == "read_obj":
                    ok = _read_obj_body(
                        *args, channel=channel, shm_handles=shm_handles, **kwargs
                    )
                elif kind == "prepare_overlay":
                    ok = _prepare_overlay_body(
                        *args, shm_handles=shm_handles, **kwargs
                    )
                elif kind == "prepare_textures":
                    ok = _prepare_textures_body(
                        *args, channel=channel, shm_handles=shm_handles, **kwargs
                    )
                else:
                    raise ValueError(f"Unknown worker job: {kind}")
                if ok and shm_handles:
                    resp_send.send((_SHM_READY_MARKER, [h.name for h in shm_handles]))
                    try:
                        ack = req_recv.recv()
                    except (EOFError, OSError):
                        break
                    if not ack or ack[0] == "shutdown":
                        break
                resp_send.send(("done", None))
            finally:
                _close_shm_handles(shm_handles, unlink=True)
    finally:
        try:
            req_recv.close()
        except OSError:
            pass
        try:
            resp_send.close()
        except OSError:
            pass


class _WorkerSlot:
    def __init__(self) -> None:
        context = multiprocessing.get_context("spawn")
        req_recv, self.req_send = context.Pipe(duplex=False)
        self.resp_recv, resp_send = context.Pipe(duplex=False)
        self.process = context.Process(
            target=_pooled_worker_loop, args=(req_recv, resp_send)
        )
        try:
            start_process(self.process)
        finally:
            req_recv.close()
            resp_send.close()
        self.dead = False
        self._closed = False

    def run_job(
        self,
        kind: str,
        args: tuple,
        kwargs: dict,
        *,
        cancel_check: Callable[[], None],
        progress: Callable[[object], None] | None,
        restore_fn: Callable[[], object],
    ):
        shm_names: list[str] = []
        restored = None
        has_restored = False
        try:
            cancel_check()
            try:
                self.req_send.send(("job", kind, args, kwargs))
            except OSError:
                self.dead = True
                exitcode = self.process.exitcode
                return (exitcode if exitcode else 1), has_restored, restored
            while True:
                cancel_check()
                if self.resp_recv.poll(0.02):
                    try:
                        tag, payload = self.resp_recv.recv()
                    except (EOFError, OSError):
                        self.dead = True
                        break
                    if tag == "progress":
                        if progress is not None:
                            progress(payload)
                    elif tag == _SHM_READY_MARKER:
                        shm_names.extend(payload)
                        try:
                            restored = restore_fn()
                            has_restored = True
                        finally:
                            try:
                                self.req_send.send(("shm_ack",))
                            except OSError:
                                self.dead = True
                    elif tag == "done":
                        return 0, has_restored, restored
                elif not self.process.is_alive():
                    self.dead = True
                    break
            exitcode = self.process.exitcode
            return (exitcode if exitcode else 1), has_restored, restored
        except BaseException:
            self.terminate()
            _unlink_shm_names(shm_names)
            raise

    def shutdown(self) -> None:
        try:
            if not self.dead and self.process.is_alive():
                try:
                    self.req_send.send(("shutdown",))
                except OSError:
                    pass
                self.process.join(0.5)
        finally:
            self.terminate()

    def terminate(self) -> None:
        self.dead = True
        if self._closed:
            return
        self._closed = True
        for pipe in (self.req_send, self.resp_recv):
            try:
                pipe.close()
            except OSError:
                pass
        try:
            pid = self.process.pid
        except ValueError:
            return
        if pid is not None:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(2.0)
                if self.process.is_alive():
                    self.process.kill()
            self.process.join()
        try:
            self.process.close()
        except ValueError:
            pass


class _IsolatedWorkerPool:
    """Reusable session-scoped spawn pool; avoids cold-starting Python+VTK per mesh."""

    def __init__(self, max_workers: int = 2) -> None:
        self._max_workers = max(1, int(max_workers))
        self._cond = threading.Condition()
        self._idle: deque[_WorkerSlot] = deque()
        self._active = 0
        self._closed = False

    def _acquire(self, cancel_check: Callable[[], None]) -> _WorkerSlot:
        while True:
            cancel_check()
            with self._cond:
                if self._closed:
                    raise RuntimeError("Worker pool is closed")
                while self._idle:
                    slot = self._idle.popleft()
                    if not slot.dead and slot.process.is_alive():
                        self._active += 1
                        return slot
                    slot.terminate()
                if self._active < self._max_workers:
                    self._active += 1
                    spawn_now = True
                else:
                    spawn_now = False
                    self._cond.wait(timeout=0.05)
            if spawn_now:
                try:
                    return _WorkerSlot()
                except BaseException:
                    with self._cond:
                        self._active -= 1
                        self._cond.notify_all()
                    raise

    def _release(self, slot: _WorkerSlot) -> None:
        reusable = not slot.dead and slot.process.is_alive()
        with self._cond:
            self._active -= 1
            if reusable and not self._closed:
                self._idle.append(slot)
                slot = None
            self._cond.notify_all()
        if slot is not None:
            slot.terminate()

    def run(
        self,
        kind: str,
        args: tuple,
        kwargs: dict,
        *,
        cancel_check: Callable[[], None],
        progress: Callable[[object], None] | None,
        restore_fn: Callable[[], object],
    ):
        slot = self._acquire(cancel_check)
        try:
            return slot.run_job(
                kind,
                args,
                kwargs,
                cancel_check=cancel_check,
                progress=progress,
                restore_fn=restore_fn,
            )
        finally:
            self._release(slot)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            slots = list(self._idle)
            self._idle.clear()
            self._cond.notify_all()
        for slot in slots:
            slot.shutdown()


_ACTIVE_WORKER_POOL: contextvars.ContextVar[_IsolatedWorkerPool | None] = (
    contextvars.ContextVar("_ACTIVE_WORKER_POOL", default=None)
)


@contextmanager
def isolated_worker_pool(max_workers: int = 2):
    """Scope reusable spawn workers to a multi-mesh session restore."""
    existing = _ACTIVE_WORKER_POOL.get()
    if existing is not None:
        yield existing
        return
    pool = _IsolatedWorkerPool(max_workers=max_workers)
    token = _ACTIVE_WORKER_POOL.set(pool)
    try:
        yield pool
    finally:
        _ACTIVE_WORKER_POOL.reset(token)
        pool.close()


def _run_one_shot_with_shm(
    target,
    args: tuple,
    *,
    cancel_check: Callable[[], None],
    progress: Callable[[object], None] | None,
    restore_fn: Callable[[], object],
    kwargs: dict | None = None,
    use_shm: bool = True,
    channel: bool | None = None,
):
    shm_names: list[str] = []
    restored = None
    has_restored = False
    call_kwargs = dict(kwargs or {})
    shm_ack = None
    if use_shm:
        shm_ack = multiprocessing.get_context("spawn").Event()
        call_kwargs["shm_ack"] = shm_ack
    use_channel = (use_shm or progress is not None) if channel is None else channel

    def on_message(message):
        nonlocal restored, has_restored
        if (
            use_shm
            and isinstance(message, tuple)
            and len(message) == 2
            and message[0] == _SHM_READY_MARKER
        ):
            shm_names.extend(message[1])
            try:
                restored = restore_fn()
                has_restored = True
            finally:
                shm_ack.set()
            return
        if progress is not None:
            progress(message)

    try:
        exitcode = run_isolated_process(
            target,
            args,
            cancel_check=cancel_check,
            channel=use_channel,
            progress=on_message if (use_shm or progress is not None) else None,
            start=start_process,
            kwargs=call_kwargs,
        )
        return exitcode, has_restored, restored
    except BaseException:
        if shm_ack is not None:
            shm_ack.set()
        _unlink_shm_names(shm_names)
        raise


def load_obj_in_process(
    source: Path, face_count: int, cancel_check: Callable[[], bool],
    progress: Callable[[int, str], None] | None = None,
) -> MeshLoadResult:
    with TemporaryDirectory(prefix="tractedit-obj-") as directory:
        folder = Path(directory)

        def restore_fn():
            if progress is not None:
                progress(85, "Preparing surface arrays...")
            return _restore_result(folder, cancel_check)

        use_default = _read_obj is _DEFAULT_READ_OBJ
        pool = _ACTIVE_WORKER_POOL.get() if use_default else None
        if pool is not None:
            exitcode, has_restored, restored = pool.run(
                "read_obj",
                (str(source), face_count, directory),
                {},
                cancel_check=lambda: _check_cancel(cancel_check),
                progress=(lambda message: progress(*message)) if progress is not None else None,
                restore_fn=restore_fn,
            )
        else:
            exitcode, has_restored, restored = _run_one_shot_with_shm(
                _read_obj,
                (str(source), face_count, directory),
                cancel_check=lambda: _check_cancel(cancel_check),
                progress=(lambda message: progress(*message)) if progress is not None else None,
                restore_fn=restore_fn,
                use_shm=use_default,
            )
        if exitcode:
            raise MeshLoadError(
                f"OBJ reader process exited with code {exitcode}"
            )
        error = folder / "error.json"
        if error.exists():
            raise MeshLoadError(json.loads(error.read_text(encoding="utf-8")))
        if has_restored:
            return restored
        return restore_fn()


def prepare_overlay_in_process(source, component: str, cancel_check: Callable[[], bool]):
    """Isolate native filters that retain the GIL; transfer only owned CPU arrays."""
    from .overlays import MeshOverlayData

    with TemporaryDirectory(prefix="tractedit-overlay-") as directory:
        folder = Path(directory)
        (folder / "input").mkdir()
        (folder / "output").mkdir()
        _check_cancel(cancel_check)
        use_default = _prepare_overlay is _DEFAULT_PREPARE_OVERLAY
        input_shm: list[SharedMemory] = []
        try:
            _write_result(
                _overlay_record(source),
                folder / "input",
                shm_handles=input_shm if use_default else None,
            )

            def restore_fn():
                result = _restore_result(folder / "output", cancel_check)
                faces = json.loads((folder / "faces.json").read_text("utf-8"))
                return MeshOverlayData(result["polydata"], faces)

            pool = _ACTIVE_WORKER_POOL.get() if use_default else None
            if pool is not None:
                exitcode, has_restored, restored = pool.run(
                    "prepare_overlay",
                    (directory, component),
                    {},
                    cancel_check=lambda: _check_cancel(cancel_check),
                    progress=None,
                    restore_fn=restore_fn,
                )
            else:
                exitcode, has_restored, restored = _run_one_shot_with_shm(
                    _prepare_overlay,
                    (directory, component),
                    cancel_check=lambda: _check_cancel(cancel_check),
                    progress=None,
                    restore_fn=restore_fn,
                    use_shm=use_default,
                )
        finally:
            _close_shm_handles(input_shm, unlink=True)
        if exitcode:
            raise MeshLoadError(
                f"Mesh overlay process exited with code {exitcode}"
            )
        error = folder / "error.json"
        if error.exists():
            raise MeshLoadError(json.loads(error.read_text("utf-8")))
        if has_restored:
            return restored
        return restore_fn()


def _restore_texture_result(
    directory: Path, cancelled: Callable[[], bool], budgets: "MeshTextureBudgets",
    gl_maximum: int,
) -> MeshTexturePreparation:
    from ..mesh_texture import MeshTextureError, _check_cancel, image_cost

    def invalid():
        raise MeshTextureError("texture_transfer", "Invalid texture worker result")

    def asset(value):
        if (
            not isinstance(value, dict)
            or not isinstance(value.get("path"), str)
            or not Path(value["path"]).is_absolute()
            or type(value.get("size")) is not int or value["size"] < 0
            or not isinstance(value.get("sha256"), str)
            or len(value["sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in value["sha256"])
        ):
            invalid()

    _check_cancel(cancelled)
    metadata = directory / "texture.json"
    try:
        if metadata.stat().st_size > 16 * 1024**2:
            invalid()
        document = json.loads(metadata.read_text(encoding="utf-8"))
        if "unresolved_assets" in document:
            requests = document["unresolved_assets"]
            if not isinstance(requests, list) or len(requests) > 32:
                invalid()
            for request in requests:
                if (
                    not isinstance(request, dict)
                    or set(request) != {"base", "reference", "kind"}
                    or request["kind"] not in ("mtl", "image")
                    or any(not isinstance(v, str) or not v or len(v) > 65536
                           for v in request.values())
                    or not Path(request["base"]).is_absolute()
                ):
                    invalid()
            document["unresolved_assets"] = tuple(requests)
        asset(document["source"])
        materials, images = document["materials"], document["images"]
        layout = document.get("face_layout", {})
        if not isinstance(layout, dict) or len(layout) > budgets.max_materials + 1:
            invalid()
        for name, summary in layout.items():
            if (
                not isinstance(name, str) or (name and name not in materials)
                or not isinstance(summary, dict)
                or type(summary.get("face_count")) is not int
                or not 0 < summary["face_count"] <= 2**31 - 1
                or type(summary.get("corner_count")) is not int
                or not 3 * summary["face_count"] <= summary["corner_count"]
                <= 2**31 - 1
                or type(summary.get("complete_uv")) is not bool
            ):
                invalid()
        coverage_bytes = 0
        face_uv_shm = document.pop("face_uv_shm", None)
        if "face_uv" in document:
            count = document["face_uv"]
            if (
                type(count) is not int
                or count != sum(item["face_count"] for item in layout.values())
                or not 0 < count <= min(
                    budgets.layer_cache_bytes, budgets.global_cache_bytes,
                    budgets.temporary_cpu_bytes,
                )
            ):
                invalid()
            if face_uv_shm is not None:
                shm, source = _open_shm_array(face_uv_shm)
                try:
                    if source.dtype != np.uint8 or source.shape != (count,):
                        invalid()
                    coverage = np.empty(count, dtype=np.uint8)
                    for start in range(0, count, _TRANSFER_BYTES):
                        _check_cancel(cancelled)
                        block = source[start:start + _TRANSFER_BYTES]
                        if np.any(block > 1):
                            invalid()
                        coverage[start:start + _TRANSFER_BYTES] = block
                    coverage.flags.writeable = False
                    document["face_uv"] = coverage
                    coverage_bytes = count
                finally:
                    block = None
                    source = None
                    _release_shm(shm, unlink=False)
            else:
                source = np.load(directory / "face-uv.npy", mmap_mode="r", allow_pickle=False)
                try:
                    if source.dtype != np.uint8 or source.shape != (count,):
                        invalid()
                    coverage = np.empty(count, dtype=np.uint8)
                    for start in range(0, count, _TRANSFER_BYTES):
                        _check_cancel(cancelled)
                        block = source[start:start + _TRANSFER_BYTES]
                        if np.any(block > 1):
                            invalid()
                        coverage[start:start + _TRANSFER_BYTES] = block
                    coverage.flags.writeable = False
                    document["face_uv"] = coverage
                    coverage_bytes = count
                finally:
                    source._mmap.close()
        if (
            not isinstance(materials, dict) or len(materials) > budgets.max_materials
            or not isinstance(images, dict) or len(images) > budgets.max_images
            or len(document["diagnostics"]) > budgets.diagnostic_count
            or len(document["libraries"]) > budgets.mtl_records
        ):
            invalid()
        for library in document["libraries"]:
            asset(library)
        for diagnostic in document["diagnostics"]:
            if any(
                not isinstance(diagnostic[name], str)
                or len(diagnostic[name].encode("utf-8")) > budgets.diagnostic_bytes
                for name in ("code", "message")
            ):
                invalid()
        total, samplers = 0, set()
        for index, (key, image) in enumerate(images.items()):
            _check_cancel(cancelled)
            asset(image["asset"])
            if key != os.path.normcase(image["asset"]["path"]):
                invalid()
            image_shm = image.pop("shm", None)
            shm = None
            source = None
            try:
                if image_shm is not None:
                    shm, source = _open_shm_array(image_shm)
                else:
                    source = np.load(
                        directory / f"image-{index}.npy", mmap_mode="r", allow_pickle=False
                    )
                if (
                    source.dtype != np.uint8 or source.ndim != 3
                    or not source.flags.c_contiguous or source.shape[2] not in (3, 4)
                    or not 0 < source.shape[0] <= min(gl_maximum, budgets.max_dimension)
                    or not 0 < source.shape[1] <= min(gl_maximum, budgets.max_dimension)
                ):
                    invalid()
                total += source.nbytes
                if (
                    total > budgets.decoded_cpu_bytes
                    or total + coverage_bytes > min(
                        budgets.layer_cache_bytes, budgets.global_cache_bytes,
                    )
                ):
                    invalid()
                costs = image_cost(source.shape[1], source.shape[0], source.shape[2])
                if (
                    type(image["has_transparency"]) is not bool
                    or image["resident_estimate_bytes"]
                    != costs["resident_estimate_bytes"]
                    or type(image["temporary_cpu_bytes"]) is not int
                    or not costs["temporary_cpu_bytes"] <= image["temporary_cpu_bytes"]
                    <= budgets.temporary_cpu_bytes
                ):
                    invalid()
                pixels = np.empty(source.shape, dtype=np.uint8)
                rows = max(1, _TRANSFER_BYTES // (source.shape[1] * source.shape[2]))
                transparent = False
                for start in range(0, source.shape[0], rows):
                    _check_cancel(cancelled)
                    pixels[start:start + rows] = source[start:start + rows]
                    if source.shape[2] == 4:
                        transparent |= bool(
                            np.any(pixels[start:start + rows, :, 3] != 255)
                        )
                if transparent != image["has_transparency"]:
                    invalid()
                pixels.flags.writeable = False
                image["pixels"] = pixels
            finally:
                if shm is not None:
                    source = None
                    _release_shm(shm, unlink=False)
                elif source is not None:
                    source._mmap.close()
        for name, material in materials.items():
            if not isinstance(name, str) or material["name"] != name:
                invalid()
            for field in ("image_origin", "library_origin"):
                if field in material and material[field] not in ("automatic", "manual"):
                    invalid()
            if material["library"] is not None:
                asset(material["library"])
                if material["library"] not in document["libraries"]:
                    invalid()
            color = material["diffuse_color"]
            if len(color) != 3 or not all(
                type(value) in (int, float) and np.isfinite(value) and 0 <= value <= 1
                for value in color
            ):
                invalid()
            material["diffuse_color"] = tuple(color)
            diffuse = material["diffuse_map"]
            if diffuse is not None:
                if (
                    not isinstance(diffuse["path"], str)
                    or type(diffuse["clamp"]) is not bool
                ):
                    invalid()
                for field in ("scale", "offset"):
                    values = diffuse[field]
                    if len(values) != 3 or not all(
                        type(value) in (int, float) and np.isfinite(value)
                        for value in values
                    ):
                        invalid()
                    diffuse[field] = tuple(values)
            if material["unavailable_reason"] is not None and not isinstance(
                material["unavailable_reason"], str
            ):
                invalid()
            key = material["image_key"]
            if key is not None:
                if (
                    key not in images or diffuse is None
                    or material["unavailable_reason"]
                ):
                    invalid()
                samplers.add((key, diffuse["clamp"]))
        resident = sum(images[key]["resident_estimate_bytes"] for key, _ in samplers)
        temporary = max(
            (image["temporary_cpu_bytes"] for image in images.values()), default=0
        )
        if document["costs"] != {
            "decoded_cpu_bytes": total, "temporary_cpu_bytes": temporary,
            "resident_estimate_bytes": resident,
        } or resident > budgets.resident_estimate_bytes:
            invalid()
        document["libraries"] = tuple(document["libraries"])
        document["diagnostics"] = tuple(document["diagnostics"])
        _check_cancel(cancelled)
        return document
    except MemoryError as error:
        raise MeshTextureError(
            "texture_memory", "Insufficient memory for texture transfer"
        ) from error
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as error:
        if isinstance(error, MeshTextureError):
            raise
        raise MeshTextureError(
            "texture_transfer", "Invalid texture worker result"
        ) from error


def prepare_textures_in_process(
    source: Path, *, gl_maximum: int, cancel_check: Callable[[], bool],
    budgets: "MeshTextureBudgets | None" = None,
    replacements: dict[tuple[str, str], str] | None = None,
    report: Callable[[str, float], None] | None = None,
    saved: tuple | None = None,
    image_overrides: dict[str, str] | None = None,
    refresh: bool = False,
    obj_index: dict | None = None,
    verified_stamps: dict | None = None,
) -> MeshTexturePreparation:
    """Transfer only owned CPU pixels/descriptors; terminate unresponsive decoders."""
    from ..mesh_texture import DEFAULT_BUDGETS, MeshTextureError, _check_cancel

    budgets = budgets or DEFAULT_BUDGETS
    if type(gl_maximum) is not int or gl_maximum <= 0:
        raise MeshTextureError("invalid_gl_limit", "Texture dimension limit is invalid")
    with TemporaryDirectory(prefix="tractedit-texture-") as directory:
        folder = Path(directory)
        staged_index = obj_index
        if staged_index is not None:
            data = staged_index["index"]
            meta_bytes = sum(len(line) + 64 for line in data["reference_lines"])
            meta_bytes += sum(len(name) + 128 for name in data["face_layout"])
            uv_bytes = data["face_uv_bytes"]
            if meta_bytes > 65536:
                staged_index = None
            elif uv_bytes is not None and meta_bytes + len(uv_bytes) > 65536:
                (folder / "obj-face-uv.bin").write_bytes(uv_bytes)
                staged_index = {
                    **staged_index,
                    "index": {
                        **data,
                        "face_uv_bytes": None,
                        "face_uv_file": "obj-face-uv.bin",
                    },
                }
        started = time.perf_counter()
        use_default = _prepare_textures is _DEFAULT_PREPARE_TEXTURES
        call_kwargs = {
            **({"saved": saved} if saved is not None else {}),
            **({"image_overrides": image_overrides} if image_overrides else {}),
            **({"refresh": True} if refresh else {}),
            **({"obj_index": staged_index} if staged_index is not None else {}),
            **({"verified_stamps": verified_stamps} if verified_stamps and use_default else {}),
        }

        def restore_fn():
            transfer = time.perf_counter()
            result = _restore_texture_result(folder, cancel_check, budgets, gl_maximum)
            if report is not None:
                report("restore", time.perf_counter() - transfer)
            return result

        pool = _ACTIVE_WORKER_POOL.get() if use_default else None
        if pool is not None:
            exitcode, has_restored, restored = pool.run(
                "prepare_textures",
                (str(source), gl_maximum, budgets, replacements or {}, directory),
                call_kwargs,
                cancel_check=lambda: _check_cancel(cancel_check),
                progress=(lambda message: report(*message)) if report is not None else None,
                restore_fn=restore_fn,
            )
        else:
            exitcode, has_restored, restored = _run_one_shot_with_shm(
                _prepare_textures,
                (str(source), gl_maximum, budgets, replacements or {}, directory),
                cancel_check=lambda: _check_cancel(cancel_check),
                progress=(lambda message: report(*message)) if report is not None else None,
                restore_fn=restore_fn,
                kwargs=call_kwargs,
                use_shm=use_default,
                channel=True,
            )
        if report is not None:
            report("process_wait", time.perf_counter() - started)
        if exitcode:
            raise MeshTextureError(
                "texture_process",
                f"Texture process exited with code {exitcode}",
            )
        error = folder / "texture-error.json"
        if error.exists():
            if error.stat().st_size > 8192:
                raise MeshTextureError("texture_transfer", "Invalid worker error")
            record = json.loads(error.read_text(encoding="utf-8"))
            raise MeshTextureError(
                _texture_message(record["code"], 128),
                _texture_message(record["message"]),
            )
        if has_restored:
            return restored
        return restore_fn()
