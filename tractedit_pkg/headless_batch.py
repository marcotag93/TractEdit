"""Filtered tractogram exports and cohort measurements in scanner RAS mm."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np

from .file_io.tractogram import load_tractogram_sync, save_tractogram_sync
from .headless import (
    _read_vtk_streamlines, _run_headless_conversion, _run_headless_density_map,
)
from .input_validation import validate_tractogram_data
from .reference_grid import ReferenceGrid, validate_volume_geometry
from .streamline_length import measure_lengths, validate_length_bounds
from .transactional_io import staged_output


def selected_ids(lines, args, lengths=None):
    ids = np.arange(len(lines), dtype=np.int64)
    if args.min_length is not None:
        validate_length_bounds((args.min_length, None))
        if lengths is None:
            lengths = measure_lengths(lines)
        ids = ids[lengths >= args.min_length]
    for include, paths in ((True, args.include_roi), (False, args.exclude_roi)):
        for path in paths:
            hits = _roi_hits(lines, ids, path)
            ids = ids[hits if include else ~hits]
    return ids


def _roi_hits(lines, ids, path):
    from ._numba_aot import check_roi_intersection_chunk, check_roi_intersection_chunk_f64
    from ._numba_aot._parallel_wrappers import parallel_chunks

    image = nib.load(path, mmap=False)
    validate_volume_geometry(image.dataobj, image.affine, "ROI")
    mask = np.ascontiguousarray(np.asarray(image.dataobj) > 0, dtype=np.uint8)
    inverse = np.linalg.inv(np.asarray(image.affine, dtype=np.float64))
    dtype = np.float32 if lines._data.dtype == np.float32 else np.float64
    kernel = check_roi_intersection_chunk if dtype == np.float32 else check_roi_intersection_chunk_f64
    hits = np.empty(len(ids), dtype=np.bool_)
    parallel_chunks(
        kernel, len(ids), np.ascontiguousarray(lines._data, dtype=dtype),
        np.ascontiguousarray(lines._offsets, dtype=np.int64),
        np.ascontiguousarray(lines._lengths, dtype=np.int64), ids,
        np.ascontiguousarray(inverse[:3, :3].T), np.ascontiguousarray(inverse[:3, 3]),
        mask, np.array(mask.shape, dtype=np.int64), hits,
    )
    return hits


def _connectivity(lines, ids, path):
    from ._numba_aot._parallel_wrappers import compute_endpoint_labels
    from .endpoint_connectivity import count_connections, read_atlas

    image = nib.load(path, mmap=False)
    validate_volume_geometry(image.dataobj, image.affine, "Parcellation")
    atlas = read_atlas(image.dataobj)
    inverse = np.linalg.inv(np.asarray(image.affine, dtype=np.float64))
    offsets = lines._offsets[ids].astype(np.intp, copy=False)
    lengths = lines._lengths[ids].astype(np.intp, copy=False)
    start, end = compute_endpoint_labels(
        np.ascontiguousarray(lines._data[offsets], dtype=np.float64),
        np.ascontiguousarray(lines._data[offsets + lengths - 1], dtype=np.float64),
        np.ascontiguousarray(inverse[:3, :3]), np.ascontiguousarray(inverse[:3, 3]),
        atlas, np.array(atlas.shape, dtype=np.int64),
    )
    labels = np.union1d(start, end)
    labels = labels[labels > 0]
    matrix = count_connections(start, end, labels)
    return dict(labels=labels.tolist(), matrix=matrix.tolist(), n_regions=len(labels),
                counts=matrix.sum(axis=1).tolist(), n_streamlines=len(ids))


def _representative(lines, ids, centroid):
    from .file_io import bundle_math

    if centroid:
        return bundle_math._compute_centroid_math(lines, ids=ids)
    if len(ids) > bundle_math._MEDOID_MAX_STREAMLINES:
        raise ValueError(f"Medoid supports up to {bundle_math._MEDOID_MAX_STREAMLINES:,} streamlines.")
    if len(ids) == 1:
        return np.array(lines[ids[0]], copy=True)
    from ._numba_aot._parallel_wrappers import resample_batch

    selected = lines if len(ids) == len(lines) else lines[ids].copy()
    resampled = resample_batch(selected._data, selected._offsets, selected._lengths, 100)
    sample = None
    if len(ids) > bundle_math.MEDOID_SAMPLING_THRESHOLD:
        size = min(bundle_math.MEDOID_SAMPLE_SIZE, len(ids) // 3)
        sample = bundle_math._legacy_medoid_sample_indices(len(ids), size)
    totals = bundle_math._compute_medoid_totals(resampled, sample)
    return np.array(lines[ids[int(np.argmin(totals))]], copy=True)


def run_batch(args):
    output = Path(args.convert_to or args.density_map or args.centroid or args.medoid
                  or args.stats_json or args.connectivity_out)
    inputs = [*args.include_roi, *args.exclude_roi, args.anat, args.atlas]
    if not args.convert_to:
        inputs.append(args.bundle)
    for path in filter(None, inputs):
        source_path = Path(path)
        if output.resolve() == source_path.resolve() or (
            output.exists() and source_path.exists() and output.samefile(source_path)
        ):
            raise ValueError(f"Output would overwrite an input: {path}")
    if args.convert_to:
        return _run_headless_conversion(args.bundle, args.convert_to, args.anat, filters=args)
    if args.density_map:
        return _run_headless_density_map(args.bundle, args.density_map, args.anat, filters=args)

    suffix = Path(args.bundle).suffix.lower()
    grid = None
    trx_owner = None
    source = None
    lines = None
    try:
        if suffix in (".vtk", ".vtp"):
            lines = _read_vtk_streamlines(args.bundle)
        else:
            source = load_tractogram_sync(args.bundle)
            if suffix == ".trx":
                trx_owner = source
            lines = source.streamlines
            if suffix in (".trk", ".trx"):
                grid = ReferenceGrid.from_header(source.header, provenance=f"bundle:{suffix}")
        validate_tractogram_data(lines)
        lengths = measure_lengths(lines) if args.stats_json else None
        ids = selected_ids(lines, args, lengths)
        if args.stats_json:
            lengths = lengths[ids]
            result = dict(input_streamlines=len(lines), n_streamlines=len(ids),
                          length_min_mm=float(lengths.min()) if len(ids) else None,
                          length_mean_mm=float(lengths.mean()) if len(ids) else None,
                          length_max_mm=float(lengths.max()) if len(ids) else None)
        elif args.connectivity_out:
            result = _connectivity(lines, ids, args.atlas)
        else:
            if not len(ids):
                raise ValueError("No streamlines match the filters.")
            extension = output.suffix.lower()
            if extension not in {".trk", ".tck", ".trx", ".vtk", ".vtp"}:
                raise ValueError(f"Unsupported output format: {extension}")
            if args.anat:
                grid = ReferenceGrid.from_nifti(
                    nib.load(args.anat, mmap=False), provenance="anatomical"
                )
            line = _representative(lines, ids, bool(args.centroid))
            header = {}
            if extension in (".trk", ".trx"):
                if grid is None:
                    grid = ReferenceGrid.from_points(line, provenance="representative:bounds")
                header = grid.header_fields()
            tractogram = nib.streamlines.Tractogram([line], affine_to_rasmm=np.eye(4))
            save_tractogram_sync(tractogram, header, str(output), extension, cli_format=True)
            return
        with staged_output(output) as staged:
            with staged.open("w", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
    finally:
        # Release TRX memmap references before deleting its temp folder on Windows.
        lines = None
        source = None
        if trx_owner is not None:
            trx_owner.close()
