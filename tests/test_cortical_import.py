import nibabel as nib
import numpy as np
import pytest
from vtkmodules.util.numpy_support import vtk_to_numpy

from tractedit_pkg.mesh.model import create_mesh_layer
from tractedit_pkg.mesh_io import load_mesh
from tractedit_pkg.mesh_io.cortical_overlay import overlay_mapper, read_overlay
from tractedit_pkg.session.mesh import MESH_FIELDS, restored_mesh_layer, validate_mesh_records


@pytest.mark.parametrize("suffix", [".pial", ".white", ".surf.gii"])
def test_scanner_ras_vertex_order(tmp_path, suffix):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0]], dtype=np.float32)
    faces = np.array([[2, 0, 1]], dtype=np.int32)
    affine = np.array([[0, -1, 0, 8], [1, 0, 0, -4], [0, 0, 1, 2], [0, 0, 0, 1.]])
    path = tmp_path / ("lh" + suffix)
    if suffix == ".surf.gii":
        pointset = nib.gifti.GiftiDataArray(vertices, intent="pointset")
        pointset.coordsys = nib.gifti.GiftiCoordSystem(0, 1, affine)
        triangles = nib.gifti.GiftiDataArray(faces, intent="triangle")
        nib.save(nib.gifti.GiftiImage(darrays=[pointset, triangles]), path)
    else:
        info = dict(head=[2, 0, 20], valid="1", filename="orig.mgz", volume=[8, 8, 8],
                    voxelsize=[1, 1, 1], xras=[0, -1, 0], yras=[0, 0, -1],
                    zras=[-1, 0, 0], cras=affine[:3, 3])
        nib.freesurfer.write_geometry(str(path), vertices, faces, volume_info=info)
    layer = create_mesh_layer(load_mesh(path))
    mesh = layer["polydata"]
    np.testing.assert_array_equal(vtk_to_numpy(mesh.GetPoints().GetData()),
                                  nib.affines.apply_affine(affine, vertices))
    np.testing.assert_array_equal(vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()), faces[0])
    np.testing.assert_array_equal(layer["source_to_ras"], np.eye(4))
    record = {key: layer[key] for key in MESH_FIELDS}
    record["cortical_overlay"] = np.array([-.5, 1., 2.], dtype=np.float32)
    validate_mesh_records([record])
    restored = restored_mesh_layer(load_mesh(path), record)
    np.testing.assert_array_equal(vtk_to_numpy(restored["polydata"].GetPoints().GetData()),
                                  vtk_to_numpy(mesh.GetPoints().GetData()))
    mapper = overlay_mapper(restored["polydata"], restored["cortical_overlay"])
    assert mapper.GetScalarRange() == (-.5, 2.)
    assert restored["polydata"].GetPointData().GetScalars() is None
    np.testing.assert_array_equal(
        np.reshape(restored["coordinate_provenance"]["metadata"]["applied_affine"], (4, 4)),
        affine,
    )


def test_overlay_requires_matching_vertices(tmp_path):
    path = tmp_path / "lh.curv"
    nib.freesurfer.write_morph_data(str(path), np.array([-.25, .75]))
    np.testing.assert_array_equal(read_overlay(path, 2), [-.25, .75])
    with pytest.raises(ValueError, match="vertex"):
        read_overlay(path, 3)


def test_annotation_and_gifti_label_colours(tmp_path):
    annot = tmp_path / "lh.annot"
    nib.freesurfer.write_annot(str(annot), np.array([1, 0, 1]),
                               np.array([[10, 20, 30, 0], [1, 2, 3, 55]]), ["A", "B"])
    np.testing.assert_array_equal(read_overlay(annot, 3),
                                  [[1, 2, 3, 200], [10, 20, 30, 255], [1, 2, 3, 200]])
    path = tmp_path / "lh.label.gii"
    data = nib.gifti.GiftiDataArray(np.array([42, 7, 42], dtype=np.int32), intent="label")
    image = nib.gifti.GiftiImage(darrays=[data])
    for key, red in [(7, 0.), (42, 1.)]:
        label = nib.gifti.GiftiLabel(key, red, 0., 0., 1.)
        label.label = str(key)
        image.labeltable.labels.append(label)
    nib.save(image, path)
    np.testing.assert_array_equal(read_overlay(path, 3),
                                  [[255, 0, 0, 255], [0, 0, 0, 255], [255, 0, 0, 255]])


def test_cortical_reader_raises_mesh_load_error_on_malformed_inputs(tmp_path):
    from tractedit_pkg.mesh_io import MeshLoadError

    bad_gii = tmp_path / "broken.surf.gii"
    bad_gii.write_text("<not-valid-xml", encoding="utf-8")
    with pytest.raises(MeshLoadError):
        load_mesh(bad_gii)

    empty_gii = tmp_path / "empty.surf.gii"
    nib.save(nib.gifti.GiftiImage(), empty_gii)
    with pytest.raises(MeshLoadError):
        load_mesh(empty_gii)

    bad_fs = tmp_path / "broken.pial"
    bad_fs.write_bytes(b"not-a-freesurfer-surface")
    with pytest.raises(MeshLoadError):
        load_mesh(bad_fs)


def test_overlay_mapper_and_session_validation(tmp_path):
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkCommonCore import VTK_UNSIGNED_CHAR

    from tractedit_pkg.session.io import SessionError

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    path = tmp_path / "lh.surf.gii"
    pointset = nib.gifti.GiftiDataArray(vertices, intent="pointset")
    pointset.coordsys = nib.gifti.GiftiCoordSystem(0, 1, np.eye(4))
    triangles = nib.gifti.GiftiDataArray(faces, intent="triangle")
    nib.save(nib.gifti.GiftiImage(darrays=[pointset, triangles]), path)

    loaded = load_mesh(path)
    mesh = loaded["polydata"]
    vec = numpy_to_vtk(np.ones((3, 3), dtype=np.float32), deep=True)
    vec.SetName("float_vec")
    mesh.GetPointData().AddArray(vec)
    with pytest.raises(ValueError, match="embedded"):
        overlay_mapper(mesh, "float_vec")

    rgb = numpy_to_vtk(np.full((3, 3), 200, dtype=np.uint8), deep=True, array_type=VTK_UNSIGNED_CHAR)
    rgb.SetName("rgb_u8")
    mesh.GetPointData().AddArray(rgb)
    assert overlay_mapper(mesh, "rgb_u8").GetScalarVisibility() == 1

    layer = create_mesh_layer(loaded)
    record = {key: layer[key] for key in MESH_FIELDS}
    record["cortical_overlay"] = np.array([0.1, 0.2], dtype=np.float32)
    with pytest.raises(SessionError, match="vertex"):
        restored_mesh_layer(loaded, record)

    record["cortical_overlay"] = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    record["texture"] = {"enabled": True, "materials": {}}
    with pytest.raises(SessionError, match="combine"):
        validate_mesh_records([record])

    overflow = tmp_path / "lh.curv"
    nib.freesurfer.write_morph_data(str(overflow), np.array([0.0, np.nan, 1.0]))
    with pytest.raises(ValueError, match="finite"):
        read_overlay(overflow, 3)


def test_gifti_interoperability_variants(tmp_path):
    from tractedit_pkg.mesh_io import MeshLoadError

    verts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    talairach = np.array(
        [[1.08, -0.02, 0.01, -1.5], [0.01, 1.02, 0.25, 2.0], [0.0, -0.2, 1.05, -4.0], [0, 0, 0, 1.0]]
    )

    def _save_gii(name, *, dataspace, xformspace, xform, meta=None, ext_fname=""):
        pts = nib.gifti.GiftiDataArray(verts, intent="pointset", meta=meta or {})
        pts.coordsys = nib.gifti.GiftiCoordSystem(dataspace, xformspace, xform)
        pts.ext_fname = ext_fname
        tris = nib.gifti.GiftiDataArray(faces, intent="triangle")
        tris.ext_fname = ext_fname
        out = tmp_path / name
        nib.save(nib.gifti.GiftiImage(darrays=[pts, tris]), out)
        return out

    # 1. SPM12 single-line 1D (16,) MatrixData parses cleanly in row-major order.
    spm_affine = np.array(
        [[1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, -3.0], [0.0, 0.0, 1.0, 2.0], [0, 0, 0, 1.0]]
    )
    spm_path = _save_gii("spm_flat.surf.gii", dataspace=0, xformspace=1, xform=spm_affine)
    flat_row = " ".join(f"{v:.6f}" for v in spm_affine.ravel())
    xml = spm_path.read_text(encoding="utf-8")
    start = xml.index("<MatrixData>") + len("<MatrixData>")
    end = xml.index("</MatrixData>")
    spm_path.write_text(xml[:start] + flat_row + xml[end:], encoding="utf-8")
    spm_loaded = load_mesh(spm_path)
    np.testing.assert_allclose(
        vtk_to_numpy(spm_loaded["polydata"].GetPoints().GetData()),
        nib.affines.apply_affine(spm_affine, verts),
        atol=1e-5,
    )

    # 2. Self-contained B64GZ with stale ExternalFileName succeeds; ExternalFileBinary fails.
    stale_surf = _save_gii(
        "stale_ext.surf.gii", dataspace=0, xformspace=0, xform=np.eye(4), ext_fname="/stale/dir"
    )
    assert load_mesh(stale_surf)["point_count"] == 3

    ext_bin = tmp_path / "external_pts.bin"
    ext_bin.write_bytes(verts.tobytes())
    ext_surf = tmp_path / "external.surf.gii"
    ext_xml = stale_surf.read_text(encoding="utf-8").replace(
        'Encoding="GZipBase64Binary"', 'Encoding="ExternalFileBinary"', 1
    ).replace('ExternalFileName="/stale/dir"', f'ExternalFileName="{ext_bin.name}"', 1)
    ext_surf.write_text(ext_xml, encoding="utf-8")
    with pytest.raises(MeshLoadError, match="self-contained"):
        load_mesh(ext_surf)

    lbl_arr = nib.gifti.GiftiDataArray(np.array([1, 1, 1], dtype=np.int32), intent="label")
    lbl_arr.ext_fname = "/stale/dir"
    lbl_img = nib.gifti.GiftiImage(darrays=[lbl_arr])
    lbl = nib.gifti.GiftiLabel(1, 0.2, 0.4, 0.6, 1.0)
    lbl.label = "1"
    lbl_img.labeltable.labels.append(lbl)
    stale_lbl = tmp_path / "stale.label.gii"
    nib.save(lbl_img, stale_lbl)
    assert read_overlay(stale_lbl, 3).shape == (3, 4)

    ext_lbl_bin = tmp_path / "external_lbl.bin"
    ext_lbl_bin.write_bytes(np.array([1, 1, 1], dtype=np.int32).tobytes())
    ext_lbl = tmp_path / "external.label.gii"
    ext_lbl_xml = stale_lbl.read_text(encoding="utf-8").replace(
        'Encoding="GZipBase64Binary"', 'Encoding="ExternalFileBinary"', 1
    ).replace('ExternalFileName="/stale/dir"', f'ExternalFileName="{ext_lbl_bin.name}"', 1)
    ext_lbl.write_text(ext_lbl_xml, encoding="utf-8")
    with pytest.raises(ValueError, match="self-contained"):
        read_overlay(ext_lbl, 3)

    # 3. Native dataspace=1 with template xformspace=3 keeps native vertices (identity).
    native_ds = _save_gii("native_ds.surf.gii", dataspace=1, xformspace=3, xform=talairach)
    native_loaded = load_mesh(native_ds)
    np.testing.assert_allclose(
        vtk_to_numpy(native_loaded["polydata"].GetPoints().GetData()), verts, atol=1e-6
    )
    np.testing.assert_array_equal(
        np.reshape(native_loaded["space_metadata"]["applied_affine"], (4, 4)), np.eye(4)
    )

    # 4. Normalized fMRIPrep native GIFTI (zeroed or stripped VolGeomC) loads with identity.
    for tag, meta in (
        (
            "fmriprep_zero_cras",
            {
                "VolGeomWidth": "256",
                "GeometricType": "Anatomical",
                "VolGeomC_R": "0.000000",
                "VolGeomC_A": "0.000000",
                "VolGeomC_S": "0.000000",
            },
        ),
        ("fmriprep_stripped_cras", {"VolGeomWidth": "256", "GeometricType": "Anatomical"}),
    ):
        fmri_path = _save_gii(
            f"{tag}.surf.gii", dataspace=0, xformspace=3, xform=talairach, meta=meta
        )
        fmri_loaded = load_mesh(fmri_path)
        np.testing.assert_allclose(
            vtk_to_numpy(fmri_loaded["polydata"].GetPoints().GetData()), verts, atol=1e-6
        )
        np.testing.assert_array_equal(
            np.reshape(fmri_loaded["space_metadata"]["applied_affine"], (4, 4)), np.eye(4)
        )

    # 5. Unnormalized VolGeomC, spherical meshes and fsaverage templates stay rejected.
    for tag, xform, meta in (
        (
            "unnormalized_cras",
            talairach,
            {"VolGeomWidth": "256", "GeometricType": "Anatomical", "VolGeomC_R": "-3.0"},
        ),
        (
            "spherical_reg",
            talairach,
            {"VolGeomWidth": "256", "GeometricType": "Spherical"},
        ),
        (
            "fsaverage_identity",
            np.eye(4),
            {"VolGeomWidth": "256", "GeometricType": "Anatomical"},
        ),
    ):
        bad_path = _save_gii(
            f"{tag}.surf.gii", dataspace=0, xformspace=3, xform=xform, meta=meta
        )
        with pytest.raises(MeshLoadError, match="subject anatomical space"):
            load_mesh(bad_path)


def test_gifti_scalar_shape_and_func_overlays(tmp_path):
    from tractedit_pkg.mesh_io.cortical_overlay import read_overlay_data

    vals = np.linspace(1.0, 4.0, 20, dtype=np.float32)
    shape_arr = nib.gifti.GiftiDataArray(
        vals,
        intent="NIFTI_INTENT_SHAPE",
        meta={"Name": "MyelinMap", "AnatomicalStructurePrimary": "CortexLeft"},
    )
    shape_path = tmp_path / "sub-01_hemi-L_myelin.shape.gii"
    nib.save(nib.gifti.GiftiImage(darrays=[shape_arr]), shape_path)

    loaded = read_overlay_data(shape_path, 20)
    np.testing.assert_allclose(loaded.values, vals, atol=1e-6)
    assert loaded.values.dtype == np.float32
    assert loaded.kind == "scalar"
    assert loaded.metric_label == "MyelinMap"
    assert loaded.colormap == "viridis"
    assert loaded.hemisphere == "LH"
    np.testing.assert_array_equal(read_overlay(shape_path, 20), loaded.values)

    sulc_vals = np.linspace(-5.0, 8.0, 20, dtype=np.float32).reshape(20, 1)
    func_arr = nib.gifti.GiftiDataArray(
        sulc_vals, intent="NIFTI_INTENT_NONE", meta={"Name": "sulc"}
    )
    func_path = tmp_path / "sub-01_hemi-R_sulc.func.gii"
    nib.save(nib.gifti.GiftiImage(darrays=[func_arr]), func_path)
    func_loaded = read_overlay_data(func_path, 20)
    assert func_loaded.values.shape == (20,)
    assert func_loaded.colormap == "coolwarm"
    assert func_loaded.hemisphere == "RH"
    assert func_loaded.auto_range[0] == pytest.approx(-func_loaded.auto_range[1])

    # Multi-array .func.gii, geometry/label intent, NaN and ExternalFileBinary fail.
    multi = tmp_path / "multi.func.gii"
    nib.save(
        nib.gifti.GiftiImage(
            darrays=[
                nib.gifti.GiftiDataArray(vals, intent="NIFTI_INTENT_NONE"),
                nib.gifti.GiftiDataArray(vals, intent="NIFTI_INTENT_NONE"),
            ]
        ),
        multi,
    )
    with pytest.raises(ValueError, match="single scalar"):
        read_overlay(multi, 20)

    bad_intent = tmp_path / "label_in_shape.shape.gii"
    nib.save(
        nib.gifti.GiftiImage(
            darrays=[nib.gifti.GiftiDataArray(np.ones(20, dtype=np.int32), intent="label")]
        ),
        bad_intent,
    )
    with pytest.raises(ValueError, match="continuous scalar"):
        read_overlay(bad_intent, 20)

    nan_vals = vals.copy()
    nan_vals[3] = np.nan
    nan_path = tmp_path / "nan.shape.gii"
    nib.save(
        nib.gifti.GiftiImage(
            darrays=[nib.gifti.GiftiDataArray(nan_vals, intent="NIFTI_INTENT_SHAPE")]
        ),
        nan_path,
    )
    with pytest.raises(ValueError, match="finite"):
        read_overlay(nan_path, 20)

    ext_bin = tmp_path / "ext_scalar.bin"
    ext_bin.write_bytes(vals.tobytes())
    ext_path = tmp_path / "external.shape.gii"
    ext_xml = shape_path.read_text(encoding="utf-8").replace(
        'Encoding="GZipBase64Binary"', 'Encoding="ExternalFileBinary"', 1
    ).replace('ExternalFileName=""', f'ExternalFileName="{ext_bin.name}"', 1)
    ext_path.write_text(ext_xml, encoding="utf-8")
    with pytest.raises(ValueError, match="self-contained"):
        read_overlay(ext_path, 20)


def test_cortical_colormaps_percentile_clipping_and_manual_range():
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

    from tractedit_pkg.mesh_io.cortical_overlay import (
        CORTICAL_COLORMAPS,
        build_cortical_lut,
        compute_scalar_range,
        infer_overlay_preset,
    )

    n = 100
    pts = vtkPoints()
    coords = np.column_stack((np.arange(n), np.zeros(n), np.zeros(n))).astype(np.float64)
    pts.SetData(numpy_to_vtk(coords, deep=True))
    cells = vtkCellArray()
    cells.SetData(3, numpy_to_vtkIdTypeArray(np.array([0, 1, 2], dtype=np.int64), deep=True))
    poly = vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)

    values = np.linspace(-0.5, 0.5, n, dtype=np.float32)
    values[0] = -100.0
    values[-1] = 100.0

    # Default 2-98% clipping rejects single outliers and uses Viridis LUT.
    mapper = overlay_mapper(poly, values)
    low, high = mapper.GetScalarRange()
    assert -1.0 < low < 0.0 < high < 1.0
    assert mapper.GetInterpolateScalarsBeforeMapping() == 1
    lut = mapper.GetLookupTable()
    assert lut.GetNumberOfTableValues() == 256
    assert lut.GetTableValue(0)[:3] != (1.0, 0.0, 0.0)

    # Full range when clip_percentiles=None; manual scalar_range overrides clipping.
    raw_rng = overlay_mapper(poly, values, clip_percentiles=None).GetScalarRange()
    assert raw_rng == pytest.approx((-100.0, 100.0))
    manual_rng = overlay_mapper(poly, values, scalar_range=(-0.2, 0.4)).GetScalarRange()
    assert manual_rng == pytest.approx((-0.2, 0.4))

    # CoolWarm centers symmetrically around 0 with neutral gray midpoint.
    asym = np.linspace(-1.0, 3.0, n, dtype=np.float32)
    cw_mapper = overlay_mapper(poly, asym, colormap="coolwarm")
    cw_low, cw_high = cw_mapper.GetScalarRange()
    assert cw_low == pytest.approx(-cw_high)
    mid_rgb = cw_mapper.GetLookupTable().GetTableValue(128)[:3]
    assert abs(mid_rgb[0] - mid_rgb[1]) < 0.05 and abs(mid_rgb[1] - mid_rgb[2]) < 0.05

    # All four presets build valid 256-entry LUTs; grayscale/hot endpoints match spec.
    for cmap in CORTICAL_COLORMAPS:
        built = build_cortical_lut(cmap, 0.0, 1.0)
        assert built.GetNumberOfTableValues() == 256
    gray_lut = build_cortical_lut("grayscale", 0.0, 1.0)
    assert gray_lut.GetTableValue(0)[:3] == pytest.approx((0.0, 0.0, 0.0))
    assert gray_lut.GetTableValue(255)[:3] == pytest.approx((1.0, 1.0, 1.0))
    hot_lut = build_cortical_lut("hot", 0.0, 1.0)
    assert hot_lut.GetTableValue(0)[:3] == pytest.approx((0.0, 0.0, 0.0))
    assert hot_lut.GetTableValue(255)[:3] == pytest.approx((1.0, 1.0, 1.0))

    assert infer_overlay_preset("sub-01_lh.curv")[:3] == ("grayscale", "Curvature", "mm⁻¹")
    assert infer_overlay_preset("sub-01_lh.sulc")[:3] == ("coolwarm", "Sulcal depth", "mm")
    assert infer_overlay_preset("sub-01_lh.thickness")[:3] == ("viridis", "Thickness", "mm")
    assert infer_overlay_preset("endpoint_density.shape.gii")[0] == "hot"

    with pytest.raises(ValueError, match="scalar display range"):
        overlay_mapper(poly, values, scalar_range=(2.0, 1.0))
    with pytest.raises(ValueError, match="finite"):
        compute_scalar_range(np.array([np.nan, np.inf]))


def test_overlay_label_names_vertex_readout_and_embedded_provenance(tmp_path):
    from tractedit_pkg.mesh_io.cortical_overlay import (
        format_vertex_overlay_readout,
        read_overlay_data,
    )

    verts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    tal = np.array(
        [
            [1.08, -0.02, 0.01, -1.5],
            [0.01, 1.02, 0.25, 2.0],
            [0.0, -0.2, 1.05, -4.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    # 1. FreeSurfer provenance (c_ras + source_volume + grid).
    fs_path = tmp_path / "lh.pial"
    fs_info = dict(
        head=[2, 0, 20], valid="1", filename="../mri/orig.mgz",
        volume=[256, 256, 256], voxelsize=[1.0, 1.0, 1.0],
        xras=[-1, 0, 0], yras=[0, 0, -1], zras=[0, 1, 0], cras=[-3.0, 2.5, -8.0],
    )
    nib.freesurfer.write_geometry(str(fs_path), verts, faces, volume_info=fs_info)
    fs_layer = create_mesh_layer(load_mesh(fs_path))
    fs_meta = fs_layer["cortical_metadata"]
    assert fs_meta["c_ras"] == pytest.approx((-3.0, 2.5, -8.0))
    assert fs_meta["source_volume"] == "../mri/orig.mgz"
    assert fs_meta["volume_dims"] == (256, 256, 256)

    # 2. fMRIPrep GIFTI provenance (hemisphere/layer/type/c_ras + auxiliary talairach note).
    gii_pts = nib.gifti.GiftiDataArray(
        verts,
        intent="pointset",
        meta={
            "AnatomicalStructurePrimary": "CortexLeft",
            "AnatomicalStructureSecondary": "Pial",
            "GeometricType": "Anatomical",
            "Name": "/data/surf/lh.pial",
            "VolGeomWidth": "256",
            "VolGeomC_R": "0.0",
            "VolGeomC_A": "0.0",
            "VolGeomC_S": "0.0",
        },
    )
    gii_pts.coordsys = nib.gifti.GiftiCoordSystem(0, 3, tal)
    gii_tris = nib.gifti.GiftiDataArray(faces, intent="triangle")
    gii_path = tmp_path / "sub-01_hemi-L_pial.surf.gii"
    nib.save(nib.gifti.GiftiImage(darrays=[gii_pts, gii_tris]), gii_path)
    gii_layer = create_mesh_layer(load_mesh(gii_path))
    gii_meta = gii_layer["cortical_metadata"]
    assert gii_meta["hemisphere"] == "CortexLeft"
    assert gii_meta["surface_layer"] == "Pial"
    assert gii_meta["geometric_type"] == "Anatomical"
    assert gii_meta["c_ras"] == (0.0, 0.0, 0.0)
    assert gii_meta["source_volume"] == "/data/surf/lh.pial"
    assert gii_meta["auxiliary_transform"]["xformspace"] == 3
    assert len(gii_meta["auxiliary_transform"]["matrix"]) == 16

    # 3. .annot label names + .label.gii label names + scalar vertex readout.
    annot = tmp_path / "sub-01_lh.aparc.annot"
    nib.freesurfer.write_annot(
        str(annot),
        np.array([0, 1, -1]),
        np.array([[10, 20, 30, 0], [40, 50, 60, 0]]),
        ["precentral", "parsopercularis"],
    )
    annot_data = read_overlay_data(annot, 3)
    assert annot_data.label_names[0] == "precentral"
    assert annot_data.label_names[1] == "parsopercularis"
    assert annot_data.label_names[-1] == "unknown"
    fs_layer["cortical_overlay"] = annot_data.values
    fs_layer["cortical_overlay_info"] = {
        "kind": "parcellation",
        "name": annot_data.name,
        "metric_label": annot_data.metric_label,
        "unit": annot_data.unit,
        "colormap": annot_data.colormap,
        "hemisphere": annot_data.hemisphere,
        "label_indices": annot_data.label_indices,
        "label_names": annot_data.label_names,
    }
    assert format_vertex_overlay_readout(fs_layer, 0) == "LH · precentral"
    assert format_vertex_overlay_readout(fs_layer, 1) == "LH · parsopercularis"
    assert format_vertex_overlay_readout(fs_layer, 2) == "LH · unknown"
    assert format_vertex_overlay_readout(fs_layer, 99) is None

    lbl_arr = nib.gifti.GiftiDataArray(
        np.array([24, 18, 24], dtype=np.int32),
        intent="label",
        meta={"AnatomicalStructurePrimary": "CortexRight"},
    )
    lbl_img = nib.gifti.GiftiImage(darrays=[lbl_arr])
    for key, name in ((18, "parsopercularis"), (24, "precentral")):
        lbl = nib.gifti.GiftiLabel(key, 0.5, 0.5, 0.5, 1.0)
        lbl.label = name
        lbl_img.labeltable.labels.append(lbl)
    lbl_path = tmp_path / "rh.aparc.label.gii"
    nib.save(lbl_img, lbl_path)
    lbl_data = read_overlay_data(lbl_path, 3)
    assert lbl_data.hemisphere == "RH"
    assert lbl_data.label_names == {18: "parsopercularis", 24: "precentral"}

    thick_path = tmp_path / "lh.thickness"
    nib.freesurfer.write_morph_data(str(thick_path), np.array([2.84, 3.12, 1.95]))
    thick_data = read_overlay_data(thick_path, 3)
    fs_layer["cortical_overlay"] = thick_data.values
    fs_layer["cortical_overlay_info"] = {
        "kind": "scalar",
        "name": thick_data.name,
        "metric_label": thick_data.metric_label,
        "unit": thick_data.unit,
        "colormap": thick_data.colormap,
        "hemisphere": thick_data.hemisphere,
        "raw_range": thick_data.raw_range,
        "auto_range": thick_data.auto_range,
        "scalar_range": thick_data.auto_range,
        "manual_range": False,
    }
    assert format_vertex_overlay_readout(fs_layer, 0) == "Thickness: 2.84 mm"

    # Session-restored scalar array without cortical_overlay_info still formats cleanly.
    fs_layer.pop("cortical_overlay_info")
    assert format_vertex_overlay_readout(fs_layer, 0) == "Overlay: 2.84"


def test_cortical_overlay_info_validation_and_restored_mesh_layer(tmp_path):
    from tractedit_pkg.mesh_io.cortical_overlay import (
        copy_overlay_info,
        validate_overlay_info,
    )
    from tractedit_pkg.session.io import SessionError

    verts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    fs_path = tmp_path / "lh.pial"
    fs_info = dict(
        head=[2, 0, 20], valid="1", filename="orig.mgz",
        volume=[256, 256, 256], voxelsize=[1.0, 1.0, 1.0],
        xras=[-1, 0, 0], yras=[0, 0, -1], zras=[0, 1, 0], cras=[1.0, 2.0, 3.0],
    )
    nib.freesurfer.write_geometry(str(fs_path), verts, faces, volume_info=fs_info)
    loaded = load_mesh(fs_path)
    layer = create_mesh_layer(loaded)
    base_record = {field: layer[field] for field in MESH_FIELDS}

    scalar_arr = np.array([1.2, 2.5, 3.8], dtype=np.float32)
    scalar_info = {
        "kind": "scalar",
        "name": "lh.thickness",
        "metric_label": "Thickness",
        "unit": "mm",
        "colormap": "hot",
        "hemisphere": "LH",
        "raw_range": (1.2, 3.8),
        "auto_range": (1.2, 3.8),
        "scalar_range": (1.5, 3.5),
        "manual_range": True,
    }
    validate_overlay_info(scalar_info, scalar_arr, point_count=3)

    rgba_arr = np.array(
        [[10, 20, 30, 255], [40, 50, 60, 255], [128, 128, 128, 255]], dtype=np.uint8
    )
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
    validate_overlay_info(parc_info, rgba_arr, point_count=3)

    # Validation rejects malformed metadata and mismatched payload kinds.
    for bad_info, overlay in (
        (dict(scalar_info, kind="other"), scalar_arr),
        (dict(scalar_info, extra=1), scalar_arr),
        (dict(scalar_info, colormap="rainbow"), scalar_arr),
        (dict(scalar_info, hemisphere="BOTH"), scalar_arr),
        (dict(scalar_info, scalar_range=(4.0, 2.0)), scalar_arr),
        (dict(scalar_info, scalar_range=(True, 2.0)), scalar_arr),
        (dict(scalar_info, manual_range=1), scalar_arr),
        (scalar_info, rgba_arr),
        (parc_info, scalar_arr),
        (dict(parc_info, label_indices=np.array([0, 1], dtype=np.int64)), rgba_arr),
        (dict(parc_info, label_indices=np.array([0.0, 1.0, 2.0])), rgba_arr),
        (dict(parc_info, label_names={"0": "precentral"}), rgba_arr),
        (dict(parc_info, label_names={True: "precentral"}), rgba_arr),
    ):
        with pytest.raises(ValueError):
            validate_overlay_info(bad_info, overlay, point_count=3)

    # cortical_overlay_info without cortical_overlay is rejected by validate_mesh_records.
    with pytest.raises(SessionError, match="requires a cortical overlay"):
        validate_mesh_records([{**base_record, "cortical_overlay_info": scalar_info}])

    # restored_mesh_layer restores scalar and parcellation metadata cleanly and snapshots copies.
    rec_scalar = {
        **base_record,
        "cortical_overlay": scalar_arr,
        "cortical_overlay_info": scalar_info,
    }
    validate_mesh_records([rec_scalar])
    restored_scalar = restored_mesh_layer(loaded, rec_scalar)
    assert restored_scalar["cortical_overlay_info"] == scalar_info
    assert restored_scalar["cortical_overlay_info"] is not scalar_info

    rec_parc = {**base_record, "cortical_overlay": rgba_arr, "cortical_overlay_info": parc_info}
    validate_mesh_records([rec_parc])
    restored_parc = restored_mesh_layer(loaded, rec_parc)
    np.testing.assert_array_equal(
        restored_parc["cortical_overlay_info"]["label_indices"], parc_info["label_indices"]
    )
    assert restored_parc["cortical_overlay_info"]["label_names"] == parc_info["label_names"]
    assert restored_parc["cortical_overlay_info"]["label_names"] is not parc_info["label_names"]
    snap = copy_overlay_info(parc_info)
    snap["label_names"][0] = "changed"
    assert parc_info["label_names"][0] == "precentral"

    # Large JSON ints never raise TypeError: 10**20 fits float64, 10**400 raises ValueError.
    validate_overlay_info(dict(scalar_info, scalar_range=(0, 10**20)), scalar_arr, 3)
    with pytest.raises(ValueError):
        validate_overlay_info(dict(scalar_info, scalar_range=(0, 10**400)), scalar_arr, 3)
    with pytest.raises(ValueError):
        validate_overlay_info(
            dict(parc_info, label_names={2**63: "overflow"}), rgba_arr, point_count=3
        )


def test_gifti_security_prescan_malformed_attrs_and_overlay_edge_cases(tmp_path):
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

    from tractedit_pkg.mesh_io import MeshLoadError
    from tractedit_pkg.mesh_io.cortical_overlay import (
        build_cortical_lut,
        compute_scalar_range,
        infer_overlay_preset,
        read_overlay_data,
    )

    # 1. ExternalFileBinary rejected BEFORE nibabel touches ExternalFileName (even if missing).
    pts = nib.gifti.GiftiDataArray(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32), intent="pointset"
    )
    pts.coordsys = nib.gifti.GiftiCoordSystem(1, 1, np.eye(4))
    tris = nib.gifti.GiftiDataArray(np.array([[0, 1, 2]], dtype=np.int32), intent="triangle")
    base_surf = tmp_path / "base.surf.gii"
    nib.save(nib.gifti.GiftiImage(darrays=[pts, tris]), base_surf)
    missing_ext_surf = tmp_path / "missing_ext.surf.gii"
    missing_ext_surf.write_text(
        base_surf.read_text(encoding="utf-8")
        .replace('Encoding="GZipBase64Binary"', 'Encoding="ExternalFileBinary"', 1)
        .replace('ExternalFileName=""', 'ExternalFileName="nonexistent_file.bin"', 1),
        encoding="utf-8",
    )
    with pytest.raises(MeshLoadError, match="self-contained"):
        load_mesh(missing_ext_surf)

    base_shape = tmp_path / "base.shape.gii"
    shape_arr = nib.gifti.GiftiDataArray(
        np.array([1.0, 2.0, 3.0], dtype=np.float32), intent="NIFTI_INTENT_SHAPE"
    )
    nib.save(nib.gifti.GiftiImage(darrays=[shape_arr]), base_shape)
    missing_ext_shape = tmp_path / "missing_ext.shape.gii"
    missing_ext_shape.write_text(
        base_shape.read_text(encoding="utf-8")
        .replace('Encoding="GZipBase64Binary"', 'Encoding="ExternalFileBinary"', 1)
        .replace('ExternalFileName=""', 'ExternalFileName="nonexistent_file.bin"', 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="self-contained"):
        read_overlay_data(missing_ext_shape, 3)

    # 2. Malformed GIFTI DataType / Encoding / Intent raise MeshLoadError / ValueError, not KeyError.
    bogus_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<GIFTI Version="1.0" NumberOfDataArrays="1">'
        '<DataArray Intent="NIFTI_INTENT_SHAPE" DataType="BOGUS_TYPE" '
        'ArrayIndexingOrder="RowMajorOrder" Dimensionality="1" Dim0="3" '
        'Encoding="ASCII" Endian="LittleEndian" ExternalFileName="" ExternalFileOffset="0">'
        "<Data>1 2 3</Data></DataArray></GIFTI>"
    )
    bogus_surf = tmp_path / "bogus.surf.gii"
    bogus_surf.write_text(bogus_xml, encoding="utf-8")
    with pytest.raises(MeshLoadError):
        load_mesh(bogus_surf)
    bogus_shape = tmp_path / "bogus.shape.gii"
    bogus_shape.write_text(bogus_xml, encoding="utf-8")
    with pytest.raises(ValueError):
        read_overlay_data(bogus_shape, 3)

    # 3. 2D (N, 1) .label.gii loads cleanly; HCP .L./.R. naming infers hemisphere.
    lbl_arr = nib.gifti.GiftiDataArray(np.array([[1], [2], [1]], dtype=np.int32), intent="label")
    lbl_img = nib.gifti.GiftiImage(darrays=[lbl_arr])
    for key, name in ((1, "precentral"), (2, "postcentral")):
        lbl = nib.gifti.GiftiLabel(key, 0.2, 0.4, 0.6, 1.0)
        lbl.label = name
        lbl_img.labeltable.labels.append(lbl)
    lbl_2d = tmp_path / "sub-01.L.aparc.32k_fs_LR.label.gii"
    nib.save(lbl_img, lbl_2d)
    loaded_2d = read_overlay_data(lbl_2d, 3)
    assert loaded_2d.values.shape == (3, 4)
    assert loaded_2d.hemisphere == "LH"
    assert infer_overlay_preset("sub-01.R.MyelinMap.32k_fs_LR.func.gii")[3] == "RH"

    # 4. Constant/sparse scalar ranges, bool rejection, and huge int guards.
    assert compute_scalar_range(np.full(64, 2.5, dtype=np.float32), symmetric_zero=True) == (2.5, 2.5)
    sparse = np.zeros(100, dtype=np.float32)
    sparse[0] = -4.0
    sparse[-1] = 8.0
    assert compute_scalar_range(sparse, symmetric_zero=True) == (-8.0, 8.0)

    poly = vtkPolyData()
    vpts = vtkPoints()
    vpts.SetData(numpy_to_vtk(np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]), deep=True))
    vcells = vtkCellArray()
    vcells.SetData(3, numpy_to_vtkIdTypeArray(np.array([0, 1, 2], dtype=np.int64), deep=True))
    poly.SetPoints(vpts)
    poly.SetPolys(vcells)
    with pytest.raises(ValueError):
        overlay_mapper(poly, np.array([1.0, 2.0, 3.0], dtype=np.float32), scalar_range=(False, True))
    assert overlay_mapper(
        poly, np.array([1.0, 2.0, 3.0], dtype=np.float32), scalar_range=(0, 10**20)
    ).GetScalarRange() == pytest.approx((0.0, 1e20))
    with pytest.raises(ValueError):
        overlay_mapper(poly, np.array([1.0, 2.0, 3.0], dtype=np.float32), scalar_range=(0, 10**400))
    with pytest.raises(ValueError):
        compute_scalar_range(np.arange(20, dtype=np.float32), percentiles=(False, True))
    with pytest.raises(ValueError):
        build_cortical_lut("viridis", 0, 10**400)
