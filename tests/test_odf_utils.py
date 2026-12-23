# -*- coding: utf-8 -*-
"""
Unit tests for tractedit_pkg/odf_utils.py.

Tests spherical harmonic utilities and tunnel mask generation.
"""

import pytest
import numpy as np
from nibabel.streamlines import ArraySequence

from tractedit_pkg.odf_utils import (
    SimpleSphere,
    generate_symmetric_sphere,
    compute_sh_basis,
    calculate_sh_order,
    load_odf_coefficients,
    create_tunnel_mask,
)


def test_float32_odf_preserves_order_eight_peaks(tmp_path):
    import nibabel as nib
    from tractedit_pkg.session.io import SessionCancelled

    raw = np.random.default_rng(42).integers(-1000, 1000, (2, 3, 4, 45), dtype=np.int16)
    affine = np.diag([-2., 1.5, 3., 1.])
    image = nib.Nifti1Image(raw, affine)
    image.header.set_slope_inter(0.001, -0.07)
    path = tmp_path / "odf.nii.gz"
    nib.save(image, path)
    expected = nib.load(path).get_fdata()
    data, placement, order = load_odf_coefficients(path, lambda: False)
    assert data.dtype == np.float32
    assert order == 8
    np.testing.assert_array_equal(placement, affine)
    np.testing.assert_array_equal(data, expected.astype(np.float32))
    basis = compute_sh_basis(generate_symmetric_sphere(subdivisions=2).vertices, order)
    amplitudes = data @ basis.T
    reference = expected @ basis.T
    np.testing.assert_allclose(amplitudes, reference, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(amplitudes.argmax(axis=-1), reference.argmax(axis=-1))

    checks = iter([False, False, True])
    with pytest.raises(SessionCancelled):
        load_odf_coefficients(path, lambda: next(checks))


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
def test_load_odf_coefficients_releases_handle_on_cancellation(tmp_path, suffix):
    import nibabel as nib
    from tractedit_pkg.session.io import SessionCancelled

    path = tmp_path / f"odf{suffix}"
    nib.save(
        nib.Nifti1Image(np.ones((2, 2, 2, 6), dtype=np.float32), np.eye(4)),
        path,
    )
    checks = iter([False, False, True])
    with pytest.raises(SessionCancelled) as exc_info:
        load_odf_coefficients(path, lambda: next(checks))
    # Keep exception + traceback alive while unlinking to catch Windows handle locks.
    path.unlink()
    assert not path.exists()
    assert exc_info.value is not None


class TestSimpleSphere:
    """Tests for the SimpleSphere class."""

    def test_initialization(self):
        """SimpleSphere should store vertices and faces."""
        vertices = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)

        sphere = SimpleSphere(vertices, faces)

        assert np.array_equal(sphere.vertices, vertices)
        assert np.array_equal(sphere.faces, faces)


class TestGenerateSymmetricSphere:
    """Tests for the generate_symmetric_sphere function."""

    def test_returns_simple_sphere(self):
        """Function should return a SimpleSphere instance."""
        sphere = generate_symmetric_sphere()
        assert isinstance(sphere, SimpleSphere)

    def test_vertices_shape(self):
        """Vertices should be Nx3 array."""
        sphere = generate_symmetric_sphere(subdivisions=2)
        assert sphere.vertices.ndim == 2
        assert sphere.vertices.shape[1] == 3

    def test_faces_shape(self):
        """Faces should be Mx3 array (triangles)."""
        sphere = generate_symmetric_sphere(subdivisions=2)
        assert sphere.faces.ndim == 2
        assert sphere.faces.shape[1] == 3

    def test_vertices_normalized(self):
        """Vertices should lie on sphere surface (unit norm for radius=1)."""
        sphere = generate_symmetric_sphere(radius=1.0, subdivisions=2)
        norms = np.linalg.norm(sphere.vertices, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    def test_custom_radius(self):
        """Vertices should respect custom radius."""
        radius = 2.5
        sphere = generate_symmetric_sphere(radius=radius, subdivisions=2)
        norms = np.linalg.norm(sphere.vertices, axis=1)
        assert np.allclose(norms, radius, atol=1e-5)

    def test_subdivisions_increase_vertices(self):
        """Higher subdivisions should produce more vertices."""
        sphere_low = generate_symmetric_sphere(subdivisions=1)
        sphere_high = generate_symmetric_sphere(subdivisions=3)

        assert len(sphere_high.vertices) > len(sphere_low.vertices)

    @pytest.mark.slow
    def test_high_subdivisions(self):
        """Test high subdivision level (slow)."""
        sphere = generate_symmetric_sphere(subdivisions=4)
        assert len(sphere.vertices) > 1000


class TestComputeShBasis:
    """Tests for the compute_sh_basis function."""

    def test_output_shape_order_0(self):
        """Order 0 SH should produce 1 coefficient."""
        vertices = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        B = compute_sh_basis(vertices, sh_order=0)

        assert B.shape == (3, 1)

    def test_output_shape_order_2(self):
        """Order 2 SH should produce 6 coefficients (1 + 5)."""
        vertices = np.array([[0, 0, 1], [1, 0, 0]], dtype=np.float32)
        B = compute_sh_basis(vertices, sh_order=2)

        assert B.shape == (2, 6)

    def test_output_shape_order_4(self):
        """Order 4 SH should produce 15 coefficients (1 + 5 + 9)."""
        vertices = np.array([[0, 0, 1]], dtype=np.float32)
        B = compute_sh_basis(vertices, sh_order=4)

        assert B.shape == (1, 15)

    def test_output_shape_order_8(self):
        """Order 8 SH should produce 45 coefficients."""
        vertices = np.array([[0, 0, 1]], dtype=np.float32)
        B = compute_sh_basis(vertices, sh_order=8)

        # n_coeffs = (l+1)*(l+2)/2 = 9*10/2 = 45
        assert B.shape == (1, 45)

    def test_basis_not_all_zero(self):
        """Basis matrix should contain non-zero values."""
        sphere = generate_symmetric_sphere(subdivisions=2)
        B = compute_sh_basis(sphere.vertices, sh_order=4)

        assert not np.allclose(B, 0)

    def test_dc_component_constant(self):
        """DC component (l=0) should be approximately constant."""
        sphere = generate_symmetric_sphere(subdivisions=2)
        B = compute_sh_basis(sphere.vertices, sh_order=2)

        # First column is l=0, m=0 (DC)
        dc_values = B[:, 0]
        assert np.std(dc_values) < 0.01  # Should be nearly constant


    def test_order_two_matches_cartesian_polynomials(self):
        """All order-two columns should match independent real SH formulas."""
        vertices = np.array(
            [[1.0, 2.0, 3.0], [-2.0, 1.0, 4.0], [3.0, -4.0, 2.0]],
            dtype=np.float64,
        )
        vertices /= np.linalg.norm(vertices, axis=1, keepdims=True)
        x, y, z = vertices.T

        expected = np.column_stack(
            [
                np.full(len(vertices), 1.0 / (2.0 * np.sqrt(np.pi))),
                np.sqrt(15.0 / (4.0 * np.pi)) * x * y,
                -np.sqrt(15.0 / (4.0 * np.pi)) * y * z,
                np.sqrt(5.0 / (16.0 * np.pi)) * (3.0 * z**2 - 1.0),
                -np.sqrt(15.0 / (4.0 * np.pi)) * x * z,
                np.sqrt(15.0 / (16.0 * np.pi)) * (x**2 - y**2),
            ]
        )

        basis = compute_sh_basis(vertices, sh_order=2)

        np.testing.assert_allclose(basis, expected, rtol=1e-12, atol=1e-12)

    def test_order_two_m2_has_expected_directional_lobes(self):
        """The positive m=2 component should distinguish X and Y directions."""
        directions = np.array(
            [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        coefficients = np.zeros(6)
        coefficients[5] = 1.0

        amplitudes = compute_sh_basis(directions, 2) @ coefficients

        assert amplitudes[0] == pytest.approx(amplitudes[1])
        assert amplitudes[2] == pytest.approx(amplitudes[3])
        assert amplitudes[0] > amplitudes[4] > amplitudes[2]

    def test_mrtrix3_alias_matches_tournier07(self):
        """The explicit MRtrix3 name should select the Tournier07 basis."""
        vertices = generate_symmetric_sphere(subdivisions=1).vertices

        tournier = compute_sh_basis(vertices, 4, basis_type="tournier07")
        mrtrix3 = compute_sh_basis(vertices, 4, basis_type="mrtrix3")

        np.testing.assert_array_equal(mrtrix3, tournier)

    def test_descoteaux_order_two_signed_orders(self):
        vertices = np.array([[1., 2., 3.], [-3., 1., 2.]])
        tournier = compute_sh_basis(vertices, 2)
        expected = tournier[:, [0, 5, 4, 3, 2, 1]].copy()
        expected[:, 2] *= -1
        np.testing.assert_allclose(compute_sh_basis(vertices, 2, "descoteaux07"), expected)

    @pytest.mark.parametrize("basis_type", ["legacy", "unknown"])
    def test_unsupported_basis_is_rejected(self, basis_type):
        """Unsupported conventions must not silently use Tournier07."""
        with pytest.raises(ValueError, match="Unsupported SH basis"):
            compute_sh_basis(np.array([[0.0, 0.0, 1.0]]), 2, basis_type)

    @pytest.mark.parametrize("sh_order", [-2, 1, 3, 2.5])
    def test_invalid_symmetric_order_is_rejected(self, sh_order):
        """The symmetric basis accepts only non-negative even orders."""
        with pytest.raises(ValueError, match="non-negative even integer"):
            compute_sh_basis(np.array([[0.0, 0.0, 1.0]]), sh_order)


class TestCalculateShOrder:
    """Tests for the calculate_sh_order function."""

    def test_order_0(self):
        """1 coefficient -> order 0."""
        assert calculate_sh_order(1) == 0

    def test_order_2(self):
        """6 coefficients -> order 2."""
        assert calculate_sh_order(6) == 2

    def test_order_4(self):
        """15 coefficients -> order 4."""
        assert calculate_sh_order(15) == 4

    def test_order_6(self):
        """28 coefficients -> order 6."""
        assert calculate_sh_order(28) == 6

    def test_order_8(self):
        """45 coefficients -> order 8."""
        assert calculate_sh_order(45) == 8

    @pytest.mark.parametrize("n_coeffs", [0, 2, 3, 5, 10, 16, -1, 6.5])
    def test_invalid_coefficient_count(self, n_coeffs):
        """Unsupported coefficient counts should be rejected."""
        with pytest.raises(ValueError):
            calculate_sh_order(n_coeffs)


class TestCreateTunnelMask:
    """Tests for the create_tunnel_mask function."""

    def test_output_shape(self, sample_streamlines, sample_affine, sample_volume_shape):
        """Mask should match volume shape."""
        mask = create_tunnel_mask(
            sample_streamlines, sample_affine, sample_volume_shape
        )

        assert mask.shape == sample_volume_shape

    def test_output_dtype(self, sample_streamlines, sample_affine, sample_volume_shape):
        """Mask should be boolean."""
        mask = create_tunnel_mask(
            sample_streamlines, sample_affine, sample_volume_shape
        )

        assert mask.dtype == bool

    def test_mask_contains_true(
        self, sample_streamlines, sample_affine, sample_volume_shape
    ):
        """Mask should contain True values where streamlines pass."""
        mask = create_tunnel_mask(
            sample_streamlines, sample_affine, sample_volume_shape
        )

        assert np.any(mask)

    def test_dilation_expands_mask(self, sample_affine):
        """Higher dilation should expand the mask."""
        # Create a simple streamline through the center
        streamlines = ArraySequence([np.array([[32, 32, 32]], dtype=np.float32)])
        volume_shape = (64, 64, 64)

        mask_small = create_tunnel_mask(
            streamlines, sample_affine, volume_shape, dilation_iter=0
        )
        mask_large = create_tunnel_mask(
            streamlines, sample_affine, volume_shape, dilation_iter=3
        )

        assert np.sum(mask_large) > np.sum(mask_small)

    def test_no_dilation(self, sample_affine):
        """Zero dilation should mark only occupied voxels."""
        streamlines = ArraySequence([np.array([[10, 10, 10]], dtype=np.float32)])
        volume_shape = (64, 64, 64)

        mask = create_tunnel_mask(
            streamlines, sample_affine, volume_shape, dilation_iter=0
        )

        # Should have exactly one voxel marked
        assert np.sum(mask) == 1
        assert mask[10, 10, 10]

    def test_out_of_bounds_streamlines(self, sample_affine):
        """Streamlines outside volume should be ignored."""
        streamlines = ArraySequence([np.array([[-100, -100, -100]], dtype=np.float32)])
        volume_shape = (64, 64, 64)

        mask = create_tunnel_mask(
            streamlines, sample_affine, volume_shape, dilation_iter=0
        )

        # No voxels should be marked
        assert np.sum(mask) == 0

    def test_scaled_affine(self, sample_affine_scaled):
        """Mask should work with non-identity affine."""
        # With 2mm voxels, world coord (4,4,4) -> voxel (2,2,2)
        streamlines = ArraySequence([np.array([[4.0, 4.0, 4.0]], dtype=np.float32)])
        volume_shape = (10, 10, 10)

        mask = create_tunnel_mask(
            streamlines, sample_affine_scaled, volume_shape, dilation_iter=0
        )

        assert mask[2, 2, 2]
