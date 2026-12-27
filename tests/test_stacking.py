import numpy as np
import pytest
from astropy.wcs import WCS

from crowstacks.stacking import (
    _cutout_2d,
    _cutout_3d,
    cap_filter_2d,
    cap_filter_3d,
    jackknife_profile_2d,
    jackknife_profile_3d,
    radial_profile_2d,
    radial_profile_3d,
    stack_2d,
    stack_3d,
)


def test_cutout_2d_returns_correct_shape():
    field = np.random.randn(32, 32)
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [5, 5]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [0.5 / 60, 0.5 / 60]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    ra = np.array([0.01, 0.02])
    dec = np.array([0.0, 0.01])

    patches = _cutout_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0)
    np.testing.assert_equal(patches.shape, (2, 5, 5))


def test_cutout_2d_out_of_bounds_galaxies_warns():
    field = np.random.randn(32, 32)
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [5, 5]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [0.5 / 60, 0.5 / 60]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    ra = np.array([0.1, 10.0])
    dec = np.array([0.01, 5.0])

    with pytest.warns(UserWarning, match="outside the map"):
        patches = _cutout_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0)

    assert len(patches) == 1


def test_cutout_2d_returns_correct_values():
    field = np.zeros((64, 64))
    field[32, 32] = 99.0

    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [33, 33]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [0.5 / 60, 0.5 / 60]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    ra = np.array([0.0])
    dec = np.array([0.0])

    patches = _cutout_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0)
    S = patches.shape[1]
    np.testing.assert_equal(patches[0, S // 2, S // 2], 99.0)


def test_cutout_2d_padding_with_correct_values():
    field = np.ones((32, 32))

    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [2, 2]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [0.5 / 60, 0.5 / 60]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    ra = np.array([0.0])
    dec = np.array([0.0])

    patches = _cutout_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0, pad_value=0.0)
    S = patches.shape[1]
    assert patches[0, 0, 0] == 0.0
    assert patches[0, S // 2, S // 2] == 1.0


def test_cutout_3d_returns_correct_shape():
    field = np.random.randn(32, 32, 32)
    pos = np.array([[10.0, 20.0, 30.0], [50.0, 60.0, 70.0]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    patches = _cutout_3d(field, pos, dx, cutout_size_mpch=10.0)
    np.testing.assert_equal(patches.shape, (2, 5, 5, 5))


def test_cutout_3d_returns_correct_values():
    field = np.zeros((64, 64, 64))
    field[16, 16, 16] = 99.0
    pos = np.array([[32, 32, 32]])
    boxsize = 128.0
    dx = boxsize / field.shape[0]

    patches = _cutout_3d(field, pos, dx, cutout_size_mpch=10.0)
    S = patches.shape[1]
    np.testing.assert_equal(patches[0, S // 2, S // 2, S // 2], 99.0)


def test_stack_2d_wrong_field_shape_raises():
    field = np.zeros((32, 32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0])
    dec = np.array([0.0])

    with pytest.raises(ValueError, match="field"):
        stack_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0)


def test_stack_2d_wrong_wcs_raises():
    field = np.zeros((32, 32))
    wcs = "wcs"

    ra = np.array([0.0])
    dec = np.array([0.0])

    with pytest.raises(TypeError, match="WCS"):
        stack_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0)


def test_stack_2d_wrong_ra_dimension_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([[0.0, 1.0]])
    dec = np.array([0.0])

    with pytest.raises(ValueError, match="RA array of shape"):
        stack_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0)


def test_stack_2d_wrong_dec_dimension_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0])
    dec = np.array([[0.0, 2.0]])

    with pytest.raises(ValueError, match="DEC array of shape"):
        stack_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0)


def test_stack_2d_ra_dec_mismatch_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0, 1.0])
    dec = np.array([0.0])

    with pytest.raises(ValueError, match="match DEC length"):
        stack_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0)


def test_stack_2d_wrong_cutout_size_arcmin_type_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0])
    dec = np.array([0.0])

    with pytest.raises(TypeError, match="cutout size"):
        stack_2d(field, wcs, ra, dec, cutout_size_arcmin="1.0")


def test_stack_2d_wrong_pad_value_type_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0])
    dec = np.array([0.0])

    with pytest.raises(ValueError, match="pad value"):
        stack_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0, pad_value="1")


def test_stack_2d_wrong_weights_length_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0])
    dec = np.array([0.0])

    weights = np.array([1.0, 1.0, 0.0])

    with pytest.raises(ValueError, match="Weights length"):
        stack_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0, weights=weights)


def test_stack_2d_unweighted_returns_correct_values():
    field = np.zeros((64, 64))
    field[32, 32] = 99.0

    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [33, 33]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [0.5 / 60, 0.5 / 60]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    ra = np.array([0.0])
    dec = np.array([0.0])

    stack = stack_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0)
    S = stack.shape[0]
    np.testing.assert_equal(stack[S // 2, S // 2], 99.0)
    np.testing.assert_equal(np.sum(stack), 99.0)


def test_stack_2d_weighted_returns_correct_values():
    field = np.zeros((64, 64))
    field[16, 16] = 10.0
    field[32, 32] = 99.0

    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [32, 32]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [0.5 / 60, 0.5 / 60]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    ra1, dec1 = wcs.pixel_to_world_values(16, 16)
    ra2, dec2 = wcs.pixel_to_world_values(32, 32)

    ra = np.array([ra1, ra2])
    dec = np.array([dec1, dec2])
    weights1 = np.array([1.0, 0.0])
    weights2 = np.array([0.0, 1.0])

    stack1 = stack_2d(
        field, wcs, ra, dec, cutout_size_arcmin=2.0, pad_value=None, weights=weights1
    )
    stack2 = stack_2d(
        field, wcs, ra, dec, cutout_size_arcmin=2.0, pad_value=None, weights=weights2
    )
    S = stack1.shape[0]
    np.testing.assert_equal(stack1[S // 2, S // 2], 10.0)
    np.testing.assert_equal(np.sum(stack1), 10.0)
    np.testing.assert_equal(stack2[S // 2, S // 2], 99.0)
    np.testing.assert_equal(np.sum(stack2), 99.0)


def test_stack_3d_wrong_field_shape_raises():
    field = np.zeros((32, 32))
    pos = np.array([[32, 32, 32]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    with pytest.raises(ValueError, match="field"):
        stack_3d(field, pos, dx, cutout_size_mpch=10.0)


def test_stack_3d_wrong_pos_shape_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([[32, 32]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    with pytest.raises(ValueError, match="pos"):
        stack_3d(field, pos, dx, cutout_size_mpch=10.0)


def test_stack_3d_wrong_pos_dimension_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([32, 32, 32])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    with pytest.raises(ValueError, match="pos"):
        stack_3d(field, pos, dx, cutout_size_mpch=10.0)


def test_stack_3d_wrong_dx_type_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([[32, 32, 32]])
    dx = "resolution"

    with pytest.raises(TypeError, match="voxel resolution"):
        stack_3d(field, pos, dx, cutout_size_mpch=2.0)


def test_stack_3d_wrong_cutout_size_arcmin_type_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([[32, 32, 32]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    with pytest.raises(TypeError, match="cutout size"):
        stack_3d(field, pos, dx, cutout_size_mpch="arcmin")


def test_stack_3d_wrong_weights_length_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([[32, 32, 32]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    weights = np.array([1.0, 0.0, 1.0])

    with pytest.raises(ValueError, match="Weights length"):
        stack_3d(field, pos, dx, cutout_size_mpch=2.0, weights=weights)


def test_stack_3d_unweighted_returns_correct_values():
    field = np.zeros((64, 64, 64))
    field[32, 32, 32] = 99.0
    pos = np.array([[32, 32, 32]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    stack = stack_3d(field, pos, dx, cutout_size_mpch=10.0)
    S = stack.shape[0]
    np.testing.assert_equal(stack[S // 2, S // 2, S // 2], 99.0)
    np.testing.assert_equal(np.sum(stack), 99.0)


def test_stack_3d_weighted_returns_correct_values():
    field = np.zeros((64, 64, 64))
    field[8, 8, 8] = 10.0
    field[16, 16, 16] = 99.0
    pos = np.array([[16, 16, 16], [32, 32, 32]])
    boxsize = 128.0
    dx = boxsize / field.shape[0]

    weights1 = np.array([1.0, 0.0])
    weights2 = np.array([0.0, 1.0])

    stack1 = stack_3d(field, pos, dx, cutout_size_mpch=10.0, weights=weights1)
    stack2 = stack_3d(field, pos, dx, cutout_size_mpch=10.0, weights=weights2)
    S = stack1.shape[0]
    np.testing.assert_equal(stack1[S // 2, S // 2, S // 2], 10.0)
    np.testing.assert_equal(np.sum(stack1), 10.0)
    np.testing.assert_equal(stack2[S // 2, S // 2, S // 2], 99.0)
    np.testing.assert_equal(np.sum(stack2), 99.0)


def test_cap_filter_2d_wrong_stack_shape_raises():
    stack = np.zeros((32, 32, 32))

    with pytest.raises(ValueError, match="field"):
        cap_filter_2d(stack, R=10.0, dx=2.0)


def test_cap_filter_2d_wrong_r_type_raises():
    stack = np.ones((32, 32))

    with pytest.raises(TypeError, match="R"):
        cap_filter_2d(stack, R="10.", dx=2.0)


def test_cap_filter_2d_wrong_dx_type_raises():
    stack = np.ones((32, 32))

    with pytest.raises(TypeError, match="voxel resolution"):
        cap_filter_2d(stack, R=10.0, dx="2.0")


def test_cap_filter_2d_constant_field_returns_zero():
    stack = np.ones((32, 32))

    result = cap_filter_2d(stack, R=10.0, dx=2.0)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)


def test_cap_filter_2d_point_source_returns_correct_sign():
    stack = np.zeros((32, 32))
    stack[16, 16] = 10.0

    result = cap_filter_2d(stack, R=4.0, dx=0.4)
    assert result > 0


def test_cap_filter_3d_wrong_stack_shape_raises():
    stack = np.zeros((32, 32))

    with pytest.raises(ValueError, match="field"):
        cap_filter_3d(stack, R=10.0, dx=2.0)


def test_cap_filter_3d_wrong_r_type_raises():
    stack = np.ones((32, 32, 32))

    with pytest.raises(TypeError, match="R"):
        cap_filter_3d(stack, R="10.0", dx=2.0)


def test_cap_filter_3d_wrong_dx_type_raises():
    stack = np.ones((32, 32, 32))

    with pytest.raises(TypeError, match="voxel resolution"):
        cap_filter_3d(stack, R=10.0, dx="2.0")


def test_cap_filter_3d_constant_field_returns_zero():
    stack = np.ones((32, 32, 32))

    result = cap_filter_3d(stack, R=10.0, dx=2.0)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)


def test_radial_profile_2d_wrong_stack_shape_raises():
    stack = np.zeros((32, 32, 32))
    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="field"):
        radial_profile_2d(stack, radii, dx=2.0)


def test_radial_profile_2d_wrong_radii_dimension_raises():
    stack = np.zeros((32, 32))
    radii = np.array([[10.0], [11.0]])

    with pytest.raises(ValueError, match="radii"):
        radial_profile_2d(stack, radii=radii, dx=2.0)


def test_radial_profile_2d_wrong_dx_type_raises():
    stack = np.zeros((32, 32))
    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(TypeError, match="voxel resolution"):
        radial_profile_2d(stack, radii=radii, dx="2.0")


def test_radial_profile_2d_returns_correct_length():
    stack = np.zeros((32, 32))
    radii = np.arange(4.0, 10.0, 1.0)

    profile = radial_profile_2d(stack, radii, dx=2.0)
    assert len(profile) == len(radii)


def test_radial_profile_2d_constant_field_returns_zero():
    stack = np.ones((32, 32))
    radii = np.arange(4.0, 10.0, 1.0)

    profile = radial_profile_2d(stack, radii, dx=2.0)
    np.testing.assert_allclose(profile, 0.0, atol=1e-10)


def test_radial_profile_2d_positive_for_point_source():
    stack = np.zeros((32, 32))
    S = stack.shape[0]
    stack[S // 2, S // 2] = 1.0
    radii = np.arange(4.0, 10.0, 1.0)

    profile = radial_profile_2d(stack, radii, dx=1.0)
    assert np.all(profile >= 0)
    assert np.all(np.diff(profile) <= 0)


def test_radial_profile_3d_wrong_stack_shape_raises():
    stack = np.zeros((32, 32))
    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="field"):
        radial_profile_3d(stack, radii, dx=2.0)


def test_radial_profile_3d_wrong_radii_dimension_raises():
    stack = np.zeros((32, 32, 32))
    radii = np.array([[10.0], [11.0]])

    with pytest.raises(ValueError, match="radii"):
        radial_profile_3d(stack, radii=radii, dx=2.0)


def test_radial_profile_3d_wrong_dx_type_raises():
    stack = np.zeros((32, 32, 32))
    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(TypeError, match="voxel resolution"):
        radial_profile_3d(stack, radii=radii, dx="2.0")


def test_radial_profile_3d_returns_correct_length():
    stack = np.zeros((32, 32, 32))
    radii = np.arange(4.0, 10.0, 1.0)

    profile = radial_profile_3d(stack, radii, dx=2.0)
    assert len(profile) == len(radii)


def test_radial_profile_3d_constant_field_returns_zero():
    stack = np.ones((32, 32, 32))
    radii = np.arange(4.0, 10.0, 1.0)

    profile = radial_profile_3d(stack, radii, dx=2.0)
    np.testing.assert_allclose(profile, 0.0, atol=1e-10)


def test_radial_profile_3d_positive_for_point_source():
    stack = np.zeros((32, 32, 32))
    S = stack.shape[0]
    stack[S // 2, S // 2, S // 2] = 1.0
    radii = np.arange(4.0, 10.0, 1.0)

    profile = radial_profile_3d(stack, radii, dx=1.0)
    assert np.all(profile >= 0)
    assert np.all(np.diff(profile) <= 0)


def test_jackknife_profile_2d_wrong_field_shape_raises():
    field = np.zeros((32, 32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0])
    dec = np.array([0.0])

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="field"):
        jackknife_profile_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0, radii=radii)


def test_jackknife_profile_2d_wrong_wcs_raises():
    field = np.zeros((32, 32))
    wcs = "WCS(naxis=2)"

    ra = np.array([0.0])
    dec = np.array([0.0])

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(TypeError, match="WCS object"):
        jackknife_profile_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0, radii=radii)


def test_jackknife_profile_2d_wrong_ra_dimension_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([[0.0, 1.0]])
    dec = np.array([0.0])

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="RA array of shape"):
        jackknife_profile_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0, radii=radii)


def test_jackknife_profile_2d_wrong_dec_dimension_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0])
    dec = np.array([[0.0, 2.0]])

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="DEC array of shape"):
        jackknife_profile_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0, radii=radii)


def test_jackknife_profile_2d_ra_dec_mismatch_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0, 1.0])
    dec = np.array([0.0])

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="match DEC length"):
        jackknife_profile_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0, radii=radii)


def test_jackknife_profile_2d_too_few_galaxies_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0])
    dec = np.array([0.0])

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="at least njack"):
        jackknife_profile_2d(
            field, wcs, ra, dec, cutout_size_arcmin=1.0, radii=radii, njack=50
        )


def test_jackknife_profile_2d_wrong_cutout_size_arcmin_type_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0, 0.5, 0.1])
    dec = np.array([0.0, 0.3, 0.7])

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(TypeError, match="cutout size"):
        jackknife_profile_2d(field, wcs, ra, dec, cutout_size_arcmin="1.0", radii=radii)


def test_jackknife_profile_2d_wrong_radii_dimension_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0, 0.5, 0.1])
    dec = np.array([0.0, 0.3, 0.7])

    radii = np.array([[10.0], [11.0]])

    with pytest.raises(ValueError, match="radii array"):
        jackknife_profile_2d(field, wcs, ra, dec, cutout_size_arcmin=2.0, radii=radii)


def test_jackknife_profile_2d_wrong_njack_type_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0, 0.5, 0.1])
    dec = np.array([0.0, 0.3, 0.7])

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(TypeError, match="jackknife resamples"):
        jackknife_profile_2d(
            field, wcs, ra, dec, cutout_size_arcmin=2.0, radii=radii, njack=0.5
        )


def test_jackknife_profile_2d_wrong_pad_value_type_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0, 0.5, 0.1])
    dec = np.array([0.0, 0.3, 0.7])

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="pad value"):
        jackknife_profile_2d(
            field,
            wcs,
            ra,
            dec,
            cutout_size_arcmin=2.0,
            radii=radii,
            pad_value="1.0",
            njack=1,
        )


def test_jackknife_profile_2d_wrong_weights_length_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0, 0.5, 0.1])
    dec = np.array([0.0, 0.3, 0.7])

    radii = np.arange(4.0, 10.0, 1.0)
    weights = np.array([1.0, 1.0])

    with pytest.raises(ValueError, match="Weights length"):
        jackknife_profile_2d(
            field,
            wcs,
            ra,
            dec,
            cutout_size_arcmin=2.0,
            radii=radii,
            weights=weights,
            njack=1,
        )


def test_jackknife_profile_2d_wrong_seed_type_raises():
    field = np.zeros((32, 32))
    wcs = WCS(naxis=2)

    ra = np.array([0.0, 0.5, 0.1])
    dec = np.array([0.0, 0.3, 0.7])

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="seed"):
        jackknife_profile_2d(
            field, wcs, ra, dec, cutout_size_arcmin=2.0, radii=radii, njack=1, seed=0.1
        )


def test_jackknife_profile_2d_returns_correct_length():
    field = np.random.randn(32, 32)
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [5, 5]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [0.5 / 60, 0.5 / 60]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    ra = np.array([0.0, 0.001, -0.001])
    dec = np.array([0.0, 0.001, -0.001])

    radii = np.arange(4.0, 10.0, 1.0)

    profile, errors = jackknife_profile_2d(
        field, wcs, ra, dec, cutout_size_arcmin=2.0, radii=radii, njack=2
    )
    assert profile.shape == radii.shape
    assert errors.shape == radii.shape


def test_jackknife_profile_2d_returns_positive_errors():
    field = np.random.randn(32, 32)
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [5, 5]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [0.5 / 60, 0.5 / 60]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    ra = np.array([0.0, 0.001, -0.001])
    dec = np.array([0.0, 0.001, -0.001])

    radii = np.arange(0.5, 2.0, 0.5)

    _profile, errors = jackknife_profile_2d(
        field, wcs, ra, dec, cutout_size_arcmin=4.0, radii=radii, njack=2
    )
    assert np.all(errors >= 0)


def test_jackknife_profile_2d_constant_field_returns_zero():
    field = np.ones((32, 32))
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [5, 5]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [0.5 / 60, 0.5 / 60]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    ra = np.array([0.0, 0.001, -0.001])
    dec = np.array([0.0, 0.001, -0.001])

    radii = np.arange(0.5, 2.0, 0.5)

    profile, errors = jackknife_profile_2d(
        field, wcs, ra, dec, cutout_size_arcmin=4.0, radii=radii, njack=2
    )
    np.testing.assert_allclose(profile, 0.0, atol=1e-10)
    np.testing.assert_allclose(errors, 0.0, atol=1e-10)


def test_jackknife_profile_2d_reproducible_with_seed():
    field = np.random.randn(32, 32)
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [5, 5]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [0.5 / 60, 0.5 / 60]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    ra = np.array([0.0, 0.001, -0.001])
    dec = np.array([0.0, 0.001, -0.001])

    radii = np.arange(4.0, 10.0, 1.0)

    profile1, errors1 = jackknife_profile_2d(
        field, wcs, ra, dec, cutout_size_arcmin=2.0, radii=radii, njack=2, seed=42
    )
    profile2, errors2 = jackknife_profile_2d(
        field, wcs, ra, dec, cutout_size_arcmin=2.0, radii=radii, njack=2, seed=42
    )
    np.testing.assert_array_equal(profile1, profile2)
    np.testing.assert_array_equal(errors1, errors2)


def test_jackknife_profile_3d_wrong_field_shape_raises():
    field = np.zeros((32, 32))
    pos = np.array([[16, 16, 16]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="field"):
        jackknife_profile_3d(field, pos, dx, cutout_size_mpch=5.0, radii=radii)


def test_jackknife_profile_3d_wrong_pos_shape_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([[16, 16]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="pos array"):
        jackknife_profile_3d(field, pos, dx, cutout_size_mpch=5.0, radii=radii)


def test_jackknife_profile_3d_wrong_pos_dimension_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([16, 16, 16])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="pos array"):
        jackknife_profile_3d(field, pos, dx, cutout_size_mpch=5.0, radii=radii)


def test_jackknife_profile_3d_too_few_galaxies_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([[16, 16, 16]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="at least njack"):
        jackknife_profile_3d(
            field, pos, dx, cutout_size_mpch=5.0, radii=radii, njack=50
        )


def test_jackknife_profile_3d_wrong_dx_type_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([[16, 16, 16]])

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(TypeError, match="voxel resolution"):
        jackknife_profile_3d(field, pos, dx="1.0", cutout_size_mpch=5.0, radii=radii)


def test_jackknife_profile_3d_wrong_cutout_size_arcmin_type_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([[16, 16, 16]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(TypeError, match="cutout size"):
        jackknife_profile_3d(field, pos, dx, cutout_size_mpch="5.0", radii=radii)


def test_jackknife_profile_3d_wrong_radii_dimension_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([[16, 16, 16]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    radii = np.array([[10.0], [11.0]])

    with pytest.raises(ValueError, match="radii"):
        jackknife_profile_3d(field, pos, dx, cutout_size_mpch=5.0, radii=radii)


def test_jackknife_profile_3d_wrong_njack_type_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([[16, 16, 16]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(TypeError, match="jackknife resamples"):
        jackknife_profile_3d(
            field, pos, dx, cutout_size_mpch=5.0, radii=radii, njack=0.5
        )


def test_jackknife_profile_3d_wrong_weights_length_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([[16, 16, 16]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    radii = np.arange(4.0, 10.0, 1.0)
    weights = np.array([1.0, 1.0])

    with pytest.raises(ValueError, match="Weights length"):
        jackknife_profile_3d(
            field, pos, dx, cutout_size_mpch=5.0, radii=radii, weights=weights, njack=1
        )


def test_jackknife_profile_3d_wrong_seed_type_raises():
    field = np.zeros((32, 32, 32))
    pos = np.array([[16, 16, 16]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    radii = np.arange(4.0, 10.0, 1.0)

    with pytest.raises(ValueError, match="seed"):
        jackknife_profile_3d(
            field, pos, dx, cutout_size_mpch=5.0, radii=radii, njack=1, seed="100"
        )


def test_jackknife_profile_3d_returns_correct_length():
    field = np.zeros((32, 32, 32))
    pos = np.array([[8, 10, 1], [16, 16, 16], [25, 19, 30]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    radii = np.arange(4.0, 10.0, 1.0)

    profile, errors = jackknife_profile_3d(
        field, pos, dx, cutout_size_mpch=5.0, radii=radii, njack=2
    )
    assert profile.shape == radii.shape
    assert errors.shape == radii.shape


def test_jackknife_profile_3d_returns_positive_errors():
    field = np.random.randn(32, 32, 32)
    pos = np.array([[8, 10, 1], [16, 16, 16], [25, 19, 30]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    radii = np.arange(4.0, 10.0, 1.0)

    _profile, errors = jackknife_profile_3d(
        field, pos, dx, cutout_size_mpch=20.0, radii=radii, njack=2
    )
    assert np.all(errors >= 0)


def test_jackknife_profile_3d_constant_field_returns_zero():
    field = np.ones((32, 32, 32))
    pos = np.array([[8, 10, 1], [16, 16, 16], [25, 19, 30]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    radii = np.arange(4.0, 10.0, 1.0)

    profile, errors = jackknife_profile_3d(
        field, pos, dx, cutout_size_mpch=20.0, radii=radii, njack=2
    )
    np.testing.assert_allclose(profile, 0.0, atol=1e-10)
    np.testing.assert_allclose(errors, 0.0, atol=1e-10)


def test_jackknife_profile_3d_reproducible_with_seed():
    field = np.random.randn(32, 32, 32)
    pos = np.array([[8, 10, 1], [16, 16, 16], [25, 19, 30]])
    boxsize = 64.0
    dx = boxsize / field.shape[0]

    radii = np.arange(4.0, 10.0, 1.0)

    profile1, errors1 = jackknife_profile_3d(
        field, pos, dx, cutout_size_mpch=5.0, radii=radii, njack=2, seed=42
    )
    profile2, errors2 = jackknife_profile_3d(
        field, pos, dx, cutout_size_mpch=5.0, radii=radii, njack=2, seed=42
    )
    np.testing.assert_array_equal(profile1, profile2)
    np.testing.assert_array_equal(errors1, errors2)
