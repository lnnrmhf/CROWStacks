import numpy as np
import pytest
from astropy.io.fits import HDUList, PrimaryHDU
from astropy.table import Table
from astropy.wcs import WCS

from crowstacks.io import (
    load_cartesian_catalog,
    load_map,
    load_sky_catalog,
    pixel_scale_arcmin,
)


def test_load_sky_catalog_returns_correct_values(tmp_path):
    path = tmp_path / "catalog.fits"
    Table({"RA": [10.0, 20.0], "DEC": [-5.0, 5.0], "Z": [0.1, 0.2]}).write(path)

    ra, dec, extras = load_sky_catalog(str(path), extra_cols=["Z"])

    np.testing.assert_allclose(ra, [10.0, 20.0])
    np.testing.assert_allclose(dec, [-5.0, 5.0])
    np.testing.assert_allclose(extras["Z"], [0.1, 0.2])


def test_load_sky_catalog_wrong_column_raises(tmp_path):
    path = tmp_path / "catalog.fits"
    Table({"RA": [10.0, 20.0], "DEC": [-5.0, 5.0], "Z": [0.1, 0.2]}).write(path)

    with pytest.raises(ValueError, match="'ra'"):
        load_sky_catalog(str(path), ra_col="ra")


def test_load_sky_catalog_missing_file_raises(tmp_path):
    path = tmp_path / "doesnotexist.fits"
    with pytest.raises(FileNotFoundError):
        load_sky_catalog(str(path))


def test_load_sky_catalog_no_extra_cols_returns_empty_dict(tmp_path):
    path = tmp_path / "catalog.fits"
    Table({"RA": [10.0, 20.0], "DEC": [-5.0, 5.0]}).write(path)

    _ra, _dec, extras = load_sky_catalog(str(path))

    np.testing.assert_equal(extras, {})


def test_load_sky_catalog_custom_column_names(tmp_path):
    path = tmp_path / "catalog.fits"
    Table({"a": [10.0, 20.0], "d": [-5.0, 5.0]}).write(path)

    ra, dec, _extras = load_sky_catalog(str(path), ra_col="a", dec_col="d")

    np.testing.assert_allclose(ra, [10.0, 20.0])
    np.testing.assert_allclose(dec, [-5.0, 5.0])


def test_load_cartesian_catalog_returns_correct_values(tmp_path):
    path = tmp_path / "catalog.npz"
    pos_expected = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    z_expected = np.array([0.1, 0.2])
    np.savez(path, pos=pos_expected, Z=z_expected)

    pos, extras = load_cartesian_catalog(path, pos_key="pos", extra_keys=["Z"])

    np.testing.assert_allclose(pos, pos_expected)
    np.testing.assert_allclose(extras["Z"], z_expected)


def test_load_cartesian_catalog_wrong_column_raises(tmp_path):
    path = tmp_path / "catalog.npz"
    pos_expected = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    z_expected = np.array([0.1, 0.2])
    np.savez(path, pos=pos_expected, Z=z_expected)

    with pytest.raises(ValueError, match="'POS'"):
        load_cartesian_catalog(str(path), pos_key="POS")


def test_load_cartesian_catalog_missing_file_raises(tmp_path):
    path = tmp_path / "doesnotexist.npz"
    with pytest.raises(FileNotFoundError):
        load_cartesian_catalog(str(path))


def test_load_cartesian_catalog_no_extra_cols_returns_empty_dict(tmp_path):
    path = tmp_path / "catalog.npz"
    pos_expected = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    np.savez(path, pos=pos_expected)

    _pos, extras = load_cartesian_catalog(path, pos_key="pos")

    np.testing.assert_equal(extras, {})


def test_load_cartesian_catalog_custom_column_names(tmp_path):
    path = tmp_path / "catalog.npz"
    pos_expected = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    z_expected = np.array([0.1, 0.2])
    np.savez(path, coords=pos_expected, redshift=z_expected)

    pos, extras = load_cartesian_catalog(
        str(path), pos_key="coords", extra_keys=["redshift"]
    )

    np.testing.assert_allclose(pos, pos_expected)
    np.testing.assert_allclose(extras["redshift"], z_expected)


def test_load_cartesian_catalog_wrong_n_cols_raises(tmp_path):
    path = tmp_path / "catalog.npz"
    pos_expected = np.array([[1.0, 2.0], [4.0, 5.0]])
    z_expected = np.array([0.1, 0.2])
    np.savez(path, pos=pos_expected, Z=z_expected)

    with pytest.raises(ValueError, match="shape"):
        load_cartesian_catalog(str(path))


def test_load_cartesian_catalog_1d_array_raises(tmp_path):
    path = tmp_path / "catalog.npz"
    pos_expected = np.array([1.0, 2.0, 3.0])
    z_expected = np.array([0.1, 0.2])
    np.savez(path, pos=pos_expected, Z=z_expected)

    with pytest.raises(ValueError, match="shape"):
        load_cartesian_catalog(str(path))


def test_load_map_returns_correct_values(tmp_path):
    path = tmp_path / "map.fits"

    data = np.ones((10, 10))

    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [5, 5]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [0.5 / 60, 0.5 / 60]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = wcs.to_header()

    HDUList([PrimaryHDU(data=data, header=header)]).writeto(path)

    map_out, wcs_out = load_map(str(path))

    np.testing.assert_allclose(map_out, data)
    assert isinstance(wcs_out, WCS)


def test_pixel_scale_arcmin():
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [5, 5]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [0.5 / 60, 0.5 / 60]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    pixel_scale = pixel_scale_arcmin(wcs)

    np.testing.assert_allclose(pixel_scale, 0.5)
