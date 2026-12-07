import numpy as np
import pytest
from astropy.table import Table
from crowstacks.io import load_cartesian_catalog, load_sky_catalog


def test_load_sky_catalog(tmp_path):
    path = tmp_path / "catalog.fits"
    Table({"RA": [10.0, 20.0], "DEC": [-5.0, 5.0], "Z": [0.1, 0.2]}).write(path)

    ra, dec, extras = load_sky_catalog(str(path), extra_cols=["Z"])

    np.testing.assert_allclose(ra, [10.0, 20.0])
    np.testing.assert_allclose(dec, [-5.0, 5.0])
    np.testing.assert_allclose(extras["Z"], [0.1, 0.2])
