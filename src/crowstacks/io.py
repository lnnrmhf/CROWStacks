import numpy as np
from astropy.table import Table


def load_sky_catalog(
    path: str,
    ra_col: str = "RA",
    dec_col: str = "DEC",
    extra_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray] | None]:
    """Load a galaxy catalog with sky coordinates from a FITS file.

    Reads a FITS table and returns sky positions as numpy arrays.
    Additional columns (e.g. redshift, velocity, mass) can be requested
    by name and are returned in a dictionary.

    Args:
        path: Path to the FITS file.
        ra_col: Name of the right ascension column. Must be in degrees. Defaults to ``"RA"``.
        dec_col: Name of the declination column. Must be in degrees. Defaults to ``"DEC"``.
        extra_cols: Names of additional columns to return, e.g. ``["Z", "MASS"]``. Column names must match exactly. Defaults to None.

    Returns:
        tuple: A tuple ``(ra, dec, extras)`` where

            - **ra** (*np.ndarray, shape (N,)*) -- Right ascension in degrees.
            - **dec** (*np.ndarray, shape (N,)*) -- Declination in degrees.
            - **extras** (*dict*) -- Dictionary of additional columns keyed by column name. Empty if ``extra_cols`` is None.

    Raises:
        ValueError: If ``ra_col``, ``dec_col``, or any column in ``extra_cols`` is not found in the file.
            The error message lists all available column names.

    Examples:
        Create a small example catalog:

        >>> import os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "catalog.fits")
        >>> Table(
        ...     {"RA": [10.0, 20.0], "DEC": [-5.0, 5.0], "Z": [0.1, 0.2]}
        ... ).write(path)

        Load positions only:

        >>> ra, dec, _ = load_sky_catalog(path)
        >>> ra.tolist()
        [10.0, 20.0]

        Load positions and redshift:

        >>> ra, dec, extras = load_sky_catalog(
        ...     path,
        ...     ra_col="RA",
        ...     dec_col="DEC",
        ...     extra_cols=["Z"]
        ... )
        >>> extras["Z"].tolist()
        [0.1, 0.2]
    """

    table = Table.read(path)
    for col in [ra_col, dec_col]:
        if col not in table.colnames:
            raise ValueError(
                f"Column '{col}' not found. Available columns: {table.colnames}"
            )

    ra = np.asarray(table[ra_col])
    dec = np.asarray(table[dec_col])

    extras = {}
    for col in extra_cols or []:
        if col not in table.colnames:
            raise ValueError(
                f"Column '{col}' not found. Available columns: {table.colnames}"
            )
        extras[col] = np.asarray(table[col])

    return ra, dec, extras


def load_cartesian_catalog(
    path: str, pos_key: str = "pos", extra_keys: list[str] | None = None
) -> tuple[np.ndarray, dict[str, np.ndarray] | None]:
    """Load a galaxy catalog with Cartesian positions from an npz file.

    Reads an npz file and returns galaxy positions as a numpy
    array of shape (N, 3). Positions are assumed to be comoving
    coordinates in units of Mpc/h. Additional arrays (e.g. velocities,
    masses) can be requested by key and are returned in a dictionary.

    Args:
        path: Path to the npz file.
        pos_key: Key for the position array in the npz file. The array must have shape (N, 3). Defaults to ``"pos"``.
        extra_keys: Keys of additional arrays to return, e.g. ``["vel", "mass"]``. Keys must match exactly. Defaults to None.

    Returns:
        tuple: A tuple ``(pos, extras)`` where

            - **pos** (*np.ndarray, shape (N, 3)*) -- Comoving Cartesian positions in Mpc/h.
            - **extras** (*dict*) -- Dictionary of additional arrays keyed by their npz key. Empty if ``extra_keys`` is None.

    Raises:
        KeyError: If ``pos_key`` or any key in ``extra_keys`` is not found in the npz file. The error message lists all available keys.
        ValueError: If the position array does not have shape (N, 3).

    Examples:
        Create a small example catalog:

        >>> import os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "catalog.npz")
        >>> np.savez(
        ...     path,
        ...     pos=np.zeros((2, 3)),
        ...     pos_g=np.ones((2, 3)),
        ...     v_los=np.array([100.0, -50.0]),
        ... )

        Load positions only:

        >>> pos, _ = load_cartesian_catalog(path)
        >>> pos.shape
        (2, 3)

        Load positions and line-of-sight velocities:

        >>> pos, extras = load_cartesian_catalog(
        ...     path,
        ...     pos_key="pos_g",
        ...     extra_keys=["v_los"]
        ... )
        >>> extras["v_los"]
        array([100., -50.])
    """

    data = np.load(path)

    if pos_key not in data:
        raise KeyError(
            f"Key '{pos_key}' not found in npz file. Available keys: {list(data.keys())}"
        )

    pos = data[pos_key]
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"Expected pos array of shape (N, 3), got {pos.shape}.")

    extras = {}
    for key in extra_keys or []:
        if key not in data:
            raise KeyError(
                f"Key '{key}' not found in npz file. "
                f"Available keys: {list(data.keys())}"
            )
        extras[key] = data[key]

    return pos, extras
