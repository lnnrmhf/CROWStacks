import numpy as np
import matplotlib.pyplot as plt
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.wcs import WCS
import warnings

def _cutout_2d(field, wcs, ra, dec, cutout_size_arcmin, pad_value=None):
    """Cutout a 2D patch of the map around galaxy positions.

    Reads the map data and galaxy positions and returns the patches as numpy arrays. 
    Additionally, the box size and cutout size has to be specified. The pad value is optional. 

    Args:
        field (np.ndarray, shape (Ng, Ng)): Field.
        wcs (astropy.wcs.WCS): WCS object describing the map's coordinate system.
        ra (np.ndarray, shape (N, )): Galaxy positions in RA.
        dec (np.ndarray, shape (N, )): Galaxy positions in DEC.
        cutout_size_arcmin (float): Size of the cutout around galaxy positions in arc,min.
        pad_value (float): Value used for padding the field. Default: None corresponds to 0.

    Raises:
        Warning: If galaxies fall outside the map and were skipped.
      

    Returns:
        np.ndarray: The patches around each galaxy. Shape (N, S, S).
    """

    pixel_scale_deg = proj_plane_pixel_scales(wcs)[0] 
    pixel_scale_arcmin = pixel_scale_deg * 60

    S = int(cutout_size_arcmin / pixel_scale_arcmin)
    if S % 2 == 0: 
        S += 1
    pad_width = S//2

    if pad_value is None:
        pad_value = np.mean(field)

    map_padded = np.pad(field, pad_width, mode="constant", constant_values=pad_value)

    x_pix, y_pix = wcs.world_to_pixel_values(ra, dec)

    ny, nx = field.shape
    in_bounds = (x_pix >= 0) & (x_pix < nx) & (y_pix >= 0) & (y_pix < ny)

    n_skipped = np.sum(~in_bounds)
    if n_skipped > 0:
        warnings.warn(f"{n_skipped} of {len(ra)} galaxies fall outside the map and were skipped.")

    x_pix = x_pix[in_bounds]
    y_pix = y_pix[in_bounds]

    x_idx = np.round(x_pix).astype(int) + pad_width
    y_idx = np.round(y_pix).astype(int) + pad_width

    patches = []
    for i in range(len(x_idx)):
        x_start, x_end = x_idx[i] - S//2, x_idx[i] + S//2 + 1
        y_start, y_end = y_idx[i] - S//2, y_idx[i] + S//2 + 1
        patch = map_padded[y_start:y_end, x_start:x_end]
        patches.append(patch)

    return np.array(patches)


def _cutout_3d(field, pos, dx, cutout_size_mpch):
    """Cutout a 3D patch of the map around galaxy positions.

    Reads the map data and galaxy positions and returns the patches as numpy arrays. 
    Additionally, the resolution of the voxel and the cutout size in Mpc/h has to be specified. 

    Args:
        field (np.ndarray, shape (Ng, Ng, Ng)): Field.
        pos (np.ndarray, shape (N, 3)): Galaxy positions in Mpc/h.
        dx (float): Resolution of the voxel in Mpc/h.
        cutout_size_mpch (float): Physical size of the cutout around galaxy positions in Mpc/h.

    Returns:
        np.ndarray: The patches around each galaxy. Shape (N, S, S, S).
    """
    
    Ng = field.shape[0]
    half = int(np.round(cutout_size_mpch / 2 / dx))

    patches = []
    for i in range(len(pos)):
        ix = int(np.round(pos[i, 0] / dx))
        iy = int(np.round(pos[i, 1] / dx))
        iz = int(np.round(pos[i, 2] / dx))

        ix_range = np.mod(np.arange(ix - half, ix + half + 1), Ng)
        iy_range = np.mod(np.arange(iy - half, iy + half + 1), Ng)
        iz_range = np.mod(np.arange(iz - half, iz + half + 1), Ng)

        patch = field[np.ix_(ix_range, iy_range, iz_range)]
        patches.append(patch)

    return np.array(patches)

def stack_2d(field, wcs, ra, dec, cutout_size_arcmin, pad_value = None, weights=None):
    """Stacks a 2D field around galaxy positions by extracting cubic patches and averaging them, optionally weighted.

    Reads the map data and galaxy positions and returns the stack as a numpy array. 
    Additionally, the box size and cutout size has to be specified. 
    Weights can optionally be specified. 

    Args:
        field (np.ndarray, shape (Ng, Ng)): Field.
        wcs (astropy.wcs.WCS): WCS object describing the map's coordinate system.
        ra (np.ndarray, shape (N, )): Galaxy positions in RA.
        dec (np.ndarray, shape (N, )): Galaxy positions in DEC.
        cutout_size_arcmin (float): Size of the cutout around galaxy positions in arxmin.
        pad_value (float): Value used for padding the field. Default: None corresponds to 0.
        weights (np.ndarray, shape (N, )): Weights, e.g. for kSZ this would be the line-of-sight velocity of each galaxy. 

    Raises: 
        ValueError: If the field does not have shape (Ng, Ng).
        ValueError: If wcs is not a WCS object.
        ValueError: If the ra and dec arrays do not have shape (N,).
        ValueError: If not every galaxy has a value for ra and dec. 
        ValueError: If cutout_size_arcmin is not an int or float.
        ValueError: If pad_value is not an int or float.
        ValueError: If the number of the weights does not match the number of galaxies. 


    Returns:
        np.ndarray: The mean of the patches. Shape (S, S).

    Examples:
    Unweighted stack of a random density field:

    >>> import numpy as np
    >>> map_data, wcs = load_map("cmb.fits")
    >>> ra, dec, _ = load_sky_catalog("catalog.fits")
    >>> stack = stack_2d(map_data, wcs, ra, dec, cutout_size_arcmin=10.0)


    Velocity-weighted stack for kSZ:

    >>> v_los = np.random.randn(100)
    >>> stack = stack_2d(field, wcs, ra, dec, cutout_size_arcmin=10.0, weights=v_los)
    """

    if field.ndim != 2: 
        raise ValueError(
            f"Expected field of shape (Ng, Ng), got {field.shape}."
            )

    if not isinstance(wcs, WCS): 
        raise ValueError(
            f"Expected WCS object, got {type(wcs)} "
        )

    if ra.ndim != 1: 
        raise ValueError(
            f"Expected RA array of shape (N,), got {ra.shape}."
            )

    if dec.ndim != 1: 
        raise ValueError(
            f"Expected DEC array of shape (N,), got {ra.shape}."
            )

    if len(ra) != len(dec):
        raise ValueError(
            f"RA length {len(ra)} does not match DEC length {len(dec)}."
        )

    if not isinstance(cutout_size_arcmin, (int, float)):
        raise ValueError(
            f"Expected cutout size of type int or float."
        )

    if pad_value is not None and not isinstance(pad_value, (int, float)):
        raise ValueError(
            f"Expected pad value of type int or float."
        )

    if weights is not None and len(weights) != len(ra):
        raise ValueError(
        f"Weights length {len(weights)} does not match number of galaxies {len(ra)}." )

    patches =_cutout_2d(field, wcs, ra, dec, cutout_size_arcmin, pad_value)

    if weights is not None:
        stack = np.average(patches, axis=0, weights=weights)
    else: 
        stack = np.mean(patches, axis=0)

    return stack 

def stack_3d(field, pos, dx, cutout_size_mpch, weights=None):
    """Stacks a 3D field around galaxy positions by extracting cubic patches and averaging them, optionally weighted.

    Reads the map data and galaxy positions and returns the stack as a numpy array. 
    Additionally, the box size and cutout size has to be specified. 
    Weights can optionally be specified. Patches use periodic boundary conditions. 

    Args:
        field (np.ndarray, shape (Ng, Ng, Ng)): Field.
        pos (np.ndarray, shape (N, 3)): Galaxy positions in Mpc/h.
        dx (float): Resolution of the voxel in pixel.
        cutout_size_mpch (float): Physical size of the cutout around galaxy positions in Mpc/h.
        weights (np.ndarray, shape (N, )): Weights, e.g. for kSZ this would be the line-of-sight velocity of each galaxy. 
   
     Raises: 
        ValueError: If the field does not have shape (Ng, Ng, Ng).
        ValueError: If the pos arrays do not have shape (N, 3). 
        ValueError: If the voxel resolution is not an int or float.
        ValueError: If cutout_size_mpch is not an int or float.
        ValueError: If the number of the weights does not match the number of galaxies. 
        
    Returns:
        np.ndarray: The mean of the patches. Shape (S, S, S).

    Examples:
    Unweighted stack of a random density field:

    >>> import numpy as np
    >>> field = np.random.randn(256, 256, 256)
    >>> pos = np.random.uniform(0, 500, size=(100, 3))
    >>> boxsize = 500.0
    >>> dx = boxsize/field.shape[0]
    >>> stack = stack_3d(field, pos, dx, cutout_size_mpch=50.0)
    >>> stack.shape
    (27, 27, 27)

    Velocity-weighted stack for kSZ:

    >>> v_los = np.random.randn(100)
    >>> stack = stack_3d(field, pos, dx, cutout_size_mpch=50.0, weights=v_los)
    """

    if field.ndim != 3: 
        raise ValueError(
            f"Expected field of shape (Ng, Ng, Ng), got {field.shape}."
            )

    if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"Expected pos array of shape (N, 3), got {pos.shape}.")


    if not isinstance(dx, (int, float)):
        raise ValueError(
            f"Expected voxel resolution of type int or float."
        )
    
    if not isinstance(cutout_size_mpch, (int, float)):
        raise ValueError(
            f"Expected cutout size of type int or float."
        )
    
    if weights is not None and len(weights) != len(pos):
        raise ValueError(
        f"Weights length {len(weights)} does not match number of galaxies {len(pos)}." )

    patches = _cutout_3d(field, pos, dx, cutout_size_mpch)

    if weights is not None:
        stack = np.average(patches, axis=0, weights=weights)
    else: 
        stack = np.mean(patches, axis=0)

    return stack 

def cap_filter_2d(stack, R, dx):
    """Applies a CAP filter on the stacked fields.

    Reads the stacked data and CAP aperture size and returns the stacked profile value. 
    Additionally, the resolution of the voxel has to be specified. 

    Args:
        stack (np.ndarray, shape (S, S, S)): Averaged of the stacked fields at galaxy positions.
        R (float): Aperature radius of the CAP filter in Mpc/h. 
        dx (float): Resolution of the voxel in Mpc/h.

    Raises:
    ValueError: If the stack does not have shape (S, S, S).
    ValueError: If R is not an int or float.
    ValueError: If dx is not an int or float.

    Returns:
        float: The CAP filter value ``(mean_inner - mean_outer) * dx**2``
        applied to the field projected along the line-of-sight (axis=2).
        Units are ``[field units] * (Mpc/h)^2``. 

    Note:
        The filter is applied on a discrete pixel grid. The compensating annulus
        has outer radius ``sqrt(2) * R``, chosen so that the continuous areas of
        the inner disk and annulus are equal. On a discrete grid this equality is
        approximate, so the filter uses the mean (rather than the sum) of pixel
        values in each region to ensure a constant field returns exactly zero
        regardless of pixelization.

        Results are unreliable when ``R`` is smaller than the pixel size ``dx``,
        since fewer than one pixel may fall in the inner disk or annulus. A
        warning is issued in this case.

    Examples:
    CAP profile of a random density field at R=1 Mpc/h:

    >>> import numpy as np
    >>> map_2d = np.random.randn(64, 64)
    >>> CAP_1Mpch = cap_filter_2d(map_2d, R=1.0, dx=1.95)


    """

    if stack.ndim != 2: 
        raise ValueError(
            f"Expected field of shape (S, S, S), got {stack.shape}."
        )
    
    if not isinstance(R, (int, float)):
        raise ValueError(
            f"Expected R of type int or float."
        )

    if not isinstance(dx, (int, float)):
        raise ValueError(
            f"Expected voxel resolution of type int or float."
        )

    if R < dx:
        warnings.warn(
            f"Aperture radius R={R} is smaller than the pixel size dx={dx}. "
            f"CAP filter results are unreliable at sub-pixel scales."
        )

    S = stack.shape[0]
    iy, ix = np.indices((S, S))
    center = S // 2
    dist = np.sqrt((ix - center)**2 + (iy - center)**2 )

    dist_physical = dist * dx
    inner = dist_physical <= R
    shell = (dist_physical > R) & (dist_physical <= R * 2**(1/2))

    return (np.mean(stack[inner]) - np.mean(stack[shell])) * dx**2


def cap_filter_3d(stack, R, dx):
    """Applies a CAP filter on the stacked fields.

    Reads the stacked data and CAP aperture size and returns the stacked profile value. 
    Additionally, the resolution of the voxel has to be specified. The profile is a projection along the line-of-sight. 

    Args:
        stack (np.ndarray, shape (S, S, S)): Averaged of the stacked fields at galaxy positions.
        R (float): Aperature radius of the CAP filter in Mpc/h. 
        dx (float): Resolution of the voxel in Mpc/h.

    Returns:
        float: The CAP filter value ``(mean_inner - mean_outer) * dx**2``
            applied to the field projected along the line-of-sight (axis=2).
            Units are ``[field units] * (Mpc/h)^2``.

    Note:
        The 3D field is projected along the line-of-sight axis (axis=2) by
        summation before the CAP filter is applied. The result is therefore
        a 2D CAP measurement of the projected field, consistent with the
        2D sky-plane estimator used in CMB stacking analyses.

        See ``cap_filter_2d`` for details on the discrete pixelization
        assumption and the valid radius range.

    Examples:
    CAP profile of a random density field at R=1 Mpc/h:

    >>> import numpy as np
    >>> field = np.random.randn(256, 256, 256)
    >>> pos = np.random.uniform(0, 500, size=(100, 3))
    >>> boxsize = 500.0
    >>> dx = boxsize/field.shape[0]
    >>> stack = stack_3d(field, pos, dx, cutout_size_mpch=50.0)
    >>> CAP_1Mpch = cap_filter_3d(stack, R=1.0, dx=dx)

    """

    if stack.ndim != 3: 
        raise ValueError(
            f"Expected field of shape (S, S, S), got {stack.shape}."
        )
    
    if not isinstance(R, (int, float)):
        raise ValueError(
            f"Expected R of type int or float."
        )

    if not isinstance(dx, (int, float)):
        raise ValueError(
            f"Expected voxel resolution of type int or float."
        )
    
    stack_2d = np.sum(stack, axis=2)
  
    return cap_filter_2d(stack_2d, R, dx)


def radial_profile_2d(stack, radii, dx):
    """Computes the radial profile of stacked 2d fields.

    Reads the stacked data and CAP aperture range and returns the stacked profile values. 
    Additionally, the resolution of the voxel has to be specified. 

    Args:
        stack (np.ndarray, shape (S, S)): Averaged of the stacked fields at galaxy positions.
        radii (np.ndarray, shape(N,)): Range of aperature radii of the CAP filter in Mpc/h. 
        dx (float): Resolution of the voxel in Mpc/h.

    Raises: 


    Returns:
        float: The values of the CAP profile at every radius. 

    Examples:
    CAP profile of a random density field at R=1 Mpc/h:

    >>> import numpy as np
    >>> map_2d = np.random.randn(64, 64)
    >>> radii = np.arange(0.5, 4, 0.5)
    >>> CAP_profile = radial_profile_2d(map_2d, radii=radii, dx=1.95)
    """
    if stack.ndim != 2:
        raise ValueError(
            f"Expected field of shape (S, S), got {stack.shape}."
        )

    
    if radii.ndim != 1: 
        raise ValueError(
            f"Expected radii array of shape (N,), got {radii.shape}."
            )

    if not isinstance(dx, (int, float)):
        raise ValueError(
            f"Expected voxel resolution of type int or float."
        )

    return np.array([cap_filter_2d(stack, R, dx) for R in radii])


def radial_profile_3d(stack, radii, dx):
    """Computes the radial profile of stacked 3d fields.

    Reads the stacked data and CAP aperture range and returns the stacked profile values. 
    Additionally, the resolution of the voxel has to be specified. 

    Args:
        stack (np.ndarray, shape (S, S, S)): Averaged of the stacked fields at galaxy positions.
        radii (np.ndarray, shape(N,)): Range of aperature radii of the CAP filter in Mpc/h. 
        dx (float): Resolution of the voxel in Mpc/h.

    Raises: 
        ValueError: If radii is not a numpy array.

    Returns:
        float: The values of the line-of-sight projected CAP profile at every radius. 

    Examples:
    CAP profile of a random density field at R=1 Mpc/h:

    >>> import numpy as np
    >>> field = np.random.randn(256, 256, 256)
    >>> pos = np.random.uniform(0, 500, size=(100, 3))
    >>> boxsize = 500.0
    >>> dx = boxsize/field.shape[0]
    >>> radii = np.arange(0.5, 4, 0.5)
    >>> stack = stack_3d(field, pos, dx, cutout_size_mpch=50.0)
    >>> CAP_profile = radial_profile_3d(stack, radii=radii, dx=1.95)
    """

    if stack.ndim != 3:
        raise ValueError(
            f"Expected field of shape (S, S, S), got {stack.shape}."
        )

    if radii.ndim != 1: 
        raise ValueError(
            f"Expected radii array of shape (N,), got {radii.shape}."
            )

    if not isinstance(dx, (int, float)):
        raise ValueError(
            f"Expected voxel resolution of type int or float."
        )
    
    return np.array([cap_filter_3d(stack, R, dx) for R in radii])


def jackknife_profile_2d(field, wcs, ra, dec, cutout_size_arcmin, radii, njack=20, pad_value = None, weights=None, seed=None):
    """Computes the radial profile of stacked 2d fields with Jackknife errors.

    Reads the map data, wcs data, galaxy positions, the cutout size and the radii at which to evaluate the signal. 
    Returns the stacked profile values with errors. 
    Optionally, the number of Jackknife sampling, the padding value, the weights and the seed can to be specified. 

    Args:
        field (np.ndarray, shape (Ng, Ng)): Field.
        wcs (astropy.wcs.WCS): WCS object describing the map's coordinate system.
        ra (np.ndarray, shape (N, )): Galaxy positions in RA.
        dec (np.ndarray, shape (N, )): Galaxy positions in DEC.
        cutout_size_arcmin (float): Size of the cutout around galaxy positions in arxmin.
        radii (np.ndarray, shape(R,)): Radii to evaluate the signal at.
        njack (int): Number of Jackknife resampling. Default: 20.
        pad_value (float): Value used for padding the field. Default: None corresponds to 0.
        weights (np.ndarray, shape (N, )): Weights, e.g. for kSZ this would be the line-of-sight velocity of each galaxy. 
        seed (int): Random seed. Default: None corresponds to 

    Raises: 
        ValueError: If the field does not have shape (Ng, Ng).
        ValueError: If wcs is not a WCS object.
        ValueError: If the ra and dec arrays do not have shape (N,).
        ValueError: If not every galaxy has a value for ra and dec. 
        ValueError: If cutout_size_arcmin is not an int or float.
        ValueError: If radii does not have shape (R,).
        ValueError: If njack is not an int.
        ValueError: If pad_value is not an int or float.
        ValueError: If the number of the weights does not match the number of galaxies.
        ValueError: If the seed is not an int or float. 
        Warning: If a jackknife subsample is empty. It will be skipped. 


    Returns:
        tuple: A tuple ``(profile, errors)`` where
        
                    - **profile** (*np.ndarray, shape (R, )*) -- CAP filter value at R
                    - **errors** (*np.ndarray, shape (R, )*) -- Symmetrical errors for each CAP filter value. 

    Example:
    """

    if field.ndim != 2: 
        raise ValueError(
            f"Expected field of shape (Ng, Ng), got {field.shape}."
            )

    if not isinstance(wcs, WCS): 
        raise ValueError(
            f"Expected WCS object, got {type(wcs)} "
        )

    if not isinstance(radii, np.ndarray):
        raise ValueError("Expected radii of type np.ndarray.")

    if ra.ndim != 1: 
        raise ValueError(
            f"Expected RA array of shape (N,), got {ra.shape}."
            )

    if dec.ndim != 1: 
        raise ValueError(
            f"Expected DEC array of shape (N,), got {ra.shape}."
            )

    if len(ra) != len(dec):
        raise ValueError(
            f"RA length {len(ra)} does not match DEC length {len(dec)}."
        )


    if not isinstance(cutout_size_arcmin, (int, float)):
        raise ValueError(
            f"Expected cutout size of type int or float."
        )

    if radii.ndim != 1: 
        raise ValueError(
            f"Expected radii array of shape (R, ), got {radii.shape}."
            )

    if not isinstance(njack, (int)):
        raise ValueError(
            f"Expected number of jackknife resamples of type int."
        )

    if len(ra) < njack:
            raise ValueError(
            f"Number of galaxies ({len(ra)}) must be at least njack ({njack}). "
            f"Reduce njack or use a larger catalog."
        )

    if pad_value is not None and not isinstance(pad_value, (int, float)):
        raise ValueError(
            f"Expected pad value of type int or float."
        )

    if weights is not None and len(weights) != len(ra):
        raise ValueError(
        f"Weights length {len(weights)} does not match number of galaxies {len(ra)}." )

    if seed is not None and not isinstance(seed, (int)):
        raise ValueError(
            f"Expected a seed of type int."
        )

    dx = proj_plane_pixel_scales(wcs)[0] * 60

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(ra))
    splits = np.array_split(indices, njack)

    profiles = []
    for i in range(njack):
        mask = np.ones(len(ra), dtype=bool)
        mask[splits[i]] = False
        ra_jack = ra[mask]

        if len(ra_jack) == 0:
            warnings.warn(f"Jackknife subsample {i} left no galaxies, skipping.")
            continue

        w_jack = weights[mask] if weights is not None else None
        stack = stack_2d(field, wcs, ra[mask], dec[mask], cutout_size_arcmin, pad_value, w_jack)
        profiles.append(radial_profile_2d(stack, radii, dx))

    profiles = np.array(profiles)
    mean_profile = np.mean(profiles, axis=0)
    nvalid = len(profiles)

    variance = (nvalid - 1) / nvalid * np.sum((profiles - mean_profile)**2, axis=0)
    errors = np.sqrt(variance)

    stack_full = stack_2d(field, wcs, ra, dec, cutout_size_arcmin, pad_value, weights)
    profile = radial_profile_2d(stack_full, radii, dx)
    return profile, errors



def jackknife_profile_3d(field, pos, dx, cutout_size_mpch, radii, njack=20, weights=None, seed=None):
    """Computes the radial profile of stacked 2d fields with Jackknife errors.

    Reads the map data, wcs data, galaxy positions, the voxel resolution, the cutout size and the radii at which to evaluate the signal. 
    Returns the stacked profile values with errors. 
    Optionally, the number of Jackknife sampling, the weights and the seed can to be specified. 

    Args:
        field (np.ndarray, shape (Ng, Ng, Ng)): Field.
        pos (np.ndarray, shape (N, 3)): Galaxy positions in Mpc/h.
        dx (float): Resolution of the voxel in pixel.
        cutout_size_mpch (float): Physical size of the cutout around galaxy positions in Mpc/h.
        weights (np.ndarray, shape (N, )): Weights, e.g. for kSZ this would be the line-of-sight velocity of each galaxy. 
        cutout_size_arcmin (float): Size of the cutout around galaxy positions in arxmin.
        radii (np.ndarray, shape(R,)): Radii to evaluate the signal at.
        njack (int): Number of Jackknife resampling. Default: 20.
        weights (np.ndarray, shape (N, )): Weights, e.g. for kSZ this would be the line-of-sight velocity of each galaxy. 
        seed (int): Random seed. Default: None corresponds to 

    Raises: 
        ValueError: If the field does not have shape (Ng, Ng, Ng).
        ValueError: If the pos arrays do not have shape (N, 3). 
        ValueError: If there are less galaxies than njack.
        ValueError: If the voxel resolution is not an int or float.
        ValueError: If cutout_size_arcmin is not an int or float.
        ValueError: If radii does not have shape (R,).
        ValueError: If njack is not an int.
        ValueError: If the number of the weights does not match the number of galaxies.
        ValueError: If the seed is not an int or float. 
        Warning: If a jackknife subsample is empty. It will be skipped.  

    Returns:
        tuple: A tuple ``(profile, errors)`` where
        
                    - **profile** (*np.ndarray, shape (R, )*) -- CAP filter value at R
                    - **errors** (*np.ndarray, shape (R, )*) -- Symmetrical errors for each CAP filter value. 

    Example:
    """

    if field.ndim != 3: 
        raise ValueError(
            f"Expected field of shape (Ng, Ng, Ng), got {field.shape}."
            )

    if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(
                f"Expected pos array of shape (N, 3), got {pos.shape}."
            )

    if not isinstance(dx, (int, float)):
        raise ValueError(
            f"Expected voxel resolution of type int or float."
        )
    
    if not isinstance(cutout_size_mpch, (int, float)):
        raise ValueError(
            f"Expected cutout size of type int or float."
        )


    if radii.ndim != 1: 
        raise ValueError(
            f"Expected radii array of shape (R, ), got {radii.shape}."
            )

    if not isinstance(njack, (int)):
        raise ValueError(
            f"Expected number of jackknife resamples of type int."
        )

    if len(pos) < njack:
        raise ValueError(
            f"Number of galaxies ({len(pos)}) must be at least njack ({njack}). "
            f"Reduce njack or use a larger catalog."
        )

    
    if weights is not None and len(weights) != len(pos):
        raise ValueError(
        f"Weights length {len(weights)} does not match number of galaxies {len(pos)}." )

    if seed is not None and not isinstance(seed, (int)):
        raise ValueError(
            f"Expected a seed of type int."
        )
    
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(pos))
    splits = np.array_split(indices, njack)

    profiles = []
    for i in range(njack):
        mask = np.ones(len(pos), dtype=bool)
        mask[splits[i]] = False
        pos_jack = pos[mask]

        if len(pos_jack) == 0:
            warnings.warn(f"Jackknife subsample {i} left no galaxies, skipping.")
            continue

        stack = stack_3d(field, pos[mask], dx, cutout_size_mpch)
        profiles.append(radial_profile_3d(stack, radii, dx))

    profiles = np.array(profiles)
    mean_profile = np.mean(profiles, axis=0)
    nvalid = len(profiles)

    variance = (nvalid - 1) / nvalid * np.sum((profiles - mean_profile)**2, axis=0)
    errors = np.sqrt(variance)

    stack_full = stack_3d(field, pos, dx, cutout_size_mpch, weights)
    profile = radial_profile_3d(stack_full, radii, dx)
    return profile, errors