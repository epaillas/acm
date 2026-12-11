"""Transforms functions to pass to Galaxy catalog Transform objects. Should mutate the input DataFrame in place."""

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
from cosmoprimo import Cosmology
from numpy.random import RandomState

logger = logging.getLogger(__name__)


def rsd_snapshot(
    data: pd.DataFrame,
    los: str,
    hubble: float,
    az: float,
    wrap: float = 0,
    offset: float = 0,
) -> pd.DataFrame:
    """
    Apply RSD shift along the los axis.

    Expects velocity columns named 'vx', 'vy', 'vz'
    corresponding to the position columns 'x', 'y', 'z'.

    Parameters
    ----------
    data : pd.DataFrame
        Galaxy data containing position and velocity columns.
    los : str
        Line-of-sight axis, one of 'x', 'y', 'z'.
    hubble : float
        Hubble parameter H(z) in km/s/(Mpc/h) for the simulation cosmology.
    az : float
        Scale factor a(z) at the snapshot's redshift.
    wrap : float, optional
            Wrap size for periodic boundary conditions, default is 0.
    offset : float, optional
        Offset for periodic wrapping, default is 0.

    Returns
    -------
    pd.DataFrame
        Transformed galaxy data with RSD applied.
    """
    v_col = f"v{los}"
    data[los] = data[los] + data[v_col] / (hubble * az)
    if wrap > 0:
        data[los] = (data[los] + offset) % wrap - offset
    return data


def ap_snapshot(
    data: pd.DataFrame,
    los: str,
    q_par: float,
    q_perp: float,
    pos_columns: tuple[str, ...],
) -> pd.DataFrame:
    """
    Apply AP scaling: q_par along los, q_perp along transverse axes.

    Expects position columns named 'x', 'y', 'z' (or as specified in pos_columns).

    Parameters
    ----------
    data : pd.DataFrame
        Galaxy data containing position columns.
    los : str
        Line-of-sight axis, one of the columns specified in pos_columns.
    q_par : float
        AP scaling factor along the line-of-sight.
    q_perp : float
        AP scaling factor along the transverse directions.
    pos_columns : tuple[str]
        Names of the position columns, e.g. ('x', 'y', 'z').

    Returns
    -------
    pd.DataFrame
        Transformed galaxy data with AP scaling applied.
    """
    for ax in pos_columns:
        data[ax] = data[ax] / (q_par if ax == los else q_perp)
    return data


def downsample(
    data: pd.DataFrame,
    tracer: str,
    n_gal: int | None = None,
    f_gal: float | None = None,
    nbar: float | None = None,
    volume: Callable[[], float] | None = None,
    seed: RandomState | None = None,
) -> pd.DataFrame:
    """
    Randomly downsample a tracer DataFrame.

    Volume is expected as a callable to allow for transforms that change the effective volume, e.g. AP scaling.

    Parameters
    ----------
    data : pd.DataFrame
        Galaxy data for a specific tracer.
    tracer : str
        Tracer name, used for logging.
    n_gal : int, optional
        Target number of galaxies.
    f_gal : float, optional
        Fraction of galaxies to keep, between 0 and 1.
    nbar : float, optional
        Target number density in (Mpc/h)^-3.
    volume : callable, optional
        Function that returns the current volume, needed to compute target n_gal when downsampling by nbar.
    seed : RandomState or int, optional
        Random seed or RandomState for reproducibility.

    Returns
    -------
    pd.DataFrame
        Downsampled galaxy data.

    Raises
    ------
    ValueError
        If not exactly one of n_gal, f_gal or nbar is provided.
    ValueError
        If boxsize is needed but not provided.
    """
    provided = sum(p is not None for p in (n_gal, f_gal, nbar))
    if provided != 1:
        raise ValueError("Exactly one of n_gal, f_gal or nbar must be provided.")

    n_current = len(data)
    if f_gal is not None:
        n_target = round(n_current * f_gal)
    elif n_gal is not None:
        n_target = n_gal
    elif nbar is not None:
        if volume is None:
            raise ValueError(
                "volume function must be provided when downsampling by nbar."
            )
        # Callable to get current volume, which may include transforms, e.g. AP scaling
        n_target = round(nbar * volume())

    if n_target >= n_current:
        logger.warning(
            f"Target n_gal={n_target} >= current n_gal={n_current} for tracer '{tracer}', skipping downsample."
        )
        return data

    # Select indices by hand to avoid pandas.sample() which has memory issues with large DataFrames
    generator = np.random.default_rng(seed)
    idx = generator.choice(n_current, size=n_target, replace=False)
    return pd.DataFrame(data.iloc[idx].values, columns=data.columns)


def add_distance_column(df: pd.DataFrame, cosmo: Cosmology) -> pd.DataFrame:
    """
    Add a comoving distance column to the DataFrame based on the redshift column.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing a 'z' column for redshift.
    cosmo : Cosmology
        Cosmology object from cosmoprimo to compute comoving distances.
        Must have a method `comoving_radial_distance(z)` that returns the comoving distance for a given redshift.

    Returns
    -------
    pd.DataFrame
        DataFrame with an additional 'distance' column containing comoving distances.

    Raises
    ------
    ValueError
        If the 'z' column is not present in the DataFrame.
    """
    if "z" not in df.columns:
        raise ValueError("DataFrame must contain a 'z' column to compute distances.")
    df["distance"] = cosmo.comoving_radial_distance(df["z"])
    return df
