"""Read the radiation field estimators of the cells, and give the binned field and the fitted field."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from artistools.constants import c_ang_per_s
from artistools.constants import C_cm_per_s
from artistools.constants import h_erg_s
from artistools.constants import K_B_erg_per_K
from artistools.misc import get_artis_option
from artistools.misc import read_rank_outputfiles


def read_radfield(modelpath: Path | str, modelgridindex: int | Sequence[int] | None = None) -> pl.DataFrame:
    """Read radiation field data from a model folder, possibly with a modelgridindex filter."""
    return read_rank_outputfiles(modelpath, "radfield_{mpirank:04d}.out", modelgridindex=modelgridindex)


def get_binaverage_field(radfielddata: pl.DataFrame) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Get the dJ/dlambda constant average estimators of each bin. radfielddata holds one cell and one timestep.

    The estimator J of a bin does not depend on the fit of the bin, thus a bin with no fit (T_R < 0) still gives
    its J.
    """
    # exclude the global fit parameters and detailed lines with negative "bin_num"
    bindata = radfielddata.filter(pl.col("bin_num") >= 0)

    arr_lambda = np.array(get_binedges(bindata))

    yvalues = (
        bindata
        .with_columns(dlambda=c_ang_per_s * (1 / pl.col("nu_lower") - 1 / pl.col("nu_upper")))
        .select(pl.col("J") / pl.col("dlambda"))
        .to_series()
        .to_numpy()
    )

    # the first bin edge is a starting point with no field
    return arr_lambda, np.insert(yvalues, 0, 0.0)


def j_nu_dbb(arr_nu_hz: npt.NDArray[np.floating], W: float, T: float) -> npt.NDArray[np.floating]:
    """Return the mean intensity J_nu [erg/s/cm^2/Hz/sr] of a dilute blackbody.

    W is the dilution factor, and T is the temperature [K].
    """
    if W <= 0.0:
        return np.zeros_like(arr_nu_hz)

    # an overflow gives infinity and thus zero flux, because the Wien tail there is far below any plotted value
    with np.errstate(over="ignore"):
        return W * 2.0 * h_erg_s / C_cm_per_s**2 * arr_nu_hz**3 / np.expm1(h_erg_s * arr_nu_hz / (K_B_erg_per_K * T))


def get_fullspec_fit(radfielddata: pl.DataFrame) -> tuple[float, float]:
    """Return W and T_R of the full-spectrum dilute blackbody fit of one cell and timestep, which is bin -1."""
    fullspecfit = radfielddata.filter(pl.col("bin_num") == -1)
    return float(fullspecfit.item(0, "W")), float(fullspecfit.item(0, "T_R"))


def get_dbb_j_lambda(
    arr_nu_hz: npt.NDArray[np.floating], W: float, T: float
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Return the wavelengths in Angstroms and J_lambda of a dilute blackbody at the frequencies arr_nu_hz."""
    arr_lambda = c_ang_per_s / arr_nu_hz
    return arr_lambda, j_nu_dbb(arr_nu_hz, W, T) * arr_nu_hz / arr_lambda


def get_fullspecfittedfield(
    radfielddata: pl.DataFrame, xmin: float, xmax: float
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Return the wavelengths and J_lambda of the full-spectrum dilute blackbody fit for one cell and timestep."""
    W, T_R = get_fullspec_fit(radfielddata)
    # equal steps of the frequency leave almost no points at long wavelengths when xmin is small
    arr_lambda = np.linspace(xmin, xmax, num=500, dtype=np.float64)
    # no photon has a wavelength of zero, thus --xmin 0 starts at the next point
    return get_dbb_j_lambda(c_ang_per_s / arr_lambda[arr_lambda > 0.0], W, T_R)


def get_fitted_field(radfielddata: pl.DataFrame, usebinfits: bool = True) -> tuple[list[float], list[float]]:
    """Return the radiation field model of ARTIS (list of lambda, list of J_lambda) made up of all bins.

    radfielddata holds one cell and one timestep.
    ARTIS radfield() takes the dilute blackbody fit of the bin. A bin with a negative W has no fit, and ARTIS
    then takes the full-spectrum dilute blackbody fit, which is bin -1 of the file. usebinfits=False gives every
    bin the full-spectrum fit, as ARTIS does before MULTIBIN_RADFIELD_FIRST_TIMESTEP.
    """
    arr_lambda: list[float] = []
    j_lambda_fitted: list[float] = []

    W_fullspec, T_R_fullspec = get_fullspec_fit(radfielddata)
    radfielddata_subset = radfielddata.filter(pl.col("bin_num") >= 0)

    for nu_lower, nu_upper, W_bin, T_R_bin in radfielddata_subset.select(
        "nu_lower", "nu_upper", "W", "T_R"
    ).iter_rows():
        W, T_R = (float(W_bin), float(T_R_bin)) if usebinfits and W_bin >= 0 else (W_fullspec, T_R_fullspec)
        arr_lambda_bin, arr_j_lambda_bin = get_dbb_j_lambda(np.linspace(nu_lower, nu_upper, num=200), W, T_R)
        arr_lambda += arr_lambda_bin.tolist()
        j_lambda_fitted += arr_j_lambda_bin.tolist()

    return arr_lambda, j_lambda_fitted


# ARTIS renamed this option two times on 2026-10-16 (commits d056232a and d135c5b3), thus an older model gives an older
# name. The newest name comes first
MULTIBIN_RADFIELD_FIRST_TIMESTEP_NAMES = (
    "MULTIBIN_RADFIELD_FIRST_TIMESTEP",
    "FIRST_BINNED_RADFIELD_TIMESTEP",
    "FIRST_NLTE_RADFIELD_TIMESTEP",
)


def get_multibin_radfield_first_timestep(modelpath: Path | str) -> tuple[int, str] | None:
    """Return the first timestep of the fits of the bins, and the name of its option in artisoptions.h, or None.

    ARTIS uses the fits of the bins from this timestep. Before it, ARTIS uses the full-spectrum fit for every bin.
    """
    for optionname in MULTIBIN_RADFIELD_FIRST_TIMESTEP_NAMES:
        value = get_artis_option(modelpath, optionname)
        if value is not None and value.isdigit():
            return int(value), optionname
    return None


def get_binedges(radfielddata: pl.DataFrame) -> list[float]:
    """Return the radiation field bin boundaries as wavelengths [Angstroms]."""
    radfielddata = radfielddata.filter(pl.col("bin_num") >= 0)
    return [c_ang_per_s / radfielddata["nu_lower"].item(0), *list(c_ang_per_s / radfielddata["nu_upper"])]
