"""Artistools - spectra related functions."""

import io
import itertools
import math
import re
import typing as t
import warnings
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import suppress
from functools import lru_cache
from functools import partial
from pathlib import Path
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import polars as pl
import polars.selectors as cs

from artistools import constants
from artistools.atomic import add_ion_str_column
from artistools.atomic import get_composition_data
from artistools.atomic import get_composition_data_from_outputfile
from artistools.atomic import get_elsymbol
from artistools.atomic import get_elsymbols_df
from artistools.atomic import get_ionstring
from artistools.atomic import scan_bflist
from artistools.atomic import scan_linelist
from artistools.atomic import scan_nuclides
from artistools.constants import c_ang_per_s
from artistools.constants import C_cm_per_s
from artistools.constants import day_to_s
from artistools.constants import h_erg_s
from artistools.constants import h_ev_s
from artistools.constants import km_to_cm
from artistools.constants import megaparsec_to_cm
from artistools.constants import MEV_to_erg
from artistools.inputmodel import get_spatial_scales
from artistools.misc import add_help_note
from artistools.misc import average_direction_bins
from artistools.misc import check_averaging_angles
from artistools.misc import clear_at_reload
from artistools.misc import df_filter_minmax_bracketed
from artistools.misc import drop_trailing_null_column
from artistools.misc import firstexisting
from artistools.misc import firstexisting_or_none
from artistools.misc import get_auto_velocity_unit
from artistools.misc import get_average_group_dirbins
from artistools.misc import get_bin_index_expr
from artistools.misc import get_dirbin_definitions
from artistools.misc import get_dirbins
from artistools.misc import get_escape_surface_radial_velocity_cmps
from artistools.misc import get_file_copies
from artistools.misc import get_file_state
from artistools.misc import get_metadata_path
from artistools.misc import get_model_coordinates
from artistools.misc import get_model_folder
from artistools.misc import get_model_logname
from artistools.misc import get_model_name
from artistools.misc import get_nprocs
from artistools.misc import get_nu_grid
from artistools.misc import get_run_subfolders
from artistools.misc import get_time_range
from artistools.misc import get_timestep_times
from artistools.misc import get_vpkt_config
from artistools.misc import get_xunit
from artistools.misc import is_remote_path
from artistools.misc import modelpath_cache
from artistools.misc import on_model_host
from artistools.misc import parse_metadata_redshift
from artistools.misc import parse_timedays_range
from artistools.misc import polars_error_note
from artistools.misc import polars_source
from artistools.misc import print_detail
from artistools.misc import print_saved
from artistools.misc import print_theta_phi_definitions
from artistools.misc import print_warning
from artistools.misc import raise_if_cut_line
from artistools.misc import read_complete_lines
from artistools.misc import read_wsv
from artistools.misc import resolve_modelpath
from artistools.misc import split_multitable_dataframe
from artistools.misc import warn_direction_bin_noise
from artistools.misc import write_file_atomic
from artistools.misc import XUnit
from artistools.packets import filter_packets_dirbin
from artistools.packets import get_emission_velocity_expr
from artistools.packets import get_emission_velocity_lineofsight_expr
from artistools.packets import get_escape_time_cmf_days_expr
from artistools.packets import get_modelgridindex_expr
from artistools.packets import get_modelgridindex_from_velocity_expr
from artistools.packets import get_packets_column_names
from artistools.packets import get_vpkt_in_spectrum_range_expr
from artistools.packets import has_emission_record_expr
from artistools.packets import scan_packets
from artistools.packets import scan_virtual_packets
from artistools.packets import sum_packets_by_dirbin
from artistools.packets import sum_virtual_packets_by_observer

if t.TYPE_CHECKING:
    import argparse

    import matplotlib.typing as mplt


# the label, the emitted f_nu, and the absorbed f_nu of a series of emission.out. Only a bound-bound series has an
# absorbed f_nu
type FluxSeries = tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64] | None]


class FluxContributionTuple(t.NamedTuple):
    """One emission/absorption series (an ion, line, or nuclide) and its total contribution to the flux."""

    fluxcontrib: float
    linelabel: str
    array_flambda_emission: npt.NDArray[np.floating]
    array_flambda_absorption: npt.NDArray[np.floating]
    # mplt exists only for the type checkers, and Python 3.13 and 3.15 evaluate a NamedTuple annotation at once
    color: "mplt.ColorType | None" = None


CO56_LAW_MIN_DAYS: t.Final = 150.0


def timeshift_fluxscale_co56law(scaletoreftime: float, spectime: float) -> float:
    """Return the factor that scales a spectrum to scaletoreftime with the Co56 decay law.

    The flux follows exp(-t / tau), where tau is the mean life of Co56. This applies after the decay of Ni56, thus
    the time of the spectrum must be more than CO56_LAW_MIN_DAYS.
    """
    if spectime <= CO56_LAW_MIN_DAYS:
        msg = f"The Co56 decay law applies after {CO56_LAW_MIN_DAYS:g} d, and the spectrum has the time {spectime} d"
        raise ValueError(msg)
    co56_meanlife_days = constants.co56_halflife_days / math.log(2)
    return math.exp((spectime - scaletoreftime) / co56_meanlife_days)


def get_dfspectrum_x_y_with_units(
    dfspectrum: pl.DataFrame | pl.LazyFrame, xunit: str, yvariable: str, fluxdistance_mpc: float
) -> pl.LazyFrame:
    """Add an x column in xunit and a y column for yvariable, scaled to an observer at fluxdistance_mpc.

    A spectrum with the column delta_lambda is a histogram of packets. On a frequency axis or an energy axis, the x of
    a bin is then the mean of its two edges in that unit. The y of a bin times its width in that unit is the flux of
    the bin. A spectrum with no column nu and no column delta_lambda, e.g. a reference spectrum, takes the frequency
    c / lambda_angstroms of each point.
    """
    dfspectrum = dfspectrum.lazy()

    columns = dfspectrum.collect_schema().names()
    if "nu" not in columns:
        dfspectrum = dfspectrum.with_columns(
            get_frequency_bin_exprs()
            if "delta_lambda" in columns
            else [(constants.c_ang_per_s / pl.col("lambda_angstroms")).alias("nu")]
        )
    if "f_nu" not in columns:
        ispackethistogram = "delta_nu" in dfspectrum.collect_schema().names()
        dfspectrum = dfspectrum.with_columns(
            f_nu=pl.col("f_lambda") * pl.col("delta_lambda") / pl.col("delta_nu")
            if ispackethistogram
            else pl.col("f_lambda") * pl.col("lambda_angstroms") / pl.col("nu")
        )

    unit = get_xunit(xunit)
    # set dflux_on_dx_onempc in units of [erg/s/cm^2/xunit] at 1 Mpc distance
    if unit.kind == "wavelength":
        dfspectrum = dfspectrum.with_columns(
            x=pl.col("lambda_angstroms") / unit.unit_in_base_units,
            dflux_on_dx_onempc=pl.col("f_lambda") * unit.unit_in_base_units,
        )
    elif unit.kind == "frequency":
        dfspectrum = dfspectrum.with_columns(x=pl.col("nu"), dflux_on_dx_onempc=pl.col("f_nu"))
    else:
        dfspectrum = dfspectrum.with_columns(x=h_ev_s * pl.col("nu") / unit.unit_in_base_units).with_columns(
            dflux_on_dx_onempc=pl.col("f_nu") * pl.col("nu") / pl.col("x")
        )

    if "delta_nu" in dfspectrum.collect_schema().names():
        # delta_x is the width of each bin of a packet histogram in the x unit, thus dflux_on_dx_onempc delta_x is the
        # flux of the bin
        dfspectrum = dfspectrum.with_columns(
            delta_x=pl.col("delta_lambda") / unit.unit_in_base_units
            if unit.kind == "wavelength"
            else pl.col("delta_nu")
            if unit.kind == "frequency"
            else h_ev_s * pl.col("delta_nu") / unit.unit_in_base_units
        )

    match yvariable.lower():
        case "luminosity":
            # multiply by 4pi dist^2 to cancel out the /cm^2 at 1 Mpc
            # [erg/s/xunit]
            dfspectrum = dfspectrum.with_columns(y=pl.col("dflux_on_dx_onempc") * 4 * math.pi * megaparsec_to_cm**2)

        case "flux":
            # adjust flux to required distance
            # [erg/s/cm^2/xunit]
            dfspectrum = dfspectrum.with_columns(y=pl.col("dflux_on_dx_onempc") / fluxdistance_mpc**2)

        case "eflux" if unit.kind == "wavelength":
            # E^2 dN/dE = E F_E, which equals lambda F_lambda. A wavelength unit is not a unit of energy, thus the
            # energy stays in erg [erg/s/cm^2]
            dfspectrum = dfspectrum.with_columns(y=pl.col("dflux_on_dx_onempc") / fluxdistance_mpc**2 * pl.col("x"))

        case "eflux":
            # adjust for distance, convert erg to xunit and multiply by another factor of x
            # [xunit/s/cm^2]
            # the wavelength of a one erg photon, i.e. Planck's constant times the speed of light
            erg_to_angstrom = h_erg_s * c_ang_per_s
            xunit_per_erg = convert_angstroms_to_unit(erg_to_angstrom, xunit.lower())
            dfspectrum = dfspectrum.with_columns(
                y=(pl.col("dflux_on_dx_onempc") / fluxdistance_mpc**2 * xunit_per_erg) * pl.col("x")
            )

        case "photonflux":
            # divide by the photon energy to get a count rate and adjust for distance
            # [#/s/cm^2/xunit]
            dfspectrum = dfspectrum.with_columns(
                y=pl.col("dflux_on_dx_onempc") / fluxdistance_mpc**2 / (h_erg_s * pl.col("nu"))
            )

        case "photoncount":
            # divide by the photon energy and multiply by 4pi dist^2 to cancel out the /cm^2 at 1 Mpc
            # [#/s/xunit]
            dfspectrum = dfspectrum.with_columns(
                y=pl.col("dflux_on_dx_onempc") * 4 * math.pi * megaparsec_to_cm**2 / (h_erg_s * pl.col("nu"))
            )

        case "packetcount":
            # Monte Carlo packet count is stored separately
            dfspectrum = dfspectrum.with_columns(y=pl.col("packetcount"))

        case _:
            msg = f"Unit {yvariable} not implemented"
            raise NotImplementedError(msg)

    # each y variable except packetcount is proportional to the energy sum of the bin. A count of N packets has the
    # relative noise 1/sqrt(N)
    if "relnoise" in dfspectrum.collect_schema().names():
        packetcount = pl.col("packetcount")
        dfspectrum = dfspectrum.with_columns(
            yrelnoise=pl.when(packetcount > 0).then(1.0 / packetcount.sqrt())
            if yvariable.lower() == "packetcount"
            else pl.col("relnoise")
        )

    return dfspectrum.sort("x")


@on_model_host
def get_exspec_lambda_bin_edges(modelpath: Path, gamma: bool = False) -> npt.NDArray[np.floating]:
    """Get the wavelength bins for the emergent spectrum."""
    try:
        dfspec = scan_spec(modelpath, gamma=gamma).collect()
    except FileNotFoundError:
        mnubins = 1000
        if gamma:
            min_mev_on_h = 0.05
            nu_min_r = min_mev_on_h * MEV_to_erg / constants.h_erg_s
            max_mev_on_h = 4.0
            nu_max_r = max_mev_on_h * MEV_to_erg / constants.h_erg_s
            print(
                f"No gamma_spec.out found. Using default gamma bins: mnubins {mnubins}"
                f" nu_min_r {min_mev_on_h:.2f} MeV/H nu_max_r {max_mev_on_h:.2f} MeV/H"
            )
        else:
            # NU_MAX_R is 5e16 Hz in the kilonova artisoptions.h files of ARTIS and 5e15 Hz in the others. The
            # default keeps the kilonova value, because most models with no spec.out are kilonova models
            nu_min_r = 1e13
            nu_max_r = 5e16
            print(
                f"No spec.out found. Using default rpkt bins: mnubins {mnubins}"
                f" nu_min_r {nu_min_r:.2e} nu_max_r {nu_max_r:.2e}"
            )
    else:
        mnubins = dfspec.height
        nu_centre_min = dfspec.item(0, 0)
        nu_centre_max = dfspec.item(dfspec.height - 1, 0)

        # this is not the exact dlognu, because it assumes that the spacing of the bin centres
        # matches the spacing of the bin edges. The difference is small, and the exact solution
        # needs much more algebra
        dlognu = math.log(dfspec.item(1, 0) / dfspec.item(0, 0))  # second nu value divided by the first nu value
        nu_min_r = nu_centre_min / (1 + 0.5 * dlognu)
        nu_max_r = nu_centre_max * (1 + 0.5 * dlognu)

    dlognu = (math.log(nu_max_r) - math.log(nu_min_r)) / mnubins

    nu_bin_edges = np.array([math.exp(math.log(nu_min_r) + (m * (dlognu))) for m in range(mnubins + 1)])

    # np.flip is used to get an ascending wavelength array from an ascending nu array
    return constants.c_ang_per_s / np.flip(nu_bin_edges)


def get_lambda_bin_edges(
    xmin_plot: float,
    xmax_plot: float,
    deltax: float | None,
    deltalogx: float | None,
    deltalambda: float | None,
    xunit: str,
    modelpath: Path | str,
    gamma: bool = False,
) -> npt.NDArray[np.floating]:
    """Return the wavelength bin edges [Å] that cover the plotted x range, with the bin width of the options."""
    assert sum(param is not None for param in (deltax, deltalogx, deltalambda)) <= 1, (
        "Options deltax, deltalogx, and deltalambda are mutually exclusive, but more than one was provided."
    )
    if deltalogx is not None:
        if not deltalogx > 0:
            msg = f"deltalogx must be positive, got {deltalogx}"
            raise ValueError(msg)
        if not xmin_plot > 0:
            # a bin edge of zero stays at zero after each multiplication, thus the loop below does not stop
            msg = f"deltalogx needs a positive lower x limit, got {xmin_plot}"
            raise ValueError(msg)
        # xmin_plot is the centre of the first bin. Subtract half a bin width to get its lower edge
        xbin_lower = xmin_plot / (1 + deltalogx) ** 0.5
        xmax = xmax_plot * (1 + deltalogx) ** 0.5
        list_x_bin_edges = [xbin_lower]
        while xbin_lower <= xmax:
            xbin_lower *= 1 + deltalogx
            list_x_bin_edges.append(xbin_lower)
        x_bin_edges = np.array(list_x_bin_edges)
        lambda_bin_edges = np.sort(convert_unit_to_angstroms(x_bin_edges, xunit))
    elif deltax is not None:
        if not deltax > 0:
            msg = f"deltax must be positive, got {deltax}"
            raise ValueError(msg)
        if not xmin_plot - deltax * 0.5 > 0:
            # an edge at or below zero gives a negative wavelength or frequency, thus one bin would hold every
            # packet below the second edge
            msg = f"deltax {deltax} needs a lower x limit above half a bin width, got {xmin_plot}"
            raise ValueError(msg)
        x_bin_edges = np.arange(xmin_plot - deltax * 0.5, xmax_plot + deltax * 1.5, deltax)
        lambda_bin_edges = np.sort(convert_unit_to_angstroms(x_bin_edges, xunit))
    elif deltalambda is not None:
        if not deltalambda > 0:
            msg = f"deltalambda must be positive, got {deltalambda}"
            raise ValueError(msg)
        # the plotted x limits are bin centres and not bin edges, thus shift them by half a bin width. The shift
        # is in angstroms, because convert_angstroms_to_unit converts a wavelength and not a wavelength interval
        lambda_min_centre, lambda_max_centre = convert_xlimits_to_lambda_range(xmin_plot, xmax_plot, xunit)
        lambda_min = lambda_min_centre - deltalambda * 0.5
        if not lambda_min > 0:
            # an edge at or below zero gives a negative or an infinite frequency, which a frequency axis cannot show
            msg = (
                f"deltalambda {deltalambda} Å needs the shortest wavelength to be above half a bin width, got"
                f" {lambda_min_centre:.4g} Å"
            )
            raise ValueError(msg)
        lambda_max = lambda_max_centre + deltalambda * 0.5
        lambda_bin_edges = np.arange(lambda_min, lambda_max + deltalambda, deltalambda)
    else:
        lambda_min_plot, lambda_max_plot = convert_xlimits_to_lambda_range(xmin_plot, xmax_plot, xunit)
        lambda_bin_edges_fullrange = get_exspec_lambda_bin_edges(modelpath=Path(modelpath), gamma=gamma)
        lambda_bin_edges = (
            df_filter_minmax_bracketed(
                pl.LazyFrame({
                    "lambda_bin_lower": lambda_bin_edges_fullrange[:-1],
                    "lambda_bin_upper": lambda_bin_edges_fullrange[1:],
                }).with_columns(lambda_bin_centre=0.5 * (pl.col("lambda_bin_lower") + pl.col("lambda_bin_upper"))),
                "lambda_bin_centre",
                lambda_min_plot,
                lambda_max_plot,
            )
            .select(pl.col("lambda_bin_lower").append(pl.col("lambda_bin_upper").last()).alias("lambda_bin_edges"))
            .collect()
            .to_numpy()
            .flatten()
        )

    return lambda_bin_edges


def get_x_quantity_label(xunit: XUnit) -> str:
    """Return the quantity and the unit of the x axis, e.g. "Rest-frame wavelength [Å]"."""
    # ARTIS gives the spectra in the rest frame of the source. get_reference_spectrum removes the redshift z of a
    # reference, and it takes a reference with no z to be in the rest frame
    return f"Rest-frame {xunit.kind} [{xunit.label}]"


@t.overload
def convert_angstroms_to_unit(value_angstroms: float, new_units: str) -> float: ...


@t.overload
def convert_angstroms_to_unit(
    value_angstroms: npt.NDArray[np.floating], new_units: str
) -> npt.NDArray[np.floating]: ...


def convert_angstroms_to_unit(
    value_angstroms: float | npt.NDArray[np.floating], new_units: str
) -> float | npt.NDArray[np.floating]:
    """Convert a wavelength in angstroms to a different unit, either length, frequency, or energy."""
    unit = get_xunit(new_units)
    if unit.kind == "wavelength":
        return value_angstroms / unit.unit_in_base_units
    if unit.kind == "frequency":
        return constants.c_ang_per_s / value_angstroms

    hc_ev_angstroms = constants.h_ev_s * constants.c_ang_per_s  # [eV angstroms]
    return hc_ev_angstroms / value_angstroms / unit.unit_in_base_units


@t.overload
def convert_unit_to_angstroms(value: float, old_units: str) -> float: ...


@t.overload
def convert_unit_to_angstroms(value: npt.NDArray[np.floating], old_units: str) -> npt.NDArray[np.floating]: ...


def convert_unit_to_angstroms(
    value: float | npt.NDArray[np.floating], old_units: str
) -> float | npt.NDArray[np.floating]:
    """Convert a wavelength, frequency, or energy to wavelength angstroms."""
    unit = get_xunit(old_units)
    if unit.kind == "wavelength":
        return value * unit.unit_in_base_units
    if unit.kind == "frequency":
        return constants.c_ang_per_s / value

    hc_ev_angstroms = constants.h_ev_s * constants.c_ang_per_s  # [eV angstroms]
    return hc_ev_angstroms / value / unit.unit_in_base_units


def convert_xlimits_to_lambda_range(xmin: float, xmax: float, xunit: str) -> tuple[float, float]:
    """Convert plot x-axis limits to an ascending wavelength range in angstroms.

    Frequency and energy units invert the ordering, so the converted limits are sorted.
    """
    lambda_min, lambda_max = sorted((convert_unit_to_angstroms(xmin, xunit), convert_unit_to_angstroms(xmax, xunit)))
    return lambda_min, lambda_max


def bin_spectrum(dfspectrum: pl.DataFrame, nbins: int, xcol: str, ycols: str | Sequence[str]) -> pl.DataFrame:
    """Return the mean x and the mean of each y column, for each group of nbins consecutive rows.

    The last group can be smaller than nbins.
    """
    ycollist = [ycols] if isinstance(ycols, str) else list(ycols)
    return (
        dfspectrum
        .select(xcol, *ycollist)
        .with_row_index("bin")
        .group_by(pl.col("bin") // nbins, maintain_order=True)
        .mean()
        .drop("bin")
    )


def scan_spectrum_at_time(
    modelpath: Path,
    timestep: int,
    time: float,
    *,
    dirbin: int = -1,
    vpkt_observers: bool = False,
    average_over_phi: bool | None = None,
    average_over_theta: bool | None = None,
) -> pl.LazyFrame:
    """Return the spectrum of one direction bin at a single timestep.

    With vpkt_observers, a direction bin names a virtual packet observer of vpkt.txt.
    """
    if dirbin >= 0:
        if vpkt_observers and (modelpath / "vpkt.txt").is_file():
            return scan_vspecpol_spectrum(modelpath, time, dirbin)
        assert average_over_phi is not None
        assert average_over_theta is not None
    else:
        average_over_phi = False
        average_over_theta = False

    return scan_spectra(
        modelpath=modelpath,
        timestepmin=timestep,
        timestepmax=timestep,
        average_over_phi=average_over_phi,
        average_over_theta=average_over_theta,
        directionbins=[dirbin],
    )[dirbin]


def get_frequency_bin_exprs() -> list[pl.Expr]:
    """Return nu and delta_nu [Hz], the centre and the width in frequency of each bin of a packet histogram.

    The columns lambda_angstroms and delta_lambda give the centre and the width of each bin [Å]. The frequency edges of
    a bin are c / (lambda_angstroms ± delta_lambda / 2), and nu is their mean. Thus a frequency axis and an energy axis
    put the centre between the edges of the bin, and f_nu delta_nu equals f_lambda delta_lambda.
    """
    nu_high = constants.c_ang_per_s / (pl.col("lambda_angstroms") - 0.5 * pl.col("delta_lambda"))
    nu_low = constants.c_ang_per_s / (pl.col("lambda_angstroms") + 0.5 * pl.col("delta_lambda"))
    return [(0.5 * (nu_low + nu_high)).alias("nu"), (nu_high - nu_low).alias("delta_nu")]


def get_binned_lambda_frame(lambda_bin_edges: npt.NDArray[np.floating]) -> pl.DataFrame:
    """Return the centre and the width of each bin, in wavelength and in frequency."""
    edges = np.asarray(lambda_bin_edges, dtype=np.float64)
    if not (edges > 0).all():
        # a frequency edge of a bin is c / lambda, thus an edge at or below zero gives a negative or an infinite value
        msg = f"each wavelength bin edge must be above zero, got {edges.min():.4g} Å"
        raise ValueError(msg)
    return pl.DataFrame({
        "lambda_angstroms": 0.5 * (edges[:-1] + edges[1:]),
        "delta_lambda": edges[1:] - edges[:-1],
    }).with_columns(get_frequency_bin_exprs())


def get_flux_of_bins(flambda: npt.NDArray[np.floating], delta_lambda: npt.NDArray[np.floating]) -> float:
    """Return the flux of a packet histogram, which is the sum of f_lambda times the width of each wavelength bin."""
    return float(np.sum(flambda * delta_lambda))


def select_dirbins(alldirbins: list[int], requested: Sequence[int] | None) -> list[int]:
    """Return the requested direction bins. Return all the available direction bins if the caller requests none."""
    if requested is None:
        return alldirbins

    if unavailable := [dirbin for dirbin in requested if dirbin not in alldirbins]:
        msg = f"Direction bins {unavailable} are not available (have {alldirbins})"
        raise ValueError(msg)

    return list(requested)


def filter_packets_by_time(
    dfpackets: pl.LazyFrame,
    timelowdays: float,
    timehighdays: float,
    use_time: t.Literal["arrival", "emission", "escape"],
    gamma: bool,
) -> pl.LazyFrame:
    """Return the packets that the selected time keeps."""
    if use_time == "arrival":
        return dfpackets.filter(pl.col("t_arrive_d").is_between(timelowdays, timehighdays))

    if use_time == "escape":
        print(
            "  The escape time of each packet is its comoving-frame time sqrt(t_esc^2 - r^2 / c^2) at its escape"
            " position r, as ARTIS bins its comoving light curve (spectrum_lightcurve.cc)"
        )
        return dfpackets.filter(get_escape_time_cmf_days_expr().is_between(timelowdays, timehighdays))

    col_emit_time = "tdecay" if gamma else "em_time"
    mean_correction = (pl.col(col_emit_time) - pl.col("t_arrive_d") * day_to_s).mean()
    return dfpackets.filter(
        pl.col(col_emit_time).is_between(
            timelowdays * day_to_s + mean_correction, timehighdays * day_to_s + mean_correction
        )
    )


def check_time_range_inside_vpkt_window(
    vpkt_config: Mapping[str, t.Any], timemindays: float, timemaxdays: float
) -> None:
    """Raise a ValueError if the time range leaves the time window of the virtual packets in vpkt.txt.

    ARTIS writes a virtual packet only for an arrival time inside the window. The flux takes the full width of the
    time range, thus a range that leaves the window gives a low flux. With no time override, vpkt.txt takes the window
    of the constants of the ARTIS build. The file does not give that window, thus no check is possible.
    """
    if vpkt_config["time_limits_enabled"] and (
        timemindays < vpkt_config["initial_time"] or timemaxdays > vpkt_config["final_time"]
    ):
        msg = (
            f"The time range {timemindays:.2f} to {timemaxdays:.2f} days is outside the virtual packets, which "
            f"cover {vpkt_config['initial_time']} to {vpkt_config['final_time']} days"
        )
        raise ValueError(msg)


@on_model_host
def scan_spectra_from_packets(
    modelpath: Path | str,
    timelowdays: float,
    timehighdays: float,
    lambda_bin_edges: npt.NDArray[np.floating] | None = None,
    use_time: t.Literal["arrival", "emission", "escape"] = "arrival",
    maxpacketfiles: int | None = None,
    average_over_phi: bool = False,
    average_over_theta: bool = False,
    fluxfilterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None = None,
    nprocs_read_dfpackets: tuple[int, pl.DataFrame | pl.LazyFrame] | None = None,
    directionbins_are_vpkt_observers: bool = False,
    directionbins: Sequence[int] | None = None,
    gamma: bool = False,
    relnoise: bool = False,
) -> dict[int, pl.LazyFrame]:
    """Return a dict with a LazyFrame of the spectrum of each direction bin, from the packets files.

    For the real packets, the key -1 is the average over all directions. The spectrum is the mean over the time range
    from timelowdays to timehighdays. Each LazyFrame has these columns:

    - lambda_angstroms and delta_lambda (Å), the centre and the width of the bin in wavelength;
    - nu and delta_nu (Hz), the centre and the width of the bin in frequency. Each centre is the mean of the two edges
      of the bin, thus nu is not c / lambda_angstroms;
    - packetcount, the number of packets in the bin;
    - f_lambda (erg/s/cm^2/Å) and f_nu (erg/s/cm^2/Hz), the flux densities at a distance of 1 Mpc. f_lambda delta_lambda
      and f_nu delta_nu both give the flux of the bin;
    - with relnoise, relnoise = sqrt(sum(e^2)) / sum(e), where e is the energy of each packet in the bin.

    relnoise is the relative Monte Carlo noise, and it is null for a bin with no packet energy. The arguments are:

    - directionbins selects the bins, and None gives every bin. A query for each bin has a cost. Thus ask only for the
      bins that you need;
    - use_time selects the time of a packet:
      - "arrival" gives the arrival time at the observer;
      - "emission" gives the emission time, moved by the mean difference to the arrival time;
      - "escape" gives the comoving-frame escape time, with the comoving-frame energy e_cmf;
    - lambda_bin_edges gives the wavelength bins (Å). None gives the bins of spec.out or gamma_spec.out. Without that
      file, None gives 1000 default bins;
    - maxpacketfiles reads only the whole batches of 100 ranks below it, e.g. 150 reads 100 files. A value below the
      number of ranks of the first batch raises ValueError;
    - fluxfilterfunc changes f_lambda, but it does not change relnoise;
    - nprocs_read_dfpackets gives the number of ranks and the packets that the caller read, thus the call reads no
      packets file;
    - directionbins_are_vpkt_observers reads the virtual packets, and each bin is then an observer of vpkt.txt;
    - gamma reads the escaped gamma-ray packets (TYPE_GAMMA) in place of the r-packets (TYPE_RPKT).

    Before it returns, the call writes a parquet cache for each batch of packets files that has no current cache. On a
    large model, this takes many minutes. docs/data.md gives each column.
    """
    assert use_time in {"arrival", "emission", "escape"}
    if directionbins_are_vpkt_observers and use_time != "arrival":
        msg = "Virtual packet spectra support only observer arrival time"
        raise ValueError(msg)

    if lambda_bin_edges is None:
        lambda_bin_edges = get_exspec_lambda_bin_edges(modelpath=Path(modelpath), gamma=gamma)
    lambda_bin_edges = np.sort(lambda_bin_edges)
    delta_time_s = (timehighdays - timelowdays) * day_to_s

    if nprocs_read_dfpackets:
        nprocs_read, dfpackets = nprocs_read_dfpackets[0], nprocs_read_dfpackets[1].lazy()
    elif directionbins_are_vpkt_observers:
        assert not gamma
        nprocs_read, dfpackets = scan_virtual_packets(modelpath, maxpacketfiles=maxpacketfiles)
    else:
        nprocs_read, dfpackets = scan_packets(
            modelpath,
            maxpacketfiles=maxpacketfiles,
            packet_type="TYPE_ESCAPE",
            escape_type="TYPE_GAMMA" if gamma else "TYPE_RPKT",
        )

    if directionbins_are_vpkt_observers:
        vpkt_config = get_vpkt_config(Path(modelpath))
        check_time_range_inside_vpkt_window(vpkt_config, timelowdays, timehighdays)
        alldirbins = list(range(vpkt_config["nobsdirections"] * vpkt_config["nspectraperobs"]))
        dirbinsums = sum_virtual_packets_by_observer(
            dfpackets,
            select_dirbins(alldirbins, directionbins),
            vpkt_config,
            lambda obsdirindex: constants.c_ang_per_s / pl.col(f"dir{obsdirindex}_nu_rf"),
            lambda_bin_edges,
            arrivaltimerange_days=(timelowdays, timehighdays),
            sumsquares=relnoise,
        )

    else:
        alldirbins = [-1, *get_dirbins(average_over_phi=average_over_phi, average_over_theta=average_over_theta)]
        energy_column = "e_cmf" if use_time == "escape" else "e_rf"
        dfpackets = filter_packets_by_time(dfpackets, timelowdays, timehighdays, use_time, gamma).with_columns(
            lambda_angstroms_rf=constants.c_ang_per_s / pl.col("nu_rf")
        )

        dirbinsums = sum_packets_by_dirbin(
            dfpackets,
            select_dirbins(alldirbins, directionbins),
            "lambda_angstroms_rf",
            lambda_bin_edges,
            energy_column,
            average_over_phi=average_over_phi,
            average_over_theta=average_over_theta,
            sumsquares=relnoise,
        )

    # the sums of each direction bin are in the order of the wavelength bins, thus they go beside the bins
    dfbins = get_binned_lambda_frame(lambda_bin_edges)
    delta_lambda = dfbins["delta_lambda"].to_numpy()
    if fluxfilterfunc:
        print("Applying filter to ARTIS spectrum")

    dirbin_spectra: dict[int, pl.LazyFrame] = {}
    for dirbin, sums in dirbinsums.items():
        f_lambda = (
            sums.weightsums
            / delta_time_s
            * sums.solidanglefactor
            / (4 * math.pi * constants.megaparsec_to_cm**2)
            / nprocs_read
            / delta_lambda
        )
        if fluxfilterfunc:
            f_lambda = np.asarray(fluxfilterfunc(f_lambda), dtype=np.float64)
        noisecolumns = []
        if sums.weightsquaresums is not None:
            relativenoise = np.sqrt(sums.weightsquaresums) / np.where(sums.weightsums > 0.0, sums.weightsums, np.nan)
            # a bin with no packets has no noise estimate, thus the value is not available
            noisecolumns.append(pl.Series("relnoise", relativenoise).fill_nan(None))
        # f_nu takes the scale of the filtered f_lambda, because a filter does not commute with that scale
        dirbin_spectra[dirbin] = (
            dfbins
            .with_columns(pl.Series("packetcount", sums.packetcounts), *noisecolumns, pl.Series("f_lambda", f_lambda))
            .with_columns(f_nu=pl.col("f_lambda") * pl.col("delta_lambda") / pl.col("delta_nu"))
            .lazy()
        )

    return dirbin_spectra


def get_spectrum_filenames(gamma: bool, directionresolved: bool) -> list[str]:
    """Return the names of the files that can hold the spectrum of each timestep, in the order of the search.

    A model with POL_ON also writes specpol.out and specpol_res.out. The Stokes I part of these files is
    the spectrum of spec.out and spec_res.out. Thus a model folder with only the polarisation files still gives a
    spectrum.
    """
    if gamma:
        return ["gamma_spec_res.out"] if directionresolved else ["gamma_spec.out"]

    return ["spec_res.out", "specpol_res.out"] if directionresolved else ["spec.out", "specpol.out"]


def read_complete_spectrum_table(specfilename: Path, has_header: bool = True) -> pl.DataFrame:
    """Return the String columns of a text file of spectra, with no cut last line.

    sn3d writes the whole file again at each timestep, thus the file can be empty or end with a cut line.
    """
    specbytes = read_complete_lines(specfilename, content="spectrum")
    with polars_error_note(specfilename):
        # the reader counts the time columns, thus the column of a trailing space on each line must go
        dfspec = drop_trailing_null_column(
            pl.read_csv(
                io.BytesIO(specbytes),
                separator=" ",
                has_header=has_header,
                infer_schema=False,
                truncate_ragged_lines=True,
            )
        )

    if dfspec.is_empty():
        msg = (
            f"{specfilename} holds no spectrum after its line of times."
            " A run that stops while sn3d writes this file gives this"
        )
        raise ValueError(msg)
    raise_if_cut_line(dfspec, specfilename)

    return dfspec


# maxsize is small because this reads eagerly and every cached entry retains a whole spec file. A cached
# scan would hold only the query plan, thus each collect by a caller would parse the file again.
@clear_at_reload("output")
@modelpath_cache(maxsize=2)
def scan_spec(modelpath: Path, gamma: bool = False) -> pl.LazyFrame:
    """Return the angle-averaged spectra from spec.out or specpol.out, or from gamma_spec.out when gamma is set.

    The cache takes the absolute path, thus a change of the working folder gives the new model.

    Callers must not mutate the returned frame, which is shared between calls.
    """
    specfilename = firstexisting(
        get_spectrum_filenames(gamma, directionresolved=False), folder=modelpath, tryzipped=True
    )
    print(f"Reading {specfilename}")

    dfspec = read_complete_spectrum_table(specfilename)

    return (
        dfspec
        # specpol.out repeats the times for the Stokes Q and U spectra, and polars adds a suffix to each repeated
        # name. Thus the columns with no suffix are the Stokes I spectra
        .select(cs.exclude(cs.contains("_duplicated_")))
        .with_columns(pl.all().cast(pl.Float64))
        .rename({"0": "nu"})
        .lazy()
    )


# every cached entry holds a whole spec_res file, because each frame of a direction bin is a slice of one frame
@clear_at_reload("output")
@modelpath_cache(maxsize=2)
def scan_spec_res(modelpath: Path, gamma: bool = False) -> dict[int, pl.LazyFrame]:
    """Return a dict of LazyFrames of time-series spectra keyed to the viewing direction bin.

    specpol_res.out also holds the Stokes Q and U spectra, and the frames hold only the Stokes I spectra. The cache
    takes the absolute path, thus a change of the working folder gives the new model.

    Callers must not mutate the returned dict, which is shared between calls.
    """
    resfilenames = get_spectrum_filenames(gamma, directionresolved=True)
    specfilename = (
        modelpath if Path(modelpath).is_file() else firstexisting(resfilenames, folder=modelpath, tryzipped=True)
    )

    print(f"Reading {specfilename} (in scan_spec_res)")
    return {
        dirbin: split_dataframe_stokesparams(table)["I"]
        for dirbin, table in scan_dirbin_time_tables(specfilename).items()
    }


def read_emission_absorption_file(emabsfilename: Path) -> pl.DataFrame:
    """Read emission.out, emissionpol.out, emissiontrue.out, or absorption.out into a DataFrame.

    The viewer of plotspectra draws many time ranges from one file. For a 3D kilonova model, plotspectra used
    0.4 s to parse the file for each plot. The cache holds an emission file and an absorption file, which use
    300 MB for that model. A running simulation writes the file again, thus the state of the file is part of the
    key of the cache.
    """
    return read_emission_absorption_file_cached(emabsfilename, get_file_state(Path(emabsfilename)))


@lru_cache(maxsize=2)
def read_emission_absorption_file_cached(emabsfilename: Path, filestate: tuple[int, int, int, int]) -> pl.DataFrame:
    """Read an emission or absorption file with the state of the file that get_file_state gives."""
    *_, filesize = filestate
    print(f" Reading {emabsfilename} ({filesize / 1024 / 1024:.2f} MiB)")

    dfemabs = pl.scan_csv(
        polars_source(emabsfilename), separator=" ", has_header=False, infer_schema_length=0, glob=False
    ).with_columns(pl.all().cast(pl.Float32, strict=True))

    return drop_trailing_null_column(dfemabs).collect()


def get_weighted_mean_spectrum(
    dftimes: pl.LazyFrame,
    timesteps: range,
    weights: Sequence[float],
    fluxfilterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None,
    sortcolumn: str,
) -> pl.LazyFrame:
    """Return nu, the weighted mean f_nu of the time columns of the timesteps, lambda_angstroms, and f_lambda.

    The first column of dftimes holds nu, and the column of each timestep follows. The filter changes f_nu before the
    calculation of f_lambda.
    """
    dfspectrum = dftimes.select(
        pl.col("nu"),
        (
            pl.sum_horizontal(cs.by_index(timestep + 1) * weights[timestep] for timestep in timesteps)
            / sum(weights[timesteps.start : timesteps.stop])
        ).alias("f_nu"),
    ).with_columns(lambda_angstroms=constants.c_ang_per_s / pl.col("nu"))

    if fluxfilterfunc:
        dfspectrum = dfspectrum.with_columns(pl.col("f_nu").map_batches(fluxfilterfunc, return_dtype=pl.self_dtype()))

    return dfspectrum.with_columns(f_lambda=pl.col("f_nu") * pl.col("nu") / pl.col("lambda_angstroms")).sort(sortcolumn)


@on_model_host
def scan_spectra(
    modelpath: Path,
    timestepmin: int,
    timestepmax: int | None = None,
    fluxfilterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None = None,
    average_over_theta: bool = False,
    average_over_phi: bool = False,
    gamma: bool = False,
    directionbins: Sequence[int] | None = None,
) -> dict[int, pl.LazyFrame]:
    """Return the emergent ultraviolet, optical, and infrared (UVOIR) spectra, one LazyFrame for each direction bin.

    The key -1 is the average over all directions from spec.out or specpol.out. Each LazyFrame has these columns:

    - nu (Hz) and lambda_angstroms (Å), the frequency and the wavelength of the bin;
    - f_nu (erg/s/cm^2/Hz) and f_lambda (erg/s/cm^2/Å), the flux at a distance of 1 Mpc.

    directionbins selects the bins, and None gives every bin. A 3D model has 100 bins in spec_res.out, and a remote
    model sends each bin through ssh, thus a caller asks for its own bins. A request of bin -1 alone reads no
    spec_res.out. A requested bin that the model does not have is not in the result, thus a caller tests for it.

    The flux is the mean of the fluxes of the timesteps from timestepmin to timestepmax (inclusive). The weight of each
    timestep is its width Δt. A timestepmax of None or below 0 gives the timestep timestepmin alone. gamma reads
    gamma_spec.out in place of spec.out. fluxfilterfunc changes f_nu before the calculation of f_lambda.

    The call reads the text files, and it writes no cache to the disk. artistools keeps the last two spectrum files of
    each kind in memory. docs/data.md gives each column.
    """
    if timestepmax is None or timestepmax < 0:
        timestepmax = timestepmin

    # the timestep -1 selected the nu column and divided by the empty sum of the widths, thus the flux was infinite.
    # A timestep below -1 selected the column of a late timestep, thus the flux was finite and wrong
    if timestepmin < 0:
        msg = (
            f"Timestep {timestepmin} is not in this model. The timesteps start at 0, and the timestep -1 of"
            " get_time_range shows a time range outside the model"
        )
        raise ValueError(msg)
    if timestepmin > timestepmax:
        msg = f"The first timestep {timestepmin} is after the last timestep {timestepmax}"
        raise ValueError(msg)

    check_averaging_angles(average_over_phi, average_over_theta)

    specdata_alltimesteps: dict[int, pl.LazyFrame] = {}
    readsresbins = directionbins is None or any(dirbin >= 0 for dirbin in directionbins)
    if readsresbins:
        with suppress(FileNotFoundError):
            # the direction-resolved file must match the packet type of the spherically averaged one below,
            # otherwise the dirbins would silently hold UVOIR spectra while dirbin -1 holds gamma spectra
            res_specdata = scan_spec_res(modelpath, gamma=gamma)
            if average_over_theta:
                res_specdata = average_direction_bins(res_specdata, overangle="theta")
            if average_over_phi:
                res_specdata = average_direction_bins(res_specdata, overangle="phi")
            specdata_alltimesteps |= res_specdata

    # spherically averaged spectra
    try:
        specdata_alltimesteps[-1] = scan_spec(modelpath=modelpath, gamma=gamma)

    except FileNotFoundError as e:
        if not specdata_alltimesteps:
            # the direction bins of spec_res.out can still give a plot. Thus only a model folder with no spectrum file
            # fails here
            absentfiles = get_spectrum_filenames(gamma, directionresolved=False)
            if readsresbins:
                absentfiles += get_spectrum_filenames(gamma, directionresolved=True)
            msg = f"{modelpath} holds none of these files: {', '.join(absentfiles)}"
            raise FileNotFoundError(msg) from e

    arr_tdelta = get_timestep_times(modelpath, loc="delta")
    specdataout: dict[int, pl.LazyFrame] = {}
    for dirbin in specdata_alltimesteps if directionbins is None else set(specdata_alltimesteps) & set(directionbins):
        # ARTIS writes one column for each timestep that ran, thus the file of a run that stopped early holds fewer
        # columns. The first column holds the frequencies
        ntimesteps_infile = len(specdata_alltimesteps[dirbin].collect_schema()) - 1
        if timestepmax >= ntimesteps_infile:
            specfilename = firstexisting(
                get_spectrum_filenames(gamma, directionresolved=dirbin >= 0), folder=modelpath, tryzipped=True
            )
            msg = (
                f"{specfilename} holds the timesteps 0 to {ntimesteps_infile - 1}, thus it has no spectrum of timestep"
                f" {timestepmax}. ARTIS writes only the timesteps that ran, thus the run had not reached timestep"
                f" {timestepmax} when it wrote this file"
            )
            raise ValueError(msg)

        specdataout[dirbin] = get_weighted_mean_spectrum(
            specdata_alltimesteps[dirbin],
            range(timestepmin, timestepmax + 1),
            arr_tdelta,
            fluxfilterfunc,
            sortcolumn="nu" if gamma else "lambda_angstroms",
        )

    if fluxfilterfunc:
        print("Applying filter to ARTIS spectrum")

    return specdataout


@on_model_host
def make_virtual_spectra_summed_file(modelpath: Path | str) -> None:
    """Sum the per-rank virtual packet spectra into one vspecpol_total file per observer direction."""
    nprocs = get_nprocs(modelpath)
    print("nprocs", nprocs)
    vpktconfig = get_vpkt_config(Path(modelpath))
    nvirtual_spectra = vpktconfig["nobsdirections"] * vpktconfig["nspectraperobs"]
    print(
        f"nobsdirections {vpktconfig['nobsdirections']} nspectraperobs {vpktconfig['nspectraperobs']} (total observers:"
        f" {nvirtual_spectra})"
    )
    # one running sum for each observer, thus the frames of every rank do not stay in memory together
    fluxsum_of_spec: dict[int, npt.NDArray[np.floating]] = {}
    firstrank_of_spec: dict[int, pl.DataFrame] = {}
    for mpirank, vspecpolpath in enumerate(get_vspecpol_rank_files(modelpath)):
        print(f"Reading rank {mpirank} filename {vspecpolpath}")

        # a column of the first rank with integers only, e.g. "2" and "0", got an integer type. The sum then stopped,
        # or it cut the flux of the other ranks to an integer
        vspecpol_data_alldirs = drop_trailing_null_column(
            pl.read_csv(polars_source(vspecpolpath), separator=" ", has_header=False, infer_schema=False, glob=False)
        ).cast(pl.Float64)

        vspecpol_data = {k: v.collect() for k, v in split_multitable_dataframe(vspecpol_data_alldirs).items()}
        assert len(vspecpol_data) == nvirtual_spectra

        for specindex, dfrank in vspecpol_data.items():
            # the first row holds the times and the first column holds the frequencies, thus the sum
            # takes the flux block below and right of them
            fluxblock = dfrank[1:, 1:].to_numpy()
            if specindex in fluxsum_of_spec:
                fluxsum_of_spec[specindex] += fluxblock
            else:
                fluxsum_of_spec[specindex] = fluxblock.copy()
                firstrank_of_spec[specindex] = dfrank

    for spec_index, fluxsum in fluxsum_of_spec.items():
        dffirst = firstrank_of_spec[spec_index]
        dfflux = pl.DataFrame(fluxsum, schema=list(dffirst.schema.items())[1:]).insert_column(0, dffirst[1:, 0])
        dfvspecpol = pl.concat([dffirst[0], dfflux])

        outfile = Path(modelpath, f"vspecpol_total-{spec_index}.out")
        # a write that stops early must not leave a short file, which a later read takes with no error
        write_file_atomic(outfile, partial(dfvspecpol.write_csv, separator=" ", include_header=False))
        for oldfile in get_file_copies(outfile):
            if oldfile != outfile and oldfile.is_file():
                oldfile.unlink()
        print_saved(outfile)


def get_vspecpol_rank_files(modelpath: Path | str) -> list[Path]:
    """Return the file of the virtual packet spectra of each MPI rank, which make_virtual_spectra_summed_file sums.

    A restarted run reads the sums of the run before it, thus the newest complete set of files holds the complete
    sums. A folder is complete if it holds a file for each rank. The search covers the model folder, the job
    folders, and the folder vspecpol in each, where ARTIS writes the files since 2026-09-27. A subfolder
    with an input.txt is a different model. Of the complete folders, the folder with the newest file applies. If two
    folders have the same time, the newest job folder applies.
    """
    modelfolder = Path(modelpath)
    subfolders_newest_first = list(reversed(get_run_subfolders(modelfolder)[:-1]))
    # a dict keeps the first place of the folder vspecpol of the model folder, which is also a subfolder
    searchfolders = dict.fromkeys(
        searchfolder
        for folder in (*subfolders_newest_first, modelfolder)
        for searchfolder in (folder, folder / "vspecpol")
    )
    nprocs = get_nprocs(modelfolder)
    completerankfiles = []
    for folder in searchfolders:
        rankfiles = [
            rankfile
            for mpirank in range(nprocs)
            if (
                rankfile := firstexisting_or_none(
                    [f"vspecpol_{mpirank:04d}.out", f"vspecpol_{mpirank}-0.out"], folder=folder, search_subfolders=False
                )
            )
            is not None
        ]
        if len(rankfiles) == nprocs:
            completerankfiles.append(rankfiles)
    if not completerankfiles:
        msg = f"No job folder of {modelfolder} holds a vspecpol_NNNN.out file for each of the {nprocs} MPI ranks"
        raise FileNotFoundError(msg)

    def get_newest_mtime(rankfiles: list[Path]) -> float:
        return max(rankfile.stat().st_mtime for rankfile in rankfiles)

    # max takes the first of equal values, which is the newest job folder
    return max(completerankfiles, key=get_newest_mtime)


def vspecpol_total_is_older_than_its_rank_files(modelpath: Path, totalfile: Path) -> bool:
    """Return True if a rank file of the virtual packet spectra is newer than a vspecpol_total file.

    A continued run, e.g. after an increase of timestep_finish, writes the rank files again. The old sum then has no
    flux after the first stop. A model folder with no rank files, e.g. a copy with the totals alone, keeps them.
    """
    try:
        rankfiles = get_vspecpol_rank_files(modelpath)
    except (FileNotFoundError, IndexError, ValueError):
        return False
    totalmtime = totalfile.stat().st_mtime
    return any(rankfile.stat().st_mtime > totalmtime for rankfile in rankfiles)


def get_vspecpol_total_file(modelpath: Path | str, totalname: str) -> Path:
    """Return a vspecpol_total file of the model folder, after a new sum if the file is absent or old.

    The function sums the rank files if the file does not exist or if a rank file is newer. One sum writes the files of
    all the observers. A subfolder can hold the totals of a different model, thus the search stays in the model folder.
    """
    specfilename = firstexisting_or_none(totalname, folder=modelpath, tryzipped=True, search_subfolders=False)
    if specfilename is None:
        print(f"{totalname} does not exist, thus the command sums the rank files of the virtual packets")
        make_virtual_spectra_summed_file(modelpath=modelpath)
    elif vspecpol_total_is_older_than_its_rank_files(Path(modelpath), specfilename):
        print_warning(
            f"{specfilename} is older than a rank file of the virtual packets,"
            " thus the command sums the rank files again"
        )
        make_virtual_spectra_summed_file(modelpath=modelpath)

    return firstexisting(totalname, folder=modelpath, tryzipped=True, search_subfolders=False)


def get_vpkt_settings_of_average(vpktconfig: Mapping[str, t.Any]) -> dict[str, npt.NDArray[np.float64]]:
    """Return the settings of vpkt.txt that two models of an average must share, each as an array.

    A unit vector gives each direction, thus phi 0 and phi 360, or two values of phi at a pole, give one direction.
    """
    costheta = np.asarray(vpktconfig["cos_theta"], dtype=np.float64)
    phi_radians = np.radians(np.asarray(vpktconfig["phi"], dtype=np.float64))
    sintheta = np.sqrt(np.clip(1.0 - costheta**2, 0.0, None))
    timewindow = (
        [1.0, vpktconfig["initial_time"], vpktconfig["final_time"]] if vpktconfig["time_limits_enabled"] else [0.0]
    )
    return {
        "observer directions": np.column_stack((
            sintheta * np.cos(phi_radians),
            sintheta * np.sin(phi_radians),
            costheta,
        )),
        "opacity choices": np.asarray(vpktconfig["z_excludelist"], dtype=np.float64),
        "time window": np.asarray(timewindow, dtype=np.float64),
        "wavelength ranges": np.asarray(vpktconfig["custom_lambda_ranges"], dtype=np.float64).ravel(),
    }


def check_models_have_the_same_observers(modelpaths: Sequence[Path]) -> None:
    """Raise ValueError if the vpkt.txt files of the models give different observers, time windows, or wavelengths.

    The index of a vspecpol file gives the direction and the opacity choice by their place in vpkt.txt. Thus the files
    with the same index hold the same observer only if each model has the same list. ARTIS writes no virtual packet
    outside the time window and the wavelength ranges, thus a different window gives a wrong average.
    """
    modelpaths_noconfig = [str(modelpath) for modelpath in modelpaths if not Path(modelpath, "vpkt.txt").is_file()]
    if modelpaths_noconfig:
        print_warning(
            f"No vpkt.txt in {', '.join(modelpaths_noconfig)}, thus the average assumes that each model has the same"
            " observer directions and opacity choices in the same order"
        )

    config_of_model = {
        str(modelpath): get_vpkt_config(Path(modelpath))
        for modelpath in modelpaths
        if str(modelpath) not in modelpaths_noconfig
    }
    for (previouspath, previousconfig), (modelpath, config) in itertools.pairwise(config_of_model.items()):
        previoussettings = get_vpkt_settings_of_average(previousconfig)
        for description, values in get_vpkt_settings_of_average(config).items():
            # a difference of 1e-3 comes from the rounding of the same value
            if values.shape != previoussettings[description].shape or not np.allclose(
                values, previoussettings[description], rtol=0.0, atol=1e-3
            ):
                msg = (
                    f"The vpkt.txt files of {previouspath} and {modelpath} give different {description}."
                    " The average needs the same settings in each model"
                )
                raise ValueError(msg)


def make_averaged_vspecfiles(modelpaths: Sequence[Path]) -> None:
    """Average the vspecpol_total files of several models into one vspecpol_averaged file per observer direction.

    The first model gives the observer directions, and it gets the output files. The directions are those of its
    totals and of its vpkt.txt. The function sums the rank files of a model if a total is absent or old, as a plot of
    the virtual packets does. A copy with no rank files keeps its totals, and the average leaves out an observer with
    no total in a model. Then the function examines the time grid and the frequency grid of each observer before it
    writes the first file.
    """
    remotepaths = [str(modelpath) for modelpath in modelpaths if is_remote_path(modelpath)]
    if remotepaths:
        msg = (
            "--averagevspecpolfiles reads and writes the files of each model folder on this computer, thus it takes no"
            f" remote model: {', '.join(remotepaths)}"
        )
        raise ValueError(msg)

    check_models_have_the_same_observers(modelpaths)

    # a plain file and its compressed sibling give one observer direction. A name such as vspecpol_total-0-old.out is
    # not a total
    observer_indices = {
        int(match.group(1))
        for vspecfile in Path(modelpaths[0]).glob("vspecpol_total-*.out*")
        if (match := re.fullmatch(r"vspecpol_total-(\d+)\.out(?:\.gz|\.xz|\.zst)?", vspecfile.name))
    }
    if not observer_indices or Path(modelpaths[0], "vpkt.txt").is_file():
        vpktconfig = get_vpkt_config(Path(modelpaths[0]))
        observer_indices |= set(range(vpktconfig["nobsdirections"] * vpktconfig["nspectraperobs"]))

    def get_mtime_of_total(totalfile: Path) -> float:
        """Return the time stamp of a total file, or minus infinity for an absent file."""
        existingfile = firstexisting_or_none(
            totalfile.name, folder=totalfile.parent, tryzipped=True, search_subfolders=False
        )
        return -math.inf if existingfile is None else existingfile.stat().st_mtime

    for modelpath in modelpaths:
        # an absent total or the oldest total decides if a sum is necessary, because one sum writes all the totals
        totalfiles = [Path(modelpath, f"vspecpol_total-{observer_index}.out") for observer_index in observer_indices]
        try:
            get_vspecpol_total_file(modelpath, min(totalfiles, key=get_mtime_of_total).name)
        except FileNotFoundError as error:
            print_warning(
                f"The command cannot sum the rank files of {modelpath}, thus it uses the totals of the folder"
            )
            print(f"  {error}")

    def has_total(modelpath: Path, observer_index: int) -> bool:
        """Return whether the model folder has the total of the observer, plain or compressed."""
        totalname = f"vspecpol_total-{observer_index}.out"
        return firstexisting_or_none(totalname, folder=modelpath, tryzipped=True, search_subfolders=False) is not None

    for observer_index in sorted(observer_indices):
        if modelpaths_nototal := [str(path) for path in modelpaths if not has_total(path, observer_index)]:
            print_warning(
                f"The average leaves out observer {observer_index}, because these model folders have no"
                f" vspecpol_total-{observer_index}.out: {', '.join(modelpaths_nototal)}"
            )
            observer_indices.remove(observer_index)
    if not observer_indices:
        msg = "No observer has a vspecpol_total file in each model folder, thus the command writes no average"
        raise FileNotFoundError(msg)

    # the times have 6 significant figures in the file, thus two equal grids can differ by 5e-6.
    # Two adjacent bins of a grid differ by more than 1e-3
    grid_rtol = 1e-5

    averaged_of_observer: dict[int, npt.NDArray[np.float64]] = {}
    for observer_index in sorted(observer_indices):
        # read_wsv reads a compressed sibling only when the plain file does not exist
        vspecpaths = [Path(modelpath, f"vspecpol_total-{observer_index}.out") for modelpath in modelpaths]
        vspecarrays = [read_wsv(vspecpath, has_header=False).cast(pl.Float64).to_numpy() for vspecpath in vspecpaths]
        averaged = vspecarrays[0].copy()
        for vspecpath, values in zip(vspecpaths[1:], vspecarrays[1:], strict=True):
            if (
                values.shape != averaged.shape
                or not np.allclose(values[0], averaged[0], rtol=grid_rtol, atol=0.0)
                or not np.allclose(values[:, 0], averaged[:, 0], rtol=grid_rtol, atol=0.0)
            ):
                msg = (
                    f"The time or frequency grid of {vspecpath} differs from {vspecpaths[0]} "
                    f"(relative tolerance {grid_rtol:g})"
                )
                raise ValueError(msg)
        # the first row (times) and first column (frequencies) are labels shared by all models, so average the rest
        averaged[1:, 1:] = np.mean([arr[1:, 1:] for arr in vspecarrays], axis=0)
        averaged_of_observer[observer_index] = averaged

    for observer_index, averaged in averaged_of_observer.items():
        outfile = Path(modelpaths[0], f"vspecpol_averaged-{observer_index}.out")
        pl.DataFrame(averaged).write_csv(outfile, separator=" ", include_header=False)
        print_saved(outfile)


def name_repeated_columns(colnames: Sequence[str]) -> list[str]:
    """Return the names with a _duplicated_<n> suffix on each repeat, as polars names a repeated header.

    split_dataframe_stokesparams reads those suffixes. Thus a file with no header row must get the
    same names as a file that polars reads with a header row.
    """
    countofname: dict[str, int] = {}
    newcolnames: list[str] = []
    for name in colnames:
        count = countofname.get(name, 0)
        countofname[name] = count + 1
        newcolnames.append(name if count == 0 else f"{name}_duplicated_{count - 1}")

    return newcolnames


def scan_dirbin_time_tables(specfilename: Path) -> dict[int, pl.LazyFrame]:
    """Return the table of each direction bin of spec_res.out or specpol_res.out, with the times as the column names.

    The first row of each table holds the times. specpol_res.out repeats them for the Q and the U block, and
    name_repeated_columns gives each repeat the suffix that split_dataframe_stokesparams reads. The function collects
    the file one time, because each collect call of a lazy frame reads the file again.
    """
    dirbintables: dict[int, pl.LazyFrame] = {}
    for dirbin, table in split_multitable_dataframe(
        read_complete_spectrum_table(specfilename, has_header=False)
    ).items():
        oldcolnames = table.collect_schema().names()
        timerow = [str(value) for value in table.select(pl.all().slice(0, 1)).collect().row(0)]
        dirbintables[dirbin] = (
            table
            .select(pl.all().slice(offset=1))
            .with_columns(pl.all().cast(pl.Float64))
            .rename(dict(zip(oldcolnames, name_repeated_columns(timerow), strict=True)))
        )

    return dirbintables


# maxsize is small because each entry holds a whole specpol_res.out file. A caller reads one direction
# bin at a time, thus a cache miss on each call would parse the file again for every bin.
@clear_at_reload("output")
@modelpath_cache(maxsize=2)
def scan_specpol_res(modelpath: Path) -> dict[int, pl.LazyFrame]:
    """Return the table of each direction bin of specpol_res.out, with the times as the column names.

    The cache takes the absolute path, thus a change of the working folder gives the new model. A caller collects the
    I, the Q, and the U frame of each direction bin. Do not change a frame of the returned dict. Every caller shares
    the same object.
    """
    specfilename = firstexisting("specpol_res.out", folder=modelpath, tryzipped=True)
    print(f"Reading {specfilename}")
    return scan_dirbin_time_tables(specfilename)


@on_model_host
def scan_specpol_data(modelpath: Path, dirbin: int = -1) -> dict[str, pl.LazyFrame]:
    """Return the I, Q, and U spectra of one direction bin.

    specpol.out holds the spherically averaged spectra, which dirbin -1 selects. specpol_res.out holds
    one table for each direction bin, in the layout of spec_res.out.
    """
    if dirbin == -1:
        specfilename = firstexisting("specpol.out", folder=modelpath, tryzipped=True)
        print(f"Reading {specfilename}")
        specdata = read_complete_spectrum_table(specfilename).lazy().with_columns(pl.all().cast(pl.Float64))

        return split_dataframe_stokesparams(specdata)

    tables = scan_specpol_res(modelpath)
    if dirbin not in tables:
        msg = f"specpol_res.out of {modelpath} holds {len(tables)} direction bins, and not bin {dirbin}"
        raise ValueError(msg)

    return split_dataframe_stokesparams(tables[dirbin])


# maxsize is small because this reads eagerly and every cached entry retains a whole vspecpol_total file.
# Callers collect the frames once per timestep, so a cache miss on each call would parse the file again.
@clear_at_reload("output")
@modelpath_cache(maxsize=2)
@on_model_host
def scan_vspecpol_data(modelpath: Path, vspecindex: int) -> dict[str, pl.LazyFrame]:
    """Return the I, Q, and U virtual packet spectra of one observer, summing the per-rank files if needed.

    Do not change the returned dict. Every caller shares it.
    """
    specfilename = get_vspecpol_total_file(modelpath, f"vspecpol_total-{vspecindex}.out")

    print(f"Reading {specfilename}")
    specdata = pl.read_csv(polars_source(specfilename), separator=" ", has_header=True, glob=False)

    return split_dataframe_stokesparams(specdata)


def split_dataframe_stokesparams(specdata: pl.DataFrame | pl.LazyFrame) -> dict[str, pl.LazyFrame]:
    """Split the data of specpol*.out or vspecpol*.out into one LazyFrame for each Stokes parameter.

    The files repeat the table for the Stokes parameters I, Q, and U.
    """
    specdata = specdata.rename({specdata.collect_schema().names()[0]: "nu"}).lazy()
    return {
        "I": specdata.select(cs.exclude(cs.contains("_duplicated_"))),
        "Q": specdata.select(
            pl.col("nu"), cs.ends_with("_duplicated_0").name.map(lambda x: x.removesuffix("_duplicated_0"))
        ),
        "U": specdata.select(
            pl.col("nu"), cs.ends_with("_duplicated_1").name.map(lambda x: x.removesuffix("_duplicated_1"))
        ),
    }


# the file gives the middle times of the virtual packet spectra with 6 significant figures, thus the rebuilt edges
# have a relative error of about 1e-5. Two adjacent edges differ by much more than 1e-4
VSPECPOL_TIME_RTOL = 1e-4


def get_vspecpol_time_bin_edges(timemids: Sequence[float]) -> npt.NDArray[np.float64] | None:
    """Return the edges of the time bins of the virtual packet spectra [d], from the middle times of the bins.

    ARTIS gives the virtual packet spectra logarithmic time bins, and the file gives the arithmetic middle of each bin
    (vpkt.cc). A bin from t to r t has the middle t (1 + r) / 2, which is above its geometric centre. Thus the
    nearest middle time does not always give the bin that holds a time. One middle time gives no ratio r, and the
    function then gives None.
    """
    if len(timemids) < 2:
        return None
    middletimes = np.asarray(timemids, dtype=np.float64)
    ratio = (middletimes[-1] / middletimes[0]) ** (1.0 / (len(middletimes) - 1))
    loweredges = 2.0 * middletimes / (1.0 + ratio)
    return np.append(loweredges, loweredges[-1] * ratio)


def get_vspecpol_time_bin_index(timemids: Sequence[float], time_days: float, side: t.Literal["left", "right"]) -> int:
    """Return the index of the time bin of the virtual packet spectra that holds time_days.

    side="right" gives a time on an edge to the later bin. side="left" gives it to the earlier bin, e.g. for the end
    of a range. A time outside the bins gives the first or the last bin. A time near an edge counts as on the edge,
    because the rebuilt edges carry the error of the rounded middle times.
    """
    edges = get_vspecpol_time_bin_edges(timemids)
    if edges is None:
        return 0
    nearestedge = float(edges[np.argmin(np.abs(edges - time_days))])
    if math.isclose(nearestedge, time_days, rel_tol=VSPECPOL_TIME_RTOL):
        time_days = nearestedge
    return int(np.clip(np.searchsorted(edges, time_days, side=side) - 1, 0, len(timemids) - 1))


def get_vspecpol_bins_inside_vpkt_window(timemids: Sequence[float], vpkt_config: Mapping[str, t.Any]) -> list[int]:
    """Return the indices of the time bins of the virtual packet spectra that lie fully inside the window of vpkt.txt.

    ARTIS writes a virtual packet only for an arrival time inside the window (vpkt.cc). It divides the flux of a bin by
    the full width of the bin. Thus a bin outside the window has no flux, and a bin across an edge of the window
    has a flux that is too low. With no time override, vpkt.txt takes the window of the constants of the ARTIS build,
    and each bin stays.
    """
    if not vpkt_config["time_limits_enabled"]:
        return list(range(len(timemids)))
    windowstart, windowend = float(vpkt_config["initial_time"]), float(vpkt_config["final_time"])
    edges = get_vspecpol_time_bin_edges(timemids)
    if edges is None:
        return [index for index, timemid in enumerate(timemids) if windowstart <= timemid <= windowend]
    return [
        index
        for index in range(len(timemids))
        if edges[index] >= windowstart * (1.0 - VSPECPOL_TIME_RTOL)
        and edges[index + 1] <= windowend * (1.0 + VSPECPOL_TIME_RTOL)
    ]


def check_time_range_overlaps_time_bins(
    timemids: Sequence[float], timemin: float, timemax: float, filedescription: str
) -> None:
    """Stop if no time bin of a spectrum file overlaps the time range. Warn if the time range goes past the bins.

    The file gives the middle time of each bin, and get_vspecpol_time_bin_edges gives the edges. A caller takes the
    bin that holds a time, or the first or the last bin for a time outside every bin. Thus such a time gave the
    spectrum of that bin, and the label gave the requested time.
    """
    edges = get_vspecpol_time_bin_edges(timemids)
    if edges is None:
        # one middle time gives no width of the bin
        return

    # the rebuilt outer edges carry the error of the rounded middle times, thus a time on an outer edge stays inside
    firstbinstart = float(edges[0]) * (1.0 - VSPECPOL_TIME_RTOL)
    lastbinend = float(edges[-1]) * (1.0 + VSPECPOL_TIME_RTOL)
    rangetext = f"{timemin:.2f} days" if timemin == timemax else f"{timemin:.2f} to {timemax:.2f} days"
    if timemax < firstbinstart or timemin > lastbinend:
        msg = (
            f"The time bins of {filedescription} cover {firstbinstart:.2f} to {lastbinend:.2f} days, thus no bin holds"
            f" {rangetext}"
        )
        raise ValueError(msg)

    if timemin < firstbinstart or timemax > lastbinend:
        print_warning(
            f"The time bins of {filedescription} cover {firstbinstart:.2f} to {lastbinend:.2f} days, thus the spectrum"
            f" holds only a part of {rangetext}"
        )


def get_vspecpol_time_bins_of_range(
    timemids: Sequence[float], timemin: float, timemax: float, filedescription: str
) -> range:
    """Return the indices of the time bins of the virtual packet spectra that overlap the range timemin to timemax.

    If timemin is on a bin edge, the range starts with the later bin. If timemax is on a bin edge, the range ends
    with the earlier bin. Thus a range that ends on the lower edge of a bin does not hold that bin.
    """
    check_time_range_overlaps_time_bins(timemids, timemin, timemax, filedescription)
    firstbin = get_vspecpol_time_bin_index(timemids, timemin, side="right")
    lastbin = max(firstbin, get_vspecpol_time_bin_index(timemids, timemax, side="left"))
    return range(firstbin, lastbin + 1)


def get_vspecpol_bin_range_inside_vpkt_window(
    modelpath: Path, timemids: Sequence[float], timestepmin: int, timestepmax: int
) -> tuple[int, int]:
    """Return the first and the last selected time bin of the virtual packet spectra inside the window of vpkt.txt.

    The function leaves out a bin at an end of the range that is not fully inside the window, and it warns about it.
    It raises a ValueError if no selected bin is fully inside the window.
    """
    vpkt_config = get_vpkt_config(modelpath)
    insidebins = set(get_vspecpol_bins_inside_vpkt_window(timemids, vpkt_config))
    selectedbins = [index for index in range(timestepmin, timestepmax + 1) if index in insidebins]
    if not selectedbins:
        msg = (
            f"The time bins from {timemids[timestepmin]} to {timemids[timestepmax]} days are"
            f" outside the virtual packets, which cover {vpkt_config['initial_time']} to {vpkt_config['final_time']}"
            " days. ARTIS writes a virtual packet only inside the time window of vpkt.txt"
        )
        raise ValueError(msg)
    if len(selectedbins) < timestepmax - timestepmin + 1:
        print_warning(
            f"The virtual spectrum leaves out {timestepmax - timestepmin + 1 - len(selectedbins)} time bins, because"
            f" they are not fully inside the time window {vpkt_config['initial_time']} to"
            f" {vpkt_config['final_time']} days of vpkt.txt"
        )
    return selectedbins[0], selectedbins[-1]


def scan_vspecpol_spectrum(
    modelpath: Path | str,
    timeavg: float,
    angle: int,
    *,
    stokesparam: str = "I",
    fluxfilterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None = None,
    timemin: float | None = None,
    timemax: float | None = None,
) -> pl.LazyFrame:
    """Return the virtual packet spectrum of one observer, as a mean over the timesteps around timeavg.

    timemin and timemax give a mean over a range of times in place of the single time timeavg. A
    caller that needs the spectrum at one time must leave them out. One point of a light curve is
    such a case.
    """
    vspecdata = scan_vspecpol_data(vspecindex=angle, modelpath=Path(modelpath))[stokesparam]

    arr_tmid = [float(i) for i in vspecdata.collect_schema().names()[1:]]

    timerangelow, timerangehigh = (timeavg, timeavg) if timemin is None or timemax is None else (timemin, timemax)
    timebins = get_vspecpol_time_bins_of_range(
        arr_tmid, timerangelow, timerangehigh, f"vspecpol_total-{angle}.out of {modelpath}"
    )
    timestepmin, timestepmax = get_vspecpol_bin_range_inside_vpkt_window(
        Path(modelpath), arr_tmid, timebins.start, timebins.stop - 1
    )

    timelower = arr_tmid[timestepmin]
    timeupper = arr_tmid[timestepmax]
    print(f" vpacket spectrum timesteps {timestepmin} ({timelower}d) to {timestepmax} ({timeupper}d)")
    if timestepmax > timestepmin:
        print("  The mean weights each virtual spectrum by the width of its logarithmic time bin (ARTIS vpkt.cc)")

    if fluxfilterfunc:
        print("Applying filter to ARTIS spectrum")
    # ARTIS gives the virtual spectra logarithmic time bins (vpkt.cc), thus the width of each bin is proportional to
    # its middle time, and the middle times are the weights of the mean
    return get_weighted_mean_spectrum(
        vspecdata, range(timestepmin, timestepmax + 1), arr_tmid, fluxfilterfunc, sortcolumn="lambda_angstroms"
    )


def get_emabs_timeblock_count(dfemabs: pl.DataFrame, n_nu: int, n_timesteps: int, emabsfilename: str) -> int:
    """Get the number of time blocks per frequency bin in an emission or absorption file.

    These files store one row per (frequency, time) pair with time varying fastest, so this is the stride between
    consecutive rows of the same frequency bin. Polarisation files hold the I, Q, and U components, giving three time
    blocks per timestep instead of one.
    """
    nrows = dfemabs.height
    if nrows % n_nu != 0:
        msg = f"{emabsfilename}: row count {nrows} is not a multiple of the {n_nu} frequency bins"
        raise ValueError(msg)

    n_timeblocks = nrows // n_nu
    if n_timeblocks not in {n_timesteps, 3 * n_timesteps}:
        msg = (
            f"{emabsfilename}: got {n_timeblocks} time blocks per frequency bin, expected {n_timesteps} timesteps"
            f" or {3 * n_timesteps} for a polarisation file"
        )
        raise ValueError(msg)

    return n_timeblocks


def get_emabs_average(
    dfemabs_of_dbin: Mapping[int, pl.DataFrame], timesteps: range, arr_tdelta: Sequence[float], n_nu: int
) -> npt.NDArray[np.float64]:
    """Return f_nu of each column of an emission or absorption file, with the shape (frequency bin, column).

    The mean takes each timestep with its duration as the weight, and each direction bin with an equal weight. A
    slice of a DataFrame with a step runs one polars collect. One slice for each of the 970 series of a 3D kilonova
    model took 1.3 s, thus one gather takes the rows of every series.
    """
    tdeltas = np.array([arr_tdelta[timestep] for timestep in timesteps], dtype=np.float64)
    total = np.zeros((n_nu, next(iter(dfemabs_of_dbin.values())).width), dtype=np.float64)
    for dfemabs in dfemabs_of_dbin.values():
        # the frequency varies slowest, thus the row of a frequency bin and a timestep is nu * timeblocks + timestep.
        # Each frame gives its own count, because a polarisation file holds three blocks for each timestep
        timeblocks = dfemabs.height // n_nu
        rowindices = np.arange(n_nu)[:, np.newaxis] * timeblocks + np.array(timesteps)[np.newaxis, :]
        rows = dfemabs[rowindices.ravel()].to_numpy().reshape(n_nu, len(timesteps), -1)
        # the float64 weights make einsum sum in float64, with no float64 copy of the float32 rows
        total += np.einsum("t,ntc->nc", tdeltas, rows)

    return total / (tdeltas.sum() * len(dfemabs_of_dbin))


# the emission files and the spectrum files round each value to 6 significant figures. Thus the sum of the series of
# emissiontrue.out or emission.out differs from spec.out by a maximum of 1e-5 in each bin. The test models give 8.3e-6
MIN_NOTSET_FLUX_FRACTION: t.Final = 1e-5


def get_notset_emission(
    modelpath: Path,
    emissionfilename: str,
    series: Sequence[FluxSeries],
    arraynu: npt.NDArray[np.floating],
    nu_select: npt.NDArray[np.bool_],
    timestepmin: int,
    timestepmax: int,
    directionbin: int | None,
    average_over_phi: bool,
    average_over_theta: bool,
) -> npt.NDArray[np.float64] | None:
    """Return the f_nu of the packets with no column in the emission file, or None if the spectrum holds no such flux.

    ARTIS adds a packet to emissiontrue.out only if the packet has a thermal emission record. It adds a packet to
    emission.out only if the packet has a last emission type, and a thermal redistribution of
    RPKT_BOUNDBOUND_THERMALISATION_PROBABILITY gives no type. Thus the series of a file can sum to less than the
    spectrum. A plot from the packets gives these packets the series NOT SET. This function calculates the series
    NOT SET as the spectrum minus the sum of the series of the file.

    The arrays hold each bin of the frequency grid, and nu_select gives the bins of the x range, which give the
    fraction in the log. A filter moves flux between bins, thus flux in any bin gives the series.
    get_flux_contribution_tuples removes it if the x range has none of its flux.
    """
    spectrumbin = -1 if directionbin is None else directionbin
    try:
        dfspectrum = scan_spectra(
            modelpath,
            timestepmin,
            timestepmax,
            average_over_theta=average_over_theta,
            average_over_phi=average_over_phi,
            directionbins=[spectrumbin],
        ).get(spectrumbin)
    except ValueError as error:
        # mergeangleres.py makes spec_res.out, thus that file can come from an earlier run than the emission files
        if spectrumbin == -1:
            raise
        print_warning(f"The plot has no series NOT SET for direction bin {spectrumbin}: {error}")
        return None
    if dfspectrum is None:
        print_warning(
            f"The model has no spectrum of direction bin {spectrumbin}, thus the plot has no series NOT SET for the"
            f" packets with no column in {emissionfilename}. A spectrum of a direction bin comes from spec_res.out."
            " ARTIS writes the files of each direction bin in speclc_angle_res/, and mergeangleres.py of ARTIS merges"
            " them into spec_res.out"
        )
        return None

    fnu_spectrum: npt.NDArray[np.float64] = (
        dfspectrum.select("nu", pl.col("f_nu").cast(pl.Float64)).collect().sort("nu")["f_nu"].to_numpy()
    )
    fnu_notset = fnu_spectrum - np.sum([fnu_emission for _, fnu_emission, _ in series], axis=0)
    if not np.any(fnu_notset > MIN_NOTSET_FLUX_FRACTION * fnu_spectrum):
        return None

    flux_spectrum = float(np.trapezoid(fnu_spectrum[nu_select], x=arraynu[nu_select]))
    flux_notset = float(np.trapezoid(fnu_notset[nu_select], x=arraynu[nu_select]))
    reason = (
        "these packets have no thermal emission record"
        if emissionfilename.startswith("emissiontrue")
        else "these packets have no last emission type"
    )
    if flux_notset <= MIN_NOTSET_FLUX_FRACTION * flux_spectrum:
        print(
            f"  The series NOT SET holds the spectrum minus the sum of the series of {emissionfilename}, because"
            f" {reason}. It has no flux in the x range, but a filter can move flux into the range."
        )
        return fnu_notset

    print(
        f"  {100 * flux_notset / flux_spectrum:.1f}% of the flux in the x range (trapezoidal rule, before a filter)"
        f" has no column in {emissionfilename}, because {reason}. The series NOT SET holds the spectrum minus the sum"
        " of the other series."
    )
    return fnu_notset


def get_last_timestep_with_flux(dfemabs: pl.DataFrame, n_nu: int, n_timesteps: int) -> int:
    """Return the last timestep with a value other than zero in an emission or absorption file, or -1 for none.

    The frequency varies slowest. A polarisation file holds the Stokes I rows of each frequency bin first.
    """
    rowhasflux = dfemabs.select(pl.any_horizontal(pl.all() != 0.0)).to_series().to_numpy()
    timestephasflux = rowhasflux.reshape(n_nu, -1)[:, :n_timesteps].any(axis=0)
    return int(np.flatnonzero(timestephasflux).max(initial=-1))


def check_emission_files_have_the_flux_of_the_spectrum(
    modelpath: Path,
    dfemabs_of_file: Mapping[Path, pl.DataFrame],
    n_nu: int,
    n_timesteps: int,
    timestepmin: int,
    timestepmax: int,
) -> str | None:
    """Return None if the emission files reach the last timestep with flux in spec.out, or else a warning.

    The function raises ValueError if they have no flux in a selected timestep where spec.out has flux. The caller
    prints the warning, because a cache can keep the result of the caller.

    sn3d writes spec.out at each timestep. Only a run that reaches timestep_finish of input.txt writes the emission and
    absorption files, with rows of zeros for the later timesteps. A run that stops at its wall time writes none. Thus,
    after an increase of timestep_finish, the files come from an earlier run until a later run reaches the new value.
    The same run writes the files of the direction bins, which give spec_res.out. Thus only the average of all the
    directions needs this check.

    A file of the last run can also hold only zeros at late timesteps, e.g. absorption.out if no packet has a line
    absorption. sn3d writes these files together. Thus flux in a different one shows that the run reached the timestep.
    """
    lasttimestep_files = max(
        get_last_timestep_with_flux(dfemabs, n_nu, n_timesteps) for dfemabs in dfemabs_of_file.values()
    )
    specfilename = firstexisting(
        get_spectrum_filenames(gamma=False, directionresolved=False), folder=modelpath, tryzipped=True
    ).name
    timestephasflux = np.array(scan_spec(modelpath).select(pl.exclude("nu").ne(0.0).any()).collect().row(0))
    lasttimestep_spectrum = int(np.flatnonzero(timestephasflux).max(initial=-1))
    if lasttimestep_spectrum <= lasttimestep_files:
        return None

    checkedfiles = list(dfemabs_of_file)
    for filenames in (
        ["emission.out", "emissionpol.out"],
        ["emissiontrue.out"],
        ["absorption.out", "absorptionpol.out"],
    ):
        otherfile = firstexisting_or_none(filenames, folder=checkedfiles[0].parent, search_subfolders=False)
        if otherfile is None or otherfile in checkedfiles:
            continue
        dfother = read_emission_absorption_file(otherfile.absolute())
        get_emabs_timeblock_count(dfother, n_nu, n_timesteps, str(otherfile))
        lasttimestep_files = max(lasttimestep_files, get_last_timestep_with_flux(dfother, n_nu, n_timesteps))
        if lasttimestep_spectrum <= lasttimestep_files:
            return None
        checkedfiles.append(otherfile)

    filesflux = "no flux" if lasttimestep_files < 0 else f"no flux after timestep {lasttimestep_files}"
    msg = (
        f"{', '.join(file.name for file in checkedfiles)} have {filesflux}, and {specfilename} has flux up to"
        f" timestep {lasttimestep_spectrum}. sn3d writes {specfilename} at each timestep, but only a run that reaches"
        " timestep_finish of input.txt writes the emission and absorption files. Thus these files can come from an"
        " earlier run of the model. In a complete model, no packet of the later timesteps has a column in these files"
    )
    if timestephasflux[max(timestepmin, lasttimestep_files + 1) : timestepmax + 1].any():
        errormsg = f"{msg}. The selected timesteps end at timestep {timestepmax}, thus the series miss flux"
        helptext = (
            "Continue the model until sn3d reaches timestep_finish"
            if lasttimestep_files < 0
            else f"Give a time range that ends at timestep {lasttimestep_files} or before it. As an alternative,"
            " continue the model until sn3d reaches timestep_finish"
        )
        raise add_help_note(ValueError(errormsg), helptext)

    latepackets = (
        ""
        if lasttimestep_files < 0
        else f" A packet that escapes after timestep {lasttimestep_files} can arrive in an earlier timestep."
    )
    return (
        f"{msg}.{latepackets} Thus the series and their total can have less flux than the spectrum. The plot has no"
        " series NOT SET, because the spectrum minus the sum of the series also holds the flux that these files do not"
        " have"
    )


@clear_at_reload("output")
@lru_cache(maxsize=4)
@on_model_host
def get_flux_contributions_cached(
    modelpath: Path,
    timestepmin: int,
    timestepmax: int,
    getemission: bool = True,
    getabsorption: bool = True,
    use_lastemissiontype: bool = True,
    directionbin: int | None = None,
    average_over_phi: bool = False,
    average_over_theta: bool = False,
    lambda_min: float = 0.0,
    lambda_max: float = math.inf,
    maxseriescount: int | None = None,
    fixedionlist: tuple[str, ...] | None = None,
) -> tuple[list[FluxSeries], npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.bool_], str | None]:
    """Return the series, the grids of nu and lambda, nu_select, and the warning about emission files of an earlier run.

    Each series holds a label, the emitted f_nu, and the absorbed f_nu. The absorbed f_nu is None for a series without
    an absorption column, i.e. bound-free, free-free, and NOT SET. With maxseriescount, merge_other_flux_series puts
    the small series into one "Other" series. A 3D kilonova model has 647 series, and a remote model sends each one
    through ssh. get_flux_contributions applies the filter, because a filter function has no stable hash. Thus the
    cache serves each filter of the viewer.

    The arrays hold each bin of the frequency grid. A filter of the plot must also see the bins beyond the x range, as
    in scan_spectra. nu_select gives the bins with a centre from lambda_min to lambda_max [Å], and the
    nearest bin beyond each bound. These are the bins of get_lambda_bin_edges, thus a series fills the plotted range,
    and the ranking of the contributions counts the bins of get_flux_contributions_from_packets.
    """
    arr_tmid = get_timestep_times(modelpath, loc="mid")
    if not 0 <= timestepmin <= timestepmax < len(arr_tmid):
        # polars takes a negative row index from the end, thus a bad timestep gave the rows of other bins
        msg = f"timesteps {timestepmin} to {timestepmax} are outside the {len(arr_tmid)} timesteps of {modelpath}"
        raise ValueError(msg)
    arr_tdelta = get_timestep_times(modelpath, loc="delta")
    arraynu = get_nu_grid(modelpath)
    arraylambda = constants.c_ang_per_s / arraynu
    selectedbins = (
        df_filter_minmax_bracketed(
            pl.DataFrame({"binindex": np.arange(len(arraylambda)), "lambda": arraylambda}),
            "lambda",
            lambda_min,
            lambda_max,
        )
        .collect()["binindex"]
        .to_numpy()
    )
    nu_select = np.zeros(len(arraylambda), dtype=bool)
    nu_select[selectedbins] = True

    # get_composition_data also reads a compressed copy, thus only a model with no copy needs the log
    try:
        elementlist = get_composition_data(modelpath)
    except FileNotFoundError:
        print_warning("compositiondata.txt not found. Using output_0-0.txt instead")

        elementlist = get_composition_data_from_outputfile(modelpath)
    nelements = len(elementlist)

    # the bin -1 is the average over all the directions, also with an average over one angle
    if directionbin is None or directionbin == -1:
        dbinlist = [-1]
    else:
        # a library call can name a bin that the average leaves out, thus get_average_group_dirbins gives a clear error
        dbinlist = get_average_group_dirbins(
            directionbin, average_over_phi=average_over_phi, average_over_theta=average_over_theta
        )

    def read_emabs_for_dirbin(filenames: list[str], dbin: int) -> tuple[Path, pl.DataFrame]:
        """Return the path and the dataframe of the emission or absorption file of one direction bin.

        The function checks the count of rows.
        """
        if dbin != -1:
            filenames = [x.replace(".out", f"_res_{dbin:02d}.out") for x in filenames]

        emabsfilename = firstexisting(filenames, folder=modelpath, tryzipped=True)
        # the cache takes the absolute path, thus a change of the working folder gives the new model
        dfemabs = read_emission_absorption_file(Path(emabsfilename).absolute())
        get_emabs_timeblock_count(dfemabs, len(arraynu), len(arr_tmid), str(emabsfilename))
        return emabsfilename, dfemabs

    emissionfilenames = ["emission.out", "emissionpol.out"] if use_lastemissiontype else ["emissiontrue.out"]
    emissionfiles = {dbin: read_emabs_for_dirbin(emissionfilenames, dbin) for dbin in dbinlist} if getemission else {}
    absorptionfiles = (
        {dbin: read_emabs_for_dirbin(["absorption.out", "absorptionpol.out"], dbin) for dbin in dbinlist}
        if getabsorption
        else {}
    )
    emissiondata = {dbin: dfemabs for dbin, (_, dfemabs) in emissionfiles.items()}
    absorptiondata = {dbin: dfemabs for dbin, (_, dfemabs) in absorptionfiles.items()}
    if any(df.height > len(arraynu) * len(arr_tmid) for df in [*emissiondata.values(), *absorptiondata.values()]):
        print("This ARTIS model contains polarisation data")

    incompletefileswarning = None
    if dbinlist == [-1] and (emissionfiles or absorptionfiles):
        incompletefileswarning = check_emission_files_have_the_flux_of_the_spectrum(
            modelpath,
            dict([*emissionfiles.values(), *absorptionfiles.values()]),
            len(arraynu),
            len(arr_tmid),
            timestepmin,
            timestepmax,
        )

    # an emission file has one column plus twice MAXION times the element count (MIONS in ARTIS sn3d.h). An
    # absorption file has MAXION times the element count
    maxionvalues = {(df.width - 1) / 2.0 / nelements for df in emissiondata.values()} | {
        df.width / nelements for df in absorptiondata.values()
    }
    assert len(maxionvalues) == 1
    maxion_float = maxionvalues.pop()
    assert maxion_float.is_integer()
    maxion = int(maxion_float)
    print(f" Inferred MAXION = {maxion} from the column count of the files, with nelements = {nelements}")

    timesteps = range(timestepmin, timestepmax + 1)
    fnu_emission_of_column = (
        get_emabs_average(emissiondata, timesteps, arr_tdelta, len(arraynu)) if getemission else None
    )
    fnu_absorption_of_column = (
        get_emabs_average(absorptiondata, timesteps, arr_tdelta, len(arraynu)) if getabsorption else None
    )
    ioncolumnlabels: list[tuple[int, str]] = []
    for elementindex in range(nelements):
        for ion in range(elementlist["nions"][elementindex]):
            ionstr = get_ionstring(
                elementlist["Z"][elementindex], ion + elementlist["lowermost_ion_stage"][elementindex]
            )
            ioncolumnlabels.extend([
                (elementindex * maxion + ion, ionstr),
                (nelements * maxion + elementindex * maxion + ion, f"{ionstr} bound-free"),
            ])

    # the free-free series keeps its place after the series of the first ion. It must not need an ion of the first
    # element, because compositiondata.txt of a kilonova model can give no ion to its first element, e.g. helium
    columnlabels = [*ioncolumnlabels[:2], (2 * nelements * maxion, "free-free"), *ioncolumnlabels[2:]]

    series: list[FluxSeries] = []
    for selectedcolumn, linelabel in columnlabels:
        array_fnu_emission = (
            fnu_emission_of_column[:, selectedcolumn]
            if fnu_emission_of_column is not None
            else np.zeros_like(arraylambda, dtype=float)
        )
        # only a bound-bound process has an absorption column
        array_fnu_absorption = (
            fnu_absorption_of_column[:, selectedcolumn]
            if fnu_absorption_of_column is not None and selectedcolumn < nelements * maxion
            else None
        )
        series.append((linelabel, array_fnu_emission, array_fnu_absorption))

    # the spectrum minus the series of an old file also holds flux of packets that have an emission type
    if getemission and incompletefileswarning is None:
        fnu_notset = get_notset_emission(
            modelpath,
            emissionfiles[dbinlist[0]][0].name,
            series,
            arraynu,
            nu_select,
            timestepmin,
            timestepmax,
            directionbin,
            average_over_phi,
            average_over_theta,
        )
        if fnu_notset is not None:
            series.append(("NOT SET", fnu_notset, None))

    if maxseriescount is not None:
        series = merge_other_flux_series(series, arraynu, maxseriescount, fixedionlist, nu_select=nu_select)
    return series, arraynu, arraylambda, nu_select, incompletefileswarning


def get_series_flux(
    series: FluxSeries, arraynu: npt.NDArray[np.floating], nu_select: npt.NDArray[np.bool_] | None = None
) -> float:
    """Return the flux of a series, which is the sum of its emitted flux and its absorbed flux.

    nu_select gives the bins of the integral, and None gives every bin.
    """
    _, fnu_emission, fnu_absorption = series
    selected = slice(None) if nu_select is None else nu_select
    fluxabsorption = (
        0.0 if fnu_absorption is None else abs(float(np.trapezoid(fnu_absorption[selected], x=arraynu[selected])))
    )
    return abs(float(np.trapezoid(fnu_emission[selected], x=arraynu[selected]))) + fluxabsorption


def merge_other_flux_series(
    series: Sequence[FluxSeries],
    arraynu: npt.NDArray[np.floating],
    maxseriescount: int,
    fixedionlist: Sequence[str] | None,
    nu_select: npt.NDArray[np.bool_] | None = None,
) -> list[FluxSeries]:
    """Return the series that rank_flux_series_names keeps, the 3 largest other series, and one "Other" series.

    print_contribution_table names the 3 largest other series, thus they stay. "Other" sums the rest.
    The ranking takes the f_nu in the bins of nu_select. get_flux_contributions does not merge the series of a plot with
    a filter, because the filter changes the ranking.
    """
    seriesofname = {row[0]: row for row in series}
    keptnames, othernames = rank_flux_series_names(
        {name: get_series_flux(row, arraynu, nu_select) for name, row in seriesofname.items()},
        maxseriescount,
        fixedionlist,
    )
    printednames = [name for name in othernames if name != "Other"][:3]
    kept = [seriesofname[name] for name in (*keptnames, *printednames)]
    other = [seriesofname[name] for name in othernames if name not in printednames]
    if not other:
        return kept

    absorptions = [fnu_absorption for _, _, fnu_absorption in other if fnu_absorption is not None]
    return [
        *kept,
        (
            "Other",
            np.sum([fnu_emission for _, fnu_emission, _ in other], axis=0),
            np.sum(absorptions, axis=0) if absorptions else None,
        ),
    ]


def get_flux_contribution_tuples(
    series: Sequence[FluxSeries],
    arraynu: npt.NDArray[np.floating],
    arraylambda: npt.NDArray[np.floating],
    filterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None = None,
    nu_select: npt.NDArray[np.bool_] | None = None,
) -> tuple[list[FluxContributionTuple], npt.NDArray[np.floating]]:
    """Apply the filter to each series, convert it to f_lambda, and return the contributions and the total emission.

    The filter takes each bin of the series. Then the function keeps the bins of nu_select, and None keeps every bin. A
    filter of the bins of the x range alone gave other values at the ends of the range than the filter of scan_spectra.

    The function removes the series NOT SET if its filtered flux in the x range is only the rounding of the files. It
    also removes a negative flux, which comes from files of different runs.
    """
    selected = slice(None) if nu_select is None else nu_select
    arraynu_selected = arraynu[selected]
    arraylambda_selected = arraylambda[selected]
    array_flambda_emission_total = np.zeros_like(arraylambda_selected, dtype=float)
    contribution_list = []
    # the integral over nu must have a positive sign for a positive flux
    nu_direction = 1.0 if arraynu_selected.size < 2 or arraynu_selected[-1] > arraynu_selected[0] else -1.0
    notsetflux = 0.0
    for linelabel, fnu_emission, fnu_absorption in series:
        array_fnu_emission = (filterfunc(fnu_emission) if filterfunc else fnu_emission)[selected]
        if fnu_absorption is None:
            array_fnu_absorption = np.zeros_like(arraylambda_selected, dtype=float)
        else:
            array_fnu_absorption = (filterfunc(fnu_absorption) if filterfunc else fnu_absorption)[selected]

        array_flambda_emission = array_fnu_emission * arraynu_selected / arraylambda_selected
        array_flambda_absorption = array_fnu_absorption * arraynu_selected / arraylambda_selected

        array_flambda_emission_total += array_flambda_emission
        fluxcontribthisseries = abs(np.trapezoid(array_fnu_emission, x=arraynu_selected)) + abs(
            np.trapezoid(array_fnu_absorption, x=arraynu_selected)
        )
        assert isinstance(fluxcontribthisseries, float)
        if linelabel == "NOT SET":
            notsetflux = nu_direction * float(np.trapezoid(array_fnu_emission, x=arraynu_selected))

        contribution_list.append(
            FluxContributionTuple(
                fluxcontrib=fluxcontribthisseries,
                linelabel=linelabel,
                array_flambda_emission=array_flambda_emission,
                array_flambda_absorption=array_flambda_absorption,
                color=None,
            )
        )

    flux_emission_total = abs(float(np.trapezoid(array_flambda_emission_total, x=arraylambda_selected)))
    contribution_list = [
        row
        for row in contribution_list
        if row.linelabel != "NOT SET" or notsetflux > MIN_NOTSET_FLUX_FRACTION * flux_emission_total
    ]
    return contribution_list, array_flambda_emission_total


def get_flux_contributions(
    modelpath: Path | str,
    timestepmin: int,
    timestepmax: int,
    filterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None = None,
    getemission: bool = True,
    getabsorption: bool = True,
    use_lastemissiontype: bool = True,
    directionbin: int | None = None,
    average_over_phi: bool = False,
    average_over_theta: bool = False,
    lambda_min: float = 0.0,
    lambda_max: float = math.inf,
    maxseriescount: int | None = None,
    fixedionlist: Sequence[str] | None = None,
) -> tuple[list[FluxContributionTuple], npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Return the per-ion emission and absorption contributions from emission.out, and the flux and wavelength arrays.

    get_flux_contributions_cached reads the files, gives the f_nu of each series, and merges the small series. This
    function applies the filter and converts each series to f_lambda. The arrays hold the bins of the x range.
    The cache takes the absolute path, thus a change of the working folder gives the new model.

    With a filter, the function returns every series, and the caller ranks them by the filtered flux. A filter moves
    flux into the x range, thus the largest series after the filter can be a small series before it.
    """
    series, arraynu, arraylambda, nu_select, incompletefileswarning = get_flux_contributions_cached(
        resolve_modelpath(modelpath),
        timestepmin,
        timestepmax,
        getemission=getemission,
        getabsorption=getabsorption,
        use_lastemissiontype=use_lastemissiontype,
        directionbin=directionbin,
        average_over_phi=average_over_phi,
        average_over_theta=average_over_theta,
        lambda_min=lambda_min,
        lambda_max=lambda_max,
        maxseriescount=None if filterfunc else maxseriescount,
        fixedionlist=None if filterfunc or fixedionlist is None else tuple(fixedionlist),
    )
    # the cache keeps the result, thus this function prints the warning at each call
    if incompletefileswarning is not None:
        print_warning(incompletefileswarning)
    if filterfunc:
        print("Applying filter to ARTIS spectrum")

    contribution_list, array_flambda_emission_total = get_flux_contribution_tuples(
        series, arraynu, arraylambda, filterfunc, nu_select=nu_select
    )
    return contribution_list, array_flambda_emission_total, arraylambda[nu_select]


def get_linelist_label_columns(modelpath: Path | str, groupby: str) -> pl.DataFrame:
    """Return the columns of each line that a group label needs. The rows are in lineindex order.

    The caller keeps this frame while it makes the labels. A linelist can have tens of millions of lines.
    Thus this frame can be hundreds of megabytes. The emission labels and the absorption labels both use it.
    """
    linecolumns = ["atomic_number", "ion_stage"]
    if groupby not in {"element", "ion"}:
        linecolumns += ["lambda_angstroms_air", "upperlevelindex", "lowerlevelindex"]

    return scan_linelist(modelpath=modelpath).select(linecolumns).collect()


def get_line_labels(dflines: pl.DataFrame, lineindices: pl.Series, groupby: str, labelcolumn: str) -> pl.LazyFrame:
    """Return a frame that gives the element label, the ion label, or the line label of each supplied line index.

    A linelist can have tens of millions of lines. One spectrum uses only a small part of them.
    Thus the code gets the line data at the supplied indices. It does not join the packets to the full linelist.
    The dflines parameter comes from get_linelist_label_columns(). Its row position is the line index.
    """
    typecolumn = lineindices.name

    # A negative code is a free-free marker or a bound-free marker. For a negative index, gather() gets a row at the
    # end of the linelist. For an index after the last row, gather() makes an error. Remove both types of index here.
    # The join of the caller then finds no label for these codes.
    lineindices = lineindices.filter(lineindices.is_between(0, dflines.height - 1)).unique()
    linedata = pl.LazyFrame({typecolumn: lineindices.cast(pl.Int32)}).select(
        typecolumn, *[pl.lit(dflines[col]).gather(pl.col(typecolumn)).alias(col) for col in dflines.columns]
    )
    if groupby == "element":
        return linedata.join(get_elsymbols_df().lazy(), on="atomic_number", how="left", maintain_order="left").select(
            typecolumn, pl.col("elsymbol").alias(labelcolumn)
        )

    return add_ion_str_column(linedata).select(
        typecolumn,
        pl.col("ion_str").alias(labelcolumn)
        if groupby == "ion"
        else pl.format(
            "{} λ{} {}-{}",
            pl.col("ion_str"),
            pl.col("lambda_angstroms_air").round(0).cast(pl.String).str.strip_suffix(".0"),
            pl.col("upperlevelindex"),
            pl.col("lowerlevelindex"),
        ).alias(labelcolumn),
    )


def get_emission_type_labels(
    modelpath: Path | str, typecodes: pl.Series, dflines: pl.DataFrame, groupby: str, emtypecolumn: str
) -> pl.DataFrame:
    """Return the label of each emission type code in typecodes, in the column emissiontype_str.

    The dflines parameter comes from get_linelist_label_columns(). emtypecolumn names the column of the codes, e.g.
    emissiontype, trueemissiontype, or pellet_nucindex. A code with no label is not in the frame.
    """
    if groupby == "nuc":
        emtypelabels = scan_nuclides(modelpath=Path(modelpath)).rename({"nucname": "emissiontype_str"})
    elif groupby == "nucmass":
        emtypelabels = scan_nuclides(modelpath=Path(modelpath)).with_columns(
            (pl.when(pl.col("pellet_nucindex") == -1).then("nucname").otherwise(pl.format("A={}", pl.col("A")))).alias(
                "emissiontype_str"
            )
        )
    elif emtypecolumn == "pellet_nucindex":
        # the nuclide table gives "initial energy" as the element of the initial energy
        emtypelabels = scan_nuclides(modelpath=Path(modelpath)).rename({"elsymbol": "emissiontype_str"})
    else:
        bflabels = {
            "element": pl.col("elsymbol") + " bound-free",
            "ion": pl.col("ion_str") + " bound-free",
            "line": pl.format("{} bound-free {}-{}", pl.col("ion_str"), pl.col("lowerlevel"), pl.col("upperionlevel")),
        }
        bflist = scan_bflist(modelpath)
        if groupby == "element":
            bflist = bflist.join(get_elsymbols_df(), on="atomic_number", how="left", maintain_order="left")

        emtypelabels = pl.concat([
            get_line_labels(dflines, typecodes, groupby, "emissiontype_str"),
            pl.LazyFrame(
                {emtypecolumn: [-9999999, -9999000], "emissiontype_str": ["free-free", "NOT SET"]},
                schema={emtypecolumn: pl.Int32, "emissiontype_str": pl.String},
                orient="col",
            ),
            bflist.select(
                (-1 - pl.col("bfindex").cast(pl.Int32)).alias(emtypecolumn), bflabels[groupby].alias("emissiontype_str")
            ),
        ])

    # Select only the key column and the label column. The nuclide table has more columns, and the join must
    # not add them.
    return emtypelabels.select(emtypecolumn, "emissiontype_str").collect()


def get_absorption_type_labels(typecodes: pl.Series, dflines: pl.DataFrame, groupby: str) -> pl.DataFrame:
    """Return the label of each absorption type code in typecodes, in the column absorptiontype_str.

    A line absorption takes the label of its line, ion, or element. An absorption in an expansion opacity has no line
    index, thus it has no element and no ion. A code of a continuum absorption has no label, and it is not in the
    frame.
    """
    return pl.concat([
        get_line_labels(dflines, typecodes, groupby, "absorptiontype_str"),
        pl.LazyFrame(
            {
                "absorption_type": [ABSTYPE_BOUNDBOUND_EXPANSIONOPACITY],
                "absorptiontype_str": ["bound-bound (expansion opacity)"],
            },
            schema={"absorption_type": pl.Int32, "absorptiontype_str": pl.String},
            orient="col",
        ),
    ]).collect()


def get_boundbound_absorption_freq_expr() -> pl.Expr:
    """Return the frequency of the last absorption of a packet, or null for a free-free or a bound-free absorption.

    ARTIS sets absorption_freq only at a bound-bound absorption. A free-free or a bound-free absorption keeps the
    frequency of an earlier line, and exspec leaves it out of absorption.out. A null frequency fails each filter.
    """
    absorptiontype = pl.col("absorption_type")
    return pl.when((absorptiontype >= 0) | (absorptiontype == ABSTYPE_BOUNDBOUND_EXPANSIONOPACITY)).then(
        pl.col("absorption_freq")
    )


def print_line_label_convention() -> None:
    """Print the convention of the wavelength in the label of a line."""
    print(
        "Grouping by line. Line labels are wavelengths in air between 2,000-20,000 Å,"
        " and vacuum wavelengths outside this range."
        " The refractive index of air comes from Peck & Reeder (1972), J. Opt. Soc. Am., 62, 958."
        " This matches the NIST default options and many astrophysics papers."
    )


# the packet column of the last interaction and of the last thermal emission for each shell grouping
SHELLCOLUMNS: t.Final[Mapping[str, tuple[str, str]]] = MappingProxyType({
    "radialvelocity": ("emission_velocity", "true_emission_velocity"),
    "lineofsightvelocity": ("emission_velocity_lineofsight", "true_emission_velocity_lineofsight"),
    "ye": ("em_ye", "trueem_ye"),
})

# the ejecta of a kilonova lie below an electron fraction of 0.5, and the last shell holds the rest
DEFAULT_YE_SHELLS: t.Final[tuple[float, ...]] = (*(index * 0.05 for index in range(11)), 1.0)


@on_model_host
def get_default_radialvelocity_shells(
    modelpath: Path | str, nshells: int = 10
) -> tuple[list[float], t.Literal["kmps", "c"]]:
    """Return the edges [km/s] of nshells equal shells up to vmax, plus one shell to the escape surface, and the unit.

    A cell in the corner of a 2D grid or a 3D grid lies outside vmax, and a Cartesian propagation grid of a 1D or a
    spherical model has matter outside vmax. The last shell holds the packets from these cells. It ends at the escape
    surface of the run, which no packet passes. The labels take the unit of get_auto_velocity_unit(), e.g. c for a
    kilonova and km/s for a supernova.
    """
    from artistools.inputmodel import scan_modeldata

    _, modelmeta = scan_modeldata(modelpath, printwarningsonly=True)
    vmax_kmps = modelmeta["vmax_cmps"] / km_to_cm
    edges = [vmax_kmps * i / nshells for i in range(nshells + 1)]
    # a spherical grid ends at vmax, thus it gets no outer shell
    escapevelocity_kmps = get_escape_surface_radial_velocity_cmps(get_model_folder(modelpath), modelmeta) / km_to_cm
    if escapevelocity_kmps > vmax_kmps:
        edges.append(escapevelocity_kmps)

    return edges, get_auto_velocity_unit(modelmeta["vmax_cmps"])


def get_default_lineofsightvelocity_shells(modelpath: Path | str) -> tuple[list[float], t.Literal["kmps", "c"]]:
    """Return the edges [km/s] of 10 equal shells from -vmax to vmax, one shell to each corner, and the unit.

    A positive velocity along the line of sight is motion toward the observer.
    """
    edges, unit = get_default_radialvelocity_shells(modelpath, nshells=5)
    return [*(-edge for edge in reversed(edges[1:])), *edges], unit


def check_edges_increase(edges: Sequence[float], description: str) -> None:
    """Stop with an error if the edges are not finite, do not increase, or give no interval."""
    if (
        len(edges) < 2
        or not all(math.isfinite(v) for v in edges)
        or any(vhigh <= vlow for vlow, vhigh in itertools.pairwise(edges))
    ):
        msg = f"The {description} must be finite, increase, and give at least one interval, not {list(edges)}"
        raise ValueError(msg)


def get_shell_labels(shelledges: Sequence[float], unit: t.Literal["kmps", "c", "ye"] = "kmps") -> list[str]:
    """Return the label of each shell in order, e.g. '[5000, 10000) km/s', '[0.1, 0.2) c', or 'Ye [0.1, 0.2)'.

    A shell holds its lower edge and not its upper edge, which the brackets show.

    The label is the key of the group, thus two shells must not share one. An edge in km/s keeps its
    fraction, e.g. '[0.4, 1.4) km/s', and a whole number of km/s shows no fraction. An edge in c or
    in Ye takes three significant digits. Two edges that share such a label keep all their digits.
    """
    if unit == "kmps":
        values = list(shelledges)
        formats = ["g"]
    else:
        scale = C_cm_per_s / km_to_cm if unit == "c" else 1.0
        values = [v / scale for v in shelledges]
        formats = [".3g", "g"]

    edges = [f"{v:.0f}" if unit == "kmps" and v == round(v) else f"{v:{formats[0]}}" for v in values]
    for fmt in formats:
        if len(set(edges)) == len(edges):
            break
        edges = [f"{v:{fmt}}" for v in values]

    if len(set(edges)) < len(edges):
        # the shortest text that reads back as the same float, thus two different floats give two texts
        edges = [np.format_float_positional(v, trim="-") for v in values]

    if len(set(edges)) < len(edges):
        msg = f"Two shell edges give the same label: {edges}"
        raise ValueError(msg)

    if unit == "ye":
        return [f"Ye [{vlow}, {vhigh})" for vlow, vhigh in itertools.pairwise(edges)]

    unitlabel = "c" if unit == "c" else "km/s"
    return [f"[{vlow}, {vhigh}) {unitlabel}" for vlow, vhigh in itertools.pairwise(edges)]


# the shell index of a packet with no thermal emission record, which takes the label NOT SET as in the ion grouping
SHELL_NOT_SET: t.Final = -1

# the absorption type of ARTIS (packet.h) for a bound-bound absorption in a binned expansion opacity. ARTIS sets
# absorption_freq for it, but it records no line index
ABSTYPE_BOUNDBOUND_EXPANSIONOPACITY: t.Final = -11
# the absorption types of ARTIS (packet.h) for the free-free and the bound-free absorption of an r-packet
ABSTYPE_FREEFREE: t.Final = -1
ABSTYPE_BOUNDFREE: t.Final = -2

# the emission that gives the emission type of a packet. "last" is the last interaction, and "thermal" is the last
# thermal emission. "sampled" is one emission that ARTIS samples with equal probability from the emissions that set
# the emission type
type EmissionEvent = t.Literal["last", "thermal", "sampled"]

# the packet column of the sampled emission that replaces each column of the last interaction. ARTIS writes these
# columns with SAMPLE_RPKT_EMISSION (artis-mcrt/artis#661)
SAMPLEDCOLUMNS: t.Final[Mapping[str, str]] = MappingProxyType({
    "sampled_emissiontype": "emissiontype",
    "sampled_absorption_type": "absorption_type",
    "sampled_absorption_freq": "absorption_freq",
})


# the help does not name --use_thermalemissiontype, because it also applies to an absorption plot, and an absorption
# always takes the last interaction
NO_SAMPLED_EMISSION_HELP: t.Final = (
    "ARTIS writes the sampled emission only if artisoptions.h of the model sets SAMPLE_RPKT_EMISSION to true"
    " (artis-mcrt/artis#661), and each preset sets it to false. Run the simulation again with that option, or"
    " remove --use-sampledemissiontype"
)


def get_no_sampled_emission_message(modelpath: Path | str, columnnames: Sequence[str]) -> str | None:
    """Return why the packets with these columns hold no sampled emission, or None if they hold it.

    The spectrum viewer shows only the first line of an error, thus the message names the option of ARTIS.
    """
    missingcolumns = [column for column in SAMPLEDCOLUMNS if column not in columnnames]
    if not missingcolumns:
        return None
    return (
        f"The packets of {modelpath} hold no sampled emission, because they do not have the columns that ARTIS writes"
        f" with SAMPLE_RPKT_EMISSION: {', '.join(missingcolumns)}"
    )


def use_sampled_emission_columns(lzdfpackets: pl.LazyFrame, modelpath: Path | str) -> pl.LazyFrame:
    """Replace the emission type and the absorption of the last interaction with those of the sampled emission.

    The absorption of the sampled emission is the last absorption before it.
    """
    if (message := get_no_sampled_emission_message(modelpath, lzdfpackets.collect_schema().names())) is not None:
        msg = f"{message}. {NO_SAMPLED_EMISSION_HELP}"
        raise ValueError(msg)
    return lzdfpackets.drop(SAMPLEDCOLUMNS.values()).rename(dict(SAMPLEDCOLUMNS))


def get_shell_index_expr(
    column: str, shelledges: Sequence[float], unit: t.Literal["kmps", "c", "ye"] = "kmps"
) -> pl.Expr:
    """Return the index of the shell that holds the value of each packet, or null outside every shell.

    A velocity column holds cm/s, and the edges are in km/s. A packet with no thermal emission record
    has a value of NaN or null, which the packets module gives. A packet from an old cache with no
    thermal column also has a value of null. Such a packet takes the index SHELL_NOT_SET. The index is an integer
    and not a label, because an integer bins much faster, and only the binned rows then need a label.
    """
    scale = 1.0 if unit == "ye" else km_to_cm
    edges = [v * scale for v in shelledges]
    value = pl.col(column)
    shell = get_bin_index_expr(value, edges)

    return (
        pl
        .when(value.is_null() | value.is_nan())
        .then(pl.lit(SHELL_NOT_SET, dtype=pl.Int32))
        .when(value.is_between(edges[0], edges[-1], closed="left"))
        .then(shell)
    )


def get_shell_label_of_index(shelledges: Sequence[float], unit: t.Literal["kmps", "c", "ye"]) -> dict[int, str]:
    """Return the label of each shell index of get_shell_index_expr, and NOT SET for SHELL_NOT_SET."""
    return {**dict(enumerate(get_shell_labels(shelledges, unit))), SHELL_NOT_SET: "NOT SET"}


def add_ye_columns(
    lzdfpackets: pl.LazyFrame,
    modelpath: Path | str,
    positions: list[tuple[str, t.Literal["em", "trueem"]]],
    thermalfromvelocity: bool,
) -> pl.LazyFrame:
    """Add a column of the initial electron fraction of the model cell that holds each position."""
    from artistools.inputmodel import scan_modeldata

    dfmodel, modelmeta = scan_modeldata(modelpath, printwarningsonly=True)
    if "Ye" not in dfmodel.collect_schema().names():
        msg = "The model has no Ye column, thus no Ye shell can hold a packet"
        raise ValueError(msg)

    # the cell ids of a model can start at 0 or 1, thus only the modelgridindex of scan_modeldata gives the cell. A
    # gather by the cell index keeps the order of the packets, and it is faster than a join over all the packets
    dfcellye = dfmodel.select("modelgridindex", "Ye").collect()
    cellcount = dfcellye.select(pl.col("modelgridindex").max() + 1).item()
    ye_of_cell = pl.Series("Ye", [None] * cellcount, dtype=dfcellye.schema["Ye"]).scatter(
        dfcellye["modelgridindex"], dfcellye["Ye"]
    )
    for column, position in positions:
        if position == "trueem" and thermalfromvelocity:
            if get_model_coordinates(modelmeta) != "spherical1d":
                msg = "The packets hold no thermal emission position, thus the Ye shells need a 1D model"
                raise ValueError(msg)
            indexexpr = get_modelgridindex_from_velocity_expr(pl.col("true_emission_velocity"), dfmodel)
        else:
            indexexpr = get_modelgridindex_expr(position, modelmeta, dfmodel)
        # gather() gives an error for an index outside the series. Such an index and a null index give a null Ye
        indexexpr = pl.when(indexexpr.is_between(0, ye_of_cell.len() - 1)).then(indexexpr)
        lzdfpackets = lzdfpackets.with_columns(pl.lit(ye_of_cell).gather(indexexpr).alias(column))

    return lzdfpackets


def add_shell_columns(lzdfpackets: pl.LazyFrame, modelpath: Path | str, groupby: str, usethermal: bool) -> pl.LazyFrame:
    """Add the packet column that a shell grouping bins, for the last interaction and for the last thermal emission.

    A velocity range reads the column of the radialvelocity grouping or of the lineofsightvelocity grouping. The
    packets module gives NaN or null to the thermal column of a packet with no thermal emission record.
    """
    lastcolumn, thermalcolumn = SHELLCOLUMNS[groupby]
    packetcolumns = lzdfpackets.collect_schema().names()
    positions: list[tuple[str, t.Literal["em", "trueem"]]] = [(lastcolumn, "em")]
    # an old packets file holds the thermal emission velocity and no position. That velocity gives the
    # radial shell and the cell of a 1D model, but not the line of sight
    thermalfromvelocity = (
        usethermal and "trueem_posx" not in packetcolumns and "true_emission_velocity" in packetcolumns
    )
    if usethermal and thermalcolumn not in packetcolumns:
        if "trueem_posx" not in packetcolumns and not (thermalfromvelocity and groupby == "ye"):
            msg = (
                "The packets hold no thermal emission position. Thus --use-thermalemissiontype cannot select the"
                " packets by that position"
            )
            raise ValueError(msg)
        positions.append((thermalcolumn, "trueem"))

    if groupby == "ye":
        lzdfpackets = add_ye_columns(lzdfpackets, modelpath, positions, thermalfromvelocity)
    else:
        get_velocity_expr = (
            get_emission_velocity_expr if groupby == "radialvelocity" else get_emission_velocity_lineofsight_expr
        )
        lzdfpackets = lzdfpackets.with_columns(**{
            column: get_velocity_expr(position) for column, position in positions
        })

    return lzdfpackets


def check_gamma_emission_record(lzdfpackets: pl.LazyFrame) -> None:
    """Stop if the gamma packets hold no emission position, which a shell and a velocity range need.

    ARTIS records the emission position of a gamma packet since artis-mcrt/artis#637 (2026-09-28). A model from an
    older ARTIS version has no record, thus each packet would lie outside every shell. A model from a newer version
    gives a record to each gamma packet. Thus the first packet shows the type of the model.
    """
    firstpacket = lzdfpackets.select(has_emission_record_expr("em")).head(1).collect()
    if not firstpacket.is_empty() and not firstpacket.item():
        msg = (
            "The gamma packets of this model hold no emission position, thus a shell and a velocity range cannot"
            " select them. ARTIS records that position since artis-mcrt/artis#637"
        )
        raise ValueError(msg)


@on_model_host
def get_flux_contributions_from_packets(
    modelpath: Path,
    timelowdays: float,
    timehighdays: float,
    lambda_bin_edges: npt.NDArray[np.floating],
    getemission: bool = True,
    getabsorption: bool = True,
    maxpacketfiles: int | None = None,
    filterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None = None,
    groupby: str = "ion",
    maxseriescount: int | None = None,
    fixedionlist: list[str] | None = None,
    use_time: t.Literal["arrival", "emission", "escape"] = "arrival",
    emissionevent: EmissionEvent = "last",
    directionbin: int | None = None,
    average_over_phi: bool = False,
    average_over_theta: bool = False,
    directionbins_are_vpkt_observers: bool = False,
    vpkt_match_emission_exclusion_to_opac: bool = False,
    gamma: bool = False,
    shelledges: Sequence[float] | None = None,
    shellunit: t.Literal["kmps", "c", "ye"] = "kmps",
    velocityranges: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[list[FluxContributionTuple], npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Return the emission and absorption contributions binned from the packets, and the flux and wavelength arrays.

    groupby selects the group of each packet: ion, line, nuclide, nuclide mass, or a shell of the
    radial velocity (radialvelocity), of the velocity along the line of sight (lineofsightvelocity), or of the
    initial electron fraction of the cell (ye).

    emissionevent selects the emission of each packet: the last interaction, the last thermal emission, or
    the sampled emission. This choice sets the emission type of an ion group and of a line group. The last
    interaction and the last thermal emission also set the shell of an emission and the velocity that
    velocityranges reads. A nuclide group always takes the nuclide of the pellet.

    ARTIS samples one emission of each packet with equal probability from the emissions that set the emission
    type. The sampled emission takes the full energy of the packet. Thus, on average, each emission of a packet
    gets an equal part of the energy. The sampled emission also gives the absorption: the last absorption before
    that emission. The packets hold no position of the sampled emission, thus a shell and a velocity range cannot
    use it.

    A shell holds the packets whose emission position lies inside it. shelledges gives the edges of the
    shells, and shellunit gives the unit of the labels. The last absorption of a packet happens at the
    position of its last emission. Thus the shell and the velocity of an absorption always come from the
    last interaction.

    velocityranges maps the key radialvelocity, the key lineofsightvelocity, or both to the two edges [km/s] of a
    range. The keys name the radial velocity and the velocity along the line of sight. Each contribution
    then holds only the packets inside each range. The lower edge is inside the range.
    """
    assert groupby in {"element", "ion", "line", "nuc", "nucmass", *SHELLCOLUMNS}
    assert use_time in {"arrival", "emission", "escape"}
    usethermal = emissionevent == "thermal"
    if emissionevent == "sampled" and (
        groupby not in {"element", "ion", "line"} or gamma or velocityranges or directionbins_are_vpkt_observers
    ):
        msg = (
            "The sampled emission gives an element, an ion, or a line of an r-packet emission. Use --groupby element,"
            " ion, or line. Do not use gamma packets, a velocity range, or virtual packets"
        )
        raise ValueError(msg)
    if groupby in SHELLCOLUMNS:
        emtypecolumn = SHELLCOLUMNS[groupby][1 if usethermal else 0]
        if groupby == "ye":
            # an electron fraction has one unit, thus the caller cannot give a velocity unit for it
            shellunit = "ye"
        if shelledges is None:
            msg = f"groupby {groupby} needs the shell edges in shelledges"
            raise ValueError(msg)
        check_edges_increase(shelledges, "shell edges")
    elif groupby in {"nuc", "nucmass"} or (groupby == "element" and gamma):
        # a gamma packet comes from the decay of a nuclide, thus its element is the element of that nuclide
        emtypecolumn = "pellet_nucindex"
    else:
        emtypecolumn = "trueemissiontype" if usethermal else "emissiontype"
    velocityranges = velocityranges or {}
    for rangegrouping, rangeedges in velocityranges.items():
        assert rangegrouping in {"radialvelocity", "lineofsightvelocity"}
        check_edges_increase(rangeedges, f"edges of the {rangegrouping} range")
    if directionbins_are_vpkt_observers and (groupby in SHELLCOLUMNS or velocityranges):
        msg = "A virtual packet holds no emission position, thus a shell and a velocity range cannot select it"
        raise ValueError(msg)
    if getabsorption and groupby == "nuc":
        # A nuclide emits a packet, but a nuclide does not absorb a packet.
        # Thus a nuclide name cannot be a label for an absorption contribution.
        msg = (
            "Absorption contributions cannot be grouped by nuclide. Use --groupby ion or line, or drop --showabsorption"
        )
        raise ValueError(msg)

    if groupby == "line":
        print_line_label_convention()

    if gamma:
        assert groupby in {"element", "nuc", "nucmass", *SHELLCOLUMNS}
        assert not (usethermal and (groupby in SHELLCOLUMNS or velocityranges))

    if directionbins_are_vpkt_observers and use_time != "arrival":
        msg = "Virtual packet contributions support only observer arrival time"
        raise ValueError(msg)

    if directionbin is None:
        directionbin = -1

    energy_column = "e_cmf" if use_time == "escape" else "e_rf"
    cols = {energy_column}

    # the frequency window of the packet filter needs the shortest and the longest edge, thus it takes the sorted edges.
    # get_binned_lambda_frame rejects an edge at or below zero before artistools reads the packets
    sorted_edges = np.sort(lambda_bin_edges)
    dfbins = get_binned_lambda_frame(sorted_edges)
    # These are the bin centres of each group spectrum. An empty selection thus also gives the correct axis.
    array_lambda = dfbins["lambda_angstroms"].to_numpy()
    array_delta_lambda = dfbins["delta_lambda"].to_numpy()
    nu_min = constants.c_ang_per_s / sorted_edges[-1]
    nu_max = constants.c_ang_per_s / sorted_edges[0]

    vpkt_config = None
    opacchoiceindex = None
    # a virtual packet has one direction, thus only a real packet needs the solid angle of its direction bin
    inverse_solidangle_fraction = 1.0
    if directionbins_are_vpkt_observers:
        vpkt_config = get_vpkt_config(modelpath)
        check_time_range_inside_vpkt_window(vpkt_config, timelowdays, timehighdays)
        obsdirindex, opacchoiceindex = divmod(directionbin, vpkt_config["nspectraperobs"])
        nprocs_read, lzdfpackets = scan_virtual_packets(modelpath, maxpacketfiles=maxpacketfiles)
        dirbin_nu_column = f"dir{obsdirindex}_nu_rf"
        # ARTIS keeps a row with nu_rf outside the ranges out of vspecpol, thus the row gives no emission. The row
        # stays for the absorption, because ARTIS writes it for a real packet with an absorption inside a range
        inspectrumrange = get_vpkt_in_spectrum_range_expr(obsdirindex, vpkt_config["custom_lambda_ranges"])
        lzdfpackets = lzdfpackets.with_columns(
            pl.col(f"dir{obsdirindex}_e_rf_{opacchoiceindex}").alias("e_rf"),
            pl.when(inspectrumrange).then(pl.col(dirbin_nu_column)).alias(dirbin_nu_column),
        )

        cols |= {dirbin_nu_column, f"dir{obsdirindex}_t_arrive_d", f"dir{obsdirindex}_e_rf_{opacchoiceindex}"}
        lzdfpackets = lzdfpackets.filter(pl.col(f"dir{obsdirindex}_t_arrive_d").is_between(timelowdays, timehighdays))

    else:
        nprocs_read, lzdfpackets = scan_packets(
            modelpath,
            maxpacketfiles=maxpacketfiles,
            packet_type="TYPE_ESCAPE",
            escape_type="TYPE_GAMMA" if gamma else "TYPE_RPKT",
        )
        dirbin_nu_column = "nu_rf"
        if emissionevent == "sampled":
            lzdfpackets = use_sampled_emission_columns(lzdfpackets, modelpath)
            print(
                "Each packet takes the emission type of its sampled emission, and the last absorption before it."
                " ARTIS samples each emission of a packet with equal probability. Thus, on average, each emission"
                " gets an equal part of the energy of the packet"
            )

        for shellgrouping in SHELLCOLUMNS:
            if shellgrouping == groupby or shellgrouping in velocityranges:
                # only an emission reads the thermal column, thus an absorption plot does not need that column
                lzdfpackets = add_shell_columns(
                    lzdfpackets, modelpath, shellgrouping, usethermal=usethermal and getemission
                )

        lzdfpackets = filter_packets_by_time(lzdfpackets, timelowdays, timehighdays, use_time, gamma)
        if gamma and (groupby in SHELLCOLUMNS or velocityranges):
            check_gamma_emission_record(lzdfpackets)

        lzdfpackets, inverse_solidangle_fraction = filter_packets_dirbin(
            lzdfpackets, directionbin, average_over_phi=average_over_phi, average_over_theta=average_over_theta
        )

    condition_nu_emit = pl.col(dirbin_nu_column).is_between(nu_min, nu_max) if getemission else pl.lit(value=False)
    condition_nu_abs = pl.col("absorption_freq").is_between(nu_min, nu_max) if getabsorption else pl.lit(value=False)
    lzdfpackets = lzdfpackets.filter(condition_nu_emit | condition_nu_abs)

    if getabsorption:
        lzdfpackets = lzdfpackets.with_columns(absorption_freq=get_boundbound_absorption_freq_expr()).filter(
            condition_nu_emit | condition_nu_abs
        )

    if velocityranges:

        def get_inrange_expr(thermalcolumns: bool) -> pl.Expr:
            """Return the test that the velocity of a packet is inside each range."""
            return pl.all_horizontal(
                pl.col(SHELLCOLUMNS[rangegrouping][1 if thermalcolumns else 0]).is_between(
                    vlow_kmps * km_to_cm, vhigh_kmps * km_to_cm, closed="left"
                )
                for rangegrouping, (vlow_kmps, vhigh_kmps) in velocityranges.items()
            )

        inrange_exprs: dict[str, pl.Expr] = {}
        if getemission:
            inrange_exprs[dirbin_nu_column] = get_inrange_expr(thermalcolumns=usethermal)
        if getabsorption:
            inrange_exprs["absorption_freq"] = get_inrange_expr(thermalcolumns=False)
        # A frequency of null fails each frequency filter, thus the packet leaves that contribution. The filter
        # above stays on the columns of the files, because polars applies that filter while it reads the files
        lzdfpackets = lzdfpackets.with_columns(**{
            nucolumn: pl.when(inrange_expr).then(pl.col(nucolumn)) for nucolumn, inrange_expr in inrange_exprs.items()
        }).filter(condition_nu_emit | condition_nu_abs)

    if getemission:
        cols |= {emtypecolumn, dirbin_nu_column}
        if emtypecolumn == "pellet_nucindex" and emtypecolumn not in lzdfpackets.collect_schema().names():
            msg = (
                f"The packets of {modelpath} hold no column pellet_nucindex, thus --groupby {groupby} cannot find the"
                " nuclide of a packet"
            )
            if directionbins_are_vpkt_observers:
                helptext = (
                    "ARTIS writes no nuclide for a virtual packet. Give --groupby element, ion, or line. For the"
                    " nuclides of the real packets, give --plotviewingangle in place of --plotvspecpol"
                )
            elif gamma:
                helptext = "An older ARTIS wrote no such column. Remove --showemission to plot the gamma-ray spectrum"
            else:
                helptext = "An older ARTIS wrote no such column. Give --groupby element, ion, or line"
            raise add_help_note(ValueError(msg), helptext)

    if getabsorption:
        cols |= {"absorption_type", "absorption_freq"}
        if groupby in SHELLCOLUMNS:
            cols.add(SHELLCOLUMNS[groupby][0])

    if directionbin != -1:
        if average_over_phi:
            cols.add("costhetabin")
        elif average_over_theta:
            cols.add("phibin")
        else:
            cols.add("dirbin")

    dfpackets = lzdfpackets.select(cs.by_name(cols, require_all=False)).collect()

    # The code reads these columns one time. The emission labels and the absorption labels both use them.
    # The memory becomes free when this function returns. Each absorption label is a line label.
    # Thus only an emission-only plot with a nuclide group can omit the linelist.
    needs_linelist = groupby not in SHELLCOLUMNS and (
        getabsorption or (getemission and emtypecolumn in {"emissiontype", "trueemissiontype"})
    )
    dflines = get_linelist_label_columns(modelpath, groupby) if needs_linelist else pl.DataFrame()

    if groupby in SHELLCOLUMNS:
        assert shelledges is not None
        shellexprs = {}
        if getemission:
            shellexprs["emissionshell"] = get_shell_index_expr(emtypecolumn, shelledges, shellunit)
        if getabsorption:
            shellexprs["absorptionshell"] = get_shell_index_expr(SHELLCOLUMNS[groupby][0], shelledges, shellunit)
        dfpackets = dfpackets.with_columns(**shellexprs).drop(*SHELLCOLUMNS[groupby], "absorption_type", strict=False)
        shellcolumns = pl.col(list(shellexprs))
        noutside, nnotset = dfpackets.select(
            noutside=pl.all_horizontal(shellcolumns.is_null()).sum(),
            nnotset=pl.any_horizontal(shellcolumns == SHELL_NOT_SET).sum(),
        ).row(0)
        if nnotset > 0:
            print_warning(
                f"{nnotset} packets have no thermal emission record, thus the series NOT SET holds them."
                " Drop --use-thermalemissiontype to group these packets by the position of the last interaction"
            )
        if noutside > 0:
            print_warning(f"{noutside} packets lie outside every shell, thus no series holds them")

    # scan_spectra_from_packets gives the same factors: a virtual packet has its own direction, and a real packet
    # needs the solid angle of its direction bin
    delta_time_s = (timehighdays - timelowdays) * day_to_s
    fluxfactor = (
        1.0 / (delta_time_s * constants.megaparsec_to_cm**2 * nprocs_read)
        if directionbins_are_vpkt_observers
        else inverse_solidangle_fraction / (delta_time_s * 4 * math.pi * constants.megaparsec_to_cm**2 * nprocs_read)
    )

    def bin_by_type(dfpkts: pl.DataFrame, typecolumn: str, nucolumn: str) -> pl.DataFrame:
        """Return the packet energy of each type and wavelength bin.

        The type is an emission code, an absorption code, or the index of a shell. A bin holds its lower edge, and the
        last bin also holds its upper edge, which are the rules of the spectrum kernel. The type and its bin then form
        one Int64 key, because one key groups faster than two.
        Times of plotspectra for a 3D kilonova model with 1e8 packets, 1 to 10 days, polars 2.2 (ion / line / shell):

        - this method: 0.76 s / 1.05 s / 0.74 s;
        - the bins from the Rust function get_bin_indices before the query: 0.83 s / 1.13 s / 0.79 s.
        """
        dfinrange = dfpkts.select(
            typecolumn, energy_column, lambda_angstroms=constants.c_ang_per_s / pl.col(nucolumn)
        ).filter(
            pl.col(typecolumn).is_not_null() & pl.col("lambda_angstroms").is_between(sorted_edges[0], sorted_edges[-1])
        )
        typedtype = dfinrange.schema[typecolumn]
        nbins = len(sorted_edges) - 1
        # the filter above keeps the last edge, and get_bin_index_expr puts it above the last bin
        binindex = get_bin_index_expr(pl.col("lambda_angstroms"), sorted_edges.tolist()).clip(upper_bound=nbins - 1)
        code = pl.col("key").floordiv(nbins)
        return (
            dfinrange
            .lazy()
            .select(key=pl.col(typecolumn).cast(pl.Int64) * nbins + binindex, energy=pl.col(energy_column))
            .group_by("key")
            .agg(pl.col("energy").sum())
            .select(
                code.cast(typedtype).alias(typecolumn),
                (pl.col("key") - code * nbins).cast(pl.Int32).alias("binindex"),
                pl.col("energy").alias(energy_column),
            )
            .collect()
        )

    def sum_by_label(dfbinned: pl.DataFrame, labelcolumn: str) -> pl.DataFrame:
        """Return the packet energy of each label and wavelength bin, with one sum for the codes of each label."""
        return (
            dfbinned
            .filter(pl.col(labelcolumn).is_not_null())
            .group_by(pl.col(labelcolumn).alias("label"), "binindex")
            .agg(pl.col(energy_column).sum())
        )

    def get_series_spectra(dflabels: pl.DataFrame, drawnnames: list[str]) -> dict[str, npt.NDArray[np.float64]]:
        """Return the f_lambda of each drawn label, and one "Other" series for all the other labels.

        A --groupby line plot of a 3D kilonova model has 1e5 labels. An array for each label took 0.6 s, and the
        plot draws only the labels of the ranking.
        """
        dfseries = (
            dflabels
            .with_columns(label=pl.when(pl.col("label").is_in(drawnnames)).then("label").otherwise(pl.lit("Other")))
            .group_by("label", "binindex")
            .agg(pl.col(energy_column).sum())
        )
        spectra: dict[str, npt.NDArray[np.float64]] = {}
        for (label,), dflabel in dfseries.partition_by("label", include_key=False, as_dict=True).items():
            binindices = dflabel["binindex"].to_numpy()
            spectrum = np.zeros(len(array_lambda), dtype=np.float64)
            spectrum[binindices] = dflabel[energy_column].to_numpy() * fluxfactor / array_delta_lambda[binindices]
            spectra[str(label)] = spectrum
        return spectra

    # the exclusion removes whole packets, thus the absorption of an excluded packet also leaves the plot
    if (
        getemission
        and groupby not in SHELLCOLUMNS
        and vpkt_match_emission_exclusion_to_opac
        and directionbins_are_vpkt_observers
    ):
        assert vpkt_config is not None
        assert opacchoiceindex is not None
        z_exclude = int(vpkt_config["z_excludelist"][opacchoiceindex])
        keptlabel: pl.Expr | None = None
        if z_exclude == -1:
            # no bound-bound, thus the bound-free, the free-free, and the NOT SET emission stay
            label = pl.col("emissiontype_str")
            keptlabel = label.str.contains("bound-free") | label.is_in(["free-free", "NOT SET"])
        elif z_exclude == -2:
            # no bound-free
            keptlabel = pl.col("emissiontype_str").str.contains("bound-free").not_()
        elif z_exclude > 0:
            elsymb = get_elsymbol(z_exclude)
            # an element label is the symbol alone, and an ion label or a line label starts with the symbol
            label = pl.col("emissiontype_str")
            keptlabel = ((label == elsymb) | label.str.starts_with(f"{elsymb} ")).not_()
        if keptlabel is not None:
            # the filter drops a code with no label, as the filter of the labelled packets did
            keptcodes = get_emission_type_labels(
                modelpath, dfpackets[emtypecolumn], dflines, groupby, emtypecolumn
            ).filter(keptlabel)[emtypecolumn]
            dfpackets = dfpackets.filter(pl.col(emtypecolumn).is_in(keptcodes.implode()))

    # a shell index comes from the position of each packet, thus the index is the type of the packet
    emission_typecolumn = "emissionshell" if groupby in SHELLCOLUMNS else emtypecolumn
    absorption_typecolumn = "absorptionshell" if groupby in SHELLCOLUMNS else "absorption_type"
    dfemission = bin_by_type(dfpackets, emission_typecolumn, dirbin_nu_column) if getemission else None
    dfabsorption = bin_by_type(dfpackets, absorption_typecolumn, "absorption_freq") if getabsorption else None
    del dfpackets

    if groupby in SHELLCOLUMNS:
        assert shelledges is not None
        shelllabels = get_shell_label_of_index(shelledges, shellunit)
        if dfemission is not None:
            dfemission = dfemission.with_columns(
                emissiontype_str=pl.col("emissionshell").replace_strict(shelllabels, return_dtype=pl.String)
            ).drop("emissionshell")
        if dfabsorption is not None:
            dfabsorption = dfabsorption.with_columns(
                absorptiontype_str=pl.col("absorptionshell").replace_strict(shelllabels, return_dtype=pl.String)
            ).drop("absorptionshell")

    # The code adds the labels after it bins the packets. Thus it finds a label only for a code that a packet uses.
    if dfemission is not None and groupby not in SHELLCOLUMNS:
        dfemission = dfemission.join(
            get_emission_type_labels(modelpath, dfemission[emtypecolumn], dflines, groupby, emtypecolumn),
            on=emtypecolumn,
            how="left",
        ).drop(emtypecolumn)

    if dfabsorption is not None and groupby not in SHELLCOLUMNS:
        abstypelabels = get_absorption_type_labels(dfabsorption["absorption_type"], dflines, groupby)
        dfabsorption = dfabsorption.join(abstypelabels, on="absorption_type", how="left").drop("absorption_type")

    labelframes = {
        kind: sum_by_label(dfbinned, labelcolumn)
        for kind, dfbinned, labelcolumn in (
            ("emission", dfemission, "emissiontype_str"),
            ("absorption", dfabsorption, "absorptiontype_str"),
        )
        if dfbinned is not None
    }
    del dflines, dfemission, dfabsorption

    if velocityranges and all(dflabels.is_empty() for dflabels in labelframes.values()):
        print_warning("No packet of the time range and the x range lies inside each velocity range")

    # the packet energy of each label gives the ranking. A sort by label gives equal energies the same order in each run
    group_energy_sum: dict[str, float] = {}
    if labelframes:
        dftotals = (
            pl
            .concat([dflabels.select("label", energy_column) for dflabels in labelframes.values()])
            .group_by("label")
            .agg(pl.col(energy_column).sum())
            .sort("label")
        )
        group_energy_sum = dict(zip(dftotals["label"].to_list(), dftotals[energy_column].to_list(), strict=True))

    # the small contributions join one group here, thus the code below gives one spectrum for them
    allgroupnames, other_groupnames = rank_flux_series_names(group_energy_sum, maxseriescount, fixedionlist)
    drawnnames = allgroupnames.copy()
    if other_groupnames:
        allgroupnames = [*allgroupnames, "Other"]

    # some labels occur only in emission, e.g. "Fe II bound-free". Thus each kind has its own series
    emission_spectra: dict[str, npt.NDArray[np.float64]] = (
        get_series_spectra(labelframes["emission"], drawnnames) if "emission" in labelframes else {}
    )
    absorption_spectra: dict[str, npt.NDArray[np.float64]] = (
        get_series_spectra(labelframes["absorption"], drawnnames) if "absorption" in labelframes else {}
    )

    # a filter applies to the spectrum of each series, as scan_spectra_from_packets applies it to one spectrum
    if filterfunc is not None:
        for spectra in (emission_spectra, absorption_spectra):
            for groupname, spectrum in spectra.items():
                spectra[groupname] = np.asarray(filterfunc(spectrum), dtype=np.float64)

    array_flambda_emission_total = np.zeros_like(array_lambda, dtype=float)
    contribution_list = []
    for groupname in allgroupnames:
        array_flambda_emission = emission_spectra.get(groupname, np.zeros_like(array_lambda, dtype=float))
        array_flambda_absorption = absorption_spectra.get(groupname, np.zeros_like(array_lambda, dtype=float))
        array_flambda_emission_total += array_flambda_emission

        fluxcontribthisseries = abs(get_flux_of_bins(array_flambda_emission, array_delta_lambda)) + abs(
            get_flux_of_bins(array_flambda_absorption, array_delta_lambda)
        )

        if fluxcontribthisseries > 0.0:
            contribution_list.append(
                FluxContributionTuple(
                    fluxcontrib=fluxcontribthisseries,
                    linelabel=groupname,
                    array_flambda_emission=array_flambda_emission,
                    array_flambda_absorption=array_flambda_absorption,
                    color=None,
                )
            )

    return contribution_list, array_flambda_emission_total, array_lambda


def rank_flux_series_names(
    fluxofname: Mapping[str, float], maxseriescount: int | None, fixedionlist: Sequence[str] | None = None
) -> tuple[list[str], list[str]]:
    """Return the names that the plot draws, in the order of the series, and the names of the "Other" series.

    A --fixedionlist gives the names in the order of the list. Without that list, the names come in the
    order of the flux. Each name after maxseriescount joins "Other", and a name that is already "Other"
    joins it as well. A name that the list repeats keeps its first place, because the plot draws each series once.
    """

    def flux_of_name(name: str) -> float:
        return fluxofname[name]

    namesbyflux = sorted(fluxofname, key=flux_of_name, reverse=True)
    if fixedionlist:
        # the plot drew the series of a repeated name two times, thus the stacked total was above the spectrum
        orderednames = list(dict.fromkeys(name for name in fixedionlist if name in fluxofname))
    else:
        orderednames = [name for name in namesbyflux if name != "Other"]
    keptnames = orderednames if maxseriescount is None else orderednames[:maxseriescount]

    keptset = set(keptnames)

    return keptnames, [name for name in namesbyflux if name not in keptset]


def print_contribution_table(
    kept: Sequence[FluxContributionTuple],
    other: Sequence[FluxContributionTuple],
    arraylambda_angstroms: npt.NDArray[np.floating],
    arraydeltalambda: npt.NDArray[np.floating] | None = None,
) -> None:
    """Print one aligned line for each drawn series with its integrated flux and its share, and one line for Other.

    The share is a part of the emission or of the absorption of all the series. A series with no emission and no
    absorption gets no line of its own, thus a person and an agent can read the table at a glance.

    arraydeltalambda gives the width of each wavelength bin of the packets, and the flux is then the sum of f_λ Δλ
    over the bins. The emission files give only the bin centres, thus with None the flux uses the trapezoidal rule.
    """

    def integrate(values: npt.NDArray[np.floating]) -> float:
        if arraydeltalambda is None:
            return abs(float(np.trapezoid(values, x=arraylambda_angstroms)))
        return abs(get_flux_of_bins(values, arraydeltalambda))

    emission = {row.linelabel: integrate(row.array_flambda_emission) for row in [*kept, *other]}
    absorption = {row.linelabel: integrate(row.array_flambda_absorption) for row in [*kept, *other]}
    totalemission, totalabsorption = sum(emission.values()), sum(absorption.values())

    def get_flux_text(label: str) -> str:
        parts = [
            f"{kind} {flux:.2e} ({flux / total:5.1%})"
            for kind, flux, total in (
                ("emission", emission[label], totalemission),
                ("absorption", absorption[label], totalabsorption),
            )
            if flux > 0.0 and total > 0.0
        ]
        return "  ".join(parts)

    drawn = [row.linelabel for row in kept if emission[row.linelabel] > 0.0 or absorption[row.linelabel] > 0.0]
    othernames = [row.linelabel for row in other if row.linelabel != "Other"]
    labelwidth = max((len(label) for label in [*drawn, "Other"]), default=5)
    if arraydeltalambda is None:
        methodtext = (
            f"∫ f_λ dλ from {arraylambda_angstroms.min():.5g} to {arraylambda_angstroms.max():.5g} Å (trapezoidal rule)"
        )
    else:
        lambdalow = float(np.min(arraylambda_angstroms - 0.5 * arraydeltalambda))
        lambdahigh = float(np.max(arraylambda_angstroms + 0.5 * arraydeltalambda))
        nbins = len(arraydeltalambda)
        methodtext = (
            f"Σ f_λ Δλ over {nbins} wavelength {'bin' if nbins == 1 else 'bins'} from {lambdalow:.5g} to"
            f" {lambdahigh:.5g} Å"
        )
    print(f"  Flux at 1 Mpc [erg/s/cm^2] of each series = {methodtext}, and its share of the sum of all the series:")
    for label in drawn:
        print(f"    {label:<{labelwidth}}  {get_flux_text(label)}")
    if nodata := len(kept) - len(drawn):
        print(f"    {nodata} drawn series have no emission and no absorption")
    # the host of a remote model merges the small series into one row "Other" before it sends them, thus the flux of
    # "Other" adds each row of other, and the line gives no number of series
    emission["Other"] = sum(emission[row.linelabel] for row in other)
    absorption["Other"] = sum(absorption[row.linelabel] for row in other)
    if emission["Other"] > 0.0 or absorption["Other"] > 0.0:
        # merge_other_flux_series keeps these 3 series of a remote model
        largest = sorted(othernames, key=lambda name: emission[name] + absorption[name], reverse=True)[:3]
        largesttext = f"  (the largest are {', '.join(largest)})" if largest else ""
        print(f"    {'Other':<{labelwidth}}  {get_flux_text('Other')}{largesttext}")


def print_integrated_flux(
    arr_df_on_dx: npt.NDArray[np.floating] | pl.Series,
    arr_x: npt.NDArray[np.floating] | pl.Series,
    arr_delta_x: npt.NDArray[np.floating] | pl.Series | None = None,
) -> float:
    """Print and return the flux integrated over the given x range [erg/s/cm2 at 1 Mpc].

    arr_delta_x gives the width of each bin of a packet histogram in the unit of arr_x. The flux is then the sum of
    the flux density times the width of each bin. The range goes from the first bin edge to the last bin edge. With
    None, the flux is the trapezoidal integral over the points.

    The flux keeps the sign of the flux density, because a Stokes flux Q or U can be negative. Thus the integral goes
    from the lower end of x to the upper end, also for points in decreasing order. A step back in x, e.g. where two
    parts of a reference spectrum overlap, subtracts its flux.
    """
    flux_density = np.nan_to_num(arr_df_on_dx, nan=0.0)
    if arr_delta_x is None:
        direction = -1.0 if arr_x[-1] < arr_x[0] else 1.0
        integrated_flux = direction * float(np.trapezoid(flux_density, x=arr_x))
        methodtext = "trapezoidal rule"
    else:
        integrated_flux = float(np.sum(flux_density * np.abs(np.asarray(arr_delta_x))))
        methodtext = "sum of the flux density times the bin width"
    # the flux of a packet histogram covers each bin from edge to edge
    halfwidths = 0.0 if arr_delta_x is None else 0.5 * np.asarray(arr_delta_x)
    x_min = float(np.min(np.asarray(arr_x) - halfwidths))
    x_max = float(np.max(np.asarray(arr_x) + halfwidths))

    # x is the name of the axis in the code, and the line below it names the unit of that axis
    print_detail(
        f"Integrated flux ({x_min:.5g} to {x_max:.5g}, {methodtext}): {integrated_flux:.3e} erg/s/cm2 at 1 Mpc"
    )
    return integrated_flux


# the folder of the reference spectra in the data of artistools
REFERENCE_SPECTRA_FOLDER: t.Final = "data/refspectra"


def get_reference_spectrum(filepath: Path | str, metadata: dict[str, t.Any]) -> pl.DataFrame:
    """Return a reference spectrum in the rest frame, after its extinction correction and its telluric mask.

    The metadata file gives the redshift z. A spectrum with no z is in the rest frame by design (z = 0), and the
    function logs a warning. A plot can compare a reference spectrum with an ARTIS spectrum only in one frame, thus
    this assumption is necessary. Give z: 0 in the metadata of a spectrum that is in the rest frame, e.g. a model.
    The caller gives the metadata, thus these corrections and the corrections of the caller use one version of the
    metadata file. The caller applies the distance, the scale factor, and the scale in time.
    """
    flambdaindex = metadata.get("f_lambda_columnindex", 1)

    # a file of whole numbers gives integer columns, and the extinction law accepts only floats
    specdata = read_wsv(filepath, has_header=False, comment_prefix="#").select(
        cs.by_index(0).cast(pl.Float64).alias("lambda_angstroms"),
        cs.by_index(flambdaindex).cast(pl.Float64).alias("f_lambda"),
    )

    if "a_v" in metadata and "r_v" in metadata:
        from extinction import apply
        from extinction import ccm89

        specdata = specdata.with_columns(
            f_lambda=apply(
                ccm89(
                    specdata["lambda_angstroms"].to_numpy(writable=True),
                    a_v=-metadata["a_v"],
                    r_v=metadata["r_v"],
                    unit="aa",
                ),
                specdata["f_lambda"].to_numpy(),
            )
        )
        print(
            f"Correcting for reddening using CCM89 law with A_V = {metadata['a_v']}"
            f" and R_V = {metadata.get('r_v', 3.1)}"
        )

    if metadata.get("mask_telluric"):
        # the telluric bands are at fixed wavelengths in the observed frame, thus the mask comes before the de-redshift
        print("Masking telluric regions")
        bands = [(1.35e4, 1.44e4), (1.8e4, 1.94e4)]  # [Angstroms]
        isintelluricband = pl.any_horizontal([
            pl.col("lambda_angstroms").is_between(band_low, band_high, closed="both") for band_low, band_high in bands
        ])
        specdata = specdata.with_columns(
            f_lambda=pl.when(isintelluricband).then(pl.lit(math.nan)).otherwise(pl.col("f_lambda"))
        )

    if "z" not in metadata:
        print_warning(
            f"The metadata of {Path(filepath).name} gives no redshift z, thus artistools takes the spectrum to be"
            " in the rest frame (z = 0)"
        )
        return specdata

    z = parse_metadata_redshift(metadata["z"], get_metadata_path(Path(filepath)), minimum=-1.0, allowminimum=False)
    if z == 0.0:
        print_detail("The metadata gives z = 0, thus the spectrum is in the rest frame")
    else:
        # the de-redshift divides the wavelength by (1 + z). Thus the flux density in the rest frame
        # is (1 + z) times the observed one, because the same energy falls in a narrower band
        specdata = specdata.with_columns(
            lambda_angstroms=pl.col("lambda_angstroms") / (1 + z), f_lambda=pl.col("f_lambda") * (1 + z)
        )
        print(f"Correcting for redshift z = {z}")

    return specdata


def get_spatial_scale_deltalogx(
    modelfolders: Sequence[Path], scale: t.Literal["smallest", "largest"]
) -> tuple[float, str, list[str]]:
    """Return the value of --deltalogx for the smallest or the largest spatial scale, a note, and the method lines.

    In a homologous flow, each spatial scale of the model grid is a constant width Δv in velocity. A feature narrower
    than the Doppler shift across the smallest spatial scale comes from the grid. One bin width applies to all the
    models. The smallest spatial scale of all the models gives bins that lose no detail of the grid. The largest
    spatial scale of all the models gives bins that show no detail that is finer than the grid.
    """
    spatialscales = {modelfolder: get_spatial_scales(modelfolder) for modelfolder in modelfolders}
    smallestmodel = min(spatialscales, key=lambda modelfolder: spatialscales[modelfolder][0])
    largestmodel = max(spatialscales, key=lambda modelfolder: spatialscales[modelfolder][1])
    choices = {
        "smallest": (spatialscales[smallestmodel][0], smallestmodel, "lose no detail of the grid"),
        "largest": (
            spatialscales[largestmodel][1],
            largestmodel,
            (
                "are at least as wide as each spatial scale of all the models. Thus the bins show no detail that is"
                " finer than the grid"
            ),
        ),
    }
    velocity, scalemodelfolder, _ = choices[scale]
    otherscale = "largest" if scale == "smallest" else "smallest"
    note = (
        f"--deltalogx {scale}scale = Δv/c = {velocity / C_cm_per_s:.3g}, where Δv = {velocity / km_to_cm:.0f} km/s is"
        f" the {scale} spatial scale in {get_model_name(scalemodelfolder)}. The resolving power is λ/Δλ = c/Δv ="
        f" {C_cm_per_s / velocity:.0f}. --deltalogx {otherscale}scale gives {choices[otherscale][0] / C_cm_per_s:.3g}"
    )
    method = [
        (
            "Δv is a spatial scale of the model grid in velocity. In a homologous flow, Δv stays constant with time. A"
            " spectral feature with Δλ/λ less than the smallest Δv/c comes from the grid and not from the physics."
        ),
        *(
            f"The {name} spatial scale of the models: Δv = {width / km_to_cm:.0f} km/s in"
            f" {resolve_modelpath(widthmodel)}. Δv/c = {width / C_cm_per_s:.3g}, and λ/Δλ = c/Δv ="
            f" {C_cm_per_s / width:.0f}. Bins of this width {effect}."
            for name, (width, widthmodel, effect) in choices.items()
        ),
        f"--deltalogx {scale}scale selects the {scale} spatial scale.",
        *(
            f"{resolve_modelpath(modelfolder)}: {description}."
            for modelfolder, (_, _, description) in spatialscales.items()
        ),
        (
            "The Monte Carlo noise of the packets can make the resolution worse than this estimate. The estimate does"
            " not include this noise."
        ),
    ]
    return velocity / C_cm_per_s, note, method


def model_covers_timedays(
    modelpath: Path | str, timedays: str | float | None, *, clamp_to_timesteps: bool = True, quiet: bool = False
) -> bool:
    """Return False if timedays names a time or a range outside the timesteps of the model, and warn unless quiet.

    A --timemin and --timemax range outside a model skips that model with a warning, thus a time or a range of
    --timedays does the same. A range must also hold a timestep that get_time_range selects, e.g. a timestep
    midpoint. A text that is not a number gives True, because get_time_range gives its message.
    """
    if timedays is None:
        return True
    dayrange = parse_timedays_range(timedays)
    if dayrange is None:
        try:
            timedays_float = float(str(timedays).rstrip("d"))
        except ValueError:
            return True
        dayrange = (timedays_float, timedays_float)

    tstart_first = get_timestep_times(modelpath, loc="start")[0]
    tend_last = get_timestep_times(modelpath, loc="end")[-1]
    rangelow, rangehigh = dayrange
    # the 6 significant digits of timesteps.out can put tend_last below the true end, as in get_timestep_of_timedays
    startsbeforeend = rangelow <= tend_last or math.isclose(rangelow, tend_last, rel_tol=1e-5)
    if rangehigh >= tstart_first and startsbeforeend:
        try:
            get_time_range(modelpath, timedays_range_str=timedays, clamp_to_timesteps=clamp_to_timesteps)
        except ValueError as exc:
            if not quiet:
                print_warning(f"{get_model_logname(modelpath)}: {exc}. The plot skips this model at this time")
            return False
        return True

    if not quiet:
        rangetext = f"{rangelow:g} days" if rangelow == rangehigh else f"{rangelow:g} to {rangehigh:g} days"
        print_warning(
            f"{get_model_logname(modelpath)}: no timestep covers {rangetext}, because the timesteps cover"
            f" {tstart_first:.2f} to {tend_last:.2f} days. The plot skips this model at this time"
        )
    return False


def get_xy_spectrum(
    flambda_array: npt.NDArray[np.floating],
    arraylambda_angstroms: npt.NDArray[np.floating],
    *,
    arraydeltalambda: npt.NDArray[np.floating] | None,
    xunit: str,
    yvariable: str,
    fluxdistance_mpc: float,
) -> pl.LazyFrame:
    """Return the x series and the y series of one flux array, in the given units.

    arraydeltalambda gives the width of each wavelength bin of the packets, thus each bin converts as the bins of
    scan_spectra_from_packets do. The emission files give only the bin centres, thus their widths are None.
    """
    widthcolumns = {} if arraydeltalambda is None else {"delta_lambda": arraydeltalambda}
    return get_dfspectrum_x_y_with_units(
        pl.DataFrame({"f_lambda": flambda_array, "lambda_angstroms": arraylambda_angstroms, **widthcolumns}),
        xunit=xunit,
        yvariable=yvariable,
        fluxdistance_mpc=fluxdistance_mpc,
    )


def get_emission_contributions(
    modelpath: Path,
    *,
    frompackets: bool,
    showemission: bool,
    showabsorption: bool,
    filterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None,
    xmin: float,
    xmax: float,
    xunit: str,
    timestepmin: int,
    timestepmax: int,
    timemin: float,
    timemax: float,
    dirbin: int | None,
    average_over_phi: bool,
    average_over_theta: bool,
    maxseriescount: int,
    fixedionlist: list[str] | None,
    emissionevent: EmissionEvent,
    deltax: float | None,
    deltalogx: float | None,
    deltalambda: float | None,
    maxpacketfiles: int | None,
    groupby: str,
    use_time: t.Literal["escape", "emission", "arrival"],
    gamma: bool,
    directionbins_are_vpkt_observers: bool,
    vpkt_match_emission_exclusion_to_opac: bool,
    shelledges: Sequence[float] | None,
    shellunit: t.Literal["kmps", "c", "ye"],
    velocityranges: Mapping[str, tuple[float, float]] | None,
) -> tuple[
    list[FluxContributionTuple], npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating] | None
]:
    """Return the flux contribution of each series, the total emitted flux, and the wavelength grid with its bin widths.

    With frompackets, the function reads the packets files. Without it, the function reads the emission file and the
    absorption file that ARTIS writes for each timestep. The total emitted flux is the net spectrum, thus a plot of the
    absorption alone also reads the emission. The packets give the width of each wavelength bin [Å]. The emission
    files give only the bin centres, thus the widths are then None.
    """
    lambda_bin_edges = (
        np.sort(
            get_lambda_bin_edges(
                xmin,
                xmax,
                deltax=deltax,
                deltalogx=deltalogx,
                deltalambda=deltalambda,
                xunit=xunit,
                modelpath=modelpath,
                gamma=gamma,
            )
        )
        if frompackets
        else None
    )

    def read_contributions(
        getemission: bool, getabsorption: bool
    ) -> tuple[list[FluxContributionTuple], npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        """Return the contributions, the total emitted flux, and the wavelength grid of the selected processes."""
        if lambda_bin_edges is None:
            assert not vpkt_match_emission_exclusion_to_opac
            # the emission files of exspec hold no sampled emission, thus resolve_frompackets selects the packets
            assert emissionevent != "sampled"
            lambda_min, lambda_max = convert_xlimits_to_lambda_range(xmin, xmax, xunit)

            return get_flux_contributions(
                modelpath,
                timestepmin,
                timestepmax,
                filterfunc=filterfunc,
                getemission=getemission,
                getabsorption=getabsorption,
                use_lastemissiontype=emissionevent == "last",
                directionbin=dirbin,
                average_over_phi=average_over_phi,
                average_over_theta=average_over_theta,
                lambda_min=lambda_min,
                lambda_max=lambda_max,
                maxseriescount=maxseriescount,
                fixedionlist=fixedionlist,
            )

        return get_flux_contributions_from_packets(
            modelpath,
            timelowdays=timemin,
            timehighdays=timemax,
            lambda_bin_edges=lambda_bin_edges,
            getemission=getemission,
            getabsorption=getabsorption,
            maxpacketfiles=maxpacketfiles,
            filterfunc=filterfunc,
            groupby=groupby,
            use_time=use_time,
            fixedionlist=fixedionlist,
            maxseriescount=maxseriescount + 20,
            gamma=gamma,
            emissionevent=emissionevent,
            directionbin=dirbin,
            average_over_phi=average_over_phi,
            average_over_theta=average_over_theta,
            directionbins_are_vpkt_observers=directionbins_are_vpkt_observers,
            vpkt_match_emission_exclusion_to_opac=vpkt_match_emission_exclusion_to_opac,
            shelledges=shelledges,
            shellunit=shellunit,
            velocityranges=velocityranges,
        )

    contribution_list, array_flambda_emission_total, arraylambda_angstroms = read_contributions(
        showemission, showabsorption
    )
    if not showemission:
        # the emission of each series would change the ranking of the absorption series, thus only the total
        # comes from this call
        _, array_flambda_emission_total, _ = read_contributions(getemission=True, getabsorption=False)

    arraydeltalambda = None if lambda_bin_edges is None else np.diff(lambda_bin_edges)
    return contribution_list, array_flambda_emission_total, arraylambda_angstroms, arraydeltalambda


def collect_emission_and_absorption(
    contributions: Sequence[FluxContributionTuple],
    arraylambda_angstroms: npt.NDArray[np.floating],
    *,
    arraydeltalambda: npt.NDArray[np.floating] | None,
    showemission: bool,
    showabsorption: bool,
    xunit: str,
    yvariable: str,
    fluxdistance_mpc: float,
) -> tuple[list[pl.DataFrame], list[pl.DataFrame]]:
    """Return the emission spectra and the absorption spectra of every contribution.

    One call of collect_all runs every query together. A call of collect for each contribution runs them in turn,
    which costs about four times as much for the default series count. The emission queries and the
    absorption queries are independent, thus one call takes both sets.
    """
    emissionarrays = [contribution.array_flambda_emission for contribution in contributions] if showemission else []
    absorptionarrays = (
        [contribution.array_flambda_absorption for contribution in contributions] if showabsorption else []
    )
    collected = pl.collect_all(
        get_xy_spectrum(
            flambda_array,
            arraylambda_angstroms,
            arraydeltalambda=arraydeltalambda,
            xunit=xunit,
            yvariable=yvariable,
            fluxdistance_mpc=fluxdistance_mpc,
        )
        for flambda_array in [*emissionarrays, *absorptionarrays]
    )

    return collected[: len(emissionarrays)], collected[len(emissionarrays) :]


@clear_at_reload("output")
@modelpath_cache(maxsize=64)
def has_gamma_spec_file(modelfolder: Path) -> bool:
    """Return True if the model folder has gamma_spec.out.

    The spectrum viewer resolves the arguments at each change, and the search of the subfolders is slow on a network
    drive. Thus a file that exspec writes later stays unknown until Reload Data clears the cache, and until then the
    plot reads the packets.
    """
    return firstexisting_or_none("gamma_spec.out", folder=modelfolder) is not None


@clear_at_reload("output")
@modelpath_cache(maxsize=64)
def get_no_sampled_emission_reason(modelfolder: Path) -> str | None:
    """Return why the packets of the model hold no sampled emission, or None if they hold it.

    A model folder with no packets also gives None, and the packets reader gives its error later. The spectrum viewer
    resolves the arguments at each change. Thus the cache keeps the result until Reload Data clears it, also after a
    new run of ARTIS in the folder.
    """
    columnnames = get_packets_column_names(modelfolder)
    return None if columnnames is None else get_no_sampled_emission_message(modelfolder, columnnames)


def read_packets_in_time_range(
    modelpath: Path, timelow: float, timehigh: float, *, maxpacketfiles: int | None, gamma: bool
) -> tuple[int, pl.DataFrame]:
    """Return the count of the packets files that the function read, and the escaped packets between two times.

    Each panel of --multispecplot shows one epoch, thus one read of the union of their time ranges serves them all.
    Each panel then selects its own arrival times from the frame in memory.
    """
    nprocs_read, dfpackets = scan_packets(
        modelpath,
        maxpacketfiles=maxpacketfiles,
        packet_type="TYPE_ESCAPE",
        escape_type="TYPE_GAMMA" if gamma else "TYPE_RPKT",
    )
    # scan_spectra_from_packets reads only the time, the frequency, the energy, and the direction bin of each
    # packet. The packets files hold about 40 columns, thus a frame of every column needs about ten times the memory
    return (
        nprocs_read,
        dfpackets
        .filter(pl.col("t_arrive_d").is_between(timelow, timehigh))
        .select(cs.by_name("t_arrive_d", "nu_rf", "e_rf", "dirbin", "costhetabin", "phibin", require_all=False))
        .collect(),
    )


def read_dirbin_spectra(
    modelpath: Path,
    directionbins: Sequence[int],
    *,
    timestepmin: int,
    timestepmax: int,
    timemin: float,
    timemax: float,
    xmin: float,
    xmax: float,
    xunit: str,
    yvariable: str,
    fluxdistance_mpc: float,
    frompackets: bool,
    vpkt_observers: bool,
    average_over_phi: bool,
    average_over_theta: bool,
    usedegrees: bool,
    filterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None,
    use_time: t.Literal["arrival", "emission", "escape"],
    maxpacketfiles: int | None,
    gamma: bool,
    deltax: float | None,
    deltalogx: float | None,
    deltalambda: float | None,
    stokesparam: str,
    nprocs_read_dfpackets: tuple[int, pl.DataFrame] | None,
) -> tuple[dict[int, pl.DataFrame], dict[int, str]] | None:
    """Return the spectrum of each direction bin in the x range, and the definition of each bin.

    The source is the packets files with frompackets, the virtual packet spectra with vpkt_observers, and the spectrum
    files of exspec otherwise. Each frame keeps the nearest bin beyond each end of the x range. A requested bin with
    no data drops out. If no requested bin has data, the angle average of bin -1 replaces them. The function returns
    None if the model also has no angle average.
    """
    dirbin_definitions = get_dirbin_definitions(
        modelpath,
        directionbins,
        vpkt_observers=vpkt_observers,
        average_over_phi=average_over_phi,
        average_over_theta=average_over_theta,
        usedegrees=usedegrees,
    )

    if frompackets:
        viewinganglespectra = scan_spectra_from_packets(
            modelpath,
            timelowdays=timemin,
            timehighdays=timemax,
            lambda_bin_edges=get_lambda_bin_edges(
                xmin,
                xmax,
                deltax=deltax,
                deltalogx=deltalogx,
                deltalambda=deltalambda,
                xunit=xunit,
                modelpath=modelpath,
                gamma=gamma,
            ),
            use_time=use_time,
            maxpacketfiles=maxpacketfiles,
            average_over_phi=average_over_phi,
            average_over_theta=average_over_theta,
            fluxfilterfunc=filterfunc,
            nprocs_read_dfpackets=nprocs_read_dfpackets,
            directionbins_are_vpkt_observers=vpkt_observers,
            gamma=gamma,
            # the packets of each requested bin take a pass of the Rust kernel, thus the plot asks only for its bins
            directionbins=directionbins,
            # the squared energies of the packets give the noise of --shownoise and of the summary line. On a model
            # with 4e8 packets, the sums of the squares did not change the time of the command
            relnoise=True,
        )

    elif vpkt_observers:
        # read virtual packet files (after running plotartisspectrum --makevspecpol)
        timeavg = (timemin + timemax) / 2.0
        viewinganglespectra = {
            dirbin: scan_vspecpol_spectrum(
                modelpath,
                timeavg,
                dirbin,
                stokesparam=stokesparam,
                fluxfilterfunc=filterfunc,
                timemin=timemin,
                timemax=timemax,
            )
            for dirbin in directionbins
            if dirbin >= 0
        }
    else:
        viewinganglespectra = scan_spectra(
            modelpath=modelpath,
            timestepmin=timestepmin,
            timestepmax=timestepmax,
            average_over_phi=average_over_phi,
            average_over_theta=average_over_theta,
            fluxfilterfunc=filterfunc,
            gamma=gamma,
            # bin -1 stays, because the plot shows it in place of a bin that the model does not have
            directionbins=[-1, *directionbins],
        )

    missingdirectionbins = [dirbin for dirbin in directionbins if dirbin not in viewinganglespectra]
    founddirectionbins = [dirbin for dirbin in directionbins if dirbin in viewinganglespectra]
    if missingdirectionbins:
        missingtext = f"No data for direction bin(s): {missingdirectionbins}"
        filehint = (
            ". A plot from the spectrum files reads the direction bins from spec_res.out. ARTIS writes the files of"
            " each direction bin in speclc_angle_res/, and mergeangleres.py of ARTIS merges them into spec_res.out"
            if not frompackets and not vpkt_observers and not gamma
            else ""
        )
        if founddirectionbins:
            print_warning(f"{missingtext}{filehint}")
            directionbins = founddirectionbins
        elif -1 in viewinganglespectra:
            print_warning(f"{missingtext}, thus the plot shows the spectrum of all directions (bin -1){filehint}")
            directionbins = [-1]
            dirbin_definitions = get_dirbin_definitions(modelpath, directionbins, usedegrees=usedegrees)
        else:
            print(missingtext)
            print("No data to plot")
            return None

    # the noise warning comes after the fallback, thus it names only the bins that the plot draws
    if not frompackets and not vpkt_observers and any(dirbin >= 0 for dirbin in directionbins):
        warn_direction_bin_noise(
            "gamma_spec_res.out" if gamma else "spec_res.out",
            average_over_phi=average_over_phi,
            average_over_theta=average_over_theta,
        )

    if any(dirbin != -1 for dirbin in directionbins):
        print_theta_phi_definitions()

    spectra = pl.collect_all([
        df_filter_minmax_bracketed(
            get_dfspectrum_x_y_with_units(
                viewinganglespectra[dirbin], xunit=xunit, yvariable=yvariable, fluxdistance_mpc=fluxdistance_mpc
            ),
            colname="x",
            minval=xmin,
            maxval=xmax,
        )
        for dirbin in directionbins
    ])
    return dict(zip(directionbins, spectra, strict=True)), dirbin_definitions


# the names before the readers took the prefix scan_ or read_. Each alias keeps the old signature, thus a script
# of a user still runs, and it gives a DeprecationWarning that names the new function
@warnings.deprecated("get_spectra is deprecated. Use scan_spectra.")
def get_spectra(
    modelpath: Path,
    timestepmin: int,
    timestepmax: int | None = None,
    fluxfilterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None = None,
    average_over_theta: bool = False,
    average_over_phi: bool = False,
    gamma: bool = False,
    directionbins: Sequence[int] | None = None,
) -> dict[int, pl.LazyFrame]:
    """Return the result of scan_spectra, the new name of this function."""
    return scan_spectra(
        modelpath,
        timestepmin,
        timestepmax,
        fluxfilterfunc=fluxfilterfunc,
        average_over_theta=average_over_theta,
        average_over_phi=average_over_phi,
        gamma=gamma,
        directionbins=directionbins,
    )


@warnings.deprecated("get_from_packets is deprecated. Use scan_spectra_from_packets.")
def get_from_packets(
    modelpath: Path | str,
    timelowdays: float,
    timehighdays: float,
    lambda_bin_edges: npt.NDArray[np.floating] | None = None,
    use_time: t.Literal["arrival", "emission", "escape"] = "arrival",
    maxpacketfiles: int | None = None,
    average_over_phi: bool = False,
    average_over_theta: bool = False,
    fluxfilterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None = None,
    nprocs_read_dfpackets: tuple[int, pl.DataFrame | pl.LazyFrame] | None = None,
    directionbins_are_vpkt_observers: bool = False,
    directionbins: Sequence[int] | None = None,
    gamma: bool = False,
    relnoise: bool = False,
) -> dict[int, pl.LazyFrame]:
    """Return the result of scan_spectra_from_packets, the new name of this function."""
    return scan_spectra_from_packets(
        modelpath,
        timelowdays,
        timehighdays,
        lambda_bin_edges=lambda_bin_edges,
        use_time=use_time,
        maxpacketfiles=maxpacketfiles,
        average_over_phi=average_over_phi,
        average_over_theta=average_over_theta,
        fluxfilterfunc=fluxfilterfunc,
        nprocs_read_dfpackets=nprocs_read_dfpackets,
        directionbins_are_vpkt_observers=directionbins_are_vpkt_observers,
        directionbins=directionbins,
        gamma=gamma,
        relnoise=relnoise,
    )


@warnings.deprecated("read_spec is deprecated. Use scan_spec.")
def read_spec(modelpath: Path | str, gamma: bool = False) -> pl.LazyFrame:
    """Return the result of scan_spec, the new name of this function."""
    return scan_spec(Path(modelpath), gamma=gamma)


@warnings.deprecated("read_spec_res is deprecated. Use scan_spec_res.")
def read_spec_res(modelpath: Path | str, gamma: bool = False) -> dict[int, pl.LazyFrame]:
    """Return the result of scan_spec_res, the new name of this function."""
    return scan_spec_res(Path(modelpath), gamma=gamma)


@warnings.deprecated("read_specpol_res is deprecated. Use scan_specpol_res.")
def read_specpol_res(modelpath: Path | str) -> dict[int, pl.LazyFrame]:
    """Return the result of scan_specpol_res, the new name of this function."""
    return scan_specpol_res(Path(modelpath))


@warnings.deprecated("get_specpol_data is deprecated. Use scan_specpol_data.")
def get_specpol_data(dirbin: int = -1, modelpath: Path | None = None) -> dict[str, pl.LazyFrame]:
    """Return the result of scan_specpol_data, the new name of this function."""
    return scan_specpol_data(Path() if modelpath is None else modelpath, dirbin=dirbin)


@warnings.deprecated("get_vspecpol_data is deprecated. Use scan_vspecpol_data.")
def get_vspecpol_data(vspecindex: int, modelpath: Path | str) -> dict[str, pl.LazyFrame]:
    """Return the result of scan_vspecpol_data, the new name of this function."""
    return scan_vspecpol_data(Path(modelpath), vspecindex)


@warnings.deprecated("get_vspecpol_spectrum is deprecated. Use scan_vspecpol_spectrum.")
def get_vspecpol_spectrum(
    modelpath: Path | str,
    timeavg: float,
    angle: int,
    args: "argparse.Namespace",
    fluxfilterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None = None,
    timemin: float | None = None,
    timemax: float | None = None,
) -> pl.LazyFrame:
    """Return the result of scan_vspecpol_spectrum, the new name of this function."""
    return scan_vspecpol_spectrum(
        modelpath,
        timeavg,
        angle,
        stokesparam=getattr(args, "stokesparam", "I"),
        fluxfilterfunc=fluxfilterfunc,
        timemin=timemin,
        timemax=timemax,
    )


@warnings.deprecated("get_spectrum_at_time is deprecated. Use scan_spectrum_at_time.")
def get_spectrum_at_time(
    modelpath: Path,
    timestep: int,
    time: float,
    args: "argparse.Namespace | None",
    dirbin: int = -1,
    average_over_phi: bool | None = None,
    average_over_theta: bool | None = None,
) -> pl.LazyFrame:
    """Return the result of scan_spectrum_at_time, the new name of this function."""
    if dirbin >= 0 and args is not None and args.plotvspecpol and (modelpath / "vpkt.txt").is_file():
        return scan_vspecpol_spectrum(modelpath, time, dirbin, stokesparam=getattr(args, "stokesparam", "I"))
    return scan_spectrum_at_time(
        modelpath,
        timestep,
        time,
        dirbin=dirbin,
        average_over_phi=average_over_phi,
        average_over_theta=average_over_theta,
    )
