"""Artistools - spectra plotting functions."""

import argparse
import math
import typing as t
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

import matplotlib.axes as mplax
import matplotlib.colors as mplcolors
import matplotlib.figure as mplfig
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import polars as pl
import polars.selectors as cs
from matplotlib import ticker
from matplotlib.artist import Artist
from matplotlib.lines import Line2D

from artistools.codecomparison import read_reference_spectra
from artistools.constants import c_ang_per_s
from artistools.constants import co56_halflife_days
from artistools.constants import megaparsec_to_cm
from artistools.misc import addarg_axislimits
from artistools.misc import addarg_darkmode
from artistools.misc import addarg_data_output
from artistools.misc import addarg_dpi
from artistools.misc import addarg_figscale
from artistools.misc import addarg_filter
from artistools.misc import addarg_legend
from artistools.misc import addarg_notitle
from artistools.misc import addarg_output
from artistools.misc import addarg_pathoption
from artistools.misc import addarg_plotinvalidpart
from artistools.misc import addarg_residuals
from artistools.misc import addarg_seriesstyle
from artistools.misc import addarg_show
from artistools.misc import addarg_timedays
from artistools.misc import addarg_timeminmax
from artistools.misc import addarg_timestep
from artistools.misc import addarg_viewingangle
from artistools.misc import addarg_yscale
from artistools.misc import apply_time_range_args
from artistools.misc import arggroup
from artistools.misc import check_time_range_is_valid
from artistools.misc import convert_xunit_aliases_to_canonical
from artistools.misc import df_filter_minmax_bracketed
from artistools.misc import exit_with_error
from artistools.misc import find_reference_data_file
from artistools.misc import format_frame_path
from artistools.misc import get_artis_model_folders
from artistools.misc import get_dirbin_definitions
from artistools.misc import get_dirbin_labels
from artistools.misc import get_file_metadata
from artistools.misc import get_filterfunc
from artistools.misc import get_metadata_label
from artistools.misc import get_model_folder
from artistools.misc import get_model_logname
from artistools.misc import get_model_name
from artistools.misc import get_series_label
from artistools.misc import get_series_plotkwargs
from artistools.misc import get_time_range
from artistools.misc import get_time_range_text
from artistools.misc import get_timestep_times
from artistools.misc import get_vpkt_config
from artistools.misc import get_xunit
from artistools.misc import is_in_range
from artistools.misc import is_remote_path
from artistools.misc import KeepGivenPaths
from artistools.misc import make_output_folder
from artistools.misc import makelist
from artistools.misc import model_path_from_text
from artistools.misc import normalize_path_list
from artistools.misc import output_data
from artistools.misc import parse_cli_args
from artistools.misc import parse_velocity_argument
from artistools.misc import parse_xunit_argument
from artistools.misc import path_is_artis_model
from artistools.misc import path_is_codecomparison
from artistools.misc import path_is_dir
from artistools.misc import path_is_reference_data
from artistools.misc import print_detail
from artistools.misc import print_heading
from artistools.misc import print_theta_phi_definitions
from artistools.misc import print_warning
from artistools.misc import read_wsv
from artistools.misc import resolve_outputfile
from artistools.packets import addarg_maxpacketfiles
from artistools.paths import get_path
from artistools.plottools import add_residual_series
from artistools.plottools import draw_residual_panel
from artistools.plottools import FRAMEHEIGHT_INCHES
from artistools.plottools import FRAMEWIDTH_INCHES
from artistools.plottools import get_drawn_values
from artistools.plottools import get_next_color
from artistools.plottools import get_summary_table
from artistools.plottools import glasbey_category20_nogreys
from artistools.plottools import label_dirbin_series
from artistools.plottools import make_frame_figure
from artistools.plottools import make_frame_figure_with_residuals
from artistools.plottools import plain_label
from artistools.plottools import print_dirbin_summary
from artistools.plottools import print_series_summary
from artistools.plottools import remove_greys
from artistools.plottools import ResidualSeries
from artistools.plottools import resolve_series_styles
from artistools.plottools import save_figure
from artistools.plottools import set_auto_yscale
from artistools.plottools import set_axis_properties
from artistools.plottools import set_exponent_label
from artistools.plottools import set_legend
from artistools.plottools import set_plot_title
from artistools.plottools import set_prop_cycle_unusedcolors
from artistools.spectra.core import bin_spectrum
from artistools.spectra.core import CO56_LAW_MIN_DAYS
from artistools.spectra.core import collect_emission_and_absorption
from artistools.spectra.core import convert_angstroms_to_unit
from artistools.spectra.core import convert_xlimits_to_lambda_range
from artistools.spectra.core import DEFAULT_YE_SHELLS
from artistools.spectra.core import EmissionEvent
from artistools.spectra.core import FluxContributionTuple
from artistools.spectra.core import get_default_lineofsightvelocity_shells
from artistools.spectra.core import get_default_radialvelocity_shells
from artistools.spectra.core import get_dfspectrum_x_y_with_units
from artistools.spectra.core import get_emission_contributions
from artistools.spectra.core import get_flux_of_bins
from artistools.spectra.core import get_lambda_bin_edges
from artistools.spectra.core import get_no_sampled_emission_reason
from artistools.spectra.core import get_reference_spectrum
from artistools.spectra.core import get_shell_labels
from artistools.spectra.core import get_spatial_scale_deltalogx
from artistools.spectra.core import get_vspecpol_bins_inside_vpkt_window
from artistools.spectra.core import get_vspecpol_time_bin_edges
from artistools.spectra.core import get_vspecpol_time_bins_of_range
from artistools.spectra.core import get_weighted_mean_spectrum
from artistools.spectra.core import get_x_quantity_label
from artistools.spectra.core import get_xy_spectrum
from artistools.spectra.core import has_gamma_spec_file
from artistools.spectra.core import make_averaged_vspecfiles
from artistools.spectra.core import make_virtual_spectra_summed_file
from artistools.spectra.core import model_covers_timedays
from artistools.spectra.core import NO_SAMPLED_EMISSION_HELP
from artistools.spectra.core import print_contribution_table
from artistools.spectra.core import print_integrated_flux
from artistools.spectra.core import rank_flux_series_names
from artistools.spectra.core import read_dirbin_spectra
from artistools.spectra.core import read_packets_in_time_range
from artistools.spectra.core import REFERENCE_SPECTRA_FOLDER
from artistools.spectra.core import scan_specpol_data
from artistools.spectra.core import scan_spectra_from_packets
from artistools.spectra.core import scan_vspecpol_data
from artistools.spectra.core import SHELLCOLUMNS
from artistools.spectra.core import timeshift_fluxscale_co56law
from artistools.spectra.writespectra import write_flambda_spectra_of_models

if t.TYPE_CHECKING:
    import matplotlib.lines as mpllines
    import matplotlib.typing as mplt


# the part of the height of the data that the axes of a spectrum add above the tallest peak, thus the peak does not
# touch the frame. set_legend gives the legend its own room
YMARGIN: t.Final = 0.05
POLARISATION_BINFLUX_NBINS: t.Final = 5


def find_reference_spectrum_file_or_none(filename: Path | str) -> Path | None:
    """Return the reference spectrum path, or None when no such file exists.

    The file is either at the given path or in the bundled data/refspectra folder, and a compressed
    file with the same name is also accepted.
    """
    return find_reference_data_file(filename, REFERENCE_SPECTRA_FOLDER)


def find_reference_spectrum_file(filename: Path | str) -> Path:
    """Return the reference spectrum path, falling back to the bundled data/refspectra folder."""
    if (found := find_reference_spectrum_file_or_none(filename)) is None:
        msg = f"Reference spectrum {filename} was not found here or in the bundled data/refspectra folder"
        raise FileNotFoundError(msg)
    return found


def path_is_reference_spectrum(filepath: str | Path) -> bool:
    """Return whether the path is a reference spectrum file and not an ARTIS model.

    This mirrors path_is_reference_lightcurve, so that the two commands classify a path the same way.

    A name that ends in .out belongs to ARTIS, e.g. spec.out. A user can give reference data such a
    name as well, thus the folder decides: an ARTIS model folder holds input.txt beside its output files.
    """
    return path_is_reference_data(filepath, REFERENCE_SPECTRA_FOLDER)


def get_axis_labels(args: argparse.Namespace) -> tuple[str | None, str | None]:
    """Get the x-axis and y-axis labels based on the arguments."""
    xunit = get_xunit(args.xunit)
    str_xunit = xunit.label

    xlabel = None if args.hidexticklabels else get_x_quantity_label(xunit)
    # a frequency axis draws f_nu, and an energy axis draws the flux per energy interval. A virtual packet spectrum
    # can draw the Stokes flux Q or U in place of the flux I
    fluxname = args.stokesparam if getattr(args, "stokesparam", "I") in {"Q", "U"} else "F"
    fluxsymbol = {
        "wavelength": rf"{fluxname}$_\lambda$",
        "frequency": rf"{fluxname}$_\nu$",
        "energy": f"d{fluxname}/dE",
    }[xunit.kind]

    ylabel = None
    if not args.hideyticklabels:
        if args.normalised:
            match args.yvariable:
                case "flux":
                    ylabel = f"Scaled {fluxsymbol}"
                case "luminosity":
                    ylabel = r"Scaled Luminosity"
                case "packetcount":
                    ylabel = r"Scaled Monte Carlo packets"
                case "photonflux" | "photoncount":
                    ylabel = f"Scaled photons/{str_xunit}"
                case "eflux":
                    ylabel = "Scaled E$^2$ flux"
                case _:
                    msg = f"Unknown y-variable {args.yvariable}"
                    raise AssertionError(msg)

            if args.showemission or args.showabsorption:
                # plot_reference_spectra adds an offset to each normalised reference spectrum
                ylabel += " + offset"
        else:
            strdist = str(args.distmpc).removesuffix(".0") + " Mpc"
            match args.yvariable:
                case "flux":
                    ylabel = f"{fluxsymbol} at {strdist} [{{}}erg/s/cm$^2$/{str_xunit}]"
                case "luminosity":
                    ylabel = f"Luminosity [{{}}erg/s/{str_xunit}]"
                case "packetcount":
                    ylabel = r"{}Monte Carlo packets per bin"
                case "eflux" if xunit.kind == "wavelength":
                    # get_dfspectrum_x_y_with_units gives lambda F_lambda, which is E^2 dN/dE in erg
                    ylabel = rf"$\lambda${fluxsymbol} at {strdist} [{{}}erg/s/cm$^2$]"
                case "eflux":
                    ylabel = f"E$^2$ flux at {strdist} [{{}}{str_xunit}/s/cm$^2$]"
                case "photoncount":
                    ylabel = f"Photon count [{{}}#/s/{str_xunit}]"
                case "photonflux":
                    ylabel = f"Photon flux at {strdist} [{{}}#/s/cm$^2$/{str_xunit}]"
                case _:
                    msg = f"Unknown y-variable {args.yvariable}"
                    raise AssertionError(msg)

        assert ylabel is not None
        if fluxname != "F" and fluxsymbol not in ylabel:
            ylabel = f"Stokes {fluxname}: {ylabel}"
        if args.logscaley:
            # don't include the {} that will be replaced with the power of 10 by the custom formatter
            ylabel = ylabel.replace("{}", "")

    return xlabel, ylabel


def get_polarisation_spectrum(
    stokes_params: Mapping[str, pl.LazyFrame], timecolumn: str, args: argparse.Namespace
) -> pl.DataFrame:
    """Return the Stokes ratio of args.stokesparam, e.g. Q/I, after each filter and bin operation.

    A filter or a bin operates on the two Stokes fluxes, and the ratio comes last. The ratio of the means of the
    fluxes then gives each flux its weight, which the mean of the ratios does not. The ratio is null where the
    intensity I is zero, because the polarisation of no flux is not available.
    """
    numerator = args.stokesparam.split("/")[0]
    dfspectrum = (
        stokes_params[numerator]
        .select("nu", numerator=pl.col(timecolumn))
        .join(
            stokes_params["I"].select("nu", intensity=pl.col(timecolumn)),
            on="nu",
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        .with_columns(lambda_angstroms=c_ang_per_s / pl.col("nu"))
        .collect()
    )
    print(f"Method of {args.stokesparam} for {timecolumn} days:")
    fluxnames = f"the Stokes fluxes {numerator} and I"
    if (filterfunc := get_filterfunc(args)) is not None:
        print(f"  Apply the filter to each of {fluxnames}")
        dfspectrum = dfspectrum.with_columns(
            pl.Series(column, filterfunc(dfspectrum[column])) for column in ["numerator", "intensity"]
        )
    dfspectrum = dfspectrum.with_columns(
        x=pl.Series(convert_angstroms_to_unit(dfspectrum["lambda_angstroms"].to_numpy(), args.xunit))
    )
    if args.binflux:
        print(
            f"  --binflux: calculate the mean of each of {fluxnames} for each group of {POLARISATION_BINFLUX_NBINS}"
            " adjacent frequency bins. Each frequency bin has the same weight"
        )
        dfspectrum = bin_spectrum(dfspectrum, POLARISATION_BINFLUX_NBINS, "x", ["numerator", "intensity"])
    print(f"  Divide the Stokes flux {numerator} by the Stokes flux I")
    if zerointensitycount := dfspectrum.filter(pl.col("intensity") == 0.0).height:
        print(
            f"  {args.stokesparam} has no value at {zerointensitycount} of {dfspectrum.height} points, because the"
            " Stokes flux I is zero there. The plot shows a gap at such a point"
        )
    return dfspectrum.with_columns(
        pl
        .when(pl.col("intensity") != 0.0)
        .then(pl.col("numerator") / pl.col("intensity"))
        .otherwise(None)
        .alias(timecolumn)
    )


def get_vspecpol_time_range(modelpath: Path, observer: int, timemin: float, timemax: float) -> tuple[float, float]:
    """Return the start and the end [d] of the time bins of the virtual packet spectrum for timemin to timemax.

    The time bins of the virtual packets differ from the timesteps, thus the spectrum covers a different range. The
    range holds each bin that overlaps timemin to timemax and that lies fully inside the window of vpkt.txt, as
    scan_vspecpol_spectrum takes them.
    """
    timemids = [
        float(timestr)
        for timestr in scan_vspecpol_data(vspecindex=observer, modelpath=modelpath)["I"].collect_schema().names()[1:]
    ]
    timebins = get_vspecpol_time_bins_of_range(
        timemids, timemin, timemax, f"vspecpol_total-{observer}.out of {modelpath}"
    )
    insidebins = set(get_vspecpol_bins_inside_vpkt_window(timemids, get_vpkt_config(modelpath)))
    selectedbins = [timebin for timebin in timebins if timebin in insidebins] or list(timebins)
    binedges = get_vspecpol_time_bin_edges(timemids)
    if binedges is None:
        return timemin, timemax
    return float(binedges[selectedbins[0]]), float(binedges[selectedbins[-1] + 1])


def get_polarisation_time_bins(
    args: argparse.Namespace, modelpath: Path, timearray: Sequence[str]
) -> tuple[range, Sequence[float], str]:
    """Return the time bins of the Stokes fluxes in the time range, the weight of each bin, and the text of the times.

    The rule is the rule of the Stokes I spectrum of the same file. For specpol.out and specpol_res.out, the bins are
    the timesteps of the range, and the weight of a timestep is its width Δt. For a virtual packet observer, the bins
    are the logarithmic time bins that overlap the range. The width of such a bin is proportional to its middle time
    (ARTIS vpkt.cc), thus the middle times are the weights.
    """
    # locals, not a write-back onto args: this function runs once for each model, and a range that
    # one model resolved would then reach the next one. get_time_range refuses a timemin that sits
    # after the last timestep, thus it dropped a shorter model and printed one line
    (timestepmin, timestepmax, timemin, timemax) = get_time_range(
        modelpath, args.timestep, args.timemin, args.timemax, args.timedays
    )
    if timestepmin == timestepmax == -1:
        exit_with_error(f"The time range selects no timestep of {modelpath}")
    assert timemin is not None
    assert timemax is not None

    if args.plotvspecpol:
        filedescription = f"vspecpol_total-{args.plotvspecpol[0]}.out of {modelpath}"
        timemids = [float(timestr) for timestr in timearray]
        # the time bins of the virtual packets differ from the timesteps, thus get_time_range does not test them
        timebins = get_vspecpol_time_bins_of_range(timemids, timemin, timemax, filedescription)
        insidebins = get_vspecpol_bins_inside_vpkt_window(timemids, get_vpkt_config(modelpath))
        if outsidetimes := [timearray[timebin] for timebin in timebins if timebin not in insidebins]:
            bintext = "the time bin at" if len(outsidetimes) == 1 else "the time bins at"
            exit_with_error(
                f"The time window of vpkt.txt does not fully hold {bintext} {', '.join(outsidetimes)} days of"
                f" {filedescription}. ARTIS divides the flux of a bin by the full width of the bin, thus the flux of"
                " such a bin is too low",
                "Select a time inside the time window of vpkt.txt",
            )
        binedges = get_vspecpol_time_bin_edges(timemids)
        # one middle time gives no edges, and then the range holds one bin
        rangestart, rangeend = (
            (timemin, timemax) if binedges is None else (binedges[timebins[0]], binedges[timebins[-1] + 1])
        )
        print(
            f"{args.stokesparam} of {filedescription}: time bins {timebins[0]} to {timebins[-1]}, from"
            f" {rangestart:.2f} to {rangeend:.2f} d"
        )
        weights: Sequence[float] = timemids
        weightrule = (
            "the width of each time bin as the weight. The width is proportional to the middle time (ARTIS vpkt.cc)"
        )
    else:
        # ARTIS writes one column for each timestep that ran, thus the file of a run that stopped early holds fewer
        # columns
        if timestepmax >= len(timearray):
            exit_with_error(
                f"The Stokes fluxes of {modelpath} hold the timesteps 0 to {len(timearray) - 1}, thus they have no"
                f" flux of timestep {timestepmax}",
                f"Select a time range that ends at timestep {len(timearray) - 1} or earlier",
            )
        timebins = range(timestepmin, timestepmax + 1)
        rangestart, rangeend = timemin, timemax
        print(f"{args.stokesparam} of {modelpath}: {get_time_range_text(timestepmin, timestepmax, timemin, timemax)}")
        weights = get_timestep_times(modelpath, loc="delta")
        weightrule = "the width Δt of each timestep as the weight"

    if len(timebins) == 1:
        return timebins, weights, f"{float(timearray[timebins[0]]):.4f}"
    print(f"  The mean of each Stokes flux takes {weightrule}")
    return timebins, weights, f"{rangestart:.2f} to {rangeend:.2f}"


def plot_polarisation(args: argparse.Namespace) -> None:
    """Plot the Stokes ratio that args.stokesparam selects against the wavelength.

    Each Stokes flux is the weighted mean over the time bins that get_polarisation_time_bins selects, and the ratio
    divides these means. Thus the ratio is sum(Q Δt) / sum(I Δt), and not the mean of the ratios of the time bins.
    """
    if len(args.specpath) != 1 or len(args.plotvspecpol or []) > 1 or len(args.plotviewingangle or []) > 1:
        exit_with_error(
            "A polarisation plot supports one model path and one direction",
            "Give one model path and one direction for each polarisation plot",
        )
    modelpath = args.specpath[0]
    if args.plotvspecpol:
        angle = args.plotvspecpol[0]
        stokes_params = scan_vspecpol_data(vspecindex=angle, modelpath=modelpath)
    else:
        angle = args.plotviewingangle[0] if args.plotviewingangle else -1
        stokes_params = scan_specpol_data(dirbin=angle, modelpath=modelpath)

    timebins, weights, timetext = get_polarisation_time_bins(
        args, modelpath, stokes_params["I"].collect_schema().names()[1:]
    )
    numerator = args.stokesparam.split("/")[0]
    meanfluxes = {
        stokesparam: get_weighted_mean_spectrum(
            stokes_params[stokesparam], timebins, weights, None, sortcolumn="nu"
        ).select("nu", pl.col("f_nu").alias(timetext))
        for stokesparam in ("I", numerator)
    }
    dfdrawn = get_polarisation_spectrum(meanfluxes, timetext, args)

    if args.plotvspecpol:
        # the vpkt configuration is only necessary for the observer angle in the label
        vpkt_config = get_vpkt_config(modelpath)
        linelabel = (
            f"{timetext} days, cos($\\theta$) = {vpkt_config['cos_theta'][angle // vpkt_config['nspectraperobs']]}"
        )
    else:
        linelabel = f"{timetext} days"

    fig, axesgrid = make_frame_figure(args)
    axis = axesgrid[0][0]

    axis.plot(dfdrawn["x"], dfdrawn[timetext], label=linelabel)

    if args.ymax is None:
        args.ymax = 0.5
    if args.ymin is None:
        args.ymin = -0.5
    if args.ymin >= args.ymax:
        exit_with_error(f"--ymin {args.ymin} must be less than --ymax {args.ymax}")

    axis.set_ylim(args.ymin, args.ymax)
    axis.set_xlim(args.xmin, args.xmax)

    xlabel, _ylabel = get_axis_labels(args)
    axis.set_ylabel(str(args.stokesparam))
    axis.set_xlabel(xlabel)
    set_legend(axis, args, loc="upper right", frameon=False)
    # a file name with no space is easier to type
    filetimetext = timetext.replace(" to ", "-")
    # the plots of two observers or two direction bins of one time range must not write one file
    if args.plotvspecpol:
        directiontext = f"_vspecpol{angle:02d}"
    elif angle >= 0:
        directiontext = f"_direction{angle:02d}"
    else:
        directiontext = ""
    figname = (
        f"plotpol_{filetimetext}_days{directiontext}_{args.stokesparam.split('/')[0]}_"
        f"{args.stokesparam.split('/')[1]}.pdf"
    )
    outpath = resolve_outputfile(args.outputfile, figname)
    dfvisible = dfdrawn.filter(is_in_range("x", args.xmin, args.xmax))
    output_data(
        args,
        {"": dfvisible.select(pl.col("x").alias(f"x_plotted_{args.xunit}"), pl.col(timetext).alias(args.stokesparam))},
        outpath,
    )
    save_figure(fig, outpath, args=args)


def print_spectrum_summary(
    seriesname: str,
    dfspectrum: pl.DataFrame,
    xlimits: tuple[float, float],
    xunit: str,
    yvariable: str,
    isfiltered: bool = False,
    summaryrows: list[dict[str, t.Any]] | None = None,
) -> None:
    """Log the largest drawn point of a spectrum and the luminosity of the drawn range.

    The frame of a spectrum keeps the nearest row outside each end of the x range, and the axis does not show it. Thus
    the largest point comes from the rows inside the x range. For a spectrum with no bin widths, the integral uses the
    trapezoidal rule, with f_lambda and lambda interpolated linearly in x at each axis limit.

    A packet histogram has the columns delta_lambda and delta_x. Its integral is the sum of f_lambda delta_lambda over
    the bins. For each end bin, the sum takes only the part of its wavelength range inside the axis limits. The packet
    count is the count of all the packets of these bins. A part of a bin with the fraction f gives each packet of the
    bin the weight f. Thus the noise of the part has the relnoise of the bin.

    The luminosity is 4 pi (1 Mpc)^2 times the integral of f_lambda at 1 Mpc, thus it does not depend on --distmpc or
    --normalised. It keeps the sign of f_lambda, e.g. of a Stokes flux Q. The luminosity of the full spectrum needs all
    the wavelengths, e.g. all the packets, thus the summary does not give it. summaryrows takes the fields of the line.
    """
    xlow, xhigh = sorted(xlimits)
    dfsorted = dfspectrum.sort("x")
    xvalues = dfsorted["x"].to_numpy()
    ispackethistogram = {"delta_lambda", "delta_x"}.issubset(dfsorted.columns)
    # the flux of a packet histogram goes from the first bin edge to the last bin edge, and not only between the centres
    xhalfwidths = 0.5 * dfsorted["delta_x"].to_numpy() if ispackethistogram else np.zeros_like(xvalues)
    if dfsorted.is_empty() or xhigh <= (xvalues - xhalfwidths).min() or xlow >= (xvalues + xhalfwidths).max():
        print_series_summary(
            seriesname, ["no point in the x range"], fields={"point_count": 0}, summaryrows=summaryrows
        )
        return
    dfinrange = dfsorted.filter(pl.col("x").is_between(xlow, xhigh))
    # polars sorts NaN above each number, and a masked band, e.g. a telluric band, holds NaN
    dfdrawnpoints = dfinrange.filter(pl.col("y").is_finite())
    fields: dict[str, t.Any] = {"point_count": dfdrawnpoints.height}
    if not dfdrawnpoints.is_empty():
        peakx, peaky = dfdrawnpoints.select(pl.col("x", "y").sort_by("y", descending=True).first()).row(0)
        fields |= {
            f"x_min_{xunit}": dfdrawnpoints["x"].min(),
            f"x_max_{xunit}": dfdrawnpoints["x"].max(),
            f"peak_{yvariable}": peaky,
            f"x_at_peak_{xunit}": peakx,
        }
    if ispackethistogram:
        # each row is a bin of a packet histogram, and f_lambda delta_lambda is the flux of the bin. A bin that an
        # axis limit cuts gives the part of its wavelength range inside the limits, thus each x unit gives one result
        lambdalow, lambdahigh = convert_xlimits_to_lambda_range(
            max(xlow, float((xvalues - xhalfwidths).min())), min(xhigh, float((xvalues + xhalfwidths).max())), xunit
        )
        lambdacentres = dfsorted["lambda_angstroms"].to_numpy()
        deltalambdas = dfsorted["delta_lambda"].to_numpy()
        overlaps = np.minimum(lambdacentres + 0.5 * deltalambdas, lambdahigh) - np.maximum(
            lambdacentres - 0.5 * deltalambdas, lambdalow
        )
        # an axis limit at a bin edge can leave a part of approximately 1e-12 Å of the next bin after the unit
        # conversion. That part has almost no flux, but the packet count gets all the packets of its bin
        widthsinside = np.where(overlaps > 1e-9 * deltalambdas, overlaps, 0.0)
        binflambdas = dfsorted["f_lambda"].to_numpy()
        hasvalue = np.isfinite(binflambdas)
        integral = float((binflambdas[hasvalue] * widthsinside[hasvalue]).sum())
        gapwidth = float(widthsinside[~hasvalue].sum())
        lambdaends = np.array([lambdalow, lambdahigh])
        method = "sum of f_λ Δλ over the packet bins, with the part of each end bin inside the axis limits"
        # the noise takes the bins of the luminosity. The fraction f of a bin has the luminosity f sum(e) of the bin.
        # Thus its noise is f sqrt(sum(e^2)), and the part has the relnoise of the bin
        dfnoisebins = dfsorted.with_columns(delta_lambda=pl.Series(widthsinside)).filter(pl.col("delta_lambda") > 0.0)
    else:
        # np.interp gives the end value outside the data, thus a limit outside the data is the end of the data
        xlimitsinside = [max(xlow, float(xvalues[0])), min(xhigh, float(xvalues[-1]))]
        lambdaends = np.interp(xlimitsinside, xvalues, dfsorted["lambda_angstroms"].to_numpy())
        flambdaends = np.interp(xlimitsinside, xvalues, dfsorted["f_lambda"].to_numpy())
        lambdas = np.concatenate([lambdaends[:1], dfinrange["lambda_angstroms"].to_numpy(), lambdaends[1:]])
        flambdas = np.concatenate([flambdaends[:1], dfinrange["f_lambda"].to_numpy(), flambdaends[1:]])
        # the figure draws no segment with a NaN end, thus the integral leaves out such a segment. On a frequency axis,
        # the wavelength decreases along x, and the absolute width keeps the sign of a Stokes flux Q or U
        segmentintegrals = 0.5 * (flambdas[:-1] + flambdas[1:]) * np.abs(np.diff(lambdas))
        isdrawnsegment = np.isfinite(segmentintegrals)
        integral = float(segmentintegrals[isdrawnsegment].sum())
        gapwidth = float(np.abs(np.diff(lambdas))[~isdrawnsegment].sum())
        method = "trapezoidal rule, f_λ interpolated linearly at the axis limits"
        dfnoisebins = dfinrange
    fields |= {
        "luminosity_erg_per_s": integral * 4 * math.pi * megaparsec_to_cm**2,
        "lambda_min_angstroms": float(lambdaends.min()),
        "lambda_max_angstroms": float(lambdaends.max()),
        "method": method,
        "gap_width_angstroms": gapwidth,
    }
    # a filter combines neighbouring bins, thus the noise of each bin is not the noise of the drawn value
    hasnoise = not (isfiltered and "relnoise" in dfinrange.columns)
    noisefields, noiseparts, noisewarnings = get_packet_noise_summary(dfnoisebins) if hasnoise else ({}, [], [])
    fields |= noisefields

    parts = []
    if fields["point_count"]:
        parts += [
            (
                f"{fields['point_count']} points from {fields[f'x_min_{xunit}']:.4g} to"
                f" {fields[f'x_max_{xunit}']:.4g} {xunit}"
            ),
            (
                f"largest drawn {yvariable} {fields[f'peak_{yvariable}']:.4g} at"
                f" {fields[f'x_at_peak_{xunit}']:.4g} {xunit}"
            ),
        ]
    parts.append(
        f"luminosity {fields['luminosity_erg_per_s']:.4g} erg/s = 4π (1 Mpc)² ∫ f_λ dλ from"
        f" {fields['lambda_min_angstroms']:.5g} to {fields['lambda_max_angstroms']:.5g} Å ({fields['method']})"
    )
    if gapwidth > 0.0:
        parts.append(
            f"the integral leaves out {fields['gap_width_angstroms']:.4g} Å with no value of f_λ, e.g. a masked"
            " telluric band"
        )
    if not hasnoise:
        parts.append("no noise estimate, because the filter combines the packets of neighbouring bins")
    print_series_summary(seriesname, parts + noiseparts, noisewarnings, fields=fields, summaryrows=summaryrows)


def get_packet_noise_summary(dfbins: pl.DataFrame) -> tuple[dict[str, t.Any], list[str], list[str]]:
    """Return the fields, the parts of the summary line, and the warnings of the packet noise of a packet spectrum.

    The fields are the packet count and the relative Monte Carlo noise of the luminosity of the bins. f_lambda *
    delta_lambda of a bin is proportional to the sum of the packet energies e of the bin, with the same factor for each
    bin. relnoise * f_lambda * delta_lambda is thus proportional to sqrt(sum(e^2)) of the bin, and the noise of the sum
    over the bins is sqrt(sum(e^2)) / sum(e) over all their packets. spec.out has no packet count.
    """
    if dfbins.is_empty() or not {"packetcount", "relnoise", "delta_lambda"}.issubset(dfbins.columns):
        return {}, [], []
    binenergy = pl.col("f_lambda") * pl.col("delta_lambda")
    packetcount, energysum, sqrtsquaresum = dfbins.select(
        pl.col("packetcount").sum(),
        binenergy.sum(),
        (pl.col("relnoise").fill_null(0.0) * binenergy).pow(2).sum().sqrt(),
    ).row(0)
    fields: dict[str, t.Any] = {"packet_count": packetcount}
    if not energysum > 0.0:
        return fields, [f"{packetcount} packets in the drawn bins"], []
    fields |= {"relnoise_luminosity": sqrtsquaresum / energysum, "noise_method": "sqrt(Σ e²) / Σ e"}
    noisetext = (
        f"{packetcount} packets in the drawn bins, relative noise of the luminosity"
        f" {fields['relnoise_luminosity']:.2%} = {fields['noise_method']} of these packets"
    )
    warningtext = (
        f"the luminosity has a relative Monte Carlo noise of {fields['relnoise_luminosity']:.0%}, thus a difference"
        " below that is not significant. A longer time range or more packets decreases the noise"
    )
    return fields, [noisetext], [warningtext] if fields["relnoise_luminosity"] > 0.1 else []


def plot_reference_spectrum(
    filename: Path | str,
    axis: mplax.Axes,
    xmin: float,
    xmax: float,
    fluxfilterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None = None,
    scale_to_peak: float | None = None,
    offset: float = 0,
    scale_to_dist_mpc: float = 1,
    scaletoreftime: float | None = None,
    xunit: str = "angstrom",
    yvariable: str = "flux",
    residualseries: list[ResidualSeries] | None = None,
    summaryrows: list[dict[str, t.Any]] | None = None,
    **plotkwargs: t.Any,
) -> tuple[Line2D, str, float]:
    """Plot a single reference spectrum.

    The filename must be in space separated text formatted with the first two
    columns being wavelength in Angstroms, and F_lambda. summaryrows takes the fields of the summary line.
    """
    filepath = find_reference_spectrum_file(filename)

    metadata = get_file_metadata(filepath)
    # an empty -label gives the line no legend entry, thus the log, the tables, and the residuals take the label of
    # the file
    givenlabel = plotkwargs.pop("label", None)
    assert givenlabel is None or isinstance(givenlabel, str)
    label = givenlabel or get_metadata_label(metadata, filename)

    print_heading(f"Reference spectrum '{label}'")
    specdata = get_reference_spectrum(filepath, metadata)
    print_detail(f"File: {filepath}")

    # scale to 1 Mpc, and get_dfspectrum_x_y_with_units then scales to scale_to_dist_mpc
    print(f"Scaling to distance {scale_to_dist_mpc} Mpc")
    if "dist_mpc" in metadata:
        filedistance_mpc = float(metadata["dist_mpc"])
        if filedistance_mpc <= 0:
            msg = f"dist_mpc in the metadata of {filepath} must be above zero, not {filedistance_mpc}"
            raise ValueError(msg)
    else:
        # a plain file gives no distance, thus its flux is at the distance of the plot
        print_warning(f"No dist_mpc in the metadata of {filepath}, thus the flux is at {scale_to_dist_mpc} Mpc")
        filedistance_mpc = scale_to_dist_mpc
    specdata = specdata.with_columns(f_lambda=pl.col("f_lambda") * filedistance_mpc**2)

    if scaletoreftime is not None:
        if "t" not in metadata:
            exit_with_error(
                f"--scaletoreftime needs the time of the spectrum, and the metadata of {filepath} gives no t",
                "Give the time t [d] in the metadata file, or remove --scaletoreftime",
            )
        if float(metadata["t"]) <= CO56_LAW_MIN_DAYS:
            exit_with_error(
                f"--scaletoreftime applies the decay law of Co56, which is valid after {CO56_LAW_MIN_DAYS:g} d. The"
                f" metadata of {filepath} gives t = {metadata['t']} d",
                "Remove --scaletoreftime, or give only reference spectra after that time",
            )
        timefactor = timeshift_fluxscale_co56law(scaletoreftime, float(metadata["t"]))
        print_detail(
            f"Scaled the flux from {metadata['t']} d to {scaletoreftime} d with the factor {timefactor:.4f}. The flux"
            f" follows the decay of Co56, which has a half-life of {co56_halflife_days} d (Junde, Su & Dong 2011,"
            " Nuclear Data Sheets, 112, 1513-1645, doi:10.1016/j.nds.2011.04.004)"
        )
        specdata = specdata.with_columns(f_lambda=pl.col("f_lambda") * timefactor)
        label += f" * {timefactor:.2f}"

    if "scale_factor" in metadata:
        specdata = specdata.with_columns(f_lambda=pl.col("f_lambda") * metadata["scale_factor"])

    print_detail(f"Points: {len(specdata)}")

    print_detail(
        "Metadata: " + ", ".join([f"{k}='{v}'" if hasattr(v, "lower") else f"{k}={v}" for k, v in metadata.items()])
    )

    lambda_min, lambda_max = convert_xlimits_to_lambda_range(xmin, xmax, xunit)

    # the reported flux covers the range that the user asked for, thus it takes the rows inside it
    inrange = specdata.filter(pl.col("lambda_angstroms").is_between(lambda_min, lambda_max))
    if inrange.is_empty():
        print_warning(
            f"{filepath} has no point from {lambda_min:.1f} to {lambda_max:.1f} Å, thus it has no integrated flux"
        )
    else:
        print_integrated_flux(inrange["f_lambda"], inrange["lambda_angstroms"])

    # the drawn line keeps the nearest row outside each bound, so that it reaches the edge of the axes
    # instead of stopping at the last point inside the range
    specdata = df_filter_minmax_bracketed(specdata, "lambda_angstroms", lambda_min, lambda_max).collect()

    if fluxfilterfunc:
        print_detail("Applying the filter to the reference spectrum")
        specdata = specdata.with_columns(
            cs.starts_with("f_lambda").map_batches(fluxfilterfunc, return_dtype=pl.self_dtype())
        )

    specdata = get_dfspectrum_x_y_with_units(
        specdata, xunit=xunit, yvariable=yvariable, fluxdistance_mpc=scale_to_dist_mpc
    ).collect()

    if scale_to_peak:
        specdata = specdata.with_columns(y=pl.col("y") / pl.col("y").max() * scale_to_peak + offset)
    else:
        assert offset == 0
    ymax = specdata["y"].max()
    assert isinstance(ymax, float)
    hasnolegendentry = givenlabel is not None and not givenlabel
    legendlabel = "" if hasnolegendentry else label
    (lineplot,) = axis.plot(specdata["x"], specdata["y"], label=legendlabel, gid=label, **plotkwargs)
    print_spectrum_summary(label, specdata, (xmin, xmax), xunit, yvariable, summaryrows=summaryrows)

    add_residual_series(residualseries, label, lineplot, specdata["x"].to_numpy(), specdata["y"].to_numpy())

    return lineplot, legendlabel, ymax


def plot_reference_spectrum_for_args(
    filename: Path | str,
    axis: mplax.Axes,
    args: argparse.Namespace,
    filterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None,
    scale_to_peak: float | None,
    offset: float = 0.0,
    residualseries: list[ResidualSeries] | None = None,
    summaryrows: list[dict[str, t.Any]] | None = None,
    **plotkwargs: t.Any,
) -> tuple[Line2D, str, float]:
    """Plot a reference spectrum over the x range of the axes, in the units and at the distance that args give."""
    xmin, xmax = axis.get_xlim()
    return plot_reference_spectrum(
        filename=filename,
        axis=axis,
        xmin=xmin,
        xmax=xmax,
        fluxfilterfunc=filterfunc,
        scale_to_peak=scale_to_peak,
        offset=offset,
        scale_to_dist_mpc=args.distmpc,
        scaletoreftime=args.scaletoreftime,
        xunit=args.xunit,
        yvariable=args.yvariable,
        residualseries=residualseries,
        summaryrows=summaryrows,
        **plotkwargs,
    )


def plot_filter_functions(
    axis: mplax.Axes, xunit: str, *, residualseries: list[ResidualSeries] | None = None
) -> list[Line2D]:
    """Plot the UBVI filter transmission curves on the flux axis, at the x values of the unit xunit, and return them.

    The transmission goes from 0 to 1, thus the curves agree with a spectrum of --normalised.
    """
    filterlines: list[Line2D] = []
    filter_names = ["U", "B", "V", "I"]
    colours = ["r", "b", "g", "c", "m"]

    filterdir = Path(get_path("artistools_dir"), "data/filters/")
    for index, filter_name in enumerate(filter_names):
        filter_data = read_wsv(
            filterdir / f"{filter_name}.txt",
            has_header=False,
            skip_rows=4,
            new_columns=["lambda_angstroms", "flux_normalised"],
        )
        # the files give the wavelength in angstroms, thus the curves take the unit of the x axis
        xvalues = convert_angstroms_to_unit(filter_data["lambda_angstroms"].to_numpy(), xunit)
        yvalues = filter_data["flux_normalised"].to_numpy()
        (filterline,) = axis.plot(xvalues, yvalues, label=filter_name, color=colours[index], alpha=0.3)
        filterlines.append(filterline)
        add_residual_series(residualseries, filter_name, filterline, xvalues, yvalues)
    return filterlines


DELTALOGX_SCALES: t.Final = ("smallestscale", "largestscale")


def parse_deltalogx_argument(value: str) -> float | str:
    """Return the bin width factor of --deltalogx, or a keyword of DELTALOGX_SCALES."""
    if value.lower() in DELTALOGX_SCALES:
        return value.lower()
    try:
        return float(value)
    except ValueError:
        msg = f"Give a number or one of {', '.join(DELTALOGX_SCALES)}, not {value}"
        raise argparse.ArgumentTypeError(msg) from None


def resolve_deltalogx_scale(args: argparse.Namespace) -> None:
    """Replace a keyword of --deltalogx with the bin width factor of the spatial scale of the models, and log it.

    args.deltalogxnote then holds a short note of the value for the spectrum viewer, or "" for a number.
    """
    args.deltalogxnote = ""
    if not isinstance(args.deltalogx, str):
        return
    modelfolders = get_artis_model_folders(args.modelspecpaths)
    if not modelfolders:
        exit_with_error(
            f"--deltalogx {args.deltalogx} reads the grid of each ARTIS model, and the command names no model",
            "Give an ARTIS model, or give --deltalogx a number",
        )
    scale: t.Literal["smallest", "largest"] = "smallest" if args.deltalogx == "smallestscale" else "largest"
    args.deltalogx, args.deltalogxnote, method = get_spatial_scale_deltalogx(modelfolders, scale)
    print_heading("Bin width from the spatial scales of the models")
    for line in method:
        print_detail(line)


def get_packet_use_time(args: argparse.Namespace) -> t.Literal["escape", "emission", "arrival"]:
    """Return the time of each packet that selects it for the spectrum."""
    if args.use_escapetime:
        return "escape"
    if args.use_emissiontime:
        return "emission"
    return "arrival"


def get_bin_x_edges(
    dfspectrum: pl.DataFrame, xunit: str
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating], str]:
    """Return the lower x edge and the upper x edge of each bin, and the source of the edges for the log.

    A packet spectrum has the column delta_lambda, thus its edges are exact. A different spectrum, e.g. spec.out or a
    spectrum after --binflux, has only the bin centres. Its inner edges are then the midpoints on the x axis between
    adjacent centres. Each outer edge is at the same distance from its centre as the inner edge of that bin.
    """
    if "delta_lambda" in dfspectrum.columns:
        dfbins = dfspectrum.select("lambda_angstroms", "delta_lambda").sort("lambda_angstroms")
        lambda_angstroms = dfbins["lambda_angstroms"].to_numpy()
        halfwidths = 0.5 * dfbins["delta_lambda"].to_numpy()
        # two adjacent bins take one value for their common edge. Edges from each side differed in the last bit, and a
        # readout of the step line then interpolated across a bin
        lambda_edges = np.append(lambda_angstroms - halfwidths, lambda_angstroms[-1] + halfwidths[-1])
        # a frequency or an energy decreases with the wavelength, thus the sort puts the x edges in the order of x
        x_edges = np.sort(convert_angstroms_to_unit(lambda_edges, xunit))
        return x_edges[:-1], x_edges[1:], f"the wavelength edges of the packet bins, in the unit {xunit}"

    x = dfspectrum["x"].to_numpy()
    if len(x) < 2:
        exit_with_error(
            "--histogram needs the width of a bin, and a spectrum with one bin centre gives no width",
            "Give a wider x range",
        )
    midpoints = 0.5 * (x[1:] + x[:-1])
    lower = np.concatenate([[x[0] - (midpoints[0] - x[0])], midpoints])
    upper = np.concatenate([midpoints, [x[-1] + (x[-1] - midpoints[-1])]])
    return (
        lower,
        upper,
        (
            "the midpoints on the x axis between adjacent bin centres, because the spectrum gives only the bin centres."
            " Each outer edge is at the same distance from its centre as the inner edge of that bin"
        ),
    )


def get_histogram_xy(
    lower: npt.NDArray[np.floating], upper: npt.NDArray[np.floating], values: npt.NDArray[np.floating]
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Return the points of a line that has the value of each bin from its lower edge to its upper edge."""
    return np.column_stack([lower, upper]).ravel(), np.repeat(values, 2)


def get_noise_method_text(yvariable: str) -> str:
    """Return the log line that tells how the noise band comes from the packets of each bin."""
    noisemethod = (
        "1 / sqrt(N), where N is the count of packets in the bin"
        if yvariable == "packetcount"
        else "sqrt(sum(e^2)) / sum(e), where e is the energy of each packet in the bin"
    )
    return (
        "noise band: the band goes from y * (1 - r) to y * (1 + r). r is the relative noise of the bin, which is the"
        f" estimate of one standard deviation of y divided by y. r = {noisemethod}"
    )


def plot_noise_band(
    axis: mplax.Axes,
    dfspectrum: pl.DataFrame,
    color: "mplt.ColorType",
    binedges: tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]] | None,
) -> None:
    """Draw the band of plus and minus one standard deviation of the Monte Carlo noise around a spectrum.

    The column yrelnoise of get_dfspectrum_x_y_with_units gives the relative noise r of y, and the band goes from
    y * (1 - r) to y * (1 + r). A bin with no packets has y = 0 and no estimate of r, thus its band has zero width. If
    the caller gives binedges, the band has the same steps as the line of --histogram.
    """
    dfband = dfspectrum.select("x", "y", relnoise=pl.col("yrelnoise").fill_null(np.nan))
    y = dfband["y"].to_numpy()
    relnoisevalues = dfband["relnoise"].to_numpy()
    hasnoise = ~np.isnan(relnoisevalues)
    # a gap in the band at an empty bin would also remove the band of a bin with packets between two empty bins
    ynoise = np.where(hasnoise, y * np.nan_to_num(relnoisevalues), 0.0)
    x = dfband["x"].to_numpy()
    if binedges is not None:
        x, y = get_histogram_xy(*binedges, y)
        ynoise = np.repeat(ynoise, 2)
    axis.fill_between(x, y - ynoise, y + ynoise, color=color, alpha=0.25, linewidth=0)

    if not hasnoise.any():
        print_warning("Each drawn bin has y = 0, thus the plot shows no noise band")
        return
    percentnoise = 100.0 * relnoisevalues[hasnoise]
    print_detail(
        f"Noise band: the relative noise r of the drawn bins is {percentnoise.min():.3g}% to"
        f" {percentnoise.max():.3g}%, and the median is {np.median(percentnoise):.3g}%. {(~hasnoise).sum()} of"
        f" {len(hasnoise)} bins have y = 0. These bins have no estimate of r, thus their band has zero width"
    )


def plot_artis_spectrum(
    axes: npt.NDArray[np.object_] | Sequence[mplax.Axes],
    modelpath: Path | str,
    args: argparse.Namespace,
    scale_to_peak: float | None = None,
    filterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None = None,
    linelabel: str | None = None,
    residualseries: list[ResidualSeries] | None = None,
    summaryrows: list[dict[str, t.Any]] | None = None,
    vspecpoltimeranges: list[tuple[float, float]] | None = None,
    **plotkwargs: t.Any,
) -> list[tuple[str, pl.DataFrame]] | None:
    """Plot an ARTIS output spectrum, and return the suffix and the data of each drawn series.

    The suffix names the direction bin and the epoch of the panel, e.g. "_dirbin05_300d". The function returns None if
    it draws no series. summaryrows takes the fields of the summary line of each drawn series. read_dirbin_spectra
    reads the spectra of each panel, and draw_dirbin_spectra draws them. vspecpoltimeranges takes the time range [d] of
    the bins of each drawn virtual packet spectrum.
    """
    # a model path can name a file of the model, e.g. spec.out
    inputpath = Path(modelpath)
    modelpath = get_model_folder(inputpath)
    if modelpath != inputpath:
        print_warning(f"Ignoring filename of {inputpath.name}")

    if not path_is_dir(modelpath):
        print_warning(f"Skipping because {modelpath} does not exist")
        return None

    drawnseries: list[tuple[str, pl.DataFrame]] = []
    # each direction bin and each panel draws a series, thus draw_dirbin_spectra prints each method line one time only
    printedmethodlines: set[str] = set()

    use_time = get_packet_use_time(args)
    assert args.frompackets or use_time == "arrival"

    directionbins: list[int] = args.plotvspecpol or args.plotviewingangle or [-1]

    clamp_to_timesteps = not args.notimeclamp
    # every panel reads the packets, thus one read of the union of the time windows serves them all. Each
    # panel then applies its own arrival window to the frame in memory. The packets of a remote model stay on
    # its host, thus each panel asks the host for its own spectrum
    sharesreadofpackets = (
        args.frompackets
        and args.multispecplot
        and use_time == "arrival"
        and args.plotvspecpol is None
        and not is_remote_path(modelpath)
    )
    # the panel loop skips an epoch that the model does not hold, thus such an epoch needs no packets
    timeranges: list[tuple[int, int, float, float]] = (
        [
            get_time_range(modelpath, timedays_range_str=timedays, clamp_to_timesteps=clamp_to_timesteps)
            for timedays in args.timedayslist
            if model_covers_timedays(modelpath, timedays, clamp_to_timesteps=clamp_to_timesteps, quiet=True)
        ]
        if sharesreadofpackets
        else []
    )
    nprocs_read_dfpackets = (
        read_packets_in_time_range(
            modelpath,
            min(timerange[2] for timerange in timeranges),
            max(timerange[3] for timerange in timeranges),
            maxpacketfiles=args.maxpacketfiles,
            gamma=args.gamma,
        )
        if timeranges
        else None
    )

    # the first panel sets linelabel, thus each later panel must not read it as a custom label
    linelabel_is_custom = linelabel is not None
    # each direction bin keeps the colour of its first panel on each later panel
    dirbincolors: dict[int, mplt.ColorType] = {}
    for axindex, axis in enumerate(axes):
        assert isinstance(axis, mplax.Axes)
        # label_dirbin_series clears the colour of each direction bin after the first one, thus each panel takes a
        # copy. The later panels then keep the -color of the first bin
        panelplotkwargs = dict(plotkwargs)
        # locals, not a write-back onto args: this function runs once for each model and once for
        # each axis. A range that one of them resolved would reach the next one, and get_time_range
        # then drops a model whose last timestep ends before that range
        if args.multispecplot:
            if not model_covers_timedays(modelpath, args.timedayslist[axindex], clamp_to_timesteps=clamp_to_timesteps):
                continue
            (timestepmin, timestepmax, timemin, timemax) = get_time_range(
                modelpath, timedays_range_str=args.timedayslist[axindex], clamp_to_timesteps=clamp_to_timesteps
            )
        else:
            if not model_covers_timedays(modelpath, args.timedays, clamp_to_timesteps=clamp_to_timesteps):
                return None
            (timestepmin, timestepmax, timemin, timemax) = get_time_range(
                modelpath,
                args.timestep,
                args.timemin,
                args.timemax,
                args.timedays,
                clamp_to_timesteps=clamp_to_timesteps,
            )

        if timestepmin == timestepmax == -1:
            return None

        assert timemin is not None
        assert timemax is not None
        # the spectrum of the vspecpol files is a mean over its own time bins, and not over the timesteps. With
        # --frompackets, the virtual packets of timemin to timemax give the spectrum
        readsvspecpolfiles = bool(args.plotvspecpol) and not args.frompackets
        labeltimemin, labeltimemax = (
            get_vspecpol_time_range(modelpath, args.plotvspecpol[0], timemin, timemax)
            if readsvspecpolfiles
            else (timemin, timemax)
        )
        timeavg = (labeltimemin + labeltimemax) / 2.0
        timedelta = (labeltimemax - labeltimemin) / 2
        if linelabel is None:
            modelname = get_model_name(modelpath)
            linelabel = modelname if len(modelname) < 70 else f"...{modelname[-67:]}"

            # each subplot of --multispecplot shows one epoch, and --showtime writes that epoch on the subplot
            if not args.hidemodeltime and not args.multispecplot:
                linelabel += f" +{timeavg:.1f}d"
            if not args.hidemodeltimerange and not args.multispecplot and timedelta >= 0.1:
                linelabel += rf" ($\pm$ {timedelta:.1f}d)"

        # the label carries LaTeX for the figure, thus the log line shows the plain form. An empty -label gives the
        # series no legend entry, and the log still names its model
        print_heading(
            f"'{plain_label(linelabel or get_model_name(modelpath))}': "
            + get_time_range_text(timestepmin, timestepmax, timemin, timemax, clamped=clamp_to_timesteps)
        )
        print_detail(f"modelpath: {modelpath}")

        check_time_range_is_valid(modelpath, timemin, timemax, args.plotinvalidpart)

        xmin, xmax = axis.get_xlim()
        dirbinspectra = read_dirbin_spectra(
            modelpath,
            directionbins,
            timestepmin=timestepmin,
            timestepmax=timestepmax,
            timemin=timemin,
            timemax=timemax,
            xmin=xmin,
            xmax=xmax,
            xunit=args.xunit,
            yvariable=args.yvariable,
            fluxdistance_mpc=args.distmpc,
            frompackets=args.frompackets,
            vpkt_observers=args.plotvspecpol is not None,
            average_over_phi=args.average_over_phi_angle,
            average_over_theta=args.average_over_theta_angle,
            usedegrees=args.usedegrees,
            filterfunc=filterfunc,
            use_time=use_time,
            maxpacketfiles=args.maxpacketfiles,
            gamma=args.gamma,
            deltax=args.deltax,
            deltalogx=args.deltalogx,
            deltalambda=args.deltalambda,
            stokesparam=args.stokesparam,
            nprocs_read_dfpackets=nprocs_read_dfpackets,
        )
        if dirbinspectra is None:
            return None
        spectra, dirbin_definitions = dirbinspectra
        # a missing direction bin drops out of the later panels too
        directionbins = list(spectra)
        if readsvspecpolfiles and vspecpoltimeranges is not None:
            vspecpoltimeranges.append((labeltimemin, labeltimemax))

        drawnseries.extend(
            draw_dirbin_spectra(
                axis,
                spectra,
                dirbin_definitions,
                args,
                modelpath=modelpath,
                linelabel=linelabel,
                linelabel_is_custom=linelabel_is_custom,
                epochsuffix=f"_{args.timedayslist[axindex]}d" if args.multispecplot else "",
                # a model can skip the epoch of the first panel, thus its first drawn panel gives the legend entry
                showslegend=not drawnseries,
                dirbincolors=dirbincolors,
                coloraxis=axes[0],
                xlimits=(xmin, xmax),
                scale_to_peak=scale_to_peak,
                isfiltered=filterfunc is not None,
                printedmethodlines=printedmethodlines,
                residualseries=residualseries if axindex == 0 else None,
                summaryrows=summaryrows,
                plotkwargs=panelplotkwargs,
            )
        )

    return drawnseries or None


def draw_dirbin_spectra(
    axis: mplax.Axes,
    spectra: Mapping[int, pl.DataFrame],
    dirbin_definitions: Mapping[int, str],
    args: argparse.Namespace,
    *,
    modelpath: Path,
    linelabel: str,
    linelabel_is_custom: bool,
    epochsuffix: str,
    showslegend: bool,
    dirbincolors: dict[int, "mplt.ColorType"],
    coloraxis: mplax.Axes,
    xlimits: tuple[float, float],
    scale_to_peak: float | None,
    isfiltered: bool,
    printedmethodlines: set[str],
    residualseries: list[ResidualSeries] | None,
    summaryrows: list[dict[str, t.Any]] | None,
    plotkwargs: dict[str, t.Any],
) -> list[tuple[str, pl.DataFrame]]:
    """Draw the spectrum of each direction bin of one panel, and return the series suffix and the data of each one.

    epochsuffix names the epoch of a panel of --multispecplot. Only the panel with showslegend gives a legend entry.
    printedmethodlines holds the method lines that an earlier call printed, thus each line prints one time only.

    A direction bin with no colour takes the next colour of the cycle of coloraxis, and dirbincolors keeps it for the
    later panels. A model can skip a panel, thus the cycle of each panel gave a series a different colour.
    """

    def print_method_line(line: str) -> None:
        if line not in printedmethodlines:
            printedmethodlines.add(line)
            print_detail(line)

    directionbins = list(spectra)
    drawnseries: list[tuple[str, pl.DataFrame]] = []
    for dirbin, dfspectrum_dirbin in spectra.items():
        dfspectrum = dfspectrum_dirbin
        print_dirbin_summary(dirbin, dirbin_definitions[dirbin], dfspectrum)
        linelabel_withdirbin = label_dirbin_series(
            dirbin, directionbins, dirbin_definitions, linelabel, linelabel_is_custom, plotkwargs
        )
        if plotkwargs.get("color") is None:
            if dirbin not in dirbincolors:
                dirbincolors[dirbin] = get_next_color(coloraxis)
            plotkwargs["color"] = dirbincolors[dirbin]

        print_integrated_flux(
            dfspectrum["dflux_on_dx_onempc"],
            dfspectrum["x"],
            dfspectrum["delta_x"] if "delta_x" in dfspectrum.columns else None,
        )

        if args.binflux:
            if args.xunit.lower() != "angstrom":
                exit_with_error(
                    f"--binflux averages over wavelength, and --xunit gives {args.xunit}", "Give --xunit angstrom"
                )
            # bin f_lambda as well, because the data output gives that column. The earlier
            # code gave it the value of y, which holds the selected y variable
            dfspectrum = (
                bin_spectrum(dfspectrum, 5, "lambda_angstroms", ["y", "f_lambda"])
                .rename({"lambda_angstroms": "x"})
                .with_columns(lambda_angstroms=pl.col("x"))
            )

        # the scale comes after --binflux, because the mean of a group of bins decreases the peak. A Stokes flux can be
        # negative over the full x range, and the absolute value keeps its sign
        if scale_to_peak:
            dfspectrum = dfspectrum.with_columns(y=pl.col("y") / pl.col("y").abs().max() * scale_to_peak)

        seriessuffix = (f"_dirbin{dirbin:02d}" if dirbin >= 0 else "") + epochsuffix
        summaryname = f"{linelabel_withdirbin or get_model_name(modelpath)}{seriessuffix}"
        print_spectrum_summary(
            summaryname, dfspectrum, xlimits, args.xunit, args.yvariable, isfiltered=isfiltered, summaryrows=summaryrows
        )
        xplot, yplot = dfspectrum["x"].to_numpy(), dfspectrum["y"].to_numpy()
        binedges = None
        if args.histogram:
            lower, upper, edgesource = get_bin_x_edges(dfspectrum, args.xunit)
            binedges = (lower, upper)
            print_method_line(
                "histogram: each bin is a horizontal line from its lower edge to its upper edge."
                f" The edges are {edgesource}"
            )
            xplot, yplot = get_histogram_xy(lower, upper, yplot)
            # the bins of a histogram can have different widths, thus the table gives the edges of each bin
            dfspectrum = dfspectrum.with_columns(x_lower=pl.Series(lower), x_upper=pl.Series(upper))
        drawnseries.append((seriessuffix, dfspectrum))
        (modelline,) = axis.plot(
            xplot, yplot, label=linelabel_withdirbin if showslegend else None, gid=summaryname, **plotkwargs
        )
        if args.shownoise:
            print_method_line(get_noise_method_text(args.yvariable))
            plot_noise_band(axis, dfspectrum, modelline.get_color(), binedges)
        add_residual_series(
            residualseries,
            linelabel_withdirbin or "",
            modelline,
            dfspectrum["x"].to_numpy(),
            dfspectrum["y"].to_numpy(),
        )

    return drawnseries


def get_series_table(dfspectrum: pl.DataFrame, seriesname: str, xunit: str, yvariable: str) -> pl.DataFrame:
    """Return the data of one drawn series, with the name of the series after the quantity in each column name.

    f_lambda is per Angstrom at 1 Mpc. The plotted columns give the values of the plot, thus they follow -distmpc,
    --normalised, -xunit, and -yvariable. A packet histogram also gives the relative Monte Carlo noise of each bin, as
    the table of plotlightcurves does. --shownoise only draws the band y * (1 +- relnoise). A packet histogram also
    gives the width of each bin, because the summary sums f_lambda times that width.
    """
    hasedges = "x_lower" in dfspectrum.columns
    hasnoise = "yrelnoise" in dfspectrum.columns
    return dfspectrum.select(
        "lambda_angstroms",
        *([pl.col("delta_lambda").alias("delta_lambda_angstroms")] if "delta_lambda" in dfspectrum.columns else []),
        pl.col("x").alias(f"x_plotted_{xunit}"),
        *(
            [pl.col("x_lower").alias(f"x_lower_{xunit}"), pl.col("x_upper").alias(f"x_upper_{xunit}")]
            if hasedges
            else []
        ),
        pl.col("f_lambda").alias(f"f_lambda.{seriesname}"),
        pl.col("y").alias(f"{yvariable}_plotted.{seriesname}"),
        *([pl.col("yrelnoise").alias(f"{yvariable}_relnoise.{seriesname}")] if hasnoise else []),
    )


def get_grid_columns(xunit: str) -> tuple[str, ...]:
    """Return the columns of a spectrum table that belong to its wavelength grid, and not to one series."""
    return ("lambda_angstroms", "delta_lambda_angstroms", f"x_plotted_{xunit}", f"x_lower_{xunit}", f"x_upper_{xunit}")


def add_to_grid_tables(gridtables: list[pl.DataFrame], dfseries: pl.DataFrame, gridcolumns: Sequence[str]) -> None:
    """Add the columns of a series to the table of its wavelength grid, or start a table for a new grid.

    Two models or two direction bins can have different wavelength grids, and one wide table holds one grid.
    """
    serieslambdas = dfseries["lambda_angstroms"].to_numpy()
    for index, table in enumerate(gridtables):
        tablelambdas = table["lambda_angstroms"].to_numpy()
        # a table gives one wavelength to each row, thus only an equal grid joins a table
        if np.array_equal(tablelambdas, serieslambdas):
            dfseriesvalues = dfseries.drop(gridcolumns, strict=False)
            if repeatedcolumns := set(dfseriesvalues.columns) & set(table.columns):
                # with_columns replaces a column of the same name, thus a repeated name loses a series
                msg = f"Two series of the spectrum table have the same columns: {sorted(repeatedcolumns)}"
                raise ValueError(msg)
            gridtables[index] = table.with_columns(dfseriesvalues)
            return
    gridtables.append(dfseries)


def check_codecomparison_args(args: argparse.Namespace) -> None:
    """Stop if the plot of a code comparison spectrum cannot follow the arguments.

    The code comparison reader draws F_lambda per angstrom at 1 Mpc against the wavelength in angstroms, at the
    time nearest to the middle of the time range.
    """
    if args.timemin is None or args.timemax is None:
        exit_with_error(
            "A code comparison spectrum needs a time, and the command gives no time range",
            "Give --timedays (e.g. -t 300 or -t 290-320), or --timemin and --timemax",
        )
    if args.multispecplot:
        # the code comparison branch draws one spectrum on the first panel, at the middle of all the epochs
        exit_with_error(
            "A code comparison spectrum gives one time, and --timedayslist gives a panel for each of several times",
            "Remove --timedayslist, or plot the code comparison spectrum in a separate command for each time",
        )
    unsupported = [
        option
        for option, given in (
            (f"--xunit {args.xunit}", args.xunit != "angstrom"),
            (f"--yvariable {args.yvariable}", args.yvariable != "flux"),
            (f"--distmpc {args.distmpc}", args.distmpc != 1.0),
            ("--normalised", args.normalised),
        )
        if given
    ]
    if unsupported:
        exit_with_error(
            "A code comparison spectrum is F_lambda per angstrom at 1 Mpc, and the command gives"
            f" {' and '.join(unsupported)}",
            f"Remove {' and '.join(unsupported)}, or remove the code comparison path",
        )


def make_spectrum_plot(
    speclist: Sequence[Path | str],
    axes: npt.NDArray[np.object_] | Sequence[mplax.Axes],
    filterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None,
    args: argparse.Namespace,
    scale_to_peak: float | None = None,
    residualseries: list[ResidualSeries] | None = None,
    summaryrows: list[dict[str, t.Any]] | None = None,
    vspecpoltimeranges: list[tuple[float, float]] | None = None,
    residualstarts: list[int] | None = None,
) -> tuple[list[pl.DataFrame], pl.DataFrame]:
    """Plot the reference spectra and the ARTIS spectra, and return the data of each type.

    The ARTIS spectra give one wide table for each wavelength grid. residualseries takes each drawn series for a
    residual panel, and summaryrows takes the fields of the summary line of each drawn series. A reference spectrum,
    a code comparison spectrum, and a filter curve of --showfilterfunctions have their own wavelength grids. Thus a
    different table holds their points, with one row for each point. vspecpoltimeranges takes the time range [d] of the
    bins of each virtual packet spectrum.

    residualstarts takes the index of the first residual series of each path, then the count for all the paths.
    """
    gridtables: list[pl.DataFrame] = []
    dfothers: list[pl.DataFrame] = []
    tableseriesnames: set[str] = set()
    nseriesplotted = 0

    set_prop_cycle_unusedcolors(axes, args.color)
    for axis in axes:
        # matplotlib adds the y margin in the scale of the axis, thus a log axis also keeps room above the peak
        axis.margins(x=0.0, y=YMARGIN)

    for seriesindex, specpath in enumerate(speclist):
        seriesname = "UNKNOWN"
        if residualstarts is not None:
            residualstarts.append(len(residualseries or []))

        # only an ARTIS spectrum produces writable series data. Reset it every iteration, so that a reference
        # spectrum neither reads an unset variable nor re-writes the previous model's spectrum under its own name
        seriesdata: list[tuple[str, pl.DataFrame]] | None = None
        otherlines: list[Line2D] = []
        if path_is_reference_spectrum(specpath):
            # each panel of --multispecplot gets the same line, thus the table takes the line of the first panel
            plotkwargs = get_series_plotkwargs(args, seriesindex, defaultlinewidth=1.1)
            otherlines = [
                plot_reference_spectrum_for_args(
                    specpath,
                    axis,
                    args,
                    filterfunc,
                    scale_to_peak,
                    residualseries=residualseries,
                    summaryrows=summaryrows if axis is axes[0] else None,
                    **plotkwargs,
                )[0]
                for axis in axes
            ][:1]
            nseriesplotted += 1
        elif path_is_codecomparison(specpath):
            check_codecomparison_args(args)
            plotkwargs = get_series_plotkwargs(args, seriesindex)
            # plot_spectrum names the series after the model and the time
            plotkwargs.pop("label", None)
            # resolve_plot_args gives both bounds. -timedays can hold a range such as 290-320, which is no number
            timeavg = (args.timemin + args.timemax) / 2.0
            otherlines = [
                plot_spectrum(specpath, timedays=timeavg, axis=axes[0], residualseries=residualseries, **plotkwargs)
            ]
            nseriesplotted += 1
        else:
            # ARTIS model spectrum
            plotkwargs = get_series_plotkwargs(args, seriesindex, defaultlinewidth=1.3)
            linelabel = plotkwargs.pop("label", None)
            try:
                seriesdata = plot_artis_spectrum(
                    axes,
                    specpath,
                    args=args,
                    scale_to_peak=scale_to_peak,
                    filterfunc=filterfunc,
                    linelabel=linelabel,
                    residualseries=residualseries,
                    summaryrows=summaryrows,
                    vspecpoltimeranges=vspecpoltimeranges,
                    **plotkwargs,
                )
            except FileNotFoundError as e:
                # the folder can exist and still lack a file that the plot needs, thus the message names the file
                print_warning(f"Skipping {specpath}, because a file that the plot needs does not exist: {e}")
                continue

            if seriesdata is not None:
                seriesname = get_model_name(specpath)
                if seriesname in tableseriesnames:
                    # two models can have the same name, and the columns of the second replaced those of the first
                    seriesname = f"{seriesname}_{seriesindex}"
                    print_warning(f"The data table gives the columns of {specpath} the model name {seriesname}")
                tableseriesnames.add(seriesname)
                nseriesplotted += 1

        if args.print_data or args.write_data:
            dfothers.append(get_drawn_lines_table(otherlines, args, specpath=str(specpath)))
        if seriesdata and (args.print_data or args.write_data):
            # one column for each model, direction bin, and panel, e.g. f_lambda.mymodel_dirbin05_300d
            for seriessuffix, dfspectrum in seriesdata:
                add_to_grid_tables(
                    gridtables,
                    get_series_table(dfspectrum, f"{seriesname}{seriessuffix}", args.xunit, args.yvariable),
                    get_grid_columns(args.xunit),
                )

    if residualstarts is not None:
        residualstarts.append(len(residualseries or []))

    if nseriesplotted == 0:
        exit_with_error(
            "No spectra were plotted. Check that each given path holds an ARTIS model or a reference spectrum"
        )

    if args.showfilterfunctions and not args.normalised:
        print_warning("The filter functions plot normalised values, thus give --normalised as well")

    # each panel of --multispecplot gets the same filter curves, thus the table takes the curves of the first panel
    tableneedsfilters = args.print_data or args.write_data
    for axis in axes:
        if args.showfilterfunctions:
            filterlines = plot_filter_functions(axis, args.xunit, residualseries=residualseries)
            if tableneedsfilters:
                # a filter curve gives the dimensionless transmission, and not a flux
                dfothers.append(get_drawn_lines_table(filterlines, args, ycolumn="transmission"))
                tableneedsfilters = False

        # a flux of Stokes I is not negative, and the y margin puts the bottom below zero. draw_plot applies -ymin
        # and -ymax after this function returns, and -ymax alone keeps this bottom
        if args.stokesparam == "I" and not args.logscaley and args.ymin is None:
            axis.set_ylim(bottom=0.0)

        set_plot_title(axis, args.title, args)

    return gridtables, pl.concat(dfothers, how="diagonal") if dfothers else pl.DataFrame()


def order_and_color_shells(
    contributions: list[FluxContributionTuple],
    arraylambda_angstroms: npt.NDArray[np.floating],
    args: argparse.Namespace,
    arraydeltalambda: npt.NDArray[np.floating] | None = None,
) -> list[FluxContributionTuple]:
    """Return the shells from the lowest edge to the highest one, with the colours of a sequential map.

    The order of the ions is the order of the flux. A reader expects the shells in the order of their
    edges, and a colour that goes from dark to light with the edge. --maxseriescount still applies: the
    shells with the least flux join the "Other" series, as the ions do.

    The colour of a shell comes from its place among all the shells of the edges. A shell with no packet in one
    frame then does not change the colour of a different shell, e.g. with -fixedionlist.
    """
    shelllabels = get_shell_labels(args.shelledges, args.shellunit)
    fixedionlist = args.fixedionlist
    if fixedionlist is None:
        # a shell that holds no packet gives no series, and the name of such a shell gives a warning. The packet
        # reducer can already hold an Other series, which must not take the place of a shell. The NOT SET
        # series of the packets with no thermal emission record counts against the limit as a shell does
        named = [contribution for contribution in contributions if contribution.linelabel != "Other"]
        keptlabels = {
            contribution.linelabel
            for contribution in sorted(named, key=lambda c: -c.fluxcontrib)[: args.maxseriescount]
        }
        fixedionlist = [label for label in (*shelllabels, "NOT SET") if label in keptlabels]

    contributions_sorted_reduced = sort_and_reduce_flux_contribution_list(
        contributions,
        args.maxseriescount,
        arraylambda_angstroms,
        fixedionlist=fixedionlist,
        hideother=args.hideother,
        arraydeltalambda=arraydeltalambda,
    )

    colormap = plt.get_cmap("viridis")
    shellcolors: dict[str, mplt.ColorType] = {
        label: colormap(index / max(len(shelllabels) - 1, 1)) for index, label in enumerate(shelllabels)
    }
    shellcolors["NOT SET"] = "lightgrey"

    return [
        contribution._replace(color=shellcolors.get(contribution.linelabel, contribution.color))
        for contribution in contributions_sorted_reduced
    ]


def add_drawn_emission_columns(
    dfaxisdata: pl.DataFrame,
    dfspectotal: pl.DataFrame,
    contributions: Sequence[FluxContributionTuple],
    emissionspectra: Sequence[pl.DataFrame],
    absorptionspectra: Sequence[pl.DataFrame],
    args: argparse.Namespace,
    scalefactor: float,
) -> pl.DataFrame:
    """Add the drawn values of the emission plot to its table, in the units of --xunit and --yvariable.

    The figure scales each value for --normalised, and it draws each absorption below zero. A stack draws the sum of
    the contributions, and the table gives the height of each contribution in the stack.
    """
    yplotted = f"{args.yvariable}_plotted"
    # the drawn frames are in the order of x, and dfaxisdata is in the order of the file. x increases with the
    # wavelength only on a wavelength axis
    return dfaxisdata.sort("lambda_angstroms", descending=get_xunit(args.xunit).kind != "wavelength").with_columns(
        dfspectotal["x"].alias(f"x_plotted_{args.xunit}"),
        *([] if args.hidenetspectrum else [(dfspectotal["y"] * scalefactor).alias(f"{yplotted}.Spectrum")]),
        *(
            (dfspec["y"] * scalefactor).alias(f"emission_{yplotted}.{contribution.linelabel}")
            for contribution, dfspec in zip(contributions, emissionspectra, strict=False)
        ),
        *(
            (-dfspec["y"] * scalefactor).alias(f"absorption_{yplotted}.{contribution.linelabel}")
            for contribution, dfspec in zip(contributions, absorptionspectra, strict=False)
        ),
    )


def plot_contributions_unstacked(
    axis: mplax.Axes,
    contributions: Sequence[FluxContributionTuple],
    emissionspectra: Sequence[pl.DataFrame],
    absorptionspectra: Sequence[pl.DataFrame],
    args: argparse.Namespace,
    scalefactor: float,
    xmin: float,
    xmax: float,
) -> tuple[list[Artist], float]:
    """Draw one line for each contribution, and return the artists and the largest absorption.

    An absorption series goes below the axis, thus the caller reads the largest value to set the limit.
    """
    plotobjects: list[Artist] = []
    max_absorption = 0.0

    for index, contribution in enumerate(contributions):
        if args.showemission:
            dfspec = emissionspectra[index]
            (emissioncomponentplot,) = axis.plot(
                dfspec["x"], dfspec["y"] * scalefactor, linewidth=1, color=contribution.color
            )
            linecolor = emissioncomponentplot.get_color()
        else:
            linecolor = contribution.color

        if args.showabsorption:
            dfspec = absorptionspectra[index]
            (absorptioncomponentplot,) = axis.plot(
                dfspec["x"], -dfspec["y"] * scalefactor, color=linecolor, linewidth=1
            )
            if not args.showemission:
                linecolor = absorptioncomponentplot.get_color()

            # the drawn line reaches the nearest bin beyond each edge of the x range, thus the maximum reads those
            # bins too
            this_max_absorption = df_filter_minmax_bracketed(dfspec, "x", xmin, xmax).collect()["y"].max()
            if isinstance(this_max_absorption, float):
                max_absorption = max(max_absorption, this_max_absorption)

        plotobjects.append(mpatches.Patch(color=linecolor))

    return plotobjects, max_absorption


def plot_contributions_stacked(
    axis: mplax.Axes,
    contributions: Sequence[FluxContributionTuple],
    emissionspectra: Sequence[pl.DataFrame],
    absorptionspectra: Sequence[pl.DataFrame],
    args: argparse.Namespace,
    scalefactor: float,
    xmin: float,
    xmax: float,
) -> tuple[list[Artist], float]:
    """Draw the contributions as one filled stack, and return the artists and the largest absorption."""
    plotobjects: list[Artist] = []
    max_absorption = 0.0

    contribcolors = [contribution.color for contribution in contributions]
    # if any contribution has no colour set, let matplotlib assign the whole stack from the Axes property cycle
    stackcolors: list[mplt.ColorType] | None = (
        None if any(c is None for c in contribcolors) else [c for c in contribcolors if c is not None]
    )

    facecolors: list[mplt.ColorType] | None
    if args.showemission:
        stackplot = axis.stackplot(
            emissionspectra[0]["x"],
            [dfspec["y"] * scalefactor for dfspec in emissionspectra],
            colors=stackcolors,
            linewidth=0,
        )
        plotobjects.extend(stackplot)
        # read back the drawn colours, which matplotlib assigned when stackcolors was None
        facecolors = [mplcolors.to_rgba(np.asarray(p.get_facecolor())[0]) for p in stackplot]
    else:
        facecolors = stackcolors

    if args.showabsorption:
        absstackplot = axis.stackplot(
            absorptionspectra[0]["x"],
            [-dfspec["y"] * scalefactor for dfspec in absorptionspectra],
            colors=facecolors,
            linewidth=0,
        )
        if not args.showemission:
            plotobjects.extend(absstackplot)

        max_absorption = (
            pl
            .DataFrame({
                f"y{i}": df_filter_minmax_bracketed(df, "x", xmin, xmax).collect().get_column("y")
                for i, df in enumerate(absorptionspectra)
            })
            .select(pl.sum_horizontal(pl.all()).max())
            .item()
        )

    return plotobjects, max_absorption


def plot_reference_spectra(
    axis: mplax.Axes,
    args: argparse.Namespace,
    filterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None,
    scale_to_peak: float | None,
    summaryrows: list[dict[str, t.Any]] | None = None,
) -> tuple[list[Artist], list[str], float, pl.DataFrame]:
    """Draw each reference spectrum of --specpath, and return the artists, the labels, the maximum, and the points.

    The artists and the labels are the entries of the legend, thus a spectrum with an empty -label has none. The points
    have the form of get_drawn_lines_table. summaryrows takes the fields of the summary line of each reference spectrum.
    """
    plotobjects: list[Artist] = []
    plotobjectlabels: list[str] = []
    dfreferences: list[pl.DataFrame] = []
    ymaxrefall = 0.0

    for index, filepath in enumerate(args.specpath):
        # reference data can carry the .out suffix of ARTIS, thus the reference predicate decides.
        # A name that is neither falls through, and plot_reference_spectrum names the missing file
        if path_is_artis_model(filepath) and not path_is_reference_spectrum(filepath):
            continue

        # a spectrum with no -label takes the name in its metadata
        plotobj, serieslabel, ymaxref = plot_reference_spectrum_for_args(
            filepath,
            axis,
            args,
            filterfunc,
            scale_to_peak,
            offset=0.3 if scale_to_peak else 0.0,
            summaryrows=summaryrows,
            **get_series_plotkwargs(args, index),
        )
        ymaxrefall = max(ymaxrefall, ymaxref)

        # the legend takes the labels as they are, and matplotlib then shows an empty label as an entry with no text
        if serieslabel:
            plotobjects.append(plotobj)
            plotobjectlabels.append(serieslabel)
        dfreferences.append(get_drawn_lines_table([plotobj], args, specpath=str(filepath)))

    return (
        plotobjects,
        plotobjectlabels,
        ymaxrefall,
        pl.concat(dfreferences, how="diagonal") if dfreferences else pl.DataFrame(),
    )


def get_drawn_lines_table(
    lines: Sequence[Line2D], args: argparse.Namespace, ycolumn: str | None = None, specpath: str | None = None
) -> pl.DataFrame:
    """Return the drawn points of each line, e.g. of a reference spectrum, with one row for each point.

    A reference spectrum or a code comparison spectrum has its own wavelength grid, thus its points do not go in the
    table of the ARTIS spectra. ycolumn names the column of the y values, e.g. "transmission" for a filter curve. The
    default is the plotted --yvariable. Two files can have one label, thus specpath gives the file of the lines.
    """
    return pl.concat(
        [
            pl.DataFrame({
                # a line with no legend entry has an empty label, and its gid then names the series
                "series": line.get_gid() or str(line.get_label()),
                f"x_plotted_{args.xunit}": np.asarray(line.get_xdata(), dtype=np.float64),
                ycolumn or f"{args.yvariable}_plotted": np.asarray(line.get_ydata(), dtype=np.float64),
            }).select("series", pl.lit(specpath, dtype=pl.String).alias("specpath"), pl.exclude("series"))
            for line in lines
        ]
        or [pl.DataFrame()],
        how="diagonal",
    )


def get_tables_in_x_range(tables: dict[str, pl.DataFrame], args: argparse.Namespace) -> dict[str, pl.DataFrame]:
    """Return the tables with the rows from --xmin to --xmax, for --print-data and --write-data.

    A spectrum or a reference file can hold points outside the range, which the plot does not show.
    """
    xcolumn = f"x_plotted_{args.xunit}"
    return {
        suffix: dftable.filter(is_in_range(xcolumn, args.xmin, args.xmax)) if xcolumn in dftable.columns else dftable
        for suffix, dftable in tables.items()
    }


def get_emission_plot_label(
    modelpath: Path, args: argparse.Namespace, modelname: str, dirbin: int | None, timemin: float, timemax: float
) -> str:
    """Return the title of the plot, which names the model and each selection of the packets.

    The selections are the time range, the velocity ranges, and the direction bin.
    """
    if args.title:
        return str(args.title)

    plotlabel = f"{modelname} [{timemin:.2f}d to {timemax:.2f}d]"
    if args.velocityrangelabels:
        plotlabel += f", packets at {' and '.join(args.velocityrangelabels)}"
    if not (args.plotviewingangle or args.plotvspecpol):
        return plotlabel

    assert dirbin is not None
    # a label of the bin -1, the average over all the directions, comes only for a list of bins that names it
    dirbin_definitions = get_dirbin_definitions(
        modelpath,
        [dirbin],
        vpkt_observers=bool(args.plotvspecpol),
        average_over_phi=args.average_over_phi_angle,
        average_over_theta=args.average_over_theta_angle,
        usedegrees=args.usedegrees,
    )
    plotlabel += f", {dirbin_definitions[dirbin]}"

    if dirbin != -1:
        print_theta_phi_definitions()

    return plotlabel


def get_spectrum_of_shell_plot(
    modelpath: Path,
    args: argparse.Namespace,
    array_flambda_shells: npt.NDArray[np.floating],
    *,
    filterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None,
    xlimits: tuple[float, float],
    timelimits: tuple[float, float],
    dirbin: int | None,
) -> npt.NDArray[np.floating]:
    """Return f_lambda of the line "Spectrum" of a shell grouping, which is the spectrum of all the packets.

    array_flambda_shells is the sum of the shells. A packet can be outside all the shells, thus the sum of the
    shells is only a part of the spectrum. A velocity range selects the packets of the shells too, and the packets
    of the spectrum then come from the shells alone.
    """
    if args.velocityranges_kmps:
        print_detail("The line Spectrum is the sum of the shells, thus it holds the packets of the shells alone")
        return array_flambda_shells

    lambda_bin_edges = get_lambda_bin_edges(
        *xlimits,
        deltax=args.deltax,
        deltalogx=args.deltalogx,
        deltalambda=args.deltalambda,
        xunit=args.xunit,
        modelpath=modelpath,
        gamma=args.gamma,
    )
    spectrumdirbin = -1 if dirbin is None else dirbin
    dfspectrum = (
        scan_spectra_from_packets(
            modelpath,
            timelowdays=timelimits[0],
            timehighdays=timelimits[1],
            lambda_bin_edges=lambda_bin_edges,
            use_time=get_packet_use_time(args),
            maxpacketfiles=args.maxpacketfiles,
            average_over_phi=args.average_over_phi_angle,
            average_over_theta=args.average_over_theta_angle,
            fluxfilterfunc=filterfunc,
            directionbins=[spectrumdirbin],
            gamma=args.gamma,
        )[spectrumdirbin]
        .sort("lambda_angstroms")
        .collect()
    )
    array_flambda_all = dfspectrum["f_lambda"].to_numpy()
    assert len(array_flambda_all) == len(array_flambda_shells)
    deltalambdas = dfspectrum["delta_lambda"].to_numpy()
    fluxall = get_flux_of_bins(array_flambda_all, deltalambdas)
    fluxratio = get_flux_of_bins(array_flambda_shells, deltalambdas) / fluxall if fluxall > 0.0 else 1.0
    # the sum with 0.0 changes a negative zero of the rounding error to zero
    outsidefraction = round(1.0 - fluxratio, 4) + 0.0
    print_detail(
        "The line Spectrum is the spectrum of all the packets of the selection, and not the sum of the shells. The"
        f" packets outside all the shells give {outsidefraction:.2%} of the flux of the line Spectrum. The flux is the"
        " sum of f_λ Δλ over the bins"
    )
    return array_flambda_all


def make_emissionabsorption_plot(
    modelpath: Path,
    axis: mplax.Axes,
    args: argparse.Namespace,
    filterfunc: Callable[[npt.NDArray[np.floating] | pl.Series], npt.NDArray[np.floating]] | None = None,
    scale_to_peak: float | None = None,
    summaryrows: list[dict[str, t.Any]] | None = None,
) -> tuple[list[Artist], list[str], pl.DataFrame, pl.DataFrame]:
    """Plot the emission and absorption contribution spectra, grouped by ion/line/term for an ARTIS model.

    Return the artists, their labels, the data of the model, and the points of the reference spectra. summaryrows
    takes the fields of the summary line of the total spectrum and of each reference spectrum.
    """
    # a reference spectrum can come before the model in -specpath, and -label and -linewidth follow that order
    modelseriesindex = next(
        (index for index, specpath in enumerate(args.specpath) if not path_is_reference_spectrum(specpath)), 0
    )
    modelname = get_series_label(args.label, modelseriesindex, get_model_name(modelpath))

    print_heading(get_model_logname(modelpath, modelname))
    clamp_to_timesteps = not args.notimeclamp

    # locals, not a write-back onto args, for the reason given in plot_artis_spectrum
    (timestepmin, timestepmax, timemin, timemax) = get_time_range(
        modelpath, args.timestep, args.timemin, args.timemax, args.timedays, clamp_to_timesteps=clamp_to_timesteps
    )

    if timestepmin == timestepmax == -1:
        exit_with_error(
            f"The time range is outside the timesteps of {get_model_logname(modelpath, modelname)}, thus the plot has"
            " no contributions",
            "Give a time range that overlaps the timesteps of the model",
        )

    check_time_range_is_valid(modelpath, timemin, timemax, args.plotinvalidpart)

    assert timemin is not None
    assert timemax is not None

    print(
        f"'{modelname}': {get_time_range_text(timestepmin, timestepmax, timemin, timemax, clamped=clamp_to_timesteps)}"
    )

    xmin, xmax = axis.get_xlim()

    dirbin = args.plotviewingangle[0] if args.plotviewingangle else args.plotvspecpol[0] if args.plotvspecpol else None

    contribution_list, array_flambda_emission_total, arraylambda_angstroms, delta_lambda = get_emission_contributions(
        modelpath,
        frompackets=args.frompackets,
        showemission=args.showemission,
        showabsorption=args.showabsorption,
        filterfunc=filterfunc,
        xmin=xmin,
        xmax=xmax,
        xunit=args.xunit,
        timestepmin=timestepmin,
        timestepmax=timestepmax,
        timemin=timemin,
        timemax=timemax,
        dirbin=dirbin,
        average_over_phi=args.average_over_phi_angle,
        average_over_theta=args.average_over_theta_angle,
        maxseriescount=args.maxseriescount,
        fixedionlist=args.fixedionlist,
        emissionevent=get_emission_event(args),
        deltax=args.deltax,
        deltalogx=args.deltalogx,
        deltalambda=args.deltalambda,
        maxpacketfiles=args.maxpacketfiles,
        groupby=args.groupby,
        use_time=get_packet_use_time(args),
        gamma=args.gamma,
        directionbins_are_vpkt_observers=args.plotvspecpol is not None,
        vpkt_match_emission_exclusion_to_opac=args.vpkt_match_emission_exclusion_to_opac,
        shelledges=args.shelledges,
        shellunit=args.shellunit,
        velocityranges=args.velocityranges_kmps,
    )
    if arraylambda_angstroms.size == 0:
        # every sum and every maximum below reads the bins of the x range. The limits use the unit of the x axis,
        # thus the test reads the bins that get_emission_contributions kept, which are in Angstroms
        exit_with_error(
            f"The x range {xmin:g} to {xmax:g} holds no bin of the spectrum",
            "Give a wider range with --xmin and --xmax",
        )

    if args.groupby in SHELLCOLUMNS:
        array_flambda_emission_total = get_spectrum_of_shell_plot(
            modelpath,
            args,
            array_flambda_emission_total,
            filterfunc=filterfunc,
            xlimits=(xmin, xmax),
            timelimits=(timemin, timemax),
            dirbin=dirbin,
        )

    print_integrated_flux(array_flambda_emission_total, arraylambda_angstroms, delta_lambda)

    if args.groupby in SHELLCOLUMNS:
        contributions_sorted_reduced = order_and_color_shells(
            contribution_list, arraylambda_angstroms, args, arraydeltalambda=delta_lambda
        )
    else:
        contributions_sorted_reduced = sort_and_reduce_flux_contribution_list(
            contribution_list,
            args.maxseriescount,
            arraylambda_angstroms,
            fixedionlist=args.fixedionlist,
            hideother=args.hideother,
            arraydeltalambda=delta_lambda,
        )

    plotobjectlabels: list[str] = []
    plotobjects: list[Artist] = []

    spectrumunits = {"xunit": args.xunit, "yvariable": args.yvariable, "fluxdistance_mpc": args.distmpc}
    dfspectotal = get_xy_spectrum(
        array_flambda_emission_total, arraylambda_angstroms, arraydeltalambda=delta_lambda, **spectrumunits
    ).collect()
    # one call of collect_all runs the queries of all the contributions together. The plot and the table use its result.
    emissionspectra, absorptionspectra = collect_emission_and_absorption(
        contributions_sorted_reduced,
        arraylambda_angstroms,
        arraydeltalambda=delta_lambda,
        showemission=args.showemission,
        showabsorption=args.showabsorption,
        **spectrumunits,
    )

    # a narrow x range can hold no centre of a bin, and the drawn line then runs between the bins beyond its edges
    max_f_emission_total = df_filter_minmax_bracketed(dfspectotal, "x", xmin, xmax).collect()["y"].max()
    assert isinstance(max_f_emission_total, (float, np.floating))
    max_f_emission_total = float(max_f_emission_total)

    if scale_to_peak and max_f_emission_total <= 0.0:
        # the scale to the peak divides by this maximum
        exit_with_error(
            "--normalised needs a peak, and no packet of the selection emits inside the plotted range",
            "Widen the time range, the x range, or the selection of the packets",
        )

    scalefactor = scale_to_peak / max_f_emission_total if scale_to_peak else 1.0

    if not args.hidenetspectrum:
        plotobjectlabels.append("Spectrum")
        (line,) = axis.plot(
            dfspectotal["x"],
            dfspectotal["y"] * scalefactor,
            linewidth=args.linewidth[modelseriesindex] or 1.5,
            color="black",
            zorder=100,
        )
        plotobjects.append(line)
        print_spectrum_summary(
            f"{modelname} spectrum",
            dfspectotal.with_columns(y=pl.col("y") * scalefactor),
            (xmin, xmax),
            args.xunit,
            args.yvariable,
            summaryrows=summaryrows,
        )

    dfaxisdata = pl.DataFrame({
        "lambda_angstroms": arraylambda_angstroms,
        **({} if delta_lambda is None else {"delta_lambda_angstroms": delta_lambda}),
    })
    for contribution in contributions_sorted_reduced:
        dfaxisdata = dfaxisdata.with_columns(
            pl.Series(name=f"emission_flambda.{contribution.linelabel}", values=contribution.array_flambda_emission)
        )
        if args.showabsorption:
            dfaxisdata = dfaxisdata.with_columns(
                pl.Series(
                    name=f"absorption_flambda.{contribution.linelabel}", values=contribution.array_flambda_absorption
                )
            )
    if args.print_data or args.write_data:
        dfaxisdata = add_drawn_emission_columns(
            dfaxisdata, dfspectotal, contributions_sorted_reduced, emissionspectra, absorptionspectra, args, scalefactor
        )

    max_absorption = 0.0
    if args.nostack:
        newobjects, max_absorption = plot_contributions_unstacked(
            axis, contributions_sorted_reduced, emissionspectra, absorptionspectra, args, scalefactor, xmin, xmax
        )
        plotobjects.extend(newobjects)
    elif contributions_sorted_reduced:
        newobjects, max_absorption = plot_contributions_stacked(
            axis, contributions_sorted_reduced, emissionspectra, absorptionspectra, args, scalefactor, xmin, xmax
        )
        plotobjects.extend(newobjects)

    plotobjectlabels.extend([contribution.linelabel for contribution in contributions_sorted_reduced])

    refobjects, reflabels, ymaxrefall, dfreferences = plot_reference_spectra(
        axis, args, filterfunc, scale_to_peak, summaryrows=summaryrows
    )
    plotobjects.extend(refobjects)
    plotobjectlabels.extend(reflabels)

    axis.axhline(color="black", linewidth=1)

    set_plot_title(axis, get_emission_plot_label(modelpath, args, modelname, dirbin, timemin, timemax), args)

    # set_legend gives the legend its room above the data
    if args.ymax is None:
        axis.set_ylim(top=max(ymaxrefall, scalefactor * max_f_emission_total) * (1.0 + YMARGIN))

    if args.ymin is None:
        axis.set_ylim(bottom=-scalefactor * max_absorption * (1.0 + YMARGIN))

    return plotobjects, plotobjectlabels, dfaxisdata, dfreferences


def check_residual_args(args: argparse.Namespace) -> None:
    """Stop the command when --residual cannot apply to the plot that args selects."""
    if args.multispecplot or args.showemission or args.showabsorption or args.emissionabsorption or args.groupby:
        exit_with_error(
            "--residual applies to a plot of one frame, thus not to --timedayslist, --showemission, or --groupby",
            "Give one time with -t, and no emission or absorption option",
        )
    if args.makevspecpol or args.averagevspecpolfiles or args.output_spectra or "/" in args.stokesparam:
        exit_with_error(
            "--residual applies only to a plot of spectra, and the other options select a different action",
            "Remove --residual, or remove --makevspecpol, --averagevspecpolfiles, --output-spectra, or the ratio",
        )
    if args.normalised:
        print_warning("--normalised scales each series to its own peak, thus the residual compares the shapes alone")
    if args.filtersavgol:
        print_warning("The residual and its statistics take the smoothed series of --filtersavgol")


def get_plot_outputfile(args: argparse.Namespace) -> str:
    """Return the path of the figure, with the time range and the direction bins in the fields of its template.

    -o can name a folder, and the default name of the figure then goes in that folder. The function makes the folder
    if it does not exist. Thus the viewer does not call this function at each change of the command.
    """
    defaultoutputfile = (
        "plotspectra_emission_{timemin:.2f}d-{timemax:.2f}d{directionbins}.pdf"
        if args.showemission or args.showabsorption
        else "plotspectra_{timemin:.2f}d-{timemax:.2f}d.pdf"
    )
    outputfile = str(resolve_outputfile(args.outputfile, defaultoutputfile))

    # the observers of the virtual packets also name the file, thus the plots of two observers keep both files
    if args.plotviewingangle:
        strdirectionbins = "_direction" + "_".join([f"{angle:02d}" for angle in args.plotviewingangle])
        # an average selects other packets than its first direction bin, thus it must not replace the file of that bin
        if args.average_over_phi_angle:
            strdirectionbins += "_phiaverage"
        elif args.average_over_theta_angle:
            strdirectionbins += "_thetaaverage"
    elif args.plotvspecpol:
        strdirectionbins = "_vspecpol" + "_".join([f"{observer:02d}" for observer in args.plotvspecpol])
    else:
        strdirectionbins = ""

    if args.timemin is not None and args.timemax is not None:
        return format_frame_path(outputfile, timemin=args.timemin, timemax=args.timemax, directionbins=strdirectionbins)
    if "{" in outputfile:
        # no model resolved both bounds, thus the time placeholders get no values
        return str(Path(outputfile).with_name("plotspectra.pdf"))
    return outputfile


def make_plot_figure(
    args: argparse.Namespace, *, fig: mplfig.Figure | None = None
) -> tuple[mplfig.Figure, npt.NDArray[t.Any], mplax.Axes | None]:
    """Return the figure, the axes of the spectra, and the residual panel if args asks for one.

    If the caller gives an empty figure as fig, the function adds the frames to it, e.g. the figure of the viewer.
    """
    nrows = len(args.timedayslist) if args.multispecplot else 1

    # an emission and absorption plot draws a taller frame
    aspect = FRAMEHEIGHT_INCHES / FRAMEWIDTH_INCHES * (1.56 if args.showabsorption else 1.0)
    residualaxis = None
    if args.residualbaselineseries is not None:
        fig, mainaxis, residualaxis = make_frame_figure_with_residuals(args, aspect=aspect, fig=fig)
        axesgrid = np.array([[mainaxis]], dtype=object)
    else:
        fig, axesgrid = make_frame_figure(args, rows=nrows, aspect=aspect, sharex=True, sharey=False, fig=fig)

    # the residual panel is not one of these axes, thus the code below treats the main frame as before
    axes = axesgrid[:, 0]
    assert isinstance(axes, np.ndarray)

    return fig, axes, residualaxis


def get_legend_entries_of_panels(axes: Sequence[mplax.Axes]) -> tuple[list[Artist], list[str]]:
    """Return the legend entries of all the panels, without the entries that an earlier panel gave.

    A model that does not cover the epoch of the first panel of --timedayslist gives its entry on a later panel. A
    reference spectrum and a filter curve go on each panel with the same label, colour, and line style. Two series of
    one panel can also have the same label and colour, thus each entry of one panel stays.
    """
    handles: list[Artist] = []
    labels: list[str] = []
    earlierentries: set[tuple[str, ...]] = set()
    for axis in axes:
        panelentries: set[tuple[str, ...]] = set()
        for handle, label in zip(*axis.get_legend_handles_labels(), strict=True):
            linestyle = (
                (mplcolors.to_hex(handle.get_color()), str(handle.get_linestyle()))
                if isinstance(handle, Line2D)
                else ()
            )
            entry = (label, *linestyle)
            panelentries.add(entry)
            if entry not in earlierentries:
                handles.append(handle)
                labels.append(label)
        earlierentries |= panelentries
    return handles, labels


def draw_plot(
    args: argparse.Namespace,
    axes: npt.NDArray[t.Any],
    residualaxis: mplax.Axes | None,
    residualstarts: list[int] | None = None,
) -> dict[str, pl.DataFrame]:
    """Draw the spectra that args selects, and return the tables of the plotted data.

    The axes must be empty. This function writes no file, thus the viewer can call it again for each change
    of a control. The keys of the tables are the ends of the names of the data files, see output_data:

    - the empty key gives the ARTIS spectra;
    - "_references" gives the reference spectra, the code comparison spectra, and the filter curves;
    - "_residuals" gives the statistics of the residuals, and "_residualcurves" gives the drawn residual curves;
    - "_summary" gives the fields of the summary line of each drawn spectrum, see print_spectrum_summary.

    residualstarts takes the index of the first residual series of each path, see make_spectrum_plot.
    """
    filterfunc = get_filterfunc(args)

    scale_to_peak = 1.0 if args.normalised else None

    # the plot functions read the x range back from the axes, thus the x scale and the x limits go on
    # before the data. The y properties wait until set_auto_yscale has read the drawn values
    set_axis_properties(axes, args, setyaxis=False)

    residualseries: list[ResidualSeries] | None = [] if residualaxis is not None else None
    summaryrows: list[dict[str, t.Any]] = []
    vspecpoltimeranges: list[tuple[float, float]] = []
    if args.showemission or args.showabsorption:
        legendncol = 2
        plotobjects, plotobjectlabels, dfemission, dfothers = make_emissionabsorption_plot(
            modelpath=Path(args.modelspecpaths[0]),
            axis=axes[-1],
            filterfunc=filterfunc,
            args=args,
            scale_to_peak=scale_to_peak,
            summaryrows=summaryrows,
        )
        gridtables = [dfemission]
    else:
        legendncol = 1

        # the spectra go on each panel of --multispecplot, and on axes[-1] otherwise
        specaxes = list(axes) if args.multispecplot else [axes[-1]]
        gridtables, dfothers = make_spectrum_plot(
            args.specpath,
            specaxes,
            filterfunc,
            args,
            scale_to_peak=scale_to_peak,
            residualseries=residualseries,
            summaryrows=summaryrows,
            vspecpoltimeranges=vspecpoltimeranges,
            residualstarts=residualstarts,
        )
        plotobjects, plotobjectlabels = get_legend_entries_of_panels(specaxes)

    # the absorption part of the plot is negative, and a log axis cannot show it. set_auto_yscale reads only the
    # lines. The stacked areas of the contributions are not lines, thus set_auto_yscale can choose a log axis here
    if args.showabsorption and args.yscale == "auto":
        args.yscale = "linear"

    # a Stokes flux Q or U has a sign, and a log axis does not show a negative value
    if args.stokesparam in {"Q", "U"} and args.yscale == "auto":
        args.yscale = "linear"
    elif args.stokesparam in {"Q", "U"} and args.logscaley:
        yvalues, _ = get_drawn_values(list(axes))
        if negativecount := int(np.count_nonzero(yvalues < 0.0)):
            print_warning(
                f"The log y axis does not show a negative value, and {negativecount} of {yvalues.size} points of Stokes"
                f" {args.stokesparam} are negative. Give --yscale linear to show these points"
            )

    # -yscale auto reads the drawn values, thus the scale of the y axis follows the data
    set_auto_yscale(list(axes), args)

    # the y limits, the locators and the labels all follow the scale that set_auto_yscale chose.
    # A y limit also goes on after the data, so that -ymin alone keeps the top that the data set
    xlabel, ylabel = get_axis_labels(args)
    set_axis_properties(axes, args)

    if args.showtime:
        for index, axis in enumerate(axes):
            if args.multispecplot:
                timetext = f"{args.timedayslist[index]} days"
            else:
                # the legend gives the time bins of a virtual packet spectrum, thus the text takes the same range
                timemin = min((low for low, _ in vspecpoltimeranges), default=args.timemin)
                timemax = max((high for _, high in vspecpoltimeranges), default=args.timemax)
                timetext = f"{(timemin + timemax) / 2.0:.2f} days"
            # the position is a fraction of the axes, thus the text stays inside for each x unit and each x range
            axis.annotate(
                timetext,
                xy=(0.03, 0.97),
                xycoords="axes fraction",
                horizontalalignment="left",
                verticalalignment="top",
                fontsize="x-large",
            )

    for axis in axes:
        if not args.logscalex:
            axis.xaxis.set_major_locator(ticker.MaxNLocator(nbins="auto", steps=[1, 2, 2.5, 5, 10], prune="both"))
            axis.xaxis.set_minor_locator(ticker.AutoMinorLocator())

        if args.hidexticklabels:
            axis.tick_params(axis="x", which="both", labelbottom=False)

        if args.hideyticklabels:
            axis.tick_params(axis="y", which="both", labelleft=False)
        else:
            axis.set_ylabel(ylabel)

        if not args.logscaley:
            set_exponent_label(axis)

        axis.set_xlabel("")  # remove xlabel (last axis xlabel optionally added later)

    if not args.hidexticklabels:
        axes[-1].set_xlabel(xlabel)

    # the panel shows a ratio below a log y axis, thus it follows the choice of -yscale auto
    residualtables = draw_residual_panel(residualaxis, axes[-1], residualseries, args)

    leg = set_legend(
        axes[-1],
        args,
        handles=plotobjects,
        labels=plotobjectlabels,
        reverse=args.reverselegendorder,
        loc="upper right",
        frameon=False,
        handlelength=1 if args.showemission or args.showabsorption else 2,
        # one column was the default, and a long legend of a plain spectrum then took more height than the frame.
        # An ncol of None makes set_legend fit the columns
        ncol=legendncol if legendncol > 1 else None,
        numpoints=1,
        columnspacing=1.0,
    )

    if leg is not None:
        leg.set_zorder(200)

        for line in leg.get_lines():
            line.set_linewidth(2.0)

    return get_tables_in_x_range(
        {
            "": gridtables[0] if gridtables else pl.DataFrame(),
            # a model with a different wavelength grid gets its own table
            **{f"_grid{index}": dfgrid for index, dfgrid in enumerate(gridtables[1:], start=2)},
            "_references": dfothers,
        },
        args,
    ) | {**residualtables, "_summary": get_summary_table(summaryrows)}


# the earlier names of the velocity shell groupings, which a script can hold
GROUPBY_ALIASES: t.Final[Mapping[str, str]] = MappingProxyType({
    "velocity": "radialvelocity",
    "losvelocity": "lineofsightvelocity",
})


def get_groupby_choice(text: str) -> str:
    """Return the --groupby choice of a command line value, with the current name of an earlier name."""
    return GROUPBY_ALIASES.get(text, text)


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    parser.add_argument(
        "specpath",
        default=[],
        nargs="*",
        type=model_path_from_text,
        action=KeepGivenPaths,
        help=(
            "Paths to ARTIS folders or reference spectra filenames. The metadata file of a reference spectrum, e.g."
            " spec.txt.meta.yml, gives its redshift z. With no z, the plot takes the spectrum to be in the rest frame"
            " and logs a warning"
        ),
    )
    for flag in ("-specpath", "-modelpath"):
        addarg_pathoption(parser, flag, "specpath", multiplepaths=True)

    addarg_seriesstyle(parser, include_linealpha=True)

    parser.add_argument(
        "--gamma", action="store_true", help="Plot the gamma-ray spectrum instead of the UVOIR spectrum"
    )

    arggroup(parser, "Packets").add_argument(
        "--frompackets", action="store_true", help="Read packets files directly instead of exspec results"
    )

    addarg_maxpacketfiles(parser)

    addarg_plotinvalidpart(parser, "the spectra")

    arggroup(parser, "Emission and absorption").add_argument(
        "--emissionabsorption", action="store_true", help="Implies --showemission and --showabsorption"
    )

    arggroup(parser, "Emission and absorption").add_argument(
        "--showemission", action="store_true", help="Plot the emission spectra by ion/process"
    )

    arggroup(parser, "Emission and absorption").add_argument(
        "--showabsorption", action="store_true", help="Plot the absorption spectra by ion/process"
    )

    yvariablechoices = ["flux", "packetcount", "photoncount", "photonflux", "eflux", "luminosity"]
    parser.add_argument(
        "-yvariable",
        "-y",
        type=str,
        default="flux",
        choices=yvariablechoices,
        help="Specify the y-axis variable for the plot",
    )
    # deprecated spelling kept as a hidden alias
    parser.add_argument("-yvar", dest="yvariable", type=str, choices=yvariablechoices, help=argparse.SUPPRESS)

    arggroup(parser, "Emission and absorption").add_argument(
        "--nostack",
        action="store_true",
        help="Plot each emission/absorption contribution separately instead of a stackplot",
    )

    arggroup(parser, "Emission and absorption").add_argument(
        "-fixedionlist",
        nargs="+",
        help="Specify a list of ions instead of using the auto-generated list in order of importance",
    )

    arggroup(parser, "Emission and absorption").add_argument(
        "-maxseriescount",
        type=int,
        default=None,
        help=(
            "The maximum number of series (ions or processes) in an emission or absorption plot. The plot shows only"
            " this number of --fixedionlist entries. The default is the length of --fixedionlist, or"
            f" {DEFAULT_MAXSERIESCOUNT} without that list"
        ),
    )

    addarg_filter(parser)

    addarg_timestep(parser)

    addarg_timedays(parser)

    addarg_timeminmax(
        parser,
        helptext_min="Lower time in days to integrate spectrum",
        helptext_max="Upper time in days to integrate spectrum",
    )

    arggroup(parser, "Packets").add_argument(
        "--notimeclamp",
        action="store_true",
        help="Do not extend the time range to the start and the end of its timesteps. This option reads the packets",
    )

    parser.add_argument(
        "-xunit",
        dest="xunit",
        default=None,
        type=parse_xunit_argument,
        help="X (horizontal) axis unit, e.g. angstrom, nm, micron, Hz, keV, MeV",
    )
    # deprecated spellings kept as hidden aliases. -x names the axis variable on plotestimators, but
    # each parser reads its own arguments, and a script holds the -x of this command.
    parser.add_argument("-xunits", dest="xunit", type=parse_xunit_argument, help=argparse.SUPPRESS)
    parser.add_argument("-x", dest="xunit", type=parse_xunit_argument, help=argparse.SUPPRESS)

    addarg_axislimits(
        parser,
        wavelength_aliases=True,
        xtype=float,
        xminhelp="Plot range: minimum x range",
        xmaxhelp="Plot range: maximum x range",
    )

    xbinsizegroup = arggroup(parser, "Packets").add_mutually_exclusive_group()

    xbinsizegroup.add_argument(
        "-deltalambda", type=float, default=None, help="Lambda bin size in Angstroms (applies to from_packets only)"
    )

    xbinsizegroup.add_argument(
        "-deltax", "-dx", type=float, default=None, help="Horizontal bin size in x-unit (applies to from_packets only)"
    )

    xbinsizegroup.add_argument(
        "-deltalogx",
        "-dlogx",
        type=parse_deltalogx_argument,
        default=None,
        help=(
            "Horizontal bin size factor x[1] = x[0] * (1 + dlogx) (applies to from_packets only). The keyword"
            " smallestscale sets dlogx to Δv/c, where Δv is the smallest cell width or shell width of all the models."
            " The keyword largestscale sets dlogx to Δv/c, where Δv is the largest cell diagonal or shell width of all"
            " the models"
        ),
    )

    arggroup(parser, "Appearance").add_argument(
        "--hidemodeltimerange", action="store_true", help='Hide the "at (+/- x.xd)" from the line labels'
    )

    arggroup(parser, "Appearance").add_argument(
        "--hidemodeltime", action="store_true", help="Hide the time from the line labels"
    )

    parser.add_argument("--normalised", action="store_true", help="Normalise all spectra to their peak values")

    addarg_residuals(parser)

    timegroup = arggroup(parser, "Packets").add_mutually_exclusive_group()

    timegroup.add_argument(
        "--use_escapetime",
        action="store_true",
        help=(
            "Use the time of packet escape to the surface (instead of a plane toward the observer). Each packet then"
            " has the weight of its comoving-frame energy, as in the comoving-frame light curve of ARTIS, and the"
            " bin of its rest-frame frequency"
        ),
    )

    timegroup.add_argument("--use_emissiontime", action="store_true", help="Use the time of packet last emission")

    emissioneventgroup = arggroup(parser, "Emission and absorption").add_mutually_exclusive_group()
    emissioneventgroup.add_argument(
        "--use_thermalemissiontype",
        action="store_true",
        help="Tag packets by their last thermal emission type rather than their last emission process",
    )

    emissioneventgroup.add_argument(
        "--use_sampledemissiontype",
        action="store_true",
        help=(
            "Use one emission of each packet for the emission type. ARTIS samples this emission with equal"
            " probability from the emissions that set the emission type. The absorption is the last absorption"
            " before that emission. On average, each emission of a packet thus gets an equal part of the energy."
            " ARTIS writes the necessary columns only with SAMPLE_RPKT_EMISSION (artis-mcrt/artis#661), and only"
            " --groupby element, ion, or line can use them. With --showemission or --showabsorption, this option"
            " also sets --frompackets"
        ),
    )

    arggroup(parser, "Emission and absorption").add_argument(
        "-groupby",
        default=None,
        type=get_groupby_choice,
        choices=["element", "ion", "line", "nuc", "nucmass", "radialvelocity", "lineofsightvelocity", "ye"],
        help=(
            "Use a different colour for each group with --showemission. A group is an element, an ion, a line, a"
            " nuclide, or a shell of the last interaction. radialvelocity bins the radial velocity."
            " lineofsightvelocity bins the velocity along the line of sight. ye bins the initial electron fraction of"
            " the cell. The element of a gamma packet is the element of its nuclide. Each choice except ion implies"
            " --frompackets"
        ),
    )

    arggroup(parser, "Emission and absorption").add_argument(
        "-velocityshells",
        type=parse_velocity_argument,
        nargs="+",
        default=None,
        metavar="velocity",
        help=(
            "Edges of the shells of --groupby radialvelocity or lineofsightvelocity, in km/s, e.g. 0 5000 10000 20000,"
            " or as a fraction of c, e.g. 0c 0.1c 0.2c 0.3c. A value with a c suffix also puts the labels in units of"
            " c. The default is ten shells of equal width up to vmax, and one more shell to the corner of a 2D or 3D"
            " grid. The labels are in units of c when vmax is 0.2 c or more"
        ),
    )

    arggroup(parser, "Emission and absorption").add_argument(
        "-emissionradialvelocityrange",
        type=parse_velocity_argument,
        nargs=2,
        default=None,
        metavar=("vmin", "vmax"),
        help=(
            "Keep only the emission and the absorption from a range of the radial velocity. Give vmin and vmax in"
            " km/s, e.g. 5000 10000, or as a fraction of c, e.g. 0.1c 0.2c. An emission takes the velocity of the last"
            " interaction, or of the last thermal emission with --use-thermalemissiontype. An absorption always takes"
            " the velocity of the last interaction. vmin is inside the range, and vmax is outside the range."
            " Implies --frompackets"
        ),
    )

    arggroup(parser, "Emission and absorption").add_argument(
        "-emissionlineofsightvelocityrange",
        type=parse_velocity_argument,
        nargs=2,
        default=None,
        metavar=("vmin", "vmax"),
        help=(
            "Keep only the emission and the absorption from a range of the velocity along the line of sight. A"
            " positive velocity is motion toward the observer, and a value can be negative, e.g. -0.05c 0.05c. The"
            " other rules of --emissionradialvelocityrange apply. The two ranges together keep a packet that is inside"
            " both ranges"
        ),
    )

    # the earlier names of the two velocity ranges
    for oldname, newname in (
        ("-emissionvelocityrange", "emissionradialvelocityrange"),
        ("-emissionlosvelocityrange", "emissionlineofsightvelocityrange"),
    ):
        parser.add_argument(oldname, dest=newname, type=parse_velocity_argument, nargs=2, help=argparse.SUPPRESS)

    arggroup(parser, "Emission and absorption").add_argument(
        "-yeshells",
        type=float,
        nargs="+",
        default=None,
        metavar="Ye",
        help=(
            "Edges of the shells of --groupby ye, e.g. 0 0.1 0.2 0.3 0.5. The default is shells of 0.05 up to 0.5,"
            " and one more shell to 1"
        ),
    )

    # the older spelling of a reference spectrum that a positional path now names
    parser.add_argument("-obsspec", "-refspecfiles", action="append", dest="refspecfiles", help=argparse.SUPPRESS)

    parser.add_argument(
        "-distmpc",
        type=float,
        default=None,
        help="Distance in megaparsec when calculating fluxes (default: first reference spec distance or 1 Mpc)",
    )
    # deprecated spellings kept as hidden aliases
    parser.add_argument("-dist_mpc", "-dist", "-fluxdistmpc", dest="distmpc", type=float, help=argparse.SUPPRESS)

    parser.add_argument(
        "-scaletoreftime", type=float, default=None, help="Scale reference spectra flux using Co56 decay timescale"
    )

    addarg_figscale(parser, include_figwidthscale=True)

    arggroup(parser, "Appearance").add_argument("--logscalex", action="store_true", help="Use log scale for x values")

    addarg_yscale(parser)

    arggroup(parser, "Emission and absorption").add_argument(
        "--hidenetspectrum", action="store_true", help="Hide net spectrum"
    )

    arggroup(parser, "Emission and absorption").add_argument(
        "--hideother", action="store_true", help="Hide other contributions"
    )

    addarg_notitle(parser)

    arggroup(parser, "Appearance").add_argument("-title", type=str, default=None, help="Custom plot title text")

    arggroup(parser, "Appearance").add_argument(
        "--inset_title", action="store_true", help="Place title inside the plot"
    )

    addarg_legend(parser)

    arggroup(parser, "Appearance").add_argument(
        "--reverselegendorder", action="store_true", help="Reverse the order of legend items"
    )

    arggroup(parser, "Appearance").add_argument(
        "--hidexticklabels", action="store_true", help="Don't show numbers or a label on the x axis"
    )

    arggroup(parser, "Appearance").add_argument(
        "--hideyticklabels", action="store_true", help="Don't show numbers or a label on the y axis"
    )

    addarg_data_output(parser)

    addarg_output(parser, kind="file", helptext="Path/filename for PDF file")

    addarg_dpi(parser)

    addarg_show(parser)
    addarg_darkmode(parser)
    # an older script can hold this flag, which has no effect
    parser.add_argument("--verbose", "-v", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open a window with controls for the time, the x range, and the emission plot, and show the command",
    )

    parser.add_argument(
        "--output_spectra", "--write_spectra", action="store_true", help="Write out all timestep spectra to text files"
    )

    # Combines all vspecpol files into one file which can then be read by artistools
    arggroup(parser, "Viewing direction").add_argument(
        "--makevspecpol", action="store_true", help="Make file summing the virtual packet spectra from all ranks"
    )

    # several models of the same simulation give better statistics for the polarisation
    arggroup(parser, "Viewing direction").add_argument(
        "--averagevspecpolfiles", action="store_true", help="Average the vspecpol-total files for multiple simulations"
    )

    addarg_viewingangle(parser)

    arggroup(parser, "Viewing direction").add_argument(
        "-stokesparam",
        type=str,
        default="I",
        choices=["I", "Q", "U", "Q/I", "U/I"],
        help=(
            "The Stokes parameter to plot. Q and U read the virtual packet spectra of --plotvspecpol. The ratio Q/I"
            " or U/I draws the polarisation plot from specpol.out, specpol_res.out, or the virtual packet spectra"
        ),
    )

    parser.add_argument("--binflux", action="store_true", help="Bin flux over wavelength and average flux")

    parser.add_argument(
        "--histogram",
        action="store_true",
        help=(
            "Draw each ARTIS spectrum as a histogram, with a horizontal line across each bin. A packet spectrum"
            " (--frompackets) has its steps on the wavelength edges of the packet bins. A different spectrum, e.g."
            " spec.out or a spectrum with --binflux, has its steps at the midpoints on the x axis between adjacent bin"
            " centres. Each outer edge is at the same distance from its centre as the inner edge of that bin"
        ),
    )

    parser.add_argument(
        "--shownoise",
        action="store_true",
        help=(
            "Draw the Monte Carlo noise band around each ARTIS spectrum. The band goes from y * (1 - r) to"
            " y * (1 + r). r is the estimate of one standard deviation of y divided by y. r = sqrt(sum(e^2)) / sum(e)"
            " for the energies e of the packets in the bin. For --yvariable packetcount, r = 1 / sqrt(N). Implies"
            " --frompackets"
        ),
    )

    parser.add_argument(
        "--showfilterfunctions",
        action="store_true",
        help="Plot Bessell filter functions over spectrum. Also use --normalised",
    )

    parser.add_argument(
        "--multispecplot", action="store_true", help="Plot multiple spectra in subplots - expects timedayslist"
    )

    parser.add_argument("-timedayslist", nargs="+", help="A list of times in days for time sequence subplots")

    arggroup(parser, "Appearance").add_argument("--showtime", action="store_true", help="Write time on plot")

    arggroup(parser, "Emission and absorption").add_argument(
        "--vpkt_match_emission_exclusion_to_opac",
        action="store_true",
        help="Exclude packets with emission type no-bb/no-bf/no-(element) matching the vpkt opacity exclusion",
    )


def parse_velocity_values(
    values: Sequence[str | float | tuple[float, t.Literal["kmps", "c"]]],
) -> tuple[list[float], t.Literal["kmps", "c"]]:
    """Return the velocities [km/s] and the unit of their labels.

    The unit is c if one value has a c suffix. argparse gives a parsed pair, and a keyword argument
    of the API gives a text or a number.
    """
    parsedvalues = [parse_velocity_argument(str(value)) if not isinstance(value, tuple) else value for value in values]
    unit: t.Literal["kmps", "c"] = "c" if any(valueunit == "c" for _, valueunit in parsedvalues) else "kmps"
    return [velocity_kmps for velocity_kmps, _ in parsedvalues], unit


# the number of series of an emission or absorption plot without -maxseriescount or -fixedionlist
DEFAULT_MAXSERIESCOUNT: t.Final = 14

# the argument and the name in the title of the velocity range of each shell grouping
VELOCITYRANGEARGS: t.Final[Mapping[str, tuple[str, str]]] = MappingProxyType({
    "radialvelocity": ("emissionradialvelocityrange", "radial velocity"),
    "lineofsightvelocity": ("emissionlineofsightvelocityrange", "line-of-sight velocity"),
})


def get_emission_event(args: argparse.Namespace) -> EmissionEvent:
    """Return the emission that gives the emission type of a packet."""
    assert not (args.use_thermalemissiontype and args.use_sampledemissiontype)
    if args.use_sampledemissiontype:
        return "sampled"
    return "thermal" if args.use_thermalemissiontype else "last"


def exit_if_no_emission_position(args: argparse.Namespace) -> None:
    """Stop if a shell grouping or a velocity range needs an emission position that the packets do not hold.

    A virtual packet holds no emission position. A gamma packet holds the position of its decay, of its pair
    annihilation, or of its last Compton scattering, but it has no thermal emission. ARTIS can write the position of
    the sampled emission (sampled_em_posx), but the shells and the velocity ranges do not read it.
    """
    if args.groupby in SHELLCOLUMNS:
        option = f"--groupby {args.groupby}"
    elif args.velocityranges_kmps:
        option = " and ".join(f"--{VELOCITYRANGEARGS[rangegrouping][0]}" for rangegrouping in args.velocityranges_kmps)
    else:
        return

    # a virtual packet holds no emission position for any emission, thus this check comes before the checks of
    # --use_thermalemissiontype and --use_sampledemissiontype
    if args.plotvspecpol is not None:
        exit_with_error(
            f"A virtual packet holds no emission position, thus --plotvspecpol does not accept {option}",
            "Give --plotviewingangle for a direction bin of the real packets",
        )

    if args.gamma and args.use_thermalemissiontype:
        exit_with_error(
            f"A gamma packet has no thermal emission, thus {option} cannot use --use-thermalemissiontype",
            "Remove --use-thermalemissiontype. The gamma packets then use the position of the last interaction",
        )

    if args.use_sampledemissiontype:
        # a gamma packet has no thermal emission, and an absorption always takes the last interaction
        thermalhint = (
            ", or give --use-thermalemissiontype for the last thermal emission"
            if args.showemission and not args.gamma
            else ""
        )
        exit_with_error(
            f"{option} does not read the position of the sampled emission (sampled_em_posx), thus it cannot use"
            " --use-sampledemissiontype",
            f"Remove --use-sampledemissiontype{thermalhint}",
        )


def resolve_velocity_ranges(args: argparse.Namespace) -> None:
    """Set the velocity ranges in km/s and their labels for the title, from the two range arguments."""
    args.velocityranges_kmps = {}
    args.velocityrangelabels = []
    for rangegrouping, (argname, velocityname) in VELOCITYRANGEARGS.items():
        rangevalues = getattr(args, argname)
        if rangevalues is None:
            continue

        velocities_kmps, unit = parse_velocity_values(rangevalues)
        if len(velocities_kmps) != 2:
            exit_with_error(
                f"--{argname} takes two velocities, not {len(velocities_kmps)}",
                f"Give vmin and vmax, e.g. --{argname} 0.1c 0.2c",
            )
        args.velocityranges_kmps[rangegrouping] = (velocities_kmps[0], velocities_kmps[1])
        args.velocityrangelabels.append(f"{velocityname} {get_shell_labels(velocities_kmps, unit)[0]}")

    if not args.velocityranges_kmps:
        return

    if not (args.showemission or args.showabsorption):
        exit_with_error(
            "A velocity range selects the packets of the contributions, and the plot shows no contribution",
            "Give --showemission, --showabsorption, or --emissionabsorption",
        )


def resolve_shell_args(args: argparse.Namespace) -> None:
    """Set the shell edges and the unit of their labels for a shell grouping, from the arguments or the model."""
    for option, shelledges, groupings in (
        ("--yeshells", args.yeshells, ("ye",)),
        ("--velocityshells", args.velocityshells, ("radialvelocity", "lineofsightvelocity")),
    ):
        if shelledges is not None and args.groupby not in groupings:
            groupbyoptions = " or ".join(f"--groupby {grouping}" for grouping in groupings)
            exit_with_error(
                f"{option} gives the shells of {groupbyoptions}, and the command does not give this grouping",
                f"Give {groupbyoptions}, or remove {option}",
            )

    args.shelledges = None
    args.shellunit = "kmps"
    if args.groupby == "ye":
        args.shelledges = list(args.yeshells) if args.yeshells is not None else list(DEFAULT_YE_SHELLS)
        args.shellunit = "ye"
    elif args.groupby in SHELLCOLUMNS and args.velocityshells is None:
        # the plot draws the first ARTIS model, thus the shells come from that model. Without a model,
        # check_emission_plot_args stops the command
        if args.modelspecpaths:
            getdefault = (
                get_default_lineofsightvelocity_shells
                if args.groupby == "lineofsightvelocity"
                else get_default_radialvelocity_shells
            )
            args.shelledges, args.shellunit = getdefault(args.modelspecpaths[0])
    elif args.velocityshells is not None:
        args.shelledges, args.shellunit = parse_velocity_values(args.velocityshells)


def resolve_frompackets(args: argparse.Namespace) -> None:
    """Set args.frompackets and the default of --groupby, from the options that the exspec files cannot serve.

    Call this after main sets args.showemission and args.showabsorption. The default of --groupby
    applies to an emission plot alone, and that default selects the reader of the contributions.
    args.frompacketsreason names the first option that needs the packets, or it is None. The spectrum viewer
    shows it, also when the command gives --frompackets.
    """
    showcontributions = args.showemission or args.showabsorption
    if showcontributions and args.groupby is None:
        args.groupby = get_default_groupby(gamma=args.gamma)

    # each entry names an option in the message, and gives the condition under which it needs the packets
    packetreasons = {
        "--plotvspecpol and --showemission": showcontributions and bool(args.plotvspecpol),
        # the emission files of exspec give only the emission type of the last interaction and of the last thermal
        # emission
        "--use-sampledemissiontype": showcontributions and args.use_sampledemissiontype,
        "--gamma": args.gamma and (showcontributions or bool(args.plotviewingangle)),
        "--gamma with no gamma_spec.out": args.gamma
        and not all(
            has_gamma_spec_file(modelfolder)
            for modelfolder in get_artis_model_folders([
                Path(path) for path in args.specpath if not path_is_reference_spectrum(path)
            ])
        ),
        f"--groupby {args.groupby}": args.groupby in {"element", "line", "nuc", "nucmass", *SHELLCOLUMNS},
        "a velocity range": bool(args.velocityranges_kmps),
        "--use-emissiontime or --use-escapetime": args.use_emissiontime or args.use_escapetime,
        "a custom bin width": any(value is not None for value in (args.deltax, args.deltalogx, args.deltalambda)),
        # spec.out and the emission files hold whole timesteps, thus only the packets give a time range inside one
        # timestep
        "--notimeclamp": args.notimeclamp,
        # spec.out holds a flux and no count of packets
        "--yvariable packetcount": args.yvariable == "packetcount",
        # spec.out holds no energies of the packets in each bin, thus it gives no noise
        "--shownoise": args.shownoise,
    }
    args.frompacketsreason = next((option for option, needspackets in packetreasons.items() if needspackets), None)
    if args.frompacketsreason is not None and not args.frompackets:
        args.frompackets = True
        print(f"Enabling --frompackets, since {args.frompacketsreason} was specified")


def check_emission_plot_args(args: argparse.Namespace) -> None:
    """Stop the command when an emission plot cannot draw what the arguments name.

    Such a plot draws the contributions of one ARTIS model and of one direction bin. The name of the
    output file gives the model and the bins, thus more than one of either would not match the figure.
    """
    if args.vpkt_match_emission_exclusion_to_opac:
        missing = [
            option
            for option, given in (
                ("--showemission", args.showemission),
                ("--frompackets", args.frompackets),
                ("-plotvspecpol", args.plotvspecpol),
            )
            if not given
        ]
        if missing:
            exit_with_error(
                "--vpkt-match-emission-exclusion-to-opac reads the emission type of the virtual packets, and the"
                f" command gives no {' and no '.join(missing)}",
                "Give --showemission (or --emissionabsorption) and --plotvspecpol",
            )

    if not (args.showemission or args.showabsorption):
        return

    if not args.modelspecpaths:
        exit_with_error(
            "An emission plot draws the contributions of one ARTIS model, and no path names such a model",
            "Give a model folder",
        )

    if len(args.modelspecpaths) > 1:
        exit_with_error(
            f"An emission plot draws one ARTIS model, and the command gives {len(args.modelspecpaths)} of them",
            "Give one model folder, and run the command again for each other model",
        )

    dirbins = args.plotviewingangle or args.plotvspecpol
    if dirbins and len(dirbins) > 1:
        exit_with_error(
            f"An emission plot draws one direction bin, and the command gives {len(dirbins)} of them",
            "Give one bin, e.g. --plotviewingangle 0",
        )
    if args.plotviewingangle and not args.plotvspecpol:
        # a bin that an average leaves out has no packets, thus the check comes before the read of --frompackets
        get_dirbin_labels(
            args.plotviewingangle[:1],
            average_over_phi=args.average_over_phi_angle,
            average_over_theta=args.average_over_theta_angle,
        )

    if args.timedayslist and len(args.timedayslist) > 1:
        exit_with_error(
            "An emission plot draws one time, and --timedayslist gives several. The plot drew only the first one",
            "Give one time with --timedays. Run the command again for each other time",
        )

    # a gamma packet comes from the decay of a nuclide, and ARTIS records no ion or line for it
    if args.gamma and args.groupby in {"ion", "line"}:
        exit_with_error(
            f"A gamma packet has no emission by an ion or a line, thus a gamma-ray spectrum does not accept --groupby"
            f" {args.groupby}",
            "Give --groupby nuc or --groupby nucmass",
        )

    # ARTIS gives each escaped gamma packet the absorption type 0, which is the first line of the line list
    if args.gamma and args.showabsorption:
        exit_with_error(
            "A gamma packet holds no absorption record, thus a gamma-ray spectrum does not accept --showabsorption",
            "Remove --showabsorption",
        )

    # ARTIS samples only the emissions of the real r-packets
    if args.use_sampledemissiontype and args.gamma:
        exit_with_error(
            "A gamma packet has no sampled emission, thus a gamma-ray spectrum does not accept"
            " --use-sampledemissiontype",
            "Remove --use-sampledemissiontype",
        )

    if args.use_sampledemissiontype and args.plotvspecpol is not None:
        exit_with_error(
            "A virtual packet holds no sampled emission, thus --plotvspecpol does not accept --use-sampledemissiontype",
            "Give --plotviewingangle for a direction bin of the real packets, or remove --use-sampledemissiontype",
        )

    if args.use_sampledemissiontype and args.groupby in {"nuc", "nucmass"}:
        exit_with_error(
            f"--groupby {args.groupby} takes the nuclide of the pellet and not an emission, thus it does not accept"
            " --use-sampledemissiontype",
            "Give --groupby element, ion, or line, or remove --use-sampledemissiontype",
        )

    # most models have no sampled emission, thus the command stops before it reads the packets
    if args.use_sampledemissiontype:
        for modelfolder in get_artis_model_folders(args.modelspecpaths):
            if (reason := get_no_sampled_emission_reason(modelfolder)) is not None:
                exit_with_error(reason, NO_SAMPLED_EMISSION_HELP)

    # get_flux_contributions_from_packets makes the same test, but only after it reads the packets
    if args.showabsorption and args.groupby == "nuc":
        exit_with_error(
            "A nuclide emits a packet, but a nuclide does not absorb a packet. Thus --groupby nuc cannot group the"
            " absorption contributions",
            "Give --groupby ion or line, or remove --showabsorption",
        )

    if args.yvariable == "packetcount":
        exit_with_error(
            "An emission plot draws a flux for each contribution, and it has no count of packets",
            "Remove --yvariable packetcount, or remove --showemission and --showabsorption",
        )

    # make_emissionabsorption_plot reads neither option, thus the plot ignored them with no message
    for option, given in (("--binflux", args.binflux), ("--showfilterfunctions", args.showfilterfunctions)):
        if given:
            exit_with_error(
                f"{option} applies only to a plot of spectra, and an emission plot does not apply it",
                f"Remove {option}, or remove --showemission and --showabsorption",
            )


def check_yvariable_args(args: argparse.Namespace) -> None:
    """Stop the command when a series cannot give the quantity that --stokesparam or --yvariable names.

    Only the virtual packet spectra hold the Stokes parameters Q and U, and a reference spectrum holds
    no count of packets. Such a plot drew Stokes I, or it stopped with a missing column.
    """
    # a ratio such as Q/I selects the polarisation plot, which reads specpol_res.out. The packets give Stokes I
    # alone, and resolve_frompackets can select them, e.g. for --showemission
    if args.stokesparam != "I" and "/" not in args.stokesparam and (args.plotvspecpol is None or args.frompackets):
        exit_with_error(
            f"--stokesparam {args.stokesparam} reads the virtual packet spectra files, and the command gives no"
            " --plotvspecpol or it reads the packets",
            "Give --plotvspecpol, e.g. --plotvspecpol 0, and remove the options that need the packets",
        )

    # the plot of a ratio reads one direction bin over one time range. It did not read these options, thus it drew the
    # bin of --plotviewingangle alone, or the first time of --timedayslist alone
    if "/" in args.stokesparam:
        directionhelp = "Give one direction bin with --plotviewingangle"
        for option, given, helptext in (
            ("--average-over-phi-angle", args.average_over_phi_angle, directionhelp),
            ("--average-over-theta-angle", args.average_over_theta_angle, directionhelp),
            ("--timedayslist", args.timedayslist, "Give one time or one time range with --timedays, e.g. -t 15-20"),
        ):
            if given:
                exit_with_error(
                    f"--stokesparam {args.stokesparam} draws one direction bin over one time range, thus it does not"
                    f" accept {option}",
                    f"Remove {option}. {helptext}",
                )

    if args.yvariable == "packetcount" and len(args.modelspecpaths) < len(args.specpath):
        exit_with_error(
            "A reference spectrum holds no count of packets, thus --yvariable packetcount needs ARTIS models alone",
            "Remove the reference spectra, or give another --yvariable",
        )


def check_bin_drawing_args(args: argparse.Namespace) -> None:
    """Stop the command if an option makes the histogram or the noise band incorrect.

    --binflux combines 5 bins, and a filter calculates each value from adjacent bins. Thus the noise of one bin does
    not apply. An emission plot and a Stokes ratio, e.g. --stokesparam Q/I, draw no band and no histogram.
    """
    if args.histogram:
        for option, given in (
            ("--showemission", args.showemission),
            ("--showabsorption", args.showabsorption),
            (f"--stokesparam {args.stokesparam}", "/" in args.stokesparam),
        ):
            if given:
                exit_with_error(
                    f"--histogram applies only to the line of each ARTIS spectrum, and {option} draws a different plot",
                    f"Remove {option}, or remove --histogram",
                )
    if not args.shownoise:
        return
    filterreason = "calculates each value from adjacent bins, thus the noise of one bin is incorrect"
    conflicts = [
        (option, reason)
        for option, given, reason in (
            ("--showemission", args.showemission, "draws an emission plot, which has no noise band"),
            ("--showabsorption", args.showabsorption, "draws an emission plot, which has no noise band"),
            ("--binflux", args.binflux, "combines the bins, thus the noise of one bin is incorrect"),
            ("-filtersavgol", args.filtersavgol, filterreason),
            ("-filtermovingavg", args.filtermovingavg, filterreason),
            (
                f"--stokesparam {args.stokesparam}",
                "/" in args.stokesparam,
                "draws a ratio from specpol_res.out, which holds no packets",
            ),
        )
        if given
    ]
    if conflicts:
        option, reason = conflicts[0]
        exit_with_error(
            f"--shownoise draws the noise of each bin, and {option} {reason}", f"Remove {option}, or remove --shownoise"
        )


def sum_virtual_spectra_of_models(specpaths: Sequence[Path]) -> None:
    """Sum the virtual packet spectra of the ranks of each model, and skip each reference spectrum with a warning."""
    for specpath in specpaths:
        if path_is_reference_spectrum(specpath):
            print_warning(f"--makevspecpol skips {specpath}, because it is a reference spectrum and not a model")
            continue
        make_virtual_spectra_summed_file(specpath)


def write_spectra_of_timesteps(args: argparse.Namespace) -> None:
    """Write the spectrum of each timestep of each ARTIS model to a text file, for --output-spectra."""
    if not args.modelspecpaths:
        exit_with_error(
            "--output-spectra writes the spectra of ARTIS models, and the command gives only reference spectra",
            "Give the path of an ARTIS model",
        )
    if args.gamma:
        exit_with_error("--output-spectra writes the UVOIR spectra, and it does not read --gamma", "Remove --gamma")
    # -o names the folder of the files, and no -o keeps them in the spectra folder of the model
    outputfile = Path(args.outputfile) if args.outputfile else None
    if outputfile is not None and outputfile.suffixes and not outputfile.is_dir():
        msg = f"--output-spectra writes a folder of files, thus -o must name a folder and not {outputfile}"
        raise ValueError(msg)
    outdirectory = make_output_folder(outputfile, "writes") if outputfile is not None else None
    # a reference spectrum has no spectrum of each timestep
    if referencepaths := [path for path in args.specpath if path_is_reference_spectrum(path)]:
        print(f"--output-spectra writes the ARTIS models alone, thus it skips {', '.join(map(str, referencepaths))}")
    # --output_spectra keeps its overwrite with no prompt. The command writespectra asks first
    write_flambda_spectra_of_models(args.modelspecpaths, outdirectory, force=True)


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Plot spectra from ARTIS and reference data."""
    # the dispatcher parses the command line and gives args alone, thus the viewer then reads sys.argv
    fromdispatcher = args is not None
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    if args.interactive:
        from artistools.spectra import interactive
        from artistools.viewertools.application import run_viewer

        run_viewer(interactive, args, argsraw, kwargs, fromdispatcher=fromdispatcher)
        return

    resolve_plot_args(args)

    if args.makevspecpol:
        sum_virtual_spectra_of_models(args.specpath)
        return

    if args.averagevspecpolfiles:
        make_averaged_vspecfiles(args.specpath)
        return

    if "/" in args.stokesparam:
        plot_polarisation(args)
        return

    if args.output_spectra:
        write_spectra_of_timesteps(args)
        return

    # resolve_plot_args gives the fields of the template, thus a field of -o that the command does not give
    # stops the command before the read
    filenameout = get_plot_outputfile(args)
    fig, axes, residualaxis = make_plot_figure(args)
    tables = draw_plot(args, axes, residualaxis)
    output_data(args, tables, filenameout)

    save_figure(fig, filenameout, args=args, dpi=args.dpi)


def get_default_xunit(*, gamma: bool) -> str:
    """Return the x unit that plotspectra takes when the command gives no --xunit."""
    return "kev" if gamma else "angstrom"


def get_default_groupby(*, gamma: bool) -> str:
    """Return the --groupby that plotspectra takes for an emission plot when the command gives none."""
    return "nuc" if gamma else "ion"


def get_default_xlimits(xunit: str, *, gamma: bool) -> tuple[float, float]:
    """Return the x limits in increasing order for a command that gives no --xmin and no --xmax."""
    lambdalimits = (0.2, 0.004) if gamma else (2500.0, 19000.0)
    xmin, xmax = sorted(convert_angstroms_to_unit(value, xunit) for value in lambdalimits)
    return xmin, xmax


def resolve_plot_args(args: argparse.Namespace) -> None:
    """Apply the defaults and the time range to args, and stop the command for a bad combination of arguments."""
    if args.xunit is None:
        args.xunit = get_default_xunit(gamma=args.gamma)
    args.xunit = convert_xunit_aliases_to_canonical(args.xunit)

    defaultxmin, defaultxmax = get_default_xlimits(args.xunit, gamma=args.gamma)
    # a sort of a given limit and a default limit put the given limit on the other side, thus the plot showed a
    # different range. A pair that the user gave keeps the sort
    if args.xmin is not None and args.xmax is None and args.xmin >= defaultxmax:
        exit_with_error(
            f"--xmin {args.xmin:g} is not below the default upper limit {defaultxmax:g} {args.xunit}",
            "Give --xmax as well",
        )
    if args.xmax is not None and args.xmin is None and args.xmax <= defaultxmin:
        exit_with_error(
            f"--xmax {args.xmax:g} is not above the default lower limit {defaultxmin:g} {args.xunit}",
            "Give --xmin as well",
        )
    if args.xmin is None:
        args.xmin = defaultxmin
    if args.xmax is None:
        args.xmax = defaultxmax

    args.xmin, args.xmax = sorted([args.xmin, args.xmax])

    # -fixedionlist names each series, thus its length is the default count. A smaller -maxseriescount removes the
    # last entries
    if args.maxseriescount is None:
        args.maxseriescount = len(args.fixedionlist) if args.fixedionlist else DEFAULT_MAXSERIESCOUNT

    if args.plotvspecpol and args.plotviewingangle:
        exit_with_error(
            "--plotvspecpol selects the observers of the virtual packets, and --plotviewingangle selects the direction"
            " bins of the real packets",
            "Remove one of the two options",
        )

    # ARTIS makes the virtual packets from the r-packets. For an observer, a read draws the r-packets as gamma rays or
    # stops at an assertion, thus the check comes before the read
    if args.gamma and args.plotvspecpol is not None:
        exit_with_error(
            "ARTIS makes the virtual packets from the r-packets, thus an observer of --plotvspecpol has no gamma-ray"
            " spectrum",
            "Remove --plotvspecpol or --gamma. For a direction bin of the gamma packets, give --plotviewingangle",
        )

    # -obsspec named a reference spectrum before a positional path could name one. Nothing read that
    # list, thus the command drew the model alone and said nothing. The paths join the positional ones
    args.specpath = normalize_path_list([*makelist(args.specpath), *(args.refspecfiles or [])])

    if args.timedayslist:
        args.multispecplot = True
        args.timedays = args.timedayslist[0]

    # one time axis serves every model, thus the range resolves one time and before any plot runs. A path
    # that is not an ARTIS model gives no timesteps, and the plot loop skips it with a warning
    clamp_to_timesteps = not args.notimeclamp
    # the emission plot and the default shells read the first model, thus every reader takes the same list
    args.modelspecpaths = [path for path in args.specpath if not path_is_reference_spectrum(path)]
    modelspecpaths = args.modelspecpaths
    artispaths = get_artis_model_folders(modelspecpaths)
    codecomparisonpaths = [path for path in modelspecpaths if path_is_codecomparison(path)]
    if args.timestep is not None and args.timedays is None and not artispaths and not codecomparisonpaths:
        # a reference spectrum has no timesteps. The command plotted it before the range resolution moved to main
        print_warning(
            "--timestep names a timestep of a model, and no path is an ARTIS model or a code comparison model,"
            " thus it has no effect"
        )
    elif not args.timedayslist:
        # each panel of --timedayslist resolves its own epoch, and the code below gives the range of all the epochs
        apply_time_range_args(args, modelspecpaths, clamp_to_timesteps=clamp_to_timesteps)

    gave_a_time = any(value is not None for value in (args.timestep, args.timedays, args.timemin, args.timemax))
    # a code comparison path carries timesteps of its own, thus it resolves the range when no ARTIS
    # model does. The plot code no longer writes the range back, thus nothing else would resolve it
    timesteppaths = artispaths or codecomparisonpaths
    if gave_a_time and timesteppaths and (args.timemin is None or args.timemax is None):
        # the output file name and the time annotation need both bounds. A single -timedays names one
        # time, and a -timemin or a -timemax on its own leaves the other side open.
        # -timedayslist names one epoch for each subplot, thus the range spans the whole list. The
        # first epoch alone would give one name to two lists that share it
        # read the range of every model, because a model can end before a -timemin that a later model reaches
        timedaysvalues = args.timedayslist or [args.timedays]
        # the plot skips a model that does not hold a time, as it skips a model outside a -timemin -timemax range
        resolvedranges = [
            get_time_range(
                timesteppath,
                timestep_range_str=args.timestep,
                timemin=args.timemin,
                timemax=args.timemax,
                timedays_range_str=timedays,
                clamp_to_timesteps=clamp_to_timesteps,
            )[2:]
            for timesteppath in timesteppaths
            for timedays in timedaysvalues
            if model_covers_timedays(timesteppath, timedays, clamp_to_timesteps=clamp_to_timesteps, quiet=True)
        ]
        finiteranges = [
            (rangemin, rangemax)
            for rangemin, rangemax in resolvedranges
            if math.isfinite(rangemin) and math.isfinite(rangemax)
        ]
        # each model selects its timesteps from a bound that the user gave. The union of the clamped ranges of
        # all the models can hold a timestep of one model that this bound excludes
        if finiteranges and args.timemin is None:
            args.timemin = min(rangemin for rangemin, _ in finiteranges)
        if finiteranges and args.timemax is None:
            args.timemax = max(rangemax for _, rangemax in finiteranges)

    if args.residuals is not None and args.residualbaselineseries is None:
        args.residualbaselineseries = 0
    if args.residualbaselineseries is not None:
        check_residual_args(args)

    if args.multispecplot and not args.timedayslist:
        # every later step reads one epoch of the list for each subplot, thus an absent list gave a
        # TypeError on len(None). -timedayslist sets --multispecplot, thus the flag alone reaches here
        exit_with_error(
            "--multispecplot draws one subplot for each epoch of --timedayslist, and no such list was given",
            "Give the epochs with --timedayslist, e.g. --timedayslist 260 280 300",
        )

    if args.showtime and not args.multispecplot and (args.timemin is None or args.timemax is None):
        # the annotation writes the middle of the range, thus a missing bound gave a TypeError here.
        # A reference spectrum has no timesteps, thus no path can resolve a range for it
        exit_with_error(
            "--showtime writes the middle of the plotted time range, and no time range was given",
            "Give --timedays (e.g. -t 300 or -t 290-320), --timestep (e.g. --ts 40), or --timemin and --timemax",
        )

    # the reference spectra get black and greys, and the ARTIS models get the colours of the cycle
    args.color = resolve_series_styles(
        args,
        [path_is_reference_spectrum(filepath) for filepath in args.specpath],
        args.color,
        "label",
        "linestyle",
        "linealpha",
        "dashes",
        "linewidth",
    )

    if args.distmpc is None:
        for filepath in args.specpath:
            if path_is_reference_spectrum(filepath):
                fullfilepath = find_reference_spectrum_file(filepath)
                args.distmpc = get_file_metadata(fullfilepath).get("dist_mpc")
                if args.distmpc is not None:
                    print(f"Found distance {args.distmpc} Mpc in metadata of {filepath}")
                break
        if args.distmpc is None:
            args.distmpc = 1.0  # no reference spectra with distances, so default to 1 Mpc
    assert args.distmpc is not None
    if args.distmpc <= 0.0:
        msg = f"--distmpc gives the distance of the observer in Mpc, thus it must be above zero, not {args.distmpc}"
        raise ValueError(msg)

    if args.emissionabsorption:
        args.showemission = True
        args.showabsorption = True

    if args.groupby is not None:
        args.showemission = True

    # argparse rejects the two options together on the command line, but keyword arguments become defaults that
    # argparse does not check
    if args.use_thermalemissiontype and args.use_sampledemissiontype:
        exit_with_error(
            "--use-thermalemissiontype and --use-sampledemissiontype select two different emissions of a packet, and a"
            " plot uses only one",
            "Remove one of the two options",
        )

    resolve_velocity_ranges(args)
    resolve_shell_args(args)
    exit_if_no_emission_position(args)
    resolve_deltalogx_scale(args)
    resolve_frompackets(args)
    check_emission_plot_args(args)
    check_yvariable_args(args)
    check_bin_drawing_args(args)


def sort_and_reduce_flux_contribution_list(
    contribution_list_in: list[FluxContributionTuple],
    maxseriescount: int,
    arraylambda_angstroms: npt.NDArray[np.floating],
    fixedionlist: list[str] | None = None,
    hideother: bool = False,
    arraydeltalambda: npt.NDArray[np.floating] | None = None,
) -> list[FluxContributionTuple]:
    """Return the contributions sorted by flux, keeping at most maxseriescount and merging the rest into 'Other'.

    arraydeltalambda gives the width of each wavelength bin of the packets, and print_contribution_table reads it.
    """
    rowofname = {row.linelabel: row for row in contribution_list_in}
    # each plot gives its contributions to this function, thus this is the one warning for a missing item. The plot
    # shows only the first maxseriescount items, and the packet reader puts each item after them in "Other"
    # rank_flux_series_names keeps the first place of a repeated item, thus the list of the plot has no repeats
    drawnitems = list(dict.fromkeys(fixedionlist or []))[:maxseriescount]
    if unrecognised_items := [x for x in drawnitems if x not in rowofname]:
        print_warning(f"Did not find {len(unrecognised_items)} items in fixedionlist: {unrecognised_items}")

    keptnames, othernames = rank_flux_series_names(
        {name: row.fluxcontrib for name, row in rowofname.items()}, maxseriescount, fixedionlist
    )
    kept = [rowofname[name] for name in keptnames]
    other = [rowofname[name] for name in othernames]

    tab20_rgba = np.asarray(plt.get_cmap("tab20")(np.linspace(0, 1.0, 20)))
    rgb_candidates: list[mplt.ColorType] = [(float(r), float(g), float(b)) for r, g, b, _a in tab20_rgba]
    # the first nine glasbey colours repeat the tab10 colours that tab20 already supplies. The slice also omits the
    # tenth colour, which keeps the colour of every series that a published figure already used
    rgb_candidates.extend(glasbey_category20_nogreys[10:])

    color_list: list[mplt.ColorType] = remove_greys(rgb_candidates)

    print_contribution_table(kept, other, arraylambda_angstroms, arraydeltalambda)

    # a long -fixedionlist holds more entries than the colour list, thus the index wraps around
    contribution_list_out = [
        row._replace(color=color_list[(fixedionlist.index(row.linelabel) if fixedionlist else index) % len(color_list)])
        for index, row in enumerate(kept)
    ]

    if not fixedionlist:
        plotted_ion_list = [row.linelabel for row in kept]
        cmdarg = "'" + "' '".join(plotted_ion_list) + "'"
        print(f"  --fixedionlist {cmdarg} gives this list of series again")

    remainder_fluxcontrib = sum(row.fluxcontrib for row in other)
    remainder_flambda_emission = np.zeros_like(arraylambda_angstroms, dtype=float)
    remainder_flambda_absorption = np.zeros_like(arraylambda_angstroms, dtype=float)
    for row in other:
        remainder_flambda_emission += row.array_flambda_emission
        remainder_flambda_absorption += row.array_flambda_absorption

    if remainder_fluxcontrib > 0.0 and not hideother:
        contribution_list_out.append(
            FluxContributionTuple(
                fluxcontrib=remainder_fluxcontrib,
                linelabel="Other",
                array_flambda_emission=remainder_flambda_emission,
                array_flambda_absorption=remainder_flambda_absorption,
                color="grey",
            )
        )

    return contribution_list_out


def plot_spectrum(
    modelpath: str | Path,
    timedays: str | float,
    axis: "mplax.Axes",
    *,
    residualseries: list[ResidualSeries] | None = None,
    **plotkwargs: t.Any,
) -> "mpllines.Line2D":
    """Plot the spectrum of a code comparison model at the time closest to timedays, and return its line."""
    dfspectra, arr_timedays = read_reference_spectra(modelpath)
    timeindex = int((np.abs(arr_timedays - float(timedays))).argmin())
    timedays_found = dfspectra.columns[timeindex + 1]

    print(f"{modelpath}: requested spectrum at {timedays} days. Closest matching spectrum is at {timedays_found} days")
    assert np.isclose(arr_timedays[timeindex], float(timedays_found), rtol=0.01)  # check columns match
    if not np.isclose(float(timedays), float(timedays_found), rtol=0.1):
        exit_with_error(
            f"{modelpath} has no spectrum within 10% of {float(timedays):g} days. The nearest spectrum is at"
            f" {timedays_found} days",
            "Give a time near a spectrum of the code comparison model",
        )
    label = str(modelpath).lstrip("_") + f" {timedays_found}d"

    arr_flux = dfspectra[dfspectra.columns[timeindex + 1]] / 4 / math.pi / (megaparsec_to_cm**2)

    (specline,) = axis.plot(dfspectra["lambda"], arr_flux, label=label, **plotkwargs)
    add_residual_series(residualseries, label, specline, dfspectra["lambda"].to_numpy(), arr_flux.to_numpy())
    return specline
