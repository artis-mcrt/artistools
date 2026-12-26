"""Plot ARTIS bolometric and band light curves, colour evolution, and deposition curves."""

import argparse
import math
import typing as t
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

import matplotlib.axes as mplax
import matplotlib.figure as mplfig
import matplotlib.lines as mpllines
import matplotlib.markers as mplmarkers
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import polars as pl
from polars import selectors as cs

from artistools.constants import C_cm_per_s
from artistools.constants import day_to_s
from artistools.constants import Lsun_to_erg_per_s
from artistools.constants import Msun_to_g
from artistools.inputmodel import add_derived_cols_to_modeldata
from artistools.inputmodel import scan_modeldata
from artistools.lightcurve.core import FILTERNAME_ALIASES
from artistools.lightcurve.core import get_band_gap_times
from artistools.lightcurve.core import get_band_lightcurve
from artistools.lightcurve.core import get_colour_delta_mag
from artistools.lightcurve.core import get_filename_part
from artistools.lightcurve.core import get_filter_data
from artistools.lightcurve.core import get_katz_integral
from artistools.lightcurve.core import get_named_file_with_packets_error
from artistools.lightcurve.core import get_top_nuclides
from artistools.lightcurve.core import get_valid_range_days
from artistools.lightcurve.core import is_in_valid_range
from artistools.lightcurve.core import lum_lsun_to_mag
from artistools.lightcurve.core import path_is_reference_lightcurve
from artistools.lightcurve.core import print_band_integration_method
from artistools.lightcurve.core import read_artis_lightcurve
from artistools.lightcurve.core import read_bol_reflightcurve_data
from artistools.lightcurve.core import read_hesma_lightcurve
from artistools.lightcurve.core import read_reflightcurve_band_data
from artistools.lightcurve.core import split_at_valid_range
from artistools.lightcurve.viewingangleanalysis import generate_band_lightcurve_data_for_args
from artistools.lightcurve.viewingangleanalysis import get_band_time_range_days
from artistools.lightcurve.viewingangleanalysis import make_peak_colour_viewing_angle_plot
from artistools.lightcurve.viewingangleanalysis import parse_directionbin_args
from artistools.lightcurve.viewingangleanalysis import peakmag_risetime_declinerate_init
from artistools.lightcurve.viewingangleanalysis import plot_viewanglebrightness_at_fixed_time
from artistools.misc import addarg_axislimits
from artistools.misc import addarg_darkmode
from artistools.misc import addarg_data_output
from artistools.misc import addarg_dpi
from artistools.misc import addarg_figscale
from artistools.misc import addarg_filter
from artistools.misc import addarg_labelfontsize
from artistools.misc import addarg_legend
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_notitle
from artistools.misc import addarg_output
from artistools.misc import addarg_plotinvalidpart
from artistools.misc import addarg_residuals
from artistools.misc import addarg_seriesstyle
from artistools.misc import addarg_show
from artistools.misc import addarg_timedays
from artistools.misc import addarg_timeminmax
from artistools.misc import addarg_timestep
from artistools.misc import addarg_unsupported
from artistools.misc import addarg_verbose
from artistools.misc import addarg_viewingangle
from artistools.misc import addarg_yscale
from artistools.misc import apply_time_range_args
from artistools.misc import arggroup
from artistools.misc import color_arg
from artistools.misc import df_filter_minmax_bracketed
from artistools.misc import exit_with_error
from artistools.misc import get_dirbins
from artistools.misc import get_filterfunc
from artistools.misc import get_metadata_label
from artistools.misc import get_model_folder
from artistools.misc import get_model_logname
from artistools.misc import get_model_name
from artistools.misc import get_series_label
from artistools.misc import get_series_plotkwargs
from artistools.misc import get_standard_flag
from artistools.misc import get_vpkt_config
from artistools.misc import is_in_range
from artistools.misc import makelist
from artistools.misc import normalize_path_list
from artistools.misc import on_model_host
from artistools.misc import output_data
from artistools.misc import parse_cli_args
from artistools.misc import path_is_dir
from artistools.misc import path_is_file
from artistools.misc import positive_int_arg
from artistools.misc import print_detail
from artistools.misc import print_heading
from artistools.misc import print_theta_phi_definitions
from artistools.misc import print_warning
from artistools.misc import resolve_outputfile
from artistools.misc import scan_deposition
from artistools.misc import time_days_arg
from artistools.misc import trim_or_pad
from artistools.packets import addarg_maxpacketfiles
from artistools.paths import get_path
from artistools.plottools import add_residual_series
from artistools.plottools import AxesTree
from artistools.plottools import draw_residual_panel
from artistools.plottools import get_next_color
from artistools.plottools import get_summary_table
from artistools.plottools import get_unused_colors
from artistools.plottools import get_viewinganglecolor_for_colorbar
from artistools.plottools import invert_magnitude_yaxis
from artistools.plottools import iter_axes
from artistools.plottools import label_dirbin_series
from artistools.plottools import make_colorbar_viewingangles
from artistools.plottools import make_colorbar_viewingangles_colormap
from artistools.plottools import make_frame_figure
from artistools.plottools import make_frame_figure_with_residuals
from artistools.plottools import print_dirbin_summary
from artistools.plottools import print_series_summary
from artistools.plottools import RESIDUALROWHEIGHT
from artistools.plottools import ResidualSeries
from artistools.plottools import resolve_series_styles
from artistools.plottools import save_figure
from artistools.plottools import set_auto_yscale
from artistools.plottools import set_axis_labels
from artistools.plottools import set_axis_properties
from artistools.plottools import set_exponent_label
from artistools.plottools import set_legend
from artistools.plottools import set_plot_title
from artistools.plottools import set_prop_cycle_unusedcolors

if t.TYPE_CHECKING:
    import matplotlib.typing as mplt

type LumUnit = t.Literal["mag", "Lsun", "erg/s"]

# the particles of the energy rates in deposition.out, in the order of the legend and of the controls of the viewer
ENERGYPARTICLES: t.Final = ("gamma", "betaminus", "betaplus", "alpha", "fission")

# -deposition also takes the sum of the deposition rates of all the particles
DEPOSITIONCHOICES: t.Final = (*ENERGYPARTICLES, "total")

# the symbol of each particle in the legend
PARTICLESYMBOLS: t.Final = MappingProxyType({
    "gamma": r"\gamma",
    "betaminus": r"\beta^-",
    "betaplus": r"\beta^+",
    "alpha": r"\alpha",
    "fission": r"\mathrm{fis}",
    "total": r"\mathrm{tot}",
})

# the column of deposition.out that holds the deposition rate of each particle. ARTIS deposits the energy of a
# fission where the pellet decays, thus fission has no rate from the packet trajectories
DEPOSITIONCOLUMNS: t.Final = MappingProxyType({
    "gamma": "gammadep_Lsun",
    "betaminus": "elecdep_Lsun",
    "betaplus": "positrondep_Lsun",
    "alpha": "alphadep_Lsun",
    "fission": "spfission_dep_discrete_Lsun",
    "total": "total_dep_Lsun",
})

# the column of the Monte Carlo emission rate, which ARTIS counts at the decays of the pellets. deposition.out holds no
# such rate of the positrons. The emission rate of fission is its deposition rate, because the energy deposits at the
# decay
EMISSIONCOLUMNS: t.Final = MappingProxyType({
    "gamma": "eps_gamma_Lsun",
    "betaminus": "eps_elec_Lsun",
    "alpha": "eps_alpha_Lsun",
    "fission": "spfission_dep_discrete_Lsun",
})

# the column of the analytical emission rate, which ARTIS calculates from the decay rates of the nuclides
ANALYTICEMISSIONCOLUMNS: t.Final = MappingProxyType({
    "betaminus": "eps_elec_ana_Lsun",
    "betaplus": "eps_positron_ana_Lsun",
    "alpha": "eps_alpha_ana_Lsun",
    "fission": "eps_spfission_ana_Lsun",
})

# the argument, the columns, the line style, and the legend label of each energy rate on the light curve axis
ENERGYRATEKINDS: t.Final = (
    ("deposition", DEPOSITIONCOLUMNS, "dashed", r"$\dot{{E}}_{{dep,{}}}$"),
    ("emission", EMISSIONCOLUMNS, "dotted", r"$\dot{{E}}_{{rad,{}}}$"),
    ("analyticemission", ANALYTICEMISSIONCOLUMNS, "dashdot", r"$\dot{{E}}_{{rad,{}}}$ analytical"),
)

# the columns of the table of the energy rates and the thermalisation ratios that --print_data gives
CURVESCHEMA: t.Final = MappingProxyType({
    "quantity": pl.String,
    "unit": pl.String,
    "time_days": pl.Float64,
    "value": pl.Float64,
})

# the arguments that name the particles of the energy rates
ENERGYRATEDESTS: t.Final = ("deposition", "emission", "analyticemission", "thermalisation")

# the height of the thermalisation panel as a part of the height of the light curve frame
THERMALISATIONROWHEIGHT: t.Final = 0.6

# the arguments that fit the peak magnitudes of the light curves of each direction bin
PEAKMAGDESTS: t.Final = (
    "save_angle_averaged_peakmag_risetime_delta_m15_to_file",
    "save_viewing_angle_peakmag_risetime_delta_m15_to_file",
    "make_viewing_angle_peakmag_risetime_scatter_plot",
    "make_viewing_angle_peakmag_delta_m15_scatter_plot",
)


def get_plot_lum_unit(args: argparse.Namespace) -> LumUnit:
    """Return the luminosity unit that the command-line arguments select for the y axis.

    This is the single source of truth for the unit choice: the light curve column to plot, the conversion
    applied to reference and deposition data, and the y axis label are all derived from it.
    """
    if args.magnitude:
        return "mag"

    return "Lsun" if args.Lsun else "erg/s"


def get_plot_lum_column(lumunit: LumUnit) -> str:
    """Return the light curve dataframe column holding the luminosity in the y axis units."""
    return "mag" if lumunit == "mag" else f"luminosity_{lumunit}"


def resolve_energy_rate_args(args: argparse.Namespace) -> None:
    """Give the older flags of the energy rates the particles that they drew, and sort each list of particles.

    --plotdeposition drew the deposition rates of the gamma rays and the electrons, and the emission rate of the
    electrons. --plotalphadeposition added the three rates of the alpha particles. --plotthermalisation added the
    thermalisation ratios of the gamma rays, the electrons, and the alpha particles, with the curves of Barnes et al.
    """
    named: dict[str, set[str]] = {dest: set(getattr(args, dest, None) or ()) for dest in ENERGYRATEDESTS}
    if args.plotdeposition or args.plotalphadeposition or args.plotthermalisation:
        named["deposition"] |= {"gamma", "betaminus"}
        named["emission"].add("betaminus")
    if args.plotalphadeposition:
        for dest in ("deposition", "emission", "analyticemission"):
            named[dest].add("alpha")
    if args.plotthermalisation:
        named["thermalisation"] |= {"gamma", "betaminus", "alpha"}
        args.showbarnes = True
    for dest, particles in named.items():
        setattr(args, dest, [particle for particle in DEPOSITIONCHOICES if particle in particles])
    args.plotdeposition = args.plotalphadeposition = args.plotthermalisation = False


def shows_energy_rates(args: argparse.Namespace) -> bool:
    """Return whether the arguments ask for an energy rate of deposition.out on the light curve axis.

    The y axis label depends on the curves that a model drew, and not on the value that this function returns.
    """
    return bool(args.deposition or args.emission or args.analyticemission)


def get_thermalisation_emission_column(particle: str) -> str:
    """Return the column of the emission rate that the thermalisation ratio of the particle divides by.

    The Monte Carlo rate comes first. deposition.out holds no such rate of the positrons, thus they take the
    analytical rate.
    """
    return EMISSIONCOLUMNS.get(particle) or ANALYTICEMISSIONCOLUMNS[particle]


def convert_lum_lsun_to_plotunits(lum_lsun: npt.NDArray[np.floating], lumunit: LumUnit) -> npt.NDArray[np.floating]:
    """Convert a luminosity in solar luminosities to the y axis units: bolometric magnitude, Lsun, or erg/s."""
    if lumunit == "mag":
        return lum_lsun_to_mag(lum_lsun)

    return lum_lsun if lumunit == "Lsun" else lum_lsun * Lsun_to_erg_per_s


def convert_lum_ergs_to_plotunits(
    lum_erg_per_s: npt.NDArray[np.floating], lumunit: LumUnit
) -> npt.NDArray[np.floating]:
    """Convert a luminosity in erg/s to the y axis units: bolometric magnitude, Lsun, or erg/s."""
    if lumunit == "erg/s":
        return lum_erg_per_s

    return convert_lum_lsun_to_plotunits(lum_erg_per_s / Lsun_to_erg_per_s, lumunit)


def get_reflightcurve_yerr(
    lum_erg_per_s: npt.NDArray[np.floating],
    errminus_erg_per_s: npt.NDArray[np.floating],
    errplus_erg_per_s: npt.NDArray[np.floating],
    lumunit: LumUnit,
) -> tuple[list[npt.NDArray[np.floating]], npt.NDArray[np.bool_]]:
    """Return the [lower, upper] error bar sizes in the y axis units, and which faint sides are unbounded.

    A magnitude bar whose luminosity reaches zero has no faintest magnitude. Putting NaN there makes
    matplotlib drop the whole bar, including the finite bright half, so that side is given zero length and
    the point is flagged instead: the caller marks it with an arrow.
    """
    if lumunit != "mag":
        # the conversion is a simple scaling, so it applies to the error sizes directly
        return [
            convert_lum_ergs_to_plotunits(errminus_erg_per_s, lumunit),
            convert_lum_ergs_to_plotunits(errplus_erg_per_s, lumunit),
        ], np.zeros(len(lum_erg_per_s), dtype=np.bool_)

    # a magnitude gets smaller as the luminosity gets larger, so the error bars swap sides and become asymmetric
    mag = convert_lum_ergs_to_plotunits(lum_erg_per_s, lumunit)
    hasmag = np.isfinite(mag)
    unbounded = (errminus_erg_per_s >= lum_erg_per_s) & hasmag
    lum_faintest = np.where(unbounded, lum_erg_per_s, lum_erg_per_s - errminus_erg_per_s)

    with np.errstate(invalid="ignore"):
        yerr = [
            mag - convert_lum_ergs_to_plotunits(lum_erg_per_s + errplus_erg_per_s, lumunit),
            convert_lum_ergs_to_plotunits(lum_faintest, lumunit) - mag,
        ]

    # a non-positive luminosity has no magnitude to draw a bar around, and inf bounds make matplotlib warn
    return [np.where(hasmag, errside, 0.0) for errside in yerr], unbounded


def get_peak_summary(
    time_days: npt.ArrayLike,
    yvalues: npt.ArrayLike,
    unit: str,
    *,
    ismagnitude: bool,
    isband: bool = False,
    packetnoise: tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
    gaptimes: Sequence[float] = (),
) -> tuple[dict[str, t.Any], list[str], list[str]]:
    """Return the fields of the summary of a drawn light curve, the parts of its summary line, and its warnings.

    The peak is the largest luminosity, or the smallest magnitude, of the points in the time range. The y range of the
    figure does not change it, because a statistic of the curve must not depend on the view. The time of the peak is
    the rise time from the explosion. For a band, Δm15 is the magnitude 15 days after the peak minus the peak
    magnitude. If the peak is in the first two or the last two points, the true peak can be outside the time range.
    packetnoise gives the packet count
    and the relative noise sqrt(Σ e²) / Σ e of each point of a light curve from packets. The function makes the parts
    from the fields, thus the line agrees with the table _summary. The key of the peak value gives its unit, e.g.
    peak_luminosity_erg_per_s or peak_mag.
    """
    times = np.asarray(time_days, dtype=np.float64)
    values = np.asarray(yvalues, dtype=np.float64)
    hasvalue = np.isfinite(values) & np.isfinite(times)
    # an interpolation must not cross a time with no value. gaptimes gives the times that the series leaves out, e.g.
    # a time with no flux in a band
    alltimegaps = np.concatenate([times[np.isfinite(times) & ~np.isfinite(values)], np.asarray(gaptimes, dtype=float)])
    if not hasvalue.any():
        return {"point_count": 0}, ["no finite value"], []
    # a reference file can list its points in any order, and the interpolation of Δm15 and the test of the ends need
    # the order of the times
    order = np.argsort(times[hasvalue], kind="stable")
    times, values = times[hasvalue][order], values[hasvalue][order]
    peakindex = int(np.argmin(values) if ismagnitude else np.argmax(values))
    peakkey = "peak_mag" if ismagnitude else f"peak_luminosity_{unit.replace('/', '_per_')}"
    fields: dict[str, t.Any] = {
        "point_count": len(times),
        "time_min_days": float(times.min()),
        "time_max_days": float(times.max()),
        "peak_time_days": float(times[peakindex]),
        peakkey: float(values[peakindex]),
        "method": "brightest point in the time range" if ismagnitude else "largest point in the time range",
    }
    if packetnoise is not None:
        peakrelnoise = float(np.asarray(packetnoise[1], dtype=np.float64)[hasvalue][order][peakindex])
        if np.isfinite(peakrelnoise):
            fields |= {
                "peak_packet_count": int(np.asarray(packetnoise[0])[hasvalue][order][peakindex]),
                "peak_relnoise": peakrelnoise,
                # a magnitude of a luminosity L with the relative noise r has the noise 2.5 / ln(10) * r
                **({"peak_noise_mag": 2.5 / math.log(10) * peakrelnoise} if ismagnitude else {}),
                "noise_method": "sqrt(Σ e²) / Σ e",
            }
    deltam15gap: tuple[float, float] | None = None
    if isband:
        targettime = fields["peak_time_days"] + 15.0
        hasdeltam15 = targettime <= fields["time_max_days"]
        if hasdeltam15:
            lowertime, uppertime = times[times <= targettime].max(), times[times >= targettime].min()
            if np.any((alltimegaps > lowertime) & (alltimegaps < uppertime)):
                deltam15gap = (float(lowertime), float(uppertime))
                hasdeltam15 = False
        fields |= {
            "deltam15_mag": float(np.interp(fields["peak_time_days"] + 15.0, times, values)) - fields[peakkey]
            if hasdeltam15
            else None,
            "deltam15_method": "linear interpolation of the magnitude at the peak time + 15 d" if hasdeltam15 else None,
        }

    parts = [
        f"{fields['point_count']} points from {fields['time_min_days']:.4g} to {fields['time_max_days']:.4g} d",
        f"peak {fields[peakkey]:.4g} {unit} at {fields['peak_time_days']:.4g} d ({fields['method']})",
    ]
    warnings = []
    if "peak_relnoise" in fields:
        noisetext = f"{fields['peak_noise_mag']:.3g} mag" if ismagnitude else f"{fields['peak_relnoise']:.2%}"
        parts.append(
            f"noise of the peak point {noisetext} = {fields['noise_method']} of its {fields['peak_packet_count']}"
            " packets"
        )
        if fields["peak_relnoise"] > 0.1:
            warnings.append(
                f"the peak point has a relative Monte Carlo noise of {fields['peak_relnoise']:.0%}, thus the time and"
                " the value of the peak are uncertain"
            )
    if isband:
        if fields["deltam15_mag"] is not None:
            parts.append(f"Δm15 {fields['deltam15_mag']:.3g} mag ({fields['deltam15_method']})")
        elif deltam15gap is not None:
            parts.append(
                f"no Δm15, because the magnitude has no value between {deltam15gap[0]:.4g} and {deltam15gap[1]:.4g} d,"
                " which hold the time 15 days after the peak"
            )
        else:
            parts.append("no Δm15, because the time range ends before 15 days after the peak")
    # a curve of four points or fewer has each point in the first two or the last two, thus each peak is at an end
    if peakindex < 2 or peakindex > len(times) - 3:
        warnings.append(
            "the peak is in the first two or the last two points, thus the true peak can be outside the time range"
        )
    return fields, parts, warnings


def plot_bol_reflightcurve(
    axis: mplax.Axes,
    lightcurvefilename: str | Path,
    lumunit: LumUnit,
    color: str,
    label: str | None = None,
    residualseries: list[ResidualSeries] | None = None,
    linewidth: float | None = None,
    alpha: float | None = None,
    plottedpoints: list[pl.DataFrame] | None = None,
    timemin: float | None = None,
    timemax: float | None = None,
    summaryrows: list[dict[str, t.Any]] | None = None,
) -> str:
    """Plot an observed bolometric light curve in the y axis units, with error bars if the data file has them.

    The label of the legend comes from the file metadata if label is None, and an empty label gives no legend
    entry. Return the name of the series, which is the label or the label of the file metadata. The log, the tables,
    and the residuals take this name. plottedpoints takes the rows of the file, with the name as the model,
    "reference" as the escape type, and the plotted values. summaryrows takes the fields of the summary line. Only the
    points from timemin to timemax go into the figure, the summary, and plottedpoints.
    """
    dflightcurve, metadata = read_bol_reflightcurve_data(lightcurvefilename)
    # the points have no line between them, thus a point outside the time range has no part in the figure
    dflightcurve = dflightcurve.filter(is_in_range("time_days", timemin, timemax))
    # an empty label is a series deliberately left out of the legend, so only a missing one takes the metadata
    plotlabel = get_metadata_label(metadata, lightcurvefilename) if label is None else label
    seriesname = label or get_metadata_label(metadata, lightcurvefilename)
    lum_erg_per_s = dflightcurve["luminosity_erg/s"].to_numpy()
    time_days = dflightcurve["time_days"].to_numpy()
    yvalues = convert_lum_ergs_to_plotunits(lum_erg_per_s, lumunit)
    plotcolumn = get_plot_lum_column(lumunit)
    dfplotted = dflightcurve.select(
        pl.lit(seriesname).alias("model"),
        pl.lit(seriesname).alias("label"),
        pl.lit("reference").alias("escape_type"),
        pl.all(),
    ).with_columns(pl.Series(plotcolumn, yvalues, dtype=pl.Float64))

    residual_yerr = None
    errorbar_kwargs = None
    unbounded = None
    if {"luminosity_errminus_erg/s", "luminosity_errplus_erg/s"}.issubset(dflightcurve.columns):
        yerr, unbounded = get_reflightcurve_yerr(
            lum_erg_per_s,
            dflightcurve["luminosity_errminus_erg/s"].to_numpy(),
            dflightcurve["luminosity_errplus_erg/s"].to_numpy(),
            lumunit,
        )
        # the bars are in the unit of the y axis, and a magnitude bar has its sides in the other order
        dfplotted = dfplotted.with_columns(
            pl.Series(f"{plotcolumn}_errlower", np.asarray(yerr[0], dtype=np.float64)),
            pl.Series(f"{plotcolumn}_errupper", np.asarray(yerr[1], dtype=np.float64)),
            pl.Series("faint_side_unbounded", np.asarray(unbounded, dtype=bool)),
        )
        # the error bars are the only lines of this series, thus -linewidth sets their width
        errorbars = axis.errorbar(
            time_days,
            yvalues,
            yerr=yerr,
            fmt="o",
            capsize=3,
            label=plotlabel,
            color=color,
            elinewidth=linewidth,
            alpha=alpha,
            capthick=linewidth,
        )
        refline = errorbars.lines[0]
        residual_yerr = np.asarray(yerr, dtype=np.float64)
        errorbar_kwargs = {"color": color, "capsize": 3, "elinewidth": linewidth, "capthick": linewidth, "alpha": alpha}
        refartists = errorbars.get_children()
        if unbounded.any():
            # matplotlib draws only one side of a bar it is told is a limit, so the open faint side is a
            # second, zero-length bar whose arrow head sits on the point the bar above already reaches
            limitbars = axis.errorbar(
                time_days[unbounded],
                yvalues[unbounded],
                yerr=np.zeros(int(unbounded.sum())),
                lolims=True,
                fmt="none",
                color=color,
                alpha=alpha,
            )
            # matplotlib picks the direction of the arrow from the orientation of the axis as it is now, and
            # a magnitude axis is inverted only after every series is drawn, so point it at the faint side.
            # The cast is for the marker constant, which matplotlib types as an int that its own setter rejects
            caretdown = t.cast("t.Literal[11]", mplmarkers.CARETDOWNBASE)
            for capline in limitbars.lines[1]:
                capline.set_marker(caretdown)
            refartists += limitbars.get_children()
    else:
        (refline,) = axis.plot(
            time_days, yvalues, marker="o", linestyle="None", label=plotlabel, color=color, alpha=alpha
        )
        refartists = [refline]
    if plottedpoints is not None:
        plottedpoints.append(dfplotted)
    summaryfields, summaryparts, summarywarnings = get_peak_summary(
        time_days, yvalues, lumunit, ismagnitude=lumunit == "mag"
    )
    print_heading(seriesname)
    print_series_summary(seriesname, summaryparts, summarywarnings, fields=summaryfields, summaryrows=summaryrows)

    # a marker and a line have different default zorders. With an equal zorder, matplotlib draws
    # the series in the order of the command line
    for artist in refartists:
        artist.set_zorder(mpllines.Line2D.zorder)

    if residualseries is not None:
        residualseries.append(
            ResidualSeries(
                seriesname,
                np.asarray(time_days, dtype=np.float64),
                np.asarray(yvalues, dtype=np.float64),
                color,
                line=refline,
                yerr=residual_yerr,
                errorbar_kwargs=errorbar_kwargs,
                unbounded=unbounded,
            )
        )

    return seriesname


@on_model_host
def get_model_mass_and_kinetic_energy(modelpath: Path) -> tuple[float, float]:
    """Return the mass [g] and the kinetic energy [erg] of the ejecta. The host of a remote model reads the model."""
    dfmodel, modelmeta = scan_modeldata(modelpath)
    dfmodel = add_derived_cols_to_modeldata(dfmodel, modelmeta=modelmeta)

    # one collect for both sums: scan_modeldata returns a plan, so a second one reads the model again
    model_mass_grams, ejecta_ke_erg = dfmodel.select(pl.sum("mass_g"), pl.sum("kinetic_en_erg")).collect().row(0)
    return float(model_mass_grams), float(ejecta_ke_erg)


def plot_energy_rates(
    axis: mplax.Axes,
    thermaxis: mplax.Axes | None,
    modelpath: str | Path,
    modelname: str,
    args: argparse.Namespace,
    linewidth: float | str | None = None,
    *,
    residualseries: list[ResidualSeries] | None = None,
) -> tuple[bool, pl.DataFrame]:
    """Plot the energy rates of deposition.out that args names, and return whether a curve is on axis, and the data.

    The data has one row for each point of each curve, with the columns quantity, unit, time_days, and value.

    axis takes the deposition rates and the emission rates. thermaxis takes the thermalisation ratios with the curves
    of Barnes, Kasen, Wu & Martínez-Pinedo (2016, ApJ, 829, 110, doi:10.3847/0004-637X/829/2/110). Each particle takes
    one colour, and each kind of rate takes one line style. Every curve appends its own suffix to modelname, thus the
    line width is the only style that the caller sets.
    """
    lumunit = get_plot_lum_unit(args)
    # a hidden point sets the y range too, thus the curves keep only one point beyond each end, as the light curves do
    depdata = df_filter_minmax_bracketed(
        scan_deposition(modelpath), colname="tmid_days", minval=args.timemin, maxval=args.timemax
    ).collect()
    modellogname = get_model_logname(modelpath)

    get_next_color(axis)  # skip a colour, thus the energy rates have a different colour from the light curve
    # a colour for each particle that the plot names, thus a particle that no argument names takes no colour
    named = {*args.deposition, *args.emission, *args.analyticemission, *args.thermalisation}
    particlecolours = {particle: get_next_color(axis) for particle in DEPOSITIONCHOICES if particle in named}
    if "fission" in named:
        print_detail(
            "ARTIS deposits the energy of each fission where its pellet decays, thus the deposition rate and the"
            " emission rate of fission are one column of deposition.out"
        )

    drewrate = False
    dfcurves: list[pl.DataFrame] = []
    for particle, colour in particlecolours.items():
        for dest, columns, linestyle, labelformat in ENERGYRATEKINDS:
            if particle not in getattr(args, dest):
                continue
            if (column := columns[particle]) not in depdata.columns:
                # an older deposition.out has only the gamma columns, and a model with no fission has no fission column
                print_warning(f"{modellogname} gives no {column} in deposition.out, thus the plot has no such curve")
                continue
            yvalues = convert_lum_lsun_to_plotunits(depdata[column].to_numpy(), lumunit)
            label = f"{modelname} {labelformat.format(PARTICLESYMBOLS[particle])}"
            (rateline,) = axis.plot(
                depdata["tmid_days"], yvalues, linewidth=linewidth, label=label, linestyle=linestyle, color=colour
            )
            add_residual_series(residualseries, label, rateline, depdata["tmid_days"].to_numpy(), yvalues)
            dfcurves.append(get_curve_table(column, lumunit, depdata["tmid_days"], yvalues))
            drewrate = True

    if args.thermalisation:
        assert thermaxis is not None
        dfcurves.extend(plot_thermalisation(thermaxis, depdata, modelpath, modelname, args, particlecolours, linewidth))

    return drewrate, pl.concat(dfcurves) if dfcurves else pl.DataFrame(schema=CURVESCHEMA)


def get_table_in_time_range(dftables: Sequence[pl.DataFrame], args: argparse.Namespace) -> pl.DataFrame:
    """Return the rows of the plotted tables from --timemin to --timemax, for --print-data and --write-data.

    A light curve keeps the nearest point outside each end for its line, and the table leaves that point out. The
    tables of a figure can have different columns, e.g. the error bars of a reference file.
    """
    dftables = [dftable for dftable in dftables if not dftable.is_empty()]
    if not dftables:
        return pl.DataFrame()
    return pl.concat(dftables, how="diagonal_relaxed").filter(is_in_range("time_days", args.timemin, args.timemax))


def get_magnitude_table(
    model: str,
    modelpath: str | None,
    label: str,
    dirbin: int | None,
    name: tuple[str, str],
    time_days: t.Any,
    magnitudes: t.Any,
) -> pl.DataFrame:
    """Return the points of one curve of a band plot or a colour plot, e.g. name ("band", "B") or ("colour", "B-V").

    A curve with no point gives an empty frame, and a reference curve has no model path and no direction bin, thus
    the schema gives the types of the columns. Two models can have one name, thus the model path identifies the model.
    """
    namecolumn, namevalue = name
    valuecolumn = "magnitude" if namecolumn == "band" else "colour_mag"
    return pl.DataFrame(
        {
            "model": model,
            "modelpath": modelpath,
            "label": label,
            "dirbin": dirbin,
            namecolumn: namevalue,
            "time_days": np.asarray(time_days, dtype=np.float64),
            valuecolumn: np.asarray(magnitudes, dtype=np.float64),
        },
        schema={
            "model": pl.String,
            "modelpath": pl.String,
            "label": pl.String,
            "dirbin": pl.Int64,
            namecolumn: pl.String,
            "time_days": pl.Float64,
            valuecolumn: pl.Float64,
        },
    )


def get_curve_table(
    quantity: str,
    unit: str,
    time_days: pl.Series | list[float],
    values: pl.Series | npt.NDArray[np.floating] | list[float],
) -> pl.DataFrame:
    """Return the points of one plotted curve in the form of the energy rate table."""
    return pl.DataFrame(
        {"quantity": quantity, "unit": unit, "time_days": time_days, "value": values}, schema=CURVESCHEMA
    )


def plot_thermalisation(
    thermaxis: mplax.Axes,
    depdata: pl.DataFrame,
    modelpath: str | Path,
    modelname: str,
    args: argparse.Namespace,
    particlecolours: dict[str, str],
    linewidth: float | str | None,
) -> list[pl.DataFrame]:
    """Plot the deposition rate over the emission rate of each particle of --thermalisation, and return the curves.

    --showbarnes adds the curves of Barnes et al. (2016, ApJ, 829, 110) for the gamma rays, the electrons, and the alpha
    particles.
    """
    dfcurves: list[pl.DataFrame] = []
    if "betaplus" in args.thermalisation:
        print_detail(
            "The thermalisation ratio of the positrons divides by the analytical emission rate, because"
            " deposition.out holds no Monte Carlo emission rate of the positrons"
        )
    for particle in args.thermalisation:
        depcolumn, emissioncolumn = DEPOSITIONCOLUMNS[particle], get_thermalisation_emission_column(particle)
        if missing := [
            column for column in dict.fromkeys((depcolumn, emissioncolumn)) if column not in depdata.columns
        ]:
            print_warning(
                f"{get_model_logname(modelpath)} gives no {' and no '.join(missing)} in deposition.out, thus the"
                f" plot has no thermalisation ratio of {particle}"
            )
            continue
        symbol = PARTICLESYMBOLS[particle]
        ratios = depdata[depcolumn] / depdata[emissioncolumn]
        dfcurves.append(get_curve_table(f"{depcolumn}/{emissioncolumn}", "ratio", depdata["tmid_days"], ratios))
        thermaxis.plot(
            depdata["tmid_days"],
            ratios,
            linewidth=linewidth,
            label=rf"{modelname} $\left(\dot{{E}}_{{dep,{symbol}}} \middle/ \dot{{E}}_{{rad,{symbol}}}\right)$",
            linestyle="solid",
            color=particlecolours[particle],
        )

    # the curves of Barnes et al. (2016, ApJ, 829, 110) describe the gamma rays, the electrons, and the alpha particles
    barnesparticles = [particle for particle in ("gamma", "betaminus", "alpha") if particle in args.thermalisation]
    if not (args.showbarnes and barnesparticles):
        return dfcurves

    model_mass_grams, ejecta_ke_erg = get_model_mass_and_kinetic_energy(Path(modelpath))
    print(f"  Model mass: {model_mass_grams / Msun_to_g:.3f} Msun")
    print(f"  Ejecta kinetic energy: {ejecta_ke_erg / 1e7:.2e} [J] = {ejecta_ke_erg:.2e} [erg]")

    # velocity derived from ejecta kinetic energy to match Barnes et al. (2016) Section 2.1
    ejecta_v = np.sqrt(2 * ejecta_ke_erg / model_mass_grams)
    print(f"  Barnes average ejecta velocity: {ejecta_v / C_cm_per_s:.2f}c")
    m5 = model_mass_grams / (5e-3 * Msun_to_g)  # M / (5e-3 Msun)
    v2 = ejecta_v / (0.2 * C_cm_per_s)  # ejecta_v / (0.2c)
    tmids = depdata["tmid_days"].to_list()

    def barnes_f_charged(t_ineff: float) -> list[float]:
        """Return the Barnes et al (2016) equation 32 thermalisation efficiency of a charged particle."""
        return [math.log(1 + 2 * (t / t_ineff) ** 2) / (2 * (t / t_ineff) ** 2) for t in tmids]

    # Barnes et al (2016) scaling form from equation 17, with fiducial t_ineff_gamma of 1.4 days
    t_ineff_gamma = 1.4 * np.sqrt(m5) / v2
    e0_beta_mev = 0.5
    # Barnes et al (2016) equation 20
    t_ineff_beta = 7.4 * (e0_beta_mev / 0.5) ** -0.5 * m5**0.5 * (v2 ** (-3.0 / 2))
    e0_alpha_mev = 6.0
    # Barnes et al (2016) equation 25 times equation 16 for t_peak
    t_ineff_alpha = 4.3 * 1.8 * (e0_alpha_mev / 6.0) ** -0.5 * m5**0.5 * (v2 ** (-3.0 / 2))

    barnes_curves = {
        # Barnes et al (2016) equation 33 for the gamma rays, equation 32 for the charged particles
        "gamma": ([1 - math.exp(-((t / t_ineff_gamma) ** -2)) for t in tmids], r"\gamma"),
        "betaminus": (barnes_f_charged(t_ineff_beta), r"\beta"),
        "alpha": (barnes_f_charged(t_ineff_alpha), r"\alpha"),
    }
    for particle in barnesparticles:
        barnes_f, symbol = barnes_curves[particle]
        dfcurves.append(get_curve_table(f"Barnes2016_f_{particle}", "ratio", tmids, barnes_f))
        thermaxis.plot(
            tmids,
            barnes_f,
            linewidth=linewidth,
            label=rf"Barnes+2016 $f_{symbol}$",
            linestyle="dashed",
            color=particlecolours[particle],
        )
    return dfcurves


def get_time_range_days(dflightcurve: pl.DataFrame) -> tuple[float | None, float | None]:
    """Return the first and the last time of a light curve in days, or None for a light curve with no rows."""
    tmin, tmax = dflightcurve.select(pl.col("time_days").min(), pl.col("time_days").max().alias("time_days_max")).row(0)
    return tmin, tmax


def plot_artis_lightcurve(
    modelpath: str | Path,
    axis: mplax.Axes,
    linelabel: str | None = None,
    escape_type: str = "TYPE_RPKT",
    *,
    args: argparse.Namespace,
    pellet_nucname: str | None = None,
    residualseries: list[ResidualSeries] | None = None,
    summaryrows: list[dict[str, t.Any]] | None = None,
    **plotkwargs: t.Any,
) -> dict[int, pl.DataFrame] | None:
    """Plot one model's bolometric light curve, and return the plotted data per direction bin.

    summaryrows takes the fields of the summary line of each direction bin. read_artis_lightcurve reads the light
    curves, and draw_artis_lightcurve draws them.
    """
    if escape_type not in {"TYPE_RPKT", "TYPE_GAMMA"}:
        msg = f"Unknown escape type {escape_type}"
        raise ValueError(msg)

    # a model path can name the file of the light curve, e.g. light_curve.out
    inputpath = Path(modelpath)
    modelpath = get_model_folder(inputpath)
    lcfilename = inputpath.name if modelpath != inputpath else None

    if not path_is_dir(modelpath):
        print_warning(f"Skipping because {modelpath} does not exist")
        return None

    linelabel_is_custom = linelabel is not None
    assert "label" not in plotkwargs, "label is already set in plotkwargs"
    # an empty label hides the series in the legend, thus only a label that the user did not give takes the name
    if linelabel is None:
        linelabel = get_model_name(modelpath)
    assert linelabel is not None
    if escape_type == "TYPE_GAMMA" and linelabel:
        linelabel += r" $\gamma$"
    if pellet_nucname is not None:
        # the model name and the gamma marker stay, because a second model or --gamma gives the same nuclide again
        linelabel = f"{linelabel} {pellet_nucname}" if linelabel else pellet_nucname

    # an empty -label gives the series no legend entry, and the log still names its model
    print_heading(linelabel or get_model_name(modelpath))
    print_detail(f"modelpath: {modelpath.resolve().parts[-1]}")

    # resolve the direction bins first, because "-plotviewingangle -2" expands to every bin. The
    # packet-derived data must hold the same bin keys that the plot loop reads.
    dirbins, angle_definition = parse_directionbin_args(modelpath, args)

    if args.plotvspecpol is not None and path_is_file(modelpath / "vpkt.txt"):
        lambdaranges = get_vpkt_config(modelpath)["custom_lambda_ranges"]
        rangestext = (
            " and ".join(f"{lambdamin:g} to {lambdamax:g} Å" for lambdamin, lambdamax in lambdaranges)
            or "the wavelength range of the ARTIS build, because vpkt.txt gives no range"
        )
        print_detail(f"The virtual packets give no bolometric luminosity. They hold only {rangestext}")

    lcdataframes = read_artis_lightcurve(
        modelpath,
        dirbins,
        lcfilename=lcfilename,
        escape_type=escape_type,
        frompackets=args.frompackets,
        maxpacketfiles=args.maxpacketfiles,
        average_over_phi=args.average_over_phi_angle,
        average_over_theta=args.average_over_theta_angle,
        vpkt_observers=args.plotvspecpol is not None,
        pellet_nucname=pellet_nucname,
        use_pellet_decay_time=args.use_pellet_decay_time,
        timemin=args.timemin,
        timemax=args.timemax,
    )
    if lcdataframes is None:
        return None

    return draw_artis_lightcurve(
        axis,
        modelpath,
        lcdataframes,
        angle_definition,
        args,
        linelabel=linelabel,
        linelabel_is_custom=linelabel_is_custom,
        pellet_nucname=pellet_nucname,
        residualseries=residualseries,
        summaryrows=summaryrows,
        plotkwargs=plotkwargs,
    )


def draw_artis_lightcurve(
    axis: mplax.Axes,
    modelpath: Path,
    lcdataframes: Mapping[int, pl.DataFrame],
    angle_definition: Mapping[int, str],
    args: argparse.Namespace,
    *,
    linelabel: str,
    linelabel_is_custom: bool,
    pellet_nucname: str | None,
    residualseries: list[ResidualSeries] | None,
    summaryrows: list[dict[str, t.Any]] | None,
    plotkwargs: dict[str, t.Any],
) -> dict[int, pl.DataFrame]:
    """Draw the light curve of each direction bin of one model, and return the plotted data of each bin.

    A line shows the valid range of the arrival times. -plotinvalidpart also draws the rest with transparency.
    """
    dirbins = list(lcdataframes)
    lumunit = get_plot_lum_unit(args)
    ycolumn = get_plot_lum_column(lumunit)

    scaledmap = make_colorbar_viewingangles_colormap()

    lctimemin, lctimemax = get_time_range_days(lcdataframes[dirbins[0]])
    assert isinstance(lctimemin, float)
    assert isinstance(lctimemax, float)

    print_detail(f"Range of the light curve: {lctimemin:.2f} to {lctimemax:.2f} days")
    validrange_start_days, validrange_end_days = get_valid_range_days(modelpath)

    if any(dirbin != -1 for dirbin in dirbins):
        print_theta_phi_definitions()

    filterfunc = get_filterfunc(args)
    plotteddataframes: dict[int, pl.DataFrame] = {}
    for dirbin in dirbins:
        lcdata = lcdataframes[dirbin]
        print_dirbin_summary(dirbin, angle_definition[dirbin], lcdata)

        if filterfunc is not None:
            lcdata = lcdata.with_columns(
                (cs.starts_with("luminosity_") | cs.by_name("mag")).map_batches(
                    filterfunc, return_dtype=pl.self_dtype()
                )
            )

        label_with_tags: str | None = linelabel
        if dirbin != -1:
            if args.colorbarcostheta or args.colorbarphi:
                # the bins of a colour bar overlap, thus they are partly transparent unless -linealpha gives a value
                plotkwargs.setdefault("alpha", 0.75)
                # the colour bar names the direction bin, thus the legend needs no entry for it. The
                # user gives -label to name the model, thus only the first bin keeps that label
                label_with_tags = linelabel if linelabel_is_custom and dirbin == dirbins[0] else None
                # Update plotkwargs with viewing angle colour
                plotkwargs, _ = get_viewinganglecolor_for_colorbar(dirbin, scaledmap, plotkwargs, args)
                if args.average_over_phi_angle:
                    # a curve that averages over phi holds one whole cos(theta) bin, thus draw it above the rest
                    plotkwargs["zorder"] = 10
            else:
                label_with_tags = label_dirbin_series(
                    dirbin, dirbins, angle_definition, linelabel, linelabel_is_custom, plotkwargs
                )
                if args.nomodelname and not linelabel_is_custom:
                    # the label keeps the mark of the gamma rays and the name of the nuclide
                    label_with_tags = (label_with_tags or "").removeprefix(get_model_name(modelpath)).lstrip()

        if pellet_nucname is not None:
            plotkwargs["color"] = None

        lcdata_tmin, lcdata_tmax = get_time_range_days(lcdata)
        katz_integral, katzomitted_days = get_katz_integral(lcdata["time_days"], lcdata["luminosity_erg/s"])
        omittedtext = f", leaving out {katzomitted_days:.3g} days with no luminosity" if katzomitted_days else ""
        print_detail(
            f"Katz integral L t dt ({lcdata_tmin:.2f} to {lcdata_tmax:.2f} days, trapezoid rule{omittedtext}):"
            f" {katz_integral:.3e} [erg s]"
        )
        # show the parts of the light curve that are outside the valid arrival range as partially transparent
        lcdata_before_valid, lcdata_valid, lcdata_after_valid = split_at_valid_range(
            lcdata, validrange_start_days, validrange_end_days
        )

        # the line of the luminosity shows only the valid range, and -plotinvalidpart and --plotcmf show each row.
        # Thus the table keeps each row only with these options, and a column names the rows of the line
        cmfcolumn = ycolumn.replace("luminosity_", "luminosity_cmf_")
        showseachrow = args.plotinvalidpart or (args.plotcmf and cmfcolumn in lcdata.columns)
        # a direction bin of a colour bar has no legend entry, thus its name holds the number of the bin
        summaryname = label_with_tags or f"{linelabel or get_model_name(modelpath)} direction bin {dirbin}"
        dfplotted = lcdata.with_columns(
            label=pl.lit(summaryname), in_valid_range=is_in_valid_range(validrange_start_days, validrange_end_days)
        )
        plotteddataframes[dirbin] = dfplotted if showseachrow else dfplotted.filter(pl.col("in_valid_range"))

        if args.plotinvalidpart:
            plotkwargs_invalidrange = plotkwargs.copy()
            plotkwargs_invalidrange.update({"label": None, "alpha": 0.5})
            axis.plot(lcdata_before_valid["time_days"], lcdata_before_valid[ycolumn], **plotkwargs_invalidrange)
            axis.plot(lcdata_after_valid["time_days"], lcdata_after_valid[ycolumn], **plotkwargs_invalidrange)
        elif lcdata_valid.is_empty():
            print_warning("No data points in valid range")

        energy_released = abs(
            np.trapezoid(
                np.nan_to_num(lcdata_valid["luminosity_erg/s"], nan=0.0), x=lcdata_valid["time_days"] * day_to_s
            )
        )

        lcdata_valid_tmin, lcdata_valid_tmax = get_time_range_days(lcdata_valid)
        if lcdata_valid_tmin is not None and lcdata_valid_tmax is not None:
            print_detail(
                f"Integrated luminosity ({lcdata_valid_tmin:.2f} to {lcdata_valid_tmax:.2f} days):"
                f" {energy_released:.3e} [erg]"
            )

        (modelline,) = axis.plot(
            lcdata_valid["time_days"], lcdata_valid[ycolumn], label=label_with_tags, gid=summaryname, **plotkwargs
        )
        # the frame keeps the nearest point outside each end of -timemin and -timemax, and the axis does not show it
        lcdata_inrange = lcdata_valid.filter(is_in_range("time_days", args.timemin, args.timemax))
        # the relative noise of the timestep is the noise of the observer-frame luminosity and not of the comoving frame
        haspacketnoise = {"packetcount", "relnoise"}.issubset(lcdata_inrange.columns) and "cmf" not in ycolumn
        # a filter combines the packets of neighbouring timesteps, thus the noise of one timestep is not its noise
        isfiltered = filterfunc is not None
        summaryfields, summaryparts, summarywarnings = get_peak_summary(
            lcdata_inrange["time_days"],
            lcdata_inrange[ycolumn],
            lumunit,
            ismagnitude=lumunit == "mag",
            packetnoise=(lcdata_inrange["packetcount"], lcdata_inrange["relnoise"])
            if haspacketnoise and not isfiltered
            else None,
        )
        if haspacketnoise and isfiltered:
            summaryparts.append("no noise estimate, because the filter combines the packets of neighbouring timesteps")
        # a magnitude has no comoving-frame column, and its maximum is the faintest point
        if ycolumn.startswith("luminosity_") and cmfcolumn in lcdata.columns and lcdata.height > 4:
            # the observer-frame luminosity falls at the end, thus only the comoving frame shows a rise at the end
            cmfpeakindex = lcdata[cmfcolumn].fill_nan(None).arg_max() or 0
            if cmfpeakindex > lcdata.height - 3:
                summarywarnings.append(
                    "the comoving-frame luminosity has its maximum at the end, thus the true peak can be after the"
                    " time range"
                )
        print_series_summary(summaryname, summaryparts, summarywarnings, fields=summaryfields, summaryrows=summaryrows)
        add_residual_series(
            residualseries,
            label_with_tags or f"direction bin {dirbin}",
            modelline,
            lcdata_valid["time_days"].to_numpy(),
            lcdata_valid[ycolumn].to_numpy(),
        )
        if args.plotcmf and cmfcolumn not in lcdata.columns:
            print_warning(
                f"The light curve of {linelabel} has no comoving frame luminosity, thus --plotcmf draws no curve"
            )
        elif args.plotcmf:
            # a copy, because the next direction bin keeps the rest-frame style and the -linewidth value
            plotkwargs_cmf: dict[str, t.Any] = plotkwargs | {"linewidth": 1, "linestyle": "dashed"}
            # a colour bar leaves the series with no label, thus there is no label to mark as comoving frame
            label_cmf = (
                f"{label_with_tags} (cmf)"
                if label_with_tags is not None and not linelabel_is_custom
                else label_with_tags
            )
            (cmfline,) = axis.plot(lcdata["time_days"], lcdata[cmfcolumn], label=label_cmf, **plotkwargs_cmf)
            add_residual_series(
                residualseries,
                label_cmf or f"direction bin {dirbin} (cmf)",
                cmfline,
                lcdata["time_days"].to_numpy(),
                lcdata[cmfcolumn].to_numpy(),
            )

    return plotteddataframes


def get_top_nuclides_packets_text(
    escape_type: str, timemindays: float | None, timemaxdays: float | None, *, use_pellet_decay_time: bool
) -> str:
    """Return the text that names the packets whose energy --topnucs sums, with the type of time and the time range."""
    timename = "a pellet decay time" if use_pellet_decay_time else "an arrival time"
    if timemindays is None and timemaxdays is None:
        return f"all the escaped {escape_type} packets"
    if timemaxdays is None:
        return f"the escaped {escape_type} packets with {timename} of {timemindays} d or later"
    if timemindays is None:
        return f"the escaped {escape_type} packets with {timename} of {timemaxdays} d or earlier"
    return f"the escaped {escape_type} packets with {timename} from {timemindays} d to {timemaxdays} d"


def make_plot_figure(
    args: argparse.Namespace, *, fig: mplfig.Figure | None = None
) -> tuple[mplfig.Figure, mplax.Axes, mplax.Axes | None, mplax.Axes | None]:
    """Return the figure, the axis of the light curves, the thermalisation panel, and the residual panel.

    The residual panel comes with --residual, and the thermalisation panel at the bottom comes with --thermalisation.
    If the caller gives an empty figure as fig, the function adds the frames to it, e.g. the figure of the viewer.
    """
    rowheights = [
        1.0,
        *([RESIDUALROWHEIGHT] if args.residualbaselineseries is not None else []),
        *([THERMALISATIONROWHEIGHT] if args.thermalisation else []),
    ]
    # each frame holds a size in inches, thus a grid of panels in a paper takes one room for each
    fig, axesgrid = make_frame_figure(args, rows=len(rowheights), sharex=True, rowheights=rowheights, fig=fig)
    axis, *panels = axesgrid[:, 0]
    residualaxis = panels.pop(0) if args.residualbaselineseries is not None else None
    thermaxis = panels.pop(0) if args.thermalisation else None
    return fig, axis, thermaxis, residualaxis


def draw_plot(
    args: argparse.Namespace,
    axis: mplax.Axes,
    thermaxis: mplax.Axes | None,
    residualaxis: mplax.Axes | None,
    residualstarts: list[int] | None = None,
) -> dict[str, pl.DataFrame]:
    """Draw the light curves and the energy rates that args selects, and return the tables of the plotted data.

    The light curves come from light_curve.out, gamma_light_curve.out, light_curve_res.out, or the packets files. The
    axes must be empty. This function writes no file, thus the viewer can call it again for each change of a control.

    The keys of the tables are the ends of the names of the data files, see output_data. The table of the light curves
    has one row for each time of each model, escape type, and direction bin. It holds the values after --filtersavgol
    or --filtermovingavg. The table of the energy rates holds the curves of deposition.out and of the thermalisation
    panel. The statistics of the residuals are empty without a residual panel. The table _summary gives the fields of
    the summary line of each drawn light curve, see get_peak_summary.

    residualstarts takes the index of the first residual series of each path, then the count for all the paths.
    """
    modelpaths = args.modelpath
    showuvoir, showgamma = args.rpkt, args.gamma
    lumunit = get_plot_lum_unit(args)
    residualseries: list[ResidualSeries] | None = [] if residualaxis is not None else None
    axis.margins(x=0.0)
    if thermaxis is not None:
        # the panel shares the time axis, and its default margin widened the time range of both frames
        thermaxis.margins(x=0.0)
        thermaxis.set_ylabel("Thermalisation ratio")

    set_prop_cycle_unusedcolors([axis], [*args.color, *args.refspeccolors])

    if args.frompackets:
        # check each model path first, because the loop reads the packets files of a model before the next check
        for modelpath in modelpaths:
            if not path_is_reference_lightcurve(modelpath) and get_model_folder(modelpath) != Path(modelpath):
                raise get_named_file_with_packets_error(
                    Path(modelpath).name, "--topnucs" if args.topnucs > 0 else "--frompackets"
                )

    plottedsomething = False
    plotteddeposition = False
    dflightcurves: list[pl.DataFrame] = []
    dfenergyrates: list[pl.DataFrame] = []
    summaryrows: list[dict[str, t.Any]] = []
    firstseriesname: str | None = None
    for lcindex, modelpath in enumerate(modelpaths):
        if residualstarts is not None:
            residualstarts.append(len(residualseries or []))
        if path_is_reference_lightcurve(modelpath):
            bolreflightcurve = Path(modelpath)

            lightcurvelabel = plot_bol_reflightcurve(
                axis,
                bolreflightcurve,
                lumunit,
                color=args.color[lcindex],
                label=args.label[lcindex],
                residualseries=residualseries,
                linewidth=args.linewidth[lcindex] or None,
                alpha=args.linealpha[lcindex],
                plottedpoints=dflightcurves,
                timemin=args.timemin,
                timemax=args.timemax,
                summaryrows=summaryrows,
            )
            firstseriesname = firstseriesname or lightcurvelabel
            plottedsomething = True

        else:
            plottedthismodel = False
            escape_types: list[str] = ["TYPE_RPKT"] if showuvoir else []
            if showgamma:
                escape_types.append("TYPE_GAMMA")

            topnucs = args.topnucs
            for escape_type in escape_types:
                pellet_nucnames: list[str | None] = [None]
                if topnucs > 0:
                    try:
                        top_nuclides = get_top_nuclides(
                            Path(modelpath),
                            escape_type,
                            topnucs,
                            args.maxpacketfiles,
                            args.timemin,
                            args.timemax,
                            use_pellet_decay_time=args.use_pellet_decay_time,
                        )
                        packetstext = get_top_nuclides_packets_text(
                            escape_type, args.timemin, args.timemax, use_pellet_decay_time=args.use_pellet_decay_time
                        )
                        print(f"Top nuclides by the energy sum of {packetstext}: {top_nuclides['nucname'].to_list()}")
                        pellet_nucnames.extend(top_nuclides["nucname"])
                    except FileNotFoundError as exc:
                        # --topnucs reads nuclides.out and the packets files, and the error names the missing file
                        print_warning(
                            f"The plot shows no light curves of the top nuclides, because a file is missing. {exc}"
                        )

                for pellet_nucname in pellet_nucnames:
                    seriesplotkwargs = get_series_plotkwargs(args, lcindex)
                    linelabel = seriesplotkwargs.pop("label", None)
                    if escape_type != "TYPE_RPKT" and len(escape_types) > 1:
                        # the gamma curve of a model with both curves takes the colour of the model and a dotted line
                        seriesplotkwargs["linestyle"] = ":"
                    lcdataframes = plot_artis_lightcurve(
                        modelpath=modelpath,
                        axis=axis,
                        escape_type=escape_type,
                        args=args,
                        pellet_nucname=pellet_nucname,
                        linelabel=linelabel,
                        residualseries=residualseries,
                        summaryrows=summaryrows,
                        **seriesplotkwargs,
                    )
                    plottedthismodel = plottedthismodel or (lcdataframes is not None)
                    # two models can have one name, thus the path names the model of each row
                    dflightcurves.extend(
                        dflc.select(
                            pl.lit(get_model_name(modelpath)).alias("model"),
                            pl.lit(str(modelpath)).alias("modelpath"),
                            pl.lit(escape_type).alias("escape_type"),
                            *([pl.lit(pellet_nucname).alias("pellet_nucname")] if pellet_nucname is not None else []),
                            pl.lit(dirbin).alias("dirbin"),
                            pl.all(),
                        )
                        for dirbin, dflc in (lcdataframes or {}).items()
                    )

            plottedsomething = plottedsomething or plottedthismodel
            if plottedthismodel:
                firstseriesname = firstseriesname or get_series_label(args.label, lcindex, get_model_name(modelpath))

            if plottedthismodel and (shows_energy_rates(args) or args.thermalisation):
                # the rates belong to the model, not to one escape type or pellet nuclide, and the style
                # comes from the command line rather than from whatever a series left in its plot kwargs
                drewrate, dfmodelrates = plot_energy_rates(
                    axis,
                    thermaxis,
                    get_model_folder(modelpath),
                    modelname=get_series_label(args.label, lcindex, get_model_name(modelpath)),
                    args=args,
                    linewidth=args.linewidth[lcindex] or None,
                    residualseries=residualseries,
                )
                plotteddeposition = plotteddeposition or drewrate
                # two models can have one name, thus the path names the model of each row and keeps the curves apart
                dfenergyrates.append(
                    dfmodelrates.select(
                        pl.lit(get_model_name(modelpath)).alias("model"),
                        pl.lit(str(modelpath)).alias("modelpath"),
                        pl.all(),
                    )
                )

        print()

    if residualstarts is not None:
        residualstarts.append(len(residualseries or []))

    if args.reflightcurves:
        for refindex, bolreflightcurve in enumerate(args.reflightcurves):
            plot_bol_reflightcurve(
                axis,
                bolreflightcurve,
                lumunit,
                color=args.refspeccolors[refindex],
                label=args.label[len(modelpaths) + refindex],
                residualseries=residualseries,
                linewidth=args.linewidth[len(modelpaths) + refindex] or None,
                alpha=args.linealpha[len(modelpaths) + refindex],
                plottedpoints=dflightcurves,
                timemin=args.timemin,
                timemax=args.timemax,
                summaryrows=summaryrows,
            )
            plottedsomething = True

    if not plottedsomething:
        exit_with_error(
            "The plot holds no light curve, because the command skipped each path",
            "The warnings above give the reason for each path",
        )

    if args.title:
        set_plot_title(axis, args.title if isinstance(args.title, str) else firstseriesname, args)

    set_legend(axis, args, loc=args.legendposition, handlelength=2, frameon=False, numpoints=1)
    if thermaxis is not None:
        # -ymin and -ymax give the range of the light curves, thus they do not fix the room of the panel legend
        thermargs = argparse.Namespace(**{**vars(args), "ymin": None, "ymax": None})
        set_legend(thermaxis, thermargs, loc="upper right", handlelength=2, frameon=False, numpoints=1)

    # a magnitude is a logarithm already, and its axis runs backwards, thus only a luminosity can
    # take a log scale. This follows the plot, because the drawn values give the answer
    if lumunit != "mag":
        set_auto_yscale(axis, args)

    axis.set_xlabel(r"Time [days]")

    if lumunit == "mag":
        # the gamma-ray light curve and the deposition rates are converted onto this same magnitude axis, so
        # the label must name what is drawn rather than always claiming a bolometric luminosity
        if args.plotvspecpol is not None:
            ylabel = "Absolute Virtual Packet Magnitude"
        else:
            ylabel = (
                r"Absolute $\gamma$-ray Magnitude" if showgamma and not showuvoir else "Absolute Bolometric Magnitude"
            )
        if plotteddeposition:
            ylabel += r" ($L$ or $\dot{E}$)"
        axis.set_ylabel(ylabel)
    else:
        str_units = r" [{}$\mathrm{{L}}_\odot$]" if lumunit == "Lsun" else " [{}erg/s]"
        if args.logscaley:
            str_units = str_units.replace("{}", "")
        if plotteddeposition:
            yvarname = r"$L$ or $\dot{{E}}$"
        elif args.plotvspecpol is not None:
            # the virtual packets hold only the wavelength ranges of vpkt.txt, thus their sum is not L_UVOIR
            yvarname = r"$\mathrm{{L}}_{{\mathrm{{vpkt}}}}$"
        elif showgamma and not showuvoir:
            yvarname = r"$\mathrm{{L}}_\gamma$"
        elif showuvoir and not showgamma:
            yvarname = r"$\mathrm{{L}}_{{\mathrm{{UVOIR}}}}$"
        else:
            yvarname = r"$\mathrm{{L}}$"

        axis.set_ylabel(yvarname + str_units)

        if not args.logscaley:
            set_exponent_label(axis)

    if args.colorbarcostheta or args.colorbarphi:
        scaledmap = make_colorbar_viewingangles_colormap()
        make_colorbar_viewingangles(scaledmap, args, ax=axis)

    # set the limits only now that the data is drawn: on an empty axes matplotlib turns autoscaling off, so a
    # one-sided limit would freeze the other side at the default 0-1 view instead of fitting the light curves
    set_axis_properties(axis, args, xlimits=(args.timemin, args.timemax, "-timemin"))
    if lumunit == "mag":
        # invert last: set_ylim re-sorts the limits into the order of the pair it is given, so an inversion
        # applied before a one-sided limit is lost
        invert_magnitude_yaxis(axis)

    residualtables = draw_residual_panel(residualaxis, axis, residualseries, args, ismagnitude=lumunit == "mag")

    if thermaxis is not None:
        set_axis_properties(thermaxis, args, setyaxis=False)
        # a thermalisation efficiency is a ratio, so keep the physical range rather than letting a
        # near-zero denominator at one timestep rescale every curve into the bottom of the panel
        thermaxis.set_ylim(0.0, 1.0)
        # the panel is the lowest frame, thus it takes the label of the shared time axis
        labelaxis = residualaxis or axis
        thermaxis.set_xlabel(labelaxis.get_xlabel())
        labelaxis.set_xlabel("")

    return {
        "": get_table_in_time_range(dflightcurves, args),
        "_energyrates": get_table_in_time_range(dfenergyrates, args),
        **residualtables,
        "_summary": get_summary_table(summaryrows),
    }


def create_axes(args: argparse.Namespace) -> tuple[mplfig.Figure, npt.NDArray[np.object_] | mplax.Axes]:
    """Return the figure and axes, using a subplot grid when several filters or colours are plotted."""
    panelcount = len(args.filter) if args.filter else len(args.colour_evolution or [])
    args.subplots = panelcount > 1
    if args.subplots:
        if not args.nolegend and not -panelcount <= args.legendsubplotnumber < panelcount:
            exit_with_error(
                f"--legendsubplotnumber {args.legendsubplotnumber} names no subplot of the figure",
                f"Give a number from {-panelcount} to {panelcount - 1}. The first subplot has the number 0, and the"
                " last subplot has the number -1",
            )
        # the grid holds one panel for each band or for each pair of bands. A fixed grid of six panels
        # gave an IndexError for a seventh band, and left an empty panel for fewer than six
        cols = min(3, panelcount)
        rows = math.ceil(panelcount / cols)
    else:
        rows = 1
        cols = 1

    fig, axesgrid = make_frame_figure(args, rows=rows, cols=cols, sharey=True)
    ax = axesgrid.flatten() if args.subplots else axesgrid[0][0]

    return fig, ax


def get_linelabel(
    modelname: str,
    modelnumber: int,
    angle: int | None,
    angle_definition: dict[int, str] | None,
    args: argparse.Namespace,
) -> str:
    """Return the legend label for one series, from the model name and viewing angle."""
    serieslabel = get_series_label(args.label, modelnumber, modelname)
    if angle is not None and angle != -1:
        assert angle_definition is not None
        return angle_definition[angle] if args.nomodelname else f"{serieslabel} {angle_definition[angle]}"
    return serieslabel


def set_lightcurveplot_legend(ax: AxesTree, args: argparse.Namespace) -> None:
    """Add the legend, and place it on subplot args.legendsubplotnumber, counted from 0, if the figure has subplots."""
    if args.nolegend:
        # set_legend would draw nothing, and the subplot index below must not run for it
        return

    if args.subplots:
        axis = iter_axes(ax)[args.legendsubplotnumber]
        set_legend(axis, args, loc=args.legendposition, frameon=False)
    else:
        assert isinstance(ax, mplax.Axes)
        set_legend(ax, args, loc=args.legendposition, frameon=False, handlelength=0.7)


def set_lightcurve_plot_labels(
    fig: mplfig.Figure,
    ax: AxesTree,
    args: argparse.Namespace,
    band_name: str | None = None,
    colour_evolution: bool = False,
) -> tuple[mplfig.Figure, AxesTree]:
    """Set the axis labels and limits for a band magnitude or colour evolution plot.

    The caller states which kind of plot this is rather than it being read back off args, which cannot tell a
    colour plot from a band plot on its own.
    """
    if colour_evolution:
        ylabel = r"$\Delta$m"
    elif args.filter:
        if args.subplots:
            # the subplots layout shares one figure-level label, so it cannot name a particular band
            ylabel = "Absolute Magnitude"
        else:
            assert band_name is not None, "a single-axes band plot needs its band name for the y label"
            ylabel = f"{FILTERNAME_ALIASES.get(band_name, band_name)} Magnitude"
    else:
        msg = "No filter or colour evolution specified"
        raise AssertionError(msg)

    set_axis_labels(fig, ax, "Time Since Explosion [days]", ylabel, args.labelfontsize, args)

    return fig, ax


def make_band_lightcurves_plot(modelpaths: Sequence[str | Path], args: argparse.Namespace) -> None:
    """Plot the light curves of the band magnitudes for each model, give the plotted data, and save the figure.

    A line shows the valid range of the arrival times, and its summary takes the points of that range.
    --plotinvalidpart also draws the rest with transparency.
    """
    residualaxis = None
    residualseries: list[ResidualSeries] | None = None
    if args.residualbaselineseries is not None:
        args.subplots = False
        fig, ax, residualaxis = make_frame_figure_with_residuals(args)
        residualseries = []
    else:
        fig, ax = create_axes(args)
    axes = iter_axes(ax)

    # a model with several direction bins takes its line colours from the cycle, so keep the cycle clear of
    # the colours that other series were given
    set_prop_cycle_unusedcolors(axes, [*args.color, *args.refspeccolors])

    scaledmap = make_colorbar_viewingangles_colormap()

    # every model is asked for the same bands, so one list serves the loader, the reference curves, the
    # y axis label and the output file name. main() dispatches here only when -filter has a value
    bandnames: list[str] = list(args.filter)
    print_band_integration_method(bandnames)
    filterfunc = get_filterfunc(args)
    dfbands: list[pl.DataFrame] = []
    # the reference files give markers with no line, thus their points need a different test of the axes
    dfrefbands: list[pl.DataFrame] = []
    dfhesmabands: list[pl.DataFrame] = []
    summaryrows: list[dict[str, t.Any]] = []
    for modelnumber, modelpath in enumerate(Path(m) for m in modelpaths):
        # check if doing viewing angle stuff, and if so define which data to use
        dirbins, dirbin_definition = parse_directionbin_args(modelpath, args)
        validrange_days = get_valid_range_days(modelpath)
        timerange_days = get_band_time_range_days(validrange_days, args)

        for dirbin in dirbins:
            modelname = get_model_name(modelpath)
            linelabel_is_custom = get_series_label(args.label, modelnumber, modelname) != modelname
            if args.verbose:
                print(f"Reading spectra: {get_model_logname(modelpath)} (angle {dirbin})")
            band_lightcurve_data = generate_band_lightcurve_data_for_args(
                modelpath, bandnames, dirbin, args, timerange_days
            )

            for plotnumber, band_name in enumerate(band_lightcurve_data):
                axis = axes[plotnumber]
                # with no time in the valid range, the band has no point and the summary gives no peak, as for the
                # luminosity
                time, brightness_in_mag = (
                    get_band_lightcurve(band_lightcurve_data, band_name, timemin=args.timemin, timemax=args.timemax)
                    if band_lightcurve_data[band_name] or args.plotinvalidpart
                    else ([], np.array([]))
                )
                if filterfunc is not None and len(time) > 0:
                    brightness_in_mag = filterfunc(brightness_in_mag)

                linelabel = get_linelabel(modelname, modelnumber, dirbin, dirbin_definition, args)
                # --plotinvalidpart also gives the points outside the valid range, thus a column names the valid points
                dfband = get_magnitude_table(
                    modelname, str(modelpath), linelabel, dirbin, ("band", band_name), time, brightness_in_mag
                ).with_columns(in_valid_range=is_in_valid_range(*validrange_days))
                dfbands.append(dfband)
                dfband_before_valid, dfband_valid, dfband_after_valid = split_at_valid_range(dfband, *validrange_days)

                plotkwargs = get_series_plotkwargs(args, modelnumber, defaultlinewidth=4 if args.subplots else 3.5)
                plotkwargs["label"] = linelabel
                # only the first direction bin can take the model's single -color entry, as on the bolometric
                # figure; the rest take a colour each from the cycle, which set_prop_cycle_unusedcolors has
                # kept clear of the assigned colours
                plotkwargs["color"] = args.color[modelnumber] if dirbin == dirbins[0] else None

                if dirbin != -1 and (args.colorbarcostheta or args.colorbarphi):
                    # the colour bar names the direction bin, thus the legend needs no entry for it. The
                    # user gives -label to name the model, thus only the first bin keeps that label
                    plotkwargs["label"] = (
                        get_series_label(args.label, modelnumber, modelname)
                        if linelabel_is_custom and dirbin == dirbins[0]
                        else None
                    )
                    # Update plotkwargs with viewing angle colour
                    plotkwargs, _ = get_viewinganglecolor_for_colorbar(dirbin, scaledmap, plotkwargs, args)

                summaryname = f"{band_name} {plotkwargs['label'] or modelname}"
                # the line, the summary, and the residuals take the valid points alone, as on the plot of the luminosity
                (modelline,) = axis.plot(
                    dfband_valid["time_days"], dfband_valid["magnitude"], gid=summaryname, **plotkwargs
                )
                if args.plotinvalidpart:
                    # a direction bin can take its colour from the cycle, thus each part takes the colour of the line
                    plotkwargs_invalidrange: dict[str, t.Any] = plotkwargs | {
                        "label": None,
                        "alpha": 0.5,
                        "color": modelline.get_color(),
                    }
                    for dfband_invalid in (dfband_before_valid, dfband_after_valid):
                        axis.plot(dfband_invalid["time_days"], dfband_invalid["magnitude"], **plotkwargs_invalidrange)
                summaryfields, summaryparts, summarywarnings = get_peak_summary(
                    dfband_valid["time_days"],
                    dfband_valid["magnitude"],
                    "mag",
                    ismagnitude=True,
                    isband=True,
                    gaptimes=get_band_gap_times(band_lightcurve_data, band_name),
                )
                print_series_summary(
                    summaryname, summaryparts, summarywarnings, fields=summaryfields, summaryrows=summaryrows
                )
                add_residual_series(
                    residualseries,
                    plotkwargs["label"] or f"direction bin {dirbin}",
                    modelline,
                    dfband_valid["time_days"].to_numpy(),
                    dfband_valid["magnitude"].to_numpy(),
                )

    # once for the whole figure: the helper draws every band of a reference file onto its own panel, so
    # calling it per band drew each reference curve once per band and re-read the file each time. It also
    # asserted a single axes, which a figure with more than one band never has
    for refindex, reflightcurve in enumerate(args.reflightcurves):
        plot_lightcurve_from_refdata(
            bandnames,
            reflightcurve,
            args.refspeccolors[refindex],
            args.refspecmarkers[refindex],
            ax,
            label=args.label[len(modelpaths) + refindex],
            linewidth=args.linewidth[len(modelpaths) + refindex] or None,
            alpha=args.linealpha[len(modelpaths) + refindex],
            residualseries=residualseries,
            plottedpoints=dfrefbands,
            timemin=args.timemin,
            timemax=args.timemax,
            summaryrows=summaryrows,
        )

    if args.plot_hesma_model:
        plot_hesma_lightcurve(
            axes, bandnames, args, residualseries, plottedpoints=dfhesmabands, summaryrows=summaryrows
        )

    if args.subplots:
        # the grid can hold more panels than bands
        for axis, band_name in zip(axes, bandnames, strict=False):
            axis.annotate(
                FILTERNAME_ALIASES.get(band_name, band_name),
                xy=(1.0, 1.0),
                xycoords="axes fraction",
                textcoords="offset points",
                xytext=(-30, -30),
                horizontalalignment="right",
                verticalalignment="top",
            )

    ax = set_axis_properties(ax, args, xlimits=(args.timemin, args.timemax, "-timemin"))
    fig, ax = set_lightcurve_plot_labels(fig, ax, args, band_name=bandnames[0] if bandnames else None)
    set_lightcurveplot_legend(ax, args)

    if args.colorbarcostheta or args.colorbarphi:
        make_colorbar_viewingangles(scaledmap, args, fig=fig, ax=ax)

    invert_magnitude_yaxis(ax)

    # a figure with a residual panel has one band, thus its first axis is the main frame
    residualtables = draw_residual_panel(residualaxis, axes[0], residualseries, args, ismagnitude=True)

    output_data(
        args,
        {
            "": get_table_in_time_range([*dfbands, *dfrefbands, *dfhesmabands], args),
            **residualtables,
            "_summary": get_summary_table(summaryrows),
        },
        args.outputfile,
    )
    save_figure(fig, args.outputfile, args=args, dpi=args.dpi)


def plot_hesma_lightcurve(
    axes: Sequence[mplax.Axes],
    bandnames: Sequence[str],
    args: argparse.Namespace,
    residualseries: list[ResidualSeries] | None,
    plottedpoints: list[pl.DataFrame] | None = None,
    summaryrows: list[dict[str, t.Any]] | None = None,
) -> None:
    """Draw each band of the HESMA model of --plot-hesma-model on the panel of that band.

    plottedpoints takes the points of each band from --timemin to --timemax in the form of get_magnitude_table.
    summaryrows takes the fields of the summary line of each band.

    The first column of the file holds the time, and a column with the name of a band holds its magnitudes. The grid
    of panels can hold more panels than bands, e.g. six panels for four bands.
    """
    hesma_model = read_hesma_lightcurve(args.plot_hesma_model)
    timecolumn = hesma_model.columns[0]
    hesma_model = df_filter_minmax_bracketed(
        hesma_model, colname=timecolumn, minval=args.timemin, maxval=args.timemax
    ).collect()
    label = Path(args.plot_hesma_model).stem
    for axis, band_name in zip(axes[: len(bandnames)], bandnames, strict=True):
        if band_name in hesma_model.columns:
            (hesmaline,) = axis.plot(hesma_model[timecolumn], hesma_model[band_name], color="black", label=label)
            # the line reaches each end of the axis, and the summary and the table give only the points that it shows
            dfinrange = hesma_model.filter(is_in_range(timecolumn, args.timemin, args.timemax))
            summaryfields, summaryparts, summarywarnings = get_peak_summary(
                dfinrange[timecolumn], dfinrange[band_name], "mag", ismagnitude=True, isband=True
            )
            print_series_summary(
                f"{band_name} {label}", summaryparts, summarywarnings, fields=summaryfields, summaryrows=summaryrows
            )
            if plottedpoints is not None:
                plottedpoints.append(
                    get_magnitude_table(
                        label, None, label, None, ("band", band_name), dfinrange[timecolumn], dfinrange[band_name]
                    )
                )
            add_residual_series(
                residualseries, label, hesmaline, hesma_model[timecolumn].to_numpy(), hesma_model[band_name].to_numpy()
            )


def get_dirbin_palette(seriescolors: Sequence[str | None]) -> list["mplt.ColorType"]:
    """Return the colours to hand out to the direction bins of a colour evolution plot.

    A direction bin must not repeat the colour that a whole model was given, since both go on the same axes.
    The whole map is the fallback for the case where every one of its colours was assigned to a series: a bin
    has to be drawn in some colour, and there is none left that no series holds.
    """
    # a tuple and not a numpy row: matplotlib gives no label colour to a series with a numpy row as its colour
    tab20colors: list[mplt.ColorType] = [
        (float(r), float(g), float(b)) for r, g, b, _a in plt.get_cmap("tab20")(np.linspace(0, 1.0, 20))
    ]

    return get_unused_colors(tab20colors, seriescolors) or tab20colors


def colour_evolution_plot(modelpaths: Sequence[str | Path], args: argparse.Namespace) -> None:
    """Plot the evolution of the colour between each pair of bands for every model, and save the figure."""
    angle_counter = 0
    color_list = get_dirbin_palette([*args.color, *args.refspeccolors])

    fig, ax = create_axes(args)
    axes = iter_axes(ax)

    # the filter pairs share bands, so integrate the bands of every pair once per direction bin
    bandnames = sorted({name for filters in args.colour_evolution for name in filters.split("-")})
    print_band_integration_method(bandnames)
    filterfunc = get_filterfunc(args)
    dfcolours: list[pl.DataFrame] = []
    dfrefcolours: list[pl.DataFrame] = []

    for modelnumber, modelpath in enumerate(modelpaths):
        modelname = get_model_name(modelpath)
        if args.verbose:
            print(f"Reading spectra: {get_model_logname(modelpath)}")

        dirbins, dirbin_definition = parse_directionbin_args(modelpath, args)
        timerange_days = get_band_time_range_days(get_valid_range_days(Path(modelpath)), args)

        for dirbin in dirbins:
            if len(dirbins) > 1:
                # -color has one colour per model, which cannot distinguish a model's direction bins, so take a
                # colour per bin from the colour map instead, wrapping around when it runs out. The colour is
                # chosen once per bin, so a bin keeps its colour across the subplots of the filter pairs.
                dirbincolor = color_list[angle_counter % len(color_list)]
                angle_counter += 1
            else:
                dirbincolor = args.color[modelnumber]

            band_lightcurve_data = generate_band_lightcurve_data_for_args(
                modelpath, bandnames, dirbin, args, timerange_days
            )

            for plotnumber, filters in enumerate(args.colour_evolution):
                filter_names = filters.split("-")
                plot_times, colour_delta_mag = get_colour_delta_mag(band_lightcurve_data, filter_names)

                if filterfunc is not None and plot_times:
                    colour_delta_mag = filterfunc(colour_delta_mag)
                linelabel = get_linelabel(modelname, modelnumber, dirbin, dirbin_definition, args)
                dfcolours.append(
                    get_magnitude_table(
                        modelname, str(modelpath), linelabel, dirbin, ("colour", filters), plot_times, colour_delta_mag
                    )
                )

                plotkwargs = get_series_plotkwargs(args, modelnumber, defaultlinewidth=4 if args.subplots else 3)
                plotkwargs["label"] = linelabel
                plotkwargs["color"] = dirbincolor
                axes[plotnumber].plot(plot_times, colour_delta_mag, **plotkwargs)

    # once for the whole figure, as on the band plot: the reference data does not depend on the models or
    # their direction bins, so drawing it inside those loops re-read each file once per model per pair
    for refindex, reflightcurve in enumerate(args.reflightcurves):
        for plotnumber, filters in enumerate(args.colour_evolution):
            plot_color_evolution_from_data(
                filters.split("-"),
                reflightcurve,
                args.refspeccolors[refindex],
                args.refspecmarkers[refindex],
                ax,
                plotnumber,
                label=args.label[len(modelpaths) + refindex],
                linewidth=args.linewidth[len(modelpaths) + refindex] or None,
                alpha=args.linealpha[len(modelpaths) + refindex],
                plottedpoints=dfrefcolours,
                timemin=args.timemin,
                timemax=args.timemax,
            )

    for plotnumber, filters in enumerate(args.colour_evolution):
        axes[plotnumber].annotate(
            filters,
            xy=(1.0, 1.0),
            xycoords="axes fraction",
            textcoords="offset points",
            xytext=(-30, -30),
            horizontalalignment="right",
            verticalalignment="top",
            fontsize="x-large",
        )

    fig, ax = set_lightcurve_plot_labels(fig, ax, args, colour_evolution=True)
    ax = set_axis_properties(ax, args, xlimits=(args.timemin, args.timemax, "-timemin"))
    set_lightcurveplot_legend(ax, args)

    invert_magnitude_yaxis(ax)

    output_data(args, {"": get_table_in_time_range([*dfcolours, *dfrefcolours], args)}, args.outputfile)
    save_figure(fig, args.outputfile, args=args, dpi=args.dpi)


def deredden_band_magnitudes(dfband: pl.DataFrame, lambda0: float, a_v: float, r_v: float) -> pl.DataFrame:
    """Return the band data with the magnitudes corrected for reddening by the CCM89 extinction law.

    ccm89 gives the extinction in magnitudes at the reference wavelength of the band, and an extinction in
    magnitudes is additive, thus the correction is a subtraction. The earlier code turned the magnitudes
    into fluxes, applied the law, and turned them back. That round trip cancels: the flux zero point and
    the speed of light both divide out, which is why no such constant appears here.
    """
    from extinction import ccm89

    wavelengths = np.full(dfband.height, lambda0, dtype=float)
    extinction_mag = ccm89(wavelengths, a_v=a_v, r_v=r_v)

    return dfband.with_columns(pl.Series("magnitude", dfband["magnitude"].to_numpy() - extinction_mag))


def get_dereddened_band_data(
    lightcurve_data: pl.DataFrame, metadata: dict[str, t.Any], filter_name_raw: str, filterdir: Path
) -> pl.DataFrame:
    """Return the points of one band of a reference light curve, dereddened when the metadata gives the extinction."""
    _, lambda0, *_ = get_filter_data(filterdir, filter_name_raw)
    filter_name = FILTERNAME_ALIASES.get(filter_name_raw, filter_name_raw)
    dfband = lightcurve_data.filter(pl.col("band") == filter_name)

    # get_file_metadata derives the third extinction value when the metadata gives two of
    # a_v, r_v, and e_bminusv. One value alone is not enough for the correction.
    if "a_v" in metadata and "r_v" in metadata:
        print("Correcting for reddening")
        return deredden_band_magnitudes(dfband, lambda0, metadata["a_v"], metadata["r_v"])

    print_warning("Did not correct for reddening")
    return dfband


def plot_lightcurve_from_refdata(
    filter_names: Sequence[str],
    lightcurvefilename: Path | str,
    color: t.Any,
    marker: t.Any,
    ax: npt.NDArray[np.object_] | mplax.Axes,
    label: str | None = None,
    linewidth: float | None = None,
    alpha: float | None = None,
    residualseries: list[ResidualSeries] | None = None,
    plottedpoints: list[pl.DataFrame] | None = None,
    timemin: float | None = None,
    timemax: float | None = None,
    summaryrows: list[dict[str, t.Any]] | None = None,
) -> str | None:
    """Plot an observed band light curve, dereddened with CCM89, and return its legend label.

    The label of the file metadata replaces a label of None, and an empty label gives no legend entry. The points have
    no line, thus --linewidth sets the size of each marker. plottedpoints takes the points of each band
    in the form of get_magnitude_table, and summaryrows takes the fields of the summary line of each band. Only the
    points from timemin to timemax go into the figure and plottedpoints.
    """
    lightcurve_data, metadata = read_reflightcurve_band_data(lightcurvefilename)
    linename = metadata["label"] if label is None else label
    assert linename is None or isinstance(linename, str)
    seriesname = linename or str(lightcurvefilename)
    filterdir = Path(get_path("artistools_dir"), "data/filters/")

    axes = iter_axes(ax)
    for axnumber, filter_name_raw in enumerate(filter_names):
        axis = axes[axnumber]
        if filter_name_raw == "bol":
            continue
        dfband = get_dereddened_band_data(lightcurve_data, metadata, filter_name_raw, filterdir).filter(
            is_in_range("time", timemin, timemax)
        )

        (refline,) = axis.plot(
            dfband["time"],
            dfband["magnitude"],
            marker=marker,
            linestyle="None",
            markersize=linewidth,
            label=linename,
            color=color,
            alpha=alpha,
        )
        summaryfields, summaryparts, summarywarnings = get_peak_summary(
            dfband["time"], dfband["magnitude"], "mag", ismagnitude=True, isband=True
        )
        print_series_summary(
            f"{filter_name_raw} {seriesname}",
            summaryparts,
            summarywarnings,
            fields=summaryfields,
            summaryrows=summaryrows,
        )
        if plottedpoints is not None:
            plottedpoints.append(
                get_magnitude_table(
                    seriesname, None, seriesname, None, ("band", filter_name_raw), dfband["time"], dfband["magnitude"]
                )
            )
        add_residual_series(
            residualseries, seriesname, refline, dfband["time"].to_numpy(), dfband["magnitude"].to_numpy()
        )
    return linename


def plot_color_evolution_from_data(
    filter_names: Iterable[str],
    lightcurvefilename: Path | str,
    color: t.Any,
    marker: t.Any,
    ax: npt.NDArray[np.object_] | mplax.Axes,
    plotnumber: int,
    label: str | None = None,
    linewidth: float | None = None,
    alpha: float | None = None,
    plottedpoints: list[pl.DataFrame] | None = None,
    timemin: float | None = None,
    timemax: float | None = None,
) -> None:
    """Plot the observed colour evolution between two bands, dereddened with CCM89.

    The label of the file metadata replaces a label of None, and an empty label gives no legend entry. The points have
    no line, thus --linewidth sets the size of each marker. plottedpoints takes the points in the form
    of get_magnitude_table. Only the points from timemin to timemax go into the figure and plottedpoints.
    """
    lightcurve_from_data, metadata = read_reflightcurve_band_data(lightcurvefilename)
    filterdir = Path(get_path("artistools_dir"), "data/filters/")

    filter_data = [
        get_dereddened_band_data(lightcurve_from_data, metadata, filter_name_raw, filterdir)
        for filter_name_raw in filter_names
    ]

    merge_dataframes = (
        filter_data[0]
        .join(filter_data[1], how="inner", on="time", suffix="_second", maintain_order="left")
        .filter(is_in_range("time", timemin, timemax))
    )
    colour_mag = merge_dataframes["magnitude"] - merge_dataframes["magnitude_second"]
    if plottedpoints is not None:
        seriesname = label or metadata["label"] or str(lightcurvefilename)
        plottedpoints.append(
            get_magnitude_table(
                seriesname,
                None,
                seriesname,
                None,
                ("colour", "-".join(filter_names)),
                merge_dataframes["time"],
                colour_mag,
            )
        )
    iter_axes(ax)[plotnumber].plot(
        merge_dataframes["time"],
        colour_mag,
        marker=marker,
        linestyle="None",
        markersize=linewidth,
        label=metadata["label"] if label is None else label,
        color=color,
        alpha=alpha,
    )


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_modelpath(
        parser,
        positional=True,
        multiplepaths=True,
        default=[],
        helptext=(
            "Path(s) to ARTIS folders with light_curve.out or packets files (may include wildcards such as * and **)"
        ),
    )

    addarg_seriesstyle(parser, include_linealpha=True)

    addarg_legend(parser)

    arggroup(parser, "Appearance").add_argument(
        "-title",
        dest="title",
        nargs="?",
        const=True,
        default=None,
        help="Show a plot title: pass the title text, or use the bare flag for the model name",
    )

    addarg_figscale(parser, include_figwidthscale=True)

    arggroup(parser, "Packets").add_argument(
        "--frompackets", action="store_true", help="Read packets files instead of light_curve.out"
    )

    addarg_maxpacketfiles(parser)

    arggroup(parser, "Packets").add_argument("--gamma", action="store_true", help="Make light curve from gamma rays")

    arggroup(parser, "Packets").add_argument(
        "--rpkt",
        "--uvoir",
        dest="rpkt",
        action="store_true",
        help="Make light curve from R-packets (default unless --gamma is passed)",
    )

    # the old spelling of the same choice, which a script can still hold
    parser.add_argument("-escape_type", choices=("TYPE_RPKT", "TYPE_GAMMA"), default=None, help=argparse.SUPPRESS)

    addarg_output(parser, kind="file", helptext="Filename for PDF file")

    arggroup(parser, "Packets").add_argument("--plotcmf", action="store_true", help="Plot comoving frame light curve")
    # deprecated spellings kept as hidden aliases
    parser.add_argument(
        "--plot_cmf", "--showcmf", "--show_cmf", dest="plotcmf", action="store_true", help=argparse.SUPPRESS
    )

    addarg_plotinvalidpart(parser, "the light curve")

    arggroup(parser, "Energy rates").add_argument(
        "-deposition",
        nargs="+",
        choices=DEPOSITIONCHOICES,
        metavar="PARTICLE",
        help=(
            "Plot the deposition rate of each particle from deposition.out:"
            f" {', '.join(DEPOSITIONCHOICES)}. total is the sum of the rates of all the particles"
        ),
    )

    arggroup(parser, "Energy rates").add_argument(
        "-emission",
        nargs="+",
        choices=tuple(EMISSIONCOLUMNS),
        metavar="PARTICLE",
        help=(
            "Plot the Monte Carlo emission rate of each particle, which ARTIS counts at the decays of the pellets:"
            f" {', '.join(EMISSIONCOLUMNS)}. deposition.out holds no such rate of betaplus"
        ),
    )

    arggroup(parser, "Energy rates").add_argument(
        "-analyticemission",
        nargs="+",
        choices=tuple(ANALYTICEMISSIONCOLUMNS),
        metavar="PARTICLE",
        help=(
            "Plot the analytical emission rate of each particle, which ARTIS calculates from the decay rates:"
            f" {', '.join(ANALYTICEMISSIONCOLUMNS)}"
        ),
    )

    arggroup(parser, "Energy rates").add_argument(
        "-thermalisation",
        nargs="+",
        choices=ENERGYPARTICLES,
        metavar="PARTICLE",
        help=(
            "Plot the deposition rate over the emission rate of each particle in a panel below the light curves:"
            f" {', '.join(ENERGYPARTICLES)}. --showbarnes adds the published thermalisation curves"
        ),
    )

    arggroup(parser, "Energy rates").add_argument(
        "--showbarnes",
        action="store_true",
        help=(
            "With --thermalisation, also plot the thermalisation efficiencies for gamma, betaminus, and alpha of"
            " Barnes, Kasen, Wu & Martínez-Pinedo (2016), ApJ, 829, 110, doi:10.3847/0004-637X/829/2/110"
        ),
    )

    # the older flags of the energy rates. resolve_energy_rate_args gives each one the particles that it drew
    parser.add_argument("--plotdeposition", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--plotalphadeposition", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--plotthermalisation", action="store_true", help=argparse.SUPPRESS)

    arggroup(parser, "Energy rates").add_argument(
        "-topnucs", type=int, default=0, help="Show light curves from top n nuclides energy contributions"
    )

    arggroup(parser, "Packets").add_argument(
        "--use_pellet_decay_time", action="store_true", help="Use pellet decay time instead of observer arrival time"
    )

    arggroup(parser, "Bands and reference data").add_argument(
        "--magnitude", action="store_true", help="Plot light curves in magnitudes"
    )

    arggroup(parser, "Bands and reference data").add_argument(
        "--Lsun", action="store_true", help="Plot light curves in units of Lsun"
    )

    arggroup(parser, "Bands and reference data").add_argument(
        "-filter",
        "-band",
        dest="filter",
        type=str,
        nargs="+",
        help=(
            "Plot the light curves of these bands, e.g. U B V R I, or bol for bolometric. With no --filter the "
            "command plots the bolometric light curve. The names are case sensitive, e.g. sloan-r is rs"
        ),
    )

    arggroup(parser, "Bands and reference data").add_argument(
        "-colour_evolution", nargs="*", help="Plot the colour evolution of each pair of bands, e.g. B-V U-B"
    )

    addarg_data_output(parser)

    addarg_residuals(parser)

    arggroup(parser, "Bands and reference data").add_argument(
        "-plot_hesma_model",
        action="store",
        type=Path,
        default=False,
        help=(
            "Draw the bands of a HESMA model on the plot of --filter. Give a path, or the name of a file in data/hesma"
        ),
    )

    addarg_viewingangle(parser, allow_select_all=True)

    addarg_axislimits(parser, include_x=False)

    # plotspectra takes the same flags as the time range of its mean spectrum, thus the help names the difference
    addarg_timeminmax(
        parser,
        helptext_min=(
            "Start of the plotted time range. The figure, the summary line, and --print-data show only the points from"
            " this time. In plotspectra, this option gives the time range of the mean spectrum"
        ),
        helptext_max="End of the plotted time range. See --timemin",
    )
    # deprecated spellings kept as hidden aliases
    parser.add_argument("-xmin", dest="timemin", type=time_days_arg, help=argparse.SUPPRESS)
    parser.add_argument("-xmax", dest="timemax", type=time_days_arg, help=argparse.SUPPRESS)
    parser.add_argument("-timedaysmin", dest="timemin", type=time_days_arg, help=argparse.SUPPRESS)
    parser.add_argument("-timedaysmax", dest="timemax", type=time_days_arg, help=argparse.SUPPRESS)

    arggroup(parser, "Appearance").add_argument(
        "--logscalex", action="store_true", help="Use log scale for horizontal axis"
    )

    addarg_yscale(parser)

    arggroup(parser, "Bands and reference data").add_argument(
        "-reflightcurves",
        type=str,
        nargs="+",
        dest="reflightcurves",
        help=(
            "Also plot the reference light curves in these files. A file gives the time in days and the luminosity in"
            " erg/s. With --band, it gives the columns time, magnitude, and band"
        ),
    )

    arggroup(parser, "Bands and reference data").add_argument(
        "-refspeccolors",
        type=color_arg,
        default=[],
        nargs="*",
        help="Set a list of colours for the reference light curves",
    )

    arggroup(parser, "Bands and reference data").add_argument(
        "-refspecmarkers", default=[], nargs="*", help="Set a list of markers for the reference light curves"
    )

    # every plot of this command draws the time in the frame of the model, thus a redshift has no use
    addarg_unsupported(parser, "-redshifttoz", instead="no argument")

    addarg_filter(parser)

    addarg_dpi(parser)

    addarg_show(parser)
    addarg_darkmode(parser)
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open a window with controls for the light curves, the energy rates, and the axes, and show the command",
    )
    addarg_verbose(parser)

    arggroup(parser, "Viewing-angle analysis").add_argument(
        "--save_angle_averaged_peakmag_risetime_delta_m15_to_file",
        action="store_true",
        help="Save the band risetime, peak mag and delta m15 values for the angle averaged model lightcurves to file",
    )

    arggroup(parser, "Viewing-angle analysis").add_argument(
        "--save_viewing_angle_peakmag_risetime_delta_m15_to_file",
        action="store_true",
        help=(
            "Save the band risetime, peak mag and delta m15 values for "
            "all viewing angles specified for plotting at a later time "
            "as these values take a long time to calculate for all "
            "viewing angles. Need to run this command first alongside "
            "--plotviewingangle in order to save the data for the "
            "viewing angles you want to use before making the scatter "
            "plots"
        ),
    )

    arggroup(parser, "Viewing-angle analysis").add_argument(
        "--test_viewing_angle_fit",
        action="store_true",
        help=(
            "Plot the light curve and its fit for each viewing angle, to check the fit. Use it with"
            " --save-viewing-angle-peakmag-risetime-delta-m15-to-file or with a scatter plot flag, which make the fits"
        ),
    )

    arggroup(parser, "Viewing-angle analysis").add_argument(
        "--fit-white-noise",
        action="store_true",
        help=(
            "Fit the variance of a white noise together with the Matern-3/2 kernel of the Gaussian process (george)."
            " This fit gives the peak magnitude, the rise time, and delta m15. Without this option, the error of each"
            " point is 1 %% of its magnitude. For a noise of 0.5 mag or more, the fitted noise gives a much better"
            " peak magnitude and rise time. For a noise of 0.02 to 0.1 mag, it gives a worse rise time"
        ),
    )

    arggroup(parser, "Viewing-angle analysis").add_argument(
        "--make_viewing_angle_peakmag_risetime_scatter_plot",
        action="store_true",
        help=(
            "Makes scatter plot of band peak mag with risetime with the "
            "angle averaged values being the solid dot and the error bars "
            "representing the standard deviation of the viewing angle "
            "distribution"
        ),
    )

    arggroup(parser, "Viewing-angle analysis").add_argument(
        "--make_viewing_angle_peakmag_delta_m15_scatter_plot",
        action="store_true",
        help=(
            "Makes scatter plot of band peak with delta m15 with the angle "
            "averaged values being the solid dot and the error bars representing "
            "the standard deviation of the viewing angle distribution"
        ),
    )

    arggroup(parser, "Viewing-angle analysis").add_argument(
        "--include_delta_m40",
        action="store_true",
        help="When calculating delta_m15, calculate delta_m40 as well. Only affects the saved viewing angle data",
    )

    arggroup(parser, "Viewing-angle analysis").add_argument(
        "--noerrorbars", action="store_true", help="Don't plot error bars on viewing angle scatter plots"
    )

    arggroup(parser, "Viewing-angle analysis").add_argument(
        "--noangleaveraged", action="store_true", help="Don't plot angle averaged values on viewing angle scatter plots"
    )

    colorbargroup = arggroup(parser, "Viewing direction").add_mutually_exclusive_group()
    colorbargroup.add_argument(
        "--colorbarcostheta", action="store_true", help="Colour viewing angles by cos theta and show the colour bar"
    )

    colorbargroup.add_argument(
        "--colorbarphi", action="store_true", help="Colour viewing angles by phi and show the colour bar"
    )

    arggroup(parser, "Viewing-angle analysis").add_argument(
        "--colouratpeak", action="store_true", help="Make scatter plot of colour at peak for viewing angles"
    )

    arggroup(parser, "Viewing-angle analysis").add_argument(
        "--brightnessattime",
        action="store_true",
        help="Make scatter plot of light curve brightness at a given time (requires timedays)",
    )

    addarg_notitle(parser)

    addarg_timestep(parser, helptext="Timestep, or a range e.g. 20-30, to plot")

    addarg_timedays(parser, helptext="Time in days, or a range e.g. 2.2-2.8, to plot")
    # --explain reads this value, because resolve_plot_args keeps the bounds of the user
    parser.set_defaults(clamptimerange=False)

    arggroup(parser, "Appearance").add_argument(
        "--nomodelname", action="store_true", help="Model name not added to linename in legend"
    )

    arggroup(parser, "Appearance").add_argument(
        "-legendsubplotnumber",
        type=int,
        default=1,
        help=(
            "The number of the subplot that holds the legend. The first subplot has the number 0, and the last"
            " subplot has the number -1"
        ),
    )

    arggroup(parser, "Appearance").add_argument(
        "-legendposition",
        default="best",
        # the locations of an axes legend in matplotlib. A literal list does not import matplotlib.legend, thus the
        # command starts quickly
        choices=(
            "best",
            "upper right",
            "upper left",
            "lower left",
            "lower right",
            "right",
            "center left",
            "center right",
            "lower center",
            "upper center",
            "center",
        ),
        help="The position of the legend in the plot",
    )

    # the old spelling of -legendcols, which addarg_legend adds
    parser.add_argument("-ncolslegend", dest="legendcols", type=positive_int_arg, help=argparse.SUPPRESS)

    # the old spelling of --legendframe, which addarg_legend adds
    parser.add_argument("--legendframeon", dest="legendframe", action="store_true", help=argparse.SUPPRESS)

    addarg_labelfontsize(parser)


def check_colour_evolution_args(args: argparse.Namespace) -> None:
    """Stop the command when a value of --colour-evolution does not name two bands."""
    for colour in args.colour_evolution or ():
        if len(colour.split("-")) != 2:
            exit_with_error(
                f"--colour-evolution takes two bands for each colour, and {colour} names"
                f" {len(colour.split('-'))} bands",
                "Give each colour as two bands with a minus sign between them, e.g. --colour-evolution B-V",
            )


def check_residual_args(args: argparse.Namespace) -> None:
    """Stop the command when --residual cannot apply to the plot that args selects."""
    otherplotoptions = (
        args.colour_evolution,
        args.colouratpeak,
        args.brightnessattime,
        args.save_viewing_angle_peakmag_risetime_delta_m15_to_file,
        args.save_angle_averaged_peakmag_risetime_delta_m15_to_file,
        args.make_viewing_angle_peakmag_risetime_scatter_plot,
        args.make_viewing_angle_peakmag_delta_m15_scatter_plot,
    )
    if any(otherplotoptions):
        exit_with_error(
            "--residual applies only to a bolometric light curve plot and to a band light curve plot",
            "Remove --residual, or remove the option that selects a different plot",
        )
    if args.filter and (len(args.filter) != 1 or args.filter[0] == "bol"):
        exit_with_error(
            "--residual applies to a plot of one frame, and the band reference data hold no bolometric band",
            "Give one filter, e.g. --filter B. For a bolometric light curve, give no --filter",
        )


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Plot ARTIS light curve."""
    # the dispatcher parses the command line and gives args alone, thus the viewer then reads sys.argv
    fromdispatcher = args is not None
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    if args.interactive:
        from artistools.lightcurve import interactive
        from artistools.viewertools.application import run_viewer

        run_viewer(interactive, args, argsraw, kwargs, fromdispatcher=fromdispatcher)
        return

    resolve_plot_args(args)
    modelpaths = args.modelpath

    # determine if this will be a scatter plot or not
    if any(getattr(args, dest) for dest in PEAKMAGDESTS):
        peakmag_risetime_declinerate_init(modelpaths, args)
        return

    if args.colouratpeak:  # make scatter plot of colour at peak, eg. B-V at Bmax
        make_peak_colour_viewing_angle_plot(args)
        return

    if args.brightnessattime:
        resolve_brightnessattime_args(args)
        plot_viewanglebrightness_at_fixed_time(Path(modelpaths[0]), args)
        return

    if args.filter:
        make_band_lightcurves_plot(modelpaths, args)

    elif args.colour_evolution:
        colour_evolution_plot(modelpaths, args)
    else:
        fig, axis, thermaxis, residualaxis = make_plot_figure(args)
        output_data(args, draw_plot(args, axis, thermaxis, residualaxis), args.outputfile)
        save_figure(fig, args.outputfile, args=args, dpi=args.dpi)


def resolve_brightnessattime_args(args: argparse.Namespace) -> None:
    """Give args the one time, the direction bins, and the colour bar of --brightnessattime.

    main draws one plot only, and a plot of the peak magnitudes comes before this plot. Thus main calls this function
    only for the plot of --brightnessattime, and a different plot does not need one time.
    """
    if len(args.modelpath) > 1:
        exit_with_error(
            f"--brightnessattime plots one model, and the command gives {len(args.modelpath)} models",
            "Give one model in each command",
        )
    for flag, isgiven in (
        ("--average-over-phi-angle", args.average_over_phi_angle),
        ("--average-over-theta-angle", args.average_over_theta_angle),
    ):
        if isgiven:
            exit_with_error(
                f"--brightnessattime plots each direction bin, and it does not read {flag}", f"Remove {flag}"
            )
    if args.timedays is None:
        exit_with_error("Specify a single time with --timedays")
    # this plot takes one time rather than a range
    try:
        args.timedays = float(args.timedays)
    except ValueError:
        exit_with_error(
            f"--brightnessattime takes one time, and --timedays gives {args.timedays}",
            "Give one time in days, e.g. --timedays 5",
        )
    if not args.plotviewingangle:
        args.plotviewingangle = [-1]
    if not args.colorbarcostheta and not args.colorbarphi:
        args.colorbarphi = True


class RefusedOption(t.NamedTuple):
    """An option that plotlightcurves refuses together with a different option of the command."""

    flag: str
    reason: str
    # the help text of the error if the command stops, or None if the command drops the option with a warning
    remedy: str | None


def get_other_plot_flag(args: argparse.Namespace) -> str | None:
    """Return the flag of the plot that is not the plot of the bolometric light curves, or None for that plot.

    Such a plot reads the spectra or the light curve files of ARTIS, and no packets files.
    """
    otherplotflags = (
        # main selects the plot in this sequence, e.g. --filter with --colouratpeak gives the plot of --colouratpeak
        *((get_standard_flag(f"--{dest}"), getattr(args, dest)) for dest in PEAKMAGDESTS),
        ("--colouratpeak", args.colouratpeak),
        ("--brightnessattime", args.brightnessattime),
        ("--filter", args.filter),
        ("--colour-evolution", args.colour_evolution),
    )
    return next((flag for flag, isgiven in otherplotflags if isgiven), None)


def get_refused_options(args: argparse.Namespace) -> list[RefusedOption]:
    """Return each option of args that plotlightcurves refuses together with a different option, and the reason.

    The command stops for an option with a remedy, and it drops a different option with a warning. The viewer drops
    each option. Thus the command and the viewer read the same rules.
    """
    refused: list[RefusedOption] = []
    isobserver = args.plotvspecpol is not None
    otherplotflag = get_other_plot_flag(args)
    # resolve_plot_args sets args.gamma for the old spelling, and the message names the option that the user gave
    gammaoption = "--escape-type TYPE_GAMMA" if args.escape_type == "TYPE_GAMMA" else "--gamma"
    # the comoving frame energy of the packets gives a luminosity, which has no magnitude. The virtual packets hold
    # the energy of their observer in the rest frame only. A different plot always refuses --plotcmf. The block of
    # otherplotflag below gives that reason
    if args.plotcmf and otherplotflag is None:
        if args.magnitude:
            refused.append(
                RefusedOption(
                    "--plotcmf",
                    "--plotcmf gives a comoving frame luminosity, which has no magnitude",
                    "Remove --plotcmf or --magnitude",
                )
            )
        elif isobserver:
            refused.append(
                RefusedOption(
                    "--plotcmf",
                    "the virtual packets hold no comoving frame energy, thus --plotcmf draws no curve of an observer",
                    None,
                )
            )
        elif args.use_pellet_decay_time:
            refused.append(
                RefusedOption(
                    "--plotcmf",
                    "--plotcmf bins the comoving frame light curve by the arrival time, and --use-pellet-decay-time"
                    " bins by the decay time. Thus the two curves have different time axes",
                    None,
                )
            )
    pelletremedy = "Remove --plotvspecpol, or remove --topnucs and --use-pellet-decay-time"
    for flag, isgiven in (("--topnucs", args.topnucs), ("--use-pellet-decay-time", args.use_pellet_decay_time)):
        if isgiven and isobserver:
            reason = f"the virtual packets hold no pellet, thus {flag} gives no light curve of an observer"
            refused.append(RefusedOption(flag, reason, pelletremedy))
    if args.gamma and isobserver and otherplotflag is None:
        refused.append(
            RefusedOption(
                "--gamma",
                "ARTIS makes the virtual packets from the r-packets, thus an observer has no gamma-ray light curve",
                f"Remove --plotvspecpol or {gammaoption}",
            )
        )
    if otherplotflag is not None:
        refused.extend(
            RefusedOption(flag, f"{otherplotflag} reads no packets files, thus {flag} has no effect", None)
            for flag, isgiven in (
                ("--frompackets", args.frompackets),
                ("--topnucs", args.topnucs),
                ("--use-pellet-decay-time", args.use_pellet_decay_time),
            )
            if isgiven
        )
        refused.extend(
            RefusedOption(flag, f"{otherplotflag} does not read {option}", f"Remove {option}")
            for flag, option, isgiven in (
                # these plots read the light curves and the spectra of the R-packets in the rest frame
                ("--gamma", gammaoption, args.gamma),
                ("--plotcmf", "--plotcmf", args.plotcmf),
                ("--title", "--title", args.title),
            )
            if isgiven
        )
    elif args.use_pellet_decay_time and not isobserver and not (args.frompackets or args.topnucs):
        refused.append(
            RefusedOption(
                "--use-pellet-decay-time",
                "only the packets give the decay time of a pellet, and the command reads no packets files",
                "Give --frompackets, or remove --use-pellet-decay-time",
            )
        )
    for flag, isgiven in (("--colorbarcostheta", args.colorbarcostheta), ("--colorbarphi", args.colorbarphi)):
        if isgiven and isobserver:
            reason = f"{flag} gives the angles of the direction bins, and vpkt.txt gives the angles of each observer"
            refused.append(RefusedOption(flag, reason, f"Remove --plotvspecpol or {flag}"))
        elif isgiven and otherplotflag == "--colour-evolution":
            refused.append(RefusedOption(flag, f"--colour-evolution does not read {flag}", f"Remove {flag}"))
    if args.plot_hesma_model and otherplotflag != "--filter":
        refused.append(
            RefusedOption(
                "--plot-hesma-model",
                "the HESMA model of --plot-hesma-model gives the magnitudes of bands, and only the plot of the band"
                " light curves shows them",
                # --filter with a different plot flag draws the different plot. get_other_plot_flag gives this rule
                f"Remove {otherplotflag} or --plot-hesma-model"
                if args.filter
                else "Give --filter with the bands of the HESMA model, or remove --plot-hesma-model",
            )
        )
    if otherplotflag not in {None, "--filter", "--colour-evolution"} and args.legendposition != "best":
        refused.append(
            RefusedOption(
                "--legendposition", f"{otherplotflag} does not read --legendposition", "Remove --legendposition"
            )
        )
    refused.extend(get_refused_average_options(args))
    refused.extend(
        RefusedOption(
            flag,
            f"{otherplotflag} and {flag} each make a different plot, and one command makes one of them",
            f"Remove {flag} or {otherplotflag}",
        )
        for flag, isgiven in (
            ("--colouratpeak", args.colouratpeak),
            ("--brightnessattime", args.brightnessattime),
            ("--colour-evolution", args.colour_evolution),
        )
        if isgiven and flag != otherplotflag
    )
    if args.test_viewing_angle_fit and not any(getattr(args, dest) for dest in PEAKMAGDESTS):
        refused.append(
            RefusedOption(
                "--test-viewing-angle-fit",
                "--test-viewing-angle-fit plots the fits of the peak magnitudes, and only a save flag or a scatter"
                " flag makes these fits",
                None,
            )
        )
    return refused


def get_refused_average_options(args: argparse.Namespace) -> list[RefusedOption]:
    """Return each average over an angle that plotlightcurves refuses for the direction bins of args."""
    averageflags = (
        ("--average-over-phi-angle", args.average_over_phi_angle, {"average_over_phi": True}),
        ("--average-over-theta-angle", args.average_over_theta_angle, {"average_over_theta": True}),
    )
    if not args.plotviewingangle:
        return [
            RefusedOption(
                flag, f"{flag} groups the direction bins of --plotviewingangle, and the command gives none", None
            )
            for flag, isgiven, _ in averageflags
            if isgiven
        ]
    if args.colouratpeak:
        return [
            RefusedOption(
                flag, f"--colouratpeak plots each direction bin, and it does not read {flag}", f"Remove {flag}"
            )
            for flag, isgiven, _ in averageflags
            if isgiven
        ]
    refused: list[RefusedOption] = []
    # the virtual packet observers are no direction bins, thus an average does not group them
    if args.plotvspecpol is None:
        for flag, isgiven, averagekwargs in averageflags:
            groupstarts = get_dirbins(**averagekwargs)
            # -1 is the angle average, and -2 selects the first bin of each group
            if isgiven and (
                badbins := [dirbin for dirbin in args.plotviewingangle if dirbin not in {-1, -2, *groupstarts}]
            ):
                refused.append(
                    RefusedOption(
                        flag,
                        f"{flag} gives one curve for each group of direction bins, and the bins"
                        f" {' '.join(str(dirbin) for dirbin in badbins)} start no group",
                        "Give the first bin of each group, e.g. --plotviewingangle"
                        f" {' '.join(map(str, groupstarts[:3]))}, or give --plotviewingangle -2",
                    )
                )
    return refused


def drop_refused_options(
    args: argparse.Namespace, refused: Iterable[RefusedOption], warningformat: str = "{reason}"
) -> None:
    """Give each refused option the value of no selection, and print a warning.

    The value of no selection is 0 for --topnucs and False for a different flag. warningformat makes the text of the
    warning from the fields flag and reason.
    """
    for option in refused:
        print_warning(warningformat.format(flag=option.flag, reason=option.reason))
        # the flag has hyphens, e.g. --use-pellet-decay-time, and the dest has underscores
        setattr(args, option.flag.lstrip("-").replace("-", "_"), 0 if option.flag == "--topnucs" else False)


def check_refused_options(args: argparse.Namespace) -> None:
    """Stop the command for a refused option that has a remedy, and drop each other refused option with a warning."""
    refused = get_refused_options(args)
    for option in refused:
        if option.remedy is not None:
            exit_with_error(option.reason, option.remedy)
    drop_refused_options(args, refused)


def resolve_plot_args(args: argparse.Namespace) -> None:
    """Give args the values that the plot reads: the paths, the time range, the styles, and the output file.

    Each change here also applies to the plot of the viewer, which calls this function for each command.
    """
    args.modelpath = normalize_path_list(args.modelpath)
    # each model selects the points with a mid time in the range, as get_time_range selects timesteps. A range that is
    # clamped to the timesteps of one model would add points of a different model
    apply_time_range_args(args, args.modelpath, clamp_to_timesteps=False)
    resolve_energy_rate_args(args)
    if args.escape_type is not None:
        # -escape_type is the old spelling of --rpkt and --gamma. It reached no reader before, thus
        # -escape_type TYPE_GAMMA gave an R-packet light curve. It names one type, thus it sets one
        args.gamma = args.escape_type == "TYPE_GAMMA"
        args.rpkt = not args.gamma
    check_refused_options(args)
    check_colour_evolution_args(args)

    nmodels = len(args.modelpath)
    args.reflightcurves = makelist(args.reflightcurves)
    args.refspeccolors, args.refspecmarkers = trim_or_pad(
        len(args.reflightcurves), args.refspeccolors, args.refspecmarkers
    )

    # the reference data get black and greys, and the ARTIS models get the colours of the cycle. The
    # -reflightcurves series come after the model paths, thus their greys continue the sequence
    isreference = [path_is_reference_lightcurve(path) for path in args.modelpath]
    seriescolors = resolve_series_styles(
        args,
        [*isreference, *([True] * len(args.reflightcurves))],
        [*trim_or_pad(nmodels, args.color)[0], *args.refspeccolors],
        "label",
        "linestyle",
        "dashes",
        "linewidth",
        "linealpha",
    )
    args.color = seriescolors[:nmodels]
    args.refspeccolors = seriescolors[nmodels:]

    defaultmarkers = ("o", "s", "h")
    args.refspecmarkers = [
        marker or defaultmarkers[i % len(defaultmarkers)] for i, marker in enumerate(args.refspecmarkers)
    ]

    if args.rpkt is False and not args.gamma:
        # if we're not plotting gamma, then we want to plot the r-packets by default
        args.rpkt = True
    if args.topnucs > 0:
        print("Enabling --frompackets because topnucs > 0")
        args.frompackets = True

    if args.residuals is not None and args.residualbaselineseries is None:
        args.residualbaselineseries = 0
    if args.residualbaselineseries is not None:
        check_residual_args(args)

    # the default name says what the figure holds. -o keeps the name that the user gave, thus the
    # plot functions below take the resolved name and do not make one of their own
    if args.filter:
        defaultoutputfile = (
            f"plot{get_filename_part(args.filter[0])}lightcurves.pdf"
            if len(args.filter) == 1
            else "plotlightcurves.pdf"
        )
    elif args.colour_evolution:
        defaultoutputfile = f"plotcolorevolution{get_filename_part('_'.join(args.colour_evolution))}.pdf"
    else:
        defaultoutputfile = "plotlightcurves.pdf"

    args.outputfile = resolve_outputfile(args.outputfile, defaultoutputfile)
