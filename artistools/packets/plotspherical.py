"""Plot packet escape luminosity and estimator values on a sphere of viewing directions."""

import argparse
import math
import typing as t
from collections.abc import Sequence
from pathlib import Path

import matplotlib.figure as mplfig
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import polars as pl
import polars.selectors as cs
from matplotlib.collections import QuadMesh

from artistools.atomic import get_atomic_number
from artistools.atomic import get_elsymbol
from artistools.atomic import get_elsymbolslist
from artistools.atomic import get_lineindices
from artistools.constants import C_cm_per_s
from artistools.constants import day_to_s
from artistools.estimators import scan_estimators
from artistools.misc import addarg_darkmode
from artistools.misc import addarg_data_output
from artistools.misc import addarg_dpi
from artistools.misc import addarg_figscale
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_notitle
from artistools.misc import addarg_output
from artistools.misc import addarg_show
from artistools.misc import addarg_timeminmax
from artistools.misc import addarg_timestep
from artistools.misc import addarg_verbose
from artistools.misc import exit_with_error
from artistools.misc import format_frame_path
from artistools.misc import gaussian_filter_wrap
from artistools.misc import get_escaped_arrivalrange
from artistools.misc import get_phi_bin_edges_ascending
from artistools.misc import get_timestep_times
from artistools.misc import output_data
from artistools.misc import parse_cli_args
from artistools.misc import parse_range_list
from artistools.misc import positive_int_arg
from artistools.misc import print_theta_phi_definitions
from artistools.misc import print_warning
from artistools.misc import raise_if_frame_paths_repeat
from artistools.misc import resolve_frameset_paths
from artistools.misc import time_days_arg
from artistools.packets.core import add_derived_columns_lazy
from artistools.packets.core import addarg_maxpacketfiles
from artistools.packets.core import bin_packet_directions_polars
from artistools.packets.core import scan_packets
from artistools.plottools import ExponentLabelFormatter
from artistools.plottools import FIGWIDTH_INCHES
from artistools.plottools import save_figure
from artistools.plottools import set_mpl_style

if t.TYPE_CHECKING:
    from artistools.misc import FrameSet

DEFAULT_PLOTVARS = ("luminosity", "emvelocityoverc", "emlosvelocityoverc")

PLOTVARS = (*DEFAULT_PLOTVARS, "emvelocityoverc_sigma", "temperature", "temperature_sigma")


def parse_plotvar(plotvar: str) -> str:
    """Return the name of a plot variable, or reject a name that is not one.

    The choices of argparse cannot hold nnelement_ and every element symbol, thus this validator
    stands in for them.
    """
    if plotvar in PLOTVARS or (
        plotvar.startswith("nnelement_") and get_atomic_number(plotvar.removeprefix("nnelement_")) > 0
    ):
        return plotvar

    msg = f"'{plotvar}' is not a plot variable. Give one of {', '.join(PLOTVARS)}, or nnelement_ and an element symbol"
    raise argparse.ArgumentTypeError(msg)


def resolve_time_range(
    modelpath: str | Path, dfpackets: pl.LazyFrame, timemindays: float | None, timemaxdays: float | None
) -> tuple[float, float]:
    """Return the time range of one direction map, with the valid observable range as the default."""
    _, tmin_d_valid, tmax_d_valid = get_escaped_arrivalrange(modelpath)
    if tmin_d_valid is None or tmax_d_valid is None:
        print_warning("The observer never gets light from the entire ejecta. Plotting the packets anyway")
        # a requested time applies here as well, or each frame of --makegif and -timestep would show every packet
        if timemindays is None or timemaxdays is None:
            packettmin, packettmax = (
                dfpackets.select(tmin=pl.col("t_arrive_d").min(), tmax=pl.col("t_arrive_d").max()).collect().row(0)
            )
            if packettmin is None or packettmax is None:
                msg = "No packet gives an arrival time. Give --timemin and --timemax."
                raise ValueError(msg)
            timemindays = float(packettmin) if timemindays is None else timemindays
            if timemaxdays is None:
                # The upper limit is open. Include the last packet when it gives this limit.
                timemaxdays = math.nextafter(packettmax, math.inf) if packettmax > timemindays else float(packettmax)
        return float(timemindays), float(timemaxdays)

    if timemindays is None:
        print(f"Setting timemindays to start of valid observable range {tmin_d_valid:.2f} d")
        timemindays = tmin_d_valid
    elif timemindays < tmin_d_valid:
        print_warning(
            f"timemindays {timemindays} is too early for light to travel from the entire ejecta ({tmin_d_valid:.2f} d)"
        )

    if timemaxdays is None:
        print(f"Setting timemaxdays to end of valid observable range {tmax_d_valid:.2f} d")
        timemaxdays = tmax_d_valid
    elif timemaxdays > tmax_d_valid:
        print_warning(
            f"timemaxdays {timemaxdays} is too late to receive light from the entire ejecta ({tmax_d_valid:.2f} d)"
        )

    return timemindays, timemaxdays


def bin_packets_by_direction(
    modelpath: str | Path,
    dfpackets: pl.LazyFrame,
    nprocs_read: int,
    timeranges: Sequence[tuple[float, float]],
    nphibins: int,
    ncosthetabins: int,
    plotvars: Sequence[str],
    dfestimators: pl.LazyFrame | None = None,
    atomic_number: int | None = None,
    ion_stage: int | None = None,
) -> tuple[pl.DataFrame, str]:
    """Return each plot variable in each direction bin of each time range, and the packet selection condition.

    The frame holds one row for each direction bin of each time range. The timebin column gives the
    index of the time range. Each packet takes the first distinct range that holds it, thus two
    frames with the same range get the same map.
    """
    condition = ""

    distinctranges = list(dict.fromkeys(timeranges))
    rangebinexpr = pl.lit(None, dtype=pl.Int32)
    for rangebin, (timemindays, timemaxdays) in reversed(list(enumerate(distinctranges))):
        if not 0 < timemaxdays - timemindays < math.inf:
            msg = f"The interval must have a positive finite width. The limits are {timemindays} and {timemaxdays} d."
            raise ValueError(msg)
        inrange = pl.col("t_arrive_d").cast(pl.Float64).is_between(timemindays, timemaxdays, closed="left")
        rangebinexpr = pl.when(inrange).then(pl.lit(rangebin, dtype=pl.Int32)).otherwise(rangebinexpr)

    dfpackets = dfpackets.with_columns(rangebin=rangebinexpr).filter(pl.col("rangebin").is_not_null())

    dfpackets = bin_packet_directions_polars(
        dfpackets=dfpackets, nphibins=nphibins, ncosthetabins=ncosthetabins, phibintype="phibinmonotonicasc"
    )

    def energyweightedmean(var: str) -> pl.Expr:
        """Return the mean of a column over a direction bin, with the packet energy as the weight.

        A packet that matched no estimator row holds a null value. The numerator passes over such a
        row, thus the denominator holds only the weights of the rows that have a value.
        """
        weight = pl.when(pl.col(var).is_finite()).then(pl.col("e_rf").cast(pl.Float64))
        return (pl.col(var) * weight).sum() / weight.sum()

    def energyweightedstd(var: str) -> pl.Expr:
        """Return the standard deviation of a column over a direction bin, with the energy as the weight.

        The mean of each bin uses the energy as the weight, thus the standard deviation must use the
        same weight. A plain std() gave each packet the same weight, which does not agree with the mean.
        """
        weight = pl.when(pl.col(var).is_finite()).then(pl.col("e_rf").cast(pl.Float64))
        meansquare = (pl.col(var).cast(pl.Float64).pow(2) * weight).sum() / weight.sum()
        squaremean = energyweightedmean(var).pow(2)

        # a rounding error can make the difference of two almost equal numbers negative. pl.max_horizontal gives 0 for a
        # NaN, but clip keeps it, thus a bin with no value stays blank
        return (meansquare - squaremean).clip(lower_bound=0.0).sqrt()

    aggs = []
    if nnelement_vars := [var for var in plotvars if var.startswith("nnelement_")]:
        aggs += [energyweightedmean(var).alias(var) for var in nnelement_vars]

    if "emvelocityoverc" in plotvars:
        aggs.append((energyweightedmean("emission_velocity") / C_cm_per_s).alias("emvelocityoverc"))

    if "emvelocityoverc_sigma" in plotvars:
        aggs.append((energyweightedstd("emission_velocity") / C_cm_per_s).alias("emvelocityoverc_sigma"))

    if "emlosvelocityoverc" in plotvars:
        aggs.append((energyweightedmean("emission_velocity_lineofsight") / C_cm_per_s).alias("emlosvelocityoverc"))

    if "luminosity" in plotvars:
        inverse_solidangle_fraction = nphibins * ncosthetabins
        # the width of the time range differs by time bin, thus the division comes after the join below
        aggs.append((pl.col("e_rf").sum() / nprocs_read * inverse_solidangle_fraction).alias("luminosity"))

    if "temperature" in plotvars or "temperature_sigma" in plotvars or nnelement_vars:
        assert dfestimators is not None
        # select only the variables that this plot draws. A null in a column that no plot
        # variable names then cannot remove a row
        wants_temperature = "temperature" in plotvars or "temperature_sigma" in plotvars
        estimatorvars = ["TR", *nnelement_vars] if wants_temperature else nnelement_vars
        dfestimators = (
            dfestimators
            .select(["timestep", "modelgridindex", *estimatorvars])
            .drop_nulls()
            .rename({"timestep": "em_timestep", "modelgridindex": "em_modelgridindex"})
        )
        dfpackets = dfpackets.join(
            dfestimators, on=["em_timestep", "em_modelgridindex"], how="left", maintain_order="left"
        )

    if "temperature" in plotvars:
        aggs.append(energyweightedmean("TR").alias("temperature"))

    if "temperature_sigma" in plotvars:
        aggs.append(energyweightedstd("TR").alias("temperature_sigma"))

    if atomic_number is not None or ion_stage is not None:
        elem_cond = [f"Z={atomic_number} {get_elsymbol(atomic_number)}"] if atomic_number is not None else []
        ion_stage_cond = [f"ion stage {ion_stage}"] if ion_stage is not None else []
        condition = " ".join(["last emitted/absorbed by", *elem_cond, *ion_stage_cond])
        print(f"Including only packets {condition}")
        selected_emtypes = get_lineindices(
            modelpath,
            [atomic_number] if atomic_number is not None else None,
            [ion_stage] if ion_stage is not None else None,
        )
        dfpackets = dfpackets.filter(
            pl.col("emissiontype").is_in(selected_emtypes.implode())
            | pl.col("absorption_type").is_in(selected_emtypes.implode())
        )

    aggs.append(pl.len().alias("count"))
    dfdirbins = dfpackets.group_by(["rangebin", "costhetabin", "phibinmonotonicasc"]).agg(aggs)

    if "luminosity" in plotvars:
        dfrangewidths = pl.LazyFrame(
            {
                "rangebin": range(len(distinctranges)),
                "rangewidth_d": [timemaxdays - timemindays for timemindays, timemaxdays in distinctranges],
            },
            schema={"rangebin": pl.Int32, "rangewidth_d": pl.Float64},
        )
        dfdirbins = dfdirbins.join(dfrangewidths, on="rangebin", how="left", maintain_order="left").with_columns(
            luminosity=pl.col("luminosity") / pl.col("rangewidth_d") / day_to_s
        )

    dfdirbins = dfdirbins.select(["rangebin", "costhetabin", "phibinmonotonicasc", "count", *plotvars])

    ndirbins = nphibins * ncosthetabins
    alldirbins = (
        pl
        .LazyFrame(
            {
                "timebin": range(len(timeranges)),
                "rangebin": [distinctranges.index(timerange) for timerange in timeranges],
            },
            schema={"timebin": pl.Int32, "rangebin": pl.Int32},
        )
        .join(
            pl.LazyFrame(
                {
                    "phibinmonotonicasc": [d % nphibins for d in range(ndirbins)],
                    "costhetabin": [d // nphibins for d in range(ndirbins)],
                },
                schema={"phibinmonotonicasc": pl.Int32, "costhetabin": pl.Int32},
                orient="col",
            ),
            how="cross",
            maintain_order="left",
        )
        .join(dfdirbins, how="left", on=["rangebin", "costhetabin", "phibinmonotonicasc"], maintain_order="left")
        .drop("rangebin")
        # a bin that received no packet has a count of zero and, for a sum over the packets, a
        # luminosity of zero. Every other variable is a mean over the packets, thus it stays null.
        # The plot then leaves such a bin blank, unless -gaussian_sigma smooths the neighbours in
        .with_columns(cs.by_name("count", "luminosity", require_all=False).fill_null(0))
        .sort(["timebin", "costhetabin", "phibinmonotonicasc"])
    ).collect()

    return alldirbins, condition


def get_rows_across_pole(rows: npt.NDArray[np.float64], nphibins: int) -> npt.NDArray[np.float64]:
    """Return the rows with each phi bin moved to phi + pi.

    For an odd nphibins, phi + pi is the edge between two bins. Thus each bin gets the mean of these two bins.
    """
    rows_across = np.roll(rows, nphibins // 2, axis=1)
    if nphibins % 2 == 1:
        rows_across = 0.5 * (rows_across + np.roll(rows, nphibins // 2 + 1, axis=1))
    return rows_across


def smooth_direction_map(data: npt.NDArray[np.float64], sigma_bins: float, nphibins: int) -> npt.NDArray[np.float64]:
    """Return the map of (cos theta, phi) bins smoothed with a Gaussian of sigma_bins bins.

    The phi axis wraps around, but the cos theta axis does not wrap. The row beyond a pole is the row on the
    other side of that pole. That row is the same ring of cos theta bins at phi + pi. The pad holds these rows,
    thus the filter, which wraps both axes, blends no pole with the opposite pole.
    """
    padrows = int(4.0 * sigma_bins + 0.5) + 1
    padded = np.pad(data, ((padrows, padrows), (0, 0)), mode="symmetric")
    padded[:padrows] = get_rows_across_pole(padded[:padrows], nphibins)
    padded[-padrows:] = get_rows_across_pole(padded[-padrows:], nphibins)
    return gaussian_filter_wrap(padded, sigma_bins)[padrows:-padrows]


def get_map_columns(nphibins: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int_]]:
    """Return the longitude edges of the columns of the map, and the ascending phi bin of each column.

    The longitude runs from -pi to +pi with phi = 0 at the centre, thus a phi above pi goes to the left half. For
    an odd nphibins, one phi bin holds phi = pi. That bin gives the first column and the last column.
    """
    phiedges = get_phi_bin_edges_ascending(nphibins)
    # compare the indices and not the angles, because the rounding error of an edge at pi can put it on either side
    edgeindex = np.arange(nphibins + 1)
    longitude_edges = np.concatenate((
        [-np.pi],
        phiedges[2 * edgeindex > nphibins] - 2 * np.pi,
        phiedges[(edgeindex > 0) & (2 * edgeindex < nphibins)],
        [np.pi],
    ))
    phibins = edgeindex[:-1]
    column_phibins = np.concatenate((phibins[2 * (phibins + 1) > nphibins], phibins[2 * phibins < nphibins]))
    return longitude_edges, column_phibins


def plot_spherical(
    dirbins: pl.DataFrame,
    plotvars: Sequence[str],
    nphibins: int,
    ncosthetabins: int,
    gaussian_sigma: int | None = None,
    figscale: float = 1.0,
    cmap: str | None = None,
    phireverse: bool = False,
) -> tuple[mplfig.Figure, t.Any]:
    """Plot each plot variable of one time range on a sphere of viewing directions, and return the figure and axes.

    dirbins holds the rows of one time range of the frame that bin_packets_by_direction returns.
    """
    print(f"Packets plotted: {dirbins.select('count').sum().item(0, 0):.1e}")

    phigrid, column_phibins = get_map_columns(nphibins)
    if phireverse:
        phigrid = -phigrid  # reverse the phi direction

    # costhetabin zero is (0,0,-1) so theta angle
    costhetagrid = np.linspace(-1, 1, ncosthetabins + 1, endpoint=True, dtype=np.float64)
    # for Molleweide projection, theta range is [-pi/2, +pi/2]
    thetagrid = np.pi / 2 - np.arccos(costhetagrid)

    meshgrid_phi, meshgrid_theta = np.meshgrid(phigrid, thetagrid)

    xwidth = figscale * FIGWIDTH_INCHES
    fig, axes = plt.subplots(
        len(plotvars),
        1,
        figsize=(xwidth, xwidth * 0.715 * len(plotvars)),
        subplot_kw={"projection": "mollweide"},
        layout="constrained",
        gridspec_kw={"wspace": 0.0, "hspace": 0.0},
    )

    if len(plotvars) == 1:
        axes = np.array([axes])

    assert isinstance(axes, np.ndarray)

    for ax, plotvar in zip(axes, plotvars, strict=False):
        data = dirbins.get_column(plotvar).to_numpy().reshape((ncosthetabins, nphibins))

        if gaussian_sigma is not None and gaussian_sigma > 0:
            data = smooth_direction_map(data, gaussian_sigma / 360 * nphibins, nphibins)

        colormesh = ax.pcolormesh(meshgrid_phi, meshgrid_theta, data[:, column_phibins], rasterized=True, cmap=cmap)

        match plotvar:
            case "emlosvelocityoverc":
                colorbartitle = r"Mean line of sight velocity [c]"
            case "emvelocityoverc":
                colorbartitle = r"Last interaction ejecta velocity [c]"
            case "emvelocityoverc_sigma":
                colorbartitle = r"Last interaction ejecta velocity standard deviation [c]"
            case "luminosity":
                colorbartitle = r"Radiant intensity $\cdot\,4π$ [{}erg/s]"
            case "temperature":
                colorbartitle = r"Temperature [{}K]"
            case "temperature_sigma":
                colorbartitle = r"Temperature standard deviation [{}K]"
            case s if s.startswith("nnelement_"):
                elemsymbol = s.split("_", maxsplit=1)[1]
                colorbartitle = f"Number density of {elemsymbol} " + r"[{}/cm³]"
            case _:
                msg = f"Unknown plotvar {plotvar}"
                raise AssertionError(msg)

        cbar = fig.colorbar(colormesh, location="bottom", pad=0.03, ax=ax, shrink=0.95)
        cbar.outline.set_linewidth(0)
        cbar.ax.tick_params(axis="both", direction="out")
        cbar.ax.xaxis.set_ticks_position("top")
        cbar.ax.set_xlabel(colorbartitle)
        cbar.ax.xaxis.set_label_position("top")
        if r"{}" in colorbartitle:
            cbar.ax.xaxis.set_major_formatter(ExponentLabelFormatter(colorbartitle))

        ax.axis("off")

    return fig, axes


def get_map_table(axes: t.Any, plotvars: Sequence[str], nphibins: int, timerange: tuple[float, float]) -> pl.DataFrame:
    """Return one row for each pixel of the maps of one time range, with one column for each plot variable.

    The table reads the mesh of each map from its axes, thus it holds the values after --gaussian-sigma. A bin with no
    value, which the map leaves blank, gives a null value. The longitude is the horizontal coordinate of the map, from
    -pi to +pi with phi = 0 at the centre. --phireverse changes its sign. The cos theta edges give the vertical
    coordinate, because the latitude of the map is arcsin(cos theta).
    """
    _, column_phibins = get_map_columns(nphibins)
    valuecolumns: dict[str, npt.NDArray[np.float64]] = {}
    pixeledges: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None
    for ax, plotvar in zip(axes, plotvars, strict=False):
        colormesh = next(artist for artist in ax.collections if isinstance(artist, QuadMesh))
        values = np.ma.filled(np.ma.asarray(colormesh.get_array(), dtype=np.float64), np.nan)
        match plotvar:
            case "luminosity":
                colname = "luminosity_erg_per_s"
            case "temperature" | "temperature_sigma":
                colname = f"{plotvar}_K"
            case s if s.startswith("nnelement_"):
                colname = f"{plotvar}_per_cm3"
            case _:
                colname = plotvar
        valuecolumns[colname] = values.ravel()
        if pixeledges is None:
            vertices = np.asarray(colormesh.get_coordinates(), dtype=np.float64)
            pixeledges = (vertices[0, :, 0], vertices[:, 0, 1])

    assert pixeledges is not None
    longitude_edges, latitude_edges = pixeledges
    nrows, ncolumns = len(latitude_edges) - 1, len(longitude_edges) - 1
    rowindex, columnindex = np.divmod(np.arange(nrows * ncolumns), ncolumns)
    costheta_edges = np.sin(latitude_edges)
    return pl.DataFrame({
        "timemin_days": np.full(nrows * ncolumns, timerange[0]),
        "timemax_days": np.full(nrows * ncolumns, timerange[1]),
        "costhetabin": rowindex,
        "phibinmonotonicasc": column_phibins[columnindex],
        "costheta_lower": costheta_edges[rowindex],
        "costheta_upper": costheta_edges[rowindex + 1],
        "longitude_lower_rad": np.minimum(longitude_edges[columnindex], longitude_edges[columnindex + 1]),
        "longitude_upper_rad": np.maximum(longitude_edges[columnindex], longitude_edges[columnindex + 1]),
        **valuecolumns,
    }).fill_nan(None)


def write_frames(
    args: argparse.Namespace,
    dfdirbins: pl.DataFrame,
    condition: str,
    time_ranges: Sequence[tuple[float | None, float | None, str]],
    timeranges: Sequence[tuple[float, float]],
    frameset: "FrameSet",
    framepaths: Sequence[str],
) -> tuple[list[str], list[pl.DataFrame]]:
    """Draw and save the figure of each time range, and return the paths of the frames and the tables of the maps.

    framepaths gives the path of each frame. The tables are empty unless --print-data or --write-data asks for them.
    """
    makestables = getattr(args, "print_data", False) or getattr(args, "write_data", False)
    outputfilenames: list[str] = []
    dfmaptables: list[pl.DataFrame] = []
    ndecimals = get_time_decimals(timeranges)
    for timebin, ((_tstart, _tend, label), timerange, outfilename) in enumerate(
        zip(time_ranges, timeranges, framepaths, strict=True)
    ):
        # the resolved range, not the requested one: resolve_time_range replaces a bound that the
        # command line left open, thus a requested bound can be absent and can name another time
        timetext = f"{timerange[0]:.{ndecimals}f}-{timerange[1]:.{ndecimals}f} days"
        print(f"Plotting spherical map for {timetext} {label}")
        fig, axes = plot_spherical(
            dfdirbins.filter(pl.col("timebin") == timebin),
            plotvars=args.plotvars,
            nphibins=args.nphibins,
            ncosthetabins=args.ncosthetabins,
            gaussian_sigma=args.gaussian_sigma,
            cmap=args.cmap,
            figscale=args.figscale,
            phireverse=args.phireverse,
        )
        if makestables:
            dfmaptables.append(get_map_table(axes, args.plotvars, args.nphibins, timerange))

        if not args.notitle:
            axes[0].set_title(f"{timetext}{f' ({condition})' if condition else ''}", loc="left", pad=0)

        save_figure(fig, outfilename, dpi=args.dpi, pad_inches=0.0, args=args, isframe=frameset.combines)

        outputfilenames.append(outfilename)

    return outputfilenames, dfmaptables


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_modelpath(parser, positional=True, default=Path())
    addarg_timestep(parser)
    addarg_timeminmax(parser)
    # --explain reads this value, because the command selects the exact days of the user
    parser.set_defaults(clamptimerange=False)
    # the old spellings stay as aliases, because a script and a note hold them. SUPPRESS keeps the
    # help text to one spelling
    parser.add_argument("-tmin", dest="timemin", type=time_days_arg, help=argparse.SUPPRESS)
    parser.add_argument("-tmax", dest="timemax", type=time_days_arg, help=argparse.SUPPRESS)
    parser.add_argument("-nphibins", type=positive_int_arg, default=64, help="The number of azimuthal bins")
    parser.add_argument("-ncosthetabins", type=positive_int_arg, default=32, help="The number of polar angle bins")
    addarg_maxpacketfiles(parser)
    parser.add_argument(
        "-gaussian_sigma",
        type=int,
        default=None,
        help=(
            "Smooth the map with a Gaussian of this width in degrees of phi. The cos(theta) axis takes the same"
            " number of bins, and a cos(theta) bin spans a different angle"
        ),
    )
    parser.add_argument(
        "-plotvars",
        default=list(DEFAULT_PLOTVARS),
        type=parse_plotvar,
        nargs="+",
        help=(
            f"Variables to plot: {', '.join(PLOTVARS)}, or nnelement_ and an element symbol for the number"
            " density of that element, e.g. nnelement_Fe"
        ),
    )
    packetfilterhelp = (
        "The map then holds the packets whose last emission or last absorption was in a bound-bound line of {}."
        " A bound-free emission does not count"
    )
    parser.add_argument("-elem", type=str, default=None, help=packetfilterhelp.format("this element symbol, e.g. Fe"))
    parser.add_argument(
        "-atomic_number",
        type=int,
        default=None,
        help=packetfilterhelp.format("the element of this atomic number, e.g. 26. Give --elem or --atomic-number"),
    )
    parser.add_argument(
        "-ion_stage", type=int, default=None, help=packetfilterhelp.format("this ionisation stage, e.g. 2 for Fe II")
    )
    parser.add_argument("-cmap", default=None, type=str, help="Matplotlib colour map name")

    addarg_figscale(parser)

    parser.add_argument("--makegif", action="store_true", help="Make a gif with time evolution")

    addarg_notitle(parser)
    addarg_show(parser)
    addarg_darkmode(parser)
    addarg_verbose(parser)
    addarg_dpi(parser, default=300)
    addarg_data_output(parser)

    parser.add_argument("--phireverse", action="store_true", help="Reverse the phi direction")

    addarg_output(
        parser,
        kind="file",
        helptext="Filename for plot output file. The suffix of the name sets the format, e.g. .pdf or .png",
    )

    parser.add_argument(
        "-format",
        default="pdf",
        choices=["pdf", "png"],
        help="Set format of output plot files that take the default name. A name from -o keeps its own suffix",
    )
    # the older short form. The help gives -f one meaning, --force, as rm -f does
    parser.add_argument("-f", dest="format", choices=["pdf", "png"], help=argparse.SUPPRESS)


def check_estimator_columns(dfestimators: pl.LazyFrame, plotvars: Sequence[str]) -> None:
    """Stop with an error if the estimators do not give a column of an nnelement_ plot variable."""
    estimatorcolumns = dfestimators.collect_schema().names()
    if missing := [var for var in plotvars if var.startswith("nnelement_") and var not in estimatorcolumns]:
        elementcolumns = [column for column in estimatorcolumns if column.startswith("nnelement_")]
        exit_with_error(
            f"The estimators of the model give no {', '.join(missing)}",
            f"Give the variable of an element of the model: {', '.join(elementcolumns)}"
            if elementcolumns
            else f"These estimators hold the density of no element. Give one of {', '.join(PLOTVARS)}",
        )


def get_requested_time_ranges(args: argparse.Namespace) -> list[tuple[float | None, float | None, str]]:
    """Return the requested time range and the label of each frame.

    --timestep gives one frame for each timestep, also with --makegif. Without --timestep, --makegif gives one frame
    for each timestep inside --timemin and --timemax. Without --timestep and --makegif, the command draws one frame
    from --timemin to --timemax, and a bound of None takes the valid range of the observer.
    """
    tstarts = get_timestep_times(args.modelpath, loc="start")
    tends = [*tstarts[1:], get_timestep_times(args.modelpath, loc="end")[-1]]
    if args.timestep is not None:
        timesteps = parse_range_list(str(args.timestep), dictvars={"last": len(tstarts) - 1})
        if outofrange := [ts for ts in timesteps if not 0 <= ts < len(tstarts)]:
            exit_with_error(
                f"--timestep gives {outofrange}, but the model has the timesteps 0 to {len(tstarts) - 1}",
                "Give timesteps in that range",
            )
    elif args.makegif:
        timesteps = [
            ts
            for ts, (tstart, tend) in enumerate(zip(tstarts, tends, strict=True))
            if (args.timemin is None or tstart >= args.timemin) and (args.timemax is None or tend <= args.timemax)
        ]
        if not timesteps:
            exit_with_error(
                "No timestep is inside --timemin and --timemax, thus the gif has no frame",
                f"The timesteps of the model go from {tstarts[0]:.2f} to {tends[-1]:.2f} days",
            )
    else:
        return [(args.timemin, args.timemax, "")]
    return [(tstarts[ts], tends[ts], f"timestep {ts}") for ts in timesteps]


def get_time_decimals(timeranges: Sequence[tuple[float, float]]) -> int:
    """Return the smallest number of decimals, from 2 to 6, that gives each time range its own text.

    A short timestep can have the times of a different timestep to two decimals.
    """
    return next(
        (
            ndecimals
            for ndecimals in range(2, 6)
            if len({f"{tmin:.{ndecimals}f}-{tmax:.{ndecimals}f}" for tmin, tmax in timeranges}) == len(timeranges)
        ),
        6,
    )


def get_frame_paths(
    args: argparse.Namespace, timeranges: Sequence[tuple[float, float]], outformat: str
) -> tuple["FrameSet", list[str]]:
    """Return the frame set and the path of each frame, or raise a ValueError for a repeated path."""
    ndecimals = get_time_decimals(timeranges)
    # one product comes out of the frames of a gif, thus the frames land beside it
    frameset = resolve_frameset_paths(
        args.outputfile,
        framecount=len(timeranges),
        framename=f"plotspherical_{{timemindays:.{ndecimals}f}}-{{timemaxdays:.{ndecimals}f}}d.{{outformat}}",
        productname="sphericalplot.gif" if args.makegif else None,
        combines=args.makegif,
        gifduration=1000 / 1.5,
    )
    framepaths = [
        format_frame_path(frameset.frametemplate, timemindays=tmin, timemaxdays=tmax, outformat=outformat)
        for tmin, tmax in timeranges
    ]
    raise_if_frame_paths_repeat(
        framepaths, "Give -o a name with a field that differs for each frame, e.g. -o 'frame_{timemindays:.3f}.pdf'"
    )
    return frameset, framepaths


def main(args: argparse.Namespace | None = None, argsraw: list[str] | None = None, **kwargs: t.Any) -> None:
    """Plot direction maps based on escaped packets."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    if args.elem is not None:
        if args.atomic_number is not None:
            exit_with_error("Give one of --elem and --atomic-number", "Both select the element of the packets")
        args.atomic_number = get_atomic_number(args.elem)
        if args.atomic_number < 1:
            exit_with_error(f"--elem {args.elem} is not an element symbol", "Give a symbol, e.g. --elem Fe")
    maxatomicnumber = len(get_elsymbolslist()) - 1
    if args.atomic_number is not None and not 1 <= args.atomic_number <= maxatomicnumber:
        exit_with_error(
            f"No element has the atomic number {args.atomic_number}", f"Give a number from 1 to {maxatomicnumber}"
        )

    set_mpl_style()

    dfestimators = (
        scan_estimators(modelpath=args.modelpath, verbose=args.verbose)
        if any(var in {"temperature", "temperature_sigma"} or var.startswith("nnelement_") for var in args.plotvars)
        else None
    )
    if dfestimators is not None:
        check_estimator_columns(dfestimators, args.plotvars)

    nprocs_read, dfpackets = scan_packets(
        args.modelpath, args.maxpacketfiles, packet_type="TYPE_ESCAPE", escape_type="TYPE_RPKT"
    )
    dfpackets = add_derived_columns_lazy(dfpackets, modelpath=args.modelpath)

    time_ranges = get_requested_time_ranges(args)
    outformat = "png" if args.makegif else args.format or "pdf"

    print_theta_phi_definitions()

    timeranges = [resolve_time_range(args.modelpath, dfpackets, tstart, tend) for tstart, tend, _ in time_ranges]
    frameset, framepaths = get_frame_paths(args, timeranges, outformat)

    dfdirbins, condition = bin_packets_by_direction(
        modelpath=args.modelpath,
        dfpackets=dfpackets,
        dfestimators=dfestimators,
        nprocs_read=nprocs_read,
        timeranges=timeranges,
        nphibins=args.nphibins,
        ncosthetabins=args.ncosthetabins,
        atomic_number=args.atomic_number,
        ion_stage=args.ion_stage,
        plotvars=args.plotvars,
    )

    outputfilenames, dfmaptables = write_frames(
        args, dfdirbins, condition, time_ranges, timeranges, frameset, framepaths
    )
    productpath = frameset.finish(outputfilenames, args)
    if dfmaptables:
        # every frame has the same grid, thus one table holds the maps of all the frames
        output_data(args, {"": pl.concat(dfmaptables)}, productpath or outputfilenames[0])
