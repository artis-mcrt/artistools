"""Functions for plotting artis estimators and internal structure.

Examples are temperatures, populations, heating/cooling rates.
"""

import argparse
import contextlib
import math
import re
import shlex
import string
import typing as t
from collections.abc import Collection
from collections.abc import Mapping
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import matplotlib as mpl
import matplotlib.axes as mplax
import matplotlib.colors as mc
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from polars import selectors as cs

from artistools.atomic import decode_roman_numeral
from artistools.atomic import get_atomic_number
from artistools.atomic import get_composition_data
from artistools.atomic import get_elsymbol
from artistools.atomic import get_elsymbolslist
from artistools.atomic import get_ion_levels
from artistools.atomic import get_ion_tuple
from artistools.atomic import get_ionstring
from artistools.constants import C_cm_per_s
from artistools.constants import day_to_s
from artistools.constants import km_to_cm
from artistools.constants import Msun_to_g
from artistools.estimators.core import describe_columns
from artistools.estimators.core import get_averageexcitation
from artistools.estimators.core import get_cell_selection_description
from artistools.estimators.core import get_cells_along_axis
from artistools.estimators.core import get_cells_of_slice
from artistools.estimators.core import get_description
from artistools.estimators.core import get_levelpop_modeldata
from artistools.estimators.core import get_temperature_limits
from artistools.estimators.core import get_units
from artistools.estimators.core import get_units_string
from artistools.estimators.core import get_variable
from artistools.estimators.core import get_varname_formatted
from artistools.estimators.core import join_cell_modeldata
from artistools.estimators.core import parse_slice_argument
from artistools.estimators.core import PREFIX_GROUPS
from artistools.estimators.core import scan_estimators
from artistools.estimators.core import search_variables
from artistools.estimators.core import split_species_suffix
from artistools.estimators.core import summarise_columns
from artistools.estimators.core import VARIABLES
from artistools.estimators.estimators_classic import has_classic_estimator_format
from artistools.estimators.plotitems import could_be_ion
from artistools.estimators.plotitems import DIRECTIVES
from artistools.estimators.plotitems import evaluate_expression_text
from artistools.estimators.plotitems import get_column_name
from artistools.estimators.plotitems import get_directive_name
from artistools.estimators.plotitems import get_evaluated_expression_problem
from artistools.estimators.plotitems import get_input_columns
from artistools.estimators.plotitems import get_iontuple
from artistools.estimators.plotitems import get_iontuple_sortkey
from artistools.estimators.plotitems import get_item_directive
from artistools.estimators.plotitems import get_series_name
from artistools.estimators.plotitems import get_series_variables
from artistools.estimators.plotitems import get_styles_of_subplots
from artistools.estimators.plotitems import is_expression_item
from artistools.estimators.plotitems import is_ionseriestype
from artistools.estimators.plotitems import is_seriestype
from artistools.estimators.plotitems import is_valid_ion
from artistools.estimators.plotitems import normalise_plotitems
from artistools.estimators.plotitems import resolve_item_alias
from artistools.estimators.plotitems import SERIES_LINESTYLES
from artistools.estimators.plotitems import SERIES_STYLE_MARK
from artistools.estimators.plotitems import SERIESTYPES
from artistools.estimators.plotitems import split_plotitem_styles
from artistools.estimators.plotitems import VARIABLE_ALIASES
from artistools.inputmodel import get_cell_direction_selection
from artistools.inputmodel import get_spherical_image_cell_indices
from artistools.inputmodel import get_spherical_slice_velocity_cmps
from artistools.inputmodel import resolve_cell_direction_range
from artistools.misc import addarg_axislimits
from artistools.misc import addarg_celldirectionrange
from artistools.misc import addarg_darkmode
from artistools.misc import addarg_data_output
from artistools.misc import addarg_dpi
from artistools.misc import addarg_figscale
from artistools.misc import addarg_filter
from artistools.misc import addarg_labelfontsize
from artistools.misc import addarg_legend
from artistools.misc import addarg_modelgridindex
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_notitle
from artistools.misc import addarg_output
from artistools.misc import addarg_positional_items
from artistools.misc import addarg_show
from artistools.misc import addarg_sliceaxis
from artistools.misc import addarg_timedays
from artistools.misc import addarg_timeminmax
from artistools.misc import addarg_timestep
from artistools.misc import addarg_verbose
from artistools.misc import arggroup
from artistools.misc import artis_subfolders
from artistools.misc import dashes_arg
from artistools.misc import exit_with_error
from artistools.misc import folder_is_artis_model
from artistools.misc import format_cell_direction_range
from artistools.misc import format_frame_path
from artistools.misc import get_bin_index_expr
from artistools.misc import get_filterfunc
from artistools.misc import get_model_coordinates
from artistools.misc import get_model_name
from artistools.misc import get_time_range
from artistools.misc import get_time_range_text
from artistools.misc import get_timestep_time
from artistools.misc import get_timestep_times
from artistools.misc import has_mirror_plane
from artistools.misc import is_plain_value
from artistools.misc import item_names_a_folder
from artistools.misc import on_model_host
from artistools.misc import output_data
from artistools.misc import parse_cli_args
from artistools.misc import path_is_codecomparison
from artistools.misc import positive_float_arg
from artistools.misc import print_detail
from artistools.misc import print_modelpath
from artistools.misc import print_product
from artistools.misc import print_warning
from artistools.misc import raise_if_frame_paths_repeat
from artistools.misc import require_cartesian3d_model
from artistools.misc import resolve_frameset_paths
from artistools.misc import resolve_positional_modelpath
from artistools.misc import resolve_slice_axis
from artistools.misc import scan_timesteps
from artistools.misc import SERIES_STYLE_KEYS
from artistools.misc import SPHERICAL_EDGE_COORDINATES
from artistools.misc import suggest_names
from artistools.nltepops import has_nlte_populations
from artistools.nltepops import read_nltepops
from artistools.nltepops import texifyconfiguration
from artistools.plottools import get_drawn_values
from artistools.plottools import get_next_color
from artistools.plottools import get_summary_table
from artistools.plottools import get_unused_colors
from artistools.plottools import glasbey_category20_nogreys
from artistools.plottools import log_axis_limit
from artistools.plottools import make_frame_figure
from artistools.plottools import plain_label
from artistools.plottools import print_series_summary
from artistools.plottools import prune_log_ticks
from artistools.plottools import save_figure
from artistools.plottools import set_axis_properties
from artistools.plottools import set_exponent_label
from artistools.plottools import set_legend
from artistools.plottools import set_mpl_style
from artistools.plottools import set_plot_title
from artistools.plottools import wants_log_scale

if t.TYPE_CHECKING:
    import matplotlib.figure as mplfig
    import matplotlib.typing as mplt
    import numpy.typing as npt

    from artistools.estimators.core import EstimatorBatchCache
    from artistools.misc import FrameSet


colors_tab10: t.Final = tuple(mc.to_rgba(colour) for colour in mc.TABLEAU_COLORS.values())

# reserve colours for these elements. Immutable, because get_unreserved_elemcolors() derives the rest of the
# palette from it once and caches the result, so a later mutation would silently hand a reserved colour out twice
elementcolors: t.Final[Mapping[str, tuple[float, float, float, float]]] = MappingProxyType({
    "Fe": colors_tab10[0],
    "Ni": colors_tab10[1],
    "Co": colors_tab10[2],
})


POPTYPE_YLABELS: t.Final[Mapping[str, str]] = MappingProxyType({
    "absolute": r"Number density $\left[\rm{cm}^{-3}\right]$",
    "elpop": r"X$_{i}$/X$_{\rm element}$",
    "totalpop": r"X$_{i}$/X$_{\rm tot}$",
    "radialdensity": r"Radial density dN/dr $\left[\rm{cm}^{-1}\right]$",
    "cylradialdensity": r"Cylindrical radial density dN/drcyl/dz $\left[\rm{cm}^{-2}\right]$",
    "cumulative": r"Cumulative particle count",
})


def get_elemcolor(atomic_number: int) -> t.Any:
    """Return the plot colour of an element, keyed on the element itself so that it never varies between plots.

    The three reserved elements keep their colour. Every other element takes one from a long palette indexed by
    atomic number, so a given element gets the same colour in every figure of every run. Handing out colours in
    call order instead made an element's colour depend on which plots preceded it in the same process, and ran
    off the end of the ten-colour list once eleven elements had been seen.
    """
    # a group of elements, e.g. Fegroup or lanthanides, has the atomic number -1 and takes a colour of the palette
    if atomic_number >= 0 and (elsymbol := get_elsymbol(atomic_number)) in elementcolors:
        return elementcolors[elsymbol]

    palette = get_unreserved_elemcolors()

    return palette[atomic_number % len(palette)]


@lru_cache(maxsize=1)
def get_unreserved_elemcolors() -> tuple["mplt.ColorType", ...]:
    """Return the colours available to elements with no reserved colour, in a stable order.

    get_unused_colors compares by value, thus a rounded copy of a reserved colour is also removed. A
    comparison of the tuples let the rounded glasbey copies of the tab10 colours through, which gave
    nitrogen the blue of iron and oxygen the orange of nickel in one figure.
    """
    palette = [*colors_tab10, *glasbey_category20_nogreys]

    return tuple(get_unused_colors(palette, [mc.to_hex(rgba) for rgba in elementcolors.values()]))


def get_ylabel(variable: str) -> str:
    """Return the y-axis label for an estimator variable, preferring its long units over the short ones."""
    return get_variable(variable).longlabel or get_units_string(variable)


def get_point_colour(color: "mplt.ColorType") -> tuple[float, float, float, float]:
    """Return a lighter shade of the colour of a series, for its points, with the opacity of the colour.

    The lightness stays below 0.85, because a lighter colour is almost white and a point of that colour does not
    show on the white background. The opacity stays, thus the points of a clear colour, e.g. "none", stay clear.
    """
    import colorsys

    red, green, blue, alpha = mc.to_rgba(color)
    hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
    return (*colorsys.hls_to_rgb(hue, min(0.85, 1.5 * lightness), saturation), alpha)


def draw_points(
    ax: mplax.Axes,
    dfpoints: pl.DataFrame,
    seriescolor: "mplt.ColorType",
    plotkwargs: dict[str, t.Any],
    label: str | None,
) -> None:
    """Draw every point of a series in a lighter shade of the colour of the series.

    The ticks of the axes draw above the points. --markers and --xbins 0 both draw with this function, thus a plot
    with and without bins agrees.
    """
    pointkwargs: dict[str, t.Any] = plotkwargs | {
        "linestyle": "None",
        "marker": ".",
        "markersize": 5,
        "color": get_point_colour(seriescolor),
        "markeredgewidth": 0,
        "zorder": -1,
    }
    pointkwargs.pop("dashes", None)
    if dfpoints.height > 10000:
        pointkwargs["rasterized"] = True
    ax.plot(dfpoints.get_column("xvalue"), dfpoints.get_column("yvalue"), label=label, **pointkwargs)


def repeat_endpoint(dflinepoints: pl.DataFrame, xvalue: float, *, atstart: bool) -> pl.DataFrame:
    """Return the line with its first or its last point repeated at the given x value.

    The point keeps the dtype of the column, thus the two frames stack.
    """
    end = dflinepoints.head(1) if atstart else dflinepoints.tail(1)
    row = end.with_columns(xvalue_binned=pl.lit(xvalue, dtype=dflinepoints.schema["xvalue_binned"]))
    if "bin_centre" in row.columns:
        row = row.with_columns(bin_centre=pl.lit(value=False))

    return pl.concat([row, dflinepoints] if atstart else [dflinepoints, row])


class SeriesPlan(t.NamedTuple):
    """One series of a subplot before the collection of its data.

    dfseries holds these columns: xvalue, xvalue_binned, yvalue, and celltsweight (the weight of the
    average, e.g. the cell volume times the timestep duration).
    """

    label: str | None
    dfseries: pl.LazyFrame
    plotkwargs: dict[str, t.Any]
    # the name of the series in its plot item, e.g. "Fe II" or "Te". A series style uses this name to find the series
    seriesname: str
    # the weight of celltsweight in words for the log, e.g. "cell mass times timestep duration"
    weightname: str
    # the estimator column of a series of one variable, e.g. "Te", or None for a different type of series.
    # In a plot of initabundances, "Te" is tellurium, which has no unit and no limit of a temperature
    variablename: str | None = None


class SeriesData(t.NamedTuple):
    """The collected data of one series of a subplot, which the plot draws.

    dflinepoints comes from get_line_points, and it is None for --xbins 0. dfpoints holds the xvalue and the yvalue
    of every point for --markers, and it is None without them.
    """

    label: str | None
    plotkwargs: dict[str, t.Any]
    dflinepoints: pl.DataFrame | None
    dfpoints: pl.DataFrame | None
    # the default keeps the data of a host that runs an older release, which gives no name. Then no style applies
    seriesname: str = ""
    # the statistics of the points of the series, see get_series_summary_query. A host of an older release gives none
    summary: dict[str, t.Any] | None = None


class SubplotSettings(t.TypedDict, total=False):
    """The settings of the axes of a subplot, which the functions of its series give before draw_subplot draws it.

    The host of a remote model runs these functions, thus the settings are values and not calls on the axes.
    """

    ylabel: str
    yscale: str
    ylim: tuple[float, float]
    # move the power-of-ten offset of the y axis into the label, see set_exponent_label
    exponentlabel: bool
    # clip the bottom of a log axis to ten decades below the top, after draw_subplot draws the series
    cliplogbottom: bool
    # the directives ymin= and ymax=, which draw_subplot applies after it draws the series
    ymin: float
    ymax: float
    showlegend: bool
    legendncols: int
    # the ions take the colours of their elements with --colorbyion, because the subplot holds more than one element
    elementcolours: bool


# the edges of two adjacent bins can differ by a rounding error, e.g. of a float32 column or of a sum of timestep
# widths. An edge near zero has a large relative error, thus the tolerance is this fraction of a bin width
HISTOGRAM_EDGE_TOLERANCE: t.Final = 1e-4

# a cell whose inner velocity is below this fraction of its outer velocity touches the centre of the model
INNERCELL_EDGE_TOLERANCE: t.Final = 1e-3


def get_weighted_mean_expr(values: pl.Expr, weights: pl.Expr) -> pl.Expr:
    """Return the mean of the values with the weights, or the plain mean when the weights have a sum of 0.

    Every weight of a group can be zero, e.g. an element that is absent from the cells of a bin has no mass. Equal
    weights make the weighted mean the plain mean, thus the group keeps its value.
    """
    return pl.when(weights.sum() != 0.0).then((values * weights).sum() / weights.sum()).otherwise(values.mean())


def get_line_points(dfseries: pl.LazyFrame, args: argparse.Namespace) -> pl.LazyFrame:
    """Return the average line of a series in each x bin, with the minimum and the maximum of the bin.

    With --histogram, the series holds the edges of each point, and each bin takes the lowest and the highest edge.
    """
    edgeexprs = (
        [pl.col("xbin_lower").min(), pl.col("xbin_upper").max()]
        if "xbin_lower" in dfseries.collect_schema().names()
        else []
    )
    dflinepoints = (
        dfseries
        # a cell with no value, a NaN, or an infinity, e.g. a ratio with a divisor of 0, must not change the mean of its
        # bin. A mask of the cell keeps the bin, which .drop_nans() on the aggregate took away
        .filter(pl.col("yvalue").cast(pl.Float64).is_finite().fill_null(value=False))
        .group_by("xvalue_binned")
        .agg(
            *edgeexprs,
            yvalue_binned=get_weighted_mean_expr(pl.col("yvalue"), pl.col("celltsweight")),
            yvalue_binned_min=pl.col("yvalue").min(),
            yvalue_binned_max=pl.col("yvalue").max(),
        )
        .sort("xvalue_binned")
    )

    filterfunc = get_filterfunc(args)
    if filterfunc is not None:
        windowlength = int(args.filtersavgol[0]) if getattr(args, "filtersavgol", None) else 1

        def filter_run(yvalues: pl.Series) -> pl.Series:
            # a Savitzky-Golay filter needs at least one window of points, and each filter needs at least one point
            return yvalues if yvalues.len() < windowlength else pl.Series(filterfunc(yvalues.to_numpy()))

        filteredvalues = pl.col("yvalue_binned").map_batches(filter_run, return_dtype=pl.self_dtype())
        # the bins on the two sides of a gap are not neighbours, thus the filter smooths each group of adjacent bins
        dflinepoints = dflinepoints.with_columns(
            filteredvalues.over(get_bin_run_expr()) if edgeexprs else filteredvalues
        )

    return dflinepoints


def get_bin_run_expr() -> pl.Expr:
    """Return the number of the run of adjacent bins that holds each bin, for bins in the order of x.

    A bin that does not start at the upper edge of the bin before it starts a new run.
    """
    edgetolerance = HISTOGRAM_EDGE_TOLERANCE * (pl.col("xbin_upper") - pl.col("xbin_lower")).min()
    return (
        ((pl.col("xbin_lower") - pl.col("xbin_upper").shift(1)).abs() > edgetolerance).fill_null(value=False).cum_sum()
    )


def extend_line_to_its_ends(
    dflinepoints: pl.DataFrame, zerostartx: float | None, xbinwidth: float | None, *, logxbins: bool = False
) -> pl.DataFrame:
    """Return the points of the drawn line, with its first point and its last point repeated at its ends.

    A binned line runs through bin middles, thus it stops half a bin short. The value holds across the bin, thus the
    line reaches the outer edges and leaves no gap. The bins of a line can have gaps, thus the space between the last
    two points does not give the width of a bin. A line that starts at zerostartx goes to zero on the left. With
    logxbins, xbinwidth is the width of a bin in ln(x).
    """
    xbinned = dflinepoints.get_column("xvalue_binned")
    startfromzero = zerostartx is not None and not xbinned.is_empty() and xbinned[0] <= zerostartx
    if xbinwidth and not xbinned.is_empty():
        halfwidth = xbinwidth / 2.0
        lastedge = xbinned[-1] * math.exp(halfwidth) if logxbins else xbinned[-1] + halfwidth
        dflinepoints = repeat_endpoint(dflinepoints, lastedge, atstart=False)
        # startfromzero takes the line further to the left, thus that end comes below
        if not startfromzero:
            firstedge = xbinned[0] * math.exp(-halfwidth) if logxbins else xbinned[0] - halfwidth
            dflinepoints = repeat_endpoint(dflinepoints, firstedge, atstart=True)

    if startfromzero:
        dflinepoints = repeat_endpoint(dflinepoints, 0.0, atstart=True)
    return dflinepoints


def get_histogram_steps(dflinepoints: pl.DataFrame) -> pl.DataFrame:
    """Return the points of a histogram line, which gives the value of each bin across its full width.

    A row of NaN values separates two bins with a gap between them, e.g. around an empty bin. Thus the line and the
    shaded area do not cross the gap.
    """
    lower = dflinepoints.get_column("xbin_lower").cast(pl.Float64).to_numpy()
    upper = dflinepoints.get_column("xbin_upper").cast(pl.Float64).to_numpy()
    xsteps = np.column_stack([lower, upper]).ravel()
    columns = {"xvalue_binned": xsteps}
    for ycolumn in ("yvalue_binned", "yvalue_binned_min", "yvalue_binned_max"):
        columns[ycolumn] = np.repeat(dflinepoints.get_column(ycolumn).cast(pl.Float64).to_numpy(), 2)

    edgetolerance = HISTOGRAM_EDGE_TOLERANCE * float(np.min(upper - lower)) if lower.size > 0 else 0.0
    gapafterbin = np.flatnonzero(~np.isclose(lower[1:], upper[:-1], rtol=0.0, atol=edgetolerance))
    insertindices = 2 * gapafterbin + 2
    return pl.DataFrame({name: np.insert(values, insertindices, np.nan) for name, values in columns.items()})


def xvalue_count_fits_bins_of_largest_interval(xvaluelist: Sequence[float], xdeltamax: float, logscalex: bool) -> bool:
    """Return True if the sorted distinct x values are not more than the bins of their largest interval, plus one.

    n values on a grid of the interval d cover (n - 1) d, thus such a bin holds one value or none. Values that are
    not on a grid can also pass, e.g. 0, 0.6, and 1.6 give one bin of the width 1. Bins then merge values and leave
    empty bins, thus one point for each value is the better plot. With --logscalex, the interval is in ln(x).
    """
    if len(xvaluelist) < 2:
        return False
    xspan = math.log(xvaluelist[-1]) - math.log(xvaluelist[0]) if logscalex else xvaluelist[-1] - xvaluelist[0]
    return len(xvaluelist) <= round(xspan / xdeltamax) + 1


def get_line_ends(figuredata: "LineFigureData", args: argparse.Namespace) -> tuple[float | None, float | None]:
    """Return the first x of a line that goes to zero, and the width of each x bin. Each value can be None.

    get_zero_start_query gives the first x. With --logscalex, the width is in ln(x).
    """
    logscalex = getattr(args, "logscalex", False)
    # get_xlist divides the range of the x axis into the bins
    xlow, xhigh = figuredata.xlimits
    if not args.xbins or xlow is None or xhigh is None:
        return figuredata.zerostartx, None
    return figuredata.zerostartx, (math.log(xhigh) - math.log(xlow) if logscalex else xhigh - xlow) / args.xbins


def draw_series(
    dflinepoints: pl.DataFrame | None,
    dfpoints: pl.DataFrame | None,
    ax: mplax.Axes,
    label: str | None,
    args: argparse.Namespace,
    zerostartx: float | None = None,
    xbinwidth: float | None = None,
    **plotkwargs: t.Any,
) -> None:
    """Draw the average line of a series, with markers at the points or a min-max area.

    dflinepoints comes from get_line_points. dfpoints holds the xvalue and the yvalue of every point,
    and --markers draws them. --xbins 0 draws those points alone, with no average line. xbinwidth is the width of
    each x bin, or None for a plot with no bins. With --histogram, dflinepoints holds the edges of the bins, and the
    line goes across the full width of each bin.
    """
    if dflinepoints is None:
        assert dfpoints is not None
        # -xbins 0 draws no line, thus the colour comes from the caller or from the cycle of the axes
        draw_points(ax, dfpoints, plotkwargs.get("color") or get_next_color(ax), plotkwargs, label=label)
        return

    dflinepoints = (
        get_histogram_steps(dflinepoints)
        if "xbin_lower" in dflinepoints.columns
        else extend_line_to_its_ends(dflinepoints, zerostartx, xbinwidth, logxbins=getattr(args, "logscalex", False))
    )
    xvalues_binned = dflinepoints.get_column("xvalue_binned")
    yvalues_binned = dflinepoints.get_column("yvalue_binned")

    if dflinepoints.height == 1 and not args.markers:
        # a line of one point has no length, thus only a marker shows it, e.g. one outer shell of a velocity plot
        plotkwargs.setdefault("marker", ".")

    (plotobj,) = ax.plot(xvalues_binned, yvalues_binned, label=label, **plotkwargs)
    color = plotobj.get_color()

    if args.markers:
        assert dfpoints is not None
        # each id of an SVG file must be different
        pointgid: dict[str, str] = {"gid": f"{plotkwargs['gid']}-points"} if "gid" in plotkwargs else {}
        draw_points(ax, dfpoints, color, plotkwargs | pointgid, label=None)

    else:
        yvalues_binned_min = dflinepoints.get_column("yvalue_binned_min")
        yvalues_binned_max = dflinepoints.get_column("yvalue_binned_max")
        ax.fill_between(
            xvalues_binned, yvalues_binned_min, yvalues_binned_max, alpha=0.2, color=color, linewidth=0, zorder=-2
        )


def get_subplot_queries(
    plans: Sequence[SeriesPlan], args: argparse.Namespace, temperaturelimits: Mapping[str, float] | None = None
) -> list[pl.LazyFrame]:
    """Return the queries of the average lines, of the points, and of the summaries of every series of the subplot."""
    # -xbins 0 draws the points alone, thus it needs no average line
    linequeries = [get_line_points(plan.dfseries, args) for plan in plans] if args.xbins != 0 else []
    pointqueries = [plan.dfseries.select("xvalue", "yvalue") for plan in plans] if args.markers else []
    summaryqueries = [
        get_series_summary_query(
            plan.dfseries, plan.weightname, (temperaturelimits or {}) if plan.variablename in TEMPERATURENAMES else {}
        )
        for plan in plans
    ]
    return [*linequeries, *pointqueries, *summaryqueries]


def get_series_summary_query(
    dfseries: pl.LazyFrame, weightname: str, temperaturelimits: Mapping[str, float]
) -> pl.LazyFrame:
    """Return a query of one row with the statistics of the points of a series, for the summary in the log.

    The mean takes the weight of the drawn line, e.g. the mass of each cell times the duration of its timestep.
    weightname gives this weight in words, and the column meanweight gives the weight that the mean used. Weights with
    a sum of 0 give a mean with equal weights. A temperature at MINTEMP or MAXTEMP is a limit of ARTIS and not a
    physical value, thus the query counts these points.
    """
    # matplotlib draws no point for an infinite value, e.g. a ratio with a divisor of 0. is_finite gives null for null
    isvalid = pl.col("yvalue").cast(pl.Float64).is_finite().fill_null(value=False)
    yvalid = pl.col("yvalue").cast(pl.Float64).filter(isvalid)
    xvalid = pl.col("xvalue").cast(pl.Float64).filter(isvalid)
    weightvalid = pl.col("celltsweight").cast(pl.Float64).filter(isvalid)
    return dfseries.select(
        pl.len().alias("pointcount"),
        isvalid.sum().alias("valuecount"),
        (pl.col("xvalue_binned").n_unique() - pl.col("xvalue_binned").filter(isvalid).n_unique()).alias(
            "emptybincount"
        ),
        # the drawn line has no point where the series has no value, thus the range takes the points with a value
        xvalid.min().alias("xmin"),
        xvalid.max().alias("xmax"),
        yvalid.min().alias("ymin"),
        # many cells can be at a limit of Te, and the order of tied values is not fixed, thus a tie takes the smallest x
        xvalid.sort_by([yvalid, xvalid]).first().alias("x_at_ymin"),
        yvalid.max().alias("ymax"),
        xvalid.sort_by([yvalid, xvalid], descending=[True, False]).first().alias("x_at_ymax"),
        get_weighted_mean_expr(yvalid, weightvalid).alias("weightedmean"),
        pl
        .when(weightvalid.sum() != 0.0)
        .then(pl.lit(weightname))
        .otherwise(pl.lit("equal weights, because the weights have a sum of 0"))
        .alias("meanweight"),
        *((yvalid == limit).sum().alias(f"at_{name}") for name, limit in temperaturelimits.items()),
    )


def get_series_data(
    plans: Sequence[SeriesPlan], frames: Sequence[pl.DataFrame], args: argparse.Namespace
) -> list[SeriesData]:
    """Return the data of each series of the subplot, from the frames of the queries of get_subplot_queries."""
    linecount = len(plans) if args.xbins != 0 else 0
    pointcount = len(plans) if args.markers else 0
    dflinepoints_of_plan: Sequence[pl.DataFrame | None] = frames[:linecount] or [None] * len(plans)
    dfpoints_of_plan: Sequence[pl.DataFrame | None] = frames[linecount : linecount + pointcount] or [None] * len(plans)
    summaries = [
        dfsummary.row(0, named=True)
        | {"units": get_units(plan.variablename, latex=False) if plan.variablename else None}
        for plan, dfsummary in zip(plans, frames[linecount + pointcount :], strict=True)
    ]
    return [
        SeriesData(plan.label, plan.plotkwargs, dflinepoints, dfpoints, plan.seriesname, summary)
        for plan, dflinepoints, dfpoints, summary in zip(
            plans, dflinepoints_of_plan, dfpoints_of_plan, summaries, strict=True
        )
    ]


def draw_subplot(
    ax: mplax.Axes,
    subplotindex: int,
    series: Sequence[SeriesData],
    settings: SubplotSettings,
    args: argparse.Namespace,
    zerostartx: float | None,
    xbinwidth: float | None,
    styles: Mapping[str, Mapping[str, str]],
) -> None:
    """Apply the settings of the subplot to the axes, draw its series in order, and add the limits and the legend.

    styles gives the style of each series name, which the plot items give, e.g. "Fe II@color=C3".
    """
    # set the scale and the limits before the data, so that the axis autoscales in the correct space
    if "yscale" in settings:
        ax.set_yscale(settings["yscale"])
    if "ylim" in settings:
        ax.set_ylim(*settings["ylim"])
    if "ylabel" in settings:
        ax.set_ylabel(settings["ylabel"])
    if settings.get("exponentlabel"):
        set_exponent_label(ax)

    # a subplot of one variable shows its name on the y axis and has no legend, but a label from the user needs a
    # legend. The window uses the same data again for the next style, thus the settings are a new dict
    if any("label" in styles.get(seriesdata.seriesname, {}) for seriesdata in series):
        settings = {**settings, "showlegend": True}

    for seriesdata, defaultcolour in zip(series, get_default_colours(series), strict=True):
        label, plotkwargs = get_styled_series(seriesdata, styles.get(seriesdata.seriesname, {}), args.linewidthscale)
        plotkwargs.setdefault("color", defaultcolour)
        plotkwargs["gid"] = get_series_gid(subplotindex, seriesdata.seriesname)
        draw_series(
            seriesdata.dflinepoints,
            seriesdata.dfpoints,
            ax=ax,
            label=label,
            args=args,
            zerostartx=zerostartx,
            xbinwidth=xbinwidth,
            **plotkwargs,
        )

    if settings.get("cliplogbottom") and ax.get_yscale() == "log":
        # a log axis of populations can go down many decades. set_legend adds space for the legend later
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(bottom=max(ymin, ymax / 1e10))

    finish_subplot(ax, args, settings)


def get_mass_of_each_x_point(estimators: pl.LazyFrame, cellmass: pl.Expr) -> pl.LazyFrame:
    """Return the series of the mass of each x point, which is the sum of the masses of its cells.

    Each sum takes the cells with a finite mass in one timestep. The value of the x point is the mean of these sums
    over its timesteps, with the duration of each timestep as the weight. A sum over the timesteps adds the same cells
    again, e.g. a velocity bin holds each of its cells at every timestep.
    """
    edgeexprs = (
        [pl.col("xbin_lower").min(), pl.col("xbin_upper").max()]
        if "xbin_lower" in estimators.collect_schema().names()
        else []
    )
    hasmass = cellmass.cast(pl.Float64).is_finite().fill_null(value=False)
    return (
        estimators
        .group_by("xvalue_binned", "timestep")
        .agg(*edgeexprs, pl.col("twidth_days").first(), timestepmass=cellmass.filter(hasmass).sum())
        .group_by("xvalue_binned")
        .agg(*edgeexprs, yvalue=(pl.col("timestepmass") * pl.col("twidth_days")).sum() / pl.col("twidth_days").sum())
        .with_columns(xvalue=pl.col("xvalue_binned"), celltsweight=pl.lit(1.0))
        .sort("xvalue_binned")
    )


def get_init_abundance_plans(
    settings: SubplotSettings, specieslist: list[str], estimators: pl.LazyFrame, seriestype: str, **plotkwargs: t.Any
) -> list[SeriesPlan]:
    """Return the series of the initial abundance or mass of each species in specieslist.

    A species is an element (e.g. Ni), a nuclide (e.g. Ni56), or a column of the model (e.g. Ni_otherstable). A model
    of format version 2 can hold Ni_otherstable. get_mass_of_each_x_point gives the value of each x point of initmasses.
    """
    if seriestype == "initmasses":
        estimators = estimators.with_columns(
            (pl.col(massfraccol) * pl.col("mass_g") / Msun_to_g).alias(
                f"init_mass_{massfraccol.removeprefix('init_X_')}"
            )
            for massfraccol in estimators.collect_schema().names()
            if massfraccol.startswith("init_X_")
        )
        settings["ylabel"] = r"Initial mass per x point [M$_\odot$]"
        valuetype = "init_mass_"
        print_detail(
            "The value of initmasses at each x point is the sum of the initial masses of its cells. For a range of"
            " timesteps, the value is the mean of these sums, with the duration of each timestep as the weight"
        )
    else:
        assert seriestype == "initabundances"
        settings["ylim"] = (1e-20, 1.0)
        settings["ylabel"] = "Initial mass fraction"
        valuetype = "init_X_"

    columnnames = set(estimators.collect_schema().names())
    plans = []
    for speciesstr in specieslist:
        splitvariablename = speciesstr.split("_")
        elsymbol = splitvariablename[0].strip(string.digits)
        atomic_number = get_atomic_number(elsymbol)

        linestyle = "-"
        if speciesstr.lower() in {"ni_56", "ni56", "56ni"}:
            expr_yvalue = pl.col(f"{valuetype}Ni56")
            linelabel = "$^{56}$Ni"
            linestyle = "--"
        elif speciesstr.lower() in {"ni_stb", "ni_stable"}:
            # model.txt holds the radioactive nickel as Ni56 and Ni57, and the element column holds all the nickel
            radioactivenicolumns = [
                f"{valuetype}Ni{massnumber}" for massnumber in (56, 57) if f"{valuetype}Ni{massnumber}" in columnnames
            ]
            print_detail(
                f"Stable Ni is {valuetype}Ni minus the radioactive nickel"
                f" ({', '.join(radioactivenicolumns) or 'the model holds none'})"
            )
            expr_yvalue = pl.col(f"{valuetype}Ni") - pl.sum_horizontal(pl.lit(0.0), *radioactivenicolumns)
            linelabel = "Stable Ni"
        elif speciesstr.lower() in {"co_56", "co56", "56co"}:
            expr_yvalue = pl.col(f"{valuetype}Co56")
            linelabel = "$^{56}$Co"
        elif speciesstr.lower() in {"fegrp", "fegroup", "ffegroup"}:
            expr_yvalue = pl.col(f"{valuetype}Fegroup")
            linelabel = "Fe group"
        else:
            linelabel = speciesstr
            # an isotope, e.g. Fe52, 52Fe, or Fe_52, has a column of its own, and an element takes the column of its
            # symbol. An isotope with no column must not take the column of its element under the label of the isotope
            massnumber = "".join(char for char in speciesstr if char.isdigit())
            speciescolumn = f"{valuetype}{elsymbol}{massnumber}"
            suffix = speciesstr.partition("_")[2]
            if f"{valuetype}{speciesstr}" in columnnames:
                speciescolumn = f"{valuetype}{speciesstr}"
            elif suffix and not suffix.isdigit():
                # the column of the element without the suffix holds a different quantity, e.g. all the nickel
                exit_with_error(
                    f"artistools cannot plot {seriestype} for '{speciesstr}', because the model holds no column"
                    f" init_X_{speciesstr}",
                    "Give an element (e.g. Ni), a nuclide (e.g. Ni56), or a column of the model (e.g. Ni_otherstable)."
                    " A model of format version 2 can hold Ni_otherstable",
                )
            expr_yvalue = pl.col(speciescolumn)

        if absentcolumns := [column for column in expr_yvalue.meta.root_names() if column not in columnnames]:
            print_warning(
                f"artistools cannot plot {seriestype} for {speciesstr}, because the model holds no {absentcolumns[0]}"
            )
            continue

        series = (
            get_mass_of_each_x_point(estimators, expr_yvalue)
            if seriestype == "initmasses"
            else estimators.with_columns(celltsweight=pl.col("rho") * pl.col("deltavol_deltat"), yvalue=expr_yvalue)
        )

        # each species takes its own copy of the arguments. A shared copy gave the dashed style of
        # Ni56 to every species after it. The caller still sets the style of every species
        speciesplotkwargs: dict[str, t.Any] = {"linewidth": 1.5, "linestyle": linestyle} | plotkwargs
        speciesplotkwargs["color"] = get_elemcolor(atomic_number=atomic_number)

        plans.append(
            SeriesPlan(
                label=linelabel,
                dfseries=series,
                plotkwargs=speciesplotkwargs,
                seriesname=speciesstr,
                weightname=(
                    "equal weights for each x point"
                    if seriestype == "initmasses"
                    else "cell mass times timestep duration"
                ),
            )
        )

    return plans


def get_average_charge_expr(element: str, colnames: Collection[str]) -> tuple[pl.Expr, int]:
    """Return the mean charge of the ions of an element in a cell, and the highest charge of its ions.

    The mean takes the number density of each ion as the weight, thus it is the charge for each nucleus.
    """
    atomic_number = get_atomic_number(element)
    elsymb = get_elsymbol(atomic_number) if atomic_number >= 0 else None
    if elsymb is None or f"nnelement_{elsymb}" not in colnames:
        msg = f"ERROR: No element data found for {element}"
        raise ValueError(msg)

    ioncols = [col for col in colnames if col.startswith(f"nnion_{elsymb}_")]
    if not ioncols:
        msg = f"ERROR: No ion data found for {element}"
        raise ValueError(msg)

    ioncharges = [decode_roman_numeral(col.removeprefix(f"nnion_{elsymb}_")) - 1 for col in ioncols]
    expr_charge_per_nuc = pl.sum_horizontal([
        ioncharge * pl.col(ioncol) for ioncol, ioncharge in zip(ioncols, ioncharges, strict=True)
    ]) / pl.col(f"nnelement_{elsymb}")
    return expr_charge_per_nuc, max(ioncharges)


def get_average_ionisation_plans(
    settings: SubplotSettings, params: Sequence[str], estimators: pl.LazyFrame, **plotkwargs: t.Any
) -> list[SeriesPlan]:
    """Return the series of the mean ion charge of each element in params."""
    settings["ylabel"] = "Average ion charge"

    # a lazy plan resolves its schema on each call, thus read the names one time for the whole loop
    colnames = estimators.collect_schema().names()

    plans = []
    maxioncharge = 0
    for paramvalue in params:
        print(f"  Plotting averageionisation {paramvalue}")
        # get_average_charge_expr comes first, because its error names the element that the user gave
        expr_charge_per_nuc, elementmaxcharge = get_average_charge_expr(paramvalue, colnames)
        atomic_number = get_atomic_number(paramvalue)
        color = get_elemcolor(atomic_number=atomic_number)
        elsymb = get_elsymbol(atomic_number)
        maxioncharge = max(maxioncharge, elementmaxcharge)

        dfplotdata = estimators.with_columns(
            celltsweight=pl.col(f"nnelement_{elsymb}") * pl.col("deltavol_deltat"), yvalue=expr_charge_per_nuc
        ).filter(pl.col(f"nnelement_{elsymb}") > 0.0)

        plans.append(
            SeriesPlan(
                label=paramvalue,
                dfseries=dfplotdata,
                plotkwargs={"color": color} | plotkwargs,
                seriesname=paramvalue,
                weightname=f"number of {elsymb} nuclei in the cell times timestep duration",
            )
        )

    # the limit must cover every element, thus set it after the loop over the elements
    settings["ylim"] = (0.0, maxioncharge + 0.1)

    return plans


# the dash and the line width of each ion of an element, in the order of the ion stages
ION_DASHES: t.Final = ((), (3, 1, 1, 1), (1.5, 1.5), (6, 3), (1, 3))
ION_LINEWIDTHS: t.Final = (1.0, 1.0, 1.0, 0.7, 0.7)


def get_ion_series_style(
    atomic_number: int, variantindex: int, colorbyion: bool, iselement: bool = False
) -> tuple[t.Any, tuple[float, ...], float]:
    """Return the colour, the dashes, and the line width of the series of an element, an ion, or an isotope.

    The ions of an element take the colour of the element and a different dash. With colorbyion, the colour separates
    the ions, thus each ion takes the first dash. variantindex is the place of the series among those of its element.
    """
    color = get_elemcolor(atomic_number=atomic_number)
    styleindex = variantindex
    if colorbyion:
        styleindex = 0
        if not iselement:
            color = f"C{variantindex % 10}"
    return color, ION_DASHES[styleindex % len(ION_DASHES)], ION_LINEWIDTHS[styleindex % len(ION_LINEWIDTHS)] * 1.5


def get_average_excitation_plans(
    settings: SubplotSettings,
    params: Sequence[str],
    timestepslist: Sequence[int],
    mgilist: Sequence[int],
    estimators: pl.LazyFrame,
    modelpath: str | Path,
    temperaturecolumn: str,
    colorbyion: bool = False,
    **plotkwargs: t.Any,
) -> list[SeriesPlan]:
    """Return the series of the mean excitation energy of each requested ion, weighted by the level populations.

    temperaturecolumn is the column of T_exc that get_averageexcitation_temperature_column gives. The ions take the
    styles of an ion series. get_ion_series_style gives these styles.
    """
    settings["ylabel"] = "Average excitation energy [eV]"

    iontuples: list[tuple[int, int]] = []
    for paramvalue in params:
        iontuple = get_ion_tuple(paramvalue)
        if isinstance(iontuple, int):
            exit_with_error(
                f"averageexcitation needs an ion, and '{paramvalue}' names an element",
                'Give an ion, e.g. --plot averageexcitation "Fe II"',
            )
        iontuples.append(iontuple)
    # the ions of more than one element keep the colours of their elements, as in get_multi_ion_series_plans
    if colorbyion and len({atomic_number for atomic_number, _ in iontuples}) > 1:
        colorbyion = False
        settings["elementcolours"] = True

    estimatorcolumns = estimators.collect_schema().names()
    dftexc = estimators.select("timestep", "modelgridindex", T_exc=pl.col(temperaturecolumn))

    # one read serves every series of the subplot
    dfnltepops_allions = read_nltepops(modelpath, timestep=timestepslist, modelgridindex=mgilist)

    plans = []
    for paramvalue, (atomic_number, ion_stage) in zip(params, iontuples, strict=True):
        print(f"  Plotting averageexcitation {paramvalue}")
        dfavgexc = get_averageexcitation(
            modelpath, atomic_number, ion_stage, dftexc, dfnltepops=dfnltepops_allions.lazy()
        )

        # weight the average by the ion population where it is available, as get_average_ionisation_plans
        # weights by the element population
        nnioncol = f"nnion_{get_ionstring(atomic_number, ion_stage, sep='_', style='spectral')}"
        weightcol = pl.col(nnioncol) if nnioncol in estimatorcolumns else pl.lit(1.0)
        weightname = (
            f"number of {get_ionstring(atomic_number, ion_stage)} ions in the cell times timestep duration"
            if nnioncol in estimatorcolumns
            else "cell volume times timestep duration"
        )

        dfplotdata = (
            estimators
            .join(dfavgexc, on=["timestep", "modelgridindex"], how="inner", maintain_order="left")
            .with_columns(celltsweight=weightcol * pl.col("deltavol_deltat"), yvalue=pl.col("averageexcitation"))
            .filter(pl.col("yvalue").is_not_nan() & pl.col("yvalue").is_not_null())
        )

        color, dashes, linewidth = get_ion_series_style(atomic_number, ion_stage - 1, colorbyion)
        seriesplotkwargs = {"linewidth": linewidth, "color": color} | plotkwargs
        if seriesplotkwargs.get("linestyle", "solid") != "None":
            seriesplotkwargs["dashes"] = dashes
        plans.append(
            SeriesPlan(
                label=paramvalue,
                dfseries=dfplotdata,
                plotkwargs=seriesplotkwargs,
                seriesname=paramvalue,
                weightname=weightname,
            )
        )

    return plans


def get_averageexcitation_temperature_column(modelpath: Path | str, plotlist: Sequence[Sequence[t.Any]]) -> str | None:
    """Return the column of T_exc of the averageexcitation series, or None for a plot with no such series.

    get_figures_data calls this function one time for each plot, before get_xlist. Thus the log gives the column one
    time. The window shows only the last warning, and a warning of get_xlist or of a subplot comes after this warning.
    """
    if not any(
        not isinstance(plotitem, str | pl.Expr) and plotitem[0] == "averageexcitation"
        for plotitems in plotlist
        for plotitem in plotitems
    ):
        return None

    # artistools.lines.core imports from this package, thus an import at the top of the module makes an import cycle
    from artistools.lines import get_excitation_temperature_column
    from artistools.lines.linecontributions import warn_about_autoionising_levels

    warn_about_autoionising_levels(modelpath)
    return get_excitation_temperature_column(
        modelpath,
        "auto",
        usetext="averageexcitation spreads each superlevel population with the Boltzmann factors at",
        hasexctemperatureoption=False,
    )


def get_levelpop_plans(
    settings: SubplotSettings,
    seriestype: str,
    params: Sequence[str],
    timestepslist: Sequence[int],
    mgilist: Sequence[int],
    modelpath: str | Path,
    estimators: pl.LazyFrame,
    **plotkwargs: t.Any,
) -> list[SeriesPlan]:
    """Return the series of the population of each level in params, directly or per unit velocity."""
    if seriestype == "levelpopulation_dn_on_dvel":
        # the number for each unit of velocity, thus a lower-case v
        settings["ylabel"] = "dN/dv [{}km$^{{-1}}$ s]"
    elif seriestype == "levelpopulation":
        settings["ylabel"] = "X$_{{i}}$ [{}/cm³]"
    else:
        exit_with_error(
            f"'{seriestype}' is not a type of series",
            "The types of a level population are levelpopulation and levelpopulation_dn_on_dvel",
        )

    settings["exponentlabel"] = True

    # only the levelpopulation_dn_on_dvel series reads the shell velocities, which only a 1D model gives
    modeldata, t_model_init_days = get_levelpop_modeldata(Path(modelpath))
    if seriestype == "levelpopulation_dn_on_dvel" and not {"vel_r_min_kmps", "vel_r_max_kmps"} <= set(
        modeldata.columns
    ):
        exit_with_error(
            "levelpopulation_dn_on_dvel divides by the velocity width of a shell, and only a 1D model has shells",
            "Give levelpopulation for the number density of the level",
        )

    arr_tdelta = get_timestep_times(modelpath, loc="delta")

    # model.txt gives the volume at t_model_init, and the homologous flow expands the cell by the cube
    # of the time. dN/dv needs the number in the cell, thus the density takes the expanded volume
    arr_volumefactor = (
        (np.array(get_timestep_times(modelpath, loc="mid")) / t_model_init_days) ** 3
        if seriestype == "levelpopulation_dn_on_dvel"
        else np.ones(len(arr_tdelta))
    )

    # this series gives one value for each cell, thus the horizontal axis must give one value for
    # each cell. A time axis gives one value for each timestep instead. The bin of a cell and its edges for
    # --histogram come from the x value
    dfxofmgi = (
        estimators
        .select(pl.col("modelgridindex").cast(pl.Int64), "xvalue", "xvalue_binned", cs.starts_with("xbin_"))
        .unique()
        .sort("modelgridindex")
        .collect()
    )
    if dfxofmgi.height != dfxofmgi["modelgridindex"].n_unique():
        exit_with_error(
            "A level population plot takes one value from each cell, thus the horizontal axis must"
            " give one value for each cell",
            "Give -x velocity or -x modelgridindex. A time axis gives one value for each timestep.",
        )

    # the mean over the time range weights the population of each timestep with its duration
    dftimesteps = pl.DataFrame({
        "timestep": pl.Series(timestepslist, dtype=pl.Int64),
        "volumefactor": [float(arr_volumefactor[timestep]) for timestep in timestepslist],
        "tdelta": [float(arr_tdelta[timestep]) for timestep in timestepslist],
    })
    # dN/dv takes the number in the cell for each unit of the width in velocity of the shell. The mean of the cells of a
    # bin then takes the width as the weight. Thus it is the number in these cells divided by the sum of their widths. A
    # cell is in the bin of its mid-point, thus this sum can differ from the bin width. The mean of a number density
    # takes the volume
    if seriestype == "levelpopulation_dn_on_dvel":
        deltav = pl.col("vel_r_max_kmps") - pl.col("vel_r_min_kmps")
        dfcellfactors = modeldata.select("modelgridindex", factor=pl.col("volume") / deltav, cellweight=deltav)
        cellweightname = "velocity width of the shell"
    elif "volume" in modeldata.columns:
        dfcellfactors = modeldata.select("modelgridindex", factor=pl.lit(1.0), cellweight=pl.col("volume"))
        cellweightname = "cell volume"
    else:
        dfcellfactors = pl.DataFrame({"modelgridindex": dfxofmgi["modelgridindex"], "factor": 1.0, "cellweight": 1.0})
        cellweightname = "equal weights for each cell"

    # one read serves every series of the subplot
    dfnltepops_allions = read_nltepops(modelpath, timestep=timestepslist, modelgridindex=mgilist)

    plans = []
    for paramvalue in params:
        paramsplit = paramvalue.split()
        iontuple: tuple[int, int] | int = -1
        # the NLTE populations give the superlevel the index -1
        if len(paramsplit) == 3 and (paramsplit[2].isdecimal() or paramsplit[2] == "-1"):
            with contextlib.suppress(ValueError):
                iontuple = get_ion_tuple(f"{paramsplit[0]} {paramsplit[1]}")
        if isinstance(iontuple, int):
            exit_with_error(
                f"'{paramvalue}' does not name a level of an ion",
                f'Give the ion and the index of the level, e.g. --plot {seriestype} "Fe II 0" for the level 0 of Fe II.'
                " The index -1 gives the superlevel",
            )
        atomic_number, ion_stage = iontuple
        levelindex = int(paramsplit[2])

        ionlevels = get_ion_levels(Path(modelpath), atomic_number, ion_stage)
        if ionlevels is None:
            exit_with_error(
                f"The atomic data of the model has no levels of {paramsplit[0]} {paramsplit[1]}",
                "The file compositiondata.txt gives the ions of the model",
            )
        ionlabel = get_ionstring(atomic_number, ion_stage, style="chargelatex")
        if levelindex == -1:
            label = f"{ionlabel} superlevel"
        elif levelindex < ionlevels.height:
            label = f"{ionlabel} level {levelindex}: {texifyconfiguration(ionlevels['levelname'].item(levelindex))}"
        else:
            exit_with_error(
                f"{paramsplit[0]} {paramsplit[1]} has {ionlevels.height} levels, thus it has no level {levelindex}",
                f"Give a level index from 0 to {ionlevels.height - 1}, or -1 for the superlevel",
            )

        print(f"  Plotting {seriestype} {paramvalue}")

        dflevelpops = dfnltepops_allions.filter(
            (pl.col("Z") == atomic_number) & (pl.col("ion_stage") == ion_stage) & (pl.col("level") == levelindex)
        )
        if dflevelpops.is_empty():
            superlevelhint = (
                ". A level above the highest NLTE level is a part of the superlevel, which has the index -1"
                if levelindex != -1
                else ""
            )
            print_warning(
                f"The NLTE populations of the plot hold no row for '{paramvalue}', thus its line has no points"
                f"{superlevelhint}"
            )

        # a cell that holds no matter has no NLTE row at a timestep, thus the mean of a cell takes the durations of the
        # timesteps that hold a row of the cell. A cell with no row at all gives no point
        dfseries = (
            dflevelpops
            .lazy()
            .select(pl.col("modelgridindex").cast(pl.Int64), pl.col("timestep").cast(pl.Int64), "n_NLTE")
            .unique(subset=["modelgridindex", "timestep"], keep="first", maintain_order=True)
            .join(dftimesteps.lazy(), on="timestep", how="inner")
            .group_by("modelgridindex")
            .agg(levelpop=(pl.col("n_NLTE") * pl.col("volumefactor") * pl.col("tdelta")).sum() / pl.col("tdelta").sum())
            .join(dfxofmgi.lazy(), on="modelgridindex", how="inner")
            .join(dfcellfactors.lazy(), on="modelgridindex", how="inner")
            .sort("modelgridindex")
            .select(
                "xvalue",
                "xvalue_binned",
                cs.starts_with("xbin_"),
                yvalue=pl.col("levelpop") * pl.col("factor"),
                celltsweight=pl.col("cellweight"),
            )
        )
        plans.append(
            SeriesPlan(
                label=label,
                dfseries=dfseries,
                plotkwargs=plotkwargs.copy(),
                seriesname=paramvalue,
                weightname=f"{cellweightname}, and the timestep duration for the mean of a cell",
            )
        )

    return plans


def get_default_colours(series: Sequence[SeriesData]) -> list[t.Any]:
    """Return the colour of each series with no style: its own colour, or else the next colour of the axes cycle.

    A colour of a style does not take a place in the cycle. Without this, a style colour of one series moved each later
    series to the previous colour of the cycle.
    """
    cycleposition = 0
    colours: list[t.Any] = []
    for seriesdata in series:
        if (colour := seriesdata.plotkwargs.get("color")) is None:
            colour = f"C{cycleposition}"
            cycleposition += 1
        colours.append(colour)
    return colours


def get_styled_series(
    series: "SeriesData", style: Mapping[str, str], linewidthscale: float
) -> tuple[str | None, dict[str, t.Any]]:
    """Return the label and the plot keywords of a series with the style of its plot item and --linewidthscale.

    A line style of the item replaces the dash pattern of the plot, e.g. of an ion. A dash pattern of the item replaces
    the line style.
    """
    plotkwargs = series.plotkwargs.copy()
    if "color" in style:
        plotkwargs["color"] = style["color"]
    if "linestyle" in style:
        plotkwargs.pop("dashes", None)
        plotkwargs["linestyle"] = SERIES_LINESTYLES[style["linestyle"]]
    if "dashes" in style:
        plotkwargs.pop("linestyle", None)
        plotkwargs["dashes"] = dashes_arg(style["dashes"])
    if "linewidth" in style:
        plotkwargs["linewidth"] = float(style["linewidth"])
    if "linealpha" in style:
        plotkwargs["alpha"] = float(style["linealpha"])
    if linewidthscale != 1.0:
        plotkwargs["linewidth"] = plotkwargs.get("linewidth", mpl.rcParams["lines.linewidth"]) * linewidthscale
    return style.get("label", series.label), plotkwargs


def get_series_gid(subplotindex: int, seriesname: str) -> str:
    """Return the gid of the line of a series, which an SVG file gives as the id of the line.

    The window finds the series of a line from its gid, e.g. for a click on the line or on its legend entry. Each id of
    an SVG file must be different and have no space. Thus the gid holds the index of the subplot. Each character of
    the name other than an ASCII letter, a digit, or "_" becomes its hexadecimal code between two full stops. A "-"
    then separates the parts of the gid, e.g. the suffix of the points of a series.
    """
    escapedname = "".join(
        char if char.isascii() and (char.isalnum() or char == "_") else f".{ord(char):x}." for char in seriesname
    )
    return f"subplot{subplotindex}-{escapedname}"


def get_gid_series_name(gid: str) -> str:
    """Return the name of the series of a gid from get_series_gid, e.g. "Fe II" for "subplot0-Fe.20.II"."""
    escapedname = gid.split("-")[1]
    return re.sub(r"\.([0-9a-f]+)\.", lambda match: chr(int(match[1], 16)), escapedname)


def get_default_ion_skip_reason(seriestype: str, ionstr: str, estimatorcolumns: Collection[str]) -> str | None:
    """Return the reason that the default plot list leaves out an element or an ion, or None to keep it.

    averageionisation needs the number density of each ion, and averageexcitation reads the NLTE population files.
    Every other series reads the column of the ion, e.g. nnion_Sr_II.
    """
    atomic_number, ion_stage = get_iontuple(ionstr)
    if not 1 <= atomic_number < len(get_elsymbolslist()):
        # the command gives the error for a name that is not an ion
        return None
    elsymbol = get_elsymbol(atomic_number)
    if f"nnelement_{elsymbol}" not in estimatorcolumns:
        return f"the estimators have no {elsymbol}"
    if seriestype == "averageionisation":
        hasions = any(column.startswith(f"nnion_{elsymbol}_") for column in estimatorcolumns)
        return None if hasions else f"the estimators have no ions of {elsymbol}"
    if seriestype != "averageexcitation" and ion_stage != "ALL":
        column = get_column_name(seriestype, atomic_number, ion_stage)[0]
        return None if column in estimatorcolumns else f"the estimators have no {column}"
    return None


def get_default_plotitem_skip_reason(
    plotitems: t.Any, estimatorcolumns: Collection[str], modelpath: str | Path | None = None
) -> str | None:
    """Return the reason that the default plot list leaves out a plot item for this model, or None to keep it.

    The built-in plot list names particular elements (e.g. Sr), which most models do not contain. This is only
    applied to that default list: an explicitly requested plot item is never dropped, so a typo there still raises.
    An ion series stays if it has one of its ions. averageionisation and averageexcitation need each element.
    """
    if isinstance(plotitems, pl.Expr) or is_expression_item(plotitems):
        try:
            expr = plotitems if isinstance(plotitems, pl.Expr) else evaluate_expression_text(plotitems)
        except (ValueError, TypeError):
            # the command evaluates the text again, and it gives the error
            return None
        if absentcolumns := [name for name in expr.meta.root_names() if name not in estimatorcolumns]:
            return f"the estimators have no {absentcolumns[0]}"
        # an expression can also fail on the columns of the model, e.g. a selector that matches no column
        text = plotitems if isinstance(plotitems, str) else str(plotitems)
        problem = get_evaluated_expression_problem(expr, text, estimatorcolumns)
        return None if problem is None else problem[0][0].lower() + problem[0][1:]

    if isinstance(plotitems, str):
        variable = VARIABLE_ALIASES.get(plotitems, plotitems)
        # an estimator variable always wins over the element reading of its name, because several estimator names
        # are also element symbols (Te is tellurium, W is tungsten)
        if variable in estimatorcolumns:
            return None
        if 1 <= get_iontuple(variable)[0] < len(get_elsymbolslist()):
            return get_default_ion_skip_reason("populations", variable, estimatorcolumns)
        return f"the estimators have no {variable}"

    if not isinstance(plotitems, (list, tuple)) or not plotitems:
        return None

    first = plotitems[0]
    # a polars expression as the first item has no truth value for a comparison with a string
    if isinstance(first, str) and get_directive_name(first) is not None:
        return None

    if (
        len(plotitems) == 2
        and isinstance(first, str)
        and isinstance(plotitems[1], (list, tuple))
        and (is_seriestype(first, estimatorcolumns) or is_ionseriestype(first, estimatorcolumns, plotitems[1]))
    ):
        # initabundances/initmasses series read the input model file, not the estimators, so the element names in
        # those items say nothing about which estimator columns exist
        if first in {"initabundances", "initmasses"} or first.startswith("levelpopulation"):
            return None
        # averageexcitation reads the NLTE population files, which a model need not have written
        if first == "averageexcitation" and modelpath is not None and not has_nlte_populations(modelpath):
            return "the model has no NLTE population files (nlte_*.out)"
        reasons = [get_default_ion_skip_reason(first, ionstr, estimatorcolumns) for ionstr in plotitems[1]]
        if first in {"averageionisation", "averageexcitation"}:
            return next((reason for reason in reasons if reason is not None), None)
        return reasons[0] if reasons and None not in reasons else None

    return next(
        (
            reason
            for item in plotitems
            if (reason := get_default_plotitem_skip_reason(item, estimatorcolumns, modelpath)) is not None
        ),
        None,
    )


def get_model_default_plotlist(
    estimatorcolumns: Collection[str], modelpath: str | Path | None
) -> tuple[list[t.Any], list[tuple[t.Any, str]]]:
    """Return the default plot items that apply to this model, and each other default item with the reason."""
    plotlist: list[t.Any] = []
    skippedplotlist: list[tuple[t.Any, str]] = []
    for plotitems in get_default_plotlist():
        reason = get_default_plotitem_skip_reason(plotitems, estimatorcolumns, modelpath)
        if reason is None:
            plotlist.append(plotitems)
        else:
            skippedplotlist.append((plotitems, reason))
    return plotlist, skippedplotlist


def get_ionentry_sortkey(entry: tuple[tuple[int, str | int], str]) -> tuple[int, int, int, str]:
    """Return the sort key of a pair of an ion tuple and its name in a plot item, see get_iontuple_sortkey."""
    return get_iontuple_sortkey(entry[0])


def get_population_normfactor(seriestype: str, poptype: str, atomic_number: int) -> pl.Expr:
    """Return the divisor that turns the number density of an ion into the population type, e.g. elpop."""
    if seriestype == "populations" and poptype == "elpop":
        return pl.col(f"nnelement_{get_elsymbol(atomic_number)}")
    if seriestype == "populations" and poptype == "totalpop":
        return pl.col("nntot")
    return pl.lit(1)


def get_ion_series_weight(
    seriestype: str, poptype: str, atomic_number: int, ion_stage: str | int, estimatorcolumns: Collection[str]
) -> tuple[pl.Expr, str]:
    """Return the weight of a cell in the mean of an ion series, and the name of the weight.

    The weight multiplies the volume and the duration.

    A fraction of the element or of all the nuclei gives the ratio of the totals of a bin when the weight is its
    divisor. A rate for each ion, e.g. gamma_NT, takes the number of the ion as its weight, as averageexcitation does.
    The reader gives 0 for a rate in a cell that holds none of the element, and that weight leaves such a cell out.
    A number density, e.g. nnion_Fe_II, and a rate for each unit of volume, e.g. cooling_coll_Fe_II, take the volume
    alone. A mass fraction, e.g. init_X_Fe, takes the mass.
    """
    elsymbol = get_elsymbol(atomic_number)
    if seriestype == "populations" and poptype in {"elpop", "totalpop"}:
        nuclei = f"{elsymbol} nuclei" if poptype == "elpop" else "nuclei"
        normfactor = get_population_normfactor(seriestype, poptype, atomic_number)
        return normfactor, f"number of {nuclei} in the cell times timestep duration"
    column = get_column_name(seriestype, atomic_number, ion_stage)[0]
    if is_quantity_per_unit_mass(column):
        return pl.col("rho"), "cell mass times timestep duration"
    if seriestype == "populations" or get_units(column, latex=False) in {"cm^-3", "erg/s/cm^3"}:
        return pl.lit(1.0), "cell volume times timestep duration"

    popcolumn = get_column_name("populations", atomic_number, ion_stage)[0]
    if popcolumn in estimatorcolumns:
        return pl.col(
            popcolumn
        ), f"number of {get_ionstring(atomic_number, ion_stage)} ions in the cell times timestep duration"
    elementcolumn = f"nnelement_{elsymbol}"
    if elementcolumn in estimatorcolumns:
        return pl.col(elementcolumn), f"number of {elsymbol} nuclei in the cell times timestep duration"
    return pl.lit(1.0), "cell volume times timestep duration"


def get_series_weight(
    colexpr: pl.Expr, firstcolumn: str, estimatorcolumns: Collection[str]
) -> tuple[pl.Expr, str, str]:
    """Return the weight of a cell in the mean of an expression, its name, and the column that gives it.

    The first column gives the weight. Thus gamma_NT_Fe_II takes the weight of the ion series gamma_NT for Fe II. The
    product of such a rate and a density, e.g. gamma_NT_Fe_II * nnion_Fe_II, is a rate for each unit of volume. Thus
    the density then gives the weight, in each order of the factors.
    """
    if split := split_species_suffix(firstcolumn):
        family, species = split
        atomic_number, ion_stage = get_iontuple(species)
        if isinstance(ion_stage, int):
            weight, weightname = get_ion_series_weight(family, "absolute", atomic_number, ion_stage, estimatorcolumns)
            # a weight that reads a column is the number of the ions or the nuclei
            inputcolumns = get_input_columns(colexpr, estimatorcolumns) if weight.meta.root_names() else []
            densitycolumn = next(
                (column for column in inputcolumns if get_units(column, latex=False) in {"cm^-3", "g/cm^3"}), None
            )
            if densitycolumn is None:
                return weight, weightname, firstcolumn
            return pl.lit(1.0), "cell volume times timestep duration", densitycolumn
    if is_quantity_per_unit_mass(firstcolumn):
        return pl.col("rho"), "cell mass times timestep duration", firstcolumn
    return pl.lit(1.0), "cell volume times timestep duration", firstcolumn


def get_cylindrical_velocity_expr(estimatorcolumns: Collection[str]) -> pl.Expr:
    """Return the velocity of each cell from the rotation axis in cm/s. A 1D model has no such axis, thus it stops."""
    if "vel_rcyl_mid" in estimatorcolumns:
        return pl.col("vel_rcyl_mid")
    if "vel_x_mid" not in estimatorcolumns:
        exit_with_error(
            "The ion population type cylradialdensity needs a cylindrical radius, and a 1D model has none",
            "Give --ionpoptype radialdensity for the radial density of a 1D model",
        )
    return (pl.col("vel_x_mid") ** 2 + pl.col("vel_y_mid") ** 2).sqrt()


def require_codecomparison_ion_fraction(poptype: str) -> None:
    """Use only the ion fraction of the element in a code comparison plot."""
    if poptype != "elpop":
        exit_with_error(
            "A code comparison file gives the ion fractions n_ion / n_element and no element density."
            f" Thus it has no ion population of type '{poptype}'",
            "Give --ionpoptype elpop for the fraction of each ion in its element",
        )
    print_detail(
        "A code comparison file gives no element density. The weight of each ion fraction is the total atom"
        " density times the cell volume times the timestep duration"
    )


def get_multi_ion_series_plans(
    settings: SubplotSettings,
    seriestype: str,
    ionlist: Sequence[str],
    estimators: pl.LazyFrame,
    fullrangeestimators: pl.LazyFrame,
    modelpath: str | Path,
    poptype: str,
    args: argparse.Namespace,
    **plotkwargs: t.Any,
) -> list[SeriesPlan]:
    """Return the series of an ion-specific property, e.g. populations.

    The poptype parameter sets the normalisation of a population series. Each subplot carries its own
    value, thus one figure can show an absolute density in one subplot and an ion fraction in another.

    fullrangeestimators holds the cells outside --xmin and --xmax also, see get_xlist. A cumulative count sums them,
    thus the value at an x does not change with the x range of the plot.
    """
    if unknownnames := [ionstr for ionstr in ionlist if not is_valid_ion(ionstr)]:
        print_warning(
            f"Can't plot {seriestype} for {', '.join(unknownnames)} because this is no element, ion, or isotope"
        )
    # the series of an ion keeps the name of its plot item, e.g. "Fe 2" or "Fe II", because a series style uses it. Two
    # spellings of one ion give two series, as two plot items do
    ionentries = sorted(
        ((get_iontuple(ionstr), ionstr) for ionstr in ionlist if ionstr not in unknownnames), key=get_ionentry_sortkey
    )
    print(f"Subplot with ions: {[iontuple for iontuple, _ in ionentries]}")

    missingions: set[tuple[int, str | int]] = set()
    if not args.classicartis:
        try:
            compositiondata = get_composition_data(modelpath)
        except FileNotFoundError:
            # the pass over the estimator columns below drops an ion that this model holds no column for,
            # thus the plot still gives the other ions
            print_warning("Could not read an ARTIS compositiondata.txt file to check ion availability")
        else:
            for (atomic_number, ion_stage), _ in ionentries:
                if (
                    isinstance(ion_stage, int)
                    and compositiondata.filter(
                        (pl.col("Z") == atomic_number)
                        & (pl.col("lowermost_ion_stage") <= ion_stage)
                        & (pl.col("uppermost_ion_stage") >= ion_stage)
                    ).is_empty()
                ):
                    missingions.add((atomic_number, ion_stage))

    if missingions:
        print_warning(f"Can't plot {seriestype} for {missingions} because these ions are not in compositiondata.txt")

    ionentries = [entry for entry in ionentries if entry[0] not in missingions]

    # An ion of the model can still have no column of this series. The top ion of an element has no
    # gamma_NT and no bound-free cooling. Drop such an ion here, so that the plot gives the others.
    estimatorcolumns = estimators.collect_schema().names()
    nocolumnions = {
        iontuple for iontuple, _ in ionentries if get_column_name(seriestype, *iontuple)[0] not in estimatorcolumns
    }
    if nocolumnions:
        print_warning(f"Can't plot {seriestype} for {nocolumnions} because the estimators hold no such column")

    ionentries = [entry for entry in ionentries if entry[0] not in nocolumnions]

    if seriestype == "populations" and ionentries and path_is_codecomparison(modelpath):
        require_codecomparison_ion_fraction(poptype)
    if seriestype == "populations" and poptype == "cumulative":
        print_detail(f"The cumulative count of each timestep sums the cells in the order of {args.x}")

    # the colour of an ion comes from its stage, thus Fe II and Co II take the same colour. A subplot of more than one
    # element thus keeps the colours of the elements, and the ions of an element differ by the dash
    colorbyion = args.colorbyion and len({atomic_number for (atomic_number, _), _ in ionentries}) == 1
    if args.colorbyion and not colorbyion:
        settings["elementcolours"] = True
    plans = []
    for seriesindex, ((atomic_number, ion_stage), seriesname) in enumerate(ionentries):
        colname, ionstr = get_column_name(seriestype, atomic_number, ion_stage)
        expr_yvals = pl.col(colname)
        print(f"  Plotting {seriestype} {ionstr.replace('_', ' ')}")

        # a radial density and a cumulative count take the number density, and the code below converts it
        expr_normfactor = get_population_normfactor(seriestype, poptype, atomic_number)

        # convert the volumetric number density [cm^-3] with the radius of each cell. A radial density
        # is dN/dr [cm^-1], and a cylindrical radial density is dN/drcyl/dz [cm^-2]. Only a population is a
        # number density. A rate such as gamma_NT keeps its value, as the image plots already do
        ispopulation = seriestype == "populations"
        expr_tmid_s = pl.col("tmid_days") * day_to_s
        if ispopulation and poptype == "radialdensity":
            expr_yvals *= 4 * math.pi * (pl.col("vel_r_mid") * expr_tmid_s).pow(2)
        elif ispopulation and poptype == "cylradialdensity":
            expr_yvals *= 2 * math.pi * get_cylindrical_velocity_expr(estimatorcolumns) * expr_tmid_s

        dfion = estimators
        if ispopulation and poptype == "cumulative":
            # multiply each cell's number density by its volume before the sum, so the result is a particle count
            # the sum is over the cells of one timestep, thus it must restart at each timestep
            # the cells at one x value get different partial sums, and the line takes the mean at each x. Thus each
            # cell takes the largest partial sum at its x value, which counts each cell up to and at that x
            dfion = estimators.join(
                fullrangeestimators.with_columns(
                    cumulativecount=(expr_yvals * pl.col("volume")).cum_sum().over("timestep")
                ).select("timestep", "modelgridindex", pl.col("cumulativecount").max().over("timestep", "xvalue")),
                on=["timestep", "modelgridindex"],
                how="left",
                maintain_order="left",
            )
            expr_yvals = pl.col("cumulativecount")

        weight, weightname = get_ion_series_weight(seriestype, poptype, atomic_number, ion_stage, estimatorcolumns)
        dfseries = dfion.select(
            (pl.col("deltavol_deltat") * weight).alias("celltsweight"),
            # 0/0 gives NaN for a cell that holds none of the element. Make it null. The weighted
            # mean in get_line_points then drops the cell and does not count it as zero.
            (expr_yvals / expr_normfactor).fill_nan(None).alias("yvalue"),
            cs.starts_with("xvalue", "xbin_"),
        )

        plotlabel = str(
            ion_stage
            if hasattr(ion_stage, "lower") and ion_stage != "ALL"
            else get_ionstring(atomic_number, ion_stage, style="chargelatex")
        )

        # an element takes the first style. An isotope has no ion stage, thus its place in the list
        # separates it from the other isotopes of its element
        if ion_stage == "ALL":
            variantindex = 0
        elif isinstance(ion_stage, int):
            variantindex = ion_stage - 1
        else:
            variantindex = seriesindex

        color, dashes, linewidth = get_ion_series_style(
            atomic_number, variantindex, colorbyion, iselement=ion_stage == "ALL"
        )

        if plotkwargs.get("linestyle", "solid") != "None":
            plotkwargs["dashes"] = dashes

        plans.append(
            SeriesPlan(
                label=plotlabel,
                dfseries=dfseries,
                plotkwargs={"linewidth": linewidth, "color": color} | plotkwargs,
                seriesname=seriesname,
                weightname=weightname,
            )
        )

    settings["ylabel"] = POPTYPE_YLABELS[poptype] if seriestype == "populations" else get_varname_formatted(seriestype)

    if plans:
        settings["cliplogbottom"] = True

    return plans


def get_series_label(seriesname: str) -> str:
    """Return the name of a series for a label of the plot, with the LaTeX name of a variable.

    The text of an expression names its series, and matplotlib reads the text between two $ signs as mathematics, e.g.
    in pl.col("^heating_.*$") + pl.col("^cooling_.*$"). Thus each $ of an expression stays a plain character.
    """
    return seriesname.replace("$", r"\$") if is_expression_item(seriesname) else get_varname_formatted(seriesname)


def get_series_plans(
    settings: SubplotSettings,
    variable: str | pl.Expr,
    showlegend: bool,
    estimators: pl.LazyFrame,
    nounits: bool = False,
    **plotkwargs: t.Any,
) -> list[SeriesPlan]:
    """Return the series of an estimator variable such as Te or TR."""
    estimatorschema = estimators.collect_schema()
    if isinstance(variable, pl.Expr):
        colexpr = variable
    else:
        if variable not in estimatorschema:
            exit_with_error(
                f"'{variable}' is not an estimator variable",
                suggest_names(variable, estimatorschema.names())
                or "Run with --listvariables to see the variables of this model",
            )
        colexpr = pl.col(variable)

    seriesname, variablename, firstcolumn = get_series_variables(colexpr, estimatorschema)

    serieslabel = get_series_label(seriesname)
    units_string = get_units_string(variablename)

    if showlegend:
        linelabel = serieslabel
        if not nounits:
            linelabel += units_string
    else:
        settings["ylabel"] = serieslabel + units_string
        linelabel = None

    weight, weightname, weightcolumn = get_series_weight(colexpr, firstcolumn, estimatorschema)
    series = estimators.with_columns(celltsweight=weight * pl.col("deltavol_deltat"), yvalue=colexpr)

    if variablename in (dictcolors := {"Te": "red", "heating_gamma": "blue", "cooling_adiabatic": "blue"}):
        plotkwargs.setdefault("color", dictcolors[variablename])
    plotkwargs.setdefault("linewidth", 1.5)

    print(f"  Plotting {seriesname}")
    if weightcolumn != seriesname:
        role = "first" if weightcolumn == firstcolumn else "density"
        print(f"  The weight of the mean of {seriesname} is the weight of its {role} column, {weightcolumn}")
    return [
        SeriesPlan(
            label=linelabel,
            dfseries=series,
            plotkwargs=plotkwargs,
            seriesname=seriesname,
            weightname=weightname,
            variablename=variablename,
        )
    ]


def get_xlist(
    xvariable: str, estimators: pl.LazyFrame, timestepslist: Collection[int] | None, args: argparse.Namespace
) -> tuple[list[float | int], list[int], list[int], pl.LazyFrame, pl.LazyFrame, tuple[float, float]]:
    """Return the x values, cells, and timesteps to plot, the two frames of estimators, and the x limits.

    The first frame holds the rows inside --xmin and --xmax. The second frame holds each row with a finite x value, in
    the order of x, for a sum that starts outside the plotted range.

    The x limits are --xmin and --xmax, or else the range of the x values. A histogram with the extent of each cell or
    timestep takes the outer edges of the extents in place of the range.

    With --logscalex, the bins have equal widths in ln(x), and the first frame leaves out each x value at or below zero.
    """
    logscalex = getattr(args, "logscalex", False)
    if logscalex:
        args.xmin = log_axis_limit(args.xmin, logscale=True, argname="-xmin")
        args.xmax = log_axis_limit(args.xmax, logscale=True, argname="-xmax")

    if timestepslist is not None:
        estimators = estimators.filter(pl.col("timestep").is_in(timestepslist))

    if xvariable in {"cellid", "modelgridindex"}:
        estimators = estimators.with_columns(xvalue=pl.col("modelgridindex"))
    elif xvariable == "timestep":
        estimators = estimators.with_columns(xvalue=pl.col("timestep"))
    elif xvariable == "time":
        estimators = estimators.with_columns(xvalue=pl.col("tmid_days"))
    elif xvariable in {"velocity", "beta"}:
        velcolumn = "vel_r_mid"
        scalefactor = km_to_cm if xvariable == "velocity" else C_cm_per_s
        # polars divides a long column and a short column by different methods, and the results can differ in the
        # last bit. A product with the reciprocal does not, thus one shell keeps one x value in each group_by
        estimators = estimators.with_columns(xvalue=(pl.col(velcolumn) * (1.0 / scalefactor)))
    else:
        # -x takes any variable of the model as well as the four names above, thus no choices list can
        # hold them. A name that no model gives must still say what the choices are
        columns = estimators.collect_schema().names()
        if xvariable not in columns:
            suggestion = suggest_names(xvariable, columns)
            exit_with_error(
                f"'{xvariable}' is not a variable of this model, thus the horizontal axis cannot show it",
                f"{suggestion + ' ' if suggestion else ''}The other choices are time, timestep, velocity, and "
                "beta. Run with --listvariables to see every variable of this model",
            )

        estimators = estimators.with_columns(xvalue=pl.col(xvariable))

    # a row with no finite x value has no place on the axis, e.g. tmid_days_prevtimestep at the first timestep. The
    # minimum of such a list gave a TypeError, and set_xlim refuses a NaN or an infinite limit
    hasxvalue = pl.col("xvalue").is_not_null() & pl.col("xvalue").cast(pl.Float64).is_finite()
    # cells at one x value need a fixed order, because a sum over them can stop between two of them
    fullrangeestimators = estimators.filter(hasxvalue).sort("xvalue", "modelgridindex")
    isonaxis = (hasxvalue & (pl.col("xvalue") > 0)) if logscalex else hasxvalue
    xvalues = pl.col("xvalue").filter(isonaxis)
    # one collect gives the statistics and the unique values. The command line can give the statistics, and then the
    # query leaves them out
    statexprs: dict[str, pl.Expr] = {
        "rowcount": pl.len(),
        "noxvaluecount": (~hasxvalue).sum(),
        "offaxiscount": (hasxvalue & ~isonaxis).sum(),
    }
    if args.xmin is None:
        statexprs["xmin"] = xvalues.min()
    if args.xmax is None:
        statexprs["xmax"] = xvalues.max()
    # a time axis gives one x value to each timestep, and get_line_points averages the cells at each x value. Automatic
    # bins would merge the timesteps of a model that has more cells than timesteps, thus only a spatial axis takes them
    if args.xbins is None and xvariable not in TIME_XVARIABLES:
        statexprs["multiple_points_per_xvalue"] = (
            xvalues.n_unique() * pl.col("timestep").filter(isonaxis).n_unique() < isonaxis.sum()
        )
    if args.xbins is None or args.xbins < 0:
        # the automatic bins need this. The full sort is small beside a round trip
        statexprs["xdeltamax"] = (xvalues.log() if logscalex else xvalues).sort().diff().max()
    cellextent = get_cell_x_extent(xvariable, estimators.collect_schema().names()) if args.histogram else None
    if cellextent is not None:
        # the bins with no value of a series stay in the x range, as the x values of a plot with no histogram do
        # the inner cell of a model starts at zero, and a log axis does not show zero
        hasloweredgeonaxis = (isonaxis & (cellextent[0] > 0.0)) if logscalex else isonaxis
        statexprs["xextentmin"] = cellextent[0].filter(hasloweredgeonaxis).min()
        statexprs["xextentmax"] = cellextent[1].filter(isonaxis).max()

    inxrange = isonaxis
    if args.xmin is not None:
        inxrange &= pl.col("xvalue") >= args.xmin
    if args.xmax is not None:
        inxrange &= pl.col("xvalue") <= args.xmax
    # sort all three: mgilist[0] and timestepslist[0] name the output file and the figure title,
    # and polars' unique() does not maintain order, so an unsorted list makes those vary between runs
    uniqueexprs = {
        column: pl.col(column).filter(inxrange).unique().sort().implode()
        for column in ("xvalue", "modelgridindex", "timestep")
    }

    stats = estimators.select(**statexprs, **uniqueexprs).collect().row(0, named=True)

    # a selection with no rows has no minimum and no maximum, and the bins below need both
    if stats["rowcount"] == 0:
        raise NoEstimatorRowsError(get_no_rows_message(timestepslist, args))
    if stats["noxvaluecount"] == stats["rowcount"]:
        msg = f"-x {xvariable} has no value in the timesteps and the cells of the plot"
        raise ValueError(msg)
    if stats["noxvaluecount"] > 0:
        print_warning(
            f"{stats['noxvaluecount']} of the {stats['rowcount']} pairs of a cell and a timestep have no finite"
            f" value of {xvariable}, thus the plot leaves them out"
        )
    if stats["offaxiscount"] > 0:
        if stats["offaxiscount"] == stats["rowcount"] - stats["noxvaluecount"]:
            exit_with_error(
                f"-x {xvariable} has no value above zero in the timesteps and the cells of the plot,"
                " thus a log axis cannot show it",
                "Remove --logscalex, or choose a different -x",
            )
        print_warning(
            f"{stats['offaxiscount']} of the {stats['rowcount']} pairs of a cell and a timestep have a value of"
            f" {xvariable} at or below zero. A log axis cannot show such a value, thus the plot leaves them out"
        )

    xmin = stats["xmin"] if args.xmin is None else args.xmin
    xmax = stats["xmax"] if args.xmax is None else args.xmax

    # -xbins 0 draws the points alone. The points reach the plot only with --markers, thus this turns it on
    if args.xbins == 0:
        args.markers = True

    if stats.get("multiple_points_per_xvalue"):
        print("There are multiple plot points per x value. Using automatic bins (use --xbins N to change this)")
        args.xbins = -1

    if args.xbins is not None and args.xbins < 0:
        xdeltamax = stats["xdeltamax"]
        if not xdeltamax:
            # a single row gives None, and a column that holds one x value gives 0.0
            print(f"The x values give no interval to bin by ({xdeltamax}). Setting xbins to 25")
            args.xbins = 25
        elif xvalue_count_fits_bins_of_largest_interval(stats["xvalue"], xdeltamax, logscalex):
            # e.g. the radial shells of a spherical model. Bins of this width have their edges on the x values. Thus
            # such a bin merges two shells and moves the others by up to half a shell
            print(
                f"The {len(stats['xvalue'])} x values are not more than the bins of their largest interval {xdeltamax},"
                " plus one. Thus each x value gets one point, with the mean of its cells"
            )
            args.xbins = None
            args.colorbyion = True
        else:
            args.xbins = int((math.log(xmax) - math.log(xmin) if logscalex else xmax - xmin) / xdeltamax)
            print(
                f"Setting xbins to {args.xbins} based on data range [{xmin}, {xmax}]"
                f" and largest x interval of {xdeltamax}"
            )
            if args.xbins <= 3:
                print(f"  Would have only {args.xbins} bins. Replacing with 25")
                args.xbins = 25

    if args.xbins:
        # the ions of an element have one colour and a different dash, and a shaded area or a marker of a bin has no
        # dash. Thus each ion of a plot with bins takes a colour of its own
        args.colorbyion = True
        # -xbins gives the number of bins, thus the number of edges is one more than that. It gave
        # the number of edges before, thus "-xbins 30" drew 29 bins and the help said 30
        # a range of zero width gives equal edges, and equal edges give an error. Thus one bin holds all the x values
        xbinedges = (np.geomspace if logscalex else np.linspace)(xmin, xmax, args.xbins + 1 if xmax > xmin else 2)
        xlower = xbinedges[:-1]
        xupper = xbinedges[1:]
        xmids = np.sqrt(xlower) * np.sqrt(xupper) if logscalex else (xlower + xupper) / 2
        # the function gets only the interior edges. Thus a value at an outer edge goes into the first or the last bin
        xbinindex = get_bin_index_expr(pl.col("xvalue"), xbinedges[1:-1], right_closed=True) + 1
        estimators = estimators.with_columns(xbinindex=xbinindex).with_columns(
            xvalue_binned=pl.lit(pl.Series(xmids)).gather(pl.col("xbinindex"))
        )
        if args.histogram and xmax > xmin:
            print_detail(f"--histogram draws each of the {args.xbins} bins from its lower edge to its upper edge")
            estimators = estimators.with_columns(
                xbin_lower=pl.lit(pl.Series(xlower)).gather(pl.col("xbinindex")),
                xbin_upper=pl.lit(pl.Series(xupper)).gather(pl.col("xbinindex")),
            )
        estimators = estimators.drop("xbinindex")
    else:
        estimators = estimators.with_columns(xvalue_binned=pl.col("xvalue"))

    xlimits = (xmin, xmax)
    # a bin of a range of zero width has no width, thus the steps take the extent of the cells or the timesteps
    if args.histogram and (not args.xbins or xmax <= xmin):
        if cellextent is None:
            exit_with_error(
                f"--histogram needs the extent of each point on the horizontal axis, and -x {xvariable} gives none",
                "Give --xbins N for a range of more than one x value. The histogram then shows the extent of each bin",
            )
        xlower, xupper, extentsource = cellextent
        print_detail(f"--histogram draws {extentsource}, thus each step gives the value across the full extent")
        estimators = estimators.with_columns(xbin_lower=xlower, xbin_upper=xupper)
        extentmin = stats["xextentmin"]
        # a log axis does not show a lower edge at zero, thus the midpoint of that cell keeps the cell on the axis
        if logscalex:
            extentmin = xmin if extentmin is None else min(extentmin, xmin)
        xlimits = (
            extentmin if args.xmin is None else args.xmin,
            stats["xextentmax"] if args.xmax is None else args.xmax,
        )

    estimators = estimators.filter(inxrange).sort("xvalue")

    xlist, mgilist, timesteps = (stats[column] for column in ("xvalue", "modelgridindex", "timestep"))
    if not xlist:
        raise NoEstimatorRowsError(get_no_rows_message(timestepslist, args))

    return xlist, mgilist, timesteps, estimators, fullrangeestimators, xlimits


def get_cell_x_extent(xvariable: str, columns: Collection[str]) -> tuple[pl.Expr, pl.Expr, str] | None:
    """Return the lower edge and the upper edge of each point on the x axis and their source, or None if unknown.

    A velocity axis takes the inner and the outer velocity of the cell. A time axis takes the start and the end of the
    timestep. A cell number or a timestep number covers the interval of width 1 around it. A column with "_mid" in its
    name, e.g. vel_x_mid_on_c of a line slice, takes the columns with "_min" and "_max" in its place.
    """
    lowercolumn, uppercolumn = xvariable.replace("_mid", "_min"), xvariable.replace("_mid", "_max")
    if "_mid" in xvariable and lowercolumn in columns and uppercolumn in columns:
        return pl.col(lowercolumn), pl.col(uppercolumn), f"each cell from {lowercolumn} to {uppercolumn} of the model"
    if xvariable in {"velocity", "beta"}:
        scalefactor = km_to_cm if xvariable == "velocity" else C_cm_per_s
        return (
            pl.col("vel_r_min") * (1.0 / scalefactor),
            pl.col("vel_r_max") * (1.0 / scalefactor),
            "each cell from its inner to its outer velocity (vel_r_min to vel_r_max of the model)",
        )
    if xvariable == "time":
        return (
            pl.col("tstart_days"),
            pl.col("tstart_days") + pl.col("twidth_days"),
            "each timestep from its start to its end (tstart_days and twidth_days of the timesteps)",
        )
    if xvariable in {"cellid", "modelgridindex", "timestep"}:
        xcolumn = "timestep" if xvariable == "timestep" else "modelgridindex"
        return (
            pl.col(xcolumn) - 0.5,
            pl.col(xcolumn) + 0.5,
            f"each {xvariable} number from 0.5 below it to 0.5 above it",
        )
    return None


class NoEstimatorRowsError(ValueError):
    """The estimators hold no row for the timesteps, the cells, and the x range of a plot.

    The command then names the cells and the timesteps that hold data. The server sends this error back to the client.
    """


def get_no_rows_message(timestepslist: Collection[int] | None, args: argparse.Namespace) -> str:
    """Return the message of a plot whose selection of timesteps, cells, and x range gives no estimator row.

    The parser expands a range of cells, and the code before the plot converts --xmin and --xmax. Thus the message
    gives the size of the selection and not those values. A status line shows one line of the message.
    """
    parts: list[str] = []
    if timestepslist:
        parts.append(f"the timesteps {min(timestepslist)} to {max(timestepslist)}")
    if args.modelgridindex is not None:
        cells: list[int] = args.modelgridindex
        parts.append(
            f"the cells {', '.join(map(str, cells))}"
            if len(cells) <= 3
            else f"{len(cells)} cells from {min(cells)} to {max(cells)}"
        )
    if args.xmin is not None or args.xmax is not None:
        parts.append("the x range of --xmin and --xmax")
    return f"The estimators hold no row for {', '.join(parts)}" if parts else "The estimators hold no row"


def get_data_range(ax: mplax.Axes) -> tuple[float, float] | None:
    """Return the lowest and the highest value that the axes draw, or None when they draw nothing.

    The vertical range of the axes carries a margin above and below the data, thus a test against that
    range accepts a limit that leaves every point out of view.
    """
    drawn, _ = get_drawn_values(ax)
    finite = drawn[np.isfinite(drawn)]

    return (float(finite.min()), float(finite.max())) if finite.size > 0 else None


def get_subplot_plans(
    timestepslist: list[int],
    plotitems: list[t.Any],
    mgilist: list[int],
    modelpath: str | Path,
    estimators: pl.LazyFrame,
    fullrangeestimators: pl.LazyFrame,
    args: argparse.Namespace,
    exctemperaturecolumn: str | None,
    **plotkwargs: t.Any,
) -> tuple[list[SeriesPlan], SubplotSettings]:
    """Return the series of a subplot of the ARTIS estimators before the collection, and the settings of its axes.

    The caller collects the series of all the subplots in one call. exctemperaturecolumn is the column of T_exc that
    get_averageexcitation_temperature_column gives for the plot list.
    """
    settings: SubplotSettings = {"showlegend": False, "legendncols": 1}
    # the text of an expression item names its series, and get_series_variables gives the variable of its units
    exprcolumns = estimators.collect_schema() if any(isinstance(var, pl.Expr) for var in plotitems) else pl.Schema()
    ylabels = [
        get_ylabel(get_series_variables(var, exprcolumns)[1] if isinstance(var, pl.Expr) else var)
        for var in plotitems
        if isinstance(var, str | pl.Expr)
    ]
    seriescount = len(ylabels)
    sameylabel = len(set(ylabels)) <= 1
    print(f"Subplot: {plotitems}")

    remaining_plotitems: list[t.Any] = []
    # the -ionpoptype argument gives the type for the whole figure. A directive of a subplot replaces it
    poptype = args.poptype
    for plotitem in plotitems:
        if isinstance(plotitem, str | pl.Expr):
            remaining_plotitems.append(plotitem)
            continue
        seriestype, params = plotitem
        seriestype = get_directive_name(seriestype) or seriestype
        if seriestype == "ymin":
            # only record it. set_ylim stops the autoscale of the full axis. A limit before draw_subplot draws the
            # series thus keeps the other side at its value before the data
            settings["ymin"] = float(params)

        elif seriestype == "ymax":
            settings["ymax"] = float(params)

        elif seriestype == "ionpoptype":
            poptype = str(params)
            if poptype not in POPTYPE_YLABELS:
                suggestion = suggest_names(poptype, POPTYPE_YLABELS)
                exit_with_error(
                    f"'{poptype}' is not an ion population type",
                    f"{suggestion + ' ' if suggestion else ''}The types are {', '.join(POPTYPE_YLABELS)}",
                )

        elif seriestype == "yscale":
            # "lin" is the alias that the -yscale argument of the light curve commands also accepts
            settings["yscale"] = "linear" if params == "lin" else str(params)
        else:
            remaining_plotitems.append(plotitem)

    plans: list[SeriesPlan] = []
    for plotitem in remaining_plotitems:
        if isinstance(plotitem, str | pl.Expr):
            variablename = plotitem.meta.output_name() if isinstance(plotitem, pl.Expr) else plotitem
            assert isinstance(variablename, str)
            showlegend = seriescount > 1 or len(variablename) > 35 or not sameylabel
            settings["showlegend"] = showlegend
            plans += get_series_plans(
                settings=settings,
                variable=plotitem,
                showlegend=showlegend,
                estimators=estimators,
                nounits=sameylabel,
                **plotkwargs,
            )
            if showlegend and sameylabel:
                settings["ylabel"] = ylabels[0]
        else:  # it's a sequence of values
            seriestype, params = plotitem
            settings["showlegend"] = True

            if seriestype in {"initabundances", "initmasses"}:
                assert isinstance(params, list)
                plans += get_init_abundance_plans(
                    settings=settings, specieslist=params, estimators=estimators, seriestype=seriestype, **plotkwargs
                )

            elif seriestype == "levelpopulation" or seriestype.startswith("levelpopulation_"):
                plans += get_levelpop_plans(settings, seriestype, params, timestepslist, mgilist, modelpath, estimators)

            elif seriestype == "averageionisation":
                plans += get_average_ionisation_plans(settings, params, estimators, **plotkwargs)

            elif seriestype == "averageexcitation":
                assert exctemperaturecolumn is not None, "a plot list with averageexcitation has a column of T_exc"
                plans += get_average_excitation_plans(
                    settings,
                    params,
                    timestepslist,
                    mgilist,
                    estimators,
                    modelpath,
                    exctemperaturecolumn,
                    colorbyion=args.colorbyion,
                    **plotkwargs,
                )

            else:
                # an ion population plot reads best on a log scale, thus that is the default here. A
                # yscale directive of the plot item wins over it
                yscale = settings.setdefault("yscale", "log")
                if seriestype == "populations" and len(params) > 2 and yscale == "log":
                    settings["legendncols"] = 2

                plans += get_multi_ion_series_plans(
                    settings=settings,
                    seriestype=seriestype,
                    ionlist=params,
                    estimators=estimators,
                    fullrangeestimators=fullrangeestimators,
                    modelpath=modelpath,
                    poptype=poptype,
                    args=args,
                    **plotkwargs,
                )

    return plans, settings


def finish_subplot(ax: mplax.Axes, args: argparse.Namespace, settings: SubplotSettings) -> None:
    """Apply the limits of the vertical axis and add the legend, after the draw of the data."""
    ymin = settings.get("ymin")
    ymax = settings.get("ymax")
    # Apply the requested limits now that the data has set the range of the axis. A fixed limit of the
    # plot list, e.g. the rho floor of the default list, suits one range of models. A limit outside the
    # data of this model would give an empty panel, thus test each one against the data range first.
    # set_ylim also accepts a bottom above the top, which turns the axis upside down and stays that way
    # through a later autoscale, thus the test has to come before the call and not after it.
    if ymin is not None or ymax is not None:
        # the axis label carries the LaTeX marks of a plot, thus a message on the terminal drops them
        quantity = ax.get_ylabel().translate(str.maketrans("", "", "$\\{}")) or "data"
        datarange = get_data_range(ax)
        if ymin is not None:
            if datarange is None or ymin < datarange[1]:
                ax.set_ylim(bottom=ymin)
            else:
                print_warning(f"Every {quantity} value is below the requested minimum of {ymin}. Using the data range")

        if ymax is not None:
            if datarange is None or ymax > datarange[0]:
                ax.set_ylim(top=ymax)
            else:
                print_warning(f"Every {quantity} value is above the requested maximum of {ymax}. Using the data range")

    if settings.get("showlegend"):
        set_legend(
            ax,
            args,
            keeptop=ymax is not None,
            keepbottom=ymin is not None,
            loc="best",
            handlelength=2,
            frameon=False,
            numpoints=1,
            # one column was the default. An ncols of None makes set_legend fit the columns
            ncols=legendncols if (legendncols := settings.get("legendncols", 1)) > 1 else None,
            markerscale=3,
        )


def get_snapshot_timestrings(
    modelpath: Path | str, timestepslist: Sequence[int], *, multiplot: bool
) -> tuple[str, str]:
    """Return the timesteps and the time range of a snapshot as text for a title and a file name."""
    if multiplot:
        return f"ts{timestepslist[0]:03d}", f"{get_timestep_time(modelpath, timestepslist[0]):.2f}d"

    timestepmin, timestepmax = min(timestepslist), max(timestepslist)

    strtimestep = f"ts{timestepmin:03d}-ts{timestepmax:03d}" if timestepmax != timestepmin else f"ts{timestepmin:03d}"
    timelow_days, timehigh_days = (
        scan_timesteps(Path(modelpath))
        .select(
            pl.col("tstart_days").filter(pl.col("timestep") == timestepmin).first(),
            pl.col("tend_days").filter(pl.col("timestep") == timestepmax).first(),
        )
        .collect()
        .row(0)
    )
    return strtimestep, f"{timelow_days:.2f}d-{timehigh_days:.2f}d"


def get_subplot_grid(nsubplots: int, subplotsperrow: int) -> tuple[int, int]:
    """Return the number of rows and of columns of a figure of subplots, which fills each row from the left."""
    if subplotsperrow < 1:
        exit_with_error(f"--subplotsperrow {subplotsperrow} gives no column", "Give a number of 1 or more")
    ncols = max(min(subplotsperrow, nsubplots), 1)
    return math.ceil(nsubplots / ncols), ncols


# a figure of estimators often has several columns of subplots, and a frame of the full text width then gives
# labels that are small beside the data. Each frame thus takes 0.7 of the size that -figscale gives
SUBPLOT_FRAMESCALE: t.Final = 0.7
IMAGE_HEIGHT_INCHES: t.Final = 3.5
# measured with matplotlib 3.10: the y label on the left and the colour bar on the right take 1.75 inches, and the x
# label below takes 0.4 inches. Each value has a gap to the next panel
IMAGE_LABEL_INCHES: t.Final = (1.95, 0.55)
# the title has two lines
IMAGE_TITLE_INCHES: t.Final = 0.55


class LineFigureData(t.NamedTuple):
    """The data of a figure of line subplots, which the host of the model gives and the client draws."""

    subplots: list[tuple[list[SeriesData], SubplotSettings]]
    # the limits of the x axis. A range of zero width gives no limits, so that matplotlib keeps its own padding
    xlimits: tuple[float | None, float | None]
    title: str
    # the fields of the filename, see make_figure
    framefields: dict[str, int | str]
    # a line that starts at this x goes to zero, see get_zero_start_query. None for no such line
    zerostartx: float | None = None


# the temperatures that ARTIS limits to the range from MINTEMP to MAXTEMP
TEMPERATURENAMES: t.Final = frozenset({"Te", "TR", "TJ"})


def get_table_xcolumn(xvariable: str) -> str:
    """Return the name of the column of the x values in a data table, which gives the unit of a velocity or a time."""
    return {"velocity": "velocity_kmps", "time": "time_days"}.get(xvariable, xvariable)


def get_line_figure_summary_rows(figuredata: "LineFigureData", args: argparse.Namespace) -> list[dict[str, t.Any]]:
    """Return the fields of the summary of each drawn series, with one dict for each series.

    The keys of the x values name the x variable and its unit as the columns of the table of the points do, e.g.
    velocity_kmps_min. The y values have the unit of the column "units". The column "method" gives the weight of the
    mean. A field is None when the series has no point with a value.
    """
    xcolumn = get_table_xcolumn(args.x)
    rows: list[dict[str, t.Any]] = []
    for subplotindex, (seriesdatas, _) in enumerate(figuredata.subplots):
        for series in seriesdatas:
            summary = series.summary
            if summary is None:
                continue
            hasvalue = summary["valuecount"] > 0
            rows.append({
                # the label of the legend can hold the units or the model, thus the row gives the name of the series
                "series": plain_label(series.seriesname or series.label or ""),
                "subplot": subplotindex,
                "point_count": summary["pointcount"],
                "value_count": summary["valuecount"],
                f"{xcolumn}_min": summary["xmin"],
                f"{xcolumn}_max": summary["xmax"],
                "value_min": summary["ymin"],
                f"{xcolumn}_at_value_min": summary["x_at_ymin"],
                "value_max": summary["ymax"],
                f"{xcolumn}_at_value_max": summary["x_at_ymax"],
                "value_mean": summary["weightedmean"] if hasvalue else None,
                "method": summary["meanweight"] if hasvalue else None,
                "units": summary["units"],
                "empty_bin_count": summary["emptybincount"],
                **{
                    f"{name.lower()}_point_count": summary[f"at_{name}"]
                    for name in ("MINTEMP", "MAXTEMP")
                    if f"at_{name}" in summary
                },
            })
    return rows


def print_line_figure_summary(figuredata: "LineFigureData", args: argparse.Namespace) -> None:
    """Print one line with the statistics of the points of each drawn series, and a warning for each problem.

    The line takes the fields of get_line_figure_summary_rows, thus it agrees with the table _summary. The mean takes
    the weight of the drawn line, which the line names. A point is a cell at a timestep.
    """
    xcolumn = get_table_xcolumn(args.x)
    xunits = get_units(args.x, latex=False)
    xunitstext = f" {xunits}" if xunits else ""
    for row in get_line_figure_summary_rows(figuredata, args):
        yunitstext = f" {row['units']}" if row["units"] else ""
        pointstext = (
            f"{row['value_count']} points"
            if row["value_count"] == row["point_count"]
            else f"{row['value_count']} of {row['point_count']} points with a value"
        )
        parts = [f"subplot {row['subplot']}", pointstext]
        if row["value_count"]:
            parts += [
                f"x {row[f'{xcolumn}_min']:.4g} to {row[f'{xcolumn}_max']:.4g}{xunitstext}",
                f"min {row['value_min']:.4g}{yunitstext} at x = {row[f'{xcolumn}_at_value_min']:.4g}",
                f"max {row['value_max']:.4g}{yunitstext} at x = {row[f'{xcolumn}_at_value_max']:.4g}",
                f"mean {row['value_mean']:.4g}{yunitstext}",
                f"weight of the mean: {row['method']}",
            ]
        warnings = [
            f"{row[f'{name.lower()}_point_count']} points are at {name}, which is a limit of ARTIS and not a physical"
            " value"
            for name in ("MINTEMP", "MAXTEMP")
            if row.get(f"{name.lower()}_point_count")
        ]
        if row["empty_bin_count"]:
            warnings.append(f"{row['empty_bin_count']} x bins have no value, thus the line has a gap or ends early")
        print_series_summary(row["series"], parts, warnings)


def get_figure_summary_table(figuredata: "LineFigureData | ImageFigureData", args: argparse.Namespace) -> pl.DataFrame:
    """Return the table _summary of a figure, with one row for each series and the fields of the frame as columns.

    An image has no summary line, thus its table is empty.
    """
    if not isinstance(figuredata, LineFigureData):
        return pl.DataFrame()
    dfsummary = get_summary_table(get_line_figure_summary_rows(figuredata, args))
    return dfsummary.select(
        *(pl.lit(fieldvalue).alias(fieldname) for fieldname, fieldvalue in figuredata.framefields.items()), pl.all()
    )


def get_zero_start_query(xvariable: str, estimators: pl.LazyFrame, args: argparse.Namespace) -> pl.LazyFrame | None:
    """Return a query of the first x of a line to zero, or None for a plot with no such line.

    The value of an inner cell holds down to zero velocity, thus a velocity line of that cell goes to zero. A 3D model
    can have eight inner cells. A line with no value in an inner cell stops at its first point. A log axis does not
    show zero.
    """
    if getattr(args, "logscalex", False) or xvariable not in {"velocity", "beta"}:
        return None
    # the edges of the inner cells of a 2D or a 3D grid can have rounding errors, e.g. a vel_r_min of 327 cm/s
    isinnercell = pl.col("vel_r_min") <= INNERCELL_EDGE_TOLERANCE * pl.col("vel_r_max")
    return estimators.filter(isinnercell).select(pl.col("xvalue_binned").max())


def get_line_figure_data(
    modelpath: Path | str,
    timestepslist: Collection[int] | None,
    estimators: pl.LazyFrame,
    xvariable: str,
    plotlist: list[list[t.Any]],
    args: argparse.Namespace,
    exctemperaturecolumn: str | None,
) -> LineFigureData:
    """Return the data of a figure with one subplot per entry in plotlist.

    A plot of one cell against time gives the field cell, and a snapshot gives the fields timestep and timedays.
    exctemperaturecolumn is the column of T_exc of the averageexcitation series.
    """
    _, mgilist, timestepslist, estimators, fullrangeestimators, (xmin, xmax) = get_xlist(
        xvariable=xvariable, estimators=estimators, timestepslist=timestepslist, args=args
    )

    subplotplans = [
        get_subplot_plans(
            timestepslist, plotitems, mgilist, modelpath, estimators, fullrangeestimators, args, exctemperaturecolumn
        )
        for plotitems in plotlist
    ]
    temperaturelimits = get_temperature_limits(modelpath)
    queries = [get_subplot_queries(plans, args, temperaturelimits) for plans, _ in subplotplans]
    seriesqueries = [query for subplotqueries in queries for query in subplotqueries]
    zerostartquery = get_zero_start_query(xvariable, estimators, args)
    # one collect_all runs the series of all the subplots in parallel
    frames = pl.collect_all([*seriesqueries, *([] if zerostartquery is None else [zerostartquery])])
    zerostartx = None if zerostartquery is None else frames[len(seriesqueries)].item()
    subplots: list[tuple[list[SeriesData], SubplotSettings]] = []
    firstframe = 0
    for (plans, settings), subplotqueries in zip(subplotplans, queries, strict=True):
        subplotframes = frames[firstframe : firstframe + len(subplotqueries)]
        subplots.append((get_series_data(plans, subplotframes, args), settings))
        firstframe += len(subplotqueries)

    modelname = get_model_name(modelpath)
    framefields: dict[str, int | str]
    # a snapshot of a model of one cell also holds one cell, thus only the horizontal axis tells the two plots apart
    if xvariable in TIME_XVARIABLES and len(set(mgilist)) == 1 and len(timestepslist) > 1:
        figure_title = f"{modelname}\nCell {mgilist[0]}"
        framefields = {"cell": mgilist[0]}
    else:
        strtimestep, strtimedays = get_snapshot_timestrings(modelpath, timestepslist, multiplot=args.multiplot)
        figure_title = f"{modelname}\nTimestep {strtimestep} ({strtimedays})"
        if args.slice is not None:
            figure_title += f", {args.slicelabel}"
        framefields = {"timestep": strtimestep, "timedays": strtimedays}
    if (directionrange := resolve_cell_direction_range(args, modelpath, quiet=True)) is not None:
        figure_title += f", {format_cell_direction_range(directionrange)}"
    if "cell" not in framefields:
        print("  Plotting " + figure_title.replace("\n", " "))

    return LineFigureData(
        subplots=subplots,
        xlimits=(xmin, xmax) if xmin != xmax else (None, None),
        title=figure_title,
        framefields=framefields,
        zerostartx=zerostartx,
    )


def draw_line_figure(
    figuredata: LineFigureData, args: argparse.Namespace, fig: "mplfig.Figure | None" = None
) -> "mplfig.Figure":
    """Draw the line subplots of the data, and return the figure.

    If the caller gives an empty figure as fig, the function draws on it, e.g. for a window that stays open.
    """
    xvariable = args.x
    # each frame holds a size in inches, thus a grid of panels in a paper takes one room for each
    nrows, ncols = get_subplot_grid(len(figuredata.subplots), args.subplotsperrow)
    fig, axesgrid = make_frame_figure(
        args, rows=nrows, cols=ncols, aspect=0.468, sharex=True, framescale=SUBPLOT_FRAMESCALE, fig=fig
    )
    axes = axesgrid.ravel()[: len(figuredata.subplots)]
    for emptyaxis in axesgrid.ravel()[len(figuredata.subplots) :]:
        emptyaxis.set_visible(False)

    # the lowest subplot of each column carries the x labels, also above an empty place of the last row
    for index, ax in enumerate(axes):
        if index + ncols >= len(axes):
            ax.tick_params(axis="x", which="both", labelbottom=True)
            if not args.hidexlabel:
                ax.set_xlabel(f"{get_varname_formatted(xvariable)}{get_units_string(xvariable)}")

    set_axis_properties(axes, args, xlimits=(*figuredata.xlimits, "-xmin"))

    zerostartx, xbinwidth = get_line_ends(figuredata, args)
    # the data has no series styles, thus a change of style in the window needs no new data
    stylesofsubplots = get_styles_of_subplots(args, len(figuredata.subplots))
    for subplotindex, (ax, (series, settings), styles) in enumerate(
        zip(axes, figuredata.subplots, stylesofsubplots, strict=True)
    ):
        draw_subplot(ax, subplotindex, series, settings, args, zerostartx, xbinwidth, styles)
        # a stacked subplot puts its lowest label beside the highest label of the subplot below
        prune_log_ticks(ax.yaxis)

    set_plot_title(axes[0], figuredata.title, args)

    return fig


def get_figure_path(
    figuredata: "LineFigureData | ImageFigureData", args: argparse.Namespace, frameset: "FrameSet"
) -> str:
    """Return the path of the file of a figure, from the template of the frames."""
    # a line of -slice has the plot of a snapshot, thus its file name must hold the line. The fields of an image
    # already name its plane
    slicefields = {"kind": "slice", "plane": get_slice_filetag(args)} if args.slice is not None else {}
    return format_frame_path(frameset.frametemplate, **(slicefields | figuredata.framefields), format=args.format)


def make_figure(
    figuredata: "LineFigureData | ImageFigureData", args: argparse.Namespace, frameset: "FrameSet"
) -> tuple[str, pl.DataFrame | None]:
    """Draw the figure of the data, save it, and return the output filename and the table of the plotted data.

    A frame of a gif or of a merged pdf is one part of the product and not the product, thus --show
    and --open leave it alone. The caller opens the file that holds every frame. The table is None with no
    --print-data and no --write-data, because a table of many frames, cells, and markers costs time and memory.
    """
    fig = draw_figure_data(figuredata, args)
    dftable = get_figure_table(figuredata, args) if args.print_data or args.write_data else None
    outfilename = get_figure_path(figuredata, args, frameset)

    if isinstance(figuredata, LineFigureData):
        print_line_figure_summary(figuredata, args)
    save_figure(fig, outfilename, args=args, isframe=frameset.combines, dpi=args.dpi)

    return outfilename, dftable


def get_figure_table(figuredata: "LineFigureData | ImageFigureData", args: argparse.Namespace) -> pl.DataFrame:
    """Return the table of the plotted data, for --print-data and --write-data."""
    if isinstance(figuredata, LineFigureData):
        return get_line_figure_table(figuredata, args)
    return get_image_figure_table(figuredata, args)


def get_line_figure_table(figuredata: LineFigureData, args: argparse.Namespace) -> pl.DataFrame:
    """Return one table of the plotted points, with one row for each point of each series of each subplot.

    The points are the points of each series in the x range of --xmin and --xmax. A series with x bins gives the
    weighted mean of each bin and the range of the cells in the bin. A series with --xbins 0 gives each point. The
    fields of the frame, e.g. the timestep, are columns, thus each row names its time. The column "points" is "line"
    for a point of the line and "markers" for a point of --markers, because a series with --markers draws both. The
    drawn line repeats its first and its last value at its ends, and the column bin_centre is false for these points.
    With --histogram, the line gives each bin one time, with its edges in two more columns, and it repeats no points.
    """
    xcolumn = get_table_xcolumn(args.x)
    zerostartx, xbinwidth = get_line_ends(figuredata, args)
    dfseriestables: list[pl.DataFrame] = []
    for subplotindex, (seriesdatas, _) in enumerate(figuredata.subplots):
        for series in seriesdatas:
            dfdrawn: list[tuple[str, pl.DataFrame]] = []
            if (dfline := series.dflinepoints) is not None:
                if "xbin_lower" not in dfline.columns:
                    dfline = extend_line_to_its_ends(
                        dfline.with_columns(bin_centre=pl.lit(value=True)),
                        zerostartx,
                        xbinwidth,
                        logxbins=getattr(args, "logscalex", False),
                    )
                dfdrawn.append((
                    "line",
                    dfline.select(
                        pl.col("xvalue_binned").alias(xcolumn),
                        *(
                            pl.col(f"xbin_{edge}").alias(f"{xcolumn}_{edge}")
                            for edge in ("lower", "upper")
                            if f"xbin_{edge}" in dfline.columns
                        ),
                        pl.col("yvalue_binned").alias("value"),
                        pl.col("yvalue_binned_min").alias("value_min"),
                        pl.col("yvalue_binned_max").alias("value_max"),
                        cs.by_name("bin_centre", require_all=False),
                    ),
                ))
            if series.dfpoints is not None:
                dfdrawn.append((
                    "markers",
                    series.dfpoints.select(pl.col("xvalue").alias(xcolumn), value=pl.col("yvalue")),
                ))
            dfseriestables.extend(
                dfpoints.select(
                    *(
                        pl.lit(fieldvalue).alias(fieldname)
                        for fieldname, fieldvalue in figuredata.framefields.items()
                        # -x timestep gives each point its own timestep, and two columns cannot have the same name
                        if fieldname not in dfpoints.columns
                    ),
                    pl.lit(subplotindex).alias("subplot"),
                    pl.lit(series.seriesname).alias("series"),
                    pl.lit(pointkind).alias("points"),
                    pl.all(),
                )
                for pointkind, dfpoints in dfdrawn
            )

    return pl.concat(dfseriestables, how="diagonal_relaxed") if dfseriestables else pl.DataFrame()


def draw_figure_data(
    figuredata: "LineFigureData | ImageFigureData", args: argparse.Namespace, fig: "mplfig.Figure | None" = None
) -> "mplfig.Figure":
    """Draw the line subplots or the colour image of the data, and return the figure."""
    if isinstance(figuredata, ImageFigureData):
        return draw_image_figure(figuredata, args, fig)
    return draw_line_figure(figuredata, args, fig)


class PanelStyle(t.NamedTuple):
    """The label and the colour scale of one panel of a colour image, which the directives of its subplot give."""

    label: str
    colourscale: str | None
    vmin: float | None
    vmax: float | None
    # the position of the subplot in the plot list, which get_panel_axes_label names
    subplotindex: int = 0


class ImagePanel(t.NamedTuple):
    """One variable of a colour image, and its style."""

    colexpr: pl.Expr
    style: PanelStyle
    # the weight of each cell in the mean of a pixel, with the volume and the duration. None gives the volume and the
    # duration alone, e.g. the number density of an element gives the mean charge of its nuclei
    weightexpr: pl.Expr | None = None


class ImageFigureData(t.NamedTuple):
    """The data of a colour image of a snapshot, which the host of the model gives and the client draws."""

    grids: "list[npt.NDArray[np.float64]]"
    styles: list[PanelStyle]
    # the axes of the image, e.g. ("rcyl", "z") or ("x", "y")
    plotaxes: tuple[str, str]
    vmax_cmps: float
    title: str
    # the fields of the filename, see make_figure
    framefields: dict[str, int | str]


def get_panel_axes_label(subplotindex: int) -> str:
    """Return the label of the axes of each panel of a subplot in a colour image, e.g. for the controls of a window."""
    return f"subplot {subplotindex}"


# a colour image shows a density or a fraction of it, and the other population types belong to a line
IMAGEPOPTYPES = ("absolute", "elpop", "totalpop")


def get_ion_panel_columns(
    seriestype: str, ionlist: Sequence[str], poptype: str, estimatorcolumns: Collection[str]
) -> list[tuple[pl.Expr, str, pl.Expr]]:
    """Return the expression, the label, and the weight of each ion of a series in the estimators.

    get_ion_series_weight gives the weight, thus a pixel and a bin of a line take the same mean.
    """
    if seriestype == "populations" and poptype not in IMAGEPOPTYPES:
        exit_with_error(
            f"A colour image cannot show the ion population type '{poptype}'",
            f"The types for an image are {', '.join(IMAGEPOPTYPES)}",
        )

    columns: list[tuple[pl.Expr, str, pl.Expr]] = []
    for ionstr in ionlist:
        atomic_number, ion_stage = get_iontuple(ionstr)
        colname, ionlabel = get_column_name(seriestype, atomic_number, ion_stage)
        normfactor = get_population_normfactor(seriestype, poptype, atomic_number)
        if not {colname, *normfactor.meta.root_names()} <= set(estimatorcolumns):
            # the line plot also leaves such an ion out, thus the other ions of the series stay
            print_warning(f"Can't plot {seriestype} for {ionstr} because the estimators hold no such column")
            continue

        ispopulation = seriestype == "populations"
        label = (
            f"{ionlabel.replace('_', ' ')} {POPTYPE_YLABELS[poptype]}"
            if ispopulation
            else f"{ionlabel.replace('_', ' ')} {seriestype}{get_units_string(colname)}"
        )
        # 0/0 gives NaN for a cell that holds none of the element, and the mean leaves such a cell out
        weight, _ = get_ion_series_weight(seriestype, poptype, atomic_number, ion_stage, estimatorcolumns)
        columns.append(((pl.col(colname) / normfactor).alias(colname), label, weight))

    return columns


def is_quantity_per_unit_mass(variablename: str) -> bool:
    """Return True for a mass fraction, Ye, or the energy release init_q [erg/g], which a mean weights with the mass.

    The line of a variable and the pixel of a colour image take the same weight, thus one function gives the rule.
    """
    return variablename.startswith("init_X_") or variablename in {"Ye", "init_Ye", "init_q"}


def get_image_panels(
    plotlist: list[list[t.Any]], estimatorcolumns: Collection[str], poptype: str, *, codecomparison: bool = False
) -> list[ImagePanel]:
    """Return one panel for each variable and each ion of the plot list.

    The directives yscale=, ymin=, and ymax= of a subplot apply to the colour scale of its panels, and
    ionpoptype= replaces poptype. A series that an image cannot show gives a warning, because the
    default plot list holds such series.
    """
    panels: list[ImagePanel] = []
    for subplotindex, plotitems in enumerate(plotlist):
        directives: dict[str, t.Any] = {
            directive: plotitem[1]
            for plotitem in plotitems
            if not isinstance(plotitem, str | pl.Expr) and (directive := get_directive_name(plotitem[0])) is not None
        }
        columns: list[tuple[pl.Expr, str, pl.Expr | None]] = []
        for plotitem in plotitems:
            if isinstance(plotitem, str | pl.Expr):
                if isinstance(plotitem, str) and plotitem not in estimatorcolumns:
                    exit_with_error(
                        f"'{plotitem}' is not an estimator variable",
                        suggest_names(plotitem, estimatorcolumns)
                        or "Run with --listvariables to see the variables of this model",
                    )
                colexpr = pl.col(plotitem) if isinstance(plotitem, str) else plotitem
                seriesname, variablename, firstcolumn = get_series_variables(colexpr, estimatorcolumns)
                label = f"{get_series_label(seriesname)}{get_units_string(variablename)}"
                weight, _, _ = get_series_weight(colexpr, firstcolumn, estimatorcolumns)
                columns.append((colexpr, label, weight))
            elif get_directive_name(plotitem[0]) is not None:
                continue
            elif is_ionseriestype(plotitem[0], estimatorcolumns, plotitem[1]):
                subplotpoptype = str(directives.get("ionpoptype", poptype))
                ioncolumns = get_ion_panel_columns(plotitem[0], plotitem[1], subplotpoptype, estimatorcolumns)
                if codecomparison and plotitem[0] == "populations" and ioncolumns:
                    require_codecomparison_ion_fraction(subplotpoptype)
                columns += ioncolumns
            elif plotitem[0] == "averageionisation":
                for element in plotitem[1]:
                    chargeexpr, _ = get_average_charge_expr(element, estimatorcolumns)
                    elsymb = get_elsymbol(get_atomic_number(element))
                    # the line of a subplot takes the same weight, thus the image gives the charge of each nucleus
                    columns.append((
                        chargeexpr.alias(f"averageionisation_{elsymb}"),
                        f"Average ion charge of {elsymb}",
                        pl.col(f"nnelement_{elsymb}"),
                    ))
            else:
                print_warning(f"A colour image cannot show '{plotitem[0]}', thus the figure leaves it out")

        yscale = directives.get("yscale")
        if yscale not in {None, "log", "lin", "linear"}:
            exit_with_error(f"The colour scale of an image cannot be '{yscale}'", "Give yscale=log or yscale=linear")
        colourscale = "linear" if yscale == "lin" else yscale
        vmin = float(directives["ymin"]) if "ymin" in directives else None
        vmax = float(directives["ymax"]) if "ymax" in directives else None
        panels += [
            ImagePanel(colexpr, PanelStyle(label, colourscale, vmin, vmax, subplotindex), weight)
            for colexpr, label, weight in columns
        ]

    if not panels:
        exit_with_error(
            "The plot list holds nothing that a colour image can show",
            "Give a variable, e.g. Te, or an ion, e.g. 'Fe II'",
        )
    return panels


def get_panel_means(panels: Sequence[ImagePanel]) -> list[pl.Expr]:
    """Return the mean of each panel over the cells and the timesteps of a group, with volume x time as the weight.

    A panel with a weightexpr takes the product of that weight with volume x time. A group with no value gives NaN.
    """
    means = []
    for panelindex, panel in enumerate(panels):
        weight = pl.col("deltavol_deltat") * (panel.weightexpr if panel.weightexpr is not None else pl.lit(1.0))
        value = panel.colexpr.cast(pl.Float64)
        # a cell with no value, a NaN, or an infinity must not change the mean of its pixel, as in get_line_points
        hasvalue = value.is_finite().fill_null(value=False)
        weightsum = weight.filter(hasvalue).sum()
        means.append(
            pl
            .when(weightsum != 0.0)
            .then((value * weight).filter(hasvalue).sum() / weightsum)
            # equal weights make the weighted mean the plain mean, as get_line_points does
            .otherwise(value.filter(hasvalue).mean())
            .fill_null(float("nan"))
            .alias(f"panel{panelindex}")
        )
    return means


def get_shell_image_point_radii_cmps(modelmeta: dict[str, t.Any]) -> "npt.NDArray[np.float64]":
    """Return the radius [cm/s] of each point of the image of a 1D model, with one row for each value of z.

    The points have equal steps from 0 to vmax on the cylindrical radius and from -vmax to vmax on z. The model gives
    the count of the points, thus a selection of the shells, e.g. --xmin, does not move the points.
    """
    vmax_cmps = float(modelmeta["vmax_cmps"])
    # two points across the thinnest shell of a model with equal shells, and 200 for a smooth circle
    nradialpoints = max(200, 2 * int(modelmeta["npts_model"]))
    pointwidth = vmax_cmps / nradialpoints
    vel_rcyl = (np.arange(nradialpoints) + 0.5) * pointwidth
    vel_z = (np.arange(2 * nradialpoints) + 0.5) * pointwidth - vmax_cmps
    return np.hypot(vel_rcyl, vel_z[:, np.newaxis])


def get_shell_values_on_rz_grid(
    estimators: pl.LazyFrame, panels: Sequence[ImagePanel], modelmeta: dict[str, t.Any], timesteps: Collection[int]
) -> "list[npt.NDArray[np.float64]]":
    """Return the grid of values of each panel for a 1D model, which gives each point the value of its shell."""
    shellquery = (
        estimators
        .filter(pl.col("timestep").is_in(list(timesteps)))
        .group_by("modelgridindex")
        .agg(pl.col("vel_r_min").first(), pl.col("vel_r_max").first(), *get_panel_means(panels))
        .sort("vel_r_min")
    )
    dfshells = shellquery.collect()
    pointradius = get_shell_image_point_radii_cmps(modelmeta)
    if dfshells.is_empty():
        return [np.full(pointradius.shape, np.nan) for _ in panels]

    shellindex = np.searchsorted(dfshells["vel_r_max"].to_numpy(), pointradius, side="right")
    # an empty shell has no estimators, thus a point between two shells that have them lies in neither
    shellindex_clipped = np.minimum(shellindex, dfshells.height - 1)
    isinshell = (shellindex < dfshells.height) & (pointradius >= dfshells["vel_r_min"].to_numpy()[shellindex_clipped])
    return [
        np.where(isinshell, dfshells[f"panel{panelindex}"].to_numpy()[shellindex_clipped], np.nan)
        for panelindex in range(len(panels))
    ]


def get_spherical_image_values(
    estimators: pl.LazyFrame,
    panels: Sequence[ImagePanel],
    modelmeta: dict[str, t.Any],
    sliceaxis: str | None,
    slicevelocity_cmps: float,
    timesteps: Collection[int],
) -> "tuple[list[npt.NDArray[np.float64]], tuple[str, str]]":
    """Return the grid of values of each panel for a model with spherical edges, and the two plot axes.

    The image is a grid of points with equal steps, and each point takes the value of the cell that holds it (see
    get_spherical_image_cell_indices). With a sliceaxis, the points are in the plane normal to that axis at
    slicevelocity_cmps. With no sliceaxis, the image has the cylindrical radius and z as its axes. A spherical2d cell
    is a ring around the z axis. For a spherical3d model, the value of a ring of r and cos(theta) is then the mean over
    its cells in phi. get_panel_means gives the weight.
    """
    if sliceaxis is not None:
        # get_cells_of_slice moves the plane in the same way, thus each point has a cell that the reader read
        slicevelocity_cmps = get_spherical_slice_velocity_cmps(slicevelocity_cmps, float(modelmeta["vmax_cmps"]))
    cellindices = get_spherical_image_cell_indices(modelmeta, sliceaxis, slicevelocity_cmps)
    ringcount = (len(modelmeta["vel_r_edges_kmps"]) - 1) * (len(modelmeta["costheta_edges"]) - 1)
    # the points of an image with no sliceaxis are in the first cell of phi, thus their cell index is a ring index
    imagecell = pl.col("modelgridindex") % ringcount if sliceaxis is None else pl.col("modelgridindex")
    dfcells = (
        estimators
        .filter(pl.col("timestep").is_in(list(timesteps)))
        .group_by(imagecell.alias("imagecell"))
        .agg(get_panel_means(panels))
        .collect()
    )
    print(
        f"  The image has {cellindices.shape[1]} x {cellindices.shape[0]} points with equal steps. Each point takes"
        f" the value of the cell that holds it, from {dfcells.height} cells or rings of cells with estimators. A cell"
        " that is narrower than the step of the points can have no point in the image"
    )
    isingrid = cellindices >= 0
    grids = []
    for panelindex in range(len(panels)):
        # a cell with no estimators, and a point outside the grid, give NaN
        cellvalues = np.full(int(modelmeta["npts_model"]), np.nan)
        cellvalues[dfcells["imagecell"].to_numpy()] = dfcells[f"panel{panelindex}"].to_numpy()
        grids.append(np.where(isingrid, cellvalues[np.where(isingrid, cellindices, 0)], np.nan))

    plotaxes = ("rcyl", "z") if sliceaxis is None else tuple(axisname for axisname in "xyz" if axisname != sliceaxis)
    return grids, (plotaxes[0], plotaxes[1])


def get_image_layer_index_expr(axisname: str, modelmeta: dict[str, t.Any]) -> pl.Expr:
    """Return the index of the layer of each cell on an axis of a grid with straight edges, from -vmax to vmax.

    A mirrored 2D model holds the cells with z >= 0, and each cell also fills its mirror cell. Thus its z layers start
    after the layers of the mirror cells.
    """
    vmax_cmps = float(modelmeta["vmax_cmps"])
    ncells = int(modelmeta[f"ncoordgrid{axisname}"])
    if axisname == "z" and has_mirror_plane(modelmeta) and modelmeta["dimensions"] == 2:
        return ncells + (pl.col("vel_z_mid") / (vmax_cmps / ncells)).floor().cast(pl.Int32)
    return ((pl.col(f"vel_{axisname}_mid") + vmax_cmps) / (2.0 * vmax_cmps / ncells)).floor().cast(pl.Int32)


def get_image_column_index_expr(modelmeta: dict[str, t.Any], sliceaxis: str | None) -> tuple[pl.Expr, int]:
    """Return the index of the pixel column of each cell of a grid with straight edges, and the count of the columns.

    With no sliceaxis, a pixel column is one ring of cylindrical radius, and the rings go from 0 to vmax. With a
    sliceaxis, a pixel column is a layer of the first axis of the plane. get_image_column_edges_on_c gives the edges
    of the pixel columns.
    """
    if sliceaxis is not None:
        plotaxis1 = next(axisname for axisname in "xyz" if axisname != sliceaxis)
        return get_image_layer_index_expr(plotaxis1, modelmeta), int(modelmeta[f"ncoordgrid{plotaxis1}"])
    vmax_cmps = float(modelmeta["vmax_cmps"])
    is3d = modelmeta["dimensions"] == 3
    ncolumns = int(modelmeta["ncoordgridx"]) // 2 if is3d else int(modelmeta["ncoordgridrcyl"])
    vel_rcyl_mid = (pl.col("vel_x_mid") ** 2 + pl.col("vel_y_mid") ** 2).sqrt() if is3d else pl.col("vel_rcyl_mid")
    return (vel_rcyl_mid / (vmax_cmps / ncolumns)).floor().cast(pl.Int32), ncolumns


def get_image_column_edges_on_c(vmax_cmps: float, ncolumns: int, *, isplane: bool) -> "npt.NDArray[np.float64]":
    """Return the edges of the pixels on one axis of an image, in units of c.

    The axis of the cylindrical radius goes from 0 to vmax. Each other axis goes from -vmax to vmax.
    """
    vmax_on_c = vmax_cmps / C_cm_per_s
    return np.linspace(-vmax_on_c if isplane else 0.0, vmax_on_c, ncolumns + 1)


def get_columns_in_xrange(
    columnedges_on_c: "npt.NDArray[np.float64]", args: argparse.Namespace
) -> "npt.NDArray[np.bool_]":
    """Return True for each pixel column of an image that has a part inside --xmin and --xmax.

    The axis shows a part of the pixel column that holds a limit. Thus the image keeps all the cells of that pixel
    column.
    """
    xmin_on_c, xmax_on_c = get_image_xlimits_on_c(args)
    return (columnedges_on_c[1:] > (-np.inf if xmin_on_c is None else xmin_on_c)) & (
        columnedges_on_c[:-1] < (np.inf if xmax_on_c is None else xmax_on_c)
    )


def get_image_values(
    estimators: pl.LazyFrame,
    panels: Sequence[ImagePanel],
    modelmeta: dict[str, t.Any],
    sliceaxis: str | None,
    timesteps: Collection[int],
    slicevelocity_cmps: float = 0.0,
) -> "tuple[list[npt.NDArray[np.float64]], tuple[str, str]]":
    """Return the grid of values of each panel, and the two plot axes.

    With a sliceaxis, a pixel takes the cells of the estimators with its indices on the two other axes. The estimators
    of --slice hold the cells of one plane of a 3D model, which is normal to that axis. The estimators of --projection
    hold each cell, thus a pixel is the mean of one line of cells.

    With no sliceaxis, the grid holds the average around the z axis. A pixel then takes the cells of one ring of
    cylindrical radius and one layer of z, as the reduction of a 3D model to 2D gives. A 2D model has this grid
    already, and a 1D model gives the value of its shell at each point.

    An empty cell has no estimators and gives NaN. Each value is the mean over the cells and the timesteps, and
    get_panel_means gives the weight.

    A model with spherical edges has no cell with straight edges on the axes of an image, and
    get_spherical_image_values gives its grid. slicevelocity_cmps is the position of the plane of such a model on
    the sliceaxis.
    """
    if get_model_coordinates(modelmeta) in SPHERICAL_EDGE_COORDINATES:
        return get_spherical_image_values(estimators, panels, modelmeta, sliceaxis, slicevelocity_cmps, timesteps)
    if modelmeta["dimensions"] == 1:
        return get_shell_values_on_rz_grid(estimators, panels, modelmeta, timesteps), ("rcyl", "z")

    # the image of a mirrored model has the rows of both halves, and the rows with z < 0 copy the rows of their mirror
    # cells
    ismirrored = has_mirror_plane(modelmeta) and modelmeta["dimensions"] == 2
    if sliceaxis is None:
        plotaxis1, plotaxis2 = "rcyl", "z"
    else:
        plotaxis1, plotaxis2 = (axisname for axisname in "xyz" if axisname != sliceaxis)
    cellindex1, ncells1 = get_image_column_index_expr(modelmeta, sliceaxis)

    cellquery = (
        estimators
        .filter(pl.col("timestep").is_in(list(timesteps)))
        .with_columns(cellindex1=cellindex1, cellindex2=get_image_layer_index_expr(plotaxis2, modelmeta))
        # a cell in a corner of the cube lies outside the largest cylinder
        .filter(pl.col("cellindex1") < ncells1)
        .group_by("cellindex1", "cellindex2")
        .agg(get_panel_means(panels))
    )
    dfcells = cellquery.collect()

    grids = []
    for panelindex in range(len(panels)):
        ncells2 = int(modelmeta[f"ncoordgrid{plotaxis2}"])
        grid = np.full((2 * ncells2 if ismirrored else ncells2, ncells1), np.nan)
        grid[dfcells["cellindex2"].to_numpy(), dfcells["cellindex1"].to_numpy()] = dfcells[
            f"panel{panelindex}"
        ].to_numpy()
        if ismirrored:
            grid[:ncells2] = grid[ncells2:][::-1]
        grids.append(grid)

    return grids, (plotaxis1, plotaxis2)


def asks_log_colourscale(panel: PanelStyle, grid: "npt.NDArray[np.float64]") -> bool:
    """Return whether the directives of a panel or its values ask for a log colour scale."""
    return (panel.colourscale or ("log" if wants_log_scale(grid.ravel()) else "linear")) == "log"


def panel_has_log_colourscale(panel: PanelStyle, grid: "npt.NDArray[np.float64]") -> bool:
    """Return whether a panel has a log colour scale, which needs a value above zero."""
    with np.errstate(invalid="ignore"):
        haspositive = bool((grid > 0.0).any())
    return haspositive and asks_log_colourscale(panel, grid)


def get_drawn_image_values(grid: "npt.NDArray[np.float64]", *, logscale: bool) -> "np.ma.MaskedArray[t.Any, t.Any]":
    """Return the values of an image, with a mask on each cell that the image leaves empty.

    A cell with no finite value is empty, and a log colour scale also cannot show a value of zero or below.
    """
    values = np.ma.masked_invalid(grid)
    return np.ma.masked_less_equal(values, 0.0) if logscale else values


def get_colour_norm(panel: PanelStyle, grid: "npt.NDArray[np.float64]") -> mc.Normalize:
    """Return the colour scale of a panel, which is log only when the panel holds a value above zero."""
    logscale = panel_has_log_colourscale(panel, grid)
    if not logscale and asks_log_colourscale(panel, grid):
        print_warning(f"'{panel.label}' holds no value above zero, thus its colour scale is linear")

    if logscale:
        return mc.LogNorm(
            vmin=log_axis_limit(panel.vmin, logscale=True, argname="ymin="),
            vmax=log_axis_limit(panel.vmax, logscale=True, argname="ymax="),
        )
    return mc.Normalize(vmin=panel.vmin, vmax=panel.vmax)


def get_image_xrange_selection(args: argparse.Namespace, modelmeta: dict[str, t.Any]) -> pl.Expr | None:
    """Return the selection of the cells of the pixels that the image shows inside --xmin and --xmax.

    The function returns None if the user gives no --xmin and no --xmax. A line keeps the rows inside the x range before
    it evaluates an expression, and an image does the same. Thus an aggregation, e.g. pl.col("Te").mean(), takes the
    cells of the pixels that the image shows. The axis shows a part of each pixel column at a limit. Thus that pixel
    column keeps all of its cells, and its pixels keep their values. The pixel columns have the edges of
    get_image_column_edges_on_c, and get_columns_in_xrange gives the rule.
    """
    if args.xmin is None and args.xmax is None:
        return None
    vmax_cmps = float(modelmeta["vmax_cmps"])
    isplane = args.sliceaxis is not None
    if modelmeta["dimensions"] == 1:
        pointradius = get_shell_image_point_radii_cmps(modelmeta)
        isshown = get_columns_in_xrange(
            get_image_column_edges_on_c(vmax_cmps, pointradius.shape[1], isplane=False), args
        )
        if not isshown.any():
            return pl.lit(value=False)
        # a point takes the shell that holds its radius, and z reaches vmax. Thus the points of the shown pixel columns
        # take each shell outside their smallest radius
        return pl.col("vel_r_max").cast(pl.Float64) > float(pointradius[:, isshown].min())
    if get_model_coordinates(modelmeta) in SPHERICAL_EDGE_COORDINATES:
        slicevelocity_cmps = get_spherical_slice_velocity_cmps(args.slicevelocity_cmps, vmax_cmps) if isplane else 0.0
        cellindices = get_spherical_image_cell_indices(modelmeta, args.sliceaxis, slicevelocity_cmps)
        isshown = get_columns_in_xrange(
            get_image_column_edges_on_c(vmax_cmps, cellindices.shape[1], isplane=isplane), args
        )
        shownindices = cellindices[:, isshown]
        shownindices = np.unique(shownindices[shownindices >= 0])
        ringcount = (len(modelmeta["vel_r_edges_kmps"]) - 1) * (len(modelmeta["costheta_edges"]) - 1)
        imagecell = pl.col("modelgridindex") if isplane else pl.col("modelgridindex") % ringcount
        return imagecell.is_in(shownindices.tolist())
    columnindex, ncolumns = get_image_column_index_expr(modelmeta, args.sliceaxis)
    isshown = get_columns_in_xrange(get_image_column_edges_on_c(vmax_cmps, ncolumns, isplane=isplane), args)
    return columnindex.is_in(np.flatnonzero(isshown).tolist())


def get_image_figure_data(
    modelpath: Path | str,
    timestepslist: Sequence[int],
    estimators: pl.LazyFrame,
    panels: Sequence[ImagePanel],
    modelmeta: dict[str, t.Any],
    args: argparse.Namespace,
) -> ImageFigureData:
    """Return the data of a colour image of a snapshot, with one grid for each panel.

    The image shows a plane of a 3D model for --slice, and the model at each cylindrical radius and each z without it.
    """
    # the mean of a pixel groups the cells. An aggregation in an expression, e.g. pl.col("Te").mean(), thus takes the
    # selected cells of the timesteps of this frame first, as a line does, and not only the cells of a pixel
    estimators = estimators.filter(pl.col("timestep").is_in(timestepslist))
    # the average around the z axis leaves out each cell in a corner of the cube, see get_image_values, thus an
    # aggregation takes only the cells that the image shows
    if (
        args.sliceaxis is None
        and modelmeta["dimensions"] == 3
        and get_model_coordinates(modelmeta) not in SPHERICAL_EDGE_COORDINATES
    ):
        vel_rcyl_mid = (pl.col("vel_x_mid") ** 2 + pl.col("vel_y_mid") ** 2).sqrt()
        estimators = estimators.filter(vel_rcyl_mid < float(modelmeta["vmax_cmps"]))
    if "npts_model" not in modelmeta:
        # A code comparison file starts the shell indices at zero at each epoch. The edges can change.
        shells = estimators.group_by("modelgridindex", "vel_r_min", "vel_r_max").len().collect()
        if (shells["len"] != len(timestepslist)).any():
            exit_with_error(
                "The selected timesteps have different shell edges. The image cannot take a mean over these shells",
                "Give one timestep with --timestep or use --multiplot for a separate image of each timestep",
            )
        modelmeta = {**modelmeta, "npts_model": shells.height}
    if (xrangeselection := get_image_xrange_selection(args, modelmeta)) is not None:
        estimators = estimators.filter(xrangeselection)
    estimators = estimators.with_columns(
        panel.colexpr.alias(f"panelvalue{index}") for index, panel in enumerate(panels)
    )
    panels = [panel._replace(colexpr=pl.col(f"panelvalue{index}")) for index, panel in enumerate(panels)]
    grids, (plotaxis1, plotaxis2) = get_image_values(
        estimators, panels, modelmeta, args.sliceaxis, timestepslist, args.slicevelocity_cmps
    )
    isplane = plotaxis1 != "rcyl"

    strtimestep, strtimedays = get_snapshot_timestrings(modelpath, timestepslist, multiplot=args.multiplot)
    projection = args.projection
    strimage = f"plane {args.slicelabel}" if isplane else "cylindrical radius and z"
    if projection is not None:
        strimage = f"mean along the {projection} axis"
    elif not isplane and modelmeta["dimensions"] == 3:
        strimage = "average around the z axis"
    figure_title = f"{get_model_name(modelpath)}\nTimestep {strtimestep} ({strtimedays}), {strimage}"
    directionrange = resolve_cell_direction_range(
        args, modelpath, quiet=True, dimensions=modelmeta["dimensions"], mirrored=has_mirror_plane(modelmeta)
    )
    if directionrange is not None:
        figure_title += f", {format_cell_direction_range(directionrange)}"
    print("  Plotting " + figure_title.replace("\n", " "))

    return ImageFigureData(
        grids=grids,
        styles=[panel.style for panel in panels],
        plotaxes=(plotaxis1, plotaxis2),
        vmax_cmps=float(modelmeta["vmax_cmps"]),
        title=figure_title,
        framefields={
            "kind": "projection" if projection is not None else "slice" if isplane else "cylindrical",
            "plane": projection if projection is not None else get_slice_filetag(args) if isplane else "rz",
            "timestep": strtimestep,
            "timedays": strtimedays,
        },
    )


def get_image_edges(
    figuredata: ImageFigureData, grid: "npt.NDArray[np.float64]"
) -> "tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]":
    """Return the edges of the cells of an image on its two axes, in units of c."""
    isplane = figuredata.plotaxes[0] != "rcyl"
    edges1 = get_image_column_edges_on_c(figuredata.vmax_cmps, grid.shape[1], isplane=isplane)
    edges2 = get_image_column_edges_on_c(figuredata.vmax_cmps, grid.shape[0], isplane=True)
    return edges1, edges2


def get_image_xlimits_on_c(args: argparse.Namespace) -> tuple[float | None, float | None]:
    """Return --xmin and --xmax in units of c, which the horizontal axis of an image holds.

    -x velocity takes km/s, and every other x variable takes v/c already.
    """
    xscale_to_c = km_to_cm / C_cm_per_s if args.x == "velocity" else 1.0
    return (
        None if args.xmin is None else args.xmin * xscale_to_c,
        None if args.xmax is None else args.xmax * xscale_to_c,
    )


def get_image_figure_table(figuredata: ImageFigureData, args: argparse.Namespace) -> pl.DataFrame:
    """Return one table of the colour image, with one row for each cell of each panel that the image shows.

    The columns give the fields of the frame, the panel, its label, the velocity of the centre of the cell on each
    axis of the image in units of c, and the value. --xmin and --xmax cut the image, thus a cell outside them is not in
    the table.
    """
    plotaxis1, plotaxis2 = figuredata.plotaxes
    dfpanels: list[pl.DataFrame] = []
    for panelindex, (style, grid) in enumerate(zip(figuredata.styles, figuredata.grids, strict=True)):
        edges1, edges2 = get_image_edges(figuredata, grid)
        centres2, centres1 = np.meshgrid((edges2[:-1] + edges2[1:]) / 2, (edges1[:-1] + edges1[1:]) / 2, indexing="ij")
        isinxrange = np.broadcast_to(get_columns_in_xrange(edges1, args), grid.shape)
        isdrawn = isinxrange & ~np.ma.getmaskarray(
            get_drawn_image_values(grid, logscale=panel_has_log_colourscale(style, grid))
        )
        dfpanels.append(
            pl.DataFrame({
                f"vel_{plotaxis1}_on_c": centres1[isdrawn],
                f"vel_{plotaxis2}_on_c": centres2[isdrawn],
                "value": grid[isdrawn],
            }).select(
                *(pl.lit(fieldvalue).alias(fieldname) for fieldname, fieldvalue in figuredata.framefields.items()),
                pl.lit(panelindex).alias("panel"),
                pl.lit(style.label).alias("label"),
                pl.all(),
            )
        )
    return pl.concat(dfpanels) if dfpanels else pl.DataFrame()


def draw_image_figure(
    figuredata: ImageFigureData, args: argparse.Namespace, fig: "mplfig.Figure | None" = None
) -> "mplfig.Figure":
    """Draw each panel of the data as a colour image, and return the figure.

    If the caller gives an empty figure as fig, the function draws on it, e.g. for a window that stays open.
    """
    set_mpl_style()
    plotaxis1, plotaxis2 = figuredata.plotaxes
    isplane = plotaxis1 != "rcyl"

    nrows, ncols = get_subplot_grid(len(figuredata.styles), args.subplotsperrow)
    figsize = get_image_figsize(nrows, ncols, isplane=isplane, args=args)
    if fig is None:
        fig = plt.figure(figsize=figsize)
    else:
        fig.set_size_inches(*figsize, forward=True)
    # an image has an equal aspect, thus it is smaller than its layout box. The compressed layout moves the images
    # together at the centre, and it gives each colour bar the height of its image
    fig.set_layout_engine("compressed")
    axesgrid = fig.subplots(nrows, ncols, squeeze=False)
    xmin_on_c, xmax_on_c = get_image_xlimits_on_c(args)
    for ax, style, grid in zip(axesgrid.flat, figuredata.styles, figuredata.grids, strict=False):
        norm = get_colour_norm(style, grid)
        values = get_drawn_image_values(grid, logscale=isinstance(norm, mc.LogNorm))
        edges1, edges2 = get_image_edges(figuredata, grid)
        # the grid of a 1D model has 80 000 points, which are slow and large as vector shapes
        image = ax.pcolormesh(edges1, edges2, values, norm=norm, rasterized=True)
        ax.set_label(get_panel_axes_label(style.subplotindex))
        colourbar = fig.colorbar(image, ax=ax)
        colourbar.set_label(style.label, fontsize=args.labelfontsize)
        # an empty cell has no value, and black sets it apart from the lowest colour of the scale
        ax.set_facecolor("black")
        ax.tick_params(which="both", color="white")
        if args.labelfontsize is not None:
            colourbar.ax.tick_params(labelsize=args.labelfontsize)
        # the image has its own y range, thus only the x range and the font size come from the arguments
        set_axis_properties(ax, args, xlimits=(xmin_on_c, xmax_on_c, "-xmin"), setyaxis=False)
        ax.set_aspect("equal")
        if not args.hidexlabel:
            ax.set_xlabel(r"v$_{r,xy}$ [$c$]" if plotaxis1 == "rcyl" else rf"v$_{plotaxis1}$ [$c$]")
        ax.set_ylabel(rf"v$_{plotaxis2}$ [$c$]")
    for ax in list(axesgrid.flat)[len(figuredata.styles) :]:
        ax.set_visible(False)

    if not args.notitle:
        title = fig.suptitle(figuredata.title)
        # a long title of a narrow figure, e.g. of one cylindrical image, goes past the edges of the figure
        titlewidth = title.get_window_extent().width / fig.dpi + 0.2
        if titlewidth > figsize[0]:
            fig.set_size_inches(titlewidth, figsize[1])

    return fig


def get_image_figsize(nrows: int, ncols: int, *, isplane: bool, args: argparse.Namespace) -> tuple[float, float]:
    """Return the size in inches of a figure of colour images, from the shape of an image and the space of its labels.

    An image has an equal aspect, and the image at each cylindrical radius has half the width of a plane. The labels
    have a font size in points, thus their space stays the same at each --figscale. --figwidthscale scales all the
    width.
    """
    imageheight = IMAGE_HEIGHT_INCHES * args.figscale * SUBPLOT_FRAMESCALE
    imagewidth = imageheight if isplane else imageheight / 2.0
    labelwidth, labelheight = IMAGE_LABEL_INCHES
    width = ncols * (imagewidth + labelwidth) * (getattr(args, "figwidthscale", None) or 1.0)
    height = nrows * (imageheight + labelheight) + (0.0 if args.notitle else IMAGE_TITLE_INCHES)
    return width, height


def get_slice_filetag(args: argparse.Namespace) -> str:
    """Return the plane or the line of --slice as text for a file name, e.g. "z=-0.2c" or "z=0,y=0"."""
    return str(args.slicelabel).replace(" ", "").replace("km/s", "kmps")


def complete_plotitem(prefix: str, **kwargs: t.Any) -> list[str]:
    """Return the names that the tab key offers for a positional argument.

    argcomplete calls this function. It gives these names:

    - the estimator variables;
    - the types of series;
    - the directives;
    - the folders.

    It reads no estimator file. Such a read prints progress, and the shell takes that text as a name.
    Such a read can also build the parquet caches of a whole model.
    """
    from argcomplete.completers import DirectoriesCompleter

    names = [
        *(key for key, info in VARIABLES.items() if not info.group),
        *PREFIX_GROUPS,
        *VARIABLE_ALIASES,
        *SERIESTYPES,
        *(f"{directive}=" for directive in DIRECTIVES),
    ]
    folders = DirectoriesCompleter()(prefix=prefix, **kwargs)

    return sorted({name for name in names if name.startswith(prefix)} | set(folders))


def get_variables_table(columns: Sequence[str]) -> pl.DataFrame:
    """Return one row for each estimator column, with its units and a description, for a reader of the output."""
    return pl.DataFrame({
        "variable": list(columns),
        "units": [get_units(column, latex=False) or "" for column in columns],
        "description": [get_description(column) for column in columns],
    })


def print_listing(args: argparse.Namespace, estimatorcolumns: Sequence[str]) -> None:
    """Print the estimator variables of the model, or the variables that search_variables finds for the search terms.

    A search shows fewer variables than the full list. Thus the heading names the search terms, and the listing
    describes each variable. With --print-data, the listing is a table with one row for each column, thus a script
    reads the units of each column.
    """
    searchterms = [term for term in args.plotitems if term.strip()]
    searchtext = " or ".join(searchterms)
    listedcolumns = search_variables(sorted(estimatorcolumns), searchterms)
    if searchterms and not listedcolumns:
        exit_with_error(
            f"No estimator variable of this model has {searchtext} in its name or its description",
            suggest_names(searchterms[0], estimatorcolumns) or "Give no name to list every variable",
        )
    if args.print_data:
        print_product(args, get_variables_table(listedcolumns))
        return

    # the heading and the folder are progress, thus --quiet leaves the listing alone
    print(
        f"Estimator variables of '{get_model_name(args.modelpath)}'"
        + (f" with {searchtext} in the name or the description" if searchterms else "")
    )
    print_modelpath(args.modelpath)

    if not searchterms:
        print_product(args, summarise_columns(listedcolumns, fullnuclides=args.listnuclides))
        print_product(args, "Plot a variable with e.g. `artistools plotestimators Te rho -t 300`")
        return

    print_product(args, describe_columns(listedcolumns, fullnuclides=args.listnuclides))
    # a name such as Alpha_R*nne_Fe_II needs quotes in a shell
    name = shlex.quote(listedcolumns[0])
    print_product(args, f"Print the value of each cell with e.g. `artistools values {name} -t 300`")
    print_product(args, f"Plot a profile with e.g. `artistools plotestimators {name} -t 300`")


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    itemsarg = addarg_positional_items(
        parser,
        dest="plotitems",
        metavar="variable",
        helptext=(
            "The estimator variables of one subplot, e.g. `artistools plotestimators Te TR`. The ARTIS "
            "folder comes after them, e.g. `artistools plotestimators Te mymodel`. The working folder "
            "is the default. Each --plot adds a different subplot. With --listvariables these names "
            "search the listing"
        ),
    )
    # argcomplete reads this attribute, which argparse does not declare
    itemsarg.completer = complete_plotitem  # ty:ignore[missing-attribute]  # pyrefly: ignore[missing-attribute]

    # the default is None and not Path(), thus resolve_positional_modelpath sees an explicit value
    addarg_modelpath(
        parser, helptext="The path of the model folder (or a virtual path, e.g. codecomparison/ddc10/cmfgen)"
    )

    addarg_modelgridindex(parser, helptext="Model grid cell for the time evolution plot")

    addarg_celldirectionrange(parser)

    addarg_timestep(parser, helptext="Timestep number for internal structure plot")

    addarg_timedays(parser, helptext="Time in days to plot for internal structure plot")

    addarg_timeminmax(parser)

    arggroup(parser, "Output").add_argument(
        "--multiplot",
        action="store_true",
        help=(
            "Make one snapshot for each timestep of the time range, which is all the timesteps when no time is given."
            " The default PDF format puts all the snapshots in one file"
        ),
    )

    arggroup(parser, "Horizontal axis").add_argument(
        "-x", default=None, help="Horizontal axis variable, e.g. velocity, timestep, or time"
    )

    addarg_axislimits(
        parser,
        include_y=False,
        xminhelp="Plot range: minimum x value in the units of -x, e.g. km/s for velocity, c for beta, days for time",
        xmaxhelp="Plot range: maximum x value in the units of -x, e.g. km/s for velocity, c for beta, days for time",
        grouptitle="Horizontal axis",
    )

    arggroup(parser, "Horizontal axis").add_argument(
        "-xbins",
        type=int,
        default=None,
        help=(
            "The number of x bins between xmax and xmin"
            " (-1 for an automatic bin size, 0 for the points alone with no average line)"
        ),
    )

    arggroup(parser, "Horizontal axis").add_argument(
        "--logscalex",
        action="store_true",
        help=(
            "Use a log scale for the horizontal axis. The x bins then have equal widths in ln(x), and the plot leaves"
            " out each x value at or below zero"
        ),
    )

    arggroup(parser, "Appearance").add_argument(
        "--hidexlabel", action="store_true", help="Hide the bottom horizontal axis label"
    )

    arggroup(parser, "Appearance").add_argument(
        "-linewidthscale",
        type=positive_float_arg,
        default=1.0,
        help="Multiply the width of each line by this factor, e.g. 2 for a presentation. The factor also multiplies a"
        " linewidth of a series style",
    )

    arggroup(parser, "Appearance").add_argument(
        "--markers", action="store_true", help="Plot markers instead of shaded area"
    )

    arggroup(parser, "Appearance").add_argument(
        "--histogram",
        action="store_true",
        help=(
            "Draw each x bin as a horizontal step from its lower edge to its upper edge. Without bins, a step covers"
            " the velocity range of the cell, the duration of the timestep, or a width of 1"
        ),
    )

    addarg_filter(parser)

    arggroup(parser, "Output").add_argument(
        "-format", default="pdf", choices=["pdf", "png"], help="Set format of output plot files"
    )
    # the older short form. The help gives -f one meaning, --force, as rm -f does
    parser.add_argument("-f", dest="format", choices=["pdf", "png"], help=argparse.SUPPRESS)

    arggroup(parser, "Output").add_argument(
        "--makegif", action="store_true", help="Make a gif of the time evolution, one frame per timestep"
    )

    addarg_notitle(parser)

    parser.add_argument(
        "--listvariables",
        "--listvars",
        action="store_true",
        help=(
            "List the estimator variables of this model, then stop. A term before the folder searches the names and "
            "the descriptions, e.g. `artistools plotestimators 'electron temperature' --listvariables`"
        ),
    )

    parser.add_argument(
        "--listnuclides",
        action="store_true",
        help="List the estimator variables as --listvariables does, and name every nuclide of a family",
    )

    parser.add_argument(
        "-plotlist",
        "-plot",
        "-p",
        nargs="*",
        type=str,
        action="append",
        help=(
            "A list of plots to generate, one --plot for each subplot. The variables of one subplot need no "
            "--plot, e.g. `artistools plotestimators Te TR`. Give estimator variables, ions, a type "
            "of series with the names that it covers, or a directive of the form key=value. Examples: "
            "--plot Te TR --plot nne --plot SrI 'Sr II'. A type of series comes first and groups the names "
            f"after it, e.g. --plot averageionisation Fe Ni. The types are {', '.join(SERIESTYPES)}, and "
            "an estimator that names an ion, e.g. --plot gamma_NT 'Fe II' or --plot cooling_coll 'Fe II'. "
            "A name that also gives a total of the cell, e.g. cooling_coll, gives the ions when the "
            "model holds a column for one of them. Give the total its own subplot, e.g. --plot "
            "cooling_coll --plot cooling_coll 'Fe II'. A polars expression of the columns gives a series. "
            "Give polars SQL after an =, e.g. --plot '=heating_coll - cooling_coll' or "
            "'=POWER(Te, 2)'. Put a column name that holds a / in double quotes. Quote the whole item. zsh "
            "expands a word that starts with =. Python text with pl as the polars module also gives a series, e.g. "
            '\'pl.col("heating_coll") - pl.col("cooling_coll")\'. The command runs this text as Python code, on the '
            "model host for a remote model. Write 0 - pl.col(...) in place of -pl.col(...). argparse reads -pl as "
            "the flag -p. The command evaluates an expression for each cell and timestep, before the mean of a bin. "
            "Quote an ion that holds "
            f"a space. The directives are {', '.join(f'{name}=' for name in DIRECTIVES)}, e.g. "
            "--plot Te TR yscale=lin --plot rho yscale=log ymin=1e-17 --plot 'Fe II' 'Fe III' ionpoptype=elpop. "
            "The directive ionpoptype= sets the normalisation of an ion population series to one of "
            f"{', '.join(POPTYPE_YLABELS)}. Give the style of a series after {SERIES_STYLE_MARK} with the keys "
            f"{', '.join(SERIES_STYLE_KEYS)}, e.g. 'Fe II{SERIES_STYLE_MARK}color=C3,linestyle=dashed'. The label "
            "comes last, and it can hold a comma. The subplots share one horizontal axis, thus --xmin, --xmax, and "
            "--logscalex set that axis for the whole figure"
        ),
    )

    # the ionpoptype= directive of a plot item replaces this argument, because each subplot holds its
    # own type. The argument gives the type for the whole figure, thus an older script still runs
    parser.add_argument(
        "-ionpoptype",
        "-poptype",
        dest="poptype",
        default="absolute",
        choices=list(POPTYPE_YLABELS),
        help=argparse.SUPPRESS,
    )

    addarg_legend(parser)

    addarg_labelfontsize(parser)

    addarg_figscale(parser, include_figwidthscale=True)
    # deprecated spelling of -figwidthscale kept as a hidden alias
    parser.add_argument("-scalefigwidth", dest="figwidthscale", type=positive_float_arg, help=argparse.SUPPRESS)

    addarg_show(parser)
    addarg_darkmode(parser)
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open a window with controls for the time, the cell, and the subplots, and show the command",
    )
    addarg_verbose(parser)

    addarg_dpi(parser, default=600)

    addarg_output(parser, kind="file", default=Path(), helptext="Filename for PDF file")
    addarg_data_output(parser)

    arggroup(parser, "Appearance").add_argument(
        "--colorbyion",
        action="store_true",
        help=(
            "Give each ion a colour of its own, and not the colour of its element. A plot with x bins always does"
            " this. A subplot of more than one element keeps the colours of the elements"
        ),
    )

    parser.add_argument(
        "--classicartis",
        action="store_true",
        help=(
            "Read the estimator format of the classic ARTIS code. A modern run writes the modern"
            " format, even when it takes the classic options. The command finds a classic file by itself"
        ),
    )

    arggroup(parser, "Cell selection").add_argument(
        "-readonlymgi",
        default=False,
        choices=["alongaxis", "cone"],
        help="Option to read only selected mgi and choice of which mgi to select. Choose which axis with --axis",
    )

    addarg_sliceaxis(parser, default="+z", helptext="Choose an axis for use with --readonlymgi")

    parser.add_argument(
        "-slice",
        default=None,
        metavar="PLANE",
        help=(
            "Plot each variable as a colour image of a plane of a 3D model. Give the two axes of a plane through"
            " the origin, e.g. --slice xy. As an alternative, give the normal axis and its velocity in km/s or as"
            " a fraction of c, e.g. --slice z=-0.2c. The plot shows the layer of cells that holds the plane,"
            " which is the layer above it for a plane between two layers. Two axes give a line of cells, e.g."
            " --slice z=0,y=0 along the x axis, and the plot then shows the variables against that velocity"
        ),
    )

    parser.add_argument(
        "-dimensionreduce",
        "-dim",
        type=int,
        default=None,
        choices=[1, 2],
        help=(
            "Show the model in this number of dimensions for the plot of a snapshot. 1 is the default, which"
            " plots the cells against -x. 2 shows each variable as a colour image at each cylindrical radius and"
            " each z. A 3D model gives the average around the z axis, as --dimensionreduce 2 of makeartismodel"
            " does. A 1D model gives the value of its shell at each point. With --slice, the image shows a plane"
            " of a 3D model"
        ),
    )

    arggroup(parser, "Cell selection").add_argument(
        "-coneangle",
        type=float,
        default=30.0,
        help="The full angle of the cone in degrees for --readonlymgi cone. The half angle is coneangle/2",
    )

    parser.add_argument(
        "-projection",
        default=None,
        choices=["x", "y", "z"],
        help=(
            "Show each variable as a colour image of the mean along this axis of a 3D model, e.g. --projection z gives"
            " an image in x and y. Each pixel is the mean over one line of cells along the axis. A pixel takes the"
            " weight of the line plot, which is the volume times the timestep duration. For a quantity for each unit"
            " of mass, e.g. a mass fraction, the weight also has a factor of the density. For an ion fraction or a"
            " rate for each ion, the weight also has a factor of the number density"
        ),
    )

    arggroup(parser, "Appearance").add_argument(
        "-subplotsperrow",
        type=int,
        default=1,
        help="The number of subplots in each row of the figure, or of the panels of a colour image",
    )


# -x with one of these variables gives a plot against time, and each other variable gives a snapshot
TIME_XVARIABLES: t.Final = frozenset({"time", "timestep"})


def time_is_given(args: argparse.Namespace) -> bool:
    """Return True if the arguments select a time or a timestep.

    A timestep of 0 and a time of 0 are real selections, and both are falsy. Thus this tests for absence and not for
    truth.
    """
    return any(value is not None for value in (args.timedays, args.timemin, args.timemax, args.timestep))


def get_default_x(*, timegiven: bool, makegif: bool) -> str:
    """Return the x variable of a command with no -x.

    A gif and the frames of --multiplot hold one snapshot for each timestep, thus their x axis shows a spatial
    variable. makegif is True for both of them. A time that the user gave also selects one snapshot.
    """
    return "time" if not timegiven and not makegif else "velocity"


def set_x_and_timesteps(args: argparse.Namespace, modelpath: Path) -> tuple[int, int]:
    """Apply the default x variable and the default time range, and return the first and last timestep.

    A plot against time takes every timestep, thus a user who gives no time gets the full evolution. A
    gif, the frames of --multiplot, a list of the variables, and a plot of one cell also take every timestep. A plot of
    a snapshot against a spatial variable needs a time, thus it keeps the default time range.
    """
    notimegiven = not time_is_given(args)
    framepertimestep = args.makegif or args.multiplot
    wantsalltimesteps = framepertimestep or args.listvariables or args.listnuclides
    if notimegiven and (wantsalltimesteps or args.modelgridindex is not None or args.x in {None, *TIME_XVARIABLES}):
        args.timestep = f"0-{len(get_timestep_times(modelpath)) - 1}"

    if args.x is None:
        args.x = get_default_x(timegiven=not notimegiven, makegif=framepertimestep)
        print(f"Setting x variable to {args.x}")

    # a frame of a gif or of --multiplot holds one timestep. A plot against time draws all the timesteps in one plot,
    # thus such a command wrote one plot with no gif, and its title named the first timestep alone
    if framepertimestep and args.x in TIME_XVARIABLES:
        flag = "--makegif" if args.makegif else "--multiplot"
        exit_with_error(
            f"{flag} gives one snapshot for each timestep, thus its horizontal axis cannot show {args.x}",
            f"Remove -x {args.x} to plot each snapshot against the velocity, or remove {flag} for one plot"
            f" against {args.x}",
        )

    # get_time_range returns these times, thus keep what the user gave for the message below
    given_timemin, given_timemax = args.timemin, args.timemax
    timestepmin, timestepmax, args.timemin, args.timemax = get_time_range(
        modelpath, args.timestep, args.timemin, args.timemax, args.timedays
    )

    if timestepmin == timestepmax == -1:
        # the reader then found no cell and named the model, which hid the time that the user gave
        given = " and ".join(
            f"{name} {value}"
            for name, value in (("--timemin", given_timemin), ("--timemax", given_timemax))
            if value is not None
        )
        tstarts = get_timestep_times(modelpath, loc="start")
        tends = get_timestep_times(modelpath, loc="end")
        exit_with_error(
            f"{given} lies outside the time range of the model, which goes from {tstarts[0]:.1f} to"
            f" {tends[-1]:.1f} days",
            "Give a time inside that range",
        )

    return timestepmin, timestepmax


def resolve_snapshot_arguments(args: argparse.Namespace) -> None:
    """Apply --slice and --dimensionreduce to the arguments.

    A plane of --slice gives a colour image, and a line of --slice gives a plot against the velocity on
    its axis. An argument that disagrees with the selection stops the command.
    """
    conditions: list[tuple[str, float, str]] = parse_slice_argument(args.slice) if args.slice is not None else []
    projection = args.projection
    if projection is not None:
        if conditions:
            exit_with_error("--projection and --slice select different cells", "Remove --projection or --slice")
        if args.dimensionreduce == 1:
            exit_with_error("--projection gives a colour image, thus --dimensionreduce 1 does not apply", "Remove one")
        args.dimensionreduce = 2
    if conditions:
        # one condition is a plane, and two conditions are a line along the axis that stays
        slicedimensions = 2 if len(conditions) == 1 else 1
        if args.dimensionreduce not in {None, slicedimensions}:
            exit_with_error(
                f"--slice {args.slice} gives a plot with --dimensionreduce {slicedimensions}, and not"
                f" {args.dimensionreduce}",
                "Remove --dimensionreduce",
            )
        args.dimensionreduce = slicedimensions
    elif args.dimensionreduce is None:
        args.dimensionreduce = 1

    isimage = args.dimensionreduce == 2
    # a projection groups the cells as a plane normal to its axis does, and it reads every cell of each line
    args.sliceaxis = projection or (conditions[0][0] if isimage and conditions else None)
    # an image of a model with spherical edges has its points in the plane at this velocity on the sliceaxis
    args.slicevelocity_cmps = conditions[0][1] if isimage and conditions else 0.0
    args.slicelabel = ", ".join(label for _, _, label in conditions)
    if not isimage and not conditions:
        return

    selection = "--projection" if projection else "--slice" if conditions else "--dimensionreduce 2"
    if args.readonlymgi or args.modelgridindex is not None:
        exit_with_error(
            f"{selection} selects the cells of the plot, thus --readonlymgi and --cell do not apply",
            f"Remove {selection}, or remove the other argument",
        )

    if isimage:
        if args.x is not None:
            exit_with_error(
                f"The two axes of a colour image are velocities, thus -x {args.x} does not apply",
                f"Remove -x, or remove {selection}",
            )
        ignored = [
            name
            for name, given in (
                ("--xbins", args.xbins is not None),
                ("--filtermovingavg", bool(args.filtermovingavg)),
                ("--filtersavgol", bool(args.filtersavgol)),
                ("--markers", bool(args.markers)),
                ("--histogram", bool(args.histogram)),
                ("--logscalex", bool(getattr(args, "logscalex", False))),
            )
            if given
        ]
        if ignored:
            print_warning(f"{', '.join(ignored)} do not apply to a colour image")
        # the axes of a colour image hold velocities from -vmax to vmax, and a log axis cannot show the negative ones
        args.logscalex = False
        # a colour image is a snapshot, thus it takes the time range of a plot against the velocity
        args.x = "velocity"
    elif args.x is None:
        lineaxis = next(axisname for axisname in "xyz" if axisname not in {axisname for axisname, _, _ in conditions})
        args.x = f"vel_{lineaxis}_mid_on_c"


def select_cells(args: argparse.Namespace, modelpath: Path) -> None:
    """Select the cells of --slice or of --readonlymgi. The cells of the plot then come back with the data."""
    if args.slice is not None:
        args.modelgridindex = get_cells_of_slice(modelpath, parse_slice_argument(args.slice))
        print(f"Getting the {len(args.modelgridindex)} cells that hold {args.slicelabel}")
    elif args.readonlymgi:
        select_cells_along_axis(args, modelpath)


def select_cells_along_axis(args: argparse.Namespace, modelpath: Path) -> None:
    """Select the cells on an axis or in a cone of a 3D model, and record the two axes that stay.

    The selection functions of slice1dfromconein3dmodel read these axis names from the arguments.
    """
    resolve_slice_axis(args)
    otheraxes = [axisname for axisname in "xyz" if axisname != args.sliceaxis]
    args.other_axis1, args.other_axis2 = otheraxes[0], otheraxes[1]

    args.modelgridindex = get_cells_along_axis(modelpath, args)


@on_model_host
def report_data_available(modelpath: Path, *, classicartis: bool) -> None:
    """Name the cells and the timesteps for which the model holds estimator data."""
    print("No data was found for the requested timesteps/cells.")
    cells, timesteps = (
        scan_estimators(modelpath=modelpath, classicartis=classicartis)
        .select(pl.col("modelgridindex").unique().sort().implode(), pl.col("timestep").unique().sort().implode())
        .collect()
        .row(0)
    )
    print(f"Cells with data: {cells}")
    print(f"Timesteps with data: {timesteps}")


SNAPSHOTFRAMENAME = "plotestimators_{timestep}_{timedays}.{format}"
IMAGEFRAMENAME = "plotestimators_{kind}_{plane}_{timestep}_{timedays}.{format}"
CELLEVOLUTIONFRAMENAME = "plotestimators_cell{cell:05d}.{format}"


def get_default_plotlist() -> list[t.Any]:
    """Return the plot items that a command with no --plot argument draws.

    The commented lines are examples that a user can copy. Each one gives a shape that --plot accepts.
    """
    return [
        # [["initabundances", ["Fe", "Ni_stable", "Ni_56"]]],
        # ['heating_dep', 'heating_coll', 'heating_bf', 'heating_ff',
        #  ['_yscale', 'linear']],
        # ['cooling_adiabatic', 'cooling_coll', 'cooling_fb', 'cooling_ff',
        #  ['_yscale', 'linear']],
        # ['pl.col("heating_coll") - pl.col("cooling_coll")', ["_yscale", "linear"]],
        # [['initmasses', ['Ni_56', 'He', 'C', 'Mg']]],
        # ['heating_gamma/gamma_dep'],
        # ["nne", ["_ymin", 1e5], ["_ymax", 1e10]],
        ["rho", ["_yscale", "log"]],
        ["TR", ["_yscale", "linear"]],  # , ["_ymin", 1000], ["_ymax", 15000]
        # ["Te"],
        # ["Te", "TR"],
        [["averageionisation", ["Sr"]]],
        [["averageexcitation", ["Fe II", "Fe III"]]],
        # [["populations", ["Sr90", "Sr91", "Sr92", "Sr94"]]],
        [["populations", ["Sr I", "Sr II", "Sr III", "Sr IV"]]],
        # [['populations', ['He I', 'He II', 'He III']]],
        # [['populations', ['C I', 'C II', 'C III', 'C IV', 'C V']]],
        # [['populations', ['O I', 'O II', 'O III', 'O IV']]],
        # [['populations', ['Ne I', 'Ne II', 'Ne III', 'Ne IV', 'Ne V']]],
        # [['populations', ['Si I', 'Si II', 'Si III', 'Si IV', 'Si V']]],
        # [['populations', ['Cr I', 'Cr II', 'Cr III', 'Cr IV', 'Cr V']]],
        # [['populations', ['Fe I', 'Fe II', 'Fe III', 'Fe IV', 'Fe V', 'Fe VI', 'Fe VII', 'Fe VIII']]],
        # [['populations', ['Co I', 'Co II', 'Co III', 'Co IV', 'Co V', 'Co VI', 'Co VII']]],
        # [['populations', ['Ni I', 'Ni II', 'Ni III', 'Ni IV', 'Ni V', 'Ni VI', 'Ni VII']]],
        # [['populations', ['Fe II', 'Fe III', 'Co II', 'Co III', 'Ni II', 'Ni III']]],
        # [['populations', ['Fe I', 'Fe II', 'Fe III', 'Fe IV', 'Fe V', 'Ni II']]],
        # [['gamma_NT', ['Fe I', 'Fe II', 'Fe III', 'Fe IV', 'Fe V', 'Ni II']]],
    ]


def resolve_plotlist(args: argparse.Namespace, estimatorcolumns: Collection[str], modelpath: Path) -> list[list[t.Any]]:
    """Return the plot items of each subplot, with the aliases resolved and the directives at the end.

    The default list names particular elements and the NLTE populations, thus a model that holds no such data loses
    those items. A user who names an item always keeps it, thus an error in that name still stops the command.
    """
    plotlist: list[t.Any] = args.plotlist
    if not plotlist:
        plotlist, skippedplotlist = get_model_default_plotlist(estimatorcolumns, modelpath)
        for plotitems, reason in skippedplotlist:
            print(f"Skipping the default subplot {plotitems}, because {reason}")

        if not plotlist:
            msg = "No default plots apply to this model. Choose what to plot with --plot (e.g. --plot Te TR)"
            raise ValueError(msg)

    subplots = [normalise_plotitems(plotitems, estimatorcolumns) for plotitems in plotlist]
    if path_is_codecomparison(modelpath):
        for items in subplots:
            for item in items:
                variable = get_series_variables(item, estimatorcolumns)[1] if isinstance(item, pl.Expr) else item
                if isinstance(variable, str) and variable.startswith(("nnion_", "nnelement_")):
                    exit_with_error(
                        f"A code comparison file gives no number density for {variable}",
                        'Give an ion and --ionpoptype elpop for its fraction, e.g. --plot "Ni II" --ionpoptype elpop',
                    )
    return subplots


def prepare_snapshot(
    args: argparse.Namespace, estimators: pl.LazyFrame, modelmeta: dict[str, t.Any], plotlist: list[list[t.Any]]
) -> tuple[pl.LazyFrame, list[ImagePanel]]:
    """Return the estimators of the selected cells of a snapshot, and the panels of a colour image.

    A model faster than 0.3c takes v/c in place of the velocity on the horizontal axis. A plot that is not an image
    has no panels.
    """
    if args.x == "velocity" and modelmeta["vmax_cmps"] > 0.3 * C_cm_per_s:
        args.x = "beta"
        # the user gave -xmin and -xmax in km/s for -x velocity, and the axis is now v/c
        if args.xmin is not None:
            args.xmin *= km_to_cm / C_cm_per_s
        if args.xmax is not None:
            args.xmax *= km_to_cm / C_cm_per_s

    panels: list[ImagePanel] = []
    if args.projection is not None:
        require_cartesian3d_model(
            modelmeta, "--projection needs", "Give --dimensionreduce 2 for the average around the z axis"
        )
    if args.dimensionreduce == 2:
        panels = get_image_panels(
            plotlist,
            estimators.collect_schema().names(),
            args.poptype,
            codecomparison=path_is_codecomparison(args.modelpath),
        )
        # a selector names no root column, e.g. pl.col("^heating_.*$"), thus the columns of the model resolve it
        estimatorschema = estimators.collect_schema()
        panelcolumns = {
            name
            for panel in panels
            for expr in (panel.colexpr, panel.weightexpr)
            if expr is not None
            for name in get_input_columns(expr, estimatorschema)
        }
        estimators = estimators.select(
            cs.by_name("timestep", "modelgridindex", "deltavol_deltat", *sorted(panelcolumns)) | cs.starts_with("vel_")
        )
        if args.xmin is not None or args.xmax is not None:
            print_detail(
                "--xmin and --xmax keep each pixel column with a part inside the x range, with all of its cells. Thus"
                " a pixel at a limit keeps its value, and an aggregation in an expression takes the cells of the"
                " pixels that the image shows"
            )

    return estimators, panels


def write_figures(args: argparse.Namespace, figures: "Sequence[LineFigureData | ImageFigureData]") -> None:
    """Draw the figures, and write one file for each frame.

    With --multiplot each timestep gives one frame. artistools then joins the frames into a gif or into
    one PDF file. A plot of one cell against time is one figure, and it names its file with the cell.
    """
    if "cell" in figures[0].framefields:
        framename = CELLEVOLUTIONFRAMENAME
    elif isinstance(figures[0], ImageFigureData) or args.slice is not None:
        framename = IMAGEFRAMENAME
    else:
        framename = SNAPSHOTFRAMENAME
    # a gif or a merged PDF file holds every frame, thus many figures make one product. A timestep with no estimators
    # has no frame, thus the frames give the timesteps of the name
    frameset = resolve_frameset_paths(
        args.outputfile,
        framecount=len(figures),
        framename=framename,
        productname=(
            f"plotestimators_evolution_{figures[0].framefields['timestep']}-{figures[-1].framefields['timestep']}.gif"
            if args.makegif
            else None
        ),
        combines=args.makegif or (len(figures) > 1 and args.format == "pdf"),
        gifduration=1000.0 if args.makegif else None,
    )
    raise_if_frame_paths_repeat([get_figure_path(figuredata, args, frameset) for figuredata in figures])
    outputfiles, dftables = zip(*(make_figure(figuredata, args, frameset) for figuredata in figures), strict=True)
    productpath = frameset.finish(list(outputfiles), args)
    if args.print_data or args.write_data:
        # the fields of each frame, e.g. the timestep, are columns, thus one table holds every frame and one header
        output_data(
            args,
            {
                "": pl.concat([dftable for dftable in dftables if dftable is not None], how="diagonal_relaxed"),
                "_summary": pl.concat(
                    [get_figure_summary_table(figuredata, args) for figuredata in figures], how="diagonal_relaxed"
                ),
            },
            productpath or outputfiles[0],
        )


def resolve_positional_args(args: argparse.Namespace) -> None:
    """Move the positional arguments to the model path and to the plot list.

    A user names the variables directly, e.g. "artistools plotestimators Te TR -t 300". The ARTIS folder
    comes after them. The positional variables share one subplot. The names after one --plot also share
    one subplot.
    """
    # -plot takes every name that follows it, thus the last -plot group can hold the folder of the user.
    # The code moves that folder to the end of the positional list, because one rule then sets the order
    # of both forms. The positional list can hold a variable of its own, e.g. "Te -p rho mymodel"
    endswithfolder = bool(args.plotitems) and item_names_a_folder(str(args.plotitems[-1]))
    lastgroup = args.plotlist[-1] if args.plotlist else None
    if not endswithfolder and isinstance(lastgroup, list) and lastgroup and item_names_a_folder(str(lastgroup[-1])):
        # new lists keep the plot list of a caller of main, which can call main again with it
        args.plotitems = [*args.plotitems, lastgroup[-1]]
        # -plot can hold the folder alone, and that subplot then has no variable of its own
        args.plotlist = [*args.plotlist[:-1], *([lastgroup[:-1]] if len(lastgroup) > 1 else [])]

    if plotvars := resolve_positional_modelpath(args, "plotitems"):
        args.plotlist = [plotvars, *(args.plotlist or [])]


def get_missing_folder_hint(lastitem: str) -> str:
    """Return a hint when the last positional argument is probably a model folder that does not exist, or "".

    With no model, the command cannot know each valid plot item, e.g. a directive such as yscale=log or a column such as
    heating_dep/total_dep. Thus the hint needs evidence of a folder. The evidence is a path such as ./mymodle, or a
    folder with a close name, e.g. mymodel for mymodle.
    """
    name = get_series_name(resolve_item_alias(lastitem))
    if (
        name in VARIABLES
        or could_be_ion(lastitem)
        or get_item_directive(lastitem) is not None
        or is_expression_item(lastitem)
    ):
        return ""

    # a path that exists, e.g. "./" for the working folder, has no error in its name
    if Path(lastitem).exists():
        return ""
    # the shell does not expand a "~" in quotes, and artistools does not expand it
    if lastitem.startswith("~"):
        return f"No folder '{lastitem}' exists. Give the path with no quotes, thus the shell expands '~'."
    if lastitem.startswith(("/", "./", "../")):
        return f"No folder '{lastitem}' exists."

    parent = Path(lastitem).parent
    # a folder that the user can enter but not list gives a permission error, as artis_subfolders allows for
    try:
        folders = [path.name for path in parent.iterdir() if path.is_dir()]
    except OSError:
        return ""
    if suggestion := suggest_names(Path(lastitem).name, folders):
        return f"No folder '{lastitem}' exists. {suggestion}"
    return ""


def require_artis_folder(modelpath: Path, lastitems: Sequence[str] = ()) -> None:
    """Stop with an error message when the path does not name an ARTIS model folder.

    The command reads the working folder when the user names no folder. A user can run the command in
    a folder that is not an ARTIS model folder. The message then names that folder and not an absent file.
    lastitems holds the last item of each list of plot items. A folder that does not exist stays a plot item, thus
    a folder name with an error, e.g. "mymodle", comes here as one of them.
    """
    if path_is_codecomparison(modelpath) or folder_is_artis_model(modelpath):
        return

    # a user often runs the command one level above the model folders, thus name the folders that are near
    nearby = artis_subfolders(modelpath)
    helptext = (
        f"Name one of these subfolders after the variables: {', '.join(nearby)}"
        if nearby
        else (
            "An ARTIS model folder holds input.txt. Name one after the variables, e.g."
            " `artistools plotestimators Te mymodel`"
        )
    )

    if modelpath == Path():
        if folderhint := next((hint for item in lastitems if (hint := get_missing_folder_hint(item))), ""):
            helptext = f"{folderhint} {helptext}"
        exit_with_error(
            "The command line gives no ARTIS model folder, and the working folder is not an ARTIS model folder",
            helptext,
        )

    exit_with_error(f"'{modelpath}' is not an ARTIS model folder", helptext)


def resolve_plot_args(args: argparse.Namespace) -> tuple[Path, list[int]]:
    """Apply the defaults and the cell selection to the arguments, and return the model path and the timesteps."""
    # the folder can end the positional items or the last -plot group, and the parsed arguments do not keep the order
    # of the command line. A script can give a Path as an item
    lastgroups = [args.plotitems or [], args.plotlist[-1] if args.plotlist else []]
    lastitems = [str(group[-1]) for group in lastgroups if group]
    resolve_positional_args(args)
    modelpath = Path(args.modelpath)
    require_artis_folder(modelpath, lastitems)
    args.classicartis = args.classicartis or has_classic_estimator_format(modelpath)
    resolve_snapshot_arguments(args)
    timestepmin, timestepmax = set_x_and_timesteps(args, modelpath)
    wantslisting = args.listvariables or args.listnuclides
    # the data code reads the range again with quiet, thus check and log the options here
    resolve_cell_direction_range(args, modelpath)

    if not wantslisting:
        print(
            f"'{get_model_name(modelpath)}': "
            + get_time_range_text(timestepmin, timestepmax, args.timemin, args.timemax)
        )
        print_modelpath(modelpath)

    return modelpath, list(range(timestepmin, timestepmax + 1))


def get_plot_estimators(
    args: argparse.Namespace,
    modelpath: Path,
    timesteps_included: Sequence[int],
    batchcaches: "Sequence[EstimatorBatchCache] | None" = None,
) -> tuple[pl.LazyFrame, dict[str, t.Any]]:
    """Return the estimators of the selected cells and timesteps with the model data of each cell, and the metadata.

    batchcaches gives the current parquet caches of all the batches of the model, e.g. for a window that draws many
    plots. The scan then checks and converts no file.
    """
    estimators = scan_estimators(
        modelpath=modelpath,
        modelgridindex=args.modelgridindex,
        timestep=tuple(timesteps_included),
        classicartis=args.classicartis,
        verbose=args.verbose,
        batchcaches=batchcaches,
    )
    return join_cell_modeldata(estimators=estimators, modelpath=modelpath, verbose=args.verbose)


def add_plot_columns(
    args: argparse.Namespace, estimators: pl.LazyFrame, modelmeta: dict[str, t.Any]
) -> tuple[pl.LazyFrame, pl.Schema]:
    """Return the estimators with the columns that the plot reads, and the schema of all the columns.

    The schema gives the names, and its types let the check of an expression item find a type error.
    """
    # the average around the z axis applies the limit of the cylindrical radius itself. The corners of a cube hold
    # matter, thus get_cell_selection_description gives the limit in the log
    if args.modelgridindex is None and args.dimensionreduce == 1:
        estimators = estimators.filter(pl.col("vel_r_mid") <= modelmeta["vmax_cmps"])

    directionrange = resolve_cell_direction_range(
        args, args.modelpath, quiet=True, dimensions=modelmeta["dimensions"], mirrored=has_mirror_plane(modelmeta)
    )
    if directionrange is not None:
        columns = estimators.collect_schema().names()
        estimators = estimators.filter(get_cell_direction_selection(directionrange, columns))

    estimators = estimators.with_columns(deltavol_deltat=pl.col("volume") * pl.col("twidth_days"))
    return estimators, estimators.collect_schema()


@on_model_host
def get_plot_columns(modelpath: Path, args: argparse.Namespace, timesteps_included: list[int]) -> list[str]:
    """Return the names of the columns that a plot can read, for --listvariables and --listnuclides."""
    estimators, modelmeta = get_plot_estimators(args, modelpath, timesteps_included)
    return add_plot_columns(args, estimators, modelmeta)[1].names()


# the data of each figure of the arguments, and the arguments that the data code changed
type FiguresData = tuple[list[LineFigureData | ImageFigureData], dict[str, t.Any]]


# the arguments that only the functions that draw a figure read, e.g. draw_line_figure and draw_image_figure.
# get_figures_data reads none of them, thus a change of get_figures_data can change this set
DRAW_DESTS: t.Final = frozenset({
    "darkmode",
    "dpi",
    "figscale",
    "figwidthscale",
    "format",
    "hidexlabel",
    "labelfontsize",
    "legend_above",
    "legendcols",
    "legendframe",
    "linewidthscale",
    "nolegend",
    "notitle",
    "outputfile",
    "show",
    "subplotsperrow",
})


def get_data_key(args: argparse.Namespace) -> str:
    """Return a key of the arguments that select the data of a plot, without the series styles and DRAW_DESTS.

    The data has no style, thus two commands with the same key read the same data. The window then draws the new style
    with the data of the last plot. A new width of the figure, e.g. --figwidthscale, also reads no data.
    """

    # the positional items also hold the folder, which can contain the mark, e.g. user@host:path. The window has one
    # folder, thus the cut at the mark cannot make the keys of two different data sets equal
    def get_names(items: Sequence[t.Any]) -> list[t.Any]:
        return [get_series_name(item) if isinstance(item, str) else item for item in items]

    keyargs = {key: value for key, value in vars(args).items() if key not in DRAW_DESTS} | {
        "plotitems": get_names(args.plotitems or []),
        "plotlist": [get_names(plotitems) for plotitems in args.plotlist or []],
    }
    return repr(sorted(keyargs.items()))


def stop_with_expression_error(exc: pl.exceptions.PolarsError, plotlist: list[list[t.Any]]) -> t.NoReturn:
    """Stop with a clear message for an error of a polars expression on the estimators, or raise another error again.

    The check of an expression runs on sample values, and an expression can pass on them but fail on the rows of the
    model, e.g. pl.col("Te").filter(pl.col("Te").is_between(-10, 10)) or a replace_strict with no value for 1e4.
    """
    if not any(isinstance(plotvar, pl.Expr) for plotitems in plotlist for plotvar in plotitems):
        raise exc
    reason = next((line for line in str(exc).splitlines() if line.strip()), type(exc).__name__)
    if isinstance(exc, pl.exceptions.ShapeError):
        exit_with_error(
            f"A polars expression of a plot item changes the number of rows of the estimators: {reason}",
            'Give one value for each cell and timestep. Write a condition with pl.when, e.g. pl.when(pl.col("Te") >'
            ' 1e4).then(pl.col("Te")), in place of a filter',
        )
    exit_with_error(
        f"A polars expression of a plot item failed on the estimators: {reason}",
        "Correct the expression for the values of this model, e.g. with --print-data of a plot of each column",
    )


@on_model_host
def get_figures_data(
    modelpath: Path,
    args: argparse.Namespace,
    timesteps_included: list[int],
    batchcaches: "Sequence[EstimatorBatchCache] | None" = None,
) -> FiguresData:
    """Return the data of each figure of the arguments, and the arguments that the data code changed.

    The host of a remote model runs this function, thus it reads the estimators there and only the data to draw
    comes back. The data code changes some arguments, e.g. --xbins, and the client draws with the new values. A
    selection with no row gives NoEstimatorRowsError. batchcaches gives the current parquet caches of the model, e.g.
    for a window that draws many plots.
    """
    import copy

    # a path of the arguments comes back with the name of the host, thus only the changed values come back. The copy
    # keeps each list as it was, e.g. for a change of one item
    plainargs = copy.deepcopy({key: value for key, value in vars(args).items() if is_plain_value(value)})

    def get_changed_args() -> dict[str, t.Any]:
        return {key: value for key, value in vars(args).items() if key in plainargs and plainargs[key] != value}

    estimators, modelmeta = get_plot_estimators(args, modelpath, timesteps_included, batchcaches)
    estimators, estimatorcolumns = add_plot_columns(args, estimators, modelmeta)
    if description := get_cell_selection_description(args, modelmeta):
        print_detail(description)
    plotlist = resolve_plotlist(args, estimatorcolumns, modelpath)

    assert args.x is not None
    # a colour image leaves out averageexcitation with a warning of its own
    isimage = args.x not in TIME_XVARIABLES and args.dimensionreduce == 2
    exctemperaturecolumn = None if isimage else get_averageexcitation_temperature_column(modelpath, plotlist)
    if args.x in TIME_XVARIABLES:
        try:
            figuredata = get_line_figure_data(
                modelpath, timesteps_included, estimators, args.x, plotlist, args, exctemperaturecolumn
            )
        except pl.exceptions.PolarsError as exc:
            stop_with_expression_error(exc, plotlist)
        return [figuredata], get_changed_args()

    estimators, panels = prepare_snapshot(args, estimators, modelmeta, plotlist)
    # get_xlist finds a line plot with no row in its statistics query, and gives the timesteps of the title. An image
    # has no such query, thus this query gives the timesteps that hold a row. Projection pushdown reads one column
    timestepswithrows: set[int] | None = None
    if args.dimensionreduce == 2:
        timestepswithrows = set(estimators.select(pl.col("timestep").unique()).collect().get_column("timestep"))
        if not timestepswithrows:
            raise NoEstimatorRowsError(get_no_rows_message(timesteps_included, args))

    # a gif needs one PNG frame for each timestep, because imageio reads PNG. Thus --makegif sets --multiplot and
    # -format png
    if args.makegif:
        args.multiplot = True
        args.format = "png"

    # each frame reads its timestep from the parquet caches of the model. A copy of the selected timesteps held every
    # column, and for 10 frames of a 3D model it made the command 16 s and 5.5 GB in place of 5.4 s and 0.85 GB
    frames = [[timestep] for timestep in timesteps_included] if args.multiplot else [timesteps_included]
    figures: list[LineFigureData | ImageFigureData] = []
    skippedtimesteps: list[int] = []
    if timestepswithrows is not None:
        # a run that stopped early has no estimators for its last timesteps. An image of such a timestep has no value,
        # thus each frame takes the timesteps that hold a row, and its title names them
        skippedtimesteps = [timestep for timestep in timesteps_included if timestep not in timestepswithrows]
        frames = [heldframe for frame in frames if (heldframe := [ts for ts in frame if ts in timestepswithrows])]
    for frame in frames:
        try:
            figures.append(
                get_image_figure_data(modelpath, frame, estimators, panels, modelmeta, args)
                if isimage
                else get_line_figure_data(modelpath, frame, estimators, args.x, plotlist, args, exctemperaturecolumn)
            )
        except NoEstimatorRowsError:
            # a run that stopped early has no estimators for its last timesteps. The frames of the other timesteps
            # still give a product, thus a set of frames leaves out a frame that has no row
            if not args.multiplot:
                raise
            skippedtimesteps.extend(frame)
        except pl.exceptions.PolarsError as exc:
            stop_with_expression_error(exc, plotlist)

    if skippedtimesteps:
        print_warning(
            f"The estimators hold no row for {len(skippedtimesteps)} of the {len(timesteps_included)} timesteps, from"
            f" {min(skippedtimesteps)} to {max(skippedtimesteps)}, thus the plot leaves out"
            f" {'their frames' if args.multiplot else 'these timesteps'}."
        )
    if not figures:
        raise NoEstimatorRowsError(get_no_rows_message(timesteps_included, args))

    return figures, get_changed_args()


def get_figures_data_from_host(
    modelpath: Path,
    args: argparse.Namespace,
    timesteps_included: list[int],
    batchcaches: "Sequence[EstimatorBatchCache] | None" = None,
) -> FiguresData:
    """Select the cells, and return get_figures_data with the plot items of the host, which have no series styles.

    The client draws the styles, see draw_line_figure. A host that runs an older release read a styled item as an
    unknown directive, e.g. "'Te@color' is not a plot directive". That release also selected no cells. The selection is
    a part of the data, thus a window that draws a new style with the same data selects no cells.
    """
    select_cells(args, modelpath)
    styledplotlist = args.plotlist
    if styledplotlist:
        args.plotlist = [split_plotitem_styles(plotitems)[0] for plotitems in styledplotlist]
    try:
        return get_figures_data(modelpath, args, timesteps_included, batchcaches)
    finally:
        args.plotlist = styledplotlist


def draw_plot(
    args: argparse.Namespace,
    fig: "mplfig.Figure",
    batchcaches: "Sequence[EstimatorBatchCache] | None" = None,
    figuresdata: FiguresData | None = None,
) -> FiguresData:
    """Draw the plot of one frame of the arguments on an empty figure, e.g. for a window that stays open.

    The plot reads the estimators as the command does, thus the window draws the plot of the command. batchcaches
    gives the current parquet caches of the model, and a window keeps them between its plots. The arguments must select
    one plot. A list of the variables, a gif, and a set of frames each give a different action.

    The function returns the data of the plot, which get_figures_data gives. A window can give that data back as
    figuresdata, e.g. after a change of a series style. The function then reads no data.
    """
    modelpath, timesteps_included = resolve_plot_args(args)
    if figuresdata is None:
        figuresdata = get_figures_data_from_host(modelpath, args, timesteps_included, batchcaches)
    figures, changedargs = figuresdata
    vars(args).update(changedargs)
    draw_figure_data(figures[0], args, fig)
    return figuresdata


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Plot ARTIS estimators."""
    # the dispatcher parses the command line and gives args alone, thus the viewer then reads sys.argv
    fromdispatcher = args is not None
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    if args.interactive:
        from artistools.estimators import interactive
        from artistools.viewertools.application import run_viewer

        run_viewer(interactive, args, argsraw, kwargs, fromdispatcher=fromdispatcher)
        return

    modelpath, timesteps_included = resolve_plot_args(args)
    if args.listvariables or args.listnuclides:
        # a list of the variables needs only the schema, thus do not count the rows
        print_listing(args, get_plot_columns(modelpath, args, timesteps_included))
        return

    try:
        figures, changedargs = get_figures_data_from_host(modelpath, args, timesteps_included)
    except NoEstimatorRowsError as exc:
        report_data_available(modelpath, classicartis=args.classicartis)
        # the command makes no plot, thus a script that runs it must see a failure
        exit_with_error(str(exc), "The output above names the cells and the timesteps that hold data")

    vars(args).update(changedargs)
    write_figures(args, figures)
