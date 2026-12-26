"""Matplotlib-related plotting functions."""

import argparse
import math
import re
import typing as t
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from functools import cache
from functools import partial
from types import MappingProxyType

import matplotlib as mpl
import matplotlib.artist as mplartist
import matplotlib.axes as mplax
import matplotlib.axis as mplaxis
import matplotlib.cm as mplcm
import matplotlib.collections as mplcollections
import matplotlib.colors as mplcolors
import matplotlib.container as mplcontainer
import matplotlib.figure as mplfig
import matplotlib.legend as mpllegend
import matplotlib.lines as mpllines
import matplotlib.markers as mplmarkers
import matplotlib.pyplot as plt
import matplotlib.ticker as mplticker
import matplotlib.transforms as mpltransforms
import numpy as np
import polars as pl
from matplotlib.collections import Collection
from matplotlib.patches import Patch
from matplotlib.text import Text

from artistools.constants import C_cm_per_s
from artistools.constants import day_to_s
from artistools.constants import km_to_cm
from artistools.misc import AUTO_VELOCITYUNIT_C_MIN_ON_C
from artistools.misc import exit_with_error
from artistools.misc import get_auto_velocity_unit
from artistools.misc import get_bin_index_expr
from artistools.misc import get_grid_max_radial_velocity_cmps
from artistools.misc import get_model_coordinates
from artistools.misc import get_phibin_rank_ascending
from artistools.misc import get_standard_flag
from artistools.misc import get_viewingdirection_costhetabincount
from artistools.misc import get_viewingdirection_phibincount
from artistools.misc import makelist
from artistools.misc import positive_int_arg
from artistools.misc import positive_velocity_kmps_arg
from artistools.misc import print_detail
from artistools.misc import print_saved
from artistools.misc import print_warning
from artistools.misc import trim_or_pad
from artistools.misc import velocity_kmps_arg
from artistools.paths import get_path

# the code chooses a log axis when the data are below this fraction of the top over half of the x axis. Over half of
# the wavelength range, the spectra of a kilonova are above 0.026 of the top at each time. The light curve of a
# kilonova has a median of 0.004 of the top. A decay over four decades has a median of 0.011
LOGSCALE_MAXMEDIAN: t.Final[float] = 0.015

# a log axis hides a value of zero or below. A few such values are the end of a decay, thus the axis
# still shows the data. This fraction of the values is the most that a log axis may hide.
LOGSCALE_MAXHIDDEN: t.Final[float] = 0.1


def get_drawn_values(ax: "AxesTree") -> "tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]":
    """Return the y value of each point of every line that the axes holds, and the part of the x axis of each point.

    A point covers half the distance to each of its neighbours, in the scale of the x axis. Thus a light curve at
    times in a geometric sequence gives most of a linear time axis to its late points, which are few. A line with a
    position in the fractions of the axes is no data, e.g. an axhline. Its x values 0 and 1 covered one unit of the
    x axis. Thus the line of zero of an emission plot covered 38% of a micron axis.
    """
    ycolumns: list[npt.NDArray[np.float64]] = []
    widthcolumns: list[npt.NDArray[np.float64]] = []
    for axis in iter_axes(ax):
        xislog = axis.get_xscale() == "log"
        for line in axis.lines:
            if not all(line.get_transform().contains_branch_seperately(axis.transData)):
                continue
            ycolumns.append(np.asarray(line.get_ydata(), dtype=np.float64).ravel())
            xvalues = np.asarray(line.get_xdata(), dtype=np.float64).ravel()
            if xislog:
                xvalues = np.log10(np.where(xvalues > 0.0, xvalues, np.nan))
            # a point with no finite x covers no part of the axis
            gaps = np.nan_to_num(np.abs(np.diff(xvalues)), nan=0.0, posinf=0.0)
            # a line with no point, e.g. a curve that ends before -timemin, gave one width and no value
            widths = 0.5 * (np.concatenate([gaps, [0.0]]) + np.concatenate([[0.0], gaps])) if xvalues.size else gaps
            widthcolumns.append(widths)

    if not ycolumns:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.concatenate(ycolumns), np.concatenate(widthcolumns)


def wants_log_scale(values: "npt.NDArray[np.float64]", xwidths: "npt.NDArray[np.float64] | None" = None) -> bool:
    """Return True when a log scale shows the values better than a linear scale.

    A linear axis draws a value far below the top on its line of zero, where the shape of the data is not visible. A
    series that is below LOGSCALE_MAXMEDIAN of the top over half of the x axis thus needs a log axis, e.g. a decay. A
    spectrum stays above that fraction over most of its wavelength range, and the linear axis shows it well. xwidths
    gives the part of the x axis that each value covers. If xwidths is None, each value has the same part, e.g. each
    cell of a grid.

    A value of zero or below has no place on a log axis, thus many of them keep the linear one.
    """
    # a mask costs one byte per value, thus this counts them without a copy
    isfinite = np.isfinite(values)
    ispositive = isfinite & (values > 0.0)
    countfinite = int(isfinite.sum())
    countpositive = int(ispositive.sum())
    if countpositive < 4 or (countfinite - countpositive) > LOGSCALE_MAXHIDDEN * countfinite:
        return False

    # the 99th percentile is the top, thus a few points of noise above the data do not set it
    top = float(np.percentile(values[ispositive], 99.0))
    finitevalues = values[isfinite]
    weights = np.ones(countfinite) if xwidths is None else xwidths[isfinite]
    if not weights.sum() > 0.0:
        # the lines cover no part of the x axis, e.g. each line has a single point
        weights = np.ones(countfinite)
    order = np.argsort(finitevalues)
    cumulativeweights = np.cumsum(weights[order])
    median = finitevalues[order][np.searchsorted(cumulativeweights, 0.5 * cumulativeweights[-1])]
    return bool(median < LOGSCALE_MAXMEDIAN * top)


def set_auto_yscale(ax: "AxesTree", args: argparse.Namespace) -> None:
    """Set the scale of the vertical axis from the drawn values, when --yscale asks the command to choose.

    Call this after the command draws the data. It sets args.logscaley for the code that reads it,
    and it puts the log scale on the axes, because a command can set the scale before it draws.
    --yscale log and --yscale linear each give an answer already, thus this changes nothing for them.
    """
    if getattr(args, "yscale", "auto") != "auto" or getattr(args, "logscaley", False):
        return

    args.logscaley = wants_log_scale(*get_drawn_values(ax))
    if args.logscaley:
        for axis in iter_axes(ax):
            axis.set_yscale("log")


# subplots() gives a single axes, a 1D array, or a 2D array, thus the type nests to any depth
type AxesTree = mplax.Axes | Iterable[AxesTree]

if t.TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import matplotlib.legend_handler as mpllegendhandler
    import matplotlib.typing as mplt
    import numpy.typing as npt
    from matplotlib.backend_bases import RendererBase
    from mpl_toolkits.axes_grid1 import Divider

# colorcet.glasbey_category20
glasbey_category20: t.Final = (
    (0.121569, 0.466667, 0.705882),
    (1.0, 0.498039, 0.054902),
    (0.172549, 0.627451, 0.172549),
    (0.839216, 0.152941, 0.156863),
    (0.580392, 0.403922, 0.741176),
    (0.54902, 0.337255, 0.294118),
    (0.890196, 0.466667, 0.760784),
    (0.498039, 0.498039, 0.498039),
    (0.737255, 0.741176, 0.133333),
    (0.090196, 0.745098, 0.811765),
    (0.227451, 0.003922, 0.513725),
    (0.0, 0.262745, 0.003922),
    (0.058824, 1.0, 0.662745),
    (0.368627, 0.0, 0.25098),
    (0.737255, 0.737255, 1.0),
    (0.847059, 0.686275, 0.635294),
    (0.721569, 0.0, 0.501961),
    (0.0, 0.305882, 0.32549),
    (0.419608, 0.396078, 0.0),
    (0.490196, 0.007843, 0.0),
    (0.380392, 0.14902, 1.0),
    (1.0, 1.0, 0.603922),
    (0.341176, 0.286275, 0.392157),
    (0.54902, 0.721569, 0.580392),
    (0.580392, 0.988235, 1.0),
    (0.007843, 0.509804, 0.407843),
    (0.568627, 1.0, 0.0),
    (0.513725, 0.0, 0.627451),
    (0.678431, 0.537255, 0.266667),
    (0.356863, 0.203922, 0.0),
    (1.0, 0.752941, 0.952941),
    (1.0, 0.435294, 0.462745),
    (0.47451, 0.54902, 1.0),
    (0.866667, 0.0, 1.0),
    (0.317647, 0.337255, 0.27451),
    (0.0, 0.270588, 0.541176),
    (1.0, 0.74902, 0.376471),
    (1.0, 0.003922, 0.552941),
    (0.745098, 0.788235, 0.811765),
    (0.686275, 0.596078, 0.709804),
    (0.717647, 0.341176, 0.0),
    (0.007843, 0.439216, 0.0),
    (0.803922, 0.533333, 1.0),
    (0.113725, 0.839216, 0.27451),
    (0.752941, 0.92549, 0.768627),
    (0.478431, 0.596078, 0.709804),
    (0.647059, 0.376471, 0.537255),
    (0.435294, 0.537255, 0.341176),
    (0.741176, 0.490196, 0.462745),
    (0.545098, 0.160784, 0.270588),
    (0.0, 0.678431, 1.0),
    (0.560784, 0.831373, 1.0),
    (0.294118, 0.427451, 0.466667),
    (0.0, 0.831373, 0.694118),
    (0.576471, 0.0, 0.952941),
    (0.545098, 0.584314, 0.0),
    (0.364706, 0.360784, 0.623529),
    (0.996078, 0.87451, 0.733333),
    (0.0, 0.576471, 0.623529),
    (1.0, 0.862745, 0.0),
    (0.0, 0.670588, 0.47451),
    (0.321569, 0.0, 0.407843),
    (0.0, 0.0, 0.572549),
    (0.043137, 0.364706, 0.243137),
    (0.65098, 0.890196, 0.462745),
    (0.384314, 0.231373, 0.254902),
    (0.776471, 0.780392, 0.541176),
    (1.0, 0.619608, 0.713725),
    (0.807843, 0.313725, 0.423529),
    (1.0, 0.027451, 0.839216),
    (0.545098, 0.227451, 0.019608),
    (0.498039, 0.243137, 0.443137),
    (1.0, 0.286275, 0.007843),
    (0.376471, 0.172549, 0.65098),
    (0.109804, 0.0, 1.0),
    (0.905882, 0.87451, 1.0),
    (0.666667, 0.231373, 0.686275),
    (0.85098, 0.611765, 0.0),
    (0.639216, 0.639216, 0.623529),
    (0.247059, 0.415686, 1.0),
    (0.27451, 0.286275, 0.05098),
    (0.482353, 0.411765, 0.521569),
    (0.423529, 0.596078, 0.552941),
    (1.0, 0.603922, 0.458824),
    (0.517647, 0.360784, 1.0),
    (0.486275, 0.423529, 0.27451),
    (0.505882, 0.717647, 0.333333),
    (0.741176, 0.0, 0.290196),
    (0.992157, 0.580392, 1.0),
    (0.364706, 0.0, 0.094118),
    (0.541176, 0.819608, 0.819608),
    (0.615686, 0.552941, 0.827451),
    (0.854902, 0.427451, 0.262745),
    (0.545098, 0.345098, 0.0),
    (0.235294, 0.317647, 0.415686),
    (0.298039, 0.423529, 0.231373),
    (0.933333, 0.815686, 0.847059),
    (0.811765, 0.933333, 1.0),
    (0.666667, 0.082353, 0.0),
    (0.87451, 1.0, 0.309804),
    (1.0, 0.168627, 0.341176),
    (0.819608, 0.286275, 0.619608),
    (0.439216, 0.490196, 0.721569),
    (0.352941, 0.501961, 0.0),
    (0.0, 0.898039, 0.992157),
    (0.466667, 0.294118, 0.584314),
    (0.407843, 0.835294, 0.54902),
    (0.243137, 0.227451, 0.447059),
    (0.67451, 0.254902, 0.247059),
    (0.839216, 0.635294, 0.4),
    (0.756863, 0.411765, 0.807843),
    (0.415686, 0.34902, 0.368627),
    (0.533333, 0.67451, 0.929412),
    (0.627451, 0.65098, 0.415686),
    (0.823529, 0.666667, 0.901961),
    (0.533333, 0.0, 0.388235),
    (0.0, 0.992157, 0.858824),
    (0.407843, 0.156863, 0.098039),
    (0.705882, 0.258824, 1.0),
    (0.054902, 0.34902, 0.772549),
    (0.090196, 0.529412, 0.262745),
    (0.568627, 0.827451, 0.0),
    (0.807843, 0.47451, 0.0),
    (0.976471, 0.352941, 1.0),
    (0.356863, 0.454902, 0.4),
    (0.556863, 0.682353, 0.701961),
    (0.611765, 0.490196, 0.54902),
    (0.27451, 0.0, 0.776471),
    (0.423529, 0.305882, 0.180392),
    (0.65098, 0.427451, 0.27451),
    (0.619608, 0.537255, 0.45098),
    (0.658824, 0.686275, 0.792157),
    (0.807843, 0.552941, 0.654902),
    (0.0, 0.996078, 0.392157),
    (0.572549, 0.47451, 0.0),
    (1.0, 0.388235, 0.631373),
    (0.960784, 1.0, 0.847059),
    (0.003922, 0.54902, 0.945098),
    (0.078431, 0.67451, 0.627451),
    (0.356863, 0.180392, 0.352941),
    (0.537255, 0.52549, 0.619608),
    (0.815686, 0.8, 0.733333),
    (0.831373, 0.686275, 0.772549),
    (0.858824, 0.866667, 0.427451),
    (0.815686, 1.0, 0.956863),
    (0.0, 0.396078, 0.52549),
    (0.0, 0.411765, 0.388235),
    (0.658824, 0.254902, 0.407843),
    (0.176471, 0.592157, 0.772549),
    (0.662745, 0.454902, 1.0),
    (0.152941, 0.733333, 0.368627),
    (0.345098, 0.717647, 0.0),
    (0.796078, 1.0, 0.654902),
    (0.643137, 0.478431, 0.670588),
    (1.0, 0.741176, 0.580392),
    (0.537255, 0.886275, 0.756863),
    (0.058824, 0.788235, 1.0),
    (0.835294, 0.0, 0.772549),
    (0.388235, 0.427451, 0.541176),
    (0.411765, 0.521569, 0.560784),
    (0.294118, 0.305882, 0.32549),
    (0.670588, 0.376471, 0.407843),
    (0.478431, 0.713725, 0.835294),
    (0.172549, 0.352941, 0.090196),
    (0.603922, 0.0, 0.145098),
    (0.745098, 0.819608, 0.952941),
    (0.541176, 0.435294, 0.407843),
    (0.415686, 0.647059, 0.419608),
    (0.52549, 0.329412, 0.407843),
    (0.682353, 0.803922, 0.729412),
    (0.533333, 0.6, 0.498039),
    (0.796078, 0.862745, 0.0),
    (0.607843, 0.015686, 0.568627),
    (0.921569, 0.737255, 0.105882),
    (0.921569, 0.611765, 0.823529),
    (0.439216, 0.0, 0.435294),
    (0.694118, 0.631373, 0.196078),
    (0.792157, 0.423529, 0.576471),
    (0.254902, 0.27451, 0.643137),
    (0.898039, 0.54902, 0.541176),
    (0.835294, 0.270588, 0.0),
    (0.780392, 0.545098, 0.796078),
    (0.717647, 0.588235, 0.592157),
    (0.831373, 0.12549, 0.462745),
    (0.447059, 0.294118, 0.8),
    (0.407843, 0.305882, 0.0),
    (0.407843, 0.133333, 0.219608),
    (0.219608, 0.337255, 0.309804),
    (0.435294, 0.733333, 0.670588),
    (0.52549, 0.227451, 0.192157),
    (0.647059, 0.827451, 0.596078),
    (0.72549, 0.686275, 0.560784),
    (0.847059, 0.894118, 0.87451),
    (0.670588, 0.0, 0.878431),
    (0.796078, 0.756863, 0.858824),
    (1.0, 0.87451, 0.54902),
    (0.890196, 0.32549, 0.301961),
    (0.4, 0.411765, 0.435294),
    (1.0, 0.0, 0.109804),
    (0.32549, 0.176471, 0.45098),
    (0.305882, 0.568627, 0.423529),
    (0.658824, 0.427451, 0.066667),
    (1.0, 0.623529, 0.14902),
    (0.372549, 0.639216, 0.690196),
    (0.784314, 0.521569, 0.341176),
    (0.572549, 0.34902, 0.596078),
    (0.639216, 0.631373, 1.0),
    (0.996078, 0.729412, 0.729412),
    (0.145098, 0.164706, 0.533333),
    (0.858824, 0.901961, 0.658824),
    (0.592157, 0.94902, 0.654902),
    (0.403922, 0.580392, 0.839216),
    (0.729412, 0.356863, 0.25098),
    (0.227451, 0.364706, 0.572549),
    (0.211765, 0.309804, 0.184314),
    (0.152941, 0.486275, 0.588235),
    (0.541176, 0.584314, 0.607843),
    (0.815686, 0.705882, 0.341176),
    (0.0, 0.278431, 0.392157),
    (0.372549, 0.364706, 0.184314),
    (0.556863, 0.556863, 0.254902),
    (0.678431, 0.247059, 0.07451),
    (0.415686, 0.588235, 0.235294),
    (0.631373, 0.239216, 0.521569),
    (0.74902, 0.717647, 0.729412),
    (0.67451, 0.776471, 0.403922),
    (0.396078, 0.411765, 0.811765),
    (0.572549, 0.690196, 0.0),
    (0.172549, 0.890196, 0.854902),
    (0.003922, 0.435294, 0.211765),
    (1.0, 0.47451, 0.32549),
    (0.258824, 0.505882, 0.498039),
    (0.309804, 0.913725, 0.0),
    (0.6, 0.329412, 0.156863),
    (0.364706, 0.039216, 0.0),
    (0.639216, 0.0, 0.345098),
    (0.047059, 0.533333, 0.0),
    (0.352941, 0.513725, 0.654902),
    (1.0, 0.92549, 0.984314),
    (0.294118, 0.411765, 0.003922),
    (0.533333, 0.462745, 0.831373),
    (0.901961, 0.780392, 1.0),
    (0.647059, 1.0, 0.854902),
    (0.847059, 0.435294, 0.470588),
    (0.87451, 0.007843, 0.294118),
    (0.415686, 0.407843, 0.360784),
    (0.470588, 0.419608, 0.635294),
    (0.494118, 0.501961, 0.403922),
    (0.352941, 0.278431, 0.52549),
    (0.0, 0.0, 0.792157),
    (0.486275, 0.0, 0.168627),
    (0.592157, 1.0, 0.447059),
    (0.713725, 0.890196, 0.882353),
    (0.862745, 0.32549, 0.788235),
    (0.466667, 0.470588, 0.203922),
    (0.345098, 0.745098, 0.556863),
)


def remove_greys(palette: Sequence["mplt.ColorType"]) -> list["mplt.ColorType"]:
    """Return the colours of palette that are not grey, i.e. those whose red, green and blue differ."""
    return [color for color in palette if len(set(mplcolors.to_rgb(color))) > 1]


glasbey_category20_nogreys: t.Final = tuple(remove_greys(glasbey_category20))

# the plot colours of the reference data series, in the order that the code uses them
refseries_colors: t.Final = ("0.0", "0.4", "0.6", "0.7")


def get_assigned_colors(seriescolors: Sequence[str | None]) -> set[str]:
    """Return the hex values of the colours that series were given.

    Comparing by value is the single rule for "a series already has this colour", so that the name "C0",
    the alias "tab:blue" and the value "#1F77B4" all match the first colour of the cycle. A transparent
    series holds no colour, and to_hex would report it as black.
    """
    return {mplcolors.to_hex(color) for color in seriescolors if color and mplcolors.to_rgba(color)[3] > 0.0}


def get_series_colors(isreference: Sequence[bool], usercolors: Sequence[str | None] = ()) -> list[str]:
    """Return the plot colour of each data series.

    A colour in usercolors has priority. The first reference data series get black and then lighter greys.
    The other series, and the reference series after the greys, get the colours of the matplotlib cycle.
    The code steps over a colour that the user asked for, thus two series do not get one colour.
    """
    set_mpl_style()  # a name such as "C7" and the free colours must both come from the artistools cycle
    askedfor = get_assigned_colors(usercolors)
    cyclecolors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # the colours of the cycle that no series has, by value rather than by spelling
    freecycleindices = [i for i, color in enumerate(cyclecolors) if mplcolors.to_hex(color) not in askedfor] or list(
        range(max(len(cyclecolors), 1))
    )

    colors: list[str] = []
    refindex = 0
    cycleindex = 0
    for seriesindex, isref in enumerate(isreference):
        usercolor = usercolors[seriesindex] if seriesindex < len(usercolors) else None
        if usercolor:
            colors.append(usercolor)
            continue

        # step over a colour that the user asked for, thus two series do not get one colour
        while isref and refindex < len(refseries_colors) and mplcolors.to_hex(refseries_colors[refindex]) in askedfor:
            refindex += 1

        if isref and refindex < len(refseries_colors):
            colors.append(refseries_colors[refindex])
            refindex += 1
        else:
            colors.append(f"C{freecycleindices[cycleindex % len(freecycleindices)]}")
            cycleindex += 1

    return colors


# the size in inches of one subplot frame at a figure scale of 1, measured from a plot of one row
# and one column
FRAMEWIDTH_INCHES: t.Final[float] = 6.47
FRAMEHEIGHT_INCHES: t.Final[float] = 4.08

# the frame of a plot that fills one column: 84 mm in MNRAS and 88 mm in A&A. A plot that draws
# few series needs no more, and a paper then sets it beside the text
COLUMNFRAMEWIDTH_INCHES: t.Final[float] = 2.99

# the y label and its tick numbers to the left of each frame, and the x label below the lowest one.
# Each column pays the width, which a log tick number such as 10^-12 drives to 0.63 inches
LABELWIDTH_INCHES: t.Final[float] = 0.78
LABELHEIGHT_INCHES: t.Final[float] = 0.47


# a saved file crops to about 7.0 inches, which is the full text width of a two-column page:
# 180 mm in MNRAS and in A&A. One column of such a page is less than half of that
FIGWIDTH_INCHES: t.Final[float] = FRAMEWIDTH_INCHES + LABELWIDTH_INCHES


# the margin to the right of the widest frame, which holds the last tick number of the x axis
RIGHTMARGIN_INCHES: t.Final[float] = 0.10

# the margin above the highest frame. It holds the last tick number of the y axis and the text of
# the exponent that a formatter puts above that axis, which reaches further
TOPMARGIN_INCHES: t.Final[float] = 0.28


def make_frame_figure(
    args: argparse.Namespace | None = None,
    *,
    rows: int = 1,
    cols: int = 1,
    aspect: float = FRAMEHEIGHT_INCHES / FRAMEWIDTH_INCHES,
    sharex: bool = True,
    sharey: bool = False,
    fullwidth: bool = True,
    rowheights: Sequence[float] | None = None,
    framescale: float = 1.0,
    fig: mplfig.Figure | None = None,
) -> "tuple[mplfig.Figure, npt.NDArray[t.Any]]":
    """Return a figure whose frames each hold exactly the same size, and the axes of that figure.

    A paper puts several of these files in a grid that the author builds by hand. Each file goes in
    at one width, thus every file must draw a frame of the same size, whatever its labels take.

    Divider places each frame at a size in inches, thus the size of a frame does not follow the
    length of a tick number, the number of rows, or a label that a command hides. The figure holds
    the margins that the labels need, and no layout engine takes that space back.

    save_figure crops the part of a margin that no label fills. The crop moves no artist, thus a
    file that hides its x labels keeps its width and loses only the height of those labels.

    The axes come back in a 2D array of [row][column], with row 0 at the top, as plt.subplots gives.
    A helper that parses no arguments passes no args, and the figure then takes a scale of 1.
    A plot that draws few series gives fullwidth=False, and its frame then fills one column of the
    page in place of the whole text block. aspect stays the height of a frame as a part of its width.
    rowheights gives the height of each row as a part of the frame height, e.g. (1.0, 0.35) for a
    residual panel below the main frame. framescale multiplies the size of each frame of the command before
    --figscale, and the margins of the labels keep their size. If the caller gives an empty figure as fig, the
    function sets its size and adds the frames to it, e.g. for a window that stays open.
    """
    from mpl_toolkits.axes_grid1 import Divider
    from mpl_toolkits.axes_grid1 import Size

    set_mpl_style()

    figscale = getattr(args, "figscale", 1.0) * framescale
    basewidth = FRAMEWIDTH_INCHES if fullwidth else COLUMNFRAMEWIDTH_INCHES
    framewidth = basewidth * getattr(args, "figwidthscale", 1.0) * figscale
    frameheight = basewidth * aspect * figscale

    # a column that shows its own y label needs the width of one beside it, and likewise a row
    colgap = RIGHTMARGIN_INCHES if sharey else LABELWIDTH_INCHES
    rowgap = TOPMARGIN_INCHES if sharex else LABELHEIGHT_INCHES

    horizontal = [Size.Fixed(LABELWIDTH_INCHES)]
    for column in range(cols):
        horizontal += [Size.Fixed(colgap)] if column else []
        horizontal += [Size.Fixed(framewidth)]
    horizontal += [Size.Fixed(RIGHTMARGIN_INCHES)]

    # Divider counts the vertical sizes from the bottom, thus the lowest row comes first
    vertical = [Size.Fixed(LABELHEIGHT_INCHES)]
    if rowheights is None:
        rowheights = [1.0] * rows
    elif len(rowheights) != rows:
        msg = f"rowheights gives {len(rowheights)} values for {rows} rows"
        raise ValueError(msg)
    for row in reversed(range(rows)):
        vertical += [Size.Fixed(rowgap)] if row != rows - 1 else []
        vertical += [Size.Fixed(frameheight * rowheights[row])]
    vertical += [Size.Fixed(TOPMARGIN_INCHES)]

    figwidth = sum(size.fixed_size for size in horizontal)
    figheight = sum(size.fixed_size for size in vertical)
    if fig is None:
        fig = plt.figure(figsize=(figwidth, figheight))
    else:
        fig.set_size_inches(figwidth, figheight, forward=True)
    divider = Divider(fig, (0.0, 0.0, 1.0, 1.0), horizontal, vertical, aspect=False)

    axes = np.empty((rows, cols), dtype=object)
    for row in range(rows):
        for col in range(cols):
            # the index of this frame among the sizes, which hold a margin or a gap between them
            nx = 1 + col * 2
            ny = 1 + (rows - 1 - row) * 2
            first = axes[0][0] if (row or col) else None
            axis = fig.add_axes(
                divider.get_position(),
                axes_locator=divider.new_locator(nx=nx, ny=ny),
                sharex=first if sharex else None,
                sharey=first if sharey else None,
            )
            axes[row][col] = axis

            # the labels of an axis that another one carries would draw twice
            if sharex and row < rows - 1:
                axis.tick_params(axis="x", which="both", labelbottom=False)
            if sharey and col > 0:
                axis.tick_params(axis="y", which="both", labelleft=False)

    return fig, axes


def set_legend(
    ax: mplax.Axes,
    args: argparse.Namespace | None = None,
    *,
    keeptop: bool = False,
    keepbottom: bool = False,
    **legendkwargs: t.Any,
) -> "mpllegend.Legend | None":
    """Draw the legend of the axes and return it. Return None when -nolegend was given or no series has a label.

    A helper that parses no arguments passes no args, and -nolegend then does not apply.
    Each label takes the colour of its series, unless the caller gives labelcolor.

    The legend does not cover the data. At each draw, LegendRoom moves the top or the bottom of the y axis to give
    the legend room. A limit that the user gave stays: --ymax and --ymin of args, or keeptop and keepbottom.

    --legendcols of args gives the number of columns. Without it, a caller can give ncol. With neither, or with an ncol
    of None, a long legend takes more columns, thus it does not push the data into a small part of the frame.

    --legend-above of args puts the legend on the top edge of the frame, outside the data area. The legend then
    takes no room from the y axis, and a caller that gives loc does not move it.
    """
    if getattr(args, "nolegend", False):
        return None

    for columnkey in ("ncol", "ncols"):
        if columnkey in legendkwargs and legendkwargs[columnkey] is None:
            del legendkwargs[columnkey]

    if (legendcols := getattr(args, "legendcols", None)) is not None:
        legendkwargs["ncols"] = legendcols
        legendkwargs.pop("ncol", None)
    fitcolumns = "ncol" not in legendkwargs and "ncols" not in legendkwargs

    legendkwargs.setdefault("labelcolor", "linecolor")

    if getattr(args, "legendframe", False):
        # a caller such as plotspectra passes frameon=False. --legendframe overrides it
        legendkwargs.update(frameon=True, framealpha=0.85, facecolor="white", edgecolor="none")

    legendabove = getattr(args, "legend_above", False)
    if legendabove:
        legendkwargs.update(loc="lower center", bbox_to_anchor=(0.5, 1.0), borderaxespad=0.0)

    if "handles" not in legendkwargs:
        legendkwargs["handles"], legendkwargs["labels"] = get_legend_entries_in_draw_order(
            ax, legendkwargs.get("handler_map")
        )

    if not legendkwargs["handles"]:
        # matplotlib raises ValueError for an empty list of handles
        return None

    isbest = legendkwargs.get("loc", plt.rcParams["legend.loc"]) in {"best", 0}
    if fitcolumns:
        legendkwargs["ncols"] = get_fitted_legend_columns(ax, legendkwargs)
    legend = ax.legend(**legendkwargs)
    fig = ax.get_figure(root=True)
    # a legend above the frame covers no data, thus it needs no room
    if fig is not None and not legendabove:
        room = next((artist for artist in fig.artists if isinstance(artist, LegendRoom)), None)
        if room is None:
            room = LegendRoom()
            fig.add_artist(room)
        room.rooms.append((
            ax,
            partial(
                make_room_for_legend,
                legend,
                isbest=isbest,
                keeptop=keeptop,
                keepbottom=keepbottom,
                userylimits=(getattr(args, "ymin", None), getattr(args, "ymax", None)),
            ),
        ))
    return legend


# a legend with more columns is shorter. A legend in one column that is taller than this part of the frame takes more
# columns, until it is no taller or its width reaches the width of the frame
MAX_LEGEND_HEIGHT_FRACTION: t.Final = 0.5


def get_fitted_legend_columns(ax: mplax.Axes, legendkwargs: dict[str, t.Any]) -> int:
    """Return the fewest columns that make the legend no taller than MAX_LEGEND_HEIGHT_FRACTION of the frame.

    A legend that would become wider than the frame keeps the columns before that. The rule measures a trial legend
    that the axes do not hold, thus the axes get one legend. The measurement needs a canvas that draws, e.g. of pyplot
    or of a viewer. A figure with no such canvas gets one column.
    """
    fig = ax.get_figure(root=True)
    get_renderer = getattr(fig.canvas, "get_renderer", None) if fig is not None else None
    if get_renderer is None:
        return 1
    renderer = get_renderer()
    # the locator of a frame of make_frame_figure sets its position at the draw of the axes, which comes later
    if (locator := ax.get_axes_locator()) is not None:
        ax.apply_aspect(locator(ax, renderer))
    if ax.bbox.height <= 0.0:
        return 1

    handles, labels = legendkwargs["handles"], legendkwargs["labels"]
    # the size of a legend does not depend on its place, and loc="best" searched the data for each trial legend
    otherkwargs: dict[str, t.Any] = {
        key: value for key, value in legendkwargs.items() if key not in {"handles", "labels"}
    }
    otherkwargs["loc"] = "upper right"
    # the test of the width measures the next count of columns, and the next test of the height uses it again
    frames: dict[int, mpltransforms.Bbox] = {}

    def get_frame(ncols: int) -> "mpltransforms.Bbox":
        if ncols not in frames:
            legend = mpllegend.Legend(ax, handles, labels, **otherkwargs, ncols=ncols)
            frames[ncols] = get_legend_frame(legend, renderer)
        return frames[ncols]

    ncols = 1
    while ncols < len(handles) and get_frame(ncols).height > MAX_LEGEND_HEIGHT_FRACTION:
        if get_frame(ncols + 1).width > 1.0:
            break
        ncols += 1
    return ncols


# the space between the data and a legend, in units of the font size of the legend
LEGEND_GAP_FONTSIZES: t.Final = 0.5

# the maximum count of the moves of one limit in one draw, see LegendRoom
MAX_LEGEND_MOVES: t.Final = 3


class LegendRoom(mplartist.Artist):
    """An artist that draws nothing and gives each legend of set_legend room clear of the data.

    The figure draws its artists in the order of their zorder, and this artist has the lowest zorder. Thus it runs at
    the start of each draw, after the code gave the axes its data and its limits, and before the axes draw. A save,
    a window, and a viewer all draw the figure, thus the rule applies to each of them.

    Each draw starts from the y limits that the code gave, and not from the limits of the last move. Thus the result
    does not depend on the count of draws. A limit that differs from the last move, e.g. after a zoom in a window, is
    the new limit of the code.

    A move can show data that the limits of the code cut off, e.g. a ratio above 1. The legend can cover this data,
    thus the draw repeats the move, with a maximum of MAX_LEGEND_MOVES moves. A curve that goes far above the limits of
    a zoom stays under the legend after each move. The draw then keeps only the first move, because its limits are the
    nearest to the zoom.
    """

    def __init__(self) -> None:
        """Make the artist with no legend. set_legend adds the axes and the room of each legend."""
        super().__init__()
        self.set_zorder(-math.inf)
        # the artist has no extent, thus it must not change the tight bounding box of a saved file
        self.set_in_layout(False)
        self.rooms: list[tuple[mplax.Axes, Callable[[RendererBase], None]]] = []
        # the y limits of each axes before and after the move of the last draw
        self.movedlimits: dict[mplax.Axes, tuple[tuple[float, float], tuple[float, float]]] = {}

    @t.override
    def draw(self, renderer: "RendererBase") -> None:
        for ax, (codelimits, movedlimits) in self.movedlimits.items():
            if ax.get_ylim() == movedlimits:
                ax.set_ylim(codelimits, auto=None)
        startlimits = {ax: ax.get_ylim() for ax, _ in self.rooms}
        for ax, make_room in self.rooms:
            limits = ax.get_ylim()
            for _ in range(MAX_LEGEND_MOVES + 1):
                limitsbeforemove = ax.get_ylim()
                make_room(renderer)
                if ax.get_ylim() == limitsbeforemove:
                    break
            else:
                ax.set_ylim(limits, auto=None)
                make_room(renderer)
        self.movedlimits = {
            ax: (limits, ax.get_ylim()) for ax, limits in startlimits.items() if ax.get_ylim() != limits
        }


def get_polyline_yrange(points: "npt.NDArray[np.float64]", xlow: float, xhigh: float) -> tuple[float, float] | None:
    """Return the lowest and the highest y of a line between two x positions, or None if the line has no point there.

    The points are in the fractions of the axes. A segment that crosses a side of the range counts at that side, thus
    a line with few points under a legend still counts. The part of the line outside the axes does not count.
    """
    x, y = points[:, 0], points[:, 1]
    candidates = [y[(x >= xlow) & (x <= xhigh)]]
    if len(x) > 1:
        x0, x1, y0, y1 = x[:-1], x[1:], y[:-1], y[1:]
        for edge in (xlow, xhigh):
            crosses = (x0 - edge) * (x1 - edge) < 0.0
            candidates.append(
                y0[crosses] + (edge - x0[crosses]) * (y1[crosses] - y0[crosses]) / (x1[crosses] - x0[crosses])
            )
    yvalues = np.concatenate(candidates)
    visible = yvalues[np.isfinite(yvalues) & (yvalues >= 0.0) & (yvalues <= 1.0)]
    return (float(visible.min()), float(visible.max())) if visible.size else None


def get_data_fraction_range(ax: mplax.Axes, xlow: float, xhigh: float) -> tuple[float, float] | None:
    """Return the lowest and the highest y of the data of the axes between two x positions, or None for no data.

    The positions and the result are fractions of the axes. A line, a bar, a filled area, and a scatter point count.
    An artist with a position in the fractions of the axes on one axis does not count. For example, axvline covers
    each height, and the span of a Shift-drag covers each x.
    """
    toaxes = ax.transAxes.inverted()
    scatterpoints: list[npt.NDArray[np.float64]] = []

    def follows_data(artist: mplartist.Artist) -> bool:
        return artist.get_visible() and all(artist.get_transform().contains_branch_seperately(ax.transData))

    polylines = [
        toaxes.transform(line.get_transform().transform(line.get_xydata())) for line in ax.lines if follows_data(line)
    ]
    polylines.extend(
        toaxes.transform(patch.get_transform().transform(patch.get_path().vertices))
        for patch in ax.patches
        if follows_data(patch)
    )
    for collection in ax.collections:
        if isinstance(collection, mplcollections.QuadMesh):
            continue
        if isinstance(collection, mplcollections.PathCollection):
            # the offsets of a scatter hold the data transform, and the transform of the collection is the identity
            offsets = np.asarray(collection.get_offsets(), dtype=np.float64)
            offsettransform = collection.get_offset_transform()
            if (
                collection.get_visible()
                and offsets.size
                and all(offsettransform.contains_branch_seperately(ax.transData))
            ):
                scatterpoints.append(toaxes.transform(offsettransform.transform(offsets)))
            continue
        if not follows_data(collection):
            continue
        polylines.extend(
            toaxes.transform(collection.get_transform().transform(path.vertices)) for path in collection.get_paths()
        )

    ranges = [get_polyline_yrange(points, xlow, xhigh) for points in polylines if len(points)]
    for points in scatterpoints:
        inside = points[(points[:, 0] >= xlow) & (points[:, 0] <= xhigh)]
        ranges.append(get_polyline_yrange(inside, -math.inf, math.inf) if len(inside) else None)
    found = [yrange for yrange in ranges if yrange is not None]
    return (min(low for low, _ in found), max(high for _, high in found)) if found else None


def get_legend_frame(legend: "mpllegend.Legend", renderer: "RendererBase") -> "mpltransforms.Bbox":
    """Return the box of a legend in the fractions of its axes."""
    assert legend.axes is not None
    return legend.get_window_extent(renderer).transformed(legend.axes.transAxes.inverted())


def make_room_for_legend(
    legend: "mpllegend.Legend",
    renderer: "RendererBase",
    *,
    isbest: bool,
    keeptop: bool,
    keepbottom: bool,
    userylimits: tuple[float | None, float | None],
) -> None:
    """Move the top or the bottom of the y axis, thus the legend does not cover the data.

    A legend in the upper half of the axes moves the top, and a legend in the lower half moves the bottom. The
    change scales the distances of the data from the other limit, in the scale of the axis, thus it also suits a log
    axis and an inverted axis. The data then keeps a gap of LEGEND_GAP_FONTSIZES from the legend. A legend at "best"
    moves to the upper corner that needs less room, because matplotlib found no place clear of the data. A limit
    that equals a value of userylimits stays. The value decides, because -ymin is at the top of an inverted axis.
    """
    ax = legend.axes
    if ax is None or ax.get_legend() is not legend or not legend.get_visible():
        return
    # the locator of a frame of make_frame_figure sets its position at the draw of the axes, which comes later
    if (locator := ax.get_axes_locator()) is not None:
        ax.apply_aspect(locator(ax, renderer))
    if ax.bbox.height <= 0.0:
        return
    fig = ax.get_figure(root=True)
    if fig is None:
        return
    # a point is 1/72 inch
    gap = LEGEND_GAP_FONTSIZES * legend.prop.get_size_in_points() / 72.0 * fig.dpi / ax.bbox.height
    # a move puts the data at the gap. Without a tolerance, a rounding error there looks like a new overlap
    overlapgap = gap - 1e-6

    def get_overlap() -> "tuple[mpltransforms.Bbox, tuple[float, float] | None]":
        frame = get_legend_frame(legend, renderer)
        yrange = get_data_fraction_range(ax, frame.x0, frame.x1)
        overlaps = yrange is not None and yrange[1] > frame.y0 - overlapgap and yrange[0] < frame.y1 + overlapgap
        return frame, yrange if overlaps else None

    frame, yrange = get_overlap()
    if yrange is None:
        return
    bottom, top = ax.get_ylim()
    keeptop = keeptop or top in userylimits
    keepbottom = keepbottom or bottom in userylimits
    if isbest and not keeptop:
        corners: tuple[t.Literal["upper right", "upper left"], ...] = ("upper right", "upper left")

        def get_corner_height(corner: t.Literal["upper right", "upper left"]) -> float:
            # the highest data under an upper corner sets the room that the corner needs
            legend.set_loc(corner)
            cornerframe = get_legend_frame(legend, renderer)
            cornerrange = get_data_fraction_range(ax, cornerframe.x0, cornerframe.x1)
            return cornerrange[1] if cornerrange is not None else -math.inf

        legend.set_loc(min(corners, key=get_corner_height))
        frame, yrange = get_overlap()
        if yrange is None:
            return

    scale = ax.yaxis.get_transform()
    if (bottom, top) != ax.yaxis.limit_range_for_scale(bottom, top):
        # the scale cannot show a limit, e.g. zero on a log axis, thus the fractions of the data mean nothing
        return
    scaledbottom, scaledtop = scale.transform(np.array([[bottom], [top]], dtype=np.float64))[:, 0]
    scaledheight = scaledtop - scaledbottom
    if (frame.y0 + frame.y1) / 2.0 >= 0.5:
        clearheight = frame.y0 - gap
        if keeptop or clearheight <= 0.1:
            return
        newscaledtop = scaledbottom + scaledheight * yrange[1] / clearheight
        ax.set_ylim(top=float(scale.inverted().transform(np.array([[newscaledtop]]))[0, 0]), auto=None)
    else:
        clearbottom = frame.y1 + gap
        if keepbottom or clearbottom >= 0.9:
            return
        lowest = scaledbottom + scaledheight * yrange[0]
        newscaledbottom = (lowest - clearbottom * scaledtop) / (1.0 - clearbottom)
        ax.set_ylim(bottom=float(scale.inverted().transform(np.array([[newscaledbottom]]))[0, 0]), auto=None)


def get_legend_entries_in_draw_order(
    ax: mplax.Axes, handler_map: "dict[t.Any, mpllegendhandler.HandlerBase] | None" = None
) -> "tuple[list[mplartist.Artist], list[str]]":
    """Return the legend handles and labels of the axes in the order that the axes received them.

    Matplotlib lists the lines first, then the scatter points, then the error bars. Thus a reference
    series with markers moves below each model line, and the legend shows a different order from the
    command line.
    """
    handles, labels = ax.get_legend_handles_labels(handler_map)
    children = ax.get_children()

    def get_draw_index(entry: "tuple[mplartist.Artist, str]") -> int:
        handle = entry[0]
        # the axes holds the parts of a container in place of the container, e.g. the markers of an error bar
        artist = handle.get_children()[0] if isinstance(handle, mplcontainer.Container) else handle
        return children.index(artist)

    entries = sorted(zip(handles, labels, strict=True), key=get_draw_index)
    return [handle for handle, _ in entries], [label for _, label in entries]


def get_unused_colors(
    palette: Sequence["mplt.ColorType"], seriescolors: Sequence[str | None]
) -> list["mplt.ColorType"]:
    """Return the colours of palette that no series in seriescolors was given.

    A series that takes its colour from the palette, e.g. an extra direction bin, then does not
    repeat the colour of another series. Colours are compared by value, so "C0" matches "#1f77b4".
    """
    assignedcolors = get_assigned_colors(seriescolors)

    # a palette can hold one colour twice, e.g. a tab10 colour and the rounded glasbey copy of it, and
    # handing the same colour to two series is the thing this function exists to prevent
    unused: list[mplt.ColorType] = []
    seen: set[str] = set()
    for color in palette:
        hexcolor = mplcolors.to_hex(color)
        if hexcolor not in assignedcolors and hexcolor not in seen:
            seen.add(hexcolor)
            unused.append(color)

    return unused


def set_prop_cycle_unusedcolors(axes: Iterable[mplax.Axes], seriescolors: Sequence[str | None]) -> None:
    """Remove the colours of seriescolors from the colour cycle of each axis."""
    colors = get_unused_colors(plt.rcParams["axes.prop_cycle"].by_key()["color"], seriescolors)
    if colors:
        for axis in axes:
            axis.set_prop_cycle(color=colors)


@cache
def read_mpl_style() -> dict[str, t.Any]:
    """Read the bundled matplotlibrc one time and return its settings."""
    rcparams = mpl.rc_params_from_file(get_path("artistools_dir") / "matplotlibrc", use_default_template=False)
    return dict(rcparams.items())


def set_mpl_style() -> None:
    """Apply the bundled artistools matplotlibrc style.

    make_frame_figure and get_series_colors call this, thus every figure draws the same fonts and
    ticks whether or not its command asks. The application runs on each call, thus the style comes
    back after other code changes rcParams. Only the parse of the file is cached.
    """
    plt.style.use(read_mpl_style())


def add_cax_for_fixed_frames(fig: mplfig.Figure, *, horizontal: bool) -> mplax.Axes:
    """Grow the figure and return a new axes that holds a colorbar beside the fixed frames.

    fig.colorbar(ax=...) takes space from an axes, and a Divider gives that space back at draw
    time, thus the colorbar would lie on the frame. This grows the page for the colorbar instead.
    save_figure crops the part of the new margin that the colorbar does not fill.
    """
    frames = [axis for axis in fig.axes if axis.get_axes_locator() is not None]
    if horizontal:
        fig.set_figheight(fig.get_figheight() + 1.0)
    else:
        fig.set_figwidth(fig.get_figwidth() + 1.0)
    fig.canvas.draw()
    figwidth, figheight = fig.get_size_inches()
    x0 = min(axis.get_position().x0 for axis in frames)
    x1 = max(axis.get_position().x1 for axis in frames)
    y0 = min(axis.get_position().y0 for axis in frames)
    y1 = max(axis.get_position().y1 for axis in frames)
    if horizontal:
        return fig.add_axes((x0, y1 + 0.15 / figheight, x1 - x0, 0.18 / figheight))
    return fig.add_axes((x1 + 0.15 / figwidth, y0, 0.18 / figwidth, y1 - y0))


# the height of the residual panel as a part of the height of the main frame
RESIDUALROWHEIGHT: t.Final[float] = 0.35


def make_frame_figure_with_residuals(
    args: argparse.Namespace,
    aspect: float = FRAMEHEIGHT_INCHES / FRAMEWIDTH_INCHES,
    *,
    fig: mplfig.Figure | None = None,
) -> tuple[mplfig.Figure, mplax.Axes, mplax.Axes]:
    """Return a figure with a main frame and a residual panel below it, and the two axes."""
    fig, axesgrid = make_frame_figure(
        args, rows=2, aspect=aspect, sharex=True, rowheights=(1.0, RESIDUALROWHEIGHT), fig=fig
    )
    return fig, axesgrid[0, 0], axesgrid[1, 0]


class ResidualSeries(t.NamedTuple):
    """One drawn series of a main frame that a residual panel compares, in the units of that frame."""

    label: str
    x: "npt.NDArray[np.float64]"
    y: "npt.NDArray[np.float64]"
    color: "mplt.ColorType | None"
    line: mpllines.Line2D | None = None
    yerr: "npt.NDArray[np.float64] | None" = None
    errorbar_kwargs: dict[str, t.Any] | None = None
    unbounded: "npt.NDArray[np.bool_] | None" = None


def add_residual_series(
    residualseries: list[ResidualSeries] | None,
    label: str,
    line: mpllines.Line2D,
    x: "npt.ArrayLike",
    y: "npt.ArrayLike",
) -> None:
    """Add a drawn line and its points to the series of a residual panel. A residualseries of None shows no panel."""
    if residualseries is not None:
        residualseries.append(
            ResidualSeries(
                label, np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), line.get_color(), line=line
            )
        )


def get_residuals(
    reference: ResidualSeries, model: ResidualSeries, xmin: float, xmax: float
) -> "tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64], npt.NDArray[np.float64]]":
    """Return the model points that count, their residuals, and the reference values.

    Interpolate the reference linearly at each model point. A point counts inside the panel and the reference range.
    A reference value of NaN keeps a gap in the residual panel.
    A reference with one point accepts only model points at the same x value.
    """
    # Keep non-finite reference values as gaps instead of interpolating across them.
    hasx = np.isfinite(reference.x)
    referencex = reference.x[hasx]
    referencey = np.where(np.isfinite(reference.y[hasx]), reference.y[hasx], np.nan)
    if not (np.diff(referencex) >= 0.0).all():
        order = np.argsort(referencex)
        referencex, referencey = referencex[order], referencey[order]
    if referencex.size == 0:
        return np.zeros(model.x.size, dtype=bool), np.array([]), np.array([])

    inrange = np.isfinite(model.x) & (model.x >= max(xmin, referencex[0])) & (model.x <= min(xmax, referencex[-1]))
    modely = np.where(np.isfinite(model.y[inrange]), model.y[inrange], np.nan)
    yreference = np.interp(model.x[inrange], referencex, referencey)
    return inrange, modely - yreference, yreference


def draw_residual_series(
    axis: mplax.Axes,
    model: ResidualSeries,
    inrange: "npt.NDArray[np.bool_]",
    yvalues: "npt.NDArray[np.float64]",
    yreference: "npt.NDArray[np.float64]",
    *,
    ratio: bool,
) -> None:
    """Draw the residual points with the line properties and error bars of the main frame."""
    xvalues = model.x[inrange]
    (line,) = axis.plot(xvalues, yvalues, color=model.color, linewidth=0.8)
    if model.line is not None:
        line.update_from(model.line)
        # The main frame has a different transform from the residual panel.
        line.set_transform(axis.transData)
        line.set_clip_path(axis.patch)
        line.set_clip_box(axis.bbox)

    if model.yerr is not None:
        yerr = model.yerr[:, inrange]
        if ratio:
            denominator = np.abs(yreference)
            yerr = np.divide(yerr, denominator, out=np.full_like(yerr, np.nan), where=denominator != 0.0)
            # Division by a negative reference value exchanges the lower and upper errors.
            yerr = np.where(yreference < 0.0, yerr[::-1], yerr)
        errorbar_kwargs = model.errorbar_kwargs or {"color": model.color}
        axis.errorbar(xvalues, yvalues, yerr=yerr, fmt="none", **errorbar_kwargs)
        if model.unbounded is not None and (unbounded := model.unbounded[inrange]).any():
            limitbars = axis.errorbar(
                xvalues[unbounded],
                yvalues[unbounded],
                yerr=np.zeros(int(unbounded.sum())),
                lolims=True,
                fmt="none",
                color=model.color,
                alpha=line.get_alpha(),
            )
            # The magnitude axis takes its inverse direction after the residual panel is complete.
            caretdown = t.cast("t.Literal[11]", mplmarkers.CARETDOWNBASE)
            for capline in limitbars.lines[1]:
                capline.set_marker(caretdown)


def plot_residual_panel(
    axis: mplax.Axes,
    series: Sequence[ResidualSeries],
    xmin: float,
    xmax: float,
    *,
    baselineindex: int = 0,
    selectedindices: Sequence[int] | None = None,
    ismagnitude: bool = False,
    residualtype: str = "absolute",
    plottedpoints: list[pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """Draw the selected residual type and return the statistics.

    plottedpoints takes the drawn points of each residual curve, with the columns model, reference, x, and residual.

    An empty selection or None includes all series except the baseline.
    The relative and relativelog types draw series / baseline on a linear or logarithmic y axis.
    Magnitude panels always draw differences because magnitude ratios depend on the zero point.
    Statistics use series minus baseline for every type.
    The table gives the number of points and the root mean square (RMS) of each residual.
    It also gives the ratio of the RMS to the mean baseline value, which has no meaning for a magnitude.
    """
    if residualtype not in {"absolute", "relative", "relativelog"}:
        exit_with_error(
            f"Unknown residual type: {residualtype}", "Give absolute, relative, or relativelog with --residualtype"
        )
    if ismagnitude:
        residualtype = "absolute"
    ratio = residualtype != "absolute"
    if len(series) < 2:
        exit_with_error("--residual needs at least two series in the plot", "Give at least two series")
    if not 0 <= baselineindex < len(series):
        exit_with_error(
            f"--residualbaselineseries index {baselineindex} is outside the range of {len(series)} series",
            f"Give an index from 0 to {len(series) - 1}",
        )
    if selectedindices is not None:
        for index in selectedindices:
            if not 0 <= index < len(series):
                exit_with_error(
                    f"--residual index {index} is outside the range of {len(series)} series",
                    f"Give an index from 0 to {len(series) - 1}",
                )
    reference = series[baselineindex]

    rows: list[dict[str, str | int | float | None]] = []
    for seriesindex, model in enumerate(series):
        if seriesindex == baselineindex or (selectedindices and seriesindex not in selectedindices):
            continue
        inrange, residual, yreference = get_residuals(reference, model, xmin, xmax)
        hasvalue = np.isfinite(residual)
        if not hasvalue.any():
            print_warning(f"The residual panel has no point for '{plain_label(model.label)}'")
            continue

        npoints = int(hasvalue.sum())
        rms = float(np.sqrt(np.mean(residual[hasvalue] ** 2)))
        yreference_mean = float(np.mean(np.abs(yreference[hasvalue])))
        rms_relative = rms / yreference_mean if not ismagnitude and yreference_mean > 0.0 else None
        rows.append({
            "model": model.label,
            "reference": reference.label,
            "npoints": npoints,
            "rms": rms,
            "rms_relative": rms_relative,
        })

        yvalues = residual
        if ratio:
            # A baseline value of zero gives a gap.
            yvalues = np.divide(
                model.y[inrange], yreference, out=np.full_like(residual, np.nan), where=yreference != 0.0
            )
            yvalues = np.where(np.isfinite(yvalues), yvalues, np.nan)
            if residualtype == "relativelog":
                yvalues = np.where(yvalues > 0.0, yvalues, np.nan)
        draw_residual_series(axis, model, inrange, yvalues, yreference, ratio=ratio)
        if plottedpoints is not None:
            plottedpoints.append(
                pl.DataFrame(
                    {
                        "model": model.label,
                        "reference": reference.label,
                        "x": np.asarray(model.x[inrange], dtype=np.float64),
                        "residual": np.asarray(yvalues, dtype=np.float64),
                    },
                    schema={"model": pl.String, "reference": pl.String, "x": pl.Float64, "residual": pl.Float64},
                )
            )

        strrelative = "" if rms_relative is None else f" ({rms_relative:.1%} of the mean reference value)"
        print_detail(
            f"Residual of '{plain_label(model.label)}' against '{plain_label(reference.label)}': "
            f"{npoints} points, RMS {rms:.3g}{strrelative}"
        )

    axis.axhline(1.0 if ratio else 0.0, color="black", linewidth=0.8, zorder=0)
    axis.set_yscale("log" if residualtype == "relativelog" else "linear")
    if residualtype == "relativelog":
        prune_log_ticks(axis.yaxis)
    return pl.DataFrame(
        rows,
        schema={
            "model": pl.String,
            "reference": pl.String,
            "npoints": pl.Int64,
            "rms": pl.Float64,
            "rms_relative": pl.Float64,
        },
    )


def draw_residual_panel(
    residualaxis: mplax.Axes | None,
    mainaxis: mplax.Axes,
    series: Sequence[ResidualSeries] | None,
    args: argparse.Namespace,
    *,
    ismagnitude: bool = False,
) -> dict[str, pl.DataFrame]:
    """Draw the selected residual type below the main frame, and return the tables for output_data.

    The table "_residuals" holds the statistics. The table "_residualcurves" holds the points of each residual curve
    in the x range of the main frame, see plot_residual_panel. Both tables are empty if the figure has no residual
    panel. The residual type sets the calculation and the y scale of the panel. Call the function after the main
    frame has its labels and its x range. The panel takes both.
    """
    if residualaxis is None or series is None:
        return {"_residuals": pl.DataFrame(), "_residualcurves": pl.DataFrame()}

    plottedpoints: list[pl.DataFrame] = []
    logscaley = bool(getattr(args, "logscaley", False))
    isratio = not ismagnitude and args.residualtype != "absolute"
    # the shared x axis otherwise takes a new range with the default margin of the residual axis
    residualaxis.set_xmargin(mainaxis.get_xmargin())
    xlim = mainaxis.get_xlim()
    dfresidualstats = plot_residual_panel(
        residualaxis,
        series,
        min(xlim),
        max(xlim),
        baselineindex=args.residualbaselineseries,
        selectedindices=args.residuals,
        ismagnitude=ismagnitude,
        residualtype=args.residualtype,
        plottedpoints=plottedpoints,
    )
    set_axis_properties(residualaxis, args, setyaxis=False)
    if logscaley:
        prune_log_ticks(mainaxis.yaxis)

    if isratio:
        residualaxis.set_ylabel("series / baseline")
    else:
        mainformatter = mainaxis.yaxis.get_major_formatter()
        mainylabel = (
            mainformatter.labeltemplate if isinstance(mainformatter, ExponentLabelFormatter) else mainaxis.get_ylabel()
        )
        # the residual has the units of the main frame, which the label of that frame gives in brackets
        strunits = f"\n{mainylabel[mainylabel.rfind('[') :]}" if "[" in mainylabel else ""
        residualaxis.set_ylabel(rf"series $-$ baseline{strunits}")
        set_exponent_label(residualaxis)
    residualymax = log_axis_limit(
        getattr(args, "residualymax", None), logscale=residualaxis.get_yscale() == "log", argname="-residualymax"
    )
    if residualymax is not None:
        residualaxis.set_ylim(top=residualymax)
    if ismagnitude and not isratio:
        # a model that is fainter than the reference then lies below zero, as it lies below in the main frame
        invert_magnitude_yaxis(residualaxis)

    if mainaxis.get_xlabel():
        residualaxis.set_xlabel(mainaxis.get_xlabel())
        mainaxis.set_xlabel("")
    if getattr(args, "hidexticklabels", False):
        residualaxis.tick_params(axis="x", which="both", labelbottom=False)
    if getattr(args, "hideyticklabels", False):
        residualaxis.tick_params(axis="y", which="both", labelleft=False)
        residualaxis.set_ylabel("")

    return {
        "_residuals": dfresidualstats,
        "_residualcurves": pl.concat(plottedpoints) if plottedpoints else pl.DataFrame(),
    }


def get_axes_title_top(axis: mplax.Axes, renderer: t.Any) -> float:
    """Return the top of the title of the axes in pixels, at the place where the next draw puts it.

    The draw moves a title that overlaps the offset text of the y axis, e.g. "1e-5", above that text. This function
    applies the same rule of matplotlib to the offset text of the tick formatter, and it needs no draw.
    """
    titlebox = axis.title.get_window_extent(renderer)
    formatter = axis.yaxis.get_major_formatter()
    formatter.set_locs([float(loc) for loc in axis.yaxis.get_majorticklocs()])
    offsettext = axis.yaxis.offsetText
    if not (offsettext.get_visible() and (offset := formatter.get_offset())):
        return titlebox.y1
    offsettext.set_text(offset)
    offsetx, _ = offsettext.get_position()
    offsettext.set_position((offsetx, axis.bbox.ymax + axis.yaxis.OFFSETTEXTPAD * axis.figure.dpi / 72))
    offsetbox = offsettext.get_window_extent(renderer)
    if offsetbox.intersection(offsetbox, titlebox) is None:
        return titlebox.y1
    # the two steps of Axes._update_title_position, which put the bottom of the title near the top of the text
    titlex, _ = axis.title.get_position()
    top = offsetbox.y1
    for step in range(2):
        if titlebox.y0 >= top:
            break
        bottom = top if step == 0 else 2 * top - titlebox.y0
        axis.title.set_position((titlex, axis.transAxes.inverted().transform((0.0, bottom))[1]))
        titlebox = axis.title.get_window_extent(renderer)
    return titlebox.y1


# the background and the foreground of a figure with --darkmode
DARKMODE_COLOURS: t.Final = ("black", "white")

# a grey darker than this luminance is hard to see on a dark background, thus Dark Mode makes it light, e.g. the grey
# of 0.3 of the Planck mean of plotopacity
DARK_GREY_LIMIT: t.Final = 0.5

# the formats that keep the transparent background of a figure with --darkmode. A raster file, e.g. a PNG image of a
# gif, has a black background, because many image viewers show a transparent area as white
TRANSPARENT_DARKMODE_FORMATS: t.Final = frozenset({"pdf", "svg", "svgz"})


def get_light_grey(colour: "mplt.ColorType", foreground: str) -> tuple[float, float, float, float] | None:
    """Return the colour of Dark Mode in place of a dark grey, or None for a different colour.

    Black takes the foreground colour, and a lighter grey goes nearer to the mid grey. Thus two greys stay apart.
    """
    red, green, blue, alpha = mplcolors.to_rgba(colour)
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    if alpha == 0.0 or max(red, green, blue) - min(red, green, blue) >= 0.1 or luminance >= DARK_GREY_LIMIT:
        return None
    fraction = luminance / DARK_GREY_LIMIT
    lightred, lightgreen, lightblue = (
        part * (1.0 - fraction) + DARK_GREY_LIMIT * fraction for part in mplcolors.to_rgb(foreground)
    )
    return lightred, lightgreen, lightblue, alpha


def apply_dark_colours(fig: mplfig.Figure, background: str, foreground: str) -> None:
    """Give a figure the colours of Dark Mode.

    The backgrounds of the figure, the axes, and the legends take the background colour. The frames and the ticks take
    the foreground colour. A black item takes the foreground colour, and a dark grey item takes a light grey, because
    neither shows on the dark background:

    - a line, or the edge or the face of its markers;
    - a text;
    - the edge or the face of a patch;
    - the edge or the face of a collection of one colour.

    The other colours stay, e.g. the colours of the series and of an image. A dark colour of a series, e.g. the dark
    red of sulphur, is not grey, thus it stays.
    """

    def get_one_light_grey(
        colours: "mplt.ColorType | Sequence[mplt.ColorType]",
    ) -> tuple[float, float, float, float] | None:
        rgbas = mplcolors.to_rgba_array(colours)
        return get_light_grey(tuple(rgbas[0]), foreground) if len(rgbas) == 1 else None

    backgrounds: list[mplartist.Artist] = [fig.patch]
    for axis in fig.axes:
        backgrounds.append(axis.patch)
        for spine in axis.spines.values():
            spine.set_edgecolor(foreground)
        axis.tick_params(which="both", colors=foreground)
        if (legend := axis.get_legend()) is not None:
            backgrounds.append(legend.get_frame())
    backgroundids = {id(artist) for artist in backgrounds}
    for artist in backgrounds:
        if isinstance(artist, Patch):
            artist.set_facecolor(background)

    # one walk of the tree of artists, because a figure with many subplots holds many artists
    for artist in fig.findobj():
        if isinstance(artist, Text):
            if (newcolour := get_light_grey(artist.get_color(), foreground)) is not None:
                artist.set_color(newcolour)
        elif isinstance(artist, mpllines.Line2D):
            # a marker can have an edge or a face of its own colour, e.g. the black edge of a hollow marker
            markeredgecolour, markerfacecolour = artist.get_markeredgecolor(), artist.get_markerfacecolor()
            if (newcolour := get_light_grey(artist.get_color(), foreground)) is not None:
                artist.set_color(newcolour)
            if (newcolour := get_light_grey(markeredgecolour, foreground)) is not None:
                artist.set_markeredgecolor(newcolour)
            if (newcolour := get_light_grey(markerfacecolour, foreground)) is not None:
                artist.set_markerfacecolor(newcolour)
        elif isinstance(artist, Patch):
            if (newcolour := get_light_grey(artist.get_edgecolor(), foreground)) is not None:
                artist.set_edgecolor(newcolour)
            if (
                id(artist) not in backgroundids
                and (newcolour := get_light_grey(artist.get_facecolor(), foreground)) is not None
            ):
                artist.set_facecolor(newcolour)
        # a collection of one colour is e.g. the lines of the error bars. A colour map gives many colours, thus its
        # collection stays
        elif isinstance(artist, Collection):
            if (newcolour := get_one_light_grey(artist.get_edgecolor())) is not None:
                artist.set_edgecolor(newcolour)
            if (newcolour := get_one_light_grey(artist.get_facecolor())) is not None:
                artist.set_facecolor(newcolour)


def apply_darkmode(fig: mplfig.Figure, fileformat: str) -> bool:
    """Give the figure the colours of --darkmode, and return True if a file of this format has no background."""
    apply_dark_colours(fig, *DARKMODE_COLOURS)
    transparent = fileformat in TRANSPARENT_DARKMODE_FORMATS
    if transparent:
        # a black legend box on a transparent figure hides the background of the slide
        for axis in fig.axes:
            if (legend := axis.get_legend()) is not None:
                legend.get_frame().set_facecolor("none")
    return transparent


def make_room_for_title(fig: mplfig.Figure) -> None:
    """Make the figure taller if a title goes past its top edge.

    A saved file takes the tight bounding box, thus a title of two lines fits in it. A window shows the full figure.
    The divider of make_frame_figure puts the frames at the bottom edge, thus the new height goes above them. The
    function predicts the place of each title with no draw, because a draw took 83 ms of a plot of 250 ms.
    """
    # the axes of a figure with no divider grow with the figure, and the title then stays outside
    if all(axis.get_axes_locator() is None for axis in fig.axes):
        return
    renderer = getattr(fig.canvas, "get_renderer", None)
    if renderer is None:
        return
    renderer = renderer()
    titletops = [text.get_window_extent(renderer).y1 for text in fig.texts]
    for axis in fig.axes:
        # the locator of a frame of make_frame_figure sets its position at the draw. Apply it before a measure
        if (locator := axis.get_axes_locator()) is not None:
            axis.apply_aspect(locator(axis, renderer))
        if axis.get_title():
            titletops.append(get_axes_title_top(axis, renderer))
    overflow = max(titletops, default=0.0) / fig.dpi - fig.get_figheight()
    if overflow > 0.0:
        # a gap of 0.05 inches keeps the tops of the letters whole. Without forward=True, a pyplot window keeps its
        # old size
        fig.set_size_inches(fig.get_figwidth(), fig.get_figheight() + overflow + 0.05, forward=True)


def get_frame_divider(fig: mplfig.Figure) -> "Divider | None":
    """Return the divider of make_frame_figure if it placed the frames of the figure, or None for a different figure.

    A figure can have a divider of make_axes_locatable, e.g. for a colour bar beside an image. The first horizontal
    size of such a divider is the size of its axes. The first size of make_frame_figure is the fixed left margin.
    """
    from mpl_toolkits.axes_grid1 import Divider
    from mpl_toolkits.axes_grid1 import Size

    # the locator of a frame of make_frame_figure is a partial of a method of the divider
    locatormethods = [getattr(axis.get_axes_locator(), "func", None) for axis in fig.axes]
    dividers = {
        id(divider): divider
        for method in locatormethods
        if isinstance(divider := getattr(method, "__self__", None), Divider)
    }
    if len(dividers) != 1:
        return None

    divider = next(iter(dividers.values()))
    return divider if isinstance(divider.get_horizontal()[0], Size.Fixed) else None


def make_room_at_sides(fig: mplfig.Figure, *, includetitles: bool = True) -> bool:
    """Make the figure wider if a y label or a title goes past its left or right edge. Return True for a change.

    A saved file takes the tight bounding box, thus a y label beside wide tick numbers, e.g. 100000, fits in it. A
    window shows the full figure, and it cut such a label. The left margin of the divider of make_frame_figure takes
    the room on the left, thus the frames keep their size. The new room on the right goes after the right margin. An
    axes that the divider does not place, e.g. a colour bar, moves with the frames and keeps its size.

    A viewer gives includetitles=False. A title can be wider than the frame, and its room does not change with
    --figwidthscale. The fit of the viewer then made the frame narrower at each plot, down to the minimum scale.

    Draw the figure before the call, because the draw puts each y label beside its tick numbers. Draw the figure again
    after a change. The function measures only the y labels and the titles. The tight bounding box of all the artists
    took 17 to 36 ms of a plot of 250 ms.
    """
    from mpl_toolkits.axes_grid1 import Size

    get_renderer = getattr(fig.canvas, "get_renderer", None)
    divider = get_frame_divider(fig)
    # the axes of a figure with no divider grow with the figure, and the text then stays outside
    if get_renderer is None or divider is None:
        return False

    renderer = get_renderer()
    texts = [axis.yaxis.label for axis in fig.axes]
    if includetitles:
        texts += [*fig.texts, *(axis.title for axis in fig.axes)]
    boxes = [text.get_window_extent(renderer) for text in texts if text.get_visible() and text.get_text()]
    if not boxes:
        return False

    # a gap of 0.05 inches keeps the edges of the letters whole
    gap = 0.05
    leftoverflow = -min(box.x0 for box in boxes) / fig.dpi
    rightoverflow = max(box.x1 for box in boxes) / fig.dpi - fig.get_figwidth()
    leftroom = leftoverflow + gap if leftoverflow > 0.0 else 0.0
    rightroom = rightoverflow + gap if rightoverflow > 0.0 else 0.0
    if leftroom <= 0.0 and rightroom <= 0.0:
        return False

    oldwidth = fig.get_figwidth()
    newwidth = oldwidth + leftroom + rightroom
    # add_cax_for_fixed_frames places its colour bar in parts of the figure width, and not with the divider
    unplaced = [(axis, axis.get_position()) for axis in fig.axes if axis.get_axes_locator() is None]
    horizontal = list(divider.get_horizontal())
    horizontal[0] = Size.Fixed(horizontal[0].fixed_size + leftroom)
    divider.set_horizontal(horizontal)
    # without forward=True, a pyplot window keeps its old size
    fig.set_size_inches(newwidth, fig.get_figheight(), forward=True)
    for axis, position in unplaced:
        axis.set_position((
            (position.x0 * oldwidth + leftroom) / newwidth,
            position.y0,
            position.width * oldwidth / newwidth,
            position.height,
        ))

    return True


def save_figure(
    fig: mplfig.Figure,
    outpath: "Path | str",
    *,
    args: argparse.Namespace | None = None,
    isframe: bool = False,
    **savefig_kwargs: t.Any,
) -> None:
    """Save the figure to outpath, report the path, and close the figure.

    A caller passes args, and the --show and --open flags of the command then apply. With --show, the
    figure opens in a window first, thus a resize there reaches the saved file. With --open, the
    saved file opens in its default application.

    isframe says that this figure is one part of a product that combine_frames makes, e.g. a frame of a
    gif. Such a figure does not open on its own, because the product opens in its place, and it takes no
    line of its own, because a merge takes the frames away and that line would name a file that went.
    --show still opens each figure, because the user asked to see them.

    A suffix of outpath that matplotlib can write sets the format, thus a format argument applies only to a path
    with no such suffix. A file named rf.png then holds PNG data, also when the caller gives format="pdf".

    With --darkmode, the figure has white text and frames. A PDF file or an SVG file has a transparent background,
    and a file in a different format has a black background.

    The function warns about each value that a line of the figure has outside the y range of its axes, see
    warn_hidden_values. Each plot command saves its figure with this function, thus each command gives this warning.
    """
    from pathlib import Path

    for axis in fig.axes:
        warn_hidden_values(axis)
    show = args is not None and getattr(args, "show", False)
    openfile = args is not None and not isframe and getattr(args, "open", False)

    suffix = Path(outpath).suffix.removeprefix(".").lower()
    if suffix in fig.canvas.get_supported_filetypes():
        savefig_kwargs.pop("format", None)
        fileformat = suffix
    else:
        fileformat = str(savefig_kwargs.get("format", plt.rcParams["savefig.format"])).lower()

    if args is not None and getattr(args, "darkmode", False):
        savefig_kwargs.setdefault("transparent", apply_darkmode(fig, fileformat))

    if show:
        # a window shows the figure with no crop, thus a title and a y label need room inside the figure
        make_room_for_title(fig)
        # A draw moves the axes of a figure with a layout engine, and the saved file then differs from the file of a
        # run with no --show. Thus only a figure of make_frame_figure gets the draw
        if get_frame_divider(fig) is not None:
            fig.draw_without_rendering()
            make_room_at_sides(fig)
        plt.show()

    # a crop moves no artist, thus a fixed frame keeps its size and a file that hides its x labels
    # keeps its width. The pad keeps a stroke on the boundary whole.
    savefig_kwargs.setdefault("bbox_inches", "tight")
    savefig_kwargs.setdefault("pad_inches", 0.02)

    fig.savefig(outpath, **savefig_kwargs)
    if not isframe:
        print_saved(outpath)
    plt.close(fig)

    if openfile:
        from artistools.misc import open_file

        open_file(outpath)


def set_plot_title(ax: mplax.Axes, title: str | None, args: argparse.Namespace) -> None:
    """Set the plot title, unless -notitle was given, placing it inside the axes for -inset_title."""
    # a command that defines neither flag still gets a title, thus a caller does not have to declare a
    # flag just to use this helper (set_axis_properties and set_legend default the same way)
    if getattr(args, "notitle", False) or not title:
        return

    if getattr(args, "inset_title", False):
        ax.annotate(
            title,
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(10, -10),
            textcoords="offset points",
            horizontalalignment="left",
            verticalalignment="top",
            fontsize="large",
        )
    else:
        ax.set_title(title)


def print_dirbin_summary(dirbin: int, definition: str, dfseries: "pl.DataFrame") -> None:
    """Print the direction bin, its definition, and the packet count when dfseries has a packetcount column."""
    print(f"  Direction {dirbin:4d}  {definition}", end="")
    if "packetcount" in dfseries.columns:
        npkts_selected = dfseries.select(pl.col("packetcount").sum()).item()
        print(f"\t({npkts_selected:.2e} packets)")
    else:
        print()


def label_dirbin_series(
    dirbin: int,
    dirbins: Sequence[int],
    dirbin_definitions: Mapping[int, str],
    linelabel: str | None,
    linelabel_is_custom: bool,
    plotkwargs: dict[str, t.Any],
) -> str | None:
    """Return the legend label of one direction bin series.

    The function also clears the --color entry of each bin after the first one. One --color entry serves
    the first bin, and the other bins take a colour each from the cycle. A bin
    that is not the spherical average names itself in the label, unless the user gave a label for that
    one bin.
    """
    if dirbin != dirbins[0]:
        plotkwargs["color"] = None

    if dirbin != -1 and (len(dirbins) > 1 or not linelabel_is_custom):
        # the caller gives a label for the series, thus a bin can name itself after it
        assert linelabel is not None
        return f"{linelabel} {dirbin_definitions[dirbin]}"

    return linelabel


def get_next_color(ax: mplax.Axes) -> str:
    """Take the next colour from the Axes property cycle, advancing it.

    Call this to keep colours consistent with the automatic ones, or to skip a colour that would otherwise
    be reused. matplotlib exposes no public accessor, hence the private attribute.
    """
    nextcolor: str = ax._get_lines.get_next_color()  # pyrefly: ignore[missing-attribute] # ruff:ignore[private-member-access] # pyright: ignore[reportAttributeAccessIssue]  # ty:ignore[missing-attribute]
    return nextcolor


class ExponentLabelFormatter(mplticker.ScalarFormatter):
    """Formatter to move the 'x10^x' offset text into the axis label."""

    labeltemplate: str

    def __init__(self, labeltemplate: str) -> None:
        """Store the axis label template, which must contain a placeholder for the exponent."""
        assert "{}" in labeltemplate
        self.labeltemplate = labeltemplate

        super().__init__(useOffset=False, useMathText=True)
        self.set_powerlimits((0, 0))  # always use scientific notation

    @t.override
    def get_offset(self) -> str:
        # the offset is moved into the axis label, so the axis offsetText must stay
        # empty, otherwise matplotlib >= 3.11 will use its bounding box when
        # positioning the title, leading to non-finite axes positions
        return ""

    def _set_formatted_label_text(self) -> None:
        stroffset = super().get_offset()
        if stroffset:
            stroffset = stroffset.replace(r"$\times", "$") + " "
        strnewlabel = self.labeltemplate.format(stroffset)
        # a dummy axis (used when a formatter is called standalone) has no label to set
        assert self.axis is not None
        if isinstance(self.axis, mplaxis.Axis):
            self.axis.set_label_text(strnewlabel)

    @t.override
    def set_locs(self, locs: t.Any) -> None:
        super().set_locs(locs)
        if self._format is not None:
            # ScalarFormatter otherwise drops the decimal point for integer-spaced ticks.
            self._format = self._format.replace("%1.0f", "%1.1f")
            self._set_formatted_label_text()

    @t.override
    def set_axis(self, axis: t.Any) -> None:
        super().set_axis(axis)
        self._set_formatted_label_text()


class PrunedLogLocator(mplticker.LogLocator):
    """Place the major ticks of a log axis, but leave out the ones against either end.

    Stacked subplots put the lowest label of one axes beside the highest label of the axes below, and the
    outer labels touch the title and the axis label of the figure. MaxNLocator takes a prune argument and
    LogLocator takes none, thus this drops the locations within a fraction of the axis length of each end.

    It prunes each time that matplotlib draws, thus the ticks follow the view. A FixedLocator of one
    view would keep those ticks through a zoom. save_figure shows the figure before it writes the
    file, thus a zoom in that window would reach the file with the wrong ticks.
    """

    def __init__(self, *args: t.Any, fraction: float = 0.04, minticks: int = 3, **kwargs: t.Any) -> None:
        """Take the margin as a fraction of the axis length, and the fewest ticks to leave."""
        super().__init__(*args, **kwargs)
        self.fraction = fraction
        self.minticks = minticks

    @t.override
    def tick_values(self, vmin: float, vmax: float) -> Sequence[float]:
        """Return the tick locations of the view, without the ones against either end."""
        ticks = super().tick_values(vmin, vmax)
        low, high = min(vmin, vmax), max(vmin, vmax)
        if low <= 0.0 or high <= low:
            return ticks

        loglow, loghigh = math.log10(low), math.log10(high)
        margin = self.fraction * (loghigh - loglow)
        inview = [loc for loc in ticks if loc > 0.0 and loglow <= math.log10(loc) <= loghigh]
        keep = [loc for loc in inview if loglow + margin < math.log10(loc) < loghigh - margin]

        # a log axis of many decades carries few major ticks, thus keep them all rather than leave too few
        return keep if self.minticks <= len(keep) < len(inview) else ticks


def print_series_summary(
    seriesname: str,
    parts: Sequence[str],
    warnings: Sequence[str] = (),
    *,
    fields: Mapping[str, t.Any] | None = None,
    summaryrows: list[dict[str, t.Any]] | None = None,
) -> None:
    """Print one line that summarises a drawn series, and print each warning about the series.

    An agent or a script reads the line, thus each plot command gives its summary in this one form. The caller makes
    the parts from fields. If summaryrows is a list, the function adds the series name and fields to it as one row of
    the table _summary of --print-data and --write-data. Thus the line and the table always agree.
    """
    print_detail(f"{plain_label(seriesname)}: {', '.join(parts)}")
    for warning in warnings:
        print_warning(f"{plain_label(seriesname)}: {warning}")
    if summaryrows is not None:
        summaryrows.append({"series": plain_label(seriesname), **(fields or {})})


def get_summary_table(summaryrows: Sequence[Mapping[str, t.Any]]) -> pl.DataFrame:
    """Return the table _summary, with one row for each drawn series and one column for each field.

    Two series can have different fields, e.g. only a light curve from packets has a noise. A field that a series does
    not have is null in its row.
    """
    return pl.DataFrame(summaryrows, infer_schema_length=None) if summaryrows else pl.DataFrame()


def warn_hidden_values(axis: mplax.Axes) -> None:
    """Print a warning for each line of the axes that has values outside the y range, which the figure does not show.

    Call the function after the plot sets the limits of the axes, e.g. with --ymin and --ymax. The function reads these
    limits. A log axis also hides each value of zero or below. The function reads only the lines that have a gid or a
    label, and the gid is the name of the series. A series with no legend entry, e.g. a direction bin of a colour bar,
    has a gid. A line with neither is a part of a different series, e.g. a repeated end point.
    """
    ylow, yhigh = sorted(axis.get_ylim())
    xlow, xhigh = sorted(axis.get_xlim())
    islog = axis.get_yscale() == "log"
    for line in axis.get_lines():
        label = line.get_gid() or str(line.get_label())
        if not label or label.startswith("_"):
            continue
        xvalues = np.asarray(line.get_xdata(), dtype=np.float64)
        yvalues = np.asarray(line.get_ydata(), dtype=np.float64)
        # an axhline gives x in the coordinates of the axes, 0 to 1, and it crosses each x range of the data
        xisdata, _ = line.get_transform().contains_branch_seperately(axis.transData)
        isinxrange = (xvalues >= xlow) & (xvalues <= xhigh) if xisdata else np.ones(len(xvalues), dtype=bool)
        yvalues = yvalues[isinxrange & np.isfinite(yvalues)]
        hidden = [
            f"{kind}: {count}"
            for count, kind in (
                (int((yvalues > yhigh).sum()), f"values above the top of the axis ({yhigh:.4g})"),
                (
                    int(((yvalues < ylow) & ((yvalues > 0.0) | (not islog))).sum()),
                    f"values below the bottom of the axis ({ylow:.4g})",
                ),
                (int((yvalues <= 0.0).sum()) if islog else 0, "values of zero or below on the log axis"),
            )
            if count > 0
        ]
        if hidden:
            print_warning(f"The figure does not show these values of '{plain_label(label)}': {'; '.join(hidden)}")


def plain_label(label: str) -> str:
    r"""Return a plot label as plain text, for a log line that a terminal shows.

    A label carries LaTeX for the figure, e.g. "$\\pm$" and "T$_{\\rm e}$". A terminal shows those marks as they
    are, thus the function replaces each mark with plain text.
    """
    # a terminal of any encoding shows these, thus the plain form stays in ASCII
    replacements = {r"$\pm$": "+/-", r"$\times$": "x", r"\odot": "sun", "$": "", "{": "", "}": ""}
    for latex, plain in replacements.items():
        label = label.replace(latex, plain)

    return re.sub(r"\\(?:mathrm|rm)\s*", "", label)


# the height of the label of a power of ten in units of its font size. The label of 10^-15 is 1.13 high
LOG_LABEL_HEIGHT_FONTSIZES: t.Final = 1.15


class FittedLogFormatter(mplticker.LogFormatterSciNotation):
    """Label each power of ten of a log y axis. If these labels do not fit, label only each n-th power.

    The ticks stay at each power of ten, and only the labels leave out some powers. The labels of many decades in a
    short frame overlapped, e.g. in plotopacity and plotnltepops. An x axis keeps the label of each power of ten.
    """

    def __init__(self) -> None:
        """Start with a label at each power of ten."""
        super().__init__()
        self.labelstride = 1

    @t.override
    def set_locs(self, locs: t.Any | None = None) -> None:
        """Find the step between the labelled powers of ten, from the height of one decade and of a label."""
        super().set_locs(locs)
        self.labelstride = 1
        if not isinstance(self.axis, mplaxis.YAxis) or (fig := self.axis.get_figure(root=True)) is None:
            return
        low, high = sorted(self.axis.get_view_interval())
        if low <= 0.0 or high <= low:
            return
        # a point is 1/72 inch
        decadepoints = self.axis.axes.bbox.height * 72.0 / fig.dpi / math.log10(high / low)
        fontpoints = self.axis.get_major_ticks(1)[0].label1.get_fontproperties().get_size_in_points()
        fittedstride = math.ceil(LOG_LABEL_HEIGHT_FONTSIZES * fontpoints / decadepoints)
        # a step above the count of the visible ticks can leave out each label, e.g. of a pruned axis of 3 ticks
        visiblecount = sum(low <= loc <= high for loc in (locs if locs is not None else ()))
        self.labelstride = max(1, min(fittedstride, visiblecount))

    @t.override
    def __call__(self, x: float, pos: int | None = None) -> str:
        """Return the label of a tick, or no text for a power of ten that the step leaves out."""
        if self.labelstride > 1 and x > 0.0:
            exponent = math.log10(x)
            if math.isclose(exponent, round(exponent)) and round(exponent) % self.labelstride:
                return ""
        return super().__call__(x, pos)


def set_log_ticks_every_decade(axis: mplaxis.Axis, *, prune: bool = False) -> None:
    """Give a log axis a major tick at each power of ten, and a minor tick at 2 to 9 of each decade.

    The default LogLocator counts the decades that fit the axis length. A short frame then has a tick at
    every second decade, and the minor locator gives no ticks at all. FittedLogFormatter labels the
    powers of ten that fit. A range below one decade can hold no power of ten, thus the minor formatter
    then labels the minor ticks. prune=True leaves out the major ticks against either end, for a stacked subplot.
    """
    if axis.get_scale() != "log":
        return

    axis.set_major_locator(PrunedLogLocator(numticks=999) if prune else mplticker.LogLocator(numticks=999))
    # a formatter of the caller stays, e.g. the ExponentLabelFormatter of set_exponent_label
    if isinstance(axis.get_major_formatter(), mplticker.LogFormatter):
        axis.set_major_formatter(FittedLogFormatter())
    axis.set_minor_locator(mplticker.LogLocator(subs=tuple(range(2, 10)), numticks=999))
    axis.set_minor_formatter(mplticker.LogFormatterSciNotation(labelOnlyBase=False, minor_thresholds=(1.0, 0.4)))


def prune_log_ticks(axis: mplaxis.Axis) -> None:
    """Give a log axis a tick at each decade and the minor ticks, but leave out the ticks against either end."""
    set_log_ticks_every_decade(axis, prune=True)


def set_exponent_label(axis: mplax.Axes) -> None:
    """Move the power-of-ten offset of the y axis into the axis label, when the label has a place for it.

    The label carries a "{}" placeholder that ExponentLabelFormatter fills. A label without one keeps the
    offset text that matplotlib draws above the axis.
    """
    if "{}" not in axis.get_ylabel():
        return

    axis.yaxis.set_major_formatter(ExponentLabelFormatter(axis.get_ylabel()))
    axis.yaxis.set_major_locator(
        mplticker.MaxNLocator(nbins="auto", steps=[1, 2, 4, 5, 8, 10], integer=True, prune="both")
    )
    axis.yaxis.set_minor_locator(mplticker.AutoMinorLocator())


def iter_axes(ax: AxesTree) -> list[mplax.Axes]:
    """Return a flat list of the axes, whether the figure has a single axes or a grid of them.

    Iterating a 2D array of axes yields its rows, so the rows are flattened rather than returned as they are.
    """
    if isinstance(ax, mplax.Axes):
        return [ax]

    return [axis for item in ax for axis in iter_axes(item)]


def log_axis_limit(limit: float | None, *, logscale: bool, argname: str) -> float | None:
    """Return a plot range limit, or None when a log axis cannot show it.

    matplotlib ignores a non-positive limit on a log scale, but warns in terms of neither the axis nor the
    argument that asked for it.
    """
    if limit is not None and logscale and limit <= 0.0:
        print_warning(f"Ignoring {get_standard_flag(argname)} {limit}, which a log axis cannot show")
        return None

    return limit


def set_axis_properties(
    ax: AxesTree,
    args: argparse.Namespace,
    xlimits: tuple[float | None, float | None, str] | None = None,
    *,
    setyaxis: bool = True,
) -> AxesTree:
    """Apply the standard tick, minor tick, and font size settings to one or more axes.

    A command whose x range has its own argument name, e.g. the --timemin/--timemax of the light curve
    commands, passes it as xlimits=(min, max, "--timemin") rather than copying the values onto args.xmin:
    a copied value would also reach every other reader of args.xmin, and a warning about it would name an
    argument that the user did not give.

    setyaxis=False leaves the y scale and the y range alone, e.g. for a residual panel, which has its
    own y range.
    """
    # a Namespace membership test matches the name, thus a parser default of None reached tick_params
    # as labelsize=None, which is a silent no-op that left the rcParams size in place
    labelfontsize = getattr(args, "labelfontsize", None)

    if xlimits is None:
        xlimits = (getattr(args, "xmin", None), getattr(args, "xmax", None), "-xmin")

    logscalex = getattr(args, "logscalex", False)
    logscaley = setyaxis and getattr(args, "logscaley", False)
    ymin = log_axis_limit(getattr(args, "ymin", None), logscale=logscaley, argname="-ymin") if setyaxis else None
    ymax = log_axis_limit(getattr(args, "ymax", None), logscale=logscaley, argname="-ymax") if setyaxis else None
    xargname = xlimits[2]
    xmin = log_axis_limit(xlimits[0], logscale=logscalex, argname=xargname)
    xmax = log_axis_limit(xlimits[1], logscale=logscalex, argname=xargname.replace("min", "max"))

    axeslist = iter_axes(ax)
    for axis in axeslist:
        # the tick direction, the top and right ticks, the minor ticks and the default label size all
        # come from the artistools matplotlibrc, thus only a command that asks for a different label
        # size sets one here

        if labelfontsize is not None:
            axis.tick_params(axis="both", which="both", labelsize=labelfontsize)
            # a later set_xlabel or set_ylabel changes the text of the label and keeps its size
            axis.xaxis.label.set_fontsize(labelfontsize)
            axis.yaxis.label.set_fontsize(labelfontsize)

        # scale first: a limit turns autoscaling off, so setting one before the scale keeps the linear
        # padding on a log axis. A limit of None on both sides is left alone for the same reason
        if logscalex:
            axis.set_xscale("log")
        if logscaley:
            axis.set_yscale("log")
            # a limit of the linear axis can be zero, e.g. the bottom of plotspectra before set_auto_yscale chose the
            # scale. A log axis puts zero far below the data, thus the limit takes the lowest positive data value
            ylow, yhigh = axis.get_ylim()
            if ylow <= 0.0 or yhigh <= 0.0:
                axis.set_ylim(*axis.yaxis.limit_range_for_scale(ylow, yhigh))

        # the lowest label of one axes meets the highest label of the axes below, thus a stack needs its
        # end ticks pruned. A single axes keeps them, because they mark the ends of the data. set_yscale
        # installs the default locators of the scale, thus this must follow it
        if len(axeslist) > 1:
            prune_log_ticks(axis.yaxis)

        if ymin is not None or ymax is not None:
            axis.set_ylim(ymin, ymax)

        if xmin is not None or xmax is not None:
            axis.set_xlim(xmin, xmax)

    return ax


def set_axis_labels(
    fig: mplfig.Figure, ax: AxesTree, xlabel: str, ylabel: str, labelfontsize: int | None, args: argparse.Namespace
) -> None:
    """Set the x and y axis labels. A figure with subplots gets one label for each axis, at the centre of the figure.

    A shared label is the label of an outer axes, thus each draw moves it clear of the tick labels. Its position
    along the axis is a fraction of the figure. A text at a fraction of the figure covered the tick labels, because
    the margins of make_frame_figure have a fixed size in inches.
    """
    if getattr(args, "subplots", False):
        # the axes come row by row, thus the last axes is in the bottom row and the first is in the left column
        axes = iter_axes(ax)
        xaxislabel = axes[-1].xaxis.set_label_text(xlabel, fontsize=labelfontsize)
        xaxislabel.set_transform(
            mpltransforms.blended_transform_factory(fig.transFigure, mpltransforms.IdentityTransform())
        )
        xaxislabel.set_x(0.5)
        yaxislabel = axes[0].yaxis.set_label_text(ylabel, fontsize=labelfontsize)
        yaxislabel.set_transform(
            mpltransforms.blended_transform_factory(mpltransforms.IdentityTransform(), fig.transFigure)
        )
        yaxislabel.set_y(0.5)
    else:
        assert isinstance(ax, mplax.Axes)
        ax.set_xlabel(xlabel, fontsize=labelfontsize)
        ax.set_ylabel(ylabel, fontsize=labelfontsize)


def invert_magnitude_yaxis(ax: AxesTree) -> None:
    """Point the magnitude axis downwards, so that a brighter series is drawn higher.

    invert_yaxis() toggles rather than sets, so calling it once per plotted series flips the axis back and
    forth instead of inverting it. Inverting a shared y axis already inverts the rest of the grid, which the
    check per axes skips over rather than undoing, so this does not rely on the subplots sharing one axis.
    """
    for axis in iter_axes(ax):
        ymin, ymax = axis.get_ylim()
        if ymin < ymax:
            axis.invert_yaxis()


def make_colorbar_viewingangles_colormap() -> t.Any:
    """Return a tab10 scalar mappable covering the ten viewing angle bins."""
    norm = mplcolors.Normalize(vmin=0, vmax=9)
    scaledmap = mplcm.ScalarMappable(cmap="tab10", norm=norm)
    scaledmap.set_array([])
    return scaledmap


def get_viewinganglecolor_for_colorbar(
    angle: int, scaledmap: t.Any, plotkwargs: dict[str, t.Any], args: argparse.Namespace
) -> tuple[dict[str, t.Any], int]:
    """Set the series colour from the direction bin's cos(theta) or phi, and return the kwargs and the colour index."""
    nphibins = get_viewingdirection_phibincount()
    costheta_index, phi_index = divmod(angle, nphibins)
    if args.colorbarphi:
        # the colour bar ticks ascend with phi, thus the colour index must be the rank and not the bin
        colorindex = get_phibin_rank_ascending(phi_index)
    elif args.colorbarcostheta:
        colorindex = costheta_index
    else:
        msg = "Give --colorbarcostheta or --colorbarphi to colour the series by the viewing angle"
        raise ValueError(msg)

    plotkwargs["color"] = scaledmap.to_rgba(colorindex)

    return plotkwargs, colorindex


def make_colorbar_viewingangles(
    scaledmap: t.Any, args: argparse.Namespace, *, ax: AxesTree, fig: mplfig.Figure | None = None
) -> None:
    """Add a colorbar labelled with the cos(theta) or phi viewing angle bin boundaries."""
    if args.colorbarphi:
        print("Reordered phi bins")
        nbins = get_viewingdirection_phibincount()
        ticklabels = ["0", "π/5", "2π/5", "3π/5", "4π/5", "π", "6π/5", "7π/5", "8π/5", "9π/5", "2π"]
        label = "ϕ bin"
    elif args.colorbarcostheta:
        nbins = get_viewingdirection_costhetabincount()
        ticklabels = [" -1", " -0.8", " -0.6", " -0.4", " -0.2", " 0", " 0.2", " 0.4", " 0.6", " 0.8", " 1"]
        label = "cos θ"
    else:
        msg = "Give --colorbarcostheta or --colorbarphi to add a viewing angle colorbar"
        raise ValueError(msg)

    # one tick at each bin boundary, on the scale of the colour map that has one colour per bin
    ticklocs = list(np.linspace(0, nbins - 1, num=nbins + 1, dtype=float))
    assert len(ticklabels) == len(ticklocs), f"{len(ticklabels)} labels for {len(ticklocs)} ticks of {nbins} bins"

    # colorbar takes a flat sequence of axes, thus flatten the grid that subplots() gives
    axeslist = iter_axes(ax)
    targetfig = fig if fig is not None else axeslist[0].get_figure()
    assert isinstance(targetfig, mplfig.Figure)
    if any(axis.get_axes_locator() is not None for axis in targetfig.axes):
        # a frame that a Divider places takes back the space that colorbar steals, thus the
        # colorbar gets its own axes on a grown page
        cax = add_cax_for_fixed_frames(targetfig, horizontal=fig is not None)
        cbar = targetfig.colorbar(scaledmap, cax=cax, orientation="horizontal" if fig is not None else "vertical")
        if fig is not None:
            cbar.ax.xaxis.set_ticks_position("top")
            cbar.ax.xaxis.set_label_position("top")
    elif fig:
        cbar = fig.colorbar(scaledmap, orientation="horizontal", location="top", pad=0.10, ax=axeslist, shrink=0.95)
    else:
        cbar = targetfig.colorbar(scaledmap, ax=axeslist)
    cbar.set_label(label, rotation=0)
    cbar.locator = mplticker.FixedLocator(ticklocs)
    cbar.formatter = mplticker.FixedFormatter(ticklabels)
    cbar.update_ticks()


# the number of km/s in each unit of the velocity axis
KMPS_PER_VELOCITYUNIT: t.Final = MappingProxyType({"kmps": 1.0, "c": C_cm_per_s / km_to_cm})
VELOCITYUNIT_LABELS: t.Final = MappingProxyType({"kmps": "km/s", "c": "c"})
# the axis labels of a velocity and of the inverse of a velocity, as matplotlib text
VELOCITYUNIT_AXISLABELS: t.Final = MappingProxyType({"kmps": "km/s", "c": "$c$"})
INVERSE_VELOCITYUNIT_AXISLABELS: t.Final = MappingProxyType({"kmps": "(km/s)$^{-1}$", "c": "$c^{-1}$"})


def addarg_velocityunit(parser: argparse.ArgumentParser) -> None:
    """Add --velocityunit, the unit of the velocity axis and of the logs."""
    parser.add_argument(
        "-velocityunit",
        choices=["auto", "kmps", "c"],
        default="auto",
        help=(
            "Unit of the velocity axis: kmps (km/s) or c. The value auto takes c for a model with a vmax of 0.2 c or"
            " more, e.g. a kilonova. Otherwise it takes kmps"
        ),
    )


def addarg_velocitybins(parser: argparse.ArgumentParser) -> None:
    """Add --nvelocitybins, --velocitymax, and --velocityunit."""
    parser.add_argument(
        "-nvelocitybins", type=positive_int_arg, default=25, help="The number of velocity bins of equal width"
    )
    parser.add_argument(
        "-velocitymax",
        dest="velocitymax_kmps",
        type=positive_velocity_kmps_arg,
        help="Upper edge of the velocity bins, with its unit, e.g. 0.3c or 90000km/s. Default: the corner of the grid",
    )
    addarg_velocityunit(parser)


def get_velocity_unit(modelpath: "Path | str", choice: str) -> t.Literal["kmps", "c"]:
    """Return the unit of the velocity axis that --velocityunit selects, and log the reason for the value auto."""
    if choice == "kmps":
        return "kmps"
    if choice == "c":
        return "c"
    from artistools.inputmodel import scan_modeldata

    _, modelmeta = scan_modeldata(modelpath, printwarningsonly=True)
    unit = get_auto_velocity_unit(modelmeta["vmax_cmps"])
    print_detail(
        f"The velocity axis takes units of {VELOCITYUNIT_LABELS[unit]}, because the vmax of the model is"
        f" {modelmeta['vmax_cmps'] / C_cm_per_s:.3f} c (--velocityunit auto takes c for a vmax of"
        f" {AUTO_VELOCITYUNIT_C_MIN_ON_C:g} c or more)"
    )
    return unit


def format_velocity(velocity_kmps: float, unit: t.Literal["kmps", "c"]) -> str:
    """Return the text of a velocity in the unit of the velocity axis."""
    if unit == "c":
        return f"{velocity_kmps / KMPS_PER_VELOCITYUNIT['c']:.3f} c"
    return f"{velocity_kmps:.0f} km/s"


def get_grid_corner_velocity_kmps(modelmeta: Mapping[str, t.Any]) -> float:
    """Return the largest radial velocity [km/s] of the model grid.

    This is vmax for a spherical grid. A corner of a cylindrical grid is at sqrt(2) vmax, and a corner of a
    Cartesian grid is at sqrt(3) vmax.
    """
    return get_grid_max_radial_velocity_cmps(modelmeta) / km_to_cm


def get_cell_widths_kmps(modelmeta: Mapping[str, t.Any]) -> tuple[float, float, float]:
    """Return the widths [km/s] along x, y, and z of a cell of a 3D Cartesian model grid in velocity space."""
    t_model_init_s = float(modelmeta["t_model_init_days"]) * day_to_s
    widths = [float(modelmeta[f"wid_init_{axis}"]) / t_model_init_s / km_to_cm for axis in "xyz"]
    return widths[0], widths[1], widths[2]


def get_velocity_bin_edges_kmps(
    modelpath: "Path | str", nbins: int, velocitymax_kmps: float | None, unit: t.Literal["kmps", "c"]
) -> list[float]:
    """Return the edges [km/s] of nbins bins of equal width, from zero to velocitymax_kmps or to the grid corner.

    unit is the unit of the log text. The corner of a 2D grid or a 3D grid is outside vmax. A cell in a corner can hold
    much of the emission or the optical depth, e.g. in the fast ejecta of a kilonova.
    """
    if nbins < 1:
        exit_with_error(f"--nvelocitybins {nbins} gives no bins", "Give a number of 1 or more")
    if velocitymax_kmps is not None:
        if velocitymax_kmps > KMPS_PER_VELOCITYUNIT["c"]:
            exit_with_error(
                f"--velocitymax {format_velocity(velocitymax_kmps, unit)} is above the speed of light",
                "Give a velocity of 1c or less",
            )
    else:
        from artistools.inputmodel import scan_modeldata

        _, modelmeta = scan_modeldata(modelpath, printwarningsonly=True)
        velocitymax_kmps = get_grid_corner_velocity_kmps(modelmeta)
        print_detail(
            f"The velocity bins end at {format_velocity(velocitymax_kmps, unit)}, the largest radial velocity of the"
            f" model grid. This is {velocitymax_kmps * km_to_cm / float(modelmeta['vmax_cmps']):.3f} times vmax for"
            f" the {get_model_coordinates(modelmeta)} coordinates of the model"
        )
    return [velocitymax_kmps * index / nbins for index in range(nbins + 1)]


def addarg_cellvelocity(
    container: "argparse.ArgumentParser | argparse._MutuallyExclusiveGroup",  # pyright: ignore[reportPrivateUsage]
    *,
    multiple: bool = False,
) -> None:
    """Add --velocity, which selects the cell of a 1D model by its radial velocity, into args.velocity_kmps.

    A number with no unit is in km/s, and a value can also take a unit, e.g. 0.02c. With multiple, the option takes
    one or more values and gives a list.
    """
    nargs = "+" if multiple else None
    container.add_argument(
        "-velocity",
        dest="velocity_kmps",
        type=velocity_kmps_arg,
        nargs=nargs,
        help=(
            "Select the cell of a 1D model by its radial velocity, e.g. 5000 (km/s), 5000km/s, or 0.02c"
            + (". Give more than one value for more than one cell" if multiple else "")
        ),
    )
    # the older short form. The help gives -v one meaning, --verbose, as ruff and uv do
    container.add_argument("-v", dest="velocity_kmps", type=velocity_kmps_arg, nargs=nargs, help=argparse.SUPPRESS)


def get_signed_velocity_bin_edges_kmps(velocityedges_kmps: Sequence[float]) -> list[float]:
    """Return the edges [km/s] from minus the last edge to the last edge, from edges that start at zero."""
    return [-edge for edge in velocityedges_kmps[:0:-1]] + list(velocityedges_kmps)


def convert_velocity_columns(dftable: pl.DataFrame, unit: t.Literal["kmps", "c"]) -> pl.DataFrame:
    """Return the table with each velocity column and each value per unit velocity in the unit of the axis.

    The code calculates in km/s. A column with the word kmps in its name, e.g. x_lower_kmps, is a velocity, and the
    word becomes the unit, e.g. x_lower_c. A column that ends in _per_kmps is a value per unit velocity, e.g. a
    luminosity per km/s. It becomes a value per unit of the axis.
    """
    if unit == "kmps":
        return dftable
    kmpsperunit = KMPS_PER_VELOCITYUNIT[unit]

    def convert(column: str) -> pl.Expr:
        if column.endswith("_per_kmps"):
            return (pl.col(column) * kmpsperunit).alias(column.removesuffix("_per_kmps") + f"_per_{unit}")
        words = column.split("_")
        if "kmps" in words:
            return (pl.col(column) / kmpsperunit).alias("_".join(unit if word == "kmps" else word for word in words))
        return pl.col(column)

    return dftable.select(convert(column) for column in dftable.columns)


def get_velocity_bin_index_expr(velocity_kmps: pl.Expr, velocityedges_kmps: Sequence[float]) -> pl.Expr:
    """Return the index of the velocity bin, or null for a velocity outside the bins.

    A bin holds its lower edge, and the last bin also holds its upper edge.
    """
    nbins = len(velocityedges_kmps) - 1
    lower, upper = velocityedges_kmps[0], velocityedges_kmps[-1]
    # is_between rounds the limits to Float32 for a Float32 velocity, thus it can accept one just below the first edge
    binindex = get_bin_index_expr(velocity_kmps, velocityedges_kmps).clip(0, nbins - 1).cast(pl.Int64)
    return pl.when(velocity_kmps.is_between(lower, upper)).then(binindex)


def resolve_series_styles(
    args: argparse.Namespace, isreference: Sequence[bool], usercolors: Sequence[str | None], *stylenames: str
) -> list[str]:
    """Return one colour for each series.

    The function also pads each style list in args to one entry for each series. A colour in usercolors
    has priority. A reference series gets black and then greys, and an ARTIS
    model gets a colour of the cycle. A style list gets None where the user gave no entry.
    """
    seriescount = len(isreference)
    for stylename in stylenames:
        setattr(args, stylename, trim_or_pad(seriescount, getattr(args, stylename))[0])

    return get_series_colors(isreference, makelist(usercolors))
