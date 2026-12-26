"""Show the plot of plotspectra in a window with controls for the time, the x range, and the emission plot."""

import argparse
import contextlib
import dataclasses as dc
import io
import math
import typing as t
from functools import cache
from functools import partial
from pathlib import Path
from types import MappingProxyType

import matplotlib.figure as mplfig
import numpy as np
import polars as pl

from artistools.misc import exit_with_error
from artistools.misc import get_artis_model_folders
from artistools.misc import get_escaped_arrivalrange
from artistools.misc import get_model_folder
from artistools.misc import get_model_name
from artistools.misc import get_standard_flag
from artistools.misc import get_time_range
from artistools.misc import get_time_range_text
from artistools.misc import get_timestep_times
from artistools.misc import get_xunit
from artistools.misc import parse_cli_args
from artistools.misc import path_is_codecomparison
from artistools.misc import print_warning
from artistools.misc import XUNITS
from artistools.packets.core import has_packets_files
from artistools.paths import get_path
from artistools.spectra.core import convert_angstroms_to_unit
from artistools.spectra.core import convert_unit_to_angstroms
from artistools.spectra.core import EmissionEvent
from artistools.spectra.core import get_x_quantity_label
from artistools.spectra.core import has_gamma_spec_file
from artistools.spectra.core import model_covers_timedays
from artistools.spectra.core import REFERENCE_SPECTRA_FOLDER
from artistools.spectra.plotspectra import addargs
from artistools.spectra.plotspectra import DEFAULT_MAXSERIESCOUNT
from artistools.spectra.plotspectra import DELTALOGX_SCALES
from artistools.spectra.plotspectra import draw_plot
from artistools.spectra.plotspectra import find_reference_spectrum_file_or_none
from artistools.spectra.plotspectra import get_default_groupby
from artistools.spectra.plotspectra import get_default_xlimits
from artistools.spectra.plotspectra import get_default_xunit
from artistools.spectra.plotspectra import get_emission_event
from artistools.spectra.plotspectra import main as plotspectra_main
from artistools.spectra.plotspectra import make_plot_figure
from artistools.spectra.plotspectra import path_is_reference_spectrum
from artistools.spectra.plotspectra import resolve_plot_args
from artistools.viewertools.core import exit_for_other_actions
from artistools.viewertools.core import get_actions_by_flag
from artistools.viewertools.core import get_centred_range
from artistools.viewertools.core import get_clamped_range
from artistools.viewertools.core import get_counts_of_last_plot
from artistools.viewertools.core import get_direction_kind
from artistools.viewertools.core import get_direction_kinds
from artistools.viewertools.core import get_end_range
from artistools.viewertools.core import get_figure_option_tokens
from artistools.viewertools.core import get_frame_ranges
from artistools.viewertools.core import get_given_dpi
from artistools.viewertools.core import get_nearest_range
from artistools.viewertools.core import get_nearest_range_start
from artistools.viewertools.core import get_option_row_tokens
from artistools.viewertools.core import get_option_tokens
from artistools.viewertools.core import get_residual_counts
from artistools.viewertools.core import get_resized_range
from artistools.viewertools.core import get_row_values
from artistools.viewertools.core import get_series_model_folders
from artistools.viewertools.core import get_short_limits
from artistools.viewertools.core import get_stepped_range
from artistools.viewertools.core import join_command
from artistools.viewertools.core import keep_figwidthscale
from artistools.viewertools.core import make_command_tokens
from artistools.viewertools.core import make_parser
from artistools.viewertools.core import model_has_direction_data
from artistools.viewertools.core import move_series_styles
from artistools.viewertools.core import names_residual_series
from artistools.viewertools.core import OptionRows
from artistools.viewertools.core import parse_viewer_tokens
from artistools.viewertools.core import read_finite_number
from artistools.viewertools.core import run_command_step
from artistools.viewertools.core import send_output
from artistools.viewertools.core import SERIES_STYLE_FLAGS
from artistools.viewertools.core import SLIDER_STEPS
from artistools.viewertools.menus import add_default_options
from artistools.viewertools.menus import add_window_actions
from artistools.viewertools.menus import export_animation
from artistools.viewertools.menus import set_window_document
from artistools.viewertools.menus import show_plot_menu
from artistools.viewertools.menus import ViewerCommand
from artistools.viewertools.sections import add_direction_section
from artistools.viewertools.sections import add_time_controls
from artistools.viewertools.sections import add_y_limits_row
from artistools.viewertools.sections import connect_play
from artistools.viewertools.sections import connect_time_keys
from artistools.viewertools.sections import DirectionChoice
from artistools.viewertools.sections import get_next_play_time
from artistools.viewertools.sections import make_select_y_handler
from artistools.viewertools.sections import make_xscale_box
from artistools.viewertools.sections import make_yscale_box
from artistools.viewertools.sections import read_selected_range
from artistools.viewertools.sections import show_auto_yscale
from artistools.viewertools.sections import TIME_KEY_HELP_ROWS
from artistools.viewertools.sections import WAIT_FOR_PLOT_MESSAGE
from artistools.viewertools.series import add_series_list
from artistools.viewertools.series import DEFAULT_SERIES_PATHS
from artistools.viewertools.series import get_session_tokens
from artistools.viewertools.series import ReferenceData
from artistools.viewertools.series import SeriesListActions
from artistools.viewertools.series import SeriesRow
from artistools.viewertools.widgets import add_row
from artistools.viewertools.widgets import add_section
from artistools.viewertools.widgets import blocked_signals
from artistools.viewertools.widgets import copy_text
from artistools.viewertools.widgets import fit_canvas
from artistools.viewertools.widgets import get_python_code
from artistools.viewertools.widgets import make_range_slider
from artistools.viewertools.widgets import make_row_layout
from artistools.viewertools.widgets import make_segmented_control
from artistools.viewertools.widgets import ROW_SPACING
from artistools.viewertools.widgets import set_edit_text
from artistools.viewertools.widgets import set_spin_value
from artistools.viewertools.widgets import show_status_note
from artistools.viewertools.window import add_command_sections_with_figscale
from artistools.viewertools.window import connect_plot_mouse
from artistools.viewertools.window import DrawQueue
from artistools.viewertools.window import finish_viewer_window
from artistools.viewertools.window import get_line_readouts
from artistools.viewertools.window import get_model_document
from artistools.viewertools.window import get_plot_mouse_help_rows
from artistools.viewertools.window import make_readout_tag
from artistools.viewertools.window import make_reload_handler
from artistools.viewertools.window import queue_shows_values
from artistools.viewertools.window import render_command
from artistools.viewertools.window import show_command_sections
from artistools.viewertools.window import start_viewer_window

if t.TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    import matplotlib.axes as mplax
    import numpy.typing as npt
    from PySide6 import QtCore
    from PySide6 import QtWidgets

# the controls of the window give these arguments, thus the command drops the values that the user typed
CONTROLLED_DESTS: t.Final = frozenset({
    # the Resolution box of the Figure section gives -dpi
    "dpi",
    "timestep",
    "timedays",
    "timemin",
    "timemax",
    "notimeclamp",
    "xmin",
    "xmax",
    "xunit",
    "logscalex",
    "yscale",
    "logscaley",
    "ymin",
    "ymax",
    "showemission",
    "showabsorption",
    "emissionabsorption",
    "frompackets",
    "groupby",
    "maxseriescount",
    "nostack",
    "deltax",
    "deltalogx",
    "shownoise",
    "histogram",
    "yvariable",
    "normalised",
    "hidenetspectrum",
    "hideother",
    "use_thermalemissiontype",
    "use_sampledemissiontype",
    "plotviewingangle",
    "plotvspecpol",
    "average_over_phi_angle",
    "average_over_theta_angle",
    "usedegrees",
    "fixedionlist",
    "figwidthscale",
    "gamma",
})

APPLICATION_NAME: t.Final = "artistools plotspectra"

# the items that the Dock icon takes: a model folder, or a file, e.g. a reference spectrum, which the active window adds
# to its spectra
DOCUMENT_TYPES: t.Final = ("public.folder", "public.data")

# the Measurements section shows this number of spectra, and the list scrolls to the others
MAX_SHOWN_MEASUREMENTS: t.Final = 3

# the number of decimals of a time in days in the command
DAYS_DECIMALS: t.Final = 6

# these options give a different action from one plot of spectra, thus the table of the window does not offer them
TABLE_EXCLUDED_DESTS: t.Final = frozenset({
    "help",
    "timedayslist",
    "multispecplot",
    "makevspecpol",
    "averagevspecpolfiles",
    "output_spectra",
})


type DataSource = t.Literal["auto", "text", "packets"]


@dc.dataclass(frozen=True, slots=True, kw_only=True)
class ControlValues:
    """The values of the controls of the viewer, which give the options of the plotspectra command.

    The x limits and the bin width keep the text of the command, and an empty deltax gives no option.
    """

    centre: float
    # the width [d] of the time range. A continuous range has a width above 0, because a width of 0 selects the
    # whole timestep that holds the time, which is the clamped range
    width: float
    notimeclamp: bool
    # the rule of the width of a continuous range. The command gives the width that the rule gives, thus the mode
    # itself is not in the command:
    # - "dlogt" takes the width that gives ln(t_end / t_start) = dlogt, as the logarithmic timesteps of ARTIS do;
    # - "days" keeps the width in days.
    widthmode: t.Literal["dlogt", "days"]
    # the Δ ln t of the width mode "dlogt". It starts with the Δ ln t of a logarithmic grid of the model
    dlogt: float
    # True for the gamma-ray spectrum of the gamma packets, and False for the UVOIR spectrum of the r-packets
    gamma: bool
    xmin: str
    xmax: str
    xunit: str
    logscalex: bool
    yscale: str
    ymin: str
    ymax: str
    showemission: bool
    showabsorption: bool
    groupby: str | None
    maxseriescount: int
    # True if the command gave --fixedionlist and no --maxseriescount, and the user did not change the count
    countfromlist: bool
    nostack: bool
    deltax: str
    deltalogx: str
    shownoise: bool
    histogram: bool
    # "packets" gives --frompackets. "auto" and "text" give no flag, but "text" rejects an option that needs the
    # packets files
    datasource: DataSource
    yvariable: str
    normalised: bool
    hidenetspectrum: bool
    hideother: bool
    # the emission that gives the emission type of a packet: "last", "thermal" (--use_thermalemissiontype), or
    # "sampled" (--use_sampledemissiontype)
    emissionevent: EmissionEvent
    # the kind of viewing direction:
    # - "" for all directions;
    # - "bin" for -plotviewingangle;
    # - "phi" and "theta" for the averages;
    # - "vpkt" for -plotvspecpol.
    directionkind: str
    directionbins: tuple[int, ...]
    usedegrees: bool
    fixedionlist: tuple[str, ...]
    # the paths of the ARTIS models and the reference spectra, in the order of the command
    spectra: tuple[str, ...]
    # the path of the ARTIS model that gives the timesteps of the time controls, or "" for the first model. The
    # command gives days, thus the choice is not in the command
    timegrid: str
    figwidthscale: float
    # the resolution of a PNG file (-dpi), or None for the default of the command
    dpi: int | None
    otheroptions: OptionRows


def get_packets_reason(tokens: "Sequence[str]") -> str | None:
    """Return the option that makes plotspectra read the packets files, or None if the text files serve the plot.

    A command that plotspectra rejects gives None.
    """
    reasons: list[str | None] = []

    def check() -> None:
        plotargs = parse_cli_args(addargs, None, None, tokens)
        resolve_plot_args(plotargs)
        reasons.append(plotargs.frompacketsreason)

    run_command_step(check, echo=False)
    return reasons[0] if reasons else None


# each item gives the value of ControlValues.emissionevent, the text in the box, and the dest of its flag. The
# default event has no flag, thus its dest is ""
EMISSION_EVENT_ITEMS: t.Final[tuple[tuple[EmissionEvent, str, str], ...]] = (
    ("last", "Last emission", ""),
    ("thermal", "Last thermal emission", "use_thermalemissiontype"),
    ("sampled", "Sampled emission", "use_sampledemissiontype"),
)


def get_thermal_emission_reason(values: "ControlValues") -> str | None:
    """Return why the choice of the last thermal emission does not change the plot, or None if it changes the plot."""
    if values.gamma:
        return "A gamma packet has no thermal emission"
    if (groupby := values.groupby or get_default_groupby(gamma=values.gamma)) in {"nuc", "nucmass"}:
        return f"--groupby {groupby} takes the nuclide of the pellet, and not an emission"
    if not values.showemission:
        return "An absorption always takes the last interaction, thus only an emission plot reads this choice"
    return None


def drop_hidden_emission_event(values: "ControlValues") -> "ControlValues":
    """Return the values with the default emission event if the plot shows no emission and no absorption.

    Such a plot reads no emission event, and the window hides the box of the event. If the values keep the sampled
    emission, plotspectra can reject --showemission and --showabsorption, e.g. for a model with no sampled emission.
    The user then cannot change the event.
    """
    if values.showemission or values.showabsorption:
        return values
    return dc.replace(values, emissionevent="last")


def set_packet_type(values: ControlValues, *, gamma: bool) -> ControlValues:
    """Return the values for the spectrum of the r-packets, or of the gamma packets if gamma is True.

    The two spectra have different units, x ranges, and series, thus the x unit, the x range, the y range, the
    grouping, and the locked series return to the defaults of the new spectrum. The data source stays. For a model
    folder with no gamma_spec.out, plotspectra reads the packets of a gamma-ray spectrum.

    The new x range can be many times wider, also in the same unit. A --deltax then gave 1e8 bins, thus it does not
    apply. --deltalogx has no unit. ARTIS makes the virtual packets from the r-packets, thus a change to the gamma
    packets removes an observer of the virtual packets.
    """
    xunit = get_default_xunit(gamma=gamma)
    xmin, xmax = get_default_xlimits(xunit, gamma=gamma)
    dropsobserver = gamma and values.directionkind == "vpkt"
    newvalues = dc.replace(
        values,
        gamma=gamma,
        directionkind="" if dropsobserver else values.directionkind,
        directionbins=() if dropsobserver else values.directionbins,
        emissionevent="last" if gamma else values.emissionevent,
        xunit=xunit,
        deltax="",
        xmin=format(xmin, ".10g"),
        xmax=format(xmax, ".10g"),
        ymin="",
        ymax="",
        groupby=None,
    )
    # the ion list of one packet type does not apply to the other. remove_series_lock also gives back the default
    # count of the series in place of a count that came only from the length of the list
    return remove_series_lock(newvalues)


def has_gamma_spectrum(modelfolders: "Sequence[Path]") -> bool:
    """Return True if one type of file gives the gamma-ray spectrum of each model folder.

    plotspectra reads gamma_spec.out of each model folder. If one model folder has no gamma_spec.out, plotspectra
    reads the packets of all the model folders. Thus a model folder with gamma_spec.out alone and a model folder
    with packets alone give no plot. A model folder can keep only the parquet cache of its packets.
    """
    return all(has_gamma_spec_file(modelfolder) for modelfolder in modelfolders) or all(
        has_packets_files(modelfolder) for modelfolder in modelfolders
    )


class ModelTimes(t.NamedTuple):
    """The times of the timesteps of a model [d], and the times that plotspectra accepts for the model [d]."""

    tstart: float
    tend: float
    validstart: float
    validend: float


class TimestepGrid(t.NamedTuple):
    """The models of the list of spectra and the timestep grid of the time controls, which read_timestep_grid reads.

    The viewer replaces the whole object, thus a worker thread that reads it one time sees the grid of one load.
    """

    # the times of each spectrum that names an ARTIS model, keyed by the token of the spectrum
    modeltimes: "Mapping[str, ModelTimes]"
    modelfolders: tuple[Path, ...]
    gridfolder: Path
    tmids: tuple[float, ...]
    tstarts: tuple[float, ...]
    tends: tuple[float, ...]
    twidths: tuple[float, ...]
    # the Δ ln t of a logarithmic grid with the same start, end, and count of timesteps
    dlogt: float
    # the times that are valid for all the models [d]
    timebounds: tuple[float, float]
    validtimesteps: tuple[int, ...]
    # the middle time of each valid timestep [d]
    validtmids: tuple[float, ...]
    hasgammaspectrum: bool
    directionkinds: tuple[str, ...]
    # the spectra, the time grid, and --plotinvalidpart of the load
    loadkey: tuple[tuple[str, ...], str, bool]


def values_give_plotinvalidpart(values: ControlValues) -> bool:
    """Return True if the option table of the values holds --plotinvalidpart."""
    return get_row_values(values.otheroptions, "--plotinvalidpart") is not None


def get_grid_selection(grid: TimestepGrid, values: ControlValues) -> tuple[int, int]:
    """Return the first and the last valid timestep of the grid with a middle in the time range of the values.

    This is the rule of get_time_range for a clamped range. A range that holds no middle gives the valid timestep
    with the nearest middle.
    """
    tolerance = 1e-9 * max(abs(values.centre), 1.0)
    low, high = values.centre - values.width / 2.0 - tolerance, values.centre + values.width / 2.0 + tolerance
    inside = [timestep for timestep in grid.validtimesteps if low <= grid.tmids[timestep] <= high]
    if inside:
        return inside[0], inside[-1]
    nearest = min(grid.validtimesteps, key=lambda timestep: abs(grid.tmids[timestep] - values.centre))
    return nearest, nearest


# the folders of the models, the model of the time grid, and the first and the last timestep of a selection
type SelectionKey = tuple[frozenset[Path], Path, int, int]


def get_selection_key(grid: TimestepGrid, values: ControlValues) -> SelectionKey:
    """Return the models of the grid and the timesteps that the values select.

    A reference spectrum has no timesteps, thus the key does not change with the references or with the order.
    """
    return (frozenset(grid.modelfolders), grid.gridfolder, *get_grid_selection(grid, values))


def get_model_times(modelfolder: Path, *, plotinvalidpart: bool) -> ModelTimes:
    """Return the times of the timesteps of a model, and the times inside them that plotspectra accepts.

    plotspectra accepts only the arrival times at which light from the whole model reaches the observer, unless the
    command gives --plotinvalidpart.
    """
    tstart = get_timestep_times(modelfolder, loc="start")[0]
    tend = get_timestep_times(modelfolder, loc="end")[-1]
    validstart, validend = tstart, tend
    if not plotinvalidpart:
        with contextlib.suppress(FileNotFoundError):
            _, arrivalstart, arrivalend = get_escaped_arrivalrange(modelfolder)
            if arrivalstart is not None:
                validstart = max(validstart, float(arrivalstart))
            if arrivalend is not None:
                validend = min(validend, float(arrivalend))
    return ModelTimes(tstart=tstart, tend=tend, validstart=validstart, validend=validend)


def fits_each_model(modelfoldertimes: "Sequence[tuple[Path, ModelTimes]]", timedays: str) -> bool:
    """Return True if each model clamps the --timedays value to timesteps inside the valid times of the model.

    plotspectra clamps the time to the timesteps of each model, and then it rejects days outside the valid times.
    """
    for modelfolder, modeltimes in modelfoldertimes:
        try:
            _, _, daysmin, daysmax = get_time_range(modelfolder, timedays_range_str=timedays, clamp_to_timesteps=True)
        except ValueError:
            return False
        if daysmin < modeltimes.validstart or daysmax > modeltimes.validend:
            return False
    return True


def get_model_times_text(modeltimes: ModelTimes) -> str:
    """Return the times of a model for the tooltip of its row in the list of spectra."""
    text = f"Timesteps from {modeltimes.tstart:.4g} to {modeltimes.tend:.4g} d."
    if (modeltimes.validstart, modeltimes.validend) != (modeltimes.tstart, modeltimes.tend):
        text += (
            f" The escaped packets give valid times from {modeltimes.validstart:.4g} to {modeltimes.validend:.4g} d."
        )
    return text


def format_days(value: float) -> str:
    """Return a time in days in fixed-point notation. The option --timedays reads the "-" of 1e-05 as a range."""
    return np.format_float_positional(value, precision=DAYS_DECIMALS, trim="-")


def format_days_inside(value: float, bounds: tuple[float, float]) -> str:
    """Return a time in days in fixed-point notation, with a value inside the bounds.

    format_days rounds to the nearest decimal, and a time near a bound can then go outside it. plotspectra rejects
    such a time, thus the nearest decimal inside the bound replaces it.
    """
    scale = 10.0**DAYS_DECIMALS
    text = format_days(min(max(value, bounds[0]), bounds[1]))
    if float(text) < bounds[0]:
        return format_days(math.ceil(bounds[0] * scale) / scale)
    if float(text) > bounds[1]:
        return format_days(math.floor(bounds[1] * scale) / scale)
    return text


def get_timedays_argument(centre: float, width: float, bounds: tuple[float, float]) -> str:
    """Return the --timedays value of a continuous time range of this width around the middle time.

    A width of zero gives the middle time alone, and plotspectra then reads the timestep that holds it. The range
    stays inside the bounds, which are the valid times of the first model.
    """
    if width > 0.0:
        lowtext = format_days_inside(centre - width / 2.0, bounds)
        hightext = format_days_inside(centre + width / 2.0, bounds)
        if float(lowtext) < float(hightext):
            return f"{lowtext}-{hightext}"

    return format_days_inside(centre, bounds)


def get_shortest_decimal(low: float, high: float, *, roundup: bool) -> str:
    """Return the decimal with the fewest digits after the point in the interval from low to high.

    A value that rounds down stays above low and can equal high. A value that rounds up can equal low and stays
    below high.
    """
    for decimals in range(8):
        scale = 10.0**decimals
        value = (math.ceil(low * scale) if roundup else math.floor(high * scale)) / scale
        text = f"{value:.{decimals}f}"
        if (low <= float(text) < high) if roundup else (low < float(text) <= high):
            return text
    return format_days(high if not roundup else low)


def get_snapped_timedays_argument(
    tmids: "Sequence[float]", tstarts: "Sequence[float]", tends: "Sequence[float]", first: int, last: int
) -> str:
    """Return the shortest --timedays value that selects the timesteps from first to last, as plotspectra clamps it.

    A clamped range selects each timestep with its middle inside the range, thus each bound can be any value
    between two middles. One timestep takes a single time, which selects the timestep that holds it.
    """
    if first == last:
        # a single time selects the timestep that holds it. get_timestep_of_timedays ends a timestep at the start of
        # the next one, because the end time of a timestep can be a little after that start
        end = tstarts[first + 1] if first + 1 < len(tstarts) else tends[first]
        for decimals in range(8):
            text = f"{round(tmids[first], decimals):.{decimals}f}"
            if tstarts[first] <= float(text) < end:
                return text
        return format_days(tmids[first])
    lowlimit = tmids[first - 1] if first > 0 else 0.0
    highlimit = tmids[last + 1] if last + 1 < len(tmids) else math.inf
    lowtext = get_shortest_decimal(lowlimit, tmids[first], roundup=False)
    hightext = get_shortest_decimal(tmids[last], highlimit, roundup=True)
    return f"{lowtext}-{hightext}"


class RenderedSpectrum(t.NamedTuple):
    """The frames and the data of a plot that the worker thread drew, which the window reads."""

    # the garbage collector cannot see the items of a NumPy array of objects, and the mouse functions of a figure refer
    # to its viewer. Thus an array here kept the figure of each closed window
    axes: "tuple[mplax.Axes, ...]"
    residualaxis: "mplax.Axes | None"
    # the count of the residual series of each path, which is empty without a residual panel. A model with no timestep
    # at the time of the plot has no count, because the plot of a different time can draw it
    residualcounts: dict[str, int]
    dfalldata: pl.DataFrame
    # the fields of the summary line of each drawn spectrum, see print_spectrum_summary
    dfsummary: pl.DataFrame
    # the bin width factor of -deltalogx in the drawn plot, and the note of a keyword of -deltalogx, e.g. largestscale
    deltalogx: float | None
    deltalogxnote: str


def convert_xunit(values: ControlValues, xunit: str, *, gamma: bool) -> ControlValues:
    """Return the values with the x limits in a new unit of the x axis.

    A frequency or an energy increases where the wavelength decreases, thus the function sorts the limits again. A bin
    width has no linear conversion between a wavelength and a frequency, thus the new unit takes no --deltax.

    A minimum of 0 has no conversion between a wavelength and a frequency, because the range then has no end on that
    side. The new range thus goes past the other limit to the default limit of the new unit, or further. A change
    between two units of wavelength, or between two units of frequency or energy, keeps a minimum of 0.
    """

    def convert(limit: float) -> float:
        return convert_angstroms_to_unit(convert_unit_to_angstroms(limit, values.xunit), xunit)

    xminold, xmaxold = float(values.xmin), float(values.xmax)
    if xminold > 0.0:
        limits = sorted((convert(xminold), convert(xmaxold)))
    elif convert(2.0) < convert(1.0):
        otherlimit = convert(xmaxold)
        limits = [otherlimit, max(get_default_xlimits(xunit, gamma=gamma)[1], 2.0 * otherlimit)]
    else:
        limits = [0.0, convert(xmaxold)]
    xmin, xmax = get_short_limits(*limits, mindigits=4) or (format(limit, ".10g") for limit in limits)
    return dc.replace(values, xunit=xunit, xmin=xmin, xmax=xmax, deltax="")


# the reference spectra of the list of spectra, and the rules of plotspectra for them
REFERENCE_DATA: t.Final = ReferenceData(
    kind="reference spectrum",
    folder=get_path("artistools_dir") / REFERENCE_SPECTRA_FOLDER,
    find=find_reference_spectrum_file_or_none,
    is_reference=path_is_reference_spectrum,
    styleflags=SERIES_STYLE_FLAGS,
    example="AT2017gfo",
)


def get_plot_python_code(viewer: "SpectrumViewer") -> str:
    """Return the Python code that draws the plot of the values of the viewer."""
    return get_python_code(viewer.parser, viewer.get_plot_tokens(), "plotspectra", "at.spectra.plotspectra.main")


def remove_series_lock(values: ControlValues) -> ControlValues:
    """Return the values with no --fixedionlist.

    plotspectra gives a missing --maxseriescount the length of --fixedionlist. Without the list, such a count is the
    default count, and a count that the user set stays.
    """
    return dc.replace(
        values,
        fixedionlist=(),
        countfromlist=False,
        maxseriescount=DEFAULT_MAXSERIESCOUNT if values.countfromlist else values.maxseriescount,
    )


def check_viewer_args(args: argparse.Namespace) -> None:
    """Stop when args selects an action that is not one plot of spectra. The window shows one plot only."""
    exit_for_other_actions(
        "spectra",
        {
            "--timedayslist": args.multispecplot,
            "--makevspecpol": args.makevspecpol,
            "--averagevspecpolfiles": args.averagevspecpolfiles,
            "--output-spectra": args.output_spectra,
            f"--stokesparam {args.stokesparam}": "/" in args.stokesparam,
        },
    )


def read_timestep_grid(spectra: "Sequence[str | Path]", timegrid: str, *, plotinvalidpart: bool) -> TimestepGrid:
    """Read the timesteps of the ARTIS models of the spectra, and the times that are valid for all the models.

    The time controls take the timesteps of the model of timegrid, or of the first model if timegrid names no
    model. plotspectra rejects a time outside the timesteps of a model, and a time outside the arrival times of the
    escaped packets of a model. Thus the controls stay inside the times that are valid for all the models. With
    --plotinvalidpart, plotspectra accepts all the arrival times. A reference spectrum has no timesteps.
    """
    modelfolders = get_series_model_folders([Path(path) for path in spectra])
    gridfolder = next(iter(get_artis_model_folders([Path(timegrid)] if timegrid else [])), modelfolders[0])
    tmids = get_timestep_times(gridfolder, loc="mid")
    tstarts = get_timestep_times(gridfolder, loc="start")
    tends = get_timestep_times(gridfolder, loc="end")
    timebounds = [tstarts[0], tends[-1]]
    modeltimes_of_path: dict[str, ModelTimes] = {}
    modelfoldertimes: list[tuple[Path, ModelTimes]] = []
    for path in spectra:
        for modelfolder in get_artis_model_folders([Path(path)]):
            modeltimes = get_model_times(modelfolder, plotinvalidpart=plotinvalidpart)
            modeltimes_of_path[str(path)] = modeltimes
            modelfoldertimes.append((modelfolder, modeltimes))
            timebounds = [max(timebounds[0], modeltimes.validstart), min(timebounds[1], modeltimes.validend)]
    # models with no shared valid times gave a start after the end, which the sliders cannot show
    if timebounds[0] >= timebounds[1]:
        gridtimes = next(times for folder, times in modelfoldertimes if folder == gridfolder)
        timebounds = [gridtimes.validstart, gridtimes.validend]
    twidths = get_timestep_times(gridfolder, loc="delta")
    # a different model clamps the time of a timestep to its own timestep, which can be longer and can end
    # outside the valid times of that model. Thus each model tests the time of each timestep
    validtimesteps = [
        timestep
        for timestep in range(len(tmids))
        if tstarts[timestep] >= timebounds[0]
        and tends[timestep] <= timebounds[1]
        and fits_each_model(modelfoldertimes, get_snapped_timedays_argument(tmids, tstarts, tends, timestep, timestep))
    ]
    if not validtimesteps:
        # no timestep fits each model, and plotspectra skips a model with no timestep at the time of the plot
        gridtimes = next(times for folder, times in modelfoldertimes if folder == gridfolder)
        validtimesteps = [
            timestep
            for timestep in range(len(tmids))
            if tstarts[timestep] >= gridtimes.validstart and tends[timestep] <= gridtimes.validend
        ] or list(range(len(tmids)))
    return TimestepGrid(
        modeltimes=MappingProxyType(modeltimes_of_path),
        modelfolders=tuple(modelfolders),
        gridfolder=gridfolder,
        tmids=tuple(tmids),
        tstarts=tuple(tstarts),
        tends=tuple(tends),
        twidths=tuple(twidths),
        # a constant grid or a hybrid grid of ARTIS has a different Δ ln t in each timestep, and the width mode
        # "dlogt" starts with this value
        dlogt=float(f"{math.log(tends[-1] / tstarts[0]) / len(tmids):.4g}"),
        timebounds=(timebounds[0], timebounds[1]),
        validtimesteps=tuple(validtimesteps),
        validtmids=tuple(tmids[timestep] for timestep in validtimesteps),
        hasgammaspectrum=has_gamma_spectrum(modelfolders),
        # the direction controls read the first model, e.g. for the observers of -plotvspecpol
        directionkinds=tuple(get_direction_kinds(modelfolders[0])),
        loadkey=(tuple(str(path) for path in spectra), timegrid, plotinvalidpart),
    )


class SpectrumViewer:
    """The plot of the viewer and the values of its controls.

    The window reads and changes the values, and a test can do the same without a display. Each call to draw
    makes the command from the values, then parses it and draws it with the code of plotspectra. Thus the plot
    always agrees with the command.
    """

    def __init__(self, tokens: "Sequence[str]", fig: mplfig.Figure) -> None:
        """Read the arguments of the user, and take the first values of the controls from them."""
        parser, args, startpaths, otheroptions, self.helptexts = parse_viewer_tokens(addargs, tokens, CONTROLLED_DESTS)
        # resolve_frompackets gives an emission plot a default -groupby, thus the value comes from the arguments
        givengroupby: str | None = args.groupby
        # resolve_plot_args replaces a keyword of -deltalogx with its value, and the controls keep the keyword
        givendeltalogx: float | str | None = args.deltalogx
        # -deltax and --notimeclamp also make plotspectra read the packets, thus only a --frompackets that the user
        # gave selects the packets files, and the other commands start with the automatic choice
        givesfrompackets = bool(args.frompackets)
        # with --notimeclamp, a range of days keeps its bounds, and a single time or a timestep reads a whole timestep
        givesdaysrange = args.timemin is not None or (args.timedays is not None and "-" in args.timedays)
        # resolve_plot_args gives --timemin and --timemax the range of all the models
        giventime: dict[str, t.Any] = {
            "timestep_range_str": args.timestep,
            "timemin": args.timemin,
            "timemax": args.timemax,
            "timedays_range_str": args.timedays,
        }
        # resolve_plot_args gives a missing count the length of -fixedionlist
        countfromlist = bool(args.fixedionlist) and args.maxseriescount is None
        resolve_plot_args(args)
        check_viewer_args(args)
        self.args = args
        # the results of the tests of the choices of the controls, which load_models clears. See get_choice_rejections
        self.rejections: dict[ControlValues, tuple[list[str | None], list[str | None], str | None, str | None]] = {}
        # the option that makes Auto read the packets files, for the values without the time. See get_auto_reason
        self.autoreasons: dict[ControlValues, str | None] = {}

        if not get_artis_model_folders(args.modelspecpaths):
            exit_with_error(
                "--interactive takes the time range from the timesteps of an ARTIS model, and no path names a model",
                "Give a model folder, e.g. plotspectra mymodel --interactive",
            )
        # the keys of the models are the tokens of the list of spectra. A normalised path, e.g. of "mymodel/", is a
        # different key, and the window then found no model for a row
        self.grid = read_timestep_grid(
            tuple(startpaths) or DEFAULT_SERIES_PATHS, "", plotinvalidpart=bool(args.plotinvalidpart)
        )

        self.parser = parser

        # a range of one timestep is a single time. A plot with no time starts at the middle of the time range of the
        # model
        grid = self.grid
        if args.timemin is not None and args.timemax is not None:
            centre = (args.timemin + args.timemax) / 2.0
            coversseveral = sum(args.timemin <= tmid <= args.timemax for tmid in grid.tmids) > 1
            # the interval of a single time holds the timesteps of all the models, which can differ
            isonetimestep = any(
                math.isclose(args.timemin, tstart) and math.isclose(args.timemax, tend)
                for tstart, tend in zip(grid.tstarts, grid.tends, strict=True)
            )
            keepsinterval = args.notimeclamp and (givesdaysrange or not isonetimestep)
            width = args.timemax - args.timemin if coversseveral or keepsinterval else 0.0
        else:
            # 4 significant digits of the middle timestep give a short command
            centre, width = float(f"{grid.tmids[grid.validtimesteps[len(grid.validtimesteps) // 2]]:.4g}"), 0.0

        actions = get_actions_by_flag(parser)
        self.groupbychoices = [str(choice) for choice in actions["--groupby"].choices or ()]
        self.yvariablechoices = [str(choice) for choice in actions["--yvariable"].choices or ()]
        self.defaultyscale: str = parser.get_default("defaultyscale")
        self.defaultyvariable: str = parser.get_default("yvariable")
        # the time of the command stays exact, because a rounded time can select a different timestep
        values = ControlValues(
            centre=centre,
            width=width,
            notimeclamp=bool(args.notimeclamp),
            # a continuous range of the command keeps its width in days. A continuous single time takes Δ ln t,
            # because a width of 0 reads the whole timestep, which is the clamped range
            widthmode="days" if width > 0.0 else "dlogt",
            dlogt=grid.dlogt,
            gamma=bool(args.gamma),
            xmin=format(args.xmin, ".10g"),
            xmax=format(args.xmax, ".10g"),
            xunit=args.xunit,
            logscalex=bool(args.logscalex),
            yscale=args.yscale,
            ymin="" if args.ymin is None else format(args.ymin, ".10g"),
            ymax="" if args.ymax is None else format(args.ymax, ".10g"),
            showemission=bool(args.showemission),
            showabsorption=bool(args.showabsorption),
            # None is the default grouping, thus a -groupby that names the default gives None as well
            groupby=None if givengroupby == get_default_groupby(gamma=bool(args.gamma)) else givengroupby,
            maxseriescount=args.maxseriescount,
            countfromlist=countfromlist,
            nostack=bool(args.nostack),
            deltax="" if args.deltax is None else format(args.deltax, ".10g"),
            deltalogx=(
                ""
                if givendeltalogx is None
                else givendeltalogx
                if isinstance(givendeltalogx, str)
                else format(givendeltalogx, ".10g")
            ),
            shownoise=bool(args.shownoise),
            histogram=bool(args.histogram),
            datasource="packets" if givesfrompackets else "auto",
            yvariable=args.yvariable,
            normalised=bool(args.normalised),
            hidenetspectrum=bool(args.hidenetspectrum),
            hideother=bool(args.hideother),
            emissionevent=get_emission_event(args),
            directionkind=get_direction_kind(args),
            directionbins=tuple(args.plotvspecpol or args.plotviewingangle or ()),
            usedegrees=bool(args.usedegrees),
            fixedionlist=tuple(args.fixedionlist or ()),
            spectra=tuple(startpaths) or DEFAULT_SERIES_PATHS,
            timegrid="",
            figwidthscale=args.figwidthscale,
            dpi=get_given_dpi(args, parser),
            otheroptions=otheroptions,
        )
        values = drop_hidden_emission_event(values)
        self.values = (
            self.clamp_time(values) if values.notimeclamp else self.snap(values, *get_grid_selection(self.grid, values))
        )
        # the --timedays of the command that opened the window, and the selection for which the command keeps it
        self.giventimedays = ""
        self.givenselection: SelectionKey | None = None
        if not values.notimeclamp and any(value is not None for value in giventime.values()):
            self.values = find_time_grid(self, self.values, giventime)

        self.fig = fig
        self.axes: tuple[mplax.Axes, ...] = ()
        self.residualaxis: mplax.Axes | None = None
        self.residualcounts: dict[str, int] = {}
        # the values of the plot on the screen
        self.drawnvalues: ControlValues | None = None
        # the colours of the window in Dark Mode, which the window sets and the worker thread reads
        self.darkcolours: tuple[str, str] | None = None
        # the last warning of the last plot, which the status bar shows
        self.warning = ""
        # a window can change the size of the figure, thus the size of the frames stays here
        self.figsize: tuple[float, float] = (0.0, 0.0)
        # the readout of the window reads the contributions of an emission plot from this frame
        self.dfalldata = pl.DataFrame()
        # the Measurements section shows this table of the drawn plot
        self.dfsummary = pl.DataFrame()
        # the bin width factor of the drawn plot, and the note of a keyword of -deltalogx, e.g. largestscale
        self.drawndeltalogx: float | None = None
        self.deltalogxnote = ""

    def load_models(
        self, spectra: "Sequence[str | Path]", timegrid: str = "", plotinvalidpart: bool | None = None
    ) -> None:
        """Read the ARTIS models of the spectra again, and clear the results of the tests of the choices.

        The files of the model folders give the results of the tests of the choices, e.g. a new gamma_spec.out
        after Reload Data. Thus each read of the model folders clears those results. If plotinvalidpart is None, the
        function takes --plotinvalidpart from the option table of the current values.
        """
        self.rejections.clear()
        self.autoreasons.clear()
        if plotinvalidpart is None:
            plotinvalidpart = values_give_plotinvalidpart(self.values)
        # the worker thread makes the command from the grid while the window reads the models again, e.g. for a new
        # model. One assignment of the complete grid keeps the grid of one load together
        self.grid = read_timestep_grid(spectra, timegrid, plotinvalidpart=plotinvalidpart)

    def snap(self, values: ControlValues, first: int, last: int) -> ControlValues:
        """Return the values for a time range from the middle of the first timestep to the middle of the last."""
        tmids = self.grid.tmids
        return dc.replace(
            values, centre=(tmids[first] + tmids[last]) / 2.0, width=tmids[last] - tmids[first], notimeclamp=False
        )

    def select_positions(self, values: ControlValues, positions: tuple[int, int]) -> ControlValues:
        """Return the values snapped to the time range between two positions in the valid timesteps."""
        validtimesteps = self.grid.validtimesteps
        return self.snap(values, validtimesteps[positions[0]], validtimesteps[positions[1]])

    def get_plot_tokens(self, values: ControlValues | None = None) -> list[str]:
        """Return the plotspectra arguments of the values, or of the current values if the caller gives none."""
        if values is None:
            values = self.values
        grid = self.grid
        if values.notimeclamp:
            timedays = get_timedays_argument(values.centre, values.width, grid.timebounds)
        else:
            timedays = (
                self.giventimedays
                if get_selection_key(grid, values) == self.givenselection
                else get_snapped_timedays_argument(
                    grid.tmids, grid.tstarts, grid.tends, *get_grid_selection(grid, values)
                )
            )
        options = ["-t", timedays, *get_option_tokens("--xmin", values.xmin), *get_option_tokens("--xmax", values.xmax)]
        if values.notimeclamp:
            options.append("--notimeclamp")
        if values.gamma:
            options.append("--gamma")
        if values.xunit != get_default_xunit(gamma=values.gamma):
            options += ["--xunit", values.xunit]
        if values.logscalex:
            options.append("--logscalex")
        if values.yscale != self.defaultyscale:
            options += ["--yscale", values.yscale]
        if values.ymin:
            options += get_option_tokens("--ymin", values.ymin)
        if values.ymax:
            options += get_option_tokens("--ymax", values.ymax)
        if values.showemission:
            options.append("--showemission")
        if values.showabsorption:
            options.append("--showabsorption")
        if values.groupby is not None:
            options += ["--groupby", values.groupby]
        # the count applies only to an emission or absorption plot, thus the command of a different plot leaves it
        # out. plotspectra gives a missing count the length of -fixedionlist, or DEFAULT_MAXSERIESCOUNT without a list
        defaultcount = len(values.fixedionlist) if values.fixedionlist else DEFAULT_MAXSERIESCOUNT
        # a count that the user set stays in the command, also if it equals the length of the list
        countisset = values.maxseriescount != defaultcount or (values.fixedionlist and not values.countfromlist)
        if (values.showemission or values.showabsorption) and countisset:
            options += ["--maxseriescount", str(values.maxseriescount)]
        if (values.showemission or values.showabsorption) and values.nostack:
            options.append("--nostack")
        if values.deltax:
            options += ["--deltax", values.deltax]
        if values.deltalogx:
            options += ["--deltalogx", values.deltalogx]
        if values.datasource == "packets":
            options.append("--frompackets")
        if values.yvariable != self.defaultyvariable:
            options += ["--yvariable", values.yvariable]
        for isgiven, flag in (
            (values.normalised, "--normalised"),
            (values.shownoise, "--shownoise"),
            (values.histogram, "--histogram"),
            (values.hidenetspectrum, "--hidenetspectrum"),
            (values.hideother, "--hideother"),
            (values.emissionevent == "thermal", "--use-thermalemissiontype"),
            (values.emissionevent == "sampled", "--use-sampledemissiontype"),
            (values.directionkind == "phi", "--average-over-phi-angle"),
            (values.directionkind == "theta", "--average-over-theta-angle"),
            # the angles of a direction go in the labels, thus the flag has no effect without a direction
            (values.usedegrees and bool(values.directionkind), "--usedegrees"),
        ):
            if isgiven:
                options.append(flag)
        if values.directionkind:
            directionflag = "--plotvspecpol" if values.directionkind == "vpkt" else "--plotviewingangle"
            options += [directionflag, *(str(dirbin) for dirbin in values.directionbins)]
        options += get_figure_option_tokens(values)
        # a list option takes each word that follows it, thus it comes after every other option
        if values.fixedionlist and (values.showemission or values.showabsorption):
            options += ["--fixedionlist", *values.fixedionlist]
        # a command with no path reads the model in the working folder, thus that model needs no path
        paths = [] if values.spectra == DEFAULT_SERIES_PATHS else list(values.spectra)
        return make_command_tokens([*paths, *get_option_row_tokens(values.otheroptions)], options)

    def get_command(self) -> str:
        """Return the command that draws the plot of the values."""
        return join_command(["artistools", "plotspectra", *self.get_plot_tokens()])

    def get_time_range_text(self) -> str:
        """Return the time range that the plot reads.

        A snapped range reads whole timesteps from spec.out. A continuous range reads the packets that arrive inside
        it, thus the text gives its days and its width and no timestep.
        """
        timestepmin, timestepmax, daysmin, daysmax = get_time_range(
            self.grid.gridfolder,
            timedays_range_str=get_timedays_token(self, self.values),
            clamp_to_timesteps=not self.values.notimeclamp,
        )
        return get_time_range_text(timestepmin, timestepmax, daysmin, daysmax, clamped=not self.values.notimeclamp)

    def get_nearest_position(self) -> int:
        """Return the position in the valid timesteps of the timestep with the middle nearest to the time."""
        return get_nearest_range_start(self.grid.validtmids, self.values.centre, 1)

    def get_selection_positions(self) -> tuple[int, int]:
        """Return the positions in the valid timesteps of the first and the last timestep of the time range."""
        grid = self.grid
        first, last = get_grid_selection(grid, self.values)
        return grid.validtimesteps.index(first), grid.validtimesteps.index(last)

    def step_time(self, step: int) -> ControlValues | None:
        """Return the values with the time range step timesteps later, or None past the valid timesteps.

        A continuous range takes the width of its width mode at the new time, as clamp_time gives it.
        """
        grid = self.grid
        validtimesteps = grid.validtimesteps
        if self.values.notimeclamp:
            # a continuous range keeps its width and moves its middle to the middle of the adjacent timestep
            position = self.get_nearest_position() + step
            if not 0 <= position < len(validtimesteps):
                return None
            return self.clamp_time(dc.replace(self.values, centre=float(f"{grid.tmids[validtimesteps[position]]:.4g}")))
        positions = get_stepped_range(self.get_selection_positions(), step, len(validtimesteps))
        return None if positions is None else self.select_positions(self.values, positions)

    def step_width(self, step: int) -> ControlValues:
        """Return the values with step more timesteps in the time range."""
        grid = self.grid
        if self.values.notimeclamp:
            # a step gives a width in days, thus the width mode becomes "days". A width of 0 or less stays out
            width = self.values.width + step * grid.twidths[grid.validtimesteps[self.get_nearest_position()]]
            if not float(f"{width:.3g}") > 0.0:
                return self.values
            return self.clamp_time(dc.replace(self.values, widthmode="days", width=float(f"{width:.3g}")))
        positions = get_resized_range(self.get_selection_positions(), step, len(grid.validtimesteps))
        return self.select_positions(self.values, positions)

    def move_to_end(self, *, last: bool) -> ControlValues:
        """Return the values with the time range at the first or the last valid timestep, and the same width."""
        grid = self.grid
        if self.values.notimeclamp:
            timestep = grid.validtimesteps[-1 if last else 0]
            return self.clamp_time(dc.replace(self.values, centre=float(f"{grid.tmids[timestep]:.4g}")))
        positions = get_end_range(self.get_selection_positions(), len(grid.validtimesteps), last=last)
        return self.select_positions(self.values, positions)

    def get_rejection(self, values: ControlValues) -> str | None:
        """Return why plotspectra rejects the arguments of the values, or None if it accepts them.

        This parses and checks the arguments and draws no plot, thus the window can test each choice of a control.
        A missing input file stops a plot later, and this test does not find it.
        """
        return run_command_step(lambda: self.parse_plot_args(values)[1], echo=False)

    def parse_plot_args(self, values: ControlValues) -> tuple[argparse.Namespace, str | None]:
        """Return the resolved plotspectra arguments of the values, and why the window rejects them, or None.

        A bad combination of arguments stops plotspectra, thus the caller must catch that stop.
        """
        plotargs = parse_cli_args(addargs, None, None, self.get_plot_tokens(values))
        resolve_plot_args(plotargs)
        check_viewer_args(plotargs)
        if (plotargs.showemission, plotargs.showabsorption) != (values.showemission, values.showabsorption):
            return plotargs, "A different option of the command keeps the emission plot on"
        if values.datasource == "text" and plotargs.frompacketsreason is not None:
            return plotargs, (
                f"{plotargs.frompacketsreason} needs the packets files, and the data source is Text files. Select Auto"
                " or Packets files"
            )
        return plotargs, None

    def render(self, values: ControlValues, *, quiet: bool = True) -> "Callable[[], str | None]":
        """Draw the plot of the values on a new figure, and return the function that shows it in the canvas.

        The function returns the reason for the status line if plotspectra rejects the values, and the old plot then
        stays. A worker thread can run this method, because it changes nothing that the window reads. The function
        that it returns must run in the thread of the window.
        """

        def draw(fig: mplfig.Figure) -> RenderedSpectrum | str:
            plotargs, rejection = self.parse_plot_args(values)
            if rejection is not None:
                return rejection
            _, axes, residualaxis = make_plot_figure(plotargs, fig=fig)
            residualstarts: list[int] = []
            tables = draw_plot(plotargs, axes, residualaxis, residualstarts)
            residualcounts = get_residual_counts(values.spectra, residualstarts) if residualaxis else {}
            return RenderedSpectrum(
                axes=tuple(axes),
                residualaxis=residualaxis,
                residualcounts={
                    path: count
                    for path, count in residualcounts.items()
                    if covers_timedays(path, plotargs.timedays, notimeclamp=values.notimeclamp)
                },
                dfalldata=tables[""],
                dfsummary=tables["_summary"],
                deltalogx=plotargs.deltalogx,
                deltalogxnote=plotargs.deltalogxnote,
            )

        def keep(plot: RenderedSpectrum) -> None:
            self.axes, self.residualaxis, self.residualcounts = plot.axes, plot.residualaxis, plot.residualcounts
            self.dfalldata, self.dfsummary = plot.dfalldata, plot.dfsummary
            self.drawndeltalogx, self.deltalogxnote = plot.deltalogx, plot.deltalogxnote
            self.drawnvalues = values

        return render_command(self, values, draw, keep, quiet=quiet)

    def clamp_time(self, values: ControlValues) -> ControlValues:
        """Return the values with a continuous time inside the valid times, and the width that its width mode gives.

        Each change of the values passes here, thus the width follows the time, e.g. during a drag of the time
        slider or during Play. The width is never 0, because a width of 0 reads the whole timestep.
        """
        if not values.notimeclamp:
            return values
        low, high = self.grid.timebounds
        centre = min(max(values.centre, low), high)
        widthmode = "dlogt" if values.widthmode == "days" and not values.width > 0.0 else values.widthmode
        width = values.width
        if widthmode == "dlogt":
            # this width gives (centre + width / 2) / (centre - width / 2) = exp(dlogt). The rounding never makes the
            # width larger, thus the start stays above 0
            exactwidth = 2.0 * centre * math.tanh(values.dlogt / 2.0)
            width = min(float(f"{exactwidth:.4g}"), exactwidth)
        if (centre, width, widthmode) == (values.centre, values.width, values.widthmode):
            return values
        return dc.replace(values, centre=centre, width=width, widthmode=widthmode)

    def has_direction_data(self, modelfolder: Path | str, kind: str) -> bool:
        """Return True if a model gives the plot of a direction bin of a kind with the current data source.

        The data source Auto also reads the packets files for some options, e.g. --deltax. plotspectra reads the
        packets for each direction bin of a gamma-ray spectrum, thus the files of the r-packets do not count for it.
        """
        isgammabin = self.values.gamma and kind != "vpkt"
        return model_has_direction_data(
            Path(modelfolder),
            kind,
            () if isgammabin else ("spec_res.out", "specpol_res.out"),
            "vspecpol*",
            frompackets=self.values.datasource == "packets"
            or (self.values.datasource == "auto" and (isgammabin or get_auto_reason(self, self.values) is not None)),
        )

    def get_drawn_series(self) -> tuple[str, ...]:
        """Return the contribution series of the emission plot in the order of the plot, without "Other"."""
        names: list[str] = []
        for column in self.dfalldata.columns:
            for prefix in ("emission_flambda.", "absorption_flambda."):
                name = column.removeprefix(prefix)
                if column.startswith(prefix) and name != "Other" and name not in names:
                    names.append(name)
        return tuple(names)

    def get_readout(self, x: float) -> str:
        """Return the value of each drawn spectrum at x, and the strongest emission at x for an emission plot."""
        # the controls can already hold the unit of the next plot
        values = self.drawnvalues or self.values
        xunit = get_xunit(values.xunit)
        emissioncolumns = [column for column in self.dfalldata.columns if column.startswith("emission_flambda.")]
        # the net spectrum is the first line of an emission plot, and only the legend holds its name
        netlabel = ("" if values.hidenetspectrum else "Spectrum") if emissioncolumns else None
        parts = [f"{x:.5g} {xunit.label}", *(get_line_readouts(self.axes[0], x, netlabel) if len(self.axes) else [])]
        if emissioncolumns and "lambda_angstroms" in self.dfalldata.columns:
            lambda_angstroms = convert_unit_to_angstroms(x, values.xunit)
            row = self.dfalldata.row(
                int(np.argmin(np.abs(self.dfalldata["lambda_angstroms"].to_numpy() - lambda_angstroms))), named=True
            )
            emissions = {
                column.removeprefix("emission_flambda."): float(row[column] or 0.0) for column in emissioncolumns
            }
            total = sum(value for value in emissions.values() if value > 0.0)
            # "Other" holds all the small series, thus the readout names it only if no named series emits here
            named = [name for name in emissions if name != "Other" and emissions[name] > 0.0] or list(emissions)
            strongest = max(named, key=lambda name: emissions[name])
            if total > 0.0:
                parts.append(f"strongest emission: {strongest} ({100.0 * emissions[strongest] / total:.0f}%)")
        return "   ".join(parts)


def get_continuous_values(viewer: "SpectrumViewer", values: ControlValues) -> ControlValues:
    """Return the continuous values of a snapped range, with the days of its whole timesteps.

    A snapped range reads its timesteps from the start of the first timestep to the end of the last timestep. The
    middles of the timesteps gave a range that was one timestep shorter, and a snap then lost a timestep. A range
    of one timestep takes Δ ln t, because a continuous width of 0 reads the whole timestep.
    """
    grid = viewer.grid
    first, last = get_grid_selection(grid, values)
    if first == last:
        return dc.replace(values, notimeclamp=True, centre=float(f"{values.centre:.4g}"), width=0.0, widthmode="dlogt")
    start, end = grid.tstarts[first], grid.tends[last]
    # the rounding gives a short command, and it moves each bound much less than half a timestep, thus the middle
    # of each timestep stays inside
    return dc.replace(
        values,
        notimeclamp=True,
        centre=float(f"{(start + end) / 2.0:.4g}"),
        width=float(f"{end - start:.3g}"),
        widthmode="days",
    )


def get_choice_rejections(
    viewer: "SpectrumViewer",
) -> tuple[list[str | None], list[str | None], str | None, str | None]:
    """Return why plotspectra rejects each choice of the emission controls.

    The tuple holds the reasons for:
    - each --groupby choice;
    - each emission event;
    - --showemission;
    - --showabsorption.

    Each option can cause a rejection, e.g. --shownoise, thus the cache key holds all the values except these:
    - the time;
    - the axis limits;
    - the size and the dpi of the figure;
    - the number of a bin width (the key keeps only the bin mode).
    A change of these values causes no rejection, and some of them change at each drag.
    """
    values = viewer.values
    key = dc.replace(
        values,
        centre=0.0,
        width=0.0,
        widthmode="dlogt",
        dlogt=0.0,
        xmin="",
        xmax="",
        ymin="",
        ymax="",
        figwidthscale=1.0,
        dpi=None,
        deltax="custom" if values.deltax else "",
        deltalogx=values.deltalogx if values.deltalogx in DELTALOGX_SCALES else "custom" if values.deltalogx else "",
    )
    if key not in viewer.rejections:
        groupbys = [
            None
            if choice == (values.groupby or get_default_groupby(gamma=values.gamma))
            else viewer.get_rejection(dc.replace(values, groupby=choice, showemission=True))
            for choice in viewer.groupbychoices
        ]
        # the window shows the box of the event only for an emission or absorption plot
        events = [
            None
            if emissionevent == values.emissionevent or not (values.showemission or values.showabsorption)
            else viewer.get_rejection(dc.replace(values, emissionevent=emissionevent))
            for emissionevent, _, _ in EMISSION_EVENT_ITEMS
        ]
        emission = None if values.showemission else viewer.get_rejection(dc.replace(values, showemission=True))
        absorption = None if values.showabsorption else viewer.get_rejection(dc.replace(values, showabsorption=True))
        viewer.rejections[key] = (groupbys, events, emission, absorption)
    return viewer.rejections[key]


def get_auto_reason(viewer: "SpectrumViewer", values: ControlValues) -> str | None:
    """Return the option that makes the data source Auto read the packets files, or None for the text files.

    The time does not change the files that Auto selects, thus the key of a result holds no time.
    """
    key = dc.replace(values, datasource="auto", centre=0.0, width=0.0)
    if key not in viewer.autoreasons:
        viewer.autoreasons[key] = get_packets_reason(viewer.get_plot_tokens(dc.replace(values, datasource="auto")))
    return viewer.autoreasons[key]


def get_animation_frames(viewer: "SpectrumViewer") -> "tuple[int, Callable[[int], list[str]]]":
    """Return the count of the steps of Play, from the first valid timestep to the last, and the command of each.

    The window can read new models during the export, e.g. after Add Model. The frames then mixed the timesteps of two
    grids, thus each command comes from the grid of this call. A model has a few hundred timesteps, thus the list is
    short.
    """
    values, grid = viewer.values, viewer.grid
    validtimesteps = grid.validtimesteps
    if values.notimeclamp:
        # a continuous range keeps its width and moves its middle to the middle of each timestep
        frames = [
            viewer.get_plot_tokens(viewer.clamp_time(dc.replace(values, centre=float(f"{grid.tmids[timestep]:.4g}"))))
            for timestep in validtimesteps
        ]
    else:
        frames = [
            viewer.get_plot_tokens(viewer.select_positions(values, positions))
            for positions in get_frame_ranges(viewer.get_selection_positions(), len(validtimesteps))
        ]

    return len(frames), frames.__getitem__


def get_binmode(values: ControlValues) -> str:
    """Return the item of the bins box for the values: "", "deltax", "deltalogx", or a keyword of --deltalogx."""
    if values.deltax:
        return "deltax"
    if values.deltalogx in DELTALOGX_SCALES:
        return values.deltalogx
    return "deltalogx" if values.deltalogx else ""


def get_timedays_token(viewer: SpectrumViewer, values: ControlValues) -> str:
    """Return the --timedays value of the command of the values."""
    # no option row gives a separate "-t", because get_option_row_tokens joins a single value to its flag
    tokens = viewer.get_plot_tokens(values)
    return tokens[tokens.index("-t") + 1]


def get_drawn_timesteps(modelfolder: Path, giventime: "Mapping[str, t.Any]") -> tuple[int, int] | None:
    """Return the first and the last timestep that plotspectra draws of a model, or None for a model that it skips.

    giventime holds the arguments of get_time_range that give the time, e.g. timedays_range_str.
    """
    try:
        first, last, _, _ = get_time_range(modelfolder, **giventime, clamp_to_timesteps=True)
    except ValueError:
        return None
    return None if first < 0 else (first, last)


def get_given_timedays(grid: TimestepGrid, giventime: "Mapping[str, t.Any]") -> str | None:
    """Return the time of the command as a --timedays value, or None for a command with --timestep.

    A command with no --timemax runs to the end of each model, thus the model with the latest end gives the limit.
    """
    if giventime["timedays_range_str"] is not None:
        return str(giventime["timedays_range_str"])
    if giventime["timestep_range_str"] is not None:
        return None
    timemin = 0.0 if giventime["timemin"] is None else float(giventime["timemin"])
    latestend = max(modeltimes.tend for modeltimes in grid.modeltimes.values())
    timemax = latestend if giventime["timemax"] is None else float(giventime["timemax"])
    return f"{timemin:.10g}-{timemax:.10g}"


def find_time_grid(viewer: SpectrumViewer, values: ControlValues, giventime: "Mapping[str, t.Any]") -> ControlValues:
    """Return the values on the time grid of the first model whose timesteps give the time of the command.

    The command holds no choice of "Timesteps of", and plotspectra clamps the time to the timesteps of each model.
    Thus a command from the grid of a later model gave a different time on the grid of the first model. A grid that
    gives the --timedays of the command again comes first. The next choice is a grid whose --timedays selects the same
    timesteps of each model. A short --timedays can select a different timestep of another model, and the viewer then
    keeps the time of the command in giventimedays.

    If the time is not valid for each model, the window takes the valid part of the first model that has the time. A
    warning then gives the reason.
    """
    giventimedays = get_given_timedays(viewer.grid, giventime)
    # resolve_plot_args printed the warning of a model with no timestep at this time
    with send_output(None, io.StringIO()):
        drawntimesteps = {
            modelfolder: get_drawn_timesteps(modelfolder, giventime) for modelfolder in viewer.grid.modelfolders
        }

    def selects_drawn_timesteps(timedays: str) -> bool:
        return all(
            get_drawn_timesteps(modelfolder, {"timedays_range_str": timedays}) == timesteps
            for modelfolder, timesteps in drawntimesteps.items()
        )

    exactvalues: ControlValues | None = None
    # the values of the first grid that can show all the timesteps of the command, and of the first grid with the time
    completevalues: ControlValues | None = None
    firstvalues: ControlValues | None = None
    for timegrid in dict.fromkeys(("", *list(viewer.grid.modeltimes)[1:])):
        if timegrid:
            viewer.load_models(values.spectra, timegrid)
        if (timesteps := drawntimesteps[viewer.grid.gridfolder]) is None:
            continue
        candidate = viewer.snap(dc.replace(values, timegrid=timegrid), *timesteps)
        timedays = get_timedays_token(viewer, candidate)
        if timedays == giventimedays:
            return candidate
        if exactvalues is None and selects_drawn_timesteps(timedays):
            exactvalues = candidate
        if completevalues is None and get_grid_selection(viewer.grid, candidate) == timesteps:
            completevalues = candidate
        firstvalues = firstvalues or candidate
    newvalues = exactvalues or completevalues or firstvalues or values
    viewer.load_models(values.spectra, newvalues.timegrid)
    if exactvalues is not None:
        return newvalues
    # plotspectra skips a model with no timestep in the range, thus only the other models need a valid time
    isvalid = giventimedays is not None and fits_each_model(
        [
            (modelfolder, viewer.grid.modeltimes[path])
            for path in viewer.grid.modeltimes
            for modelfolder in get_artis_model_folders([Path(path)])
            if drawntimesteps[modelfolder] is not None
        ],
        giventimedays,
    )
    if giventimedays is not None and completevalues is not None and isvalid and selects_drawn_timesteps(giventimedays):
        viewer.giventimedays, viewer.givenselection = giventimedays, get_selection_key(viewer.grid, newvalues)
        return newvalues
    if not any(drawntimesteps.values()):
        reason = "The time of the command selects no timestep of the models"
    else:
        low, high = viewer.grid.timebounds
        reason = (
            f"The time of the command is not inside the times that are valid for all the models, {low:.4g} to"
            f" {high:.4g} days"
        )
        if all(drawntimesteps.values()) and not values_give_plotinvalidpart(values):
            reason += ". --plotinvalidpart accepts each time of the models"
    # the fields of the window take only a time inside the valid times
    newvalues = viewer.snap(newvalues, *get_grid_selection(viewer.grid, newvalues))
    print_warning(f"{reason}. The window shows --timedays {get_timedays_token(viewer, newvalues)}")
    return newvalues


def covers_timedays(path: str, timedays: str, *, notimeclamp: bool) -> bool:
    """Return False for a model that plotspectra skips, because it has no timestep at the time.

    A reference spectrum gives True. A model whose folder does not exist also gives True, because nothing gives its
    times.
    """
    if path_is_reference_spectrum(path) or path_is_codecomparison(path):
        return True
    try:
        return model_covers_timedays(get_model_folder(path), timedays, clamp_to_timesteps=not notimeclamp, quiet=True)
    except FileNotFoundError:
        return True


def get_drawn_series_counts(viewer: SpectrumViewer, values: ControlValues) -> list[int]:
    """Return the count of the series that plotspectra draws for each spectrum, in the order of the command.

    The last plot gives the counts, because it can skip a model or a direction bin. A model with no timestep at the
    time of the values gives 0. For a path or for values that the last plot does not hold, the options give the count.
    Each direction bin of a model is then one series, and a reference spectrum is one series. plotspectra draws the
    angle average of a model that has no data for the direction bins.
    """

    def get_count(path: str) -> int:
        """Return the count that the options give for a path."""
        isonespectrum = (
            not values.directionbins
            or path_is_reference_spectrum(path)
            or path_is_codecomparison(path)
            or not viewer.has_direction_data(get_model_folder(path), values.directionkind)
        )
        return 1 if isonespectrum else len(values.directionbins)

    # the time only selects the models that plotspectra skips, and covers_timedays finds these
    drawncounts = get_counts_of_last_plot(
        viewer, values, spectra=(), otheroptions=(), timegrid="", centre=1.0, width=0.0, widthmode="days", dlogt=1.0
    )
    timedays = get_timedays_token(viewer, values)
    return [
        (drawncounts[path] if path in drawncounts else get_count(path))
        if covers_timedays(path, timedays, notimeclamp=values.notimeclamp)
        else 0
        for path in values.spectra
    ]


def set_models(
    viewer: SpectrumViewer, spectra: "Sequence[str]", timegrid: str, sourceindices: "Sequence[int | None] | None" = None
) -> ControlValues:
    """Read the models of a list of spectra, and return the values of the list with a time that the models have.

    timegrid names the model that gives the timesteps of the time controls, or "" for the first model. A new time
    grid, e.g. after a change of the order, keeps the middle and the count of timesteps of a snapped range. A
    continuous range keeps its days. Each series style option, e.g. --label, stays on its spectrum.
    """
    oldvalues = viewer.values
    first, last = get_grid_selection(viewer.grid, oldvalues)
    movesresiduals = names_residual_series(oldvalues.otheroptions)
    # the old time belongs to the old grid, thus get the old counts before load_models reads the models
    oldcounts = get_drawn_series_counts(viewer, oldvalues) if movesresiduals else []
    if timegrid not in spectra:
        timegrid = ""
    viewer.load_models(spectra, timegrid)
    grid = viewer.grid
    values = dc.replace(oldvalues, spectra=tuple(spectra), timegrid=timegrid)
    # a new first model can have no observers of the virtual packets, thus the kind of viewing direction can go
    if values.directionkind not in grid.directionkinds:
        values = dc.replace(values, directionkind="", directionbins=())
    if values.notimeclamp:
        values = viewer.clamp_time(values)
    else:
        values = viewer.select_positions(values, get_nearest_range(grid.validtmids, values.centre, last - first + 1))
    # the new time sets the models that the plot skips, thus the new counts come after it
    drawncounts = (oldcounts, get_drawn_series_counts(viewer, values)) if movesresiduals else None
    otheroptions = move_series_styles(oldvalues.otheroptions, oldvalues.spectra, spectra, sourceindices, drawncounts)
    return dc.replace(values, otheroptions=otheroptions)


def get_time_slider_ranges(grid: TimestepGrid, values: ControlValues) -> tuple[tuple[float, float], float, float, int]:
    """Return the ranges of the time sliders: log10 of the valid times, the widths in days and in Δ ln t, and the count.

    The upper limit of a width is a quarter of the valid times, or the width of the values if that is larger.
    """
    low, high = grid.timebounds
    return (
        (math.log10(low), math.log10(high)),
        max((high - low) / 4.0, values.width),
        max(math.log(high / low) / 4.0, values.dlogt),
        len(grid.validtimesteps),
    )


def get_icon_curve() -> "npt.NDArray[np.float64]":
    """Return the curve of the icon of the viewer, which is a spectrum with two absorption lines."""
    xvalues = np.linspace(0.1, 0.9, 200)
    return 0.72 - 0.45 * np.exp(-(((xvalues - 0.42) / 0.06) ** 2)) - 0.25 * np.exp(-(((xvalues - 0.65) / 0.09) ** 2))


# the keys and the mouse actions of the window. get_keyboard_help adds the shortcuts of the menus
KEYBOARD_HELP_ROWS: t.Final = (
    *TIME_KEY_HELP_ROWS,
    ("<b>Alt-Up</b>, <b>Alt-Down</b> in the list of spectra", "Move the spectrum up or down (Option on a Mac)"),
    ("<b>Double-click</b> a spectrum", "Set the label and the line style of the spectrum"),
    ("<b>Right-click</b> a spectrum", "Move it, set its style, use its timesteps, copy its path, or open its folder"),
    *get_plot_mouse_help_rows("x range", "default x range"),
)


def get_bin_width_text(width: float, locale: "QtCore.QLocale") -> str:
    """Return the shortest text of a bin width in the form that a number box of the locale reads.

    A German or a Spanish region reads the "." of "12.5" as a group separator, thus the box took 125 for it.
    """
    from PySide6 import QtCore

    plainlocale = QtCore.QLocale(locale)
    plainlocale.setNumberOptions(QtCore.QLocale.NumberOption.OmitGroupSeparator)
    return plainlocale.toString(width, "g", 10)


@cache
def get_bin_width_box_class() -> "type[QtWidgets.QDoubleSpinBox]":
    """Return the class of the box of the bin width. PySide keeps each class, thus all the windows share one class."""
    from PySide6 import QtWidgets

    class BinWidthSpinBox(QtWidgets.QDoubleSpinBox):
        """A box for the bin width that shows the shortest text of its value.

        The box accepts more decimals than a bin width usually has. A fixed count of decimals then shows "20.000".
        """

        @t.override
        def textFromValue(self, v: float) -> str:
            return get_bin_width_text(v, self.locale())

    return BinWidthSpinBox


def get_measurement_lines(row: "Mapping[str, t.Any]") -> list[str]:
    """Return the name, the luminosity, and the integration rule of a spectrum, from its row of the table _summary."""
    if row.get("luminosity_erg_per_s") is None:
        return [row["series"], "no point in the x range"]
    gapwidth: float = row["gap_width_angstroms"]
    return [
        row["series"],
        (
            f"luminosity {row['luminosity_erg_per_s']:.4g} erg/s from {row['lambda_min_angstroms']:.7g} to"
            f" {row['lambda_max_angstroms']:.7g} Å, {f'gaps of {gapwidth:.4g} Å' if gapwidth > 0.0 else 'no gaps'}"
        ),
        row["method"],
    ]


def add_measurement_section(
    panellayout: "QtWidgets.QVBoxLayout", show_note: "Callable[[str], None]"
) -> "Callable[[pl.DataFrame], None]":
    """Add the list of the luminosities of the drawn spectra, and return the function that shows a table _summary.

    The Copy Row button puts the selected row on the clipboard as one line of text.
    """
    from PySide6 import QtCore
    from PySide6 import QtWidgets

    _, grid = add_section(panellayout, "Measurements")
    measurementlist = QtWidgets.QListWidget()
    measurementlist.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    measurementlist.setAlternatingRowColors(True)
    copybutton = QtWidgets.QPushButton("Copy Row")
    copybutton.setToolTip("Copy the measurement of the selected spectrum to the clipboard as one line of text")
    grid.addWidget(measurementlist, 0, 0, 1, -1)
    grid.addWidget(copybutton, 1, 0, QtCore.Qt.AlignmentFlag.AlignLeft)

    def show_measurements(dfsummary: pl.DataFrame) -> None:
        measurements = [get_measurement_lines(row) for row in dfsummary.to_dicts()]
        # the list keeps its items, thus the selected row stays when a new plot has the same spectra
        while measurementlist.count() > len(measurements):
            measurementlist.takeItem(measurementlist.count() - 1)
        while measurementlist.count() < len(measurements):
            measurementlist.addItem("")
        rowheight = 3 * measurementlist.fontMetrics().lineSpacing() + 6
        for index, lines in enumerate(measurements):
            item = measurementlist.item(index)
            item.setText("\n".join(lines))
            # an item with no width of its own takes the width of the list, and Qt then shortens a long line with "…"
            item.setSizeHint(QtCore.QSize(0, rowheight))
            item.setToolTip(
                "\n".join([
                    *lines,
                    (
                        "The luminosity is 4π (1 Mpc)² ∫ f_λ dλ, with f_λ at 1 Mpc. Thus the spectrum of one direction"
                        " gives the isotropic-equivalent luminosity"
                    ),
                ])
            )
            item.setData(QtCore.Qt.ItemDataRole.UserRole, f"{lines[0]}: {'; '.join(lines[1:])}")
        if measurements and measurementlist.currentRow() < 0:
            measurementlist.setCurrentRow(0)
        copybutton.setEnabled(bool(measurements))
        shownrows = min(max(len(measurements), 1), MAX_SHOWN_MEASUREMENTS)
        measurementlist.setFixedHeight(shownrows * rowheight + 2 * measurementlist.frameWidth())

    def on_copy() -> None:
        if (item := measurementlist.currentItem()) is not None:
            copy_text(item.data(QtCore.Qt.ItemDataRole.UserRole))
            show_note("Copied the measurement")

    copybutton.clicked.connect(on_copy)
    return show_measurements


def open_window(
    tokens: "Sequence[str]", windows: "list[QtWidgets.QMainWindow]", *, newwindow: bool = True
) -> str | None:
    """Open a window of the viewer for the plotspectra arguments in tokens, or return the reason for no window.

    A new window takes the options of the Settings window that the tokens do not give. A window of the last session
    keeps its command, thus newwindow is then False.
    """
    from PySide6 import QtCore
    from PySide6 import QtGui
    from PySide6 import QtWidgets

    # the Settings window can give a new window options, e.g. -figscale, that the command does not give
    viewer = SpectrumViewer(add_default_options(make_parser(addargs), tokens) if newwindow else tokens, mplfig.Figure())

    def get_document() -> tuple[Path, str]:
        return get_model_document(viewer.values.spectra, viewer.grid.modelfolders, path_is_reference_spectrum)

    viewerwindow = start_viewer_window(APPLICATION_NAME, viewer, windows, get_document())
    if isinstance(viewerwindow, str):
        return viewerwindow
    window, canvas, plotarea, panellayout, fittimer = viewerwindow

    # each continuous slider maps its position from 0 to SLIDER_STEPS onto the range of its value
    def to_position(value: float, low: float, high: float) -> int:
        return round(SLIDER_STEPS * (min(max(value, low), high) - low) / max(high - low, 1e-300))

    def from_position(position: int, low: float, high: float) -> float:
        return low + (high - low) * position / SLIDER_STEPS

    helptexts = viewer.helptexts
    logtrange, widthmax, dlogtmax, nvalid = get_time_slider_ranges(viewer.grid, viewer.values)

    # the models and the reference spectra come first, as the light curves do in the light curve viewer. The settings
    # keep the open state of the section by its key, which the older heading of the section gave
    _, spectragrid = add_section(panellayout, "Data sources", key="Spectra")
    _, timegrid = add_section(panellayout, "Time")
    # the index of a segment: 0 snaps the time range to whole timesteps, and 1 gives --notimeclamp
    modesegments = make_segmented_control(
        ["Snap to Timesteps", "Continuous"],
        [
            "The time range holds whole timesteps, as plotspectra reads them by default",
            f"--notimeclamp: {helptexts.get('notimeclamp', '')}",
        ],
    )
    timegrid.addWidget(modesegments, 0, 0, 1, 3, QtCore.Qt.AlignmentFlag.AlignLeft)
    # a continuous range takes this box in place of the label of the width
    widthmodebox = QtWidgets.QComboBox()
    for widthmode, widthmodetext, widthmodetip in (
        (
            "dlogt",
            "Δ ln t",
            (
                "The range has ln(t_end / t_start) = Δ ln t, as the logarithmic timesteps of ARTIS do. The field gives"
                " Δ ln t, and it starts with the Δ ln t of a logarithmic grid with the timesteps of the model"
            ),
        ),
        ("days", "Δt", "Δt is a width in days. The field gives the width"),
    ):
        widthmodebox.addItem(widthmodetext, widthmode)
        widthmodebox.setItemData(widthmodebox.count() - 1, widthmodetip, QtCore.Qt.ItemDataRole.ToolTipRole)
    widthmodebox.setToolTip(
        "The rule of the width Δt of the continuous time range. Δt is never 0, because a width of 0 reads the whole"
        " timestep"
    )
    timecontrols = add_time_controls(
        timegrid,
        1,
        (
            "The middle of the time range in days. The Left key and the Right key move it to the adjacent timestep.",
            (
                'The width of the time range. With "Snap to Timesteps", the width is a count of timesteps. A'
                " continuous range takes the rule of the box on the left: a width Δ ln t in ln t, or a width Δt in"
                " days. The Up key and the Down key change the width by one timestep."
            ),
            "Move the time through the valid timesteps of the model, and start again after the last timestep (Space)",
        ),
    )
    timeslider, timeedit, widthlabel, widthslider, widthedit, timestepslabel, stepbuttons, fpsbox, playbutton = (
        timecontrols
    )
    # a continuous range takes the box of the width rule in place of the label of the width
    timegrid.addWidget(widthmodebox, 2, 0)
    # the item data of each choice is the path of a model. The value "" of ControlValues.timegrid selects the first
    # model, thus the box then shows that model
    timegridbox = QtWidgets.QComboBox()
    timegridbox.setToolTip(
        "The ARTIS model that gives the timesteps of the time controls. The first ARTIS model in the list of spectra"
        " gives them until you select a different model. The command gives the time in days, and a window that opens"
        " the command finds the model again"
    )
    timegridbox.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    timegridbox.setMinimumContentsLength(12)
    validtimeslabel = QtWidgets.QLabel()
    validtimeslabel.setToolTip(
        "The times that plotspectra accepts for all the models of the plot. Each time is inside the timesteps and"
        " inside the arrival times of the escaped packets of each model. The time controls stay inside these times"
    )
    gridrow = QtWidgets.QHBoxLayout()
    gridrow.addWidget(QtWidgets.QLabel("Timesteps of:"))
    gridrow.addWidget(timegridbox, 1)
    gridrow.addWidget(validtimeslabel)
    timegrid.addLayout(gridrow, 4, 0, 1, -1)

    # the settings keep the open state of the section by its key, which the older heading of the section gave
    # the heading gives the quantity and the unit of the x axis, e.g. "Horizontal axis: Rest-frame energy [keV]", as
    # the light curves give the time
    xheader, xgrid = add_section(panellayout, "Horizontal axis", key="x axis")
    xunitbox = QtWidgets.QComboBox()
    xunitbox.addItems(list(XUNITS))
    xunitbox.setToolTip(helptexts.get("xunit", ""))
    xscalebox = make_xscale_box(helptexts)
    add_row(xgrid, 0, [QtWidgets.QLabel("--xunit"), xunitbox, QtWidgets.QLabel("x scale:"), xscalebox])
    xrangeslider, set_xrange_positions, connect_xrange, _ = make_range_slider(SLIDER_STEPS)
    xminedit, xmaxedit = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
    # the label gives the quantity and the unit of the x axis, e.g. "Rest-frame wavelength [Å]". A new unit changes
    # the label
    xrangelabel = QtWidgets.QLabel()
    zoomtip = " Drag across the plot to select a range. Double-click the plot to get the default range."
    xrangeslider.setToolTip("The minimum and the maximum of the x axis." + zoomtip)
    for column, (widget, dest) in enumerate((
        (xrangelabel, ""),
        (xminedit, "xmin"),
        (xrangeslider, ""),
        (xmaxedit, "xmax"),
    )):
        if dest:
            widget.setFixedWidth(110)
            widget.setToolTip(helptexts.get(dest, "") + zoomtip)
        xgrid.addWidget(widget, 1, column)
    xgrid.setColumnStretch(2, 1)

    # the "Default bins" item gives no -deltax and no -deltalogx, thus plotspectra uses its own bins
    binmodebox = QtWidgets.QComboBox()
    for binmode, binmodetext, binmodetooltip in (
        ("", "Default bins", ""),
        ("deltax", "--deltax", helptexts.get("deltax", "")),
        ("deltalogx", "--deltalogx", helptexts.get("deltalogx", "")),
        *((keyword, f"--deltalogx {keyword}", helptexts.get("deltalogx", "")) for keyword in DELTALOGX_SCALES),
    ):
        binmodebox.addItem(binmodetext, binmode)
        binmodebox.setItemData(binmodebox.count() - 1, binmodetooltip, QtCore.Qt.ItemDataRole.ToolTipRole)
    binmodebox.setToolTip("The bins of a spectrum from the packets files. The text files of exspec have their own bins")

    binwidthbox = get_bin_width_box_class()()
    # each arrow step is one power of ten below the value, thus the arrows reach each bin width
    binwidthbox.setStepType(QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
    add_row(xgrid, 2, [QtWidgets.QLabel("Bins:"), binmodebox, binwidthbox])

    # the settings keep the open state of the section by its key, which the older heading of the section gave
    _, axesgrid = add_section(panellayout, "Vertical axis", key="y-axis")
    yscalebox = make_yscale_box(viewer.parser, helptexts)
    # the handlers come later in this function, thus the lambdas read them at the time of a change
    show_y_limits = add_y_limits_row(
        axesgrid,
        1,
        helptexts,
        lambda ymin, ymax: apply(dc.replace(viewer.values, ymin=ymin, ymax=ymax)),
        lambda: viewer.axes[0].get_ylim() if plot_shows_values() and len(viewer.axes) else None,
        lambda message: show_error(message),  # ruff:ignore[unnecessary-lambda]
    )
    yvariablebox = QtWidgets.QComboBox()
    yvariablebox.addItems(viewer.yvariablechoices)
    normalisedcheck = QtWidgets.QCheckBox("--normalised")
    for widget, dest in ((yvariablebox, "yvariable"), (normalisedcheck, "normalised")):
        widget.setToolTip(helptexts.get(dest, ""))
    # the index of an item: 0 for the UVOIR spectrum of the r-packets, and 1 for the gamma packets (--gamma)
    packetbox = QtWidgets.QComboBox()
    gammatooltip = f"--gamma: {helptexts.get('gamma', '')}"
    for text, tooltip in (
        ("UVOIR", "The ultraviolet, optical, and infrared (UVOIR) spectrum of the radiation packets (r-packets)"),
        ("\N{GREEK SMALL LETTER GAMMA}-rays", gammatooltip),
    ):
        packetbox.addItem(text)
        packetbox.setItemData(packetbox.count() - 1, tooltip, QtCore.Qt.ItemDataRole.ToolTipRole)
    packetbox.setToolTip(
        "The spectrum of the r-packets (UVOIR), or of the gamma packets (\N{GREEK SMALL LETTER GAMMA}-rays, --gamma)"
    )
    packetmodel = packetbox.model()
    assert isinstance(packetmodel, QtGui.QStandardItemModel)
    gammaitem = packetmodel.item(1)
    # the packets and the scale also describe the y axis, thus the three boxes share one label
    add_row(axesgrid, 0, [QtWidgets.QLabel("--yvariable"), yvariablebox, packetbox, yscalebox, normalisedcheck])
    # the histogram draws the y value of each bin, and the band gives the uncertainty of each y value
    histogramcheck = QtWidgets.QCheckBox("--histogram")
    histogramcheck.setToolTip(helptexts.get("histogram", ""))
    noisecheck = QtWidgets.QCheckBox("--shownoise")
    noisecheck.setToolTip(helptexts.get("shownoise", ""))
    add_row(axesgrid, 2, [histogramcheck, noisecheck])

    _, emissiongrid = add_section(panellayout, "Emission and absorption")
    emissioncheck = QtWidgets.QCheckBox("--showemission")
    absorptioncheck = QtWidgets.QCheckBox("--showabsorption")
    groupbybox = QtWidgets.QComboBox()
    groupbybox.addItems(viewer.groupbychoices)
    countlabel = QtWidgets.QLabel("--maxseriescount")
    countbox = QtWidgets.QSpinBox()
    countbox.setRange(1, 200)
    for widget, dest in (
        (emissioncheck, "showemission"),
        (absorptioncheck, "showabsorption"),
        (groupbybox, "groupby"),
        (countbox, "maxseriescount"),
    ):
        widget.setToolTip(helptexts.get(dest, ""))
    nostackcheck = QtWidgets.QCheckBox("--nostack")
    nostackcheck.setToolTip(helptexts.get("nostack", ""))
    lockbutton = QtWidgets.QPushButton("Lock Series")
    lockbutton.setCheckable(True)
    lockbutton.setToolTip(
        "Keep the series of the plot and their colours when the time or the x range changes. The command gives the"
        " series with --fixedionlist."
    )
    add_row(emissiongrid, 0, [emissioncheck, absorptioncheck, nostackcheck])
    hidenetcheck = QtWidgets.QCheckBox("--hidenetspectrum")
    hideothercheck = QtWidgets.QCheckBox("--hideother")
    for widget, dest in ((hidenetcheck, "hidenetspectrum"), (hideothercheck, "hideother")):
        widget.setToolTip(helptexts.get(dest, ""))
    # show_rejections gives the tooltip of each item
    emissioneventbox = QtWidgets.QComboBox()
    for emissionevent, text, _ in EMISSION_EVENT_ITEMS:
        emissioneventbox.addItem(text, emissionevent)
    # the box writes one of two flags, thus its label names no flag
    emissioneventbox.setToolTip(
        "For each packet, the selected emission sets the emission series of the packet (--use-thermalemissiontype or"
        " --use-sampledemissiontype). A shell grouping needs the position of this emission, and plotspectra does not"
        " read the position of the sampled emission (sampled_em_posx)"
    )
    emissioneventmodel = emissioneventbox.model()
    assert isinstance(emissioneventmodel, QtGui.QStandardItemModel)
    # these rows apply only to an emission or absorption plot, thus they show only for such a plot
    emissionoptions = QtWidgets.QWidget()
    emissionoptionslayout = QtWidgets.QVBoxLayout(emissionoptions)
    emissionoptionslayout.setContentsMargins(0, 0, 0, 0)
    emissionoptionslayout.setSpacing(ROW_SPACING)
    emissionoptionslayout.addLayout(
        make_row_layout([QtWidgets.QLabel("--groupby"), groupbybox, countlabel, countbox, lockbutton])
    )
    emissionoptionslayout.addLayout(
        make_row_layout([hidenetcheck, hideothercheck, QtWidgets.QLabel("Event:"), emissioneventbox])
    )
    emissiongrid.addWidget(emissionoptions, 1, 0, 1, -1)

    # the handlers come later in this function, thus the lambdas read them at the time of a change
    show_direction, set_direction_model = add_direction_section(
        panellayout,
        helptexts,
        viewer.grid.modelfolders[0],
        lambda: get_direction_choice(viewer.values),
        lambda choice: on_direction(choice),  # ruff:ignore[unnecessary-lambda]
        lambda message: show_error(message),  # ruff:ignore[unnecessary-lambda]
        viewer.has_direction_data,
    )
    show_measurements = add_measurement_section(panellayout, lambda note: show_status_note(statusbar, note))
    for box in (countbox, binwidthbox):
        # a typed number applies when the user presses Return or leaves the box, and not after each digit
        box.setKeyboardTracking(False)

    datasourcebox = QtWidgets.QComboBox()
    for text, source, tooltip in (
        ("Auto", "auto", "Read the packets files only when an option needs them"),
        ("Text files", "text", "Read the spectra and the emission files of exspec, e.g. spec.out and emission.out"),
        ("Packets files", "packets", f"--frompackets: {helptexts.get('frompackets', '')}"),
    ):
        datasourcebox.addItem(text, source)
        datasourcebox.setItemData(datasourcebox.count() - 1, tooltip, QtCore.Qt.ItemDataRole.ToolTipRole)
    datasourcebox.setToolTip(
        "The files of the plot. Auto shows in brackets the files that it selected for the current options"
    )
    datasourcemodel = datasourcebox.model()
    assert isinstance(datasourcemodel, QtGui.QStandardItemModel)
    autoitem, textitem = datasourcemodel.item(0), datasourcemodel.item(1)
    add_row(spectragrid, 2, [QtWidgets.QLabel("--frompackets"), datasourcebox])

    def on_option_rows(rows: OptionRows, undoable: bool = True) -> None:
        values = dc.replace(viewer.values, otheroptions=rows)
        # --plotinvalidpart changes the valid timesteps of the time controls, and apply clamps the time to the grid
        plotinvalidpart = values_give_plotinvalidpart(values)
        if plotinvalidpart != viewer.grid.loadkey[2]:
            viewer.load_models(values.spectra, values.timegrid, plotinvalidpart=plotinvalidpart)
            if not values.notimeclamp:
                values = viewer.snap(values, *get_grid_selection(viewer.grid, values))
        apply(values, undoable=undoable)

    commandsections, figscalebox, show_figscale = add_command_sections_with_figscale(
        viewerwindow, viewer, helptexts, CONTROLLED_DESTS | TABLE_EXCLUDED_DESTS, on_option_rows
    )
    figuresection, statusbar = commandsections.figuresection, commandsections.statusbar

    signalwidgets: list[QtWidgets.QWidget] = [
        figscalebox,
        figuresection.dpibox,
        modesegments,
        packetbox,
        timeslider,
        widthslider,
        widthmodebox,
        timegridbox,
        xrangeslider,
        xunitbox,
        yscalebox,
        xscalebox,
        emissioncheck,
        absorptioncheck,
        groupbybox,
        countbox,
        nostackcheck,
        lockbutton,
        binmodebox,
        binwidthbox,
        noisecheck,
        histogramcheck,
        datasourcebox,
        yvariablebox,
        normalisedcheck,
        hidenetcheck,
        hideothercheck,
        emissioneventbox,
    ]

    # the x slider and the step of -deltax follow the unit of the x axis, thus a new unit sets them again
    logxrange = (0.0, 1.0)
    # the x unit and the packet type of the ranges, because the default x range follows both
    rangesunit: tuple[str, bool] | None = None

    def set_xunit_ranges() -> None:
        nonlocal logxrange, rangesunit
        values = viewer.values
        defaultxmin, defaultxmax = get_default_xlimits(values.xunit, gamma=values.gamma)
        # the x slider acts on log10(x), thus its range must be above zero
        xlow = min(value for value in (float(values.xmin), defaultxmin) if value > 0.0) / 2.0
        xhigh = max(float(values.xmax), defaultxmax) * 2.0
        logxrange = (math.log10(xlow), math.log10(xhigh))
        # a step of approximately 1/1000 of the x range is correct for each x unit, e.g. 10 Å for wavelengths
        xspan = defaultxmax - defaultxmin
        deltaxstep = 10.0 ** math.floor(math.log10(xspan / 1000.0))
        # 3 more decimals than the default step let the user give a bin width that is not a multiple of the step
        decimals = max(0, -math.floor(math.log10(deltaxstep))) + 3
        binwidthranges["deltax"] = (decimals, 10.0**-decimals, round(xspan, decimals), 2.0 * deltaxstep)
        # a -deltax of a different unit is not correct for the new unit
        lastbinwidths.pop("deltax", None)
        xunit = get_xunit(values.xunit)
        xrangelabel.setText(f"{get_x_quantity_label(xunit)}:")
        xheader.setText(f"Horizontal axis: {get_x_quantity_label(xunit)}")
        binmodebox.setItemText(binmodebox.findData("deltax"), f"--deltax [{xunit.label}]")
        rangesunit = (values.xunit, values.gamma)

    # each bin mode keeps its decimals, its range, and its default width. The box keeps the last width of each mode
    binwidthranges: dict[str, tuple[int, float, float, float]] = {"deltalogx": (8, 1e-8, 1.0, 1e-3)}
    lastbinwidths: dict[str, str] = {}

    def set_binwidth_box(binmode: str) -> None:
        """Give the box of the bin width the range and the last width of a bin mode."""
        if binmode in DELTALOGX_SCALES:
            # the disabled box shows the value of the keyword in the drawn plot
            decimals, low, high, default = binwidthranges["deltalogx"]
            tooltip, width = f"The value of --deltalogx {binmode} in the plot", viewer.drawndeltalogx or default
        else:
            decimals, low, high, default = binwidthranges[binmode]
            tooltip, width = helptexts.get(binmode, ""), float(lastbinwidths.get(binmode, default))
        binwidthbox.setToolTip(tooltip)
        # setDecimals and setRange write the text again, which erases the number that the user types
        if (binwidthbox.decimals(), binwidthbox.maximum()) != (decimals, high):
            binwidthbox.setDecimals(decimals)
            binwidthbox.setRange(low, high)
        set_spin_value(binwidthbox, round(width, decimals))

    # the time sliders have one position for each valid timestep, or SLIDER_STEPS positions for a continuous time
    slidermode: bool | None = None
    # the spectra and the time grid of the models that give the ranges of the time controls
    shownmodels: tuple[tuple[str, ...], str, bool] | None = None

    def show_model_ranges() -> None:
        """Set the ranges of the time controls and the direction bins from the models of the plot, e.g. after Add Model.

        The ranges of the sliders and the direction bins came from the models of the command only.
        """
        nonlocal logtrange, widthmax, dlogtmax, nvalid, slidermode, shownmodels
        grid = viewer.grid
        logtrange, widthmax, dlogtmax, nvalid = get_time_slider_ranges(grid, viewer.values)
        # show_values sets the ranges of the sliders again, and the direction bins come from the new first model
        slidermode = None
        set_direction_model(grid.modelfolders[0])
        set_window_document(window, *get_document())
        shownmodels = grid.loadkey
        # Reload Data calls this function outside show_values, and a clear of the box without the blocker selected a
        # time grid with no model
        with QtCore.QSignalBlocker(timegridbox):
            timegridbox.clear()
            # two models can have one name, thus each choice gives the place of the model in the list of spectra
            for path, modeltimes in grid.modeltimes.items():
                timegridbox.addItem(f"{viewer.values.spectra.index(path) + 1}. {get_model_name(path)}", path)
                timegridbox.setItemData(
                    timegridbox.count() - 1, get_model_times_text(modeltimes), QtCore.Qt.ItemDataRole.ToolTipRole
                )
        low, high = grid.timebounds
        validtimeslabel.setText(f"valid {low:.4g} to {high:.4g} d")

    def set_time_mode() -> None:
        nonlocal slidermode
        continuous = viewer.values.notimeclamp
        timeslider.setRange(0, SLIDER_STEPS if continuous else nvalid - 1)
        # the first position of the width slider is one step above 0, because a width of 0 reads the whole timestep
        widthslider.setRange(1, SLIDER_STEPS if continuous else nvalid)
        widthlabel.setVisible(not continuous)
        widthmodebox.setVisible(continuous)
        slidermode = continuous

    def show_data_source(values: ControlValues) -> None:
        """Select the data source of the values, and show the files that Auto selects for the other options.

        Text files stays available while it is the source of the values, thus the user can change it in either
        direction.
        """
        reason = get_auto_reason(viewer, values)
        autoitem.setText(f"Auto ({'packets' if reason else 'text files'})")
        autoitem.setToolTip(
            f"Read the packets files, because {reason} needs them"
            if reason
            else "Read the text files of exspec. Auto reads the packets files when an option needs them"
        )
        textitem.setEnabled(reason is None or values.datasource == "text")
        textitem.setToolTip(
            f"{reason} needs the packets files"
            if reason
            else "Read the spectra and the emission files of exspec, e.g. spec.out and emission.out"
        )
        datasourcebox.setCurrentIndex(datasourcebox.findData(values.datasource))

    def show_rejections() -> None:
        """Disable each choice that plotspectra rejects, and give the reason in its tooltip."""
        groupbys, events, emission, absorption = get_choice_rejections(viewer)
        model = groupbybox.model()
        if isinstance(model, QtGui.QStandardItemModel):
            for index, reason in enumerate(groupbys):
                if (item := model.item(index)) is not None:
                    item.setEnabled(reason is None)
                    item.setToolTip(reason or "")
        values = viewer.values
        for index, ((emissionevent, _, dest), rejection) in enumerate(zip(EMISSION_EVENT_ITEMS, events, strict=True)):
            # plotspectra accepts the last thermal emission when it changes nothing, thus the window tests that case
            reason = rejection or (get_thermal_emission_reason(values) if emissionevent == "thermal" else None)
            if (item := emissioneventmodel.item(index)) is not None:
                # the current choice stays available, thus the user can switch back from it
                item.setEnabled(reason is None or emissionevent == values.emissionevent)
                item.setToolTip(
                    reason
                    or (
                        f"{get_standard_flag(f'--{dest}')}: {helptexts.get(dest, '')}"
                        if dest
                        else "The last emission or scattering of each packet"
                    )
                )
        for checkbox, reason, dest in (
            (emissioncheck, emission, "showemission"),
            (absorptioncheck, absorption, "showabsorption"),
        ):
            checkbox.setEnabled(reason is None)
            # show_flag_labels gave each tooltip its flag, and a new tooltip must keep it
            checkbox.setToolTip(reason or f"{helptexts.get(dest, '')} (--{dest})")

    def add_time_grid_parts(row: SeriesRow) -> SeriesRow:
        """Give the row of a model the times of the model, and the mark of the model that gives the time controls."""
        modeltimes = viewer.grid.modeltimes
        gridpath = get_timegrid_path(viewer.values)
        ismodel = row.path in modeltimes
        return row._replace(
            tooltip=f"{row.itemtext}\n{get_model_times_text(modeltimes[row.path])}" if ismodel else row.itemtext,
            mark=(
                (
                    "⏱",
                    (
                        "The time controls read the timesteps of this model. To use a different model, select it in"
                        ' the "Timesteps of" box or in the context menu of its row'
                    ),
                )
                if row.path == gridpath
                else None
            ),
            extraactions=(
                ("Use for the Time Controls", ismodel and row.path != gridpath, partial(on_use_timegrid, row.path)),
            ),
        )

    def show_values() -> None:
        """Show the values of the viewer on each widget, and block the signals that change the values again."""
        with blocked_signals(signalwidgets):
            values = viewer.values
            # Undo or a rejected change can give a different list of spectra, and its models have different times
            if (values.spectra, values.timegrid, values_give_plotinvalidpart(values)) != viewer.grid.loadkey:
                viewer.load_models(values.spectra, values.timegrid)
            grid = viewer.grid
            if grid.loadkey != shownmodels:
                show_model_ranges()
            if (values.xunit, values.gamma) != rangesunit:
                set_xunit_ranges()
            if values.notimeclamp != slidermode:
                set_time_mode()
            modesegments.setCurrentIndex(1 if values.notimeclamp else 0)
            timegridbox.setCurrentIndex(max(timegridbox.findData(get_timegrid_path(values)), 0))
            packetbox.setCurrentIndex(1 if values.gamma else 0)
            # the current mode stays available, thus the user can switch back from a plot that failed
            if gammaitem.isEnabled() != (gammaavailable := grid.hasgammaspectrum or values.gamma):
                gammaitem.setEnabled(gammaavailable)
                gammaitem.setToolTip(
                    gammatooltip if gammaavailable else "A model folder has no gamma_spec.out and no packet files"
                )
            stepbuttons[0].setEnabled(viewer.step_time(-1) is not None)
            stepbuttons[1].setEnabled(viewer.step_time(1) is not None)
            if values.notimeclamp:
                timeslider.setValue(to_position(math.log10(max(values.centre, grid.timebounds[0])), *logtrange))
                widthmodebox.setCurrentIndex(widthmodebox.findData(values.widthmode))
                # the field and the slider give the quantity of the width mode: Δ ln t, or a width in days
                if values.widthmode == "dlogt":
                    widthslider.setValue(to_position(values.dlogt, 0.0, dlogtmax))
                    set_edit_text(widthedit, f"{values.dlogt:g}")
                else:
                    widthslider.setValue(to_position(values.width, 0.0, widthmax))
                    set_edit_text(widthedit, f"{values.width:.2f}")
            else:
                first, last = viewer.get_selection_positions()
                timeslider.setValue((first + last) // 2)
                widthslider.setValue(last - first + 1)
                set_edit_text(widthedit, str(last - first + 1))
            set_edit_text(timeedit, f"{values.centre:.2f}")
            timestepslabel.setText(viewer.get_time_range_text())
            set_xrange_positions(
                *(
                    to_position(math.log10(max(float(limit), 10.0 ** logxrange[0])), *logxrange)
                    for limit in (values.xmin, values.xmax)
                )
            )
            set_edit_text(xminedit, values.xmin)
            set_edit_text(xmaxedit, values.xmax)
            xunitbox.setCurrentText(values.xunit)
            yscalebox.setCurrentIndex(yscalebox.findData(values.yscale))
            xscalebox.setCurrentIndex(1 if values.logscalex else 0)
            show_y_limits(values.ymin, values.ymax)
            emissioncheck.setChecked(values.showemission)
            absorptioncheck.setChecked(values.showabsorption)
            groupbybox.setCurrentText(values.groupby or get_default_groupby(gamma=values.gamma))
            set_spin_value(countbox, values.maxseriescount)
            emissionoptions.setVisible(values.showemission or values.showabsorption)
            nostackcheck.setEnabled(values.showemission or values.showabsorption)
            nostackcheck.setChecked(values.nostack)
            lockbutton.setChecked(bool(values.fixedionlist))
            lockbutton.setText(f"Lock Series ({len(values.fixedionlist)})" if values.fixedionlist else "Lock Series")
            binmode = get_binmode(values)
            binmodebox.setCurrentIndex(binmodebox.findData(binmode))
            if binmode in {"deltax", "deltalogx"}:
                lastbinwidths[binmode] = getattr(values, binmode)
            # the disabled box keeps the last -deltax, thus that width applies again when the user selects -deltax
            set_binwidth_box(binmode or "deltax")
            binwidthbox.setEnabled(binmode in {"deltax", "deltalogx"})
            show_data_source(values)
            yvariablebox.setCurrentText(values.yvariable)
            normalisedcheck.setChecked(values.normalised)
            hidenetcheck.setChecked(values.hidenetspectrum)
            noisecheck.setChecked(values.shownoise)
            histogramcheck.setChecked(values.histogram)
            hideothercheck.setChecked(values.hideother)
            emissioneventbox.setCurrentIndex(emissioneventbox.findData(values.emissionevent))
            show_direction()
            show_series_rows()
            show_figscale(values.otheroptions)
            show_command_sections(commandsections, viewer, values.otheroptions, get_plot_python_code(viewer))
            show_rejections()
        fit_canvas(canvas, viewer.figsize, plotarea)

    def after_draw(message: str | None) -> None:
        # show the note of a keyword of -deltalogx only if the status bar has no message and no warning, which are more
        # important
        if viewer.deltalogxnote and message is None and not viewer.warning:
            show_status_note(statusbar, viewer.deltalogxnote)
        # matplotlib keeps the connections of the mouse in the figure, and each plot has a new figure
        connect_mouse_to_figure()
        # a rejected plot keeps the table of the plot on the screen
        show_measurements(viewer.dfsummary)
        # -yscale auto reads the drawn values, thus only the drawn plot gives the scale that it chose
        if message is None and viewer.values.yscale == "auto" and plot_shows_values():
            show_auto_yscale(yscalebox, viewer.axes[0].get_yscale())
        # --showabsorption changes the height of the frames, thus the plot can need a new -figwidthscale
        fittimer.start()
        continue_play(message)

    queue = DrawQueue(
        window, viewer, statusbar, show_values, after_draw, render=viewer.render, keep_on_undo=keep_figwidthscale
    )
    show_error = queue.show_error
    # connect_play gives each step to the queue, and step_time and move_to_end give values that clamp_time keeps
    continue_play = connect_play(window, timecontrols, queue, partial(get_next_play_time, viewer))

    def apply(values: ControlValues, *, undoable: bool = True) -> None:
        """Give the queue the new values, with a time that the models have."""
        queue.apply(viewer.clamp_time(values), undoable=undoable)

    def on_packet_type(index: int) -> None:
        if (gamma := index == 1) != viewer.values.gamma:
            apply(set_packet_type(viewer.values, gamma=gamma))

    def on_time_mode() -> None:
        values = viewer.values
        if modesegments.currentIndex() == 1 and not values.notimeclamp:
            apply(get_continuous_values(viewer, values))
        elif modesegments.currentIndex() == 0 and values.notimeclamp:
            apply(viewer.snap(values, *get_grid_selection(viewer.grid, values)))

    def on_time(position: int) -> None:
        values = viewer.values
        if values.notimeclamp:
            centre = 10.0 ** from_position(position, *logtrange)
            apply(dc.replace(values, centre=float(f"{centre:.4g}")))
            return
        positions = get_centred_range(viewer.get_selection_positions(), position, len(viewer.grid.validtimesteps))
        apply(viewer.select_positions(values, positions))

    def get_timegrid_path(values: ControlValues) -> str:
        """Return the path of the model that gives the timesteps, which is the first model for the value ""."""
        return values.timegrid or next(iter(viewer.grid.modeltimes), "")

    def on_timegrid() -> None:
        timegridpath: str = timegridbox.currentData()
        if timegridpath != get_timegrid_path(viewer.values):
            apply(set_models(viewer, viewer.values.spectra, timegridpath))

    def on_widthmode() -> None:
        values = viewer.values
        widthmode: t.Literal["dlogt", "days"] = widthmodebox.currentData()
        # Δ ln t keeps its last value, which starts as the Δ ln t of a logarithmic grid of the model
        apply(dc.replace(values, widthmode=widthmode))

    def on_width(position: int) -> None:
        values = viewer.values
        if values.notimeclamp:
            if values.widthmode == "dlogt":
                dlogt = from_position(position, 0.0, dlogtmax)
                apply(dc.replace(values, dlogt=float(f"{dlogt:.4g}")))
            else:
                width = from_position(position, 0.0, widthmax)
                apply(dc.replace(values, width=float(f"{width:.3g}")))
            return
        firstpos, _ = viewer.get_selection_positions()
        apply(viewer.select_positions(values, get_clamped_range(firstpos, position, len(viewer.grid.validtimesteps))))

    def on_timeedit() -> None:
        # a field shows a time with two decimal places, thus only a field that the user edited gives a new value, and
        # a Return in a field with no edit keeps the time range
        timeedited, widthedited = timeedit.isModified(), widthedit.isModified()
        # a later plot can show new text in the fields only when they have no edit of the user
        timeedit.setModified(False)
        widthedit.setModified(False)
        if not (timeedited or widthedited):
            return
        values = viewer.values
        try:
            centre = read_finite_number(timeedit.text()) if timeedited else values.centre
            width = read_finite_number(widthedit.text()) if widthedited else None
        except ValueError:
            show_error("Give a number of days for the time, and a number for the width")
            return
        grid = viewer.grid
        low, high = grid.timebounds
        if not low <= centre <= high:
            show_error(f"Give a time from {low:.2f} to {high:.2f} d")
            return
        if values.notimeclamp:
            if width is None:
                newvalues = dc.replace(values, centre=centre)
            elif not width > 0.0:
                show_error("Give a width above 0. A continuous range of width 0 reads the whole timestep")
                return
            elif values.widthmode == "dlogt" and not width <= (dlogtlimit := math.log(high / low)):
                # a larger Δ ln t covers more than all the valid times, and a very large one gives a start of 0
                show_error(f"Give a Δ ln t above 0 and up to {dlogtlimit:.4g}, which covers all the valid times")
                return
            elif values.widthmode == "dlogt":
                newvalues = dc.replace(values, centre=centre, dlogt=width)
            else:
                newvalues = dc.replace(values, centre=centre, width=width)
        else:
            firstpos, lastpos = viewer.get_selection_positions()
            timestepwidth = lastpos - firstpos + 1 if width is None else round(width)
            newvalues = viewer.select_positions(values, get_nearest_range(grid.validtmids, centre, timestepwidth))
        apply(newvalues)

    plot_shows_values = partial(queue_shows_values, queue)

    def plot_has_xunit() -> bool:
        """Return True if the x axis of the plot on the screen has the unit of the controls, e.g. during Play."""
        return queue_shows_values(queue, lambda values: values.xunit)

    def set_xlimits(low: float, high: float) -> None:
        # a short number gives a short command, and a text field gives an exact value
        if not plot_has_xunit():
            show_error(WAIT_FOR_PLOT_MESSAGE)
        elif (limits := read_selected_range(low, high, "x", show_error)) is not None:
            apply(dc.replace(viewer.values, xmin=limits[0], xmax=limits[1]))

    def on_xrange(handle: int, position: int) -> None:
        """Set the limit of the handle that moved, and keep the other limit as its text field gives it.

        A position of the slider is on a fixed range with a step, thus it cannot show each limit that the user types.
        """
        # a value of 3 significant digits gives a short command
        limit = float(f"{10.0 ** from_position(position, *logxrange):.3g}")
        values = viewer.values
        if handle == 0 and limit < float(values.xmax):
            apply(dc.replace(values, xmin=format(limit, ".10g")))
        elif handle == 1 and limit > float(values.xmin):
            apply(dc.replace(values, xmax=format(limit, ".10g")))

    def on_xedit() -> None:
        xminedit.setModified(False)
        xmaxedit.setModified(False)
        try:
            low, high = read_finite_number(xminedit.text()), read_finite_number(xmaxedit.text())
        except ValueError:
            low, high = math.nan, math.nan
        if not 0.0 <= low < high:
            show_error("Give two numbers of 0 or more, with the minimum less than the maximum")
            return
        values = dc.replace(viewer.values, xmin=format(low, ".10g"), xmax=format(high, ".10g"))
        apply(values)

    def on_axes() -> None:
        values = viewer.values
        if xunitbox.currentText() != values.xunit:
            values = convert_xunit(values, xunitbox.currentText(), gamma=values.gamma)
        values = dc.replace(
            values,
            yscale=yscalebox.currentData(),
            logscalex=xscalebox.currentIndex() == 1,
            yvariable=yvariablebox.currentText(),
            normalised=normalisedcheck.isChecked(),
        )
        apply(values)

    def on_emission_options() -> None:
        """Apply the check boxes and the boxes of choices of the emission plot and of the data source.

        The boxes of --maxseriescount and of the bin width round and clamp a value, e.g. --deltax 12.34567 to 12.346.
        Thus only their own handlers read them, and a different control keeps the values of the command.
        """
        groupby = groupbybox.currentText()
        showemission = emissioncheck.isChecked()
        # -groupby colours the emission plot, thus a choice of -groupby also sets --showemission.
        # An empty --showemission check box removes the -groupby choice.
        defaultgroupby = get_default_groupby(gamma=viewer.values.gamma)
        if groupby != (viewer.values.groupby or defaultgroupby):
            showemission = True
        elif not showemission:
            groupby = defaultgroupby
        # plotspectra takes the default -groupby when the command gives none, thus the command stays short
        if groupby == defaultgroupby:
            groupby = None
        values = dc.replace(
            viewer.values,
            showemission=showemission,
            showabsorption=absorptioncheck.isChecked(),
            groupby=groupby,
            nostack=nostackcheck.isChecked(),
            datasource=datasourcebox.currentData(),
            shownoise=noisecheck.isChecked(),
            histogram=histogramcheck.isChecked(),
            hidenetspectrum=hidenetcheck.isChecked(),
            hideother=hideothercheck.isChecked(),
            emissionevent=emissioneventbox.currentData(),
        )
        values = drop_hidden_emission_event(values)
        # the labels of a locked list belong to one -groupby, thus a new -groupby removes the lock
        if groupby != viewer.values.groupby:
            values = remove_series_lock(values)
        # an emission plot draws one direction bin, thus it keeps the first selected bin
        if values.showemission or values.showabsorption:
            values = dc.replace(values, directionbins=values.directionbins[:1])
        apply(values)

    def on_count(count: int) -> None:
        apply(dc.replace(viewer.values, maxseriescount=count, countfromlist=False))

    def apply_bins(binmode: str, width: str) -> None:
        """Apply a bin mode of the bins box, and the width of the bin mode --deltax or --deltalogx."""
        apply(
            dc.replace(
                viewer.values,
                deltax=width if binmode == "deltax" else "",
                deltalogx=width if binmode == "deltalogx" else binmode if binmode in DELTALOGX_SCALES else "",
            )
        )

    def on_binwidth(width: float) -> None:
        if (binmode := get_binmode(viewer.values)) in {"deltax", "deltalogx"}:
            apply_bins(binmode, format(width, ".10g"))

    def on_binmode() -> None:
        binmode: str = binmodebox.currentData()
        # after a change from a keyword item to the -deltalogx item, the box starts at the value of the keyword. Then
        # the user can adjust it
        if (
            binmode == "deltalogx"
            and get_binmode(viewer.values) in DELTALOGX_SCALES
            and viewer.drawndeltalogx is not None
        ):
            lastbinwidths["deltalogx"] = format(viewer.drawndeltalogx, ".3g")
        # the box holds the width of the previous mode, thus it takes the width of the new mode before the values change
        with QtCore.QSignalBlocker(binwidthbox):
            set_binwidth_box(binmode or "deltax")
        # the last width of the mode is the exact text, and the box shows a rounded value
        apply_bins(binmode, lastbinwidths.get(binmode) or format(binwidthbox.value(), ".10g"))

    def get_direction_choice(values: ControlValues) -> tuple[DirectionChoice, bool]:
        """Return the viewing direction of the values, and whether the plot draws one bin, e.g. an emission plot."""
        choice = DirectionChoice(kind=values.directionkind, bins=values.directionbins, usedegrees=values.usedegrees)
        return choice, values.showemission or values.showabsorption

    def on_direction(choice: DirectionChoice) -> None:
        apply(
            dc.replace(
                viewer.values, directionkind=choice.kind, directionbins=choice.bins, usedegrees=choice.usedegrees
            )
        )

    def on_lock(checked: bool) -> None:
        if not checked:
            apply(remove_series_lock(viewer.values))
            return
        if not plot_shows_values():
            show_error(WAIT_FOR_PLOT_MESSAGE)
            return
        if not (series := viewer.get_drawn_series()):
            show_error("The plot has no series of contributions to lock")
            return
        apply(dc.replace(viewer.values, fixedionlist=series))

    def apply_spectra(spectra: "Sequence[str]", sourceindices: "Sequence[int | None] | None" = None) -> None:
        """Read the models of a new list of spectra, and apply the list with a time that the models have.

        The models of the new list can cover a shorter time, e.g. after Add Model, thus the time moves inside it.
        """
        apply(set_models(viewer, spectra, viewer.values.timegrid, sourceindices))

    def on_use_timegrid(path: str) -> None:
        apply(set_models(viewer, viewer.values.spectra, path))

    command = ViewerCommand(
        name="plotspectra",
        main=plotspectra_main,
        parser=viewer.parser,
        get_python_code=lambda: get_plot_python_code(viewer),
    )

    def on_export_animation() -> None:
        export_animation(window, queue, command, get_animation_frames(viewer), fpsbox.value())

    show_series_rows = add_series_list(
        spectragrid,
        window,
        partial(show_status_note, statusbar),
        "The ARTIS models and the observed spectra of the plot, in the order of the command. The order sets the"
        " --label and the style of each series. The time controls read the timesteps of the ARTIS model with ⏱."
        " Click the up or the down arrow, drag a row, or press Alt-Up or Alt-Down (Option on a Mac) to change the"
        " order. The command gives a file from the reference data of artistools by its name alone.",
        REFERENCE_DATA,
        SeriesListActions(
            get_paths=lambda: viewer.values.spectra,
            get_rows=lambda: viewer.values.otheroptions,
            apply_paths=apply_spectra,
            apply_rows=on_option_rows,
            show_error=show_error,
            extend_row=add_time_grid_parts,
            get_extrakey=lambda: viewer.values.timegrid,
        ),
    )

    on_reload = make_reload_handler(
        queue,
        lambda: viewer.grid.modelfolders,
        lambda: viewer.load_models(viewer.values.spectra, viewer.values.timegrid),
        show_model_ranges,
        show_error,
    )

    add_figure_actions = add_window_actions(
        window,
        windows,
        open_window,
        queue,
        command,
        figuresection,
        commandsections.copybuttons,
        KEYBOARD_HELP_ROWS,
        playbutton,
        extracallbacks={"Reload Data": on_reload, "Export Animation…": on_export_animation},
    )

    on_select_y = make_select_y_handler(
        plot_shows_values, lambda ymin, ymax: apply(dc.replace(viewer.values, ymin=ymin, ymax=ymax)), show_error
    )

    def on_plot_menu(frameindex: int, _event: t.Any) -> None:
        drawn = frameindex == 0 and plot_shows_values() and len(viewer.axes) > 0
        show_plot_menu(window, queue, viewer.axes[0] if drawn else None, add_figure_actions)

    modesegments.currentChanged.connect(on_time_mode)
    packetbox.currentIndexChanged.connect(on_packet_type)
    timeslider.valueChanged.connect(on_time)
    widthslider.valueChanged.connect(on_width)
    widthmodebox.currentIndexChanged.connect(on_widthmode)
    timeedit.editingFinished.connect(on_timeedit)
    widthedit.editingFinished.connect(on_timeedit)
    connect_xrange(on_xrange)
    xminedit.editingFinished.connect(on_xedit)
    xmaxedit.editingFinished.connect(on_xedit)
    xunitbox.currentTextChanged.connect(on_axes)
    yscalebox.currentIndexChanged.connect(on_axes)
    xscalebox.currentIndexChanged.connect(on_axes)
    emissioncheck.toggled.connect(on_emission_options)
    absorptioncheck.toggled.connect(on_emission_options)
    groupbybox.currentTextChanged.connect(on_emission_options)
    countbox.valueChanged.connect(on_count)
    nostackcheck.toggled.connect(on_emission_options)
    lockbutton.toggled.connect(on_lock)
    binmodebox.currentIndexChanged.connect(on_binmode)
    binwidthbox.valueChanged.connect(on_binwidth)
    datasourcebox.currentIndexChanged.connect(on_emission_options)
    for checkbox in (noisecheck, histogramcheck, hidenetcheck, hideothercheck):
        checkbox.toggled.connect(on_emission_options)
    emissioneventbox.currentIndexChanged.connect(on_emission_options)
    yvariablebox.currentTextChanged.connect(on_axes)
    normalisedcheck.toggled.connect(on_axes)
    timegridbox.currentIndexChanged.connect(on_timegrid)
    connect_mouse_to_figure = connect_plot_mouse(
        canvas,
        get_frames=lambda: [axis for axis in (*viewer.axes, viewer.residualaxis) if axis is not None],
        get_readout=lambda event, _frame: viewer.get_readout(event.xdata),
        readoutlabel=statusbar.readout,
        on_select=set_xlimits,
        on_reset=lambda: set_xlimits(*get_default_xlimits(viewer.values.xunit, gamma=viewer.values.gamma)),
        can_select=plot_has_xunit,
        on_select_y=on_select_y,
        on_menu=on_plot_menu,
        show_tag=make_readout_tag(canvas),
    )
    connect_time_keys(window, stepbuttons, viewer, apply)

    finish_viewer_window(
        viewerwindow,
        windows,
        viewer,
        queue,
        lambda: get_session_tokens(viewer.get_plot_tokens(), viewer.values.spectra),
    )
    show_measurements(viewer.dfsummary)
    show_values()
    return None
