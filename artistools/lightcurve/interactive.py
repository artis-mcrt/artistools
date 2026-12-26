"""Show the plot of plotlightcurves in a window with controls for the light curves, the energy rates, and the axes."""

import argparse
import contextlib
import dataclasses as dc
import math
import typing as t
from functools import partial
from pathlib import Path
from types import MappingProxyType

import matplotlib.figure as mplfig
import numpy as np
import polars as pl

from artistools.atomic import scan_nuclides
from artistools.lightcurve.core import find_bol_reflightcurve_file
from artistools.lightcurve.core import path_is_reference_lightcurve
from artistools.lightcurve.plotlightcurve import addargs
from artistools.lightcurve.plotlightcurve import ANALYTICEMISSIONCOLUMNS
from artistools.lightcurve.plotlightcurve import DEPOSITIONCHOICES
from artistools.lightcurve.plotlightcurve import DEPOSITIONCOLUMNS
from artistools.lightcurve.plotlightcurve import draw_plot
from artistools.lightcurve.plotlightcurve import drop_refused_options
from artistools.lightcurve.plotlightcurve import EMISSIONCOLUMNS
from artistools.lightcurve.plotlightcurve import ENERGYPARTICLES
from artistools.lightcurve.plotlightcurve import ENERGYRATEDESTS
from artistools.lightcurve.plotlightcurve import get_plot_lum_unit
from artistools.lightcurve.plotlightcurve import get_refused_options
from artistools.lightcurve.plotlightcurve import get_thermalisation_emission_column
from artistools.lightcurve.plotlightcurve import LumUnit
from artistools.lightcurve.plotlightcurve import main as plotlightcurves_main
from artistools.lightcurve.plotlightcurve import make_plot_figure
from artistools.lightcurve.plotlightcurve import RefusedOption
from artistools.lightcurve.plotlightcurve import resolve_plot_args
from artistools.misc import exit_with_error
from artistools.misc import folder_holds_match
from artistools.misc import get_artis_model_folders
from artistools.misc import get_model_folder
from artistools.misc import get_timestep_times
from artistools.misc import parse_cli_args
from artistools.misc import print_warning
from artistools.misc import scan_deposition
from artistools.paths import get_path
from artistools.viewertools.core import exit_for_other_actions
from artistools.viewertools.core import get_counts_of_last_plot
from artistools.viewertools.core import get_direction_choices
from artistools.viewertools.core import get_direction_kind
from artistools.viewertools.core import get_direction_kinds
from artistools.viewertools.core import get_figure_option_tokens
from artistools.viewertools.core import get_given_dpi
from artistools.viewertools.core import get_option_row_tokens
from artistools.viewertools.core import get_option_tokens
from artistools.viewertools.core import get_residual_counts
from artistools.viewertools.core import get_series_model_folders
from artistools.viewertools.core import join_command
from artistools.viewertools.core import keep_figwidthscale
from artistools.viewertools.core import make_command_tokens
from artistools.viewertools.core import make_parser
from artistools.viewertools.core import model_has_direction_data
from artistools.viewertools.core import move_series_styles
from artistools.viewertools.core import names_residual_series
from artistools.viewertools.core import OptionRows
from artistools.viewertools.core import parse_viewer_tokens
from artistools.viewertools.core import SLIDER_STEPS
from artistools.viewertools.menus import add_default_options
from artistools.viewertools.menus import add_window_actions
from artistools.viewertools.menus import set_window_document
from artistools.viewertools.menus import show_plot_menu
from artistools.viewertools.menus import ViewerCommand
from artistools.viewertools.sections import add_direction_section
from artistools.viewertools.sections import add_y_limits_row
from artistools.viewertools.sections import DirectionChoice
from artistools.viewertools.sections import make_select_y_handler
from artistools.viewertools.sections import make_xscale_box
from artistools.viewertools.sections import make_yscale_box
from artistools.viewertools.sections import read_limit_fields
from artistools.viewertools.sections import read_selected_range
from artistools.viewertools.sections import show_auto_yscale
from artistools.viewertools.series import add_series_list
from artistools.viewertools.series import DEFAULT_SERIES_PATHS
from artistools.viewertools.series import get_session_tokens
from artistools.viewertools.series import ReferenceData
from artistools.viewertools.series import SeriesListActions
from artistools.viewertools.widgets import add_row
from artistools.viewertools.widgets import add_section
from artistools.viewertools.widgets import blocked_signals
from artistools.viewertools.widgets import fit_canvas
from artistools.viewertools.widgets import get_python_code
from artistools.viewertools.widgets import make_note_label
from artistools.viewertools.widgets import make_range_slider
from artistools.viewertools.widgets import parse_command_tokens
from artistools.viewertools.widgets import set_edit_text
from artistools.viewertools.widgets import set_note_text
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
    from collections.abc import Sequence

    import matplotlib.axes as mplax
    import numpy.typing as npt
    from PySide6 import QtWidgets

# the controls of the window give these arguments, thus the command drops the values that the user typed
CONTROLLED_DESTS: t.Final = frozenset({
    # the Resolution box of the Figure section gives -dpi
    "dpi",
    # -timestep and -timedays give the time range, which the window shows as -timemin and -timemax
    "timestep",
    "timedays",
    "timemin",
    "timemax",
    "logscalex",
    "magnitude",
    "Lsun",
    "yscale",
    "logscaley",
    "ymin",
    "ymax",
    "rpkt",
    "gamma",
    "escape_type",
    "frompackets",
    "topnucs",
    "use_pellet_decay_time",
    "plotcmf",
    "plotinvalidpart",
    "deposition",
    "emission",
    "analyticemission",
    "thermalisation",
    "showbarnes",
    # the older flags of the energy rates, which the lists of particles replace
    "plotdeposition",
    "plotalphadeposition",
    "plotthermalisation",
    "plotviewingangle",
    "plotvspecpol",
    "average_over_phi_angle",
    "average_over_theta_angle",
    "usedegrees",
    "figwidthscale",
})

APPLICATION_NAME: t.Final = "artistools plotlightcurves"

# the items that the Dock icon takes: a model folder, or a file, e.g. a reference light curve, which the active window
# adds to its light curves
DOCUMENT_TYPES: t.Final = ("public.folder", "public.data")

# these options give a different action from one plot of the bolometric light curves, thus the table of the window
# does not offer them
TABLE_EXCLUDED_DESTS: t.Final = frozenset({
    "help",
    "filter",
    "colour_evolution",
    "colouratpeak",
    "brightnessattime",
    "save_angle_averaged_peakmag_risetime_delta_m15_to_file",
    "save_viewing_angle_peakmag_risetime_delta_m15_to_file",
    "make_viewing_angle_peakmag_risetime_scatter_plot",
    "make_viewing_angle_peakmag_delta_m15_scatter_plot",
    "test_viewing_angle_fit",
    "fit_white_noise",
    "include_delta_m40",
    "noerrorbars",
    "noangleaveraged",
    "plot_hesma_model",
    "legendsubplotnumber",
})

# the name of each column of the energy rates in a note
ENERGYRATENAMES: t.Final = MappingProxyType({
    "deposition": "deposition",
    "emission": "Monte Carlo emission",
    "analyticemission": "analytical emission",
    "thermalisation": "thermalisation",
})

# the text of each particle in the controls of the energy rates
PARTICLETEXTS: t.Final = MappingProxyType({
    "gamma": "\N{GREEK SMALL LETTER GAMMA}",
    "betaminus": "\N{GREEK SMALL LETTER BETA}\N{SUPERSCRIPT MINUS}",
    "betaplus": "\N{GREEK SMALL LETTER BETA}\N{SUPERSCRIPT PLUS SIGN}",
    "alpha": "\N{GREEK SMALL LETTER ALPHA}",
    "fission": "Fission",
    "total": "Total",
})

# the text of each luminosity unit of the y axis, and its flag
LUMUNITS: t.Final[tuple[tuple[LumUnit, str, str], ...]] = (
    ("erg/s", "erg/s", ""),
    ("Lsun", "L\N{SUN}", "--Lsun"),
    ("mag", "Magnitude", "--magnitude"),
)


@dc.dataclass(frozen=True, slots=True, kw_only=True)
class ControlValues:
    """The values of the controls of the viewer, which give the options of the plotlightcurves command.

    The limits of the axes keep the text of the command, and an empty limit gives no option.
    """

    timemin: str
    timemax: str
    logscalex: bool
    lumunit: LumUnit
    yscale: str
    ymin: str
    ymax: str
    # True for the light curve of the gamma packets, and False for the UVOIR light curve of the r-packets
    gamma: bool
    frompackets: bool
    topnucs: int
    usepelletdecaytime: bool
    plotcmf: bool
    plotinvalidpart: bool
    # the particles of each energy rate, in the order of DEPOSITIONCHOICES
    deposition: tuple[str, ...]
    emission: tuple[str, ...]
    analyticemission: tuple[str, ...]
    thermalisation: tuple[str, ...]
    # the curves of Barnes et al. (2016) in the thermalisation panel
    showbarnes: bool
    # the kind of viewing direction:
    # - "" for all directions;
    # - "bin" for -plotviewingangle;
    # - "phi" and "theta" for the averages;
    # - "vpkt" for -plotvspecpol.
    directionkind: str
    directionbins: tuple[int, ...]
    usedegrees: bool
    # the paths of the ARTIS models and the reference light curves, in the order of the command
    lightcurves: tuple[str, ...]
    figwidthscale: float
    # the resolution of a PNG file (-dpi), or None for the default of the command
    dpi: int | None
    otheroptions: OptionRows


# for each option that a control gives and that plotlightcurves can refuse, the function that returns the values with
# the option selected and the function that returns the values without the option
REFUSABLE_OPTIONS: t.Final[
    MappingProxyType[str, tuple["Callable[[ControlValues], ControlValues]", "Callable[[ControlValues], ControlValues]"]]
] = MappingProxyType({
    "--plotcmf": (lambda values: dc.replace(values, plotcmf=True), lambda values: dc.replace(values, plotcmf=False)),
    "--topnucs": (
        lambda values: dc.replace(values, topnucs=values.topnucs or 1),
        lambda values: dc.replace(values, topnucs=0),
    ),
    "--use-pellet-decay-time": (
        lambda values: dc.replace(values, usepelletdecaytime=True),
        lambda values: dc.replace(values, usepelletdecaytime=False),
    ),
    "--gamma": (lambda values: dc.replace(values, gamma=True), lambda values: dc.replace(values, gamma=False)),
})


def get_energy_rate_columns(modelfolders: "Sequence[Path]") -> frozenset[str]:
    """Return each column of deposition.out that at least one model of the plot gives.

    A model with no deposition.out, or with a deposition.out that does not match its timesteps, gives no column.
    plotlightcurves then stops only when the user selects an energy rate.
    """
    columns: set[str] = set()
    for modelfolder in modelfolders:
        with contextlib.suppress(FileNotFoundError, ValueError):
            columns |= set(scan_deposition(modelfolder).collect_schema().names())
    return frozenset(columns)


def get_energy_rate_column_names(dest: str, particle: str) -> tuple[str, ...]:
    """Return the columns of deposition.out that the energy rate of the particle reads, or () for no such rate."""
    if dest == "thermalisation":
        # the emission rate of fission is its deposition rate, thus its ratio reads one column
        return (
            tuple(dict.fromkeys((DEPOSITIONCOLUMNS[particle], get_thermalisation_emission_column(particle))))
            if particle in ENERGYPARTICLES
            else ()
        )
    columns = {
        "deposition": DEPOSITIONCOLUMNS,
        "emission": EMISSIONCOLUMNS,
        "analyticemission": ANALYTICEMISSIONCOLUMNS,
    }
    return (columns[dest][particle],) if particle in columns[dest] else ()


def get_drawn_series_counts(viewer: "LightCurveViewer", values: "ControlValues") -> list[int]:
    """Return the count of the curves that plotlightcurves draws for each light curve, in the order of the command.

    The last plot gives the counts, because it can skip a model or draw fewer nuclides. For a path or for values that
    it does not hold, the options give the count. A model gives its light curves and its energy rates. A reference
    light curve gives one curve. The thermalisation ratios go on a different panel, thus they do not count.
    """
    ratecolumns = [
        column
        for dest in ENERGYRATEDESTS
        if dest != "thermalisation"
        for particle in getattr(values, dest)
        for column in get_energy_rate_column_names(dest, particle)
    ]

    def get_nuclide_count(path: str) -> int:
        """Return the count of the nuclides of --topnucs. plotlightcurves draws none without nuclides.out."""
        if not values.topnucs:
            return 0
        with contextlib.suppress(FileNotFoundError):
            return min(values.topnucs, scan_nuclides(get_model_folder(path)).select(pl.len()).collect().item())
        return 0

    def get_rate_count(path: str) -> int:
        """Return the count of the energy rates that deposition.out of the model gives."""
        if not ratecolumns:
            return 0
        modelcolumns = get_energy_rate_columns([get_model_folder(path)])
        return sum(column in modelcolumns for column in ratecolumns)

    def get_count(path: str) -> int:
        """Return the count that the options give for a path."""
        if path_is_reference_lightcurve(path):
            return 1
        modelfolder = get_model_folder(path)
        bincount = 1
        if values.directionbins:
            hasdata = viewer.has_direction_data(modelfolder, values.directionkind)
            # plotlightcurves looks for the files of exspec in the model folder alone, and has_direction_data also looks
            # in the job folders
            readsbins = (
                values.directionkind == "vpkt"
                or values.frompackets
                or values.topnucs > 0
                or folder_holds_match(modelfolder, "*_res.out*")
            )
            if readsbins and not hasdata and values.directionkind != "vpkt":
                # e.g. a model with spec_res.out and no light_curve_res.out, which plotlightcurves skips
                return 0
            # plotlightcurves draws the angle average of a model that has no file of the direction bins
            bincount = len(values.directionbins) if readsbins and hasdata else 1
        lightcurvecount = bincount * (2 if values.plotcmf else 1)
        return lightcurvecount * (1 + get_nuclide_count(path)) + get_rate_count(path)

    drawncounts = get_counts_of_last_plot(viewer, values, lightcurves=(), otheroptions=())
    return [drawncounts[path] if path in drawncounts else get_count(path) for path in values.lightcurves]


def sort_particles(particles: "set[str] | Sequence[str]") -> tuple[str, ...]:
    """Return the particles in the order of the command and of the legend."""
    return tuple(particle for particle in DEPOSITIONCHOICES if particle in particles)


def check_viewer_args(args: argparse.Namespace) -> None:
    """Stop when args selects an action that is not one plot of light curves. The window shows one plot only."""
    exit_for_other_actions(
        "light curves",
        {
            "--filter": bool(args.filter),
            "--colour-evolution": args.colour_evolution is not None,
            "--colouratpeak": args.colouratpeak,
            "--brightnessattime": args.brightnessattime,
            "--save-angle-averaged-peakmag-risetime-delta-m15-to-file": (
                args.save_angle_averaged_peakmag_risetime_delta_m15_to_file
            ),
            "--save-viewing-angle-peakmag-risetime-delta-m15-to-file": (
                args.save_viewing_angle_peakmag_risetime_delta_m15_to_file
            ),
            "--make-viewing-angle-peakmag-risetime-scatter-plot": args.make_viewing_angle_peakmag_risetime_scatter_plot,
            "--make-viewing-angle-peakmag-delta-m15-scatter-plot": (
                args.make_viewing_angle_peakmag_delta_m15_scatter_plot
            ),
        },
    )


def drop_refused_start_options(args: argparse.Namespace) -> None:
    """Drop the options of the start command that plotlightcurves refuses together, as the controls of the window do.

    get_refused_options of plotlightcurves gives the rules. A change of a control drops the same options. An observer of
    the virtual packets also reads the packets, as the direction control gives it.
    """
    drop_refused_options(args, get_refused_options(args), "The window drops {flag}: {reason}")
    if args.plotvspecpol:
        args.frompackets = True


def get_plot_python_code(viewer: "LightCurveViewer") -> str:
    """Return the Python code that draws the plot of the values of the viewer."""
    return get_python_code(viewer.parser, viewer.get_plot_tokens(), "plotlightcurves", "at.lightcurve.plot")


def get_refused_reasons(viewer: "LightCurveViewer", values: ControlValues) -> dict[str, str]:
    """Return the reason for each option that plotlightcurves refuses with the other values, if the user selects it.

    A control of a refused option then shows the reason, and it takes no selection. Each option takes the other values
    as they are, because a rule can refuse two options together, e.g. --plotcmf and --use-pellet-decay-time.
    """
    return {
        option.flag: option.reason[0].upper() + option.reason[1:]
        for flag, (select_option, _) in REFUSABLE_OPTIONS.items()
        for option in viewer.get_refused_options(select_option(values))
        if option.flag == flag
    }


# the reference light curves of the list of light curves, and the rules of plotlightcurves for them. A reference light
# curve has markers and error bars, thus it has no line style
REFERENCE_DATA: t.Final = ReferenceData(
    kind="reference light curve",
    folder=get_path("artistools_dir") / "data" / "lightcurves" / "bollightcurves",
    find=find_bol_reflightcurve_file,
    is_reference=path_is_reference_lightcurve,
    styleflags=("--label", "--color", "--linewidth", "--linealpha"),
    example="AT2017gfo",
)


class RenderedLightCurve(t.NamedTuple):
    """The frames of a plot that the worker thread drew, which the window reads."""

    axis: "mplax.Axes"
    thermaxis: "mplax.Axes | None"
    residualaxis: "mplax.Axes | None"
    # the count of the residual series of each path, which is empty without a residual panel
    residualcounts: dict[str, int]


class LoadedModels(t.NamedTuple):
    """The ARTIS models of the light curves, and the values of the controls that the models give.

    The viewer replaces the whole object, thus a worker thread that reads it one time sees the models of one load.
    """

    modelfolders: tuple[Path, ...]
    # the start of the first timestep and the end of the last timestep of all the models
    timebounds: tuple[float, float]
    energyratecolumns: frozenset[str]
    directionkinds: tuple[str, ...]
    # the tokens of the list of light curves that the viewer read the models from
    lightcurves: tuple[str, ...]


def read_loaded_models(lightcurves: "Sequence[str | Path]") -> LoadedModels:
    """Read the times and the columns of deposition.out of the ARTIS models of the light curves.

    The time controls cover the timesteps of all the models. A reference light curve has no model.
    """
    modelfolders = get_series_model_folders(lightcurves)
    return LoadedModels(
        modelfolders=tuple(modelfolders),
        timebounds=(
            min(float(get_timestep_times(modelfolder, loc="start")[0]) for modelfolder in modelfolders),
            max(float(get_timestep_times(modelfolder, loc="end")[-1]) for modelfolder in modelfolders),
        ),
        energyratecolumns=get_energy_rate_columns(modelfolders),
        # the direction controls read the first model, e.g. for the observers of -plotvspecpol
        directionkinds=tuple(get_direction_kinds(modelfolders[0])),
        lightcurves=tuple(str(path) for path in lightcurves),
    )


class LightCurveViewer:
    """The plot of the viewer and the values of its controls.

    The window reads and changes the values, and a test can do the same without a display. Each call to draw
    makes the command from the values, then parses it and draws it with the code of plotlightcurves. Thus the plot
    always agrees with the command.
    """

    def __init__(self, tokens: "Sequence[str]", fig: mplfig.Figure) -> None:
        """Read the arguments of the user, and take the first values of the controls from them."""
        parser, args, startpaths, otheroptions, self.helptexts = parse_viewer_tokens(addargs, tokens, CONTROLLED_DESTS)
        # True while the viewer gave --frompackets to the observers of the virtual packets. See set_direction
        self.observerfrompackets = bool(args.plotvspecpol) and not args.frompackets
        # a different action, e.g. --brightnessattime, stops the window before it drops the refused options. The error
        # then names the action
        check_viewer_args(args)
        # the table keeps the rows of the other options, thus a refused option must also leave the table
        refusedflags = {option.flag for option in get_refused_options(args)}
        otheroptions = tuple(row for row in otheroptions if row[0] not in refusedflags)
        drop_refused_start_options(args)
        resolve_plot_args(args)
        if args.rpkt and args.gamma:
            print_warning(
                "The window shows the UVOIR light curve or the gamma-ray light curve, and not both. It starts with the"
                " UVOIR light curve"
            )
        self.args = args

        if not get_artis_model_folders(args.modelpath):
            exit_with_error(
                "--interactive takes the time range and the energy rates from an ARTIS model, and no path names a"
                " model",
                "Give a model folder, e.g. plotlightcurves mymodel --interactive",
            )
        self.models = read_loaded_models(args.modelpath)

        self.parser = parser

        self.defaultyscale: str = parser.get_default("defaultyscale")
        directionkind = get_direction_kind(args)
        directionbins = tuple(args.plotvspecpol or args.plotviewingangle or ())
        if -2 in directionbins and directionkind:
            # -plotviewingangle -2 selects each direction bin, and the window shows a check box for each one
            directionbins = tuple(
                dirbin
                for dirbin, _ in get_direction_choices(
                    self.models.modelfolders[0], directionkind, usedegrees=args.usedegrees
                )
            )
        self.values = ControlValues(
            timemin="" if args.timemin is None else format(args.timemin, ".10g"),
            timemax="" if args.timemax is None else format(args.timemax, ".10g"),
            logscalex=bool(args.logscalex),
            lumunit=get_plot_lum_unit(args),
            # the window gives a magnitude no scale control, thus a log scale of the command would trap an empty plot
            yscale=self.defaultyscale if get_plot_lum_unit(args) == "mag" else args.yscale,
            ymin="" if args.ymin is None else format(args.ymin, ".10g"),
            ymax="" if args.ymax is None else format(args.ymax, ".10g"),
            gamma=bool(args.gamma) and not args.rpkt,
            frompackets=bool(args.frompackets) and not args.topnucs,
            topnucs=args.topnucs,
            usepelletdecaytime=bool(args.use_pellet_decay_time),
            plotcmf=bool(args.plotcmf),
            plotinvalidpart=bool(args.plotinvalidpart),
            deposition=tuple(args.deposition),
            emission=tuple(args.emission),
            analyticemission=tuple(args.analyticemission),
            thermalisation=tuple(args.thermalisation),
            showbarnes=bool(args.showbarnes),
            directionkind=directionkind,
            directionbins=directionbins,
            usedegrees=bool(args.usedegrees),
            lightcurves=tuple(startpaths) or DEFAULT_SERIES_PATHS,
            figwidthscale=args.figwidthscale,
            dpi=get_given_dpi(args, parser),
            otheroptions=otheroptions,
        )

        self.fig = fig
        self.axis: mplax.Axes | None = None
        self.thermaxis: mplax.Axes | None = None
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

    def load_models(self, lightcurves: "Sequence[str | Path]") -> None:
        """Read the ARTIS models of the light curves again, e.g. after a change of the list of light curves."""
        self.models = read_loaded_models(lightcurves)

    def get_plot_tokens(self, values: ControlValues | None = None) -> list[str]:
        """Return the plotlightcurves arguments of the values, or of the current values if the caller gives none."""
        if values is None:
            values = self.values
        options: list[str] = []
        for flag, limit in (
            ("--timemin", values.timemin),
            ("--timemax", values.timemax),
            ("--ymin", values.ymin),
            ("--ymax", values.ymax),
        ):
            if limit:
                options += get_option_tokens(flag, limit)
        options += [flag for unit, _, flag in LUMUNITS if unit == values.lumunit and flag]
        if values.yscale != self.defaultyscale:
            options += ["--yscale", values.yscale]
        # plotlightcurves draws the UVOIR light curve when the command gives no --gamma
        if values.gamma:
            options.append("--gamma")
        # -topnucs reads the packets without --frompackets
        if values.topnucs:
            options += ["--topnucs", str(values.topnucs)]
        for isgiven, flag in (
            (values.logscalex, "--logscalex"),
            (values.frompackets and not values.topnucs, "--frompackets"),
            (values.usepelletdecaytime, "--use-pellet-decay-time"),
            (values.plotcmf, "--plotcmf"),
            (values.plotinvalidpart, "--plotinvalidpart"),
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
        # the curves go in the thermalisation panel, thus the flag has no effect without the panel
        if values.showbarnes and values.thermalisation:
            options.append("--showbarnes")
        # a list option takes each word that follows it, thus the lists of particles come after every other option
        for dest in ENERGYRATEDESTS:
            if particles := getattr(values, dest):
                options += [f"--{dest}", *particles]
        # a command with no path reads the model in the working folder, thus that model needs no path
        paths = [] if values.lightcurves == DEFAULT_SERIES_PATHS else list(values.lightcurves)
        return make_command_tokens([*paths, *get_option_row_tokens(values.otheroptions)], options)

    def get_command(self) -> str:
        """Return the command that draws the plot of the values."""
        return join_command(["artistools", "plotlightcurves", *self.get_plot_tokens()])

    def get_refused_options(self, values: ControlValues) -> list[RefusedOption]:
        """Return the options of the values that plotlightcurves refuses together with a different option."""
        args = parse_command_tokens(self.parser, self.get_plot_tokens(values))
        return [] if args is None else get_refused_options(args)

    def drop_refused_options(self, values: ControlValues) -> ControlValues:
        """Return the values without the options that plotlightcurves refuses together with a different option.

        The direction controls give each average over the angles with its direction bins, thus only the other options
        need a control value here.
        """
        for option in self.get_refused_options(values):
            if option.flag in REFUSABLE_OPTIONS:
                _, drop_option = REFUSABLE_OPTIONS[option.flag]
                values = drop_option(values)
        return values

    def set_direction(self, values: ControlValues, choice: DirectionChoice) -> ControlValues:
        """Return the values with the viewing direction of choice, without the options that plotlightcurves refuses.

        The observers of the virtual packets need the packets files, thus the viewer gives them --frompackets. A
        different direction then reads the light curve files again, unless the user selected the packets files.
        """
        newvalues = dc.replace(
            values, directionkind=choice.kind, directionbins=choice.bins, usedegrees=choice.usedegrees
        )
        if choice.kind == "vpkt" and values.directionkind != "vpkt":
            self.observerfrompackets = not values.frompackets
            newvalues = dc.replace(newvalues, frompackets=True)
        elif choice.kind != "vpkt" and values.directionkind == "vpkt" and self.observerfrompackets:
            newvalues = dc.replace(newvalues, frompackets=False)
        return self.drop_refused_options(newvalues)

    def has_direction_data(self, modelfolder: Path | str, kind: str) -> bool:
        """Return True if a model gives the plot of a direction bin of a kind with the current data source.

        ARTIS writes no light curve of the gamma packets for each direction bin, thus only the packets files give it.
        The observers of the virtual packets always read the packets, thus that kind takes --frompackets. --topnucs
        also reads the packets.
        """
        return model_has_direction_data(
            Path(modelfolder),
            kind,
            () if self.values.gamma else ("light_curve_res.out",),
            "",
            frompackets=self.values.frompackets or self.values.topnucs > 0 or kind == "vpkt",
        )

    def get_energy_rate_reason(self, dest: str, particle: str) -> str | None:
        """Return why no model of the plot gives an energy rate of a particle, or None if a model gives it."""
        columns = get_energy_rate_column_names(dest, particle)
        if not columns:
            return f"--{dest} takes no {particle}, because ARTIS writes no such rate in deposition.out"
        if missing := [column for column in columns if column not in self.models.energyratecolumns]:
            return f"No model of the plot gives {' or '.join(missing)} in deposition.out"
        return None

    def render(self, values: ControlValues, *, quiet: bool = True) -> "Callable[[], str | None]":
        """Draw the plot of the values on a new figure, and return the function that shows it in the canvas.

        The function returns the reason for the status line if plotlightcurves rejects the values, and the old plot
        then stays. A worker thread can run this method, because it changes nothing that the window reads. The
        function that it returns must run in the thread of the window.
        """

        def draw(fig: mplfig.Figure) -> RenderedLightCurve:
            plotargs = parse_cli_args(addargs, None, None, self.get_plot_tokens(values))
            resolve_plot_args(plotargs)
            check_viewer_args(plotargs)
            _, axis, thermaxis, residualaxis = make_plot_figure(plotargs, fig=fig)
            residualstarts: list[int] = []
            draw_plot(plotargs, axis, thermaxis, residualaxis, residualstarts)
            return RenderedLightCurve(
                axis=axis,
                thermaxis=thermaxis,
                residualaxis=residualaxis,
                residualcounts=get_residual_counts(values.lightcurves, residualstarts) if residualaxis else {},
            )

        def keep(plot: RenderedLightCurve) -> None:
            self.axis, self.thermaxis, self.residualaxis, self.residualcounts = plot
            self.drawnvalues = values

        return render_command(self, values, draw, keep, quiet=quiet)

    def get_frames(self) -> "list[mplax.Axes]":
        """Return the frames of the plot on the screen, from the top to the bottom."""
        return [axis for axis in (self.axis, self.residualaxis, self.thermaxis) if axis is not None]


def get_readout(x: float, frame: "mplax.Axes") -> str:
    """Return the time and the value of each drawn series of the frame at the time x."""
    return "   ".join([f"{x:.4g} d", *get_line_readouts(frame, x)])


def get_icon_curve() -> "npt.NDArray[np.float64]":
    """Return the curve of the icon of the viewer, which is a light curve with a fast rise and a slow decline."""
    xvalues = np.linspace(0.0, 1.0, 200)
    curve = (xvalues / 0.2) ** 2 * np.exp(2.0 * (1.0 - xvalues / 0.2) / 2.0)
    return np.asarray(0.15 + 0.7 * curve / float(curve.max()), dtype=np.float64)


# the keys and the mouse actions of the window. get_keyboard_help adds the shortcuts of the menus
KEYBOARD_HELP_ROWS: t.Final = (
    ("<b>Alt-Up</b>, <b>Alt-Down</b> in the list of light curves", "Move the light curve up or down (Option on a Mac)"),
    ("<b>Double-click</b> a light curve", "Set the label and the line style of the light curve"),
    ("<b>Right-click</b> a light curve", "Move it, set its style, copy its path, or open its folder"),
    *get_plot_mouse_help_rows("time range", "full time range"),
)


def open_window(
    tokens: "Sequence[str]", windows: "list[QtWidgets.QMainWindow]", *, newwindow: bool = True
) -> str | None:
    """Open a window of the viewer for the plotlightcurves arguments in tokens, or return the reason for no window."""
    from PySide6 import QtCore
    from PySide6 import QtWidgets

    # the Settings window can give a new window options, e.g. -figscale, that the command does not give
    # a window of the last session keeps its command, and a new window takes the options of the Settings window
    viewer = LightCurveViewer(
        add_default_options(make_parser(addargs), tokens) if newwindow else tokens, mplfig.Figure()
    )

    def get_document() -> tuple[Path, str]:
        return get_model_document(viewer.values.lightcurves, viewer.models.modelfolders, path_is_reference_lightcurve)

    viewerwindow = start_viewer_window(APPLICATION_NAME, viewer, windows, get_document())
    if isinstance(viewerwindow, str):
        return viewerwindow
    window, canvas, plotarea, panellayout, fittimer = viewerwindow
    helptexts = viewer.helptexts

    # the settings keep the open state of the section by its key, which the older heading of the section gave
    _, lightcurvegrid = add_section(panellayout, "Data sources", key="Light curves")
    # the index of an item: 0 for the UVOIR light curve of the r-packets, and 1 for the gamma packets (--gamma)
    packetbox = QtWidgets.QComboBox()
    for text, tooltip in (
        ("UVOIR", "The ultraviolet, optical, and infrared (UVOIR) light curve of the radiation packets (r-packets)"),
        ("\N{GREEK SMALL LETTER GAMMA}-rays", f"--gamma: {helptexts.get('gamma', '')}"),
    ):
        packetbox.addItem(text)
        packetbox.setItemData(packetbox.count() - 1, tooltip, QtCore.Qt.ItemDataRole.ToolTipRole)
    packetbox.setToolTip(
        "The light curve of the r-packets (UVOIR), or of the gamma packets (\N{GREEK SMALL LETTER GAMMA}-rays, --gamma)"
    )
    # the index of an item: 0 reads the light curve files of ARTIS, and 1 reads the packets files (--frompackets)
    datasourcebox = QtWidgets.QComboBox()
    for text, tooltip in (
        ("Text files", "Read light_curve.out, gamma_light_curve.out, and light_curve_res.out"),
        ("Packets files", f"--frompackets: {helptexts.get('frompackets', '')}"),
    ):
        datasourcebox.addItem(text)
        datasourcebox.setItemData(datasourcebox.count() - 1, tooltip, QtCore.Qt.ItemDataRole.ToolTipRole)
    topnucsbox = QtWidgets.QSpinBox()
    # the box must hold each -topnucs of a command, thus its maximum is far above a useful number of nuclides
    topnucsbox.setRange(0, 9999)
    topnucsbox.setSpecialValueText("none")
    topnucsbox.setToolTip(f"--topnucs: {helptexts.get('topnucs', '')}. The option reads the packets files")
    topnucsbox.setKeyboardTracking(False)
    pelletcheck = QtWidgets.QCheckBox("--use-pellet-decay-time")
    cmfcheck = QtWidgets.QCheckBox("--plotcmf")
    invalidcheck = QtWidgets.QCheckBox("--plotinvalidpart")
    for widget, dest in ((cmfcheck, "plotcmf"), (invalidcheck, "plotinvalidpart")):
        widget.setToolTip(helptexts.get(dest, ""))
    add_row(
        lightcurvegrid, 2, [QtWidgets.QLabel("Packets:"), packetbox, QtWidgets.QLabel("--frompackets"), datasourcebox]
    )
    add_row(lightcurvegrid, 3, [QtWidgets.QLabel("--topnucs"), topnucsbox, pelletcheck])
    add_row(lightcurvegrid, 4, [cmfcheck, invalidcheck])

    # the key keeps the open or closed state that the settings saved under the old heading
    _, timegrid = add_section(panellayout, "Horizontal axis: Time [d]", key="Time [d]")
    timerangeslider, set_timerange_positions, connect_timerange, _ = make_range_slider(SLIDER_STEPS)
    timeminedit, timemaxedit = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
    zoomtip = " Drag across the plot to select a range. Double-click the plot to get the full range."
    timerangeslider.setToolTip("The minimum and the maximum of the time axis." + zoomtip)
    for column, (widget, dest) in enumerate((
        (timeminedit, "timemin"),
        (timerangeslider, ""),
        (timemaxedit, "timemax"),
    )):
        if dest:
            assert isinstance(widget, QtWidgets.QLineEdit)
            widget.setFixedWidth(110)
            widget.setPlaceholderText("auto")
            widget.setToolTip(helptexts.get(dest, "") + zoomtip)
        timegrid.addWidget(widget, 0, column)
    timegrid.setColumnStretch(1, 1)
    xscalebox = make_xscale_box(helptexts)
    add_row(timegrid, 1, [QtWidgets.QLabel("x scale:"), xscalebox])

    _, ygrid = add_section(panellayout, "Vertical axis", key="y axis")
    lumunitbox, yscalebox = QtWidgets.QComboBox(), make_yscale_box(viewer.parser, helptexts)
    for unit, text, flag in LUMUNITS:
        lumunitbox.addItem(text, unit)
        lumunitbox.setItemData(
            lumunitbox.count() - 1,
            f"{flag}: {helptexts.get(flag.lstrip('-'), '')}" if flag else "The luminosity in erg/s",
            QtCore.Qt.ItemDataRole.ToolTipRole,
        )
    lumunitbox.setToolTip("The unit of the luminosity and of the energy rates")
    add_row(ygrid, 0, [QtWidgets.QLabel("Unit:"), lumunitbox, QtWidgets.QLabel("--yscale"), yscalebox])
    # the handlers come later in this function, thus the lambdas read them at the time of a change
    show_y_limits = add_y_limits_row(
        ygrid,
        1,
        helptexts,
        lambda ymin, ymax: apply(dc.replace(viewer.values, ymin=ymin, ymax=ymax)),
        lambda: viewer.axis.get_ylim() if plot_shows_values() and viewer.axis is not None else None,
        lambda message: show_error(message),  # ruff:ignore[unnecessary-lambda]
    )

    # the handlers come later in this function, thus the lambdas read them at the time of a change
    show_direction, set_direction_model = add_direction_section(
        panellayout,
        helptexts,
        viewer.models.modelfolders[0],
        lambda: (get_direction_choice(viewer.values), False),
        lambda choice: on_direction(choice),  # ruff:ignore[unnecessary-lambda]
        lambda message: show_error(message),  # ruff:ignore[unnecessary-lambda]
        viewer.has_direction_data,
    )

    _, energygrid = add_section(panellayout, "Energy rates")
    # a check box for each particle and each energy rate. The columns of deposition.out decide which ones are on
    energychecks: dict[tuple[str, str], QtWidgets.QCheckBox] = {}
    energyheaders = {
        "deposition": ("Deposition", "The deposition rate: the energy that the particles give to the ejecta"),
        "emission": (
            "Monte Carlo",
            "The Monte Carlo emission rate, which ARTIS counts at the decays of the pellets in the model",
        ),
        "analyticemission": (
            "Analytical",
            "The analytical emission rate, which ARTIS calculates from the decay rates of the nuclides",
        ),
        "thermalisation": (
            "Thermalisation",
            (
                "The deposition rate over the emission rate, in a panel below the light curves. The positrons take"
                " the analytical emission rate"
            ),
        ),
    }
    # the two emission rates share one heading above their own headings, thus both columns are clearly emission rates
    emissionheader = QtWidgets.QLabel("Emission rate")
    emissionheader.setToolTip("The energy that the decays give to each particle (--emission and --analyticemission)")
    energygrid.addWidget(emissionheader, 0, 2, 1, 2, QtCore.Qt.AlignmentFlag.AlignHCenter)
    for column, dest in enumerate(ENERGYRATEDESTS, start=1):
        text, tooltip = energyheaders[dest]
        header = QtWidgets.QLabel(text)
        header.setToolTip(f"{tooltip} (--{dest})")
        energygrid.addWidget(header, 1, column, QtCore.Qt.AlignmentFlag.AlignHCenter)
        # the columns share the width of the section, thus each check box is under the middle of its heading
        energygrid.setColumnStretch(column, 1)
    for row, particle in enumerate(DEPOSITIONCHOICES, start=2):
        particlelabel = QtWidgets.QLabel(PARTICLETEXTS[particle])
        particlelabel.setToolTip(f"The word {particle} of the command")
        energygrid.addWidget(particlelabel, row, 0)
        for column, dest in enumerate(ENERGYRATEDESTS, start=1):
            if not get_energy_rate_column_names(dest, particle):
                continue
            check = QtWidgets.QCheckBox()
            check.setAccessibleName(f"--{dest} {particle}")
            # the grid has no text in a cell, thus the check box takes the middle of its column
            energygrid.addWidget(check, row, column, QtCore.Qt.AlignmentFlag.AlignHCenter)
            energychecks[dest, particle] = check
    barnescheck = QtWidgets.QCheckBox("--showbarnes")
    add_row(energygrid, len(DEPOSITIONCHOICES) + 2, [barnescheck])
    # a grey box shows its reason only in its tooltip, thus a note under the grid gives each reason
    unavailablenote = make_note_label()
    energygrid.addWidget(unavailablenote, len(DEPOSITIONCHOICES) + 3, 0, 1, -1)

    def on_option_rows(rows: OptionRows, undoable: bool = True) -> None:
        apply(dc.replace(viewer.values, otheroptions=rows), undoable=undoable)

    commandsections, figscalebox, show_figscale = add_command_sections_with_figscale(
        viewerwindow, viewer, helptexts, CONTROLLED_DESTS | TABLE_EXCLUDED_DESTS, on_option_rows
    )
    figuresection, statusbar = commandsections.figuresection, commandsections.statusbar

    signalwidgets: list[QtWidgets.QWidget] = [
        figscalebox,
        figuresection.dpibox,
        packetbox,
        datasourcebox,
        topnucsbox,
        pelletcheck,
        cmfcheck,
        invalidcheck,
        *energychecks.values(),
        barnescheck,
        timerangeslider,
        xscalebox,
        lumunitbox,
        yscalebox,
    ]

    # the time slider acts on log10(t) over the times of the models
    logtrange = (0.0, 1.0)
    shownmodels: tuple[str, ...] | None = None

    def show_model_ranges() -> None:
        """Set the range of the time slider and the direction bins from the models of the plot, e.g. after Add Model."""
        nonlocal logtrange, shownmodels
        logtrange = (math.log10(max(viewer.models.timebounds[0], 1e-3)), math.log10(viewer.models.timebounds[1]))
        # the direction bins come from the new first model
        set_direction_model(viewer.models.modelfolders[0])
        set_window_document(window, *get_document())
        shownmodels = viewer.models.lightcurves

    def to_position(value: float) -> int:
        low, high = logtrange
        return round(SLIDER_STEPS * (min(max(math.log10(max(value, 1e-300)), low), high) - low) / max(high - low, 1e-9))

    def from_position(position: int) -> float:
        low, high = logtrange
        return float(10.0 ** (low + (high - low) * position / SLIDER_STEPS))

    def show_values() -> None:
        """Show the values of the viewer on each widget, and block the signals that change the values again."""
        with blocked_signals(signalwidgets):
            values = viewer.values
            # Undo or a rejected change can give a different list of light curves, and its models have different times
            if values.lightcurves != viewer.models.lightcurves:
                viewer.load_models(values.lightcurves)
            if viewer.models.lightcurves != shownmodels:
                show_model_ranges()
            show_series_rows()
            packetbox.setCurrentIndex(1 if values.gamma else 0)
            # -topnucs reads the packets, thus the box shows that and takes no choice
            datasourcebox.setCurrentIndex(1 if values.frompackets or values.topnucs else 0)
            datasourcebox.setEnabled(not values.topnucs)
            datasourcebox.setToolTip(
                "--topnucs reads the packets files"
                if values.topnucs
                else "The files of the light curves of the ARTIS models"
            )
            set_spin_value(topnucsbox, values.topnucs)
            # the command refuses an option together with a different option, thus ask it about each option
            refusedreasons = get_refused_reasons(viewer, values)
            packetbox.setItemData(
                1,
                refusedreasons.get("--gamma", f"--gamma: {helptexts.get('gamma', '')}"),
                QtCore.Qt.ItemDataRole.ToolTipRole,
            )
            topnucsreason = refusedreasons.get("--topnucs")
            topnucsbox.setEnabled(topnucsreason is None)
            topnucsbox.setToolTip(
                topnucsreason or f"--topnucs: {helptexts.get('topnucs', '')}. The option reads the packets files"
            )
            pelletcheck.setChecked(values.usepelletdecaytime)
            pelletreason = refusedreasons.get("--use-pellet-decay-time")
            pelletcheck.setEnabled(pelletreason is None or values.usepelletdecaytime)
            # show_flag_labels gave each tooltip its flag, and a new tooltip must keep it
            pelletcheck.setToolTip(
                pelletreason or f"{helptexts.get('use_pellet_decay_time', '')} (--use-pellet-decay-time)"
            )
            cmfcheck.setChecked(values.plotcmf)
            cmfreason = refusedreasons.get("--plotcmf")
            cmfcheck.setEnabled(cmfreason is None or values.plotcmf)
            cmfcheck.setToolTip(cmfreason or f"{helptexts.get('plotcmf', '')} (--plotcmf)")
            invalidcheck.setChecked(values.plotinvalidpart)
            unavailable: list[str] = []
            for (dest, particle), check in energychecks.items():
                ischecked = particle in getattr(values, dest)
                check.setChecked(ischecked)
                reason = viewer.get_energy_rate_reason(dest, particle)
                # a rate that the plot has stays available, thus the user can remove it
                check.setEnabled(reason is None or ischecked)
                check.setToolTip(reason or f"--{dest} {particle}: {helptexts.get(dest, '')}")
                if reason is not None:
                    unavailable.append(f"• {PARTICLETEXTS[particle]} {ENERGYRATENAMES[dest]}: {reason}")
            set_note_text(
                unavailablenote,
                f"The models give no data for the {len(unavailable)} grey"
                f" {'box' if len(unavailable) == 1 else 'boxes'}."
                if unavailable
                else "",
                "\n".join(unavailable),
            )
            barnescheck.setChecked(values.showbarnes)
            # Barnes et al. (2016) give the curves of the gamma rays, the electrons, and the alpha particles
            hasbarnescurve = any(particle in values.thermalisation for particle in ("gamma", "betaminus", "alpha"))
            barnescheck.setEnabled(hasbarnescurve or values.showbarnes)
            barnescheck.setToolTip(
                f"{helptexts.get('showbarnes', '')} (--showbarnes)"
                if hasbarnescurve
                else (
                    "Select the thermalisation of gamma, betaminus, or alpha first. Barnes et al. (2016) give only"
                    " these"
                )
            )
            set_timerange_positions(
                to_position(float(values.timemin) if values.timemin else viewer.models.timebounds[0]),
                to_position(float(values.timemax) if values.timemax else viewer.models.timebounds[1]),
            )
            set_edit_text(timeminedit, values.timemin)
            set_edit_text(timemaxedit, values.timemax)
            xscalebox.setCurrentIndex(1 if values.logscalex else 0)
            lumunitbox.setCurrentIndex(lumunitbox.findData(values.lumunit))
            yscalebox.setCurrentIndex(yscalebox.findData(values.yscale))
            # a magnitude is a logarithm already, thus plotlightcurves gives it no log scale
            yscalebox.setEnabled(values.lumunit != "mag")
            show_y_limits(values.ymin, values.ymax)
            show_direction()
            show_figscale(values.otheroptions)
            show_command_sections(commandsections, viewer, values.otheroptions, get_plot_python_code(viewer))
        fit_canvas(canvas, viewer.figsize, plotarea)

    def after_draw(message: str | None) -> None:
        # matplotlib keeps the connections of the mouse in the figure, and each plot has a new figure
        connect_mouse_to_figure()
        # -yscale auto reads the drawn values, thus only the drawn plot gives the scale that it chose
        if message is None and viewer.values.yscale == "auto" and plot_shows_values() and viewer.axis is not None:
            show_auto_yscale(yscalebox, viewer.axis.get_yscale())
        # a new panel changes the height of the figure, thus the plot can need a new -figwidthscale
        fittimer.start()

    queue = DrawQueue(
        window, viewer, statusbar, show_values, after_draw, render=viewer.render, keep_on_undo=keep_figwidthscale
    )
    apply, show_error = queue.apply, queue.show_error

    plot_shows_values = partial(queue_shows_values, queue)

    def on_series() -> None:
        topnucs = topnucsbox.value()
        # while -topnucs is set, the box shows the packets files, thus the values keep the choice of the user
        frompackets = viewer.values.frompackets if viewer.values.topnucs else datasourcebox.currentIndex() == 1
        readspackets = frompackets or bool(topnucs)
        values = dc.replace(
            viewer.values,
            gamma=packetbox.currentIndex() == 1,
            frompackets=frompackets,
            topnucs=topnucs,
            usepelletdecaytime=pelletcheck.isChecked(),
            plotcmf=cmfcheck.isChecked(),
            plotinvalidpart=invalidcheck.isChecked(),
        )
        # the observers of the virtual packets need the packets files
        if values.directionkind == "vpkt" and not readspackets:
            values = dc.replace(values, directionkind="", directionbins=())
        # e.g. only the packets give the decay time of a pellet, thus plotlightcurves refuses it with the text files
        apply(viewer.drop_refused_options(values))

    def get_checked_particles(dest: str) -> tuple[str, ...]:
        return sort_particles({
            particle for (checkdest, particle), check in energychecks.items() if checkdest == dest and check.isChecked()
        })

    def on_energy_rates() -> None:
        apply(
            dc.replace(
                viewer.values,
                deposition=get_checked_particles("deposition"),
                emission=get_checked_particles("emission"),
                analyticemission=get_checked_particles("analyticemission"),
                thermalisation=get_checked_particles("thermalisation"),
                showbarnes=barnescheck.isChecked(),
            )
        )

    def set_time_limits(low: float, high: float) -> None:
        # a short number gives a short command, and a text field gives an exact value
        if (limits := read_selected_range(low, high, "time", show_error)) is not None:
            apply(dc.replace(viewer.values, timemin=limits[0], timemax=limits[1]))

    def on_timerange(handle: int, position: int) -> None:
        """Set the limit of the handle that moved, and keep the other limit as its text field gives it."""
        limit = float(f"{from_position(position):.3g}")
        values = viewer.values
        high = float(values.timemax) if values.timemax else viewer.models.timebounds[1]
        low = float(values.timemin) if values.timemin else viewer.models.timebounds[0]
        if handle == 0 and limit < high:
            apply(dc.replace(values, timemin=format(limit, ".10g")))
        elif handle == 1 and limit > low:
            apply(dc.replace(values, timemax=format(limit, ".10g")))

    def on_timeedit() -> None:
        timefields = [(timeminedit, "--timemin"), (timemaxedit, "--timemax")]
        if (limits := read_limit_fields(timefields, show_error)) is not None:
            apply(dc.replace(viewer.values, timemin=limits[0], timemax=limits[1]))

    def on_axes() -> None:
        lumunit: LumUnit = lumunitbox.currentData()
        values = viewer.values
        # the limits of a luminosity do not apply to a magnitude, and the reverse
        if lumunit != values.lumunit:
            values = dc.replace(values, ymin="", ymax="")
        # a magnitude is a logarithm already, and a log scale of its negative values gives no plot
        yscale = viewer.defaultyscale if lumunit == "mag" else yscalebox.currentData()
        values = dc.replace(values, lumunit=lumunit, yscale=yscale, logscalex=xscalebox.currentIndex() == 1)
        apply(viewer.drop_refused_options(values))

    def get_direction_choice(values: ControlValues) -> DirectionChoice:
        return DirectionChoice(kind=values.directionkind, bins=values.directionbins, usedegrees=values.usedegrees)

    def on_direction(choice: DirectionChoice) -> None:
        apply(viewer.set_direction(viewer.values, choice))

    def apply_lightcurves(lightcurves: "Sequence[str]", sourceindices: "Sequence[int | None] | None" = None) -> None:
        """Read the models of a new list of light curves, and apply the list."""
        viewer.load_models(lightcurves)
        oldvalues = viewer.values
        values = dc.replace(oldvalues, lightcurves=tuple(lightcurves))
        # a new first model can have no data for a kind of viewing direction, e.g. the observers of the virtual packets.
        # set_direction also removes the --frompackets that the viewer gave to the observers
        if values.directionkind not in viewer.models.directionkinds:
            values = viewer.set_direction(values, DirectionChoice(kind="", bins=(), usedegrees=values.usedegrees))
        drawncounts = (
            (get_drawn_series_counts(viewer, oldvalues), get_drawn_series_counts(viewer, values))
            if names_residual_series(oldvalues.otheroptions)
            else None
        )
        # each series style option, e.g. --label, stays on its light curve
        otheroptions = move_series_styles(
            oldvalues.otheroptions, oldvalues.lightcurves, lightcurves, sourceindices, drawncounts
        )
        apply(dc.replace(values, otheroptions=otheroptions))

    show_series_rows = add_series_list(
        lightcurvegrid,
        window,
        partial(show_status_note, statusbar),
        "The ARTIS models and the reference light curves of the plot, in the order of the command. The order sets the"
        " --label and the style of each series. Click the up or the down arrow, drag a row, or press Alt-Up or Alt-Down"
        " (Option on a Mac) to change the order. The command gives a file from the reference data of artistools by its"
        " name alone.",
        REFERENCE_DATA,
        SeriesListActions(
            get_paths=lambda: viewer.values.lightcurves,
            get_rows=lambda: viewer.values.otheroptions,
            apply_paths=apply_lightcurves,
            apply_rows=on_option_rows,
            show_error=show_error,
        ),
    )

    on_reload = make_reload_handler(
        queue,
        lambda: viewer.models.modelfolders,
        lambda: viewer.load_models(viewer.values.lightcurves),
        show_model_ranges,
        show_error,
    )

    command = ViewerCommand(
        name="plotlightcurves",
        main=plotlightcurves_main,
        parser=viewer.parser,
        get_python_code=lambda: get_plot_python_code(viewer),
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
        None,
        extracallbacks={"Reload Data": on_reload},
    )

    on_select_y = make_select_y_handler(
        plot_shows_values, lambda ymin, ymax: apply(dc.replace(viewer.values, ymin=ymin, ymax=ymax)), show_error
    )

    def on_plot_menu(frameindex: int, _event: t.Any) -> None:
        drawn = frameindex == 0 and plot_shows_values()
        # a magnitude is a logarithm already, thus its axis has no choice of scale
        hasyscale = viewer.values.lumunit != "mag"
        show_plot_menu(window, queue, viewer.axis if drawn else None, add_figure_actions, hasyscale=hasyscale)

    for checkbox in (pelletcheck, cmfcheck, invalidcheck):
        checkbox.toggled.connect(on_series)
    packetbox.currentIndexChanged.connect(on_series)
    datasourcebox.currentIndexChanged.connect(on_series)
    topnucsbox.valueChanged.connect(on_series)
    for check in energychecks.values():
        check.toggled.connect(on_energy_rates)
    barnescheck.toggled.connect(on_energy_rates)
    connect_timerange(on_timerange)
    timeminedit.editingFinished.connect(on_timeedit)
    timemaxedit.editingFinished.connect(on_timeedit)
    xscalebox.currentIndexChanged.connect(on_axes)
    lumunitbox.currentIndexChanged.connect(on_axes)
    yscalebox.currentIndexChanged.connect(on_axes)
    connect_mouse_to_figure = connect_plot_mouse(
        canvas,
        get_frames=viewer.get_frames,
        get_readout=lambda event, frame: get_readout(event.xdata, frame),
        readoutlabel=statusbar.readout,
        on_select=set_time_limits,
        on_reset=lambda: apply(dc.replace(viewer.values, timemin="", timemax="")),
        can_select=plot_shows_values,
        on_select_y=on_select_y,
        on_menu=on_plot_menu,
        show_tag=make_readout_tag(canvas),
    )

    finish_viewer_window(
        viewerwindow,
        windows,
        viewer,
        queue,
        lambda: get_session_tokens(viewer.get_plot_tokens(), viewer.values.lightcurves),
    )
    show_values()
    return None
