"""Build a viewer window around its figure, and draw the plot in a worker thread."""

import dataclasses as dc
import math
import time
import traceback
import typing as t
from functools import partial
from pathlib import Path
from types import MappingProxyType

import numpy as np
from matplotlib.transforms import IdentityTransform

from artistools.misc import clear_reload_caches
from artistools.misc import folder_is_artis_model
from artistools.misc import is_remote_path
from artistools.misc import on_model_host
from artistools.misc import path_is_codecomparison
from artistools.misc import print_error
from artistools.misc import print_warning
from artistools.misc import resolve_modelpath
from artistools.plottools import apply_dark_colours
from artistools.plottools import DARKMODE_COLOURS
from artistools.plottools import ExponentLabelFormatter
from artistools.plottools import LABELWIDTH_INCHES
from artistools.plottools import make_room_at_sides
from artistools.plottools import make_room_for_title
from artistools.plottools import plain_label
from artistools.plottools import RIGHTMARGIN_INCHES
from artistools.viewertools.application import add_recent_model
from artistools.viewertools.application import clear_field_error
from artistools.viewertools.application import get_edited_field
from artistools.viewertools.application import get_settings
from artistools.viewertools.application import get_window_setting_keys
from artistools.viewertools.application import is_live
from artistools.viewertools.application import make_central_splitter
from artistools.viewertools.application import make_window
from artistools.viewertools.application import mark_field_error
from artistools.viewertools.core import find_option_action
from artistools.viewertools.core import FIT_MILLISECONDS
from artistools.viewertools.core import FIT_TOLERANCE
from artistools.viewertools.core import fix_title_position
from artistools.viewertools.core import get_first_line
from artistools.viewertools.core import get_fitted_figwidthscale
from artistools.viewertools.core import run_command_step
from artistools.viewertools.core import run_command_step_with_warning
from artistools.viewertools.core import SIDEBAR_WIDTH
from artistools.viewertools.core import UNDO_LIMIT
from artistools.viewertools.core import UNDO_MERGE_SECONDS
from artistools.viewertools.menus import add_figure_section
from artistools.viewertools.menus import FigureSection
from artistools.viewertools.menus import follow_colour_scheme
from artistools.viewertools.menus import get_dark_plot_colours
from artistools.viewertools.menus import set_window_document
from artistools.viewertools.menus import show_figure_in_canvas
from artistools.viewertools.sections import make_figscale_box
from artistools.viewertools.widgets import add_copy_box
from artistools.viewertools.widgets import add_row
from artistools.viewertools.widgets import add_section
from artistools.viewertools.widgets import align_section_labels
from artistools.viewertools.widgets import fit_canvas
from artistools.viewertools.widgets import get_menu_shortcut_texts
from artistools.viewertools.widgets import make_option_table
from artistools.viewertools.widgets import make_plot_area
from artistools.viewertools.widgets import make_sidebar
from artistools.viewertools.widgets import make_status_bar
from artistools.viewertools.widgets import make_timer
from artistools.viewertools.widgets import set_command_text
from artistools.viewertools.widgets import set_plot_busy
from artistools.viewertools.widgets import set_spin_value
from artistools.viewertools.widgets import show_plot_area_state
from artistools.viewertools.widgets import show_plot_banner
from artistools.viewertools.widgets import show_status_message
from artistools.viewertools.widgets import StatusBar

if t.TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence
    from concurrent.futures import Future

    import matplotlib.axes as mplax
    import matplotlib.figure as mplfig
    import numpy.typing as npt
    from matplotlib.axis import Axis
    from matplotlib.backend_bases import FigureCanvasBase
    from matplotlib.backend_bases import MouseEvent
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.lines import Line2D
    from matplotlib.transforms import Transform
    from PySide6 import QtCore
    from PySide6 import QtWidgets

    from artistools.misc import SuggestingArgumentParser
    from artistools.viewertools.core import OptionRows
    from artistools.viewertools.core import PlotValues


@on_model_host
def clear_output_caches_of_model(modelfolder: Path, estimatorsonly: bool) -> None:
    """Clear the caches of the output files on the host of a model, e.g. of spec.out.

    For a local model, the function clears the caches of this process. With estimatorsonly, the function clears only
    the caches of the estimators and the NLTE populations, thus the caches of the other viewers stay. The files of the
    input of a model stay the same, e.g. input.txt and model.txt, thus their caches stay.
    """
    del modelfolder
    clear_reload_caches(("estimators",) if estimatorsonly else ("estimators", "output"))


def reload_models(
    queue: "DrawQueue[t.Any]",
    modelfolders: "Sequence[Path | str]",
    on_reloaded: "Callable[[], None]",
    show_error: "Callable[[str], None]",
    *,
    estimatorsonly: bool = False,
    read_models: "Callable[[], None] | None" = None,
) -> None:
    """Clear the caches of the models in the worker thread, then call on_reloaded and draw the plot again.

    The user reloads the models e.g. while ARTIS writes more timesteps. The caches of this process and of the host of
    a remote model hold old data, thus the function clears both. The reload waits for the plot in progress, and a new
    plot waits for the reload. read_models reads the models again in the worker thread, because a conversion of new
    text files can take minutes. on_reloaded runs in the window thread, e.g. to give the controls the new ranges.
    """

    def read() -> None:
        missingfolders = [
            str(modelfolder)
            for modelfolder in modelfolders
            if not (
                is_remote_path(modelfolder) or path_is_codecomparison(modelfolder) or folder_is_artis_model(modelfolder)
            )
        ]
        if missingfolders:
            msg = f"These folders hold no input.txt of an ARTIS model: {', '.join(missingfolders)}"
            # the controls of the window read the caches, thus the caches stay when no model is there to read again
            if len(missingfolders) == len(modelfolders):
                raise FileNotFoundError(msg)
            print_warning(f"{msg}. The viewer reloads the other models")
        clear_reload_caches(("estimators",) if estimatorsonly else ("estimators", "output"))
        # the call above cleared the caches of this process, thus only the host of a remote model has caches to clear
        for modelfolder in modelfolders:
            if is_remote_path(modelfolder):
                clear_output_caches_of_model(Path(modelfolder), estimatorsonly)
        if read_models is not None:
            read_models()

    def on_done(message: str | None) -> None:
        if message is not None:
            show_error(f"The viewer cannot reload the models: {message}")
            return
        # an error in the thread of the window, e.g. for a folder that went away, showed only in the terminal
        if (message := run_command_step(on_reloaded, quiet=False)) is not None:
            show_error(f"The viewer cannot reload the models: {message}")
            return
        queue.redraw()

    if not queue.run_task(lambda: run_command_step(read, quiet=False), "Reload in progress...", on_done):
        show_error("A different task is in progress. Reload the models after it")


def make_reload_handler(
    queue: "DrawQueue[t.Any]",
    get_modelfolders: "Callable[[], Sequence[Path | str]]",
    load_models: "Callable[[], None]",
    show_model_ranges: "Callable[[], None]",
    show_error: "Callable[[str], None]",
) -> "Callable[[], None]":
    """Return the action that reads the models again, e.g. while ARTIS writes more timesteps, and draws the plot."""

    def on_reload() -> None:
        def show_reloaded_models() -> None:
            load_models()
            show_model_ranges()

        reload_models(queue, get_modelfolders(), show_reloaded_models, show_error)

    return on_reload


class ViewerWindow(t.NamedTuple):
    """The parts of a window of a viewer that start_viewer_window makes."""

    window: "QtWidgets.QMainWindow"
    canvas: "FigureCanvasQTAgg"
    plotarea: "QtWidgets.QWidget"
    # the layout of the sidebar, which takes the sections of the viewer
    panellayout: "QtWidgets.QVBoxLayout"
    # the timer that starts a new fit of the width of the figure when a resize stops
    fittimer: "QtCore.QTimer"


def get_model_document(
    paths: "Sequence[str]", modelfolders: "Sequence[Path]", is_reference: "Callable[[str], bool]"
) -> tuple[Path, str]:
    """Return the folder of the first model, and the title of the window, which gives the name of each model.

    A command with no path reads the model of the working folder, thus modelfolders then gives the name.
    """
    names = [resolve_modelpath(path).name for path in paths if not is_reference(path)]
    return modelfolders[0], ", ".join(names or [resolve_modelpath(modelfolders[0]).name])


def start_viewer_window(
    applicationname: str,
    viewer: "PlotViewer[t.Any]",
    windows: "list[QtWidgets.QMainWindow]",
    document: tuple[Path, str],
) -> ViewerWindow | str:
    """Make the window of a viewer with its first plot, the plot area, and the sidebar.

    document gives the folder of the model and the title of the window. A first plot that the command rejects gives
    its reason and no window. The terminal shows the whole error. If no other window is open, the process stops.
    """
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

    window = make_window(applicationname)
    set_window_document(window, *document)
    canvas = FigureCanvasQTAgg(viewer.fig)
    viewer.darkcolours = get_dark_plot_colours()
    if (message := draw_values(viewer, quiet=False)) is not None:
        if not windows:
            raise SystemExit(1)
        return message
    windows.append(window)
    add_recent_model(document[0])
    fittimer = make_timer(window, FIT_MILLISECONDS)

    def on_resize() -> None:
        fit_canvas(canvas, viewer.figsize, plotarea)
        # a new plot can take a few seconds, thus the plot takes the new shape only when the resize stops
        fittimer.start()

    plotarea = make_plot_area(canvas, on_resize)
    sidebar, panellayout = make_sidebar()
    make_central_splitter(window, plotarea, sidebar)
    return ViewerWindow(window=window, canvas=canvas, plotarea=plotarea, panellayout=panellayout, fittimer=fittimer)


class CommandSections(t.NamedTuple):
    """The last sections of a window of a viewer: the figure, the other options, the command, and the Python code."""

    figuresection: FigureSection
    # the function that shows new rows in the table of the other options
    set_option_rows: "Callable[[OptionRows], None]"
    commandtext: "QtWidgets.QPlainTextEdit"
    pythontext: "QtWidgets.QPlainTextEdit"
    copybuttons: "tuple[QtWidgets.QPushButton, QtWidgets.QPushButton]"
    statusbar: StatusBar


def add_command_sections(
    viewerwindow: ViewerWindow,
    viewer: "PlotViewer[t.Any]",
    parser: "SuggestingArgumentParser",
    table: "tuple[Collection[str], OptionRows, Callable[[OptionRows], None]]",
) -> CommandSections:
    """Add the Figure section, the table of the other options, the command, the Python code, and the status bar.

    table gives the options that the table hides, the rows of the table, and the function that receives new rows.
    """
    window, panellayout = viewerwindow.window, viewerwindow.panellayout
    defaultdpi: int = parser.get_default("dpi")
    figuresection = add_figure_section(window, panellayout, viewer.values.dpi or defaultdpi)
    _, optiongrid = add_section(panellayout, "Other options", closed=True)
    hiddendests, rows, on_rows = table
    optiontable, set_option_rows = make_option_table(window, parser, hiddendests, rows, on_rows)
    optiongrid.addWidget(optiontable, 0, 0, 1, 2)
    commandtext, copybutton = add_copy_box(
        panellayout, "Command", f"Copy the command to the clipboard ({get_menu_shortcut_texts()['Copy Command']})"
    )
    pythontext, pythoncopybutton = add_copy_box(
        panellayout, "Python", "Copy the Python code that draws the plot to the clipboard", maxlines=20, wraplines=False
    )
    statusbar = make_status_bar(window)
    # the first plot came before the status bar, and a user of the application sees no terminal
    show_status_message(statusbar, None, viewer.warning)
    return CommandSections(
        figuresection=figuresection,
        set_option_rows=set_option_rows,
        commandtext=commandtext,
        pythontext=pythontext,
        copybuttons=(copybutton, pythoncopybutton),
        statusbar=statusbar,
    )


def add_command_sections_with_figscale(
    viewerwindow: ViewerWindow,
    viewer: "PlotViewer[t.Any]",
    helptexts: "Mapping[str, str]",
    hiddendests: "Collection[str]",
    on_option_rows: "Callable[[OptionRows], None]",
) -> "tuple[CommandSections, QtWidgets.QDoubleSpinBox, Callable[[OptionRows], None]]":
    """Add the sections of add_command_sections, with the box of --figscale in the Figure section.

    Return the sections, the box, and the function that shows the --figscale of the option rows in the box. The values
    of the viewer must have the field otheroptions.
    """
    from PySide6 import QtWidgets

    figscalebox, show_figscale = make_figscale_box(
        viewer.parser, helptexts, lambda: viewer.values.otheroptions, on_option_rows
    )
    sections = add_command_sections(
        viewerwindow, viewer, viewer.parser, (hiddendests, viewer.values.otheroptions, on_option_rows)
    )
    add_row(sections.figuresection.grid, 1, [QtWidgets.QLabel("--figscale"), figscalebox])
    return sections, figscalebox, show_figscale


def show_command_sections[ValuesT: PlotValues](
    sections: CommandSections, viewer: "PlotViewer[ValuesT]", tablerows: "OptionRows", pythoncode: str
) -> None:
    """Show the values of the viewer in the sections of add_command_sections.

    tablerows gives the rows of the table of the other options, and pythoncode the code that draws the plot.
    """
    sections.set_option_rows(tablerows)
    defaultdpi: int = viewer.parser.get_default("dpi")
    set_spin_value(sections.figuresection.dpibox, viewer.values.dpi or defaultdpi)
    set_command_text(sections.commandtext, viewer.get_command())
    set_command_text(sections.pythontext, pythoncode)


def fit_one_frame_column[ValuesT: PlotValues](
    viewer: "PlotViewer[ValuesT]", drawnfigwidthscale: float, areawidth: float, areaheight: float
) -> float:
    """Return the --figwidthscale that gives a figure of one column of frames the shape of the plot area.

    The column has the label of one y axis and the right margin beside its frames, e.g. the spectra and the residuals.
    drawnfigwidthscale is the --figwidthscale of the figure that viewer.figsize gives.
    """
    marginwidth = LABELWIDTH_INCHES + RIGHTMARGIN_INCHES
    return get_fitted_figwidthscale(viewer.figsize, drawnfigwidthscale, marginwidth, areawidth, areaheight)


def finish_viewer_window[ValuesT: PlotValues](
    viewerwindow: ViewerWindow,
    windows: "list[QtWidgets.QMainWindow]",
    viewer: "PlotViewer[ValuesT]",
    queue: "DrawQueue[ValuesT]",
    get_session_tokens: "Callable[[], list[str]]",
    on_closed: "Callable[[], None] | None" = None,
    get_fitted_scale: "Callable[[float, float, float], float] | None" = None,
) -> None:
    """Connect the parts that each window of a viewer has, then show the window.

    get_session_tokens gives the command that opens the window again at the next start. on_closed runs when the window
    closes, e.g. to clear the caches of a model. get_fitted_scale takes the --figwidthscale of the drawn figure, the
    width of the plot area, and the height of the plot area. It gives the --figwidthscale that fills the plot area. The
    default is fit_one_frame_column.
    """
    window, canvas, plotarea = viewerwindow.window, viewerwindow.canvas, viewerwindow.plotarea
    get_fitted = get_fitted_scale or partial(fit_one_frame_column, viewer)

    def fit_figwidthscale() -> None:
        values = viewer.values
        # viewer.figsize is the size of the drawn figure, thus the fit takes its scale and not the scale of a later
        # request. Otherwise each fit during a slow plot gave the next fit an incorrect scale, and the fits did not stop
        figwidthscale = get_new_figwidthscale(
            plotarea, viewer.figsize, values.figwidthscale, partial(get_fitted, queue.drawnvalues.figwidthscale)
        )
        # the window sets the width, thus the change is not undoable, and Undo does not return to an old width
        if figwidthscale is not None:
            queue.apply(dc.replace(values, figwidthscale=figwidthscale), undoable=False)

    def on_window_closed() -> None:
        print(viewer.get_command())
        queue.close()
        if on_closed is not None:
            on_closed()
        # the list holds a reference to each open window, thus Python does not delete the window. A closed window
        # leaves the list
        windows.remove(window)

    viewerwindow.fittimer.timeout.connect(fit_figwidthscale)
    follow_colour_scheme(window, viewer, queue)
    show_plot_area_state(window, viewer.fig)
    # the window keeps its command at a quit, and the next start opens the window again
    window.setProperty("sessiontokens", get_session_tokens)
    window.destroyed.connect(on_window_closed)
    show_window(window, lambda: fit_canvas(canvas, viewer.figsize, plotarea))


def get_new_figwidthscale(
    plotarea: "QtWidgets.QWidget",
    figsize: tuple[float, float],
    figwidthscale: float,
    get_fitted: "Callable[[float, float], float]",
) -> float | None:
    """Return the --figwidthscale that fills the plot area, or None if the plot can keep its scale.

    get_fitted gives the fitted scale for the width and the height of the area. A change of less than FIT_TOLERANCE
    keeps the scale.
    """
    area = plotarea.contentsRect()
    if area.width() <= 0 or area.height() <= 0 or figsize[0] <= 0.0:
        return None
    fitted = get_fitted(area.width(), area.height())
    return fitted if abs(fitted - figwidthscale) > FIT_TOLERANCE * figwidthscale else None


class PlotViewer[ValuesT](t.Protocol):
    """A viewer with the values of its controls, the last warning of its plot, and the colours of Dark Mode."""

    values: ValuesT
    # the parser of the command of the viewer
    parser: "SuggestingArgumentParser"
    # the figure of the canvas, and its size in inches, which render_command sets for each plot
    fig: "mplfig.Figure"
    figsize: tuple[float, float]
    # the last warning of the last plot, which the status bar shows. A user of the application sees no terminal
    warning: str
    # the background and the foreground of the plot in Dark Mode, or None for the usual colours
    darkcolours: tuple[str, str] | None

    def get_plot_tokens(self, values: ValuesT | None = None) -> list[str]:
        """Return the arguments of the command for the values, or for the current values if values is None."""

    def get_command(self) -> str:
        """Return the command that draws the plot of the current values."""

    def render(self, values: ValuesT, *, quiet: bool = True) -> "Callable[[], str | None]":
        """Draw the plot of the values on a new figure, and return the function that shows it, see render_command."""


def draw_values(viewer: "PlotViewer[t.Any]", *, quiet: bool = True) -> str | None:
    """Draw the plot of the values of the viewer, and return the reason for the status line if the command rejects it.

    The terminal shows the whole error, and the status line shows its first line.
    """
    return viewer.render(viewer.values, quiet=quiet)()


def queue_shows_values[ValuesT](
    queue: "DrawQueue[ValuesT]", get_compared: "Callable[[ValuesT], object] | None" = None
) -> bool:
    """Return True if the plot on the screen has the values of the controls.

    The queue gives the viewer the new values at once, and the old plot stays until the worker draws the new one. A
    handler that reads the plot, e.g. the y limits, must not put them into different values. get_compared selects the
    part of the values that the handler needs. With None, the comparison takes all the values.
    """
    drawn, current = queue.drawnvalues, queue.viewer.values
    return drawn == current if get_compared is None else get_compared(drawn) == get_compared(current)


def apply_values[ValuesT](viewer: "PlotViewer[ValuesT]", values: ValuesT) -> str | None:
    """Draw the plot of new values, and keep the old values and the old plot if the command rejects them.

    A test applies values with this function, because the queue of a window draws the plot in a worker thread.
    """
    message = viewer.render(values)()
    if message is None:
        viewer.values = values
    return message


def render_command[PlotT, ValuesT](
    viewer: "PlotViewer[ValuesT]",
    values: ValuesT,
    draw: "Callable[[mplfig.Figure], PlotT | str]",
    keep: "Callable[[PlotT], None]",
    *,
    quiet: bool,
) -> "Callable[[], str | None]":
    """Draw a plot of the values on a new figure, and return the function that shows it in the canvas of the viewer.

    draw parses the command of the values and draws the plot on the empty figure that it receives. It returns the
    frames and the data that the window reads, or the reason that it rejects the values. keep gives these to the viewer.
    Each plot of each viewer gets the same last steps: the titles, the colours of Dark Mode, and the layout of the text.

    A worker thread can run this function, because it changes nothing that the window reads. The function that it
    returns must run in the thread of the window. That function returns the reason for the status line if the command
    rejects the values, and the old plot then stays.
    """
    import matplotlib.figure as mplfig
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    plots: list[tuple[mplfig.Figure, PlotT]] = []

    def make_plot() -> str | None:
        fig = mplfig.Figure()
        FigureCanvasAgg(fig)
        result = draw(fig)
        if isinstance(result, str):
            return result
        for axis in fig.axes:
            fix_title_position(axis)
        make_room_for_title(fig)
        # --darkmode gives the colours of the saved file, thus it has priority over the appearance of the window.
        # argparse accepts a unique start of the flag, e.g. --dark
        tokenactions = [find_option_action(viewer.parser, token)[0] for token in viewer.get_plot_tokens(values)]
        if any(action is not None and action.dest == "darkmode" for action in tokenactions):
            apply_dark_colours(fig, *DARKMODE_COLOURS)
        elif (darkcolours := viewer.darkcolours) is not None:
            apply_dark_colours(fig, *darkcolours)
        # the worker makes the ticks and the text layout, thus the first draw in the window is faster. On the test
        # model, the window draw of a spectrum took 33 ms in place of 44 ms, and of estimators 73 ms in place of 120 ms
        fig.draw_without_rendering()
        # The draw puts each y label beside its tick numbers, thus make_room_at_sides must measure after it. The room
        # of a title does not change with --figwidthscale, thus the fit of the window gets no such room
        if make_room_at_sides(fig, includetitles=False):
            fig.draw_without_rendering()
        plots.append((fig, result))
        return None

    message, warning = run_command_step_with_warning(make_plot, quiet=quiet)

    def show_plot() -> str | None:
        viewer.warning = warning
        if message is not None:
            return message
        fig, result = plots[0]
        viewer.figsize = show_figure_in_canvas(viewer.fig, fig)
        viewer.fig = fig
        keep(result)
        return None

    return show_plot


def changes_values[ValuesT](
    values: ValuesT, current: ValuesT, keep_on_undo: "Callable[[ValuesT, ValuesT], ValuesT] | None"
) -> bool:
    """Return True if Undo or Redo to values gives values that differ from the current values.

    keep_on_undo keeps the parts that the window sets, e.g. the width of the figure. Thus an entry that differs only
    in those parts gives no step.
    """
    return (keep_on_undo(values, current) if keep_on_undo is not None else values) != current


# the time of a plot before the spinner shows over the plot
BUSY_MILLISECONDS: t.Final = 300


def get_plot_time_text(plotseconds: float) -> str:
    """Return the text of the status bar for the time of the last plot, or no text before the first plot."""
    return f"Plot time: {plotseconds:.2f} s" if plotseconds > 0.0 else ""


class DrawQueue[ValuesT]:
    """The plots of a window: a change shows its values at once, and the plot follows when Qt has no other events.

    A drag gives a new value for each movement of the mouse, and a plot can take seconds. The queue draws only the
    last values that the user gave. viewer.values holds the last values that the user gave, and drawnvalues holds the
    values of the plot. If the command rejects new values, the viewer keeps the values of the plot.

    A worker thread draws each plot. The window then shows each new value of a drag at once.

    The queue also keeps the values before each change of the user, thus Undo and Redo can return to them.
    """

    def __init__(
        self,
        window: "QtCore.QObject",
        viewer: PlotViewer[ValuesT],
        statusbar: StatusBar,
        show_values: "Callable[[], None]",
        after_draw: "Callable[[str | None], None]",
        render: "Callable[[ValuesT], Callable[[], str | None]]",
        keep_on_undo: "Callable[[ValuesT, ValuesT], ValuesT] | None" = None,
    ) -> None:
        """Make an empty queue. after_draw receives the message of each plot of the queue.

        render draws the plot of the values in a worker thread. It returns the function that shows that plot in the
        window and gives the message of a rejection.

        keep_on_undo receives the values that Undo or Redo restores and the current values. It returns the restored
        values with the parts that the window sets and the user does not, e.g. the width of the figure.
        """
        from concurrent.futures import ThreadPoolExecutor

        from PySide6 import QtCore

        self.window = window
        self.viewer = viewer
        self.statusbar = statusbar
        self.show_values = show_values
        self.after_draw = after_draw
        self.requestedvalues: ValuesT | None = None
        self.drawnvalues: ValuesT = viewer.values
        self.render = render
        self.keep_on_undo = keep_on_undo
        # the values before each change of the user, for Undo, and the values that Undo replaced, for Redo
        self.undovalues: list[ValuesT] = []
        self.redovalues: list[ValuesT] = []
        self.lastchangetime = -math.inf
        # the text field that gave the change of requestedvalues, the text field that gave the plot in progress, and
        # the text field that has the mark of a rejection. A rejection marks the field of its own plot
        self.editedfield: QtWidgets.QLineEdit | None = None
        self.renderedfield: QtWidgets.QLineEdit | None = None
        self.errorfield: QtWidgets.QLineEdit | None = None
        self.renderedvalues: ValuesT = viewer.values
        self.rendering: Future[Callable[[], str | None]] | None = None
        self.renderstart = 0.0
        # the time of the last plot, which sets the pause of Play
        self.plotseconds = 0.0
        # a task of the worker thread that is not a plot, e.g. Reload Data, from run_task to its end.
        # taskfuture is None until the plot in progress ends
        self.task: Callable[[], str | None] | None = None
        self.taskstatus = ""
        self.on_task_done: Callable[[str | None], None] | None = None
        self.taskfuture: Future[str | None] | None = None
        # True after Cancel Plot, until the plot in progress ends. The queue then discards that plot
        self.discardrendering = False
        # the values before each change that waits for its plot, and the undo and redo lists before that change
        self.pendinghistory: list[tuple[ValuesT, list[ValuesT], list[ValuesT]]] = []
        # one worker thread draws one plot at a time, and a drag during a plot waits for the end of that plot
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="plot")
        # the window thread checks the worker at each tick, because a Qt call from the worker thread is not safe
        self.rendertimer = QtCore.QTimer(window)
        self.rendertimer.setInterval(10)
        self.rendertimer.timeout.connect(self.show_rendered)
        # a fast plot shows no spinner, thus the spinner does not flash at each step of a drag
        self.busytimer = QtCore.QTimer(window)
        self.busytimer.setSingleShot(True)
        self.busytimer.setInterval(BUSY_MILLISECONDS)
        self.busytimer.timeout.connect(partial(set_plot_busy, window, busy=True))

    def apply(self, values: ValuesT, *, undoable: bool = True) -> None:
        """Show the new values now, and draw them when Qt has no other events. Only a change of the values draws a plot.

        A change that the window makes, e.g. a step of Play or a fit to the size of the window, is not undoable.
        """
        if values == self.viewer.values:
            # a handler that clamps a control to the old values must still move the control back
            self.show_values()
            return
        # Cancel Plot returns to the history of the plot on the screen
        if self.viewer.values == self.drawnvalues:
            self.pendinghistory.clear()
        self.pendinghistory.append((self.viewer.values, [*self.undovalues], [*self.redovalues]))
        if undoable:
            now = time.monotonic()
            # a drag of a slider or a repeated key gives many changes, and one step of Undo reverts all of them
            if not self.undovalues or now - self.lastchangetime > UNDO_MERGE_SECONDS:
                self.undovalues = [*self.undovalues[-UNDO_LIMIT + 1 :], self.viewer.values]
            self.lastchangetime = now
            self.redovalues.clear()
        # the plot of the change comes later, and a rejection then marks the field that gave the change
        self.editedfield = get_edited_field(self.window)
        # each handler makes its values from viewer.values, thus a second change before the plot keeps the first
        self.viewer.values = values
        self.redraw()

    def show_error(self, message: str) -> None:
        """Show the reason that the viewer rejects a change of the user, and show the values of the viewer again."""
        show_status_message(self.statusbar, message, "")
        self.show_values()

    def can_undo(self) -> bool:
        """Return whether Undo has values that differ from the current values."""
        return any(changes_values(values, self.viewer.values, self.keep_on_undo) for values in self.undovalues)

    def can_redo(self) -> bool:
        """Return whether Redo has values that differ from the current values."""
        return any(changes_values(values, self.viewer.values, self.keep_on_undo) for values in self.redovalues)

    def undo(self) -> None:
        """Return to the values before the last change of the user."""
        self.step_history(self.undovalues, self.redovalues)

    def redo(self) -> None:
        """Return to the values that the last Undo replaced."""
        self.step_history(self.redovalues, self.undovalues)

    def step_history(self, source: list[ValuesT], target: list[ValuesT]) -> None:
        """Take the last values of source that differ from the current values, and keep the current values in target.

        The command can reject a change, and the viewer then keeps the old values. Such a change gives values in
        source that are the same as the current values, and a step of Undo skips them.
        """
        while source and not changes_values(source[-1], self.viewer.values, self.keep_on_undo):
            source.pop()
        if not source:
            return
        if self.viewer.values == self.drawnvalues:
            self.pendinghistory.clear()
        self.pendinghistory.append((self.viewer.values, [*self.undovalues], [*self.redovalues]))
        restored = source.pop()
        if self.keep_on_undo is not None:
            restored = self.keep_on_undo(restored, self.viewer.values)
        target.append(self.viewer.values)
        # the next change of the user starts a new step of Undo
        self.lastchangetime = -math.inf
        self.viewer.values = restored
        self.redraw()

    def redraw(self) -> None:
        """Show the values of the viewer, and draw them when Qt has no other events, e.g. after new model data."""
        from PySide6 import QtCore

        if self.requestedvalues is None:
            QtCore.QTimer.singleShot(0, self.window, self.draw_requested)
        self.requestedvalues = self.viewer.values
        self.show_values()

    def draw_requested(self) -> None:
        """Start the plot of the last values that the user gave, unless the worker thread is busy."""
        if self.rendering is None and self.task is None:
            self.start_render()

    def start_render(self) -> None:
        """Start a plot of the last values that the user gave in the worker thread."""
        values, self.requestedvalues = self.requestedvalues, None
        if values is None:
            return
        self.renderedvalues = values
        self.renderedfield, self.editedfield = self.editedfield, None
        # the status bar keeps the time of the last plot, and the spinner over the plot shows the plot in progress
        self.renderstart = time.perf_counter()
        self.rendering = self.executor.submit(self.render, values)
        self.rendertimer.start()
        if not self.busytimer.isActive():
            self.busytimer.start()

    def is_busy(self) -> bool:
        """Return True if a plot is in progress or waits, and Cancel Plot can stop the wait."""
        return (self.rendering is not None and not self.discardrendering) or self.requestedvalues is not None

    def cancel(self) -> None:
        """Stop the wait for the plot in progress and for the plots that wait, and keep the plot on the screen.

        A worker thread cannot stop, thus the plot in progress runs to its end, and the queue then discards it. The
        controls show the values of the plot on the screen again.
        """
        if not self.is_busy():
            return
        self.requestedvalues, self.editedfield = None, None
        self.discardrendering = self.rendering is not None
        self.viewer.values = self.drawnvalues
        # Cancel Plot also removes its changes from Undo and Redo
        for values, undovalues, redovalues in reversed(self.pendinghistory):
            if values == self.drawnvalues:
                self.undovalues, self.redovalues = undovalues, redovalues
                break
        self.pendinghistory.clear()
        self.lastchangetime = -math.inf
        # a task, e.g. Reload Data, continues in the worker thread, thus its spinner and its status text stay
        if self.task is None:
            self.busytimer.stop()
            set_plot_busy(self.window, busy=False)
            self.statusbar.drawtime.setText("Plot cancelled")
        self.show_values()

    def show_rendered(self) -> None:
        """Show the plot or the result of the task of the worker thread when it is complete.

        The task or the plot that waits then starts.
        """
        future = self.rendering if self.rendering is not None else self.taskfuture
        if future is not None and not future.done():
            return
        # the timer stops first, because after_draw or on_done can call run_task, which starts the timer again
        self.rendertimer.stop()
        try:
            if self.rendering is not None:
                self.show_rendered_plot(self.rendering)
            elif self.taskfuture is not None:
                self.end_task(self.taskfuture)
        finally:
            # an error of the controls must not stop the queue, because each later change then gives no plot.
            # A task waits for the plot in progress, and the newer values of the user wait for the task
            if self.task is not None and self.taskfuture is None:
                self.start_task()
            elif self.task is None and self.requestedvalues is not None:
                self.start_render()
            # the spinner stays during a drag, which starts a new plot at the end of each plot
            if self.rendering is None and self.taskfuture is None:
                self.busytimer.stop()
                set_plot_busy(self.window, busy=False)

    def show_rendered_plot(self, rendering: "Future[Callable[[], str | None]]") -> None:
        """Show the complete plot of the worker thread, or the message of a rejection."""
        self.rendering = None
        if self.discardrendering:
            self.discardrendering, self.renderedfield = False, None
            return
        try:
            message = rendering.result()()
        except Exception as exc:  # ruff:ignore[catch-exception-or-base-exception]
            # the render wraps the command in run_command_step, thus only a defect of the viewer arrives here
            print_error(traceback.format_exc())
            message = f"{type(exc).__name__}: {get_first_line(str(exc))}"
        if message is None:
            self.drawnvalues = self.renderedvalues
        # newer values of the user stay, and the next plot draws them
        if self.requestedvalues is None:
            self.viewer.values = self.drawnvalues
        self.show_plot_status(message)
        self.after_draw(message)
        # after_draw can give a label a new text, e.g. a new unit, which changes the widths of the labels
        align_section_labels(self.window)

    def run_task(
        self, task: "Callable[[], str | None]", statustext: str, on_done: "Callable[[str | None], None]"
    ) -> bool:
        """Run a task in the worker thread, e.g. Reload Data. Return False if a task is in progress.

        The task starts after the plot in progress, and a new plot waits for the end of the task. Thus a plot never
        reads data that the task replaces. The status bar shows statustext while the task runs. on_done receives the
        message of the task in the thread of the window.
        """
        if self.task is not None:
            return False
        self.task, self.taskstatus, self.on_task_done = task, statustext, on_done
        if self.rendering is None:
            self.start_task()
        return True

    def start_task(self) -> None:
        """Start the task of run_task in the worker thread."""
        if self.task is None:
            return
        self.statusbar.drawtime.setText(self.taskstatus)
        self.taskfuture = self.executor.submit(self.task)
        self.rendertimer.start()
        if not self.busytimer.isActive():
            self.busytimer.start()

    def end_task(self, taskfuture: "Future[str | None]") -> None:
        """Give the message of the complete task to the function of run_task."""
        on_done = self.on_task_done
        self.task, self.taskfuture, self.on_task_done = None, None, None
        # the status of the task replaced the time of the last plot, thus that time shows again
        self.statusbar.drawtime.setText(get_plot_time_text(self.plotseconds))
        try:
            message = taskfuture.result()
        except Exception as exc:  # ruff:ignore[catch-exception-or-base-exception]
            print_error(traceback.format_exc())
            message = f"{type(exc).__name__}: {get_first_line(str(exc))}"
        if on_done is not None:
            on_done(message)

    def close(self) -> None:
        """Cancel the plots that wait in the worker thread.

        A window calls this function when it closes. A plot or a task in progress runs to its end, and the process
        ends after it. Without this function, each plot that waits also runs before the process ends.
        """
        self.executor.shutdown(wait=False, cancel_futures=True)

    def show_plot_status(self, message: str | None) -> None:
        """Show the time of the plot that ended, its message or its warning, and the values."""
        self.plotseconds = time.perf_counter() - self.renderstart
        self.statusbar.drawtime.setText(get_plot_time_text(self.plotseconds))
        # the readout holds the values of the old plot until the mouse moves again
        self.statusbar.readout.setText("")
        hide_readout_tag(self.window)
        show_status_message(self.statusbar, message, self.viewer.warning)
        show_plot_banner(self.window, message)
        show_plot_area_state(self.window, self.viewer.fig)
        # show_values can replace the field of the plot, e.g. with a new card of a subplot, before the plot ends
        field, self.renderedfield = self.renderedfield, None
        rejectedfield = field if message is not None and field is not None and is_live(field) else None
        if self.errorfield is not None and (message is None or rejectedfield is not None):
            clear_field_error(self.errorfield)
            self.errorfield = None
        if rejectedfield is not None and message is not None:
            mark_field_error(rejectedfield, message)
            self.errorfield = rejectedfield
        self.show_values()


def get_plot_mouse_help_rows(xrange: str, defaultxrange: str) -> tuple[tuple[str, str], ...]:
    """Return the help rows of the mouse actions of connect_plot_mouse on a plot with one frame of --ymin and --ymax.

    xrange names the range that a drag selects, e.g. "time range". defaultxrange names the range that a double-click
    gives, e.g. "full time range".
    """
    return (
        ("<b>Drag</b> across the plot", f"Select the {xrange}"),
        ("<b>Shift-drag</b> up or down the plot", "Select the y range (--ymin and --ymax)"),
        ("<b>Double-click</b> the plot", f"Get the {defaultxrange}"),
        ("<b>Right-click</b> the plot", "Change the y scale, get the automatic y range, or copy or save the figure"),
    )


def connect_plot_mouse(
    canvas: "FigureCanvasBase",
    get_frames: "Callable[[], Sequence[mplax.Axes]]",
    get_readout: "Callable[[t.Any, mplax.Axes], str]",
    readoutlabel: "QtWidgets.QLabel",
    on_select: "Callable[[float, float], None]",
    on_reset: "Callable[[], None]",
    can_select: "Callable[[], bool]",
    on_select_y: "Callable[[int, float, float], None] | None" = None,
    on_menu: "Callable[[int, MouseEvent], None] | None" = None,
    show_tag: "Callable[[t.Any, str], None] | None" = None,
    on_click: "Callable[[int, MouseEvent], None] | None" = None,
    get_click_hint: "Callable[[int, MouseEvent], str | None] | None" = None,
) -> "Callable[[], None]":
    """Give the plot a readout under the pointer, a drag across a frame that selects an x range, and a double-click.

    The callbacks receive these values:

    - on_select: the two x values of a drag;
    - on_reset: a double-click on a frame;
    - on_select_y: the index of the frame and the two y values of a drag with the Shift key inside one frame;
    - on_menu: the index of the frame and the matplotlib event of a click with the right button;
    - on_click: the index of the frame and the matplotlib event of a left click with no pointer movement, e.g. on a
      legend;
    - show_tag: the matplotlib event and the readout, which is empty when the pointer leaves the frames;
    - get_click_hint: the index of the frame and the matplotlib event of a movement. It returns the text of the readout
      over an object that takes a click, e.g. a legend entry, or None. The pointer is then a hand.

    matplotlib keeps the connections in the figure. Call the returned function after the canvas receives a new figure.
    """
    # the data value and the pixel of the start of a drag, the span that shows it, and its frame
    dragstart: tuple[float, float] | None = None
    dragspan: t.Any = None
    dragframeindex = 0
    dragvertical = False
    # the frame and the pixel of the press of the left button, which give a click if the pointer does not move
    clickstart: tuple[int, float, float] | None = None
    # the pointer is a hand over an object that takes a click
    showshand = False

    def get_frame_index(event: t.Any) -> int | None:
        return next((index for index, axis in enumerate(get_frames()) if event.inaxes is axis), None)

    def on_press(event: t.Any) -> None:
        nonlocal dragstart, dragspan, dragframeindex, dragvertical, clickstart
        clickstart = None
        frameindex = get_frame_index(event)
        if frameindex is None or event.xdata is None:
            return
        if event.button == 3:
            if on_menu is not None:
                on_menu(frameindex, event)
            return
        if event.button != 1:
            return
        if event.dblclick:
            on_reset()
            return
        clickstart = (frameindex, event.x, event.y)
        dragframeindex = frameindex
        # the canvas has no keyboard focus, thus matplotlib gives no key, and the modifiers hold the Shift key
        dragvertical = "shift" in event.modifiers and on_select_y is not None
        if dragvertical:
            dragstart = (event.ydata, event.y)
            dragspan = event.inaxes.axhspan(event.ydata, event.ydata, color="0.5", alpha=0.3)
        elif can_select():
            dragstart = (event.xdata, event.x)
            dragspan = event.inaxes.axvspan(event.xdata, event.xdata, color="0.5", alpha=0.3)

    def on_motion(event: t.Any) -> None:
        nonlocal showshand
        from matplotlib.backend_tools import Cursors

        frameindex = get_frame_index(event)
        readout = get_readout(event, event.inaxes) if frameindex is not None and event.xdata is not None else ""
        hint = (
            get_click_hint(frameindex, event)
            if get_click_hint is not None and frameindex is not None and dragstart is None
            else None
        )
        if hint is not None:
            readout = hint
        if (hint is not None) != showshand:
            showshand = hint is not None
            canvas.set_cursor(Cursors.HAND if showshand else Cursors.POINTER)
        readoutlabel.setText(readout)
        if show_tag is not None:
            show_tag(event, readout)
        if dragstart is None or dragspan is None or event.xdata is None or frameindex is None:
            return
        # the frames share the x axis but not the y axis, thus a y value of a different frame does not apply
        if dragvertical and frameindex != dragframeindex:
            return
        if dragvertical:
            dragspan.set_y(min(dragstart[0], event.ydata))
            dragspan.set_height(abs(event.ydata - dragstart[0]))
        else:
            dragspan.set_x(min(dragstart[0], event.xdata))
            dragspan.set_width(abs(event.xdata - dragstart[0]))
        canvas.draw_idle()

    def on_release(event: t.Any) -> None:
        nonlocal clickstart
        click, clickstart = clickstart, None
        finish_drag(event)
        # a movement of a few pixels is a click and not a selection
        if (
            on_click is not None
            and click is not None
            and get_frame_index(event) == click[0]
            and abs(event.x - click[1]) <= 5
            and abs(event.y - click[2]) <= 5
        ):
            on_click(click[0], event)

    def finish_drag(event: t.Any) -> None:
        nonlocal dragstart, dragspan
        if dragstart is None or dragspan is None:
            return
        # a plot during the drag clears the figure, and the span then went with the old frames
        if dragspan.axes in canvas.figure.axes:
            dragspan.remove()
        start, dragstart, dragspan = dragstart, None, None
        canvas.draw_idle()
        if event.xdata is None or get_frame_index(event) is None:
            return
        # a movement of a few pixels is a click and not a selection
        if dragvertical:
            if on_select_y is not None and get_frame_index(event) == dragframeindex and abs(event.y - start[1]) > 5:
                on_select_y(dragframeindex, *sorted((start[0], event.ydata)))
        elif abs(event.x - start[1]) > 5:
            on_select(*sorted((start[0], event.xdata)))

    connectedfigure: object = None

    def connect_to_figure() -> None:
        nonlocal connectedfigure
        if canvas.figure is connectedfigure:
            return
        connectedfigure = canvas.figure
        canvas.mpl_connect("button_press_event", on_press)
        canvas.mpl_connect("motion_notify_event", on_motion)
        canvas.mpl_connect("button_release_event", on_release)
        if show_tag is not None:
            canvas.mpl_connect("figure_leave_event", lambda event: show_tag(event, ""))

    connect_to_figure()
    return connect_to_figure


def make_readout_tag(canvas: "FigureCanvasQTAgg") -> "Callable[[t.Any, str], None]":
    """Return a function that shows a readout in a small tag next to the pointer on the canvas.

    The function takes a matplotlib mouse event and the readout, and an empty readout hides the tag. Each part of the
    readout goes on a line of its own. The tag goes to the other side of the pointer at the edge of the canvas.
    """
    from PySide6 import QtCore
    from PySide6 import QtWidgets

    tag = QtWidgets.QLabel(canvas)
    tag.setObjectName("readouttag")
    tag.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    tag.setStyleSheet(
        "QLabel#readouttag { background: palette(base); color: palette(text); border: 1px solid palette(mid);"
        " border-radius: 4px; padding: 2px 5px; }"
    )
    tag.hide()
    offset = 14

    def show_tag(event: t.Any, readout: str) -> None:
        if not readout or event.x is None:
            tag.hide()
            return
        tag.setText("\n".join(readout.split("   ")))
        tag.adjustSize()
        # matplotlib gives the pixels of the screen from the bottom, and Qt places a widget in points from the top
        ratio = canvas.device_pixel_ratio
        x, y = event.x / ratio, canvas.height() - event.y / ratio
        left = x + offset if x + offset + tag.width() <= canvas.width() else x - offset - tag.width()
        top = y + offset if y + offset + tag.height() <= canvas.height() else y - offset - tag.height()
        tag.move(max(0, round(left)), max(0, round(top)))
        tag.show()
        tag.raise_()

    return show_tag


def hide_readout_tag(window: "QtCore.QObject") -> None:
    """Hide the tag of make_readout_tag, which holds the values of the old plot until the mouse moves again."""
    from PySide6 import QtWidgets

    if (tag := window.findChild(QtWidgets.QLabel, "readouttag")) is not None:
        tag.hide()


def get_scale_transform(axis: "Axis", ends: "npt.NDArray[np.float64]") -> "Transform":
    """Return the transform of the axis scale, or the identity if a log scale has an end below or at 0.

    Such an end has no logarithm. The figure draws a steep line to it, and a linear scale gives each point a value.
    """
    return IdentityTransform() if axis.get_scale() == "log" and ends.min() <= 0.0 else axis.get_transform()


def get_line_value(line: "Line2D", x: float) -> float | None:
    """Return the y value of a drawn line at x, or None if the line has a gap there or does not reach x.

    The figure draws a straight line between two points in the scale of each axis, thus the function interpolates in
    that scale. If no line joins the markers and an x value repeats, the function returns None, e.g. for the cells of
    plotestimators --xbins 0.
    """
    axis = line.axes
    assert axis is not None
    xdata, ydata = np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)
    if line.get_linestyle() == "None" and (np.diff(xdata) == 0.0).any():
        return None
    isdrawn = np.isfinite(xdata) & np.isfinite(ydata)
    left, right = np.minimum(xdata[:-1], xdata[1:]), np.maximum(xdata[:-1], xdata[1:])
    # a step line has a vertical segment at the edge of each bin, which has no single value
    segments = np.flatnonzero(isdrawn[:-1] & isdrawn[1:] & (left < right) & (left <= x) & (x <= right))
    if not segments.size:
        return None
    # at the edge of two bins, the bin after the edge gives the value
    segment = slice(segments[-1], segments[-1] + 2)
    xtransform = get_scale_transform(axis.xaxis, xdata[segment])
    ytransform = get_scale_transform(axis.yaxis, ydata[segment])
    xstart, xend, xvalue = xtransform.transform(np.array([*xdata[segment], x]))
    ystart, yend = ytransform.transform(ydata[segment])
    value = ystart + (xvalue - xstart) / (xend - xstart) * (yend - ystart)
    return float(ytransform.inverted().transform(np.array([value]))[0])


def get_line_readouts(axis: "mplax.Axes", x: float, firstlinelabel: str | None = None) -> list[str]:
    """Return the value at x of each labelled line of the axes, as "value label".

    A line with a label that starts with "_" is not a series of the legend. firstlinelabel names the first line of the
    axes if the legend takes its name from a different source. With None, the first line takes the label of the y axis
    if no line has a label. A subplot of one variable gives no label to its line. With "", each line keeps its label.
    """
    # the line of an axhline has its x values in the coordinates of the axes, and it is no series
    lines = [line for line in axis.get_lines() if line.get_transform().contains_branch_seperately(axis.transData)[0]]
    labels = ["" if (label := str(line.get_label())).startswith("_") else label for line in lines]
    if lines and firstlinelabel:
        labels[0] = firstlinelabel
    elif lines and firstlinelabel is None and not any(labels):
        formatter = axis.yaxis.get_major_formatter()
        # the value already holds the power of ten that the formatter writes in the label
        labels[0] = (
            formatter.labeltemplate.format("") if isinstance(formatter, ExponentLabelFormatter) else axis.get_ylabel()
        )
    return [
        f"{value:.4g} {plain_label(label)}"
        for line, label in zip(lines, labels, strict=True)
        if label and (value := get_line_value(line, x)) is not None
    ]


# the readable text of the label or the checkbox of each flag. The tooltip then gives the flag
FLAG_LABELS: t.Final = MappingProxyType({
    "--average-over-phi-angle": "Average over φ",
    "--average-over-theta-angle": "Average over θ",
    "--colorbyion": "Colour by ion",
    "--frompackets": "Read ARTIS data from",
    "--hidenetspectrum": "Hide net spectrum",
    "--hideother": "Hide Other",
    "--hidexlabel": "Hide x label",
    "--histogram": "Histogram",
    "--legend-above": "Legend above frame",
    "--legendframe": "Legend frame",
    "--markers": "Markers",
    "--nolegend": "Hide legend",
    "--normalised": "Normalise",
    "--nostack": "Unstacked",
    "--notitle": "Hide title",
    "--plotcmf": "Comoving frame",
    "--plotinvalidpart": "Partial times",
    "--showabsorption": "Show absorption",
    "--showbarnes": "Barnes et al. (2016)",
    "--showemission": "Show emission",
    "--shownoise": "Show noise",
    "--use-pellet-decay-time": "Pellet decay time",
    "--usedegrees": "Degrees",
    "--axis": "Axis",
    "--cell": "Cells",
    "--figscale": "Figure scale",
    "--groupby": "Group by",
    "--labelfontsize": "Label size",
    "--linewidthscale": "Line width scale",
    "--maxseriescount": "Max series",
    "--subplotsperrow": "Subplots per row",
    "--topnucs": "Top nuclides",
    "-x": "x variable",
    "--xbins": "x bins",
    "--xmax": "x max",
    "--xmin": "x min",
    "--xunit": "Unit",
    "--ymax": "y max",
    "--ymin": "y min",
    "--yscale": "y scale",
    "--yvariable": "Quantity",
})


def show_flag_labels(window: "QtWidgets.QWidget") -> None:
    """Give each label and each checkbox of a flag its readable text, and add the flag to its tooltip."""
    from PySide6 import QtWidgets

    widgets: list[QtWidgets.QLabel | QtWidgets.QCheckBox] = [
        *window.findChildren(QtWidgets.QLabel),
        *window.findChildren(QtWidgets.QCheckBox),
    ]
    for widget in widgets:
        flag = widget.text()
        if (text := FLAG_LABELS.get(flag, flag)) != flag:
            # a label names the control after it and ends with a colon, as in Keynote. A checkbox has no colon
            widget.setText(f"{text}:" if isinstance(widget, QtWidgets.QLabel) else text)
            tooltip = widget.toolTip()
            # a label whose text changes later, e.g. -xmin with a unit, already gives the flag in its tooltip
            if tooltip != flag and not tooltip.endswith(f"({flag})"):
                widget.setToolTip(f"{tooltip} ({flag})" if tooltip else flag)


def show_window(window: "QtWidgets.QMainWindow", on_screen: "Callable[[], None]") -> None:
    """Give the window the size of the last window of the viewer, or a first size, and show it.

    make_window and make_central_splitter give the window. on_screen runs after the window moves to a different
    screen.
    """
    from PySide6 import QtCore
    from PySide6 import QtGui
    from PySide6 import QtWidgets

    show_flag_labels(window)
    # the readable text of each flag sets the width of its label, and the first values of the controls can give a label
    # a unit, thus the alignment waits until Qt has no other events
    QtCore.QTimer.singleShot(0, window, partial(align_section_labels, window))
    splitter = window.centralWidget()
    assert isinstance(splitter, QtWidgets.QSplitter)
    geometrykey, splitterkey = get_window_setting_keys(window)
    settings = get_settings()
    geometry = settings.value(geometrykey)
    splitterstate = settings.value(splitterkey)
    isfirstsize = not (isinstance(geometry, QtCore.QByteArray) and window.restoreGeometry(geometry))
    if not isfirstsize and isinstance(splitterstate, QtCore.QByteArray):
        splitter.restoreState(splitterstate)
    if isfirstsize:
        # a large first window gives the plot more space beside the sidebar. A figure at 100 dpi gave a window of only
        # 1399 x 700 on a screen of 2560 x 1440
        screen = window.screen().availableGeometry()
        # the minimum size is less important than the screen, thus a narrow screen still holds the whole window
        windowwidth = min(max(round(0.8 * screen.width()), SIDEBAR_WIDTH + 600), screen.width())
        window.resize(windowwidth, min(max(round(0.75 * screen.height()), 700), screen.height()))
        splitter.setSizes([windowwidth - SIDEBAR_WIDTH - 40, SIDEBAR_WIDTH])
        windowframe = window.frameGeometry()
        windowframe.moveCenter(screen.center())
        window.move(windowframe.topLeft())
    window.show()
    if isfirstsize:
        # the window system can change the size in window.show(), thus the first size is the size after that call
        window.setProperty("firstsize", window.size())
    if (windowhandle := window.windowHandle()) is not None:

        def on_screen_changed(_screen: QtGui.QScreen) -> None:
            # matplotlib handles the new pixel ratio first, thus the fit waits until Qt has no other events
            QtCore.QTimer.singleShot(0, window, on_screen)

        windowhandle.screenChanged.connect(on_screen_changed)
