"""Make the sections of a viewer window for the viewing direction, the axes, and the time."""

import contextlib
import typing as t
from functools import partial
from pathlib import Path

from artistools.viewertools.core import get_direction_choices
from artistools.viewertools.core import get_direction_kinds
from artistools.viewertools.core import get_row_values
from artistools.viewertools.core import get_short_limits
from artistools.viewertools.core import get_yscale_choices
from artistools.viewertools.core import OptionRows
from artistools.viewertools.core import read_finite_number
from artistools.viewertools.core import set_figscale_row
from artistools.viewertools.widgets import add_row
from artistools.viewertools.widgets import add_section
from artistools.viewertools.widgets import make_fps_box
from artistools.viewertools.widgets import make_play_button
from artistools.viewertools.widgets import make_play_row
from artistools.viewertools.widgets import make_slider
from artistools.viewertools.widgets import make_step_button
from artistools.viewertools.widgets import make_timer
from artistools.viewertools.widgets import set_edit_text
from artistools.viewertools.widgets import set_spin_value

if t.TYPE_CHECKING:
    import argparse
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from PySide6 import QtCore
    from PySide6 import QtWidgets

    from artistools.viewertools.window import DrawQueue


# the value, the text, and the option of the help of each kind of the kind box. An average over the phi angle or the
# theta angle is a check box, because it changes the bins of the direction bins
DIRECTION_KINDS: t.Final = (
    ("bin", "Direction bins", "plotviewingangle"),
    ("vpkt", "Virtual packet observers", "plotvspecpol"),
)
# the kinds of direction that the kind "bin" of the kind box gives with the check boxes of the averages
BIN_KINDS: t.Final = frozenset({"bin", "phi", "theta"})
ALL_DIRECTIONS_BIN: t.Final = -1


class DirectionChoice(t.NamedTuple):
    """The viewing direction of the values of a window: the kind, the bins, and the unit of the angles.

    The kind of viewing direction is:

    - "" for all directions;
    - "bin" for --plotviewingangle;
    - "phi" and "theta" for the averages;
    - "vpkt" for --plotvspecpol.
    """

    kind: str
    bins: tuple[int, ...]
    usedegrees: bool


def get_direction_tokens(direction: DirectionChoice) -> list[str]:
    """Return the command tokens of a viewing direction, which is the opposite of get_direction_kind."""
    if not direction.kind:
        return []
    averageflag = {"phi": "--average-over-phi-angle", "theta": "--average-over-theta-angle"}.get(direction.kind)
    return [
        *([averageflag] if averageflag else []),
        # the angles of a direction go in the labels
        *(["--usedegrees"] if direction.usedegrees else []),
        "--plotvspecpol" if direction.kind == "vpkt" else "--plotviewingangle",
        *(str(dirbin) for dirbin in direction.bins),
    ]


def get_direction_bins(modelfolder: Path | str, kind: str, *, usedegrees: bool) -> list[tuple[int, str]]:
    """Return each bin of a kind of viewing direction with its label, and first the average over all the directions.

    The average is bin -1. All the directions alone give a plot with no direction option. A kind of the direction bins
    can also take the average together with its bins. The virtual packets have no average, thus all the directions
    give the plot of the real packets.
    """
    alltext = "All directions (real packets)" if kind == "vpkt" else "All directions"
    return [(ALL_DIRECTIONS_BIN, alltext), *get_direction_choices(Path(modelfolder), kind, usedegrees=usedegrees)]


def get_checked_bins(choice: DirectionChoice) -> tuple[int, ...]:
    """Return the bins of the list that a choice checks. All the directions alone check the average (bin -1)."""
    return choice.bins if choice.kind else (ALL_DIRECTIONS_BIN,)


def get_direction_summary(choice: DirectionChoice, labels: "Mapping[int, str]") -> str:
    """Return the text of the button of the direction list, e.g. "All directions" or "3 directions: All, 0, 5"."""
    bins = get_checked_bins(choice)
    if len(bins) == 1:
        label = labels.get(bins[0], "")
        return label if bins[0] == ALL_DIRECTIONS_BIN else f"{bins[0]}: {label}"
    names = ["All" if dirbin == ALL_DIRECTIONS_BIN else str(dirbin) for dirbin in bins]
    shownnames = ", ".join(names[:8]) + ("…" if len(names) > 8 else "")
    return f"{len(bins)} directions: {shownnames}"


def get_bin_tooltip(kind: str, dirbin: int) -> str:
    """Return the tooltip of the button of a bin in the list of directions: the option that the bin gives."""
    if dirbin == ALL_DIRECTIONS_BIN:
        packets = "the real packets in " if kind == "vpkt" else ""
        return f"The average of {packets}all the directions, which gives no direction option"
    flag = "--plotvspecpol" if kind == "vpkt" else "--plotviewingangle"
    averageflag = {"phi": " --average-over-phi-angle", "theta": " --average-over-theta-angle"}.get(kind, "")
    return f"{flag} {dirbin}{averageflag}"


def get_new_direction_choice(
    kind: str, bins: tuple[int, ...], newbins: tuple[int, ...], *, usedegrees: bool, onebin: bool
) -> DirectionChoice:
    """Return the choice of a list of checked bins, which can hold the average over all the directions (bin -1).

    newbins gives the bins that the last click checked. The average alone gives no direction option. An observer of
    the virtual packets has no average, thus the average replaces the observers, and an observer replaces the
    average. A plot of one bin replaces the previous bin with the bin of the click.
    """
    if onebin and newbins:
        bins = newbins[:1]
    if kind == "vpkt" and ALL_DIRECTIONS_BIN in bins:
        bins = (
            (ALL_DIRECTIONS_BIN,)
            if ALL_DIRECTIONS_BIN in newbins
            else tuple(dirbin for dirbin in bins if dirbin != ALL_DIRECTIONS_BIN)
        )
    # no bin left, e.g. the average alone with no new observer, is all the directions
    if bins in {(), (ALL_DIRECTIONS_BIN,)}:
        return DirectionChoice(kind="", bins=(), usedegrees=usedegrees)
    return DirectionChoice(kind=kind, bins=bins, usedegrees=usedegrees)


def add_direction_section(
    panellayout: "QtWidgets.QVBoxLayout",
    helptexts: "Mapping[str, str]",
    modelfolder: Path | str,
    get_choice: "Callable[[], tuple[DirectionChoice, bool]]",
    on_change: "Callable[[DirectionChoice], None]",
    show_error: "Callable[[str], None]",
    has_direction_data: "Callable[[Path | str, str], bool]",
) -> "tuple[Callable[[], None], Callable[[Path | str], None]]":
    """Add the section of the viewing direction: the kind, the averages, --usedegrees, and a drop-down list of the bins.

    The first item of the list is all the directions, and the check boxes of the bins follow it. get_choice gives the
    choice of the values of the window, and whether the plot draws one bin, e.g. an emission plot. Such a plot has a
    radio button for each bin, and a click on a bin replaces the bin. on_change receives each new choice. A new kind
    keeps each bin that the kind also has. has_direction_data tells whether a model gives the plot of a bin of a kind,
    "bin" or "vpkt", with the data source of the values. The window disables each bin that has no data.

    Return the function that shows the choice of get_choice, and the function that reads the kinds of direction and
    the labels of the bins of a new first model.
    """
    from PySide6 import QtCore
    from PySide6 import QtWidgets

    _, directiongrid = add_section(panellayout, "Viewing direction")
    kindbox = QtWidgets.QComboBox()
    kindbox.setToolTip(
        "The kind of viewing direction: the direction bins (--plotviewingangle), or the observers of the virtual"
        " packets (--plotvspecpol)"
    )
    usedegreescheck = QtWidgets.QCheckBox("--usedegrees")
    usedegreescheck.setToolTip(helptexts["usedegrees"])
    add_row(directiongrid, 0, [kindbox])
    averagechecks = {
        "phi": QtWidgets.QCheckBox("--average-over-phi-angle"),
        "theta": QtWidgets.QCheckBox("--average-over-theta-angle"),
    }
    add_row(directiongrid, 1, [*averagechecks.values(), usedegreescheck])
    # the list of a model can hold 100 bins, thus a button opens it as a drop-down list, and the button gives the choice
    binbutton = QtWidgets.QPushButton()
    binbutton.setToolTip(
        "The directions of the plot: all the directions, the direction bins, or the observers of the virtual packets."
        " A plot that draws one bin, e.g. an emission plot, shows a radio button for each bin"
    )
    binmenu = QtWidgets.QMenu(binbutton)
    binbox = QtWidgets.QScrollArea()
    binbox.setWidgetResizable(True)
    binbox.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    # a check box in a widget of a menu takes its click, thus the menu stays open while the user checks several bins
    binaction = QtWidgets.QWidgetAction(binmenu)
    binaction.setDefaultWidget(binbox)
    binmenu.addAction(binaction)
    binbutton.setMenu(binmenu)
    directiongrid.addWidget(binbutton, 2, 0, 1, -1)
    binchecks: dict[int, QtWidgets.QAbstractButton] = {}
    # the labels of the bins come from the files of the model, thus the section reads them one time for each kind
    binlabels: dict[tuple[str, bool], list[tuple[int, str]]] = {}
    shownlist: tuple[str, bool, bool] | None = None
    currentmodelfolder: list[Path | str] = [modelfolder]

    def get_bins(kind: str, usedegrees: bool) -> list[tuple[int, str]]:
        if (kind, usedegrees) not in binlabels:
            binlabels[kind, usedegrees] = get_direction_bins(currentmodelfolder[0], kind, usedegrees=usedegrees)
        return binlabels[kind, usedegrees]

    def set_model(newmodelfolder: Path | str) -> None:
        nonlocal shownlist
        currentmodelfolder[0], shownlist = newmodelfolder, None
        binlabels.clear()
        kinds = get_direction_kinds(Path(newmodelfolder))
        with QtCore.QSignalBlocker(kindbox):
            kindbox.clear()
            for kind, text, dest in DIRECTION_KINDS:
                if kind in kinds:
                    kindbox.addItem(text, kind)
                    kindbox.setItemData(
                        kindbox.count() - 1, f"{helptexts[dest]} (--{dest})", QtCore.Qt.ItemDataRole.ToolTipRole
                    )
        # a model with no virtual packets has one kind, thus the box gives no choice
        kindbox.setVisible(kindbox.count() > 1)

    def get_shown_kind() -> str:
        """Return the kind of the list: the kind of the kind box, with the average that a check box selects."""
        boxkind: str = kindbox.currentData() or "bin"
        if boxkind != "bin":
            return boxkind
        return next((kind for kind, check in averagechecks.items() if check.isChecked()), "bin")

    def show_bins(kind: str, usedegrees: bool, onebin: bool) -> bool:
        """Fill the list with a button for each bin of a kind of direction. Return whether the list is new."""
        nonlocal shownlist
        if (kind, usedegrees, onebin) == shownlist:
            return False
        checklist = QtWidgets.QWidget()
        checklayout = QtWidgets.QVBoxLayout(checklist)
        checklayout.setContentsMargins(6, 4, 6, 4)
        checklayout.setSpacing(2)
        binchecks.clear()
        for dirbin, label in get_bins(kind, usedegrees):
            text = label if dirbin == ALL_DIRECTIONS_BIN else f"{dirbin}: {label}"
            check = QtWidgets.QRadioButton(text) if onebin else QtWidgets.QCheckBox(text)
            # a click on a radio button also clears the previous button, thus the toggled signal calls the handler
            # two times
            check.clicked.connect(on_bin_click)
            checklayout.addWidget(check)
            binchecks[dirbin] = check
        checklayout.addStretch(1)
        # the list shows up to 12 bins, and a longer list scrolls
        shownbins = min(len(binchecks), 12)
        lineheight = max(check.sizeHint().height() for check in binchecks.values())
        binbox.setFixedHeight(shownbins * (lineheight + 2) + 10)
        binbox.setWidget(checklist)
        shownlist = (kind, usedegrees, onebin)
        return True

    def show() -> None:
        choice, onebin = get_choice()
        # all the directions alone keep the kind box and the averages of the last kind, thus a new bin returns to them
        if choice.kind:
            boxkind = "bin" if choice.kind in BIN_KINDS else choice.kind
            with QtCore.QSignalBlocker(kindbox):
                kindbox.setCurrentIndex(max(kindbox.findData(boxkind), 0))
            for averagekind, check in averagechecks.items():
                with QtCore.QSignalBlocker(check):
                    check.setChecked(choice.kind == averagekind)
        with QtCore.QSignalBlocker(usedegreescheck):
            usedegreescheck.setChecked(choice.usedegrees)
        listkind = get_shown_kind()
        usedegreescheck.setEnabled(bool(choice.kind))
        # the data of the bins can change with the data source, e.g. a model with only the packets files
        hasbins = has_direction_data(currentmodelfolder[0], "bin")
        haslistbins = hasbins if listkind in BIN_KINDS else has_direction_data(currentmodelfolder[0], listkind)
        for averagekind, check in averagechecks.items():
            check.setEnabled(hasbins)
            check.setToolTip(
                helptexts[f"average_over_{averagekind}_angle"]
                if hasbins
                else "The model and the data source give no plot of a direction bin, thus no average over an angle"
            )
        isnewlist = show_bins(listkind, choice.usedegrees, onebin)
        checkedbins = get_checked_bins(choice)
        for dirbin, check in binchecks.items():
            with QtCore.QSignalBlocker(check):
                check.setChecked(dirbin in checkedbins)
            check.setEnabled(dirbin == ALL_DIRECTIONS_BIN or haslistbins)
            check.setToolTip(
                get_bin_tooltip(listkind, dirbin)
                if dirbin == ALL_DIRECTIONS_BIN or haslistbins
                else "The model and the data source give no plot of this direction, e.g. no *_res.out file"
            )
        labels = dict(get_bins(listkind, choice.usedegrees))
        summary = get_direction_summary(choice, labels)
        # a long label of a bin must not widen the sidebar, thus the button shows the start and the end of the text
        binbutton.setText(binbutton.fontMetrics().elidedText(summary, QtCore.Qt.TextElideMode.ElideMiddle, 320))
        binbutton.setToolTip(summary)
        if isnewlist:
            scroll_to_first_check(choice)

    def scroll_to_first_check(choice: DirectionChoice) -> None:
        # the first checked bin can be far down a list of 100 bins
        if firstcheck := binchecks.get(get_checked_bins(choice)[0]):
            QtCore.QTimer.singleShot(0, binbox, partial(binbox.ensureWidgetVisible, firstcheck))

    def on_show_menu() -> None:
        binbox.setFixedWidth(max(binbutton.width(), 280))
        scroll_to_first_check(get_choice()[0])

    def on_bin_click() -> None:
        current, onebin = get_choice()
        bins = tuple(dirbin for dirbin, check in binchecks.items() if check.isChecked())
        if not bins:
            show_error("The plot needs one direction at least")
            show()
            return
        newbins = tuple(dirbin for dirbin in bins if dirbin not in get_checked_bins(current))
        choice = get_new_direction_choice(
            get_shown_kind(), bins, newbins, usedegrees=usedegreescheck.isChecked(), onebin=onebin
        )
        # a radio button selects one bin, thus the list closes after the click
        if onebin:
            binmenu.close()
        on_change(choice)

    def on_kind() -> None:
        """Apply a new kind, a new average, or a new unit of the angles, and keep each bin that the new kind has."""
        current, onebin = get_choice()
        kind = get_shown_kind()
        usedegrees = usedegreescheck.isChecked()
        # all the directions alone give no direction option, thus a new kind or average changes only the list
        if not current.kind:
            show()
            return
        kindbins = [dirbin for dirbin, _ in get_bins(kind, usedegrees)]
        # the observers of the virtual packets have no average, thus a new kind of observers keeps no bin -1
        keptbins = tuple(
            dirbin
            for dirbin in current.bins
            if dirbin in kindbins and not (kind == "vpkt" and dirbin == ALL_DIRECTIONS_BIN)
        )
        bins = keptbins or tuple(kindbins[1:2] or kindbins[:1])
        on_change(get_new_direction_choice(kind, bins, (), usedegrees=usedegrees, onebin=onebin))

    def on_average(averagekind: str, checked: bool) -> None:
        # the averages over the two angles exclude each other, and an average applies to the direction bins
        if checked:
            for otherkind, check in averagechecks.items():
                if otherkind != averagekind:
                    with QtCore.QSignalBlocker(check):
                        check.setChecked(False)
            with QtCore.QSignalBlocker(kindbox):
                kindbox.setCurrentIndex(max(kindbox.findData("bin"), 0))
        on_kind()

    kindbox.currentIndexChanged.connect(on_kind)
    usedegreescheck.toggled.connect(on_kind)
    for averagekind, check in averagechecks.items():
        check.toggled.connect(partial(on_average, averagekind))
    binmenu.aboutToShow.connect(on_show_menu)
    set_model(modelfolder)
    return show, set_model


def add_y_axis_actions(
    menu: "QtWidgets.QMenu",
    islog: bool | None,
    haslimits: bool,
    set_yscale: "Callable[[str], None]",
    clear_limits: "Callable[[], None]",
) -> None:
    """Add the actions on the y axis of a frame to a context menu: the scale, and the automatic y range.

    islog is None for an axis with no choice of scale, e.g. a magnitude. haslimits enables Auto Y Range, which removes
    the limits that the user gave.
    """
    if islog is not None:
        menu.addAction("Linear Scale" if islog else "Log Scale").triggered.connect(
            partial(set_yscale, "linear" if islog else "log")
        )
    resetaction = menu.addAction("Auto Y Range")
    resetaction.setEnabled(haslimits)
    resetaction.triggered.connect(clear_limits)
    menu.addSeparator()


# the message of an action that reads the plot on the screen while the worker draws the plot of new values
WAIT_FOR_PLOT_MESSAGE: t.Final = (
    "The plot on the screen does not show the new values yet. Wait for the plot, then try again"
)


def read_selected_range(
    low: float, high: float, axisname: str, show_error: "Callable[[str], None]"
) -> tuple[str, str] | None:
    """Return the limits of a range that a drag across the plot selects, for a short command.

    A range with no width gives the reason to show_error and None.
    """
    if (limits := get_short_limits(low, high)) is None:
        show_error(f"The selected {axisname} range has no width. Drag across a wider range")
    return limits


def make_select_y_handler(
    plot_shows_values: "Callable[[], bool]",
    set_limits: "Callable[[str, str], None]",
    show_error: "Callable[[str], None]",
) -> "Callable[[int, float, float], None]":
    """Return the handler of a Shift-drag that gives the first frame its y range, e.g. the frame of the spectra.

    The handler receives the index of the frame and the two y values of the drag. A panel below the first frame, e.g.
    of the residuals, has its own range, thus a drag there changes nothing. set_limits receives --ymin and --ymax.
    """

    def on_select_y(frameindex: int, low: float, high: float) -> None:
        if frameindex != 0:
            return
        if not plot_shows_values():
            show_error(WAIT_FOR_PLOT_MESSAGE)
            return
        if (limits := read_selected_range(low, high, "y", show_error)) is not None:
            set_limits(*limits)

    return on_select_y


def read_limit_fields(
    fields: "Sequence[tuple[QtWidgets.QLineEdit, str]]", show_error: "Callable[[str], None]"
) -> list[str] | None:
    """Return the text of two limit fields as numbers, or "" for an empty field, which gives the automatic limit.

    fields gives each field with its flag, e.g. --ymin. A field with text that is not a number, or a minimum that is not
    less than the maximum, gives the reason to show_error and None.
    """
    limits: list[str] = []
    for edit, flag in fields:
        edit.setModified(False)
        text = edit.text().strip()
        try:
            limits.append(format(read_finite_number(text), ".10g") if text else "")
        except ValueError:
            show_error(f"Give a finite number for {flag}, or clear the field for the automatic limit")
            return None
    if limits[0] and limits[1] and not float(limits[0]) < float(limits[1]):
        show_error(f"Give a {fields[0][1]} that is less than {fields[1][1]}")
        return None
    return limits


def add_y_limits_row(
    grid: "QtWidgets.QGridLayout",
    row: int,
    helptexts: "Mapping[str, str]",
    set_limits: "Callable[[str, str], None]",
    get_drawn_limits: "Callable[[], tuple[float, float] | None]",
    show_error: "Callable[[str], None]",
) -> "Callable[[str, str], None]":
    """Add the fields of --ymin and --ymax and the button Set current y range to a row of a grid.

    set_limits receives the text of each limit, and "" gives the automatic limit. get_drawn_limits gives the y limits of
    the plot on the screen, or None while the plot does not show the values of the controls. Return the function that
    shows the limits of the values.
    """
    from PySide6 import QtWidgets

    yminedit, ymaxedit = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
    for edit, dest in ((yminedit, "ymin"), (ymaxedit, "ymax")):
        edit.setFixedWidth(110)
        edit.setPlaceholderText("auto")
        edit.setToolTip(helptexts[dest])
    setrangebutton = QtWidgets.QPushButton("Set current y range")
    setrangebutton.setToolTip(
        "Set y min and y max to the current range of the y axis. The axis then stays the same when a different option"
        " changes. Clear a field to get the automatic limit at that end again."
    )
    add_row(grid, row, [QtWidgets.QLabel("--ymin"), yminedit, QtWidgets.QLabel("--ymax"), ymaxedit, setrangebutton])

    def on_edit() -> None:
        if (limits := read_limit_fields([(yminedit, "--ymin"), (ymaxedit, "--ymax")], show_error)) is not None:
            set_limits(limits[0], limits[1])

    def on_set_range() -> None:
        if (drawnlimits := get_drawn_limits()) is None:
            show_error(WAIT_FOR_PLOT_MESSAGE)
            return
        # the limits of the plot on the screen become the limits of the command, thus the plot does not change. An
        # inverted axis, e.g. of a magnitude, gives the lower number to --ymin
        if (limits := get_short_limits(*sorted(drawnlimits))) is None:
            show_error("The y axis on the screen has no range. Give the limits in the fields")
            return
        set_limits(*limits)

    def show_limits(ymin: str, ymax: str) -> None:
        set_edit_text(yminedit, ymin)
        set_edit_text(ymaxedit, ymax)

    yminedit.editingFinished.connect(on_edit)
    ymaxedit.editingFinished.connect(on_edit)
    setrangebutton.clicked.connect(on_set_range)
    return show_limits


def make_figscale_box(
    parser: "argparse.ArgumentParser",
    helptexts: "Mapping[str, str]",
    get_rows: "Callable[[], OptionRows]",
    apply_rows: "Callable[[OptionRows], None]",
) -> "tuple[QtWidgets.QDoubleSpinBox, Callable[[OptionRows], None]]":
    """Return the box of --figscale, and the function that shows the --figscale of the option rows in the box.

    The box changes the row of --figscale in the option table. get_rows gives the current rows of the table, and
    apply_rows receives the new rows. A typed number applies when the user presses Return or leaves the box.
    """
    from PySide6 import QtWidgets

    defaultfigscale: float = parser.get_default("figscale")
    figscalebox = QtWidgets.QDoubleSpinBox()
    figscalebox.setRange(0.1, 10.0)
    figscalebox.setSingleStep(0.1)
    figscalebox.setDecimals(2)
    figscalebox.setKeyboardTracking(False)
    figscalebox.setToolTip(helptexts["figscale"])

    def on_figscale(figscale: float) -> None:
        apply_rows(set_figscale_row(get_rows(), figscale, defaultfigscale))

    def show_figscale(rows: OptionRows) -> None:
        # the box keeps its value for a row with a value that is not a number, and the plot then gives the error
        with contextlib.suppress(ValueError):
            set_spin_value(figscalebox, float((get_row_values(rows, "--figscale") or (str(defaultfigscale),))[0]))

    figscalebox.valueChanged.connect(on_figscale)
    return figscalebox, show_figscale


def make_packet_box(helptexts: "Mapping[str, str]", plotname: str) -> "QtWidgets.QComboBox":
    """Return a box with the choices UVOIR and gamma-rays for the packets of a plot, e.g. of a "spectrum".

    The index 0 gives the r-packets, and the index 1 gives the gamma packets (--gamma).
    """
    from PySide6 import QtCore
    from PySide6 import QtWidgets

    packetbox = QtWidgets.QComboBox()
    for text, tooltip in (
        ("UVOIR", f"The ultraviolet, optical, and infrared (UVOIR) {plotname} of the radiation packets (r-packets)"),
        ("\N{GREEK SMALL LETTER GAMMA}-rays", f"--gamma: {helptexts['gamma']}"),
    ):
        packetbox.addItem(text)
        packetbox.setItemData(packetbox.count() - 1, tooltip, QtCore.Qt.ItemDataRole.ToolTipRole)
    packetbox.setToolTip(
        f"The {plotname} of the r-packets (UVOIR), or of the gamma packets (\N{GREEK SMALL LETTER GAMMA}-rays, --gamma)"
    )
    return packetbox


def make_xscale_box(helptexts: "Mapping[str, str]") -> "QtWidgets.QComboBox":
    """Return a box with the choices Linear and Log for the x axis. The index 1 gives --logscalex.

    The commands have no --xscale, thus the box has no automatic scale as the y scale box has.
    """
    from PySide6 import QtCore
    from PySide6 import QtWidgets

    xscalebox = QtWidgets.QComboBox()
    for text, tooltip in (("Linear", "A linear x axis"), ("Log", f"--logscalex: {helptexts['logscalex']}")):
        xscalebox.addItem(text)
        xscalebox.setItemData(xscalebox.count() - 1, tooltip, QtCore.Qt.ItemDataRole.ToolTipRole)
    xscalebox.setToolTip("The scale of the x axis. Log gives --logscalex")
    return xscalebox


def make_yscale_box(parser: "argparse.ArgumentParser", helptexts: "Mapping[str, str]") -> "QtWidgets.QComboBox":
    """Return a box with an item for each choice of --yscale. The data of each item is its choice.

    The text of the item "auto" gives the scale of the drawn plot, thus show_auto_yscale changes it after each plot.
    """
    from PySide6 import QtWidgets

    yscalebox = QtWidgets.QComboBox()
    for yscale in get_yscale_choices(parser):
        yscalebox.addItem(yscale.capitalize(), yscale)
    # the box keeps a width for the longest text of the item "auto"
    yscalebox.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
    yscalebox.setToolTip(helptexts["yscale"])
    return yscalebox


def show_auto_yscale(yscalebox: "QtWidgets.QComboBox", yscale: str) -> None:
    """Show the scale that --yscale auto gave to the drawn plot, e.g. "Auto (log)", in the box of make_yscale_box."""
    yscalebox.setItemText(yscalebox.findData("auto"), f"Auto ({yscale})")


class TimeControls(t.NamedTuple):
    """The controls of the time section of a viewer: the time, the width of the time range, and Play."""

    timeslider: "QtWidgets.QSlider"
    timeedit: "QtWidgets.QLineEdit"
    # a viewer can put a different control in the place of the label, e.g. the rule of a continuous width
    widthlabel: "QtWidgets.QLabel"
    widthslider: "QtWidgets.QSlider"
    widthedit: "QtWidgets.QLineEdit"
    # the text of the timesteps of the time range, beside the step buttons
    timestepslabel: "QtWidgets.QLabel"
    stepbuttons: "tuple[QtWidgets.QToolButton, QtWidgets.QToolButton]"
    fpsbox: "QtWidgets.QDoubleSpinBox"
    playbutton: "QtWidgets.QToolButton"


def add_time_controls(grid: "QtWidgets.QGridLayout", firstrow: int, tips: tuple[str, str, str]) -> TimeControls:
    """Add the row of the time, the row of the width of the time range, and the row of Play to a grid.

    tips gives the tooltip of the time, of the width, and of the Play button. A viewer can put a control of its own on
    a row, e.g. the range of a plot against time on the row of the time.
    """
    from PySide6 import QtWidgets

    timetip, widthtip, playtip = tips
    timeslider, widthslider = make_slider(), make_slider()
    timeedit, widthedit = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
    widthlabel = QtWidgets.QLabel("Δ timesteps:")
    for row, (label, slider, edit, tip) in enumerate(
        [
            (QtWidgets.QLabel("Time [d]:"), timeslider, timeedit, timetip),
            (widthlabel, widthslider, widthedit, widthtip),
        ],
        start=firstrow,
    ):
        edit.setFixedWidth(110)
        for widget in (slider, edit):
            widget.setToolTip(tip)
        grid.addWidget(label, row, 0)
        grid.addWidget(slider, row, 1)
        grid.addWidget(edit, row, 2)
    timestepslabel = QtWidgets.QLabel()
    stepbuttons = (make_step_button(forward=False), make_step_button(forward=True))
    fpsbox = make_fps_box()
    playbutton = make_play_button(playtip)
    grid.addLayout(make_play_row(list(stepbuttons), timestepslabel, fpsbox, playbutton), firstrow + 2, 0, 1, -1)
    return TimeControls(
        timeslider=timeslider,
        timeedit=timeedit,
        widthlabel=widthlabel,
        widthslider=widthslider,
        widthedit=widthedit,
        timestepslabel=timestepslabel,
        stepbuttons=stepbuttons,
        fpsbox=fpsbox,
        playbutton=playbutton,
    )


# the help rows of the keys of connect_time_keys, which the table of the keys of a viewer shows
TIME_KEY_HELP_ROWS: t.Final = (
    ("<b>Left</b>, <b>Right</b>", "Move the time range to the adjacent timestep"),
    ("<b>Up</b>, <b>Down</b>", "Make the time range one timestep wider or narrower"),
    ("<b>Home</b>, <b>End</b>", "Move the time range to the first or the last valid timestep"),
)


class TimeRangeViewer[ValuesT](t.Protocol):
    """A viewer with a time range of valid timesteps, which the keys and the Play button of the time section move."""

    values: ValuesT

    def step_time(self, step: int) -> ValuesT | None:
        """Return the values with the time range step timesteps later, or None past the valid timesteps."""

    def step_width(self, step: int) -> ValuesT:
        """Return the values with step more timesteps in the time range."""

    def move_to_end(self, *, last: bool) -> ValuesT:
        """Return the values with the time range at the first or at the last valid timestep, and the same width."""


def connect_time_keys[ValuesT](
    window: "QtWidgets.QWidget",
    stepbuttons: "tuple[QtWidgets.QToolButton, QtWidgets.QToolButton]",
    viewer: TimeRangeViewer[ValuesT],
    apply: "Callable[[ValuesT], None]",
    extrakeys: "Sequence[tuple[QtCore.Qt.Key, Callable[[], None]]]" = (),
) -> None:
    """Connect the step buttons and the keys of the time section, which apply the new values of the viewer.

    Left and Right move the time by one timestep, Up and Down change the width by one timestep, and Home and End move
    the time range to the first or to the last timestep. extrakeys gives the other keys of one viewer. A text field
    takes these keys while it has the focus, and the shortcuts apply otherwise.
    """
    from PySide6 import QtCore
    from PySide6 import QtGui

    def step_time(step: int) -> None:
        if (values := viewer.step_time(step)) is not None:
            apply(values)

    previousbutton, nextbutton = stepbuttons
    previousbutton.clicked.connect(partial(step_time, -1))
    nextbutton.clicked.connect(partial(step_time, 1))
    for key, callback in (
        (QtCore.Qt.Key.Key_Left, partial(step_time, -1)),
        (QtCore.Qt.Key.Key_Right, partial(step_time, 1)),
        (QtCore.Qt.Key.Key_Up, lambda: apply(viewer.step_width(1))),
        (QtCore.Qt.Key.Key_Down, lambda: apply(viewer.step_width(-1))),
        (QtCore.Qt.Key.Key_Home, lambda: apply(viewer.move_to_end(last=False))),
        (QtCore.Qt.Key.Key_End, lambda: apply(viewer.move_to_end(last=True))),
        *extrakeys,
    ):
        QtGui.QShortcut(QtGui.QKeySequence(key), window).activated.connect(callback)


def get_next_play_time[ValuesT](viewer: TimeRangeViewer[ValuesT]) -> ValuesT:
    """Return the values of the next step of Play: the next timestep, or the first timestep after the last one."""
    values = viewer.step_time(1)
    return values if values is not None else viewer.move_to_end(last=False)


def connect_play[ValuesT](
    window: "QtWidgets.QWidget",
    timecontrols: TimeControls,
    queue: "DrawQueue[ValuesT]",
    get_next_values: "Callable[[], ValuesT | None]",
) -> "Callable[[str | None], None]":
    """Connect the Play button of the time controls, which applies the values of get_next_values after each plot.

    Play stops when get_next_values gives None or the current values, e.g. for a time range of all the valid timesteps.
    Return the function that the window calls with the message of each plot. A rejection occurs again at each step,
    thus a rejection stops Play.
    """
    playbutton, fpsbox = timecontrols.playbutton, timecontrols.fpsbox
    playtimer = make_timer(window, 0)

    def play_step() -> None:
        if not playbutton.isChecked():
            return
        values = get_next_values()
        if values is None or values == queue.viewer.values:
            playbutton.setChecked(False)
            return
        queue.apply(values, undoable=False)

    def on_play(checked: bool) -> None:
        if checked:
            play_step()

    def continue_play(message: str | None) -> None:
        if message is not None:
            playbutton.setChecked(False)
        elif playbutton.isChecked():
            # a plot that Play did not start also restarts the timer, thus one chain of steps stays. The old plot stays
            # in view while the worker draws the next one, thus the pause is the rest of the 1/fps seconds of a step
            playtimer.start(max(0, round(1000.0 / fpsbox.value() - queue.plotseconds * 1000.0)))

    playtimer.timeout.connect(play_step)
    playbutton.toggled.connect(on_play)
    return continue_play
