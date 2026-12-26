"""Make the list of the series and the popup of the line properties of a series."""

import argparse
import contextlib
import getpass
import sys
import typing as t
from functools import cache
from functools import partial
from pathlib import Path

from artistools.misc import dashes_arg
from artistools.misc import get_artis_model_folders
from artistools.misc import get_file_metadata
from artistools.misc import get_metadata_label
from artistools.misc import get_model_name
from artistools.misc import is_remote_path
from artistools.misc import LINESTYLE_ALIASES
from artistools.misc import LINESTYLE_NAMES
from artistools.misc import resolve_modelpath
from artistools.misc import SERIES_DEFAULT
from artistools.misc import split_remote_path
from artistools.misc import without_compressed_extension
from artistools.viewertools.application import add_recent_model
from artistools.viewertools.application import get_recent_models
from artistools.viewertools.application import set_drop_handler
from artistools.viewertools.core import get_path_colours
from artistools.viewertools.core import get_row_values
from artistools.viewertools.core import get_series_style
from artistools.viewertools.core import OptionRows
from artistools.viewertools.core import run_command_step
from artistools.viewertools.core import SERIES_STYLE_FLAGS
from artistools.viewertools.core import set_series_rows
from artistools.viewertools.widgets import copy_text
from artistools.viewertools.widgets import get_accent_colour
from artistools.viewertools.widgets import get_message_colours
from artistools.viewertools.widgets import GLYPH_BUTTON_STYLE
from artistools.viewertools.widgets import make_completer
from artistools.viewertools.widgets import make_elided_label
from artistools.viewertools.widgets import make_glyph_button
from artistools.viewertools.widgets import make_grip
from artistools.viewertools.widgets import make_reorder_list
from artistools.viewertools.widgets import make_screen_pixmap

if t.TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence

    from PySide6 import QtCore
    from PySide6 import QtGui
    from PySide6 import QtWidgets


# the line styles of the popup of the line properties: the value of -linestyle and the text of the button
LINESTYLE_CHOICES: t.Final = tuple(zip(LINESTYLE_NAMES, ("Solid", "Dashed", "Dotted", "Dash-dot"), strict=True))
SWATCH_WIDTH: t.Final = 36
SWATCH_HEIGHT: t.Final = 14


def get_dash_pattern(linestyle: str | None, dashes: str | None) -> list[float] | None:
    """Return the dash pattern of a line in units of its width, as matplotlib draws it, or None for a solid line.

    --dashes gives the pattern and replaces the line style. matplotlib scales a pattern by the width of the line, and a
    pattern of Qt has the same unit.
    """
    import matplotlib as mpl

    if dashes:
        with contextlib.suppress(ValueError, argparse.ArgumentTypeError):
            return list(dashes_arg(dashes))
    match LINESTYLE_ALIASES.get(linestyle or "", linestyle or "solid"):
        case "dashed":
            pattern = mpl.rcParams["lines.dashed_pattern"]
        case "dotted":
            pattern = mpl.rcParams["lines.dotted_pattern"]
        case "dashdot":
            pattern = mpl.rcParams["lines.dashdot_pattern"]
        case _:
            return None
    return [float(length) for length in pattern]


def make_line_swatch(
    colour: str, alpha: float, linewidth: float, dashpattern: "Sequence[float] | None", width: int = SWATCH_WIDTH
) -> "QtGui.QPixmap":
    """Return a short image of a line with the colour, the opacity, the width, and the dash pattern of a series.

    width is the width of the image in pixels, e.g. a smaller width for a chip beside the name of its series.
    """
    import matplotlib.colors as mplcolors
    from PySide6 import QtCore
    from PySide6 import QtGui

    height = SWATCH_HEIGHT
    pixmap = make_screen_pixmap(width, height)
    red, green, blue = (round(255 * part) for part in mplcolors.to_rgb(colour))
    pen = QtGui.QPen(QtGui.QColor(red, green, blue, round(255 * alpha)))
    # a very wide line fills the image, thus the width stays inside the height of the image
    pen.setWidthF(min(max(linewidth, 0.5), 5.0))
    # matplotlib ends each dash with no cap, and the square cap of Qt closes a short gap
    pen.setCapStyle(QtCore.Qt.PenCapStyle.FlatCap)
    if dashpattern:
        pen.setDashPattern(list(dashpattern))
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.setPen(pen)
    painter.drawLine(QtCore.QPointF(2.0, height / 2.0), QtCore.QPointF(width - 2.0, height / 2.0))
    painter.end()
    return pixmap


def make_swatch_button(name: str, width: int, onclick: "Callable[[], object]") -> "QtWidgets.QToolButton":
    """Return a button that shows the line of a series and opens the popup of its line properties.

    A series with no line keeps the space of the image of its line, thus the icon size has the full width.
    """
    from PySide6 import QtCore
    from PySide6 import QtWidgets

    button = QtWidgets.QToolButton()
    button.setObjectName("swatch")
    button.setAutoRaise(True)
    button.setIconSize(QtCore.QSize(width, SWATCH_HEIGHT))
    button.setToolTip(f"The line of {name} in the plot. Click to change the line properties")
    button.setAccessibleName(f"Set the line properties of {name}")
    button.clicked.connect(onclick)
    return button


def make_series_swatch(colour: str, style: "Mapping[str, str | None]") -> "QtGui.QPixmap":
    """Return the image of the line of a series from its colour and the values of its series style options."""
    import matplotlib as mpl

    return make_line_swatch(
        colour,
        float(style.get("--linealpha") or 1.0),
        float(style.get("--linewidth") or mpl.rcParams["lines.linewidth"]),
        get_dash_pattern(style.get("--linestyle"), style.get("--dashes")),
    )


# the pause after a change of the popup of the line properties before the plot shows it
PREVIEW_MILLISECONDS: t.Final = 250


def get_label_error(label: str) -> str | None:
    """Return why the command cannot give a label to one series of several, or None if it can.

    A list option reads a word that starts with "-" as the next flag, and it reads SERIES_DEFAULT as the automatic label
    of its series. The command then rejected the plot with a message that did not name the label, or it gave the
    automatic label.
    """
    if label.startswith("-"):
        return 'The command reads a label that starts with "-" as a flag. Start the label with a different character'
    if label == SERIES_DEFAULT:
        return f'The command reads the label "{SERIES_DEFAULT}" as the automatic label. Give a different label'
    return None


# a palette that a reader with a deficiency of colour vision can identify, which is the second row of colour buttons
SAFE_COLOURS: t.Final = ("#000000", "#e69f00", "#56b4e9", "#009e73", "#f0e442", "#0072b2", "#d55e00", "#cc79a7")


def get_button_colours() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the two rows of colour buttons of the popup: C0 to C7 of the plot style, then SAFE_COLOURS."""
    import matplotlib.colors as mplcolors

    from artistools.plottools import read_mpl_style

    cyclecolours = read_mpl_style()["axes.prop_cycle"].by_key()["color"][: len(SAFE_COLOURS)]
    return tuple(mplcolors.to_hex(colour) for colour in cyclecolours), SAFE_COLOURS


def make_colour_icon(colour: str, *, selected: bool) -> "QtGui.QIcon":
    """Return the icon of a colour button: a square of the colour, with a ring if the line has the colour."""
    import matplotlib.colors as mplcolors
    from PySide6 import QtCore
    from PySide6 import QtGui

    size = 18
    pixmap = make_screen_pixmap(size, size)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.setPen(QtGui.QPen(QtGui.QColor(128, 128, 128, 160), 1.0))
    painter.setBrush(QtGui.QColor(mplcolors.to_hex(colour)))
    painter.drawRoundedRect(QtCore.QRectF(3.5, 3.5, size - 7, size - 7), 2.0, 2.0)
    if selected:
        painter.setPen(QtGui.QPen(get_accent_colour(), 2.0))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QtCore.QRectF(1.0, 1.0, size - 2, size - 2), 3.0, 3.0)
    painter.end()
    return QtGui.QIcon(pixmap)


@cache
def get_popup_class() -> "type[QtWidgets.QDialog]":
    """Return the class of the popup of the line properties, which records the Escape key and handles Return.

    A click outside a popup and the Escape key both close it, and only Escape reverts the changes. A shortcut of the
    popup took Return from a field. Thus the function in the property "on_return" gets each Return that a field does
    not take. PySide keeps memory for each class, thus the viewers make the class one time.
    """
    from PySide6 import QtCore
    from PySide6 import QtGui
    from PySide6 import QtWidgets

    class LinePropertiesPopup(QtWidgets.QDialog):
        """A popup that sets cancelled when the user presses Escape, and gives each Return to on_return."""

        def __init__(self, parent: QtWidgets.QWidget) -> None:
            super().__init__(parent, QtCore.Qt.WindowType.Popup)
            self.cancelled = False
            self.setObjectName("linepropertiespopup")
            # a popover of macOS has round corners and a soft shadow, and macOS draws the shadow from the shape that
            # paintEvent gives. Another platform can show black corners for a transparent window, thus it takes a box
            self.rounded = sys.platform == "darwin"
            accent = get_accent_colour()
            boxstyle = (
                ""
                if self.rounded
                else "#linepropertiespopup { background: palette(window); border: 1px solid palette(mid); }"
            )
            if self.rounded:
                self.setWindowFlag(QtCore.Qt.WindowType.FramelessWindowHint)
                self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
            else:
                # a popup window has no background of its own, thus the controls showed over the window below it
                self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground)
            # the selected line style takes a tint of the accent colour of the system, as a selected button of macOS
            self.setStyleSheet(
                f"{boxstyle} {GLYPH_BUTTON_STYLE}"
                f" QToolButton:checked {{ background: rgba({accent.red()}, {accent.green()}, {accent.blue()}, 70); }}"
            )

        @t.override
        def paintEvent(self, event: QtGui.QPaintEvent, /) -> None:
            if not self.rounded:
                super().paintEvent(event)
                return
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            border = self.palette().color(QtGui.QPalette.ColorRole.Mid)
            border.setAlpha(140)
            painter.setPen(QtGui.QPen(border, 1.0))
            # a popover of Dark Mode is lighter than the window under it, thus it stands apart from the window
            fill = self.palette().color(QtGui.QPalette.ColorRole.Window)
            painter.setBrush(fill.lighter(130) if fill.lightness() < 128 else fill)
            painter.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 10.0, 10.0)
            painter.end()

        @t.override
        def keyPressEvent(self, event: QtGui.QKeyEvent, /) -> None:
            # macOS also cancels with Cmd-Period
            if event.key() == QtCore.Qt.Key.Key_Escape or event.matches(QtGui.QKeySequence.StandardKey.Cancel):
                self.cancelled = True
            elif event.key() in {QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter} and callable(
                on_return := self.property("on_return")
            ):
                on_return()
                return
            super().keyPressEvent(event)

    return LinePropertiesPopup


def edit_series_properties(
    parent: "QtWidgets.QWidget",
    name: str,
    style: "Mapping[str, str | None]",
    defaultcolour: str,
    defaultlinewidth: float,
    show_changes: "Callable[[Mapping[str, str | None] | None, bool], None]",
    flags: "Collection[str]" = SERIES_STYLE_FLAGS,
    anchor: "QtCore.QPoint | None" = None,
    *,
    linewidthscale: float = 1.0,
    labelinlist: bool = True,
) -> None:
    """Show a popup with the label and the line style of one series, and show each change in the plot immediately.

    The function returns at once, and the popup stays open. Thus the viewer can delete the widget that opened it,
    e.g. a chip that a preview makes again. The parts of the call:

    - style gives the current value of each option, or None for the default of the command. A field with the default
      gives None, thus the command then gives the series no value. An empty label gives the automatic label;
    - the popup shows only the fields of flags, e.g. a series of markers has no line style;
    - anchor is the position of the top left corner of the popup on the screen. The default is the pointer;
    - linewidthscale multiplies the width of the preview line, as --linewidthscale of plotestimators does;
    - labelinlist is True for a label of a list option such as --label, which refuses some labels.

    show_changes receives the value of each option of flags, and whether the change is a new step of Undo. The first
    change is one step, thus Undo reverts all of the popup. A click outside the popup or the Return key keeps the
    changes. A click outside keeps the old value of a field that is not valid. Return keeps the popup open for such a
    field. The Escape key gives None, and the viewer then shows the values from before the popup.
    """
    import matplotlib.colors as mplcolors
    from PySide6 import QtCore
    from PySide6 import QtGui
    from PySide6 import QtWidgets

    dialog = get_popup_class()(parent)
    dialog.setAccessibleName(f"Line Properties of {name}")
    form = QtWidgets.QFormLayout(dialog)
    # the round corners of the popup need a wider margin than a box
    form.setContentsMargins(16, 14, 16, 14)
    chosencolour: list[str | None] = [style.get("--color")]

    title = QtWidgets.QLabel(f"<b>{name}</b>")
    form.addRow(title)

    labeledit = QtWidgets.QLineEdit(style.get("--label") or "")
    labeledit.setPlaceholderText("automatic")
    labeledit.setToolTip("The label of the series in the legend (--label). Clear the field for the automatic label")
    labeledit.setMinimumWidth(240)
    form.addRow("Label:", labeledit)

    # a colour button gives a colour with one click. The field takes any colour of matplotlib, e.g. tab:red
    colourbox = QtWidgets.QWidget()
    colourgrid = QtWidgets.QGridLayout(colourbox)
    colourgrid.setContentsMargins(0, 0, 0, 0)
    colourgrid.setSpacing(0)
    colourbuttons: dict[str, QtWidgets.QToolButton] = {}
    for rowindex, colours in enumerate(get_button_colours()):
        for column, colour in enumerate(colours):
            button = QtWidgets.QToolButton()
            button.setAutoRaise(True)
            button.setToolTip(colour)
            button.setAccessibleName(f"Colour {colour}")
            button.setIconSize(QtCore.QSize(18, 18))
            colourgrid.addWidget(button, rowindex, column)
            colourbuttons[colour] = button
    defaultcolourbutton = QtWidgets.QToolButton()
    defaultcolourbutton.setText("Default")
    defaultcolourbutton.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    defaultcolourbutton.setToolTip("Give the line the colour of the command")
    colouredit = QtWidgets.QLineEdit()
    colouredit.setPlaceholderText("other, e.g. tab:red")
    colouredit.setToolTip("Any colour of matplotlib, e.g. tab:red, C3, or #1f77b4 (--color). Press Return to use it")
    colourrow = QtWidgets.QHBoxLayout()
    colourrow.addWidget(defaultcolourbutton)
    colourrow.addWidget(colouredit, 1)
    colourcolumn = QtWidgets.QVBoxLayout()
    colourcolumn.addWidget(colourbox)
    colourcolumn.addLayout(colourrow)
    form.addRow("Colour:", colourcolumn)

    # each button shows its line, thus the user sees the style before the click
    linestylegroup = QtWidgets.QButtonGroup(dialog)
    linestylerow = QtWidgets.QHBoxLayout()
    linestylerow.setSpacing(2)
    linestyle = style.get("--linestyle")
    currentlinestyle = LINESTYLE_ALIASES.get(linestyle or "", linestyle)
    linestylebuttons: dict[str | None, QtWidgets.QToolButton] = {}
    for value, text in ((None, "Default"), *LINESTYLE_CHOICES):
        button = QtWidgets.QToolButton()
        button.setCheckable(True)
        button.setAutoRaise(True)
        button.setToolTip(f"{text} line (--linestyle). A dash pattern replaces it")
        button.setAccessibleName(f"{text} Line")
        if value is None:
            button.setText(text)
        else:
            button.setIcon(QtGui.QIcon(make_line_swatch("gray", 1.0, 2.0, get_dash_pattern(value, None))))
            button.setIconSize(QtCore.QSize(SWATCH_WIDTH, SWATCH_HEIGHT))
        button.setChecked(
            value == currentlinestyle or (value is None and currentlinestyle not in dict(LINESTYLE_CHOICES))
        )
        linestylegroup.addButton(button)
        linestylerow.addWidget(button)
        linestylebuttons[value] = button
    linestylerow.addStretch(1)
    form.addRow("Line style:", linestylerow)

    dashesedit = QtWidgets.QLineEdit(style.get("--dashes") or "")
    dashesedit.setPlaceholderText("none, e.g. 5,2")
    dashesedit.setToolTip(
        "The lengths of each dash and each gap in units of the line width (--dashes), e.g. 5,2. The pattern replaces"
        " the line style"
    )
    form.addRow("Dash pattern:", dashesedit)

    def make_default_spinbox(
        lowest: float, high: float, step: float, value: str | None, tooltip: str
    ) -> QtWidgets.QDoubleSpinBox:
        # the lowest value of the box shows "Default", which gives the series no value, see get_box_text
        box = QtWidgets.QDoubleSpinBox()
        box.setRange(lowest, high)
        box.setSingleStep(step)
        box.setDecimals(2)
        box.setSpecialValueText("Default")
        box.setValue(float(value) if value else lowest)
        box.setToolTip(tooltip)
        # a form of the macOS style keeps a field at its size hint, which leaves no space for the text "Default"
        box.setMinimumWidth(box.fontMetrics().horizontalAdvance("Default") + 56)
        return box

    widthbox = make_default_spinbox(
        0.0, 10.0, 0.25, style.get("--linewidth"), "The width of the line in points (--linewidth)"
    )
    # an opacity of 0 hides the line, thus the value of "Default" is below 0
    alphabox = make_default_spinbox(
        -0.05,
        1.0,
        0.05,
        style.get("--linealpha"),
        "The opacity of the line, from 0 (clear) to 1 (opaque) (--linealpha)",
    )
    widthrow = QtWidgets.QHBoxLayout()
    widthrow.addWidget(widthbox)
    widthrow.addWidget(QtWidgets.QLabel("Opacity:"))
    widthrow.addWidget(alphabox)
    widthrow.addStretch(1)
    form.addRow("Width:", widthrow)

    previewlabel = QtWidgets.QLabel()
    form.addRow("Preview:", previewlabel)
    errorlabel = QtWidgets.QLabel()
    errorlabel.setStyleSheet(f"color: {get_message_colours()[0]};")
    errorlabel.hide()
    form.addRow(errorlabel)

    resetbutton = QtWidgets.QPushButton("Reset")
    # the Return key keeps the changes, thus Reset is not the default button of the popup
    resetbutton.setAutoDefault(False)
    resetbutton.setToolTip("Give each property the default of the command")
    hintlabel = QtWidgets.QLabel("Escape reverts the changes")
    hintlabel.setForegroundRole(QtGui.QPalette.ColorRole.PlaceholderText)
    bottomrow = QtWidgets.QHBoxLayout()
    bottomrow.addWidget(hintlabel, 1)
    bottomrow.addWidget(resetbutton)
    form.addRow(bottomrow)

    def get_dashes() -> str | None:
        """Return the dash pattern of the field, or None for an empty field. Raise ValueError for a bad pattern."""
        text = dashesedit.text().strip()
        if not text:
            return None
        try:
            return ",".join(format(length, "g") for length in dashes_arg(text))
        except argparse.ArgumentTypeError as exc:
            raise ValueError(str(exc)) from exc

    def get_label() -> str | None:
        """Return the label of the field, or None for an empty field. Raise ValueError for a label of no command.

        The label of the command stays valid, e.g. "-1 day" of the only series of the command, which joins its flag.
        """
        label = labeledit.text().strip()
        if labelinlist and label != (style.get("--label") or "") and (error := get_label_error(label)) is not None:
            raise ValueError(error)
        return label or None

    def get_linestyle() -> str | None:
        return next((value for value, button in linestylebuttons.items() if button.isChecked()), None)

    def get_box_text(box: QtWidgets.QDoubleSpinBox) -> str | None:
        """Return the value of a box as text, or None for the lowest value, which shows "Default"."""
        return None if box.value() <= box.minimum() else format(box.value(), "g")

    def show_preview() -> None:
        previewtimer.start()
        colour = chosencolour[0] or defaultcolour
        selected = mplcolors.to_hex(colour) if chosencolour[0] is not None else None
        for buttoncolour, button in colourbuttons.items():
            button.setIcon(make_colour_icon(buttoncolour, selected=buttoncolour == selected))
        defaultcolourbutton.setIcon(make_colour_icon(defaultcolour, selected=chosencolour[0] is None))
        dashes = None
        try:
            get_label()
            dashes = get_dashes()
        except ValueError as exc:
            errorlabel.setText(str(exc))
            errorlabel.show()
        else:
            errorlabel.hide()
        previewlabel.setPixmap(
            make_line_swatch(
                colour,
                float(get_box_text(alphabox) or 1.0),
                float(get_box_text(widthbox) or defaultlinewidth) * linewidthscale,
                get_dash_pattern(get_linestyle(), dashes) if "--linestyle" in flags else None,
            )
        )

    def choose_colour(colour: str | None) -> None:
        chosencolour[0] = colour
        show_preview()

    def on_colour_edit() -> None:
        text = colouredit.text().strip()
        if not text:
            return
        if mplcolors.is_color_like(text):
            colouredit.clear()
            choose_colour(text)
        else:
            errorlabel.setText(f"'{text}' is not a colour of matplotlib. Type a colour such as tab:red or #1f77b4")
            errorlabel.show()

    # Reset gives each option the default, also a value that no field shows, e.g. an empty label
    resetdone = [False]

    def on_restore_defaults() -> None:
        labeledit.clear()
        chosencolour[0] = None
        linestylebuttons[None].setChecked(True)
        dashesedit.clear()
        widthbox.setValue(widthbox.minimum())
        alphabox.setValue(alphabox.minimum())
        resetdone[0] = True
        show_preview()

    def get_widget_values(*, lenient: bool = False) -> dict[str, str | None] | None:
        """Return the field value of each option of flags, or None for a bad label or dash pattern.

        With lenient, a bad label or dash pattern gives the value from before the popup.
        """
        try:
            label = get_label()
        except ValueError:
            if not lenient:
                return None
            label = style.get("--label")
        try:
            dashes = get_dashes()
        except ValueError:
            if not lenient:
                return None
            dashes = style.get("--dashes")
        values = {
            "--label": label,
            "--color": chosencolour[0],
            "--linestyle": get_linestyle(),
            "--dashes": dashes,
            "--linewidth": get_box_text(widthbox),
            "--linealpha": get_box_text(alphabox),
        }
        return {flag: value for flag, value in values.items() if flag in flags}

    def get_changes(*, lenient: bool = False) -> dict[str, str | None] | None:
        """Return the value of each option of flags, or None for a bad label or dash pattern, see get_widget_values.

        A field cannot show each value of the command, e.g. a width above the range of its box, an empty label that
        hides the series, or a line style that the popup does not list. Thus an option keeps its value of the command
        until the user changes its field or clicks Reset.
        """
        if (widgetvalues := get_widget_values(lenient=lenient)) is None:
            return None
        if resetdone[0]:
            return widgetvalues
        return {
            flag: value if value != openwidgetvalues.get(flag) else style.get(flag)
            for flag, value in widgetvalues.items()
        }

    # the values that the plot shows, and whether a change of the popup made the step of Undo
    shownchanges: list[dict[str, str | None] | None] = [None]
    madestep = [False]

    def show_plot_changes(*, lenient: bool = False) -> None:
        changes = get_changes(lenient=lenient)
        if changes is None or changes == shownchanges[0]:
            return
        show_changes(changes, not madestep[0])
        shownchanges[0], madestep[0] = changes, True

    # a typed label or a typed pattern gives a plot after a short pause, and not after each key. A bad field keeps its
    # value from before the popup, thus the plot still shows the changes of the other fields
    previewtimer = QtCore.QTimer(dialog)
    previewtimer.setSingleShot(True)
    previewtimer.setInterval(PREVIEW_MILLISECONDS)
    previewtimer.timeout.connect(partial(show_plot_changes, lenient=True))

    def on_return() -> None:
        # the colour field takes its own Return, which applies the typed colour. An empty field has no colour to apply
        if colouredit.hasFocus() and colouredit.text().strip():
            return
        # a bad label or dash pattern keeps the popup open, and the red text gives the reason
        if get_changes() is None:
            try:
                get_label()
            except ValueError:
                labeledit.setFocus()
            else:
                dashesedit.setFocus()
            return
        dialog.accept()

    def on_finished() -> None:
        previewtimer.stop()
        try:
            if not getattr(dialog, "cancelled", False):
                show_plot_changes(lenient=True)
            elif madestep[0]:
                # the old values revert the step of the first change, thus show_changes makes no new step of Undo
                newstep = False
                show_changes(None, newstep)
        finally:
            dialog.deleteLater()

    for colour, button in colourbuttons.items():
        button.clicked.connect(partial(choose_colour, colour))
    defaultcolourbutton.clicked.connect(partial(choose_colour, None))
    colouredit.returnPressed.connect(on_colour_edit)
    linestylegroup.buttonClicked.connect(show_preview)
    dashesedit.textChanged.connect(show_preview)
    widthbox.valueChanged.connect(show_preview)
    alphabox.valueChanged.connect(show_preview)
    resetbutton.clicked.connect(on_restore_defaults)
    labeledit.textChanged.connect(show_preview)
    dialog.setProperty("on_return", on_return)
    dialog.finished.connect(on_finished)
    for flag, field in (
        ("--label", labeledit),
        ("--color", colourcolumn),
        ("--linestyle", linestylerow),
        ("--dashes", dashesedit),
        ("--linewidth", widthrow),
    ):
        form.setRowVisible(field, flag in flags)
    show_preview()
    previewtimer.stop()
    openwidgetvalues = get_widget_values() or {}
    shownchanges[0] = get_changes()

    dialog.adjustSize()
    position = anchor if anchor is not None else QtGui.QCursor.pos()
    screen = QtWidgets.QApplication.screenAt(position) or QtWidgets.QApplication.primaryScreen()
    if screen is not None:
        # the popup stays inside the screen, e.g. for a chip at the bottom of the panel
        area = screen.availableGeometry()
        position = QtCore.QPoint(
            min(max(position.x(), area.left()), area.right() - dialog.width()),
            min(max(position.y(), area.top()), area.bottom() - dialog.height()),
        )
    dialog.move(position)
    # exec() blocked a click outside the popup on macOS, and its event loop ran in the handler of a deleted chip. Thus
    # the popup is not modal, and on_finished ends it
    dialog.show()
    labeledit.setFocus()


def get_short_item_text(itemtext: str) -> str:
    """Return the kind and the name of the last folder or file of an item text, e.g. "Model: mymodel".

    A full path took most of the width of a row, and a long path showed only its start and its end.
    """
    kind, separator, path = itemtext.partition(": ")
    if not separator:
        return itemtext
    name = path.rstrip("/").rpartition("/")[2] or path
    return f"{kind}: {name}"


# the object name of a button of a row of the series list, which shows only under the pointer or when the list selects
# the row
HOVER_WIDGET_NAME: t.Final = "rowhoverwidget"


@cache
def get_hover_row_class() -> "type[QtWidgets.QWidget]":
    """Return the class of a row of the series list, which shows its buttons only under the pointer or if selected.

    The buttons of each row took the attention from the names. The context menu and the keys give the same actions,
    thus the keyboard and VoiceOver reach them while the buttons are hidden.
    """
    from PySide6 import QtCore
    from PySide6 import QtGui
    from PySide6 import QtWidgets

    class HoverRow(QtWidgets.QWidget):
        """A row that shows its buttons under the pointer or while the list selects it."""

        @t.override
        def enterEvent(self, event: QtGui.QEnterEvent, /) -> None:
            super().enterEvent(event)
            show_row_buttons(self, visible=True)

        @t.override
        def leaveEvent(self, event: QtCore.QEvent, /) -> None:
            super().leaveEvent(event)
            show_row_buttons(self, visible=bool(self.property("rowselected")))

    return HoverRow


def make_hover_widget(widget: "QtWidgets.QWidget") -> None:
    """Make a widget of a row show only under the pointer or if the list selects the row. It keeps its place."""
    widget.setObjectName(HOVER_WIDGET_NAME)
    # a hidden button keeps its place, thus the name and the path do not move under the pointer
    policy = widget.sizePolicy()
    policy.setRetainSizeWhenHidden(True)
    widget.setSizePolicy(policy)
    widget.hide()


def set_row_selected(row: "QtWidgets.QWidget", *, selected: bool) -> None:
    """Show the buttons of a row of the series list while the list selects it or the pointer is over it."""
    row.setProperty("rowselected", selected)
    show_row_buttons(row, visible=selected or row.underMouse())


def show_row_buttons(row: "QtWidgets.QWidget", *, visible: bool) -> None:
    """Show or hide the buttons of a row of the series list."""
    from PySide6 import QtWidgets

    for widget in row.findChildren(QtWidgets.QWidget, HOVER_WIDGET_NAME):
        widget.setVisible(visible)


def make_path_menu_action(menu: "QtWidgets.QMenu", folder: str, width: int) -> "QtGui.QAction":
    """Return a menu item with the name of a folder, and its parent folder in a very small font under the name.

    One item of a menu has one font, thus the item is a widget with two labels. The item is as wide as the width, e.g.
    the width of the list of series, or as the menu if the menu is wider. The parent folder fills the width of the item,
    and a longer path shows its start and its end, e.g. /Users/luke…/kilonova_runs. The tooltip gives the full path.
    """
    from PySide6 import QtCore
    from PySide6 import QtGui
    from PySide6 import QtWidgets

    action = QtWidgets.QWidgetAction(menu)
    item = get_path_menu_item_class()(action, menu)
    item.setObjectName("pathmenuitem")
    item.setToolTip(folder)
    layout = QtWidgets.QVBoxLayout(item)
    margin = 14
    layout.setContentsMargins(margin, 3, margin, 3)
    layout.setSpacing(0)
    item.setMinimumWidth(width)
    namelabel = QtWidgets.QLabel(Path(folder).name)
    # the label shortens the path to the width that the menu gives it, and a path that a fixed width shortened left a
    # space at the right of a wider menu
    pathlabel = make_elided_label(get_menu_parent_text(folder))
    pathlabel.setToolTip(folder)
    font = pathlabel.font()
    font.setPointSizeF(font.pointSizeF() * 0.75)
    pathlabel.setFont(font)
    pathlabel.setForegroundRole(QtGui.QPalette.ColorRole.PlaceholderText)
    layout.addWidget(namelabel)
    layout.addWidget(pathlabel)
    item.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground)
    item.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
    # the menu draws no highlight for a widget, thus the item takes the colours of a selected menu item. A style sheet
    # applies a state such as :hover only to the widget that it names and not to the labels in it, thus a property
    # gives the state. The palette greys the text of a disabled item
    item.setStyleSheet(
        '#pathmenuitem[highlighted="true"] { background: palette(highlight); }'
        ' #pathmenuitem[highlighted="true"] QLabel { color: palette(highlighted-text); }'
    )
    action.setDefaultWidget(item)
    return action


def get_menu_parent_text(folder: str) -> str:
    """Return the parent folder of a model for a menu, e.g. "vae26:~/short" for the model "vae26:~/short/mymodel".

    The first line of the menu item gives the name of the model folder, thus the second line leaves it out. A remote
    path gives its host and "~" for its home folder. The host gives its home folder only through ssh, thus the home
    folder of a remote user is /home/user or /Users/user. The user is the user of "user@host", or the local user.
    """
    if (remoteparts := split_remote_path(folder)) is None:
        return str(Path(folder).parent)
    host, hostpath = remoteparts
    user = host.partition("@")[0] if "@" in host else getpass.getuser()
    hostpathtext = str(hostpath.parent)
    for home in (f"/home/{user}", f"/Users/{user}"):
        hostpathtext = get_path_with_tilde(hostpathtext, home)
    return f"{host}:{hostpathtext}"


def get_path_with_tilde(path: str, home: str) -> str:
    """Return the path with "~" in place of the home folder at its start."""
    if path == home or path.startswith(f"{home}/"):
        return f"~{path.removeprefix(home)}"
    return path


@cache
def get_path_menu_item_class() -> "Callable[[QtGui.QAction, QtWidgets.QMenu], QtWidgets.QWidget]":
    """Return the class of the widget of a menu item of a path, which triggers its action at a click or at Return.

    A menu triggers no widget item, thus the widget triggers the action and closes the menu.
    """
    from PySide6 import QtCore
    from PySide6 import QtGui
    from PySide6 import QtWidgets

    class PathMenuItem(QtWidgets.QWidget):
        """The widget of a menu item of a path."""

        def __init__(self, action: QtGui.QAction, menu: QtWidgets.QMenu) -> None:
            super().__init__()
            self.action = action
            self.menu = menu

        def choose(self) -> None:
            if self.isEnabled():
                self.menu.close()
                self.action.trigger()

        def set_highlighted(self, highlighted: bool) -> None:
            self.setProperty("highlighted", highlighted and self.isEnabled())
            # a new value of a property changes no style until the style polishes the widgets again
            for widget in (self, *self.findChildren(QtWidgets.QLabel)):
                widget.style().unpolish(widget)
                widget.style().polish(widget)

        @t.override
        def enterEvent(self, event: QtGui.QEnterEvent, /) -> None:
            super().enterEvent(event)
            self.set_highlighted(True)

        @t.override
        def leaveEvent(self, event: QtCore.QEvent, /) -> None:
            super().leaveEvent(event)
            self.set_highlighted(self.hasFocus())

        @t.override
        def focusInEvent(self, event: QtGui.QFocusEvent, /) -> None:
            super().focusInEvent(event)
            self.set_highlighted(True)

        @t.override
        def focusOutEvent(self, event: QtGui.QFocusEvent, /) -> None:
            super().focusOutEvent(event)
            self.set_highlighted(self.underMouse())

        @t.override
        def mouseReleaseEvent(self, event: QtGui.QMouseEvent, /) -> None:
            super().mouseReleaseEvent(event)
            if self.rect().contains(event.position().toPoint()):
                self.choose()

        @t.override
        def keyPressEvent(self, event: QtGui.QKeyEvent, /) -> None:
            if event.key() in {QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter, QtCore.Qt.Key.Key_Space}:
                self.choose()
                return
            super().keyPressEvent(event)

    return PathMenuItem


class SeriesRow(t.NamedTuple):
    """One row of the list of series of a viewer, which is an ARTIS model or a file of reference data."""

    path: str
    # the name of the series in the legend, and True if -label gives it
    name: str
    labelled: bool
    # the kind and the full path of the series, e.g. "Model: /data/mymodel"
    itemtext: str
    tooltip: str
    swatch: "QtGui.QPixmap"
    # the reason that the user cannot remove the row, e.g. for the last model, or None
    removereason: str | None
    # a glyph after the path, e.g. the mark of the model that gives the timesteps, and its tooltip
    mark: tuple[str, str] | None
    # the menu items of one viewer, with the text, whether the item is on, and the action
    extraactions: "tuple[tuple[str, bool, Callable[[], object]], ...]"


class ReferenceData(t.NamedTuple):
    """The reference data of the series of a viewer, e.g. the reference spectra, and the rules of its command."""

    # the kind of one series, e.g. "reference spectrum"
    kind: str
    # the folder of the reference data in the data of artistools
    folder: Path
    # return the file of a name in the working folder or in the reference data, or None
    find: "Callable[[str], Path | None]"
    # return True if a path names a file of reference data and not an ARTIS model
    is_reference: "Callable[[str], bool]"
    # the series style options of a series of reference data, e.g. a light curve of markers has no line style
    styleflags: tuple[str, ...]
    example: str


# the paths of a command that gives no path, which reads the model of the working folder
DEFAULT_SERIES_PATHS: t.Final = (".",)


def is_model_path(path: str) -> bool:
    """Return True if the path of a series names an ARTIS model. A plot needs one model at least."""
    return bool(get_artis_model_folders([path]))


def get_series_full_path(reference: ReferenceData, path: str) -> Path:
    """Return the full path of the folder or the file of a series, e.g. of "." or of a name of a reference file.

    Two spellings of one series, e.g. "." and the full path of the working folder, then give the same path. A model
    on a different host keeps its path.
    """
    if reference.is_reference(path):
        return (reference.find(path) or Path(path)).resolve()
    return resolve_modelpath(path)


def get_series_item_text(reference: ReferenceData, path: str) -> str:
    """Return the text of a path in the list of series: the kind and the full path.

    The list shortens a long path in the middle, thus the text keeps the start and the end of the path.
    """
    if reference.is_reference(path):
        return f"Reference: {(reference.find(path) or Path(path)).absolute()}"
    return f"Model: {path if is_remote_path(path) else Path(path).absolute()}"


def get_series_name(reference: ReferenceData, path: str) -> str:
    """Return the legend label of a series with no --label, with no time in the label of a model.

    A series of reference data takes the label of the command, thus the list and the legend show the same label.
    """
    if not reference.is_reference(path):
        return get_model_name(path)
    filepath = reference.find(path)
    return get_metadata_label(get_file_metadata(filepath) if filepath is not None else {}, path)


def get_series_colours(reference: ReferenceData, paths: "Sequence[str]", rows: OptionRows) -> list[str]:
    """Return the colour of each series, as the command gives it with the --color of the option rows."""
    return get_path_colours(paths, [reference.is_reference(path) for path in paths], rows)


def make_series_rows(reference: ReferenceData, paths: "Sequence[str]", rows: OptionRows) -> list[SeriesRow]:
    """Return a row of the list for each series, with the style of the series in the option rows."""
    import matplotlib.colors as mplcolors

    models = [path for path in paths if is_model_path(path)]
    colours = get_series_colours(reference, paths, rows)
    seriesrows: list[SeriesRow] = []
    for index, path in enumerate(paths):
        style = get_series_style(rows, paths, path, occurrence=list(paths[:index]).count(path))
        itemtext = get_series_item_text(reference, path)
        seriesrows.append(
            SeriesRow(
                path=path,
                name=style["--label"] or get_series_name(reference, path),
                labelled=style["--label"] is not None,
                itemtext=itemtext,
                tooltip=itemtext,
                swatch=make_series_swatch(mplcolors.to_hex(colours[index]), style),
                removereason=(
                    "The plot needs one ARTIS model at least. Add a different model first" if models == [path] else None
                ),
                mark=None,
                extraactions=(),
            )
        )
    return seriesrows


def get_session_tokens(tokens: "Sequence[str]", paths: "Sequence[str]") -> list[str]:
    """Return the command tokens that open a window again at the next start.

    A command with no path reads the working folder, and the next start can be in a different folder. Thus the tokens
    then start with the full path of the working folder.
    """
    return [str(Path.cwd()), *tokens] if tuple(paths) == DEFAULT_SERIES_PATHS else list(tokens)


def get_reference_names(folder: Path) -> list[str]:
    """Return the names of the files of a folder of reference data, without the suffix of a compressed file.

    A command finds a compressed file by the name without the suffix. A metadata file with no data file beside it
    gives no name, because the command has no data to read.
    """
    names = {
        without_compressed_extension(path).name
        for path in folder.iterdir()
        if path.is_file() and not path.name.startswith(".") and not path.name.endswith(".meta.yml")
    }
    return sorted(names, key=str.lower)


def get_reference_token(filename: str, find: "Callable[[str], Path | None]") -> str:
    """Return the name of a reference file if find gives that same file for the name, and the path if not.

    A command searches the working folder before the reference data of artistools. Thus a file of the same name in
    the working folder takes the place of a file from the reference data. The name alone gives a short command.
    """
    found = find(Path(filename).name)
    return Path(filename).name if found is not None and found.resolve() == Path(filename).resolve() else filename


class SeriesListActions(t.NamedTuple):
    """The functions of a viewer that the list of series calls."""

    get_paths: "Callable[[], Sequence[str]]"
    # return the rows of the option table, which hold the style of each series, e.g. --label
    get_rows: "Callable[[], OptionRows]"
    # apply a new list of paths, e.g. a new order, an added path, or a removed path
    apply_paths: "Callable[[Sequence[str], Sequence[int | None] | None], None]"
    # apply new rows of the option table, e.g. a new --label of a series. The flag is True for a change that makes a
    # new step of Undo
    apply_rows: "Callable[[OptionRows, bool], None]"
    show_error: "Callable[[str], None]"
    # give a row the parts of one viewer, e.g. a mark
    extend_row: "Callable[[SeriesRow], SeriesRow] | None" = None
    # return the part of the values that extend_row shows, thus a change of that part makes the rows again
    get_extrakey: "Callable[[], object] | None" = None


def add_series_list(
    grid: "QtWidgets.QGridLayout",
    window: "QtWidgets.QMainWindow",
    show_note: "Callable[[str], None]",
    listtooltip: str,
    reference: ReferenceData,
    actions: SeriesListActions,
) -> "Callable[[], None]":
    """Add the list of the series of a viewer, with the row that adds a model or a file of reference data.

    Each row shows the number, the image of the line, the name, and the path of a series, and buttons that move it
    and remove it. A double-click opens the line properties of the series, and the context menu of a row gives each
    action. A drag or Alt-Up and Alt-Down change the order. A folder or a file that the user drops on the window adds a
    series.

    Return the function that shows the rows. It makes the rows again only for new paths, new styles, or a new key of
    actions.get_extrakey. Each row reads the name of its series, thus a new row takes time.
    """
    import matplotlib as mpl
    import matplotlib.colors as mplcolors
    import shiboken6
    from PySide6 import QtCore
    from PySide6 import QtGui
    from PySide6 import QtWidgets

    def apply_paths(paths: "Sequence[str]", sourceindices: "Sequence[int | None] | None" = None) -> None:
        """Apply a new list of series. A SystemExit in a Qt slot ends the process, thus an error stays here."""

        def apply_new_paths() -> None:
            actions.apply_paths(paths, sourceindices)

        if (message := run_command_step(apply_new_paths, quiet=False)) is not None:
            actions.show_error(message)

    def move_row(row: int, step: int) -> None:
        """Move the series of a row one row up or down, and select it."""
        paths = list(actions.get_paths())
        if row < 0 or not 0 <= row + step < len(paths):
            return
        order: list[int | None] = list(range(len(paths)))
        order.insert(row + step, order.pop(row))
        paths.insert(row + step, paths.pop(row))
        apply_paths(paths, order)
        serieslist.setCurrentRow(row + step)

    serieslist = make_reorder_list(lambda step: move_row(serieslist.currentRow(), step))
    # the widget of each row shows the text beside its buttons, thus the list draws no text of its own
    serieslist.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    serieslist.setToolTip(listtooltip)
    # a tool button with a menu arrow took the small font and the flat frame of the macOS style, thus two push buttons
    # give the dialog and the menu of the recent models
    addmodelbutton = QtWidgets.QPushButton("Add Model…")
    addmodelbutton.setToolTip("Add the folder of an ARTIS model")
    recentmodelsbutton = QtWidgets.QPushButton("Recent")
    recentmodelsbutton.setToolTip("Add one of the models that a window opened recently")
    recentmodelsmenu = QtWidgets.QMenu(recentmodelsbutton)
    recentmodelsbutton.setMenu(recentmodelsmenu)
    referenceedit = QtWidgets.QLineEdit()
    referenceedit.setPlaceholderText(f"Add a {reference.kind}, e.g. {reference.example}")
    referenceedit.setToolTip(
        f"Type part of the name of a {reference.kind} in the data of artistools, then press Return. A name of a file"
        " in the working folder also works."
    )
    referencecompleter = make_completer(get_reference_names(reference.folder), referenceedit)
    referenceedit.setCompleter(referencecompleter)
    openreferencebutton = QtWidgets.QPushButton("Open…")
    openreferencebutton.setToolTip(f"Add the file of a {reference.kind} from a folder")
    addrow = QtWidgets.QHBoxLayout()
    addrow.addWidget(referenceedit, 1)
    addrow.addWidget(openreferencebutton)
    addrow.addWidget(addmodelbutton)
    addrow.addWidget(recentmodelsbutton)
    grid.addWidget(serieslist, 0, 0, 1, -1)
    grid.addLayout(addrow, 1, 0, 1, -1)

    # the key and the paths of the rows that show_rows made. A drag moves the rows, and the rows then show old numbers
    # and old buttons until show_rows makes them again
    shown: list[tuple[object, tuple[str, ...]] | None] = [None]

    def add_paths(paths: "Sequence[str]") -> None:
        """Add each series whose full path the list does not hold yet. A cancelled dialog gives no path."""
        if not paths:
            return
        current = list(actions.get_paths())
        fullpaths = {get_series_full_path(reference, path) for path in current}
        newpaths: list[str] = []
        for path in paths:
            if (fullpath := get_series_full_path(reference, path)) not in fullpaths:
                fullpaths.add(fullpath)
                newpaths.append(path)
        if not newpaths:
            actions.show_error("The list already holds each of these series")
            return
        apply_paths((*current, *newpaths))

    def remove_path(index: int) -> None:
        oldpaths = actions.get_paths()
        order = [other for other in range(len(oldpaths)) if other != index]
        paths = [oldpaths[other] for other in order]
        # the time controls read the timesteps of a model, thus the plot needs an ARTIS model
        if not any(is_model_path(other) for other in paths):
            actions.show_error(
                "The plot needs one ARTIS model at least. Add a different model before you remove this one"
            )
            return
        apply_paths(paths, order)

    def copy_path(path: str) -> None:
        copy_text(str(get_series_full_path(reference, path)))
        show_note("Copied the path")

    def open_folder(path: str) -> None:
        """Open the folder of a model, or the folder that holds a reference file, in the file manager."""
        fullpath = get_series_full_path(reference, path)
        folder = fullpath if fullpath.is_dir() else fullpath.parent
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))

    def edit_properties(index: int) -> None:
        """Ask for the style of the line of a series, e.g. the label, the colour, and the width."""
        paths, rows = actions.get_paths(), actions.get_rows()
        if not 0 <= index < len(paths):
            return
        path = paths[index]
        occurrence = list(paths[:index]).count(path)
        # the colour of the popup for "Default" is the colour that the series has with no --color of its own
        defaultrows = set_series_rows(rows, paths, path, {"--color": None}, occurrence=occurrence)
        defaultcolour = get_series_colours(reference, paths, defaultrows)[index]
        style = get_series_style(rows, paths, path, occurrence=occurrence)

        def show_changes(changes: "Mapping[str, str | None] | None", undoable: bool) -> None:
            # a change applies to the current values, because the window can change them while the popup is open, e.g.
            # Play. A value of None for changes gives the series its style from before the popup
            newstyle = style if changes is None else changes
            currentpaths = actions.get_paths()
            if list(currentpaths).count(path) > occurrence:
                actions.apply_rows(
                    set_series_rows(actions.get_rows(), currentpaths, path, newstyle, occurrence=occurrence), undoable
                )

        edit_series_properties(
            window,
            style["--label"] or get_series_name(reference, path),
            style,
            mplcolors.to_hex(defaultcolour),
            float(mpl.rcParams["lines.linewidth"]),
            show_changes,
            flags=reference.styleflags if reference.is_reference(path) else SERIES_STYLE_FLAGS,
        )

    def make_row(index: int, count: int, seriesrow: SeriesRow) -> QtWidgets.QWidget:
        path, name = seriesrow.path, seriesrow.name
        row = get_hover_row_class()()
        row.setToolTip(seriesrow.tooltip)
        rowlayout = QtWidgets.QHBoxLayout(row)
        rowlayout.setContentsMargins(4, 0, 2, 0)
        rowlayout.setSpacing(2)
        rowlayout.addWidget(QtWidgets.QLabel(f"<b>{index + 1}</b>"))
        # the new list replaces this row, thus each action of a button waits until the click ends
        swatch = make_swatch_button(
            name, SWATCH_WIDTH, partial(QtCore.QTimer.singleShot, 0, window, partial(edit_properties, index))
        )
        swatch.setIcon(QtGui.QIcon(seriesrow.swatch))
        rowlayout.addWidget(swatch)
        # a label of the legend can be a long path, thus the name keeps its full width only while the row has room
        namelabel = make_elided_label(name)
        namelabel.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Preferred)
        namelabel.setToolTip(
            f"The --label of the series: {name}. Double-click the row to change it in the line properties"
            if seriesrow.labelled
            else f"The name of the series in the legend: {name}. Double-click the row to give it a --label"
        )
        rowlayout.addWidget(namelabel)
        rowlayout.addSpacing(6)
        # the row gives the kind and the folder name, and the tooltip gives the full path
        pathlabel = make_elided_label(get_short_item_text(seriesrow.itemtext))
        pathlabel.setToolTip(seriesrow.itemtext)
        pathlabel.setEnabled(False)
        rowlayout.addWidget(pathlabel, 1)
        if seriesrow.mark is not None:
            marklabel = QtWidgets.QLabel(seriesrow.mark[0])
            marklabel.setToolTip(seriesrow.mark[1])
            rowlayout.addWidget(marklabel)
        for symbol, tooltip, enabled, action in (
            ("chevron.up", f"Move {name} up (Alt-Up)", index > 0, partial(move_row, index, -1)),
            ("chevron.down", f"Move {name} down (Alt-Down)", index < count - 1, partial(move_row, index, 1)),
            ("xmark", f"Remove {name} from the plot", seriesrow.removereason is None, partial(remove_path, index)),
        ):
            button = make_glyph_button(symbol, tooltip, tooltip)
            button.setEnabled(enabled)
            if symbol == "xmark" and seriesrow.removereason is not None:
                button.setToolTip(seriesrow.removereason)
            button.clicked.connect(partial(QtCore.QTimer.singleShot, 0, window, action))
            rowlayout.addWidget(button)
            make_hover_widget(button)
        grip = make_grip("Drag the row to move the series")
        rowlayout.addWidget(grip)
        make_hover_widget(grip)
        # the context menu gives each action, thus the keyboard and VoiceOver can also reach them
        row.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        row.customContextMenuRequested.connect(partial(on_row_menu, row))
        for text, enabled, action in (
            ("Move to Top", index > 0, partial(move_row, index, -index)),
            ("Move to Bottom", index < count - 1, partial(move_row, index, count - 1 - index)),
            *seriesrow.extraactions,
            ("Line Properties…", True, partial(edit_properties, index)),
            ("Copy Path", True, partial(copy_path, path)),
            ("Open Folder", not is_remote_path(path), partial(open_folder, path)),
            ("Remove", seriesrow.removereason is None, partial(remove_path, index)),
        ):
            rowaction = QtGui.QAction(text, row)
            rowaction.setEnabled(enabled)
            # the new list replaces this row, thus each action waits until the menu closes
            rowaction.triggered.connect(partial(QtCore.QTimer.singleShot, 0, window, action))
            row.addAction(rowaction)
        return row

    def on_row_menu(row: QtWidgets.QWidget, position: QtCore.QPoint) -> None:
        """Show the menu of a row after the event of the row ends.

        A plot that ends while the menu is open can make the rows again, which deletes the row. A menu of the row ran
        in the event of the row, thus Qt deleted a row that was still in use and the process stopped. The menu of the
        window holds the actions of the row, and Qt removes the actions of a deleted row from the menu.
        """
        QtCore.QTimer.singleShot(0, window, partial(show_row_menu, list(row.actions()), row.mapToGlobal(position)))

    def show_row_menu(rowactions: "list[QtGui.QAction]", globalposition: QtCore.QPoint) -> None:
        menu = QtWidgets.QMenu(window)
        menu.addActions([action for action in rowactions if shiboken6.isValid(action)])
        menu.exec(globalposition)
        # the window is the parent of the menu, thus without this the window keeps each menu until it closes
        menu.deleteLater()

    def show_rows() -> None:
        paths, optionrows = tuple(actions.get_paths()), actions.get_rows()
        styles = tuple(get_row_values(optionrows, flag) for flag in SERIES_STYLE_FLAGS)
        key = (styles, actions.get_extrakey() if actions.get_extrakey is not None else None)
        order = tuple(
            serieslist.item(index).data(QtCore.Qt.ItemDataRole.UserRole) for index in range(serieslist.count())
        )
        if shown[0] == (key, paths) and order == paths:
            return
        try:
            rows = make_series_rows(reference, paths, optionrows)
        except ValueError:
            # the command rejects a wrong style, e.g. --linewidth abc, and the window then shows the old values again
            return
        if actions.extend_row is not None:
            rows = [actions.extend_row(row) for row in rows]
        serieslist.clear()
        rowheight = serieslist.fontMetrics().lineSpacing() + 4
        for index, seriesrow in enumerate(rows):
            item = QtWidgets.QListWidgetItem()
            item.setData(QtCore.Qt.ItemDataRole.UserRole, seriesrow.path)
            item.setData(QtCore.Qt.ItemDataRole.UserRole + 1, index)
            row = make_row(index, len(rows), seriesrow)
            rowheight = max(rowheight, row.sizeHint().height())
            serieslist.addItem(item)
            serieslist.setItemWidget(item, row)
        for index in range(serieslist.count()):
            if (item := serieslist.item(index)) is not None:
                item.setSizeHint(QtCore.QSize(0, rowheight))
        # the list has the height of its series, from 2 to 4 rows, and a longer list scrolls
        shownrows = min(max(serieslist.count(), 2), 4)
        serieslist.setFixedHeight(shownrows * rowheight + 2 * serieslist.frameWidth() + 4)
        shown[0] = (key, paths)

    def on_rows_dropped() -> None:
        """Apply the order of the rows after a drag.

        Qt can move a dropped row, or it can insert a copy and then remove the source row. Until the removal, the
        list holds one series two times, thus the function waits for the removal. A copy has no row widget, thus the
        next show_rows makes the rows again.
        """
        items = [serieslist.item(index) for index in range(serieslist.count())]
        order = [item.data(QtCore.Qt.ItemDataRole.UserRole) for item in items]
        paths = list(actions.get_paths())
        if sorted(order) != sorted(paths):
            return
        sourceindices = [item.data(QtCore.Qt.ItemDataRole.UserRole + 1) for item in items]
        if sourceindices == list(range(len(paths))) and all(serieslist.itemWidget(item) is not None for item in items):
            return
        # the rows show the numbers and the buttons of the old order, thus show_rows makes them again
        shown[0] = None
        apply_paths(order, sourceindices)

    def get_start_folder() -> Path:
        # the dialog shows only local folders, thus it opens in the working folder for a first model on a different host
        modelpaths = [path for path in actions.get_paths() if is_model_path(path)]
        if not modelpaths or is_remote_path(modelpaths[0]):
            return Path.cwd()
        return get_series_full_path(reference, modelpaths[0]).parent

    def add_model_folder(folder: str) -> None:
        if not is_model_path(folder):
            actions.show_error(f"{folder} is not a model folder. A model folder holds input.txt")
            return
        add_recent_model(folder)
        add_paths([folder])

    def on_add_model() -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(window, "Add an ARTIS model", str(get_start_folder()))
        if folder:
            add_model_folder(folder)

    def show_recent_models() -> None:
        """Fill the menu of Add Model with the recent models that the list does not hold."""
        recentmodelsmenu.clear()
        fullpaths = {get_series_full_path(reference, path) for path in actions.get_paths()}
        # a test of a remote folder starts ssh, thus the menu keeps each remote model and leaves out a missing local
        # folder
        folders = [
            folder
            for folder in get_recent_models()
            if (is_remote_path(folder) or Path(folder).is_dir())
            and get_series_full_path(reference, folder) not in fullpaths
        ]
        for folder in folders:
            action = make_path_menu_action(recentmodelsmenu, folder, serieslist.width())
            action.triggered.connect(partial(add_paths, [folder]))
            recentmodelsmenu.addAction(action)
        if not folders:
            recentmodelsmenu.addAction("No Recent Models").setEnabled(False)

    def on_open_reference() -> None:
        filenames, _ = QtWidgets.QFileDialog.getOpenFileNames(window, f"Add a {reference.kind}", str(reference.folder))
        add_paths([get_reference_token(filename, reference.find) for filename in filenames])

    def add_reference_name(name: str) -> None:
        name = name.strip()
        if not name:
            return
        if reference.find(name) is None:
            actions.show_error(f"No {reference.kind} {name} is in the working folder or in the reference data")
            return
        referenceedit.clear()
        add_paths([name])

    def on_complete_reference(name: str) -> None:
        # the completer puts the name in the field after this handler, thus clear the field after the event
        QtCore.QTimer.singleShot(0, referenceedit.clear)
        add_reference_name(name)

    def on_drop(paths: list[str]) -> None:
        """Add each dropped model folder and each dropped file of reference data to the series of the plot."""
        folders = [path for path in paths if Path(path).is_dir()]
        modelfolders = [folder for folder in folders if is_model_path(folder)]
        if len(modelfolders) < len(folders):
            actions.show_error("A dropped folder is not a model folder. A model folder holds input.txt")
        add_paths([
            *modelfolders,
            *(get_reference_token(path, reference.find) for path in paths if Path(path).is_file()),
        ])

    addmodelbutton.clicked.connect(on_add_model)
    recentmodelsmenu.aboutToShow.connect(show_recent_models)

    def on_double_click(item: QtWidgets.QListWidgetItem) -> None:
        edit_properties(serieslist.row(item))

    serieslist.itemDoubleClicked.connect(on_double_click)

    def on_selection() -> None:
        for index in range(serieslist.count()):
            item = serieslist.item(index)
            if (row := serieslist.itemWidget(item)) is not None:
                set_row_selected(row, selected=item.isSelected())

    serieslist.itemSelectionChanged.connect(on_selection)
    # the list changes its rows at the end of the drop, thus the new order applies after the drop
    for rowsignal in (serieslist.model().rowsMoved, serieslist.model().rowsInserted, serieslist.model().rowsRemoved):
        rowsignal.connect(lambda: QtCore.QTimer.singleShot(0, window, on_rows_dropped))
    openreferencebutton.clicked.connect(on_open_reference)
    referencecompleter.activated.connect(on_complete_reference)
    referenceedit.returnPressed.connect(lambda: add_reference_name(referenceedit.text()))
    set_drop_handler(window, on_drop)
    return show_rows
