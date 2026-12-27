import argparse
import dataclasses as dc
import importlib
import io
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import typing as t
from collections.abc import Callable
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from unittest import mock

import matplotlib.figure as mplfig
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

import artistools as at
from artistools.plottools import set_exponent_label
from artistools.viewertools import application as viewerapplication
from artistools.viewertools import core as viewercore
from artistools.viewertools import menus as viewermenus
from artistools.viewertools import sections as viewersections
from artistools.viewertools import series as viewerseries
from artistools.viewertools import widgets as viewerwidgets
from artistools.viewertools import window as viewerwindow
from artistools.viewertools.window import apply_values

if t.TYPE_CHECKING:
    from PySide6 import QtCore

modelpath = at.get_path("testdata") / "testmodel"
modelpath_classic_3d = at.get_path("testdata") / "test-classicmode_3d"


def wait_until(app: "QtCore.QCoreApplication", is_done: Callable[[], bool]) -> None:
    """Run the events of the Qt application until is_done gives True, for 10 seconds at most."""
    deadline = time.perf_counter() + 10.0
    while not is_done() and time.perf_counter() < deadline:
        app.processEvents()
        time.sleep(0.005)


def queue_is_idle(queue: viewerwindow.DrawQueue[t.Any]) -> bool:
    """Return True if the queue has no plot or task in progress and no values that wait."""
    return queue.rendering is None and queue.task is None and queue.requestedvalues is None


@pytest.mark.parametrize("kind", ["spectra", "lightcurve"])
def test_viewer_gives_the_standard_spellings_for_older_ones(
    kind: str, make_viewer: Callable[[str, list[str]], t.Any]
) -> None:
    """A command with the older spellings gives a viewer command with the standard spellings, as the help shows them.

    The viewers made their commands with the older spellings, e.g. -figwidthscale, thus a copied command disagreed
    with the help. A session that an older version saved holds such spellings too.
    """
    timetokens = ["-timedays", "300"] if kind == "spectra" else []
    viewer = make_viewer(kind, [str(modelpath), *timetokens, "-figwidthscale", "2.25", "-label", "mine"])
    command = viewer.get_command()
    assert " --figwidthscale 2.25" in command
    assert " --label mine" in command
    assert " -figwidthscale" not in command
    assert " -label" not in command

    oldsession = ["mymodel", "-figwidthscale", "2", "-t", "300"]
    assert viewerapplication.remove_figwidthscale(oldsession) == ["mymodel", "-t", "300"]


@pytest.mark.parametrize("kind", ["spectra", "lightcurve"])
def test_viewer_reads_a_bare_residual_baseline_flag(kind: str, make_viewer: Callable[[str, list[str]], t.Any]) -> None:
    """A bare --residualbaselineseries after the paths gives a row with no value and a residual panel."""
    timetokens = ["-t", "300"] if kind == "spectra" else []
    viewer = make_viewer(kind, [str(modelpath), str(modelpath), *timetokens, "--residualbaselineseries"])
    assert viewer.values.otheroptions == (("--residualbaselineseries", ()),)
    assert viewer.residualaxis is not None


@pytest.mark.parametrize("kind", ["spectra", "lightcurve"])
@pytest.mark.parametrize("flag", ["-residualbaselineseries", "-residuals", "-residual", "--residuals"])
def test_viewer_keeps_paths_after_a_bare_residual_flag(
    kind: str, flag: str, make_viewer: Callable[[str, list[str]], t.Any]
) -> None:
    """Both viewers keep the paths after a bare residual flag."""
    timetokens = ["-t", "300"] if kind == "spectra" else []
    paths = (str(modelpath), str(modelpath))
    viewer = make_viewer(kind, [flag, *paths, *timetokens])
    assert (viewer.values.spectra if kind == "spectra" else viewer.values.lightcurves) == paths
    assert viewer.residualaxis is not None
    values = ("0",) if flag in {"-residualbaselineseries", "-residuals"} else ()
    # the row gives the standard spelling, and -residuals keeps its spelling, because --residuals is a different flag
    shownflag = {"-residualbaselineseries": "--residualbaselineseries", "-residual": "--residual"}.get(flag, flag)
    assert viewer.values.otheroptions == ((shownflag, values),)


@pytest.mark.parametrize("kind", ["spectra", "lightcurve"])
def test_viewer_selects_the_residual_series(kind: str, make_viewer: Callable[[str, list[str]], t.Any]) -> None:
    """Both viewers use the residual indices and the baseline index from the option table."""
    timetokens = ["-t", "300"] if kind == "spectra" else []
    viewer = make_viewer(kind, [str(modelpath)] * 3 + timetokens + ["-residual"])
    assert viewer.residualaxis is not None
    assert len(viewer.residualaxis.lines) == 3
    options = (("-residual", ("0",)), ("-residualbaselineseries", ("2",)))
    assert apply_values(viewer, dc.replace(viewer.values, otheroptions=options)) is None
    assert viewer.residualaxis is not None
    assert len(viewer.residualaxis.lines) == 2
    args = viewer.parser.parse_args(viewer.get_plot_tokens())
    assert args.residuals == [0]
    assert args.residualbaselineseries == 2
    assert apply_values(viewer, dc.replace(viewer.values, otheroptions=(("-residual", ()),))) is None
    assert len(viewer.residualaxis.lines) == 3
    assert apply_values(viewer, dc.replace(viewer.values, otheroptions=())) is None
    assert viewer.residualaxis is None


@pytest.mark.parametrize("kind", ["spectra", "lightcurve"])
def test_viewer_selects_the_residual_type(kind: str, make_viewer: Callable[[str, list[str]], t.Any]) -> None:
    """Both viewers use the residual type from the option table. The type relativelog also sets a log scale."""
    timetokens = ["-t", "300"] if kind == "spectra" else []
    viewer = make_viewer(kind, [str(modelpath)] * 2 + timetokens + ["--residual"])
    assert viewer.residualaxis is not None
    assert viewer.residualaxis.get_yscale() == "linear"
    assert viewer.residualaxis.get_ylabel() == "series / baseline"
    initialvalues = np.asarray(viewer.residualaxis.lines[0].get_ydata())
    assert np.isfinite(initialvalues).any()
    assert np.allclose(initialvalues[np.isfinite(initialvalues)], 1.0)
    options = (("--residual", ()), ("--residualtype", ("relativelog",)))
    assert apply_values(viewer, dc.replace(viewer.values, otheroptions=options)) is None
    assert viewer.residualaxis is not None
    assert viewer.residualaxis.get_yscale() == "log"
    line = viewer.residualaxis.lines[0]
    values = np.asarray(line.get_ydata())
    finite = np.isfinite(values)
    assert finite.any()
    assert np.allclose(values[finite], 1.0, rtol=1e-12, atol=0.0)
    args = viewer.parser.parse_args(viewer.get_plot_tokens())
    assert args.residualtype == "relativelog"
    action = viewercore.get_actions_by_flag(viewer.parser)["--residualtype"]
    assert viewercore.get_option_kind(action) == "choice"
    assert viewercore.get_default_tokens(action) == ("relative",)


@pytest.mark.parametrize("kind", ["spectra", "lightcurve"])
def test_viewer_sets_the_residual_y_maximum(kind: str, make_viewer: Callable[[str, list[str]], t.Any]) -> None:
    """Both viewers pass the residual maximum of a log residual axis through the option table and the command."""
    timetokens = ["-t", "300"] if kind == "spectra" else []
    viewer = make_viewer(kind, [str(modelpath)] * 2 + timetokens + ["-residual", "-residualtype", "relativelog"])
    options = (("-residual", ()), ("-residualtype", ("relativelog",)), ("-residualymax", ("2.5",)))
    assert apply_values(viewer, dc.replace(viewer.values, otheroptions=options)) is None
    assert viewer.residualaxis is not None
    assert np.isclose(viewer.residualaxis.get_ylim()[1], 2.5)
    assert np.isclose(viewer.parser.parse_args(viewer.get_plot_tokens()).residualymax, 2.5)


@pytest.mark.parametrize(("kind", "timetokens"), [("spectra", ["-t", "300"]), ("lightcurve", ["--plotcmf"])])
def test_viewer_takes_back_a_folder_of_a_list_option(
    kind: str,
    timetokens: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_viewer: Callable[[str, list[str]], t.Any],
) -> None:
    """A model folder that --label took must be a series of the window, as the command gives the folder back.

    The viewer split the tokens itself, thus the spectra window raised an IndexError and the light curve window kept
    the folder as a second label and read the working folder.
    """
    monkeypatch.chdir(tmp_path)
    viewer = make_viewer(kind, ["--label", "My model", str(modelpath), *timetokens, "--interactive"])
    seriespaths = viewer.values.spectra if kind == "spectra" else viewer.values.lightcurves
    assert seriespaths == (str(modelpath),)
    assert viewer.values.otheroptions == (("--label", ("My model",)),)
    # a list option that a control gives, e.g. -fixedionlist, leaves no row, and the parsed folder is the series
    parsed = viewercore.parse_viewer_tokens(
        at.spectra.plotspectra.addargs,
        ["--fixedionlist", "Fe II", str(modelpath), "-t", "300"],
        importlib.import_module("artistools.spectra.interactive").CONTROLLED_DESTS,
    )
    assert parsed.paths == [str(modelpath)]
    assert parsed.otheroptions == ()


@pytest.mark.parametrize(
    ("kind", "tokens"),
    [
        ("spectra", [str(modelpath), "-t", "300"]),
        ("lightcurve", [str(modelpath_classic_3d)]),
        ("estimators", ["Te", str(modelpath), "-timestep", "50"]),
    ],
)
def test_viewer_command_opens_no_file(
    kind: str, tokens: list[str], make_viewer: Callable[[str, list[str]], t.Any]
) -> None:
    """The command of a window must not hold --show or --open.

    Copy Figure and Export Animation run the command for a temporary file, and --open opened each such file.
    """
    viewer = make_viewer(kind, [*tokens, "--show", "--open", "--interactive"])
    assert {"--show", "--open"}.isdisjoint(viewer.get_plot_tokens())


def test_short_limits_keep_a_narrow_range() -> None:
    """A selected range takes more digits than 3 when it is narrow, and a range of no width gives None.

    3 digits gave the same limit at both ends of a drag of 6561.2 to 6563.9, and nothing happened.
    """
    assert viewercore.get_short_limits(6561.2, 6563.9) == ("6561.2", "6563.9")
    assert viewercore.get_short_limits(10750.0, 10900.0) == ("10750", "10900")
    assert viewercore.get_short_limits(1.0041e-13, 1.0049e-13) == ("1.0041e-13", "1.0049e-13")
    assert viewercore.get_short_limits(2512.3456, 18987.6) == ("2510", "19000")
    assert viewercore.get_short_limits(5.0, 5.0) is None
    assert viewercore.get_short_limits(6.0, 5.0) is None
    messages: list[str] = []
    assert viewersections.read_selected_range(5.0, 5.0, "x", messages.append) is None
    assert messages == ["The selected x range has no width. Drag across a wider range"]


def test_select_y_handler_gives_a_reason_for_no_change() -> None:
    """A Shift-drag that cannot change the y range must give the reason, and a panel below the first frame is quiet."""
    messages: list[str] = []
    limits: list[tuple[str, str]] = []
    showsvalues = [True]

    def set_limits(low: str, high: str) -> None:
        limits.append((low, high))

    on_select_y = viewersections.make_select_y_handler(lambda: showsvalues[0], set_limits, messages.append)
    on_select_y(0, 1.0041e-13, 1.0049e-13)
    assert limits == [("1.0041e-13", "1.0049e-13")]
    on_select_y(1, 1.0, 2.0)
    assert len(limits) == 1
    assert not messages
    showsvalues[0] = False
    on_select_y(0, 1.0, 2.0)
    assert messages == [viewersections.WAIT_FOR_PLOT_MESSAGE]


def test_session_keeps_a_label_that_names_a_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A --label, a --title, or a --yscale with the name of a folder stays the same, and a path becomes absolute.

    The legend and the title of a restored window showed the full path of the folder. --yscale log with a folder
    log gave a command that the next start rejected.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model1").mkdir()
    tokens = [
        "model1",
        "-t",
        "300",
        "--yscale",
        "model1",
        "--label",
        "model1",
        "default",
        "--title",
        "model1",
        "--ymin=-1",
        "model1",
        "-t",
        "300",
        "model1",
    ]
    assert viewerapplication.get_absolute_tokens(tokens) == [
        str(tmp_path / "model1"),
        "-t",
        "300",
        "--yscale",
        "model1",
        "--label",
        "model1",
        "default",
        "--title",
        "model1",
        "--ymin=-1",
        str(tmp_path / "model1"),
        "-t",
        "300",
        str(tmp_path / "model1"),
    ]


def test_session_window_takes_no_option_of_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """A window of the last session must open with its saved command, without the -figscale of the Settings window.

    The user can have removed that option in the window, and the restored plot then differed.
    """
    qtcore = pytest.importorskip("PySide6.QtCore", exc_type=ImportError)
    # reopen_session_windows connects to the signal of the end of the application
    app = qtcore.QCoreApplication.instance() or qtcore.QCoreApplication([])
    assert app.property("quittime") is None
    monkeypatch.setattr(viewerapplication, "take_session_windows", lambda: [["mymodel", "-t", "300"]])

    def run_at_once(_milliseconds: int, function: "Callable[[], None]") -> None:
        function()

    monkeypatch.setattr(qtcore.QTimer, "singleShot", run_at_once)
    open_window = mock.Mock(return_value=None)
    viewerapplication.reopen_session_windows(open_window, [])
    open_window.assert_called_once_with(["mymodel", "-t", "300"], [], newwindow=False)


def test_quit_keeps_the_session_windows_that_did_not_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """A quit while the windows of the last session open must keep the other windows for the next start."""
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6 import QtCore

    app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
    saved: list[list[str]] = []
    monkeypatch.setattr(viewerapplication, "take_session_windows", lambda: [["model1"], ["model2"], ["model3"]])
    monkeypatch.setattr(viewerapplication, "add_session_window", saved.append)

    def quit_in_window(*_args: t.Any, **_kwargs: t.Any) -> None:
        app.setProperty("quittime", 0.0)
        app.quit()

    open_window = mock.Mock(side_effect=quit_in_window)
    try:
        viewerapplication.reopen_session_windows(open_window, [])
        app.exec()
    finally:
        app.setProperty("quittime", None)
    open_window.assert_called_once_with(["model1"], [], newwindow=False)
    assert saved == [["model2"], ["model3"]]


def test_interrupt_quits_the_event_loop() -> None:
    """Ctrl-C in the terminal must quit a viewer, also while no Python code runs in the event loop."""
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6 import QtCore

    app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
    # a background job starts with an ignored SIGINT, and the viewer then keeps that state
    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    # the second timer ends a loop that the signal did not end
    interrupt = threading.Timer(0.1, signal.raise_signal, [signal.SIGINT])
    latequit = QtCore.QTimer()
    latequit.setSingleShot(True)
    latequit.timeout.connect(lambda: app.exit(1))
    try:
        with viewerapplication.quit_at_interrupt(t.cast("t.Any", app)):
            interrupt.start()
            latequit.start(20000)
            assert app.exec() == 0
        # a Python session that opened the viewer must get the KeyboardInterrupt of a later Ctrl-C
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        assert signal.set_wakeup_fd(-1) == -1
    finally:
        latequit.stop()
        interrupt.join()
        signal.signal(signal.SIGINT, handler)


def test_interrupt_waits_for_the_window_that_opens() -> None:
    """Ctrl-C must quit the application only after a window is complete, because the session then saves the window."""
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6 import QtCore

    app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
    steps: list[str] = []

    def quit_application() -> None:
        steps.append("quit")
        app.exit(0)

    application = t.cast("t.Any", QtCore.QObject())
    application.quit = quit_application

    def open_window() -> None:
        signal.raise_signal(signal.SIGINT)
        steps.append("the window is open")

    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    latequit = QtCore.QTimer()
    latequit.setSingleShot(True)
    latequit.timeout.connect(lambda: app.exit(1))
    try:
        with viewerapplication.quit_at_interrupt(application):
            QtCore.QTimer.singleShot(0, open_window)
            latequit.start(20000)
            assert app.exec() == 0
        assert steps == ["the window is open", "quit"]
        # a shell script starts a background job with Ctrl-C ignored, thus a Ctrl-C for the script keeps the viewer
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        with viewerapplication.quit_at_interrupt(t.cast("t.Any", app)):
            assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    finally:
        latequit.stop()
        signal.signal(signal.SIGINT, handler)


def test_series_label_that_the_command_cannot_give() -> None:
    """The popup of the line properties must refuse a label that the command reads as a flag or as the default.

    The command rejected "-ve" with a message about an ambiguous option, and it gave "default" the automatic label.
    """
    assert viewerseries.get_label_error("My model") is None
    assert viewerseries.get_label_error("") is None
    for label in ("-ve", "--", "default"):
        assert viewerseries.get_label_error(label) is not None


def test_dock_drop_of_a_launch_path_opens_after_the_launch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The filter ignores a launch event of a path of the command line, but not a drop after the launch.

    macOS gives no launch event for some paths, e.g. the value of a flag. The filter then ignored the first drop of
    such a path on the Dock icon.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6 import QtCore

    monkeypatch.setattr(sys, "orig_argv", ["python3", "--modelpath", str(tmp_path)])
    for haslaunchevent in (True, False):
        app = mock.Mock()
        open_folder = mock.Mock()
        viewerapplication.handle_file_open_events(app, open_folder)
        open_path = app.setProperty.call_args.args[1]
        forget_launch_paths = app.applicationStateChanged.connect.call_args.args[0]
        with mock.patch("PySide6.QtWidgets.QApplication.activeWindow", return_value=None):
            if haslaunchevent:
                open_path(str(tmp_path))
            forget_launch_paths(QtCore.Qt.ApplicationState.ApplicationActive)
            open_path(str(tmp_path))
        open_folder.assert_called_once_with(str(tmp_path))


def test_viewer_save_waits_for_the_task_in_progress(tmp_path: Path) -> None:
    """Save Figure gives the command to the worker thread, as Copy Figure does.

    Save ran the command in the window thread while the worker thread drew a plot, and both changed the rcParams.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from artistools.misc import SuggestingArgumentParser

    parser = SuggestingArgumentParser()
    parser.add_argument("--dpi", type=int, default=250)
    commandmain = mock.Mock()
    statusbar = mock.Mock()
    queue = mock.Mock(task=None, run_task=mock.Mock(return_value=True))
    filename = str(tmp_path / "plot.png")
    with mock.patch("PySide6.QtWidgets.QFileDialog.getSaveFileName", return_value=(filename, "")) as mockdialog:
        viewermenus.save_figure_of_command(
            mock.Mock(), queue, statusbar, commandmain, "plotspectra", [], parser, ("png", 250)
        )
        commandmain.assert_not_called()
        queue.run_task.assert_called_once()

        # a task in progress, e.g. Reload Data, gives a message and no file dialog
        queue.task = mock.Mock()
        viewermenus.save_figure_of_command(
            mock.Mock(), queue, statusbar, commandmain, "plotspectra", [], parser, ("png", 250)
        )
    mockdialog.assert_called_once()
    statusbar.message.setText.assert_called_with("A different task is in progress. Save the figure after it")


# the code that opens a window of plotspectra on the offscreen platform of Qt, and prints the results as JSON
WINDOW_CHECK_CODE: t.Final = """
import json, sys, time
from PySide6 import QtCore, QtTest, QtWidgets
QtCore.QSettings.setDefaultFormat(QtCore.QSettings.Format.IniFormat)
QtCore.QSettings.setPath(QtCore.QSettings.Format.IniFormat, QtCore.QSettings.Scope.UserScope, sys.argv[2])
from artistools.spectra import interactive
from artistools.viewertools.application import start_application

app = start_application(interactive.APPLICATION_NAME, interactive.get_icon_curve())
windows = []
assert interactive.open_window([sys.argv[1], "-t", "300", "--frompackets", "-deltax", "12.34567"], windows) is None
window = windows[-1]

def get_command():
    return next(
        box.toPlainText()
        for box in window.findChildren(QtWidgets.QPlainTextEdit)
        if box.toPlainText().startswith("artistools ")
    )

def wait_for(condition):
    end = time.monotonic() + 60.0
    while not condition() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)

results = {}
noisecheck = next(check for check in window.findChildren(QtWidgets.QCheckBox) if check.text() == "Show noise")
noisecheck.setChecked(True)
wait_for(lambda: "--shownoise" in get_command())
results["noisecommand"] = get_command()
window.activateWindow()
xminedit = next(edit for edit in window.findChildren(QtWidgets.QLineEdit) if edit.text() == "2500")
xminedit.setFocus()
for key in (QtCore.Qt.Key.Key_Up, QtCore.Qt.Key.Key_PageDown):
    QtTest.QTest.keyClick(xminedit, key)
deadline = time.monotonic() + 1.0
while time.monotonic() < deadline:
    app.processEvents()
results["keycommand"] = get_command()
results["untipped"] = [
    type(widget).__name__
    for widget in [*window.findChildren(QtWidgets.QAbstractSpinBox), *window.findChildren(QtWidgets.QComboBox)]
    if not widget.toolTip()
]
print(json.dumps(results))
window.close()
"""


def test_viewer_window_keeps_the_typed_bin_width_and_the_keys_of_a_field(tmp_path: Path) -> None:
    """A different control keeps -deltax, the Up key in a text field keeps the time, and each box has a tooltip.

    The bin width box rounded -deltax 12.34567 to 12.346 when the user checked Show noise. The Up key in the field of
    -xmin made the time range one timestep wider. The box of the bin width had no tooltip. A fresh interpreter opens
    the window, because a QCoreApplication of a different test in this process cannot show a widget.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    environment = os.environ | {"QT_QPA_PLATFORM": "offscreen", viewercore.MACOS_BUNDLE_VARIABLE: "1"}
    result = subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", WINDOW_CHECK_CODE, str(modelpath), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    # the window prints its command when it closes, thus the results are on the line of the JSON object
    results = json.loads(next(line for line in result.stdout.splitlines() if line.startswith('{"noisecommand"')))
    assert "-deltax 12.34567" in results["noisecommand"]
    assert " -t 300 " in results["keycommand"]
    assert results["untipped"] == []


# the code that changes the palette of the application on the offscreen platform of Qt. It prints the new colour of a
# chip and of the symbol of a button
PALETTE_CHECK_CODE: t.Final = """
from functools import partial
from PySide6 import QtCore, QtGui, QtWidgets
from artistools.viewertools.application import make_window
from artistools.viewertools.menus import refresh_palette_style_sheets
from artistools.viewertools.widgets import make_glyph_button

app = QtWidgets.QApplication([])
window = make_window("palettecheck")
window.setProperty("palettehandler", partial(refresh_palette_style_sheets, window))
panel = QtWidgets.QWidget()
panel.setStyleSheet("QFrame#chip { background: palette(base); }")
chip = QtWidgets.QFrame(panel)
chip.setObjectName("chip")
chip.setFixedSize(20, 20)
button = make_glyph_button("xmark", "Remove", "Remove")
button.setParent(panel)
button.move(30, 0)
window.setCentralWidget(panel)
window.show()
app.processEvents()
palette = QtGui.QPalette(app.palette())
palette.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor("#202020"))
palette.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor("#ff0000"))
app.setPalette(palette)
app.processEvents()
symbol = button.icon().pixmap(QtCore.QSize(10, 10)).toImage()
pixels = [symbol.pixelColor(x, y) for x in range(symbol.width()) for y in range(symbol.height())]
print(chip.grab().toImage().pixelColor(10, 10).name(), max(pixels, key=QtGui.QColor.alpha).name())
"""


def test_window_takes_the_colours_of_a_new_palette() -> None:
    """A chip and a symbol of plotestimators kept the colours of a light window after a change to Dark Mode.

    Qt reads palette(base) in a style sheet one time only, and a symbol is an image in one colour. Thus the window must
    apply them again. Qt gives the change of the application palette to event() and not to changeEvent().
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    environment = os.environ | {"QT_QPA_PLATFORM": "offscreen"}
    result = subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", PALETTE_CHECK_CODE],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().splitlines()[-1] == "#202020 #ff0000"


def test_viewer_queue_moves_a_clamped_control_back() -> None:
    """A handler that clamps a control to the values of the plot gives unchanged values, and the control must move back.

    The queue returned before it showed the values, thus a slider stayed at a position that the plot did not show.
    """
    # PySide6 is an optional dependency. CI does not install it for each Python version, and a CI machine with no
    # libEGL.so.1 gives an ImportError that is not a ModuleNotFoundError. The spinner and the banner of the queue
    # need QtWidgets, which needs libEGL.so.1, thus each queue test skips without QtWidgets
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    qtcore = pytest.importorskip("PySide6.QtCore", exc_type=ImportError)
    viewer = mock.Mock(values=5)
    showvalues = mock.Mock()
    queue = viewerwindow.DrawQueue(qtcore.QObject(), viewer, mock.Mock(), showvalues, mock.Mock(), render=mock.Mock())
    queue.apply(5)
    showvalues.assert_called_once_with()
    assert queue.requestedvalues is None, "unchanged values must draw no plot"
    queue.close()


def test_viewer_undo_reverts_a_drag_in_one_step_and_skips_a_rejected_change() -> None:
    """One step of Undo reverts all the changes of a drag, and Undo skips a change that the command rejected.

    A rejected change leaves the old values, thus its step of Undo holds the current values and changes nothing.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    qtcore = pytest.importorskip("PySide6.QtCore", exc_type=ImportError)
    viewer = mock.Mock(values=1)
    queue = viewerwindow.DrawQueue(qtcore.QObject(), viewer, mock.Mock(), mock.Mock(), mock.Mock(), render=mock.Mock())
    # the test needs no plot, and a timer of a plot that stays in the process crashed a later test of this worker
    with mock.patch.object(queue, "redraw"):
        # a drag gives a new value at each movement of the mouse
        for values in (2, 3, 4):
            queue.apply(values)
        # the user stops for a time that is longer than the merge time
        queue.lastchangetime -= 10.0 * viewercore.UNDO_MERGE_SECONDS
        queue.apply(5)
        # the command rejected 5, thus the viewer kept the values of the last plot
        viewer.values = 4

        queue.undo()
        assert viewer.values == 1
        queue.redo()
        assert viewer.values == 4
        queue.apply(7)
        assert not queue.can_redo(), "a new change must remove the steps of Redo"
        queue.apply(8, undoable=False)
        queue.undo()
        assert viewer.values == 4, "a change of the window, e.g. a step of Play, must give no step of Undo"
    queue.close()


def test_viewer_cancel_keeps_the_history_of_the_plot_on_the_screen() -> None:
    """Cancel Plot after Undo keeps the step of Undo, because the plot on the screen did not change.

    The cancel returned to the values of the plot but kept the lists of Undo and Redo of the cancelled step. Thus
    Undo lost the step back to the earlier values.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6 import QtCore

    viewer = mock.Mock(values=1, warning="")
    queue = viewerwindow.DrawQueue(QtCore.QObject(), viewer, mock.Mock(), mock.Mock(), mock.Mock(), render=mock.Mock())
    with mock.patch.object(queue, "redraw"), mock.patch.object(viewerwindow, "set_plot_busy"):
        queue.apply(2)
        # the plot of 2 is on the screen, then Undo asks for a plot of 1, which waits
        queue.drawnvalues = 2
        queue.undo()
        assert viewer.values == 1
        queue.requestedvalues = 1
        queue.cancel()
        assert viewer.values == 2
        assert queue.can_undo()
        assert not queue.can_redo()
        queue.undo()
        assert viewer.values == 1
    queue.close()


def test_viewer_undo_ignores_the_parts_that_the_window_sets() -> None:
    """A step of Undo that differs only in a part that the window sets, e.g. the width of the figure, is no step.

    keep_on_undo gives such a part its current value. Undo compared the entries before it applied keep_on_undo.
    Thus a resize of the window after a rejected change enabled Undo, and Undo only drew the same plot again.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6 import QtCore

    @dc.dataclass(frozen=True, kw_only=True)
    class Values:
        time: int
        figwidthscale: float
        dpi: int | None = None

    viewer = mock.Mock(values=Values(time=1, figwidthscale=1.0))
    queue = viewerwindow.DrawQueue[Values](
        QtCore.QObject(),
        viewer,
        mock.Mock(),
        mock.Mock(),
        mock.Mock(),
        render=mock.Mock(),
        keep_on_undo=viewercore.keep_figwidthscale,
    )
    with mock.patch.object(queue, "redraw") as mockredraw:
        queue.apply(Values(time=2, figwidthscale=1.0))
        # the command rejected the change, thus the viewer kept the values of the plot
        viewer.values = Values(time=1, figwidthscale=1.0)
        queue.apply(Values(time=1, figwidthscale=1.3), undoable=False)
        assert not queue.can_undo()
        mockredraw.reset_mock()
        queue.undo()
        assert viewer.values == Values(time=1, figwidthscale=1.3)
        mockredraw.assert_not_called()
    queue.close()


def test_viewer_rejection_marks_the_field_of_its_own_plot() -> None:
    """A rejection marks the text field that gave its own change, and a field that Qt deleted gets no mark.

    The queue kept one field for all the plots, thus a second edit during a plot took the mark of the first plot. A
    new card of a subplot replaces its fields, and a mark of the deleted field raised an error, so the window then
    showed the rejected values.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6 import QtCore

    app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])

    def render(values: int) -> Callable[[], str | None]:
        time.sleep(0.2)
        return lambda: f"rejected {values}" if values >= 2 else None

    fields = [mock.Mock(name=f"field{index}") for index in range(4)]
    deletedfield = fields[3]
    viewer = mock.Mock(values=0, warning="")
    showvalues = mock.Mock()
    queue = viewerwindow.DrawQueue(QtCore.QObject(), viewer, mock.Mock(), showvalues, mock.Mock(), render=render)

    def is_live(field: object) -> bool:
        return field is not deletedfield

    with (
        mock.patch.object(viewerwindow, "get_edited_field", side_effect=fields),
        mock.patch.object(viewerwindow, "is_live", side_effect=is_live),
        mock.patch.object(viewerwindow, "mark_field_error") as mockmark,
        mock.patch.object(viewerwindow, "clear_field_error"),
        mock.patch.object(viewerwindow, "set_plot_busy"),
        mock.patch.object(viewerwindow, "show_plot_banner"),
    ):
        queue.apply(1)
        app.processEvents()
        # the plot of 1 is in progress, and the command accepts it. The command rejects the next change
        queue.apply(2)
        wait_until(app, lambda: queue_is_idle(queue))
        mockmark.assert_called_once_with(fields[1], "rejected 2")
        queue.apply(3)
        wait_until(app, lambda: queue_is_idle(queue))
        assert mockmark.call_args == mock.call(fields[2], "rejected 3")
        showvalues.reset_mock()
        queue.apply(4)
        wait_until(app, lambda: queue_is_idle(queue))
        assert mockmark.call_count == 2, "a field that Qt deleted must get no mark"
        assert showvalues.called, "the window must show the values of the plot after a rejection"
    queue.close()


def test_viewer_default_options_fill_only_the_options_that_the_command_lacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Settings window gives a new window --figscale and --labelfontsize, and an option of the command has priority.

    plotspectra has no --labelfontsize, thus its window gets no such option.
    """
    settings = {"default-figscale": 1.5, "default-labelfontsize": 12.0}

    def get_float_setting(key: str, default: float) -> float:
        return settings.get(key, default)

    monkeypatch.setattr(viewermenus, "get_float_setting", get_float_setting)
    estimatorparser = viewercore.make_parser(at.estimators.addargs)
    assert viewermenus.add_default_options(estimatorparser, ["Te", "--figscale", "2"]) == [
        "--labelfontsize",
        "12",
        "Te",
        "--figscale",
        "2",
    ]
    spectraparser = viewercore.make_parser(at.spectra.plotspectra.addargs)
    assert viewermenus.add_default_options(spectraparser, ["mymodel"]) == ["--figscale", "1.5", "mymodel"]


def test_viewer_thread_output_keeps_the_output_of_each_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker thread hides the output of its plot, and the window thread still prints to the terminal.

    contextlib.redirect_stdout changed the stream of each thread, thus a print of the window went to the plot.
    """
    terminal = io.StringIO()
    monkeypatch.setattr(sys, "stdout", viewercore.ThreadOutput(terminal))
    monkeypatch.setattr(sys, "stderr", viewercore.ThreadOutput(io.StringIO()))
    plotoutput = io.StringIO()
    inside, printed = threading.Event(), threading.Event()

    def plot() -> None:
        with viewercore.send_output(plotoutput, io.StringIO()):
            print("a line of the plot")
            inside.set()
            printed.wait(timeout=10)

    worker = threading.Thread(target=plot)
    worker.start()
    assert inside.wait(timeout=10)
    print("a line of the window")
    printed.set()
    worker.join()
    assert plotoutput.getvalue() == "a line of the plot\n"
    assert terminal.getvalue() == "a line of the window\n"


def test_viewer_cancel_discards_the_plot_in_progress() -> None:
    """Cancel Plot keeps the plot on the screen, and the plot in progress does not replace it when it ends.

    A change after Cancel Plot waits for the end of the discarded plot, and then the queue draws it.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6 import QtCore

    app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
    shown: list[int] = []

    def render(values: int) -> "Callable[[], str | None]":
        time.sleep(0.3)

        def show() -> str | None:
            shown.append(values)
            return None

        return show

    viewer = mock.Mock(values=0, warning="")
    queue = viewerwindow.DrawQueue(QtCore.QObject(), viewer, mock.Mock(), mock.Mock(), mock.Mock(), render=render)

    queue.apply(1)
    app.processEvents()
    assert queue.is_busy()
    queue.cancel()
    assert viewer.values == 0, "the controls must show the values of the plot on the screen"
    assert not queue.is_busy()
    wait_until(app, lambda: queue_is_idle(queue))
    assert not shown, "the discarded plot must not replace the plot on the screen"
    queue.apply(2)
    app.processEvents()
    queue.cancel()
    queue.apply(3)
    wait_until(app, lambda: queue_is_idle(queue))
    assert shown == [3]
    assert queue.drawnvalues == viewer.values == 3
    queue.close()


def test_viewer_queue_draws_in_a_worker_thread() -> None:
    """The window stays free during a plot, and a drag during a plot gives a plot of the last values alone.

    The window thread drew each plot, thus a drag of the time slider stopped until the plot ended.
    """
    # the queue needs the timers of Qt alone, and a QCoreApplication loads no plugin of a display
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6 import QtCore

    app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
    renderthreads: list[str] = []
    showthreads: list[str] = []
    rendered: list[int] = []
    # the plot waits until the test releases it. A limit of the wall time failed on a busy machine
    releaseplot = threading.Event()

    def render(values: int) -> Callable[[], str | None]:
        renderthreads.append(threading.current_thread().name)
        rendered.append(values)
        assert releaseplot.wait(timeout=10.0), "the test did not release the plot"

        def show() -> str | None:
            showthreads.append(threading.current_thread().name)
            return "rejected" if values < 0 else None

        return show

    viewer = mock.Mock(values=0)
    afterdraw = mock.Mock()
    queue = viewerwindow.DrawQueue(QtCore.QObject(), viewer, mock.Mock(), mock.Mock(), afterdraw, render=render)

    queue.apply(1)
    wait_until(app, lambda: rendered == [1])
    # the plot of 1 waits for the release, thus the window thread runs these changes while the plot is in progress
    queue.apply(2)
    queue.apply(3)
    app.processEvents()
    assert rendered == [1], "a change during a plot must wait for the end of that plot"
    assert viewer.values == 3, "the window must show the values of a change at once"
    releaseplot.set()
    wait_until(app, lambda: queue_is_idle(queue))
    assert rendered == [1, 3]
    assert "MainThread" not in renderthreads
    assert showthreads == ["MainThread", "MainThread"]
    assert viewer.values == queue.drawnvalues == 3

    queue.apply(-1)
    wait_until(app, lambda: queue_is_idle(queue))
    assert viewer.values == queue.drawnvalues == 3
    afterdraw.assert_called_with("rejected")
    queue.close()


def test_viewer_open_model_gives_the_reason_of_the_new_window() -> None:
    """The status line of Open Model must give the error of the first plot of the new window.

    open_window returned only a bool, thus the message took the first line of the traceback on stderr.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

    def open_window(tokens: Sequence[str], windows: Sequence[object]) -> str:
        sys.stderr.write("Traceback (most recent call last):\n")
        return f"ComputeError: the query failed for {tokens[0]} and {len(windows)} window"

    with mock.patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value="mymodel"):
        message = viewermenus.open_model_window(mock.Mock(), open_window, [mock.Mock()])
    assert message == "The viewer cannot open mymodel: ComputeError: the query failed for mymodel and 1 window"


def test_viewer_status_line_reads_text_in_colour() -> None:
    """The library rich colours its text under FORCE_COLOR also in a capture, and the status line must read it.

    A colour code in front of "error: " hid the error, thus the status line showed the usage line of argparse.
    """
    warning = "\x1b[1;33mwarning: Every Te value is below the requested minimum\x1b[0m\n"
    assert viewercore.get_last_warning(warning) == "Every Te value is below the requested minimum"
    error = "\x1b[1;34musage: \x1b[0martistools [options]\n\x1b[1;31merror: \x1b[0m'q=1' is not a plane or a line\n"
    assert viewercore.get_first_line(error) == "'q=1' is not a plane or a line"
    # a text with no line that starts with "error: " gives its first line
    assert viewercore.get_first_line("A file is missing\nThe second line") == "A file is missing"


def test_viewer_shift_drag_selects_a_y_range_in_one_frame() -> None:
    """The embedded canvas receives no key events, thus the Shift key comes from the modifiers of the mouse event.

    A release in a different frame gives a y value of a different scale, thus it selects nothing.
    """
    from matplotlib.backend_bases import MouseButton
    from matplotlib.backend_bases import MouseEvent

    fig = mplfig.Figure()
    canvas = FigureCanvasAgg(fig)
    frames = fig.subplots(2, 1)
    frames[0].set_ylim(0.0, 10.0)
    frames[1].set_ylim(1e5, 1e9)
    frames[1].set_yscale("log")
    canvas.draw()
    xselections: list[tuple[float, float]] = []
    yselections: list[tuple[int, float, float]] = []
    viewerwindow.connect_plot_mouse(
        canvas,
        get_frames=lambda: list(frames),
        get_readout=lambda _event, _frame: "",
        readoutlabel=mock.MagicMock(),
        on_select=lambda low, high: xselections.append((low, high)),
        on_reset=lambda: None,
        can_select=lambda: True,
        on_select_y=lambda index, low, high: yselections.append((index, low, high)),
    )

    def drag(startframe: int, starty: float, endframe: int, endy: float) -> None:
        x0, y0 = frames[startframe].transData.transform((0.5, starty))
        x1, y1 = frames[endframe].transData.transform((0.5, endy))
        for name, x, y in (
            ("button_press_event", x0, y0),
            ("motion_notify_event", x1, y1),
            ("button_release_event", x1, y1),
        ):
            canvas.callbacks.process(
                name, MouseEvent(name, canvas, x, y, button=MouseButton.LEFT, modifiers=frozenset({"shift"}))
            )

    drag(0, 2.0, 0, 8.0)
    assert len(yselections) == 1
    assert yselections[0][0] == 0
    assert np.allclose(yselections[0][1:], (2.0, 8.0), rtol=1e-6, atol=0.0)
    drag(0, 6.0, 1, 1e7)
    assert len(yselections) == 1
    assert not xselections


def test_viewer_save_gives_the_resolution_of_the_command(tmp_path: Path) -> None:
    """Each format of file takes the resolution of the Figure section.

    The estimator viewer dropped --dpi, thus a PDF file lost the resolution of its colour image.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    dpi = 300
    savedtokens: list[list[str]] = []

    def commandmain(argsraw: Sequence[str]) -> None:
        savedtokens.append(list(argsraw))
        Path(argsraw[-1]).write_text("figure", encoding="utf-8")

    from artistools.misc import SuggestingArgumentParser

    parser = SuggestingArgumentParser()
    parser.add_argument("--dpi", type=int, default=250)

    def run_task(task: Callable[[], str | None], _statustext: str, on_done: Callable[[str | None], None]) -> bool:
        on_done(task())
        return True

    queue = mock.Mock(task=None, run_task=run_task)
    statusbar = mock.Mock()
    for suffix in ("png", "pdf"):
        filename = str(tmp_path / "plot")

        with mock.patch("PySide6.QtWidgets.QFileDialog.getSaveFileName", return_value=(filename, "")):
            viewermenus.save_figure_of_command(
                mock.Mock(), queue, statusbar, commandmain, "plotspectra", ["--xmin", "5"], parser, (suffix, dpi)
            )
        assert savedtokens[-1] == ["--xmin", "5", "--dpi", "300", "-o", f"{filename}.{suffix}"]
        statusbar.message.setText.assert_called_with(f"Saved {filename}.{suffix}")


def test_viewer_asks_before_the_added_suffix_replaces_a_file(tmp_path: Path) -> None:
    """The file dialog tests the typed name "plot" only, thus the viewer must ask about plot.pdf."""
    qtwidgets = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    buttons = qtwidgets.QMessageBox.StandardButton
    filename = str(tmp_path / "plot")
    (tmp_path / "plot.pdf").touch()
    with (
        mock.patch("PySide6.QtWidgets.QFileDialog.getSaveFileName", return_value=(filename, "")),
        mock.patch("PySide6.QtWidgets.QMessageBox.question", side_effect=[buttons.No, buttons.Yes]) as mockquestion,
    ):
        names = [viewermenus.ask_output_filename(mock.Mock(), "Save", "plotspectra", "pdf") for _ in range(2)]
        assert names == ["", f"{filename}.pdf"]
        assert viewermenus.ask_output_filename(mock.Mock(), "Save", "plotspectra", "gif") == f"{filename}.gif"
    assert mockquestion.call_count == 2


def test_viewer_saves_a_command_that_makes_the_figure_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_viewer: Callable[[str, list[str]], t.Any]
) -> None:
    """A shell in the working folder can run the command of the text file, and it writes the same figure.

    An error of the text file must give a message that also names the saved figure, and it must not end the process. A
    window that closed during the save lost the text file, and a plain save left the old text file with no message.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from artistools.spectra import plotspectra

    monkeypatch.chdir(tmp_path)
    (tmp_path / "my model").symlink_to(modelpath)
    viewer = make_viewer("spectra", ["my model", "-t", "300", "-title", "it's $HOME", "--interactive"])
    # argparse reads a file name that starts with "-" as a flag
    figurepath, commandpath = tmp_path / "-spectrum.v1.png", tmp_path / "-spectrum.v1.command.txt"
    commandpath.write_text("the command of an earlier figure", encoding="utf-8")

    windowisopen = True

    def run_task(task: Callable[[], str | None], _statustext: str, on_done: Callable[[str | None], None]) -> bool:
        message = task()
        if windowisopen:
            on_done(message)
        return True

    statusbar = mock.Mock()

    def save(*, withcommand: bool = True) -> str:
        with mock.patch("PySide6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(figurepath), "")):
            viewermenus.save_figure_of_command(
                mock.Mock(),
                mock.Mock(task=None, run_task=run_task),
                statusbar,
                plotspectra.main,
                "plotspectra",
                viewer.get_plot_tokens(),
                viewer.parser,
                ("png", 60),
                withcommand=withcommand,
            )
        message: str = statusbar.message.setText.call_args.args[0]
        return message

    assert save().endswith(f" px) and {commandpath.name} in {tmp_path}")
    versionline, *folderlines, commandheading, commandline = commandpath.read_text(encoding="utf-8").splitlines()
    assert versionline.startswith(f"artistools {version('artistools')}, ")
    assert folderlines == ["working folder:", str(tmp_path)]
    assert commandheading == "command:"
    pixels = plt.imread(figurepath)
    figurepath.unlink()
    shellwords = subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
        ["/bin/sh", "-c", f"printf '%s\\0' {commandline}"], capture_output=True, text=True, check=True
    ).stdout.split("\0")[:-1]
    assert shellwords[:2] == ["artistools", "plotspectra"]
    plotspectra.main(argsraw=shellwords[2:])
    assert np.array_equal(plt.imread(figurepath), pixels)

    with mock.patch.object(viewermenus, "write_text_file_atomic", side_effect=PermissionError("no permission")):
        message = save()
    assert message.startswith(f"The viewer did not save {commandpath.name}: no permission. It saved {figurepath}")

    commandpath.write_text("the command of an earlier figure", encoding="utf-8")
    assert f"{commandpath.name} is from an earlier save" in save(withcommand=False)
    windowisopen = False
    save()
    assert commandline in commandpath.read_text(encoding="utf-8")


def test_viewer_copy_gives_the_file_of_the_selected_format() -> None:
    """Copy Figure runs the command for a file of the selected format, and puts the file on the clipboard.

    Qt gave only a TIFF image to the clipboard of macOS, thus a copy could not give a PDF or an SVG file.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from artistools.misc import SuggestingArgumentParser

    parser = SuggestingArgumentParser()
    parser.add_argument("--dpi", type=int, default=250)
    commands: list[list[str]] = []

    def commandmain(argsraw: Sequence[str]) -> None:
        commands.append(list(argsraw))
        Path(argsraw[-1]).write_text("<svg/>", encoding="utf-8")

    def run_task(task: Callable[[], str | None], _statustext: str, on_done: Callable[[str | None], None]) -> bool:
        on_done(task())
        return True

    queue = mock.Mock(run_task=run_task)
    statusbar = mock.Mock()
    with mock.patch.object(viewermenus, "put_file_on_clipboard", return_value=None) as mockclipboard:
        viewermenus.copy_figure_of_command(
            queue, statusbar, commandmain, parser, ["--xmin", "5", "--dpi", "300"], ("svg", 150)
        )
    assert commands[0][:4] == ["--xmin", "5", "--dpi", "150"]
    assert commands[0][-1].endswith("figure.svg")
    mockclipboard.assert_called_once_with(b"<svg/>", "svg")
    statusbar.message.setText.assert_called_with("Copied the figure as SVG")


def test_viewer_row_wraps_its_groups() -> None:
    """A group of a row goes to a new line when the line is full, and a hidden group takes no place and no gap."""
    assert viewerwidgets.get_wrapped_lines([100, 100, 100], 250, 12) == [[0, 1], [2]]
    assert viewerwidgets.get_wrapped_lines([100, 0, 100], 212, 12) == [[0, 1, 2]]
    assert viewerwidgets.get_wrapped_lines([50, 400, 50], 300, 12) == [[0], [1], [2]]


def test_viewer_queue_runs_a_task_between_plots() -> None:
    """A task of the worker thread, e.g. Reload Data, waits for the plot in progress, and a new plot waits for it.

    A plot that the user asked for during a reload took the time of the reload as its plot time. Play then made no
    pause.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6 import QtCore

    app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
    events: list[str] = []

    def render(values: int) -> Callable[[], str | None]:
        events.append(f"plot {values}")
        time.sleep(0.05)
        return lambda: None

    def task() -> str | None:
        events.append("task")
        time.sleep(0.5)
        return None

    statusbar = mock.Mock()
    ondone = mock.Mock()
    viewer = mock.Mock(values=0, warning="")
    queue = viewerwindow.DrawQueue(QtCore.QObject(), viewer, statusbar, mock.Mock(), mock.Mock(), render=render)
    queue.apply(1)
    app.processEvents()
    assert queue.run_task(task, "Reload in progress...", ondone)
    assert not queue.run_task(task, "Reload in progress...", ondone), "a second task must wait for the first"
    queue.apply(2)
    wait_until(app, lambda: queue_is_idle(queue))
    assert events == ["plot 1", "task", "plot 2"]
    ondone.assert_called_once_with(None)
    assert queue.plotseconds < 0.4, "the time of the task is not the time of a plot"
    assert "Reload in progress..." in [call.args[0] for call in statusbar.drawtime.setText.call_args_list]
    queue.close()


def test_viewer_typed_centre_gives_back_the_range() -> None:
    """The centre that the time field shows gives back the same range of timesteps, also for an even count.

    The viewer took the timestep that holds the centre as the middle, and an even range then moved one timestep.
    """
    tmids = at.get_timestep_times(at.get_path("testdata") / "testmodel", loc="mid")
    for count in (1, 2, 3, 4):
        for start in range(len(tmids) - count + 1):
            centre = float(f"{(tmids[start] + tmids[start + count - 1]) / 2.0:.4g}")
            assert viewercore.get_nearest_range_start(tmids, centre, count) == start, (count, start)


def test_range_slider_keeps_a_range_of_one_position_and_stays_inside_the_slider() -> None:
    """A press on the handles of a range of one position keeps the range, and a handle stays inside the slider.

    The slider kept its handles one position apart at least. Thus each press on a range of one timestep made the range
    wider. A press beside an end gave the position -1 or the number of timesteps, and the estimators viewer then read
    that position.
    """
    assert viewercore.get_slider_handle_position((50, 50), 1, 50, 99) == 50
    assert viewercore.get_slider_handle_position((50, 50), 0, 50, 99) == 50
    assert viewercore.get_slider_handle_position((50, 50), 1, 60, 99) == 60
    assert viewercore.get_slider_handle_position((10, 20), 0, 25, 99) == 19
    assert viewercore.get_slider_handle_position((10, 20), 1, 5, 99) == 11
    assert viewercore.get_slider_handle_position((0, 0), 0, -1, 99) == 0
    assert viewercore.get_slider_handle_position((99, 99), 1, 100, 99) == 99
    # a slider for one valid timestep has two positions
    assert viewercore.get_dragged_range((0, 0), 1, 1, 1) == (0, 0)
    assert viewercore.get_dragged_range((10, 20), 0, 5, 100) == (5, 20)
    assert viewercore.get_dragged_range((10, 20), 1, 30, 100) == (10, 30)


def test_viewer_option_rows_split_a_group_of_switches() -> None:
    """Argparse reads -qv as -q and -v, and the option table must give each switch its own row.

    The table read -qv as the flag -q with the value "v", and the command then held a stray positional argument. The
    second -q gives no second row, because argparse keeps one value of a switch.
    """
    parser = viewercore.make_parser(at.estimators.addargs)
    rows, othertokens = viewercore.split_option_rows(parser, ["Te", "mymodel", "-qv", "-qt300", "--xmin", "5"])
    assert rows == (("--quiet", ()), ("--verbose", ()), ("--timedays", ("300",)), ("--xmin", ("5",)))
    assert othertokens == ["Te", "mymodel"]


def test_viewer_option_rows_follow_argparse_for_a_repeated_option_and_a_dash() -> None:
    """A repeated option that keeps its last values gets one row with them, and a lone "-" is a value.

    The series list read the first row of --label, but argparse keeps the last, and an edit then copied the first row
    over the others. is_flag took "-" as a flag, thus "--linestyle - :" gave the series paths - and :.
    """
    parser = viewercore.make_parser(at.spectra.plotspectra.addargs)
    rows, othertokens = viewercore.split_option_rows(
        parser, ["m1", "m2", "--label", "A", "--xmin", "5", "--label", "B", "C", "--linestyle", "-", ":"]
    )
    assert rows == (("--label", ("B", "C")), ("--xmin", ("5",)), ("--linestyle", ("-", ":")))
    assert othertokens == ["m1", "m2"]


def test_viewer_removes_an_option_of_two_values_with_its_values_alone() -> None:
    """An option of nargs 2 takes two values, thus the tokens after them stay in the command.

    remove_options took each token up to the next flag, as for nargs "*", thus the command lost a path after the values.
    """
    parser = viewercore.make_parser(at.spectra.plotspectra.addargs)
    tokens = ["--emissionradialvelocityrange", "1000", "2000", "mymodel", "--xmin", "5"]
    assert viewercore.remove_options(parser, tokens, {"emissionradialvelocityrange"}) == ["mymodel", "--xmin", "5"]
    rows, othertokens = viewercore.split_option_rows(parser, tokens)
    assert rows == (("--emissionradialvelocityrange", ("1000", "2000")), ("--xmin", ("5",)))
    assert othertokens == ["mymodel"]


def test_viewer_merges_two_flags_of_one_destination_into_the_last_flag() -> None:
    """--residuals and --residualbaselineseries share one destination, and argparse keeps the value of the last flag.

    The merge used the flag, thus the viewer wrote --residualbaselineseries 2 before --residuals and selected series 0.
    """
    parser = viewercore.make_parser(at.spectra.plotspectra.addargs)
    tokens = ["--residualbaselineseries", "1", "--residuals", "--residualbaselineseries", "2"]
    rows, _ = viewercore.split_option_rows(parser, tokens)
    assert rows == (("--residualbaselineseries", ("2",)),)


# each viewer with the arguments of a plot that sets several of its controls
VIEWER_CASES: t.Final = (
    ("spectra", [str(modelpath), "-t", "300", "-xmin", "3000", "-label", "model", "--interactive"]),
    (
        "lightcurve",
        [
            str(modelpath_classic_3d),
            "-deposition",
            "gamma",
            "-thermalisation",
            "gamma",
            "--showbarnes",
            "--interactive",
        ],
    ),
    ("estimators", ["Te", str(modelpath), "-timestep", "50", "--interactive"]),
)


@pytest.mark.parametrize(("kind", "timetokens"), [("spectra", ["-t", "300"]), ("lightcurve", [])])
def test_viewer_takes_the_model_of_the_path_option(
    kind: str,
    timetokens: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_viewer: Callable[[str, list[str]], t.Any],
) -> None:
    """A viewer must plot the model of -modelpath, and not read the working folder, which is not a model folder."""
    monkeypatch.chdir(tmp_path)
    viewer = make_viewer(kind, ["-modelpath", str(modelpath), *timetokens, "--interactive"])
    seriespaths = viewer.values.spectra if kind == "spectra" else viewer.values.lightcurves
    assert seriespaths == (str(modelpath),)
    assert "-modelpath" not in viewer.get_command()


@pytest.mark.parametrize(
    ("kind", "flag"), [("spectra", "--modelpath"), ("spectra", "--specpath"), ("lightcurve", "--modelpath")]
)
def test_viewer_ignores_positional_paths_with_a_path_option(
    kind: str, flag: str, make_viewer: Callable[[str, list[str]], t.Any]
) -> None:
    """The path option selects the model in either order of the arguments."""
    timetokens = ["-t", "300"] if kind == "spectra" else []
    option = [flag, str(modelpath), *timetokens]
    otherpath = str(modelpath_classic_3d)
    for tokens in (
        [otherpath, *option],
        [*option, "--", otherpath],
        # an option of the window or of a control ends the list of the path option
        [flag, str(modelpath), "--interactive", otherpath, *timetokens],
        [flag, str(modelpath), "--xmin", "260", otherpath, *timetokens, "--notitle", "--interactive"],
    ):
        viewer = make_viewer(kind, tokens)
        seriespaths = viewer.values.spectra if kind == "spectra" else viewer.values.lightcurves
        assert seriespaths == (str(modelpath),)


@pytest.mark.parametrize(("kind", "timetokens"), [("spectra", ["-t", "300"]), ("lightcurve", [])])
def test_viewer_keeps_a_path_that_starts_with_a_dash(
    kind: str,
    timetokens: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_viewer: Callable[[str, list[str]], t.Any],
) -> None:
    """The viewer must keep -ts70 as a path when it adds the options to save the figure."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "-ts70").symlink_to(modelpath)
    viewer = make_viewer(kind, [*timetokens, "--label", "A", "--", "-ts70"])
    args = viewer.parser.parse_args([*shlex.split(viewer.get_command())[2:], "-o", "figure.pdf"])
    assert (args.specpath if kind == "spectra" else args.modelpath) == [Path("-ts70")]
    assert args.label == ["A"]
    assert Path(args.outputfile) == Path("figure.pdf")


@pytest.mark.parametrize(("kind", "tokens"), VIEWER_CASES)
def test_viewer_command_opens_the_same_plot(
    kind: str, tokens: list[str], make_viewer: Callable[[str, list[str]], t.Any]
) -> None:
    """The command that a viewer shows must open a viewer with the same command.

    A user copies the command of a window and runs it later, e.g. in a script. An option that the window gives but
    does not read back, or reads in a different way, then gives a different plot.
    """
    viewer = make_viewer(kind, tokens)
    command = viewer.get_command()
    again = make_viewer(kind, [*shlex.split(command)[2:], "--interactive"])
    assert again.get_command() == command


def test_viewer_figure_holds_each_y_label(make_viewer: Callable[[str, list[str]], t.Any]) -> None:
    """The window shows the full figure with no crop, thus each y label must be inside the figure.

    The temperatures of the 3D test model have the tick number 100000. The y label of the estimator viewer then
    started outside the left edge of the figure, and the window cut it.
    """
    viewer = make_viewer("estimators", ["Te", "TR", str(modelpath_classic_3d), "-t", "6", "--interactive"])
    fig = viewer.fig
    labels = [axis.yaxis.label for axis in fig.axes if axis.yaxis.label.get_text()]
    assert labels
    for label in labels:
        box = label.get_window_extent()
        assert box.x0 >= 0.0, label.get_text()
        assert box.x1 <= fig.bbox.width, label.get_text()


def test_viewer_figure_width_changes_only_with_figwidthscale(make_viewer: Callable[[str, list[str]], t.Any]) -> None:
    """The figure of a viewer has no room for a title, because the fit of --figwidthscale does not know such room.

    The default title of plotestimators is wider than a narrow frame. With room for it, each fit of the window made
    the frame narrower, down to the minimum scale of 0.3. Each step was a new plot.
    """
    viewer = make_viewer("estimators", ["Te", str(modelpath), "-t", "300", "--figwidthscale", "0.3", "--interactive"])
    fig = viewer.fig
    assert any(axis.title.get_window_extent().x1 > fig.bbox.width for axis in fig.axes if axis.get_title())
    divider = at.plottools.get_frame_divider(fig)
    assert divider is not None
    sizes = [size.fixed_size for size in divider.get_horizontal()]
    # the left margin has the room of a y label only, and the figure has no room after the right margin
    assert np.isclose(fig.get_figwidth(), sum(sizes), rtol=1e-9)
    assert sizes[0] - at.plottools.LABELWIDTH_INCHES < 0.3


@pytest.mark.parametrize(("kind", "tokens"), VIEWER_CASES)
def test_viewer_keeps_its_plot_after_a_rejected_change(
    kind: str, tokens: list[str], make_viewer: Callable[[str, list[str]], t.Any]
) -> None:
    """A change that the command rejects must keep the values and the figure of the last plot, and give the reason."""
    viewer = make_viewer(kind, tokens)
    oldvalues, oldfig = viewer.values, viewer.fig
    badvalues = dc.replace(oldvalues, otheroptions=(*oldvalues.otheroptions, ("-figscale", ("abc",))))
    message = apply_values(viewer, badvalues)
    assert message is not None
    assert "-figscale" in message
    assert viewer.values == oldvalues
    assert viewer.fig is oldfig


def test_figure_shows_data_only_inside_the_axis_limits() -> None:
    """The window shows the note of an empty plot when no point of a line is inside the limits of its axes."""
    fig = mplfig.Figure()
    axis = fig.add_subplot()
    axis.plot([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert viewerwidgets.figure_shows_data(fig)
    axis.set_xlim(10.0, 20.0)
    assert not viewerwidgets.figure_shows_data(fig)
    # an inverted axis has its limits in the other order, and a point inside them shows
    axis.set_xlim(3.5, 0.5)
    assert viewerwidgets.figure_shows_data(fig)
    axis.set_ylim(5.0, 6.0)
    assert not viewerwidgets.figure_shows_data(fig)
    # the x values of an axhline are 0 and 1 in the fractions of the axes, and not in the data
    axis.axhline(5.5)
    axis.set_xlim(0.5, 0.8)
    assert not viewerwidgets.figure_shows_data(fig)
    axis.imshow([[1.0, 2.0]])
    assert viewerwidgets.figure_shows_data(fig)
    # a segment crosses the frame between two points, e.g. a time range between two timesteps
    crossfig = mplfig.Figure()
    crossaxis = crossfig.add_subplot()
    crossaxis.plot([0.0, 10.0], [0.0, 100.0])
    crossaxis.set_xlim(4.0, 6.0)
    assert viewerwidgets.figure_shows_data(crossfig)
    crossaxis.set_ylim(70.0, 90.0)
    assert not viewerwidgets.figure_shows_data(crossfig)


def test_direction_list_maps_all_directions_to_no_direction_option() -> None:
    """All the directions alone give no direction option, and the virtual packets never combine with the average."""
    choose = viewersections.get_new_direction_choice
    nooption = viewersections.DirectionChoice(kind="", bins=(), usedegrees=False)
    assert choose("bin", (-1,), (-1,), usedegrees=False, onebin=False) == nooption
    assert choose("phi", (-1, 3), (3,), usedegrees=False, onebin=False).bins == (-1, 3)
    # the virtual packets have no average, thus all the directions give the plot of the real packets
    assert choose("vpkt", (-1, 2), (-1,), usedegrees=False, onebin=False) == nooption
    assert choose("vpkt", (-1, 2), (2,), usedegrees=False, onebin=False).bins == (2,)
    # the average with no observer of the virtual packets is all the directions, and not a list with no bin
    assert choose("vpkt", (-1,), (), usedegrees=False, onebin=False) == nooption
    assert choose("bin", (0, 5), (5,), usedegrees=False, onebin=True).bins == (5,)
    assert choose("bin", (-1, 5), (-1,), usedegrees=False, onebin=True) == nooption


def test_mathtext_lock_wraps_the_parser_one_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """The lock of the mathtext parser must install on each Python version and keep the parse of matplotlib.

    The wrapper had annotations that Python 3.13 evaluates at once, and MathTextParser takes no subscript, thus no
    viewer opened on Python 3.13.
    """
    import matplotlib.mathtext as mplmathtext

    # monkeypatch restores the parse of matplotlib after the test
    monkeypatch.setattr(mplmathtext.MathTextParser, "parse", mplmathtext.MathTextParser.parse)
    viewerapplication.serialise_mathtext_parser()
    wrapped = mplmathtext.MathTextParser.parse
    viewerapplication.serialise_mathtext_parser()
    assert mplmathtext.MathTextParser.parse is wrapped
    width, height, *_ = mplmathtext.MathTextParser("path").parse(r"$10^{-3}$", dpi=72)
    assert width > 0
    assert height > 0


def test_direction_data_follows_the_files_and_the_data_source(tmp_path: Path) -> None:
    """A direction bin needs a *_res.out file or the packets with --frompackets, and an observer needs vpkt.txt.

    The commands read the packets for a direction bin only with --frompackets. The viewer enabled the bins of a model
    with only the packets, and the plot then showed all the directions. It disabled the observers of a model with only
    the vspecpol files.
    """
    has_data = viewercore.model_has_direction_data
    datafolder = at.get_path("testdata")
    lightcurveres = ("light_curve_res.out",)
    # testmodel has the packets files and no light_curve_res.out
    assert not has_data(datafolder / "testmodel", "bin", lightcurveres, "", frompackets=False)
    assert has_data(datafolder / "testmodel", "bin", lightcurveres, "", frompackets=True)
    # vspecpolmodel has vpkt.txt and the vspecpol files, and no packets
    assert has_data(datafolder / "vspecpolmodel", "vpkt", ("spec_res.out",), "vspecpol*", frompackets=False)
    assert not has_data(datafolder / "vspecpolmodel", "vpkt", lightcurveres, "", frompackets=True)
    # vpktcontrib has the virtual packets
    assert has_data(datafolder / "vpktcontrib", "vpkt", lightcurveres, "", frompackets=True)
    assert not has_data(datafolder / "vpktcontrib", "vpkt", lightcurveres, "", frompackets=False)

    # a cache folder with no cache in it gives no observers, and a cache of the virtual packets gives them
    for folder, hascache in ((tmp_path / "emptycachefolder", False), (tmp_path / "cachedvpackets", True)):
        (folder / "vpackets").mkdir(parents=True)
        (folder / "vpkt.txt").write_text("1\n", encoding="utf-8")
        if hascache:
            (folder / "vpackets" / "vpacketsbatch00_0000_0000.out.parquet").write_bytes(b"")
        assert has_data(folder, "vpkt", lightcurveres, "", frompackets=True) == hascache


def test_direction_data_of_gamma_rays_ignores_the_files_of_the_r_packets(
    make_viewer: Callable[[str, list[str]], t.Any],
) -> None:
    """A direction bin of the gamma rays needs the packets files, also if the model has spec_res.out.

    The window enabled the direction bins from the files of the r-packets, and the plot then failed.
    """
    # the model has light_curve_res.out, spec_res.out, and the packets files
    viewer = make_viewer("lightcurve", [str(modelpath_classic_3d)])
    uvoirvalues = viewer.values
    for gamma, frompackets, expected in ((False, False, True), (True, False, False), (True, True, True)):
        viewer.values = dc.replace(uvoirvalues, gamma=gamma, frompackets=frompackets)
        assert viewer.has_direction_data(modelpath_classic_3d, "bin") == expected

    viewer = make_viewer("spectra", [str(modelpath_classic_3d), "-t", "5"])
    uvoirvalues = viewer.values
    for gamma, datasource, expected in ((False, "text", True), (True, "text", False), (True, "auto", True)):
        viewer.values = dc.replace(uvoirvalues, gamma=gamma, datasource=datasource)
        assert viewer.has_direction_data(modelpath_classic_3d, "bin") == expected
    # the packets files are not in this folder, thus Auto has no data
    assert not viewer.has_direction_data(at.get_path("testdata") / "test-classicmode_1d", "bin")


def test_series_styles_keep_the_values_after_the_paths() -> None:
    """A style value of a series that the command adds after the paths, e.g. --obsspec, must stay on that series."""
    rows = (("--label", ("A", "B", "R")),)
    assert viewercore.move_series_styles(rows, ("a", "b"), ("b", "a")) == (("--label", ("B", "A", "R")),)
    # a new model goes before the series of the command
    assert viewercore.move_series_styles(rows, ("a", "b"), ("a", "b", "c")) == (
        ("--label", ("A", "B", "default", "R")),
    )
    assert viewercore.set_series_rows(rows, ("a", "b"), "a", {"--label": "N"}) == (("--label", ("N", "B", "R")),)


def test_series_order_keeps_the_residual_series() -> None:
    """The residual options give a series by its index, thus each index must follow its series to the new order.

    A new order silently gave the residual panel a different baseline.
    """
    move = viewercore.move_series_styles
    assert move((("--residualbaselineseries", ("1",)),), ("a", "b"), ("b", "a")) == (
        ("--residualbaselineseries", ("0",)),
    )
    # a flag with no value gives the index 0, and a command with --residual alone takes the baseline at index 0
    assert move((("--residualbaselineseries", ()),), ("a", "b"), ("b", "a")) == (("--residualbaselineseries", ("1",)),)
    assert move((("--residual", ("0", "2")),), ("a", "b", "c"), ("c", "a", "b")) == (
        ("--residual", ("1", "0")),
        ("--residualbaselineseries", ("1",)),
    )
    # a removed baseline goes away, a removed series leaves the list, and a series after the paths stays after them
    assert move((("--residualbaselineseries", ("1",)),), ("a", "b"), ("a",)) == ()
    assert move((("--residual", ("0", "1")), ("-residuals", ("0",))), ("a", "b"), ("a",)) == (
        ("--residual", ("0",)),
        ("-residuals", ("0",)),
    )
    assert move((("--residualbaselineseries", ("2",)),), ("a", "b"), ("a", "b", "c")) == (
        ("--residualbaselineseries", ("3",)),
    )
    # the second copy of a path stays the second copy
    assert move((("--residualbaselineseries", ("1",)),), ("a", "a", "b"), ("b", "a", "a")) == (
        ("--residualbaselineseries", ("2",)),
    )
    # the index counts the drawn series, and here each model gives two direction bins and the reference file gives one
    paths, newpaths = ("a", "ref.txt", "b"), ("b", "a", "ref.txt")
    for old, new in (("1", "3"), ("2", "4"), ("3", "0"), ("5", "5")):
        assert move((("--residualbaselineseries", (old,)),), paths, newpaths, None, ([2, 1, 2], [2, 2, 1])) == (
            ("--residualbaselineseries", (new,)),
        )


@pytest.mark.parametrize(
    ("kind", "options"),
    [
        ("spectra", ["-t", "20", "--plotviewingangle", "0", "1"]),
        ("lightcurve", ["--plotviewingangle", "0", "1", "--plotcmf"]),
        # the two rates of fission read one column, and each one gives a curve if the column exists
        ("lightcurve", ["--deposition", "gamma", "fission", "--emission", "gamma", "fission"]),
        # the model has no nuclides.out, thus the command draws no curve of a nuclide
        ("lightcurve", ["--topnucs", "2", "--plotcmf"]),
    ],
)
def test_drawn_series_counts_agree_with_the_plot(
    kind: str, options: list[str], make_viewer: Callable[[str, list[str]], t.Any], tmp_path: Path
) -> None:
    """The count of the series of each path must agree with the series that the command gives to the residual panel.

    The second model has no files of the direction bins, thus the commands draw its angle average.
    """
    averagemodel = tmp_path / "averagemodel"
    averagemodel.mkdir()
    for path in modelpath_classic_3d.iterdir():
        if "_res.out" not in path.name and path.name != "packets":
            (averagemodel / path.name).symlink_to(path.resolve())
    # plotlightcurves does not read the direction bins in a job folder
    (averagemodel / "job_from_ts0000").mkdir()
    (averagemodel / "job_from_ts0000" / "light_curve_res.out").symlink_to(modelpath_classic_3d / "light_curve_res.out")
    module = importlib.import_module(f"artistools.{kind}.interactive")
    plotmodule = importlib.import_module(module.draw_plot.__module__)
    reference = "sn2011fe_PTF11kly_20120822_norm.txt" if kind == "spectra" else "AT2017gfo_smarttetal2017.txt"
    with mock.patch.object(plotmodule, "draw_residual_panel", side_effect=plotmodule.draw_residual_panel) as mockpanel:
        # --topnucs needs the packets files
        secondpath = modelpath if "--topnucs" in options else averagemodel
        viewer = make_viewer(kind, [str(modelpath_classic_3d), str(secondpath), reference, *options, "--residual"])
    residualseries = mockpanel.call_args.args[2]
    counts = module.get_drawn_series_counts(viewer, viewer.values)
    assert counts[0] > 1
    assert counts[2] == 1
    assert sum(counts) == len(residualseries)
    seriesfield = "spectra" if kind == "spectra" else "lightcurves"
    moved = dc.replace(viewer.values, **{seriesfield: getattr(viewer.values, seriesfield)[::-1]})
    assert module.get_drawn_series_counts(viewer, moved) == counts[::-1]
    # without a plot of these values, the options and the files of each model give the count
    viewer.drawnvalues = None
    assert module.get_drawn_series_counts(viewer, viewer.values) == counts


def test_drawn_series_counts_leave_out_a_light_curve_with_no_direction_bins(
    make_viewer: Callable[[str, list[str]], t.Any], tmp_path: Path
) -> None:
    """A model with spectra of the direction bins and no light curves of them gives no curve, thus it counts 0."""
    spectramodel = tmp_path / "spectramodel"
    spectramodel.mkdir()
    for path in modelpath_classic_3d.iterdir():
        if not path.name.startswith(("light_curve_res", "packets")):
            (spectramodel / path.name).symlink_to(path.resolve())
    module = importlib.import_module("artistools.lightcurve.interactive")
    paths = [str(spectramodel), str(modelpath_classic_3d), "AT2017gfo_smarttetal2017.txt"]
    viewer = make_viewer("lightcurve", [*paths, "--plotviewingangle", "0", "1", "--residual"])
    assert module.get_drawn_series_counts(viewer, viewer.values) == [0, 2, 1]
    viewer.drawnvalues = None
    assert module.get_drawn_series_counts(viewer, viewer.values) == [0, 2, 1]


def test_option_rows_of_a_moved_series_stay_in_the_command() -> None:
    """The command must keep the dashed line style and a label that is the name of a model folder after a move.

    argparse read the "--" of the style as the end of the options. It also read the label at the end as a model path.
    """
    parser = viewercore.make_parser(importlib.import_module("artistools.spectra.plotspectra").addargs)
    paths = ("a", str(modelpath))
    rows = (("--linestyle", ("--", "-.")), ("--label", (str(modelpath), "A")))
    for baserows in (rows, viewercore.move_series_styles(rows, paths, paths[::-1])):
        for options in (("-t", "300"), ()):
            tokens = viewercore.make_command_tokens(paths, options, viewercore.get_option_row_tokens(baserows))
            args = viewerwidgets.parse_command_tokens(parser, tokens)
            assert args is not None
            assert [str(path) for path in args.specpath] == list(paths)
            swap = baserows != rows
            assert args.linestyle == (["dashdot", "dashed"] if swap else ["dashed", "dashdot"])
            assert args.label == (["A", str(modelpath)] if swap else [str(modelpath), "A"])


def test_copied_command_quotes_a_word_that_zsh_expands() -> None:
    """The command must quote a word that starts with "=", because zsh reads =word as the path of a program."""
    tokens = ["artistools", "--label", "=model", "=my model", "it's", "--linestyle=--"]
    command = viewercore.join_command(tokens)
    assert shlex.split(command) == tokens
    assert command.startswith("artistools --label '=model' '=my model' ")


def test_pointer_readout_agrees_with_the_drawn_lines() -> None:
    """The readout must give the value of the line that the figure shows at the pointer, and no value in a gap."""
    axis = mplfig.Figure().add_subplot()
    xvalues = [1.0, 100.0, 1e4, 1e6, 1e8]
    axis.plot(xvalues, [1.0, 1e4, np.nan, 1.0, 100.0], label="series")
    axis.axhline(0.5, label="a level")
    for scale, expected in (("log", "100 series"), ("linear", "910 series")):
        axis.set(xscale=scale, yscale=scale)
        assert viewerwindow.get_line_readouts(axis, 10.0) == [expected]
        # the line has a gap on each side of the value that is not finite
        assert viewerwindow.get_line_readouts(axis, 1000.0) == []
        assert viewerwindow.get_line_readouts(axis, 1e5) == []
        assert viewerwindow.get_line_readouts(axis, 1e9) == []


def test_pointer_readout_gives_a_value_beside_an_empty_bin() -> None:
    """A spectrum with empty bins must have a readout on a log axis, because the figure draws a line to each bin.

    The logarithm of 0 counted as a gap, thus most peaks of a noisy spectrum had no readout.
    """
    axis = mplfig.Figure().add_subplot()
    axis.plot([1.0, 2.0, 3.0, 4.0], [0.0, 8.0, 0.0, 0.0], label="series")
    axis.set_yscale("log")
    assert viewerwindow.get_line_readouts(axis, 2.0) == ["8 series"]
    assert viewerwindow.get_line_readouts(axis, 1.75) == ["6 series"]
    assert viewerwindow.get_line_readouts(axis, 3.5) == ["0 series"]


def test_pointer_readout_follows_a_symlog_axis() -> None:
    """The readout must be on the drawn line in the scale of the axis, and not on a straight line in the data."""
    axis = mplfig.Figure().add_subplot()
    (line,) = axis.plot([0.0, 2.0], [10.0, 1e5], label="series")
    axis.set_yscale("symlog", linthresh=1.0)
    value = viewerwindow.get_line_value(line, 1.0)
    assert value is not None
    ypixels = axis.transData.transform([(0.0, 10.0), (1.0, value), (2.0, 1e5)])[:, 1]
    assert np.isclose(ypixels[1], (ypixels[0] + ypixels[2]) / 2.0, rtol=1e-9)


def test_pointer_readout_gives_no_value_for_a_cloud_of_cells() -> None:
    """Markers of many cells at each velocity have no single value there, because no line joins them."""
    axis = mplfig.Figure().add_subplot()
    axis.plot([1.0, 1.0, 2.0, 2.0], [5.0, 9.0, 1.0, 7.0], linestyle="None", marker=".", label="cells")
    axis.plot([1.0, 2.0], [4.0, 6.0], linestyle="None", marker=".", label="points")
    assert viewerwindow.get_line_readouts(axis, 1.5) == ["5 points"]


def test_pointer_readout_gives_the_power_of_ten_one_time() -> None:
    """The label of the y axis must leave out the power of ten, because the value holds it already."""
    fig = mplfig.Figure()
    FigureCanvasAgg(fig)
    axis = fig.add_subplot()
    axis.plot([1.0, 3.0], [2e-10, 2e-10])
    axis.set_ylabel("Flux [{}erg/s]")
    set_exponent_label(axis)
    fig.canvas.draw()
    assert "10^" in axis.get_ylabel()
    assert viewerwindow.get_line_readouts(axis, 2.0) == ["2e-10 Flux [erg/s]"]
    # a reference spectrum has a label, and the legend of an emission plot names the first line
    axis.plot([1.0, 3.0], [1e-10, 1e-10], label="reference")
    assert viewerwindow.get_line_readouts(axis, 2.0, "Spectrum") == ["2e-10 Spectrum", "1e-10 reference"]
    # with --hidenetspectrum, the reference spectrum can be the first line of the frame
    axis.get_lines()[0].remove()
    assert viewerwindow.get_line_readouts(axis, 2.0, "") == ["1e-10 reference"]


def test_viewer_queue_draws_the_waiting_values_after_an_error_of_the_controls() -> None:
    """An error of the controls at the end of a plot must not stop the plot that waits.

    show_rendered stopped at the error with values in requestedvalues. The queue then started no plot for any later
    change, and the status bar gave no message.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6 import QtCore

    app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
    firstplotcanend = threading.Event()
    rendered: list[int] = []

    def render(values: int) -> Callable[[], str | None]:
        rendered.append(values)
        firstplotcanend.wait(10.0)
        return lambda: None

    viewer = mock.Mock(values=0, warning="")
    showvalues = mock.Mock()
    queue = viewerwindow.DrawQueue(QtCore.QObject(), viewer, mock.Mock(), showvalues, mock.Mock(), render=render)

    with mock.patch.object(viewerwindow, "set_plot_busy"), mock.patch.object(viewerwindow, "show_plot_banner"):
        queue.apply(1)
        wait_until(app, lambda: queue.rendering is not None)
        queue.apply(2)
        # the queue reads the signal of the new values during the plot, as in a window
        app.processEvents()
        queue.rendertimer.stop()
        firstplotcanend.set()
        future = queue.rendering
        assert future is not None
        future.result(10.0)
        showvalues.side_effect = ValueError("Invalid value in a control")
        with pytest.raises(ValueError, match="Invalid value"):
            queue.show_rendered()
        showvalues.side_effect = None
        wait_until(app, lambda: queue_is_idle(queue))
    assert rendered == [1, 2]
    queue.close()


def test_viewer_queue_polls_a_task_that_after_draw_starts() -> None:
    """A task that after_draw starts must end, and a later plot must start after it.

    show_rendered stopped the timer after after_draw. A task that after_draw started then had no timer, and the queue
    refused each later plot.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6 import QtCore

    app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
    ondone = mock.Mock()
    rendered: list[int] = []

    def render(values: int) -> Callable[[], str | None]:
        rendered.append(values)
        return lambda: None

    def after_draw(_message: str | None) -> None:
        if not ondone.called and queue.task is None:
            queue.run_task(lambda: None, "Task in progress...", ondone)

    viewer = mock.Mock(values=0, warning="")
    queue = viewerwindow.DrawQueue(QtCore.QObject(), viewer, mock.Mock(), mock.Mock(), after_draw, render=render)

    with mock.patch.object(viewerwindow, "set_plot_busy"), mock.patch.object(viewerwindow, "show_plot_banner"):
        queue.apply(1)
        wait_until(app, lambda: queue_is_idle(queue))
        ondone.assert_called_once_with(None)
        queue.apply(2)
        wait_until(app, lambda: queue_is_idle(queue))
    assert rendered == [1, 2]
    queue.close()


def copy_model(modelfolder: Path) -> Path:
    """Copy the files of a model that the plots of the viewers read, thus a test can change or delete them."""
    modelfolder.mkdir()
    for filename in ("input.txt", "timesteps.out", "light_curve.out", "spec.out", "model.txt", "abundances.txt"):
        for filepath in modelpath_classic_3d.glob(f"{filename}*"):
            shutil.copy(filepath, modelfolder)
    return modelfolder


def run_task_at_once(task: Callable[[], str | None], _statustext: str, on_done: Callable[[str | None], None]) -> bool:
    """Run a task of the plot queue in the thread of the test."""
    on_done(task())
    return True


@pytest.mark.parametrize("keepsfolder", [False, True])
@pytest.mark.parametrize("kind", ["spectra", "lightcurve"])
def test_viewer_reload_of_a_removed_folder_gives_an_error(
    kind: str, keepsfolder: bool, tmp_path: Path, make_viewer: Callable[[str, list[str]], t.Any]
) -> None:
    """Reload Data must name the folder that the user moved, deleted, or emptied, and it must keep the plot.

    The window gave no message. An IndexError showed only in the terminal.
    """
    modelfolder = copy_model(tmp_path / "mymodel")
    viewer = make_viewer(kind, [str(modelfolder), *(["-t", "5"] if kind == "spectra" else [])])
    modelfolder.rename(tmp_path / "othername")
    if keepsfolder:
        modelfolder.mkdir()

    queue, show_error = mock.Mock(run_task=run_task_at_once), mock.Mock()
    on_reload = viewerwindow.make_reload_handler(
        queue, lambda: [modelfolder], lambda: viewer.load_models([str(modelfolder)]), mock.Mock(), show_error
    )
    on_reload()
    show_error.assert_called_once()
    assert str(modelfolder) in show_error.call_args.args[0]
    queue.redraw.assert_not_called()
    # the window shows its values again after the error, and the text of the time reads the timesteps of the model
    if kind == "spectra":
        assert viewer.get_time_range_text()


@pytest.mark.parametrize("kind", ["spectra", "lightcurve"])
def test_viewer_reload_reads_the_other_models_of_a_removed_folder(
    kind: str, tmp_path: Path, make_viewer: Callable[[str, list[str]], t.Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """Reload Data must read the new data of a model also if the folder of the first model does not exist."""
    models = [copy_model(tmp_path / name) for name in ("removedmodel", "othermodel")]
    viewer = make_viewer(kind, [*(str(model) for model in models), *(["-t", "5"] if kind == "spectra" else [])])

    def get_peak() -> float:
        axis = viewer.axes[0] if kind == "spectra" else viewer.axis
        return float(np.nanmax(np.asarray(axis.get_lines()[-1].get_ydata(), dtype=float)))

    oldpeak = get_peak()
    models[0].rename(tmp_path / "othername")
    outputfile = models[1] / ("spec.out" if kind == "spectra" else "light_curve.out")
    # the first line of spec.out and the first column of each file hold the times and the frequencies
    headercount = 1 if kind == "spectra" else 0
    lines = outputfile.read_text(encoding="utf-8").splitlines()
    rows = [line.split() for line in lines[headercount:]]
    newlines = [" ".join([row[0], *(str(10.0 * float(value)) for value in row[1:])]) for row in rows]
    outputfile.write_text("\n".join([*lines[:headercount], *newlines]) + "\n", encoding="utf-8")

    queue, show_error = mock.Mock(run_task=run_task_at_once), mock.Mock()
    folders = viewer.grid.modelfolders if kind == "spectra" else viewer.models.modelfolders
    paths = viewer.values.spectra if kind == "spectra" else viewer.values.lightcurves
    capsys.readouterr()
    viewerwindow.make_reload_handler(
        queue, lambda: folders, lambda: viewer.load_models(paths), mock.Mock(), show_error
    )()
    show_error.assert_not_called()
    queue.redraw.assert_called_once()
    assert str(models[0]) in capsys.readouterr().err
    assert viewerwindow.draw_values(viewer) is None
    assert np.isclose(get_peak(), 10.0 * oldpeak, rtol=1e-6, atol=0.0)


def test_viewer_cancel_keeps_the_status_of_a_task() -> None:
    """Cancel Plot during a task, e.g. Reload Data, keeps the spinner and the status text of the task.

    The cancel hid the spinner and showed "Plot cancelled" while the task still ran in the worker thread.
    """
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6 import QtCore

    statusbar = mock.Mock()
    viewer = mock.Mock(values=0, warning="")
    queue = viewerwindow.DrawQueue(QtCore.QObject(), viewer, statusbar, mock.Mock(), mock.Mock(), render=mock.Mock())
    with mock.patch.object(viewerwindow, "set_plot_busy") as mockbusy:
        queue.task = lambda: None
        # a change of the user during the task waits for the end of the task
        queue.requestedvalues = 1
        queue.cancel()
        assert queue.requestedvalues is None
        mockbusy.assert_not_called()
        assert mock.call("Plot cancelled") not in statusbar.drawtime.setText.call_args_list
        queue.task = None
        queue.requestedvalues = 1
        queue.cancel()
        mockbusy.assert_called_once()
        statusbar.drawtime.setText.assert_called_with("Plot cancelled")
    queue.close()


def test_viewer_session_keeps_an_empty_token() -> None:
    """An empty value, e.g. of -label "", stays empty in the command of the next start.

    Path("") is the working folder, and it exists. Thus the empty label became the path of the working folder.
    """
    tokens = viewerapplication.get_absolute_tokens([str(modelpath), "-label", "", "-title", ""])
    assert tokens == [str(modelpath.absolute()), "-label", "", "-title", ""]


def test_viewer_starts_on_a_qt_platform_with_no_display() -> None:
    """A Qt platform that needs no display, e.g. offscreen or vnc, starts with no DISPLAY.

    The viewer stopped whenever DISPLAY and WAYLAND_DISPLAY were not set, and QT_QPA_PLATFORM=offscreen then failed.
    """
    needs_missing_display = viewerapplication.needs_missing_display
    assert needs_missing_display({})
    assert needs_missing_display({"QT_QPA_PLATFORM": "xcb"})
    assert needs_missing_display({"QT_QPA_PLATFORM": "wayland;xcb"})
    assert not needs_missing_display({"DISPLAY": ":0"})
    assert not needs_missing_display({"WAYLAND_DISPLAY": "wayland-0"})
    assert not needs_missing_display({"QT_QPA_PLATFORM": "offscreen"})
    assert not needs_missing_display({"QT_QPA_PLATFORM": "vnc:size=1280x800"})
    assert not needs_missing_display({"QT_QPA_PLATFORM": "wayland;eglfs"})


def test_viewer_bundle_keeps_a_copy_of_the_executable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A copy of the Python executable in the macOS bundle stays at the next start if the executable is the same.

    A copy on a different volume is not the same file as the executable. Thus each start copied the executable again.
    """
    baseexecutable = tmp_path / "python3"
    baseexecutable.write_bytes(b"executable")
    monkeypatch.setattr(sys, "executable", str(baseexecutable))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(viewerapplication, "LSREGISTER", tmp_path / "nolsregister")

    def refuse_hardlink(_path: Path, _target: Path) -> None:
        msg = "a hard link must be on the same volume"
        raise OSError(msg)

    monkeypatch.setattr(Path, "hardlink_to", refuse_hardlink)
    executable = viewerapplication.get_macos_bundle_executable("Viewer", ("public.folder",))
    assert executable.read_bytes() == b"executable"
    inode = executable.stat().st_ino
    assert viewerapplication.get_macos_bundle_executable("Viewer", ("public.folder",)) == executable
    assert executable.stat().st_ino == inode, "the same executable must not give a new copy"

    baseexecutable.write_bytes(b"new executable")
    viewerapplication.get_macos_bundle_executable("Viewer", ("public.folder",))
    assert executable.read_bytes() == b"new executable"


def test_viewer_reload_clears_the_frequency_grid(tmp_path: Path) -> None:
    """Reload Data clears the cache of the frequency grid of spec.out, as it clears the cache of the spectra.

    exspec can write spec.out again with a different grid. The viewer then read the new spectra with the old grid.
    """

    def write_spec(nus: Sequence[float]) -> None:
        lines = ["0 1.0 2.0", *(f"{nu:g} 0.0 0.0" for nu in nus)]
        (tmp_path / "spec.out").write_text("\n".join(lines) + "\n")

    write_spec([1e14, 2e14])
    assert len(at.misc.get_nu_grid(tmp_path)) == 2
    write_spec([1e14, 2e14, 3e14, 4e14])
    viewerwindow.clear_output_caches_of_model(tmp_path, estimatorsonly=False)
    assert len(at.misc.get_nu_grid(tmp_path)) == 4


def test_viewer_command_tokens_read_the_words_of_the_dispatcher() -> None:
    """A call of the dispatcher from Python code gives the words of that call, without the name of the subcommand."""
    args = argparse.Namespace(dispatcherargsraw=["plotspectra", "mymodel", "--interactive"])
    assert viewercore.get_command_tokens(args, None, {}, fromdispatcher=True) == ["mymodel", "--interactive"]
    assert viewercore.get_command_tokens(args, ["other"], {}, fromdispatcher=True) == ["other"]


def test_viewer_finds_each_path_option() -> None:
    """Each option form of the paths of the positional argument gives a series of the viewer, e.g. --specpath."""
    for module, flags in (
        (at.spectra.plotspectra, {"--specpath", "--modelpath"}),
        (at.lightcurve.plotlightcurve, {"--modelpath"}),
    ):
        assert viewercore.get_path_option_flags(viewercore.make_parser(module.addargs)) == flags
    viewertokens = viewercore.parse_viewer_tokens(
        at.spectra.plotspectra.addargs, ["--specpath", str(modelpath), "-t", "300"], set()
    )
    assert viewertokens.paths == [str(modelpath)]


def test_viewer_python_code_gives_the_changed_arguments() -> None:
    """The Python code gives each argument that differs from its default, and a rejected command gives a comment."""
    parser = viewercore.make_parser(at.lightcurve.plotlightcurve.addargs)
    code = viewerwidgets.get_python_code(parser, ["mymodel", "--notitle"], "plotlightcurves", "at.lightcurve.plot")
    assert code.startswith("import artistools as at\n\nat.lightcurve.plot(\n")
    assert "notitle=True" in code
    rejected = viewerwidgets.get_python_code(parser, ["-xmin", "abc"], "plotlightcurves", "at.lightcurve.plot")
    assert rejected == "# plotlightcurves rejects the command"


def test_repeated_paths_keep_separate_series_styles() -> None:
    rows = (("--label", ("first A", "second A", "B")), ("--color", ("red", "blue", "green")))
    oldpaths = ("a", "a", "b")
    newpaths = ("b", "a", "a")
    moved = viewercore.move_series_styles(rows, oldpaths, newpaths)
    assert moved == (("--label", ("B", "first A", "second A")), ("--color", ("green", "red", "blue")))
    changed = viewercore.set_series_rows(moved, newpaths, "a", {"--label": "changed"}, occurrence=1)
    assert viewercore.get_series_style(changed, newpaths, "a")["--label"] == "first A"
    assert viewercore.get_series_style(changed, newpaths, "a", occurrence=1)["--label"] == "changed"
    assert viewercore.get_path_colours(newpaths, [False] * 3, changed) == ["green", "red", "blue"]
    swapped = viewercore.move_series_styles(rows, oldpaths, oldpaths, [1, 0, 2])
    assert swapped == (("--label", ("second A", "first A", "B")), ("--color", ("blue", "red", "green")))
    removed = viewercore.move_series_styles(rows, oldpaths, ("a", "b"), [1, 2])
    assert removed == (("--label", ("second A", "B")), ("--color", ("blue", "green")))
