"""Run the commands of the documentation pages on the test models and write the outputs to docs/examples.

Read the Docs runs this script before each build. Run it before a local build, because the pages need these files.
It needs the test models below tests/data, which tests/data/setuptestdata.sh makes.

The script makes three sets of outputs:

- the output of each command that a page shows directly above a figure or a text output of docs/examples;
- an image of the window of a viewer, for such a command with --interactive;
- one figure for each example of a plot command in subcommandtree, except COMMANDS_WITH_NO_IMAGE.
"""

import json
import os
import re
import shlex
import subprocess  # ruff:ignore[suspicious-subprocess-import]
import sys
import tempfile
import time
import typing as t
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from artistools.commands import CommandSpec
from artistools.commands import subcommandtree

if t.TYPE_CHECKING:
    from PySide6 import QtWidgets

    from artistools.commands import CommandTree

DOCS_FOLDER = Path(__file__).resolve().parent
OUTPUT_FOLDER = DOCS_FOLDER / "examples"
TESTDATA_FOLDER = (DOCS_FOLDER.parent / "tests" / "data").resolve()

# a page gives a command in a sh block, then the figure or the text output of that command in docs/examples. A long
# command has a backslash at the end of each line except the last one
PAGE_EXAMPLE_PATTERN = re.compile(
    r"```sh\n(?P<command>artistools (?:[^\n\\]|\\\n)+)\n```\n+"
    r"(?:!\[[^\]]*\]\(examples/(?P<figure>[\w.-]+\.png)\)|```\{literalinclude\} examples/(?P<text>[\w.-]+\.txt)\n)"
)

# the module of the viewer of each command with --interactive
VIEWER_MODULES = {
    "plotspectra": "artistools.spectra.interactive",
    "plotlightcurves": "artistools.lightcurve.interactive",
    "plotestimators": "artistools.estimators.interactive",
}

# plotlogfiles writes a PDF file with one page for each timestep, and a page of the site cannot show that file.
# The test models have no emission in the default features of plotlinefluxes, thus its plot shows no model data.
COMMANDS_WITH_NO_IMAGE = frozenset({"plotlinefluxes", "plotlogfiles"})

VIEWER_SIZE = (1400, 900)

# the exit status of the process of a viewer window when PySide6 or a system library of Qt is absent
NO_QT_STATUS = 3
# Qt stops the process with this text, and with no Python error, when the offscreen platform cannot load
QT_PLATFORM_ERROR = "Could not load the Qt platform plugin"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# a plot can take seconds, and no signal of the window shows that the worker thread has no more work
VIEWER_MINSECONDS = 3.0
VIEWER_MAXSECONDS = 120.0


def run_artistools(arguments: list[str]) -> str:
    """Run one command in tests/data and return its standard output."""
    return subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-m", "artistools", *arguments],
        cwd=TESTDATA_FOLDER,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        check=True,
    ).stdout


def get_command_name(arguments: list[str]) -> str:
    """Return the last word of the name of the command that the arguments start with.

    The name is the name in subcommandtree, e.g. plotspectra for the alias spec, and plotinitialabundances for
    "inputmodel plotinitialabundances".
    """
    node: CommandSpec | CommandTree = subcommandtree
    name = ""
    for word in arguments:
        if isinstance(node, CommandSpec):
            break
        child = next(
            (
                (key, value)
                for key, value in node.items()
                if word == key or (isinstance(value, CommandSpec) and word in value.aliases)
            ),
            None,
        )
        if child is None:
            break
        name, node = child

    return name


def write_page_example(command: str, figure: str | None, text: str | None, scratchfolder: Path) -> None:
    """Run one command of a page, and write its figure, the image of its window, or its text output."""
    arguments = shlex.split(command.replace("\\\n", " "))[1:]
    if figure is not None and "--interactive" in arguments:
        tokens = [argument for argument in arguments[1:] if argument != "--interactive"]
        write_viewer_window(figure, VIEWER_MODULES[get_command_name(arguments)], tokens)
    elif figure is not None:
        # a command that writes no figure must not leave the figure of an earlier run of this script
        (OUTPUT_FOLDER / figure).unlink(missing_ok=True)
        run_artistools([*arguments, "-o", str(OUTPUT_FOLDER / figure)])
    else:
        assert text is not None
        # a plot command with --print-data also makes a figure, which the page does not show
        isplot = get_command_name(arguments).startswith("plot")
        output = run_artistools([*arguments, "-o", str(scratchfolder / f"{text}.png")] if isplot else arguments)
        # the page must show no path of the computer that ran the script
        (OUTPUT_FOLDER / text).write_text(output.replace(str(TESTDATA_FOLDER), "/path/to"), encoding="utf-8")


def write_page_examples(scratchfolder: Path, pool: ThreadPoolExecutor) -> None:
    """Run each command that a page shows above an output of docs/examples, and write that output."""
    matches = [
        match
        for page in sorted(DOCS_FOLDER.glob("*.md"))
        for match in PAGE_EXAMPLE_PATTERN.finditer(page.read_text(encoding="utf-8"))
    ]
    # list() gives the exception of a command that failed
    list(
        pool.map(
            write_page_example,
            (match["command"] for match in matches),
            (match["figure"] for match in matches),
            (match["text"] for match in matches),
            (scratchfolder for _ in matches),
        )
    )


def iter_plot_commands(tree: "CommandTree", path: tuple[str, ...] = ()) -> list[tuple[str, CommandSpec]]:
    """Return (full name, spec) for each plot command of the tree whose examples give a figure for the site.

    A command with an optional package, e.g. plotviewingangles with plotly, stays out. The build then needs no
    package outside the docs group.
    """
    commands: list[tuple[str, CommandSpec]] = []
    for name, node in tree.items():
        if isinstance(node, dict):
            commands += iter_plot_commands(node, (*path, name))
        elif (
            name.startswith("plot")
            and name not in COMMANDS_WITH_NO_IMAGE
            and not node.hidden
            and node.exampletestfolder is not None
            and not node.exampleneeds
        ):
            commands.append((" ".join((*path, name)), node))

    return commands


def write_command_figure(name: str, spec: CommandSpec, exampleindex: int) -> dict[str, str | None]:
    """Make the figure of one example of a plot command, and return the entry of the example for gallery.json.

    An example can make no figure, e.g. plotestimators --listvariables. The entry then gives no file.
    """
    assert spec.exampletestfolder is not None
    arguments, description = spec.examples[exampleindex]
    figure = OUTPUT_FOLDER / "commands" / f"{name.replace(' ', '-')}-{exampleindex}.png"
    argv = [spec.exampletestfolder if word == "." else word for word in shlex.split(arguments)]
    figure.unlink(missing_ok=True)
    if "-o" not in argv:
        run_artistools([*name.split(), *argv, "-o", str(figure)])

    # an example can write a file in a different format to the name, and a page cannot show such a file
    ispng = figure.is_file() and figure.read_bytes()[:8] == PNG_SIGNATURE
    if not ispng:
        figure.unlink(missing_ok=True)

    return {
        "command": name,
        "arguments": arguments,
        "description": description,
        "figure": f"commands/{figure.name}" if ispng else None,
    }


def write_command_figures(pool: ThreadPoolExecutor) -> None:
    """Make one figure for each example of a plot command, and write the list of the figures to gallery.json."""
    (OUTPUT_FOLDER / "commands").mkdir(exist_ok=True)
    examples = [
        (name, spec, exampleindex)
        for name, spec in iter_plot_commands(subcommandtree)
        for exampleindex in range(len(spec.examples))
    ]
    gallery = list(pool.map(write_command_figure, *zip(*examples, strict=True)))

    # An example with an option that has no effect on its test model gives the figure of an earlier example. For
    # example, --plotviewingangle gives the average over all directions for a 1D model. Such a figure does not show
    # what its description says, thus the pages show only the first figure
    shownfigures: set[tuple[str | None, bytes]] = set()
    for entry in gallery:
        if entry["figure"] is None:
            continue
        figure = OUTPUT_FOLDER / entry["figure"]
        key = (entry["command"], figure.read_bytes())
        if key in shownfigures:
            figure.unlink()
            entry["figure"] = None
        shownfigures.add(key)

    (OUTPUT_FOLDER / "gallery.json").write_text(json.dumps(gallery, indent=1), encoding="utf-8")


def save_viewer_window(filename: str, modulename: str, tokens: list[str]) -> None:
    """Open the window of one viewer with no display, and save an image of it.

    The settings go to a temporary folder, thus the script reads and writes no settings of the user.
    """
    import importlib

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["ARTISTOOLS_VIEWER_IN_BUNDLE"] = "1"
    try:
        from PySide6 import QtCore

        importlib.import_module("PySide6.QtWidgets")
    except ImportError as exc:
        # PySide6 is an optional package, and Qt needs system libraries, e.g. libEGL. write_viewer_window gives a
        # note in place of the image for this status alone
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(NO_QT_STATUS)

    from artistools.viewertools.application import start_application

    with tempfile.TemporaryDirectory() as settingsfolder:
        QtCore.QSettings.setDefaultFormat(QtCore.QSettings.Format.IniFormat)
        QtCore.QSettings.setPath(QtCore.QSettings.Format.IniFormat, QtCore.QSettings.Scope.UserScope, settingsfolder)
        viewermodule = importlib.import_module(modulename)
        os.chdir(TESTDATA_FOLDER)
        app = start_application(
            viewermodule.APPLICATION_NAME, viewermodule.get_icon_curve(), viewermodule.DOCUMENT_TYPES
        )
        windows: list[QtWidgets.QMainWindow] = []
        if (message := viewermodule.open_window(tokens, windows)) is not None:
            raise RuntimeError(message)

        window = windows[0]
        window.resize(*VIEWER_SIZE)
        # the window is complete when two images of it, 1 s apart, are the same
        start = time.monotonic()
        lastimage = None
        while time.monotonic() - start < VIEWER_MAXSECONDS:
            pause = time.monotonic() + 1.0
            while time.monotonic() < pause:
                app.processEvents()
                time.sleep(0.02)
            image = window.grab().toImage()
            if image == lastimage and time.monotonic() - start > VIEWER_MINSECONDS:
                break
            lastimage = image

        if not window.grab().save(str(OUTPUT_FOLDER / filename)):
            msg = f"Qt did not write {filename}"
            raise RuntimeError(msg)


def write_missing_window_note(filename: str, reason: str) -> None:
    """Write an image that says why the build has no image of a window.

    The page of the viewers names each image, and Sphinx stops at an image that does not exist.
    """
    import matplotlib.figure as mplfig

    fig = mplfig.Figure(figsize=(8, 1.5))
    fig.text(0.5, 0.5, f"This build has no image of the window.\n{reason}", ha="center", va="center", wrap=True)
    fig.savefig(OUTPUT_FOLDER / filename, dpi=100)


def write_viewer_window(filename: str, modulename: str, tokens: list[str]) -> None:
    """Save an image of the window of one viewer, in a process of its own.

    Qt permits one application in a process, and each viewer starts its own application. A computer with no Qt gets
    a note in place of the image, because the other pages do not need the windows. Each other failure stops the
    script, e.g. arguments that the viewer refuses, thus the site does not show a note for an error in a page.
    """
    imagefile = OUTPUT_FOLDER / filename
    imagefile.unlink(missing_ok=True)
    result = subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
        [sys.executable, __file__, "--viewer", filename, modulename, *tokens],
        stderr=subprocess.PIPE,
        encoding="utf-8",
        check=False,
    )
    errorlines = result.stderr.strip().splitlines()
    if result.returncode == NO_QT_STATUS or QT_PLATFORM_ERROR in result.stderr:
        nolines = ["The window did not open."]
        reason = next((line for line in errorlines if QT_PLATFORM_ERROR in line), (errorlines or nolines)[-1])
        print(f"WARNING: no image of the window {filename}: {reason}", file=sys.stderr)
        write_missing_window_note(filename, reason)
    elif not imagefile.is_file():
        lasterrors = "\n".join(errorlines[-20:])
        msg = (
            f"The window of {modulename} {' '.join(tokens)} gave no image"
            f" (exit status {result.returncode}):\n{lasterrors}"
        )
        raise RuntimeError(msg)
    elif result.returncode != 0:
        # Qt can stop with an error when the process ends, after the window gave a correct image
        print(f"WARNING: the window {filename} has an image, and its process gave the exit status {result.returncode}")


def main() -> None:
    """Write each output file."""
    if sys.argv[1:2] == ["--viewer"]:
        save_viewer_window(sys.argv[2], sys.argv[3], sys.argv[4:])
        return

    OUTPUT_FOLDER.mkdir(exist_ok=True)
    # Each command runs in a process of its own, thus the threads only wait. On 4 cores, the commands took 48 s in
    # parallel and 148 s in sequence, and Read the Docs stops a build after 900 s.
    # The model folders must stay as they were, thus a figure that no page shows goes to a temporary folder
    with ThreadPoolExecutor(max_workers=os.process_cpu_count()) as pool, tempfile.TemporaryDirectory() as scratchfolder:
        write_page_examples(Path(scratchfolder), pool)
        write_command_figures(pool)


if __name__ == "__main__":
    main()
