"""Make, parse, and change the command tokens of a viewer, and hold the constants that the viewers share."""

import argparse
import contextlib
import dataclasses as dc
import io
import math
import re
import shlex
import sys
import threading
import traceback
import typing as t
from itertools import pairwise
from pathlib import Path

from artistools.misc import addarg_quiet
from artistools.misc import clear_at_reload
from artistools.misc import exit_with_error
from artistools.misc import firstexisting_or_none
from artistools.misc import folder_holds_match
from artistools.misc import get_artis_model_folders
from artistools.misc import get_dirbin_definitions
from artistools.misc import get_dirbins
from artistools.misc import get_help_notes
from artistools.misc import KeepGivenPaths
from artistools.misc import LINESTYLE_ALIASES
from artistools.misc import modelpath_cache
from artistools.misc import parse_cli_args
from artistools.misc import path_is_file
from artistools.misc import positive_int_arg
from artistools.misc import print_error
from artistools.misc import separate_trailing_folders
from artistools.misc import SERIES_DEFAULT
from artistools.misc import SERIES_STYLE_KEYS
from artistools.misc import SuggestingArgumentParser
from artistools.plottools import ExponentLabelFormatter
from artistools.plottools import get_series_colors

if t.TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Generator
    from collections.abc import Mapping
    from collections.abc import Sequence

    import matplotlib.axes as mplax


# each option of the table with its values, in the order of the command
type OptionRows = tuple[tuple[str, tuple[str, ...]], ...]

# a command raises these errors for a bad argument or input file. The dispatcher of the CLI reports the same errors
USER_ERRORS: t.Final = (AssertionError, FileNotFoundError, ModuleNotFoundError, PermissionError, ValueError)

REJECTED_MESSAGE: t.Final = "The command cannot draw this plot. The terminal shows the error"

MACOS_BUNDLE_VARIABLE: t.Final = "ARTISTOOLS_VIEWER_IN_BUNDLE"

# the limits of the --figwidthscale that a viewer gives the plot to fill the plot area
MIN_FIGWIDTHSCALE: t.Final[float] = 0.3
MAX_FIGWIDTHSCALE: t.Final[float] = 4.0

# the time after the last resize of the window, before the plot takes the new shape
FIT_MILLISECONDS: t.Final[int] = 200

# a new --figwidthscale that differs by less than this part from the old one draws no new plot, and fit_canvas scales
# the figure. A new plot reads the data again, thus a small change of the window does not start one
FIT_TOLERANCE: t.Final[float] = 0.05

SLIDER_STEPS: t.Final = 1000

# the first width of the sidebar. The user can drag the handle between the plot and the sidebar
SIDEBAR_WIDTH: t.Final = 600

# Export Animation asks before it runs the command for more frames than this
MAX_ANIMATION_FRAMES: t.Final = 200

# the window shows the plot, thus the command opens no second window and no file. Copy Figure and Export Animation
# run the command for a temporary file, and --open opened each such file
WINDOW_DESTS: t.Final = frozenset({"show", "open", "interactive"})

# changes closer together than this, e.g. the steps of a slider drag, give one step of Undo
UNDO_MERGE_SECONDS: t.Final = 0.8

UNDO_LIMIT: t.Final = 200

# the first frame rate of the Play button, in frames per second
DEFAULT_PLAY_FPS: t.Final = 2.0


def get_command_tokens(
    args: argparse.Namespace, argsraw: "Sequence[str] | None", kwargs: "Mapping[str, t.Any]", *, fromdispatcher: bool
) -> list[str]:
    """Return the arguments that the user gave to the command, without the name of the command.

    The dispatcher gives the parsed arguments alone. The tokens then come from the words of a call from Python code
    (args.dispatcherargsraw, which start with the subcommand), or else from sys.argv. A script for one command, e.g.
    plotartisspectrum, takes no word for the subcommand.
    """
    if kwargs:
        exit_with_error(
            "--interactive shows the command of the plot, and a call with keyword arguments has no command",
            "Give the arguments as a list, e.g. main(argsraw=['mymodel', '--interactive'])",
        )

    if argsraw is not None:
        return list(argsraw)

    if (dispatcherargsraw := getattr(args, "dispatcherargsraw", None)) is not None:
        return list(dispatcherargsraw[1:])

    if not fromdispatcher:
        return sys.argv[1:]

    from artistools.commands import get_subcommand_of_script

    return sys.argv[1:] if get_subcommand_of_script(Path(sys.argv[0]).stem) else sys.argv[2:]


def make_parser(addargs: "Callable[[argparse.ArgumentParser], None]") -> "SuggestingArgumentParser":
    """Return the parser of a command with the arguments of addargs, and --quiet, which the dispatcher adds.

    The parser also takes the standard spelling of each flag, e.g. --timedays, as the command does.
    """
    parser = SuggestingArgumentParser()
    addargs(parser)
    addarg_quiet(parser)
    parser.add_standard_flags()
    return parser


class ViewerTokens(t.NamedTuple):
    """The arguments that the user gave to a viewer, in the parts that the viewer reads."""

    parser: "SuggestingArgumentParser"
    # the arguments as the command parses them, before the command resolves them
    args: argparse.Namespace
    # the paths of the command in their order, which gives the style and the --label of each series
    paths: list[str]
    # each option that no control of the viewer gives, which the table of the other options shows
    otheroptions: OptionRows
    helptexts: dict[str, str]


def get_path_option_flags(parser: "SuggestingArgumentParser") -> set[str]:
    """Return the first flag of each option that gives the paths of the positional argument, e.g. --modelpath."""
    actions = parser._actions  # ruff:ignore[private-member-access]
    pathdests = {action.dest for action in actions if isinstance(action, KeepGivenPaths)}
    return {action.option_strings[0] for action in actions if action.option_strings and action.dest in pathdests}


def parse_viewer_tokens(
    addargs: "Callable[[argparse.ArgumentParser], None]", tokens: "Sequence[str]", controlleddests: "Collection[str]"
) -> ViewerTokens:
    """Parse the arguments that the user gave to a viewer, and split them into the parts that the viewer reads.

    controlleddests gives the options that the controls of the viewer give, thus the other options leave them out. The
    other options also leave out WINDOW_DESTS.
    parse_cli_args puts "--" in front of the ARTIS folders at the end, thus an option that reads a list does not take
    a folder. The tokens that no option takes are the paths, e.g. the path of "--notitle mymodel".
    """
    parser = make_parser(addargs)
    optiongroups = list(iter_option_tokens(parser, standardise_flags(parser, tokens)))
    # a last --interactive hides the ARTIS folders at the end of the command. An earlier one stays, because it ends the
    # list of the option in front of it, e.g. "--modelpath A --interactive B"
    while optiongroups and (lastaction := optiongroups[-1][0]) is not None and lastaction.dest == "interactive":
        optiongroups.pop()
    usertokens = [token for _, optiontokens, _ in optiongroups for token in optiontokens]
    rows, positionaltokens = split_option_rows(parser, separate_trailing_folders(usertokens))
    actionsbyflag = get_actions_by_flag(parser)
    hiddendests = {*controlleddests, *WINDOW_DESTS}
    otheroptions = tuple(row for row in rows if actionsbyflag[row[0]].dest not in hiddendests)
    if "--" in positionaltokens:
        positionaltokens.remove("--")
    # KeepGivenPaths gives the path option priority over the positional paths in either order.
    pathflags = get_path_option_flags(parser)
    optionpaths = [path for flag, values in otheroptions if flag in pathflags for path in values]
    otheroptions = tuple(row for row in otheroptions if row[0] not in pathflags)
    paths = optionpaths or positionaltokens
    args = parse_cli_args(addargs, None, None, usertokens)
    if not paths:
        paths, otheroptions = take_back_folders(parser, args, otheroptions)
    return ViewerTokens(
        parser=parser, args=args, paths=paths, otheroptions=otheroptions, helptexts=get_helptexts(parser)
    )


def take_back_folders(
    parser: "SuggestingArgumentParser", args: argparse.Namespace, rows: OptionRows
) -> tuple[list[str], OptionRows]:
    """Return the paths that the command took back from a list option, and the rows without those paths.

    The command gives the ARTIS folders at the end of a list option back to the paths, e.g. the folder of
    "--label 'My model' mymodel -t 300". The list of the series must then hold the folders, and the row of the option
    must not hold them. A command with no such folders gives no paths and the same rows.
    """
    actions = parser._actions  # ruff:ignore[private-member-access]
    pathaction = next((action for action in actions if isinstance(action, KeepGivenPaths)), None)
    parsed = getattr(args, pathaction.dest, None) if pathaction is not None else None
    if pathaction is None or not parsed or parsed == pathaction.default:
        return [], rows
    folders = parsed if isinstance(parsed, list) else [parsed]
    convert: Callable[[str], object] = pathaction.type if callable(pathaction.type) else str
    listflags = {flag for flag, action in get_actions_by_flag(parser).items() if action.nargs in {"*", "+"}}
    count = len(folders)
    # the option keeps one value at least, because the command takes no folder from an option of folders alone
    for index, (flag, values) in enumerate(rows):
        if flag in listflags and len(values) > count and [convert(value) for value in values[-count:]] == folders:
            return list(values[-count:]), (*rows[:index], (flag, values[:-count]), *rows[index + 1 :])
    # a control of the window gives the option that took the folders, thus the rows do not hold them
    return [str(folder) for folder in folders], rows


def exit_for_other_actions(plotname: str, otheractions: "Mapping[str, bool]") -> None:
    """Stop when an argument selects an action that is not one plot. The window shows one plot only.

    otheractions gives each such argument and whether the command gives it.
    """
    if given := [name for name, isgiven in otheractions.items() if isgiven]:
        exit_with_error(
            f"--interactive shows one plot of {plotname}. A different action comes from: {', '.join(given)}",
            f"Remove {', '.join(given)}, or remove --interactive",
        )


def make_command_tokens(paths: "Sequence[str]", options: "Sequence[str]", rowtokens: "Sequence[str]") -> list[str]:
    """Return the arguments of the command with the options of the controls after the paths at the start.

    A command reads the ARTIS folders at its end as paths, also after a list option. Thus a label with the name of a
    model folder must not end the command, and the options of the controls then come last.
    """
    # The viewer can add options after the paths when it saves the figure. Use "./" to protect a path such as "-ts70".
    paths = [f"./{path}" if path.startswith("-") else path for path in paths]
    tokens = [*paths, *options, *rowtokens]
    if rowtokens and separate_trailing_folders(tokens) != tokens:
        # the default --figwidthscale changes nothing, and it ends the list if the controls give no option
        return [*paths, *rowtokens, *(options or ("--figwidthscale", "1"))]
    return tokens


def join_command(tokens: "Sequence[str]") -> str:
    """Return the tokens of a command as one line that a shell reads, e.g. for the clipboard.

    zsh replaces a word that starts with "=" with the path of a program, and shlex.quote gives such a word no quotes.
    """
    quotedtokens = [shlex.quote(token) for token in tokens]
    return " ".join(f"'{quoted}'" if quoted.startswith("=") else quoted for quoted in quotedtokens)


def fix_title_position(axis: "mplax.Axes") -> None:
    """Keep the title at the top of the frame.

    matplotlib moves the title above the offset text of the y axis. For this, it measures the y axis each time that it
    draws the plot. ExponentLabelFormatter puts the offset in the label of the axis, thus the offset text is empty and
    the title stays at the top of the frame.
    """
    if axis.get_title() and isinstance(axis.yaxis.get_major_formatter(), ExponentLabelFormatter):
        axis.set_title(axis.get_title(), y=1.0)


def get_direction_kinds(modelfolder: Path) -> list[str]:
    """Return the kinds of viewing direction of the model. A model with virtual packets has observers."""
    return ["", "bin", "phi", "theta", *(["vpkt"] if path_is_file(modelfolder / "vpkt.txt") else [])]


def get_series_model_folders(paths: "Sequence[str | Path]") -> list[Path]:
    """Return the folder of each ARTIS model of the series, or raise an error if no path names a model.

    Reload Data reads the folders again, and the user can move or delete a folder while its window is open.
    """
    if modelfolders := get_artis_model_folders(paths):
        return modelfolders
    msg = f"No path names an ARTIS model: {', '.join(str(path) for path in paths)}"
    raise FileNotFoundError(msg)


@clear_at_reload("output")
@modelpath_cache(maxsize=64)
def model_has_direction_data(
    modelfolder: Path, kind: str, resfilenames: tuple[str, ...], vpktpattern: str, *, frompackets: bool
) -> bool:
    """Return True if a model gives the plot of a direction bin of a kind, "bin" or "vpkt", with its data source.

    A direction bin comes from a file of resfilenames, e.g. spec_res.out, or from the packets files with --frompackets.
    The commands read the packets for a direction bin only with --frompackets. An observer of the virtual packets needs
    vpkt.txt and a file of vpktpattern, e.g. vspecpol_total-0.out, or the virtual packets with --frompackets. An empty
    vpktpattern gives the observers only from the virtual packets. Reload Data clears the cache.
    """
    from artistools.packets.core import get_packets_textfilename
    from artistools.packets.core import has_packets_files

    if kind == "vpkt":
        if not path_is_file(modelfolder / "vpkt.txt"):
            return False
        if vpktpattern and folder_holds_match(modelfolder, vpktpattern):
            return True
        virtualfile = firstexisting_or_none(get_packets_textfilename(0, virtual=True), folder=modelfolder)
        # the reader can keep a cache beside the text files that a model had, e.g. in a job folder
        return frompackets and (
            virtualfile is not None
            or any(
                folder_holds_match(modelfolder, pattern)
                for pattern in (
                    "vpackets/vpacketsbatch*.parquet*",
                    "vpacketsbatch*.parquet",
                    "*/vpacketsbatch*.parquet",
                )
            )
        )
    if firstexisting_or_none(list(resfilenames), folder=modelfolder, tryzipped=True) is not None:
        return True
    return frompackets and has_packets_files(modelfolder)


def get_slider_position(value: float, low: float, high: float) -> int:
    """Return the position of a continuous slider for a value in the range from low to high."""
    return round(SLIDER_STEPS * (min(max(value, low), high) - low) / max(high - low, 1e-300))


def get_slider_value(position: int, low: float, high: float) -> float:
    """Return the value of a position of a continuous slider in the range from low to high."""
    return low + (high - low) * position / SLIDER_STEPS


def get_direction_kind(args: argparse.Namespace) -> str:
    """Return the kind of viewing direction of the arguments, in the form of DirectionChoice.kind."""
    if args.plotvspecpol:
        return "vpkt"
    if not args.plotviewingangle:
        return ""
    if args.average_over_phi_angle:
        return "phi"
    return "theta" if args.average_over_theta_angle else "bin"


def get_direction_choices(modelfolder: Path, directionkind: str, *, usedegrees: bool) -> list[tuple[int, str]]:
    """Return each bin of a kind of viewing direction with its label.

    An average over the phi angle or the theta angle takes the first bin of each group, as get_dirbins gives it.
    """
    averagephi, averagetheta = directionkind == "phi", directionkind == "theta"
    labels = get_dirbin_definitions(
        modelfolder,
        get_dirbins(average_over_phi=averagephi, average_over_theta=averagetheta),
        vpkt_observers=directionkind == "vpkt",
        average_over_phi=averagephi,
        average_over_theta=averagetheta,
        usedegrees=usedegrees,
    )
    return list(labels.items())


class ThreadOutput(io.TextIOBase):
    """A standard stream that sends the text of each thread to the target of that thread.

    A worker thread draws a plot and hides its output, while the thread of the window still prints to the terminal.
    contextlib.redirect_stdout changes the stream of each thread, thus it cannot do this.
    """

    def __init__(self, stream: t.TextIO) -> None:
        """Send the text of each thread to stream, until send_output gives the thread a different target."""
        super().__init__()
        self.stream = stream
        self.local = threading.local()

    def get_target(self) -> t.TextIO:
        """Return the stream of the thread that calls this method."""
        target: t.TextIO = getattr(self.local, "target", self.stream)
        return target

    @t.override
    def write(self, text: str) -> int:
        return self.get_target().write(text)

    @t.override
    def flush(self) -> None:
        self.get_target().flush()

    @t.override
    def isatty(self) -> bool:
        return self.get_target().isatty()

    @t.override
    def fileno(self) -> int:
        return self.get_target().fileno()


@contextlib.contextmanager
def send_output(stdout: t.TextIO | None, stderr: t.TextIO) -> "Generator[None]":
    """Send the output of this thread to the streams until the block ends. A stdout of None keeps the terminal.

    A window installs ThreadOutput, and then the other threads keep their output. Without it, the streams of all the
    threads change.
    """
    if not (isinstance(sys.stdout, ThreadOutput) and isinstance(sys.stderr, ThreadOutput)):
        with contextlib.ExitStack() as stack:
            if stdout is not None:
                stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(stderr))
            yield
        return

    routes = [(stream, target) for stream, target in ((sys.stdout, stdout), (sys.stderr, stderr)) if target is not None]
    oldtargets = [getattr(stream.local, "target", None) for stream, _ in routes]
    for stream, target in routes:
        stream.local.target = target
    try:
        yield
    finally:
        for (stream, _), oldtarget in zip(routes, oldtargets, strict=True):
            if oldtarget is None:
                del stream.local.target
            else:
                stream.local.target = oldtarget


def run_command_step_with_warning(
    step: "Callable[[], str | None]", *, quiet: bool = True, echo: bool = True
) -> tuple[str | None, str]:
    """Run a step of a command, and return its message or the first line of its error, and its last warning.

    Each plot prints the same lines again, thus a quiet step discards the standard output. With echo, the terminal
    shows the whole error. A window stays open after a failed step, thus each type of error gives a message.
    """
    errors = io.StringIO()
    message: str | None
    try:
        with send_output(io.StringIO() if quiet else None, errors):
            message = step()
    except SystemExit:
        # exit_with_error and argparse print a line that starts with "error: " before they raise SystemExit
        message = get_first_line(errors.getvalue())
    except USER_ERRORS as exc:
        if echo:
            print_error(str(exc) or type(exc).__name__, "\n".join(get_help_notes(exc)))
        message = get_first_line(str(exc))
    except Exception as exc:  # ruff:ignore[catch-exception-or-base-exception]
        errors.write(traceback.format_exc())
        message = f"{type(exc).__name__}: {get_first_line(str(exc))}"
    finally:
        if echo:
            sys.stderr.write(errors.getvalue())
    return message, get_last_warning(errors.getvalue())


def run_command_step(step: "Callable[[], str | None]", *, quiet: bool = True, echo: bool = True) -> str | None:
    """Run a step of a command, and return its message or the first line of its error for the status line."""
    message, _ = run_command_step_with_warning(step, quiet=quiet, echo=echo)
    return message


def remove_colour_codes(text: str) -> str:
    """Return the text without the colour codes of a terminal.

    rich colours the text under FORCE_COLOR or TTY_COMPATIBLE also when it writes into a capture.
    """
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def get_last_warning(errors: str) -> str:
    """Return the last warning of the standard error of a step, without its prefix, or an empty text."""
    plainerrors = remove_colour_codes(errors)
    warnings = [line.strip() for line in plainerrors.splitlines() if line.strip().startswith("warning: ")]
    return warnings[-1].removeprefix("warning: ") if warnings else ""


def find_option_action(parser: argparse.ArgumentParser, argstring: str) -> tuple[argparse.Action | None, bool]:
    """Return the option that the argument names, and whether the argument also holds its value.

    argparse accepts these forms of a flag:

    - the full flag;
    - a flag with "=value";
    - a unique start of a flag;
    - a flag of one letter with its value joined, e.g. -t300.
    """
    if not argstring.startswith("-") or re.match(r"-\.?\d", argstring):
        return None, False

    optionactions = parser._option_string_actions  # ruff:ignore[private-member-access]
    name, equals, _ = argstring.partition("=")
    if name in optionactions:
        return optionactions[name], bool(equals)

    matches = {id(action): action for flag, action in optionactions.items() if flag.startswith(name)}
    if len(matches) == 1:
        return next(iter(matches.values())), bool(equals)

    if not argstring.startswith("--") and argstring[:2] in optionactions:
        return optionactions[argstring[:2]], True

    return None, False


def is_flag(argstring: str) -> bool:
    """Return True for a flag, and False for a value, e.g. a negative number or a text with a space."""
    # argparse reads a lone "-" as a value, e.g. the solid line style of --linestyle
    return (
        argstring != "-"
        and argstring.startswith("-")
        and not re.match(r"-\.?\d", argstring)
        and " " not in argstring.partition("=")[0]
    )


def split_argstrings(parser: "SuggestingArgumentParser", tokens: "Sequence[str]") -> list[str]:
    """Return the tokens with each joined flag and value apart, and each group of one-letter switches apart.

    argparse reads -qv as -q and -v. Each option has one row in the option table, thus each switch needs its own
    token. A group can end with a flag that takes a value, e.g. -qt300, and that value stays with its flag.
    """
    optionactions = parser._option_string_actions  # ruff:ignore[private-member-access]
    argstrings: list[str] = []
    for argstring in parser.split_joined_flags(tokens):
        firstaction = optionactions.get(argstring[:2])
        # each token after "--" is a positional argument, and a declared flag or a start of one is not a group
        isgroup = (
            "--" not in argstrings
            and not argstring.startswith("--")
            and len(argstring) > 2
            and firstaction is not None
            and firstaction.nargs == 0
            and not any(flag.startswith(argstring.partition("=")[0]) for flag in optionactions)
            and parser.is_switch_group(argstring)
        )
        if not isgroup:
            argstrings.append(argstring)
            continue
        for index, letter in enumerate(argstring[1:], start=2):
            argstrings.append(f"-{letter}")
            if optionactions[f"-{letter}"].nargs != 0:
                if rest := argstring[index:]:
                    argstrings.append(rest)
                break
    return argstrings


def count_option_values(action: argparse.Action, argstrings: "Sequence[str]", index: int) -> int:
    """Return the number of tokens from index that are the values of the option of this action.

    An option of nargs None or of a number takes that many tokens. An option of nargs "?" takes one value, and an
    option of nargs "*" or "+" takes each value up to the next flag.
    """
    if action.nargs is None or isinstance(action.nargs, int):
        count = 1 if action.nargs is None else action.nargs
        return min(count, len(argstrings) - index)
    maxvalues = 1 if action.nargs == "?" else len(argstrings)
    count = 0
    while count < maxvalues and index + count < len(argstrings) and not is_flag(argstrings[index + count]):
        count += 1
    return count


def standardise_flags(parser: "SuggestingArgumentParser", tokens: "Sequence[str]") -> list[str]:
    """Return the tokens with the first flag of each option in place of its other spellings, e.g. --timedays for -time.

    A user can give an older spelling, e.g. -timedays, and the code of a viewer compares each flag with the standard
    spelling. A value stays as the user gave it, and a flag of one letter with its value joined, e.g. -t300, too.
    """
    optionactions = parser._option_string_actions  # ruff:ignore[private-member-access]
    standardised: list[str] = []
    for index, argstring in enumerate(tokens):
        if argstring == "--":
            standardised.extend(tokens[index:])
            break
        name, equals, value = argstring.partition("=")
        action = optionactions.get(name) if argstring.startswith("-") else None
        standardised.append(f"{action.option_strings[0]}{equals}{value}" if action is not None else argstring)
    return standardised


def iter_option_tokens(
    parser: "SuggestingArgumentParser", tokens: "Sequence[str]"
) -> "Generator[tuple[argparse.Action | None, list[str], tuple[str, ...]]]":
    """Yield each option of the tokens with its tokens and its values, or None with a token that no option takes.

    A flag that holds its value, e.g. -t300 or --xmin=5, gives that value. The tokens after "--" come as one item.
    """
    argstrings = split_argstrings(parser, tokens)
    index = 0
    while index < len(argstrings):
        argstring = argstrings[index]
        if argstring == "--":
            yield None, argstrings[index:], ()
            return
        action, holdsvalue = find_option_action(parser, argstring)
        index += 1
        if action is None:
            yield None, [argstring], ()
        elif holdsvalue:
            _, equals, value = argstring.partition("=")
            yield action, [argstring], (value if equals else argstring[2:],)
        else:
            values = tuple(argstrings[index : index + count_option_values(action, argstrings, index)])
            yield action, [argstring, *values], values
            index += len(values)


def remove_options(parser: "SuggestingArgumentParser", tokens: "Sequence[str]", dests: "Collection[str]") -> list[str]:
    """Return the tokens without the options of these dests and without the values of those options."""
    return [
        token
        for action, optiontokens, _ in iter_option_tokens(parser, tokens)
        if action is None or action.dest not in dests
        for token in optiontokens
    ]


def get_table_actions(parser: argparse.ArgumentParser, hiddendests: "Collection[str]") -> list[argparse.Action]:
    """Return the options that the table of the window offers, which are the options that are not in hiddendests.

    hiddendests holds the options that a different control of the window sets, and the options that give a
    different action from one plot. The table also hides WINDOW_DESTS.
    """
    return [
        action
        for action in parser._actions  # ruff:ignore[private-member-access]
        if action.option_strings
        and action.help != argparse.SUPPRESS
        and action.dest not in hiddendests
        and action.dest not in WINDOW_DESTS
    ]


def get_option_kind(action: argparse.Action) -> str:
    """Return the type of control that sets the value of an option in the table of the window.

    The types are these:

    - "flag": the option takes no value;
    - "choice": one value from a list;
    - "int": one integer that has a default, thus a spin box can show it;
    - "values": a fixed number of values, each in a separate field;
    - "list": a list of values that spaces separate;
    - "text": one value, or no value for an option with nargs "?".
    """
    if action.nargs == 0:
        return "flag"
    if isinstance(action.nargs, int):
        return "values"
    if action.nargs in {"*", "+"}:
        return "list"
    if action.choices:
        return "choice"
    if (
        action.type in {int, positive_int_arg}
        and isinstance(action.default, int)
        and not isinstance(action.default, bool)
    ):
        return "int"
    return "text"


def get_default_tokens(action: argparse.Action) -> tuple[str, ...] | None:
    """Return the values of a new row of the table, or None if the option needs a value that has no default."""
    kind = get_option_kind(action)
    if kind == "flag" or action.nargs in {"?", "*"}:
        return ()
    if kind == "choice":
        choices = [str(choice) for choice in action.choices or ()]
        return (str(action.default) if str(action.default) in choices else choices[0],)
    if kind == "int":
        return (str(action.default),)
    return None


def split_option_rows(parser: "SuggestingArgumentParser", tokens: "Sequence[str]") -> tuple[OptionRows, list[str]]:
    """Return each option of the tokens with its values, and the tokens that are not part of an option.

    Each row gives the first flag of the option, thus an alias, e.g. --dx, becomes the full flag, e.g. --deltax.
    An option that keeps only the values of its last flag, e.g. --label, gets one row (see merge_repeated_rows).
    """
    rows: list[tuple[str, tuple[str, ...]]] = []
    rowactions: list[argparse.Action] = []
    othertokens: list[str] = []
    for action, optiontokens, values in iter_option_tokens(parser, tokens):
        if action is None:
            othertokens.extend(optiontokens)
        else:
            rows.append((action.option_strings[0], values))
            rowactions.append(action)
    return merge_repeated_rows(rows, rowactions), othertokens


def option_accumulates(action: argparse.Action) -> bool:
    """Return True for an option that keeps the values of each of its flags, e.g. of action="append".

    argparse gives the classes of these actions no public names, thus the test reads the names of the classes. The
    class of action="extend" is a subclass of the class of action="append".
    """
    accumulatingclassnames = {"_AppendAction", "_AppendConstAction", "_CountAction"}
    return any(actionclass.__name__ in accumulatingclassnames for actionclass in type(action).__mro__)


def merge_repeated_rows(
    rows: "Sequence[tuple[str, tuple[str, ...]]]", rowactions: "Sequence[argparse.Action]"
) -> OptionRows:
    """Return the rows with one row for each destination that keeps only the values of its last flag.

    argparse keeps the values of the last flag of such an option, e.g. --label, thus the merged row takes that flag
    and its values. It takes the place of the first row. Two flags can share one destination, e.g. --residuals and
    --residualbaselineseries, thus the merge uses the destination. An edit of one series then cannot copy the values of
    a different row. An option that accumulates its values, e.g. --obsspec, keeps each row.
    """
    lastrow_of_dest = {
        action.dest: (flag, values)
        for (flag, values), action in zip(rows, rowactions, strict=True)
        if not option_accumulates(action)
    }
    mergedrows: list[tuple[str, tuple[str, ...]]] = []
    for (flag, values), action in zip(rows, rowactions, strict=True):
        if option_accumulates(action):
            mergedrows.append((flag, values))
        elif action.dest in lastrow_of_dest:
            mergedrows.append(lastrow_of_dest.pop(action.dest))
    return tuple(mergedrows)


def get_option_tokens(flag: str, value: str) -> list[str]:
    """Return the tokens of an option with one value.

    Python 3.13 reads a value such as -1e-13 as an option, thus a value that starts with "-" joins its flag.
    """
    return [f"{flag}={value}"] if value.startswith("-") else [flag, value]


def get_text_option_tokens(options: "Mapping[str, str]") -> list[str]:
    """Return the tokens of each option that has a text. options gives the text of each flag."""
    return [token for flag, value in options.items() if value for token in get_option_tokens(flag, value)]


def get_row_values(rows: OptionRows, flag: str) -> tuple[str, ...] | None:
    """Return the values of the row of an option, or None if the rows have no such option."""
    return next((values for rowflag, values in rows if rowflag == flag), None)


def set_row_values(rows: OptionRows, changes: "Mapping[str, tuple[str, ...] | None]") -> OptionRows:
    """Return the rows with new values of some options, in their old places. None removes an option.

    A new option goes after the other rows.
    """
    present = {flag for flag, _ in rows}
    added = [(flag, values) for flag, values in changes.items() if flag not in present]
    changed = [(flag, changes.get(flag, values)) for flag, values in rows]
    return tuple((flag, values) for flag, values in (*changed, *added) if values is not None)


def set_figscale_row(rows: OptionRows, figscale: float, defaultfigscale: float) -> OptionRows:
    """Return the option rows with the --figscale of the box of the Figure section. The default gives no row."""
    change = None if math.isclose(figscale, defaultfigscale) else (format(figscale, "g"),)
    return set_row_values(rows, {"--figscale": change})


def get_option_row_tokens(rows: OptionRows) -> list[str]:
    """Return the command tokens of the rows of the option table.

    A list of line styles takes the name of each style, e.g. "dashed". Only one value can join its flag, e.g.
    --linestyle=--, and argparse reads a separate "--" as the end of the options.
    """
    tokens: list[str] = []
    for flag, optionvalues in rows:
        if len(optionvalues) == 1:
            tokens += get_option_tokens(flag, *optionvalues)
        elif flag == "--linestyle":
            tokens += [flag, *(LINESTYLE_ALIASES.get(value, value) for value in optionvalues)]
        else:
            tokens += [flag, *optionvalues]
    return tokens


# the options that give one value for each series, e.g. each spectrum, in the order of the paths of the command
SERIES_STYLE_FLAGS: t.Final = tuple(f"--{key}" for key in SERIES_STYLE_KEYS)


def get_series_value(values: "Sequence[str]", index: int) -> str | None:
    """Return the value of a series style option for the series at index, or None if the option gives none."""
    value = values[index] if index < len(values) else None
    return None if value == SERIES_DEFAULT else value


def get_series_tokens(values: "Sequence[str | None]") -> tuple[str, ...] | None:
    """Return the values of a series style option in the order of the series, or None for no option.

    A series with no value in front of a series with a value takes the token SERIES_DEFAULT.
    """
    values = list(values)
    while values and values[-1] is None:
        values.pop()
    return tuple(SERIES_DEFAULT if value is None else value for value in values) or None


# the flags that select the baseline of the residual panel, as the rows give them. With no value, the index is 0
RESIDUAL_BASELINE_FLAGS: t.Final = frozenset({"--residualbaselineseries", "-residuals", "--res", "--residuals"})


def move_series_styles(
    rows: OptionRows,
    oldpaths: "Sequence[str]",
    newpaths: "Sequence[str]",
    sourceindices: "Sequence[int | None] | None" = None,
    drawncounts: "tuple[Sequence[int], Sequence[int]] | None" = None,
) -> OptionRows:
    """Return the option rows with the value of each series style option on the same path in the new list.

    Thus a --label stays on its series when the order changes. The values of a removed series go out of the rows. The
    values after the paths stay after the new paths, because a command can add series after them, e.g. --obsspec.

    The indices of the residual options also stay on their series. drawncounts gives the count of the series that the
    command draws for each old path and for each new path. For example, each direction bin gives one series. With None,
    each path gives one series.
    """
    if sourceindices is None:
        positions: dict[str, list[int]] = {}
        for index, path in enumerate(oldpaths):
            positions.setdefault(path, []).append(index)
        # the second copy of a path stays the second copy
        sourceindices = [positions[path].pop(0) if positions.get(path) else None for path in newpaths]
    changes: dict[str, tuple[str, ...] | None] = {}
    for flag in SERIES_STYLE_FLAGS:
        if not (values := get_row_values(rows, flag)):
            continue
        newvalues = get_series_tokens([
            *(get_series_value(values, index) if index is not None else None for index in sourceindices),
            *get_values_after_paths(values, len(oldpaths)),
        ])
        if newvalues != values:
            changes[flag] = newvalues
    oldcounts, newcounts = drawncounts or ([1] * len(oldpaths), [1] * len(newpaths))
    return move_residual_indices(set_row_values(rows, changes), oldcounts, newcounts, sourceindices)


def names_residual_series(rows: OptionRows) -> bool:
    """Return True if a row selects a series of the residual panel by its index.

    Only these rows need the counts of the drawn series, which can read files on the host of a remote model.
    """
    return any(flag in RESIDUAL_BASELINE_FLAGS or flag == "--residual" for flag, _ in rows)


def get_counts_of_last_plot(viewer: t.Any, values: "PlotValues", **otherfields: t.Any) -> dict[str, int]:
    """Return the residual series count of each path in the last plot, or {} if the values are different.

    otherfields gives a common value to each field that does not change the counts, e.g. the list of the series.
    """
    if viewer.drawnvalues is None:
        return {}
    hassamecounts = dc.replace(values, **otherfields) == dc.replace(viewer.drawnvalues, **otherfields)
    return viewer.residualcounts if hassamecounts else {}


def get_residual_counts(paths: "Sequence[str]", residualstarts: "Sequence[int]") -> dict[str, int]:
    """Return the count of the residual series that the plot drew for each path, from residualstarts of draw_plot."""
    counts = [end - start for start, end in pairwise(residualstarts)]
    # the command can add paths after the paths of the list
    return dict(zip(paths, counts, strict=False))


def move_residual_indices(
    rows: OptionRows, oldcounts: "Sequence[int]", newcounts: "Sequence[int]", sourceindices: "Sequence[int | None]"
) -> OptionRows:
    """Return the option rows with the residual baseline and the residual series on the same series in the new list.

    These options give a drawn series by its index in plot order. oldcounts and newcounts give the count of the drawn
    series of each old path and of each new path. sourceindices gives the old place of each new path. The row of a
    removed baseline goes away, and the command then takes the series at index 0. A removed series goes out of
    --residual, and a list with no series left goes away. A command with --residual and no baseline row takes the
    baseline at index 0.
    """
    oldstarts = [sum(oldcounts[:place]) for place in range(len(oldcounts))]
    newstarts = [sum(newcounts[:place]) for place in range(len(newcounts))]
    newindices = {
        oldstarts[source] + offset: newstarts[place] + offset
        for place, source in enumerate(sourceindices)
        if source is not None
        for offset in range(min(oldcounts[source], newcounts[place]))
    }

    def get_new_index(word: str) -> str | None:
        """Return the new index of a series, the unchanged word for a non-index, or None for a removed series."""
        if not word.isdecimal():
            return word
        index = int(word)
        # a series after the paths, e.g. of --obsspec, stays after the paths
        newindex = index + sum(newcounts) - sum(oldcounts) if index >= sum(oldcounts) else newindices.get(index)
        return None if newindex is None else str(newindex)

    movedrows: list[tuple[str, tuple[str, ...]]] = []
    for flag, values in rows:
        if flag in RESIDUAL_BASELINE_FLAGS:
            baseline = values[0] if values else "0"
            if (newbaseline := get_new_index(baseline)) == baseline:
                movedrows.append((flag, values))
            elif newbaseline is not None:
                movedrows.append(("--residualbaselineseries", (newbaseline,)))
        elif flag == "--residual":
            moved = tuple(newword for word in values if (newword := get_new_index(word)) is not None)
            if moved or not values:
                movedrows.append((flag, moved))
        else:
            movedrows.append((flag, values))
    flags = {flag for flag, _ in rows}
    if (
        "--residual" in flags
        and not flags & RESIDUAL_BASELINE_FLAGS
        and (newbaseline := get_new_index("0"))
        and newbaseline != "0"
    ):
        movedrows.append(("--residualbaselineseries", (newbaseline,)))
    return tuple(movedrows)


def set_series_rows(
    rows: OptionRows, paths: "Sequence[str]", path: str, changes: "Mapping[str, str | None]", *, occurrence: int = 0
) -> OptionRows:
    """Return the option rows with the value of each series style option in changes for the series of one path.

    changes gives each option by its flag, e.g. --label. A value of None gives the series the default of the command,
    and the other series keep their values, also the series that the command adds after the paths, e.g. --obsspec.
    """
    selectedindex = [index for index, other in enumerate(paths) if other == path][occurrence]
    rowchanges: dict[str, tuple[str, ...] | None] = {}
    for flag, value in changes.items():
        oldvalues = get_row_values(rows, flag) or ()
        newvalues = [
            *(value if index == selectedindex else get_series_value(oldvalues, index) for index in range(len(paths))),
            *get_values_after_paths(oldvalues, len(paths)),
        ]
        rowchanges[flag] = get_series_tokens(newvalues)
    return set_row_values(rows, rowchanges)


def get_values_after_paths(values: "Sequence[str]", pathcount: int) -> list[str | None]:
    """Return the values of a series style option after the series of the paths, e.g. of --reflightcurves."""
    return [get_series_value(values, index) for index in range(pathcount, len(values))]


def get_series_style(
    rows: OptionRows, paths: "Sequence[str]", path: str, *, occurrence: int = 0
) -> dict[str, str | None]:
    """Return the value of each series style option of the series of one path, or None where it takes the default."""
    index = [index for index, other in enumerate(paths) if other == path][occurrence]
    return {flag: get_series_value(get_row_values(rows, flag) or (), index) for flag in SERIES_STYLE_FLAGS}


def get_path_colours(paths: "Sequence[str]", isreference: "Sequence[bool]", rows: OptionRows) -> list[str]:
    """Return the colour of the series of each path, as the command gives it with the --color of the rows.

    A reference series takes black and greys, and a model takes the colours of the cycle.
    """
    usercolours = get_row_values(rows, "--color") or ()
    return get_series_colors(isreference, [get_series_value(usercolours, index) for index in range(len(paths))])


def get_helptexts(parser: argparse.ArgumentParser) -> dict[str, str]:
    """Return the help text of each option by its dest. A tooltip gives it, thus the window and the CLI agree."""
    return {
        action.dest: action.help.replace("%(default)s", str(action.default)).replace("%%", "%")
        for action in parser._actions  # ruff:ignore[private-member-access]
        if action.help and action.help != argparse.SUPPRESS
    }


def get_actions_by_flag(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    """Return each option of the parser by its first flag, which is the flag of a row of the option table."""
    return {
        action.option_strings[0]: action
        for action in parser._actions  # ruff:ignore[private-member-access]
        if action.option_strings
    }


def get_first_line(errortext: str) -> str:
    """Return the line of an error for the status line of the window, without the "error: " of print_error.

    argparse prints its usage line before the error, and a warning can come before an error. Thus the function
    returns the line that starts with "error: ". If no line has that start, it returns the first line. The function
    removes the colour codes of the terminal first, because a code in front of "error: " hides that start.
    """
    lines = [line.strip() for line in remove_colour_codes(errortext).splitlines() if line.strip()]
    errorline = next((line for line in lines if line.startswith("error: ")), lines[0] if lines else None)
    return errorline.removeprefix("error: ") if errorline is not None else REJECTED_MESSAGE


def read_finite_number(text: str) -> float:
    """Return the number of a text. Raise ValueError if the number is not finite, e.g. "nan".

    float() reads "nan" and "inf", and a count of timesteps of such a width raised an error with no message.
    """
    value = float(text)
    if not math.isfinite(value):
        msg = f"{text} is not a finite number"
        raise ValueError(msg)
    return value


def get_nearest_range_start(tmids: "Sequence[float]", centre: float, width: int) -> int:
    """Return the first index of the range of width timesteps that has its centre nearest to the given time.

    The time field shows the centre of the range, thus a Return with no edit gives the same range. The centre of a
    range of an even width is near the boundary of two timesteps. Thus either timestep can hold the time.
    """

    def get_centre_offset(start: int) -> float:
        return abs((tmids[start] + tmids[start + width - 1]) / 2.0 - centre)

    return min(range(len(tmids) - width + 1), key=get_centre_offset)


def get_nearest_range(tmids: "Sequence[float]", centre: float, width: int) -> tuple[int, int]:
    """Return the first and the last position of the range of width timesteps with its centre nearest to centre.

    tmids holds the middle time of each valid timestep. The function changes a width below 1 to 1, and a width above
    the number of valid timesteps to that number.
    """
    width = min(max(width, 1), len(tmids))
    start = get_nearest_range_start(tmids, centre, width)
    return start, start + width - 1


def get_clamped_range(firstpos: int, width: int, count: int) -> tuple[int, int]:
    """Return the first and the last position of a range of width positions from firstpos, inside count positions.

    A range that goes past the last position moves back and keeps its width. Thus a wider range at the last timestep
    takes the timesteps before it.
    """
    width = min(max(width, 1), count)
    firstpos = min(max(firstpos, 0), count - width)
    return firstpos, firstpos + width - 1


def get_stepped_range(positions: tuple[int, int], step: int, count: int) -> tuple[int, int] | None:
    """Return the range of positions that is step positions later, or None if it goes outside count positions."""
    firstpos, lastpos = positions
    if firstpos + step < 0 or lastpos + step >= count:
        return None
    return firstpos + step, lastpos + step


def get_frame_ranges(positions: tuple[int, int], count: int) -> list[tuple[int, int]]:
    """Return the range of positions of each frame of an animation, with the same width as positions.

    The first frame starts at position 0, and the last frame ends at the last of count positions.
    """
    width = positions[1] - positions[0] + 1
    return [(start, start + width - 1) for start in range(count - width + 1)]


def get_resized_range(positions: tuple[int, int], step: int, count: int) -> tuple[int, int]:
    """Return the range of positions with step more positions, e.g. for the Up key and the Down key."""
    firstpos, lastpos = positions
    return get_clamped_range(firstpos, lastpos - firstpos + 1 + step, count)


def get_end_range(positions: tuple[int, int], count: int, *, last: bool) -> tuple[int, int]:
    """Return the range of positions with the same width at the first or at the last of count positions."""
    width = positions[1] - positions[0] + 1
    return get_clamped_range(count - width if last else 0, width, count)


def get_centred_range(positions: tuple[int, int], centre: int, count: int) -> tuple[int, int]:
    """Return the range of positions with the same width and its middle at a position, e.g. of the time slider."""
    width = positions[1] - positions[0] + 1
    return get_clamped_range(centre - (width - 1) // 2, width, count)


def get_slider_handle_position(positions: tuple[int, int], handle: int, position: int, steps: int) -> int:
    """Return the position of a handle of a range slider after a press or a drag at a position from 0 to steps.

    The handles of a range of two positions or more stay at least one position apart. The handles of a range of one
    position can stay together, thus a press on them does not change the range.
    """
    gap = 1 if positions[0] < positions[1] else 0
    position = min(position, positions[1] - gap) if handle == 0 else max(position, positions[0] + gap)
    return min(max(position, 0), steps)


def get_dragged_range(positions: tuple[int, int], handle: int, position: int, count: int) -> tuple[int, int]:
    """Return the range of positions after a move of one handle of a range slider to a position.

    A slider for one valid timestep has two positions, thus a handle can give a position outside the count positions.
    The function keeps the range inside them, with a width of one position at least.
    """
    firstpos, lastpos = (position, positions[1]) if handle == 0 else (positions[0], position)
    return get_clamped_range(firstpos, lastpos - firstpos + 1, count)


class PlotValues(t.Protocol):
    """The values of the controls of a viewer: a dataclass with the width and the resolution of the figure."""

    __dataclass_fields__: t.ClassVar[dict[str, "dc.Field[t.Any]"]]

    @property
    def figwidthscale(self) -> float:
        """The --figwidthscale of the values."""

    @property
    def dpi(self) -> int | None:
        """The --dpi of the values, or None for the default of the command."""


class YAxisValues(PlotValues, t.Protocol):
    """The values of a viewer with the --yscale, the --ymin, and the --ymax of one frame, e.g. of the spectra."""

    @property
    def yscale(self) -> str:
        """The --yscale of the values."""

    @property
    def ymin(self) -> str:
        """The text of --ymin, or "" for the automatic limit."""

    @property
    def ymax(self) -> str:
        """The text of --ymax, or "" for the automatic limit."""


def get_given_dpi(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int | None:
    """Return the --dpi of the arguments, or None for the default of the command."""
    return None if args.dpi == parser.get_default("dpi") else args.dpi


def get_figure_option_tokens(values: PlotValues) -> list[str]:
    """Return the tokens of the --figwidthscale and the --dpi of the values. A default gives no tokens."""
    tokens: list[str] = []
    if values.figwidthscale != 1.0:
        tokens += ["--figwidthscale", format(values.figwidthscale, "g")]
    if values.dpi is not None:
        tokens += ["--dpi", str(values.dpi)]
    return tokens


def keep_figwidthscale[ValuesT: PlotValues](restored: ValuesT, current: ValuesT) -> ValuesT:
    """Return the values that Undo restores, with the current --figwidthscale, which the window sets."""
    return dc.replace(restored, figwidthscale=current.figwidthscale)


def get_yscale_choices(parser: argparse.ArgumentParser) -> list[str]:
    """Return the choices of --yscale for a box of a viewer.

    The alias "lin" gives the same scale as "linear", thus it has no item.
    """
    return [str(choice) for choice in get_actions_by_flag(parser)["--yscale"].choices or () if choice != "lin"]


def get_fitted_figwidthscale(
    figsize: tuple[float, float], figwidthscale: float, marginwidth: float, areawidth: float, areaheight: float
) -> float:
    """Return the --figwidthscale that gives the figure the shape of the plot area.

    The frame width is proportional to --figwidthscale, and the margins and the height stay the same.
    """
    figwidth, figheight = figsize
    widthperscale = (figwidth - marginwidth) / figwidthscale
    fitted = (figheight * areawidth / areaheight - marginwidth) / widthperscale
    # 2 decimals give a short command, and a small change of the window then keeps the frames
    return round(min(max(fitted, MIN_FIGWIDTHSCALE), MAX_FIGWIDTHSCALE), 2)


def get_short_number(value: float, digits: int = 3) -> str:
    """Return a number with the significant digits for a short command, e.g. 12300 or 1.23e-05 for 3 digits."""
    return format(float(f"{value:.{digits}g}"), f".{max(digits, 10)}g")


# a limit of a selected range moves by at most this part of the width of the range when get_short_limits rounds it
SHORT_LIMITS_TOLERANCE: t.Final = 0.01


def get_short_limits(low: float, high: float, *, mindigits: int = 3) -> tuple[str, str] | None:
    """Return the two limits of a range with few significant digits, or None for a range with no width.

    Each limit takes mindigits significant digits, or more digits for a narrow range. Thus each limit
    moves by at most SHORT_LIMITS_TOLERANCE of the width.
    """
    if not low < high:
        return None
    tolerance = SHORT_LIMITS_TOLERANCE * (high - low)
    for digits in range(mindigits, 18):
        lowtext, hightext = get_short_number(low, digits), get_short_number(high, digits)
        if abs(float(lowtext) - low) <= tolerance and abs(float(hightext) - high) <= tolerance:
            return (lowtext, hightext) if float(lowtext) < float(hightext) else None
    return None
