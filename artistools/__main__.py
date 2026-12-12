# PYTHON_ARGCOMPLETE_OK
"""Entry point for `python -m artistools` and the artistools command."""

import argparse
import contextlib
import copy
import os
import shlex
import sys
import typing as t
from collections.abc import Sequence
from pathlib import Path
from time import monotonic

import polars as pl

if t.TYPE_CHECKING:
    from collections.abc import Callable


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level artistools argument parser."""
    from artistools.commands import addsubparsers
    from artistools.commands import CommandListFormatter
    from artistools.commands import get_epilog
    from artistools.commands import subcommandtree
    from artistools.commands import VersionAction
    from artistools.misc import SuggestingArgumentParser

    parserkwargs: dict[str, t.Any] = {
        "formatter_class": CommandListFormatter,
        "description": "Plotting and analysis tools for the ARTIS radiative transfer code.",
        "epilog": get_epilog(),
    }
    # the subclass suggests a subcommand and a flag, on Python 3.13 and 3.14 alike
    parser = SuggestingArgumentParser(**parserkwargs)
    parser.add_argument("--version", "-V", action=VersionAction, help="Show the version of artistools and exit")

    addsubparsers(parser, subcommandtree)

    return parser


# a command that runs at least this long reports its wall time
SLOW_COMMAND_SECONDS = 15.0


def run_command(func: "Callable[..., None]", args: argparse.Namespace) -> None:
    """Run the subcommand. Send its progress messages to the standard error, or with --quiet to the null device.

    A command writes its product with print_product, which alone reaches the standard output. A pipe or a
    redirect then gets the product with no progress message around it, as for ruff and uv. An error message
    also goes to the standard error, thus --quiet keeps it.
    """
    from artistools.misc import print_collected_data

    quiet = getattr(args, "quiet", False)
    starttime = monotonic()
    with contextlib.ExitStack() as stack:
        args.productstream = sys.stdout
        # a JSON or a CSV document of --print-data holds the tables of all the figures, thus output_data collects them
        collectstables = getattr(args, "print_data", False) and getattr(args, "output_format", None) in {"json", "csv"}
        args.collectedtables = [] if collectstables else None
        progressstream = stack.enter_context(Path(os.devnull).open("w", encoding="utf-8")) if quiet else sys.stderr
        stack.enter_context(contextlib.redirect_stdout(progressstream))

        func(args=args)
        if args.collectedtables:
            print_collected_data(args)

    # a reader of the output that stops early, e.g. head, makes the flush fail. The flush at the exit gives no
    # message that the dispatcher controls, thus the flush comes here
    sys.stdout.flush()

    # a long run says how long it took, thus a wait was the data and not a fault. A quick run says
    # nothing, and the line goes to the standard error beside the progress bars. --quiet takes it away,
    # because it reports the progress and not a fault. A window of --show or --interactive waits for the
    # user, thus the time of such a run is not the time of the data
    elapsed = monotonic() - starttime
    waitsforuser = getattr(args, "show", False) or getattr(args, "interactive", False)
    if elapsed >= SLOW_COMMAND_SECONDS and not quiet and not waitsforuser:
        print(f"The command took {elapsed:.1f} seconds", file=sys.stderr)


def resolve_or_explain(
    argparser: argparse.ArgumentParser, args: argparse.Namespace, argsraw: Sequence[str] | None
) -> bool:
    """Check and complete the arguments of the command, and return True when --explain printed the plan in its place."""
    from artistools.misc import print_explanation
    from artistools.misc import resolve_args

    parsedargs = copy.copy(args)
    resolve_args(argparser, args, argsraw)
    if not getattr(args, "explain", False):
        return False
    print_explanation(argparser, args, parsedargs)
    return True


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None) -> None:
    """Parse and run an artistools subcommand."""
    import argcomplete

    from artistools.commands import build_script_parser
    from artistools.commands import get_hidden_commands
    from artistools.commands import get_older_flag_spellings
    from artistools.misc import get_decompress_errors
    from artistools.misc import separate_trailing_folders

    # a per-command console script such as plotartisestimators runs this same function. The name that
    # started it selects one subcommand, and that parser holds no other command. Every entry point then
    # reads --quiet, reports a bad argument without a traceback, and tests the time arguments the same way
    scriptparser = build_script_parser(Path(sys.argv[0]).stem) if args is argsraw is None else None
    parser = scriptparser or build_parser()

    # the help hides a command such as server and each older spelling of a flag, thus tab completion does not offer it.
    # The walk of all the parsers runs only for a completion
    excluded = [*get_hidden_commands(), *get_older_flag_spellings(parser)] if "_ARGCOMPLETE" in os.environ else []
    argcomplete.autocomplete(parser, exclude=excluded)

    if args is None:
        args = parser.parse_args(separate_trailing_folders(argsraw))
        # During a call from Python code, sys.argv holds a different command. Thus a command that shows its own
        # command line, e.g. plotspectra --interactive, reads argsraw. The first word names the subcommand
        if argsraw is not None:
            args.dispatcherargsraw = list(argsraw)
        # a data file records the command that made it
        args.commandline = shlex.join([
            "artistools" if scriptparser is None else Path(sys.argv[0]).name,
            *(sys.argv[1:] if argsraw is None else argsraw),
        ])

    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return

    try:
        if (argparser := getattr(args, "argparser", None)) is not None and resolve_or_explain(argparser, args, argsraw):
            return

        run_command(func, args)
    except KeyboardInterrupt:
        if os.environ.get("ARTISTOOLS_TRACEBACK"):
            raise
        print("artistools stopped at a keyboard interrupt", file=sys.stderr)
        # the shell gives 128 plus the number of the signal SIGINT
        raise SystemExit(130) from None
    except BrokenPipeError:
        # the reader of the output stopped. Python writes the rest of the buffer at the exit, thus the output goes
        # to the null device first, and the exit gives no second error
        nullfd = os.open(os.devnull, os.O_WRONLY)
        with contextlib.suppress(OSError, ValueError):
            os.dup2(nullfd, sys.stdout.fileno())
        os.close(nullfd)
        raise SystemExit(1) from None
    # Python evaluates the tuple only for an error, thus the compression modules do not slow the start of a command
    except (
        AssertionError,
        EOFError,
        ImportError,
        OSError,
        ValueError,
        pl.exceptions.NoDataError,
        *get_decompress_errors(),
    ) as exc:
        if os.environ.get("ARTISTOOLS_TRACEBACK"):
            raise
        # each of these is a user problem, thus report it without a traceback:
        # - a bad argument;
        # - a missing, empty, incomplete, or damaged input file (polars gives NoDataError for an empty file);
        # - a read-only model folder;
        # - a server that stopped;
        # - an optional package that does not import.
        # A different error of polars is usually a fault in artistools, thus it keeps its traceback.
        # import_optional names the install command. An assert that carries no message is an internal check,
        # thus say so rather than let the user read it as a mistake of their own, and name the variable that gives
        # the full traceback
        from artistools.misc import print_error

        if detail := str(exc):
            print_error("\n".join([detail, *get_context_notes(exc)]), get_error_help(exc))
        else:
            print_error(
                f"An internal check of artistools failed ({type(exc).__name__}). This is a fault in "
                "artistools and not in your arguments. Set ARTISTOOLS_TRACEBACK=1 to get the full traceback"
            )
        raise SystemExit(1) from exc
    # a panic of polars is a BaseException, and not an Exception
    except pl.exceptions.PanicException as exc:
        istruncated = is_truncated_file_panic(exc)
        if not (istruncated or is_damaged_file_panic(exc)) or os.environ.get("ARTISTOOLS_TRACEBACK"):
            raise
        from artistools.misc import print_error

        problem = "an input file ends before the end of its data" if istruncated else "an input file has damaged data"
        print_error(
            "\n".join([problem, *get_context_notes(exc)]), TRUNCATED_FILE_HELP if istruncated else DAMAGED_FILE_HELP
        )
        raise SystemExit(1) from exc


# polars gives no name of the file, but each reader prints the name of the file before it reads it
TRUNCATED_FILE_HELP = (
    "A compressed file can be incomplete, e.g. a partial copy or the output of a run that has not finished."
    " Without --quiet, the last line that starts with 'Reading' names the file"
)
DAMAGED_FILE_HELP = (
    "A compressed file has damaged data, e.g. after a copy that failed. Without --quiet, the last line that starts"
    " with 'Reading' names the file"
)


def get_context_notes(exc: BaseException) -> list[str]:
    """Return the notes of one line of an exception, e.g. the file of a polars error or the host of a remote error.

    A note of more lines holds a traceback, e.g. the traceback of the server, which ARTISTOOLS_TRACEBACK=1 shows. The
    help line shows the notes of add_help_note, thus this list leaves them out.
    """
    from artistools.misc import HELP_NOTE_PREFIX

    return [
        note
        for note in getattr(exc, "__notes__", [])
        if isinstance(note, str) and "\n" not in note and not note.startswith(HELP_NOTE_PREFIX)
    ]


def get_error_help(exc: BaseException) -> str:
    """Return the notes of add_help_note for an error, or the help for a damaged or cut input file."""
    from artistools.misc import get_decompress_errors
    from artistools.misc import get_help_notes

    # polars gives an OSError with one of these messages for a cut .gz file and for a cut .zst file
    istruncated = isinstance(exc, EOFError) or (
        isinstance(exc, OSError) and any(text in str(exc) for text in ("unexpected end of file", "incomplete frame"))
    )
    isdamaged = isinstance(exc, get_decompress_errors()) or is_damaged_file_oserror(exc)
    filehelp = [TRUNCATED_FILE_HELP] if istruncated else [DAMAGED_FILE_HELP] if isdamaged else []
    return "\n".join([*get_help_notes(exc), *filehelp])


def is_damaged_file_oserror(exc: BaseException) -> bool:
    """Return whether an OSError comes from a compressed file with damaged data.

    polars gives an OSError for a damaged .gz or .zst file that it reads itself, and the gzip module gives a
    BadGzipFile. Such an error has no errno, and polars_error_note adds the name of the file.
    """
    import gzip

    return isinstance(exc, gzip.BadGzipFile) or (
        isinstance(exc, OSError)
        and exc.errno is None
        and any(note.startswith("while reading ") and note.endswith((".gz", ".zst")) for note in get_context_notes(exc))
    )


def is_truncated_file_panic(exc: BaseException) -> bool:
    """Return whether a panic of polars comes from a source file that ends too early.

    polars panics when the reader of a compressed source raises EOFError, e.g. for an incomplete .xz file. A
    different panic is a fault of polars, thus it keeps its traceback.
    """
    return "EOFError" in str(exc)


def is_damaged_file_panic(exc: BaseException) -> bool:
    """Return whether a panic of polars comes from a compressed source file with damaged data.

    polars panics when the reader of a compressed source raises the error of its module, e.g. LZMAError for a damaged
    .xz file. The message of the panic names the type of that error.
    """
    from artistools.misc import get_decompress_errors

    return any(f"{errortype.__module__}.{errortype.__qualname__}" in str(exc) for errortype in get_decompress_errors())


if __name__ == "__main__":
    main()
