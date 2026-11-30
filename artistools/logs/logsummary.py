"""Count the warnings and the errors in the logs of an ARTIS model, by kind of message.

Each MPI rank writes its own log, e.g. output_12-0.txt, and it logs the cells that it updates. The command reads the log
of each rank in each job folder. After the last timestep, tar_rm_logs.sh of ARTIS puts the logs into logfiles.tar.zst,
and the command then reads them from that archive. --ranks or --modelgridindex selects the logs of some ranks. A kind
of message is its text with each number replaced by N, thus the same warning for different cells and timesteps is one
kind. The columns ranks and cells give the number of different ranks and cells with the kind.
"""

import argparse
import typing as t
from collections.abc import Sequence
from pathlib import Path

from artistools.logs.core import get_log_rank
from artistools.logs.core import get_log_summary
from artistools.logs.core import get_logs_with_archive
from artistools.logs.core import LOG_ARCHIVE_NAME
from artistools.misc import addarg_modelgridindex
from artistools.misc import addarg_modelpath
from artistools.misc import exit_with_error
from artistools.misc import format_range_list
from artistools.misc import get_model_folder
from artistools.misc import normalize_path_list
from artistools.misc import parse_cli_args
from artistools.misc import parse_range_list
from artistools.misc import print_detail
from artistools.misc import print_product


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_modelpath(parser, positional=True, default=Path())
    parser.add_argument("-ranks", default="all", help='The MPI ranks of the logs to read, e.g. 0-3,8 or "all"')
    addarg_modelgridindex(parser, helptext="Read the logs of the ranks that update these cells, in place of --ranks")


def find_selected_logs(args: argparse.Namespace, modelpath: Path) -> tuple[list[Path], list[str]]:
    """Return the log files and the archived logs of the ranks that the arguments select.

    The function prints the number of the logs and of their ranks, and it stops with an error if it finds no log.
    """
    ranks: list[int] | None = None
    cells: list[int] | None = None
    if args.modelgridindex:
        cells = list(args.modelgridindex)
        rankstext = f"the ranks that update the cells {format_range_list(cells)} in each job folder"
        missingtext = f"no log of {rankstext}"
        hint = "Give --modelgridindex with the cells of the model"
    elif args.ranks == "all":
        rankstext = "each rank that has a log in each job folder"
        missingtext = "no log of a rank in a job folder"
        hint = "Make sure that a job folder or logfiles.tar.zst holds the output_*-*.txt files of ARTIS"
    else:
        ranks = parse_range_list(args.ranks)
        rankstext = f"the ranks {format_range_list(ranks)}"
        missingtext = f"no log of {rankstext}"
        hint = "Give --ranks with ranks that ran"

    logfiles, archivedlogs = get_logs_with_archive(modelpath, ranks, cells)
    if not logfiles and not archivedlogs:
        exit_with_error(f"{modelpath} has {missingtext}", hint)
    lognames = [logfile.name for logfile in logfiles] + archivedlogs
    rankcount = len({get_log_rank(logname) for logname in lognames})
    print_detail(
        f"Reading {len(lognames)} logs of {rankstext}. The number of different ranks is {rankcount}, which is the upper"
        " limit of the column ranks"
    )
    if archivedlogs:
        print_detail(f"{LOG_ARCHIVE_NAME} holds {len(archivedlogs)} of the logs")
    return logfiles, archivedlogs


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Count the warnings and the errors in the logs of an ARTIS model, by kind of message."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)
    # the canonical form of "host:" is "host:~", thus the path of the archive below it stays in the home folder
    modelpath = get_model_folder(normalize_path_list(args.modelpath)[0])
    logfiles, archivedlogs = find_selected_logs(args, modelpath)
    print_product(args, get_log_summary(logfiles, modelpath / LOG_ARCHIVE_NAME, archivedlogs))
