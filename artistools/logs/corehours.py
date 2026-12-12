"""Sum the core hours of the runs of ARTIS models from the rank-0 logs of sn3d.

The last line of the log of a finished run gives its core hours. A run that stops early has no such line, thus the
command estimates its core hours from the first and the last timestamp of the log, and from the numbers of processes
and threads that the log gives. The command reads only the sn3d logs, and not the output of the job scripts.
"""

import argparse
import json
import re
import typing as t
from collections.abc import Sequence
from datetime import datetime
from itertools import starmap
from operator import itemgetter
from pathlib import Path

from artistools.logs.core import get_folder_log_ranks
from artistools.logs.core import get_unique_logfiles
from artistools.misc import addarg_modelpath
from artistools.misc import firstexisting_or_none
from artistools.misc import get_decompress_errors
from artistools.misc import get_model_folder
from artistools.misc import get_run_subfolders
from artistools.misc import normalize_path_list
from artistools.misc import on_model_host
from artistools.misc import parse_cli_args
from artistools.misc import print_product
from artistools.misc import print_warning
from artistools.misc import zopen


class RunCoreHours(t.NamedTuple):
    """The core hours of one run and the values of its log that the summary of the runs needs."""

    core_hours: float | None
    isestimate: bool
    wallclock_hours: float | None
    ntasks: int | None
    timestep_range: tuple[int, int] | None
    estimate_text: str | None
    first_line: str
    last_line: str


# the path of a rank-0 log, True for a copy of a different log, and the core hours of its run, or None
type RunOfLog = tuple[Path, bool, RunCoreHours | None]


def get_job_procs_threads(loglines: Sequence[str]) -> tuple[int, int] | None:
    """Return the number of processes and the number of threads from the lines of an sn3d log."""
    nprocs: int | None = None
    nthreads = 1
    for line in loglines:
        if "with nprocs " in line:
            nprocs = int(line.split("with nprocs ")[1].split()[0].rstrip(")"))
        elif "OpenMP parallelisation is active" in line:
            nthreads = int(line.split("(max ")[1].split(")")[0])
        elif "stdpar" in line and " CPU threads" in line:
            nthreads = int(line.split(" CPU threads")[0].split()[-1])
    return None if nprocs is None else (nprocs, nthreads)


def parse_log_time(line: str) -> datetime | None:
    """Return the timestamp of a log line, or None for a line without one."""
    try:
        return datetime.strptime(line.split(maxsplit=1)[0], "%Y-%m-%dT%H:%M:%S%z")
    except (ValueError, IndexError):
        return None


def get_log_elapsed_hours(loglines: Sequence[str]) -> float | None:
    """Return the hours between the first and the last timestamp of an sn3d log."""
    # an assertion diagnostic has no timestamp, thus the search finds the nearest line with one
    time_start = next((time for line in loglines if (time := parse_log_time(line)) is not None), None)
    time_end = next((time for line in reversed(loglines) if (time := parse_log_time(line)) is not None), None)
    if time_start is None or time_end is None:
        return None
    return (time_end.timestamp() - time_start.timestamp()) / 3600.0


def get_timestep_range(last_line: str) -> tuple[int, int] | None:
    """Return the first and the last timestep of the run from the last line of its log."""
    if "pktprop ts " not in last_line:
        return None
    # example: "... (job: pktprop ts 0 to ts 9 grid-preprop, 45.909 wallclock hours ..."
    tokens = last_line.split("pktprop ts ")[1].split()
    return (int(tokens[0]), int(tokens[3]))


def get_log_timestep_range(loglines: Sequence[str]) -> tuple[int, int] | None:
    """Return the first and the last propagated timestep from the lines of an sn3d log."""
    ts_first: int | None = None
    ts_last: int | None = None
    for line in loglines:
        # example: "2026-08-20T21:31:02Z timestep 21: start update_packets"
        if ts_first is None and ": start update_packets" in line and " timestep " in line:
            ts_first = int(line.split(" timestep ")[1].split(":")[0])
        # example: "2026-08-22T03:26:29Z timestep 63: time after update grid on all processes (...)"
        if ": time after update grid" in line and " timestep " in line:
            ts_last = int(line.split(" timestep ")[1].split(":")[0])
    if ts_first is None or ts_last is None:
        return None
    return (ts_first, ts_last)


def get_wallclock_hours(last_line: str) -> float | None:
    """Return the wallclock hours of the run from the last line of its sn3d log, or None."""
    # ARTIS before v2025.02 wrote "wallclock hours 45.90", and a later version writes "45.90 wallclock hours"
    wallclockmatch = re.search(r"(\d+(?:\.\d*)?) wallclock hours|wallclock hours (\d+(?:\.\d*)?)", last_line)
    return None if wallclockmatch is None else float(wallclockmatch.group(1) or wallclockmatch.group(2))


def get_run_core_hours(loglines: Sequence[str]) -> RunCoreHours:
    """Return the core hours of a run from the lines of its sn3d log, or an estimate for a run that stopped early."""
    last_line = loglines[-1].strip()
    core_hours: float | None = None
    wallclock_hours: float | None = None
    ntasks: int | None = None
    isestimate = False
    estimate_text: str | None = None
    log_timestep_range: tuple[int, int] | None = None
    if "CPU hours" in last_line:
        # ARTIS before v2024.04.26 wrote "(this job wallclock hours 45.90 * 960 CPUs = 44064.0 CPU hours)", and the CPUs
        # are the MPI processes. The log body also gives the threads, thus the code reads the tasks from the log body
        # first
        core_hours = float(last_line.split("CPU hours")[0].split()[-1])
        wallclock_hours = get_wallclock_hours(last_line)
        procs_threads = get_job_procs_threads(loglines)
        if procs_threads is not None:
            ntasks = procs_threads[0] * procs_threads[1]
        elif (cpusmatch := re.search(r"(\d+) CPUs", last_line)) is not None:
            ntasks = int(cpusmatch.group(1))
    elif "core hours" in last_line:
        core_hours = float(last_line.split("core hours")[0].split()[-1])
        wallclock_hours = get_wallclock_hours(last_line)
        if " processes " in last_line and " threads " in last_line:
            ntasks = int(last_line.split(" processes")[0].split()[-1]) * int(last_line.split(" threads")[0].split()[-1])
    else:
        procs_threads = get_job_procs_threads(loglines)
        elapsed_hours = get_log_elapsed_hours(loglines)
        log_timestep_range = get_log_timestep_range(loglines)
        if procs_threads is not None and elapsed_hours is not None:
            nprocs, nthreads = procs_threads
            core_hours = elapsed_hours * nprocs * nthreads
            wallclock_hours = elapsed_hours
            ntasks = nprocs * nthreads
            isestimate = True
            if log_timestep_range is not None:
                estimate_text = (
                    f"warning: sn3d did not finish. Estimated: "
                    f"(job: pktprop ts {log_timestep_range[0]} to ts {log_timestep_range[1]} grid-preprop, "
                    f"{elapsed_hours:.3f} wallclock hours * {nprocs} processes * {nthreads} threads "
                    f"= {core_hours:.3f} core hours)"
                )

    return RunCoreHours(
        core_hours=core_hours,
        isestimate=isestimate,
        wallclock_hours=wallclock_hours,
        ntasks=ntasks,
        timestep_range=get_timestep_range(last_line) or log_timestep_range,
        estimate_text=estimate_text,
        first_line=loglines[0].strip(),
        last_line=last_line,
    )


def read_run_core_hours(logfile: Path) -> RunCoreHours | None:
    """Return the core hours of the run of an sn3d log, or None for an empty log or a damaged log.

    The other runs keep their values, and the table shows the damaged log.
    """
    try:
        with zopen(logfile) as flog:
            loglines = flog.readlines()
    except (OSError, EOFError, UnicodeDecodeError, *get_decompress_errors()) as exc:
        print_warning(f"{logfile} is unreadable: {exc}")
        return None
    try:
        return get_run_core_hours(loglines) if loglines else None
    except (ValueError, IndexError) as exc:
        # e.g. the last line of a log that stopped during a write
        print_warning(f"{logfile} has a line with values that the command cannot read: {exc}")
        return None


@on_model_host
def read_model_core_hours(modelfolder: Path) -> list[RunOfLog]:
    """Return the rank-0 log of each job folder of a model, with True for a copy, and the core hours of its run.

    The model folder holds a link or a copy of the rank-0 log of its last run. get_unique_logfiles finds that copy, and
    the table shows it as a duplicate, thus a user sees that the sum counts that run one time. A folder with the logs
    of other ranks and no rank-0 log has a run with no core hours, thus it gets the path of the missing log and None.
    The host of a remote model reads the logs.
    """
    logfiles: list[Path] = []
    missinglogfiles: list[Path] = []
    for folder in get_run_subfolders(modelfolder):
        logfile = firstexisting_or_none("output_0-0.txt", folder=folder, search_subfolders=False)
        if logfile is not None:
            logfiles.append(logfile)
        elif get_folder_log_ranks(folder):
            print_warning(f"{folder} has the logs of other ranks and no rank-0 log, thus its run has no core hours")
            missinglogfiles.append(folder / "output_0-0.txt")
    uniquelogfiles = set(get_unique_logfiles(modelfolder, logfiles))
    return [
        *(
            (logfile, False, read_run_core_hours(logfile)) if logfile in uniquelogfiles else (logfile, True, None)
            for logfile in logfiles
        ),
        *((logfile, False, None) for logfile in missinglogfiles),
    ]


def format_run_lines(logfile: Path, col1width: int, iscopy: bool, run: RunCoreHours | None) -> list[str]:
    """Return the lines of the table for the log of one run."""
    logfilecolumn = f"{str(logfile) + ':':{col1width}s} "
    if iscopy:
        return [f"{logfilecolumn}\n  ignored duplicate log", ""]
    if run is None:
        return [f"{logfilecolumn}  warning: The log is missing, empty, or unreadable.", ""]
    lines: list[str] = []
    if run.core_hours is not None:
        lines.append(f"{logfilecolumn}{run.core_hours:8.1f} core-h")
        if run.isestimate and run.estimate_text is None:
            lines.append("  warning: sn3d did not finish cleanly. The value is an estimate from the log timestamps.")
    else:
        lines.append(f"{logfilecolumn}  warning: sn3d did not finish cleanly. Check the log to get the CPU time.")
    lines.extend((f"  {run.first_line}", f"  {run.last_line}"))
    if run.estimate_text is not None:
        lines.append(f"  {run.estimate_text}")
    lines.append("")
    return lines


def get_run_json(logfile: Path, iscopy: bool, run: RunCoreHours | None) -> dict[str, str | float | int | bool | None]:
    """Return the values of one log for the JSON output."""
    runjson: dict[str, str | float | int | bool | None] = {
        "logfile": str(logfile),
        "core_hours": None if run is None else run.core_hours,
        "estimate": run is not None and run.isestimate,
        "duplicate": iscopy,
    }
    if run is not None and run.timestep_range is not None:
        runjson["timestep_first"], runjson["timestep_last"] = run.timestep_range
    if run is not None and run.isestimate:
        # the estimate is the elapsed hours of the log times the number of tasks
        runjson["wallclock_hours"] = run.wallclock_hours
        runjson["tasks"] = run.ntasks
    return runjson


def get_summary_lines(
    ntasks_seen: set[int],
    ntasks: int | None,
    wallclock_hours: float | None,
    total_core_hours: float,
    has_runs_without_core_hours: bool,
) -> list[str]:
    """Return the lines of the summary after the table."""
    lines: list[str] = []
    if has_runs_without_core_hours:
        lines.append("warning: Some logs give no core hours. The CPU time omits their runs.")
    if len(ntasks_seen) > 1:
        lines.append("warning: The jobs use different task counts. The summary omits the task count.")
    if ntasks is not None:
        lines.append(f"{'Tasks:':15s} {ntasks:8d}")
    if wallclock_hours is not None:
        lines.append(f"{'Wallclock time:':15s} {wallclock_hours:12.3f}  hours")
    lines.extend((
        f"{'CPU time:':15s} {total_core_hours:12.3f}  core-h",
        f"{'CPU time:':15s} {total_core_hours / 1000:12.3f}  k core-h",
    ))
    return lines


def print_core_hours(args: argparse.Namespace, runs: Sequence[RunOfLog]) -> None:
    """Print the core hours of each run and the sums, as a table or as JSON."""
    if args.output_format != "json":
        col1width = max((len(str(logfile)) for logfile, _, _ in runs), default=0) + 1
        for logfile, iscopy, run in runs:
            print_product(args, "\n".join(format_run_lines(logfile, col1width, iscopy, run)))

    countedruns = [run for _, iscopy, run in runs if not iscopy]
    # the plain addition gives the JSON values of the ARTIS script sumcorehourslogs.py, and sum() changes the last digit
    total_core_hours = 0.0
    wallclock_hours_sum = 0.0
    for run in countedruns:
        if run is not None and run.core_hours is not None:
            total_core_hours += run.core_hours
        if run is not None and run.wallclock_hours is not None:
            wallclock_hours_sum += run.wallclock_hours
    # an empty log or a run with no time value makes the sum of the wallclock hours incomplete
    iswallclockcomplete = all(run is not None and run.wallclock_hours is not None for run in countedruns)
    wallclock_hours = wallclock_hours_sum if iswallclockcomplete and total_core_hours > 0.0 else None
    has_runs_without_core_hours = any(run is None or run.core_hours is None for run in countedruns)
    ntasks_of_runs = [None if run is None else run.ntasks for run in countedruns]
    ntasks_seen = {ntasks for ntasks in ntasks_of_runs if ntasks is not None}
    # a run with no task count can have a different count, thus each run must give the same count
    ntasks = ntasks_of_runs[0] if None not in ntasks_of_runs and len(ntasks_seen) == 1 else None
    timestep_ranges = sorted(
        run.timestep_range for run in countedruns if run is not None and run.timestep_range is not None
    )

    if args.output_format == "json":
        print_product(
            args,
            json.dumps(
                {
                    "jobs": list(starmap(get_run_json, runs)),
                    "tasks": ntasks,
                    "wallclock_hours": wallclock_hours,
                    "total_core_hours": None if has_runs_without_core_hours else total_core_hours,
                    "timestep_ranges": [list(timestep_range) for timestep_range in timestep_ranges],
                },
                indent=2,
            ),
        )
        return

    print_product(
        args,
        "\n".join(
            get_summary_lines(ntasks_seen, ntasks, wallclock_hours, total_core_hours, has_runs_without_core_hours)
        ),
    )


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_modelpath(
        parser,
        positional=True,
        multiplepaths=True,
        helptext="The model folders, or files in them. The default is the working folder",
    )
    parser.add_argument(
        "--output-format",
        choices=["text", "json"],
        default="text",
        help="The format of the results. json gives the same values as the ARTIS script sumcorehourslogs.py",
    )
    # the older spelling of "--output-format json"
    parser.add_argument("--json", dest="output_format", action="store_const", const="json", help=argparse.SUPPRESS)


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Sum the core hours of the runs of ARTIS models from the rank-0 logs of sn3d."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)
    runs = [
        run
        for modelpath in normalize_path_list(args.modelpath)
        for run in read_model_core_hours(get_model_folder(modelpath))
    ]
    print_core_hours(args, sorted(runs, key=itemgetter(0)))
