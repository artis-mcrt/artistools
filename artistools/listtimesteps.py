"""List the timesteps of an ARTIS model and the days that each one covers."""

import argparse
import typing as t
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from artistools.misc import addarg_modelpath
from artistools.misc import addarg_output_format
from artistools.misc import addarg_timedays
from artistools.misc import addarg_timestep
from artistools.misc import get_bad_timestep_message
from artistools.misc import get_model_folder
from artistools.misc import get_model_logname
from artistools.misc import get_timestep_of_timedays
from artistools.misc import get_timestep_times
from artistools.misc import parse_cli_args
from artistools.misc import parse_range_list
from artistools.misc import print_product


def get_timesteps_dataframe(modelpath: Path | str) -> pl.DataFrame:
    """Return the timesteps of a model as a dataframe, for --output-format json or csv."""
    tstarts = get_timestep_times(modelpath, loc="start")
    tends = get_timestep_times(modelpath, loc="end")
    return pl.DataFrame({
        "timestep": range(len(tstarts)),
        "start_days": tstarts,
        "mid_days": get_timestep_times(modelpath, loc="mid"),
        "end_days": tends,
        "width_days": [tend - tstart for tstart, tend in zip(tstarts, tends, strict=True)],
    })


def get_timesteps_table(modelpath: Path | str) -> str:
    """Return the timesteps of a model as a table, one row for each timestep."""
    tstarts = get_timestep_times(modelpath, loc="start")
    tmids = get_timestep_times(modelpath, loc="mid")
    tends = get_timestep_times(modelpath, loc="end")

    lines = [
        f"{get_model_logname(modelpath)}: {len(tmids)} timesteps from {tstarts[0]:.3f} to {tends[-1]:.3f} days",
        f"{'timestep':>8s} {'start_days':>11s} {'mid_days':>11s} {'end_days':>11s} {'width_days':>11s}",
    ]
    lines.extend(
        f"{timestep:8d} {tstart:11.3f} {tmid:11.3f} {tend:11.3f} {tend - tstart:11.3f}"
        for timestep, (tstart, tmid, tend) in enumerate(zip(tstarts, tmids, tends, strict=True))
    )
    lines.append(
        f"Select one with e.g. `--timestep {len(tmids) // 2}` or `--timedays {tmids[len(tmids) // 2]:.3f}`, "
        f"a range with `--timestep {len(tmids) // 4}-{len(tmids) // 2}`, and `last` names timestep {len(tmids) - 1}"
    )

    return "\n".join(lines)


def get_timestep_days(modelpath: Path | str, timestep: int) -> str:
    """Return the days that one timestep covers, e.g. "299.812 to 300.823 days"."""
    tstarts = get_timestep_times(modelpath, loc="start")
    tends = get_timestep_times(modelpath, loc="end")

    return f"{tstarts[timestep]:.3f} to {tends[timestep]:.3f} days"


def get_selected_timesteps(
    modelpath: Path | str, timedays: float | None, timestep: str | int | None
) -> list[int] | None:
    """Return the timesteps that -t or --ts selects, or None if the command selects no timestep.

    A timestep outside the model gives a ValueError.
    """
    if timedays is not None:
        return [get_timestep_of_timedays(modelpath, timedays)]
    if timestep is None:
        return None

    lasttimestep = len(get_timestep_times(modelpath, loc="mid")) - 1
    # -timestep takes a range on every command, and a caller of the API can give a number
    timesteps = parse_range_list(str(timestep), dictvars={"last": lasttimestep})
    if badtimesteps := [selected for selected in timesteps if not 0 <= selected <= lasttimestep]:
        msg = get_bad_timestep_message(modelpath, badtimesteps[0])
        raise ValueError(msg)
    return timesteps


def print_timesteps(args: argparse.Namespace, timesteps: list[int] | None) -> None:
    """Print the selected timesteps, or all the timesteps if timesteps is None, in the format of --output-format."""
    # json and csv give the values alone, thus a script reads them with no heading
    if args.output_format not in {None, "text"}:
        dftimesteps = get_timesteps_dataframe(args.modelpath)
        print_product(
            args, dftimesteps if timesteps is None else dftimesteps.filter(pl.col("timestep").is_in(timesteps))
        )
    elif timesteps is None:
        print_product(args, get_timesteps_table(args.modelpath))
    elif args.timedays is not None:
        days = get_timestep_days(args.modelpath, timesteps[0])
        print_product(args, f"{args.timedays:g} days falls in timestep {timesteps[0]}, which covers {days}")
    else:
        for timestep in timesteps:
            print_product(args, f"Timestep {timestep} covers {get_timestep_days(args.modelpath, timestep)}")


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_modelpath(parser, positional=True, default=Path())
    addarg_timedays(parser, kind="float", helptext="Name the timestep that covers this time in days")
    addarg_timestep(parser, helptext="Give the days that this timestep covers, e.g. 40 or last")
    addarg_output_format(parser)


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """List the timesteps of an ARTIS model and the days that each one covers."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)
    args.modelpath = get_model_folder(args.modelpath)
    print_timesteps(args, get_selected_timesteps(args.modelpath, args.timedays, args.timestep))
