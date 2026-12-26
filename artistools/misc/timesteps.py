"""Timestep definitions, time range selection, and deposition rates."""

import argparse
import contextlib
import math
import typing as t
import warnings
from collections.abc import Iterable
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from artistools.constants import C_cm_per_s
from artistools.misc.console import exit_with_error
from artistools.misc.console import print_warning
from artistools.misc.fileio import firstexisting
from artistools.misc.fileio import firstexisting_or_none
from artistools.misc.fileio import polars_source_open
from artistools.misc.fileio import read_wsv
from artistools.misc.general import parse_float_range
from artistools.misc.general import parse_range_list
from artistools.misc.modelinfo import get_escape_surface_radial_velocity_cmps
from artistools.misc.modelinfo import get_inputparams
from artistools.misc.modelinfo import get_model_logname
from artistools.misc.modelpaths import clear_at_reload
from artistools.misc.modelpaths import get_artis_model_folders
from artistools.misc.modelpaths import modelpath_cache
from artistools.misc.modelpaths import path_is_codecomparison
from artistools.misc.remote import on_model_host


def match_closest_time(reftime: float, searchtimes: Iterable[t.Any]) -> float:
    """Return the time in searchtimes that is closest to reftime."""

    def offset_from_reftime(time: float) -> float:
        return abs(time - reftime)

    return min((float(x) for x in searchtimes), key=offset_from_reftime)


@clear_at_reload("output")
@modelpath_cache(maxsize=16)
@on_model_host
def scan_deposition(modelpath: Path) -> pl.LazyFrame:
    """Return a polars LazyFrame containing the deposition data.

    The file is read and its times checked against the timesteps on every call, and a light curve plot asks
    for it once per model and again per escape type, so the parsed frame is cached. A LazyFrame has no
    in-place operations, so a caller cannot alter what the next one gets.
    """
    if Path(modelpath).is_file():
        depfilepath = Path(modelpath)
        modelpath = Path(modelpath).parent
    else:
        # read through firstexisting/zopen so that a compressed deposition.out is found like every other
        # ARTIS output file, instead of being reported as missing
        depfilepath = firstexisting("deposition.out", folder=modelpath, tryzipped=True, search_subfolders=False)

    ts_mids = get_timestep_times(modelpath, loc="mid")

    # read_wsv takes the column names from the header comment of the file, and keeps the names below
    # when the file has no such comment
    depdata = read_wsv(
        depfilepath,
        has_header=False,
        comment_prefix="#",
        header_from_comment=True,
        new_columns=["tmid_days", "gammadep_Lsun", "positrondep_Lsun", "total_dep_Lsun"],
    ).lazy()

    if "ts" in depdata.collect_schema().names():
        depdata = depdata.rename({"ts": "timestep"})

    if "timestep" not in depdata.collect_schema().names():
        depdata = depdata.with_row_index("timestep", offset=0)

    depdata = depdata.with_columns(timestep=pl.col("timestep").cast(pl.Int32))

    # no timesteps are given in the old format of deposition.out, so ensure that
    # the times in days match up with the times of our assumed timesteps
    t_mid_days = depdata.select("tmid_days").collect().to_series().to_numpy()
    # a file with more rows than the model has timesteps is a mismatch. The slice comparison
    # below raises a broadcast error for such a file instead of the message
    if len(t_mid_days) > len(ts_mids) or not np.allclose(t_mid_days, ts_mids[: len(t_mid_days)], rtol=0.01):
        msg = "Deposition times do not match the timesteps"
        raise ValueError(msg)

    return depdata


@on_model_host
def scan_timesteps(modelpath: Path) -> pl.LazyFrame:
    """Return a LazyFrame containing the timestep indices, starts, mids, ends, deltas."""
    modelpath = Path(modelpath)
    # virtual path to code comparison workshop models
    if path_is_codecomparison(modelpath):
        # artistools.codecomparison imports artistools.misc, thus this import runs at call time
        from artistools.codecomparison import get_timestep_times as cc_get_times

        return (
            pl
            .LazyFrame({
                "tmid_days": cc_get_times(modelpath=modelpath, loc="mid"),
                "tstart_days": cc_get_times(modelpath=modelpath, loc="start"),
                "tend_days": cc_get_times(modelpath=modelpath, loc="end"),
                "twidth_days": cc_get_times(modelpath=modelpath, loc="delta"),
            })
            .with_row_index("timestep", offset=0)
            .with_columns(pl.col("timestep").cast(pl.Int32))
        )

    # read timesteps.out if possible, compressed or not. That file permits timesteps of any length. A model folder
    # with compressed output then keeps its true timesteps, and the code makes no logarithmic grid in their place
    tsfilepath = firstexisting_or_none("timesteps.out", folder=modelpath, tryzipped=True, search_subfolders=False)
    if tsfilepath is not None:
        with polars_source_open(tsfilepath) as source:
            return (
                pl
                .scan_csv(
                    source,
                    has_header=True,
                    separator=" ",
                    glob=False,
                    # ARTIS writes a time with %g, thus 100 rows of whole days inferred an integer column
                    schema_overrides=dict.fromkeys(("tstart_days", "tmid_days", "twidth_days"), pl.Float64),
                )
                .rename(lambda column_name: column_name.removeprefix("#"))
                # the estimators give the timestep as Int32. Thus a join with them needs no cast of the keys
                .with_columns(
                    pl.col("timestep").cast(pl.Int32), tend_days=pl.col("tstart_days") + pl.col("twidth_days")
                )
            )

    # older versions of Artis always used logarithmic timesteps and didn't produce a timesteps.out file
    inputparams = get_inputparams(modelpath)
    tmin = inputparams["tmin"]
    dlogt = (math.log(inputparams["tmax"]) - math.log(tmin)) / inputparams["ntstep"]
    timesteps = range(inputparams["ntstep"])

    return (
        pl
        .LazyFrame({"timestep": list(timesteps)}, schema={"timestep": pl.Int32})
        .with_columns(
            tmid_days=tmin * pl.lit(math.e).pow((pl.col("timestep") + 0.5) * dlogt),
            tstart_days=tmin * pl.lit(math.e).pow(pl.col("timestep") * dlogt),
            tend_days=tmin * pl.lit(math.e).pow((pl.col("timestep") + 1) * dlogt),
        )
        .with_columns(twidth_days=pl.col("tend_days") - pl.col("tstart_days"))
    )


# a list holds a few thousand floats at most, and a viewer reads 4 kinds of time for each model in turn. With 16
# entries, 6 models evicted each entry before its next use, and a window read the timesteps more than 1000 times at
# each change
@clear_at_reload("output")
@modelpath_cache(maxsize=256)
def get_timestep_times(modelpath: Path, loc: t.Literal["mid", "start", "end", "delta"] = "mid") -> list[float]:
    """Return a list of the times in days of each timestep.

    Do not change the list that this function returns. The next caller gets the same object.
    """
    colname_of_loc = {"mid": "tmid_days", "start": "tstart_days", "end": "tend_days", "delta": "twidth_days"}

    if colname := colname_of_loc.get(loc):
        return scan_timesteps(modelpath).select(colname).collect().get_column(colname).to_list()

    msg = "loc must be one of 'mid', 'start', 'end', or 'delta'"
    raise ValueError(msg)


def get_timestep_of_timedays(modelpath: Path | str, timedays: str | float) -> int:
    """Return the timestep containing the given time in days."""
    if isinstance(timedays, str):
        # could be a string like '330d'
        timedays = timedays.rstrip("d")

    try:
        timedays_float = float(timedays)
    except ValueError as exc:
        msg = f"Cannot read {timedays!r} as a time in days"
        raise ValueError(msg) from exc

    arr_tstart = get_timestep_times(modelpath, loc="start")
    # to avoid roundoff errors, use the next timestep's tstart at each timestep's tend (t_width is not exact)
    # copy into a new list to avoid mutating the lru_cached list returned by get_timestep_times
    arr_tend = [*arr_tstart[1:], get_timestep_times(modelpath, loc="end")[-1]]

    for ts, (tstart, tend) in enumerate(zip(arr_tstart, arr_tend, strict=False)):
        if tstart <= timedays_float < tend:
            return ts

    # the message below says the model covers up to the last tend, thus that time must match. timesteps.out gives
    # tstart and twidth with 6 significant digits, thus their sum differs from the end time by up to 1e-5 of it
    if arr_tstart and math.isclose(timedays_float, arr_tend[-1], rel_tol=1e-5):
        return len(arr_tstart) - 1

    # 6 significant digits keep the end time in the message inside the tolerance of the test above
    msg = (
        f"No timestep of this model covers {timedays_float:g} days. It has {len(arr_tstart)} timesteps, "
        f"which cover {arr_tstart[0]:g} to {arr_tend[-1]:g} days. Give --timedays in that range, or "
        "--timestep to name one directly"
    )
    raise ValueError(msg)


def parse_timedays_range(timedays_range_str: str | float) -> tuple[float, float] | None:
    """Return the two ends of a time range like 2.2-2.8, or None when the text names a single time.

    This function reads the text as one number first, thus a hyphen in front of a negative time
    splits no range.
    """
    text = str(timedays_range_str).strip()
    with contextlib.suppress(ValueError):
        float(text)
        return None

    return parse_float_range(text, "a time in days or as a range such as 2.2-2.8")


def get_bad_timestep_message(modelpath: Path | str, timestep: int) -> str:
    """Return the message that names the timesteps of a model, for a timestep that is not one of them."""
    tstarts = get_timestep_times(modelpath, loc="start")
    tends = get_timestep_times(modelpath, loc="end")

    return (
        f"Timestep {timestep} is not in this model. It has {len(tstarts)} timesteps, 0 to "
        f"{len(tstarts) - 1}, which cover {tstarts[0]:.2f} to {tends[-1]:.2f} days. "
        '"last" names the final timestep'
    )


def parse_timestep_list(modelpath: Path | str, timestep: str | int) -> list[int]:
    """Return the timesteps that --timestep names. Reject a timestep outside the model."""
    lasttimestep = len(get_timestep_times(modelpath, loc="mid")) - 1
    timesteps = parse_range_list(str(timestep), dictvars={"last": lasttimestep})
    for selected in timesteps:
        if not 0 <= selected <= lasttimestep:
            raise ValueError(get_bad_timestep_message(modelpath, selected))
    return timesteps


def get_selected_timestep(
    modelpath: Path | str,
    timestep: str | int | None,
    timedays: str | float | None,
    *,
    defaulttimestep: str | None = None,
) -> int:
    """Return the timestep that --timestep or --timedays gives, or exit with an error.

    defaulttimestep, e.g. "last", applies when the user gives neither. It is not the default of --timestep. If it were,
    a --timedays value would always count as a second time.
    """
    if timedays is not None:
        if timestep is not None:
            exit_with_error("Specify only one of --timestep and --timedays")
        return get_timestep_of_timedays(modelpath, timedays)

    selectedtimestep = get_single_timestep(timestep if timestep is not None else defaulttimestep, modelpath)
    if selectedtimestep is None:
        exit_with_error("The command has no time", "Give a time or a timestep, e.g. --timedays 250 or --timestep 30")

    return selectedtimestep


def check_time_range_is_valid(modelpath: Path, timemin: float, timemax: float, allow_invalid: bool) -> None:
    """Warn, or raise unless allow_invalid, when the times are outside the valid range of the arrival times."""
    with contextlib.suppress(FileNotFoundError):
        timesteplast, validrange_start_days, validrange_end_days = get_escaped_arrivalrange(modelpath)
        problem_messages: list[str] = []
        if validrange_start_days is validrange_end_days is None:
            problem_messages.append("The model has no valid range of the arrival times")
        if validrange_start_days is not None and timemin < validrange_start_days:
            problem_messages.append(
                f"timemin {timemin} days is before the start of the valid range at {validrange_start_days:.2f} days"
            )
        if validrange_end_days is not None and timemax > validrange_end_days:
            problem_messages.append(
                f"timemax {timemax} days is after the end of the valid range at {validrange_end_days:.2f} days"
            )

        if problem_messages and not allow_invalid:
            lastend_days = get_timestep_times(modelpath, loc="end")[timesteplast]
            if timemin > lastend_days:
                # ARTIS wrote no output after the last timestep of the model, thus --plotinvalidpart gives no plot
                problem_messages.append(
                    f"ARTIS calculated the timesteps up to {timesteplast}, which ends at"
                    f" {lastend_days:.2f} days. Thus the model has no output at this time"
                )
            else:
                problem_messages.append("To override this error and plot anyway, run with --plotinvalidpart")
            raise ValueError("\n".join(problem_messages))

        for message in problem_messages:
            print_warning(message)


def get_single_timestep(timestep: str | int | None, modelpath: Path | str) -> int | None:
    """Return the one timestep that --timestep names, or None when it names none.

    Every command reads the same grammar, thus "40" and "last" work on each one. A command that plots
    one timestep cannot take a range, thus a range earns a message that says so.
    """
    if timestep is None:
        return None

    lasttimestep = len(get_timestep_times(modelpath, loc="mid")) - 1
    timesteps = parse_range_list(str(timestep), dictvars={"last": lasttimestep})
    if len(timesteps) > 1:
        msg = (
            f"--timestep '{timestep}' names {len(timesteps)} timesteps, and this command plots one. "
            "Give one timestep, e.g. --ts 40 or --ts last"
        )
        raise ValueError(msg)

    if not 0 <= timesteps[0] <= lasttimestep:
        raise ValueError(get_bad_timestep_message(modelpath, timesteps[0]))

    return timesteps[0]


def get_day_range_overlap_days(modelpath: Path, dayrange: tuple[float, float]) -> float:
    """Return the length of the part of the range in days that the timesteps of the model cover, below 0 for none."""
    return min(dayrange[1], get_timestep_times(modelpath, loc="end")[-1]) - max(
        dayrange[0], get_timestep_times(modelpath, loc="start")[0]
    )


def apply_time_range_args(
    args: argparse.Namespace, modelpaths: Sequence[Path | str], clamp_to_timesteps: bool = True
) -> None:
    """Narrow the plotted time range from --timestep or from a --timedays range.

    --timemin and --timemax give the range directly. A single --timedays value names one time for
    --brightnessattime, thus only a value that holds a range takes part here.
    """
    dayrange = parse_timedays_range(args.timedays) if args.timedays is not None else None
    if args.timestep is dayrange is None:
        return

    # only a timestep needs the times of a model. A reference light curve holds no such data, thus a
    # command that plots reference data alone still takes a range in days
    # a path can name a light curve file of a model, and get_time_range reads the model folder. A folder
    # without input.txt is not a model folder, e.g. reference data named .out, and the plot code skips it with a warning
    artispaths = get_artis_model_folders(modelpaths)
    if not artispaths:
        if dayrange is None:
            msg = "--timestep names a timestep of an ARTIS model, and no model path gives one. Give --timedays"
            raise ValueError(msg)
        rangemin, rangemax = dayrange
    else:
        # the plot skips a model that does not cover a range in days. Each other model clamps the range to its own
        # timesteps, and the axis spans the clamped ranges of all these models
        validranges = []
        if args.timestep is None and dayrange is not None:
            for path in artispaths:
                if get_day_range_overlap_days(path, dayrange) < 0.0:
                    continue
                try:
                    _, _, pathmin, pathmax = get_time_range(
                        path, timedays_range_str=args.timedays, clamp_to_timesteps=clamp_to_timesteps
                    )
                except ValueError:
                    continue
                validranges.append((pathmin, pathmax))
        if validranges:
            rangemin = min(pathmin for pathmin, _ in validranges)
            rangemax = max(pathmax for _, pathmax in validranges)
        else:
            # no model gives the range, thus the error of the first model tells the user why
            _, _, rangemin, rangemax = get_time_range(
                artispaths[0],
                timestep_range_str=args.timestep,
                timedays_range_str=args.timedays,
                clamp_to_timesteps=clamp_to_timesteps,
            )

        # the plot holds one time axis, thus one range in days must serve every model. A timestep
        # names different days on a different timestep grid. The days of the first model would
        # then show another timestep of the second model, and no message would say so
        if args.timestep is not None:
            for otherpath in artispaths[1:]:
                _, _, othermin, othermax = get_time_range(otherpath, timestep_range_str=args.timestep)
                # timesteps.out gives each time with 6 significant digits, and the fallback of input.txt gives
                # more, thus one grid from the two sources differs by up to 5e-6 of the time
                if not (
                    math.isclose(othermin, rangemin, rel_tol=1e-5) and math.isclose(othermax, rangemax, rel_tol=1e-5)
                ):
                    exit_with_error(
                        f"Timestep {args.timestep} covers {rangemin:.2f} to {rangemax:.2f} days in "
                        f"{get_model_logname(artispaths[0])} and {othermin:.2f} to {othermax:.2f} days in "
                        f"{get_model_logname(otherpath)}, because their timestep grids differ. Give the "
                        "range in days with --timedays, which means the same for every model"
                    )

    if args.timemin is None:
        args.timemin = rangemin
    if args.timemax is None:
        args.timemax = rangemax


def get_time_range_text(
    timestepmin: int, timestepmax: int, daysmin: float, daysmax: float, *, clamped: bool = True
) -> str:
    """Return the text of a time range for a log line or a viewer, e.g. "Timesteps 58 to 62, from 303.90 to 308.90 d".

    Each time has two decimal places. A range that is not clamped to whole timesteps (--notimeclamp) reads the packets
    that arrive inside it, thus its text gives the days and the width Δt and no timestep.
    """
    if not clamped:
        return f"Packets from {daysmin:.2f} to {daysmax:.2f} d (Δt = {daysmax - daysmin:.2f} d)"
    timesteps = f"Timestep {timestepmin}" if timestepmin == timestepmax else f"Timesteps {timestepmin} to {timestepmax}"
    return f"{timesteps}, from {daysmin:.2f} to {daysmax:.2f} d"


def get_time_range(
    modelpath: Path | str,
    timestep_range_str: str | int | None = None,
    timemin: float | str | None = None,
    timemax: float | str | None = None,
    timedays_range_str: str | float | None = None,
    clamp_to_timesteps: bool = True,
) -> tuple[int, int, float, float]:
    """Return (timestepmin, timestepmax, timemin_days, timemax_days) for a range in days or in timesteps.

    A timemin at or after the end of the model, or a timemax at or before its start, gives (-1, -1, -inf, -inf) and a
    warning. A reader such as scan_spectra refuses the timestep -1, thus a caller must test for this result first.

    These selections raise a ValueError:

    - a timedays_range_str or a timestep_range_str outside the model;
    - a range that starts after its end;
    - a range that has no width.
    """
    tstarts = get_timestep_times(modelpath, loc="start")
    tmids = get_timestep_times(modelpath, loc="mid")
    tends = get_timestep_times(modelpath, loc="end")

    time_days_lower, time_days_upper = None, None

    # keep the bounds that the caller gave. The search below replaces a missing bound with a
    # sentinel (-1.0 or inf), and the function must not return a sentinel as a time
    user_timemin, user_timemax = timemin, timemax

    # a range that only touches the model holds no time of it. A plot of several models then skips this model
    if timemin is not None and float(timemin) >= tends[-1]:
        print_warning(
            f"{get_model_logname(modelpath)}: timemin {timemin} is at or after the end of the last timestep at"
            f" {tends[-1]:g} days"
        )
        return -1, -1, -math.inf, -math.inf
    if timemax is not None and float(timemax) <= tstarts[0]:
        print_warning(
            f"{get_model_logname(modelpath)}: timemax {timemax} is at or before the start of the first timestep at"
            f" {tstarts[0]:g} days"
        )
        return -1, -1, -math.inf, -math.inf

    if timestep_range_str is not None:
        # a keyword argument of the API gives an int, e.g. plot(timestep=11), and a command line gives
        # the string "11" or a range such as "10-20"
        timestep_range_str = str(timestep_range_str)
        # a silent precedence hid the argument that the user gave and did not get, thus this refuses the
        # combination. Only -timedays takes part. A caller assigns the timemin and timemax that this
        # function returns back onto its own arguments, thus a second call would see its own output.
        if timedays_range_str is not None:
            msg = "Specify only one of --timestep and --timedays"
            raise ValueError(msg)

        # parse_range_list defines the grammar of a range of numbers, thus -timestep and
        # -modelgridindex read the same text. "last" names the final timestep, so that a command
        # needs no arithmetic to ask for it
        lasttimestep = len(tmids) - 1
        selectedtimesteps = parse_range_list(timestep_range_str, dictvars={"last": lasttimestep})
        timestepmin = selectedtimesteps[0]
        timestepmax = selectedtimesteps[-1]

        # a plot reads one range of timesteps. A list such as 4,9 gave the range 4 to 9, thus the
        # plot held the timesteps between them as well
        if selectedtimesteps != list(range(timestepmin, timestepmax + 1)):
            msg = (
                f"The timestep selection {timestep_range_str} names no single range of timesteps. "
                f"Give one range, e.g. --ts {timestepmin}-{timestepmax}"
            )
            raise ValueError(msg)

        # a range that goes past the end still starts at a timestep of the model, thus only the start must be in it
        if timestepmin > lasttimestep or timestepmin < 0:
            msg = get_bad_timestep_message(modelpath, timestepmin)
            raise ValueError(msg)
    elif (timemin is not None or timemax is not None) or timedays_range_str is not None:
        if timemin is None and timemax is not None:
            timemin = -1.0
        elif timemax is None and timemin is not None:
            timemax = math.inf

        timestepmin = None
        timestepmax = None
        if timedays_range_str is not None:
            if (timedaysrange := parse_timedays_range(timedays_range_str)) is not None:
                timemin, timemax = timedaysrange
                if timemin > timemax:
                    msg = (
                        f"The time range {timedays_range_str} starts after its end, thus it selects nothing. Give "
                        f"the start of the range first, e.g. {timemax:g}-{timemin:g}"
                    )
                    raise ValueError(msg)
                if not clamp_to_timesteps:
                    time_days_lower = timemin
                    time_days_upper = timemax
            else:
                timeavg = float(timedays_range_str)
                timestepmin = get_timestep_of_timedays(modelpath, timeavg)
                timestepmax = timestepmin
                timemin = tstarts[timestepmin]
                timemax = tends[timestepmax]

        assert timemin is not None

        for timestep, tmid in enumerate(tmids):
            if tmid >= float(timemin):
                timestepmin = timestep
                break

        # without the clamp, a range can lie inside the half of the last timestep that is after its mid time
        if timestepmin is None and not clamp_to_timesteps and float(timemin) <= tends[-1]:
            timestepmin = len(tmids) - 1

        if timestepmin is None:
            msg = f"Time min {timemin} is greater than all timesteps ({tstarts[0]} to {tends[-1]})"
            raise ValueError(msg)

        if timemax is None:
            timemax = tends[-1]

        for timestep, tmid in enumerate(tmids):
            if tmid <= float(timemax):
                timestepmax = timestep

        # without the clamp, a range can lie inside the half of the first timestep that is before its mid time
        if timestepmax is None and not clamp_to_timesteps and float(timemax) >= tstarts[0]:
            timestepmax = 0

        if timestepmax is None:
            msg = f"Time max {timemax} is less than all timesteps ({tstarts[0]} to {tends[-1]})"
            raise ValueError(msg)
        if timestepmax < timestepmin:
            if clamp_to_timesteps:
                msg = f"Specified time range does not include any full timesteps. {timestepmin=} {timestepmax=}"
                raise ValueError(msg)
            timestepmax = timestepmin
    else:
        msg = (
            "No time was given. Give one with --timedays (e.g. -t 300 or -t 290-320), with --timestep "
            "(e.g. --ts 40 or --ts last), or with --timemin and --timemax"
        )
        raise ValueError(msg)

    timesteplast = len(tmids) - 1
    if timestepmax > timesteplast:
        print_warning(f"timestepmax {timestepmax} > timesteplast {timesteplast}")
        timestepmax = timesteplast

    # when the range was given as timesteps there is no requested time in days, so the timestep bounds are the only
    # times available even if the caller asked not to clamp
    if time_days_lower is None:
        time_days_lower = tstarts[timestepmin] if (clamp_to_timesteps or user_timemin is None) else float(user_timemin)

    if time_days_upper is None:
        time_days_upper = tends[timestepmax] if (clamp_to_timesteps or user_timemax is None) else float(user_timemax)

    # a caller divides by the width of the range. Without the clamp, the bounds of the user can give no width
    if time_days_upper <= time_days_lower:
        problem = "has no width" if time_days_upper == time_days_lower else "starts after its end"
        msg = (
            f"The time range {time_days_lower:g} to {time_days_upper:g} days {problem}, thus it selects nothing. "
            "Give a start before the end"
        )
        raise ValueError(msg)

    return timestepmin, timestepmax, time_days_lower, time_days_upper


def get_timestep_time(modelpath: Path | str, timestep: int) -> float:
    """Return the time in days of the midpoint of a timestep number."""
    timearray = get_timestep_times(modelpath, loc="mid")
    return timearray[timestep]


@clear_at_reload("output")
@modelpath_cache(maxsize=16)
@on_model_host
def get_escaped_arrivalrange(modelpath: Path) -> tuple[int, float | int | None, float | int | None]:
    """Return the last computed timestep, and the time range in which light of the entire model reaches the observer.

    The start and the end of the range are in days. They are None if no time has the light of the entire model.
    """
    # artistools.inputmodel imports artistools.misc, thus this import runs at call time
    from artistools.inputmodel import scan_modeldata

    _, modelmeta = scan_modeldata(modelpath, printwarningsonly=True)

    # Both ends of the valid range take the corners of the escape surface, which is the outer edge of the propagation
    # grid. The range starts when light from the origin at the first time reaches that surface
    escapevmax = get_escape_surface_radial_velocity_cmps(modelpath, modelmeta)
    validrange_start_days = get_timestep_times(modelpath, loc="start")[0] * (1 + escapevmax / C_cm_per_s)

    t_end = get_timestep_times(modelpath, loc="end")
    # find the last escape time, then subtract the longest travel time from the origin. This is the
    # correction of the observer time
    try:
        depdata = scan_deposition(modelpath=modelpath)  # use this file to find the last computed timestep
        # scan_deposition() always provides a timestep column, adding a row index if the file has no such column
        nts_last = depdata.select(pl.col("timestep").max()).collect().item()
    except (FileNotFoundError, ValueError) as exc:
        # only the energy rates need deposition.out, thus a missing file or a file of a different model stops no plot
        reason = "No deposition.out file found" if isinstance(exc, FileNotFoundError) else str(exc)
        print_warning(f"{reason}. The plot takes every timestep as complete")
        nts_last = len(t_end) - 1

    assert isinstance(nts_last, int)
    nts_last_tend = t_end[nts_last]

    # the last observer time is the escape at the end of the last computed timestep, minus the
    # longest travel time from the origin to the surface where the packets escape
    validrange_end_days: float | int = nts_last_tend * (1 - escapevmax / C_cm_per_s)

    if validrange_start_days > validrange_end_days:
        return nts_last, None, None

    return nts_last, validrange_start_days, validrange_end_days


# the names before the readers took the prefix scan_ or read_. Each alias keeps the old signature, thus a script
# of a user still runs, and it gives a DeprecationWarning that names the new function
@warnings.deprecated("get_deposition is deprecated. Use scan_deposition.")
def get_deposition(modelpath: Path | str = ".") -> pl.LazyFrame:
    """Return the result of scan_deposition, the new name of this function."""
    return scan_deposition(Path(modelpath))


@warnings.deprecated("get_timesteps is deprecated. Use scan_timesteps.")
def get_timesteps(modelpath: Path) -> pl.LazyFrame:
    """Return the result of scan_timesteps, the new name of this function."""
    return scan_timesteps(modelpath)
