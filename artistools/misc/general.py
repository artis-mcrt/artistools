"""Small generic utilities."""

import argparse
import functools
import itertools
import re
import sys
import typing as t
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

if t.TYPE_CHECKING:
    from concurrent.futures import Executor
    from types import ModuleType


def is_in_range(colname: str, minval: float | None, maxval: float | None) -> pl.Expr:
    """Return an expression that is true for a value of the column from minval to maxval. None is no limit."""
    return pl.col(colname).is_between(-np.inf if minval is None else minval, np.inf if maxval is None else maxval)


def df_filter_minmax_bracketed(
    df: pl.LazyFrame | pl.DataFrame, colname: str, minval: float | None, maxval: float | None
) -> pl.LazyFrame:
    """Filter rows by bounds and include the nearest exterior row at each bound for interpolation."""
    df = df.lazy()
    if minval is maxval is None:
        return df

    if minval is not None:
        df = df.filter(
            (pl.col(colname).min() >= minval)
            | (pl.col(colname) >= pl.col(colname).filter(pl.col(colname) <= minval).max())
        )

    if maxval is not None:
        df = df.filter(
            (pl.col(colname).max() <= maxval)
            | (pl.col(colname) <= pl.col(colname).filter(pl.col(colname) >= maxval).min())
        )

    return df


def get_bin_index_expr(value: pl.Expr, edges: Iterable[float], right_closed: bool = False) -> pl.Expr:
    """Return the index of the bin between two edges that holds each value.

    A bin holds its lower edge, or its upper edge if right_closed is true. A value below the first edge gives -1,
    and a value above the last edge gives the count of bins. A null value and a NaN value give null.
    """
    binindex = value.bin_intervals(list(edges), labels=False, right_closed=right_closed).cast(pl.Int32) - 1
    # bin_intervals puts NaN above the last edge
    return pl.when(value.is_not_nan()).then(binindex)


QUANTILE_RTOL: t.Final = 1e-12


def get_weighted_quantile_expr(value: str, weight: str, quantile: float) -> pl.Expr:
    """Return an aggregation that gives the weighted quantile of a column, e.g. 0.5 for the weighted median.

    The result is the smallest value whose cumulative weight, in the order of the values, reaches the quantile of the
    total weight. A value has an effect only if the value and its weight are not null or NaN, and the weight is above
    zero. Use the expression in group_by().agg(). A group with no value that has an effect gives null.
    """
    weights = pl.col(weight).cast(pl.Float64)
    # polars takes NaN as larger than each number, thus a NaN weight needs its own test
    isvalid = (
        pl.col(value).is_not_null()
        & pl.col(value).cast(pl.Float64).is_not_nan()
        & weights.is_not_nan()
        & (weights > 0.0)
    )
    values = pl.col(value).filter(isvalid)
    validweights = weights.filter(isvalid)
    # the sum and the cumulative sum add the weights in a different order. Thus with equal weights, a rounding error
    # can move a quantile at the upper edge of a value into the next value. The tolerance keeps the lower value
    threshold = quantile * validweights.sum() * (1.0 - QUANTILE_RTOL)
    return values.sort().filter(validweights.sort_by(values).cum_sum() >= threshold).first()


@functools.lru_cache
def savgol_coeffs(window_length: int, polyorder: int) -> npt.NDArray[np.float64]:
    """Return the Savitzky-Golay smoothing coefficients for a centred window."""
    halflen = window_length // 2
    xwindow = np.arange(-halflen, halflen + 1, dtype=np.float64)
    # the first pseudoinverse row evaluates the least-squares fitted polynomial at the window centre
    return np.asarray(np.linalg.pinv(np.vander(xwindow, polyorder + 1, increasing=True))[0], dtype=np.float64)


def moving_average_filter(ylist: npt.ArrayLike, n: int) -> npt.NDArray[np.float64]:
    """Return the moving average over n points. The edge values repeat to fill the windows at the ends.

    For an even n, the window holds n + 1 points. The two end points have the weight 1/(2n), and the other points
    have the weight 1/n. Thus the centre of the window is on a point, and the filter does not move a peak by half a
    bin. For an odd n, each of the n points has the weight 1/n.
    """
    halfwidth = n // 2
    weights = np.full(2 * halfwidth + 1, 1.0 / n)
    if n % 2 == 0:
        weights[[0, -1]] = 0.5 / n
    arr_padded = np.pad(ylist, halfwidth, mode="edge")
    return np.asarray(np.convolve(arr_padded, weights, mode="valid"), dtype=np.float64)


def savgol_filter(ylist: npt.ArrayLike, window_length: int, polyorder: int) -> npt.NDArray[np.float64]:
    """Apply Savitzky-Golay smoothing to a 1D array, fitting polynomials to the edge windows.

    Matches scipy.signal.savgol_filter with mode="interp" for an odd window_length. Unlike scipy,
    only odd windows and 1D input are accepted: an even window is centred half a sample off, which
    phase-shifts the output, and every caller here smooths a single series.
    """
    y = np.asarray(ylist, dtype=np.float64)
    if y.ndim != 1:
        msg = f"savgol_filter needs a 1D array, got {y.ndim} dimensions"
        raise ValueError(msg)
    if window_length % 2 == 0 or window_length < 3:
        msg = f"window_length {window_length} must be an odd number of at least 3"
        raise ValueError(msg)
    if not 0 <= polyorder < window_length:
        msg = f"polyorder {polyorder} must be at least zero and less than window_length {window_length}"
        raise ValueError(msg)
    if y.size < window_length:
        msg = f"window_length {window_length} exceeds the data length {y.size}"
        raise ValueError(msg)

    halflen = window_length // 2
    filtered = np.correlate(y, savgol_coeffs(window_length, polyorder), mode="same")

    # the outermost points have incomplete windows, so evaluate polynomial fits to the first and last full windows
    xedge = np.arange(window_length, dtype=np.float64)
    filtered[:halflen] = np.polynomial.Polynomial.fit(xedge, y[:window_length], polyorder)(xedge[:halflen])
    filtered[-halflen:] = np.polynomial.Polynomial.fit(xedge, y[-window_length:], polyorder)(xedge[-halflen:])

    return filtered


def gaussian_filter_wrap(data: npt.NDArray[np.floating], sigma: float) -> npt.NDArray[np.float64]:
    """Smooth a 2D array with a Gaussian kernel, wrapping at the array boundaries.

    Matches scipy.ndimage.gaussian_filter with mode="wrap" and the default truncation of four
    standard deviations, but only for a 2D array and a scalar sigma greater than zero.

    A NaN element holds no data, and so does an infinite one. The filter gives the mean of the
    elements that hold data, thus one such element does not empty its neighbourhood. An element that
    has no neighbour with data stays NaN.
    """
    out = np.asarray(data, dtype=np.float64)
    if out.ndim != 2:
        msg = f"gaussian_filter_wrap needs a 2D array, got {out.ndim} dimensions"
        raise ValueError(msg)
    if sigma <= 0.0:
        msg = f"sigma {sigma} must be greater than zero"
        raise ValueError(msg)

    radius = int(4.0 * sigma + 0.5)
    xkernel = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (xkernel / sigma) ** 2)
    kernel /= kernel.sum()

    def convolve_valid(arr: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.asarray(np.convolve(arr, kernel, mode="valid"), dtype=np.float64)

    def smooth(arr: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        for axis in (0, 1):
            padwidth = [(0, 0), (0, 0)]
            padwidth[axis] = (radius, radius)
            arr = np.apply_along_axis(convolve_valid, axis, np.pad(arr, padwidth, mode="wrap"))
        return arr

    hasdata = np.isfinite(out)
    if hasdata.all():
        return smooth(out)

    # normalise by the weight of the elements that hold data. An element with no data then takes the
    # mean of the neighbours that have data, and one such element does not empty its neighbourhood
    weight = smooth(hasdata.astype(np.float64))
    smoothed = smooth(np.where(hasdata, out, 0.0))
    return np.where(weight > 0.0, smoothed / np.where(weight > 0.0, weight, 1.0), np.nan)


def import_optional(modulename: str) -> "ModuleType":
    """Import a module of the optional dependencies, or say how to install them.

    A bare import of pyvista or pynonthermal stops with a traceback that names no fix. This raises one
    message that gives the install command.
    """
    import importlib

    packagename = modulename.partition(".")[0]
    try:
        return importlib.import_module(modulename)
    except ModuleNotFoundError as exc:
        # an installed package can fail to import one of its own dependencies. Then the install command
        # does not help, thus only a missing package gets it
        if exc.name is not None and exc.name.partition(".")[0] != packagename:
            raise

        msg = (
            f"This command needs {packagename}, which is not installed. Install the optional "
            "dependencies with: uv pip install 'artistools[extras]'"
        )
        raise ModuleNotFoundError(msg) from exc
    except ImportError as exc:
        msg = f"This command needs {packagename}, which is installed but did not import: {exc}"
        raise ImportError(msg) from exc


def get_progress_class() -> "type[t.Any]":
    """Return the rich tqdm class, with a progress-bar lock that a spawn pool can take.

    tqdm builds its shared progress-bar lock from the default multiprocessing context at the first bar.
    On Linux the default was fork before Python 3.14, thus a bar made before parallel_map gave its
    workers a fork lock in a spawn pool: "A SemLock created in a fork context is being shared with a
    process in a spawn context". Every bar comes through here, thus the lock comes from a spawn context
    from the start. This sets no default start method, because a bar alone starts no process, and that
    default belongs to the caller.
    """
    import multiprocessing as mp
    import warnings

    import tqdm
    import tqdm.rich
    from tqdm import TqdmExperimentalWarning

    warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)
    spawnlock = mp.get_context("spawn").RLock()
    tqdm.tqdm.set_lock(spawnlock)
    tqdm.rich.tqdm.set_lock(spawnlock)

    return tqdm.rich.tqdm


def call_in_child_process[*ArgTypes, ResultType](fn: Callable[[*ArgTypes], ResultType], *args: *ArgTypes) -> ResultType:
    """Return the result of fn(*args) from a child process, which gives its memory back to the system when it ends.

    The allocators of polars and of the system keep the freed memory of a large step, e.g. the conversion of many
    estimator files. A window stays open after such a step, thus a child process does the step. fn must be a function
    at the top level of a module, and each argument must be picklable. The child process imports the main script again.
    Thus a script without an `if __name__ == "__main__":` guard fails, and a call from a daemon process also fails.
    Only a window calls this function.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor  # ruff:ignore[banned-api]

    # spawn, because a fork of a process that already has polars threads is unsafe
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as executor:
        return executor.submit(fn, *args).result()


def parallel_map[IterableType, ResultType](
    fn: Callable[[IterableType], ResultType],
    *iterables: Iterable[IterableType],
    chunksize: int = 1,
    max_workers: int | None = None,
    **progresskwargs: t.Any,
) -> list[ResultType]:
    """Execute a parallel map with a progress bar, with threads on a free-threaded build and processes otherwise.

    max_workers limits the number of workers, and None gives the default of the pool. The progress bar takes the
    other keyword arguments, e.g. desc and unit.
    """
    from concurrent.futures import ProcessPoolExecutor  # ruff:ignore[banned-api]
    from concurrent.futures import ThreadPoolExecutor
    from operator import length_hint

    progressclass = get_progress_class()

    executor: Executor
    # a free-threaded build runs the threads of a pool in parallel
    if sys._is_gil_enabled():  # ruff:ignore[private-member-access]  # pyright: ignore[reportPrivateUsage]
        import multiprocessing as mp

        # the lock of the progress bar comes from a spawn context, thus the pool must live in one as
        # well. Spawn is also needed because forking a process that already has polars threads is
        # unsafe. The context applies to this pool alone, and the default of the process stays
        executor = ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp.get_context("spawn"),
            initializer=progressclass.set_lock,
            initargs=(progressclass.get_lock(),),
        )
    else:
        executor = ThreadPoolExecutor(max_workers=max_workers)

    progresskwargs.setdefault("total", min(length_hint(iterable) for iterable in iterables))
    # the progress bar counts each result in this thread. The done callbacks of tqdm 4.70 process_map count a chunk
    # as one item, and a callback after close() has no effect. Thus that progress bar stops below the total.
    with executor:
        return list(progressclass(executor.map(fn, *iterables, chunksize=chunksize), **progresskwargs))


def contiguous_runs(numbers: Sequence[int]) -> list[list[int]]:
    """Split a sorted sequence of integers into the runs that have no gap."""
    runs: list[list[int]] = []
    for number in numbers:
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])

    return runs


def format_range_list(numbers: Iterable[int]) -> str:
    """Return the text that parse_range_list reads for these numbers, e.g. "3-7,9" for [3, 4, 5, 6, 7, 9]."""
    return ",".join(
        str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}" for run in contiguous_runs(sorted(set(numbers)))
    )


def parse_float_range(text: str, description: str) -> tuple[float, float]:
    """Return the two numbers of a range such as 2.2-2.8, in the order that the text gives them.

    A hyphen also appears inside an exponent, e.g. 1e-2, and in front of a negative number. Thus only
    a hyphen that comes after a digit or after a decimal point separates the two ends of the range.
    The description names what the caller expects, and the message of an error gives that name.
    """
    try:
        first, second = (float(part) for part in re.split(r"(?<=[0-9.])-", text.strip()))
    except ValueError as exc:
        msg = f"Cannot read {text!r} as {description}"
        raise ValueError(msg) from exc

    return first, second


def parse_range(rng: str, dictvars: dict[str, int]) -> Iterable[int]:
    """Parse a string with an integer range and return a list of numbers, replacing special variables in dictvars.

    A hyphen also stands in front of a negative number, thus only a hyphen that follows a digit or a
    letter separates the two ends of the range. "-1" then names one number, which the caller refuses.
    """
    strparts = re.split(r"(?<=[0-9a-zA-Z])-", rng.strip())

    if len(strparts) not in {1, 2}:
        msg = f"Bad range: '{rng}'"
        raise ValueError(msg)

    parts = [int(i) if i not in dictvars else dictvars[i] for i in strparts]
    start: int = parts[0]
    end: int = start if len(parts) == 1 else parts[1]

    if start > end:
        # "last-1" reads as "the timestep before the last", thus a swap would select almost all the timesteps
        if any(part in dictvars for part in strparts):
            msg = f"The range '{rng}' ends before it starts. Give the two ends as numbers, e.g. 40-45"
            raise ValueError(msg)
        end, start = start, end

    return range(start, end + 1)


def parse_range_list(rngs: str, dictvars: dict[str, int] | None = None) -> list[int]:
    """Return the sorted integers in any of the comma-separated ranges of a string, e.g. "1,3-5"."""
    return sorted(set(itertools.chain.from_iterable([parse_range(rng, dictvars or {}) for rng in rngs.split(",")])))


def makelist(x: Sequence[t.Any] | str | Path | None) -> list[t.Any]:
    """If x is not a list (or is a string), make a list containing x."""
    if x is None:
        return []
    return [x] if isinstance(x, str | Path) else list(x)


def trim_or_pad(requiredlength: int, *listoflistin: t.Any) -> Sequence[Sequence[t.Any]]:
    """Make lists equal in length to requiredlength either by padding with None or truncating."""
    return [
        [*items[:requiredlength], *[None] * (requiredlength - len(items))]
        for items in (makelist(listin) for listin in listoflistin)
    ]


def flatten_list(listin: list[t.Any]) -> list[t.Any]:
    """Flatten a list of lists."""
    listout = []
    for elem in listin:
        if isinstance(elem, list):
            listout.extend(elem)
        else:
            listout.append(elem)
    return listout


def get_filterfunc(args: argparse.Namespace) -> "Callable[[npt.ArrayLike], npt.NDArray[np.float64]] | None":
    """Return the filter function that the command-line arguments select, or None.

    The function is a partial of a module function, thus pickle can send it to the server of a remote model.
    """
    filterfunc = None
    dictargs = vars(args)

    if dictargs.get("filtermovingavg", False):
        filterfunc = functools.partial(moving_average_filter, n=args.filtermovingavg)

    if dictargs.get("filtersavgol", False):
        if filterfunc is not None:
            msg = "Give only one of --filtermovingavg and --filtersavgol"
            raise ValueError(msg)

        window_length, polyorder = (int(x) for x in args.filtersavgol)
        filterfunc = functools.partial(savgol_filter, window_length=window_length, polyorder=polyorder)

        print("Applying Savitzky-Golay filter")

    return filterfunc
