"""Tests of the Rust extension artistools.rustext."""

import ast
import inspect
import math
import re
from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import polars.testing as pltest
import pytest

import artistools as at

modelpath = at.get_path("testdata") / "testmodel"

type ReadRankEstimators = Callable[[Path, int, int], pl.DataFrame]


def test_estimparse_drops_a_cell_that_a_cut_file_ends_inside(
    tmp_path: Path, get_cell_texts: Callable[[str], list[str]], read_rank_estimators: ReadRankEstimators
) -> None:
    """The file of a rank can end inside a cell when a job stops during the write.

    The reader of the file of a rank kept such a cell, with a zero for each value after the cut. The cache thus held
    zeros that looked like real values. The reader must give the rows of the complete cells only.
    """
    celltexts = get_cell_texts((modelpath / "estimators_0000.out").read_text(encoding="utf-8"))
    (tmp_path / "estimators_0000.out").write_text("".join(celltexts), encoding="utf-8")
    dfcomplete = read_rank_estimators(tmp_path, 0, 0)
    assert dfcomplete.height == len(celltexts) == 100

    lastcell = celltexts[-1]
    lastpopulations = lastcell.rindex("populations")
    cutcells = {
        "inside a value": lastcell[:lastpopulations] + "populations    Z=28                2: 2.6e-07  3:",
        # the last line ends with "adiabatic 5.00034e-13", and the cut leaves "5.00034e-1", which parses as a number
        "inside a mantissa": lastcell[: lastcell.rindex("e-13") + 3],
        "at the end of a line": lastcell[:lastpopulations],
        "after the cell header": lastcell[: lastcell.index("\n") + 1],
    }
    for cutname, cutcell in cutcells.items():
        (tmp_path / "estimators_0000.out").write_text("".join(celltexts[:-1]) + cutcell, encoding="utf-8")
        dfrank = read_rank_estimators(tmp_path, 0, 0)
        assert dfrank.height == 99, cutname
        pltest.assert_frame_equal(dfrank, dfcomplete.head(99).select(dfrank.columns), abs_tol=0.0)


def test_parallel_zstd_reader_gives_the_text_in_the_order_of_the_file(
    tmp_path: Path,
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    read_allranks_estimators: Callable[[Path], pl.DataFrame],
) -> None:
    """The reader of a zstd file decompresses groups of frames in parallel, and it must keep the order of the file.

    A group holds at least 4 MiB of compressed frames, thus this file has several groups. Each frame holds different
    cells. The same text in a plain file goes through the reader of a file that is not zstd.
    """
    ranktext = (modelpath / "estimators_0000.out").read_text(encoding="utf-8")
    frametexts = [
        re.sub(
            r"modelgridindex (\d+) ",
            lambda match, frameindex=frameindex: f"modelgridindex {int(match[1]) + 1000 * frameindex} ",
            ranktext,
        )
        for frameindex in range(500)
    ]
    zstdfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(zstdfile, frametexts)
    assert zstdfile.stat().st_size > 2 * 4 * 1024 * 1024
    plainfile = tmp_path / "plain" / "estimators_allranks.out"
    plainfile.parent.mkdir()
    plainfile.write_text("".join(frametexts), encoding="utf-8")

    dfzstd = read_allranks_estimators(zstdfile)
    assert dfzstd["modelgridindex"].is_sorted()
    pltest.assert_frame_equal(dfzstd, read_allranks_estimators(plainfile), check_column_order=False, abs_tol=0.0)


def test_estimparse_gives_no_row_for_a_text_with_no_complete_cell(
    tmp_path: Path, read_rank_estimators: ReadRankEstimators
) -> None:
    """A text that ends inside the first cell gives a frame with no column, as the file of all ranks does."""
    (tmp_path / "estimators_0000.out").write_text(
        "timestep 0 modelgridindex 0 TR 2000 Te 3000 W 1 TJ 2000 nne 1.0e5\n", encoding="utf-8"
    )
    dfrank = read_rank_estimators(tmp_path, 0, 0)
    assert dfrank.shape == (0, 0)


def test_estimparse_gives_the_index_columns_for_a_text_of_empty_cells(
    tmp_path: Path, read_rank_estimators: ReadRankEstimators, read_allranks_estimators: Callable[[Path], pl.DataFrame]
) -> None:
    """A text whose cells are all empty is complete, thus it gives the index columns and no row.

    Such a text gave a frame with no column, as a cut text does. The conversion then gave a warning about a cut text.
    """
    emptycells = "timestep 0 modelgridindex 0 EMPTYCELL\n\ntimestep 0 modelgridindex 1 EMPTYCELL\n\n"
    (tmp_path / "estimators_0000.out").write_text(emptycells, encoding="utf-8")
    (tmp_path / "estimators_allranks.out").write_text(emptycells, encoding="utf-8")
    dfrank = read_rank_estimators(tmp_path, 0, 0)
    dfallranks = read_allranks_estimators(tmp_path / "estimators_allranks.out")
    for dfempty in (dfrank, dfallranks):
        assert dfempty.height == 0
        assert dict(dfempty.schema) == {"timestep": pl.Int32, "modelgridindex": pl.Int32}


def test_estimparse_missing_values_within_and_across_ranks(
    tmp_path: Path, read_rank_estimators: ReadRankEstimators, read_allranks_estimators: Callable[[Path], pl.DataFrame]
) -> None:
    """Use zero for an absent species and null for a scalar that a cell omits."""
    rank0 = (
        "timestep 0 modelgridindex 0 TR 1000\n\n"
        "timestep 0 modelgridindex 5 EMPTYCELL\n\n"
        "timestep 0 modelgridindex 1 Te 2000\n"
        "populations Z=26 1: 3 Fe56: 2\n"
        "gamma_R Z=26 1: 7\n"
        "heating: gamma/gamma_dep 0.5\n\n"
        "timestep 0 modelgridindex 2 TR 0\n\n"
        "timestep 0 modelgridindex 3 Te nan\n\n"
    )
    rank1 = "timestep 0 modelgridindex 4 TR 4000\n\n"
    (tmp_path / "estimators_0000.out").write_text(rank0, encoding="utf-8")
    (tmp_path / "estimators_0001.out").write_text(rank1, encoding="utf-8")
    expected = pl.DataFrame({
        "TR": [1000.0, None, 0.0, None, 4000.0],
        "Te": [None, 2000.0, None, math.nan, None],
        "heating_gamma/gamma_dep": [None, 0.5, None, None, None],
        "nnion_Fe_I": [0.0, 3.0, 0.0, 0.0, 0.0],
        "nnelement_Fe": [0.0, 3.0, 0.0, 0.0, 0.0],
        "nniso_Fe56": [0.0, 2.0, 0.0, 0.0, 0.0],
        "gamma_R_Fe_I": [0.0, 7.0, 0.0, 0.0, 0.0],
    }).cast(pl.Float32)
    pltest.assert_frame_equal(read_rank_estimators(tmp_path, 0, 1).select(expected.columns), expected)
    allranks = tmp_path / "estimators_allranks.out"
    allranks.write_text(rank0 + rank1, encoding="utf-8")
    pltest.assert_frame_equal(read_allranks_estimators(allranks).select(expected.columns), expected)


def test_estimparse_rejects_values_after_an_empty_cell_header(
    tmp_path: Path, read_rank_estimators: ReadRankEstimators
) -> None:
    """Reject a value after EMPTYCELL before it can change the previous cell."""
    (tmp_path / "estimators_0000.out").write_text(
        "timestep 0 modelgridindex 0 Te 2000\n\ntimestep 0 modelgridindex 1 EMPTYCELL\nheating: ff 123\n\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception, match=r"estimators_0000\.out:4: the line gives a value after an EMPTYCELL header"):
        read_rank_estimators(tmp_path, 0, 0)


def test_estimparse_roman_numerals_agree_with_the_python_table(
    tmp_path: Path, read_rank_estimators: ReadRankEstimators
) -> None:
    """The ion columns of the Rust reader must have the names that get_ionstring gives.

    The Rust table ended at XVI, and the Python table ended at XX. Thus an ion stage from 17 to 20 in an estimator file
    stopped the parse of the whole file. Both tables then ended at XX, and ARTIS has no such limit.
    """
    stages = range(1, len(at.atomic.roman_numerals))
    # the bare nucleus of the heaviest element (Z = 118) has the ion stage 119
    assert stages.stop == 120
    (tmp_path / "estimators_0000.out").write_text(
        "timestep 0 modelgridindex 0 TR 2000 Te 2000 W 1 TJ 2000 nne 1.0\n"
        "populations    Z=26 " + " ".join(f"{stage}: {stage}.0" for stage in stages) + "\n\n",
        encoding="utf-8",
    )
    dfrank = read_rank_estimators(tmp_path, 0, 0)
    for stage in stages:
        assert dfrank[f"nnion_{at.get_ionstring(26, stage, sep='_')}"].item() == pytest.approx(float(stage))

    # a stage beyond both tables is an error in both
    (tmp_path / "estimators_0000.out").write_text(
        f"timestep 0 modelgridindex 0 TR 2000 Te 2000 W 1 TJ 2000 nne 1.0\npopulations    Z=26 {stages.stop}: 1.0\n\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception, match=f"no roman numeral for ion stage {stages.stop}"):
        read_rank_estimators(tmp_path, 0, 0)
    with pytest.raises(IndexError):
        at.get_ionstring(26, stages.stop)


def test_estimparse_element_symbols_agree_with_the_python_table(
    tmp_path: Path, read_rank_estimators: ReadRankEstimators
) -> None:
    atomic_numbers = range(1, len(at.atomic.get_elsymbolslist()))
    (tmp_path / "estimators_0000.out").write_text(
        "timestep 0 modelgridindex 0 TR 2000 Te 2000 W 1 TJ 2000 nne 1.0\n"
        + "".join(f"populations    Z={atomic_number} 1: {atomic_number}.0\n" for atomic_number in atomic_numbers)
        + "\n",
        encoding="utf-8",
    )
    dfrank = read_rank_estimators(tmp_path, 0, 0)
    for atomic_number in atomic_numbers:
        ioncolumn = f"nnion_{at.get_elsymbol(atomic_number)}_I"
        assert dfrank[ioncolumn].item() == pytest.approx(float(atomic_number))


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("0 91313.2 91313.2 1 91313.2", 'estimators_0000.out:2: the line starts with "0" and does not have the form'),
        ("heating: ff 1.0 bf", 'estimators_0000.out:2: the line ends after "bf", which has no value'),
        ("populations Z=26 1: 1.0 2:", 'estimators_0000.out:2: the line ends after "2:", which has no value'),
    ],
)
def test_estimparse_rejects_a_line_that_it_cannot_read_completely(
    tmp_path: Path, line: str, message: str, read_rank_estimators: ReadRankEstimators
) -> None:
    """The parser ignored a line of an unknown form, and a name with no value at the end of a line.

    The table then held no value of the line, or a zero for that name, and the parser gave no error.
    """
    (tmp_path / "estimators_0000.out").write_text(
        f"timestep 0 modelgridindex 0 TR 2000 Te 3000 W 1 TJ 2000 nne 1.0e5\n{line}\n\n", encoding="utf-8"
    )
    with pytest.raises(Exception, match=re.escape(message)):
        read_rank_estimators(tmp_path, 0, 0)


def test_sum_binned_line_opacities_gives_no_opacity_for_a_temperature_of_zero_or_below() -> None:
    """A cell with a T_exc of zero or below has no LTE populations, thus each of its sums is zero and not NaN.

    A T_exc of zero gave 0 / 0 for the ground level, and the NaN then spread through the mass-weighted mean.
    """
    from artistools.rustext import sum_binned_line_opacities

    dflevels = pl.DataFrame(
        {"ionindex": [0, 0], "g": [1.0, 3.0], "energy_ev": [0.0, 1.0]}, schema_overrides={"ionindex": pl.UInt32}
    )
    dflines = pl.DataFrame(
        {
            "lambda_angstroms_binindex": [0],
            "lower": [0],
            "upper": [1],
            "sobolev_lower": [1e-3],
            "sobolev_upper": [1e-3],
            "lambda_angstroms": [1.0],
        },
        schema_overrides={"lambda_angstroms_binindex": pl.UInt32, "lower": pl.UInt32, "upper": pl.UInt32},
    )
    dfcells = pl.DataFrame({"T_exc": [0.0, -1.0, 5000.0], "nnion_0": [1.0, 1.0, 1.0]})
    dfsums = sum_binned_line_opacities(
        dflevels, dflines, dfcells, ["nnion_0"], [("linebinned_cap1", 1.0)], 1, at.constants.K_B_ev_per_K
    )
    for column in at.lines.core.get_opacity_columns([1.0]):
        sums = dfsums[column].to_numpy()
        assert np.all(np.isfinite(sums))
        assert sums[0] == pytest.approx(0.0)
        assert sums[1] == pytest.approx(0.0)
        assert sums[2] > 0.0


def test_estimtimesteps_ignores_a_header_line_that_a_cut_file_ends_inside(
    tmp_path: Path, get_cell_texts: Callable[[str], list[str]], read_rank_estimators: ReadRankEstimators
) -> None:
    """The scan of the timesteps takes a cell header only when a newline ends its line.

    A text cut right after "timestep " raised an error, and a cut of "timestep 11" to "timestep 1" named timestep 1,
    which a restarted run then took as the repeated timestep of the restart. A complete header line still names its
    timestep, because the job wrote that timestep.
    """
    celltexts = get_cell_texts((modelpath / "estimators_0000.out").read_text(encoding="utf-8"))
    estimfile = tmp_path / "estimators_0000.out"
    estimfile.write_text("".join(celltexts), encoding="utf-8")
    alltimesteps = at.rustext.estimtimesteps(estimfile)
    assert alltimesteps == sorted(set(read_rank_estimators(tmp_path, 0, 0)["timestep"].to_list()))
    lasttimestep = int(celltexts[-1].split()[1])
    assert lasttimestep not in {int(celltext.split()[1]) for celltext in celltexts[:-1]}

    for cut in ("timestep ", "timestep 1", celltexts[-1][: celltexts[-1].index("\n")]):
        estimfile.write_text("".join(celltexts[:-1]) + cut, encoding="utf-8")
        assert at.rustext.estimtimesteps(estimfile) == [ts for ts in alltimesteps if ts != lasttimestep], cut

    estimfile.write_text("timestep 7 modelgridindex 0\n", encoding="utf-8")
    assert at.rustext.estimtimesteps(estimfile) == [7]

    # a complete header line with a bad timestep is an error, as in the parser
    estimfile.write_text("timestep x modelgridindex 0 TR 1\n\n", encoding="utf-8")
    with pytest.raises(Exception, match=r"estimators_0000\.out:1: could not parse \"x\" as an integer"):
        at.rustext.estimtimesteps(estimfile)


def test_estimator_io_errors_name_the_file_and_the_line(
    tmp_path: Path, read_rank_estimators: ReadRankEstimators, read_allranks_estimators: Callable[[Path], pl.DataFrame]
) -> None:
    """An I/O error, e.g. a byte that is not UTF-8, names the file and the line.

    pyo3-polars gives Python only the text of the io::Error, thus the error named no file. A batch has many ranks.
    """
    estimfile = tmp_path / "estimators_0000.out"
    estimfile.write_bytes(b"timestep 0 modelgridindex 0 TR 2000 Te 3000\n\ntimestep 1 modelgridindex 0 TR 2\xff\n\n")
    for read in (
        lambda: read_rank_estimators(tmp_path, 0, 0),
        lambda: read_allranks_estimators(estimfile),
        lambda: at.rustext.estimtimesteps(estimfile),
    ):
        with pytest.raises(OSError, match=r"estimators_0000\.out:3: stream did not contain valid UTF-8"):
            read()

    with pytest.raises(OSError, match=r"estimators_allranks\.out: "):
        read_allranks_estimators(tmp_path / "estimators_allranks.out")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("timestep 3 TR 2000 Te 3000\n\n", "estimators_0000.out:1: the cell header gives no modelgridindex"),
        ("populations Z=26 1: 1.0\n\n", "estimators_0000.out:1: the line gives a value, but no cell header"),
    ],
)
def test_estimparse_rejects_a_cell_with_no_index(
    tmp_path: Path, text: str, message: str, read_rank_estimators: ReadRankEstimators
) -> None:
    """A cell header with no modelgridindex gave a ShapeError with no file, or the modelgridindex 0 with no message.

    A value before the first cell header gave the misleading error "a column was given two values for one cell".
    """
    (tmp_path / "estimators_0000.out").write_text(text, encoding="utf-8")
    with pytest.raises(Exception, match=re.escape(message)):
        read_rank_estimators(tmp_path, 0, 0)


def test_bin_kernels_reject_a_nan_edge() -> None:
    df = pl.DataFrame({"x": [0.5, 1.5], "e": [2.0, 3.0]})
    edges = [0.0, math.nan, 2.0]
    with pytest.raises(Exception, match="the bin edges"):
        at.rustext.get_bin_indices(df, "x", edges)
    with pytest.raises(Exception, match="the bin edges"):
        at.rustext.sum_weights_in_bins(df, "x", "e", edges)


def test_bin_kernels_take_a_null_as_no_bin() -> None:
    """A null value, weight, or group is in no bin, as a NaN value is.

    The kernels read the columns as one slice, and a null gave the error "chunked array is not contiguous". The last
    row of a cut file of virtual packets can hold a null energy.
    """
    from artistools.rustext import get_bin_indices
    from artistools.rustext import sum_weights_in_bins

    edges = [0.0, 1.0, 2.0]
    df = pl.DataFrame({"x": [0.5, None, 1.5, 1.5, 0.5], "e": [1.0, 2.0, None, 4.0, 8.0], "group": [0, 0, 0, None, 1]})
    for dtype in (pl.Float32, pl.Float64):
        dftyped = df.with_columns(pl.col("x").cast(dtype), pl.col("group").cast(pl.Int32))
        assert get_bin_indices(dftyped, "x", edges)["binindex"].to_list() == [0, -1, 1, 1, 0]
        dfsums = sum_weights_in_bins(dftyped, "x", "e", edges)
        assert dfsums["count"].to_list() == [2, 1]
        assert np.allclose(dfsums["sum"].to_numpy(), [9.0, 4.0])
        dfgroups = sum_weights_in_bins(dftyped, "x", "e", edges, "group", 2)
        assert dfgroups["count"].to_list() == [1, 0, 1, 0]
        assert np.allclose(dfgroups["sum"].to_numpy(), [1.0, 0.0, 8.0, 0.0])


def test_sum_weights_in_bins_with_more_bins_than_values_in_a_part() -> None:
    """The sums of many bins agree with numpy, also when the bins outnumber the values of a part.

    Each part held one sum for each bin, and 62 parts of 16500 bins of 100 groups needed 2.5 GB of memory. A part now
    holds at least one value for each sum, and the threads sum one wave of parts at a time.
    """
    from artistools.rustext import sum_weights_in_bins

    rng = np.random.default_rng(0)
    valuecount, ngroups, nbins = 300_000, 4, 30_000
    df = pl.DataFrame({
        "x": rng.uniform(0.0, 1.0, valuecount),
        "e": rng.uniform(0.0, 1.0, valuecount),
        "group": rng.integers(0, ngroups, valuecount, dtype=np.int32),
    })
    edges = np.linspace(0.0, 1.0, nbins + 1)
    dfsums = sum_weights_in_bins(df, "x", "e", edges.tolist(), "group", ngroups, sumsquares=True)
    bins = np.clip(np.searchsorted(edges, df["x"].to_numpy(), side="right") - 1, 0, nbins - 1)
    flatindex = df["group"].to_numpy() * nbins + bins
    weights = df["e"].to_numpy()
    assert np.array_equal(dfsums["count"].to_numpy(), np.bincount(flatindex, minlength=ngroups * nbins))
    assert np.allclose(dfsums["sum"].to_numpy(), np.bincount(flatindex, weights, minlength=ngroups * nbins))
    assert np.allclose(dfsums["sumsquares"].to_numpy(), np.bincount(flatindex, weights**2, minlength=ngroups * nbins))


def test_expansion_opacity_keeps_a_weak_line() -> None:
    """A line of a very small optical depth adds to the expansion opacity of its bin.

    1 - exp(-tau) is exactly zero below tau = 5.6e-17, thus a bin of weak lines had no expansion opacity.
    """
    from artistools.rustext import sum_binned_line_opacities

    taus = [1e-18, 1e-6, 0.5]
    dflevels = pl.DataFrame({"ionindex": [0], "g": [1.0], "energy_ev": [0.0]}, schema_overrides={"ionindex": pl.UInt32})
    dflines = pl.DataFrame(
        {
            "lambda_angstroms_binindex": [0, 1, 2],
            "lower": [0, 0, 0],
            "upper": [0, 0, 0],
            "sobolev_lower": taus,
            "sobolev_upper": [0.0, 0.0, 0.0],
            "lambda_angstroms": [1.0, 1.0, 1.0],
        },
        schema_overrides={"lambda_angstroms_binindex": pl.UInt32, "lower": pl.UInt32, "upper": pl.UInt32},
    )
    dfcells = pl.DataFrame({"T_exc": [5000.0], "nnion_0": [1.0]})
    exopac = sum_binned_line_opacities(dflevels, dflines, dfcells, ["nnion_0"], [], 3, at.constants.K_B_ev_per_K)[
        "exopac"
    ]
    assert np.allclose(exopac.to_numpy(), -np.expm1(-np.array(taus)), rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("edges", [[0.0, 1.0, 2.0, 3.0], [0.0, 0.5, 2.0, 3.0]])
def test_rust_bin_sums_match_numpy_histogram(edges: list[float]) -> None:
    """The Rust kernel gives the bins of np.histogram, for uniform and for other edges.

    A bin is [lower, upper), the last bin also holds its upper edge, and a value outside the edges or NaN is in no
    bin. The uniform edges take a guess that the exact edges correct, thus a value on an inner edge tests it.
    """
    from artistools.rustext import sum_weights_in_bins

    values = [-0.1, 0.0, 0.5, 0.9999999, 1.0, 2.0, 2.5, 3.0, 3.0000001, math.nan]
    df = pl.DataFrame({"x": values, "e": [float(2**index) for index in range(len(values))]})
    # 3.0000001 is 3.0 in 32 bits, thus each type of value has its own reference
    for dtype in (pl.Float64, pl.Float32):
        dftyped = df.with_columns(pl.col("x").cast(dtype))
        typedvalues = dftyped["x"].to_numpy()
        isnumber = ~np.isnan(typedvalues)
        refcounts, _ = np.histogram(typedvalues[isnumber], bins=edges)
        refsums, _ = np.histogram(typedvalues[isnumber], bins=edges, weights=df["e"].to_numpy()[isnumber])
        refsquaresums, _ = np.histogram(typedvalues[isnumber], bins=edges, weights=df["e"].to_numpy()[isnumber] ** 2)
        sums = sum_weights_in_bins(dftyped, "x", "e", edges, sumsquares=True)
        assert np.allclose(sums["sum"].to_numpy(), refsums, rtol=1e-12, atol=0.0), dtype
        assert np.allclose(sums["sumsquares"].to_numpy(), refsquaresums, rtol=1e-12, atol=0.0), dtype
        assert sums["count"].to_list() == refcounts.tolist(), dtype

    # each group has its own bins, in the order [group][bin]
    rng = np.random.default_rng(seed=1)
    dfgroups = pl.DataFrame({
        "x": rng.uniform(-0.5, 3.5, 100_000),
        "e": rng.uniform(0.0, 1.0, 100_000),
        "group": rng.integers(0, 3, 100_000, dtype=np.int32),
    })
    grouped = sum_weights_in_bins(dfgroups, "x", "e", edges, "group", 3)
    for group in range(3):
        dfgroup = dfgroups.filter(pl.col("group") == group)
        expectedcounts, _ = np.histogram(dfgroup["x"].to_numpy(), bins=edges)
        expectedsums, _ = np.histogram(dfgroup["x"].to_numpy(), bins=edges, weights=dfgroup["e"].to_numpy())
        rows = slice(group * (len(edges) - 1), (group + 1) * (len(edges) - 1))
        assert np.allclose(grouped["sum"].to_numpy()[rows], expectedsums, rtol=1e-12, atol=0.0)
        assert grouped["count"].to_numpy()[rows].tolist() == expectedcounts.tolist()
    # pyo3-polars raises its own ComputeError, which is not the class of the polars package
    with pytest.raises(Exception, match="a group is outside"):
        sum_weights_in_bins(dfgroups, "x", "e", edges, "group", 2)


def test_rust_bin_indices_match_the_bins_of_the_sums() -> None:
    """get_bin_indices gives the bin of each value with the rules of sum_weights_in_bins, and -1 outside the edges."""
    from artistools.rustext import get_bin_indices
    from artistools.rustext import sum_weights_in_bins

    rng = np.random.default_rng(seed=2)
    edges = [0.0, 0.5, 2.0, 3.0]
    values = np.concatenate([rng.uniform(-0.5, 3.5, 10_000), edges, [math.nan]])
    df = pl.DataFrame({"x": values, "e": np.ones(len(values))})
    bins = get_bin_indices(df, "x", edges)["binindex"].to_numpy()
    counts = sum_weights_in_bins(df, "x", "e", edges)["count"].to_numpy()
    assert np.array_equal(np.bincount(bins[bins >= 0], minlength=len(edges) - 1), counts)
    # each edge starts its bin, the last edge is in the last bin, and NaN is in no bin
    assert bins[-5:].tolist() == [0, 1, 2, 2, -1]


def test_rustext_stub_gives_the_parameters_of_each_function() -> None:
    """The stub rustext.pyi gives the type checkers the same functions, parameters, and defaults as the extension.

    No other tool compares the stub with the Rust code, thus a change of a Rust signature can make the stub incorrect.
    """
    stubtree = ast.parse((Path(at.__file__).parent / "rustext.pyi").read_text(encoding="utf-8"))
    stubfunctions = {node.name: node.args for node in stubtree.body if isinstance(node, ast.FunctionDef)}
    assert set(stubfunctions) == {name for name in dir(at.rustext) if not name.startswith("_")}

    for name, stubargs in stubfunctions.items():
        positionalargs = [*stubargs.posonlyargs, *stubargs.args]
        positionaldefaults = [inspect.Parameter.empty] * (len(positionalargs) - len(stubargs.defaults)) + [
            ast.literal_eval(default) for default in stubargs.defaults
        ]
        stubparameters = [
            (
                arg.arg,
                inspect.Parameter.POSITIONAL_ONLY
                if arg in stubargs.posonlyargs
                else inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default,
            )
            for arg, default in zip(positionalargs, positionaldefaults, strict=True)
        ] + [
            (
                arg.arg,
                inspect.Parameter.KEYWORD_ONLY,
                inspect.Parameter.empty if default is None else ast.literal_eval(default),
            )
            for arg, default in zip(stubargs.kwonlyargs, stubargs.kw_defaults, strict=True)
        ]
        extensionparameters = [
            (parameter.name, parameter.kind, parameter.default)
            for parameter in inspect.signature(getattr(at.rustext, name)).parameters.values()
        ]
        assert stubparameters == extensionparameters, name
