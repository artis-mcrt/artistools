import argparse
import math
import typing as t
import warnings
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import matplotlib.axes as mplax
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import polars.testing as pltest
import pytest
from matplotlib.mathtext import MathTextParser

import artistools as at
from artistools.nltepops.core import read_nltepops_cached
from artistools.nltepops.plotnltepops import get_radiative_decays
from artistools.nltepops.plotnltepops import plot_reference_data
from artistools.nltepops.plotnltepops import plot_reference_populations

pytestmark = pytest.mark.usefixtures("close_figures")


modelpath = at.get_path("testdata") / "testmodel"
outputpath = at.get_path("testoutput")
outputpath.mkdir(exist_ok=True, parents=True)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
@pytest.mark.benchmark
def test_nltepops_singletimestep(
    mockplot: mock.MagicMock, get_plot_xy: Callable[[t.Any], tuple[np.ndarray, np.ndarray]]
) -> None:
    at.nltepops.plot(argsraw=[], modelpath=modelpath, outputfile=outputpath, timestep=40)

    assert len(mockplot.call_args_list) == 15
    expected_stats = {
        2: (5.31208, 6.01117e-08, 0.1588193243000988, 0.6969032639613162),
        6: (27071.5, 5.25769e-06, 1493.302228052353, 4621.593586839317),
        10: (109325.0, 5.03688e-10, 3308.8327426461733, 15522.059841599794),
        14: (35210.9, 2.5153e-08, 431.60267129328645, 3864.3843149881213),
    }
    for callindex, (expected_first, expected_last, expected_mean, expected_std) in expected_stats.items():
        _, yarr = get_plot_xy(mockplot.call_args_list[callindex])
        assert np.isclose(yarr[0], expected_first, rtol=1e-4, atol=0.0)
        assert np.isclose(yarr[-1], expected_last, rtol=1e-4, atol=0.0)
        assert np.isclose(yarr.mean(), expected_mean, rtol=1e-4, atol=0.0)
        assert np.isclose(yarr.std(), expected_std, rtol=1e-4, atol=0.0)


def make_model_without_plotted_cell_estimators(tmp_path: Path) -> None:
    """Fabricate a model whose estimator files cover timestep 40 but omit the plotted cell 0.

    The test model's files are symlinked, except that model.txt gains a second cell and the
    estimator file's timestep 40 block is reassigned to that cell, so the job folder is matched
    for timestep 40 yet read_estimators finds no (40, 0) entry.
    """
    for filename in (
        "input.txt",
        "adata.txt.xz",
        "compositiondata.txt",
        "transitiondata.txt",
        "phixsdata_v2.txt.xz",
        "nlte_0000.out.xz",
    ):
        (tmp_path / filename).symlink_to(modelpath / filename)

    _npts_line, t_model_line, cellrow = (modelpath / "model.txt").read_text(encoding="utf-8").splitlines()
    cellrow2 = "     2   16000.  " + cellrow.split(maxsplit=2)[2]
    (tmp_path / "model.txt").write_text(f"2\n{t_model_line}\n{cellrow}\n{cellrow2}\n", encoding="utf-8")

    estlines = (modelpath / "estimators_0000.out").read_text(encoding="utf-8").splitlines(keepends=True)
    (tmp_path / "estimators_0000.out").write_text(
        "".join(
            line.replace("modelgridindex 0", "modelgridindex 1", 1) if line.startswith("timestep 40 ") else line
            for line in estlines
        ),
        encoding="utf-8",
    )


@mock.patch.object(mplax.Axes, "set_xticklabels", side_effect=mplax.Axes.set_xticklabels, autospec=True)
def test_nltepops_config_labels_skip_a_last_cell_without_data(mockticklabels: mock.MagicMock, tmp_path: Path) -> None:
    """The lowest panel that the command draws shows the configuration names, also when the last cell has no data.

    Only a panel of the last cell in the list took the names, thus a last cell without NLTE data left every axis blank.
    """
    make_model_without_plotted_cell_estimators(tmp_path)

    # the NLTE file holds cell 0 alone, thus cell 1 has no data
    at.nltepops.plot(argsraw=[], modelpath=tmp_path, outputfile=tmp_path, cell="0,1", timestep=40, x="config")

    # autospec records the axes as the first argument, thus the test knows which subplot took the names
    labelledaxes = [
        callargs[0][0] for callargs in mockticklabels.call_args_list if any(label for label in callargs[0][1])
    ]
    assert len(labelledaxes) == 1

    figure = labelledaxes[0].get_figure()
    assert figure is not None
    figureaxes = figure.axes
    # each cell has a block of subplots of the same size. Cell 1 holds no data, thus the last subplot
    # of the block of cell 0 shows the names. The last subplot of the figure shows no name
    assert figureaxes.index(labelledaxes[0]) == len(figureaxes) // 2 - 1


@pytest.mark.parametrize("has_estimator_file", [True, False])
@mock.patch.object(mplax.Axes, "set_title", side_effect=mplax.Axes.set_title, autospec=True)
@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_nltepops_no_estimator_data(
    mockplot: mock.MagicMock,
    mocktitle: mock.MagicMock,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    get_plot_xy: Callable[[t.Any], tuple[np.ndarray, np.ndarray]],
    has_estimator_file: bool,
) -> None:
    """The plot of a cell with NLTE populations and no estimator data uses the LTE fallback temperature.

    A model with no estimator file gives the times of each cell and no temperature. The reference data then stopped the
    command with a KeyError.
    """
    make_model_without_plotted_cell_estimators(tmp_path)
    if not has_estimator_file:
        (tmp_path / "estimators_0000.out").unlink()

    # the model has two cells, thus the command must name the plotted cell
    at.nltepops.plot(
        argsraw=[],
        modelpath=tmp_path,
        outputfile=tmp_path,
        cell=0,
        timestep=40,
        exc_temperature=5000.0,
        plotrefdata=True,
    )

    # a warning goes to the standard error, thus --quiet keeps it
    assert "warning: No estimator data" in capsys.readouterr().err
    titles = [callargs[0][1] for callargs in mocktitle.call_args_list]
    assert any("Te=5000 K" in ti and "nne=nan" in ti and "T$_R$=5000 K" in ti and "W=nan" in ti for ti in titles)

    # the same series as the with-estimators case are plotted, and the NLTE populations are unaffected
    assert len(mockplot.call_args_list) == 15
    _, yarr = get_plot_xy(mockplot.call_args_list[2])
    assert np.isclose(yarr[0], 5.31208, rtol=1e-4)

    assert any(tmp_path.glob("plotnltepops_Fe_cell00000_ts040_*.pdf"))


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
@pytest.mark.benchmark
def test_nltepops_versus_velocity(
    mockplot: mock.MagicMock, tmp_path: Path, get_plot_xy: Callable[[t.Any], tuple[np.ndarray, np.ndarray]]
) -> None:
    """Each ion stage of -ion_stages gives one series for each level, and the label names the ion.

    The command plotted the first ion stage alone, and it dropped Fe II with no message.
    """
    at.nltepops.plot(
        argsraw=[],
        modelpath=modelpath,
        outputfile=tmp_path,
        timestep=40,
        x="velocity",
        ion_stages=[1, 2],
        levels=[0, 1],
    )

    expected_yvals = [5.31208, 3.07492, 27071.5, 19075.8]
    for callargs, expected_yval in zip(mockplot.call_args_list, expected_yvals, strict=True):
        xarr, yarr = get_plot_xy(callargs)
        # vel_r_mid is the mid-point velocity of the only cell, whose outer velocity is 8000 km/s
        assert np.allclose(xarr, [4000.0], rtol=1e-4)
        assert np.allclose(yarr, [expected_yval], rtol=1e-4)
    labels = [callargs.kwargs["label"] for callargs in mockplot.call_args_list]
    assert [label.split()[:2] for label in labels] == [["Fe", "I"], ["Fe", "I"], ["Fe", "II"], ["Fe", "II"]]

    assert (tmp_path / "plotnltepops_Fe.pdf").is_file()


def test_nltepops_versus_velocity_takes_the_selected_cells_and_levels(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """A plot against velocity drew each cell of the model and each level, and it ignored -cell and -maxlevel."""
    make_model_without_plotted_cell_estimators(tmp_path)
    nltelines = at.misc.zopen(modelpath / "nlte_0000.out.xz").read().splitlines()
    (tmp_path / "nlte_0000.out.xz").unlink()
    cellcolumn = nltelines[0].split().index("modelgridindex")
    secondcell = [line.split() for line in nltelines[1:] if line.split()[0] == "40"]
    for row in secondcell:
        row[cellcolumn] = "1"
    (tmp_path / "nlte_0000.out").write_text(
        "\n".join([*nltelines, *(" ".join(row) for row in secondcell)]) + "\n", encoding="utf-8"
    )

    commonargs: dict[str, t.Any] = {
        "modelpath": tmp_path,
        "timestep": 40,
        "x": "velocity",
        "ion_stages": [2],
        "levels": [0, 1, 2],
        "write_data": True,
    }
    selections: list[tuple[dict[str, t.Any], set[int], set[int]]] = [
        ({}, {0, 1}, {0, 1, 2}),
        ({"cell": "1", "maxlevel": 1}, {1}, {0, 1}),
    ]
    for selection, expectedcells, expectedlevels in selections:
        at.nltepops.plot(argsraw=[], outputfile=tmp_path / "plots", **commonargs, **selection)
        dftable = read_data_file(tmp_path / "plots" / "plotnltepops_Fe.txt")
        assert set(dftable["modelgridindex"]) == expectedcells
        assert set(dftable["level"]) == expectedlevels


@pytest.mark.parametrize("xmode", ["index", "velocity"])
def test_nltepops_of_a_timestep_with_no_rows_stops(xmode: str, tmp_path: Path) -> None:
    """The NLTE file holds no row at timestep 41. The command saved an empty figure or none, and it gave no error.

    It also left the table of an earlier command, which then seemed to hold the data of timestep 41.
    """
    commonargs: dict[str, t.Any] = {
        "modelpath": modelpath,
        "outputfile": tmp_path / "pops.pdf",
        "x": xmode,
        "ion_stages": [2],
        "levels": [0],
        "write_data": True,
    }
    at.nltepops.plot(argsraw=[], timestep=40, **commonargs)
    figurepath, tablepath = tmp_path / "pops.pdf", tmp_path / "pops.txt"
    assert "the table has no rows" not in tablepath.read_text(encoding="utf-8")
    figurepath.unlink()

    with pytest.raises(SystemExit) as excinfo:
        at.nltepops.plot(argsraw=[], timestep=41, **commonargs)
    assert excinfo.value.code == 1
    assert not figurepath.exists()
    assert "the table has no rows" in tablepath.read_text(encoding="utf-8")


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
@pytest.mark.benchmark
def test_nltepops_versus_time(
    mockplot: mock.MagicMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    get_plot_xy: Callable[[t.Any], tuple[np.ndarray, np.ndarray]],
) -> None:
    # no outputfile, so this covers the default filename that -x time selects
    monkeypatch.chdir(tmp_path)
    at.nltepops.plot(
        argsraw=[], modelpath=modelpath, cell=0, x="time", timedays="270-275", ion_stages=[1, 2], levels=[0, 1]
    )

    # one call draws the full time series of each level. The command called the plot function once
    # per timestep on the same axes, thus it drew each series five times. Each ion stage of -ion_stages
    # gives its own series, and the command dropped Fe II
    dfpops = at.nltepops.read_nltepops(modelpath, modelgridindex=0).filter(pl.col("Z") == 26)
    expected_series = [([7.40594, 6.39568], (1, 0)), ([4.71888, 3.89199], (1, 1)), (None, (2, 0)), (None, (2, 1))]
    for callargs, (expected_yarr, (ion_stage, level)) in zip(mockplot.call_args_list, expected_series, strict=True):
        xarr, yarr = get_plot_xy(callargs)
        assert np.allclose(xarr, [271.48221094182054, 273.31529638210384], rtol=1e-4)
        plottedtimesteps = [at.misc.get_timestep_of_timedays(modelpath, timedays) for timedays in xarr]
        filepops = (
            dfpops
            .filter(
                (pl.col("ion_stage") == ion_stage)
                & (pl.col("level") == level)
                & pl.col("timestep").is_in(plottedtimesteps)
            )
            .sort("timestep")["n_NLTE"]
            .to_numpy()
        )
        assert np.allclose(yarr, filepops, rtol=1e-6)
        if expected_yarr is not None:
            assert np.allclose(yarr, expected_yarr, rtol=1e-4)

    assert (tmp_path / "plotnltepops_Fe.pdf").is_file()


@mock.patch.object(mplax.Axes, "legend", side_effect=mplax.Axes.legend, autospec=True)
def test_nltepops_draws_one_shared_legend(mocklegend: mock.MagicMock, tmp_path: Path) -> None:
    """One legend covers every subplot, and it names each series one time."""
    at.nltepops.plot(argsraw=[], modelpath=modelpath, outputfile=tmp_path, cell=0, timestep=40)

    assert len(mocklegend.call_args_list) == 1
    labels = mocklegend.call_args_list[0].kwargs["labels"]
    assert len(labels) == len(set(labels)), f"a label appears more than one time: {labels}"
    # the ion names the subplot, thus no legend entry repeats it
    assert not any("Fe" in label for label in labels), labels


@pytest.mark.parametrize("maxlevel", [-1, 0, 3])
def test_add_lte_pops_matches_a_row_by_row_reference(maxlevel: int) -> None:
    """The vectorised superlevel treatment must give what the loop over each cell, timestep, and ion gave.

    Each ion holds a different number of levels, and each cell holds a different highest level. Thus the
    superlevel of one ion takes a different level number in each cell, and the levels that it sums.
    """
    rng = np.random.default_rng(seed=1)
    k_b = 8.617333262145179e-05
    temperatures = [("lte_5000", 5000), ("lte_12000", 12000.0)]
    nlevels_of_ion = {(26, 1): 5, (26, 2): 7, (28, 2): 4}
    ionlevels_of_ion = {
        ion: pl.DataFrame({
            "g": rng.integers(1, 10, size=nlevels).astype(float),
            "energy_ev": np.sort(np.concatenate([[0.0], rng.uniform(0.1, 5.0, size=nlevels - 1)])),
        })
        for ion, nlevels in nlevels_of_ion.items()
    }
    adata = pl.DataFrame({
        "Z": [Z for Z, _ in ionlevels_of_ion],
        "ion_stage": [ion_stage for _, ion_stage in ionlevels_of_ion],
        "levels": pl.Series(list(ionlevels_of_ion.values()), dtype=pl.Object),
    })

    rows: list[dict[str, t.Any]] = []
    for modelgridindex in (0, 3):
        for timestep in (10, 11):
            for (Z, ion_stage), nlevels in nlevels_of_ion.items():
                # the highest level of the file differs by cell, and one ion of one cell has no superlevel
                toplevel = nlevels - 2 - modelgridindex // 3
                levels = list(range(toplevel + 1))
                if (modelgridindex, ion_stage) != (0, 1):
                    levels.append(-1)
                rows += [
                    {
                        "modelgridindex": modelgridindex,
                        "timestep": timestep,
                        "Z": Z,
                        "ion_stage": ion_stage,
                        "level": level,
                        "n_NLTE": float(rng.uniform(0.0, 1.0)),
                    }
                    for level in levels
                ]
    dfpop = pl.DataFrame(rows)

    def ltepop(ion: tuple[int, int], level: int, T_exc: float) -> float:
        ionlevels = ionlevels_of_ion[ion]
        g0 = float(ionlevels["g"].item(0))
        e0 = float(ionlevels["energy_ev"].item(0))
        g = float(ionlevels["g"].item(level))
        energy_ev = float(ionlevels["energy_ev"].item(level))
        return g / g0 * math.exp(-(energy_ev - e0) / k_b / T_exc)

    expectedrows = []
    for row in dfpop.iter_rows(named=True):
        ion = (row["Z"], row["ion_stage"])
        expected = dict(row)
        maxlevel_ion = max(
            r["level"]
            for r in rows
            if (r["modelgridindex"], r["timestep"], r["Z"], r["ion_stage"])
            == (row["modelgridindex"], row["timestep"], row["Z"], row["ion_stage"])
        )
        levelnumber_sl = maxlevel_ion + 1
        for columnname, T_exc in temperatures:
            if row["level"] == -1:
                expected[columnname] = (
                    sum(ltepop(ion, level, T_exc) for level in range(levelnumber_sl, nlevels_of_ion[ion]))
                    if maxlevel < 0 or levelnumber_sl <= maxlevel
                    else None
                )
            else:
                expected[columnname] = ltepop(ion, row["level"], T_exc)
        if row["level"] == -1:
            # the superlevel takes the position two places above the highest resolved level
            expected["level"] = levelnumber_sl + 1
        expectedrows.append(expected)

    result = at.nltepops.add_lte_pops(dfpop, adata, temperatures, noprint=True, maxlevel=maxlevel)

    assert result.columns == [*dfpop.columns, *(columnname for columnname, _ in temperatures)]
    assert result["level"].to_list() == [row["level"] for row in expectedrows]
    for columnname, _ in temperatures:
        for value, expectedrow in zip(result[columnname].to_list(), expectedrows, strict=True):
            if expectedrow[columnname] is None:
                assert value is None
            else:
                assert math.isclose(value, expectedrow[columnname], rel_tol=1e-12)


@pytest.mark.parametrize("timedays", [300, "300", 300.0], ids=["int", "str", "float"])
def test_nltepops_keyword_timedays_reads_a_number(timedays: float | str, tmp_path: Path) -> None:
    """A command line gives a string, and a keyword argument of the API gives a number. Both name one time."""
    at.nltepops.plot(argsraw=[], modelpath=modelpath, outputfile=tmp_path, modelgridindex=0, timedays=timedays)

    # 300 days is in timestep 54, thus a parse that gives another timestep writes another file name
    assert [path.name.split("_")[3] for path in tmp_path.glob("plotnltepops_Fe_cell00000_*.pdf")] == ["ts054"]


def test_nltepops_timedayslist_plots_only_the_listed_timesteps(tmp_path: Path) -> None:
    """A non-adjacent -timedayslist selects only the listed timesteps, not the range between them."""
    with mock.patch("artistools.nltepops.plotnltepops.make_singletimestep_plot") as mockplot:
        at.nltepops.plot(
            argsraw=[], modelpath=modelpath, outputfile=tmp_path, modelgridindex=0, timedayslist=[255, 340]
        )

    plotted_timesteps = [callargs.args[4] for callargs in mockplot.call_args_list]
    assert plotted_timesteps == [5, 91]


def test_nltepops_subplots_of_two_cells_do_not_overlap(tmp_path: Path) -> None:
    """Each cell must draw on its own subplots, one for each ion stage, in the order of the cells.

    A block that started at the index of the cell drew over the block of the cell in front of it, and
    it left the last block empty.
    """
    dfcell = at.nltepops.read_nltepops(modelpath, timestep=40)
    dfcells = pl.concat([dfcell.with_columns(modelgridindex=pl.lit(mgi, pl.Int32)) for mgi in (0, 1)])
    with (
        mock.patch.object(at.nltepops.plotnltepops, "read_nltepops", return_value=dfcells),
        mock.patch.object(at.nltepops.plotnltepops, "get_cell_velocities_kmps", return_value=[4000.0, 5000.0]),
        mock.patch.object(at.nltepops.plotnltepops, "get_npts_model", return_value=2),
        mock.patch.object(at.nltepops.plotnltepops, "read_estimators", return_value={}),
        mock.patch.object(at.nltepops.plotnltepops, "make_ionsubplot", return_value=None) as mockplot,
    ):
        at.nltepops.plot(argsraw=[], modelpath=modelpath, outputfile=tmp_path, modelgridindex=[0, 1], timestep=40)

    axesofcalls = [callargs.args[0] for callargs in mockplot.call_args_list]
    assert len(axesofcalls) > 2
    # the axes of the figure are in the order from the top to the bottom
    assert axesofcalls == axesofcalls[0].figure.axes


def test_plotnltepops_reads_the_folder_after_the_elements(tmp_path: Path) -> None:
    """The ARTIS folder is the last positional argument, as for the other commands.

    "plotnltepops Fe mymodel" read mymodel as a second element and plotted the working folder.
    """
    import artistools.__main__

    outputfile = tmp_path / "nltepops.pdf"
    artistools.__main__.main(argsraw=["plotnltepops", "Fe", str(modelpath), "-t", "300", "-o", str(outputfile)])
    assert outputfile.is_file()


def test_failed_nlte_solutions_keep_superlevels_and_other_solutions() -> None:
    """Check that a marker removes only the rows with the same element, cell and timestep."""
    from artistools.nltepops.core import remove_failed_nlte_solutions

    populations = pl.DataFrame({
        "timestep": [10, 10, 10, 10, 11],
        "modelgridindex": [0, 0, 0, 1, 0],
        "Z": [26, 26, 28, 26, 26],
        "ion_stage": [2, 3, 2, 2, 2],
        "level": [0, 1, 1, -1, 1],
        "n_NLTE": [100.0, -0.5, 2.0, 3.0, 0.0],
    })
    pltest.assert_frame_equal(remove_failed_nlte_solutions(populations), populations.slice(2))


def test_read_nltepops_of_a_numpy_cell_keeps_the_frame_of_the_plot() -> None:
    """A numpy integer names one cell, and a read of the levels for a menu does not drop the frame of the plot.

    The key of the cache took a numpy integer as a list of cells, thus the read stopped with a TypeError.
    """
    read_nltepops_cached.cache_clear()
    plotframe = at.nltepops.read_nltepops(modelpath, timestep=np.int64(50), modelgridindex=np.int64(0))
    assert not plotframe.is_empty()
    at.nltepops.read_nltepops(modelpath, modelgridindex=0)
    assert at.nltepops.read_nltepops(modelpath, timestep=50, modelgridindex=0) is plotframe


def test_departure_coefficients_of_a_reference_with_a_different_count_of_levels() -> None:
    """The departure coefficient of the reference populations divides each level by the LTE population of that level.

    The division took the two arrays by position, thus a reference file with a different count of levels stopped the
    plot with a broadcast error.
    """
    _, ax = plt.subplots()
    # the superlevel takes the position two places above the highest resolved level
    dfpopthision = pl.DataFrame({
        "level": [0, 1, 2, 4],
        "config": ["3d6.4s", "3d7", "3d6.4s", "superlevel"],
        "n_LTE_T_e_normed": [1.0, 2.0, 4.0, 8.0],
    })
    referencepops = np.full(6, 2.0)
    plot_reference_populations(
        ax, dfpopthision, list(range(6)), referencepops, 5000.0, 5000.0, 1.0, argparse.Namespace(departuremode=True)
    )
    (referenceline,) = (line for line in ax.get_lines() if line.get_label() == "Flörs NLTE")
    assert list(np.asarray(referenceline.get_xdata())) == [0, 1, 2]
    assert np.allclose(np.asarray(referenceline.get_ydata(), dtype=float), [2.0, 1.0, 0.5])


@pytest.mark.parametrize("ion_stages", ["2", 2, [2]], ids=["str", "int", "list"])
def test_nltepops_ion_stages_of_a_keyword_argument(ion_stages: str | int | list[int], tmp_path: Path) -> None:
    """A keyword argument of main() does not pass through the parser, thus -ion_stages can be text, a number, or a list.

    The text reader then took only text, thus a number or a list stopped the command.
    """
    outputfile = tmp_path / "nltepops.pdf"
    with mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True) as mockplot:
        at.nltepops.plot(
            argsraw=[], modelpath=modelpath, outputfile=outputfile, cell=0, timestep=40, ion_stages=ion_stages
        )

    assert outputfile.is_file()
    plottedaxes = {id(callargs[0][0]) for callargs in mockplot.call_args_list}
    assert len(plottedaxes) == 1


def test_add_lte_pops_superlevel_holds_only_the_kept_levels() -> None:
    """ARTIS keeps the first nlevelsmax levels of an ion, thus the superlevel holds no level above them.

    The sum took every level of the atomic data, thus the superlevel had too large an LTE population.
    """
    ionlevels = pl.DataFrame({"g": [2.0, 4.0, 6.0, 8.0, 10.0], "energy_ev": [0.0, 1.0, 2.0, 3.0, 4.0]})
    adata = pl.DataFrame({"Z": [26], "ion_stage": [2], "levels": pl.Series([ionlevels], dtype=pl.Object)})
    dfpop = pl.DataFrame({
        "modelgridindex": [0, 0, 0],
        "timestep": [1, 1, 1],
        "Z": [26, 26, 26],
        "ion_stage": [2, 2, 2],
        "level": [0, 1, -1],
        "n_NLTE": [1.0, 0.3, 0.1],
    })

    k_b = 8.617333262145179e-05
    ltepops = [g / 2.0 * math.exp(-energy_ev / k_b / 10000) for g, energy_ev in ionlevels.iter_rows()]
    for keptlevelcount, expected_superlevel in ((3, ltepops[2]), (None, sum(ltepops[2:])), (100, sum(ltepops[2:]))):
        result = at.nltepops.add_lte_pops(
            dfpop, adata, [("lte_10000", 10000)], noprint=True, keptlevelcount_of_element={26: keptlevelcount}
        )
        superlevelpop = result.filter(pl.col("level") == 3)["lte_10000"].item()
        assert math.isclose(superlevelpop, expected_superlevel, rel_tol=1e-12), keptlevelcount


def test_add_lte_pops_superlevel_agrees_with_the_nlte_file() -> None:
    """The NLTE file gives the LTE population of each superlevel, thus the sum over the kept levels must agree.

    The run of the test model took the LTE populations at the radiation temperature TJ.
    """
    dfpop = at.nltepops.read_nltepops(modelpath, timestep=40, modelgridindex=0).filter(
        (pl.col("Z") == 26) & pl.col("ion_stage").is_in([1, 2, 3])
    )
    T_J = at.estimators.read_estimators(modelpath, timestep=40, modelgridindex=0)[40, 0]["TJ"]
    result = at.nltepops.add_lte_pops(
        dfpop,
        at.atomic.get_levels(modelpath, quiet=True),
        [("lte_TJ", T_J)],
        noprint=True,
        keptlevelcount_of_element=at.atomic.get_kept_level_counts(modelpath),
    )

    for ion_stage in (1, 2, 3):
        dfion = result.filter(pl.col("ion_stage") == ion_stage)
        groundpop = dfion.filter(pl.col("level") == 0)["n_LTE"].item()
        superlevel = dfion.filter(pl.col("level") == pl.col("level").max())
        assert math.isclose(superlevel["lte_TJ"].item() * groundpop, superlevel["n_LTE"].item(), rel_tol=1e-3)


def test_nltepops_superlevel_takes_the_nlevelsmax_of_compositiondata(tmp_path: Path) -> None:
    """The plot gives add_lte_pops the nlevelsmax of each element of compositiondata.txt."""
    for filepath in modelpath.iterdir():
        if filepath.name != "compositiondata.txt":
            (tmp_path / filepath.name).symlink_to(filepath)
    (tmp_path / "compositiondata.txt").write_text(
        "2\n0\n0\n26  5  1  5  100 0.9 55.8450\n27  3  2  4  -1 0.1 58.9331\n", encoding="utf-8"
    )

    with mock.patch(
        "artistools.nltepops.plotnltepops.add_lte_pops", side_effect=at.nltepops.add_lte_pops
    ) as mockaddltepops:
        at.nltepops.plot(argsraw=[], modelpath=tmp_path, outputfile=tmp_path, timestep=40, ion_stages=2)

    assert mockaddltepops.call_args.kwargs["keptlevelcount_of_element"] == {26: 100, 27: None}


@pytest.mark.parametrize(
    ("configlist", "expected_marked"),
    [
        (["", ""], [False, False]),
        (["a5D", "a5D"], [False, False]),
        (["3d6_5D", "3d6_3P"], [False, True]),
        # names with no underscore between the configuration and the term, e.g. of S IV and Ca II
        (["3s2_13w2W", "3s2_14w2W"], [False, False]),
        (["3p6_3d2De[3/2]", "3p6_3d2De[5/2]"], [False, True]),
        # the index letter after the parenthesis is not a part of the configuration
        (["3d5(6S)4s_4p(3P)z8Po[5/2]", "3d5(6S)4s_4p(3P)y6Po[5/2]"], [False, True]),
        # an unknown format that holds an underscore
        (["2s22p53d1_3Po_id=2", "2s22p53d1_3Po_id=3"], [False, False]),
    ],
)
def test_config_labels_mark_a_repeated_configuration(configlist: list[str], expected_marked: list[bool]) -> None:
    """A blank level name or a name in an unknown format has no configuration, thus it never takes the mark of a repeat.

    The labels split each name at the underscore, thus two such names in sequence gave an IndexError. The part after
    the underscore can also hold the last orbital. Its label then had a double superscript, and the save stopped.
    """
    labels = at.nltepops.plotnltepops.get_config_labels(configlist)
    assert [label.startswith('" ') for label in labels] == expected_marked
    for label in labels:
        MathTextParser("agg").parse(label)


@pytest.mark.parametrize(
    ("levelname", "expected"),
    [
        ("3d6(5D)4s_a6De[9/2]", r"3d$^{6}$($^{5}$D)4s $^{6}$D$_{9/2}$"),
        # names with no underscore in front of the term, e.g. of He I, C III, and Ca I
        ("1s2s1Se[0]", r"1s2s $^{1}$S$_{0}$"),
        ("4s21Se[0]", r"4s$^{2}$ $^{1}$S$_{0}$"),
        ("3s2_19w2W", r"3s$^{2}$19w $^{2}$W"),
        # the term of a level of Cr V has the letter b
        ("3p5_3d3(2D)1Pbo[1]", r"3p$^{5}$3d$^{3}$($^{2}$D) $^{1}$P$^{\rm o}_{1}$"),
        # the terms of jK coupling and of jj coupling. The braces gave a superscript of 27/2
        ("2s2_2p5(2P<3/2>)5g_2{7/2}o[4]", r"2s$^{2}$2p$^{5}$(2P<3/2>)5g $^{2}$[7/2]$^{\rm o}_{4}$"),
        ("3s2_3p(2P)10d_(1/2,3/2)o[1]", r"3s$^{2}$3p($^{2}$P)10d (1/2,3/2)$^{\rm o}_{1}$"),
        ("3d5(6S)4s_4p(3P)z8Po[5/2]", r"3d$^{5}$($^{6}$S)4s4p($^{3}$P) $^{8}$P$^{\rm o}_{5/2}$"),
        ("3d10_1Se[0]", r"3d$^{10}$ $^{1}$S$_{0}$"),
        # a name of a term alone, which the test model holds for Fe I
        ("v5Po[3]", r"$^{5}$P$^{\rm o}_{3}$"),
        # names of other data sets than CMFGEN, e.g. of Sr II, La III, Yb III, and Nd IV
        ("4p6.5s 2S,enpercm=0.0,j=0.5", "4p6.5s 2S,enpercm=0.0,j=0.5"),
        ("1,even,{  5p- 2  5p+ 4  5d- 1 }", "1,even,{ 5p- 2 5p+ 4 5d- 1 }"),
        ("1,odd,4f3       4f(3)4I1.5s(2).5p(6)_4I", "1,odd,4f3 4f(3)4I1.5s(2).5p(6)_4I"),
        ("3s23p63d7(4F)_4Fe[9/2]_id=1", "3s23p63d7(4F)_4Fe[9/2]_id=1"),
        ("4f13.6p", "4f13.6p"),
        ("$(2P)3P109", r"\$(2P)3P109"),
    ],
)
def test_texifyconfiguration_gives_text_that_matplotlib_can_draw(levelname: str, expected: str) -> None:
    """A name with two numbers in front of the term gave a double superscript, thus the command saved no figure."""
    label = at.nltepops.texifyconfiguration(levelname)
    assert label == expected
    if "$" in label.replace(r"\$", ""):
        MathTextParser("agg").parse(label)


@pytest.mark.parametrize(
    ("levelname", "isodd"),
    [
        ("3d6(5D)4p_z6Do[9/2]", True),
        ("3d6(5D)4s_a6De[9/2]", False),
        ("2s22p63s23p53d1_3Po_id=2", True),
        ("1,odd,{  4s+ 2  4p- 2  4p+ 3 }", True),
        ("1,even,{  4f- 6  4f+ 8 }", False),
        ("", False),
    ],
)
def test_odd_parity_of_each_name_format(levelname: str, isodd: bool) -> None:
    """The ids and the parity words of other data sets than CMFGEN gave each odd level an even parity."""
    assert at.nltepops.plotnltepops.is_odd_parity(levelname) == isodd


def test_radiative_decays_take_no_population_from_the_superlevel() -> None:
    """The superlevel row takes a position above the resolved levels, and it is not the level of that position.

    A join on the level number gave the population of the whole superlevel to the level of its position.
    """
    dftransitions = pl.LazyFrame(
        {"lower": [0, 0], "upper": [1, 3], "A": [1.0, 1.0], "epsilon_trans_ev": [1.0, 1.0]},
        schema={"lower": pl.Int32, "upper": pl.Int32, "A": pl.Float32, "epsilon_trans_ev": pl.Float64},
    )
    dfpopthision = pl.DataFrame({"level": [0, 1, 3], "n_NLTE": [5.0, 2.0, 100.0], "config": ["a", "b", "superlevel"]})

    dfdecays = get_radiative_decays(dftransitions, dfpopthision, maxlevel_ion=3)
    assert dfdecays["emissionstrength"].to_list() == pytest.approx([2.0, 0.0])


@mock.patch.object(mplax.Axes, "tick_params", side_effect=mplax.Axes.tick_params, autospec=True)
def test_nltepops_without_axis_labels_gives_no_warning(mocktickparams: mock.MagicMock, tmp_path: Path) -> None:
    """-x none hid the tick labels with set_xticklabels, which warns for ticks that are not fixed."""
    with warnings.catch_warnings(record=True) as caughtwarnings:
        warnings.simplefilter("always")
        at.nltepops.plot(argsraw=[], modelpath=modelpath, outputfile=tmp_path, timestep=40, x="none")

    assert not [warning for warning in caughtwarnings if "set_ticklabels" in str(warning.message)]
    assert any(callargs.kwargs.get("labelbottom") is False for callargs in mocktickparams.call_args_list)


def make_model_with_floers_data(modeldir: Path) -> None:
    """Make a model folder with the single-zone and the multizone reference populations of Fe II."""
    modeldir.mkdir()
    for filepath in modelpath.iterdir():
        (modeldir / filepath.name).symlink_to(filepath)

    (modeldir / "andreas_level_populations_fe2.txt").write_text(
        "energypercm frac_ionpop\n0.0 0.5\n384.8 0.3\n667.6 0.2\n", encoding="utf-8"
    )
    # the multizone file names the outer velocity of the shell, and the cell of the test model ends at 8000 km/s
    levelcolumns = [f"level{level}" for level in range(100)]
    (modeldir / "level_pops_w7-247d.csv").write_text(
        ",".join(["vel_outer", "Te", "ne", "time", *levelcolumns])
        + "\n"
        + ",".join(["8000.0", "5000.0", "1e5", "247", *(str(100.0 - level) for level in range(100))])
        + "\n",
        encoding="utf-8",
    )


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_floers_populations_take_the_population_of_the_whole_ion(
    mockplot: mock.MagicMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    get_plot_xy: Callable[[t.Any], tuple[np.ndarray, np.ndarray]],
) -> None:
    """The reference fractions of the ion population take the population of all the levels of the ion.

    The population was the sum over the levels that -maxlevel shows.
    """
    modeldir = tmp_path / "floersmodel"
    make_model_with_floers_data(modeldir)
    monkeypatch.chdir(tmp_path)

    at.nltepops.plot(argsraw=[], modelpath=modeldir, outputfile=tmp_path, timestep=40, ion_stages=2, maxlevel=20)

    (floerscall,) = (callargs for callargs in mockplot.call_args_list if callargs.kwargs.get("label") == "Flörs NLTE")
    ionpopulation = (
        at.nltepops
        .read_nltepops(modelpath, timestep=40, modelgridindex=0)
        .filter((pl.col("Z") == 26) & (pl.col("ion_stage") == 2))["n_NLTE"]
        .sum()
    )
    _, yarr = get_plot_xy(floerscall)
    assert np.allclose(yarr, np.array([0.5, 0.3, 0.2]) * ionpopulation, rtol=1e-6)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_floers_multizone_populations_take_the_resolved_levels(
    mockplot: mock.MagicMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    get_plot_xy: Callable[[t.Any], tuple[np.ndarray, np.ndarray]],
) -> None:
    """The multizone file has no superlevel, thus it takes the resolved levels that the plot shows.

    The count of levels included the superlevel row, thus one reference point took the blank position below the
    superlevel. The command also read the file from the working folder alone, and not from the model folder.
    """
    modeldir = tmp_path / "w7_floers"
    make_model_with_floers_data(modeldir)
    (modeldir / "andreas_level_populations_fe2.txt").unlink()
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")

    at.nltepops.plot(argsraw=[], modelpath=modeldir, outputfile=tmp_path, timestep=40, ion_stages=2)

    (floerscall,) = (callargs for callargs in mockplot.call_args_list if callargs.kwargs.get("label") == "Flörs NLTE")
    xarr, yarr = get_plot_xy(floerscall)
    dfresolved = (
        at.nltepops
        .read_nltepops(modelpath, timestep=40, modelgridindex=0)
        .filter((pl.col("Z") == 26) & (pl.col("ion_stage") == 2) & (pl.col("level") >= 0))
        .sort("level")
    )
    assert list(xarr) == list(range(dfresolved.height))
    assert np.isclose(yarr.sum(), float(dfresolved["n_NLTE"].sum()), rtol=1e-6)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_nltepops_singletimestep_write_data_gives_the_plotted_series(
    mockplot: mock.MagicMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    get_plot_xy: Callable[[t.Any], tuple[np.ndarray, np.ndarray]],
    read_data_file: Callable[[Path], pl.DataFrame],
) -> None:
    """The table has one row for each level of each subplot, and one column for each series of the subplots.

    The reference file of Fe II holds three levels, thus the column of that series has no value at the other levels.
    """
    modeldir = tmp_path / "floersmodel"
    make_model_with_floers_data(modeldir)
    monkeypatch.chdir(tmp_path)

    at.nltepops.plot(argsraw=[], modelpath=modeldir, outputfile=tmp_path / "pops.pdf", timestep=40, write_data=True)

    dftable = read_data_file(tmp_path / "pops.txt")
    columnoflabel = {
        "LTE T$_e$": "n_LTE_T_e_per_cm3",
        "LTE T$_R$": "n_LTE_T_R_per_cm3",
        "Flörs NLTE": "n_Floers_per_cm3",
        "ARTIS NLTE": "n_NLTE_per_cm3",
        "Odd parity": "n_NLTE_per_cm3",
    }
    # each subplot is one ion, and the subplots draw in the order of the ions in the table
    axesorder = list(dict.fromkeys(callargs.args[0] for callargs in mockplot.call_args_list))
    ions = dftable["ion"].unique(maintain_order=True).to_list()
    assert ions == ["Fe I", "Fe II", "Fe III", "Fe IV"]
    assert len(axesorder) == len(ions)
    for callargs in mockplot.call_args_list:
        xarr, yarr = get_plot_xy(callargs)
        (labelprefix,) = (prefix for prefix in columnoflabel if callargs.kwargs["label"].startswith(prefix))
        dfsubplot = dftable.filter(pl.col("ion") == ions[axesorder.index(callargs.args[0])])
        if labelprefix == "Odd parity":
            dfsubplot = dfsubplot.filter(pl.col("odd_parity"))
        dfseries = dfsubplot.filter(pl.col(columnoflabel[labelprefix]).is_not_null())
        assert dfseries["level"].to_list() == xarr.astype(int).tolist()
        assert np.allclose(dfseries[columnoflabel[labelprefix]].to_numpy(), yarr, rtol=1e-12, atol=0.0)

    assert dftable.filter(pl.col("n_Floers_per_cm3").is_not_null())["ion"].unique().to_list() == ["Fe II"]


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
@pytest.mark.parametrize(
    ("xmode", "xcolumn", "timeargs"),
    [("time", "time_days", {"timedays": "270-275", "cell": 0}), ("velocity", "vel_r_mid_kmps", {"timestep": 40})],
)
def test_nltepops_time_or_velocity_write_data_gives_the_plotted_series(
    mockplot: mock.MagicMock,
    xmode: str,
    xcolumn: str,
    timeargs: dict[str, t.Any],
    tmp_path: Path,
    get_plot_xy: Callable[[t.Any], tuple[np.ndarray, np.ndarray]],
    read_data_file: Callable[[Path], pl.DataFrame],
) -> None:
    """The table has one row for each point of each series, and the columns ion and level name the series.

    Two models can have one name, thus the column modelpath names the model of each row.
    """
    at.nltepops.plot(
        argsraw=[],
        modelpath=modelpath,
        outputfile=tmp_path,
        x=xmode,
        ion_stages=[1, 2],
        levels=[0, 1],
        write_data=True,
        **timeargs,
    )

    dftable = read_data_file(tmp_path / "plotnltepops_Fe.txt")
    assert dftable["modelpath"].unique().to_list() == [str(modelpath)]
    serieskeys = [("Fe I", 0), ("Fe I", 1), ("Fe II", 0), ("Fe II", 1)]
    for callargs, (ion, level) in zip(mockplot.call_args_list, serieskeys, strict=True):
        xarr, yarr = get_plot_xy(callargs)
        dfseries = dftable.filter((pl.col("ion") == ion) & (pl.col("level") == level))
        assert dfseries.height == len(xarr) > 0
        assert np.allclose(dfseries[xcolumn].to_numpy(), xarr, rtol=1e-12, atol=0.0)
        assert np.allclose(dfseries["n_NLTE_per_cm3"].to_numpy(), yarr, rtol=1e-12, atol=0.0)


def test_nltepops_versus_time_write_data_gives_the_points_inside_xmax(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """The table held the timesteps after -xmax."""
    commonargs: dict[str, t.Any] = {
        "modelpath": modelpath,
        "x": "time",
        "timedays": "270-290",
        "cell": 0,
        "ion_stages": [2],
        "levels": [0],
        "write_data": True,
    }
    at.nltepops.plot(argsraw=[], outputfile=tmp_path / "all", **commonargs)
    dfall = read_data_file(tmp_path / "all" / "plotnltepops_Fe.txt")
    times = dfall["time_days"].to_list()
    assert len(times) > 3

    at.nltepops.plot(argsraw=[], outputfile=tmp_path, xmax=(times[1] + times[2]) / 2, **commonargs)

    dftable = read_data_file(tmp_path / "plotnltepops_Fe.txt")
    assert dftable["time_days"].to_list() == times[:2]


@pytest.mark.parametrize(
    ("departuremode", "W", "expectedlabel"),
    [
        (True, "2.0e-05", "CHIANTI NLTE with dilute blackbody"),
        (True, "0", "CHIANTI NLTE"),
        (False, "1e-3", "CHIANTI NLTE with dilute blackbody"),
    ],
)
def test_chianti_data_takes_the_quantity_of_the_axis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, departuremode: bool, W: str, expectedlabel: str
) -> None:
    """The CHIANTI coefficients become populations on the axis of the populations, and W sets the label."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    # the level map counts from 1, and the last level has the position of the superlevel
    (tmp_path / "data" / "ni_2-levelmap.txt").write_text("a 2D 1\nb 4F 2\nc 2F 5\n", encoding="utf-8")
    (tmp_path / "data" / "chianti_Ni_2_test.txt").write_text(
        f"ne = 1e5, Te = 6000, TR = 5000, W = {W}\n0.8 a 2D\n0.4 b 4F\n0.2 c 2F\n", encoding="utf-8"
    )
    dfpopthision = pl.DataFrame({
        "level": [0, 1, 2, 4],
        "config": ["a_2D", "b_4F", "d_2P", "superlevel"],
        "n_LTE_T_e_normed": [100.0, 40.0, 20.0, 10.0],
        "n_NLTE": [150.0, 30.0, 5.0, 1.0],
    })

    _, ax = plt.subplots()
    ((columnname, levels, values),) = plot_reference_data(
        ax, 28, 2, {"nne": 1e5, "Te": 6000.0, "TR": 5000.0, "W": 0.0}, dfpopthision, departuremode=departuremode
    )

    assert ax.get_lines()[0].get_label() == expectedlabel
    assert list(levels) == [0, 1]
    assert columnname == f"chianti_Ni_2_test_{'depcoeff_over_first' if departuremode else 'per_cm3'}"
    # the populations have the ratio 100 to 0.5 * 40, and the sum of the ARTIS populations of the two levels
    assert np.allclose(values, [1.0, 0.5] if departuremode else [150.0, 30.0], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("xmode", ["index", "velocity"])
def test_nltepops_leaves_out_an_element_that_fell_back_to_lte(
    xmode: str, tmp_path: Path, capsys: pytest.CaptureFixture[str], read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """An older ARTIS wrote -1 times the density for each excited level, which is no population."""
    dfpops = at.nltepops.read_nltepops(modelpath, timestep=40, modelgridindex=0)
    dffailed = dfpops.with_columns(
        n_NLTE=pl.when((pl.col("Z") == 26) & (pl.col("level") != 0)).then(-1e-15).otherwise(pl.col("n_NLTE"))
    )
    outputfile = tmp_path / "{elsymbol}.pdf"
    with mock.patch("artistools.nltepops.core.read_nltepops_cached", return_value=dffailed):
        at.nltepops.plot(
            argsraw=[],
            modelpath=modelpath,
            outputfile=outputfile,
            timestep=40,
            x=xmode,
            elements=["Fe", "Co"],
            ion_stages=[2],
            levels=[0, 1],
            write_data=True,
        )

    assert "ARTIS found no NLTE solution of Fe in one or more of the cells 0 at the timesteps 40" in " ".join(
        capsys.readouterr().err.split()
    )
    assert [path.name for path in tmp_path.glob("*.pdf")] == ["Co.pdf"]
    assert not read_data_file(tmp_path / "Co.txt").is_empty()


def test_nltepops_timestep_range_with_a_timestep_of_no_rows(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A range of timesteps plots each timestep with data, and names a timestep with no NLTE rows.

    The filter of the timestep kept only the header line for timestep 41, and that table had a String column for each
    value. The comparison of Z with a number then stopped the command.
    """
    dfempty = at.nltepops.read_nltepops(modelpath, timestep=41, modelgridindex=[0])
    assert dfempty.is_empty()
    assert dfempty.schema["Z"] == pl.Int64
    assert dfempty.schema["n_LTE"] == pl.Float64

    at.nltepops.plot(argsraw=[], modelpath=modelpath, outputfile=tmp_path, timestep="40-41")
    assert "No NLTE population data for Z=26 at timestep 41" in capsys.readouterr().out
    assert [path.name.split("_")[3] for path in tmp_path.glob("*.pdf")] == ["ts040"]


def test_nltepops_stops_before_the_first_figure_if_two_figures_get_one_path(tmp_path: Path) -> None:
    """Two timesteps of one name of the output stop the command before it draws, as in the other plot commands.

    The figure of the later timestep replaced the figure of the earlier timestep. Two names of one element must not
    stop the command, because they give one figure.
    """
    # the times of the timesteps 39 and 40 have the same first digit and the same exponent
    with (
        mock.patch("artistools.nltepops.plotnltepops.save_figure") as mocksavefigure,
        pytest.raises(ValueError, match=r"Two figures of this command get the path .*pops_3e\+02d\.pdf"),
    ):
        at.nltepops.plot(
            argsraw=[], modelpath=modelpath, outputfile=tmp_path / "pops_{timedays:.0e}d.pdf", timestep="39-40"
        )
    mocksavefigure.assert_not_called()

    at.nltepops.plot(argsraw=[], modelpath=modelpath, outputfile=tmp_path, timestep="40", elements=["Fe", "26"])
    assert len(list(tmp_path.glob("*.pdf"))) == 1
