import argparse
import io
import math
import os
import re
import shutil
import sys
import typing as t
from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path
from unittest import mock

import matplotlib.axes as mplax
import matplotlib.figure as mplfig
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import polars as pl
import polars.testing as pltest
import pytest

import artistools as at
from artistools.constants import km_to_cm
from artistools.estimators import plotestimators
from artistools.estimators import plotitems

if t.TYPE_CHECKING:
    from artistools.estimators.core import TimestepParts

modelpath = at.get_path("testdata") / "testmodel"
modelpath_classic_3d = at.get_path("testdata") / "test-classicmode_3d"
outputpath = at.get_path("testoutput")

PLOTLIST_FULL: t.Final = (
    [["initabundances", ["Fe", "Ni_stable", "Ni_56"]]],
    ["nne"],
    ["TR", ["_yscale", "linear"], ["_ymin", 1000], ["_ymax", 22000]],
    ["Te"],
    [["averageionisation", ["Fe", "Ni"]]],
    # one figure holds two ion population types, because the directive applies to one subplot only
    [["populations", ["Fe I", "Fe II", "Fe III", "Fe IV", "Fe V"]], ["ionpoptype", "elpop"]],
    [["populations", ["Co II", "Co III", "Co IV"]]],
    [["gamma_NT", ["Fe I", "Fe II", "Fe III", "Fe IV"]]],
    ["heating_dep", "heating_coll", "heating_bf", "heating_ff", ["_yscale", "linear"]],
    ["cooling_adiabatic", "cooling_coll", "cooling_fb", "cooling_ff", ["_yscale", "linear"]],
    [(pl.col("heating_coll") - pl.col("cooling_coll")).alias("collisional heating - cooling")],
)

PLOTLIST_IONS: t.Final = (
    [["initabundances", ["Fe", "Ni_stable", "Ni_56"]]],
    ["nne"],
    ["TR", ["_yscale", "linear"], ["_ymin", 1000], ["_ymax", 22000]],
    ["Te"],
    [["averageionisation", ["Fe"]]],
    [["populations", ["Fe I", "Fe II", "Fe III", "Fe IV", "Fe V"]], ["ionpoptype", "elpop"]],
    [["populations", ["Co II", "Co III", "Co IV"]]],
    ["heating_dep", "heating_coll", "heating_bf", "heating_ff", ["_yscale", "linear"]],
    ["cooling_adiabatic", "cooling_coll", "cooling_fb", "cooling_ff", ["_yscale", "linear"]],
)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_estimator_ymin_lets_the_other_side_follow_the_data(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """A _ymin of the plot list must not freeze the top of the axis far above the data.

    set_ylim turns the autoscaling of the whole axis off, thus applying _ymin before the series were
    drawn left the top at the value it held with no data on the axes.
    """
    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath,
        outputfile=tmp_path,
        timedays=260,
        plotlist=[["rho", ["_yscale", "log"], ["_ymin", 1e-18]]],
    )

    ydata = np.concatenate([
        np.asarray(callargs[0][2], dtype=float) for callargs in mockplot.call_args_list if len(callargs[0]) > 2
    ])
    ydata = ydata[np.isfinite(ydata)]
    ax = mockplot.call_args_list[0][0][0]
    ylo, yhi = ax.get_ylim()

    assert ylo == pytest.approx(1e-18, rel=1e-6, abs=0.0), "the requested floor must be applied"
    assert yhi < ydata.max() * 100, f"the top {yhi:.2e} is far above the data maximum {ydata.max():.2e}"


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_estimator_ymin_does_not_hide_the_whole_series(
    mockplot: mock.MagicMock, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """A fixed y limit of the plot list must give way when no data point would stay in view.

    The default plot list floors rho at 1e-16, and the density of the test model is below that, thus the
    panel drew nothing at all.
    """
    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath,
        outputfile=tmp_path,
        timedays=260,
        plotlist=[["rho", ["_yscale", "log"], ["_ymin", 1e-16]]],
    )

    ydata = np.concatenate([
        np.asarray(callargs[0][2], dtype=float) for callargs in mockplot.call_args_list if len(callargs[0]) > 2
    ])
    ydata = ydata[np.isfinite(ydata)]
    assert ydata.size > 0
    assert ydata.max() < 1e-16, "the test needs a model of a density below the floor of the plot list"

    assert "below the requested minimum" in capsys.readouterr().err

    # the floor must never be applied, because set_ylim accepts a bottom above the top and then turns
    # the axis upside down, and a later autoscale keeps that direction
    assert not mockplot.call_args_list[0][0][0].yaxis_inverted(), "the panel is drawn upside down"

    # the axes that the mock recorded must show the data, and not the empty range below the floor
    ax = mockplot.call_args_list[0][0][0]
    ylo, yhi = ax.get_ylim()
    assert ylo <= ydata.min(), f"the lowest point {ydata.min():.2e} is below the axis at {ylo:.2e}"
    assert ydata.max() <= yhi, f"the highest point {ydata.max():.2e} is above the axis at {yhi:.2e}"


# the order of the keys is the order of the plot calls
@pytest.mark.parametrize(
    ("timeselection", "expectedvals"),
    [
        pytest.param(
            {"timedays": 300},
            {
                "init_fe": 0.10000000149011612,
                "init_nistable": 0.0,
                "init_ni56": 0.8999999761581421,
                "nne": 794211.0,
                "TR": 6932.45,
                "Te": 5776.620000000001,
                "averageionisation_Fe": 1.9453616269532485,
                "averageionisation_Ni": 1.970637712188408,
                "populations_FeI": 4.801001667392128e-05,
                "populations_FeII": 0.350781150587666,
                "populations_FeIII": 0.3951266859004141,
                "populations_FeIV": 0.21184950941623004,
                "populations_FeV": 0.042194644079016,
                # the Co subplot takes the default ionpoptype of absolute, thus it gives a number density
                "populations_CoII": 2792.0,
                "populations_CoIII": 12700.0,
                "populations_CoIV": 11170.0,
                "gamma_NT_FeI": 7.571e-06,
                "gamma_NT_FeII": 3.711e-06,
                "gamma_NT_FeIII": 2.762e-06,
                "gamma_NT_FeIV": 1.702e-06,
                "heating_dep": 6.56117e-10,
                "heating_coll": 2.37823e-09,
                "heating_bf": 1.27067e-13,
                "heating_ff": 1.86474e-16,
                "cooling_adiabatic": 9.72392e-13,
                "cooling_coll": 3.02786e-09,
                "cooling_fb": 4.82714e-12,
                "cooling_ff": 1.62999e-13,
                "collisional heating - cooling": -6.4962990e-10,
            },
            id="timedays_300",
        ),
        # each value is the mean with the weight of the cell volume times the timestep duration
        pytest.param(
            {"timestep": "50-54"},
            {
                "init_fe": 0.10000000149011612,
                "init_nistable": 0.0,
                "init_ni56": 0.8999999761581421,
                "nne": 810901.0995481587,
                "TR": 6932.335907807973,
                "Te": 5784.328531336313,
                "averageionisation_Fe": 1.9466081771665944,
                "averageionisation_Ni": 1.967397635974239,
                "populations_FeI": 4.6736117137644576e-05,
                "populations_FeII": 0.35028115839743507,
                "populations_FeIII": 0.39508757474300094,
                "populations_FeIV": 0.2122008455814273,
                "populations_FeV": 0.0423836836337351,
                # the Co subplot takes the default ionpoptype of absolute, thus it gives a number density
                "populations_CoII": 2891.245944314228,
                "populations_CoIII": 13177.379472537568,
                "populations_CoIV": 11617.863948679813,
                "gamma_NT_FeI": 7.739288324723703e-06,
                "gamma_NT_FeII": 3.7938615704223145e-06,
                "gamma_NT_FeIII": 2.823952204401649e-06,
                "gamma_NT_FeIV": 1.7402778791153345e-06,
                "heating_dep": 6.845760482077562e-10,
                "heating_coll": 2.476640488323009e-09,
                "heating_bf": 1.290929935905223e-13,
                "heating_ff": 2.1215573636698912e-16,
                "cooling_adiabatic": 1.0000753320736445e-12,
                "cooling_coll": 3.154455767453852e-09,
                "cooling_fb": 5.03282598302689e-12,
                "cooling_ff": 1.701755526024579e-13,
                "collisional heating - cooling": -6.77815279130843e-10,
            },
            id="timesteps_50_54_averaged",
        ),
    ],
)
@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
@pytest.mark.benchmark
def test_estimator_snapshot(
    mockplot: mock.MagicMock, tmp_path: Path, timeselection: dict[str, t.Any], expectedvals: dict[str, float]
) -> None:
    plotlist = PLOTLIST_FULL

    at.estimators.plot(argsraw=[], modelpath=modelpath, plotlist=plotlist, outputfile=tmp_path, **timeselection)
    xarr = [0.0, 4000.0]
    for x in mockplot.call_args_list:
        assert np.allclose(xarr, x[0][1], rtol=1e-3, atol=1e-3)

    assert len(expectedvals) == len(mockplot.call_args_list)
    yvals = {
        varname: callargs[0][2] for varname, callargs in zip(expectedvals.keys(), mockplot.call_args_list, strict=False)
    }

    print({key: yarr[1] for key, yarr in yvals.items()})

    for varname, expectedval in expectedvals.items():
        assert np.allclose([expectedval, expectedval], yvals[varname], rtol=0.001, atol=0.0), (
            varname,
            expectedval,
            yvals[varname][1],
        )


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_estimator_snapshot_classic_3d(mockplot: mock.MagicMock) -> None:
    plotlist = PLOTLIST_IONS

    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        markers=True,
        plotlist=plotlist,
        outputfile=outputpath / "test_estimator_snapshot_classic_3d.pdf",
        timedays=4,
    )

    # order of keys is important
    # the values changed when the x binning stopped the drop of the cell at the minimum x value. init_nistable changed
    # when Stable Ni left out Ni57 as well as Ni56
    expected_yvals_mean = {
        "init_fe": 0.015814311802387238,
        "init_nistable": 0.007995937950909138,
        "init_ni56": 0.051117077469825745,
        "nne": 14852512768.0,
        "TR": 19079.78515625,
        "Te": 71268.359375,
        "averageionisation_Fe": 3.055755138397217,
        "populations_FeI": 5.362183365449527e-16,
        "populations_FeII": 0.00019352462550159544,
        "populations_FeIII": 0.06814975291490555,
        "populations_FeIV": 0.8073020577430725,
        "populations_FeV": 0.12433895468711853,
        # the Co subplot takes the default ionpoptype of absolute, thus it gives a number density
        "populations_CoII": 258420.234375,
        "populations_CoIII": 3356819.75,
        "populations_CoIV": 1119509120.0,
        "heating_dep": 2.559114818723174e-06,
        "heating_coll": 0.0002118289703503251,
        "heating_bf": 2.1746404854638968e-06,
        "heating_ff": 5.587692530895083e-10,
        "cooling_adiabatic": 1.2879886046590627e-10,
        "cooling_coll": 4.351998359197751e-05,
        "cooling_fb": 9.605032857962215e-08,
        "cooling_ff": 6.669354513100245e-10,
    }

    expected_yvals_std = {
        "init_fe": 0.03864092379808426,
        "init_nistable": 0.020419327542185783,
        "init_ni56": 0.13668806850910187,
        "nne": 54105763840.0,
        "TR": 8786.4306640625,
        "Te": 53253.1875,
        "averageionisation_Fe": 0.36672845482826233,
        "populations_FeI": 1.0549461627071093e-14,
        "populations_FeII": 0.0039639282040297985,
        "populations_FeIII": 0.2204248011112213,
        "populations_FeIV": 0.31659460067749023,
        "populations_FeV": 0.261174738407135,
        "populations_CoII": 2369084.0,
        "populations_CoIII": 19128034.0,
        "populations_CoIV": 4299308032.0,
        "heating_dep": 2.440772732370533e-05,
        "heating_coll": 0.004782144911587238,
        "heating_bf": 4.8423054977320135e-05,
        "heating_ff": 3.5524865271696626e-09,
        "cooling_adiabatic": 1.214427669538054e-09,
        "cooling_coll": 0.0009417609544470906,
        "cooling_fb": 2.126975687133381e-06,
        "cooling_ff": 7.287984438164585e-09,
    }

    plot_calls_markers = mockplot.call_args_list[1::2]
    assert len(expected_yvals_mean) == len(plot_calls_markers)

    yvals_mean = {
        varname: float(np.array(callargs[0][2]).mean())
        for varname, callargs in zip(expected_yvals_mean.keys(), plot_calls_markers, strict=True)
    }
    print(f"{yvals_mean=}")

    yvals_std = {
        varname: float(np.array(callargs[0][2]).std())
        for varname, callargs in zip(expected_yvals_std.keys(), plot_calls_markers, strict=True)
    }
    print(f"{yvals_std=}")

    for varname, expectedmean in expected_yvals_mean.items():
        assert np.isclose(expectedmean, yvals_mean[varname], rtol=0.01, atol=0.0), (
            varname,
            expectedmean,
            yvals_mean[varname],
        )
    for varname, expectedstd in expected_yvals_std.items():
        assert np.isclose(expectedstd, yvals_std[varname], rtol=0.01, atol=0.0), (
            varname,
            expectedstd,
            yvals_std[varname],
        )


def test_xbins_gives_the_number_of_bins() -> None:
    """-xbins N divides the x range into N bins. It gave N edges, thus N - 1 bins, before."""
    for xbins in (5, 10):
        xvalues, xlimits = get_binned_xvalues_and_limits(xbins)

        # the middle points of two bins beside each other lie one width apart, and N bins divide the
        # range of the axis. An empty bin gives a gap of two widths, and each end gives half of one
        expectedwidth = (xlimits[1] - xlimits[0]) / xbins
        widths = np.diff(xvalues)
        assert np.isclose(widths, expectedwidth).any(), xbins
        assert np.isclose(widths[-1], expectedwidth / 2.0), xbins


def test_xbins_below_minus_one_selects_automatic_bins() -> None:
    """Every negative -xbins selects automatic bins, as it did before commit b4365703.

    A check for zero also refused every value below -1, thus a script that gave -xbins -2 stopped.
    """
    xvalues_minus1, _ = get_binned_xvalues_and_limits(-1)
    xvalues_minus2, _ = get_binned_xvalues_and_limits(-2)

    assert np.array_equal(xvalues_minus1, xvalues_minus2)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_xbins_zero_draws_the_points_alone(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """-xbins 0 draws every point and no average line, as it did before commit b4365703.

    A later check refused the value, thus a script that gave -xbins 0 stopped.
    """
    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        plotlist=[["Te", "TR"]],
        timedays=4,
        xbins=0,
        outputfile=tmp_path / "test_xbins_zero.pdf",
    )

    seriescalls = [call for call in mockplot.call_args_list if len(call.args) >= 3 and np.ndim(call.args[1]) > 0]
    assert len(seriescalls) == 2, "one call of markers for each series, and no call of a line"
    assert all(call.kwargs.get("linestyle") == "None" for call in seriescalls)
    assert all(call.kwargs.get("marker") for call in seriescalls)

    # the legend reads the label of the markers, because no line carries it
    assert all(call.kwargs.get("label") for call in seriescalls)


def test_automatic_xbins_with_one_x_value() -> None:
    """Automatic bins for data of one x value draw finite values. Before, the equal edges made cut() raise an error."""
    drawnyvalues: list[npt.NDArray[np.float64]] = []
    realplot = mplax.Axes.plot

    def spyplot(self: mplax.Axes, *args: t.Any, **kwargs: t.Any) -> t.Any:
        if len(args) >= 2 and np.ndim(args[1]) > 0:
            drawnyvalues.append(np.asarray(args[1], dtype=np.float64))
        return realplot(self, *args, **kwargs)

    with mock.patch.object(mplax.Axes, "plot", spyplot):
        at.estimators.plot(
            argsraw=[],
            modelpath=modelpath,
            plotlist=[["Te"]],
            modelgridindex="0",
            timestep="10-20",
            x="velocity",
            xbins=-1,
            outputfile=outputpath / "test_automatic_xbins_with_one_x_value.pdf",
        )

    assert drawnyvalues
    assert all(np.isfinite(yvalues).all() for yvalues in drawnyvalues)


def get_binned_xvalues_and_limits(xbins: int) -> tuple[npt.NDArray[np.float64], tuple[float, float]]:
    """Return the x values that one plot of binned estimators draws, and the limits of its x axis."""
    drawn: list[npt.NDArray[np.float64]] = []
    limits: list[tuple[float, float]] = []
    realplot, realxlim = mplax.Axes.plot, mplax.Axes.set_xlim

    def spyplot(self: mplax.Axes, *args: t.Any, **kwargs: t.Any) -> t.Any:
        if len(args) >= 2 and np.ndim(args[0]) > 0:
            drawn.append(np.asarray(args[0], dtype=np.float64))
        return realplot(self, *args, **kwargs)

    def spyxlim(self: mplax.Axes, *args: t.Any, **kwargs: t.Any) -> t.Any:
        limits.append((float(args[0]), float(args[1])))
        return realxlim(self, *args, **kwargs)

    with mock.patch.object(mplax.Axes, "plot", spyplot), mock.patch.object(mplax.Axes, "set_xlim", spyxlim):
        at.estimators.plot(
            argsraw=[],
            modelpath=modelpath_classic_3d,
            plotlist=[["Te"]],
            timedays=4,
            xbins=xbins,
            outputfile=outputpath / f"test_xbins_{xbins}.pdf",
        )

    return drawn[0], limits[0]


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_a_binned_line_reaches_the_edge_of_the_data(mockplot: mock.MagicMock) -> None:
    """A line of binned values reaches both edges of the data, and not the middle of the outer bins.

    The line ran through the middle of each bin, thus it stopped half a bin short of the highest x
    value that the plot shows. A model of many cells gave a gap of one part in fifty of the axis.
    """
    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        plotlist=[["Te"]],
        timedays=4,
        xbins=10,
        outputfile=outputpath / "test_binned_line_reaches_the_edge.pdf",
    )

    xvalues = np.array(mockplot.call_args_list[0].args[1], dtype=float)
    assert xvalues.size > 2

    # the velocity of the x axis starts the line at zero, thus the low end reaches past the data
    assert xvalues[0] == 0

    # the bins divide the range of the axis, thus the line ends at the upper limit of the axis
    ax = mockplot.call_args_list[0].args[0]
    assert xvalues[-1] == pytest.approx(ax.get_xlim()[1])


def test_a_binned_line_with_empty_bins_ends_at_the_edge_of_its_bin() -> None:
    """A gap of empty bins before the last bin must not set the width of the end of the line.

    The line took half of the space between its last two points as the half width of a bin. Bins 0 and 24 of a cone
    held the data alone, thus the line ran twelve bins past the edge of the data.
    """
    from artistools.estimators.plotestimators import draw_series

    dflinepoints = pl.DataFrame({
        "xvalue_binned": [0.5, 9.5],
        "yvalue_binned": [1.0, 2.0],
        "yvalue_binned_min": [1.0, 2.0],
        "yvalue_binned_max": [1.0, 2.0],
    })
    ax = mplfig.Figure().add_subplot()
    args = argparse.Namespace(xbins=10, markers=False)
    draw_series(dflinepoints, None, ax, label=None, args=args, xbinwidth=1.0)

    assert np.allclose(ax.get_lines()[0].get_xdata(), [0.0, 0.5, 9.5, 10.0])


def test_a_velocity_line_with_no_value_in_the_inner_cells_does_not_go_to_zero() -> None:
    """A velocity line of the inner cell goes to zero. A line that starts further out stops at its first point.

    Each velocity line went to zero. Thus a series with no value in the inner cells drew a flat line over these cells,
    and so did each line of a selection of outer cells. The inner cells of a 3D grid have a vel_r_min of some hundred
    cm/s from rounding, e.g. each cell of the half axis -x, and their lines go to zero also.
    """
    args = argparse.Namespace(logscalex=False)

    def get_zerostartx(estimators: pl.LazyFrame) -> float | None:
        zerostartquery = plotestimators.get_zero_start_query("velocity", estimators, args)
        assert zerostartquery is not None
        zerostartx: float | None = zerostartquery.collect().item()
        return zerostartx

    estimators = pl.LazyFrame({
        "vel_r_min": [0.0, 566.0, 1.0e8, 2.0e8],
        "vel_r_max": [1.0e8, 1.0e8, 2.0e8, 3.0e8],
        "xvalue_binned": [499.0, 500.0, 1500.0, 2500.0],
    })
    zerostartx = get_zerostartx(estimators)
    assert zerostartx == pytest.approx(500.0, rel=0.0, abs=0.0)
    assert get_zerostartx(estimators.filter(pl.col("vel_r_min") > 0.0)) == zerostartx
    assert get_zerostartx(estimators.filter(pl.col("vel_r_min") > 1.0e6)) is None

    innerline = pl.DataFrame({"xvalue_binned": [500.0, 1500.0], "yvalue_binned": [5.0, 6.0]})
    outerline = pl.DataFrame({"xvalue_binned": [1500.0], "yvalue_binned": [7.0]})
    assert plotestimators.extend_line_to_its_ends(innerline, zerostartx, None)["xvalue_binned"].to_list() == [
        0.0,
        500.0,
        1500.0,
    ]
    assert plotestimators.extend_line_to_its_ends(outerline, zerostartx, None)["xvalue_binned"].to_list() == [1500.0]
    assert plotestimators.extend_line_to_its_ends(innerline, None, None)["xvalue_binned"].to_list() == [500.0, 1500.0]


def test_a_line_of_one_point_has_a_marker() -> None:
    """One outer shell gives a velocity line of one point, which has no length. Thus the plot showed no data."""
    args = argparse.Namespace(markers=False)
    for pointcount, hasmarker in ((1, True), (2, False)):
        yvalues = [5000.0] * pointcount
        dflinepoints = pl.DataFrame({
            "xvalue_binned": [1400.0 + 100.0 * index for index in range(pointcount)],
            "yvalue_binned": yvalues,
            "yvalue_binned_min": yvalues,
            "yvalue_binned_max": yvalues,
        })
        fig, ax = plt.subplots()
        plotestimators.draw_series(dflinepoints, None, ax, "Te", args, zerostartx=500.0)
        (line,) = ax.lines
        assert (line.get_marker() == ".") is hasmarker
        plt.close(fig)


def test_histogram_breaks_the_line_at_a_gap_between_bins() -> None:
    """--histogram draws each bin across its edges, and a gap between two bins breaks the line and the area."""
    from artistools.estimators.plotestimators import draw_series

    dflinepoints = pl.DataFrame({
        "xbin_lower": [0.0, 1.0, 3.0],
        "xbin_upper": [1.0, 2.0, 4.0],
        "xvalue_binned": [0.5, 1.5, 3.5],
        "yvalue_binned": [1.0, 2.0, 3.0],
        "yvalue_binned_min": [0.5, 1.5, 2.5],
        "yvalue_binned_max": [1.5, 2.5, 3.5],
    })
    ax = mplfig.Figure().add_subplot()
    draw_series(dflinepoints, None, ax, label=None, args=argparse.Namespace(markers=False), xbinwidth=1.0)

    line = ax.get_lines()[0]
    nan = np.nan
    assert np.allclose(line.get_xdata(), [0.0, 1.0, 1.0, 2.0, nan, 3.0, 4.0], equal_nan=True)
    assert np.allclose(line.get_ydata(), [1.0, 1.0, 2.0, 2.0, nan, 3.0, 3.0], equal_nan=True)
    # fill_between makes one polygon for each continuous part of the line
    assert len(ax.collections[0].get_paths()) == 2


def get_logscalex_args(**kwargs: t.Any) -> argparse.Namespace:
    """Return the arguments that get_xlist reads for a plot with --logscalex."""
    defaults = {"xmin": None, "xmax": None, "xbins": None, "markers": False, "colorbyion": False}
    return argparse.Namespace(**(defaults | {"modelgridindex": None, "histogram": False, "logscalex": True} | kwargs))


def get_log_estimators(xvalues: Sequence[float]) -> pl.LazyFrame:
    """Return one timestep of estimators with the given x values in the column rho."""
    return pl.LazyFrame({"timestep": [0] * len(xvalues), "modelgridindex": list(range(len(xvalues))), "rho": xvalues})


def test_velocity_of_a_shell_does_not_depend_on_the_length_of_the_frame() -> None:
    """A shell has the same x value in a frame of one row and in a frame of many rows.

    polars divided a long column and a short column by different methods. The two quotients of a shell then differed in
    the last bit. Thus a group_by of a model with many timesteps split the shell into two points.
    """
    velocities = pl.Series("vel_r_mid", np.linspace(1.0e8, 3.0e9, 200), dtype=pl.Float32)
    args = argparse.Namespace(
        xmin=None, xmax=None, xbins=None, markers=False, colorbyion=False, modelgridindex=None, histogram=False
    )

    def get_xvalues(vel_r_mid: pl.Series) -> list[float]:
        estimators = pl.LazyFrame({"timestep": 0, "modelgridindex": range(len(vel_r_mid)), "vel_r_mid": vel_r_mid})
        _, _, _, dfplot, _, _ = plotestimators.get_xlist("velocity", estimators, None, argparse.Namespace(**vars(args)))
        return dfplot.collect().get_column("xvalue").to_list()

    assert get_xvalues(velocities) == [
        get_xvalues(velocities[index : index + 1])[0] for index in range(len(velocities))
    ]


def test_logscalex_bins_have_equal_widths_in_log_x() -> None:
    """A log axis needs bins with a constant ratio of the edges, and a centre at the geometric mean of the edges."""
    args = get_logscalex_args(xbins=3, histogram=True)
    _, _, _, dfplot, _, xlimits = plotestimators.get_xlist(
        "rho", get_log_estimators([1.0, 20.0, 300.0, 1000.0]), None, args
    )
    dfbins = dfplot.select("xbin_lower", "xbin_upper", "xvalue_binned").unique().sort("xbin_lower").collect()

    assert np.allclose(dfbins["xbin_lower"], [1.0, 10.0, 100.0])
    assert np.allclose(dfbins["xbin_upper"], [10.0, 100.0, 1000.0])
    assert np.allclose(dfbins["xvalue_binned"], [10.0**0.5, 10.0**1.5, 10.0**2.5])
    assert np.allclose(xlimits, (1.0, 1000.0))


def test_logscalex_automatic_bins_take_the_largest_interval_in_log_x() -> None:
    """The automatic bins of a log axis divide ln(x). A linear interval gives one bin to the lowest decades."""
    args = get_logscalex_args(xbins=-1)
    plotestimators.get_xlist("rho", get_log_estimators([1.0, 10.0, 100.0, 1000.0, 10000.0, 30000.0]), None, args)
    assert args.xbins == 4


def test_logscalex_bin_centre_of_very_small_x_values() -> None:
    """The product of the two edges of a bin underflows to zero, and the square root of each edge does not."""
    args = get_logscalex_args(xbins=1)
    _, _, _, dfplot, _, _ = plotestimators.get_xlist("rho", get_log_estimators([1.0e-200, 1.0e-180]), None, args)
    assert np.allclose(dfplot.collect()["xvalue_binned"], 1.0e-190, rtol=1e-9, atol=0.0)


def test_logscalex_automatic_bins_of_more_than_308_decades() -> None:
    """The ratio of the two limits overflows to infinity, and the difference of their logarithms does not."""
    args = get_logscalex_args(xbins=-1)
    plotestimators.get_xlist("rho", get_log_estimators([1.0e-200, 1.0e-100, 1.0e200]), None, args)
    assert args.xbins == 25


def test_logscalex_bin_width_of_more_than_308_decades() -> None:
    """The ratio of the two limits overflows to infinity, and the bin width of the line ends must stay finite.

    A velocity line starts from zero on a linear axis. A log axis does not show zero, thus the line starts elsewhere.
    """
    figuredata = mock.MagicMock(xlimits=(1.0e-200, 1.0e200), zerostartx=None)
    _, xbinwidth = plotestimators.get_line_ends(figuredata, argparse.Namespace(x="velocity", xbins=2, logscalex=True))
    assert plotestimators.get_zero_start_query("velocity", pl.LazyFrame(), argparse.Namespace(logscalex=True)) is None
    assert xbinwidth is not None
    assert np.isclose(xbinwidth, 200.0 * math.log(10.0))


def test_logscalex_leaves_out_x_values_at_or_below_zero(capsys: pytest.CaptureFixture[str]) -> None:
    """A log axis cannot show zero. The plot leaves out these points, and a cumulative sum still reads them."""
    args = get_logscalex_args()
    xlist, _, _, dfplot, dffullrange, xlimits = plotestimators.get_xlist(
        "rho", get_log_estimators([-1.0, 0.0, 2.0, 8.0]), None, args
    )

    assert xlist == [2.0, 8.0]
    assert dfplot.collect().height == 2
    assert dffullrange.collect().height == 4
    assert xlimits == (2.0, 8.0)
    assert "2 of the 4 pairs" in " ".join(capsys.readouterr().err.split())


def test_logscalex_ignores_a_limit_at_or_below_zero(capsys: pytest.CaptureFixture[str]) -> None:
    """A limit at zero is usual on a linear axis. The bins cannot start from it, thus the data give the limit."""
    args = get_logscalex_args(xmin=0.0, xbins=1)
    *_, xlimits = plotestimators.get_xlist("rho", get_log_estimators([2.0, 8.0]), None, args)

    assert xlimits == (2.0, 8.0)
    assert "--xmin" in capsys.readouterr().err


def test_logscalex_histogram_limit_keeps_the_cell_with_an_edge_at_zero() -> None:
    """The inner cell of a model starts at zero. The axis starts at its midpoint, thus the plot keeps that cell.

    The axis started at the next edge above zero, and that limit cut the full inner cell from the plot.
    """
    estimators = pl.LazyFrame({
        "timestep": [0, 0],
        "modelgridindex": [0, 1],
        "vel_r_min": [0.0, 1.0e8],
        "vel_r_mid": [0.5e8, 1.5e8],
        "vel_r_max": [1.0e8, 2.0e8],
    })
    *_, xlimits = plotestimators.get_xlist("velocity", estimators, None, get_logscalex_args(histogram=True))
    assert np.allclose(xlimits, (500.0, 2000.0), rtol=1e-9, atol=0.0)


def test_logscalex_line_ends_at_the_bin_edges_in_log_x() -> None:
    """The ends of a binned line reach the outer edges of the bins, which are at a constant ratio on a log axis."""
    dflinepoints = pl.DataFrame({"xvalue_binned": [10.0**0.5, 10.0**1.5], "yvalue_binned": [1.0, 2.0]})
    extended = plotestimators.extend_line_to_its_ends(
        dflinepoints, zerostartx=None, xbinwidth=math.log(10.0), logxbins=True
    )
    assert np.allclose(extended["xvalue_binned"], [1.0, 10.0**0.5, 10.0**1.5, 100.0])


def test_histogram_of_one_x_value_takes_the_extent_of_the_cell() -> None:
    """A bin of a range of zero width has no width, thus the step takes the velocity range of the cell.

    -xbins 1 for one cell gave two equal edges, and the histogram had a step of zero width.
    """
    estimators = pl.LazyFrame({
        "timestep": [0, 0],
        "modelgridindex": [3, 3],
        "vel_r_min": [1.0e8, 1.0e8],
        "vel_r_mid": [1.5e8, 1.5e8],
        "vel_r_max": [2.0e8, 2.0e8],
    })
    args = argparse.Namespace(
        xmin=None, xmax=None, xbins=1, markers=False, colorbyion=False, modelgridindex=None, histogram=True
    )
    _, _, _, dfplot, _, xlimits = plotestimators.get_xlist("velocity", estimators, None, args)
    dfedges = dfplot.select("xbin_lower", "xbin_upper").unique().collect()
    assert dfedges.height == 1
    assert np.allclose(dfedges.row(0), (1000.0, 2000.0), rtol=1e-9, atol=0.0)
    assert np.allclose(xlimits, (1000.0, 2000.0), rtol=1e-9, atol=0.0)


def test_histogram_x_limits_keep_the_cells_with_no_value() -> None:
    """The x axis of a histogram reaches the outer edges of all the cells, also of a cell where a series has no value.

    The limits came from the bins of the series, thus a series with no value in its outer cell shrank the axis.
    """
    estimators = pl.LazyFrame({
        "timestep": [0, 0, 0],
        "modelgridindex": [0, 1, 2],
        "vel_r_min": [0.0, 1.0e8, 2.0e8],
        "vel_r_mid": [0.5e8, 1.5e8, 2.5e8],
        "vel_r_max": [1.0e8, 2.0e8, 3.0e8],
        "Te": [5000.0, 6000.0, None],
    })
    args = argparse.Namespace(
        xmin=None, xmax=None, xbins=None, markers=False, colorbyion=False, modelgridindex=None, histogram=True
    )
    *_, xlimits = plotestimators.get_xlist("velocity", estimators, None, args)
    assert np.allclose(xlimits, (0.0, 3000.0), rtol=1e-9, atol=0.0)


def test_histogram_smooths_each_run_of_adjacent_bins_alone() -> None:
    """A filter must not mix the values of the bins on the two sides of a gap.

    A run that is shorter than the window of the Savitzky-Golay filter keeps its values, and gives no error.
    """
    from artistools.estimators.plotestimators import get_line_points

    dfseries = pl.LazyFrame({
        "xvalue_binned": [0.5, 1.5, 3.5, 4.5],
        "xbin_lower": [0.0, 1.0, 3.0, 4.0],
        "xbin_upper": [1.0, 2.0, 4.0, 5.0],
        "yvalue": [1.0, 1.0, 100.0, 100.0],
        "celltsweight": [1.0, 1.0, 1.0, 1.0],
    })
    for filterargs in ({"filtermovingavg": 2, "filtersavgol": None}, {"filtermovingavg": 0, "filtersavgol": (3, 1)}):
        dflinepoints = get_line_points(dfseries, argparse.Namespace(**filterargs)).collect()
        assert np.allclose(dflinepoints["yvalue_binned"], [1.0, 1.0, 100.0, 100.0], rtol=1e-9, atol=0.0), filterargs


def test_histogram_of_a_line_slice_takes_the_edges_of_the_cells(capsys: pytest.CaptureFixture[str]) -> None:
    """A line slice plots against vel_x_mid_on_c, and --histogram refused that axis with no -xbins."""
    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        outputfile=at.get_path("testoutput"),
        timestep="10",
        plotlist=[["Te"]],
        slice="z=0,y=0",
        histogram=True,
        print_data=True,
    )
    output = capsys.readouterr().out
    headerstart = output.rindex("\n", 0, output.index(" vel_x_mid_on_c ")) + 1
    dftable = pl.read_csv(io.StringIO(output[headerstart:].split("\n\n", 1)[0]), separator=" ")
    lower = dftable["vel_x_mid_on_c_lower"].to_numpy()
    upper = dftable["vel_x_mid_on_c_upper"].to_numpy()
    # the float32 edges of adjacent cells differ by a rounding error
    assert np.allclose(lower[1:], upper[:-1], rtol=0.0, atol=1e-4 * np.min(upper - lower))
    assert (upper > lower).all()


def test_histogram_joins_edges_with_a_rounding_error_near_zero() -> None:
    """Two float32 edges near zero differ by 1e-8, and a relative tolerance broke the line there."""
    from artistools.estimators.plotestimators import get_histogram_steps

    dflinepoints = pl.DataFrame({
        "xbin_lower": [-0.02, 0.0],
        "xbin_upper": [-1e-8, 0.02],
        "xvalue_binned": [-0.01, 0.01],
        "yvalue_binned": [1.0, 2.0],
        "yvalue_binned_min": [1.0, 2.0],
        "yvalue_binned_max": [1.0, 2.0],
    })
    assert not get_histogram_steps(dflinepoints)["xvalue_binned"].is_nan().any()


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_histogram_shows_the_velocity_range_of_each_shell(
    mockplot: mock.MagicMock, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A 1D model with no bins gives each shell a step from its inner velocity to its outer velocity.

    The x axis then reaches the inner edge of the first shell and the outer edge of the last shell, and not their
    middles.
    """
    at.estimators.plot(
        argsraw=[],
        modelpath=CLASSIC1DPATH,
        classicartis=True,
        outputfile=tmp_path,
        timestep="30",
        plotlist=[["Te"]],
        histogram=True,
        print_data=True,
    )
    output = capsys.readouterr().out
    headerstart = output.rindex("\n", 0, output.index(" velocity_kmps ")) + 1
    dftable = pl.read_csv(io.StringIO(output[headerstart:].split("\n\n", 1)[0]), separator=" ")
    lower = dftable["velocity_kmps_lower"].to_numpy()
    upper = dftable["velocity_kmps_upper"].to_numpy()
    assert lower[0] == 0
    assert np.allclose(lower[1:], upper[:-1], rtol=1e-6, atol=0.0)
    assert ((lower < dftable["velocity_kmps"].to_numpy()) & (dftable["velocity_kmps"].to_numpy() < upper)).all()

    ax = mockplot.call_args_list[0].args[0]
    assert np.allclose(ax.get_xlim(), (0.0, upper[-1]), rtol=1e-6, atol=0.0)
    assert np.allclose(mockplot.call_args_list[0].args[1], np.column_stack([lower, upper]).ravel(), rtol=1e-6, atol=0)


def test_half_axis_description_holds_the_centre_cell_of_an_odd_grid() -> None:
    """The text of a half line of cells on an odd grid gives the centre cell, which the selection holds.

    The centre cell of an odd grid lies from -Δ/2 to Δ/2, where Δ is the width of a cell. get_profile_along_axis
    selects it for both half-axes. The text of the + half-axis started at Δ/2.
    """
    modelmeta = {
        "dimensions": 3,
        "vmax_cmps": 0.1 * at.constants.C_cm_per_s,
        "ncoordgridx": 11,
        "ncoordgridy": 11,
        "ncoordgridz": 11,
    }
    for axis, axisrange in (("+z", "-0.009091c ≤ z < 0.1c"), ("-z", "-0.1c ≤ z < 0.009091c")):
        args = argparse.Namespace(slice=None, projection=None, dimensionreduce=1, axis=axis, readonlymgi="alongaxis")
        assert axisrange in at.estimators.core.get_cell_selection_description(args, modelmeta), axis


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_estimator_snapshot_classic_3d_x_axis(mockplot: mock.MagicMock) -> None:
    plotlist = PLOTLIST_IONS

    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        plotlist=plotlist,
        outputfile=outputpath / "test_estimator_snapshot_classic_3d_x_axis.pdf",
        timedays=4,
        readonlymgi="alongaxis",
        axis="+x",
    )

    # order of keys is important
    # the values changed when select_cells_along_axis started to give the estimators the zero-based
    # modelgridindex. The one-based inputcellid selected the neighbour of each intended cell before.
    # They changed again when the axis profile started to keep the innermost cell, whose pos_min is
    # zero on the positive axis. The old filter pos_min > 0 dropped that cell from every mean.
    # init_nistable changed when Stable Ni left out Ni57 as well as Ni56.
    expectedvals = {
        "init_fe": 0.030691306495330833,
        "init_nistable": 0.022266366380631175,
        "init_ni56": 0.3625203213639654,
        "nne": 138785511355.11838,
        "TR": 32679.133463541668,
        "Te": 49283.68359375,
        "averageionisation_Fe": 3.5216503938039145,
        "populations_FeI": 2.5604762125407237e-24,
        "populations_FeII": 1.3273970472709221e-13,
        "populations_FeIII": 7.15164795263741e-05,
        "populations_FeIV": 0.47807180327557336,
        "populations_FeV": 0.5218229725433048,
        # the Co subplot takes the default ionpoptype of absolute, thus it gives a number density
        "populations_CoII": 5.306875965916498,
        "populations_CoIII": 387430.00000003097,
        "populations_CoIV": 12652086816.000006,
        "heating_dep": 2.2832464959235988e-14,
        "heating_coll": 0.0,
        "heating_bf": 7.490066713015075e-16,
        "heating_ff": 3.7438500580976916e-18,
        "cooling_adiabatic": 1.617221173361486e-14,
        "cooling_coll": 1.7812333777430962e-14,
        "cooling_fb": 2.8139667559446467e-17,
        "cooling_ff": 1.1622199729222756e-17,
    }

    assert len(expectedvals) == len(mockplot.call_args_list)
    yvals = {
        varname: callargs[0][2] for varname, callargs in zip(expectedvals.keys(), mockplot.call_args_list, strict=False)
    }

    print({key: float(np.array(yarr).mean()) for key, yarr in yvals.items()})

    for varname, expectedval in expectedvals.items():
        assert np.allclose(expectedval, np.array(yvals[varname]).mean(), rtol=0.001, atol=0.0), (
            varname,
            expectedval,
            yvals[varname][1],
        )


@pytest.mark.benchmark
@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_estimator_timeevolution(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """A plot of one cell against time draws one point at the middle of each timestep of the estimators."""
    at.estimators.plot(
        argsraw=[], modelpath=modelpath, outputfile=tmp_path, plotlist=[["Te", "nne"]], modelgridindex=0, x="time"
    )

    tmids = at.get_timestep_times(modelpath, loc="mid")
    dfestim = at.estimators.scan_estimators(modelpath, modelgridindex=0).select("timestep", "Te").collect()
    dfestim = dfestim.sort("timestep")
    assert len(mockplot.call_args_list) == 2, "one line for Te and one line for nne"
    xvalues, yvalues = (np.asarray(values, dtype=float) for values in mockplot.call_args_list[0].args[1:3])
    assert np.allclose(xvalues, [tmids[timestep] for timestep in dfestim["timestep"]], rtol=1e-6)
    assert np.allclose(yvalues, dfestim["Te"].to_numpy(), rtol=1e-5)
    assert (tmp_path / "plotestimators_cell00000.pdf").is_file()


def test_estimparse_xz_high_preset(tmp_path: Path) -> None:
    """An estimator file compressed with xz -9 declares a 64 MiB dictionary and must still be readable."""
    import lzma

    with lzma.open(tmp_path / "estimators_0000.out.xz", "wt", preset=9) as f:
        f.write("timestep 0 modelgridindex 0 TR 2000 Te 3000 W 1 TJ 2000 nne 1.0e5\n\n")

    dfest = at.rustext.estimparse(tmp_path, 0, 0)
    assert dfest["Te"].to_list() == pytest.approx([3000.0])


@pytest.mark.parametrize(
    ("line", "column"),
    [
        ("timestep 0 modelgridindex 0 TR 2000 Te 3000 W 1 TJ 2000 nne 1.0e39", "nne"),
        ("heating: ff 1.0e39 bf 2.0", "heating_ff"),
        ("populations Z=26 1: 1.0e39 2: 2.0", "nnion_Fe_I"),
    ],
)
def test_estimparse_stores_infinity_for_a_value_above_the_f32_range(tmp_path: Path, line: str, column: str) -> None:
    """A value that f32 cannot hold gives infinity and a warning that names the file and the line.

    ARTIS can write such a value, e.g. the photoionisation correction ratio of a cell whose analytic rate is subnormal
    (update_grid.cc). The parse stopped with an error, thus one such value stopped every command on the model.
    """
    cellheader = "timestep 0 modelgridindex 0 TR 2000 Te 3000 W 1 TJ 2000 nne 1.0e5\n"
    text = line + "\n\n" if line.startswith("timestep") else cellheader + line + "\n\n"
    linenum = 1 if line.startswith("timestep") else 2
    (tmp_path / "estimators_0000.out").write_text(text, encoding="utf-8")
    (tmp_path / "estimators_allranks.out").write_text(text, encoding="utf-8")

    for filename, parse in (
        ("estimators_0000.out", lambda: at.rustext.estimparse(tmp_path, 0, 0)),
        ("estimators_allranks.out", lambda: at.rustext.estimparse_allranks(tmp_path / "estimators_allranks.out")),
    ):
        with pytest.warns(RuntimeWarning, match=rf"{filename}:{linenum}: the file holds 1 values above the range"):
            dfestimators = parse()
        assert dfestimators[column].item() == np.inf
        assert np.isclose(dfestimators["Te"].item(), 3000.0)


def test_estimparse() -> None:
    pldf = at.rustext.estimparse(modelpath, 0, 0)
    assert pldf.height == 100
    assert {"timestep", "modelgridindex", "TR", "Te", "nne", "nnion_Fe_II", "heating_ff"} <= set(pldf.columns)
    # an f32 cannot hold every cell number of a large 3D grid, e.g. 26999999 becomes 27000000
    assert pldf.schema["timestep"] == pl.Int32
    assert pldf.schema["modelgridindex"] == pl.Int32
    assert pldf.schema["Te"] == pl.Float32

    firstcell = pldf.sort("timestep", "modelgridindex").row(0, named=True)
    assert firstcell["timestep"] == 0
    assert firstcell["modelgridindex"] == 0
    assert firstcell["nne"] == pytest.approx(71393.3)
    assert firstcell["nnion_Fe_II"] == pytest.approx(80.59)
    # nnelement is the sum over the ion stages of the element
    assert firstcell["nnelement_Fe"] == pytest.approx(6.226e05 + 8.059e01 + 3.940e-24 + 1.586e-27 + 1.010e-27)
    # quantities recorded as X*nne are also stored divided by the electron density
    assert firstcell["Alpha_R_Fe_II"] == pytest.approx(1.821e-07 / 71393.3, rel=1e-4, abs=0.0)


def test_estimparse_missing_file() -> None:
    with pytest.raises(OSError, match="no estimator file found for rank 999"):
        at.rustext.estimparse(modelpath, 999, 999)


@pytest.fixture
def celltexts(get_cell_texts: Callable[[str], list[str]]) -> list[str]:
    return get_cell_texts((modelpath / "estimators_0000.out").read_text(encoding="utf-8"))


def relabel_cell(celltext: str, modelgridindex: int) -> str:
    """Return the text of a cell of cell 0 with a different cell index."""
    return celltext.replace("modelgridindex 0 ", f"modelgridindex {modelgridindex} ", 1)


def test_estimparse_allranks_keeps_the_order_over_frames_and_parts(
    tmp_path: Path, celltexts: list[str], write_zstd_frames: Callable[[Path, Sequence[str]], None]
) -> None:
    """The reader of the file of all ranks gives the rows in the order of the file.

    The text is larger than one part of the parallel parse (16 MB), thus the threads parse more than one part. The
    file holds three zstd frames, as ARTIS writes one frame for each rank and timestep. An error names the line in
    the whole file, also in a later part.
    """
    ncopies = 130
    copytexts = ["".join(relabel_cell(celltext, copyindex) for celltext in celltexts) for copyindex in range(ncopies)]
    assert sum(len(copytext) for copytext in copytexts) > 16 * 1024 * 1024
    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, ["".join(copytexts[:50]), "".join(copytexts[50:51]), "".join(copytexts[51:])])

    dfallranks = at.rustext.estimparse_allranks(allranksfile)
    dfrank0 = at.rustext.estimparse(modelpath, 0, 0)
    assert dfallranks.height == ncopies * dfrank0.height
    assert dfallranks["modelgridindex"].to_list() == [
        copyindex for copyindex in range(ncopies) for _ in range(dfrank0.height)
    ]
    assert dfallranks["timestep"].to_list() == dfrank0["timestep"].to_list() * ncopies
    pltest.assert_frame_equal(
        dfallranks.filter(pl.col("modelgridindex") == ncopies - 1).drop("modelgridindex"),
        dfrank0.drop("modelgridindex"),
        check_column_order=False,
        abs_tol=0.0,
    )
    assert at.rustext.estimtimesteps(allranksfile) == sorted(set(dfrank0["timestep"].to_list()))

    # the empty line ends the bad text as it ends a cell. The reader drops a text after the last empty line as cut
    linecount = sum(copytext.count("\n") for copytext in copytexts)
    write_zstd_frames(allranksfile, ["".join(copytexts), "populations Z=26  1: notanumber\n\n"])
    with pytest.raises(Exception, match=f"estimators_allranks.out.zst:{linecount + 1}: could not parse"):
        at.rustext.estimparse_allranks(allranksfile)


def test_newer_rank_files_win_over_a_stale_file_of_all_ranks(
    tmp_path: Path,
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """A file of all ranks that is older than a file of a rank is stale.

    A run of the ARTIS script on the folder of a job that still runs gives such a file, because sn3d then adds
    timesteps to the files of the ranks. The reader must take the files of the ranks, or it silently loses timesteps.
    """
    copy_model_inputs(modelpath, tmp_path, [])
    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, celltexts[:40])
    rankfile = tmp_path / "estimators_0000.out"
    rankfile.write_text("".join(celltexts), encoding="utf-8")
    # a rank file that sn3d wrote a short time after the combination also wins
    os.utime(allranksfile, (1000.0, 1000.0))
    os.utime(rankfile, (1001.0, 1001.0))

    dfestim = at.estimators.scan_estimators(tmp_path).collect()
    assert dfestim["timestep"].n_unique() == 100
    assert pl.read_parquet_metadata(tmp_path / "estimators_allranks.out.parquet")["textsource"] == "rank files"

    # a file of all ranks that is newer than the files of the ranks wins
    os.utime(rankfile, (1000.0, 1000.0))
    os.utime(allranksfile, (2000.0, 2000.0))
    from artistools.misc import get_runfolder_timesteps

    get_runfolder_timesteps.cache_clear()
    assert at.estimators.scan_estimators(tmp_path).collect()["timestep"].n_unique() == 40
    assert pl.read_parquet_metadata(tmp_path / "estimators_allranks.out.parquet")["textsource"] == "allranks file"


def test_conversion_reads_again_a_text_that_changed_during_the_read(
    tmp_path: Path,
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """sn3d can add a timestep to the file of all ranks during the conversion.

    The time of the file then moves by less than the tolerance of the cache stamp. The conversion must read the text
    again, or a cache without the new timesteps stays current.
    """
    import artistools.estimators.core

    copy_model_inputs(modelpath, tmp_path, [])
    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, celltexts[:40])
    os.utime(allranksfile, (1000.0, 1000.0))

    convert_text_to_parts = artistools.estimators.core.convert_text_to_parts

    def read_during_a_write(
        state: artistools.estimators.core.EstimatorBatchState, partsfolder: Path
    ) -> artistools.estimators.core.TimestepParts:
        timestepparts = convert_text_to_parts(state, partsfolder)
        if mockread.call_count == 1:
            write_zstd_frames(allranksfile, celltexts)
            os.utime(allranksfile, (1005.0, 1005.0))
        return timestepparts

    with mock.patch.object(
        artistools.estimators.core, "convert_text_to_parts", side_effect=read_during_a_write
    ) as mockread:
        dfestim = at.estimators.scan_estimators(tmp_path).collect()

    assert mockread.call_count == 2
    assert dfestim["timestep"].n_unique() == len(celltexts)
    assert pl.read_parquet_metadata(tmp_path / "estimators_allranks.out.parquet")["textsource_mtime"] == "1005.0"


def get_rank_copies(celltexts: list[str], ncopies: int, with_gamma_r: range) -> list[str]:
    without_gamma_r = [
        "".join(line for line in text.splitlines(keepends=True) if not line.startswith("gamma_R "))
        for text in celltexts
    ]
    return [
        "".join(relabel_cell(text, rank) for text in (celltexts if rank in with_gamma_r else without_gamma_r))
        for rank in range(ncopies)
    ]


def test_readers_give_zero_for_a_quantity_that_a_rank_or_a_part_lacks(
    tmp_path: Path, celltexts: list[str], write_zstd_frames: Callable[[Path, Sequence[str]], None]
) -> None:
    """A cell that writes no line of a quantity gets zero, also when a whole file of a rank or a part lacks the line.

    Within one file, the reader gives zero to such a cell. The boundaries of the files of the ranks and of the parts
    of the file of all ranks are arbitrary, thus they must give the same zero and not a null.
    """
    # A rank can omit gamma_R if its cells contain no iron.
    for rank, text in enumerate(get_rank_copies(celltexts, 2, with_gamma_r=range(1))):
        (tmp_path / f"estimators_{rank:04d}.out").write_text(text, encoding="utf-8")
    dfranks = at.rustext.estimparse(tmp_path, 0, 1)
    assert dfranks["gamma_R_Fe_II"].null_count() == 0
    assert dfranks.filter(pl.col("modelgridindex") == 1)["gamma_R_Fe_II"].to_list() == [0.0] * len(celltexts)

    # a part of the parallel parse holds at least 16 MB. The first 20 copies hold less, thus the first part holds all
    # the gamma_R lines, and the later parts hold none
    ncopies = 160
    copytexts = get_rank_copies(celltexts, ncopies, with_gamma_r=range(20))
    assert sum(len(copytext) for copytext in copytexts[:20]) < 16 * 1024 * 1024
    assert sum(len(copytext) for copytext in copytexts) > 17 * 1024 * 1024
    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, copytexts)
    dfallranks = at.rustext.estimparse_allranks(allranksfile)
    assert dfallranks.height == ncopies * len(celltexts)
    assert dfallranks["gamma_R_Fe_II"].null_count() == 0
    assert dfallranks.filter(pl.col("modelgridindex") >= 20)["gamma_R_Fe_II"].unique().to_list() == [0.0]


def test_conversion_in_batches_gives_the_table_of_one_read(
    tmp_path: Path, celltexts: list[str], write_zstd_frames: Callable[[Path, Sequence[str]], None]
) -> None:
    """A conversion writes each text batch to parts, thus the memory never holds the full table of a large model.

    The scan of the parts must give the table of one read of the whole text in the order of the timesteps and the
    cells. The scan must give zero for an ion that a batch omits.
    """
    from artistools.estimators.core import get_parts_schema
    from artistools.estimators.core import scan_timestep_parts
    from artistools.estimators.core import sort_timestep_parts
    from artistools.estimators.core import write_text_batch_parts

    # a text part of the parallel parse holds at least 16 MB, thus only the last text part holds the gamma_R lines. The
    # first parquet part of a timestep then has no column that a later parquet part has
    ncopies = 200
    copytexts = get_rank_copies(celltexts, ncopies, with_gamma_r=range(ncopies - 20, ncopies))
    assert sum(len(copytext) for copytext in copytexts[: ncopies - 21]) > 16 * 1024 * 1024
    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, copytexts)
    partsfolder = tmp_path / "parts"
    partsfolder.mkdir()
    timestepparts: TimestepParts = {}
    batchheights: list[int] = []

    def record_text_batch(dfbatch: pl.DataFrame) -> None:
        batchheights.append(dfbatch.height)
        write_text_batch_parts(dfbatch, partsfolder, timestepparts)

    # a size limit of one byte puts one text part in each text batch
    at.rustext.estimparse_allranks_textbatches(allranksfile, 1, record_text_batch)
    assert len(batchheights) >= 2

    assert any(len(parts) >= 2 for parts in timestepparts.values())
    schema = get_parts_schema(timestepparts)
    sort_timestep_parts(timestepparts, schema)
    dfbatches = scan_timestep_parts(timestepparts, schema).collect()
    dfoneread = at.rustext.estimparse_allranks(allranksfile)
    assert dfbatches.height == dfoneread.height == sum(batchheights)
    assert dfbatches["gamma_R_Fe_II"].null_count() == 0
    pltest.assert_frame_equal(
        dfbatches,
        dfoneread
        .with_columns(pl.col("timestep", "modelgridindex").cast(pl.Int32))
        .select(dfbatches.columns)
        .sort("timestep", "modelgridindex", maintain_order=True),
        abs_tol=0.0,
    )


def test_conversion_keeps_missing_temperatures_and_ratios_null(tmp_path: Path) -> None:
    """Check for zero for an absent ion and null for an absent temperature or ratio."""
    from artistools.estimators.core import get_parts_schema
    from artistools.estimators.core import scan_timestep_parts
    from artistools.estimators.core import write_text_batch_parts

    parts: TimestepParts = {}
    first = pl.DataFrame({
        "timestep": [0],
        "modelgridindex": [0],
        "Te": [5000.0],
        "nnion_Fe_II": [1.0],
        "heating_gamma": [4.0],
        "heating_gamma/gamma_dep": [0.5],
    })
    second = pl.DataFrame({"timestep": [0], "modelgridindex": [1], "TR": [6000.0]})
    write_text_batch_parts(first, tmp_path, parts)
    write_text_batch_parts(second, tmp_path, parts)
    scan = scan_timestep_parts(parts, get_parts_schema(parts))
    result = at.estimators.add_derived_estimator_columns(scan).collect()
    assert result["Te"][1] is None
    assert result["TR"][0] is None
    assert result["heating_gamma/gamma_dep"][1] is None
    assert result["gamma_dep"][1] is None
    assert result["nnion_Fe_II"][1] == pytest.approx(0.0)


@pytest.mark.parametrize("cacheversion", [1, 2])
def test_an_older_text_does_not_replace_a_newer_cache(
    tmp_path: Path,
    cacheversion: int,
    get_cell_texts: Callable[[str], list[str]],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """The script of ARTIS combined the files of the ranks while the job still ran, and the user later removed them.

    The file of all ranks is then older than the text of the cache, and it holds fewer timesteps. The cache stays.
    For a short time, the code on main wrote the same format with the version 2.
    """
    from artistools.misc import get_runfolder_timesteps

    copy_model_inputs(modelpath, tmp_path, ["estimators_0000.out"])
    rankfile = tmp_path / "estimators_0000.out"
    os.utime(rankfile, (2000.0, 2000.0))
    ntimesteps = at.estimators.scan_estimators(tmp_path).collect()["timestep"].n_unique()
    cachefile = tmp_path / "estimators_allranks.out.parquet"
    metadata = pl.read_parquet_metadata(cachefile) | {"cacheversion": str(cacheversion)}
    # write_parquet_atomic keeps a file that exists
    dfcache = pl.read_parquet(cachefile)
    cachefile.unlink()
    at.misc.write_parquet_atomic(dfcache, cachefile, metadata=metadata)

    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, get_cell_texts(rankfile.read_text(encoding="utf-8"))[:40])
    os.utime(allranksfile, (1000.0, 1000.0))
    rankfile.unlink()
    get_runfolder_timesteps.cache_clear()

    assert at.estimators.scan_estimators(tmp_path).collect()["timestep"].n_unique() == ntimesteps
    assert pl.read_parquet_metadata(tmp_path / "estimators_allranks.out.parquet") == metadata
    assert len(get_runfolder_timesteps(tmp_path)) == ntimesteps


def test_an_older_text_replaces_a_cache_of_a_different_version(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """A cache of a different format version cannot stay, also when the text is older than the text of the cache.

    The check of the age kept such a cache, and the reader then read the columns of an earlier format.
    """
    from artistools.estimators.core import allranks_parquet_is_current
    from artistools.estimators.core import CACHEVERSION
    from artistools.misc import write_parquet_atomic

    copy_model_inputs(modelpath, tmp_path, ["estimators_0000.out"])
    os.utime(tmp_path / "estimators_0000.out", (2000.0, 2000.0))
    at.estimators.scan_estimators(tmp_path).collect()

    cachefile = tmp_path / "estimators_allranks.out.parquet"
    oldmetadata = pl.read_parquet_metadata(cachefile) | {"cacheversion": "0", "textsource_mtime": "5000.0"}
    dfoldcache = pl.read_parquet(cachefile).drop("Te")
    cachefile.unlink()
    write_parquet_atomic(dfoldcache, cachefile, metadata=oldmetadata)
    assert not allranks_parquet_is_current(tmp_path)

    dfestim = at.estimators.scan_estimators(tmp_path).collect()
    assert pl.read_parquet_metadata(cachefile)["cacheversion"] == str(CACHEVERSION)
    assert dfestim["Te"].null_count() == 0
    assert allranks_parquet_is_current(tmp_path)


def test_a_compression_of_the_text_keeps_the_cache(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """A compression with zstd keeps the time of the file and changes the size of the text. The data stays the same.

    The size of the text made the cache stale. Thus the caches of a model folder converted again after a user compressed
    its text files.
    """
    from artistools.estimators.core import get_estimator_batch_states
    from artistools.misc import get_decompress_open

    copy_model_inputs(modelpath, tmp_path, ["estimators_0000.out"])
    rankfile = tmp_path / "estimators_0000.out"
    os.utime(rankfile, (2000.0, 2000.0))
    dfexpected = at.estimators.scan_estimators(tmp_path).collect()
    cachefile = tmp_path / "estimators_allranks.out.parquet"
    cachemtime = cachefile.stat().st_mtime_ns
    text = rankfile.read_text(encoding="utf-8")

    # a job that adds to a text with the same compression within the tolerance of the time makes the cache stale
    rankfile.write_text(text + "\n", encoding="utf-8")
    os.utime(rankfile, (2000.0, 2000.0))
    (state,) = get_estimator_batch_states(tmp_path, None, None)
    assert state.stalereason is not None
    assert "bytes after the conversion" in state.stalereason

    with get_decompress_open(".zst")(tmp_path / "estimators_0000.out.zst", "wt") as zstfile:
        zstfile.write(text)
    os.utime(tmp_path / "estimators_0000.out.zst", (2000.0, 2000.0))
    rankfile.unlink()

    (state,) = get_estimator_batch_states(tmp_path, None, None)
    assert state.stalereason is None
    assert not state.rebuild
    pltest.assert_frame_equal(at.estimators.scan_estimators(tmp_path).collect(), dfexpected, abs_tol=0.0)
    assert cachefile.stat().st_mtime_ns == cachemtime


def test_a_partly_archived_model_rebuilds_only_its_stale_batches(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """An earlier artistools version made a cache for each batch of ranks, and some files of ranks are gone.

    The conversion into one cache of all the ranks needs every file of a rank. The reader thus rebuilds only the stale
    batch, and the batch without its files keeps its cache.
    """
    import itertools
    from collections.abc import Iterable

    import artistools.estimators.core
    from artistools.estimators.core import CACHEVERSION
    from artistools.misc import write_parquet_atomic

    def batched_by_one(ranks: Iterable[int], _batchsize: int, strict: bool = False) -> Iterable[tuple[int, ...]]:
        return itertools.batched(ranks, 1, strict=strict)

    copy_model_inputs(modelpath, tmp_path, ["estimators_0000.out"])
    dfrank0 = at.rustext.estimparse(tmp_path, 0, 0)
    # the text of rank 0 is newer than its cache. The text of rank 1 is archived, but its cache is current
    os.utime(tmp_path / "estimators_0000.out", (5000.0, 5000.0))
    for batchindex, dfbatch in enumerate((dfrank0, dfrank0.with_columns(modelgridindex=pl.lit(1, pl.Int32)))):
        write_parquet_atomic(
            dfbatch,
            tmp_path / f"estimbatch{batchindex:02d}_{batchindex:04d}_{batchindex:04d}.out.parquet.tmp",
            metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": "1000.0"},
        )

    with (
        mock.patch.object(artistools.estimators.core, "get_mpiranklist", return_value=[0, 1]),
        mock.patch.object(artistools.estimators.core, "batched", side_effect=batched_by_one),
    ):
        dfestim = at.estimators.scan_estimators(tmp_path).collect()

    assert sorted(dfestim["modelgridindex"].unique().to_list()) == [0, 1]
    assert not (tmp_path / "estimators_allranks.out.parquet").exists()
    assert (tmp_path / "estimbatch01_0001_0001.out.parquet.tmp").is_file()


def test_current_batch_caches_stay_and_a_stale_one_makes_the_cache_of_all_ranks(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """An earlier artistools version made one cache for each batch of ranks.

    The reader takes these caches while all of them are current. A stale batch cache makes the conversion into the one
    cache of all the ranks, and the conversion removes the batch caches.
    """
    from artistools.estimators.core import CACHEVERSION
    from artistools.misc import get_runfolder_timesteps
    from artistools.misc import write_parquet_atomic

    copy_model_inputs(modelpath, tmp_path, ["estimators_0000.out"])
    rankfile = tmp_path / "estimators_0000.out"
    os.utime(rankfile, (1000.0, 1000.0))
    batchcache = tmp_path / "estimbatch00_0000_0000.out.parquet.tmp"
    dfbatch = at.rustext.estimparse(tmp_path, 0, 0)
    write_parquet_atomic(
        dfbatch, batchcache, metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": "1000.0"}
    )
    allrankscache = tmp_path / "estimators_allranks.out.parquet"

    dfexpected = at.estimators.scan_estimators(tmp_path).collect().sort("timestep", "modelgridindex")
    assert batchcache.is_file()
    assert not allrankscache.exists()

    os.utime(rankfile, (5000.0, 5000.0))
    get_runfolder_timesteps.cache_clear()
    dfconverted = at.estimators.scan_estimators(tmp_path).collect().sort("timestep", "modelgridindex")
    assert not batchcache.exists()
    assert pl.read_parquet_metadata(allrankscache)["textsource"] == "rank files"
    pltest.assert_frame_equal(dfconverted, dfexpected, check_column_order=False, abs_tol=0.0)


@pytest.mark.parametrize("batchmtime", ["1005.0", "5000.0"])
def test_an_older_file_of_all_ranks_keeps_the_newer_batch_caches(
    tmp_path: Path,
    batchmtime: str,
    get_cell_texts: Callable[[str], list[str]],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """The user removed the files of the ranks, and the folder keeps the batch caches and an older file of all ranks.

    The conversion of the older file removed the batch caches, thus the scan lost each timestep after that file. A
    short timestep takes a few seconds, thus a small difference of the times also counts. The cache of a batch of empty
    cells has no rows, and an earlier artistools version wrote it with no columns.
    """
    import artistools.estimators.core
    from artistools.estimators.core import CACHEVERSION
    from artistools.misc import get_runfolder_timesteps
    from artistools.misc import write_parquet_atomic

    copy_model_inputs(modelpath, tmp_path, ["estimators_0000.out"])
    rankfile = tmp_path / "estimators_0000.out"
    dfbatch = at.rustext.estimparse(tmp_path, 0, 0)
    batchcaches = []
    for rank, dfcache in enumerate((pl.DataFrame(), dfbatch.clear(), dfbatch)):
        batchcaches.append(tmp_path / f"estimbatch{rank:02d}_{rank:04d}_{rank:04d}.out.parquet.tmp")
        write_parquet_atomic(
            dfcache, batchcaches[-1], metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": batchmtime}
        )
    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, get_cell_texts(rankfile.read_text(encoding="utf-8"))[:40])
    os.utime(allranksfile, (1000.0, 1000.0))
    rankfile.unlink()
    get_runfolder_timesteps.cache_clear()

    ntimesteps = dfbatch["timestep"].n_unique()
    with (
        mock.patch.object(artistools.estimators.core, "get_mpiranklist", return_value=(0, 1, 2)),
        mock.patch.object(artistools.estimators.core, "batched", return_value=((0,), (1,), (2,))),
    ):
        assert len(get_runfolder_timesteps(tmp_path)) == ntimesteps
        assert at.estimators.scan_estimators(tmp_path).collect()["timestep"].n_unique() == ntimesteps
        allrankscache = tmp_path / "estimators_allranks.out.parquet"
        assert not allrankscache.exists()

        # the cache of all ranks can also come from the removed files of the ranks
        metadata = {
            "cacheversion": str(CACHEVERSION),
            "textsource_mtime": batchmtime,
            "textsource": "rank files",
            "rank_min": "0",
            "rank_max": "2",
        }
        write_parquet_atomic(dfbatch, allrankscache, metadata=metadata)
        get_runfolder_timesteps.cache_clear()
        assert len(get_runfolder_timesteps(tmp_path)) == ntimesteps
        assert at.estimators.scan_estimators(tmp_path).collect()["timestep"].n_unique() == ntimesteps
    assert pl.read_parquet(allrankscache)["timestep"].n_unique() == ntimesteps
    assert all(batchcache.is_file() for batchcache in batchcaches)


def test_an_older_file_of_all_ranks_does_not_remove_the_newer_batch_caches(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    get_cell_texts: Callable[[str], list[str]],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """A batch that the scan needs has no cache, thus the scan reads the older file of all ranks.

    The conversion of that file removed the caches of the other batches, which held newer data. "cache delete" also
    removed each batch cache beside an older file of all ranks. With a damaged first cache, the scan found no timestep.
    A cache with no format version comes from an earlier artistools version, and the conversion removed it too.
    """
    from artistools.cache import main as cachemain
    from artistools.estimators.core import CACHEVERSION
    from artistools.misc import write_parquet_atomic

    copy_model_inputs(modelpath, tmp_path, ["estimators_0000.out"])
    rankfile = tmp_path / "estimators_0000.out"
    dfbatch = at.rustext.estimparse(tmp_path, 0, 0)
    damagedcache = tmp_path / "estimbatch01_0100_0199.out.parquet"
    damagedcache.write_bytes(b"damaged")
    batchcaches = []
    for ranks, metadata in (
        ("02_0200_0299", {"cacheversion": str(CACHEVERSION), "textsource_mtime": "1000.0"}),
        ("03_0300_0399", {"cacheversion": str(CACHEVERSION), "textsource_mtime": "5000.0"}),
        ("04_0400_0499", {"textsource_mtime": "5000.0"}),
    ):
        batchcaches.append(tmp_path / f"estimbatch{ranks}.out.parquet")
        write_parquet_atomic(dfbatch, batchcaches[-1], metadata=metadata)
    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, get_cell_texts(rankfile.read_text(encoding="utf-8"))[:40])
    os.utime(allranksfile, (1000.0, 1000.0))
    rankfile.unlink()

    assert at.estimators.scan_estimators(tmp_path).collect()["timestep"].n_unique() == 40
    assert "It does not remove the newer caches" in capsys.readouterr().err
    # the file of all ranks holds the data of the cache with the same time
    assert [batchcache.is_file() for batchcache in batchcaches] == [False, True, True]

    cachemain(argsraw=["delete", "-f", str(tmp_path)])
    assert [batchcache.is_file() for batchcache in batchcaches] == [False, True, True]
    assert not (tmp_path / "estimators_allranks.out.parquet").exists()


def batched_by_one(values: Sequence[int], _n: int, *, strict: bool) -> list[tuple[int, ...]]:
    assert not strict
    return [(value,) for value in values]


@pytest.mark.parametrize("linkedjobfolder", [False, True])
@pytest.mark.parametrize("cachetimes", [(900.0, 2000.0), (2000.0, 2000.0), (2000.0, 2000.0, 2000.0)])
def test_batch_caches_win_only_if_each_one_is_newer(
    tmp_path: Path,
    cachetimes: Sequence[float],
    linkedjobfolder: bool,
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """The file of all ranks holds timesteps 0 to 4, and a batch cache holds 0 to 2 (older) or 0 to 6 (newer).

    One newer batch cache made the reader take them all, thus the cells of an older cache lost two timesteps. A batch
    cache of other ranks comes from a different run, and its cells were absent. A job folder that is a link gave the
    ranks of the folder that holds the target of the link.
    """
    import artistools.estimators.core
    from artistools.estimators.core import CACHEVERSION
    from artistools.misc import get_runfolder_timesteps
    from artistools.misc import write_parquet_atomic

    ranks = (0, 1)

    def get_ranks(modelfolder: Path, modelgridindex: Sequence[int] | None = None, **_kwargs: t.Any) -> Sequence[int]:
        assert (modelfolder / "input.txt").is_file()
        return ranks if modelgridindex is None else modelgridindex

    model = tmp_path / "model"
    model.mkdir()
    copy_model_inputs(modelpath, model, [])
    jobfolder = tmp_path / "archive" if linkedjobfolder else model / "100.slurm"
    jobfolder.mkdir()
    if linkedjobfolder:
        (model / "100.slurm").symlink_to(jobfolder)
    for rank, cachetime in enumerate(cachetimes):
        rankfile = jobfolder / f"estimators_{rank:04d}.out"
        ntimesteps = 7 if cachetime > 1000.0 else 3
        rankfile.write_text("".join(relabel_cell(text, rank) for text in celltexts[:ntimesteps]), encoding="utf-8")
        write_parquet_atomic(
            at.rustext.estimparse(jobfolder, rank, rank),
            jobfolder / f"estimbatch{rank:02d}_{rank:04d}_{rank:04d}.out.parquet",
            metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": str(cachetime)},
        )
        rankfile.unlink()
    allranksfile = jobfolder / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, [relabel_cell(text, rank) for text in celltexts[:5] for rank in ranks])
    os.utime(allranksfile, (1000.0, 1000.0))

    expectedtimesteps = 7 if cachetimes == (2000.0, 2000.0) else 5
    with (
        mock.patch.object(artistools.estimators.core, "get_mpiranklist", side_effect=get_ranks),
        mock.patch.object(artistools.estimators.core, "batched", side_effect=batched_by_one),
    ):
        assert get_runfolder_timesteps(model / "100.slurm", model) == tuple(range(expectedtimesteps))
        dfestim = at.estimators.scan_estimators(model).collect()
    assert dfestim.group_by("modelgridindex").len().sort("modelgridindex").rows() == [
        (rank, expectedtimesteps) for rank in ranks
    ]
    # the scan removes only the cache that is older than the file of all ranks
    assert [
        (jobfolder / f"estimbatch{rank:02d}_{rank:04d}_{rank:04d}.out.parquet").is_file()
        for rank in range(len(cachetimes))
    ] == [cachetime > 1000.0 for cachetime in cachetimes]


def test_older_files_of_the_ranks_do_not_remove_a_newer_batch_cache(
    tmp_path: Path,
    get_cell_texts: Callable[[str], list[str]],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """A user can put an older copy of the files of the ranks beside a newer batch cache.

    The conversion of the older files removed the batch cache, thus the model lost its last timesteps.
    """
    from artistools.estimators.core import CACHEVERSION
    from artistools.misc import get_runfolder_timesteps
    from artistools.misc import write_parquet_atomic

    copy_model_inputs(modelpath, tmp_path, ["estimators_0000.out"])
    rankfile = tmp_path / "estimators_0000.out"
    dfbatch = at.rustext.estimparse(tmp_path, 0, 0)
    batchcache = tmp_path / "estimbatch00_0000_0000.out.parquet"
    write_parquet_atomic(
        dfbatch, batchcache, metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": "5000.0"}
    )
    rankfile.write_text("".join(get_cell_texts(rankfile.read_text(encoding="utf-8"))[:3]), encoding="utf-8")
    os.utime(rankfile, (1000.0, 1000.0))
    get_runfolder_timesteps.cache_clear()

    ntimesteps = dfbatch["timestep"].n_unique()
    assert len(get_runfolder_timesteps(tmp_path)) == ntimesteps
    assert at.estimators.scan_estimators(tmp_path).collect()["timestep"].n_unique() == ntimesteps
    assert batchcache.is_file()


def test_a_file_of_all_ranks_with_a_cut_time_is_not_older_than_the_cache(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    get_cell_texts: Callable[[str], list[str]],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """Zstd cuts the fraction of the second of the time of a file, thus the same text had an older time.

    Each scan then gave the warning that the text is older than the cache, and "cache delete" kept the cache.
    """
    copy_model_inputs(modelpath, tmp_path, ["estimators_0000.out"])
    rankfile = tmp_path / "estimators_0000.out"
    os.utime(rankfile, (1000.7, 1000.7))
    dfexpected = at.estimators.scan_estimators(tmp_path).collect()
    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, get_cell_texts(rankfile.read_text(encoding="utf-8")))
    os.utime(allranksfile, (1000.0, 1000.0))
    rankfile.unlink()
    capsys.readouterr()

    assert at.estimators.scan_estimators(tmp_path).collect().height == dfexpected.height
    assert "is older than" not in capsys.readouterr().err


def test_scan_skips_a_restart_that_lacks_a_rank_and_only_repeats_timesteps(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    celltexts: list[str],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """A user copied only the file of rank 0 of a restart, and the earlier job folder holds each timestep.

    The scan stopped with an error for the absent file of rank 1. It must still stop for a timestep that only the
    restart holds.
    """
    from artistools.misc import get_runfolder_timesteps

    copy_model_inputs(modelpath, tmp_path, [])
    for jobname, ranks, timesteps in (("100.slurm", (0, 1), range(3)), ("200.slurm", (0,), range(2, 3))):
        (tmp_path / jobname).mkdir()
        for rank in ranks:
            (tmp_path / jobname / f"estimators_{rank:04d}.out").write_text(
                "".join(relabel_cell(celltexts[timestep], rank) for timestep in timesteps), encoding="utf-8"
            )

    with mock.patch("artistools.estimators.core.get_mpiranklist", return_value=(0, 1)):
        dfestim = at.estimators.scan_estimators(tmp_path).collect()
        assert dfestim.height == 6
        assert "200.slurm: the files of some ranks are absent" in capsys.readouterr().err

        (tmp_path / "200.slurm" / "estimators_0000.out").write_text(
            "".join(relabel_cell(celltexts[timestep], 0) for timestep in (2, 3)), encoding="utf-8"
        )
        get_runfolder_timesteps.cache_clear()
        with pytest.raises(OSError, match="rank 1"):
            at.estimators.scan_estimators(tmp_path).collect()


def test_each_scan_takes_the_same_text_of_a_job_folder_with_an_older_file_of_all_ranks(
    tmp_path: Path,
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """The job folder has an older file of all ranks and a newer batch cache, and the batch of rank 0 has no cache.

    The selection of the cells or of the timesteps must not change the source of the data. A scan of rank 1 took the
    batch cache until a scan of all the cells converted the older file. A scan of a timestep that only the batch cache
    and a restart hold gave no rows.
    """
    from artistools.estimators.core import CACHEVERSION
    from artistools.misc import get_runfolder_timesteps
    from artistools.misc import write_parquet_atomic

    def get_ranks(_modelpath: Path, modelgridindex: Sequence[int] | None = None, **_kwargs: t.Any) -> Sequence[int]:
        return (0, 1) if modelgridindex is None else modelgridindex

    copy_model_inputs(modelpath, tmp_path, [])
    jobfolder = tmp_path / "100.slurm"
    jobfolder.mkdir()
    rankfile = jobfolder / "estimators_0001.out"
    rankfile.write_text("".join(relabel_cell(celltext, 1) for celltext in celltexts[:2]), encoding="utf-8")
    dfbatch = at.rustext.estimparse(jobfolder, 1, 1).with_columns(Te=pl.lit(9000.0, pl.Float32))
    rankfile.unlink()
    metadata = {"cacheversion": str(CACHEVERSION), "textsource_mtime": "5000.0"}
    write_parquet_atomic(dfbatch, jobfolder / "estimbatch01_0001_0001.out.parquet", metadata=metadata)
    allranksfile = jobfolder / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, [relabel_cell(celltexts[0], modelgridindex) for modelgridindex in (0, 1)])
    os.utime(allranksfile, (1000.0, 1000.0))

    def scan_cells(modelgridindex: int | None, timestep: int | None = None) -> pl.DataFrame:
        get_runfolder_timesteps.cache_clear()
        with (
            mock.patch("artistools.estimators.core.get_mpiranklist", side_effect=get_ranks),
            mock.patch("artistools.estimators.core.batched", side_effect=batched_by_one),
        ):
            lzestim = at.estimators.scan_estimators(tmp_path, modelgridindex=modelgridindex, timestep=timestep)
            return lzestim.select("timestep", "modelgridindex", "Te").sort("timestep", "modelgridindex").collect()

    assert scan_cells(1)["timestep"].to_list() == [0]
    dfolder = scan_cells(None)
    assert dfolder["timestep"].to_list() == [0, 0]
    assert (jobfolder / "estimators_allranks.out.parquet").is_file()
    pltest.assert_frame_equal(scan_cells(1), dfolder.filter(pl.col("modelgridindex") == 1))

    restartfolder = tmp_path / "200.slurm"
    restartfolder.mkdir()
    restarttexts = [relabel_cell(celltexts[1], modelgridindex) for modelgridindex in (0, 1)]
    write_zstd_frames(restartfolder / "estimators_allranks.out.zst", restarttexts)
    dfall = scan_cells(None)
    assert dfall["timestep"].to_list() == [0, 0, 1, 1]
    # the batch cache holds 9000 K
    assert dfall["Te"].max() != pytest.approx(9000.0)
    iscell1, istimestep1 = pl.col("modelgridindex") == 1, pl.col("timestep") == 1
    pltest.assert_frame_equal(scan_cells(1), dfall.filter(iscell1))
    pltest.assert_frame_equal(scan_cells(None, timestep=1), dfall.filter(istimestep1))
    pltest.assert_frame_equal(scan_cells(1, timestep=1), dfall.filter(iscell1, istimestep1))

    # each batch now has a cache, thus the batch caches win over the cache of the older file
    dfbatch0 = dfbatch.with_columns(modelgridindex=pl.lit(0, pl.Int32))
    write_parquet_atomic(dfbatch0, jobfolder / "estimbatch00_0000_0000.out.parquet", metadata=metadata)
    assert scan_cells(None)["Te"].to_list() == pytest.approx([9000.0] * 4)
    assert scan_cells(1, timestep=1)["Te"].to_list() == pytest.approx([9000.0])

    # the job stopped before rank 1 wrote timestep 1, thus the restart gives this cell
    batchcache1 = jobfolder / "estimbatch01_0001_0001.out.parquet"
    batchcache1.unlink()
    write_parquet_atomic(dfbatch.filter(pl.col("timestep") == 0), batchcache1, metadata=metadata)
    dfall = scan_cells(None)
    assert dfall["timestep"].to_list() == [0, 0, 1, 1]
    pltest.assert_frame_equal(scan_cells(None, timestep=1), dfall.filter(istimestep1))
    pltest.assert_frame_equal(scan_cells(1, timestep=1), dfall.filter(iscell1, istimestep1))


def two_cell_texts(celltexts: list[str], shorttimesteps: Sequence[int] = ()) -> list[str]:
    """Omit the second cell from each timestep in shorttimesteps."""
    return [
        relabel_cell(celltext, modelgridindex)
        for timestep, celltext in enumerate(celltexts)
        for modelgridindex in ((0,) if timestep in shorttimesteps else (0, 1))
    ]


def test_conversion_drops_an_incomplete_last_timestep(
    tmp_path: Path,
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """A job that stopped during the write of a timestep leaves that timestep with some cells only.

    Each timestep of a job holds the same cells, thus the conversion drops a last timestep with fewer cells.
    """
    from artistools.misc import get_runfolder_timesteps

    copy_model_inputs(modelpath, tmp_path, [])

    lasttimestep = len(celltexts) - 1
    write_zstd_frames(tmp_path / "estimators_allranks.out.zst", two_cell_texts(celltexts, [lasttimestep]))
    # get_runfolders() reads the timesteps from the text before the conversion
    assert get_runfolder_timesteps(tmp_path)[-1] == lasttimestep

    at.estimators.scan_estimators(tmp_path).collect()
    dfestim = pl.read_parquet(tmp_path / "estimators_allranks.out.parquet")
    assert lasttimestep not in dfestim["timestep"].to_list()
    assert dfestim["timestep"].n_unique() == len(celltexts) - 1
    assert dfestim.height == 2 * (len(celltexts) - 1)
    # the conversion clears the timesteps that the process read before it, thus the list agrees with the cache
    assert lasttimestep not in get_runfolder_timesteps(tmp_path)


def test_conversion_drops_each_incomplete_timestep_of_a_short_rank_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """A file of a rank that is shorter than the others leaves more than one last timestep with some cells only.

    The conversion dropped only the last timestep, thus the timesteps before it kept half of the cells.
    """
    copy_model_inputs(modelpath, tmp_path, [])

    shorttimesteps = range(len(celltexts) - 3, len(celltexts))
    write_zstd_frames(tmp_path / "estimators_allranks.out.zst", two_cell_texts(celltexts, shorttimesteps))

    at.estimators.scan_estimators(tmp_path).collect()
    dfestim = pl.read_parquet(tmp_path / "estimators_allranks.out.parquet")
    assert dfestim["timestep"].n_unique() == len(celltexts) - 3
    assert dfestim.height == 2 * (len(celltexts) - 3)
    warning = capsys.readouterr().err
    assert "the largest timestep of the text holds 2 cells" in warning
    assert all(f"1 in timestep {timestep}" in warning for timestep in shorttimesteps)


@pytest.mark.parametrize("cellorder", [(0, 1), (1, 0)])
def test_conversion_counts_a_repeated_cell_one_time(
    tmp_path: Path,
    cellorder: Sequence[int],
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """A user joined the text of two jobs, thus the text holds timestep 2 two times.

    The count of the rows made timestep 2 the largest timestep, and the conversion dropped each later timestep.
    """
    copy_model_inputs(modelpath, tmp_path, [])
    texts = [relabel_cell(celltexts[timestep], cell) for timestep in (0, 1, 2, 2, 3, 4) for cell in cellorder]
    write_zstd_frames(tmp_path / "estimators_allranks.out.zst", texts)

    dfestim = at.estimators.scan_estimators(tmp_path).collect()
    assert sorted(dfestim["timestep"].unique()) == [0, 1, 2, 3, 4]


def test_conversion_keeps_the_timesteps_of_a_file_of_all_ranks_that_lacks_a_rank(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """No timestep holds the count of cells of modelgridrankassignments.out, thus the timesteps give the count.

    The comparison with the count of the file alone drops each timestep, and the model then shows no data.
    """
    copy_model_inputs(modelpath, tmp_path, [])
    (tmp_path / "modelgridrankassignments.out").write_text(
        "#rank nstart ndo ndo_nonempty\n0 0 1 1\n1 1 1 1\n2 2 1 1\n", encoding="utf-8"
    )

    # the text lacks the cell of rank 2, and the last timestep also lacks the cell of rank 1
    lasttimestep = len(celltexts) - 1
    write_zstd_frames(tmp_path / "estimators_allranks.out.zst", two_cell_texts(celltexts, [lasttimestep]))

    dfestim = at.estimators.scan_estimators(tmp_path).collect()
    assert sorted(dfestim["timestep"].unique()) == list(range(lasttimestep))
    warning = capsys.readouterr().err
    assert "gives 3 cells that hold matter" in warning
    assert f"1 in timestep {lasttimestep}" in warning


@pytest.mark.parametrize(
    ("restarttimesteps", "scantimestep"), [((2, 3), 2), ((2,), None)], ids=["one_timestep", "all_timesteps"]
)
def test_first_scan_of_a_timestep_reads_the_run_folder_of_the_restart(
    tmp_path: Path,
    restarttimesteps: Sequence[int],
    scantimestep: int | None,
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """A run that stopped while it wrote a timestep leaves that timestep to the next run.

    The scan selected the first run from its text, and the conversion then dropped the timestep. The first scan gave no
    rows, and a second identical scan gave the rows of the next run.
    """
    copy_model_inputs(modelpath, tmp_path, [])

    def get_job_text(timesteps: Sequence[int], lastcells: Sequence[int]) -> list[str]:
        return [
            relabel_cell(celltexts[timestep], modelgridindex)
            for timestep in timesteps
            for modelgridindex in (lastcells if timestep == timesteps[-1] else (0, 1))
        ]

    for jobname, jobtexts in (
        ("job0", get_job_text((0, 1, 2), (0,))),
        ("job1", get_job_text(restarttimesteps, (0, 1))),
    ):
        (tmp_path / jobname).mkdir()
        write_zstd_frames(tmp_path / jobname / "estimators_allranks.out.zst", jobtexts)

    dfestim = at.estimators.scan_estimators(tmp_path, timestep=scantimestep).collect().filter(pl.col("timestep") == 2)
    assert sorted(dfestim["modelgridindex"].to_list()) == [0, 1]


def test_a_column_of_a_dropped_timestep_stays_in_the_cache(
    tmp_path: Path, celltexts: list[str], copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """A column that only the incomplete last timestep writes stays in the cache with nulls.

    The reader gives each column of a text batch to each row of that text batch. One timestep of a large model is a
    text batch of its own, thus the parts of the dropped timestep are the only parts with such a column. The cache
    before the conversion in parts also kept that column, as for a column that only some cells write.
    """
    import artistools.estimators.core

    copy_model_inputs(modelpath, tmp_path, [])
    lasttimestep = len(celltexts) - 1
    (tmp_path / "estimators_allranks.out").write_text("".join(celltexts), encoding="utf-8")

    # two cells in each complete timestep, and the last timestep holds one cell with a column of its own
    completetext = "".join(relabel_cell(celltext, mgi) for celltext in celltexts[:lasttimestep] for mgi in (0, 1))
    lasttext = celltexts[lasttimestep].replace("\n", "\ncooling: onlylasttimestep 5.0\n", 1)
    textbatches = []
    for textbatchindex, text in enumerate((completetext, lasttext)):
        textfile = tmp_path / f"textbatch{textbatchindex}.out"
        textfile.write_text(text, encoding="utf-8")
        textbatches.append(at.rustext.estimparse_allranks(textfile))
        textfile.unlink()

    def parse_in_two_textbatches(
        _filepath: Path, _textbatchbytes: int, on_batch: t.Callable[[pl.DataFrame], None]
    ) -> None:
        for dftextbatch in textbatches:
            on_batch(dftextbatch)

    with mock.patch.object(
        artistools.estimators.core, "estimparse_allranks_textbatches", side_effect=parse_in_two_textbatches
    ):
        result = at.estimators.scan_estimators(tmp_path).collect()

    dfestim = pl.read_parquet(tmp_path / "estimators_allranks.out.parquet")
    assert lasttimestep not in dfestim["timestep"].to_list()
    assert dfestim.height == 2 * lasttimestep
    assert dfestim["cooling_onlylasttimestep"].null_count() == dfestim.height
    assert result["cooling_onlylasttimestep"].to_list() == pytest.approx([0.0] * dfestim.height)


def test_a_dropped_timestep_that_the_job_completes_makes_the_cache_stale(
    tmp_path: Path,
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """sn3d can write the rest of a timestep that a conversion dropped, within the tolerance of the cache stamp.

    The cache then keeps the size of its text, and a new size makes the cache stale. The text of a job that stopped
    keeps its size, thus the next scan converts nothing.
    """
    from artistools.misc import get_runfolder_timesteps

    copy_model_inputs(modelpath, tmp_path, [])

    # rank 0 wrote its frame of the last timestep, and the frame of rank 1 comes 10 s later
    lasttimestep = len(celltexts) - 1
    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, two_cell_texts(celltexts, [lasttimestep]))
    os.utime(allranksfile, (1000.0, 1000.0))
    cachefile = tmp_path / "estimators_allranks.out.parquet"
    at.estimators.scan_estimators(tmp_path).collect()
    assert lasttimestep not in pl.read_parquet(cachefile)["timestep"].to_list()

    cachemtime = cachefile.stat().st_mtime_ns
    at.estimators.scan_estimators(tmp_path).collect()
    assert cachefile.stat().st_mtime_ns == cachemtime

    write_zstd_frames(allranksfile, two_cell_texts(celltexts))
    os.utime(allranksfile, (1010.0, 1010.0))
    dfestim = at.estimators.scan_estimators(tmp_path).collect()
    assert dfestim.filter(pl.col("timestep") == lasttimestep).height == 2
    assert lasttimestep in get_runfolder_timesteps(tmp_path)


def test_a_write_after_the_read_makes_the_cache_stale(
    tmp_path: Path,
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """sn3d can add a timestep after the read of the conversion, e.g. during the write of the cache.

    The time of the text then moves by less than the tolerance of the cache stamp. The size of the text shows the
    change, thus the next scan converts the text again.
    """
    copy_model_inputs(modelpath, tmp_path, [])
    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, celltexts[:40])
    os.utime(allranksfile, (1000.0, 1000.0))
    assert at.estimators.scan_estimators(tmp_path).collect()["timestep"].n_unique() == 40

    write_zstd_frames(allranksfile, celltexts)
    os.utime(allranksfile, (1005.0, 1005.0))
    assert at.estimators.scan_estimators(tmp_path).collect()["timestep"].n_unique() == len(celltexts)


def test_estimparse_allranks_drops_a_cell_that_a_cut_frame_ends_inside(
    tmp_path: Path, celltexts: list[str], write_zstd_frames: Callable[[Path, Sequence[str]], None]
) -> None:
    """A job that stops during the write of the file of all ranks can leave a text that ends inside a cell.

    The zstd decoder gives the complete blocks of a cut frame and no error. The reader must drop the cut cell, thus each
    row that it gives holds the values of the complete text.
    """
    celltext = celltexts[0]
    ranktexts = [
        "".join(relabel_cell(celltext, modelgridindex) for modelgridindex in range(rank * 300, (rank + 1) * 300))
        for rank in range(2)
    ]
    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, ["", ranktexts[0]])
    lastframestart = allranksfile.stat().st_size
    write_zstd_frames(allranksfile, ["", *ranktexts])
    completebytes = allranksfile.read_bytes()
    dfcomplete = at.rustext.estimparse_allranks(allranksfile)
    assert dfcomplete.height == 600

    # the cut points lie in each block of the frame of the last rank
    for cutbyte in range(lastframestart + 1, len(completebytes), (len(completebytes) - lastframestart) // 7):
        allranksfile.write_bytes(completebytes[:cutbyte])
        dfcut = at.rustext.estimparse_allranks(allranksfile)
        assert dfcut.height >= 300
        pltest.assert_frame_equal(dfcut, dfcomplete.head(dfcut.height).select(dfcut.columns), abs_tol=0.0)

    # a plain text of a build without libzstd ends inside a line of the last cell
    plainfile = tmp_path / "estimators_allranks.out"
    completetext = "".join(ranktexts)
    plainfile.write_text(
        completetext[: completetext.rindex("populations")] + "populations        Z=26  1: 1.2", encoding="utf-8"
    )
    dfplain = at.rustext.estimparse_allranks(plainfile)
    pltest.assert_frame_equal(dfplain, dfcomplete.head(599).select(dfplain.columns), abs_tol=0.0)


def test_scan_takes_a_text_with_no_complete_cell(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    celltexts: list[str],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """A job that stops during the write of the first cell leaves a text that holds no complete cell.

    The reader gives a frame with no column for such a text, and the sort of the conversion then stopped with
    ColumnNotFoundError. The scan must give a warning and no row.
    """
    copy_model_inputs(modelpath, tmp_path, [])
    celltext = celltexts[0]
    cuttext = celltext[: celltext.index("populations")] + "populations    Z=26  1: 6.2"
    (tmp_path / "estimators_allranks.out").write_text(cuttext, encoding="utf-8")

    dfestim = at.estimators.scan_estimators(tmp_path).collect()
    assert dfestim.is_empty()
    assert "holds no complete cell" in capsys.readouterr().err


def test_scan_gives_no_warning_of_a_cut_text_for_a_text_of_empty_cells(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """A text whose cells are all empty is complete, thus the scan gives no row and no warning of a cut text.

    The reader gave a frame with no column for such a text, as for a cut text. The scan then said that the text holds
    no complete cell.
    """
    copy_model_inputs(modelpath, tmp_path, [])
    (tmp_path / "estimators_allranks.out").write_text("timestep 0 modelgridindex 0 EMPTYCELL\n\n", encoding="utf-8")

    dfestim = at.estimators.scan_estimators(tmp_path).collect()
    assert dfestim.is_empty()
    assert "holds no complete cell" not in capsys.readouterr().err


def test_scan_of_kept_batch_caches_reads_the_new_cache_after_their_removal(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """A window keeps the batch caches of an earlier artistools version, and a different process can remove them.

    The conversion of that process writes the cache of all ranks and removes the batch caches. The next scan of the
    window must then read the new cache, and not stop at a missing file.
    """
    from artistools.estimators.core import CACHEVERSION
    from artistools.estimators.core import convert_estimator_batch_caches
    from artistools.estimators.core import get_estimator_batch_states
    from artistools.misc import get_runfolder_timesteps
    from artistools.misc import write_parquet_atomic

    copy_model_inputs(modelpath, tmp_path, ["estimators_0000.out"])
    rankfile = tmp_path / "estimators_0000.out"
    os.utime(rankfile, (1000.0, 1000.0))
    batchcachefile = tmp_path / "estimbatch00_0000_0000.out.parquet.tmp"
    dfbatch = at.rustext.estimparse(tmp_path, 0, 0)
    write_parquet_atomic(
        dfbatch, batchcachefile, metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": "1000.0"}
    )
    keptcaches = convert_estimator_batch_caches(
        tmp_path, get_estimator_batch_states(tmp_path, None, None), verbose=False
    )
    assert [keptcache.parquetfile for keptcache in keptcaches] == [batchcachefile]

    # sn3d writes the file of rank 0 again, and the conversion of a different process removes the batch cache
    os.utime(rankfile, (5000.0, 5000.0))
    get_runfolder_timesteps.cache_clear()
    at.estimators.scan_estimators(tmp_path).collect()
    assert not batchcachefile.exists()

    dfestim = at.estimators.scan_estimators(tmp_path, batchcaches=keptcaches).collect()
    assert dfestim["timestep"].n_unique() == dfbatch["timestep"].n_unique()


def write_model_of_two_cells(folder: Path, nprocs: int) -> None:
    """Write a model of two cells, which modelgridrankassignments.out gives to two ranks, with nprocs in input.txt."""
    for name in ("abundances.txt", "compositiondata.txt"):
        shutil.copy(modelpath / name, folder / name)
    (folder / "model.txt").write_text(
        "2\n0.00115740740741\n"
        "1   4000.   -0.18   1.0   0.9   0.0   0.0   0.0\n"
        "2   8000.   -0.18   1.0   0.9   0.0   0.0   0.0\n",
        encoding="utf-8",
    )
    inputlines = (modelpath / "input.txt").read_text(encoding="utf-8").splitlines(keepends=True)
    valuelineindices = [
        index for index, line in enumerate(inputlines) if line.strip() and not line.lstrip().startswith("#")
    ]
    inputlines[valuelineindices[21]] = f"{nprocs}\n"
    (folder / "input.txt").write_text("".join(inputlines), encoding="utf-8")
    (folder / "modelgridrankassignments.out").write_text("#rank nstart ndo ndo_nonempty\n0 0 1 1\n1 1 1 1\n")


@pytest.mark.parametrize("cachetype", ["allranks", "batch"])
@pytest.mark.parametrize("textstate", ["complete", "partial", "partial_with_older_combined", "older_combined"])
def test_a_restart_with_fewer_ranks_keeps_the_earlier_estimators(
    tmp_path: Path, celltexts: list[str], cachetype: str, textstate: str
) -> None:
    """A restart with one rank must keep the estimators of both ranks of the earlier job."""
    from artistools.cache import main as cachemain
    from artistools.estimators.core import CACHEVERSION
    from artistools.estimators.core import convert_selected_estimator_batches

    write_model_of_two_cells(tmp_path, nprocs=1)
    (tmp_path / "modelgridrankassignments.out").unlink()
    job = tmp_path / "job0"
    job.mkdir()
    for rank in (0, 1):
        rankfile = job / f"estimators_{rank:04d}.out"
        rankfile.write_text(relabel_cell(celltexts[0], rank), encoding="utf-8")
        os.utime(rankfile, (1000.0, 1000.0))
    expected = at.rustext.estimparse(job, 0, 1)
    metadata = {"cacheversion": str(CACHEVERSION), "textsource_mtime": "1000.0", "textsource": "rank files"}
    if cachetype == "allranks":
        cache = job / "estimators_allranks.out.parquet"
        metadata.update(
            rank_min="0", rank_max="1", textsource_size=str(sum(path.stat().st_size for path in job.iterdir()))
        )
    else:
        cache = job / "estimbatch00_0000_0001.out.parquet.tmp"
    at.misc.write_parquet_atomic(expected, cache, metadata=metadata)
    before = cache.read_bytes()
    if textstate != "complete":
        (job / "estimators_0001.out").unlink()
    if textstate.endswith("older_combined"):
        combined = job / "estimators_allranks.out"
        combined.write_text(celltexts[0], encoding="utf-8")
        os.utime(combined, (995.0, 995.0))
    if textstate == "older_combined":
        (job / "estimators_0000.out").unlink()

    kept = convert_selected_estimator_batches(tmp_path, None, None, verbose=False)
    assert [item.mpiranks for item in kept] == [(0, 1)]
    for caches in (None, kept):
        for cell in (None, 1):
            rows = at.estimators.scan_estimators(tmp_path, modelgridindex=cell, batchcaches=caches).collect()
            assert sorted(rows["modelgridindex"].to_list()) == ([0, 1] if cell is None else [1])
    if textstate != "complete":
        cachemain(argsraw=["delete", "-f", str(tmp_path)])
        assert cache.read_bytes() == before


def test_a_cell_selection_reads_its_batch_before_a_restart(tmp_path: Path, celltexts: list[str]) -> None:
    """Check that the reader finds the cell of rank 1 after a restart with only rank 0."""
    from artistools.estimators.core import CACHEVERSION
    from artistools.estimators.core import convert_selected_estimator_batches

    write_model_of_two_cells(tmp_path, nprocs=1)
    (tmp_path / "modelgridrankassignments.out").unlink()
    job = tmp_path / "job0"
    job.mkdir()
    for rank in (0, 1):
        textfile = job / f"estimators_{rank:04d}.out"
        textfile.write_text(relabel_cell(celltexts[0], rank), encoding="utf-8")
        at.misc.write_parquet_atomic(
            at.rustext.estimparse(job, rank, rank),
            job / f"estimbatch{rank:02d}_{rank:04d}_{rank:04d}.out.parquet",
            metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": "1000.0"},
        )
        textfile.unlink()

    with mock.patch("artistools.estimators.core.batched", side_effect=batched_by_one):
        kept = convert_selected_estimator_batches(tmp_path, None, None, verbose=False)
        for caches in (None, kept):
            rows = at.estimators.scan_estimators(tmp_path, modelgridindex=1, batchcaches=caches).collect()
            assert rows["modelgridindex"].to_list() == [1]


@pytest.mark.parametrize("source", ["files", "log", "assignments"])
def test_estimator_conversion_uses_the_ranks_of_each_job(tmp_path: Path, celltexts: list[str], source: str) -> None:
    """A change of the rank count must keep each cell of an earlier job."""
    write_model_of_two_cells(tmp_path, nprocs=1 if source == "files" else 2)
    job = tmp_path / "job0"
    job.mkdir()
    if source == "files":
        (tmp_path / "modelgridrankassignments.out").unlink()
        for rank in (0, 1):
            (job / f"estimators_{rank:04d}.out").write_text(relabel_cell(celltexts[0], rank), encoding="utf-8")
    else:
        (job / "estimators_0000.out").write_text("".join(two_cell_texts(celltexts[:1])), encoding="utf-8")
        if source == "log":
            (job / "output_0-0.txt").write_text("rank 0 of [0..0] in MPI_COMM_WORLD\n", encoding="utf-8")
        else:
            (job / "modelgridrankassignments.out").write_text("#rank nstart ndo ndo_nonempty\n0 0 2 2\n")

    assert at.estimators.scan_estimators(tmp_path, modelgridindex=1).collect()["modelgridindex"].to_list() == [1]
    assert at.estimators.scan_estimators(tmp_path).collect()["modelgridindex"].to_list() == [0, 1]


@pytest.mark.parametrize("source", ["log", "assignments"])
def test_a_copied_job_folder_needs_no_model_to_give_its_timesteps(
    tmp_path: Path, celltexts: list[str], source: str
) -> None:
    """Check that the log or the assignments give the rank count of a copied job folder with no model.txt."""
    from artistools.misc import get_runfolder_timesteps

    for filename, mtime in (("estimators_allranks.out", 1000.0), ("estimators_0000.out", 2000.0)):
        (tmp_path / filename).write_text("".join(celltexts), encoding="utf-8")
        os.utime(tmp_path / filename, (mtime, mtime))
    if source == "log":
        (tmp_path / "output_0-0.txt").write_text("rank 0 of [0..0] in MPI_COMM_WORLD\n", encoding="utf-8")
    else:
        (tmp_path / "modelgridrankassignments.out").write_text("#rank nstart ndo ndo_nonempty\n0 0 1 1\n")

    assert len(get_runfolder_timesteps(tmp_path)) == len(celltexts)


def test_conversion_drops_an_incomplete_timestep_of_a_job_with_fewer_ranks(
    tmp_path: Path, celltexts: list[str]
) -> None:
    """The assignments of the model folder split the cells over two ranks, and the earlier job had one rank.

    The conversion counted only the cell that the current assignments give to rank 0. Thus it kept a last timestep
    that lacked the other cell.
    """
    write_model_of_two_cells(tmp_path, nprocs=2)
    job = tmp_path / "job0"
    job.mkdir()
    (job / "output_0-0.txt").write_text("rank 0 of [0..0] in MPI_COMM_WORLD\n", encoding="utf-8")
    (job / "estimators_0000.out").write_text("".join(two_cell_texts(celltexts[:3], [2])), encoding="utf-8")

    dfestim = at.estimators.scan_estimators(tmp_path).collect()
    assert dfestim.select("timestep", "modelgridindex").rows() == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_incomplete_newer_rank_files_leave_the_file_of_all_ranks_in_use(
    tmp_path: Path, celltexts: list[str], write_zstd_frames: Callable[[Path, Sequence[str]], None]
) -> None:
    """A user can keep only the file of rank 0, and a copy can make it newer than the file of all ranks.

    The files of the ranks are then incomplete, thus they cannot give a cache. With no cache, the file of all ranks
    gives it. An existing cache stays, because a stale file of all ranks can hold fewer timesteps than that cache.
    """
    write_model_of_two_cells(tmp_path, nprocs=2)

    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(
        allranksfile,
        [relabel_cell(celltext, modelgridindex) for celltext in celltexts[:40] for modelgridindex in (0, 1)],
    )
    os.utime(allranksfile, (1000.0, 1000.0))
    rankfiles = [tmp_path / f"estimators_{rank:04d}.out" for rank in (0, 1)]
    rankfiles[0].write_text("".join(celltexts), encoding="utf-8")
    os.utime(rankfiles[0], (2000.0, 2000.0))

    cachefile = tmp_path / "estimators_allranks.out.parquet"
    dfestim = at.estimators.scan_estimators(tmp_path).collect()
    assert dfestim["timestep"].n_unique() == 40
    assert dfestim.height == 80
    assert pl.read_parquet_metadata(cachefile)["textsource"] == "allranks file"

    # the complete files of the ranks, e.g. after the script of ARTIS combined them while the job ran, give the cache
    rankfiles[1].write_text("".join(relabel_cell(celltext, 1) for celltext in celltexts), encoding="utf-8")
    for rankfile in rankfiles:
        os.utime(rankfile, (3000.0, 3000.0))
    assert at.estimators.scan_estimators(tmp_path).collect().height == 2 * len(celltexts)
    assert pl.read_parquet_metadata(cachefile)["textsource"] == "rank files"

    # a user then removes the file of rank 1, and the cache with all the timesteps stays
    rankfiles[1].unlink()
    assert at.estimators.scan_estimators(tmp_path).collect().height == 2 * len(celltexts)
    assert pl.read_parquet_metadata(cachefile)["textsource"] == "rank files"


def test_conversion_keeps_a_complete_last_timestep_of_the_ranks_that_it_reads(
    tmp_path: Path, celltexts: list[str]
) -> None:
    """The conversion reads the files of the ranks that input.txt gives, and each timestep holds only their cells.

    A last timestep with all the cells of these ranks is complete, also when modelgridrankassignments.out names more
    ranks.
    """
    write_model_of_two_cells(tmp_path, nprocs=1)
    (tmp_path / "estimators_0000.out").write_text("".join(celltexts), encoding="utf-8")
    (tmp_path / "estimators_0001.out").write_text(
        "".join(relabel_cell(celltext, 1) for celltext in celltexts), encoding="utf-8"
    )

    dfestim = at.estimators.scan_estimators(tmp_path).collect()
    assert dfestim["timestep"].n_unique() == len(celltexts)


def test_conversion_reads_once_a_text_that_changed_before_the_read(
    tmp_path: Path,
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """The text can change after the check of the caches and before the read, e.g. during an earlier conversion.

    Such a text needs one read, and the cache gets the time that the text had at that read.
    """
    import artistools.estimators.core
    from artistools.estimators.core import convert_estimator_batch_caches
    from artistools.estimators.core import get_estimator_batch_states

    copy_model_inputs(modelpath, tmp_path, [])
    allranksfile = tmp_path / "estimators_allranks.out.zst"
    write_zstd_frames(allranksfile, celltexts[:40])
    os.utime(allranksfile, (1000.0, 1000.0))
    states = get_estimator_batch_states(tmp_path, None, None)

    write_zstd_frames(allranksfile, celltexts)
    os.utime(allranksfile, (2000.0, 2000.0))
    with mock.patch.object(
        artistools.estimators.core, "convert_text_to_parts", wraps=artistools.estimators.core.convert_text_to_parts
    ) as mockread:
        convert_estimator_batch_caches(tmp_path, states, verbose=False)

    assert mockread.call_count == 1
    cachefile = tmp_path / "estimators_allranks.out.parquet"
    assert pl.read_parquet_metadata(cachefile)["textsource_mtime"] == "2000.0"
    assert pl.read_parquet(cachefile)["timestep"].n_unique() == len(celltexts)


def test_runfolder_timesteps_of_a_compressed_rank_file_that_a_job_cut(
    tmp_path: Path, celltexts: list[str], write_zstd_frames: Callable[[Path, Sequence[str]], None]
) -> None:
    """A job that stops during a write can leave a file of a rank that ends inside a zstd frame.

    The timesteps of the job folder then come from the complete frames, as the parser reads them. The cut file must
    not stop the commands that look for the job folders.
    """
    from artistools.misc import get_runfolder_timesteps

    rankfile = tmp_path / "estimators_0000.out.zst"
    write_zstd_frames(rankfile, celltexts)
    rankfile.write_bytes(rankfile.read_bytes()[:-10])

    assert get_runfolder_timesteps(tmp_path) == tuple(range(len(celltexts) - 1))


def test_conversion_drops_an_incomplete_timestep_of_a_job_of_one_timestep(
    tmp_path: Path,
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """modelgridrankassignments.out gives the count of cells in a complete timestep.

    A job of one timestep has no other timestep to give this count. The restart writes the timestep again, but the
    reader keeps the timestep of the earlier job, thus the conversion must drop the incomplete timestep.
    """
    copy_model_inputs(modelpath, tmp_path, [])
    (tmp_path / "modelgridrankassignments.out").write_text("#rank nstart ndo ndo_nonempty\n0 0 1 1\n1 1 1 1\n")
    celltext = celltexts[0]
    write_zstd_frames(tmp_path / "estimators_allranks.out.zst", [celltext])

    assert at.estimators.scan_estimators(tmp_path).collect().is_empty()
    assert pl.read_parquet(tmp_path / "estimators_allranks.out.parquet").is_empty()


def test_scan_gives_zero_only_for_a_null_that_means_zero(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """A batch cache of an earlier artistools version can hold a null for a quantity that a whole rank lacks.

    ARTIS omits a species with no abundance, thus a null of a quantity of an ion, an element, or an isotope means
    zero. A new conversion gives zero there. A null of Te means missing data, and it must stay a null. The fill took
    only the columns of an ion, thus nnelement_Fe of an earlier cache stayed a null where a new cache gives zero.
    """
    from artistools.estimators.core import CACHEVERSION
    from artistools.misc import write_parquet_atomic

    copy_model_inputs(modelpath, tmp_path, ["estimators_0000.out"])
    os.utime(tmp_path / "estimators_0000.out", (1000.0, 1000.0))
    nullcolumns = ("nnion_Fe_II", "gamma_R_Fe_II", "nnelement_Fe", "nniso_Ni56", "Te")
    dfbatch = (
        at.rustext
        .estimparse(tmp_path, 0, 0)
        .with_columns(nniso_Ni56=pl.lit(1.0, dtype=pl.Float32))
        .with_columns(pl.when(pl.col("timestep") == 0).then(None).otherwise(pl.col(nullcolumns)).name.keep())
    )
    assert dfbatch["nnion_Fe_II"].null_count() == 1
    write_parquet_atomic(
        dfbatch,
        tmp_path / "estimbatch00_0000_0000.out.parquet.tmp",
        metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": "1000.0"},
    )

    dfestim = at.estimators.scan_estimators(tmp_path).collect()
    assert not (tmp_path / "estimators_allranks.out.parquet").exists()
    for column in nullcolumns[:-1]:
        assert dfestim.filter(pl.col("timestep") == 0)[column].item() == pytest.approx(0.0), column
    assert dfestim.filter(pl.col("timestep") == 0)["Te"].item() is None
    assert dfestim["Te"].null_count() == 1


def test_scan_estimators_reads_the_file_of_all_ranks(
    tmp_path: Path,
    celltexts: list[str],
    write_zstd_frames: Callable[[Path, Sequence[str]], None],
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
) -> None:
    """A job folder with the estimator file of all ranks gives the same rows as the files of the ranks.

    Each folder gets one parquet cache and no batch caches, from either form of text. An archived job folder keeps the
    cache and drops the text file, and the cache then stays in use.
    """
    from artistools.misc import get_runfolder_timesteps

    perrankfolder = tmp_path / "perrank"
    allranksfolder = tmp_path / "allranks"
    for folder in (perrankfolder, allranksfolder):
        folder.mkdir()
        copy_model_inputs(modelpath, folder, [])
    shutil.copy(modelpath / "estimators_0000.out", perrankfolder / "estimators_0000.out")
    write_zstd_frames(allranksfolder / "estimators_allranks.out.zst", celltexts)

    assert get_runfolder_timesteps(allranksfolder) == get_runfolder_timesteps(perrankfolder)
    dfexpected = at.estimators.scan_estimators(perrankfolder).collect().sort("timestep", "modelgridindex")
    dfallranks = at.estimators.scan_estimators(allranksfolder).collect().sort("timestep", "modelgridindex")
    pltest.assert_frame_equal(dfallranks, dfexpected, check_column_order=False, abs_tol=0.0)

    cachefile = allranksfolder / "estimators_allranks.out.parquet"
    assert pl.read_parquet_metadata(cachefile)["textsource"] == "allranks file"
    assert pl.read_parquet_metadata(perrankfolder / "estimators_allranks.out.parquet")["textsource"] == "rank files"
    assert not list(tmp_path.glob("*/estimbatch*"))

    cachemtime = cachefile.stat().st_mtime_ns
    (allranksfolder / "estimators_allranks.out.zst").unlink()
    get_runfolder_timesteps.cache_clear()
    assert get_runfolder_timesteps(allranksfolder) == get_runfolder_timesteps(perrankfolder)
    dfarchived = at.estimators.scan_estimators(allranksfolder).collect().sort("timestep", "modelgridindex")
    pltest.assert_frame_equal(dfarchived, dfexpected, check_column_order=False, abs_tol=0.0)
    assert cachefile.stat().st_mtime_ns == cachemtime

    # the files of the ranks win over a cache of all ranks without its text file
    (allranksfolder / "estimators_0000.out").write_text("".join(celltexts[:10]), encoding="utf-8")
    get_runfolder_timesteps.cache_clear()
    assert get_runfolder_timesteps(allranksfolder) == tuple(range(10))
    dfnewcache = at.estimators.scan_estimators(allranksfolder).collect().sort("timestep", "modelgridindex")
    pltest.assert_frame_equal(dfnewcache, dfexpected.head(10), check_column_order=False, abs_tol=0.0)


@pytest.mark.parametrize(
    ("badline", "errormessage"),
    [
        ("populations    Z=26  1: 6.226e+05  2: NOTANUMBER", 'could not parse "NOTANUMBER" as a number'),
        ("gamma_R        Z=26  120: 1.0", "no roman numeral for ion stage 120"),
        ("gamma_R        Z=999  1: 1.0", "no element symbol for atomic number 999"),
        ("populations    Z=26  1: 1.0  1: 2.0", "a column was given two values for one cell"),
    ],
)
def test_estimparse_malformed_line(tmp_path: Path, badline: str, errormessage: str) -> None:
    """Check that bad estimator data gives a Python exception with the file and the line, and not a Rust panic."""
    (tmp_path / "estimators_0000.out").write_text(
        f"timestep 0 modelgridindex 0 TR 2000 Te 2000 W 1 TJ 2000 nne 71393.3\n{badline}\n\n"
    )

    with pytest.raises(Exception, match=f"estimators_0000.out:2: {re.escape(errormessage)}"):
        at.rustext.estimparse(tmp_path, 0, 0)


def test_add_derived_estimator_columns_preserves_nulls() -> None:
    """A null number density is zero, but a null in a different column stays null.

    A number density column that a whole MPI rank omitted arrives as null. The reader fills such a value with zero
    inside one estimator file, thus a null here must also be zero. Else one ion has two values for two ranks.
    """
    pldf = pl.LazyFrame({
        "timestep": [0, 1],
        "modelgridindex": [0, 0],
        "Te": [5000.0, None],
        "nne": [None, 1.0e8],
        "nnelement_Fe": [2.0, None],
        "nnelement_Ni": [3.0, 4.0],
        "nnion_Fe_II": [None, 1.5],
        "nniso_Ni56": [None, 3.0],
    })

    dfout = at.estimators.add_derived_estimator_columns(pldf).collect()

    assert dfout["nnelement_Fe"].to_list() == [2.0, 0.0]
    assert dfout["nnion_Fe_II"].to_list() == [0.0, 1.5]
    assert dfout["nniso_Ni56"].to_list() == [0.0, 3.0]
    assert dfout["nntot"].to_list() == [5.0, 4.0]

    assert dfout["Te"].to_list() == [5000.0, None]
    assert dfout["nne"].to_list() == [None, 1.0e8]


def test_estimparse_rejects_missing_nne(tmp_path: Path) -> None:
    """A '*nne' estimator must not be divided by another cell's electron density.

    The nne column is only as long as the current row once this cell has set it, so a cell header without nne has
    to be an error rather than silently reusing the previous cell's value.
    """
    (tmp_path / "estimators_0000.out").write_text(
        "timestep 0 modelgridindex 0 TR 2000 Te 2000 W 1 TJ 2000 nne 1.0e5\n"
        "Alpha_R*nne    Z=26  2: 2.0e5\n"
        "timestep 0 modelgridindex 1 TR 2000 Te 2000 W 1 TJ 2000\n"
        "Alpha_R*nne    Z=26  2: 4.0e5\n\n",
        encoding="utf-8",
    )

    with pytest.raises(Exception, match="nne is not set for this cell"):
        at.rustext.estimparse(tmp_path, 0, 0)


def test_estimparse_divides_by_own_cell_nne(tmp_path: Path) -> None:
    """Each cell's '*nne' estimator is divided by that same cell's electron density."""
    (tmp_path / "estimators_0000.out").write_text(
        "timestep 0 modelgridindex 0 TR 2000 Te 2000 W 1 TJ 2000 nne 1.0e5\n"
        "Alpha_R*nne    Z=26  2: 2.0e5\n"
        "timestep 0 modelgridindex 1 TR 2000 Te 2000 W 1 TJ 2000 nne 4.0e5\n"
        "Alpha_R*nne    Z=26  2: 8.0e5\n\n",
        encoding="utf-8",
    )

    dfest = at.rustext.estimparse(tmp_path, 0, 0).sort("modelgridindex")

    assert dfest["nne"].to_list() == pytest.approx([1.0e5, 4.0e5])
    assert dfest["Alpha_R_Fe_II"].to_list() == pytest.approx([2.0, 2.0])


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_estimator_default_plotlist_skips_absent_elements(mockplot: mock.MagicMock) -> None:
    """The built-in plot list names particular elements, which most models do not contain."""
    funcoutpath = outputpath / "test_estimator_default_plotlist"
    funcoutpath.mkdir(exist_ok=True, parents=True)

    # testmodel has no Sr, so the default averageionisation/populations plots must be skipped rather than raising
    at.estimators.plot(argsraw=[], modelpath=modelpath, timedays=300, outputfile=funcoutpath)

    # the element-independent default subplots (rho and TR) are still drawn
    assert len(mockplot.call_args_list) >= 2
    for call in mockplot.call_args_list:
        yvalues = np.array(call[0][2], dtype=float)
        assert np.all(np.isfinite(yvalues))
        assert np.all(yvalues > 0.0)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_estimator_ion_series_skips_an_ion_with_no_column(mockplot: mock.MagicMock) -> None:
    """An ion of the model can have no column of a series, e.g. the top ion has no gamma_NT.

    testmodel holds Fe V as an ion but writes no gamma_NT_Fe_V. The plot took the ion from
    compositiondata.txt and then asked polars for that column, which raised ColumnNotFoundError.
    """
    funcoutpath = outputpath / "test_estimator_ion_series_skips_an_ion_with_no_column"
    funcoutpath.mkdir(exist_ok=True, parents=True)

    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath,
        timedays=300,
        outputfile=funcoutpath,
        plotlist=[[["gamma_NT", ["Fe IV", "Fe V"]]]],
    )

    # Fe IV holds a column and Fe V does not, thus one line reaches the plot
    assert len(mockplot.call_args_list) == 1
    yvalues = np.array(mockplot.call_args_list[0][0][2], dtype=float)
    assert np.all(np.isfinite(yvalues))


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_estimator_levelpopulation_dn_on_dvel(mockplot: mock.MagicMock) -> None:
    """Plotting dN/dv needs the inner shell velocity, which is a derived model column."""
    funcoutpath = outputpath / "test_estimator_levelpopulation_dn_on_dvel"
    funcoutpath.mkdir(exist_ok=True, parents=True)

    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath,
        timedays=300,
        outputfile=funcoutpath,
        plotlist=[[["levelpopulation_dn_on_dvel", ["Fe II 5"]]]],
    )

    assert mockplot.call_args_list, "nothing was plotted"
    yvalues = np.array(mockplot.call_args_list[0][0][2], dtype=float)
    assert np.all(np.isfinite(yvalues))
    assert np.all(yvalues >= 0.0)


def test_levelpopulation_takes_the_bins_of_the_axis() -> None:
    """The cells of a bin give one point. dN/dv takes the width of each shell as the weight, and n_i takes the volume.

    The series gave one point for each cell, thus it ignored --xbins and --histogram.
    """
    timestep = 54
    tmid = float(at.get_timestep_times(modelpath, loc="mid")[timestep])
    # the order of the rows does not give the index of a cell
    modeldata = pl.DataFrame({
        "modelgridindex": [2, 0, 1],
        "vel_r_min_kmps": [3000.0, 0.0, 1000.0],
        "vel_r_max_kmps": [6000.0, 1000.0, 3000.0],
        "volume": [10.0, 1.0, 3.0],
    })
    dfnltepops = pl.DataFrame({
        "Z": 26,
        "ion_stage": 2,
        "level": 0,
        "modelgridindex": [0, 1, 2],
        "timestep": timestep,
        "n_NLTE": [1.0, 3.0, 5.0],
    })
    estimators = pl.LazyFrame({
        "timestep": timestep,
        "modelgridindex": [0, 1, 2],
        "xvalue": [500.0, 2000.0, 4500.0],
        "xvalue_binned": [1500.0, 1500.0, 4500.0],
        "xbin_lower": [0.0, 0.0, 3000.0],
        "xbin_upper": [3000.0, 3000.0, 6000.0],
    })
    expectedbins = {
        # the number of each cell is n_i times its volume, thus the first bin has 1 + 9 in a width of 3000 km/s
        "levelpopulation_dn_on_dvel": [10.0 / 3000.0, 50.0 / 3000.0],
        "levelpopulation": [10.0 / 4.0, 5.0],
    }
    args = argparse.Namespace()
    with (
        mock.patch.object(plotestimators, "get_levelpop_modeldata", return_value=(modeldata, tmid)),
        mock.patch.object(plotestimators, "read_nltepops", return_value=dfnltepops),
    ):
        for seriestype, expected in expectedbins.items():
            (plan,) = plotestimators.get_levelpop_plans(
                {}, seriestype, ["Fe II 0"], [timestep], [0, 1, 2], modelpath, estimators
            )
            dflinepoints = plotestimators.get_line_points(plan.dfseries, args).collect()
            assert dflinepoints["xvalue_binned"].to_list() == [1500.0, 4500.0]
            assert dflinepoints["xbin_lower"].to_list() == [0.0, 3000.0]
            assert np.allclose(dflinepoints["yvalue_binned"], expected, rtol=1e-12, atol=0.0), seriestype


def test_levelpopulation_and_averageexcitation_exclude_nlte_markers() -> None:
    """Check that a marker for Fe III excludes Fe II only at the same timestep."""
    dfnltepops = pl.DataFrame({
        "Z": 26,
        "ion_stage": [2, 2, 3, 2, 2],
        "timestep": [53, 53, 53, 54, 54],
        "modelgridindex": 0,
        "level": [0, -1, 0, 0, -1],
        "n_NLTE": [1.0, 9.0, -1.0, 1.0, 3.0],
    })
    estimators = pl.LazyFrame({
        "timestep": [53, 54],
        "modelgridindex": 0,
        "Te": 6000.0,
        "deltavol_deltat": 1.0,
        "xvalue": 0.5,
        "xvalue_binned": 0.5,
    })
    with mock.patch("artistools.nltepops.core.read_nltepops_cached", return_value=dfnltepops):
        (excitation,) = plotestimators.get_average_excitation_plans(
            {}, ["Fe II"], [53, 54], [0], estimators, modelpath, "Te"
        )
        (population,) = plotestimators.get_levelpop_plans(
            {}, "levelpopulation", ["Fe II -1"], [53, 54], [0], modelpath, estimators
        )
    assert excitation.dfseries.collect()["timestep"].to_list() == [54]
    assert population.dfseries.collect()["yvalue"].item() == pytest.approx(3.0)


def test_get_averageexcitation() -> None:
    """The average excitation energy must be the population-weighted mean level energy of the ion."""
    dfpops = at.nltepops.read_nltepops(modelpath).filter((pl.col("Z") == 26) & (pl.col("ion_stage") == 2))
    timestep = min(dfpops["timestep"].to_list())
    dftexc = pl.LazyFrame({"timestep": [timestep], "modelgridindex": [0], "T_exc": [6000.0]})

    dfavgexc = at.estimators.get_averageexcitation(modelpath, 26, 2, dftexc, dfnltepops=dfpops.lazy()).collect()
    assert len(dfavgexc) == 1

    avgexc = dfavgexc["averageexcitation"].item()
    assert avgexc == pytest.approx(0.2096323301213659, rel=1e-6, abs=0.0)

    ionlevels = (
        at.atomic.get_levels(modelpath).filter((pl.col("Z") == 26) & (pl.col("ion_stage") == 2))["levels"].item()
    )
    assert ionlevels is not None

    # the mean must lie between the lowest and highest level energies of the ion
    dfts = dfpops.filter((pl.col("timestep") == timestep) & (pl.col("modelgridindex") == 0))
    occupiedlevels = dfts.filter(pl.col("level") >= 0)["level"].to_list()
    energiesoccupied = ionlevels.filter(pl.col("levelindex").is_in(occupiedlevels))
    assert energiesoccupied["energy_ev"].min() <= avgexc <= energiesoccupied["energy_ev"].max()

    # weighting by hand over the resolved levels only must bracket the value, which also includes the superlevel
    dfresolved = dfts.filter(pl.col("level") >= 0).join(
        ionlevels.select(level=pl.col("levelindex").cast(pl.Int64), energy_ev="energy_ev"), on="level", how="inner"
    )
    avgexc_resolvedonly = float((dfresolved["energy_ev"] * dfresolved["n_NLTE"]).sum()) / float(dfts["n_NLTE"].sum())
    assert avgexc >= avgexc_resolvedonly, "adding the superlevel population can only raise the mean energy"

    # the superlevel stands in for the levels above the resolved ones, thus this ion must hold one
    assert float(dfts.filter(pl.col("level") < 0)["n_NLTE"].sum()) > 0.0

    # a plain mean of the occupied level energies is 3.21 eV, thus the populations decide the result
    assert avgexc < 0.5 * float(energiesoccupied["energy_ev"].mean())


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_estimator_averageexcitation_plot(mockplot: mock.MagicMock) -> None:
    """The averageexcitation plot item must draw a finite series for each requested ion."""
    funcoutpath = outputpath / "test_estimator_averageexcitation"
    funcoutpath.mkdir(exist_ok=True, parents=True)

    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath,
        plotlist=[[["averageexcitation", ["Fe II", "Fe III"]]]],
        timedays=300,
        outputfile=funcoutpath,
    )

    assert len(mockplot.call_args_list) >= 2
    for call in mockplot.call_args_list:
        yvalues = np.array(call[0][2], dtype=float)
        assert np.all(np.isfinite(yvalues))
        assert np.all(yvalues >= 0.0), "an excitation energy above the ground state cannot be negative"


def test_averageexcitation_plotitem_needs_nlte_files(tmp_path: Path) -> None:
    """The default plot list must drop averageexcitation for a model with no NLTE population files.

    The command then said that the model did not hold the element, although the model held Fe.
    """
    from artistools.estimators.plotestimators import get_default_plotitem_skip_reason

    plotitem = [["averageexcitation", ["Fe II"]]]
    estimatorcolumns = ["timestep", "modelgridindex", "Te", "nnelement_Fe"]

    assert get_default_plotitem_skip_reason(plotitem, estimatorcolumns, modelpath) is None
    assert get_default_plotitem_skip_reason(plotitem, estimatorcolumns, tmp_path) == (
        "the model has no NLTE population files (nlte_*.out)"
    )

    # a rank whose cells all hold no matter writes no file, e.g. rank 0 of a model whose inner shell has no 3D cell
    (tmp_path / "emptyrank0" / "job_from_ts0000").mkdir(parents=True)
    (tmp_path / "emptyrank0" / "job_from_ts0000" / "nlte_0001.out.zst").touch()
    assert get_default_plotitem_skip_reason(plotitem, estimatorcolumns, tmp_path / "emptyrank0") is None

    # with the option WRITE_COMBINED_ALLRANK_OUT_FILES, a job folder holds the NLTE populations of all ranks in one file
    (tmp_path / "allranks" / "job_from_ts0000").mkdir(parents=True)
    (tmp_path / "allranks" / "job_from_ts0000" / "nlte_allranks.out.zst").touch()
    assert get_default_plotitem_skip_reason(plotitem, estimatorcolumns, tmp_path / "allranks") is None


def test_get_elemcolor_is_stable_and_unbounded() -> None:
    """Every element must have a colour, fixed by the element and not by how many plots came before it.

    Colours used to be handed out in call order from a ten-entry list, so an element's colour depended on the
    plots that preceded it in the same process, and the eleventh element raised IndexError.
    """
    from artistools.estimators.plotestimators import colors_tab10
    from artistools.estimators.plotestimators import elementcolors
    from artistools.estimators.plotestimators import get_elemcolor

    assert get_elemcolor(atomic_number=26) == colors_tab10[0]
    assert get_elemcolor(atomic_number=28) == colors_tab10[1]
    assert get_elemcolor(atomic_number=27) == colors_tab10[2]

    # far more elements than the reserved list can hold, in two different orders
    colors_ascending = [get_elemcolor(atomic_number=Z) for Z in range(1, 93)]
    colors_descending = [get_elemcolor(atomic_number=Z) for Z in reversed(range(1, 93))]
    assert colors_ascending == list(reversed(colors_descending))

    # a reserved colour must stay unique to its element, so that Fe, Ni and Co remain identifiable
    reservedZ = {at.get_atomic_number(elsymbol) for elsymbol in elementcolors}
    unreserved = [get_elemcolor(atomic_number=Z) for Z in range(1, 93) if Z not in reservedZ]
    assert not set(elementcolors.values()).intersection(unreserved)

    # a group such as Fegroup or lanthanides has the atomic number -1, and get_elsymbol refuses -1
    assert get_elemcolor(atomic_number=at.get_atomic_number("Fegroup")) not in elementcolors.values()


def test_the_stamp_of_a_batch_cache_decides_the_conversion(tmp_path: Path) -> None:
    """A cache with the stamp of the text source is current, and a different stamp needs the conversion again.

    The test checks the stamp alone. test_an_older_text_does_not_replace_a_newer_cache tests a scan of a current
    cache.
    """
    from artistools.estimators.core import CACHEVERSION
    from artistools.estimators.core import get_rankbatch_parquetpath
    from artistools.estimators.core import rankbatch_parquet_is_current
    from artistools.misc import MTIME_TOLERANCE_S
    from artistools.misc import rankbatch_parquet_staleness

    parquetfilepath = get_rankbatch_parquetpath(tmp_path, [0, 1, 2], 0)
    assert parquetfilepath.name == "estimbatch00_0000_0002.out.parquet"

    # a cache that no conversion wrote yet needs the conversion
    assert (
        rankbatch_parquet_staleness(parquetfilepath, CACHEVERSION, None, textsource_complete=False)
        == "the file does not exist"
    )

    mtime = 1000.0
    at.misc.write_parquet_atomic(
        pl.DataFrame({"timestep": [0]}),
        parquetfilepath,
        metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": str(mtime)},
    )

    # a folder with no text files keeps the cache, and a matching stamp also keeps it
    assert rankbatch_parquet_is_current(parquetfilepath, None, textsource_complete=False)
    assert rankbatch_parquet_is_current(parquetfilepath, mtime, textsource_complete=True)

    # a text source time inside the tolerance keeps the cache, because a file system can move that
    # time with no write
    assert rankbatch_parquet_is_current(parquetfilepath, mtime + 6.0, textsource_complete=True)

    # a text source time outside the tolerance of the stamp needs the conversion again
    assert not rankbatch_parquet_is_current(parquetfilepath, mtime + MTIME_TOLERANCE_S + 10.0, textsource_complete=True)


def test_one_rewritten_rank_file_makes_its_batch_stale(tmp_path: Path) -> None:
    """The newest text file of the batch decides its freshness, and no other file hides it.

    One file, in the unspecified order of a glob, decided for the whole folder. Thus a restart that
    rewrote the file of a later rank kept the stale caches current.
    """
    from artistools.estimators.core import get_batch_textsource_state
    from artistools.estimators.core import get_textsource_mtimes

    for rank in range(3):
        (tmp_path / f"estimators_{rank:04d}.out").write_text("timestep 0\n")

    mtimes = get_textsource_mtimes(tmp_path)
    assert sorted(mtimes.keys()) == [0, 1, 2]

    newest = max(mtimes.values())
    os.utime(tmp_path / "estimators_0002.out", (newest + 100.0, newest + 100.0))
    mtimes = get_textsource_mtimes(tmp_path)

    assert get_batch_textsource_state(mtimes, 0, 2) == (newest + 100.0, True)
    # a batch that does not hold the rewritten rank keeps its own time
    assert get_batch_textsource_state(mtimes, 0, 1) == (max(mtimes[0], mtimes[1]), True)
    # a batch with no text file gives no time, and it is incomplete
    assert get_batch_textsource_state(mtimes, 5, 9) == (None, False)
    # a batch that holds only some of its ranks is incomplete
    assert get_batch_textsource_state(mtimes, 0, 3) == (newest + 100.0, False)


def test_a_link_to_an_absent_rank_file_keeps_the_cache(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """A link to a rank file that no longer exists stopped the read of a model with a readable cache."""
    copy_model_inputs(modelpath, tmp_path, ["estimators_0000.out"])
    dfestim = at.scan_estimators(tmp_path).collect()
    rankfile = tmp_path / "estimators_0000.out"
    rankfile.unlink()
    rankfile.symlink_to(tmp_path / "absent.out")
    pltest.assert_frame_equal(at.scan_estimators(tmp_path).collect(), dfestim, check_row_order=False)


def test_the_stamp_reads_the_file_that_the_parser_reads(tmp_path: Path) -> None:
    """The mtime of a rank comes from the file that the Rust parser selects, and no sibling decides.

    The glob kept an arbitrary candidate of each rank. Thus a leftover sibling such as
    estimators_0000.out.bak could give the stamp while the parser read estimators_0000.out.
    """
    from artistools.estimators.core import get_textsource_mtimes

    outfile = tmp_path / "estimators_0000.out"
    outfile.write_text("timestep 0\n")
    bakfile = tmp_path / "estimators_0000.out.bak"
    bakfile.write_text("timestep 0\n")
    os.utime(bakfile, (outfile.stat().st_mtime + 100.0, outfile.stat().st_mtime + 100.0))

    assert get_textsource_mtimes(tmp_path) == {0: outfile.stat().st_mtime}

    # a compressed file counts only when the plain name is absent, in the order of the parser
    gzfile = tmp_path / "estimators_0001.out.gz"
    gzfile.write_bytes(b"")
    assert get_textsource_mtimes(tmp_path)[1] == gzfile.stat().st_mtime

    # the plain name of the same rank takes the place of the compressed file, even when it is older
    plainfile = tmp_path / "estimators_0001.out"
    plainfile.write_text("timestep 0\n")
    os.utime(gzfile, (plainfile.stat().st_mtime + 100.0, plainfile.stat().st_mtime + 100.0))
    assert get_textsource_mtimes(tmp_path)[1] == plainfile.stat().st_mtime


def write_two_codecomparison_epochs(tmp_path: Path, toy_codecomparison_model: str, lastvelocity_kmps: int) -> Path:
    """Write two epochs with the last shell of the second epoch at the given velocity."""
    # A separate path keeps the cached times of the model with one epoch out of this test.
    virtualpath = Path(toy_codecomparison_model).with_name(f"twoepochs{lastvelocity_kmps}")
    (tmp_path / "ccdata" / "toymodel" / f"phys_toymodel_{virtualpath.name}.txt").write_text(
        "#NTIMES: 2\n"
        "#TIMES[d]: 1.0 2.0\n"
        "#TIME: 1.0\n"
        "#NVEL: 3\n"
        "#vel_mid Te rho nne nntot\n"
        "1000.0 5000.0 1e-13 1e6 1e6\n"
        "2000.0 5100.0 2e-13 2e6 2e6\n"
        "3000.0 5200.0 3e-13 3e6 3e6\n"
        "#TIME: 2.0\n"
        "#NVEL: 3\n"
        "1000.0 6000.0 1e-14 1e5 1e5\n"
        "2000.0 6100.0 2e-14 2e5 2e5\n"
        f"{lastvelocity_kmps} 6200.0 3e-14 3e5 3e5\n"
    )
    return virtualpath


def test_scan_estimators_filters_codecomparison(tmp_path: Path, toy_codecomparison_model: str) -> None:
    """Check that codecomparison applies the same cell and timestep filters as ARTIS."""
    virtualpath = write_two_codecomparison_epochs(tmp_path, toy_codecomparison_model, 3000)
    dfall = at.estimators.scan_estimators(modelpath=virtualpath).collect()
    assert dfall.height == 6, "the unfiltered scan should return every timestep and cell"

    dfone = at.estimators.scan_estimators(modelpath=virtualpath, timestep=1, modelgridindex=2).collect()
    assert dfone.height == 1
    assert dfone["timestep"].item() == 1
    assert dfone["modelgridindex"].item() == 2
    assert np.isclose(dfone["Te"].item(), 6200.0)


def test_codecomparison_shell_with_no_ion_fractions(toy_codecomparison_model: str, tmp_path: Path) -> None:
    """A row of an ionfrac file that gives only the velocity gives NaN to each ion of that shell.

    The TARDIS files of toy06 give such a row for each shell with no nickel. The reader stopped with an AssertionError.
    The shell also gets no density of the element. A plot of the populations of an element then stopped if no shell of
    the file had a fraction.
    """
    (tmp_path / "ccdata" / "toymodel" / "ionfrac_ni_toymodel_toycode.txt").write_text(
        "#NTIMES: 1\n#NSTAGES: 2\n#TIMES[d]: 10.0\n#\n#TIME: 10.0\n#NVEL: 3\n#vel_mid[km/s] ni0 ni1\n"
        "1000.0 0.25 0.75\n2000.0   \n3000.0 0.5 0.5\n"
    )

    estimators = at.codecomparison.read_reference_estimators(toy_codecomparison_model)

    assert np.isclose(estimators[0, 0]["nnion_Ni_II"], 0.75e6)
    assert math.isnan(estimators[0, 1]["nnion_Ni_I"])
    assert math.isnan(estimators[0, 1]["nnion_Ni_II"])
    assert math.isnan(estimators[0, 1]["nnelement_Ni"])
    assert np.isclose(estimators[0, 2]["nnion_Ni_I"], 0.5 * 3e6)
    assert np.isclose(estimators[0, 2]["nnelement_Ni"], 3e6)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_plot_codecomparison_single_epoch(
    mockplot: mock.MagicMock, tmp_path: Path, toy_codecomparison_model: str
) -> None:
    """A code comparison file of one epoch still plots its cells.

    The cell weight of the average is the cell volume times the timestep width. One epoch had a width of zero,
    thus every weight was zero. get_line_points then divided by zero, and drop_nans removed each line.
    """
    at.estimators.plot(
        argsraw=[],
        modelpath=toy_codecomparison_model,
        plotlist=[["Te"]],
        x="velocity",
        timestep="0",
        outputfile=tmp_path / "est.pdf",
    )

    arr_xvalue, arr_yvalue = mockplot.call_args_list[0].args[1:3]
    # the first point repeats the innermost cell at the axis origin, thus the three cells follow it
    assert np.allclose(arr_yvalue[-3:], [5000.0, 5100.0, 5200.0])
    # the file gives the centre velocity of each shell
    assert np.allclose(arr_xvalue[-3:], [1000.0, 2000.0, 3000.0])


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_plot_codecomparison_single_epoch_weights_the_cells_by_volume(
    mockplot: mock.MagicMock, tmp_path: Path, toy_codecomparison_model: str
) -> None:
    """The average over the shells of one epoch weights each shell by its volume.

    One epoch had a timestep width of zero, thus every weight was zero and the average became the plain mean.
    """
    at.estimators.plot(
        argsraw=[], modelpath=toy_codecomparison_model, plotlist=[["Te"]], x="time", outputfile=tmp_path / "est.pdf"
    )

    arr_yvalue = mockplot.call_args_list[0].args[2]
    # the shells have their centres at 1000, 2000, and 3000 km/s, thus their edges are 0, 1500, 2500, and 3500 km/s.
    # Their volumes then have the ratio 27 : 98 : 218
    assert np.allclose(arr_yvalue, (5000.0 * 27 + 5100.0 * 98 + 5200.0 * 218) / 343)


def test_image_of_a_codecomparison_model_gives_each_point_its_shell(
    tmp_path: Path, toy_codecomparison_model: str
) -> None:
    """A code comparison path has no model.txt, thus its estimators give the count of its shells."""
    ((_, _, _, tegrid),) = get_image_panel_calls(
        {"modelpath": toy_codecomparison_model, "timestep": "0", "plotlist": [["Te"]], "dimensionreduce": 2}, tmp_path
    )
    assert tegrid.shape == (400, 200)
    assert np.unique(tegrid.compressed()).tolist() == [5000.0, 5100.0, 5200.0]


def test_codecomparison_image_requires_ion_fractions(
    tmp_path: Path, toy_codecomparison_model: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that the image shows ion fractions and rejects ion densities."""
    (tmp_path / "ccdata" / "toymodel" / "ionfrac_ni_toymodel_toycode.txt").write_text(
        "#NTIMES: 1\n#NSTAGES: 2\n#TIMES[d]: 10.0\n#\n#TIME: 10.0\n#NVEL: 3\n#vel_mid[km/s] ni0 ni1\n"
        "1000.0 0.25 0.75\n2000.0 0.5 0.5\n3000.0 0.75 0.25\n"
    )
    options = {"modelpath": toy_codecomparison_model, "timestep": "0", "dimensionreduce": 2}
    for item, poptype in (
        ("Ni II", "absolute"),
        ("Ni II", "totalpop"),
        ("nnion_Ni_II", "absolute"),
        ("nnelement_Ni", "absolute"),
        ("=nnion_Ni_II", "absolute"),
    ):
        with pytest.raises(SystemExit):
            get_image_panel_calls(options | {"plotlist": [[item]], "poptype": poptype}, tmp_path)
        assert "--ionpoptype elpop" in capsys.readouterr().err

    ((_, _, _, fractions),) = get_image_panel_calls(options | {"plotlist": [["Ni II", "ionpoptype=elpop"]]}, tmp_path)
    assert np.allclose(np.unique(fractions.compressed()), [0.25, 0.5, 0.75])


@pytest.mark.parametrize("lastvelocity_kmps", [3000, 3200])
def test_codecomparison_image_checks_the_shell_edges(
    tmp_path: Path, toy_codecomparison_model: str, capsys: pytest.CaptureFixture[str], lastvelocity_kmps: int
) -> None:
    """Check that an image takes a mean only for shells with the same edges."""
    virtualpath = write_two_codecomparison_epochs(tmp_path, toy_codecomparison_model, lastvelocity_kmps)
    options = {"modelpath": virtualpath, "timestep": "0-1", "dimensionreduce": 2, "plotlist": [["Te"]]}
    if lastvelocity_kmps == 3000:
        ((_, _, _, temperatures),) = get_image_panel_calls(options, tmp_path)
        # Both timesteps cover one day. The volumes at day 2 are eight times the volumes at day 1.
        assert np.allclose(np.unique(temperatures.compressed()), np.array([5000, 5100, 5200]) + 8000 / 9)
    else:
        with pytest.raises(SystemExit):
            get_image_panel_calls(options, tmp_path)
        assert "shell edges" in capsys.readouterr().err
        frames = get_image_panel_calls(options | {"multiplot": True}, tmp_path)
        assert len(frames) == 2
        assert np.allclose(np.unique(frames[1][3].compressed()), [6000, 6100, 6200])


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_codecomparison_estimators_keep_the_shells_of_the_file(
    mockplot: mock.MagicMock, tmp_path: Path, toy_codecomparison_model: str
) -> None:
    """The velocity and the density of each shell come from the code comparison file and not from model.txt.

    The join took the row number of the file as a cell of the ARTIS model. Thus each value got the velocity of a
    different cell, and the density of the model replaced the density of the file. The join also removed each shell
    after the three cells of the model.
    """
    (tmp_path / "ccdata" / "toymodel" / "phys_toymodel_toycode.txt").write_text(
        "#NTIMES: 1\n"
        "#TIMES[d]: 12.0\n"
        "#TIME: 12.0\n"
        "#NVEL: 4\n"
        "#vel_mid Te rho nne nntot\n"
        "1100.0 5000.0 4e-14 1e6 1e6\n"
        "1700.0 5100.0 5e-14 2e6 2e6\n"
        "2600.0 5200.0 6e-14 3e6 3e6\n"
        "3900.0 5300.0 7e-14 4e6 4e6\n"
    )

    dfestimators = at.estimators.scan_estimators(toy_codecomparison_model, join_modeldata=True).collect()

    assert dfestimators["modelgridindex"].to_list() == [0, 1, 2, 3]
    assert np.allclose(dfestimators["vel_r_mid"], [1100e5, 1700e5, 2600e5, 3900e5], rtol=1e-12, atol=0)
    assert np.allclose(dfestimators["rho"], [4e-14, 5e-14, 6e-14, 7e-14], rtol=1e-12, atol=0)
    # the edges of the last shell are the midpoint 3250 km/s, and its centre plus half of the distance to the previous
    # centre, 4550 km/s
    lastshellvolume = 4 / 3 * math.pi * ((4550e5) ** 3 - (3250e5) ** 3) * (12.0 * 86400.0) ** 3
    assert np.isclose(dfestimators["volume"][-1], lastshellvolume, rtol=1e-12, atol=0)
    # the edges of a shell come from its neighbours, thus a selection of one shell keeps them
    dflastshell = at.estimators.scan_estimators(toy_codecomparison_model, modelgridindex=3, join_modeldata=True)
    assert np.isclose(dflastshell.collect()["volume"].item(), lastshellvolume, rtol=1e-12, atol=0)

    at.estimators.plot(
        argsraw=[],
        modelpath=toy_codecomparison_model,
        plotlist=[["Te"]],
        x="velocity",
        timestep="0",
        outputfile=tmp_path / "est.pdf",
    )
    arr_xvalue, arr_yvalue = mockplot.call_args_list[0].args[1:3]
    assert np.allclose(arr_xvalue[-4:], [1100.0, 1700.0, 2600.0, 3900.0])
    assert np.allclose(arr_yvalue[-4:], [5000.0, 5100.0, 5200.0, 5300.0])


def test_exportmassfractions(tmp_path: Path) -> None:
    """Every element the estimators carry should appear, weighted by its standard atomic mass."""
    outfile = tmp_path / "massfracs.txt"
    at.estimators.exportmassfractions.main(argsraw=[], modelpath=modelpath, modelgridindex="0", outputpath=outfile)

    lines = outfile.read_text(encoding="utf-8").splitlines()
    assert lines[0].endswith("d shell 0")
    massfracs = {parts[1]: float(parts[2]) for parts in (line.split() for line in lines[1:])}

    # compositiondata.txt lists only Fe and Co, so an element mass taken from there would drop Ni
    assert set(massfracs) == {"Fe", "Co", "Ni"}
    assert np.isclose(sum(massfracs.values()), 1.0)
    assert np.isclose(massfracs["Fe"], 0.9030389, rtol=1e-5)
    assert np.isclose(massfracs["Co"], 0.0969611, rtol=1e-5)


@pytest.mark.parametrize(
    ("plotarg", "expected"),
    [("te", "Did you mean Te?"), ("notavariable", "--listvariables"), ("rhoo", "Did you mean rho?")],
)
def test_estimator_unknown_variable_suggests_a_name(
    plotarg: str, expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unknown plot variable must name the closest estimator column, or list some of them."""
    with pytest.raises(SystemExit) as excinfo:
        at.estimators.plot(argsraw=[], modelpath=modelpath, outputfile=outputpath, timedays=260, plotlist=[[plotarg]])

    assert excinfo.value.code == 1
    assert expected in capsys.readouterr().err


def test_estimator_valid_ion_accepts_an_ion_and_rejects_a_variable_typo() -> None:
    """The ion test must accept the ion spellings that get_iontuple reads, and reject a variable typo."""
    for good in ("Fe", "Fe II", "FeII", "26", "Fe56"):
        assert plotitems.is_valid_ion(good), good

    for bad in ("te", "notanion", "zz", "999"):
        assert not plotitems.is_valid_ion(bad), bad


def test_estimator_listvariables_collapses_the_species_families(capsys: pytest.CaptureFixture[str]) -> None:
    """--listvariables must name each per-species family one time, and not every column of it."""
    at.estimators.plot(argsraw=[], modelpath=modelpath, listvariables=True)

    out = capsys.readouterr().out
    assert "estimator variables:" in out
    assert "nnion_<ion>" in out
    assert "nnelement_<element>" in out
    assert "init_X_<element or nuclide>" in out

    # the listing names the family, thus no column of it appears in full
    assert "nnion_Fe_II" not in out
    assert "nnelement_Fe" not in out

    # a group of columns that share a prefix appears one time, with a description of the group.
    # The test model has no deposition columns, thus this checks the groups that it does have
    for prefix, description in (
        ("cooling_<name>", "cooling rate"),
        ("heating_<name>", "heating rate"),
        ("init_<name>", "model snapshot"),
        ("vel_<name>", "velocity coordinates"),
    ):
        assert prefix in out, prefix
        assert description in out, description
    assert "cooling_adiabatic" not in out

    # the test model holds no isotope columns, thus read that family from the summariser
    from artistools.estimators.core import summarise_columns

    assert "nniso_<nuclide>" in summarise_columns(["nniso_Fe56", "nniso_Ni_otherstable"])

    # it is far shorter than one line for each column
    assert len(out.splitlines()) < 60


@pytest.mark.parametrize("prefix", ["", "_"])
@mock.patch.object(mplax.Axes, "set_yscale", side_effect=mplax.Axes.set_yscale, autospec=True)
def test_estimator_directive_underscore_is_optional(mockyscale: mock.MagicMock, prefix: str, tmp_path: Path) -> None:
    """A plot directive works with or without its underscore, and each subplot keeps its own scale."""
    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath,
        outputfile=tmp_path,
        timedays=260,
        plotlist=[["TR", [f"{prefix}yscale", "lin"]], ["rho", [f"{prefix}yscale", "log"]]],
    )

    # draw_subplot sets the scale of the directive first, one subplot after the other
    yscales = [call.args[1] for call in mockyscale.call_args_list]
    assert yscales[:2] == ["linear", "log"]


@mock.patch.object(mplax.Axes, "set_ylabel", side_effect=mplax.Axes.set_ylabel, autospec=True)
def test_estimator_ionpoptype_is_local_to_a_subplot(mockylabel: mock.MagicMock, tmp_path: Path) -> None:
    """Each subplot has its own ion population type, and a subplot with no directive gives absolute densities."""
    from artistools.estimators.plotestimators import POPTYPE_YLABELS

    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath,
        outputfile=tmp_path,
        timedays=260,
        plotlist=[
            [["populations", ["Fe II", "Fe III"]]],
            [["populations", ["Fe II", "Fe III"]], ["ionpoptype", "elpop"]],
        ],
    )

    labels = {call.args[1] for call in mockylabel.call_args_list if len(call.args) >= 2}
    assert POPTYPE_YLABELS["absolute"] in labels
    assert POPTYPE_YLABELS["elpop"] in labels


@pytest.mark.parametrize("xminitem", ["xmin=260", ["xmin", 260.0]])
def test_estimator_xmin_is_a_figure_argument_and_not_a_directive(
    xminitem: str | list[t.Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """The subplots share one horizontal axis, thus xmin= names the argument that sets it for the figure.

    normalise_plotitems adds the underscore to the string form alone. Thus the bare list reached the ion branch, and
    it stopped with a TypeError that named no argument.
    """
    with pytest.raises(SystemExit) as excinfo:
        at.estimators.plot(
            argsraw=[], modelpath=modelpath, outputfile=outputpath, timedays=260, plotlist=[["rho", xminitem]]
        )

    assert excinfo.value.code == 1
    message = capsys.readouterr().err
    assert "--xmin" in message
    assert "share one horizontal axis" in message


@mock.patch.object(mplax.Axes, "set_xlim", side_effect=mplax.Axes.set_xlim, autospec=True)
def test_estimator_xmin_argument_sets_the_axis_of_every_subplot(mockxlim: mock.MagicMock, tmp_path: Path) -> None:
    """-xmin and -xmax reach the whole figure, because one horizontal axis serves every subplot."""
    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath,
        outputfile=tmp_path,
        timedays=260,
        plotlist=[["TR"], ["rho"]],
        xmin=1000,
        xmax=4000,
    )

    # the last call on each axes decides the view, and both subplots must end at the requested range
    lastlimits: dict[int, tuple[float, float]] = {}
    for call in mockxlim.call_args_list:
        if len(call.args) >= 3 and call.args[1] is not None and call.args[2] is not None:
            lastlimits[id(call.args[0])] = (float(call.args[1]), float(call.args[2]))

    assert len(lastlimits) == 2, "each of the two subplots must get the limits"
    for limits in lastlimits.values():
        assert np.allclose(limits, (1000.0, 4000.0))


def test_split_species_suffix_reads_a_symbol_that_is_also_a_roman_numeral() -> None:
    """C, V, I, X, and L are element symbols and Roman numerals, thus one reading of a name is not enough.

    In init_X_C the first reading takes X as the element and _C as the ion stage. That reading has to give
    way to the family init_X and the element C.
    """
    from artistools.estimators.core import split_species_suffix

    assert split_species_suffix("init_X_C") == ("init_X", "C")
    assert split_species_suffix("init_X_V") == ("init_X", "V")
    assert split_species_suffix("init_X_Al") == ("init_X", "Al")

    # a suffix that names no element stays out of a species family
    assert split_species_suffix("init_X_Fegroup") is None


def test_split_species_suffix_rebuilds_the_column_name() -> None:
    """Each family and species of the listing must join back into the column name that it came from."""
    from artistools.estimators.core import split_species_suffix

    for colname, expected in (
        ("nnion_Fe_II", ("nnion", "Fe II")),
        ("gamma_NT_Ar_III", ("gamma_NT", "Ar III")),
        ("nnelement_Ar", ("nnelement", "Ar")),
        ("nniso_Co56", ("nniso", "Co56")),
        # an underscore joins the element symbol to any suffix that is not an ion stage
        ("nniso_Fe_otherstable", ("nniso", "Fe_otherstable")),
    ):
        split = split_species_suffix(colname)
        assert split == expected, f"{colname} gave {split}"
        assert split is not None
        family, species = split
        assert f"{family}_{species.replace(' ', '_')}" == colname

    assert split_species_suffix("Te") is None
    assert split_species_suffix("cooling_ff") is None


def test_get_units_takes_a_column_name_or_a_prefix() -> None:
    """The lookup reads a whole column name or the prefix of a family, in LaTeX or in plain text."""
    # a family prefix, with or without its underscore, gives the same units as one of its columns
    for name in ("nniso", "nniso_", "nniso_Fe56", "nniso_Fe_otherstable"):
        assert at.estimators.get_units(name, latex=False) == "cm^-3", name

    assert at.estimators.get_units("nniso") == "cm$^{-3}$"
    assert at.estimators.get_units("nniso", latex=False) == "cm^-3"

    # a prefix of more than one part, and a name that carries the quantity at its end
    assert at.estimators.get_units("gamma_NT_Ar_I", latex=False) == "s^-1"
    assert at.estimators.get_units("init_volume", latex=False) == "cm^3"
    assert at.estimators.get_units("volume_prevtimestep", latex=False) == "cm^3"

    # a suffix names the units of a derived column
    assert at.estimators.get_units("vel_r_min_kmps", latex=False) == "km/s"
    assert at.estimators.get_units("vel_r_min_on_c", latex=False) == "c"
    assert at.estimators.get_units("vel_r_min", latex=False) == "cm/s"

    assert at.estimators.get_units("notavariable") is None


def test_every_estimator_column_has_units_explained() -> None:
    """Each estimator column must give units, or say why it carries none."""
    from artistools.estimators.core import get_variable

    columns = at.estimators.scan_estimators(modelpath).collect_schema().names()
    assert len(columns) > 50, "the test model must hold a representative set of columns"

    unexplained = [col for col in columns if not at.estimators.get_units(col) and not get_variable(col).note]
    assert not unexplained, f"no units for {sorted(unexplained)}"


def test_listvariables_names_the_units_of_a_group_whose_members_differ(capsys: pytest.CaptureFixture[str]) -> None:
    """A group of one unit names it one time. A group of several names the units of each member."""
    at.estimators.plot(argsraw=[], modelpath=modelpath, listvariables=True)
    # the listing wraps its long lines, thus a name and its units can fall on two lines
    out = " ".join(capsys.readouterr().out.split())

    # the cooling rates share one unit, thus the heading carries it
    assert "cooling_<name>" in out
    assert "[erg/s/cm^3]: cooling rate" in out

    # the test model holds vel_r_max_kmps and vel_r_min_kmps but no vel_r_mid_kmps, thus a heading of
    # three variants would name a column that does not exist. Every column takes its own units instead
    assert "vel_<name>, vel_<name>_kmps" not in out
    for member, units in (("r_max", "cm/s"), ("r_max_kmps", "km/s"), ("r_min_on_c", "c")):
        assert f"{member} [{units}]" in out, member

    # the model snapshot columns disagree, thus each of them carries its own units
    assert "kinetic_en_erg [erg]" in out
    assert "logrho [log10(g/cm^3)]" in out


def test_listvariables_names_the_variants_when_every_base_has_them() -> None:
    """A group whose bases all carry the same variants names them one time, with the units of each."""
    from artistools.estimators.core import summarise_columns

    # a complete grid: two bases, each with the plain form and the _on_c form
    complete = summarise_columns(["vel_r_mid", "vel_r_mid_on_c", "vel_x_mid", "vel_x_mid_on_c"])
    assert "vel_<name>, vel_<name>_on_c" in complete
    assert "[cm/s], [c]" in complete

    # one missing variant makes the grid describe a column that does not exist, thus the full listing
    incomplete = summarise_columns(["vel_r_mid", "vel_r_mid_on_c", "vel_x_mid"])
    assert "vel_<name>, vel_<name>_on_c" not in incomplete
    assert "r_mid_on_c [c]" in incomplete


def test_summarise_nuclides_replaces_a_long_family() -> None:
    """A family of more than MAXSPECIES_LISTED nuclides gives a summary, and names the flag for the rest."""
    from artistools.estimators.core import MAXSPECIES_LISTED
    from artistools.estimators.core import summarise_columns

    nuclides = [f"nniso_Fe{massnum}" for massnum in range(40, 40 + MAXSPECIES_LISTED + 5)]
    listing = summarise_columns(nuclides)
    assert "nuclides of 1 elements" in listing
    assert "--listnuclides" in listing
    assert "Fe56" not in listing

    # the same family with every nuclide named
    full = summarise_columns(nuclides, fullnuclides=True)
    assert "Fe56" in full
    assert "--listnuclides" not in full


def test_summarise_columns_keeps_a_family_of_elements_whole() -> None:
    """A family of bare element symbols is short, thus it stays whole however many elements it holds."""
    from artistools.estimators.core import MAXSPECIES_LISTED
    from artistools.estimators.core import summarise_columns

    elements = [f"nnelement_{sym}" for sym in at.atomic.get_elsymbolslist()[1 : MAXSPECIES_LISTED + 20]]
    listing = summarise_columns(elements)

    assert "nuclides" not in listing
    assert "--listnuclides" not in listing
    assert "Fe" in listing


def test_species_placeholder_names_what_a_family_takes() -> None:
    """The heading of a family must name what it takes, and a mixed family must name both kinds."""
    from artistools.estimators.core import species_placeholder

    assert species_placeholder(["Fe", "Ni"]) == "element"
    assert species_placeholder(["Fe II", "Ni III"]) == "ion"
    assert species_placeholder(["Fe56", "Ni_otherstable"]) == "nuclide"

    # init_X_ takes the mass fraction of an element such as init_X_Fe, and of a nuclide such as init_X_Fe52
    assert species_placeholder(["Fe", "Fe52", "Ni56"]) == "element or nuclide"


def test_summarise_ions_breaks_a_range_at_a_gap() -> None:
    """A missing ion stage must break the range, so that the listing names no absent column."""
    from artistools.estimators.core import summarise_ions

    # Fe I and Fe III without Fe II: one range would name nnion_Fe_II, which the model does not hold
    assert summarise_ions(["Fe I", "Fe III"]) == "Fe I, Fe III"
    assert summarise_ions(["Fe I", "Fe II", "Fe IV", "Fe V"]) == "Fe I-II, Fe IV-V"

    # a run with no gap keeps its compact form
    assert summarise_ions(["Fe I", "Fe II", "Fe III"]) == "Fe I-III"
    assert summarise_ions(["Fe III"]) == "Fe III"


def test_estimator_lookup_tables_are_read_only() -> None:
    """AGENTS.md forbids mutable state at module level, thus each lookup table is a read-only view."""
    import artistools.commands
    from artistools.estimators.core import PREFIX_GROUPS
    from artistools.estimators.core import UNITS_BY_SUFFIX
    from artistools.estimators.core import VARIABLES

    for table in (VARIABLES, UNITS_BY_SUFFIX, PREFIX_GROUPS, artistools.commands.COMMANDGROUPS):
        with pytest.raises(TypeError):
            # the type forbids this too, which is the point: the table is read-only at run time as well
            table["newkey"] = "newvalue"  # ty:ignore[invalid-assignment]  # pyrefly: ignore[unsupported-operation]


def test_estimator_keyword_time_selection_refuses_a_conflict() -> None:
    """set_args_from_dict makes a keyword argument a default, thus the name has to count as given."""
    with pytest.raises(SystemExit) as withdays:
        at.estimators.plot(
            argsraw=[], modelpath=modelpath, outputfile=outputpath, plotlist=[["rho"]], timestep=11, timedays=260
        )
    assert withdays.value.code == 1

    with pytest.raises(SystemExit) as withbounds:
        at.estimators.plot(
            argsraw=[],
            modelpath=modelpath,
            outputfile=outputpath,
            plotlist=[["rho"]],
            timestep=11,
            timemin=100,
            timemax=200,
        )
    assert withbounds.value.code == 1


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_estimator_keyword_timestep_reads_an_int(mockplot: mock.MagicMock) -> None:
    """A keyword argument gives an int, and a command line gives a string. Both name one timestep.

    The test ran each of the two and read nothing back, thus it passed even where the two named a
    different timestep.
    """
    drawn = {}
    for timestep in (11, "11"):
        mockplot.reset_mock()
        at.estimators.plot(
            argsraw=[], modelpath=modelpath, outputfile=outputpath, plotlist=[["rho"]], timestep=timestep
        )
        drawn[timestep] = [np.asarray(call.args[2], dtype=float).tolist() for call in mockplot.call_args_list]

    assert drawn[11], "the plot must draw something"
    assert drawn[11] == drawn["11"], "the int and the text must name the same timestep"


def test_classic_estimator_files_follow_zopen_precedence(tmp_path: Path) -> None:
    """The reader must skip a .bak sibling, and it must pick between two compressed forms as zopen does.

    A lexical sort put .bak in front of .gz, and .gz in front of .zst. Both orders differ from the one
    that zopen reads, thus the reader could take a stale file and draw obsolete data without a word.
    """
    import gzip

    from artistools.estimators.estimators_classic import get_classic_estimator_files
    from artistools.misc import get_decompress_open

    with gzip.open(tmp_path / "estimators_0000.out.gz", "wt") as gzfile:
        gzfile.write("stale\n")
    with get_decompress_open(".zst")(tmp_path / "estimators_0000.out.zst", "wt") as zstfile:
        zstfile.write("live\n")
    (tmp_path / "estimators_0000.out.bak").write_text("junk\n")

    allnames = sorted(path.name for path in tmp_path.glob("estimators_????.out*"))
    assert allnames[0] == "estimators_0000.out.bak", "the stale name must sort first, or this proves nothing"

    assert [path.name for path in get_classic_estimator_files(tmp_path)] == ["estimators_0000.out.zst"]

    # the plain file wins over every compressed form, as zopen reads it
    (tmp_path / "estimators_0000.out").write_text("newest\n")
    assert [path.name for path in get_classic_estimator_files(tmp_path)] == ["estimators_0000.out"]


def build_classic_restart_model(
    tmp_path: Path,
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
    *,
    secondfolderfirsttimestep: int | None,
) -> Path:
    """Write a classic model of two job folders, as a restarted run leaves behind."""
    source = at.get_path("testdata") / "test-classicmode_3d"
    copy_model_inputs(source, tmp_path, [])
    # a classic log of one element and no ion, thus a row of the estimators holds no ion population
    (tmp_path / "output_0-0.txt").write_text("[input.c]   element Z = 26\n", encoding="utf-8")

    # each row gives a cell index, TR, Te, W, TJ, grey_depth, the eight rates, and energy_deposition
    rows = "\n".join(" ".join([str(mgi), "5000", "4000", "0.5", "4500", "0", *["0.0"] * 9]) for mgi in (0, 1))
    for folder in ("job0", "job1"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "estimators_0000.out").write_text(rows + "\n")

    if secondfolderfirsttimestep is not None:
        (tmp_path / "job1" / "output_0-0.txt").write_text(
            f"[debug] update_packets: updating packet 0 for timestep {secondfolderfirsttimestep}\n"
        )

    return tmp_path


def test_classic_restart_without_an_offset_is_refused(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """Two job folders that both start at timestep zero write the same keys.

    The later folder took the place of the earlier one in the dictionary, thus a plot showed the wrong
    data and said nothing.
    """
    from artistools.estimators.estimators_classic import read_classic_estimators

    modelpath = build_classic_restart_model(tmp_path, copy_model_inputs, secondfolderfirsttimestep=None)

    # the classic code gives the index 0 to cell 14, the first cell of model.txt with matter
    with pytest.raises(ValueError, match="both give timestep 0 of cell 14"):
        read_classic_estimators(modelpath)


def test_classic_restart_with_an_offset_reads_both_folders(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """A folder whose log gives its first timestep keeps its own keys, thus the read succeeds."""
    from artistools.estimators.estimators_classic import read_classic_estimators

    modelpath = build_classic_restart_model(tmp_path, copy_model_inputs, secondfolderfirsttimestep=2)

    estimators = read_classic_estimators(modelpath)
    assert estimators is not None
    # the classic indices 0 and 1 are cells 14 and 15, the first two cells of model.txt with matter
    assert sorted(estimators) == [(0, 14), (0, 15), (2, 14), (2, 15)]


def write_classic_3d_estimators(
    folder: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None], te_of_classicindex: Sequence[float]
) -> Path:
    """Write a classic 3D model with one row of estimators for each classic cell index, and return its folder.

    model.txt holds 1000 cells, and only 695 of them have matter. The first of these is cell 14.
    """
    folder.mkdir()
    copy_model_inputs(at.get_path("testdata") / "test-classicmode_3d", folder, [])
    # a classic log of one element and no ion, thus a row of the estimators holds no ion population
    (folder / "output_0-0.txt").write_text("[input.c]   element Z = 26\n", encoding="utf-8")
    (folder / "job0").mkdir()
    (folder / "job0" / "output_0-0.txt").write_text("[debug] update_packets: updating packet 0 for timestep 0\n")
    # each row gives a cell index, TR, Te, W, TJ, grey_depth, the eight rates, and energy_deposition
    (folder / "job0" / "estimators_0000.out").write_text(
        "".join(
            " ".join([str(classicindex), "5000", str(te), "0.5", "4500", "0", *["0.0"] * 9]) + "\n"
            for classicindex, te in enumerate(te_of_classicindex)
        )
    )
    return folder


def test_classic_3d_estimators_go_to_the_cells_with_matter(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """The classic code gives an index only to the 3D cells with matter, in the order of model.txt.

    The reader took the classic index as the index of model.txt, thus 0 of the 695 rows went to the correct cell.
    """
    lzmodel, _ = at.scan_modeldata(at.get_path("testdata") / "test-classicmode_3d", printwarningsonly=True)
    cellswithmatter = np.flatnonzero(lzmodel.sort("inputcellid").collect()["rho"].to_numpy() > 0)
    assert len(cellswithmatter) == 695
    # the Te of each row is 10000 K plus the index of its cell in model.txt
    modelpath = write_classic_3d_estimators(
        tmp_path / "model", copy_model_inputs, [10000.0 + cell for cell in cellswithmatter.tolist()]
    )
    dfestimators = (
        at.estimators
        .scan_estimators(modelpath, classicartis=True, join_modeldata=True)
        .sort("modelgridindex")
        .collect()
    )

    assert dfestimators.height == 695
    assert (dfestimators["modelgridindex"] == dfestimators["Te"].round().cast(pl.Int32) - 10000).all()
    assert (dfestimators["init_rho"] > 0.0).all()
    firstcell = dfestimators.row(0, named=True)
    assert firstcell["modelgridindex"] == 14
    assert np.isclose(firstcell["Te"], 10014.0)
    # cell 0 is a corner of the grid at 4.51e9 cm/s, and cell 14 is at 3.31e9 cm/s
    assert np.isclose(firstcell["vel_r_mid"], 3.310070528e9, rtol=1e-6)


def test_classic_3d_index_beyond_the_cells_with_matter_is_refused(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """A classic index of a 3D model must name one of the cells with matter, or the file is not of this model."""
    from artistools.estimators.estimators_classic import read_classic_estimators

    modelpath = write_classic_3d_estimators(tmp_path / "model", copy_model_inputs, [4000.0] * 696)

    with pytest.raises(ValueError, match="only 695 cells with matter"):
        read_classic_estimators(modelpath)


CLASSIC1DPATH = at.get_path("testdata") / "test-classicmode_1d"


def test_classic_estimators_read_a_real_model() -> None:
    """Read the estimators of a classic ARTIS model of one dimension.

    The 3D classic model of the test data does not parse with this reader. Thus this model covers the
    classic code path: the ion counts of output_0-0.txt, the rows of the estimator files, and their job
    folder.
    """
    from artistools.estimators.estimators_classic import read_classic_estimators

    estimators = read_classic_estimators(CLASSIC1DPATH)
    assert estimators is not None

    timesteps = {timestep for timestep, _ in estimators}
    cells = {cell for _, cell in estimators}
    assert cells == {0, 1, 2}, "the model holds the three rank files that the archive keeps"
    assert min(timesteps) == 0
    assert max(timesteps) == 110

    firstcell = estimators[0, 0]
    assert np.isclose(firstcell["Te"], 91313.2, rtol=1e-5)
    assert np.isclose(firstcell["TR"], 91313.2, rtol=1e-5)
    assert np.isclose(firstcell["W"], 1.0, rtol=1e-5)

    # the ion counts of output_0-0.txt slice the row, thus a wrong count misaligns every later element
    assert firstcell["nnion_Al_I"] >= 0.0
    assert len([key for key in firstcell if key.startswith("nnion_")]) > 50

    # plotestimators and exportmassfractions find an element by its symbol and not by its atomic number
    feiondensities = [value for key, value in firstcell.items() if key.startswith("nnion_Fe_")]
    assert sum(feiondensities) > 0.0
    assert np.isclose(firstcell["nnelement_Fe"], sum(feiondensities), rtol=1e-9, atol=0.0)
    # add_derived_estimator_columns derives nntot, thus the reader must not carry its own copy
    assert "nntot" not in firstcell


def copy_classic_1d_model(
    folder: Path, edit_rows: Callable[[list[list[str]]], list[list[str]]], *, lastbreak: bool = True
) -> Path:
    """Copy the classic 1D model to a folder, and give each estimator file the rows that edit_rows returns.

    lastbreak=False writes no line break after the last row.
    """
    import shutil

    shutil.copytree(CLASSIC1DPATH, folder)
    for estimfile in sorted(folder.glob("*/estimators_????.out.zst")):
        with at.zopen(estimfile) as fin:
            rows = [line.split() for line in fin if line.split()]
        text = "".join(" ".join(row) + "\n" for row in edit_rows(rows))
        estimfile.with_suffix("").write_text(text if lastbreak else text.removesuffix("\n"))
        estimfile.unlink()
    return folder


def test_classic_job_folder_with_no_log_gives_one_warning(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The warning about the first timestep names the job folder, thus it does not repeat for each rank file."""
    from artistools.estimators.estimators_classic import read_classic_estimators

    model = copy_classic_1d_model(tmp_path / "model", lambda rows: rows)
    (model / "32086771.slurm" / "output_0-0.txt").unlink()
    assert read_classic_estimators(model) is not None
    assert capsys.readouterr().err.count("No first timestep found") == 1


def test_classic_rows_of_a_force_lte_build_give_no_rates(tmp_path: Path) -> None:
    """A build with FORCE_LTE writes the populations and energy_deposition, and no rates.

    The reader took the last nine numbers of each row as the rates, thus a population became heating_ff.
    """
    from artistools.atomic import get_ionstages_from_outputfile
    from artistools.estimators.estimators_classic import read_classic_estimators

    fullestimators = read_classic_estimators(CLASSIC1DPATH)
    assert fullestimators is not None
    nions = sum(len(ion_stages) for ion_stages in get_ionstages_from_outputfile(CLASSIC1DPATH).values())

    ltemodel = copy_classic_1d_model(tmp_path / "model", lambda rows: [[*row[: 6 + nions], row[-1]] for row in rows])
    estimators = read_classic_estimators(ltemodel)

    assert estimators is not None
    assert estimators.keys() == fullestimators.keys()
    ltecell, fullcell = estimators[10, 1], fullestimators[10, 1]
    assert not any(key.startswith(("heating_", "cooling_")) for key in ltecell)
    assert ltecell == {key: value for key, value in fullcell.items() if not key.startswith(("heating_", "cooling_"))}
    assert fullcell["energy_deposition"] > 0.0


def test_classic_cut_last_row_is_left_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A job that stopped during the write of a row leaves a last row with fewer numbers.

    The reader took the last nine numbers of that row as the rates, thus a population became heating_ff.
    """
    from artistools.estimators.estimators_classic import read_classic_estimators

    fullestimators = read_classic_estimators(CLASSIC1DPATH)
    assert fullestimators is not None
    lasttimestep = max(timestep for timestep, _ in fullestimators)

    # each file holds one cell, thus the cut leaves out the last timestep of each cell
    cutmodel = copy_classic_1d_model(tmp_path / "cut", lambda rows: [*rows[:-1], rows[-1][:-2]])
    estimators = read_classic_estimators(cutmodel)

    assert estimators is not None
    assert estimators == {key: value for key, value in fullestimators.items() if key[0] != lasttimestep}
    assert "the reader skips it" in capsys.readouterr().err

    # a cut inside the last number keeps the count of the numbers, and the row then has no line break
    nobreakmodel = copy_classic_1d_model(
        tmp_path / "nobreak", lambda rows: [*rows[:-1], [*rows[-1][:-1], rows[-1][-1][:2]]], lastbreak=False
    )
    assert read_classic_estimators(nobreakmodel) == estimators

    # a row of a different length before the last row shows an unknown format
    badmodel = copy_classic_1d_model(tmp_path / "bad", lambda rows: [rows[0][:-2], *rows[1:]])
    with pytest.raises(ValueError, match="line 1 has"):
        read_classic_estimators(badmodel)


def test_classic_files_of_an_unknown_format_give_the_known_counts(tmp_path: Path) -> None:
    """Each file holds one row with one number too many, thus no row is a cut row of a stopped job.

    The reader skipped each row, and the scan then stopped with the error of polars for an absent column.
    """
    from artistools.estimators.estimators_classic import read_classic_estimators

    unknownmodel = copy_classic_1d_model(tmp_path / "model", lambda rows: [[*rows[0], "0.0"]])
    with pytest.raises(ValueError, match="no estimator file holds a complete row of a known format"):
        read_classic_estimators(unknownmodel)


def test_classicartis_on_a_modern_model_names_the_difference() -> None:
    """A modern ARTIS run writes the modern estimator format, even with the options of the classic code.

    --classicartis reads the output of the classic ARTIS code, thus its name misleads. A user who gives
    it for a modern model met "invalid literal for int() with base 10: 'timestep'".
    """
    from artistools.estimators.estimators_classic import read_classic_estimators

    with pytest.raises(ValueError, match="format of a modern ARTIS run"):
        read_classic_estimators(modelpath_classic_3d)


def test_scan_estimators_finds_the_classic_format_with_no_flag() -> None:
    """A classic model gave a cross join of the cells and the timesteps with no estimator column, and only a warning."""
    pltest.assert_frame_equal(
        at.estimators.scan_estimators(modelpath=CLASSIC1DPATH).collect(),
        at.estimators.scan_estimators(modelpath=CLASSIC1DPATH, classicartis=True).collect(),
        abs_tol=0.0,
    )


def test_remote_estimator_source_applies_the_row_limit_before_the_filter() -> None:
    """Polars gives the row limit of head().filter() to the IO source as n_rows, which applies before the predicate.

    The reader on the host applied the filter first, and it then gave the first rows that the filter kept. On a local
    path, the reader on the host runs in this process.
    """
    from artistools.estimators.core import scan_remote_estimators

    dfremote = scan_remote_estimators(modelpath, None, [40, 41], classicartis=False, join_modeldata=False)
    dflocal = at.estimators.scan_estimators(modelpath, timestep=[40, 41])
    # the first row is of timestep 40, thus the filter of head(1) keeps no row
    islater = pl.col("timestep") == 41
    assert dfremote.head(1).filter(islater).collect().is_empty()
    pltest.assert_frame_equal(
        dfremote.filter(islater).head(1).collect(), dflocal.filter(islater).head(1).collect(), abs_tol=0.0
    )


def test_makegif_opens_the_gif_and_no_frame(tmp_path: Path) -> None:
    """--open must open the product of the command and not each frame that the product holds.

    save_figure reads --open for each figure, thus a command over many timesteps opened a viewer for each
    frame, and it did not open the gif that holds them.
    """
    outfolder = tmp_path / "frames"
    with mock.patch("subprocess.run") as mockrun:
        at.estimators.plotestimators.main(
            argsraw=[],
            modelpath=modelpath,
            plotlist=[["Te"]],
            timestep="40-42",
            makegif=True,
            open=True,
            outputfile=str(outfolder),
        )

    opened = [call.args[0][1] for call in mockrun.call_args_list]
    assert len(opened) == 1, f"one file must open, not {len(opened)}"
    assert opened[0].endswith(".gif"), opened[0]
    assert len(list(outfolder.glob("*.png"))) == 3, "each timestep must still give a frame"
    assert [giffile.name for giffile in outfolder.glob("*.gif")] == ["plotestimators_evolution_ts040-ts042.gif"]


def test_show_makes_room_for_the_title_above_the_offset_text(tmp_path: Path) -> None:
    """The window of --show must hold all of the title.

    The draw moves the title above the offset text of the y axis. The code measured the height before a draw, thus the
    top of the title was 0.13 inches above the top of the figure.
    """
    titlefits: list[bool] = []

    def show_window() -> None:
        fig = plt.gcf()
        fig.canvas.draw()
        titletop = max(axis.title.get_window_extent().y1 for axis in fig.axes if axis.get_title()) / fig.dpi
        titlefits.append(titletop <= fig.get_figheight())

    with mock.patch.object(plt, "show", side_effect=show_window):
        at.estimators.plotestimators.main(
            argsraw=[
                "W",
                "-timestep",
                "40",
                "-figwidthscale",
                "0.3",
                "--show",
                "-o",
                str(tmp_path / "W.pdf"),
                str(modelpath),
            ]
        )

    assert titlefits == [True]


def test_plotestimators_refuses_one_file_for_two_timesteps(tmp_path: Path) -> None:
    """A -o name with only the field of the format gave two timesteps one file, and one plot replaced the other."""
    with pytest.raises(ValueError, match="Two figures of this command get the path"):
        at.estimators.plotestimators.main(
            argsraw=[],
            modelpath=modelpath,
            plotlist=[["Te"]],
            timestep="40-41",
            multiplot=True,
            outputfile=tmp_path / "est_{format}.pdf",
        )
    assert not list(tmp_path.iterdir())


def test_makegif_takes_the_gif_name_from_o(tmp_path: Path) -> None:
    """-o names the gif that the command makes, and the frames go in the folder that holds it.

    The test for one file read a name that ends in .gif as one frame, thus it refused the name of the
    product that the command makes.
    """
    gifpath = tmp_path / "movie.gif"
    at.estimators.plotestimators.main(
        argsraw=[], modelpath=modelpath, plotlist=[["Te"]], timestep="40-42", makegif=True, outputfile=str(gifpath)
    )

    assert gifpath.is_file(), f"the gif must keep its name, but {list(tmp_path.iterdir())}"
    assert len(list(tmp_path.glob("*.png"))) == 3, "the frames go in the folder of the gif"

    # the folder of the gif can carry a suffix of its own, and the command makes it
    dottedgif = tmp_path / "results.v1" / "movie.gif"
    at.estimators.plotestimators.main(
        argsraw=[], modelpath=modelpath, plotlist=[["Te"]], timestep="40-41", makegif=True, outputfile=str(dottedgif)
    )
    assert dottedgif.is_file(), f"no gif in {list((tmp_path / 'results.v1').iterdir())}"


def test_frames_of_a_gif_print_one_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """Each frame printed its own table with its own header, thus the output of a gif was not one table."""
    gifpath = tmp_path / "movie.gif"
    at.estimators.plotestimators.main(
        argsraw=[],
        modelpath=modelpath,
        plotlist=[["Te"]],
        timestep="40-42",
        makegif=True,
        outputfile=str(gifpath),
        print_data=True,
        write_data=True,
    )
    output = capsys.readouterr().out
    assert output.count(" velocity_kmps ") == 1
    dftable = read_data_file(tmp_path / "movie.txt")
    assert sorted(dftable["timestep"].unique().to_list()) == ["ts040", "ts041", "ts042"]


def test_a_compact_ion_name_reads_the_ion_stage_in_upper_case() -> None:
    """The roman numeral of an ion stage is always in upper case, and the element symbol is not.

    Thus the lower case "i" of "SiII" belongs to silicon, and "SIII" gives S III. The symbols came
    from a set, which holds no order, thus "SiII" took S and read "iII" as the ion stage 3. The order
    of a set of strings also changes with the hash seed, thus one run gave Ni II and another N III.
    """
    from artistools.estimators.plotitems import get_iontuple
    from artistools.estimators.plotitems import is_valid_ion

    for ionstr, elsymbol, ion_stage in (
        # the lower case letter of a symbol never reads as a roman numeral
        ("SiII", "Si", 2),
        ("SiIII", "Si", 3),
        ("NiII", "Ni", 2),
        ("CoII", "Co", 2),
        ("ClII", "Cl", 2),
        # the shorter symbol takes the longer run of roman numerals
        ("SII", "S", 2),
        ("SIII", "S", 3),
        ("NII", "N", 2),
        ("CII", "C", 2),
        ("CIII", "C", 3),
        # a symbol that is a roman numeral of its own still names the element
        ("VII", "V", 2),
        ("FeIII", "Fe", 3),
        # the symbol of the element is not case sensitive
        ("siII", "Si", 2),
        ("sIII", "S", 3),
        ("feII", "Fe", 2),
        ("FEII", "Fe", 2),
    ):
        atomic_number, stage = get_iontuple(ionstr)
        assert at.get_elsymbol(atomic_number) == elsymbol, f"{ionstr} gave {at.get_elsymbol(atomic_number)}"
        assert stage == ion_stage, f"{ionstr} gave the ion stage {stage}"

    # a roman numeral in lower case names no ion stage, thus these names hold no ion
    for ionstr in ("Feii", "FeIi", "feii", "Sii"):
        assert not is_valid_ion(ionstr), f"{ionstr} must name no ion"


def get_cone_cellcount(coneangle: float) -> int:
    """Return the number of cells that -readonlymgi cone selects around the +z axis of the 3D test model."""
    from artistools.estimators.plotestimators import select_cells_along_axis

    args = argparse.Namespace(modelpath=[modelpath_classic_3d], readonlymgi="cone", axis="+z", coneangle=coneangle)
    select_cells_along_axis(args, modelpath_classic_3d)

    return len(args.modelgridindex)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_estimator_snapshot_classic_3d_cone(mockplot: mock.MagicMock) -> None:
    """-readonlymgi cone selects the cells within -coneangle of the axis.

    The parser did not define -coneangle, which make_cone reads, thus the cone path stopped with
    AttributeError before this test existed.
    """
    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        plotlist=[["Te"]],
        outputfile=outputpath / "test_estimator_snapshot_classic_3d_cone.pdf",
        timedays=4,
        readonlymgi="cone",
        axis="+z",
        coneangle=60.0,
    )

    xvalues = np.concatenate([np.array(callargs[0][1], dtype=float) for callargs in mockplot.call_args_list])
    assert len(xvalues) > 0

    # a cone that takes every cell, or one cell, shows nothing about the angle
    ncells_model = at.inputmodel.scan_modeldata(modelpath_classic_3d)[1]["npts_model"]
    ncells_wide = get_cone_cellcount(60.0)
    assert 1 < ncells_wide < ncells_model

    # a narrower cone reaches fewer cells, which pins the angle to the selection
    assert get_cone_cellcount(20.0) < ncells_wide


def get_image_panel_calls(imagekwargs: dict[str, t.Any], outputfolder: Path) -> list[tuple[t.Any, ...]]:
    """Plot a colour image of the 3D test model, and return the arguments of the pcolormesh call of each panel.

    A colour bar also calls pcolormesh, and its grid has one row or one column.
    """
    kwargs: dict[str, t.Any] = {"modelpath": modelpath_classic_3d, "timestep": "8"} | imagekwargs
    with mock.patch.object(mplax.Axes, "pcolormesh", side_effect=mplax.Axes.pcolormesh, autospec=True) as mockmesh:
        at.estimators.plot(argsraw=[], outputfile=outputfolder, **kwargs)
    return [call.args for call in mockmesh.call_args_list if min(np.shape(call.args[3])) > 1]


@pytest.mark.parametrize(
    ("slicetext", "layerindex", "filetag"),
    [("xy", 5, "z=0"), ("z=0", 5, "z=0"), ("z=-0.01c", 4, "z=-0.01c"), ("z = -3000", 4, "z=-3000kmps")],
)
def test_estimator_slice_of_3d_model(tmp_path: Path, slicetext: str, layerindex: int, filetag: str) -> None:
    """-slice draws each variable in the layer of cells that holds the plane.

    The test model has 10 cells on each axis out to 0.096c. The plane z = 0 lies between two layers and
    takes the layer above it, and a small velocity below zero takes the layer below it.
    """
    panelcalls = get_image_panel_calls(
        {"plotlist": [["Te"], ["nne", ["_yscale", "log"]]], "slice": slicetext}, tmp_path
    )
    assert len(list(tmp_path.glob(f"plotestimators_slice_{filetag}_ts008_*.pdf"))) == 1
    assert len(panelcalls) == 2
    panelaxis, edges1, edges2, tegrid = panelcalls[0]
    assert np.allclose(panelaxis.get_facecolor(), (0.0, 0.0, 0.0, 1.0))
    assert len(edges1) == len(edges2) == 11
    assert tegrid.shape == (10, 10)

    # the cell with the grid indices (ix, iy, iz) has the modelgridindex ix + 10 iy + 100 iz
    dfexpected = (
        at
        .scan_estimators(modelpath_classic_3d, timestep=8)
        .filter(pl.col("modelgridindex") // 100 == layerindex)
        .select("modelgridindex", "Te")
        .collect()
    )
    assert 0 < dfexpected.height < 100
    assert int(np.isfinite(tegrid.filled(np.nan)).sum()) == dfexpected.height
    cellindex = dfexpected["modelgridindex"].to_numpy()
    assert np.allclose(tegrid[(cellindex // 10) % 10, cellindex % 10], dfexpected["Te"].to_numpy())


def test_estimator_image_table_holds_only_the_drawn_cells() -> None:
    """The table took each cell that was not NaN, and the image of a log scale also leaves out zero and infinity."""
    from artistools.estimators.plotestimators import get_image_figure_table
    from artistools.estimators.plotestimators import ImageFigureData
    from artistools.estimators.plotestimators import PanelStyle

    grid = np.array([[1.0, 0.0], [np.nan, np.inf]])
    figuredata = ImageFigureData(
        grids=[grid, grid],
        styles=[PanelStyle("Te", "log", None, None), PanelStyle("Te", "linear", None, None)],
        plotaxes=("x", "y"),
        vmax_cmps=0.1 * at.constants.C_cm_per_s,
        title="",
        framefields={"timestep": "8"},
    )
    dftable = get_image_figure_table(figuredata, argparse.Namespace(x="velocity", xmin=None, xmax=None))
    assert dftable.filter(pl.col("panel") == 0)["value"].to_list() == [1.0]
    assert dftable.filter(pl.col("panel") == 1)["value"].to_list() == [1.0, 0.0]
    assert dftable.filter(pl.col("panel") == 1)["vel_x_on_c"].to_list() == pytest.approx([-0.05, 0.05], rel=1e-9)
    # -xmax cuts the image, thus the cell from 0 to 0.1c is not in the table
    dfcut = get_image_figure_table(figuredata, argparse.Namespace(x="beta", xmin=None, xmax=-0.01))
    assert dfcut.filter(pl.col("panel") == 1)["vel_x_on_c"].to_list() == pytest.approx([-0.05], rel=1e-9)


def test_image_of_a_selector_keeps_the_columns_that_it_reads(tmp_path: Path) -> None:
    """A colour image keeps each column that a selector reads, although polars names no root column for a selector.

    The image kept only the root columns of each panel, thus a sum over pl.col("^(Te|TR)$") read no column.
    """
    ((_, _, _, selectorgrid),) = get_image_panel_calls(
        {"plotlist": [['pl.sum_horizontal(pl.col("^(Te|TR)$"))']], "dimensionreduce": 2}, tmp_path
    )
    ((_, _, _, sumgrid),) = get_image_panel_calls({"plotlist": [["=Te + TR"]], "dimensionreduce": 2}, tmp_path)
    assert np.allclose(selectorgrid.filled(np.nan), sumgrid.filled(np.nan), rtol=1e-12, atol=0, equal_nan=True)


def test_image_of_an_aggregation_takes_all_the_selected_cells(tmp_path: Path) -> None:
    """An aggregation in an expression takes all the selected cells, as a line does, and not only the cells of a pixel.

    The mean of each pixel evaluated the expression, thus pl.col("Te") - pl.col("Te").mean() gave 0 in each pixel.
    """
    ((_, _, _, tegrid),) = get_image_panel_calls({"plotlist": [["Te"]], "dimensionreduce": 2}, tmp_path)
    ((_, _, _, deviationgrid),) = get_image_panel_calls(
        {"plotlist": [['pl.col("Te") - pl.col("Te").mean()']], "dimensionreduce": 2}, tmp_path
    )
    # each pixel takes the same mean of all the cells away. The grids hold Float32 values of Te
    offsets = (tegrid - deviationgrid).compressed()
    assert np.allclose(offsets, offsets[0], rtol=1e-6, atol=0)

    # the image leaves out the cells in the corners of the cube, and the mean takes only the cells that it shows
    lzmodel, modelmeta = at.scan_modeldata(modelpath_classic_3d)
    lzmodel = at.inputmodel.add_derived_cols_to_modeldata(lzmodel, modelmeta=modelmeta)
    shownmean = (
        at
        .scan_estimators(modelpath_classic_3d, timestep=8)
        .select("modelgridindex", "Te")
        .join(lzmodel.select("modelgridindex", "vel_x_mid", "vel_y_mid"), on="modelgridindex", how="inner")
        .filter((pl.col("vel_x_mid") ** 2 + pl.col("vel_y_mid") ** 2).sqrt() < modelmeta["vmax_cmps"])
        .select(pl.col("Te").mean())
        .collect()
        .item()
    )
    assert np.isclose(offsets[0], shownmean, rtol=1e-6, atol=0)


def test_image_frames_take_the_aggregation_of_their_timestep(tmp_path: Path) -> None:
    """With --multiplot, an aggregation in an expression takes the cells of the timestep of each frame, as a line does.

    The image took the mean of all the timesteps, thus each frame took the same mean away.
    """
    framekwargs = {"dimensionreduce": 2, "timestep": "8-9", "multiplot": True}
    tegrids = [call[3] for call in get_image_panel_calls({"plotlist": [["Te"]]} | framekwargs, tmp_path)]
    deviationgrids = [
        call[3]
        for call in get_image_panel_calls(
            {"plotlist": [['pl.col("Te") - pl.col("Te").mean()']]} | framekwargs, tmp_path
        )
    ]
    frameoffsets = []
    for tegrid, deviationgrid in zip(tegrids, deviationgrids, strict=True):
        offsets = (tegrid - deviationgrid).compressed()
        assert np.allclose(offsets, offsets[0], rtol=1e-6, atol=0)
        frameoffsets.append(offsets[0])
    assert len(frameoffsets) == 2
    assert not np.isclose(frameoffsets[0], frameoffsets[1], rtol=1e-6, atol=0)


def test_image_aggregation_takes_the_cells_inside_the_x_range(tmp_path: Path) -> None:
    """An aggregation of an image takes the cells of the pixels that --xmax shows, and not the hidden cells.

    The mean in pl.col("Te") - pl.col("Te").mean() took each cell, also the hidden cells. The axis shows a part of
    the ring at the limit, thus that ring keeps all of its cells.
    """
    xmax_kmps = 15000.0
    ((_, _, _, tegrid),) = get_image_panel_calls(
        {"plotlist": [["Te"]], "dimensionreduce": 2, "xmax": xmax_kmps}, tmp_path
    )
    ((_, _, _, deviationgrid),) = get_image_panel_calls(
        {"plotlist": [['pl.col("Te") - pl.col("Te").mean()']], "dimensionreduce": 2, "xmax": xmax_kmps}, tmp_path
    )
    offsets = (tegrid - deviationgrid).compressed()
    lzmodel, modelmeta = at.scan_modeldata(modelpath_classic_3d)
    lzmodel = at.inputmodel.add_derived_cols_to_modeldata(lzmodel, modelmeta=modelmeta)
    vel_rcyl_mid = (pl.col("vel_x_mid") ** 2 + pl.col("vel_y_mid") ** 2).sqrt()
    # the image has 5 rings from 0 to vmax, and --xmax is inside the ring with the index lastring
    ringwidth = modelmeta["vmax_cmps"] / 5
    lastring = math.floor(xmax_kmps * km_to_cm / ringwidth)
    shownmean = (
        at
        .scan_estimators(modelpath_classic_3d, timestep=8)
        .select("modelgridindex", "Te")
        .join(lzmodel.select("modelgridindex", "vel_x_mid", "vel_y_mid"), on="modelgridindex", how="inner")
        .filter(vel_rcyl_mid < modelmeta["vmax_cmps"], (vel_rcyl_mid / ringwidth).floor() <= lastring)
        .select(pl.col("Te").mean())
        .collect()
        .item()
    )
    assert np.allclose(offsets, shownmean, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    ("imagekwargs", "limitname", "limit_kmps"),
    [
        ({"dimensionreduce": 2}, "xmax", 15000.0),
        ({"dimensionreduce": 2}, "xmax", 20000.0),
        # the limit is between the lower edge of a layer of cells and its centre
        ({"slice": "xy"}, "xmax", 13000.0),
        ({"modelpath": CLASSIC1DPATH, "timestep": "24", "classicartis": True, "dimensionreduce": 2}, "xmin", 1600.0),
    ],
)
def test_image_pixels_at_the_x_limit_keep_all_their_cells(
    tmp_path: Path, imagekwargs: dict[str, t.Any], limitname: str, limit_kmps: float
) -> None:
    """Each pixel that the axis shows takes all its cells, thus --xmin and --xmax do not change its value.

    The image kept only the cells with a centre inside the x range. Thus a pixel at the limit lost some of its cells,
    or all of them. A pixel of a 1D image at the limit lost its shell.
    """
    imagekwargs = {"plotlist": [["Te"]]} | imagekwargs
    ((_, _, _, fullgrid),) = get_image_panel_calls(imagekwargs, tmp_path)
    ((_, edges1, _, cutgrid),) = get_image_panel_calls(imagekwargs | {limitname: limit_kmps}, tmp_path)
    limit_on_c = limit_kmps * km_to_cm / at.constants.C_cm_per_s
    isshown = edges1[1:] > limit_on_c if limitname == "xmin" else edges1[:-1] < limit_on_c
    limitcolumn = np.flatnonzero(isshown)[0 if limitname == "xmin" else -1]
    assert edges1[limitcolumn] < limit_on_c < edges1[limitcolumn + 1]
    assert np.isfinite(fullgrid.filled(np.nan)[:, limitcolumn]).any()
    assert np.allclose(
        cutgrid.filled(np.nan)[:, isshown], fullgrid.filled(np.nan)[:, isshown], rtol=1e-12, atol=0, equal_nan=True
    )


def test_image_of_a_1d_model_takes_the_shells_inside_the_x_range(tmp_path: Path) -> None:
    """A 1D image keeps each shell that gives a point of a pixel column that --xmin shows, before an aggregation.

    The image of a 1D model applied no x range before an aggregation, thus the mean took the hidden inner shells.
    """
    lzmodel, modelmeta = at.scan_modeldata(CLASSIC1DPATH)
    dfshells = (
        at
        .scan_estimators(CLASSIC1DPATH, timestep=24, classicartis=True)
        .select("modelgridindex", "Te")
        .join(
            at.inputmodel.add_derived_cols_to_modeldata(lzmodel, modelmeta=modelmeta).select(
                "modelgridindex", "vel_r_max"
            ),
            on="modelgridindex",
            how="inner",
        )
        .collect()
    )
    xmin_kmps = float(np.median(dfshells["vel_r_max"].to_numpy())) / km_to_cm
    imagekwargs = {"modelpath": CLASSIC1DPATH, "timestep": "24", "classicartis": True, "dimensionreduce": 2}
    ((_, _, _, tegrid),) = get_image_panel_calls({"plotlist": [["Te"]], "xmin": xmin_kmps} | imagekwargs, tmp_path)
    ((_, _, _, deviationgrid),) = get_image_panel_calls(
        {"plotlist": [['pl.col("Te") - pl.col("Te").mean()']], "xmin": xmin_kmps} | imagekwargs, tmp_path
    )
    offsets = (tegrid - deviationgrid).compressed()
    # a model of 100 shells or fewer gives 200 columns of points from 0 to vmax. The axis shows a part of the column
    # that holds xmin, and the points of that column next to z = 0 have the smallest radius
    assert modelmeta["npts_model"] <= 100
    pointwidth = modelmeta["vmax_cmps"] / 200
    firstcolumn = math.floor(xmin_kmps * km_to_cm / pointwidth)
    smallestradius = math.hypot((firstcolumn + 0.5) * pointwidth, pointwidth / 2)
    shownmean = float(np.mean(dfshells.filter(pl.col("vel_r_max") > smallestradius)["Te"].to_numpy()))
    assert np.allclose(offsets, shownmean, rtol=1e-6, atol=0)
    assert not np.isclose(shownmean, float(np.mean(dfshells["Te"].to_numpy())), rtol=1e-6, atol=0)


def test_estimator_plot_of_2_dimensions_gives_the_average_around_the_z_axis(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """-dimensionreduce 2 gives the mean of the cells in each ring of cylindrical radius and z."""
    ((_, edges1, edges2, tegrid),) = get_image_panel_calls(
        {"plotlist": [["Te"]], "dimensionreduce": 2, "write_data": True}, tmp_path
    )
    assert len(list(tmp_path.glob("plotestimators_cylindrical_rz_ts008_*.pdf"))) == 1
    # --write_data gave only a warning for a colour image, and no table of its cells
    (tablepath,) = tmp_path.glob("plotestimators_cylindrical_rz_ts008_*.txt")
    dftable = read_data_file(tablepath)
    assert dftable.height == int(np.isfinite(tegrid.filled(np.nan)).sum())
    assert np.isclose(dftable["vel_rcyl_on_c"].to_numpy().min(), (edges1[0] + edges1[1]) / 2)
    assert np.allclose(np.sort(dftable["value"].to_numpy()), np.sort(tegrid.compressed()), rtol=1e-6, atol=0)
    assert tegrid.shape == (10, 5)
    assert np.isclose(edges1[0], 0.0)
    assert np.isclose(edges1[-1], edges2[-1])
    assert np.isclose(edges2[0], -edges2[-1])

    # each cell of the test model has the same volume, thus the weighted mean is the plain mean of the ring
    lzmodel, modelmeta = at.scan_modeldata(modelpath_classic_3d)
    lzmodel = at.inputmodel.add_derived_cols_to_modeldata(lzmodel, modelmeta=modelmeta)
    ringwidth = modelmeta["vmax_cmps"] / 5
    dfexpected = (
        at
        .scan_estimators(modelpath_classic_3d, timestep=8)
        .select("modelgridindex", "Te")
        .join(lzmodel.select("modelgridindex", "vel_x_mid", "vel_y_mid"), on="modelgridindex", how="inner")
        .with_columns(
            ir=((pl.col("vel_x_mid") ** 2 + pl.col("vel_y_mid") ** 2).sqrt() / ringwidth).floor().cast(pl.Int32),
            iz=pl.col("modelgridindex") // 100,
        )
        .filter(pl.col("ir") < 5)
        .group_by("ir", "iz")
        .agg(pl.col("Te").mean())
        .collect()
    )
    assert dfexpected.height > 10
    assert int(np.isfinite(tegrid.filled(np.nan)).sum()) == dfexpected.height
    assert np.allclose(tegrid[dfexpected["iz"].to_numpy(), dfexpected["ir"].to_numpy()], dfexpected["Te"], rtol=1e-5)


def test_estimator_image_takes_the_series_that_it_can_show(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """An image keeps the ions, the isotopes, and the average ionisation, and it leaves the other series out.

    The default plot list holds series such as averageexcitation, thus these must not stop the command.
    """
    plotlist = [
        [["populations", ["Fe II", "Fe VI", "Ni56"]]],
        [["averageionisation", ["Fe"]]],
        [["averageexcitation", ["Fe II"]]],
    ]
    panelcalls = get_image_panel_calls({"plotlist": plotlist, "slice": "xy"}, tmp_path)
    assert len(panelcalls) == 3
    warnings = capsys.readouterr().err
    assert "Fe VI" in warnings
    assert "averageexcitation" in warnings

    # a fraction of the element lies below 1, and the absolute density of the same ion does not
    ((_, _, _, elpopgrid),) = get_image_panel_calls(
        {"plotlist": [[["populations", ["Fe II"]]]], "slice": "xy", "poptype": "elpop"}, tmp_path
    )
    ((_, _, _, absolutegrid),) = get_image_panel_calls(
        {"plotlist": [[["populations", ["Fe II"]]]], "slice": "xy"}, tmp_path
    )
    assert elpopgrid.max() <= 1.0 < absolutegrid.max()


def test_estimator_image_with_a_log_scale_and_no_value_above_zero(tmp_path: Path) -> None:
    """A log colour scale of a variable that is zero in each cell must not stop the command."""
    plotlist = [["gammaestimator_Fe_V", ["_yscale", "log"]], ["nne", ["_yscale", "log"], ["_ymin", 0.0]]]
    assert len(get_image_panel_calls({"plotlist": plotlist, "slice": "xy"}, tmp_path)) == 2


def test_image_values_leave_out_a_nan_and_take_an_empty_frame() -> None:
    """One NaN value must not remove the mean of its ring, and a frame with no estimators gives an empty grid."""
    plotestimators = at.estimators.plotestimators
    panels = [plotestimators.ImagePanel(pl.col("Te"), plotestimators.PanelStyle("Te", None, None, None))]
    # a 2D model of 2 rings and 2 layers, where ring 0 of layer 1 holds a NaN in one of its two timesteps
    vmax_cmps = 1.0e9
    modelmeta = {"dimensions": 2, "ncoordgridrcyl": 2, "ncoordgridz": 2, "vmax_cmps": vmax_cmps}
    estimators = pl.LazyFrame({
        "timestep": [5, 5, 5, 5, 6],
        "modelgridindex": [0, 1, 2, 3, 2],
        "vel_rcyl_mid": [0.25e9, 0.75e9, 0.25e9, 0.75e9, 0.25e9],
        "vel_z_mid": [-0.5e9, -0.5e9, 0.5e9, 0.5e9, 0.5e9],
        "deltavol_deltat": [1.0, 3.0, 1.0, 3.0, 1.0],
        "Te": [1000.0, 2000.0, float("nan"), 4000.0, 3000.0],
    })
    (grid,), plotaxes = plotestimators.get_image_values(estimators, panels, modelmeta, None, [5, 6])
    assert plotaxes == ("rcyl", "z")
    assert np.allclose(grid, [[1000.0, 2000.0], [3000.0, 4000.0]])

    estimators1d = estimators.with_columns(vel_r_min=pl.lit(0.0), vel_r_max=pl.lit(vmax_cmps))
    (emptygrid,) = plotestimators.get_shell_values_on_rz_grid(
        estimators1d, panels, {"vmax_cmps": vmax_cmps, "npts_model": 1}, [999]
    )
    assert np.isnan(emptygrid).all()


def test_layer_index_of_a_plane_between_two_layers() -> None:
    """A plane between two layers takes the layer above it, also when the quotient lies below the whole number."""
    get_layer_index = at.estimators.core.get_layer_index
    # (0 + vmax) / (2 vmax / 50) gives 24.999999999999996 for this vmax
    assert get_layer_index(0.0, 6724085530.798534, 50) == 25
    vmax = 6724085530.798534
    assert get_layer_index(-vmax + 2 * vmax / 50, vmax, 50) == 1
    # a user gives z = 0.147c for vmax = 0.15c, and the quotient is 98.99999999999997
    assert get_layer_index(0.147 * at.constants.C_cm_per_s, 0.15 * at.constants.C_cm_per_s, 100) == 99
    assert get_layer_index(0.0, 2892020000.0, 10) == 5
    # 10 km/s below the plane, which is far more than the rounding step
    assert get_layer_index(-1.0e6, 2892020000.0, 10) == 4
    assert get_layer_index(2892019999.0, 2892020000.0, 10) == 9


def test_estimator_plot_of_2_dimensions_gives_each_point_the_shell_of_a_1d_model(tmp_path: Path) -> None:
    """-dimensionreduce 2 of a 1D model gives each point of cylindrical radius and z the value of its shell."""
    ((_, edges1, edges2, tegrid),) = get_image_panel_calls(
        {
            "modelpath": CLASSIC1DPATH,
            "plotlist": [["Te"]],
            "timestep": "24",
            "classicartis": True,
            "dimensionreduce": 2,
        },
        tmp_path,
    )
    tegrid = tegrid.filled(np.nan)
    assert tegrid.shape == (len(edges2) - 1, len(edges1) - 1)

    lzmodel, modelmeta = at.scan_modeldata(CLASSIC1DPATH)
    dfshells = (
        at
        .scan_estimators(CLASSIC1DPATH, timestep=24, classicartis=True)
        .select("modelgridindex", "Te")
        .join(
            at.inputmodel.add_derived_cols_to_modeldata(lzmodel, modelmeta=modelmeta).select(
                "modelgridindex", "vel_r_min", "vel_r_max"
            ),
            on="modelgridindex",
            how="inner",
        )
        .sort("vel_r_min")
        .collect()
    )
    assert dfshells.height > 1
    rmid, zmid = np.meshgrid((edges1[:-1] + edges1[1:]) / 2.0, (edges2[:-1] + edges2[1:]) / 2.0)
    pointradius_cmps = np.hypot(rmid, zmid) * at.constants.C_cm_per_s
    # the shells that have estimators are next to each other in this model, thus a search gives the shell
    shellindex = np.searchsorted(dfshells["vel_r_max"].to_numpy(), pointradius_cmps, side="right")
    hasshell = (shellindex < dfshells.height) & (pointradius_cmps >= dfshells["vel_r_min"].min())
    assert hasshell.any()
    assert np.allclose(tegrid[hasshell], dfshells["Te"].to_numpy()[shellindex[hasshell]])
    # a shell with no estimators stays empty
    assert np.isnan(tegrid[~hasshell]).all()


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_estimator_slice_of_two_axes_gives_a_line(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """-slice z=0,y=0 plots the cells along the x axis against the velocity on that axis."""
    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        plotlist=[["Te"]],
        outputfile=tmp_path,
        timestep="8",
        slice="z=0,y=0",
    )
    # the file name holds the line, thus two lines and a plain snapshot do not write the same file
    assert len(list(tmp_path.glob("plotestimators_slice_z=0,y=0_ts008_*.pdf"))) == 1

    # the cell with the grid indices (ix, iy, iz) has the modelgridindex ix + 10 iy + 100 iz
    dfexpected = (
        at
        .scan_estimators(modelpath_classic_3d, timestep=8)
        .filter(pl.col("modelgridindex").is_between(550, 559))
        .select("modelgridindex", "Te")
        .sort("modelgridindex")
        .collect()
    )
    assert dfexpected.height > 2
    xvalues, yvalues = (np.asarray(values, dtype=float) for values in mockplot.call_args_list[0].args[1:3])
    # the line holds a negative and a positive velocity, because it crosses the model
    assert xvalues.min() < 0.0 < xvalues.max()
    # the line repeats its end points, thus each cell appears one time in the order of x
    _, firstindex = np.unique(xvalues, return_index=True)
    assert np.allclose(yvalues[firstindex], dfexpected["Te"].to_numpy())


def test_estimator_image_refuses_arguments_that_do_not_apply(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An image and a slice stop the command for a model, a plane, or an argument that does not fit."""
    # get_cells_of_slice is a reader that a script can call, thus it raises ValueError and not SystemExit
    with pytest.raises(ValueError, match="--slice needs a model with 3D spherical coordinates or"):
        at.estimators.plot(
            argsraw=[], modelpath=modelpath, plotlist=[["Te"]], outputfile=tmp_path, timestep="40", slice="xy"
        )
    with pytest.raises(ValueError, match="lies outside the model"):
        at.estimators.plot(
            argsraw=[],
            modelpath=modelpath_classic_3d,
            plotlist=[["Te"]],
            outputfile=tmp_path,
            timestep="8",
            slice="z=0.5c",
        )
    badkwargs: list[dict[str, t.Any]] = [
        *({"slice": slicetext} for slicetext in ("xx", "w=0", "z=fast", "z=0,z=0.01c", "x=0,y=0,z=0")),
        # -slice and an image select the cells, thus -cell and -readonlymgi do not apply
        {"slice": "xy", "modelgridindex": "5"},
        {"dimensionreduce": 2, "modelgridindex": "5"},
        {"slice": "z=0,y=0", "readonlymgi": "alongaxis"},
        # a plane is an image, and a line is no image
        {"slice": "xy", "dimensionreduce": 1},
        {"slice": "z=0,y=0", "dimensionreduce": 2},
        {"dimensionreduce": 2, "x": "time"},
    ]
    for kwargs in badkwargs:
        with pytest.raises(SystemExit):
            at.estimators.plot(
                argsraw=[],
                modelpath=modelpath_classic_3d,
                plotlist=[["Te"]],
                outputfile=tmp_path,
                timestep="8",
                **kwargs,
            )
        assert " -slice" not in capsys.readouterr().err


def test_estimator_listing_needs_no_time_with_an_image(capsys: pytest.CaptureFixture[str]) -> None:
    """--listvariables with -dimensionreduce 2 or -slice and no time prints the listing."""
    imagekwargs: list[dict[str, t.Any]] = [{"dimensionreduce": 2}, {"slice": "xy"}]
    for kwargs in imagekwargs:
        at.estimators.plot(argsraw=[], modelpath=modelpath_classic_3d, listvariables=True, **kwargs)
        assert "Te" in capsys.readouterr().out


# the estimators of every test model of the repository hold no deposition_ column, thus a test that
# needs one writes this line into a copy of the test model
DEPOSITIONLINE = "deposition: gamma 2.0e-10 positron 1.0e-10 electron 5.0e-11 alpha 2.5e-11"


def make_model_with_deposition(
    tmp_path: Path,
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
    cellye: Sequence[float] | None = None,
) -> Path:
    """Return a copy of the test model whose estimators give the deposition rate of each channel.

    The copy holds the four small input files that the reader needs, thus it costs no time and no
    space. The atomic data of the test model stays where it is.

    The model of the repository holds one cell and no Ye column. Thus cellye gives one Ye to each
    cell, and it makes one copy of that cell for each value that it holds. A test of a selection of
    the cells then has a model that the selection can divide.
    """
    modeldir = tmp_path / "modelwithdeposition"
    modeldir.mkdir()
    copy_model_inputs(modelpath, modeldir, [])

    ncells = 1 if cellye is None else len(cellye)
    if cellye is not None:
        dfmodel, modelmeta = at.inputmodel.scan_modeldata(modelpath, printwarningsonly=True)
        cellnumber = pl.int_range(1, ncells + 1, dtype=pl.Int32)
        dfcells = pl.concat([dfmodel.collect()] * ncells).with_columns(
            inputcellid=cellnumber,
            # each shell must end above the one in front of it, thus the outer speed grows with the id
            vel_r_max_kmps=pl.col("vel_r_max_kmps") * cellnumber,
            # each cell holds a density of its own, thus a selection of the cells changes the mass
            logrho=pl.col("logrho") - (cellnumber - 1),
            Ye=pl.Series(cellye),
        )
        modelmeta["npts_model"] = ncells
        (modeldir / "model.txt").unlink()
        at.inputmodel.save_modeldata(dfcells, outpath=modeldir, modelmeta=modelmeta)

        abundfields = (modelpath / "abundances.txt").read_text(encoding="utf-8").split()
        (modeldir / "abundances.txt").write_text(
            "".join(" ".join([str(mgi + 1), *abundfields[1:]]) + "\n" for mgi in range(ncells)), encoding="utf-8"
        )

    # ARTIS writes one block for each cell of a timestep, thus each copy of the cell needs its block
    blocks: list[list[str]] = []
    for line in (modelpath / "estimators_0000.out").read_text(encoding="utf-8").splitlines():
        if line.startswith("timestep "):
            blocks.append([line, DEPOSITIONLINE])
        else:
            blocks[-1].append(line)

    (modeldir / "estimators_0000.out").write_text(
        "".join(
            line.replace("modelgridindex 0", f"modelgridindex {mgi}") + "\n"
            for block in blocks
            for mgi in range(ncells)
            for line in block
        ),
        encoding="utf-8",
    )

    return modeldir


def test_deposition_rates_read_the_next_timestep() -> None:
    """The rate of timestep n comes from the rows of n + 1, weighted by the volume of n.

    Every column of one row must cover one set of cells: a cell with no matter enters neither the
    rate nor the volume, the ion count, or the mass. A cell with no value for a channel received no
    energy in that channel. Its other channels enter the rate, and its volume stays in the denominators.
    """
    dfestim = pl.LazyFrame({
        "timestep": [0, 0, 0, 0, 1, 1, 1, 1],
        "modelgridindex": [0, 1, 2, 3, 0, 1, 2, 3],
        "tmid_days": [10.0] * 4 + [11.0] * 4,
        "nntot": [10.0, 20.0, 0.0, 5.0, 9.0, 19.0, 0.0, 4.0],
        "volume": [2.0, 4.0, 8.0, 1.0, 2.2, 4.4, 8.8, 1.1],
        "volume_prevtimestep": [None] * 4 + [2.0, 4.0, 8.0, 1.0],
        "mass_g": [3.0, 5.0, 7.0, 2.0, 3.0, 5.0, 7.0, 2.0],
        "deposition_gamma": [0.0] * 4 + [1.0e-9, 2.0e-9, 5.0e-9, None],
        "deposition_alpha": [0.0] * 4 + [1.0e-10, 0.0, 1.0e-9, 1.0e-9],
    })

    dftable = at.estimators.deposition.aggregate_deposition_rates(dfestim)

    # cell 2 holds no matter, and cell 3 has no gamma value, thus only its alpha channel enters the rate
    rate_erg_per_s = 1.1e-9 * 2.0 + 2.0e-9 * 4.0 + 1.0e-9 * 1.0
    assert dftable["timestep"].to_list() == [0]
    assert np.isclose(dftable["tmid_days"].item(), 10.0)
    assert np.isclose(dftable["dep_ev_per_s_per_cm3"].item(), rate_erg_per_s / at.constants.EV_to_erg / 7.0, rtol=1e-12)
    assert np.isclose(
        dftable["dep_ev_per_s_per_ion"].item(), rate_erg_per_s / at.constants.EV_to_erg / 105.0, rtol=1e-12
    )
    assert np.isclose(dftable["dep_ev_per_s_per_g"].item(), rate_erg_per_s / at.constants.EV_to_erg / 10.0, rtol=1e-12)
    assert dftable["cellswithnorate"].item() == 0

    # one channel gives its own rate, and the ion count and the mass do not change
    dfgamma = at.estimators.deposition.aggregate_deposition_rates(dfestim, channels=["gamma"])
    assert np.isclose(
        dfgamma["dep_ev_per_s_per_ion"].item(),
        (1.0e-9 * 2.0 + 2.0e-9 * 4.0) / at.constants.EV_to_erg / 105.0,
        rtol=1e-12,
    )


def test_analytic_deposition_channel_gives_the_rate_of_its_own_timestep() -> None:
    """An analytic channel equals its emission_ana_ column, and ARTIS calculates it for the timestep of its own row.

    The command moved each channel back one timestep, which is correct only for a Monte Carlo channel, e.g. gamma.
    """
    dfestim = pl.LazyFrame({
        "timestep": [0, 1],
        "modelgridindex": [0, 0],
        "tmid_days": [10.0, 11.0],
        "nntot": [10.0, 9.0],
        "volume": [2.0, 3.0],
        "volume_prevtimestep": [None, 2.0],
        "mass_g": [5.0, 5.0],
        "deposition_gamma": [0.0, 4.0e-9],
        "deposition_alpha": [7.0e-10, 6.0e-10],
        "emission_ana_alpha": [7.0e-10, 6.0e-10],
    })

    dftable = at.estimators.deposition.aggregate_deposition_rates(dfestim)
    # timestep 0 takes gamma from the row of timestep 1, and alpha from its own row with its own volume
    assert dftable["timestep"].to_list() == [0]
    rate_erg_per_s = 4.0e-9 * 2.0 + 7.0e-10 * 2.0
    assert np.isclose(dftable["dep_ev_per_s_per_cm3"].item(), rate_erg_per_s / at.constants.EV_to_erg / 2.0, rtol=1e-12)

    # an analytic channel alone needs no later row, thus the last timestep has its rate too
    dfalpha = at.estimators.deposition.aggregate_deposition_rates(dfestim, channels=["alpha"])
    assert dfalpha["timestep"].to_list() == [0, 1]
    assert np.allclose(
        dfalpha["dep_ev_per_s_per_cm3"], np.array([7.0e-10, 6.0e-10]) / at.constants.EV_to_erg, rtol=1e-12
    )

    # ARTIS gives an analytic rate for spontaneous fission with each scheme, and a rate of zero made it Monte Carlo
    dffission = dfestim.with_columns(deposition_spfission=pl.lit(0.0), emission_ana_spfission=pl.lit(0.0))
    dffissionrates = at.estimators.deposition.aggregate_deposition_rates(dffission, channels=["spfission"])
    assert dffissionrates["timestep"].to_list() == [0, 1]

    # a channel of zero equals its emission_ana_ column with either scheme, and the last timestep then got a rate of 0
    dfzero = dfestim.with_columns(deposition_alpha=pl.lit(0.0), emission_ana_alpha=pl.lit(0.0))
    assert at.estimators.deposition.get_analytic_deposition_channels(dfzero, ["alpha"]) == ([], ["alpha"])
    assert at.estimators.deposition.aggregate_deposition_rates(dfzero, channels=["alpha"])["timestep"].to_list() == [0]


def test_deposition_rate_keeps_a_cell_with_no_row_at_the_next_timestep() -> None:
    """The inner join left out a cell with no row at the next timestep, also from the volume and the ion count."""
    dfestim = pl.LazyFrame({
        "timestep": [0, 0, 1],
        "modelgridindex": [0, 1, 0],
        "tmid_days": [10.0, 10.0, 11.0],
        "nntot": [10.0, 10.0, 9.0],
        "volume": [2.0, 2.0, 3.0],
        "volume_prevtimestep": [None, None, 2.0],
        "mass_g": [5.0, 5.0, 5.0],
        "deposition_gamma": [0.0, 0.0, 4.0e-9],
    })
    dftable = at.estimators.deposition.aggregate_deposition_rates(dfestim, channels=["gamma"])
    # the rate of cell 1 at timestep 0 is not known, thus the sum is not known, and the count names the cell
    assert dftable["timestep"].to_list() == [0]
    assert np.isnan(dftable["dep_ev_per_s_per_cm3"].item())
    assert dftable["cellswithnorate"].item() == 1


def test_deposition_gaps_expect_the_last_timestep_for_analytic_channels(capsys: pytest.CaptureFixture[str]) -> None:
    """An analytic channel gives the rate of the last timestep, and a run with no row there gave no warning."""
    deposition = at.estimators.deposition
    dftable = pl.DataFrame({"timestep": [0, 1], "cellswithnorate": [0, 0]})
    deposition.warn_about_gaps(modelpath_classic_3d, dftable, None, 2, onlyanalytic=True)
    warning = capsys.readouterr().err
    assert "no deposition rate for timestep 2" in warning
    # the rule of the next timestep applies to a Monte Carlo rate alone, thus it does not explain this gap
    assert "next timestep" not in warning
    # a Monte Carlo channel gives no rate for the last timestep of any model
    deposition.warn_about_gaps(modelpath_classic_3d, dftable, None, 2)
    assert "no deposition rate" not in capsys.readouterr().err
    assert deposition.selects_only_analytic_channels(["deposition_spfission"], ["spfission"], None)
    assert not deposition.selects_only_analytic_channels(["deposition_alpha"], ["alpha"], None)


def test_analytic_deposition_channels_come_from_the_options_of_the_run(tmp_path: Path) -> None:
    """The options of the run decide which deposition channels hold an analytic rate, when the options exist.

    A Monte Carlo rate differs from the analytic rate by its noise. A restart with a different scheme gives rows that
    follow a different rule, in either direction, and the command must stop.
    """
    configured = at.estimators.deposition.get_configured_analytic_channels
    assert configured(tmp_path) is None
    (tmp_path / "artisoptions.h").write_text(
        "constexpr auto PARTICLE_THERMALISATION_SCHEME = ParticleThermalisationScheme::INSTANTFULLDEPOSITION;\n",
        encoding="utf-8",
    )
    assert configured(tmp_path) == ["spfission", "positron", "electron", "alpha"]
    (tmp_path / "artisoptions.h").write_text("constexpr bool INSTANT_PARTICLE_DEPOSITION = false;\n", encoding="utf-8")
    assert configured(tmp_path) == ["spfission"]

    dfestim = pl.LazyFrame({
        "timestep": [0, 1],
        "modelgridindex": [0, 0],
        "tmid_days": [10.0, 11.0],
        "nntot": [10.0, 9.0],
        "volume": [2.0, 3.0],
        "volume_prevtimestep": [None, 2.0],
        "mass_g": [5.0, 5.0],
        "deposition_alpha": [7.0e-10, 6.0e-10],
        "emission_ana_alpha": [7.1e-10, 6.2e-10],
    })
    dfalpha = at.estimators.deposition.aggregate_deposition_rates(
        dfestim, channels=["alpha"], configuredanalyticchannels=["spfission"]
    )
    # a Monte Carlo channel takes the rate of timestep 0 from the row of timestep 1, with the volume of timestep 0
    assert dfalpha["timestep"].to_list() == [0]
    assert np.isclose(dfalpha["dep_ev_per_s_per_cm3"].item(), 6.0e-10 / at.constants.EV_to_erg, rtol=1e-12)

    # a restart with Monte Carlo alpha deposition gives the rows of its run a rate that is not the analytic rate, and
    # the analytic rule of artisoptions.h took it as the rate of its own timestep
    dfmixed = dfestim.with_columns(deposition_alpha=pl.Series([7.1e-10, 9.0e-10]))
    with pytest.raises(ValueError, match=r"gives an analytic rate for the deposition channel alpha.*timesteps \[1\]"):
        at.estimators.deposition.aggregate_deposition_rates(
            dfmixed, channels=["alpha"], configuredanalyticchannels=["spfission", "alpha"]
        )

    # a restart with instant deposition gives the rows of its run the analytic rate, and the Monte Carlo rule of
    # artisoptions.h moved that rate back one timestep
    dfinstantrun = dfestim.with_columns(deposition_alpha=pl.Series([7.0e-10, 6.2e-10]))
    with pytest.raises(ValueError, match=r"gives a Monte Carlo rate for the deposition channel alpha.*timesteps \[1\]"):
        at.estimators.deposition.aggregate_deposition_rates(
            dfinstantrun, channels=["alpha"], configuredanalyticchannels=["spfission"]
        )

    # an analytic channel at timestep 0 needs no row of timestep 1, and the row of a restart with another scheme there
    # stopped the command
    deposition = at.estimators.deposition
    with (
        mock.patch.object(deposition, "scan_estimators", return_value=dfmixed),
        mock.patch.object(deposition, "get_configured_analytic_channels", return_value=["spfission", "alpha"]),
    ):
        dfrates = deposition.get_deposition_rates(tmp_path, timesteps=[0], channels=["alpha"])
    assert dfrates["timestep"].to_list() == [0]
    assert np.isclose(dfrates["dep_ev_per_s_per_cm3"].item(), 7.1e-10 / at.constants.EV_to_erg, rtol=1e-12)

    # gamma needs the row of timestep 1, and the check of the analytic alpha read that row too and stopped the command
    dfwithgamma = dfmixed.with_columns(deposition_gamma=pl.Series([0.0, 4.0e-9]))
    dfgammaalpha = deposition.aggregate_deposition_rates(
        dfwithgamma, timesteps=[0], channels=["gamma", "alpha"], configuredanalyticchannels=["spfission", "alpha"]
    )
    rate_erg_per_s = 4.0e-9 * 2.0 + 7.1e-10 * 2.0
    assert np.isclose(
        dfgammaalpha["dep_ev_per_s_per_cm3"].item(), rate_erg_per_s / at.constants.EV_to_erg / 2.0, rtol=1e-12
    )


def test_deposition_rates_from_the_estimator_files(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """The rates of a model must match a calculation that reads the estimators on its own.

    The volume of timestep 55 is 1.01 times the volume of 54, and the ion count of 55 is 0.99 times
    the count of 54. Thus this test fails if the code reads a quantity at the wrong timestep.
    """
    modeldir = make_model_with_deposition(tmp_path, copy_model_inputs)
    dfestim = at.estimators.scan_estimators(modeldir, timestep=(54, 55), join_modeldata=True).collect()
    row54 = dfestim.filter(pl.col("timestep") == 54)
    # the four values of DEPOSITIONLINE, in erg/s/cm3
    rate_erg_per_s = (2.0e-10 + 1.0e-10 + 5.0e-11 + 2.5e-11) * dfestim.filter(pl.col("timestep") == 55)[
        "volume_prevtimestep"
    ].item()

    dftable = at.estimators.deposition.get_deposition_rates(modeldir, timesteps=[54])

    assert dftable["timestep"].to_list() == [54]
    assert np.isclose(
        dftable["dep_ev_per_s_per_cm3"].item(),
        rate_erg_per_s / at.constants.EV_to_erg / row54["volume"].item(),
        rtol=1e-6,
    )
    assert np.isclose(
        dftable["dep_ev_per_s_per_ion"].item(),
        rate_erg_per_s / at.constants.EV_to_erg / (row54["nntot"].item() * row54["volume"].item()),
        rtol=1e-6,
    )
    assert np.isclose(
        dftable["dep_ev_per_s_per_g"].item(),
        rate_erg_per_s / at.constants.EV_to_erg / row54["mass_g"].item(),
        rtol=1e-6,
    )


def test_deposition_reads_a_ye_range() -> None:
    """-ye takes a range such as 0-0.2. A single number is no range, thus it gives an error."""
    assert at.estimators.deposition.parse_ye_range("0-0.2") == pytest.approx((0.0, 0.2))

    # a hyphen inside an exponent does not split the range, and a reversed range gives the same range
    assert at.estimators.deposition.parse_ye_range("0.35-1e-3") == pytest.approx((0.001, 0.35))

    for text in ("0.2", "0-0.1-0.2", "low-high"):
        with pytest.raises(ValueError, match="as an init_Ye range"):
            at.estimators.deposition.parse_ye_range(text)

    # an init_Ye is 0 to 1, thus a value outside that range, a nan, and an infinity each give an error
    for text in ("0-2", "0--1", "0-nan", "0.5-nan", "0-inf"):
        with pytest.raises(ValueError, match="names an init_Ye outside 0 to 1"):
            at.estimators.deposition.parse_ye_range(text)


def test_deposition_selects_the_cells_of_a_ye_range() -> None:
    """An init_Ye range keeps the cells inside it. The rate, the ions, the volume, and the mass follow it."""
    dfestim = pl.LazyFrame({
        "timestep": [0, 0, 1, 1],
        "modelgridindex": [0, 1, 0, 1],
        "tmid_days": [10.0, 10.0, 11.0, 11.0],
        "init_Ye": [0.15, 0.35, 0.15, 0.35],
        "nntot": [10.0, 20.0, 9.0, 19.0],
        "volume": [2.0, 4.0, 2.2, 4.4],
        "volume_prevtimestep": [None, None, 2.0, 4.0],
        "mass_g": [3.0, 5.0, 3.0, 5.0],
        "deposition_gamma": [0.0, 0.0, 1.0e-9, 2.0e-9],
    })

    dflowye = at.estimators.deposition.aggregate_deposition_rates(dfestim, yerange=(0.0, 0.2))
    rate_erg_per_s = 1.0e-9 * 2.0
    assert dflowye["timestep"].to_list() == [0]
    assert np.isclose(dflowye["dep_ev_per_s_per_cm3"].item(), rate_erg_per_s / at.constants.EV_to_erg / 2.0, rtol=1e-12)
    assert np.isclose(
        dflowye["dep_ev_per_s_per_ion"].item(), rate_erg_per_s / at.constants.EV_to_erg / 20.0, rtol=1e-12
    )
    assert np.isclose(dflowye["dep_ev_per_s_per_g"].item(), rate_erg_per_s / at.constants.EV_to_erg / 3.0, rtol=1e-12)

    # a range that holds both cells gives the same rates as a selection of every cell
    dfbothcells = at.estimators.deposition.aggregate_deposition_rates(dfestim, yerange=(0.0, 0.4))
    pltest.assert_frame_equal(dfbothcells, at.estimators.deposition.aggregate_deposition_rates(dfestim), abs_tol=0.0)
    assert np.isclose(
        dfbothcells["dep_ev_per_s_per_g"].item(),
        (1.0e-9 * 2.0 + 2.0e-9 * 4.0) / at.constants.EV_to_erg / 8.0,
        rtol=1e-12,
    )

    # a frame of a model that gives no init_Ye must give a message, and not the error of the query engine
    with pytest.raises(ValueError, match="gives no init_Ye of a cell"):
        at.estimators.deposition.aggregate_deposition_rates(dfestim.drop("init_Ye"), yerange=(0.0, 0.2))


def test_deposition_ye_range_needs_a_model_with_ye(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """An init_Ye range that no cell holds must stop the command. The message must name the range of the model."""
    with pytest.raises(ValueError, match="gives no init_Ye of a cell"):
        at.estimators.deposition.check_ye_range(modelpath, (0.0, 0.2))

    modeldir = make_model_with_deposition(tmp_path, copy_model_inputs, cellye=[0.3])
    outfile = tmp_path / "deposition.txt"
    at.estimators.deposition.main(argsraw=[], modelpath=modeldir, timestep="54", ye="0.25-0.35", outputfile=outfile)

    # the one cell of the model is inside the range, thus the table gives the rate of that cell
    # the provenance lines of the command come first
    lines = [line for line in outfile.read_text(encoding="utf-8").splitlines() if not line.startswith("# ")]
    assert lines[0].endswith("in 1 of 1 cells with matter, with an init_Ye of 0.25 to 0.35")
    assert float(lines[3].split()[3]) == pytest.approx(
        at.estimators.deposition.get_deposition_rates(modeldir, [54])["dep_ev_per_s_per_ion"].item(), rel=1e-3
    )
    assert "1 of 1 cells with matter (100.0%) have an init_Ye of 0.25 to 0.35" in capsys.readouterr().out

    # the one cell of the model holds matter and an init_Ye of 0.3, thus a range below that gets no cell
    with pytest.raises(
        ValueError,
        match=re.escape("has no cell with matter and an init_Ye of 0 to 0.2. Its cells with matter have an init_Ye"),
    ):
        at.estimators.deposition.main(argsraw=[], modelpath=modeldir, timestep="54", ye="0-0.2")


def test_deposition_ye_range_drops_a_cell_of_a_model(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """An init_Ye range must divide the cells of a model that the reader of the estimators gives.

    The model holds two cells of a different init_Ye. Thus a range that takes one of them must give
    a rate that is different from the rate of both cells.
    """
    modeldir = make_model_with_deposition(tmp_path, copy_model_inputs, cellye=[0.15, 0.35])

    dfbothcells = at.estimators.deposition.get_deposition_rates(modeldir, [54])
    dflowye = at.estimators.deposition.get_deposition_rates(modeldir, [54], yerange=(0.1, 0.2))

    assert at.estimators.deposition.check_ye_range(modeldir, (0.1, 0.2)) == (1, 2)
    assert at.estimators.deposition.check_ye_range(modeldir, (0.1, 0.4)) == (2, 2)

    # the outer cell of a low density holds most of the volume and little of the mass. Thus the inner
    # cell alone gives a rate per unit mass that is far below the rate of both cells.
    assert dflowye["dep_ev_per_s_per_g"].item() < dfbothcells["dep_ev_per_s_per_g"].item() / 2.0

    # each cell gives the same rate per unit volume and holds the same ions, thus those two do not move
    for name in ("dep_ev_per_s_per_cm3", "dep_ev_per_s_per_ion"):
        assert np.isclose(dflowye[name].item(), dfbothcells[name].item(), rtol=1e-6)

    # a range that holds every cell must give the rates of every cell
    pltest.assert_frame_equal(
        at.estimators.deposition.get_deposition_rates(modeldir, [54], yerange=(0.1, 0.4)), dfbothcells, abs_tol=0.0
    )


def test_deposition_needs_the_deposition_estimators() -> None:
    """A model that gives no rate of a cell must give an error and no number.

    artistools derives total_dep from the heating rate for such a model. On the classic-mode test
    model that total is 1400 times below the tally of deposition.out, thus it is no deposition rate.
    """
    with pytest.raises(ValueError, match="hold no deposition_ column"):
        at.estimators.deposition.main(argsraw=[], modelpath=modelpath, timestep="54")

    assert at.estimators.deposition.format_channel_list(modelpath).endswith("holds no deposition channel")


def test_deposition_counts_a_repeated_channel_one_time() -> None:
    """-channels gamma,gamma gave the gamma rate two times in the sum."""
    channels = at.estimators.deposition.select_deposition_channels(
        ["deposition_gamma", "deposition_alpha"], ["gamma", "deposition_gamma", "alpha"]
    )
    assert channels == ["gamma", "alpha"]


def test_deposition_timeselection_takes_a_list_and_a_range() -> None:
    """-timedays and -timestep each take a list. Each item of the list means what it means elsewhere."""
    tmids = at.get_timestep_times(modelpath, loc="mid")
    timesteps = at.estimators.deposition.get_selected_timesteps(modelpath, "260,300-303", None)

    inrange = [timestep for timestep, tmid in enumerate(tmids) if 300 <= tmid <= 303]
    assert timesteps == sorted({at.get_timestep_of_timedays(modelpath, 260), *inrange})

    assert at.estimators.deposition.get_selected_timesteps(modelpath, None, "4,9-11") == [4, 9, 10, 11]
    assert at.estimators.deposition.get_selected_timesteps(modelpath, None, "last") == [len(tmids) - 1]
    assert at.estimators.deposition.get_selected_timesteps(modelpath, None, None) is None

    # a range that holds no timestep gives an error, and not a selection that quietly loses it
    with pytest.raises(ValueError, match="does not include any full timesteps"):
        at.estimators.deposition.get_selected_timesteps(modelpath, "300.1-300.2,260", None)
    with pytest.raises(ValueError, match="starts after its end"):
        at.estimators.deposition.get_selected_timesteps(modelpath, "303-300,260", None)


def test_deposition_writes_a_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """The command writes the table that it prints. It also reports each timestep with no rate."""
    modeldir = make_model_with_deposition(tmp_path, copy_model_inputs)
    outfile = tmp_path / "deposition.txt"
    at.estimators.deposition.main(argsraw=[], modelpath=modeldir, timestep="54,last", outputfile=outfile)

    # the provenance lines of the command come first
    lines = [line for line in outfile.read_text(encoding="utf-8").splitlines() if not line.startswith("# ")]
    assert lines[0].startswith(at.get_model_name(modeldir))
    assert lines[1].split() == ["timestep", "t_days", "dep_per_volume", "dep_per_ion", "dep_per_mass"]
    assert lines[2].split() == ["[d]", "[eV/s/cm^3]", "[eV/s]", "[eV/s/g]"]

    values = [float(value) for value in lines[3].split()]
    assert len(lines) == 4, "the last timestep gets no rate, thus the table holds one row"
    assert values[0] == pytest.approx(54)
    # the table gives four digits, thus the value in the file has less precision
    assert np.isclose(
        values[3],
        at.estimators.deposition.get_deposition_rates(modeldir, [54])["dep_ev_per_s_per_ion"].item(),
        rtol=1e-3,
    )

    # the file of the next timestep holds the rate, thus the timestep that -timestep last names gives none
    assert "no deposition rate for timestep 99" in capsys.readouterr().err

    # a selection of every timestep always loses that one row, thus it must give no warning
    at.estimators.deposition.main(argsraw=[], modelpath=modeldir)
    assert "no deposition rate for" not in capsys.readouterr().err


def test_deposition_lists_the_channels(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """--listchannels must name the channels of the model, and write them when -o asks."""
    modeldir = make_model_with_deposition(tmp_path, copy_model_inputs)
    outfile = tmp_path / "channels.txt"
    at.estimators.deposition.main(argsraw=[], modelpath=modeldir, listchannels=True, outputfile=outfile)

    assert outfile.read_text(encoding="utf-8").strip().endswith("holds alpha, electron, gamma, positron")


def test_line_points_leave_a_cell_with_no_value_out_of_the_average() -> None:
    """A null value shows that the cell reported no value, thus its weight must not decrease the average."""
    from artistools.estimators.plotestimators import get_line_points

    dfseries = pl.LazyFrame({
        "xvalue_binned": [1.0, 1.0, 1.0],
        "yvalue": [10.0, None, 10.0],
        "celltsweight": [1.0, 8.0, 1.0],
    })

    dflinepoints = get_line_points(dfseries, argparse.Namespace()).collect()

    assert np.isclose(dflinepoints["yvalue_binned"].item(), 10.0)

    # an infinite value, e.g. a ratio with a divisor of 0, made the mean of its bin infinite, and the plot drew no point
    dfinfinite = dfseries.with_columns(yvalue=pl.Series([10.0, float("inf"), 10.0]))
    assert np.isclose(get_line_points(dfinfinite, argparse.Namespace()).collect()["yvalue_binned"].item(), 10.0)


def test_add_derived_estimator_columns_fills_absent_channels_with_zero() -> None:
    """A deposition, heating, or cooling channel that a rank omitted is zero, and a heating ratio keeps its null."""
    pldf = pl.LazyFrame({
        "timestep": [0, 1],
        "modelgridindex": [0, 1],
        "deposition_gamma": [1.0, None],
        "heating_gamma": [1.0, 2.0],
        "heating_dep": [None, 2.0],
        "cooling_ff": [None, 1.0],
        "heating_gamma/gamma_dep": [0.5, None],
        "Te": [5000.0, None],
    })

    dfout = at.estimators.add_derived_estimator_columns(pldf).collect()

    assert dfout["deposition_gamma"].to_list() == [1.0, 0.0]
    assert dfout["heating_dep"].to_list() == [0.0, 2.0]
    assert dfout["cooling_ff"].to_list() == [0.0, 1.0]
    # a ratio of zero makes gamma_dep a division by zero, thus a ratio keeps its null
    assert dfout["heating_gamma/gamma_dep"].to_list() == [0.5, None]
    assert dfout["Te"].to_list() == [5000.0, None]


def test_total_deposition_uses_the_channels_of_each_row() -> None:
    """Use the heat fraction only for a row that gives no deposition channels."""
    estimators = pl.LazyFrame({
        "heating_dep": [4.0, 4.0, 4.0, 4.0],
        "heating_heating_dep/total_dep": [0.5, 0.5, 0.5, 0.0],
        "deposition_gamma": [None, 0.0, 2.0, None],
        "deposition_elec": [None, None, 3.0, None],
    })
    totals = at.estimators.add_derived_estimator_columns(estimators).collect()["total_dep"]
    # the last row has no channel and no usable heat fraction, thus its deposition is zero
    assert np.allclose(totals, [8.0, 0.0, 5.0, 0.0])


def test_estimator_dict_keeps_a_column_that_a_late_row_adds() -> None:
    """Every key of the dict must become a column, even when the first rows hold none of it.

    A back-end writes a key only for the ions that a cell holds. polars reads 100 rows for the schema
    by default. An ion that first appeared in a later cell lost its column, and no error told the user.
    """
    nrows = 250
    firstrow_late = 120
    estimators: dict[tuple[int, int], dict[str, float]] = {
        (0, mgi): {"Te": 5000.0} | ({"nnion_Fe_III": 1.0} if mgi >= firstrow_late else {}) for mgi in range(nrows)
    }

    dfout = at.estimators.core.lazyframe_from_estimator_dict(estimators).collect()

    assert "nnion_Fe_III" in dfout.columns
    assert dfout["nnion_Fe_III"].null_count() == firstrow_late
    assert dfout.height == nrows


def test_average_ionisation_ylim_covers_every_element() -> None:
    """The y limit must cover the element of the highest ion charge, whatever the order of the elements.

    The old code set the limit inside the loop over the elements. Thus the last element clipped the
    curve of every element before it.
    """
    estimators = pl.LazyFrame({
        "deltavol_deltat": [1.0, 1.0],
        "nnelement_Fe": [1.0, 1.0],
        "nnion_Fe_I": [0.0, 0.0],
        "nnion_Fe_VI": [1.0, 1.0],
        "nnelement_Ni": [1.0, 1.0],
        "nnion_Ni_I": [1.0, 1.0],
    })

    settings: plotestimators.SubplotSettings = {}
    # Ni comes last and reaches charge 0, but the Fe curve reaches charge 5
    plotestimators.get_average_ionisation_plans(settings, ["Fe", "Ni"], estimators)
    assert "ylim" in settings
    assert settings["ylim"][1] > 5.0


def test_stable_nickel_in_lower_case_reads_the_nickel_column() -> None:
    """The name ni_stable matched the special case, but the column took the spelling of the user (init_X_ni)."""
    estimators = pl.LazyFrame({"rho": [1.0], "deltavol_deltat": [1.0], "init_X_Ni": [0.5], "init_X_Ni56": [0.2]})
    settings: plotestimators.SubplotSettings = {}
    (plan,) = plotestimators.get_init_abundance_plans(settings, ["ni_stable"], estimators, "initabundances")
    assert plan.dfseries.select("yvalue").collect().item() == pytest.approx(0.3)


def test_stable_nickel_leaves_out_all_the_radioactive_nickel() -> None:
    """Stable Ni is the nickel minus Ni56 and Ni57, which model.txt holds as the radioactive nickel.

    Stable Ni left out Ni56 alone, thus it held the Ni57 and was 50 percent too large here.
    """
    estimators = pl.LazyFrame({
        "rho": [1.0],
        "deltavol_deltat": [1.0],
        "init_X_Ni": [0.5],
        "init_X_Ni56": [0.2],
        "init_X_Ni57": [0.1],
    })
    settings: plotestimators.SubplotSettings = {}
    (plan,) = plotestimators.get_init_abundance_plans(settings, ["Ni_stable"], estimators, "initabundances")
    assert plan.dfseries.select("yvalue").collect().item() == pytest.approx(0.2, rel=1e-12)


def test_a_special_species_with_no_column_gives_a_warning(capsys: pytest.CaptureFixture[str]) -> None:
    """A version 1 model can lack each of these columns, and the plot stopped with a ColumnNotFoundError."""
    estimators = pl.LazyFrame({"rho": [1.0], "deltavol_deltat": [1.0], "init_X_Fe": [0.5]})
    plans = plotestimators.get_init_abundance_plans(
        {}, ["Ni56", "Ni_stable", "Co56", "fegroup", "Fe"], estimators, "initabundances"
    )
    assert [plan.seriesname for plan in plans] == ["Fe"]
    stderr = capsys.readouterr().err
    for column in ("init_X_Ni56", "init_X_Ni", "init_X_Co56", "init_X_Fegroup"):
        assert f"the model holds no {column}\n" in stderr


@pytest.mark.parametrize("unknownname", ["Zz IX", "999", "foo"])
def test_populations_leave_out_a_name_that_is_no_ion(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], unknownname: str
) -> None:
    """The plot draws the other ions, and a warning names the unknown one."""
    at.estimators.plotestimators.main(
        argsraw=["--plot", "populations", "Fe II", unknownname, str(modelpath), "-ts", "40", "-o", str(tmp_path)]
    )
    assert f"Can't plot populations for {unknownname} because" in capsys.readouterr().err
    assert list(tmp_path.glob("*.pdf"))


def test_a_species_with_a_suffix_takes_its_own_column(capsys: pytest.CaptureFixture[str]) -> None:
    """A species with a suffix, e.g. Ni_otherstable, takes its own column. A suffix with no column stops the command.

    The name lost its suffix, thus Ni_otherstable, Co_stable, and Fe_II gave the column of the element.
    """
    estimators = pl.LazyFrame({
        "timestep": [0],
        "twidth_days": [1.0],
        "xvalue": [1.0],
        "xvalue_binned": [1.0],
        "rho": [1.0],
        "deltavol_deltat": [1.0],
        "mass_g": [at.constants.Msun_to_g],
        "init_X_Co": [0.1],
        "init_X_Ni": [0.9],
        "init_X_Ni56": [0.8],
        "init_X_Ni_otherstable": [0.05],
    })
    settings: plotestimators.SubplotSettings = {}
    for seriestype in ("initabundances", "initmasses"):
        (plan,) = plotestimators.get_init_abundance_plans(settings, ["Ni_otherstable"], estimators, seriestype)
        assert plan.dfseries.select("yvalue").collect().item() == pytest.approx(0.05, rel=1e-12)

    with pytest.raises(SystemExit):
        plotestimators.get_init_abundance_plans(settings, ["Co_stable"], estimators, "initabundances")
    assert "Co_stable" in capsys.readouterr().err


def test_initmasses_gives_the_mass_of_the_cells_of_each_x_point(
    tmp_path: Path, read_data_file: Callable[[Path | io.StringIO], pl.DataFrame]
) -> None:
    """The value of initmasses at each x point is the sum of the masses of its cells, as the axis label says.

    The line gave the mean mass of one cell, with the cell masses as the weights. The initial mass does not change
    with time, thus a range of two timesteps must not double the mass.
    """
    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        outputfile=tmp_path,
        timestep="8-9",
        plotlist=[[["initmasses", ["Ni56"]]]],
        write_data=True,
    )
    (tablepath,) = (path for path in tmp_path.glob("plotestimators_*.txt") if not path.stem.endswith("_summary"))
    dfbins = read_data_file(tablepath).filter(pl.col("bin_centre"))

    lzmodel, modelmeta = at.inputmodel.scan_modeldata(modelpath_classic_3d, get_elemabundances=True)
    modelmass_ni56_msun = (
        at.inputmodel
        .add_derived_cols_to_modeldata(lzmodel, modelmeta=modelmeta)
        .select((pl.col("mass_g") * pl.col("X_Ni56")).sum() / at.constants.Msun_to_g)
        .collect()
        .item()
    )
    assert dfbins.height > 1
    # the cells that the plot leaves out, e.g. in the corners of the grid, hold no Ni56
    assert np.isclose(dfbins["value"].to_numpy().sum(), modelmass_ni56_msun, rtol=1e-5, atol=0)


def test_a_series_of_tellurium_is_no_electron_temperature() -> None:
    """In an ionisation plot, "Te" is tellurium. Its summary gave the unit K and the number of points at MINTEMP."""
    estimators = pl.LazyFrame({
        "deltavol_deltat": [1.0, 1.0],
        "nnelement_Te": [1.0, 1.0],
        "nnion_Te_I": [0.5, 0.5],
        "nnion_Te_II": [0.5, 0.5],
    })
    settings: plotestimators.SubplotSettings = {}
    (plan,) = plotestimators.get_average_ionisation_plans(settings, ["Te"], estimators)
    assert plan.seriesname == "Te"
    assert plan.variablename is None


def test_an_archived_run_folder_keeps_a_cache_of_an_old_version(tmp_path: Path) -> None:
    """A job folder that holds no text file must keep its cache, whatever the cache format version.

    No conversion can replace such a cache. A rejection made get_runfolder_timesteps() find no
    timesteps, thus get_runfolders() dropped the folder and the reader saw a model that holds no data.
    """
    from artistools.estimators.core import CACHEVERSION
    from artistools.estimators.core import rankbatch_cache_cannot_be_rebuilt
    from artistools.estimators.core import rankbatch_parquet_is_current
    from artistools.misc import rankbatch_parquet_staleness

    oldversion = tmp_path / "estimbatch00_0000_0002.out.parquet.tmp"
    at.misc.write_parquet_atomic(
        pl.DataFrame({"timestep": [0]}), oldversion, metadata={"cacheversion": "0", "textsource_mtime": "1000.0"}
    )

    # the reason still names the fault, so that the reader can give a warning
    assert "cache format version" in str(
        rankbatch_parquet_staleness(oldversion, CACHEVERSION, None, textsource_complete=False)
    )
    # but the cache stays readable, because no conversion can replace it
    assert rankbatch_cache_cannot_be_rebuilt(oldversion, textsource_complete=False)
    assert rankbatch_parquet_is_current(oldversion, None, textsource_complete=False)

    # a damaged file is no source at all
    unreadable = tmp_path / "estimbatch01_0003_0005.out.parquet.tmp"
    unreadable.write_bytes(b"not parquet")
    assert not rankbatch_cache_cannot_be_rebuilt(unreadable, textsource_complete=False)
    assert not rankbatch_parquet_is_current(unreadable, None, textsource_complete=False)

    # a batch that still holds every text file keeps the strict rule
    assert not rankbatch_cache_cannot_be_rebuilt(oldversion, textsource_complete=True)
    assert not rankbatch_parquet_is_current(oldversion, 1000.0, textsource_complete=True)
    assert not rankbatch_parquet_is_current(unreadable, 1000.0, textsource_complete=True)

    # a cache with no version stamp is stale when every text file exists, because the reader cannot check its
    # format. An older artistools wrote such a cache with different columns, and a concat filled them with nulls
    unstamped = tmp_path / "estimbatch02_0006_0008.out.parquet.tmp"
    at.misc.write_parquet_atomic(pl.DataFrame({"timestep": [0]}), unstamped, metadata={"textsource_mtime": "1000.0"})
    assert not rankbatch_parquet_is_current(unstamped, 1000.0, textsource_complete=True)
    assert rankbatch_parquet_is_current(unstamped, 1000.0, textsource_complete=False)


@pytest.mark.parametrize("metadata", [None, {"cacheversion": "0", "textsource_mtime": "1000.0"}])
def test_an_archived_run_folder_keeps_its_timesteps(tmp_path: Path, metadata: dict[str, str] | None) -> None:
    """get_runfolder_timesteps() must read the cache of a job folder whose text files are incomplete.

    A batch of three ranks keeps the file of rank 0 alone, thus no conversion can replace the cache.
    A rejection made get_runfolder_timesteps() find no timesteps, and the folder then held no data.
    A version before the stamps wrote a cache with no metadata, and an old version wrote a cache with a stamp.
    """
    from artistools.misc import get_runfolder_timesteps

    runfolder = tmp_path / "job1.slurm"
    runfolder.mkdir()
    textfile = runfolder / "estimators_0000.out"
    textfile.write_text("timestep 0\n")
    os.utime(textfile, (1000.0, 1000.0))

    at.misc.write_parquet_atomic(
        pl.DataFrame({"timestep": [0, 1, 2], "modelgridindex": [0, 0, 0]}),
        runfolder / "estimbatch00_0000_0002.out.parquet.tmp",
        metadata=metadata,
    )

    # the text file of rank 0 holds timestep 0 alone, thus a fall back to it would lose two timesteps
    assert get_runfolder_timesteps(runfolder) == (0, 1, 2)


def test_a_batch_that_keeps_only_rank_zero_keeps_its_cache(tmp_path: Path) -> None:
    """A user drops every estimator text file except the one of rank 0 and keeps the parquet cache.

    The newest text file decided the freshness of the batch. The file of rank 0 is not the newest,
    thus its time did not match the stamp, the cache became stale, and no conversion could replace it
    because the other rank files were gone.
    """
    from artistools.estimators.core import CACHEVERSION
    from artistools.estimators.core import get_batch_textsource_state
    from artistools.estimators.core import get_rankbatch_parquetpath
    from artistools.estimators.core import get_textsource_mtimes
    from artistools.estimators.core import rankbatch_parquet_is_current

    # rank 2 holds the newest file, thus the stamp of the cache holds its time
    for rank, mtime in ((0, 1000.0), (1, 1100.0), (2, 1200.0)):
        textfile = tmp_path / f"estimators_{rank:04d}.out"
        textfile.write_text("timestep 0\n")
        os.utime(textfile, (mtime, mtime))

    parquetfilepath = get_rankbatch_parquetpath(tmp_path, [0, 1, 2], 0)
    stamp, complete = get_batch_textsource_state(get_textsource_mtimes(tmp_path), 0, 2)
    assert complete
    at.misc.write_parquet_atomic(
        pl.DataFrame({"timestep": [0]}),
        parquetfilepath,
        metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": str(stamp)},
    )
    assert rankbatch_parquet_is_current(parquetfilepath, stamp, textsource_complete=complete)

    # the user keeps the file of rank 0 alone
    (tmp_path / "estimators_0001.out").unlink()
    (tmp_path / "estimators_0002.out").unlink()

    mtime_partial, complete_partial = get_batch_textsource_state(get_textsource_mtimes(tmp_path), 0, 2)
    assert (mtime_partial, complete_partial) == (1000.0, False)
    assert rankbatch_parquet_is_current(parquetfilepath, mtime_partial, textsource_complete=complete_partial)

    # a rewrite of the file that remains still proves that the cache is stale
    os.utime(tmp_path / "estimators_0000.out", (1400.0, 1400.0))
    mtime_rewritten, complete_rewritten = get_batch_textsource_state(get_textsource_mtimes(tmp_path), 0, 2)
    from artistools.estimators.core import CACHEVERSION
    from artistools.misc import rankbatch_parquet_staleness

    assert "after the cache stamp" in str(
        rankbatch_parquet_staleness(
            parquetfilepath, CACHEVERSION, mtime_rewritten, textsource_complete=complete_rewritten
        )
    )


def test_plot_argument_takes_a_grouped_series_type() -> None:
    """-plot must take a type of series followed by the names it covers, as the plotlist keyword does.

    Only the keyword API took the grouped form. Thus "-plot populations Fe II" gave the error that
    'populations' is not an estimator variable, and the CLI reached no such plot.
    """
    from artistools.estimators.plotitems import normalise_plotitems

    estimatorcolumns = ["Te", "TR", "nne", "nnion_Fe_II", "nnelement_Fe", "gammaestimator_Fe_II"]

    # a type with its own function of series plans
    assert normalise_plotitems(["populations", "Fe I", "Fe II"], estimatorcolumns) == [
        ["populations", ["Fe I", "Fe II"]]
    ]
    assert normalise_plotitems(["averageionisation", "Fe", "Ni"], estimatorcolumns) == [
        ["averageionisation", ["Fe", "Ni"]]
    ]

    # an estimator that names an ion gives its own type of series
    assert normalise_plotitems(["gammaestimator", "Fe II"], estimatorcolumns) == [["gammaestimator", ["Fe II"]]]

    # a directive stays at the end, outside the group
    assert normalise_plotitems(["populations", "Fe II", "yscale=log"], estimatorcolumns) == [
        ["populations", ["Fe II"]],
        ["_yscale", "log"],
    ]

    # a script can give a directive as a list, and an atomic number as an integer
    for directive in (["_yscale", "log"], ["yscale", "log"]):
        for plotitems_given in (["Fe II", directive], ["populations", "Fe II", directive]):
            assert normalise_plotitems(plotitems_given, estimatorcolumns) == [
                ["populations", ["Fe II"]],
                ["_yscale", "log"],
            ]
    assert normalise_plotitems([26], estimatorcolumns) == [["populations", ["26"]]]

    # a plain estimator variable keeps its own shape
    assert normalise_plotitems(["Te", "TR"], estimatorcolumns) == ["Te", "TR"]

    # a bare list of ions still becomes a populations plot
    assert normalise_plotitems(["Fe I", "Fe II"], estimatorcolumns) == [["populations", ["Fe I", "Fe II"]]]


def test_plot_argument_takes_ions_of_a_variable_that_is_also_a_total() -> None:
    """A name that gives a total of the cell must still take the ions after it.

    The estimators file holds cooling_coll for the whole cell and cooling_coll_Fe_II for one ion.
    "-plot cooling_coll 'Fe II'" gave the error that 'Fe II' is not an estimator variable, because
    the test for an ion series rejected every name that is a column.
    """
    from artistools.estimators.plotitems import normalise_plotitems

    estimatorcolumns = [
        "Te",
        "nne",
        "cooling_coll",
        "cooling_coll_Fe_II",
        "cooling_coll_Fe_III",
        "nnion_Fe_II",
        "vel_r_mid",
        "vel_r_mid_kmps",
    ]

    assert normalise_plotitems(["cooling_coll", "Fe II", "Fe III"], estimatorcolumns) == [
        ["cooling_coll", ["Fe II", "Fe III"]]
    ]

    # one column of the family is enough, because an element can lose its top ion here
    assert normalise_plotitems(["cooling_coll", "Fe II", "Fe X"], estimatorcolumns) == [
        ["cooling_coll", ["Fe II", "Fe X"]]
    ]

    # the total alone keeps its own shape
    assert normalise_plotitems(["cooling_coll"], estimatorcolumns) == ["cooling_coll"]

    # vel_r_mid starts vel_r_mid_kmps, which no ion names, thus the ions give no series here
    assert normalise_plotitems(["vel_r_mid", "Fe II"], estimatorcolumns) == ["vel_r_mid", "Fe II"]


def test_viewer_reads_the_type_of_a_subplot_as_the_command_does(capsys: pytest.CaptureFixture[str]) -> None:
    """The viewer must give a subplot the type that the command reads.

    The viewer read the type of a subplot with its own copy of the code. It tested a list of ions with is_valid_ion,
    and the command tested could_be_ion. Thus the card of ("Fe II", "te") became a subplot of variables. The
    command read a plot of populations and gave the message for that plot. The copy also read an alias as an ion,
    e.g. n_e as nitrogen.
    """
    estimatorcolumns = ["Te", "nne", "nnion_Fe_II"]

    assert plotitems.get_subplot_seriestype(("Fe II", "te"), estimatorcolumns) == "populations"
    with pytest.raises(SystemExit):
        plotitems.normalise_plotitems(["Fe II", "te"], estimatorcolumns)
    assert "'te' is neither an estimator variable nor an ion" in capsys.readouterr().err

    assert plotitems.get_subplot_seriestype(("n_e",), estimatorcolumns) is None
    assert plotitems.normalise_plotitems(["n_e"], estimatorcolumns) == ["nne"]


def parse_estimator_args(argsraw: list[str]) -> argparse.Namespace:
    """Parse a plotestimators command line and resolve its positional arguments."""
    args = at.misc.parse_cli_args(at.estimators.plotestimators.addargs, None, None, argsraw)
    at.estimators.plotestimators.resolve_positional_args(args)

    return args


def test_a_positional_list_comes_before_the_plot_lists() -> None:
    """Each -plot gives a separate subplot, and the positional variables give the first subplot."""
    args = parse_estimator_args(["Te", str(modelpath), "-p", "nne", "-p", "rho"])

    assert args.plotlist == [["Te"], ["nne"], ["rho"]]


def test_the_last_argument_gives_the_model_even_with_a_variable_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The last argument names the model when a folder of that name exists, even when a variable has that name."""
    (tmp_path / "T_e").mkdir()
    monkeypatch.chdir(tmp_path)
    args = parse_estimator_args(["Te", "T_e"])

    assert args.modelpath == Path("T_e")
    assert args.plotlist == [["Te"]]

    # the same name before the last argument is a variable, thus the working folder gives the model
    args = parse_estimator_args(["T_e", "Te"])

    assert args.modelpath == Path()
    assert args.plotlist == [["T_e", "Te"]]


def test_a_folder_before_the_variables_gives_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    """The ARTIS folder comes last, thus a folder before the variables gives a message about the order."""
    with pytest.raises(SystemExit):
        parse_estimator_args([str(modelpath), "Te"])

    stderr = capsys.readouterr().err
    assert "comes after the other arguments" in stderr
    assert "Write the folder last" in stderr


def test_a_working_folder_that_is_not_artis_gives_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A command with no folder reads the working folder.

    It gives an error when that folder is not an ARTIS folder.
    """
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        at.estimators.plotestimators.main(argsraw=["Te", "-t", "1"])

    stderr = capsys.readouterr().err
    assert "The command line gives no ARTIS model folder" in stderr
    assert "No folder 'Te' exists" not in stderr

    # T_e is an alias of Te, thus it is a variable and not a folder with an error in its name
    with pytest.raises(SystemExit):
        at.estimators.plotestimators.main(argsraw=["T_e", "-t", "1"])
    assert "No folder 'T_e' exists" not in capsys.readouterr().err

    # a folder that does not exist stays a plot item. The hint needs a path or a folder with a close name, because
    # no list of valid items exists without a model, e.g. yscale=log and heating_dep/total_dep are valid
    (tmp_path / "mymodel").mkdir()
    for argsraw, hint in (
        (["Te", "mymodle"], "No folder 'mymodle' exists. Did you mean mymodel?"),
        (["-p", "Te", "mymodle"], "No folder 'mymodle' exists. Did you mean mymodel?"),
        (["Te", "-p", "rho", "mymodle"], "No folder 'mymodle' exists. Did you mean mymodel?"),
        (["Te", "./mymodle"], "No folder './mymodle' exists."),
        (["Te", "~/mymodle"], "the shell expands '~'"),
        (["Te", "yscale=log"], None),
        (["Te", "heating_dep/total_dep"], None),
        # "./" is the working folder, and it exists
        (["Te", "./"], None),
    ):
        with pytest.raises(SystemExit):
            at.estimators.plotestimators.main(argsraw=[*argsraw, "-t", "1"])
        stderr = capsys.readouterr().err
        if hint is None:
            assert "No folder '" not in stderr, argsraw
        else:
            assert hint in stderr, argsraw

    # a script can give a Path as a plot item, and the hint called str methods on it
    with pytest.raises(SystemExit):
        at.estimators.plotestimators.main(argsraw=["-t", "1"], plotitems=["Te", Path("mymodle")])
    assert "No folder 'mymodle' exists" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        at.estimators.plotestimators.main(argsraw=["Te", str(tmp_path / "notamodel"), "-t", "1"])

    stderr = capsys.readouterr().err
    assert "notamodel" in stderr
    assert "is not an ARTIS model folder" in stderr


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs a folder mode that the user obeys")
def test_a_working_folder_that_the_user_cannot_list_gives_the_folder_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The hint listed the working folder, thus a folder of mode 0o300 gave "[Errno 13] Permission denied: '.'"."""
    lockedfolder = tmp_path / "locked"
    lockedfolder.mkdir(mode=0o300)
    monkeypatch.chdir(lockedfolder)
    try:
        with pytest.raises(SystemExit):
            at.estimators.plotestimators.main(argsraw=["Te", "mymodle", "-t", "1"])
    finally:
        lockedfolder.chmod(0o700)

    assert "The command line gives no ARTIS model folder" in capsys.readouterr().err


def test_a_positional_variable_plots_the_model_of_the_working_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A command in the folder of a model needs no -modelpath and no -plot."""
    outputfile = tmp_path / "estimators.pdf"
    monkeypatch.chdir(modelpath)
    at.estimators.plotestimators.main(argsraw=["-t", "300", "T_e", "-o", str(outputfile)])

    assert "Subplot: ['Te']" in capsys.readouterr().out
    assert outputfile.is_file()


def test_a_flag_between_the_positional_arguments_keeps_them_all() -> None:
    """The parser reads the positional arguments that a flag separates.

    "plotestimators Te -t 300 mymodel" gave "unrecognized arguments: mymodel" before this change.
    """
    import artistools.__main__

    parser = artistools.__main__.build_parser()
    args = parser.parse_args(["plotestimators", "Te", "-t", "300", str(modelpath)])

    assert args.plotitems == ["Te", str(modelpath)]
    assert args.timedays == "300"


def test_the_listing_takes_a_search_term(capsys: pytest.CaptureFixture[str]) -> None:
    """A name before the folder searches the listing, thus a model of many variables gives a short answer."""
    at.estimators.plot(argsraw=[], modelpath=modelpath, listvariables=True, plotitems=["heating"])

    out = capsys.readouterr().out
    assert "heating_coll [erg/s/cm^3]" in out
    assert "cooling_" not in out
    # a search shows fewer variables than the full list, thus the heading names the search terms
    assert "with heating in the name" in out
    assert f"modelpath: {modelpath.resolve()}" in out

    # an empty term matches every column, thus the listing ignores it
    at.estimators.plot(argsraw=[], modelpath=modelpath, listvariables=True, plotitems=[""])

    assert "in the name" not in capsys.readouterr().out

    # a term that no variable holds gives an error and a suggestion, and not an empty listing
    with pytest.raises(SystemExit):
        at.estimators.plot(argsraw=[], modelpath=modelpath, listvariables=True, plotitems=["heatng"])

    assert "heating" in capsys.readouterr().err

    # the words of a description find the variable, and the listing gives its units and its description
    at.estimators.plot(argsraw=[], modelpath=modelpath, listvariables=True, plotitems=["electron temperature"])

    out = capsys.readouterr().out
    assert "1 estimator variable:\n\n  Te [K]: electron temperature\n" in out


def test_search_puts_names_first_and_keeps_a_short_term_out_of_the_descriptions() -> None:
    """The term Te is a name, thus it must not find each description that holds "temperature" or "integrated"."""
    from artistools.estimators.core import describe_columns
    from artistools.estimators.core import search_variables

    columns = ["TR", "nne", "nnelement_Te", "nniso_Fe56", "nniso_Fe57", "rho", "tdays", "Te"]
    assert search_variables(columns, ["te"]) == ["Te", "nnelement_Te"]
    assert search_variables(columns, ["Temperature"]) == ["TR", "Te"]
    # each word can be the start of a word, because the viewer searches while the user types
    assert search_variables(columns, ["temp electr"]) == ["Te"]
    assert search_variables(columns, ["rho", "radiation"]) == ["rho", "TR"]
    # a term with no word, e.g. the * of Alpha_R*nne, is in no description
    assert search_variables(columns, ["*"]) == []

    # a model can hold thousands of nuclides, thus the search result gives one entry for the family
    listing = describe_columns(search_variables(columns, ["number density"]))
    assert "nniso_<nuclide>  (2) [cm^-3]: number density of a nuclide" in listing
    assert "nniso_Fe56" not in listing


def test_an_error_names_the_artis_subfolders_that_are_near(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A user often runs the command one level above the model folders, thus the error names the near folders."""
    monkeypatch.chdir(modelpath.parent)
    with pytest.raises(SystemExit):
        at.estimators.plotestimators.main(argsraw=["Te", "-t", "300"])

    assert modelpath.name in capsys.readouterr().err


def test_the_completer_names_the_variables_and_the_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The tab key must offer the estimator variables, the types of series, and the folders."""
    (tmp_path / "mymodel").mkdir()
    monkeypatch.chdir(tmp_path)

    assert at.estimators.plotestimators.complete_plotitem("T") == ["TJ", "TR", "T_J", "T_R", "T_e", "Te"]
    assert "populations" in at.estimators.plotestimators.complete_plotitem("pop")
    assert "yscale=" in at.estimators.plotestimators.complete_plotitem("ys")
    assert any(name.startswith("mymodel") for name in at.estimators.plotestimators.complete_plotitem("mym"))


def test_the_option_form_still_beats_the_positional_folder() -> None:
    """An intermixed parse applies a positional argument last, thus the other commands must not use it.

    "deposition modelA -modelpath modelB" read modelB. The intermixed parse gave modelA and no message.
    """
    import artistools.__main__

    for command, option in (("deposition", "-modelpath"), ("plotspectra", "-specpath")):
        parser = artistools.__main__.build_parser()
        args = parser.parse_args([command, "modelA", option, "modelB"])
        paths = getattr(args, "specpath", None) or args.modelpath

        assert paths == [Path("modelB")], command


def test_a_variable_that_holds_a_separator_is_no_folder() -> None:
    """The estimator variable heating_dep/total_dep holds a separator, thus a separator names no folder."""
    args = parse_estimator_args(["heating_heating_dep/total_dep", str(modelpath)])

    assert args.modelpath == modelpath
    assert args.plotlist == [["heating_heating_dep/total_dep"]]


def test_the_heating_fraction_has_its_name() -> None:
    assert at.estimators.core.get_variable("heating_heating_dep/total_dep").name == "Heating fraction"


def test_a_folder_after_plot_gives_the_model() -> None:
    """-plot takes every name that follows it, thus the last -plot group can hold the folder of the user."""
    args = parse_estimator_args(["-p", "Te", "-p", "rho", str(modelpath)])

    assert args.modelpath == modelpath
    assert args.plotlist == [["Te"], ["rho"]]

    # the positional list can hold a variable of its own, and the folder still comes last
    args = parse_estimator_args(["Te", "-p", "rho", str(modelpath)])

    assert args.modelpath == modelpath
    assert args.plotlist == [["Te"], ["rho"]]

    # -plot can hold the folder alone, and that subplot then has no variable of its own
    args = parse_estimator_args(["-p", str(modelpath)])

    assert args.modelpath == modelpath
    assert not args.plotlist


def test_a_folder_after_plot_leaves_the_plot_list_of_the_caller() -> None:
    """A caller of main can give the folder in the plot list, and the list of the caller keeps the folder.

    The command removed the folder from the list of the caller. A second call with the list then read the working
    folder.
    """
    callerlist = [["Te", str(modelpath)]]
    args = argparse.Namespace(plotitems=[], plotlist=callerlist, modelpath=None)
    plotestimators.resolve_positional_args(args)
    assert (args.modelpath, args.plotlist) == (modelpath, [["Te"]])
    assert callerlist == [["Te", str(modelpath)]]

    # -plot can hold the folder alone
    callerlist = [["rho"], [str(modelpath)]]
    args = argparse.Namespace(plotitems=[], plotlist=callerlist, modelpath=None)
    plotestimators.resolve_positional_args(args)
    assert (args.modelpath, args.plotlist) == (modelpath, [["rho"]])
    assert callerlist == [["rho"], [str(modelpath)]]


def test_one_model_in_two_forms_gives_no_error(capsys: pytest.CaptureFixture[str]) -> None:
    """The folder and -modelpath can name one model, thus only two different models give an error."""
    args = parse_estimator_args(["Te", str(modelpath), "-modelpath", str(modelpath)])

    assert args.modelpath == modelpath

    # an explicit "-modelpath ." is a value that the user gave, thus a second folder gives a conflict
    with pytest.raises(SystemExit):
        parse_estimator_args(["Te", str(modelpath), "-modelpath", "."])

    assert "two different models" in capsys.readouterr().err


def test_an_empty_positional_argument_names_no_folder() -> None:
    """An unset shell variable gives an empty argument, and Path("") is the working folder."""
    args = parse_estimator_args(["Te", "", str(modelpath)])

    assert args.modelpath == modelpath
    assert args.plotlist == [["Te", ""]]


def test_the_progress_message_names_the_model_folder(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """A user runs a command over many folders, thus each message names the folder and not the name alone."""
    at.estimators.plot(argsraw=[], modelpath=modelpath, plotlist=[["Te"]], timedays=300, outputfile=tmp_path)

    out = capsys.readouterr().out
    assert f"modelpath: {modelpath.resolve()}" in out
    assert at.get_model_name(modelpath) in out


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_ionpoptype_changes_populations_alone(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """A radial density or a cumulative count applies to a population, not to a rate such as gamma_NT.

    The line plots multiplied every ion series, thus gamma_NT with cumulative gave 1.39e44 in place of 3.71e-6
    and kept the label of a rate.
    """
    gammavalues = {}
    for poptype in ("absolute", "radialdensity", "cumulative"):
        mockplot.reset_mock()
        at.estimators.plot(
            argsraw=[],
            modelpath=modelpath,
            plotlist=[[["gamma_NT", ["Fe II"]], ["ionpoptype", poptype]]],
            outputfile=tmp_path / f"gamma_{poptype}.pdf",
            timedays=300,
        )
        gammavalues[poptype] = np.array(mockplot.call_args_list[0][0][2], dtype=float)

    assert np.allclose(gammavalues["radialdensity"], gammavalues["absolute"], rtol=1e-12, atol=0.0)
    assert np.allclose(gammavalues["cumulative"], gammavalues["absolute"], rtol=1e-12, atol=0.0)


def test_an_empty_selection_of_cells_gives_no_rows() -> None:
    """A selection of no cells, e.g. an empty -readonlymgi cone, gives no rows and no error.

    The search for the caches found no rank for no cells. The scan then said that no job folder held the timestep.
    """
    estimators = at.scan_estimators(modelpath_classic_3d, modelgridindex=(), timestep=5).collect()
    assert estimators.is_empty()


def test_restart_duplicates_keep_the_row_of_the_first_folder(tmp_path: Path) -> None:
    """A restarted run repeats the last timestep of the run before it, and the first folder's row stays.

    The search for repeats read every row, thus a plot of 25 million rows took 6.4 s in place of 0.4 s. It
    now reads the repeated timesteps alone, and it must keep the same rows in the same order.
    """
    from artistools.estimators.core import drop_restart_duplicates

    def scan_files(parquetfiles: list[Path]) -> list[pl.LazyFrame]:
        return [pl.scan_parquet(parquetfile) for parquetfile in parquetfiles]

    folders = [tmp_path / "job1.slurm", tmp_path / "job2.slurm"]
    frames = [
        pl.DataFrame({"timestep": [0, 0, 1, 1], "modelgridindex": [0, 1, 0, 1], "Te": [10.0, 11.0, 20.0, 21.0]}),
        pl.DataFrame({"timestep": [1, 1, 2, 2], "modelgridindex": [0, 1, 0, 1], "Te": [99.0, 99.0, 30.0, 31.0]}),
    ]
    parquetfiles = []
    for folder, frame in zip(folders, frames, strict=True):
        folder.mkdir()
        frame.write_parquet(folder / "estimbatch00_0000_0000.out.parquet.tmp")
        parquetfiles.append(folder / "estimbatch00_0000_0000.out.parquet.tmp")

    dfout = drop_restart_duplicates(scan_files(parquetfiles), folders, match_timestep=None).collect()
    assert dfout["Te"].to_list() == [10.0, 11.0, 20.0, 21.0, 30.0, 31.0]

    # one folder holds each timestep and cell once, thus it keeps every row
    dfone = drop_restart_duplicates(scan_files(parquetfiles[:1]), folders[:1], match_timestep=None).collect()
    assert dfone.height == 4

    # a batch of empty cells gives a cache with no columns, and a cell that the first folder does not hold at
    # the repeated timestep keeps the row of the second folder
    pl.DataFrame().write_parquet(folders[1] / "estimbatch01_0001_0001.out.parquet.tmp")
    pl.DataFrame({"timestep": [1], "modelgridindex": [2], "Te": [22.0]}).write_parquet(
        folders[1] / "estimbatch02_0002_0002.out.parquet.tmp"
    )
    parquetfiles += [folders[1] / "estimbatch01_0001_0001.out.parquet.tmp"]
    parquetfiles += [folders[1] / "estimbatch02_0002_0002.out.parquet.tmp"]
    dfout = drop_restart_duplicates(
        scan_files(parquetfiles), [*folders, folders[1], folders[1]], match_timestep=None
    ).collect()
    assert dfout["Te"].to_list() == [10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 22.0]


def test_series_style_reads_commas_in_its_values() -> None:
    """A part of a series style with no known key continues the value before it, e.g. a dash pattern or a label."""
    assert plotitems.read_series_style("Te@dashes=5,2,linewidth=2,label=T, electrons") == (
        "Te",
        {"dashes": "5,2", "linewidth": "2", "label": "T, electrons"},
    )
    assert plotitems.read_series_style("Fe II") == ("Fe II", {})
    # matplotlib refuses a negative dash and a pattern with no length above 0 only at the time of the plot
    for item in (
        "Te@colour=red",
        "Te@color=notacolour",
        "Te@dashes=5",
        "Te@dashes=-1,2",
        "Te@dashes=0,0",
        "Te@linewidth=inf",
        "Te@linealpha=2",
    ):
        with pytest.raises(ValueError, match="Te"):
            plotitems.read_series_style(item)
    for scale in ("-1", "0", "nan", "inf"):
        with pytest.raises(SystemExit):
            at.misc.parse_cli_args(plotestimators.addargs, None, None, ["Te", f"-linewidthscale={scale}"])


def test_series_style_applies_to_its_series(
    tmp_path: Path, get_plotestimators_figure: Callable[[Sequence[str], Path], mplfig.Figure]
) -> None:
    """The style of a plot item changes its own series alone, and -linewidthscale multiplies each width.

    A label from the user needs a legend, also in a subplot of one variable, which shows its name on the y axis.
    """
    tokens = [
        "Te@color=#00ff00,linewidth=3,label=Electrons",
        str(modelpath_classic_3d),
        "-timestep",
        "10",
        "-linewidthscale",
        "2",
        "-plot",
        "populations",
        "Fe II",
        "Fe III@color=#d55e00,linestyle=dotted",
    ]
    fig = get_plotestimators_figure(tokens, tmp_path / "estimators.pdf")
    linesbyname = [
        {plotestimators.get_gid_series_name(str(line.get_gid())): line for line in axis.get_lines()}
        for axis in fig.axes
    ]
    templine = linesbyname[0]["Te"]
    assert templine.get_color() == "#00ff00"
    assert templine.get_linewidth() == pytest.approx(6.0)
    legend = fig.axes[0].get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == ["Electrons"]

    defaultion, styledion = linesbyname[1]["Fe II"], linesbyname[1]["Fe III"]
    assert styledion.get_color() == "#d55e00"
    assert styledion.get_linestyle() == ":"
    assert defaultion.get_color() != "#d55e00"
    # plotestimators draws Fe II with a width of 1.5 points
    assert defaultion.get_linewidth() == pytest.approx(3.0)


def test_colorbyion_keeps_the_element_colours_of_several_elements(
    tmp_path: Path, get_plotestimators_figure: Callable[[Sequence[str], Path], mplfig.Figure]
) -> None:
    """A subplot of more than one element keeps the colours of the elements with --colorbyion.

    --colorbyion takes the colour of an ion from its stage, thus Fe II and Co II had the same colour.
    """
    tokens = [str(modelpath_classic_3d), "-timestep", "10", "--colorbyion", "-xbins", "5"]
    plotlists = (["-plot", "populations", "Fe II", "Fe III", "Co II"], ["-plot", "populations", "Fe II", "Fe III"])
    severalelements, oneelement = (
        {
            plotestimators.get_gid_series_name(str(line.get_gid())): line.get_color()
            for line in get_plotestimators_figure([*tokens, *plotlist], tmp_path / f"{index}.pdf").axes[0].get_lines()
        }
        for index, plotlist in enumerate(plotlists)
    )
    assert severalelements["Fe II"] == severalelements["Fe III"] != severalelements["Co II"]
    assert oneelement["Fe II"] != oneelement["Fe III"]


def test_svg_ids_of_the_lines_are_different(
    tmp_path: Path, get_plotestimators_figure: Callable[[Sequence[str], Path], mplfig.Figure]
) -> None:
    """Each line of an SVG file has a different id with no space, and the gid of a line still gives its series.

    The gid of a line was the name of its series. Te in two subplots, the points of a series, and Fe II gave ids
    that SVG does not permit.
    """
    tokens = [str(modelpath_classic_3d), "-timestep", "10", "--markers"]
    plotlists = ["-plot", "Te", "-plot", "Te", "-plot", "populations", "Fe II", "Fe III"]
    fig = get_plotestimators_figure([*tokens, *plotlists], tmp_path / "estimators.pdf")
    svgfile = tmp_path / "estimators.svg"
    fig.savefig(svgfile)
    ids = re.findall(r'\bid="([^"]*)"', svgfile.read_text(encoding="utf-8"))
    assert len(ids) == len(set(ids))
    assert not [svgid for svgid in ids if " " in svgid]
    seriesnames = [
        [plotestimators.get_gid_series_name(gid) for line in axis.get_lines() if isinstance(gid := line.get_gid(), str)]
        for axis in fig.axes
    ]
    assert seriesnames == [["Te", "Te"], ["Te", "Te"], ["Fe II", "Fe II", "Fe III", "Fe III"]]


def test_projection_is_the_mean_of_each_line_of_cells() -> None:
    """A pixel of -projection z is the weighted mean over the cells of its line along z, with volume x time as weight.

    A plane of -slice gives one cell for each pixel, and a projection reads every cell of the line.
    """
    panels = [plotestimators.ImagePanel(pl.col("Te"), plotestimators.PanelStyle("Te", None, None, None))]
    vmax_cmps = 1.0e9
    modelmeta = {"dimensions": 3, "ncoordgridx": 2, "ncoordgridy": 2, "ncoordgridz": 2, "vmax_cmps": vmax_cmps}
    # the line at x layer 0 and y layer 1 holds two cells, and the line at x layer 1 and y layer 0 holds one
    estimators = pl.LazyFrame({
        "timestep": [5, 5, 5],
        "modelgridindex": [0, 1, 2],
        "vel_x_mid": [-0.5e9, -0.5e9, 0.5e9],
        "vel_y_mid": [0.5e9, 0.5e9, -0.5e9],
        "vel_z_mid": [-0.5e9, 0.5e9, 0.5e9],
        "deltavol_deltat": [1.0, 3.0, 1.0],
        "Te": [1000.0, 5000.0, 7000.0],
    })
    (grid,), plotaxes = plotestimators.get_image_values(estimators, panels, modelmeta, "z", [5])
    assert plotaxes == ("x", "y")
    # the grid holds [y layer][x layer]
    assert np.isclose(grid[1, 0], (1000.0 * 1.0 + 5000.0 * 3.0) / 4.0, rtol=1e-12)
    assert np.isclose(grid[0, 1], 7000.0, rtol=1e-12)
    assert np.isnan(grid[0, 0])


def test_image_of_a_spherical_model_takes_the_cells_inside_the_x_range() -> None:
    """A model with spherical edges keeps each cell with a point of the image inside --xmin, before an aggregation.

    The image of such a model applied no x range before an aggregation, thus the mean took the hidden cells.
    """
    modelmeta: dict[str, t.Any] = {
        "coordinates": "spherical3d",
        "dimensions": 3,
        "vel_r_edges_kmps": [0.0, 1.0e4, 2.0e4],
        "costheta_edges": [-1.0, -0.4, 0.5, 1.0],
        "phi_edges_radians": [0.0, 1.5, 3.0, 4.5, 2.0 * math.pi],
        "vmax_cmps": 2.0e9,
        "npts_model": 24,
    }
    args = argparse.Namespace(x="velocity", xmin=1.5e4, xmax=None, sliceaxis=None, slicevelocity_cmps=0.0)
    selection = plotestimators.get_image_xrange_selection(args, modelmeta)
    assert selection is not None
    # a point at a cylindrical radius of 15000 km/s or more is in the outer shell. The index of a cell is
    # i_r + 2 * (i_costheta + 3 * i_phi), thus the outer shell holds the odd indices
    selected = pl.DataFrame({"modelgridindex": list(range(24))}).filter(selection)["modelgridindex"].to_list()
    assert selected == list(range(1, 24, 2))

    # the axis shows a part of the column of points from 9900 to 10000 km/s. Near z = 0, the points of that column
    # are in the inner shell and the polar cell 1, which give the ring index 2. The image took only the columns with
    # a centre inside the x range
    args.xmin = 9980.0
    selection = plotestimators.get_image_xrange_selection(args, modelmeta)
    assert selection is not None
    selected = pl.DataFrame({"modelgridindex": list(range(24))}).filter(selection)["modelgridindex"].to_list()
    assert selected == [cellindex for cellindex in range(24) if cellindex % 6 in {1, 2, 3, 5}]


def test_image_of_a_spherical_model_gives_each_point_the_value_of_its_cell(tmp_path: Path) -> None:
    """An image of a spherical3d model is a grid of points, and each point takes the value of the cell that holds it.

    A model with spherical edges has no cell with straight edges on the axes of an image. The cells at +x, -y, and +z
    give the orientation of each image. The image with no slice is the mean over phi of each ring of r and cos(theta).
    """
    vmax_cmps = 2.0e9
    modelmeta: dict[str, t.Any] = {
        "coordinates": "spherical3d",
        "dimensions": 3,
        "t_model_init_days": 1.0,
        "vel_r_edges_kmps": [0.0, 1.0e4, 2.0e4],
        "costheta_edges": [-1.0, -0.4, 0.5, 1.0],
        "phi_edges_radians": [0.0, 1.5, 3.0, 4.5, 2.0 * math.pi],
        "vmax_cmps": vmax_cmps,
        "npts_model": 24,
    }
    panels = [plotestimators.ImagePanel(pl.col("Te"), plotestimators.PanelStyle("Te", None, None, None))]
    cellweights = [1.0 + cellindex % 5 for cellindex in range(24)]
    estimators = pl.LazyFrame({
        "timestep": [5] * 24,
        "modelgridindex": list(range(24)),
        "deltavol_deltat": cellweights,
        "Te": [1000.0 + cellindex for cellindex in range(24)],
    })

    def get_point_index(velocity_cmps: float, pointcount: int, lowest_cmps: float = -vmax_cmps) -> int:
        return int((velocity_cmps - lowest_cmps) / ((vmax_cmps - lowest_cmps) / pointcount))

    # the index of a cell is i_r + 2 * (i_costheta + 3 * i_phi), and each of these points is in the outer shell
    # (i_r = 1)
    (gridxy,), plotaxes = plotestimators.get_image_values(estimators, panels, modelmeta, "z", [5], 0.0)
    assert plotaxes == ("x", "y")
    assert gridxy.shape == (400, 400)
    # the grid holds [second axis][first axis]. The plane z = 0 is in the polar cell 1
    # +x with a small positive y: phi is above 0, thus the azimuthal cell is 0
    assert np.isclose(
        gridxy[get_point_index(1.0e7, 400), get_point_index(1.5e9, 400)], 1000.0 + 1 + 2 * (1 + 3 * 0), rtol=1e-12
    )
    # -y with a small positive x: phi is above 3 pi / 2, thus the azimuthal cell is 3
    assert np.isclose(
        gridxy[get_point_index(-1.5e9, 400), get_point_index(1.0e7, 400)], 1000.0 + 1 + 2 * (1 + 3 * 3), rtol=1e-12
    )
    # a corner of the image is outside the sphere
    assert np.isnan(gridxy[0, 0])

    (gridyz,), plotaxes = plotestimators.get_image_values(estimators, panels, modelmeta, "x", [5], 0.0)
    assert plotaxes == ("y", "z")
    # +z with a small positive y: the polar cell is 2, and phi = pi / 2 is in the azimuthal cell 1
    assert np.isclose(
        gridyz[get_point_index(1.5e9, 400), get_point_index(1.0e7, 400)], 1000.0 + 1 + 2 * (2 + 3 * 1), rtol=1e-12
    )
    # -y with a small positive z: the polar cell is 1, and phi = 3 pi / 2 is in the azimuthal cell 3
    assert np.isclose(
        gridyz[get_point_index(1.0e7, 400), get_point_index(-1.5e9, 400)], 1000.0 + 1 + 2 * (1 + 3 * 3), rtol=1e-12
    )

    (gridrz,), plotaxes = plotestimators.get_image_values(estimators, panels, modelmeta, None, [5])
    assert plotaxes == ("rcyl", "z")
    assert gridrz.shape == (400, 200)
    # the ring of the outer shell at the lowest values of cos(theta) (-z is the polar cell 0) holds four cells in phi
    ringcells = [1 + 2 * (0 + 3 * index_phi) for index_phi in range(4)]
    ringmean = sum((1000.0 + cellindex) * cellweights[cellindex] for cellindex in ringcells) / sum(
        cellweights[cellindex] for cellindex in ringcells
    )
    assert np.isclose(gridrz[get_point_index(-1.5e9, 400), get_point_index(1.0e7, 200, 0.0)], ringmean, rtol=1e-12)

    # --slice selects the cells of the same points, thus each point of the image finds the estimators of its cell
    dfmodel = pl.DataFrame({"inputcellid": pl.int_range(24, eager=True, dtype=pl.Int32), "rho": 1.0e-12})
    at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta=dict(modelmeta))
    planecells = at.estimators.get_cells_of_slice(tmp_path, [("z", 0.0, "z = 0")])
    assert planecells == sorted(index_r + 2 * (1 + 3 * index_phi) for index_r in range(2) for index_phi in range(4))


def test_slice_of_a_spherical_model_on_cell_edges_takes_the_cells_on_the_positive_side(tmp_path: Path) -> None:
    """A slice plane on a cell edge gives the cells on its positive side, in both halves of the image.

    Each point of the image lies on the plane, and a cell holds its lower edge. Thus on x = 0, the half with y > 0
    showed the cells at -x. The half with y < 0 showed the cells at +x. On z = 0, the image showed the cells below
    the plane.
    """
    vmax_cmps = 2.0e9
    modelmeta: dict[str, t.Any] = {
        "coordinates": "spherical3d",
        "dimensions": 3,
        "t_model_init_days": 1.0,
        "vel_r_edges_kmps": [0.0, 1.0e4, 2.0e4],
        "costheta_edges": [-1.0, 0.0, 1.0],
        "phi_edges_radians": np.linspace(0.0, 2.0 * math.pi, 5).tolist(),
        "vmax_cmps": vmax_cmps,
        "npts_model": 16,
    }
    panels = [plotestimators.ImagePanel(pl.col("Te"), plotestimators.PanelStyle("Te", None, None, None))]
    estimators = pl.LazyFrame({
        "timestep": [5] * 16,
        "modelgridindex": list(range(16)),
        "deltavol_deltat": [1.0] * 16,
        "Te": [1000.0 + cellindex for cellindex in range(16)],
    })

    def get_te_of_cell(index_costheta: int, index_phi: int) -> float:
        # each of the points below is in the outer shell (index_r = 1)
        return 1000.0 + 1 + 2 * (index_costheta + 2 * index_phi)

    def get_point_index(velocity_cmps: float) -> int:
        return int((velocity_cmps + vmax_cmps) / (2.0 * vmax_cmps / 400))

    # on x = 0, the +x side is phi in [0, pi / 2) for y > 0 and phi in [3 pi / 2, 2 pi) for y < 0
    (gridyz,), _ = plotestimators.get_image_values(estimators, panels, modelmeta, "x", [5], 0.0)
    for y_cmps, index_phi in ((1.5e9, 0), (-1.5e9, 3)):
        te = gridyz[get_point_index(1.0e7), get_point_index(y_cmps)]
        assert np.isclose(te, get_te_of_cell(1, index_phi), rtol=1e-12, atol=0.0), y_cmps
    # on z = 0, the +z side is the polar cell 1
    (gridxy,), _ = plotestimators.get_image_values(estimators, panels, modelmeta, "z", [5], 0.0)
    assert np.isclose(
        gridxy[get_point_index(1.0e7), get_point_index(1.5e9)], get_te_of_cell(1, 0), rtol=1e-12, atol=0.0
    )

    # --slice reads the cells of the same points
    dfmodel = pl.DataFrame({"inputcellid": pl.int_range(16, eager=True, dtype=pl.Int32), "rho": 1.0e-12})
    at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta=dict(modelmeta))
    planecells = at.estimators.get_cells_of_slice(tmp_path, [("x", 0.0, "x = 0")])
    assert {(cellindex // 2) // 2 for cellindex in planecells} == {0, 3}


def test_image_of_a_mass_fraction_takes_the_mass_weight_of_the_line_plot() -> None:
    """A pixel of a mass fraction, Ye, or init_q [erg/g] is a mean with the cell masses as weights, as the line gives.

    The pixel took the volume alone, thus an image and a line of the same cells gave different means. init_q took the
    volume in the line and in the image.
    """
    estimators = pl.LazyFrame({
        "deltavol_deltat": [1.0, 1.0],
        "rho": [1.0, 9.0],
        "init_X_Fe": [0.1, 0.5],
        "init_q": [1.0e17, 5.0e17],
        "Te": [1000.0, 3000.0],
    })
    columns = estimators.collect_schema().names()
    panels = plotestimators.get_image_panels([["init_X_Fe", "init_q", "Te"]], columns, "absolute")
    massfraction, energyrelease, temperature = (
        estimators.select(plotestimators.get_panel_means(panels)).collect().row(0)
    )
    assert massfraction == pytest.approx((0.1 * 1.0 + 0.5 * 9.0) / 10.0)
    assert energyrelease == pytest.approx((1.0e17 * 1.0 + 5.0e17 * 9.0) / 10.0)
    assert temperature == pytest.approx(2000.0)


def test_time_axis_takes_no_automatic_bins() -> None:
    """A plot against time gives one point for each timestep, and the mean of the cells of the timestep gives its value.

    A model with more cells than timesteps took automatic bins, and the first bin then merged the early timesteps.
    """
    ncells = 4
    tmids = (1.0, 2.0, 50.0)
    estimators = pl.LazyFrame({
        "timestep": [timestep for timestep in range(len(tmids)) for _ in range(ncells)],
        "modelgridindex": [cell for _ in tmids for cell in range(ncells)],
        "tmid_days": [tmid for tmid in tmids for _ in range(ncells)],
    })
    args = argparse.Namespace(
        xmin=None, xmax=None, xbins=None, markers=False, colorbyion=False, modelgridindex=None, histogram=False
    )
    xlist, _, timesteps, dfplot, _, _ = plotestimators.get_xlist("time", estimators, None, args)
    assert args.xbins is None
    assert xlist == list(tmids)
    assert timesteps == [0, 1, 2]
    assert dfplot.select((pl.col("xvalue_binned") == pl.col("xvalue")).all()).collect().item()

    # a snapshot of many cells at one velocity still takes the automatic bins
    snapshotargs = argparse.Namespace(**(vars(args) | {"xbins": None}))
    plotestimators.get_xlist("modelgridindex", estimators.with_columns(modelgridindex=pl.lit(0)), None, snapshotargs)
    assert snapshotargs.xbins == 25


@pytest.fixture
def model_through_timestep_10(
    tmp_path: Path, celltexts: list[str], copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> Path:
    copy_model_inputs(modelpath, tmp_path, [])
    (tmp_path / "estimators_0000.out").write_text(
        "".join(celltext for celltext in celltexts if int(celltext.split()[1]) <= 10), encoding="utf-8"
    )
    return tmp_path


def test_multiplot_leaves_out_a_timestep_with_no_estimators(
    model_through_timestep_10: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run that stopped early has no estimators for its last timesteps, and the other frames still give a product.

    The first frame with no row stopped the command, thus --multiplot and --makegif wrote no frame.
    """
    outputfolder = model_through_timestep_10 / "plots"
    outputfolder.mkdir()

    at.estimators.plot(
        argsraw=[],
        modelpath=model_through_timestep_10,
        outputfile=outputfolder,
        plotlist=[["Te"]],
        timestep="9-12",
        multiplot=True,
    )

    (outputfile,) = outputfolder.glob("*.pdf")
    assert "ts009" in outputfile.name
    assert "ts010" in outputfile.name
    assert "no row for 2 of the 4 timesteps, from 11 to 12" in capsys.readouterr().err

    # the name of the gif gave the requested timesteps 9 to 12
    at.estimators.plot(
        argsraw=[],
        modelpath=model_through_timestep_10,
        outputfile=outputfolder,
        plotlist=[["Te"]],
        timestep="9-12",
        makegif=True,
    )
    assert [path.name for path in outputfolder.glob("*.gif")] == ["plotestimators_evolution_ts009-ts010.gif"]

    # one timestep with estimators also gives a gif. --makegif wrote only the PNG file of that frame
    at.estimators.plot(
        argsraw=[],
        modelpath=model_through_timestep_10,
        outputfile=outputfolder,
        plotlist=[["Te"]],
        timestep="10-12",
        makegif=True,
    )
    assert (outputfolder / "plotestimators_evolution_ts010-ts010.gif").is_file()


def test_image_of_a_run_that_stopped_early_names_the_timesteps_with_estimators(
    model_through_timestep_10: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An image of a run that stopped early names the timesteps that hold estimators, and it makes no empty frame.

    The title and the file name of the image named the requested timesteps, and --multiplot drew an empty frame for each
    timestep with no estimators.
    """
    for multiplot in (False, True):
        outputfolder = model_through_timestep_10 / f"plots_multiplot{multiplot}"
        outputfolder.mkdir()
        at.estimators.plot(
            argsraw=[],
            modelpath=model_through_timestep_10,
            outputfile=outputfolder,
            plotlist=[["Te"]],
            timestep="9-12",
            dimensionreduce=2,
            multiplot=multiplot,
        )

        outputnames = sorted(path.name for path in outputfolder.glob("*.pdf"))
        assert outputnames
        assert all("ts011" not in name and "ts012" not in name for name in outputnames), outputnames
        assert "no row for 2 of the 4 timesteps, from 11 to 12" in capsys.readouterr().err


def test_classic_atomic_composition_takes_a_log_with_an_empty_line(tmp_path: Path) -> None:
    """A log can hold an empty line, e.g. where a scheduler cut it. The read of the log stopped with IndexError."""
    from artistools.atomic import get_ionstages_from_outputfile

    expected = get_ionstages_from_outputfile(CLASSIC1DPATH)
    assert expected
    loglines = (CLASSIC1DPATH / "output_0-0.txt").read_text(encoding="utf-8").splitlines(keepends=True)
    firstinputline = next(index for index, line in enumerate(loglines) if line.startswith("[input.c]"))
    (tmp_path / "output_0-0.txt").write_text(
        "".join(["\n", *loglines[: firstinputline + 1], "   \n", *loglines[firstinputline + 1 :]]), encoding="utf-8"
    )

    assert get_ionstages_from_outputfile(tmp_path) == expected


def test_image_takes_the_label_font_size_and_the_x_range(tmp_path: Path) -> None:
    """A colour image applies -labelfontsize to its ticks and labels, and -xmin and -xmax to its axis of v/c."""
    (panelaxis, *_), *_ = get_image_panel_calls(
        {"plotlist": [["Te"]], "slice": "xy", "labelfontsize": 7, "xmin": -15000, "xmax": 15000}, tmp_path
    )
    assert panelaxis.xaxis.label.get_fontsize() == 7
    assert panelaxis.yaxis.label.get_fontsize() == 7
    assert all(ticklabel.get_fontsize() == 7 for ticklabel in panelaxis.get_xticklabels())
    xlimit_on_c = 15000 * at.constants.km_to_cm / at.constants.C_cm_per_s
    assert np.allclose(panelaxis.get_xlim(), (-xlimit_on_c, xlimit_on_c))


def test_image_with_hidexlabel_has_no_x_label(tmp_path: Path) -> None:
    (panelaxis, *_), *_ = get_image_panel_calls({"plotlist": [["Te"]], "slice": "xy", "hidexlabel": True}, tmp_path)
    assert not panelaxis.get_xlabel()
    assert panelaxis.get_ylabel()


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_x_values_with_no_finite_value_are_left_out(
    mockplot: mock.MagicMock, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A null x value, e.g. of tmid_days_prevtimestep at the first timestep, has no place on the axis.

    The list of x values kept the null, and its minimum gave a TypeError.
    """
    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath,
        outputfile=tmp_path,
        plotlist=[["Te"]],
        x="tmid_days_prevtimestep",
        timestep="0-20",
    )

    xvalues = np.asarray(mockplot.call_args_list[0].args[1], dtype=float)
    assert xvalues.size > 0
    assert np.isfinite(xvalues).all()
    assert "have no finite value of tmid_days_prevtimestep" in capsys.readouterr().err


def test_multiplot_gives_snapshots_of_all_the_timesteps() -> None:
    """--multiplot gives one snapshot for each timestep, and a plot against time is one plot.

    --multiplot with no time made one plot against time, and its title and its file name gave the first timestep alone.
    """
    from artistools.estimators.plotestimators import set_x_and_timesteps

    args = parse_estimator_args(["Te", str(modelpath), "--multiplot"])
    timestepmin, timestepmax = set_x_and_timesteps(args, modelpath)
    assert args.x == "velocity"
    assert (timestepmin, timestepmax) == (0, len(at.get_timestep_times(modelpath)) - 1)

    for flag in ("--multiplot", "--makegif"):
        args = parse_estimator_args(["Te", str(modelpath), flag, "-x", "time"])
        with pytest.raises(SystemExit):
            set_x_and_timesteps(args, modelpath)


def test_snapshot_of_a_model_of_one_cell_has_the_name_of_a_snapshot(tmp_path: Path) -> None:
    """A snapshot over a time range of the one cell of a model gets the name of a snapshot and not of a cell."""
    at.estimators.plot(
        argsraw=[], modelpath=modelpath, outputfile=tmp_path, plotlist=[["Te"]], x="velocity", timestep="50-52"
    )

    (outputfile,) = tmp_path.glob("*.pdf")
    assert outputfile.name.startswith("plotestimators_ts050-ts052_")


def get_bin_value(seriestype: str, poptype: str, columns: dict[str, list[float]], ion: str = "Fe II") -> float:
    """Return the value of the one x bin of an ion series over two cells with equal volumes."""
    from artistools.estimators.plotestimators import get_line_points
    from artistools.estimators.plotestimators import get_multi_ion_series_plans

    estimators = pl.LazyFrame({
        "timestep": [0, 0],
        "modelgridindex": [0, 1],
        "deltavol_deltat": [1.0, 1.0],
        "tmid_days": [1.0, 1.0],
        "xvalue": [0.5, 0.5],
        "xvalue_binned": [0.5, 0.5],
        **columns,
    })
    args = argparse.Namespace(classicartis=True, colorbyion=False)
    (plan,) = get_multi_ion_series_plans({}, seriestype, [ion], estimators, estimators, modelpath, poptype, args)
    return float(get_line_points(plan.dfseries, args).collect()["yvalue_binned"].item())


def test_ion_fraction_of_a_bin_is_the_ratio_of_its_totals() -> None:
    """The fraction of an element in a bin is the ratio of the number of the ion to the number of the element.

    The mean of the fraction of each cell took the volume as the weight. A tenuous cell of a high fraction then
    gave the bin a fraction that was not the ratio of the totals, and that disagreed with averageionisation.
    """
    columns = {"nnion_Fe_II": [1.0, 1.0], "nnelement_Fe": [1.0, 1000.0], "nntot": [1.0, 1000.0]}
    assert np.isclose(get_bin_value("populations", "elpop", columns), 2.0 / 1001.0, rtol=1e-9)
    assert np.isclose(get_bin_value("populations", "totalpop", columns), 2.0 / 1001.0, rtol=1e-9)
    # a number density is the number in the bin for each unit of volume
    assert np.isclose(get_bin_value("populations", "absolute", columns), 1.0, rtol=1e-9)

    panels = at.estimators.plotestimators.get_image_panels(
        [[["populations", ["Fe II"]]]], [*columns, "deltavol_deltat"], "elpop"
    )
    weightexpr = panels[0].weightexpr
    assert weightexpr is not None
    assert weightexpr.meta.root_names() == ["nnelement_Fe"]


def test_rate_of_an_ion_leaves_out_a_cell_with_none_of_the_element() -> None:
    """The reader gives 0 for the rate of an ion in a cell with none of the element, and that cell has no rate.

    The mean took the volume as the weight, thus such a cell halved the rate of the bin. A rate for each unit of
    volume, e.g. cooling_coll_Fe_II, is 0 in such a cell, and it keeps the volume as the weight.
    """
    columns = {
        "nnion_Fe_II": [1.0, 0.0],
        "nnelement_Fe": [2.0, 0.0],
        "gamma_NT_Fe_II": [2.0e-6, 0.0],
        "cooling_coll_Fe_II": [2.0e-9, 0.0],
    }
    assert np.isclose(get_bin_value("gamma_NT", "absolute", columns), 2.0e-6, rtol=1e-9, atol=0.0)
    assert np.isclose(get_bin_value("cooling_coll", "absolute", columns), 1.0e-9, rtol=1e-9, atol=0.0)

    estimators = pl.LazyFrame({**columns, "deltavol_deltat": 1.0, "xvalue_binned": 0.5})
    names = ["gamma_NT_Fe_II", "cooling_coll_Fe_II"]
    panels = plotestimators.get_image_panels([names], estimators.collect_schema().names(), "absolute")
    means = estimators.select(plotestimators.get_panel_means(panels)).collect().row(0)
    assert np.allclose(means, [2.0e-6, 1.0e-9], rtol=1e-9, atol=0.0)
    for name, mean in zip(names, means, strict=True):
        (plan,) = plotestimators.get_series_plans({}, name, showlegend=False, estimators=estimators)
        line = plotestimators.get_line_points(plan.dfseries, argparse.Namespace()).collect()
        assert np.isclose(line["yvalue_binned"].item(), mean, rtol=1e-9, atol=0.0)


def test_product_of_an_ion_rate_and_a_density_takes_the_volume_in_each_order() -> None:
    """The product of an ion rate and an ion density is a rate for each unit of volume, thus its weight is the volume.

    The first column gave the weight. Thus gamma_NT_Fe_II * nnion_Fe_II counted the density two times, and the other
    order of the factors gave a different mean. The product of a rate coefficient and nne is still a rate for each ion.
    """
    estimators = pl.LazyFrame({
        "nnion_Fe_II": [1.0e6, 1.0e4],
        "nne": [2.0e6, 1.0e6],
        "gamma_NT_Fe_II": [1.0e-5, 3.0e-5],
        "deltavol_deltat": 1.0,
        "xvalue_binned": 0.5,
    })
    schema = estimators.collect_schema()
    volumemean = (10.0 + 0.3) / 2
    ionmean = (20.0 * 1.0e6 + 30.0 * 1.0e4) / 1.01e6
    items: list[tuple[str | pl.Expr, float]] = [
        ("=gamma_NT_Fe_II * nnion_Fe_II", volumemean),
        ("=nnion_Fe_II * gamma_NT_Fe_II", volumemean),
        (pl.col("gamma_NT_Fe_II") * pl.col("nnion_Fe_II"), volumemean),
        ("=gamma_NT_Fe_II * nne", ionmean),
    ]
    for item, expected in items:
        (colexpr,) = plotitems.normalise_plotitems([item], schema)
        (plan,) = plotestimators.get_series_plans({}, colexpr, showlegend=False, estimators=estimators)
        line = plotestimators.get_line_points(plan.dfseries, argparse.Namespace()).collect()
        panels = plotestimators.get_image_panels([[colexpr]], schema, "absolute")
        pixel = estimators.select(plotestimators.get_panel_means(panels)).collect()
        assert np.allclose([line["yvalue_binned"].item(), pixel.item()], expected, rtol=1e-9, atol=0.0), str(item)


def test_number_density_and_mass_fraction_of_an_ion_series_take_the_volume_and_the_mass() -> None:
    """A number density takes the volume as the weight, and a mass fraction takes the mass.

    The mean of nnion, nnelement, nniso, and init_X took the number of the ion or the nuclei as the weight. Thus the
    dense cell counted three times here.
    """
    columns = {
        "rho": [3.0, 1.0],
        "nnion_Fe_II": [1.0, 3.0],
        "nnelement_Fe": [1.0, 3.0],
        "nniso_Ni56": [1.0, 3.0],
        "init_X_Fe": [0.2, 0.6],
    }
    for seriestype, ion in (("nnion", "Fe II"), ("nnelement", "Fe"), ("nniso", "Ni56")):
        assert np.isclose(get_bin_value(seriestype, "absolute", columns, ion=ion), 2.0, rtol=1e-9, atol=0.0)
    assert np.isclose(get_bin_value("init_X", "absolute", columns, ion="Fe"), 0.3, rtol=1e-9, atol=0.0)


def test_exportmassfractions_leaves_out_an_empty_cell(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A cell with no matter has no estimators. The export stopped with a KeyError and left an empty file."""
    outfile = tmp_path / "massfracs.txt"
    with pytest.raises(ValueError, match="hold no row for the cell 13 at timestep 12"):
        at.estimators.exportmassfractions.main(
            argsraw=[], modelpath=modelpath_classic_3d, timestep="12", modelgridindex="13", outputpath=outfile
        )
    assert not outfile.exists()

    at.estimators.exportmassfractions.main(
        argsraw=[], modelpath=modelpath_classic_3d, timestep="12", modelgridindex="13-14", outputpath=outfile
    )
    assert "cell 13 at timestep 12, thus the file leaves them out" in capsys.readouterr().err
    lines = outfile.read_text(encoding="utf-8").splitlines()
    assert lines[0].endswith("d shell 14")
    assert np.isclose(sum(float(line.split()[2]) for line in lines[1:]), 1.0)


def test_a_model_with_no_estimators_gives_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """A model with no estimator files has no column Te, and the plot read Te as tellurium and drew an empty subplot.

    exportmassfractions stopped on an assert with no message, and --classicartis on such a folder did the same.
    """
    copy_model_inputs(modelpath, tmp_path, [])

    with pytest.raises(SystemExit):
        at.estimators.plot(
            argsraw=[], modelpath=tmp_path, outputfile=tmp_path, plotlist=[["Te"]], timestep="5", x="velocity"
        )
    assert "'Te' is an estimator variable" in capsys.readouterr().err

    with pytest.raises(ValueError, match="give no element number density"):
        at.estimators.exportmassfractions.main(
            argsraw=[], modelpath=tmp_path, timestep="5", outputpath=tmp_path / "massfracs.txt"
        )

    with pytest.raises(FileNotFoundError, match=r"no estimators_\?\?\?\?\.out file"):
        at.estimators.scan_estimators(tmp_path, classicartis=True)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"plotlist": [[["averageexcitation", ["Fe"]]]], "timedays": 300}, "names an element"),
        (
            {
                "modelpath": modelpath_classic_3d,
                "plotlist": [[["levelpopulation_dn_on_dvel", ["Fe II 0"]]]],
                "timestep": "5",
                "x": "velocity",
            },
            "only a 1D model has shells",
        ),
        ({"modelpath": modelpath_classic_3d, "plotlist": [["Te"]], "x": "time", "modelgridindex": "0"}, "no row"),
    ],
)
def test_a_selection_that_cannot_give_a_plot_stops_with_a_message(
    kwargs: dict[str, t.Any], expected: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each of these selections gave a traceback, or no plot with a status of success."""
    plotkwargs: dict[str, t.Any] = {"modelpath": modelpath} | kwargs
    with pytest.raises(SystemExit) as excinfo:
        at.estimators.plot(None, [], outputfile=tmp_path, **plotkwargs)

    assert excinfo.value.code == 1
    assert expected in capsys.readouterr().err
    assert not list(tmp_path.glob("*.pdf"))


def test_cell_selection_of_a_reader_raises_an_error_that_a_script_can_catch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """get_cells_along_axis raised SystemExit, which a notebook cannot catch.

    The reader now raises ValueError with the help text as a note. The command line prints that note on the help line,
    as exit_with_error did.
    """
    import argparse

    import artistools.__main__

    args = argparse.Namespace(readonlymgi="alongaxis")
    with pytest.raises(
        ValueError, match="-readonlymgi alongaxis needs a model with 3D Cartesian coordinates"
    ) as excinfo:
        at.estimators.core.get_cells_along_axis(CLASSIC1DPATH, args)
    assert at.misc.get_help_notes(excinfo.value) == ["Remove --readonlymgi to plot every cell against the velocity"]

    with pytest.raises(SystemExit) as exitinfo:
        artistools.__main__.main(
            argsraw=[
                "plotestimators",
                "rho",
                "-t",
                "5",
                "--readonlymgi",
                "alongaxis",
                "-o",
                str(tmp_path),
                str(CLASSIC1DPATH),
            ]
        )
    assert exitinfo.value.code == 1
    errorlines = capsys.readouterr().err.splitlines()
    assert any(line.startswith("error: --readonlymgi alongaxis needs a model with 3D Cartesian") for line in errorlines)
    assert "help: Remove --readonlymgi to plot every cell against the velocity" in errorlines
    assert not list(tmp_path.glob("*.pdf"))


def test_classic_ion_names_take_the_ion_stage_of_the_log(tmp_path: Path) -> None:
    """The log gives the ion stage of each ion. Co with ions from Co II took the names Co I, Co II, and Co III."""
    from artistools.atomic import get_ionstages_from_outputfile
    from artistools.estimators.estimators_classic import parse_ion_row_classic

    (tmp_path / "output_0-0.txt").write_text(
        "[input.c]   element Z = 26\n"
        "[input.c]     ion 1 with 10 levels (10 ionising)\n"
        "[input.c]   element Z = 27\n"
        "[input.c]     ion 2 with 10 levels (10 ionising)\n"
        "[input.c]     ion 3 with 1 levels (0 ionising)\n",
        encoding="utf-8",
    )
    composition = get_ionstages_from_outputfile(tmp_path)
    assert composition == {26: [1], 27: [2, 3]}

    outdict: dict[str, t.Any] = {}
    parse_ion_row_classic(["0", "1", "2", "3", "4", "5", "10.0", "20.0", "40.0"], outdict, composition)
    assert {key for key in outdict if key.startswith("nnion_")} == {"nnion_Fe_I", "nnion_Co_II", "nnion_Co_III"}
    assert np.isclose(outdict["nnion_Co_II"], 20.0)


def test_classic_restart_repeats_its_first_timestep(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """A restarted job writes its first timestep again, and the row of the earlier job stays.

    The reader refused the repeat as two folders with no offset, although both logs gave their first timestep.
    """
    from artistools.estimators.estimators_classic import read_classic_estimators

    modelpath = build_classic_restart_model(tmp_path, copy_model_inputs, secondfolderfirsttimestep=1)
    (tmp_path / "job0" / "output_0-0.txt").write_text("[debug] update_packets: updating packet 0 for timestep 0\n")

    def get_rows(temperature: str) -> str:
        return "".join(
            " ".join([str(mgi), "5000", temperature, "0.5", "4500", "0", *["0.0"] * 9]) + "\n"
            for _ in range(2)
            for mgi in (0, 1)
        )

    (tmp_path / "job0" / "estimators_0000.out").write_text(get_rows("4000"))
    (tmp_path / "job1" / "estimators_0000.out").write_text(get_rows("9000"))

    estimators = read_classic_estimators(modelpath)
    assert estimators is not None
    # the classic indices 0 and 1 are cells 14 and 15, the first two cells of model.txt with matter
    assert sorted(estimators) == [(timestep, mgi) for timestep in range(3) for mgi in (14, 15)]
    assert np.isclose(estimators[1, 14]["Te"], 4000.0)
    assert np.isclose(estimators[2, 14]["Te"], 9000.0)


def test_classic_restart_after_a_stop_in_the_update_of_the_grid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """A job that stopped during the update of the grid leaves rows of a timestep after the restart point.

    sn3d moves the restart point when the update of the grid ends. Thus the later job writes timesteps 1 and 2 again,
    and the reader stopped with a ValueError for timestep 2. The later job continues from its own packets, thus its
    rows of timestep 2 stay.
    """
    from artistools.estimators.estimators_classic import read_classic_estimators

    modelpath = build_classic_restart_model(tmp_path, copy_model_inputs, secondfolderfirsttimestep=1)
    (tmp_path / "job0" / "output_0-0.txt").write_text("[debug] update_packets: updating packet 0 for timestep 0\n")

    def get_rows(temperature: str, cellsoftimesteps: Sequence[Sequence[int]]) -> str:
        return "".join(
            " ".join([str(mgi), "5000", temperature, "0.5", "4500", "0", *["0.0"] * 9]) + "\n"
            for cells in cellsoftimesteps
            for mgi in cells
        )

    # the earlier job wrote timesteps 0 and 1, and then the row of the first cell of timestep 2
    (tmp_path / "job0" / "estimators_0000.out").write_text(get_rows("4000", [(0, 1), (0, 1), (0,)]))
    (tmp_path / "job1" / "estimators_0000.out").write_text(get_rows("9000", [(0, 1), (0, 1), (0, 1)]))

    estimators = read_classic_estimators(modelpath)
    assert estimators is not None
    # the classic indices 0 and 1 are cells 14 and 15, the first two cells of model.txt with matter
    assert sorted(estimators) == [(timestep, mgi) for timestep in range(4) for mgi in (14, 15)]
    assert np.isclose(estimators[1, 14]["Te"], 4000.0)
    assert np.isclose(estimators[2, 14]["Te"], 9000.0)
    assert np.isclose(estimators[2, 15]["Te"], 9000.0)
    assert "The reader takes the rows of job1 from timestep 2" in capsys.readouterr().out


@pytest.mark.parametrize(("lasttimestep", "isrefused"), [(2, False), (3, True)])
def test_classic_job_that_does_not_continue_the_earlier_job_is_refused(
    tmp_path: Path, lasttimestep: int, isrefused: bool, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """A stopped job holds at most one timestep after the restart point. The later jobs here start at timestep 1.

    The reader joined the rows of two jobs that do not continue each other. It also refused a second restart from the
    same point, which a job leaves when it stops before it moves the restart point.
    """
    from artistools.estimators.estimators_classic import read_classic_estimators

    model = build_classic_restart_model(tmp_path, copy_model_inputs, secondfolderfirsttimestep=1)
    (model / "job2").mkdir()
    for folder, firsttimestep, last, temperature in (
        ("job0", 0, lasttimestep, "4000"),
        ("job1", 1, 2, "6000"),
        ("job2", 1, 3, "9000"),
    ):
        (model / folder / "output_0-0.txt").write_text(
            f"[debug] update_packets: updating packet 0 for timestep {firsttimestep}\n"
        )
        rows = [" ".join([str(mgi), "5000", temperature, "0.5", "4500", "0", *["0.0"] * 9]) for mgi in (0, 1)]
        (model / folder / "estimators_0000.out").write_text(
            "".join(f"{row}\n" for _ in range(firsttimestep, last + 1) for row in rows)
        )

    if isrefused:
        with pytest.raises(ValueError, match="does not continue the earlier job"):
            read_classic_estimators(model)
        return
    estimators = read_classic_estimators(model)
    assert estimators is not None
    # the classic index 0 is cell 14, the first cell of model.txt with matter
    temperatures = [estimators[timestep, 14]["Te"] for timestep in range(4)]
    assert temperatures == pytest.approx([4000.0, 4000.0, 9000.0, 9000.0])


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_estimator_print_data_gives_the_drawn_values(
    mockplot: mock.MagicMock,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    read_data_file: Callable[[Path | io.StringIO], pl.DataFrame],
) -> None:
    """--print_data must give the values of the drawn line, thus a script gets the plot as numbers."""
    at.estimators.plot(
        argsraw=[], modelpath=modelpath_classic_3d, outputfile=tmp_path, timedays=5, plotlist=[["Te"]], print_data=True
    )
    output = capsys.readouterr().out
    headerstart = output.rindex("\n", 0, output.index(" velocity_kmps ")) + 1
    # an empty line separates the table of the points from the table _summary
    pointstext, summarytext = output[headerstart:].split("\n\n", 1)
    dftable = read_data_file(io.StringIO(pointstext))
    assert summarytext.startswith("timestep timedays series subplot point_count ")

    assert set(dftable["series"]) == {"Te"}
    # the line repeats its first and its last bin out to the edges of the axis, and the table held the inner points
    drawnlines = [
        (np.asarray(call.args[1], dtype=np.float64), np.asarray(call.args[2], dtype=np.float64))
        for call in mockplot.call_args_list
    ]
    assert any(
        len(ydata) == dftable.height
        and np.allclose(xdata, dftable["velocity_kmps"], rtol=1e-6, atol=0)
        and np.allclose(ydata, dftable["value"], rtol=1e-6, atol=0)
        for xdata, ydata in drawnlines
    )
    assert dftable["bin_centre"].to_list()[0] is False
    assert dftable["bin_centre"].to_list()[-1] is False
    assert dftable["bin_centre"].sum() == dftable.height - 2

    # --markers draws the line and a marker for each cell, and the table gave only the line
    at.estimators.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        outputfile=tmp_path,
        timedays=5,
        plotlist=[["Te"]],
        markers=True,
        print_data=True,
    )
    output = capsys.readouterr().out
    headerstart = output.rindex("\n", 0, output.index(" velocity_kmps ")) + 1
    dfmarkertable = read_data_file(io.StringIO(output[headerstart:].split("\n\n", 1)[0]))
    dfline = dfmarkertable.filter(pl.col("points") == "line")
    assert dfline.height == dftable.height
    assert np.allclose(dfline["value"], dftable["value"], rtol=1e-6, atol=0)
    assert dfmarkertable.filter(pl.col("points") == "markers").height > dfline.height


def test_listvariables_print_data_gives_the_units_of_each_column(capsys: pytest.CaptureFixture[str]) -> None:
    """A script or an agent needs the units of each column, and the listing for a reader gives them by family."""
    at.estimators.plot(argsraw=[], modelpath=modelpath, listvariables=True, print_data=True)
    output = capsys.readouterr().out
    dftable = pl.read_csv(io.StringIO(output[output.index("variable units description") :]), separator=" ")
    units = dict(zip(dftable["variable"], dftable["units"], strict=True))
    assert units["Te"] == "K"
    assert units["gamma_NT_Fe_II"] == "s^-1"
    assert units["nnion_Fe_II"] == "cm^-3"
    descriptions = dict(zip(dftable["variable"], dftable["description"], strict=True))
    # the ratio is in the family of the heating rates, but it is no rate
    assert "fraction" in descriptions["heating_heating_dep/total_dep"]


def test_summary_table_agrees_with_the_summary_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """The table _summary of --write_data gives the numbers of each summary line, thus an agent need not parse the line.

    The maximum must also agree with the bins of the table of the plotted points, which a different query makes.
    """
    plotestimators.main(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        outputfile=tmp_path,
        timedays=5,
        plotlist=[["Te", "rho"]],
        write_data=True,
    )
    captured = capsys.readouterr()
    output = captured.out + captured.err
    (summaryfile,) = tmp_path.glob("*_summary.txt")
    dfsummary = read_data_file(summaryfile)
    assert dfsummary["series"].to_list() == ["Te", "rho"]
    dfpoints = read_data_file(summaryfile.with_name(summaryfile.name.replace("_summary", "")))
    for row in dfsummary.iter_rows(named=True):
        match = re.search(
            rf"{row['series']}: subplot 0, (\d+) points, .*, max (\S+) {re.escape(row['units'])} at x = (\S+),"
            rf" mean (\S+) {re.escape(row['units'])}, weight of the mean: (.+)",
            output,
        )
        assert match is not None, output
        assert int(match[1]) == row["value_count"] == row["point_count"]
        assert np.isclose(float(match[2]), row["value_max"], rtol=1e-3)
        assert np.isclose(float(match[3]), row["velocity_kmps_at_value_max"], rtol=1e-3)
        assert np.isclose(float(match[4]), row["value_mean"], rtol=1e-3)
        assert match[5] == row["method"]
        binmaximum = (
            dfpoints
            .filter(pl.col("series") == row["series"], pl.col("points") == "line")
            .select(pl.col("value_max").max())
            .item()
        )
        assert np.isclose(binmaximum, row["value_max"], rtol=1e-6)

    mintempcount, maxtempcount = (
        dfsummary.filter(pl.col("series") == "Te").select("mintemp_point_count", "maxtemp_point_count").row(0)
    )
    assert f"Te: {mintempcount} points are at MINTEMP" in output
    assert f"Te: {maxtempcount} points are at MAXTEMP" in output
    # a density has no temperature limit of ARTIS
    assert dfsummary.filter(pl.col("series") == "rho")["mintemp_point_count"].is_null().all()


def test_element_group_mass_fractions_take_only_the_elements_of_the_group() -> None:
    """init_X_lanthanides is the sum of La to Lu. It does not include Ba and Hf, or the column of one nuclide.

    The model has no actinide, thus it gets no column of the actinides.
    """
    from artistools.estimators.core import add_element_group_mass_fractions

    dfmodel = pl.LazyFrame({
        "init_X_Ba": [0.5],
        "init_X_La": [0.01],
        "init_X_Nd": [0.02],
        "init_X_Nd142": [0.015],
        "init_X_Lu": [0.004],
        "init_X_Hf": [0.3],
    })
    dfgroups = add_element_group_mass_fractions(dfmodel).collect()
    assert np.isclose(dfgroups["init_X_lanthanides"].item(), 0.034, rtol=1e-12)
    assert "init_X_actinides" not in dfgroups.columns


def test_dirbin_selects_the_cells_and_a_mass_fraction_takes_the_mass_weight(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """-dirbin 50 with --average-over-phi-angle keeps the cells with 0 ≤ cos θ ≤ 0.2, and init_X_Fe takes mass weights.

    Te uses the volume as the weight. A mean of a mass fraction with that weight gave too much weight to the cells of
    low density.
    """
    timestep = 25
    plotestimators.main(
        argsraw=["-timestep", str(timestep)],
        modelpath=modelpath_classic_3d,
        outputfile=tmp_path,
        dirbin=50,
        average_over_phi_angle=True,
        plotlist=[["init_X_Fe", "Te"]],
        write_data=True,
    )
    (summaryfile,) = tmp_path.glob("*_summary.txt")
    dfsummary = read_data_file(summaryfile)

    _, modelmeta = at.scan_modeldata(modelpath_classic_3d)
    dfcells = (
        at.estimators
        .scan_estimators(modelpath_classic_3d, timestep=(timestep,), join_modeldata=True)
        .select(
            "init_X_Fe",
            "Te",
            "volume",
            mass=pl.col("rho") * pl.col("volume"),
            costheta=pl.col("vel_z_mid") / pl.col("vel_r_mid"),
            isinsidevmax=pl.col("vel_r_mid") <= modelmeta["vmax_cmps"],
        )
        .filter(pl.col("costheta").is_between(0.0, 0.2), pl.col("isinsidevmax"))
        .collect()
    )
    assert dfcells.height > 0
    rowfe = dfsummary.filter(pl.col("series") == "init_X_Fe").row(0, named=True)
    rowte = dfsummary.filter(pl.col("series") == "Te").row(0, named=True)
    assert rowfe["value_count"] == rowte["value_count"] == dfcells.height
    assert rowfe["method"] == "cell mass times timestep duration"
    massmean, volumemean, temean = dfcells.select(
        massmean=pl.col("init_X_Fe").dot("mass") / pl.col("mass").sum(),
        volumemean=pl.col("init_X_Fe").dot("volume") / pl.col("volume").sum(),
        temean=pl.col("Te").dot("volume") / pl.col("volume").sum(),
    ).row(0)
    assert not np.isclose(massmean, volumemean, rtol=1e-2)
    assert np.isclose(rowfe["value_mean"], massmean, rtol=1e-6)
    assert np.isclose(rowte["value_mean"], temean, rtol=1e-6)


def test_default_plotitem_keeps_estimator_columns_named_like_elements() -> None:
    """Te and W are estimator names as well as element symbols, so a real column must win over the element reading."""
    from artistools.estimators.plotestimators import get_default_plotitem_skip_reason

    estimatorcolumns = ["timestep", "modelgridindex", "Te", "TR", "W", "nne", "rho", "nnelement_Fe", "nnion_Fe_II"]

    for plotitem in (["Te"], ["W"], ["TR"], ["rho"], ["nne"], [["averageionisation", ["Fe"]]]):
        assert get_default_plotitem_skip_reason(plotitem, estimatorcolumns) is None, plotitem

    # an element that the model does not contain is still dropped
    assert get_default_plotitem_skip_reason([["averageionisation", ["Sr"]]], estimatorcolumns) == (
        "the estimators have no Sr"
    )
    assert get_default_plotitem_skip_reason([["populations", ["Sr I", "Sr II"]]], estimatorcolumns) is not None

    # initabundances/initmasses come from the input model file, so they must not be gated on estimator columns
    assert get_default_plotitem_skip_reason([["initabundances", ["Sr", "Ni_stable"]]], estimatorcolumns) is None
    assert get_default_plotitem_skip_reason([["initmasses", ["Sr", "Ni_56"]]], estimatorcolumns) is None


def test_default_plotlist_leaves_out_an_element_with_no_ions_and_an_absent_variable() -> None:
    """The default plot list leaves out a series that needs an absent column, and the other subplots stay.

    A kilonova model with Sr and no ions of Sr kept averageionisation Sr, and the command stopped. A model with no TR
    kept TR, and the command stopped because TR was not an estimator variable.
    """
    estimatorcolumns = ["timestep", "modelgridindex", "Te", "rho", "nnelement_Sr", "nnelement_Fe", "nnion_Fe_II"]
    plotlist, skippedplotlist = plotestimators.get_model_default_plotlist(estimatorcolumns, None)

    assert plotlist == [["rho", ["_yscale", "log"]], [["averageexcitation", ["Fe II", "Fe III"]]]]
    assert [reason for _, reason in skippedplotlist] == [
        "the estimators have no TR",
        "the estimators have no ions of Sr",
        "the estimators have no nnion_Sr_I",
    ]

    # an ion series keeps the ions that the model holds, thus one ion is enough
    populations = [["populations", ["Fe II", "Fe III"]]]
    assert plotestimators.get_default_plotitem_skip_reason(populations, estimatorcolumns) is None


def test_plot_item_gives_a_polars_expression(
    tmp_path: Path, get_plotestimators_figure: Callable[[Sequence[str], Path], mplfig.Figure]
) -> None:
    """The text of a polars expression gives a series, and its "=" and its style do not make a directive.

    An expression with no alias takes the name of its first column. Thus the command gives the text of the item to the
    expression as its name.
    """
    difference = 'pl.col("heating_coll") - pl.col("cooling_coll")'
    clipped = 'pl.col("Te").clip(lower_bound=0)'
    fig = get_plotestimators_figure(
        ["--timedays", "300", "--plot", f"{difference}@label=net collisional", clipped, str(modelpath)],
        tmp_path / "estimators.pdf",
    )
    lines = fig.axes[0].get_lines()
    assert [line.get_label() for line in lines] == ["net collisional", clipped]
    assert np.isclose(np.asarray(lines[0].get_ydata())[0], -6.4962990e-10, rtol=1e-6, atol=0.0)
    assert np.isclose(np.asarray(lines[1].get_ydata())[0], 5776.620000000001, rtol=1e-6)

    # an unknown column, more than one column, and a Python error each give a message and no traceback
    for baditem in ('pl.col("heatin_coll") * 2', 'pl.col("Te", "TR")', 'pl.col("Te") / (1 / 0)', 'pl.col(["Te"][1])'):
        with pytest.raises(SystemExit):
            get_plotestimators_figure(["--timedays", "300", "--plot", baditem, str(modelpath)], tmp_path / "e.pdf")


def test_plot_item_gives_a_sql_expression(
    tmp_path: Path, get_plotestimators_figure: Callable[[Sequence[str], Path], mplfig.Figure]
) -> None:
    """A plot item that starts with "=" is polars SQL of the columns, and it takes a style as each item does."""
    fig = get_plotestimators_figure(
        [
            "--timedays",
            "300",
            "--plot",
            "=heating_coll - cooling_coll@label=net collisional",
            "=Te / 1000",
            str(modelpath),
        ],
        tmp_path / "estimators.pdf",
    )
    lines = fig.axes[0].get_lines()
    assert [line.get_label() for line in lines] == ["net collisional", "=Te / 1000"]
    assert np.isclose(np.asarray(lines[0].get_ydata())[0], -6.4962990e-10, rtol=1e-6, atol=0.0)
    assert np.isclose(np.asarray(lines[1].get_ydata())[0], 5.776620000000001, rtol=1e-6)

    # polars names this expression after the literal, and the column gives the weight
    doubled = plotitems.parse_expression_item("=2 * init_X_Fe56", ["init_X_Fe56"])
    assert plotitems.get_series_variables(doubled, ["init_X_Fe56"])[2] == "init_X_Fe56"

    with pytest.raises(SystemExit):
        get_plotestimators_figure(["--timedays", "300", "--plot", "=Te ^ 2", str(modelpath)], tmp_path / "e.pdf")

    # the filter keeps each sample value, and the check finds the method filter() in the text of the expression
    filterkeepsamples = 'pl.col("Te").filter(pl.col("Te").is_between(-10, 10).fill_null(True))'
    filterresult = plotitems.get_expression_problem(filterkeepsamples, ["Te"])
    assert filterresult is not None
    assert "with filter()" in filterresult[0]

    # the map holds each sample value, thus only the values of the model give the error of replace_strict
    replacemissing = 'pl.col("Te").replace_strict([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], [1.0] * 7)'
    assert plotitems.get_expression_problem(replacemissing, ["Te"]) is None
    xtokenlists: list[list[str]] = [[], ["-x", "time"]]
    for xtokens in xtokenlists:
        with pytest.raises(SystemExit):
            get_plotestimators_figure(
                [*xtokens, "--timestep", "50-54", "--plot", replacemissing, str(modelpath)], tmp_path / "e.pdf"
            )

    # a ShapeError of an expression on the rows of the model gives a message, and another one keeps its traceback
    with pytest.raises(SystemExit):
        plotestimators.stop_with_expression_error(pl.exceptions.ShapeError("lengths differ"), [[pl.col("Te")]])
    with pytest.raises(pl.exceptions.ShapeError):
        plotestimators.stop_with_expression_error(pl.exceptions.ShapeError("lengths differ"), [["Te"]])


def test_expression_selector_takes_the_columns_of_the_model() -> None:
    """A selector such as pl.col("^heating_.*$") names no root column, thus the columns of the model give its outputs.

    The check rejected pl.sum_horizontal(pl.col("^heating_.*$")) as more than one column.
    """
    columns = ["Te", "heating_coll", "heating_dep", "init_X_Fe56", "init_X_Ni56"]
    heatingsum = 'pl.sum_horizontal(pl.col("^heating_.*$"))'
    assert plotitems.get_expression_problem(heatingsum, columns) is None
    assert plotitems.get_series_variables(plotitems.parse_expression_item(heatingsum, columns), columns) == (
        heatingsum,
        heatingsum,
        "heating_coll",
    )

    # an alias names the output and not the column, thus the expression reads Te
    assert plotitems.get_input_columns(pl.col("Te").alias("temperature"), columns) == ["Te"]
    assert plotitems.get_expression_problem('pl.col("Te").alias("temperature") / 2', columns) is None

    # a selector of one column is the variable itself, thus it keeps the units of the column
    assert (
        plotitems.get_series_variables(plotitems.parse_expression_item('pl.col("^Te$")', columns), columns)[1] == "Te"
    )

    # the first column that a selector takes gives the weight, thus a sum of mass fractions takes the cell mass
    massfractionsum = 'pl.sum_horizontal(pl.col("^init_X_.*$"))'
    massfractionexpr = plotitems.parse_expression_item(massfractionsum, columns)
    assert plotestimators.is_quantity_per_unit_mass(plotitems.get_series_variables(massfractionexpr, columns)[2])
    # polars names this expression after the literal and names no root column, thus the inputs give the weight
    doubledsum = plotitems.parse_expression_item('2 * pl.sum_horizontal(pl.col("^init_X_.*$"))', columns)
    assert plotestimators.is_quantity_per_unit_mass(plotitems.get_series_variables(doubledsum, columns)[2])
    # root_names() leaves out the selector and names Te, thus the first input column from the left gives the weight
    mixedsum = plotitems.parse_expression_item('pl.sum_horizontal(pl.col("^init_X_.*$")) + 0 * pl.col("Te")', columns)
    assert plotitems.get_series_variables(mixedsum, columns)[2] == "init_X_Fe56"
    for expression, problem in (('pl.col("^heating_.*$")', "gives 2 columns"), ('pl.col("^x_.*$").sum()', "gives 0")):
        result = plotitems.get_expression_problem(expression, columns)
        assert result is not None
        assert problem in result[0], expression


def test_expression_gives_numbers_in_a_subplot_of_variables() -> None:
    """An expression gives numbers, and it takes a subplot of variables. Each other case stops with a clear message.

    pl.lit("x") passed the check, and then the plot stopped in polars. An expression in a subplot of ions broke the
    grouping of the subplot, thus the command read "populations" as a variable.
    """
    columns = ["Te", "nnion_Fe_II"]
    textresult = plotitems.get_expression_problem('pl.lit("x")', columns)
    assert textresult is not None
    assert "values of the type String" in textresult[0]
    # a boolean gives 0 and 1
    assert plotitems.get_expression_problem("=Te > 1000", columns) is None

    # the schema of the estimators gives the types, thus a str method on a float column gives a problem. With the
    # names alone, each column takes the type Float64, and the check leaves the type to the plot
    schema = pl.Schema({"Te": pl.Float32, "timestep": pl.Int32})
    uppercase = 'pl.col("Te").str.to_uppercase()'
    typeresult = plotitems.get_expression_problem(uppercase, schema)
    assert typeresult is not None
    assert "does not suit the types" in typeresult[0]
    assert plotitems.get_expression_problem('pl.col("timestep") & 1', schema) is None
    assert plotitems.get_expression_problem('pl.col("timestep") & 1', ["Te", "timestep"]) is None

    # a series takes one value for each row, or one value for all the rows, thus a filter changes the series
    filterresult = plotitems.get_expression_problem('pl.col("Te").filter(pl.col("Te") > 0)', columns)
    assert filterresult is not None
    assert "changes the number of rows" in filterresult[0]
    # each sample column has a different shift of the values, thus a comparison of two columns changes the rows
    crossfilter = 'pl.col("Te").filter((pl.col("Te") >= pl.col("TR")).fill_null(True))'
    crossresult = plotitems.get_expression_problem(crossfilter, ["Te", "TR"])
    assert crossresult is not None
    assert "changes the number of rows" in crossresult[0]
    # head(n) gives n rows, thus a sample of exactly n rows does not show the change
    headresult = plotitems.get_expression_problem('pl.col("Te").head(23)', columns)
    assert headresult is not None
    assert "changes the number of rows" in headresult[0]
    assert plotitems.get_expression_problem('pl.col("Te") - pl.col("Te").mean()', columns) is None
    # an expression that reads no column can still give one value for each row
    assert plotitems.get_expression_problem("pl.repeat(1.0, pl.len())", columns) is None

    # the plot puts the values next to the cells by position, thus a change of the order gives wrong values
    for reordering in (
        'pl.col("Te").map_batches(lambda s: s.sort() if s.max() > 10 else s, return_dtype=pl.Float64)',
        'pl.col("Te").over((pl.col("Te") > 10000).fill_null(False), mapping_strategy="explode")',
        'pl.col("Te").forward_fill()',
        "pl.int_range(pl.len()) * 1e-12",
        'pl.col("Te").sort_by((pl.col("Te") > 10000).fill_null(False))',
        'pl.col("Te").gather((pl.int_range(pl.len()) + 1) % pl.len())',
        'pl.col("Te").sort()',
        'pl.col("Te").reverse()',
        'pl.col("Te").shift(1)',
        "pl.int_range(pl.len())",
    ):
        orderresult = plotitems.get_expression_problem(reordering, columns)
        assert orderresult is not None, reordering
        assert "changes the order or the number of the rows" in orderresult[0], reordering
    for rowwise in (
        'pl.col("Te").rank()',
        'pl.when(pl.col("Te") > 0).then(pl.col("Te"))',
        "=Te / 2",
        'pl.col("Te") - pl.col("Te").filter(pl.col("Te") > 0).mean()',
        'pl.col("Te").fill_null(strategy="zero")',
        'pl.col("Te") - pl.col("Te").mean().over(pl.col("Te") > 0)',
    ):
        assert plotitems.get_expression_problem(rowwise, columns) is None, rowwise

    with pytest.raises(SystemExit):
        plotitems.normalise_plotitems(["populations", "Fe II", "=Te"], columns)


def test_long_expression_of_a_column_keeps_its_units(
    tmp_path: Path, get_plotestimators_figure: Callable[[Sequence[str], Path], mplfig.Figure]
) -> None:
    """A long plain column expression shows its text in a legend, and the vertical axis shows the units of the column.

    The y label read the text of the expression, which has no units, thus the units were in no place.
    """
    expression = 'pl.col("heating_coll").alias("heating_coll")'
    fig = get_plotestimators_figure(
        ["--timedays", "300", "--plot", expression, str(modelpath)], tmp_path / "estimators.pdf"
    )
    assert fig.axes[0].get_legend() is not None
    assert "erg/s/cm" in fig.axes[0].get_ylabel()


def test_window_runs_no_python_text_of_an_expression() -> None:
    """The window checks the syntax of Python text alone. The command runs the text, e.g. on the host of a model.

    The check of the window ran the text after each pause in the typing, thus a side effect ran on the client.
    """
    columns = ["Te"]
    # the text reads a file that does not exist, thus only a run of the text gives an error
    assert plotitems.get_typed_item_problem('(pl.read_csv("/no/such/file.csv"), pl.col("Te"))[1]', columns) is None
    syntaxresult = plotitems.get_typed_item_problem('pl.col("Te"', columns)
    assert syntaxresult is not None
    assert "is not valid Python" in syntaxresult[0]


def test_typed_item_problem_names_the_fault_of_an_expression() -> None:
    """The window shows the problem of an expression before it adds the item, and the command finds other problems."""
    columns = ["Te", "TR"]
    for item in ("=Te - TR", "=Te@color=C3", 'pl.col("Te") / 1e4', '- pl.col("Te")', "Te", "nonsense"):
        assert plotitems.get_typed_item_problem(item, columns) is None, item

    problems = {
        "=Te ^ 2": "operator `^` is not currently supported",
        "=te * 2": "reads 'te', which is not an estimator variable",
        '-pl.col("Te")': "The command reads -p as a flag",
        # a style with an unknown key stays in the expression, and the hint names the keys
        "=Te@colour=C3": "reads 'Te@colour'",
        "=Te, TR": "is not a valid polars expression",
    }
    for item, problem in problems.items():
        result = plotitems.get_typed_item_problem(item, columns)
        assert result is not None, item
        assert problem in result[0], (item, result)
    assert "The keys of a style" in (plotitems.get_typed_item_problem("=Te@colour=C3", columns) or ("", ""))[1]


def test_expression_completion_puts_a_column_name_at_the_end() -> None:
    """The window completes the column name at the end of an expression, and it adds the quotes that the form needs."""
    cases = [
        ('pl.col("heat', "heating_coll", 'pl.col("heating_coll")'),
        ("pl.col('heat", "heating_coll", "pl.col('heating_coll')"),
        ("=Te - cool", "cooling_coll", "=Te - cooling_coll"),
        ("=", "heating_dep/total_dep", '="heating_dep/total_dep"'),
        ('=2 * "heating_d', "heating_dep/total_dep", '=2 * "heating_dep/total_dep"'),
    ]
    for text, name, completed in cases:
        assert plotitems.get_expression_name_start(text) is not None, text
        assert plotitems.complete_expression_name(text, name) == completed, text

    assert plotitems.get_expression_name_start("=Te * ") == ("=Te * ", "")
    # a plain name, the method of an expression, and a place after a number or a bracket take no column name
    for text in ("heat", "pl.co", 'pl.col("Te").cl', "=LOG10(Te)", "=Te * 2", "=Te * 1e", '="Te" '):
        assert plotitems.get_expression_name_start(text) is None, text


def test_expression_item_can_hold_the_style_mark() -> None:
    """The style of an expression starts at the first @ that a style key follows, thus a string can hold an @.

    The first @ ended the name, thus pl.col("Te").alias("T@e") gave an error for the style 'e")'.
    """
    expression = 'pl.col("Te").alias("T@e")'
    assert plotitems.read_series_style(f"{expression}@color=C3,label=T@e") == (
        expression,
        {"color": "C3", "label": "T@e"},
    )
    assert plotitems.get_series_name(expression) == expression
    # an item that is not an expression keeps its first @, thus an unknown key gives an error that names the style
    with pytest.raises(ValueError, match="is not a series style"):
        plotitems.read_series_style("Te@colour=C3")

    # a mark and a style key inside a string, also after an escaped quote, are part of the string
    for expression in ('pl.col("Te").alias("T@color=C3")', 'pl.col("Te").alias("a\\"@color=b")'):
        assert plotitems.partition_series_style(f"{expression}@linewidth=2") == (expression, "@", "linewidth=2")


def test_plot_item_that_argparse_reads_as_a_flag() -> None:
    """The add field of the viewer accepts an item that starts with a minus sign only when argparse keeps the item.

    Python 3.13 reads -.5*pl.col("TR") as a flag, and Python 3.14 reads it as a value. Thus the field rejects it.
    """
    parser = argparse.ArgumentParser()
    plotestimators.addargs(parser)
    isflag = {
        '-pl.col("TR")': True,
        '-(pl.col("TR"))': True,
        '-.5*pl.col("TR")': True,
        '- pl.col("TR")': False,
        '-1 * pl.col("TR")': False,
        '-(pl.col("TR") * 2)': False,
    }
    for item, expected in isflag.items():
        assert plotitems.starts_like_a_flag(item) == expected, item
        if not expected:
            args, extras = parser.parse_known_args(["-plot", item])
            assert (args.plotlist, extras) == ([[item]], []), item


def test_default_plotlist_keeps_an_expression_subplot() -> None:
    """A default subplot can start with a polars expression.

    get_default_plotitem_skip_reason compared the first item of the subplot with a string. The result of that comparison
    for an expression has no truth value.
    """
    expressionsubplot = [
        (pl.col("heating_coll") - pl.col("cooling_coll")).alias("collisional heating - cooling"),
        ["_yscale", "linear"],
    ]
    estimatorcolumns = ["timestep", "modelgridindex", "TR", "heating_coll", "cooling_coll"]
    with mock.patch.object(plotestimators, "get_default_plotlist", return_value=[expressionsubplot, ["TR"]]):
        plotlist, skippedplotlist = plotestimators.get_model_default_plotlist(estimatorcolumns, modelpath)

    assert [plotitems[0] is expressionsubplot[0] for plotitems in plotlist] == [True, False]
    assert not skippedplotlist


def test_default_plotlist_skips_an_expression_with_an_absent_column() -> None:
    """The default list leaves out an expression that reads a column of no estimator, as it does for an element.

    The command evaluated the text of the expression, and it stopped with an error for the absent column.
    """
    textsubplot = ['pl.col("heating_coll") - pl.col("cooling_coll")', ["_yscale", "linear"]]
    exprsubplot = [pl.col("heating_coll") - pl.col("cooling_coll")]
    estimatorcolumns = ["timestep", "modelgridindex", "TR", "heating_coll"]
    # a selector names no root column, thus only the check of the expression finds that it matches no column. The
    # command gives the schema of the estimators, and the types make the error of the empty sum certain
    selectorsubplot = ['pl.sum_horizontal(pl.col("^cooling_.*$"))']
    selectorexprsubplot = [pl.sum_horizontal(pl.col("^cooling_.*$"))]
    estimatorschema = pl.Schema(dict.fromkeys(estimatorcolumns, pl.Float64))
    defaultplotlist = [textsubplot, exprsubplot, selectorsubplot, selectorexprsubplot, ["TR"]]
    with mock.patch.object(plotestimators, "get_default_plotlist", return_value=defaultplotlist):
        plotlist, skippedplotlist = plotestimators.get_model_default_plotlist(estimatorschema, modelpath)

    assert plotlist == [["TR"]]
    reasons = [reason for _, reason in skippedplotlist]
    assert reasons[:2] == ["the estimators have no cooling_coll"] * 2
    assert all("expected at least 1 input" in reason for reason in reasons[2:])


def test_expression_series_keeps_the_weight_of_its_first_column() -> None:
    """The text names an expression series, and the first column gives its weight. A plain column keeps its units.

    The text replaced the name of the column, thus pl.col("init_X_Fe56") took the cell volume as the weight.
    """
    estimatorcolumns = ["init_X_Fe56", "Te"]
    massfraction = plotitems.parse_expression_item('pl.col("init_X_Fe56")', estimatorcolumns)
    assert plotitems.get_series_variables(massfraction, estimatorcolumns) == (
        'pl.col("init_X_Fe56")',
        "init_X_Fe56",
        "init_X_Fe56",
    )

    # polars names this expression after the literal
    doubled = plotitems.parse_expression_item('2 * pl.col("init_X_Fe56")', estimatorcolumns)
    assert plotitems.get_series_variables(doubled, estimatorcolumns)[2] == "init_X_Fe56"

    scaled = plotitems.parse_expression_item('pl.col("Te") / 1e4', estimatorcolumns)
    assert plotitems.get_series_variables(scaled, estimatorcolumns) == (
        'pl.col("Te") / 1e4',
        'pl.col("Te") / 1e4',
        "Te",
    )

    # an alias of the Python plot list keeps its meaning
    aliased = (pl.col("Te") * 2).alias("double Te")
    assert plotitems.get_series_variables(aliased, estimatorcolumns) == ("double Te", "double Te", "double Te")


def test_averageexcitation_spreads_the_superlevel_over_the_kept_levels(monkeypatch: pytest.MonkeyPatch) -> None:
    """The superlevel holds the levels that ARTIS keeps, thus a level above nlevelsmax takes no part."""
    keptlevelcount = 80

    def get_kept_level_counts_of_fe(_modelpath: Path | str) -> dict[int, int | None]:
        return {26: keptlevelcount}

    monkeypatch.setattr(at.estimators.core, "get_kept_level_counts", get_kept_level_counts_of_fe)

    Texc = 20000.0
    levelcount = 21
    dfpops = pl.LazyFrame({
        "Z": 26,
        "ion_stage": 2,
        "timestep": 0,
        "modelgridindex": 0,
        "level": [*range(levelcount), -1],
        "n_NLTE": [1.0, *([0.0] * (levelcount - 1)), 1.0],
    }).with_columns(pl.col("level").cast(pl.Int64))
    dftexc = pl.LazyFrame({"timestep": [0], "modelgridindex": [0], "T_exc": [Texc]})
    avgexc = (
        at.estimators
        .get_averageexcitation(modelpath, 26, 2, dftexc, dfnltepops=dfpops)
        .collect()["averageexcitation"]
        .item()
    )

    ionlevels = (
        at.atomic.get_levels(modelpath).filter((pl.col("Z") == 26) & (pl.col("ion_stage") == 2))["levels"].item()
    )
    dfsuperlevel = (
        ionlevels
        .head(keptlevelcount)
        .tail(keptlevelcount - levelcount)
        .with_columns(boltzfac=at.atomic.get_boltzmann_factor_expr(pl.col("g"), pl.col("energy_ev"), pl.lit(Texc)))
    )
    meanenergy_superlevel = (dfsuperlevel["energy_ev"] * dfsuperlevel["boltzfac"]).sum() / dfsuperlevel[
        "boltzfac"
    ].sum()
    # the ground level has an energy of zero, and the two populations are equal
    assert avgexc == pytest.approx(0.5 * (ionlevels["energy_ev"][0] + meanenergy_superlevel), rel=1e-9, abs=0.0)


def patch_ion_levels(monkeypatch: pytest.MonkeyPatch, energies_ev: Sequence[float], g: Sequence[float]) -> None:
    """Give Fe II of each model the levels with energies_ev and g, and let ARTIS keep all of them."""

    def get_ion_levels(_modelpath: Path, _atomic_number: int, _ion_stage: int) -> pl.DataFrame:
        return pl.DataFrame({"levelindex": range(len(energies_ev)), "energy_ev": energies_ev, "g": g})

    def get_kept_level_counts(_modelpath: Path | str) -> dict[int, int | None]:
        return {26: None}

    monkeypatch.setattr(at.estimators.core, "get_ion_levels", get_ion_levels)
    monkeypatch.setattr(at.estimators.core, "get_kept_level_counts", get_kept_level_counts)


@pytest.mark.parametrize("excitationusestj", [None, "false", "true"])
def test_averageexcitation_takes_the_excitation_temperature_of_artis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], excitationusestj: str | None
) -> None:
    """The superlevel takes the Boltzmann factors at TJ if artisoptions.h sets LTEPOP_EXCITATION_USE_TJ = true.

    The plot always took Te. A model with no such option keeps Te. The warning names no option, because plotestimators
    has no --exctemperature option.
    """
    energies_ev, g = [0.0, 1.0, 2.0], [1.0, 1.0, 3.0]
    patch_ion_levels(monkeypatch, energies_ev, g)
    dfnltepops = pl.DataFrame({
        "Z": 26,
        "ion_stage": 2,
        "timestep": 0,
        "modelgridindex": 0,
        "level": [0, -1],
        "n_NLTE": [1.0, 1.0],
    })

    def read_nltepops(*_args: t.Any, **_kwargs: t.Any) -> pl.DataFrame:
        return dfnltepops

    monkeypatch.setattr(plotestimators, "read_nltepops", read_nltepops)
    if excitationusestj is not None:
        (tmp_path / "artisoptions.h").write_text(
            f"constexpr bool LTEPOP_EXCITATION_USE_TJ = {excitationusestj};\n", encoding="utf-8"
        )
    temperatures = {"Te": 5000.0, "TJ": 20000.0}
    estimators = pl.LazyFrame({
        "timestep": [0],
        "modelgridindex": [0],
        **{column: [value] for column, value in temperatures.items()},
        "deltavol_deltat": [1.0],
        "nnion_Fe_II": [1.0],
    })

    capsys.readouterr()
    temperaturecolumn = plotestimators.get_averageexcitation_temperature_column(
        tmp_path, [["Te"], [["averageexcitation", ["Fe II"]]]]
    )
    assert temperaturecolumn == ("TJ" if excitationusestj == "true" else "Te")
    settings: plotestimators.SubplotSettings = {}
    (plan,) = plotestimators.get_average_excitation_plans(
        settings, ["Fe II"], [0], [0], estimators, tmp_path, temperaturecolumn
    )
    avgexc = plan.dfseries.collect()["yvalue"].item()

    superlevelfactors = np.array(g[1:]) * np.exp(
        -(np.array(energies_ev[1:]) - energies_ev[1]) / at.constants.K_B_ev_per_K / temperatures[temperaturecolumn]
    )
    superlevelenergy_ev = float((np.array(energies_ev[1:]) * superlevelfactors).sum() / superlevelfactors.sum())
    # the ground level has an energy of zero, and it holds one half of the ion
    assert avgexc == pytest.approx(0.5 * superlevelenergy_ev, rel=1e-12, abs=0.0)

    output = capsys.readouterr()
    assert f"T_exc = {temperaturecolumn}," in output.out
    assert ("gives no LTEPOP_EXCITATION_USE_TJ" in output.err) == (excitationusestj is None)
    assert "--exctemperature" not in output.err


def test_averageexcitation_of_a_high_superlevel_at_a_low_temperature_is_finite(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Boltzmann factors took the absolute energies, thus each was zero at 10 eV and 100 K, and the mean was NaN.

    The ground level holds no population, thus the superlevel holds the full ion.
    """
    patch_ion_levels(monkeypatch, [0.0, 10.0, 11.0], [1.0, 2.0, 2.0])
    dfnltepops = pl.LazyFrame({
        "Z": 26,
        "ion_stage": 2,
        "timestep": 0,
        "modelgridindex": 0,
        "level": [0, -1],
        "n_NLTE": [0.0, 1.0],
    })
    dftexc = pl.LazyFrame({"timestep": [0], "modelgridindex": [0], "T_exc": [100.0]})
    avgexc = (
        at.estimators
        .get_averageexcitation(modelpath, 26, 2, dftexc, dfnltepops=dfnltepops)
        .collect()["averageexcitation"]
        .item()
    )
    # the Boltzmann factor of the level at 11 eV is exp(-1 eV / k 100 K) of the factor at 10 eV, which is below 1e-50
    assert avgexc == pytest.approx(10.0, rel=1e-12, abs=0.0)


def test_cumulative_population_does_not_change_with_the_x_range() -> None:
    """The cumulative count at an x starts at the centre of the model, thus -xmin must not change it.

    The rows below -xmin left the frame before the sum, thus the value at 2000 km/s was 2 and not 3 with -xmin 1500.
    """
    from artistools.estimators.plotestimators import get_line_points
    from artistools.estimators.plotestimators import get_multi_ion_series_plans
    from artistools.estimators.plotestimators import get_xlist

    def get_values(xmin: float | None) -> list[float]:
        estimators = pl.LazyFrame({
            "timestep": [0, 0, 0],
            "modelgridindex": [0, 1, 2],
            "vel_r_mid": np.array([1000.0, 2000.0, 3000.0]) * at.constants.km_to_cm,
            "volume": [1.0, 1.0, 1.0],
            "deltavol_deltat": [1.0, 1.0, 1.0],
            "tmid_days": [1.0, 1.0, 1.0],
            "nnion_Fe_II": [1.0, 2.0, 4.0],
            "nnelement_Fe": [1.0, 2.0, 4.0],
        })
        args = argparse.Namespace(
            xmin=xmin,
            xmax=None,
            xbins=None,
            markers=False,
            colorbyion=False,
            modelgridindex=None,
            histogram=False,
            classicartis=True,
            x="velocity",
        )
        _, _, _, dfinrange, dffullrange, _ = get_xlist("velocity", estimators, None, args)
        (plan,) = get_multi_ion_series_plans(
            {}, "populations", ["Fe II"], dfinrange, dffullrange, modelpath, "cumulative", args
        )
        return get_line_points(plan.dfseries, args).collect()["yvalue_binned"].to_list()

    assert np.allclose(get_values(None), [1.0, 3.0, 7.0], rtol=1e-12, atol=0.0)
    assert np.allclose(get_values(1500.0), [3.0, 7.0], rtol=1e-12, atol=0.0)


def test_cumulative_population_of_shells_with_several_cells_counts_each_cell_at_the_x() -> None:
    """Each shell of a spherical model holds several cells at one velocity, and its point counts all of them.

    The cells at one x value got different partial sums, and the line took their mean. Thus two shells of three
    cells gave 2 and 5 in place of 3 and 6. Automatic bins with edges on the shell velocities also put both shells
    of this model into the points of far bins. In a larger model, these bins merged the inner two shells.
    """
    from artistools.estimators.plotestimators import get_line_points
    from artistools.estimators.plotestimators import get_multi_ion_series_plans
    from artistools.estimators.plotestimators import get_xlist

    shellvelocities_kmps = [1000.0, 2000.0]
    estimators = pl.LazyFrame({
        "timestep": [0] * 6,
        "modelgridindex": list(range(6)),
        "vel_r_mid": np.repeat(shellvelocities_kmps, 3) * at.constants.km_to_cm,
        "volume": [1.0] * 6,
        "deltavol_deltat": [1.0] * 6,
        "tmid_days": [1.0] * 6,
        "nnion_Fe_II": [1.0] * 6,
        "nnelement_Fe": [1.0] * 6,
    })
    args = argparse.Namespace(
        xmin=None,
        xmax=None,
        xbins=None,
        markers=False,
        colorbyion=False,
        modelgridindex=None,
        histogram=False,
        classicartis=True,
        x="velocity",
    )
    _, _, _, dfinrange, dffullrange, _ = get_xlist("velocity", estimators, None, args)
    (plan,) = get_multi_ion_series_plans(
        {}, "populations", ["Fe II"], dfinrange, dffullrange, modelpath, "cumulative", args
    )
    dflinepoints = get_line_points(plan.dfseries, args).collect()
    assert np.allclose(dflinepoints["xvalue_binned"], shellvelocities_kmps, rtol=1e-12, atol=0.0)
    assert np.allclose(dflinepoints["yvalue_binned"], [3.0, 6.0], rtol=1e-12, atol=0.0)


def test_units_of_a_column_of_tellurium_are_not_kelvin() -> None:
    """The element tellurium has the symbol of the electron temperature Te."""
    assert at.estimators.get_units("nnelement_Te") == at.estimators.get_units("nnelement_Fe")
    assert at.estimators.get_units("init_X_Te") == at.estimators.get_units("init_X_Fe")
    assert at.estimators.get_units("em_Te") == "K"


@pytest.mark.parametrize("weight", [0.0, 2.0])
def test_image_mean_takes_the_finite_values_alone(weight: float) -> None:
    estimators = pl.LazyFrame({
        "pixel": [0, 0, 0, 0, 0, 1, 1, 1],
        "Te": [3.0, float("inf"), float("-inf"), float("nan"), None, float("inf"), float("nan"), None],
        "deltavol_deltat": [weight] * 8,
    })
    panels = plotestimators.get_image_panels([["Te"]], estimators.collect_schema().names(), "absolute")
    means = estimators.group_by("pixel").agg(plotestimators.get_panel_means(panels)).sort("pixel").collect()
    drawn = plotestimators.get_drawn_image_values(means["panel0"].to_numpy(), logscale=False)
    assert np.ma.getmaskarray(drawn).tolist() == [False, True]
    assert drawn[0] == pytest.approx(3.0)


def test_dirbin_on_the_host_of_a_remote_model_reads_no_model_again() -> None:
    """The host takes the dimensions of its model for the ϕ range of -dirbin, and it reads the model no more.

    On the host, args.modelpath still names the host, thus a read of the model there started a new remote read.
    """
    args = argparse.Namespace(
        modelgridindex=[0, 1],
        dimensionreduce=0,
        dirbin=93,
        average_over_phi_angle=False,
        costhetamin=None,
        costhetamax=None,
        modelpath="nohost:/no/model",
    )
    estimators = pl.LazyFrame({
        "modelgridindex": [0, 1],
        "vel_r_mid_on_c": [0.1, 0.1],
        "vel_x_mid_on_c": [-0.01, 0.01],
        "vel_y_mid_on_c": [-0.01, 0.01],
        "vel_z_mid_on_c": [0.098, 0.098],
        "volume": [1.0, 1.0],
        "twidth_days": [1.0, 1.0],
    })
    with mock.patch("artistools.inputmodel.core.scan_modeldata", side_effect=AssertionError) as mockscan:
        selected, _ = plotestimators.add_plot_columns(args, estimators, {"dimensions": 3})
        assert selected.collect()["modelgridindex"].to_list() == [0]
    mockscan.assert_not_called()
