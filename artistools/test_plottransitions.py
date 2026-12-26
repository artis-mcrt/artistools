import argparse
import typing as t
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import matplotlib.axes as mplax
import numpy as np
import polars as pl
import pytest

import artistools as at
from artistools.constants import K_B_ev_per_K

pytestmark = pytest.mark.usefixtures("close_figures")


modelpath = at.get_path("testdata") / "testmodel"
outputpath = at.get_path("testoutput")


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
@pytest.mark.benchmark
def test_transitions(mockplot: mock.MagicMock, get_plot_xy: Callable[[t.Any], tuple[np.ndarray, np.ndarray]]) -> None:
    at.plottransitions.main(argsraw=[], modelpath=modelpath, outputfile=outputpath, timedays=300)

    assert len(mockplot.call_args_list) == 7
    # the cell has no NLTE row of Ni II and Ni III, thus these ions take the LTE populations of their very small
    # nnion_ estimators. The atol of 0 keeps such a small value in the comparison
    expected_integrals = [
        0.05309512674525126,
        376.57154726748985,
        422.3699041724463,
        11.76194204379188,
        48.772050822952906,
        1.6244959787077242e-11,
        2.688040057176372e-12,
    ]
    expected_maxima = [
        8.724265104752106e-05,
        0.40791643763306906,
        1.079855927437704,
        0.016257895914721012,
        0.062324908090780305,
        2.0995552060405343e-14,
        5.121887816924996e-15,
    ]
    for callargs, expected_integral, expected_max in zip(
        mockplot.call_args_list, expected_integrals, expected_maxima, strict=True
    ):
        xarr, yarr = get_plot_xy(callargs)
        assert np.isclose(xarr[0], 3500.0, rtol=1e-4)
        assert np.isclose(xarr[-1], 7996.0, rtol=1e-4)
        assert np.isclose(np.trapezoid(yarr, xarr), expected_integral, rtol=1e-4, atol=0.0)
        assert np.isclose(yarr.max(), expected_max, rtol=1e-4, atol=0.0)


def test_kurucz_transitions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """gfall.dat is fixed-width, and the wavelength field is 11 characters wide, not 12.

    Reading 12 characters takes the first character of the loggf field with it, which is only harmless while that
    character happens to be a space. Thus the loggf of the test fills its field. The second line gives the upper level
    first, and a negative energy for a predicted level. The reader took the first level as the lower level and kept
    the sign of the energy.
    """

    def get_gfall_line(energy1: float, j1: float, energy2: float, j2: float) -> str:
        return (
            f"{715.5170:11.4f}"  # 0-10  wavelength in nm
            f"{-10.234:7.3f}"  # 11-17 log(gf)
            f"{44.00:6.2f}"  # 18-23 element code Z.(ion_stage - 1)
            f"{energy1:12.3f}"  # 24-35 energy of the first level in cm-1
            f"{j1:5.1f}"  # 36-40 J of the first level
            " a4F       "  # 41-51 configuration label
            f"{energy2:12.3f}"  # 52-63 energy of the second level in cm-1
            f"{j2:5.1f}" + " " + " 0" * 17 + "\n"  # 64-68 J of the second level
            # the parser only reads lines with at least 24 whitespace-separated fields, and a loggf that fills its
            # field joins the wavelength in one field
        )

    (tmp_path / "gfall.dat").write_text(
        get_gfall_line(25000.0, 4.5, 35000.0, 3.5) + get_gfall_line(-35000.0, 3.5, 25000.0, 4.5), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    dftransitions, ionlist = at.plottransitions.get_kurucz_transitions()

    assert ionlist == [(44, 1)]
    assert len(dftransitions) == 2
    expected_values = {
        "lambda_angstroms": 7155.170,
        "lower_statweight": 2 * 4.5 + 1,
        "upper_statweight": 2 * 3.5 + 1,
        "lower_energy_ev": at.constants.hc_in_ev_cm * 25000.0,
        "upper_energy_ev": at.constants.hc_in_ev_cm * 35000.0,
    }
    for colname, expected in expected_values.items():
        assert dftransitions[colname].to_list() == pytest.approx([expected, expected]), colname

    # the two lines give the same transition, thus the same A value
    assert np.isclose(dftransitions["A"][0], dftransitions["A"][1], rtol=1e-12)


def test_lte_series_of_a_line_list_take_the_partition_function_of_the_line_levels() -> None:
    """Each LTE series of a line list divides by the sum of the Boltzmann factors of the levels of its lines.

    The two lines share their upper level, which counts one time. The series took Z = 1, thus the ratio of two
    series was the ratio of the Boltzmann factors of the upper level alone.
    """
    levels = {0.0: 10.0, 0.1: 8.0, 2.0: 6.0}  # the energy in eV and the statistical weight of each level
    dftransitions = pl.DataFrame({
        "Z": [26, 26],
        "ion_stage": [2, 2],
        "lambda_angstroms": [6000.0, 7000.0],
        "A": [1.0, 1.0],
        "lower_energy_ev": [0.0, 0.1],
        "upper_energy_ev": [2.0, 2.0],
        "lower_statweight": [levels[0.0], levels[0.1]],
        "upper_statweight": [levels[2.0], levels[2.0]],
    })
    args = argparse.Namespace(
        atomicdatabase="kurucz",
        include_permitted=True,
        print_lines=False,
        normalised=False,
        sigma_v=5500.0,
        gaussian_window=3,
        xmin=5000.0,
        xmax=8000.0,
    )
    temperatures = {"Te": 3000.0, "Te_2": 6000.0}
    conditions = at.plottransitions.PlotConditions(
        ionpopdict={(26, 2): 1.0}, temperature_list=list(temperatures), vardict=temperatures, figure_title=""
    )
    xvalues = np.arange(args.xmin, args.xmax, 2.0)

    yvalues, _ = at.plottransitions.get_ion_spectra(xvalues, [(26, 2)], conditions, None, dftransitions, 2, args)

    def get_partition_function(temperature: float) -> float:
        return sum(g * np.exp(-energy / K_B_ev_per_K / temperature) for energy, g in levels.items())

    expected_ratio = (
        np.exp(-2.0 / K_B_ev_per_K / temperatures["Te_2"])
        / np.exp(-2.0 / K_B_ev_per_K / temperatures["Te"])
        * get_partition_function(temperatures["Te"])
        / get_partition_function(temperatures["Te_2"])
    )
    assert np.isclose(yvalues[1][0].sum() / yvalues[0][0].sum(), expected_ratio, rtol=1e-10)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_plottransitions_writes_the_drawn_values(
    mockplot: mock.MagicMock, tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """--write_data gives one row for each ion, each series, and each wavelength, and the ion names the panel.

    With a model path, each -T gives an LTE series beside the NLTE series. The command drew the NLTE series alone
    and ignored -T with no message.
    """
    at.plottransitions.main(
        argsraw=[], modelpath=modelpath, timedays=300, T=[5000.0], outputfile=tmp_path / "trans.pdf", write_data=True
    )
    dftable = read_data_file(tmp_path / "trans.txt")

    labels = [callargs.kwargs["label"] for callargs in mockplot.call_args_list]
    # one series of each type in each panel of the seven ions
    assert labels.count("NLTE") == 7
    assert labels.count("LTE T1 = 5000 K") == 7

    axes = list(dict.fromkeys(call.args[0] for call in mockplot.call_args_list))
    ionlabels = list(dict.fromkeys(dftable["ion"]))
    assert len(ionlabels) == len(axes) == 7
    assert dftable.height == sum(len(call.args[1]) for call in mockplot.call_args_list)
    for call in mockplot.call_args_list:
        axis, drawnx, drawny = call.args
        dfseries = dftable.filter(
            pl.col("ion") == ionlabels[axes.index(axis)], pl.col("series") == call.kwargs["label"]
        )
        assert np.allclose(dfseries["lambda_angstroms"].to_numpy(), drawnx, rtol=1e-12, atol=0.0)
        assert np.allclose(dfseries["f_lambda_arbitrary"].to_numpy(), drawny, rtol=1e-12, atol=0.0)


def test_normalised_spectrum_of_an_ion_with_no_line_stays_zero(tmp_path: Path) -> None:
    """An ion with no line in the x range has a spectrum of zeros, and --normalised divided it by zero."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        at.plottransitions.main(
            argsraw=[],
            modelpath=modelpath,
            timedays=300,
            normalised=True,
            xmin=7140,
            xmax=7170,
            outputfile=tmp_path / "trans.pdf",
        )


@pytest.mark.parametrize("temperature", [3000.0, 8000.0])
def test_transitions_distribute_the_superlevel_population(temperature: float) -> None:
    levels = pl.DataFrame({"levelindex": [0, 1, 2, 3], "g": [1.0, 3.0, 5.0, 7.0], "energy_ev": [0.0, 1.0, 2.0, 3.0]})
    nltepops = pl.DataFrame({
        "modelgridindex": [2, 2, 2],
        "Z": [26, 26, 26],
        "ion_stage": [2, 2, 2],
        "level": [0, 1, -1],
        "n_NLTE": [10.0, 20.0, 30.0],
    })
    conditions = at.plottransitions.PlotConditions(
        ionpopdict={(26, 2): 60.0},
        temperature_list=["NOTEMPNLTE"],
        vardict={"Te": 5000.0, "T_exc": temperature},
        figure_title="",
        dfnltepops=nltepops,
        modelgridindex=2,
    )
    transitions = pl.DataFrame({"upper": [1, 2, 3], "flux_factor": [2.0, 3.0, 4.0], "upper_pop_Te": [1.0, 1.0, 1.0]})
    result = at.plottransitions.add_nlte_pop(transitions, levels, conditions, (26, 2))
    weights = np.array([5.0, 7.0]) * np.exp(-np.array([0.0, 1.0]) / K_B_ev_per_K / temperature)
    expected = np.concatenate(([20.0], 30.0 * weights / weights.sum()))
    assert result["upper_pop_nlte"].to_numpy() == pytest.approx(expected)
    assert result["flux_factor_nlte"].to_numpy() == pytest.approx(expected * np.array([2.0, 3.0, 4.0]))
    assert result["upper_departure"].to_numpy() == pytest.approx(expected)


def test_transition_superlevel_uses_only_the_kept_levels(tmp_path: Path) -> None:
    levels = pl.DataFrame({"levelindex": [0, 1, 2], "g": [1.0, 3.0, 5.0], "energy_ev": [0.0, 1.0, 2.0]})
    atomicdata = pl.DataFrame({
        "Z": [26],
        "ion_stage": [2],
        "levels": pl.Series([levels], dtype=pl.Object),
        "transitions": pl.Series([pl.LazyFrame()], dtype=pl.Object),
    })
    with (
        mock.patch.object(at.lines.core, "get_levels", return_value=atomicdata),
        mock.patch.object(at.lines.core, "get_kept_level_counts", return_value={26: 2}),
        mock.patch.object(at.lines.core, "get_single_level_top_ion_stages", return_value={}),
    ):
        result = at.plottransitions.get_transition_atomic_data(tmp_path, [(26, 2)], from_model=True)
    keptlevels = result["levels"][0]
    nltepops = pl.DataFrame({
        "modelgridindex": [0, 0],
        "Z": [26, 26],
        "ion_stage": [2, 2],
        "level": [0, -1],
        "n_NLTE": [10.0, 30.0],
    })
    conditions = at.plottransitions.PlotConditions(
        ionpopdict={(26, 2): 40.0},
        temperature_list=["NOTEMPNLTE"],
        vardict={"Te": 5000.0, "T_exc": 5000.0},
        figure_title="",
        dfnltepops=nltepops,
        modelgridindex=0,
    )
    assert keptlevels.height == 2
    transitions = pl.DataFrame({"upper": [1], "flux_factor": [1.0], "upper_pop_Te": [1.0]})
    populations = at.plottransitions.add_nlte_pop(transitions, keptlevels, conditions, (26, 2))
    assert populations["upper_pop_nlte"].sum() == pytest.approx(30.0)


@pytest.mark.parametrize(("option", "expected"), [("true", 8000.0), ("false", 5000.0)])
def test_transitions_take_the_model_excitation_temperature(tmp_path: Path, option: str, expected: float) -> None:
    (tmp_path / "artisoptions.h").write_text(f"constexpr bool LTEPOP_EXCITATION_USE_TJ = {option};\n", encoding="utf-8")
    nltepops = pl.DataFrame({
        "timestep": [0],
        "modelgridindex": [0],
        "Z": [26],
        "ion_stage": [2],
        "level": [0],
        "n_NLTE": [10.0],
    })
    cell = at.plottransitions.CellConditions(
        modelgridindex=0,
        timestep=0,
        time_days=1.0,
        velocity=1000.0,
        estimators={"Te": 5000.0, "TR": 6000.0, "TJ": 8000.0},
    )
    with mock.patch.object(at.plottransitions, "read_nltepops", return_value=nltepops):
        conditions = at.plottransitions.get_model_conditions(tmp_path, cell, [(26, 2)], [])
    assert conditions.vardict["T_exc"] == pytest.approx(expected)


def test_transitions_of_an_ion_with_no_nlte_row_take_the_ion_density_estimator(tmp_path: Path) -> None:
    """An ion with no NLTE row takes the LTE populations of its nnion_ estimator at T_exc.

    The command took the sum of the NLTE rows of the ion as its population. ARTIS writes no NLTE row of an element with
    no NLTE solution in the cell. Thus the population of such an ion was zero, and its lines were not in the plot.
    """
    (tmp_path / "artisoptions.h").write_text("constexpr bool LTEPOP_EXCITATION_USE_TJ = true;\n", encoding="utf-8")
    nltepops = pl.DataFrame({
        "timestep": [0, 0],
        "modelgridindex": [0, 0],
        "Z": [28, 28],
        "ion_stage": [2, 2],
        "level": [0, 1],
        "n_NLTE": [5.0, 1.0],
    })
    cell = at.plottransitions.CellConditions(
        modelgridindex=0,
        timestep=0,
        time_days=1.0,
        velocity=1000.0,
        estimators={"Te": 5000.0, "TR": 6000.0, "TJ": 8000.0, "nnion_Fe_II": 100.0, "nnion_Ni_II": 7.0},
    )
    with mock.patch.object(at.plottransitions, "read_nltepops", return_value=nltepops):
        conditions = at.plottransitions.get_model_conditions(tmp_path, cell, [(26, 2), (28, 2)], [])
    # Ni II keeps the sum of its NLTE rows, and not its estimator
    assert conditions.ionpopdict == pytest.approx({(26, 2): 100.0, (28, 2): 6.0})

    levels = pl.DataFrame({"levelindex": [0, 1, 2], "g": [10.0, 8.0, 6.0], "energy_ev": [0.0, 0.1, 1.0]})
    transitions = pl.DataFrame({"upper": [1, 2], "flux_factor": [0.1, 1.0], "upper_pop_Te": [1.0, 1.0]})
    result = at.plottransitions.add_nlte_pop(transitions, levels, conditions, (26, 2))
    boltzmann = levels["g"].to_numpy() * np.exp(-levels["energy_ev"].to_numpy() / K_B_ev_per_K / 8000.0)
    # the populations of all the levels sum to the estimator, and the upper levels take their part of it
    ltepops = 100.0 * boltzmann / boltzmann.sum()
    assert result["upper_pop_nlte"].to_numpy() == pytest.approx(ltepops[1:], rel=1e-12, abs=0.0)
    assert (result["flux_factor_nlte"] > 0.0).all()

    nickel = at.plottransitions.add_nlte_pop(transitions.head(1), levels, conditions, (28, 2))
    assert nickel["upper_pop_nlte"].to_list() == [1.0]


def test_transitions_of_an_element_with_nlte_markers_take_the_ion_density_estimators(tmp_path: Path) -> None:
    """Each ion of an element with a negative population takes its nnion_ estimator, as an ion with no NLTE row does.

    An older ARTIS wrote negative populations as markers for an element with no NLTE solution. The command summed them.
    """
    nltepops = pl.DataFrame({
        "timestep": [0] * 5,
        "modelgridindex": [0] * 5,
        "Z": [26, 26, 26, 28, 28],
        "ion_stage": [2, 2, 3, 2, 2],
        "level": [0, 1, 0, 0, -1],
        "n_NLTE": [20.0, -1e-16, 3.0, 5.0, 1.0],
    })
    cell = at.plottransitions.CellConditions(
        modelgridindex=0,
        timestep=0,
        time_days=1.0,
        velocity=1000.0,
        estimators={"Te": 5000.0, "TR": 6000.0, "nnion_Fe_II": 100.0, "nnion_Fe_III": 40.0, "nnion_Ni_II": 7.0},
    )
    ionlist = [(26, 2), (26, 3), (28, 2)]
    with mock.patch.object(at.plottransitions, "read_nltepops", return_value=nltepops):
        conditions = at.plottransitions.get_model_conditions(tmp_path, cell, ionlist, [])
    # Ni II keeps its NLTE rows, because the level -1 is a superlevel and not a marker
    assert conditions.ionpopdict == pytest.approx({(26, 2): 100.0, (26, 3): 40.0, (28, 2): 6.0})
    assert conditions.dfnltepops is not None
    assert conditions.dfnltepops["Z"].unique().to_list() == [28]

    # a cell that holds only markers has NLTE output, thus the command does not stop
    with mock.patch.object(at.plottransitions, "read_nltepops", return_value=nltepops.filter(pl.col("Z") == 26)):
        conditions = at.plottransitions.get_model_conditions(tmp_path, cell, ionlist[:2], [])
    assert conditions.ionpopdict == pytest.approx({(26, 2): 100.0, (26, 3): 40.0})


def test_transitions_of_an_lte_timestep_take_the_ion_density_estimators(tmp_path: Path) -> None:
    """Each ion of a cell at an LTE timestep takes the LTE populations of its nnion_ estimator at T_exc.

    ARTIS writes no NLTE row in an LTE timestep, and the command stopped with "No NLTE populations". A later timestep
    with no NLTE row still stops, because the NLTE output then lacks data.
    """
    # the NLTE file of a run with only LTE timesteps holds only its header line, thus each column is text
    headeronly = pl.DataFrame(schema=dict.fromkeys(["modelgridindex", "Z", "ion_stage", "level", "n_NLTE"], pl.String))
    estimators = {"Te": 5000.0, "TR": 6000.0, "TJ": 8000.0, "nnion_Fe_II": 100.0}
    ltecell = at.plottransitions.CellConditions(
        modelgridindex=3, timestep=1, time_days=1.0, velocity=1000.0, estimators=estimators
    )
    nltecell = at.plottransitions.CellConditions(
        modelgridindex=3, timestep=10, time_days=5.0, velocity=1000.0, estimators=estimators
    )
    with (
        mock.patch.object(at.plottransitions, "read_nltepops", return_value=headeronly),
        mock.patch.object(at.plottransitions, "get_num_lte_timesteps", return_value=10),
    ):
        conditions = at.plottransitions.get_model_conditions(tmp_path, ltecell, [(26, 2)], [])
        with pytest.raises(SystemExit):
            at.plottransitions.get_model_conditions(tmp_path, nltecell, [(26, 2)], [])
    assert conditions.ionpopdict == pytest.approx({(26, 2): 100.0})

    levels = pl.DataFrame({"levelindex": [0, 1, 2], "g": [10.0, 8.0, 6.0], "energy_ev": [0.0, 0.1, 1.0]})
    transitions = pl.DataFrame({"upper": [1, 2], "flux_factor": [0.1, 1.0], "upper_pop_Te": [1.0, 1.0]})
    result = at.plottransitions.add_nlte_pop(transitions, levels, conditions, (26, 2))
    # the model has no artisoptions.h, thus T_exc is Te
    boltzmann = levels["g"].to_numpy() * np.exp(-levels["energy_ev"].to_numpy() / K_B_ev_per_K / 5000.0)
    ltepops = 100.0 * boltzmann / boltzmann.sum()
    assert result["upper_pop_nlte"].to_numpy() == pytest.approx(ltepops[1:], rel=1e-12, abs=0.0)
