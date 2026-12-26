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
        0.05310288116652582,
        376.6308457992251,
        422.44175395874163,
        11.763770705279263,
        48.77815890913631,
        1.6248170574153116e-11,
        2.688249763002999e-12,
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


def get_standard_air_index(lambda_vacuum_angstroms: float) -> float:
    """Return the refractive index of standard air of Ciddor (1996, Appl. Opt., 35, 1566), equation 1."""
    wavenumber_sq = (1e4 / lambda_vacuum_angstroms) ** 2  # in micrometre^-2
    return 1.0 + 0.05792105 / (238.0185 - wavenumber_sq) + 0.00167917 / (57.362 - wavenumber_sq)


def test_kurucz_transitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The columns of gfall.dat give each value, and the level energies give the vacuum wavelength of an air value."""
    # the first two lines are from gfall08oct17.dat. They have 21 and 22 words, and a loggf that fills its field joins
    # the wavelength. The third line gives the upper level first, with the negative energy of a predicted level
    endofline = " -0.71 -6.80 -8.00K13Q 0 0  0 0.000  0 0.000                     1330 1109     0"
    level1, level2 = "    1872.600  4.5 d7 a4F    ", "   15844.649  4.5 d7 a2G    "
    (tmp_path / "gfall.dat").write_text(
        "\n".join((
            "",
            f"   715.5174-11.210 26.01{level1}{level2}{endofline}",
            f"   715.5174 -7.944 26.01{level1}{level2}{endofline}",
            f"   715.5174 -7.944 26.01{level2.replace(' 15844', '-15844')}{level1}{endofline}",
            f"   715.5174 -1 944 26.01{level1}{level2}{endofline}",
        )),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    dftransitions, ionlist = at.plottransitions.get_kurucz_transitions([(26, 2)])

    assert ionlist == [(26, 2)]
    assert "skipped 1 lines" in capsys.readouterr().err
    expected_values = {
        "lower_statweight": 10.0,
        "upper_statweight": 10.0,
        "lower_energy_ev": at.constants.hc_in_ev_cm * 1872.6,
        "upper_energy_ev": at.constants.hc_in_ev_cm * 15844.649,
    }
    for colname, expected in expected_values.items():
        assert dftransitions[colname].to_list() == pytest.approx([expected] * 3), colname
    # the shift from air to vacuum is 1.97 Å
    lambda_vacuum = 7155.174 * get_standard_air_index(7157.15)
    assert dftransitions["lambda_angstroms"].to_numpy() == pytest.approx([lambda_vacuum] * 3, rel=0.0, abs=0.01)
    # A_ul = 0.667 g_l f_lu / (g_u lambda^2) with lambda in cm (e.g. Hilborn 1982, Am. J. Phys., 50, 982)
    expected_a = 0.66702 * 10.0 ** np.array([-11.21, -7.944, -7.944]) / 10.0 / (lambda_vacuum * 1e-8) ** 2
    assert dftransitions["A"].to_numpy() == pytest.approx(expected_a, rel=1e-3, abs=0.0)


@pytest.mark.parametrize(
    ("heading", "wavelength"),
    [
        ("Air (nm)", "715.51742"),
        ("Air (Å)", "7155.1742"),
        ("Vac (nm)", "715.71465"),
        ("Vac (Å)", "7157.1465"),
        ("Vac (\u00b5m)", "0.71571465"),
        (None, "7157.1465"),
    ],
)
def test_nist_transitions_take_the_medium_and_the_unit_of_the_heading(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], heading: str | None, wavelength: str
) -> None:
    """The Fe II line of the NIST list has the air wavelength 7155.1742 Å, which is 7157.147 Å in vacuum."""
    lines = [f"{heading} | {heading} |{'|' * 14}"] if heading else []
    lines += [f"   | {wavelength} | : | 1.90e-01 | C+ | 0.23217279 - 1.96448604 | | | | | | | 10 - 10 | M1 | | |"]
    # NIST writes the heading in Latin-1
    (tmp_path / "nist.txt").write_text("\n".join(lines), encoding="latin-1")

    dftransitions = at.plottransitions.get_nist_transitions(tmp_path / "nist.txt")

    lambda_vacuum = 7155.1742 * get_standard_air_index(7157.15)
    assert dftransitions["lambda_angstroms"].to_list() == pytest.approx([lambda_vacuum], rel=0.0, abs=0.01)
    output, warnings = capsys.readouterr()
    assert ("assumes vacuum wavelengths" in warnings) == (heading is None)
    assert ("gives air wavelengths" in output) == (heading is not None and heading.startswith("Air"))


@pytest.mark.parametrize("energies", ["0.23217279 - 1.96448604?", "[0.23217279] - (1.96448604)"])
def test_nist_transitions_take_a_level_energy_with_a_mark(tmp_path: Path, energies: str) -> None:
    """NIST marks the energy of an uncertain, interpolated, or theoretical level."""
    (tmp_path / "nist.txt").write_text(
        f"   | 7155.17 | : | 1.90e-01 | C+ | {energies} | | | | | | | 10 - 10 | M1 | | |", encoding="utf-8"
    )
    row = at.plottransitions.get_nist_transitions(tmp_path / "nist.txt").row(0, named=True)
    assert (row["lower_energy_ev"], row["upper_energy_ev"]) == pytest.approx((0.23217279, 1.96448604))


def test_gaussian_line_profile_is_symmetric() -> None:
    """The window of a line holds the same count of points on each side of the centre."""
    transitions = pl.DataFrame({"lambda_angstroms": [6000.0], "flux_factor": [1.0], "pop": [1.0]})
    args = argparse.Namespace(xmin=5900.0, sigma_v=200.0, gaussian_window=1)
    yvalues = at.plottransitions.generate_ion_spectrum(transitions, np.arange(5900.0, 6101.0, 4.0), "pop", 4.0, args)
    assert np.count_nonzero(yvalues) == 5
    assert yvalues == pytest.approx(yvalues[::-1])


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


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_normalised_spectrum_of_an_ion_with_no_line_stays_zero(
    mockplot: mock.MagicMock, tmp_path: Path, get_plot_xy: Callable[[t.Any], tuple[np.ndarray, np.ndarray]]
) -> None:
    """An ion with no line in the x range has a spectrum of zeros, and --normalised divided it by zero."""
    at.plottransitions.main(
        argsraw=[],
        modelpath=modelpath,
        timedays=300,
        normalised=True,
        xmin=3500,
        xmax=3502,
        outputfile=tmp_path / "trans.pdf",
    )
    peaks = np.array([get_plot_xy(call)[1].max() for call in mockplot.call_args_list])
    assert np.isclose(peaks.min(), 0.0, rtol=0.0, atol=1e-12)
    assert np.allclose(peaks[peaks > 0.0], 1.0)
    assert (peaks > 0.0).any()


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
    (tmp_path / "nlte_0000.out").touch()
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
    with mock.patch.object(at.lines.linecontributions, "read_nltepops", return_value=nltepops):
        conditions = at.plottransitions.get_model_conditions(tmp_path, cell, [(26, 2)], [])
    assert conditions.vardict["T_exc"] == pytest.approx(expected)


def test_transitions_of_an_ion_with_no_nlte_row_take_the_ion_density_estimator(tmp_path: Path) -> None:
    """An ion with no NLTE row takes the LTE populations of its nnion_ estimator at T_exc.

    The command took the sum of the NLTE rows of the ion as its population. ARTIS writes no NLTE row of an element with
    no NLTE solution in the cell. Thus the population of such an ion was zero, and its lines were not in the plot.
    """
    (tmp_path / "artisoptions.h").write_text("constexpr bool LTEPOP_EXCITATION_USE_TJ = true;\n", encoding="utf-8")
    (tmp_path / "nlte_0000.out").touch()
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
    with mock.patch.object(at.lines.linecontributions, "read_nltepops", return_value=nltepops):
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


def test_transitions_of_an_lte_timestep_take_the_ion_density_estimators(tmp_path: Path) -> None:
    """Each ion of a cell at an LTE timestep takes the LTE populations of its nnion_ estimator at T_exc.

    ARTIS writes no NLTE row in an LTE timestep, and the command stopped with "No NLTE populations". A later timestep
    with no NLTE row still stops, because the NLTE output then lacks data.
    """
    # the NLTE file of a run with only LTE timesteps holds only its header line, thus each column is text
    (tmp_path / "nlte_0000.out").touch()
    headeronly = pl.DataFrame(schema=dict.fromkeys(["modelgridindex", "Z", "ion_stage", "level", "n_NLTE"], pl.String))
    estimators = {"Te": 5000.0, "TR": 6000.0, "TJ": 8000.0, "nnion_Fe_II": 100.0}
    ltecell = at.plottransitions.CellConditions(
        modelgridindex=3, timestep=1, time_days=1.0, velocity=1000.0, estimators=estimators
    )
    nltecell = at.plottransitions.CellConditions(
        modelgridindex=3, timestep=10, time_days=5.0, velocity=1000.0, estimators=estimators
    )
    with (
        mock.patch.object(at.lines.linecontributions, "read_nltepops", return_value=headeronly),
        mock.patch.object(at.lines.linecontributions, "get_num_lte_timesteps", return_value=10),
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
