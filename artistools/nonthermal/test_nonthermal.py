import argparse
import io
import json
import math
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import matplotlib.axes as mplax
import numpy as np
import polars as pl
import pytest

import artistools as at

modelpath = at.get_path("testartismodel")


def read_ntstats(ostatfile: Path) -> pl.DataFrame:
    return at.misc.read_wsv(ostatfile, comment_prefix="#", header_from_comment=True)


def test_spencerfano(tmp_path: Path) -> None:
    """Solve the cell of the test model at 300 days, and save the plot of the solution.

    The solution takes the ion populations of the estimators, thus the copy of the model has no nlte_*.out file.
    The command stopped with FileNotFoundError when the model folder held no such file.
    """
    modelcopy = tmp_path / "model"
    modelcopy.mkdir()
    for filepath in modelpath.iterdir():
        if not filepath.name.startswith("nlte_"):
            (modelcopy / filepath.name).symlink_to(filepath)

    pynonthermal = pytest.importorskip("pynonthermal")
    ostatfile = tmp_path / "ntstats.txt"
    with mock.patch.object(
        pynonthermal.SpencerFanoSolver,
        "override_n_e",
        side_effect=pynonthermal.SpencerFanoSolver.override_n_e,
        autospec=True,
    ) as mockoverride:
        at.nonthermal.spencerfano.main(
            argsraw=[],
            modelpath=modelcopy,
            timedays=300,
            makeplot=True,
            npts=200,
            noexcitation=True,
            outputfile=tmp_path,
            ostat=str(ostatfile),
        )

    # 300 days is in timestep 54
    assert len(list(tmp_path.glob("spencerfano_cell00000_ts054_*.pdf"))) == 1
    # the solver takes the nne of the estimators as ARTIS does, and not the sum of the charges of the ions it holds
    estimatornne = at.estimators.read_estimators(modelpath, timestep=54, modelgridindex=0)[54, 0]["nne"]
    mockoverride.assert_called_once()
    assert np.isclose(mockoverride.call_args.args[1], estimatornne, rtol=1e-12, atol=0.0)
    dfstats = read_ntstats(ostatfile)
    assert dfstats["frac_excitation"].item() == 0
    assert dfstats["frac_sum"].item() == pytest.approx(1.0, abs=0.1)


def test_spencerfano_excitation(tmp_path: Path) -> None:
    """Solve a cell as ARTIS does, with the excitation path, and examine what the solver gets.

    - The grid comes from nonthermalspec_*.out of the run, except the npts that the command gives.
    - The top ion of each element in the estimators has no ionisation. Ni has less than 1e-8 of nntot, thus it has no
      ionisation.
    - A lower level of nlte_*.out has its NLTE population.
    - The density of the nuclei includes the top ions. The x_e that the solver printed was 7 percent too large.
    """
    pynonthermal = pytest.importorskip("pynonthermal")
    ostatfile = tmp_path / "ntstats.txt"
    solverclass = pynonthermal.SpencerFanoSolver
    with (
        mock.patch.object(solverclass, "__init__", side_effect=solverclass.__init__, autospec=True) as mockinit,
        mock.patch.object(
            solverclass, "add_ionisation", side_effect=solverclass.add_ionisation, autospec=True
        ) as mockionisation,
        mock.patch.object(
            solverclass, "add_excitation", side_effect=solverclass.add_excitation, autospec=True
        ) as mockexcitation,
    ):
        at.nonthermal.spencerfano.main(argsraw=[], modelpath=modelpath, timedays=300, npts=200, ostat=str(ostatfile))

    gridkwargs = mockinit.call_args.kwargs
    assert (gridkwargs["emin_ev"], gridkwargs["emax_ev"], gridkwargs["npts"]) == pytest.approx((1.0, 999.512, 200))
    # the test model has no artisoptions.h, thus the solver takes the Auger treatment of the ARTIS defaults
    assert (gridkwargs["use_km1993_auger"], gridkwargs["max_auger_electrons"]) == (True, 2)
    assert {call.args[1:3] for call in mockionisation.call_args_list} == {
        (26, 1),
        (26, 2),
        (26, 3),
        (26, 4),
        (27, 2),
        (27, 3),
    }

    solver = mockinit.call_args.args[0]
    nntot = at.estimators.read_estimators(modelpath, timestep=54, modelgridindex=0)[54, 0]["nntot"]
    assert solver.get_n_ion_tot() == pytest.approx(nntot, rel=1e-6)

    dfnltepops = at.nltepops.read_nltepops(modelpath, timestep=54, modelgridindex=0)
    nltepop_fe2_level1 = dfnltepops.filter(pl.col("Z") == 26, pl.col("ion_stage") == 2, pl.col("level") == 1)["n_NLTE"]
    excitationpops_fe2_level1 = {
        call.args[3]
        for call in mockexcitation.call_args_list
        if call.args[1:3] == (26, 2) and call.kwargs["transitionkey"][0] == 1
    }
    # the unpack also checks that each excitation from the level has the same population
    (excitationpop_fe2_level1,) = excitationpops_fe2_level1
    assert np.isclose(excitationpop_fe2_level1, nltepop_fe2_level1.item(), rtol=1e-12, atol=0.0)

    dfstats = read_ntstats(ostatfile)
    assert dfstats["frac_excitation"].item() > 0.0
    assert dfstats["frac_sum"].item() == pytest.approx(1.0, abs=0.1)


def test_spencerfano_uses_lte_only_for_the_element_with_a_negative_population() -> None:
    """Check that a marker in Fe III gives Fe II LTE populations and keeps the superlevel of Co II intact."""
    from artistools.nonthermal import spencerfano

    populations = pl.DataFrame({
        "timestep": [54] * 5,
        "modelgridindex": [0] * 5,
        "Z": [26, 26, 26, 27, 27],
        "ion_stage": [2, 2, 3, 2, 2],
        "level": [0, 1, 1, 0, -1],
        "n_NLTE": [1.0, 2.0, -1.0, 5.0, 3.0],
    })
    with mock.patch("artistools.nltepops.core.read_nltepops_cached", return_value=populations):
        cell = spencerfano.get_artis_cell_data(modelpath, 54, 0, {"Te": 5000.0}, {(26, 2): 3.0, (27, 2): 8.0})
    levels = pl.DataFrame({"levelindex": [0, 1], "energy_ev": [0.0, 1.0], "g": [1.0, 1.0]})
    assert spencerfano.get_artis_lower_level_pops(cell, levels, 26, 2) is None
    assert spencerfano.get_artis_lower_level_pops(cell, levels, 27, 2) == pytest.approx({0: 5.0, 1: 3.0})


def test_spencerfano_level_pops_sample_excitation_at_midpoints() -> None:
    """Sample the cross section above the threshold in the first eligible bin."""
    pynonthermal = pytest.importorskip("pynonthermal")
    transitions = pl.LazyFrame({
        "lower": [0],
        "upper": [1],
        "collstr": [1.0],
        "forbidden": [0],
        "lower_g": [1],
        "epsilon_trans_ev": [2.25],
    })
    with pynonthermal.SpencerFanoSolver(emin_ev=1.0, emax_ev=10.0, npts=10) as sf:
        at.nonthermal.spencerfano.add_ion_excitation_with_level_pops(
            sf, transitions, Z=26, ion_stage=2, levelpops={0: 1.0}, maxnlevelsupper=2
        )
        xs = sf.excitationlists[26, 2][0, 1].xs_vec

    # The 2.0 eV left edge is below the threshold, but the 2.5 eV midpoint is above it.
    assert xs[0] == pytest.approx(0.0, abs=1e-30)
    assert xs[1] > 0.0


def test_spencerfano_lower_level_pops_follow_artis(capsys: pytest.CaptureFixture[str]) -> None:
    """The levels of the superlevel share its population, and a file with a missing level gives a clear error."""
    T_exc = 5000.0
    dflevels = pl.DataFrame({"levelindex": [0, 1, 2, 3], "energy_ev": [0.0, 1.0, 2.0, 2.5], "g": [1.0, 3.0, 5.0, 7.0]})
    dfnltepops = pl.DataFrame({
        "modelgridindex": [0, 0, 0],
        "Z": [26, 26, 26],
        "ion_stage": [2, 2, 2],
        "level": [0, 1, -1],
        "n_NLTE": [10.0, 4.0, 2.0],
    })
    artiscell = at.nonthermal.spencerfano.ArtisCellData(
        topionstages={},
        dfnltepops=dfnltepops,
        T_exc=T_exc,
        maxnlevelslower=3,
        maxnlevelsupper=4,
        use_km1993_auger=False,
        max_auger_electrons=0,
    )
    levelpops = at.nonthermal.spencerfano.get_artis_lower_level_pops(artiscell, dflevels, 26, 2)
    boltzmannfactor = 7.0 / 5.0 * math.exp(-0.5 / at.constants.K_B_ev_per_K / T_exc)
    assert levelpops == pytest.approx({0: 10.0, 1: 4.0, 2: 2.0 / (1.0 + boltzmannfactor)})

    damagedcell = artiscell._replace(dfnltepops=dfnltepops.with_columns(level=pl.Series([0, 2, -1])))
    with pytest.raises(SystemExit):
        at.nonthermal.spencerfano.get_artis_lower_level_pops(damagedcell, dflevels, 26, 2)
    assert "no population for these levels of Fe II, but they hold a higher level: 1" in capsys.readouterr().err


def test_spencerfano_ostat_takes_a_changing_ion_list(tmp_path: Path) -> None:
    """A -vary x_e sweep changes the list of ions from one step to the next, thus -ostat gives a column to each ion.

    The file named the ions of the first step, and a later step with another list stopped the command.
    """
    ostatfile = tmp_path / "ntstats.txt"
    at.nonthermal.spencerfano.main(
        argsraw=[], composition="Fe", x_e=0.001, vary="x_e", npts=50, noexcitation=True, ostat=str(ostatfile)
    )

    dfstats = read_ntstats(ostatfile)
    assert dfstats.height == 9
    assert {"frac_ionization_FeI", "frac_ionization_FeII", "frac_ionization_FeXI"} <= set(dfstats.columns)
    # an ion that a step does not hold takes zero, e.g. Fe I at the highest electron fraction
    assert dfstats["frac_ionization_FeI"][-1] == 0
    assert dfstats["frac_ionization_FeXI"][-1] > 0.0

    # the heating, the ionisation, and the excitation take all of the deposited energy. The grid of this
    # test holds 50 points only, thus the sum of the fractions differs from 1.0 by up to ten percent
    assert dfstats["frac_sum"].to_numpy() == pytest.approx(1.0, abs=0.1)


def test_spencerfano_sweep_of_emin_writes_the_steps_below_the_ionisation_potential(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The solver takes no emin above an ionisation potential, and the command then stopped with no -ostat file."""
    ostatfile = tmp_path / "ntstats.txt"
    at.nonthermal.spencerfano.main(
        argsraw=[], composition="Fe", vary="emin", emin=2, npts=50, noexcitation=True, ostat=str(ostatfile)
    )
    # the lowest ionisation potential of Fe III is 34.75 eV
    assert read_ntstats(ostatfile)["emin"].to_list() == [2, 4, 8, 16, 32]
    assert "stops after 5 of 9 steps" in capsys.readouterr().err


def test_run_energy_grid_counts_each_energy_one_time() -> None:
    """ARTIS wrote the spectrum of each iteration before 2017-12-06, thus npts was a multiple of the correct value."""
    from artistools.nonthermal import spencerfano

    dfspec = at.misc.read_rank_outputfiles(modelpath, "nonthermalspec_{mpirank:04d}.out", timestep=54, modelgridindex=0)
    with mock.patch.object(spencerfano, "read_rank_outputfiles", return_value=pl.concat([dfspec] * 3)):
        rungrid = spencerfano.get_run_energy_grid(modelpath, timestep=54, modelgridindex=0)
    assert rungrid == pytest.approx((1.0, 999.512, 2048))


@pytest.mark.parametrize("x_e", [0.0, 0.01, 0.5, 1.0, 1.5, 2.0, 3.7, 26.0])
def test_ionpops_for_electronfraction(x_e: float) -> None:
    """The ion populations must average to x_e free electrons per nucleus, for x_e above one as well as below.

    x_e = N_e / N_ions is not capped at one: a nucleus ionised k times releases k electrons, so x_e = 2 is a
    doubly-ionised plasma. Splitting the nuclei only between the neutral and singly-ionised stages could not
    represent that, and gave a negative neutral population for x_e > 1.
    """
    from artistools.nonthermal.spencerfano import ionpops_for_electronfraction

    atomic_number = 26
    nntot = 3.0
    ionpopdict = ionpops_for_electronfraction(atomic_number, x_e, nntot)

    assert all(pop >= 0.0 for pop in ionpopdict.values()), "a population cannot be negative"
    assert sum(ionpopdict.values()) == pytest.approx(nntot), "every nucleus must be in some ion stage"

    # ion stage 1 is neutral, so a nucleus in stage n has released n - 1 electrons
    n_e = sum((ion_stage - 1) * pop for (_, ion_stage), pop in ionpopdict.items())
    assert n_e / nntot == pytest.approx(x_e)


def test_spencerfano_makeplot_with_element_composition(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """--makeplot with a non-ARTIS -composition names the plot file after the element.

    The default file name holds a timestep field and a time field, which stay None without an
    ARTIS model. Thus the format stopped with TypeError before this test existed.

    The table of --write-data gives the energy of each channel, thus its integral is the fraction of the solution.
    """
    ostatfile = tmp_path / "ntstats.txt"
    at.nonthermal.spencerfano.main(
        argsraw=[],
        composition="He",
        x_e=0.5,
        makeplot=True,
        npts=200,
        noexcitation=True,
        outputfile=tmp_path,
        ostat=str(ostatfile),
        write_data=True,
    )

    assert (tmp_path / "spencerfano_He.pdf").is_file()
    dfsolution = read_data_file(tmp_path / "spencerfano_He.txt")
    assert dfsolution.height == 200
    energystep_ev = dfsolution["energy_ev"][1] - dfsolution["energy_ev"][0]
    frac_ionization = dfsolution["d_frac_ionization_per_ev"].sum() * energystep_ev
    assert frac_ionization == pytest.approx(read_ntstats(ostatfile)["frac_ionization"].item(), abs=1e-3)


def test_spencerfano_solves_an_ion_stage_above_xx(tmp_path: Path) -> None:
    """An electron fraction above 19 gives an ion stage above XX.

    The table of roman numerals stopped at XX, and the statistics row named each ion with a roman numeral. Thus the
    command stopped with an IndexError after the solution.

    The sweep of x_e stops at atomic_number - 1, because a higher x_e gives only the bare nucleus. The sweep
    multiplied the start value by ten at each half step, thus the default start of 2 went above 26.
    """
    # the default sweep of iron runs from x_e 2 to 25, thus its last step holds Fe XXVI alone
    sweepstatfile = tmp_path / "sweepstats.txt"
    at.nonthermal.spencerfano.main(
        argsraw=[], composition="Fe", vary="x_e", npts=50, noexcitation=True, ostat=str(sweepstatfile)
    )
    x_e_sweep = read_ntstats(sweepstatfile)["x_e"]
    assert x_e_sweep[0] == pytest.approx(2.0)
    assert x_e_sweep[-1] == pytest.approx(25.0)

    ostatfile = tmp_path / "ntstats.txt"
    at.nonthermal.spencerfano.main(
        argsraw=[], composition="Fe", x_e=21, npts=50, noexcitation=True, ostat=str(ostatfile)
    )
    # x_e 21 puts every nucleus of iron in ion stage 22
    dfstats = read_ntstats(ostatfile)
    assert dfstats["frac_ionization_FeXXII"].item() > 0.0


def test_spencerfano_skips_a_bare_nucleus(tmp_path: Path) -> None:
    """A bare nucleus has no bound electron, thus the solver holds no ionisation of it, as in ARTIS.

    pynonthermal raises a ValueError for a bare nucleus, thus -composition He with x_e above 1 stopped.
    """
    ostatfile = tmp_path / "ntstats.txt"
    at.nonthermal.spencerfano.main(
        argsraw=[], composition="He", x_e=1.5, npts=50, noexcitation=True, ostat=str(ostatfile)
    )
    dfstats = read_ntstats(ostatfile)
    assert dfstats["frac_ionization_HeIII"].item() == pytest.approx(0.0)
    assert dfstats["frac_ionization_HeII"].item() > 0.0


@pytest.mark.parametrize(
    ("artisoptions", "expected"),
    [
        ({}, (True, 2)),
        ({"NT_MAX_AUGER_ELECTRONS": "3", "SF_AUGER_CONTRIBUTION_ON": "true"}, (True, 3)),
        ({"NT_MAX_AUGER_ELECTRONS": "0", "SF_AUGER_CONTRIBUTION_ON": "true"}, (False, 0)),
        ({"NT_MAX_AUGER_ELECTRONS": "2", "SF_AUGER_CONTRIBUTION_ON": "false"}, (False, 2)),
    ],
)
def test_auger_treatment_follows_artisoptions(artisoptions: dict[str, str], expected: tuple[bool, int]) -> None:
    """Give the solver the Auger electrons only if ARTIS reads the Auger data and adds them to the source term."""
    from artistools.nonthermal.spencerfano import get_artis_auger_treatment

    assert get_artis_auger_treatment(artisoptions) == expected


def test_ntlepton_deposition_rate_density_follows_artis() -> None:
    """ARTIS normalises the solution with the deposition of the gamma rays, the positrons, and the electrons.

    The command took heating_dep, which holds only the heating part of that rate, and the alpha deposition.
    """
    from artistools.nonthermal.spencerfano import get_ntlepton_deposition_rate_density

    newermodel = {
        "deposition_gamma": 2.0e-10,
        "deposition_positron": 1.0e-10,
        "deposition_electron": 5.0e-11,
        "deposition_alpha": 2.5e-11,
        "total_dep": 3.75e-10,
        "heating_dep": 3.0e-10,
    }
    assert get_ntlepton_deposition_rate_density(newermodel) == pytest.approx(3.5e-10, rel=1e-12)

    # a model from an older ARTIS version gives no rate for each particle, and its total_dep is the rate that ARTIS used
    oldermodel = {"total_dep": 7.7e-10, "heating_dep": 6.5e-10}
    assert get_ntlepton_deposition_rate_density(oldermodel) == pytest.approx(7.7e-10, rel=1e-12)
    assert get_ntlepton_deposition_rate_density({"heating_dep": 6.5e-10}) is None


def test_spencerfano_takes_the_deposition_of_the_cell() -> None:
    """The solution of a cell takes total_dep of a model from an older ARTIS version, and not heating_dep."""
    from artistools.nonthermal import spencerfano

    parser = argparse.ArgumentParser()
    spencerfano.addargs(parser)
    args = parser.parse_args(["-timedays", "300"])
    conditions = spencerfano.get_artis_conditions(args, modelpath)

    estim = at.estimators.read_estimators(modelpath, timestep=54, modelgridindex=0)[54, 0]
    assert estim["heating_dep"] < 0.9 * estim["total_dep"]
    assert conditions.deposition_density_ev == pytest.approx(estim["total_dep"] / at.constants.EV_to_erg, rel=1e-9)


def test_spencerfano_stops_with_a_message_for_a_cell_of_no_deposition(capsys: pytest.CaptureFixture[str]) -> None:
    """The first timestep of the test model has no deposition, and the solver needs a positive rate."""
    with pytest.raises(SystemExit):
        at.nonthermal.spencerfano.main(argsraw=[], modelpath=modelpath, timestep=0, npts=50, noexcitation=True)

    assert "deposition rate of 0.0 erg/s/cm3 at timestep 0" in capsys.readouterr().err


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_ntstats_plot_shows_the_parameter_of_the_sweep(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """A sweep of npts keeps x_e, thus the plot takes npts as the horizontal axis.

    The axis was always x_e, thus every step of such a sweep took one position.
    """
    from artistools.nonthermal.spencerfano import write_ntstats_file

    nptsvalues = [50, 100, 200]
    ostatfile = tmp_path / "ntstats.txt"
    write_ntstats_file(
        ostatfile,
        [
            {
                "emin": 0.1,
                "emax": 16000.0,
                "npts": npts,
                "x_e": 0.5,
                "frac_sum": 1.0,
                "frac_excitation": 0.0,
                "frac_ionization": 0.2,
                "frac_heating": 0.8,
            }
            for npts in nptsvalues
        ],
    )

    at.nonthermal.spencerfano.main(argsraw=[], plotstats=str(ostatfile))

    xarr = np.asarray(mockplot.call_args_list[0][0][1], dtype=float)
    assert np.allclose(xarr, [math.log10(npts) for npts in nptsvalues])
    assert ostatfile.with_suffix(".pdf").is_file()


def test_spencerfano_write_data_without_a_plot_gives_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--write-data gives the data of a plot, thus a command with no plot must say that it writes no file."""
    at.nonthermal.spencerfano.main(
        argsraw=[], composition="Fe", x_e=0.5, npts=50, noexcitation=True, outputfile=tmp_path, write_data=True
    )

    assert "--write-data gives the data of a plot" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_spencerfano_quiet_keeps_the_energy_fractions(capsys: pytest.CaptureFixture[str]) -> None:
    """--quiet hides the progress messages, and the energy fractions are the product of the command.

    The command printed the fractions with print, thus --quiet removed them.
    """
    import artistools.__main__

    artistools.__main__.main(
        argsraw=["spencerfano", "-composition", "Fe", "-x_e", "0.5", "-npts", "50", "--noexcitation", "--quiet"]
    )

    stdout = capsys.readouterr().out
    assert "frac_heating" in stdout
    assert "frac_sum" in stdout
    # the analysis of the solver is a progress message
    assert "Reading" not in stdout
    assert len(stdout.strip().splitlines()) == 1


@pytest.mark.parametrize("outputformat", ["text", "json", "csv"])
@pytest.mark.parametrize(
    ("outputflags", "hastable"),
    [
        (("--ostat", "ntstats.txt"), True),
        (("--makeplot",), True),
        (("--ostat", "ntstats.txt", "--makeplot"), True),
        # no table follows, thus the line of the energy fractions is the product
        ((), False),
    ],
)
def test_spencerfano_print_data_gives_the_table_or_the_energy_fractions(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    outputflags: tuple[str, ...],
    hastable: bool,
    outputformat: str,
) -> None:
    """A parser reads the table, thus the line of the energy fractions stays out of the standard output."""
    import artistools.__main__

    # --ostat takes its path from the current folder
    monkeypatch.chdir(tmp_path)
    artistools.__main__.main(
        argsraw=[
            "spencerfano",
            *("--composition", "Fe", "--x-e", "0.5", "--npts", "50", "--noexcitation"),
            *("-o", str(tmp_path), "--print-data", "--output-format", outputformat, *outputflags),
        ]
    )

    captured = capsys.readouterr()
    energyfractions = "x_e 0.5: frac_heating"
    assert (energyfractions in captured.out) == (not hastable)
    assert (energyfractions in captured.err) == hastable
    if hastable:
        if outputformat == "json":
            dftable = pl.DataFrame(next(iter(json.loads(captured.out).values())))
        else:
            # the text output can hold a second table, thus the test reads the first row alone
            headerandrow = "\n".join(captured.out.splitlines()[:2])
            dftable = pl.read_csv(io.StringIO(headerandrow), separator="," if outputformat == "csv" else " ")
        assert dftable["energy_ev" if "--makeplot" in outputflags else "frac_heating"].gt(0.0).any()
