import shutil
import typing as t
from pathlib import Path

import pytest

import artistools as at

modelpath = at.get_path("testdata") / "testmodel"
modelpath_classic_3d = at.get_path("testdata") / "test-classicmode_3d"


def test_describe_counts_the_cells_and_the_rank_files_of_each_run_folder(capsys: pytest.CaptureFixture[str]) -> None:
    """The summary must count the cells with matter and the rank files of all the job folders, e.g. job0 and job1."""
    import artistools.__main__

    artistools.__main__.main(argsraw=["describe", str(modelpath_classic_3d), "--quiet"])
    output = capsys.readouterr().out
    assert "1000 cells, 695 cells with matter" in output
    assert "timesteps: 30, from 3.000 to 8.000 days" in output
    assert "job folders with estimators: job0, job1" in output
    assert "estimators: 4 rank files" in output
    assert "nlte: 0 rank files" in output
    assert "Fe I to Fe V" in output
    assert "direction bins: 100 tables in light_curve_res.out = 10 cos θ bins times 10 φ bins" in output
    # the model folder of the classic-mode 3D test holds artisoptions.h and no folder artis
    assert "temperature limits: MINTEMP = 3500.; MAXTEMP = 140000." in output
    # an old ARTIS gave a different name to an option, e.g. NT_ON and not NT_SCHEME
    assert "non-thermal: NT_ON = false" in output
    assert "ARTIS of job folder job0: v2023.10-106-gfcb7e2c (branch develop)" in output


def test_describe_gives_the_effect_of_the_physics_options() -> None:
    """The ion balance of a kilonova model with FORCE_SAHA_ION_BALANCE is Saha at Te, and not the rate balance.

    The effect of the options must follow the code of ARTIS, thus each case here comes from ltepop.cc and
    update_packets.cc.
    """
    from artistools.describemodel import get_option_effects

    kilonova = {
        "ION_NLEVELS_EXCITED_NLTE": "(int element_z, int ionstage) { return 0; }",
        "FORCE_SAHA_ION_BALANCE": "(int element_z) { return true; }",
        "NT_SCHEME": "NonThermalScheme::NT_OFF",
        "PARTICLE_THERMALISATION_SCHEME": "ParticleThermalisationScheme::BARNES",
    }
    assert get_option_effects("NLTE", kilonova) == [
        "the ion balance of each element is the Saha equation at Te",
        "no level is NLTE, thus the levels of an ion follow the Boltzmann distribution",
    ]
    assert get_option_effects("non-thermal", kilonova) == [
        "ARTIS gives no non-thermal ionisation and no non-thermal excitation"
    ]
    thermalisation = get_option_effects("thermalisation", kilonova)
    assert "belong to the time step before their row" in thermalisation[0]
    assert "Barnes et al. (2016)" in thermalisation[1]

    # a condition in the function of an option gives no claim about its effect
    nebular = {
        "ION_NLEVELS_EXCITED_NLTE": "(int element_z, int ionstage) { if (element_z == 26) { return 80; } return 0; }",
        "FORCE_SAHA_ION_BALANCE": "(int element_z) { if (element_z == 1) { return true; } return false; }",
        "INSTANT_PARTICLE_DEPOSITION": "true",
    }
    nebulareffects = get_option_effects("NLTE", nebular)
    assert "the Saha equation at Te to the ion balance of some elements" in nebulareffects[0]
    assert "rate equations of the NLTE levels" in nebulareffects[1]
    assert "analytic" in get_option_effects("thermalisation", nebular)[0]

    # an ARTIS of 2023 ignores LEVEL_IS_NLTE if NLTE_POPS_ON is false
    nlteoff = {
        "NLTE_POPS_ON": "false",
        "LEVEL_IS_NLTE": "(int element_z, int ionstage, int level) { return level <= 80; }",
    }
    assert get_option_effects("NLTE", nlteoff) == [
        "the ratio of two ions comes from the balance of the ionisation and the recombination",
        "no level is NLTE, thus the levels of an ion follow the Boltzmann distribution",
    ]
    assert "rate equations" in get_option_effects("NLTE", nlteoff | {"NLTE_POPS_ON": "true"})[0]

    # ARTIS removed MULTIBIN_RADFIELD_MODEL_ON on 2026-10-18, and the first timestep then turns the fits on
    for radfieldoptions, hasfits in (
        ({"MULTIBIN_RADFIELD_FIRST_TIMESTEP": "12"}, True),
        ({"MULTIBIN_RADFIELD_FIRST_TIMESTEP": "std::nullopt"}, False),
        ({"MULTIBIN_RADFIELD_MODEL_ON": "false", "FIRST_NLTE_RADFIELD_TIMESTEP": "12"}, False),
        ({"MULTIBIN_RADFIELD_MODEL_ON": "false", "MULTIBIN_RADFIELD_FIRST_TIMESTEP": "12"}, False),
    ):
        assert any("each frequency bin" in text for text in get_option_effects("radiation field", radfieldoptions)) == (
            hasfits
        )

    detailedestimators = {"DETAILED_BF_ESTIMATORS_FIRST_TIMESTEP": "13"}
    assert "in place of the radiation field" in get_option_effects("estimators", detailedestimators)[0]
    assert not get_option_effects("estimators", detailedestimators | {"DETAILED_BF_ESTIMATORS_ON": "false"})
    assert get_option_effects("estimators", {"DETAILED_BF_ESTIMATORS_ON": "true"})


def test_describe_names_the_packets_files_of_an_earlier_run_with_more_ranks(tmp_path: Path) -> None:
    """The count took the ranks of input.txt alone, thus it said nothing of the packets of an earlier run with more."""
    from artistools.describemodel import get_output_lines

    shutil.copy(modelpath_classic_3d / "input.txt", tmp_path / "input.txt")
    nprocs = at.misc.get_nprocs(tmp_path)
    (tmp_path / "100.slurm").mkdir()
    for rank in [*range(nprocs), nprocs + 1]:
        (tmp_path / "100.slurm" / f"packets00_{rank:04d}.out").write_text("", encoding="utf-8")

    lines = get_output_lines(tmp_path)
    assert any(line.startswith(f"packets: {nprocs} rank files") for line in lines)
    assert "  1 more packets files have a rank above the ranks of input.txt" in "\n".join(lines)

    # the search stopped at the model folder when it held every rank, thus the count missed the job folder
    for rank in range(nprocs):
        (tmp_path / "100.slurm" / f"packets00_{rank:04d}.out").rename(tmp_path / f"packets00_{rank:04d}.out")
    lines = get_output_lines(tmp_path)
    assert "  1 more packets files have a rank above the ranks of input.txt" in "\n".join(lines)

    # a second earlier run with the same rank gave one rank number, and the count gave one file for the two
    (tmp_path / "200.slurm").mkdir()
    (tmp_path / "200.slurm" / f"packets00_{nprocs + 1:04d}.out").write_text("", encoding="utf-8")
    assert "  2 more packets files have a rank above the ranks of input.txt" in "\n".join(get_output_lines(tmp_path))


def test_run_versions_follow_the_runs_and_leave_out_a_copied_log(tmp_path: Path) -> None:
    """A copy of the log of an earlier run in the model folder came last, thus the catalog gave its old version."""
    from artistools.catalog import get_version_columns
    from artistools.describemodel import get_run_versions

    timestepline = "timestep {}: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n"
    for foldername, version, firsttimestep in [("200.slurm", "newbuild", 10), ("100.slurm", "oldbuild", 0)]:
        (tmp_path / foldername).mkdir()
        (tmp_path / foldername / "output_0-0.txt").write_text(
            f"git version: {version}\n{timestepline.format(firsttimestep)}", encoding="utf-8"
        )
    shutil.copy(tmp_path / "100.slurm" / "output_0-0.txt", tmp_path / "output_0-0.txt")

    assert list(get_run_versions(tmp_path)) == ["100.slurm", "200.slurm"]
    assert get_version_columns(tmp_path) == {"artis_version": "newbuild"}

    # the log of the last run gives no version, and the catalog gave the version of the run before it
    (tmp_path / "300.slurm").mkdir()
    (tmp_path / "300.slurm" / "output_0-0.txt").write_text(timestepline.format(20), encoding="utf-8")
    assert list(get_run_versions(tmp_path)) == ["100.slurm", "200.slurm", "300.slurm"]
    assert get_version_columns(tmp_path) == {"artis_version": None}


def test_describe_counts_the_direction_bins_of_the_file(tmp_path: Path) -> None:
    """ARTIS sets MABINS when it compiles, and the summary gave the 100 bins of artistools for a file of 2 bins."""
    from artistools.describemodel import get_selection_lines

    (tmp_path / "light_curve_res.out").write_text("1.0 1.0 1.0\n2.0 1.0 1.0\n" * 2, encoding="utf-8")
    (selectionline,) = [line for line in get_selection_lines(tmp_path) if "direction bins" in line]
    assert "direction bins: 2 tables in light_curve_res.out, and artistools gives the angles of 100 bins" in (
        selectionline
    )
    assert "selects bin N of 0 to 1," in selectionline


def test_describe_names_an_element_with_no_ions(tmp_path: Path) -> None:
    """ARTIS accepts an element with nions 0 and the ion stages 0, and the summary stopped with an IndexError."""
    from artistools.describemodel import get_ion_lines

    (tmp_path / "compositiondata.txt").write_text(
        "2\n0\n0\n2  0  0  0  -1 0.0 4.\n6  4  1  4  -1 0.0 12.0107\n", encoding="utf-8"
    )
    assert get_ion_lines(tmp_path) == [
        "ions (ARTIS cannot ionise an element above its top ion):",
        "  He: no ions",
        "  C I to C IV",
    ]


def test_describe_finds_the_light_curve_in_a_run_folder(tmp_path: Path) -> None:
    """A run on a cluster writes light_curve.out into its job folder, and the summary searched only the model folder.

    The light curve reader searches the job folders, and scan_deposition reads only the model folder.
    """
    from artistools.describemodel import get_output_lines

    modelfolder = tmp_path / "model"
    (modelfolder / "12411848.slurm").mkdir(parents=True)
    shutil.copy(modelpath / "input.txt", modelfolder / "input.txt")
    (modelfolder / "12411848.slurm" / "light_curve.out").write_text("1.0 2.0 3.0\n", encoding="utf-8")
    (modelfolder / "12411848.slurm" / "deposition.out").write_text("1.0 2.0 3.0\n", encoding="utf-8")

    lines = get_output_lines(modelfolder)
    assert "light_curve.out: 12411848.slurm/light_curve.out (read with: artistools plotlightcurves)" in lines
    assert "deposition.out: none" in lines

    # a run can join the estimator files of its ranks into one file, and the summary counted the rank files alone
    allranksmodel = tmp_path / "allranksmodel"
    (allranksmodel / "12411848.slurm").mkdir(parents=True)
    shutil.copy(modelpath / "input.txt", allranksmodel / "input.txt")
    (allranksmodel / "12411848.slurm" / "estimators_allranks.out").write_text(
        "timestep 0 modelgridindex 0 TR 2000 Te 3000 W 1 TJ 2000 nne 1.0e5\n\n", encoding="utf-8"
    )
    lines = get_output_lines(allranksmodel)
    assert any(
        line.startswith("estimators: 0 rank files, 1 files of all ranks (estimators_allranks.out) (read with:")
        for line in lines
    )


def test_commands_find_the_estimators_of_a_classic_model(tmp_path: Path) -> None:
    """The commands reported no estimators for a classic model, and they took an input check as a job folder.

    check_restarts said that a classic model with a log in one of its two job folders has no restart.
    """
    from artistools.cache import make_estimator_caches
    from artistools.check import check_restarts
    from artistools.check import check_temperature_limits
    from artistools.describemodel import get_model_summary

    sourcefolder = at.get_path("testdata") / "test-classicmode_1d"
    shutil.copytree(sourcefolder, tmp_path, dirs_exist_ok=True)
    (tmp_path / "artisoptions.h").write_text(
        "constexpr double MINTEMP = 3500.;\nconstexpr double MAXTEMP = 140000.;\n", encoding="utf-8"
    )
    (tmp_path / "inputcheck").mkdir()
    (tmp_path / "inputcheck" / "output_0-0.txt").write_text("git version: v2026.12\n", encoding="utf-8")

    summary = "\n".join(get_model_summary(tmp_path))
    assert "job folders with estimators: 32086771.slurm\n" in summary
    assert "estimators: 3 rank files in the format of the classic ARTIS code (read with: artistools plot" in summary
    assert "deposition; check" not in summary
    assert "estimator variables: plotestimators --listvariables" in summary
    assert "inputcheck" not in summary + check_restarts(tmp_path)[1]
    assert "are at MINTEMP = 3500 K" in check_temperature_limits(tmp_path)[1]
    assert "classic ARTIS code have no cache" in (make_estimator_caches(tmp_path) or "")

    (tmp_path / "99999999.slurm").mkdir()
    (tmp_path / "99999999.slurm" / "estimators_0000.out").write_text("0 1.0\n", encoding="utf-8")
    assert "32086771.slurm, 99999999.slurm" in check_restarts(tmp_path)[1]


def test_describe_continues_after_a_damaged_estimator_file(tmp_path: Path) -> None:
    """A job that stopped in its first timestep can leave an empty compressed file, and describe gave no summary."""
    from artistools.check import check_restarts
    from artistools.describemodel import get_model_summary

    sourcefolder = at.get_path("testdata") / "test-classicmode_1d"
    shutil.copytree(sourcefolder, tmp_path, ignore=shutil.ignore_patterns("*.slurm"), dirs_exist_ok=True)
    (tmp_path / "job_from_ts0000").mkdir()
    (tmp_path / "job_from_ts0000" / "output_0-0.txt").write_text("git version: v2026.12\n", encoding="utf-8")
    # an empty .zst file gives no error with the zstandard package of Python 3.13, thus the test uses .xz
    (tmp_path / "job_from_ts0000" / "estimators_0000.out.xz").touch()

    summary = "\n".join(get_model_summary(tmp_path))
    assert "artistools cannot read an estimator file: " in summary
    assert "estimators_0000.out.xz ends before the end" in summary
    assert "packets: " in summary
    assert "estimator variables" not in summary
    assert "job_from_ts0000" in check_restarts(tmp_path)[1]


def test_commands_leave_out_the_classic_estimators_of_a_nested_model(tmp_path: Path) -> None:
    """The check of the temperature limits gave Te of a classic model in a subfolder as the result of its parent."""
    from artistools.check import check_temperature_limits
    from artistools.estimators.estimators_classic import get_classic_estimator_files

    sourcefolder = at.get_path("testdata") / "test-classicmode_1d"
    nestedmodelfolder = tmp_path / "lowres_test"
    shutil.copytree(sourcefolder, tmp_path, ignore=shutil.ignore_patterns("*.slurm"), dirs_exist_ok=True)
    shutil.copytree(sourcefolder, nestedmodelfolder, ignore=shutil.ignore_patterns("*.slurm"))
    shutil.copytree(sourcefolder / "32086771.slurm", nestedmodelfolder, dirs_exist_ok=True)
    (tmp_path / "artisoptions.h").write_text("constexpr double MINTEMP = 3500.;\n", encoding="utf-8")

    assert get_classic_estimator_files(nestedmodelfolder)
    assert check_temperature_limits(tmp_path) == ("not checked", "the model has no estimator files")


def test_describe_compares_the_settings_of_two_models(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The table must give each setting that differs, and no row for a rename or for a new text of the same value."""
    import json

    import artistools.__main__

    oldoptions = """
        constexpr int MPKTS = 100000;
        constexpr int TABLESIZE = 100;
        constexpr double nu_upper_superbin = CLIGHT / (10e-8);
        constexpr double MINTEMP = 3500.;
        constexpr bool INSTANT_PARTICLE_DEPOSITION = true;
        constexpr auto GAMMA_THERMALISATION_SCHEME = ThermalisationScheme::BARNES;
        constexpr bool FORCE_SAHA_ION_BALANCE(int element_z) { return false; }
        constexpr bool SINGLE_GROUND_LEVEL = false;
    """
    newoptions = """
        constexpr std::int64_t NUM_PACKETS = 100'000;
        constexpr int RATECOEFF_TABLESIZE = 1e2;
        constexpr double RADFIELDBINS_T_E_SUPERBIN_NU_MAX = (CLIGHT / 10e-8);
        constexpr double MINTEMP = 500.;  // a lower limit
        constexpr ParticleThermalisationScheme PARTICLE_THERMALISATION_SCHEME =
            ParticleThermalisationScheme::BARNES;
        constexpr GammaThermalisationScheme GAMMA_THERMALISATION_SCHEME = GammaThermalisationScheme::BARNES;
        constexpr bool FORCE_SAHA_ION_BALANCE(int element_z) {
          return false;  // no element
        }
    """
    composition = "{}\n0\n0\n26 5 1 5 -1 0.0 55.8\n{}"
    cobalt = "27 3 2 4 -1 0.0 58.9\n"
    # the two model folders have one name, thus the table needs the paths as its headings
    folders = [tmp_path / parent / "model" for parent in ("old", "new")]
    for folder, options, compositiontext in zip(
        folders, (oldoptions, newoptions), (composition.format(2, cobalt), composition.format(1, "")), strict=True
    ):
        folder.mkdir(parents=True)
        shutil.copy(modelpath / "model.txt", folder)
        shutil.copy(modelpath / "input.txt", folder)
        (folder / "artisoptions.h").write_text(options, encoding="utf-8")
        (folder / "compositiondata.txt").write_text(compositiontext, encoding="utf-8")

    def get_comparison(*paths: Path) -> dict[str, t.Any]:
        artistools.__main__.main(argsraw=["describe", *map(str, paths), "--output-format", "json", "--quiet"])
        comparison: dict[str, t.Any] = json.loads(capsys.readouterr().out)
        return comparison

    comparison = get_comparison(*folders)
    assert [tuple(row.values()) for row in comparison["rows"]] == [
        ("compositiondata.txt", "ions of Co", "Co II to Co IV", "not in the model"),
        ("artisoptions.h", "NUM_PACKETS", "MPKTS = 100000", "100'000"),
        ("artisoptions.h", "MINTEMP", "3500.", "500."),
        ("artisoptions.h", "PARTICLE_THERMALISATION_SCHEME", "INSTANT_PARTICLE_DEPOSITION = true", "BARNES"),
        ("artisoptions.h", "SINGLE_GROUND_LEVEL", "false", "unknown"),
    ]
    assert list(comparison["rows"][0]) == ["source", "setting", *map(str, folders)]
    assert "not compared: ARTIS version, because the two models give none" in comparison["comments"]

    (folders[1] / "artisoptions.h").unlink()
    comparison = get_comparison(*folders)
    assert {row[str(folders[1])] for row in comparison["rows"] if row["source"] == "artisoptions.h"} == {"unknown"}
    assert any(line.startswith("not compared: artisoptions.h") for line in comparison["comments"])


def test_describe_compares_the_start_of_each_timestep_and_keeps_the_columns_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two grids with one count and range can have different timesteps, and a model can have the name of a column."""
    from artistools.describemodel import get_model_comparison

    monkeypatch.chdir(tmp_path)
    folders = (Path("source"), Path("setting"))
    differentrow = ("timesteps", "first different timestep start", "timestep 1 at 2 d", "timestep 1 at 3 d")
    # the first pair differs only by the rounding to 6 digits
    for starttimes, isdifferent in (((1.0, 2.00001, 4.0), False), ((1.0, 3.0, 5.0), True)):
        for folder, starts in zip(folders, ((1.0, 2.0, 4.0), starttimes), strict=True):
            folder.mkdir(exist_ok=True)
            shutil.copy(modelpath / "input.txt", folder)
            rows = [
                f"{timestep} {start} {(start * end) ** 0.5} {end - start}"
                for timestep, (start, end) in enumerate(zip(starts, (*starts[1:], 8.0), strict=True))
            ]
            (folder / "timesteps.out").write_text(
                "\n".join(["#timestep tstart_days tmid_days twidth_days", *rows]), encoding="utf-8"
            )
        at.get_timestep_times.cache_clear()
        dfdifferences, _ = get_model_comparison(folders)
        assert dfdifferences.columns == ["source", "setting", *(str(tmp_path / folder) for folder in folders)]
        assert dfdifferences.rows() == ([differentrow] if isdifferent else [])
