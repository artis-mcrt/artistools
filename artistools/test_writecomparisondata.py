import math
from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import artistools as at

modelpath = at.get_path("testdata") / "testmodel"
modelpath_classic_3d = at.get_path("testdata") / "test-classicmode_3d"


@pytest.mark.benchmark
def test_writecomparisondata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The files take the name of the model folder, and the spectra keep the luminosity of spec.out.

    The default model path "." gave an empty model name, e.g. spectra__artisnebular.txt.
    The format labels the neutral stage 0, thus the stages below the lowest ion of an element hold zero.
    The header gave each column its ARTIS ion stage, which is 1 for the neutral stage, thus Co II took the label co2.
    An export kept the files of an earlier export that it did not write again, e.g. the ion fractions of oxygen.
    """
    monkeypatch.chdir(modelpath)
    # this export writes no edep file, no lbol_edep file, and no file for oxygen
    for oldname in (
        "edep_testmodel_artisnebular.txt",
        "lbol_edep_testmodel_artisnebular.txt",
        "ionfrac_o_testmodel_artisnebular.txt",
    ):
        (tmp_path / oldname).write_text("earlier export\n", encoding="utf-8")
    # a file of a different model identifier, and a file that the export does not write, must stay
    keptfiles = {
        "phys_testmodelb_artisnebular.txt": "a different model\n",
        "ionfrac_notes_testmodel_artisnebular.txt": "notes on ion fractions\n",
        "ionfrac_zz_testmodel_artisnebular.txt": "no such element\n",
        "notes_testmodel_artisnebular.txt": "notes\n",
    }
    for keptname, text in keptfiles.items():
        (tmp_path / keptname).write_text(text, encoding="utf-8")

    # CodSpeed runs a benchmark more than one time in one folder, thus the later runs find the files of the first
    at.writecomparisondata.main(
        argsraw=[], modelpath=Path(), outputpath=tmp_path, selected_timesteps=list(range(99)), force=True
    )

    # the test model holds no deposition_ column, thus the export writes no edep file
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([
        "ionfrac_co_testmodel_artisnebular.txt",
        "ionfrac_fe_testmodel_artisnebular.txt",
        "phys_testmodel_artisnebular.txt",
        "spectra_testmodel_artisnebular.txt",
        *keptfiles,
    ])
    for keptname, text in keptfiles.items():
        assert (tmp_path / keptname).read_text(encoding="utf-8") == text

    from artistools.spectra.core import scan_spec

    # the spectra give L_lambda, and spec.out gives F_nu at 1 Mpc
    dfspecout = scan_spec(modelpath).collect()
    arr_specout_nu = dfspecout["nu"].to_numpy()
    arr_written = np.loadtxt(tmp_path / "spectra_testmodel_artisnebular.txt", comments="#")
    assert arr_written.shape == (len(arr_specout_nu), 1 + 99)
    area = 4.0 * math.pi * at.constants.megaparsec_to_cm**2
    for timestep in (10, 50):
        lum_written = np.trapezoid(arr_written[:, 1 + timestep], arr_written[:, 0])
        lum_specout = abs(np.trapezoid(dfspecout[:, 1 + timestep].to_numpy(), arr_specout_nu)) * area
        assert np.isclose(lum_written, lum_specout, rtol=1e-4)

    # the ion fractions of an element sum to one, as the format of the workshop requires
    arr_ionfrac_fe = np.loadtxt(tmp_path / "ionfrac_fe_testmodel_artisnebular.txt", comments="#")
    assert np.allclose(arr_ionfrac_fe[:, 1:].sum(axis=1), 1.0, rtol=1e-3)

    elementlist = at.atomic.get_composition_data(modelpath)
    lowermost_of_elsymbol = {
        at.get_elsymbol(row["Z"]).lower(): row["lowermost_ion_stage"] for row in elementlist.iter_rows(named=True)
    }
    assert any(lowermost > 1 for lowermost in lowermost_of_elsymbol.values())

    for ionfracfile in sorted(tmp_path.glob("ionfrac_*_artisnebular.txt")):
        if ionfracfile.name in keptfiles:
            continue
        elsymbol = ionfracfile.name.split("_")[1]
        lines = ionfracfile.read_text(encoding="utf-8").splitlines()
        nstages = int(next(line for line in lines if line.startswith("#NSTAGES:")).split()[1])
        headers = [line for line in lines if line.startswith("#vel_mid")]
        assert headers
        for header in headers:
            assert header.split()[1:] == [f"{elsymbol}{stage}" for stage in range(nstages)]

        datarows = [line.split()[1:] for line in lines if not line.startswith("#")]
        assert datarows
        for row in datarows:
            assert len(row) == nstages
            assert all(
                float(value) == pytest.approx(0.0, abs=0.0) for value in row[: lowermost_of_elsymbol[elsymbol] - 1]
            )


def test_write_lbol_edep_ntimes_matches_rows(tmp_path: Path) -> None:
    """The NTIMES header must count the rows actually written, not the timesteps asked for.

    A selected timestep with no light curve or deposition data is dropped by the join, so a header quoting
    len(selected_timesteps) would promise more times than the file contains and misalign every reader.
    test_writecomparisondata() uses a model with no deposition.out, thus its FileNotFoundError guard skips this
    function. That guard hid a read of column names that the light curve frame does not have.
    """
    from artistools.writecomparisondata import write_lbol_edep

    outputpath = tmp_path / "lbol_edep.txt"
    write_lbol_edep(modelpath_classic_3d, [0, 1, 2, 5, 9999], outputpath)

    lines = outputpath.read_text(encoding="utf-8").splitlines()
    datalines = [line for line in lines if not line.startswith("#")]
    assert lines[0] == f"#NTIMES: {len(datalines)}"
    # timestep 9999 does not exist, so it must not be counted
    assert len(datalines) == 4
    for line in datalines:
        timedays, lbol, edep = (float(x) for x in line.split())
        assert timedays > 0.0
        assert lbol > 0.0
        assert edep > 0.0


def test_write_spectra_leaves_out_a_timestep_with_no_spectrum(tmp_path: Path) -> None:
    """The spec.out of a stopped run lacks the last timestep of its estimators, thus the output leaves it out.

    The index of that timestep gave an IndexError after the open of the file, thus a cut file replaced a complete one.
    """
    from artistools.spectra.core import scan_spec
    from artistools.writecomparisondata import write_spectra

    stoppedmodel = tmp_path / "stoppedmodel"
    stoppedmodel.mkdir()
    dfspec = scan_spec(modelpath).collect()
    lastcolumn = dfspec.columns[-1]
    # the header of spec.out names the frequency column "0"
    dfspec.drop(lastcolumn).rename({"nu": "0"}).write_csv(stoppedmodel / "spec.out", separator=" ")

    outputpath = tmp_path / "spectra.txt"
    lasttimestep = dfspec.width - 2
    write_spectra(stoppedmodel, [0, lasttimestep], outputpath)

    lines = outputpath.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "#NTIMES: 1"
    assert lines[2] == f"#TIMES[d]: {float(dfspec.columns[1]):.2f}"
    assert all(len(line.split()) == 2 for line in lines if not line.startswith("#"))

    # an output with no spectrum is of no use, thus the file of an earlier write stays
    with pytest.raises(SystemExit):
        write_spectra(stoppedmodel, [lasttimestep], outputpath)
    assert outputpath.read_text(encoding="utf-8").splitlines() == lines


def test_comparison_export_keeps_a_cell_that_first_appears_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the cell count and the temperature of each cell in the two blocks of the file."""

    def scan_rows(*, timestep: tuple[int, ...], **_kwargs: object) -> pl.LazyFrame:
        return pl.LazyFrame({
            "timestep": [0, 1, 1],
            "modelgridindex": [0, 0, 1],
            "Te": [3000.0, 4000.0, 5000.0],
            "nne": 1.0,
            "nntot": 2.0,
        }).filter(pl.col("timestep").is_in(timestep))

    monkeypatch.setattr(at.writecomparisondata, "scan_estimators", scan_rows)
    at.writecomparisondata.main(
        argsraw=[], modelpath=[modelpath_classic_3d], outputfile=tmp_path, selected_timesteps=[0, 1]
    )
    physfile = next(tmp_path.glob("phys_*.txt"))
    assert [line for line in physfile.read_text(encoding="utf-8").splitlines() if line.startswith("#NVEL")] == [
        "#NVEL: 1",
        "#NVEL: 2",
    ]
    np.testing.assert_allclose(np.loadtxt(physfile)[:, 1], [3000.0, 4000.0, 5000.0])


def test_writecomparisondata_keeps_a_tiny_ion_fraction(tmp_path: Path) -> None:
    """An ion fraction below 1e-38 must keep its digits.

    The estimator cache stores a population as Float32. A Float32 ratio below 1e-38 is subnormal, thus it lost
    digits or became zero. The old reader divided Python floats, and the files of the two readers differed.
    """
    from artistools.writecomparisondata import write_ionfracts

    dfestimators = pl.DataFrame(
        {"timestep": [0], "vel_r_mid": [1e9], "nnelement_Fe": [1e8], "nnion_Fe_II": [1e-37]},
        schema={"timestep": pl.Int32, "vel_r_mid": pl.Float64, "nnelement_Fe": pl.Float32, "nnion_Fe_II": pl.Float32},
    )
    write_ionfracts(modelpath, "tiny", [0], dfestimators, tmp_path)

    datalines = [
        line
        for line in (tmp_path / "ionfrac_fe_tiny_artisnebular.txt").read_text().splitlines()
        if not line.startswith("#")
    ]
    expected = float(np.float32(1e-37)) / float(np.float32(1e8))
    # the columns are the velocity, then the stages from the neutral stage, thus Fe II is the third value
    assert float(datalines[0].split()[2]) == pytest.approx(expected, rel=1e-4, abs=0.0)


def test_writecomparisondata_skips_an_element_with_no_ions(tmp_path: Path) -> None:
    """ARTIS accepts an element with nions 0 and the ion stages 0, e.g. helium in a kilonova model.

    The export wrote a file with #NSTAGES: -1, then stopped with a ComputeError. It wrote no file for the next elements.
    """
    from artistools.writecomparisondata import write_ionfracts

    modelfolder = tmp_path / "model"
    modelfolder.mkdir()
    (modelfolder / "input.txt").write_bytes((modelpath / "input.txt").read_bytes())
    (modelfolder / "compositiondata.txt").write_text(
        "2\n0\n0\n2  0  0  0  -1 0.0 4.\n26  5  1  5  -1 0.0 55.845\n", encoding="utf-8"
    )
    dfestimators = pl.DataFrame({
        "timestep": [0],
        "vel_r_mid": [1e9],
        "nnelement_He": [1e8],
        "nnelement_Fe": [1e8],
        "nnion_Fe_II": [1e8],
    })
    outputfolder = tmp_path / "output"
    outputfolder.mkdir()

    keptpaths = write_ionfracts(modelfolder, "noions", [0], dfestimators, outputfolder)

    assert keptpaths == [outputfolder / "ionfrac_fe_noions_artisnebular.txt"]
    assert sorted(path.name for path in outputfolder.iterdir()) == ["ionfrac_fe_noions_artisnebular.txt"]


def write_edep_of_model_with_deposition(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None], timestep: int
) -> list[float]:
    """Write the deposition of one timestep for a copy of the test model. The gamma rate follows the timestep.

    Return the numbers of the single row of the file.
    """
    from artistools.writecomparisondata import write_edep

    modeldir = tmp_path / "modelwithdeposition"
    modeldir.mkdir(exist_ok=True)
    copy_model_inputs(modelpath, modeldir, [])
    lines = []
    for line in (modelpath / "estimators_0000.out").read_text(encoding="utf-8").splitlines():
        lines.append(line)
        if line.startswith("timestep "):
            currenttimestep = int(line.split()[1])
            lines.append(f"deposition: gamma {(currenttimestep + 1) * 1e-10:.3e} positron 1.0e-10")
    (modeldir / "estimators_0000.out").write_text("\n".join(lines) + "\n", encoding="utf-8")

    dfestimators = pl.DataFrame(
        {"modelgridindex": [0], "vel_r_mid": [1.0e9], "timestep": [timestep]},
        schema={"modelgridindex": pl.Int32, "vel_r_mid": pl.Float64, "timestep": pl.Int32},
    )
    outfile = tmp_path / f"edep_{timestep}.txt"
    write_edep(modeldir, [timestep], dfestimators, outfile)
    (datafields,) = (line.split() for line in outfile.read_text(encoding="utf-8").splitlines() if line[0] != "#")
    return [float(field) for field in datafields]


def test_writecomparisondata_edep_takes_the_next_timestep(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """ARTIS writes the Monte Carlo deposition of timestep n into the estimators of timestep n + 1.

    The edep file took the row of timestep n, thus it gave the deposition of the timestep before, and it
    disagreed with the lbol_edep file of the same export by about 5 % at 200 days.
    """
    _, deposition = write_edep_of_model_with_deposition(tmp_path, copy_model_inputs, 50)
    # the row of timestep 51 gives a gamma rate of 52e-10, and the two channels give the sum
    assert deposition == pytest.approx(53.0e-10, rel=1e-3, abs=0.0)

    # ARTIS wrote no timestep after the last one, thus the file gives zero there and the export goes on
    lasttimestep = len(at.get_timestep_times(modelpath)) - 1
    _, deposition = write_edep_of_model_with_deposition(tmp_path, copy_model_inputs, lasttimestep)
    assert deposition == pytest.approx(0.0, abs=0.0)


def test_write_edep_needs_the_deposition_estimators(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A model with no deposition_ column gets no edep file.

    artistools derives total_dep from the heating rate. On the classic-mode model that gave NaN in 87 of 695 rows.
    The sum was 985 times below the Edep of the lbol_edep file of the same export.
    """
    from artistools.writecomparisondata import write_edep

    dfestimators = pl.DataFrame(
        {"modelgridindex": [0], "vel_r_mid": [1.0e9], "timestep": [20]},
        schema={"modelgridindex": pl.Int32, "vel_r_mid": pl.Float64, "timestep": pl.Int32},
    )
    outfile = tmp_path / "edep.txt"
    write_edep(modelpath_classic_3d, [20], dfestimators, outfile)

    assert not outfile.exists()
    assert "hold no deposition_ column" in " ".join(capsys.readouterr().err.split())


def test_comparison_export_stops_when_two_models_have_the_same_identifier(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    modelpaths = [tmp_path / name for name in ("model_low", "Model_high", "other_low")]
    for folder in modelpaths:
        folder.mkdir()
    outputfolder = tmp_path / "output"
    with pytest.raises(SystemExit):
        at.writecomparisondata.main(argsraw=[], modelpath=modelpaths, outputfile=outputfolder, selected_timesteps=[50])
    errortext = "".join(capsys.readouterr().err.split())
    assert "identifierofadifferentmodelpath" in errortext
    assert "model_low" in errortext
    assert "Model_high" in errortext
    assert "other_low" not in errortext
    assert not list(outputfolder.iterdir())


def test_removal_of_old_comparison_files_follows_the_letter_case_of_the_file_system(tmp_path: Path) -> None:
    """If the file system ignores the letter case, the export removes an old file of its identifier in any letter case.

    A file system that ignores the letter case keeps the name of an earlier export, e.g. ionfrac_o_Model for the
    identifier model. The case-sensitive pattern did not match that name, thus the old file stayed. On a case-sensitive
    file system, Model is a different identifier, and its files must stay.
    """
    oldnames = ("phys_Model_artisnebular.txt", "ionfrac_o_Model_artisnebular.txt")
    for oldname in oldnames:
        (tmp_path / oldname).write_text("earlier export\n", encoding="utf-8")
    writtenpath = tmp_path / "phys_model_artisnebular.txt"
    writtenpath.write_text("this export\n", encoding="utf-8")
    ignorescase = (tmp_path / "PHYS_MODEL_ARTISNEBULAR.TXT").exists()
    initialfiles = set(tmp_path.iterdir())
    # the overwrite question lists these files, thus it must list each file that the export removes
    questionfiles = set(at.writecomparisondata.get_comparison_files(tmp_path, "model"))

    at.writecomparisondata.remove_obsolete_comparison_files(tmp_path, "model", [writtenpath])

    remainingfiles = list(tmp_path.iterdir())
    if ignorescase:
        assert questionfiles == initialfiles
        # the file system decides which name of the written file stays, thus the test reads it by its export name
        assert len(remainingfiles) == 1
        assert writtenpath.read_text(encoding="utf-8") == "this export\n"
    else:
        assert questionfiles == {writtenpath}
        assert {path.name for path in remainingfiles} == {*oldnames, writtenpath.name}


def test_comparison_export_writes_a_repeated_timestep_one_time(tmp_path: Path) -> None:
    """A repeated timestep doubled the rows of each cell and the count of the times."""
    outputfolders = [tmp_path / name for name in ("once", "repeated")]
    for outputfolder, timesteps in zip(outputfolders, ([50, 40], [50, 50, 40]), strict=True):
        at.writecomparisondata.main(
            argsraw=[], modelpath=modelpath, outputfile=outputfolder, selected_timesteps=timesteps
        )
    for path in outputfolders[0].iterdir():
        assert (outputfolders[1] / path.name).read_bytes() == path.read_bytes(), path.name


def test_comparison_export_names_a_timestep_beyond_the_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A valid timestep and then a timestep beyond the model gave an IndexError."""
    with pytest.raises(SystemExit):
        at.writecomparisondata.main(argsraw=[], modelpath=modelpath, outputfile=tmp_path, selected_timesteps=[50, 5000])
    assert "holds no estimators for the timesteps 5000" in " ".join(capsys.readouterr().err.split())
