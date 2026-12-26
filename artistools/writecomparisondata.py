"""Tools to get artis output in the required format for the code comparison workshop."""

import argparse
import contextlib
import math
import re
import typing as t
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from artistools.atomic import get_composition_data
from artistools.atomic import get_elsymbol
from artistools.atomic import get_ionstring
from artistools.constants import c_ang_per_s
from artistools.constants import km_to_cm
from artistools.constants import Lsun_to_erg_per_s
from artistools.constants import megaparsec_to_cm
from artistools.estimators import get_deposition_channels
from artistools.estimators import get_estimator_timesteps
from artistools.estimators import scan_estimators
from artistools.estimators.deposition import get_cell_deposition_rates
from artistools.estimators.deposition import get_configured_analytic_channels
from artistools.estimators.deposition import select_deposition_channels
from artistools.inputmodel import add_derived_cols_to_modeldata
from artistools.inputmodel import scan_modeldata
from artistools.lightcurve import find_lightcurve_file
from artistools.lightcurve import scan_lightcurve
from artistools.misc import addarg_force
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_output
from artistools.misc import confirm_overwrite_of_files
from artistools.misc import exit_with_error
from artistools.misc import get_timestep_times
from artistools.misc import normalize_path_list
from artistools.misc import parse_cli_args
from artistools.misc import print_warning
from artistools.misc import scan_deposition
from artistools.spectra import scan_spec

if t.TYPE_CHECKING:
    from collections.abc import Iterable


def get_times_line(times: Sequence[float], selected_timesteps: Sequence[int]) -> str:
    """Return the header line that gives the time in days of each selected timestep."""
    return f"#TIMES[d]: {' '.join(f'{times[ts]:.2f}' for ts in selected_timesteps)}\n"


def get_cell_line(vel_r_mid: float, values: "Iterable[float]") -> str:
    """Return the line of one cell: the mid-point velocity in km/s, then each value."""
    return f"{vel_r_mid / km_to_cm:.2f}" + "".join(f" {value:.4e}" for value in values) + "\n"


def write_timestep_blocks(
    outputfile: Path,
    modelpath: str | Path,
    dfcells: pl.DataFrame,
    selected_timesteps: Sequence[int],
    columnsline: str,
    headerlines: Sequence[str] = (),
) -> None:
    """Write a file with one block for each timestep, and one line in a block for each cell of dfcells at the timestep.

    dfcells holds the columns timestep and vel_r_mid, then the values of the line. headerlines come after #NTIMES. A
    cell that a timestep does not hold gives no line, thus each block counts its own lines.
    """
    times = get_timestep_times(modelpath)
    with outputfile.open("w", encoding="utf-8") as f:
        f.writelines((f"#NTIMES: {len(selected_timesteps)}\n", *headerlines, get_times_line(times, selected_timesteps)))
        f.write("#\n")
        for timestep in selected_timesteps:
            dftimestep = dfcells.filter(pl.col("timestep") == timestep).drop("timestep")
            f.write(f"#TIME: {times[timestep]:.2f}\n#NVEL: {dftimestep.height}\n{columnsline}\n")
            f.writelines(get_cell_line(vel_r_mid, values) for vel_r_mid, *values in dftimestep.iter_rows())


def write_spectra(modelpath: str | Path, selected_timesteps: Sequence[int], outfilepath: Path) -> None:
    """Write the spectra at the selected timesteps in code comparison workshop format."""
    dfspec = scan_spec(modelpath).collect()

    # the header names each column of flux with its time in days
    times = [float(colname) for colname in dfspec.columns[1:]]
    # sn3d writes a column for each timestep that it finished. The estimators of a stopped run can hold one more
    if missing := sorted(ts for ts in selected_timesteps if ts >= len(times)):
        missingtext = f"spec.out holds no spectrum for the timesteps {', '.join(map(str, missing))}"
        if len(missing) == len(selected_timesteps):
            exit_with_error(f"{modelpath}: {missingtext}", "Give --selected-timesteps that spec.out holds")
        print_warning(f"{missingtext}, thus artistools leaves them out of {outfilepath.name}")
        selected_timesteps = [ts for ts in selected_timesteps if ts < len(times)]
    freqs = dfspec["nu"].to_numpy()
    lambdas = c_ang_per_s / freqs

    fluxes_nu = dfspec.drop("nu").to_numpy()

    # area in cm^2 of a sphere of radius 1 Mpc
    area = 4.0 * math.pi * megaparsec_to_cm**2

    # convert flux to power by multiplying by area
    lambdacolumn = lambdas[:, np.newaxis]
    lum_lambda = fluxes_nu * c_ang_per_s / lambdacolumn / lambdacolumn * area

    with outfilepath.open("w", encoding="utf-8") as outfile:
        outfile.write(f"#NTIMES: {len(selected_timesteps)}\n")
        outfile.write(f"#NWAVE: {len(lambdas)}\n")
        outfile.write(get_times_line(times, selected_timesteps))
        outfile.write("#wavelength[Ang] flux_t0[erg/s/Ang] flux_t1[erg/s/Ang] ... flux_tn[erg/s/Ang]\n")

        for n in reversed(range(len(lambdas))):
            outfile.write(
                f"{lambdas[n]:.2f} " + " ".join([f"{lum_lambda[n, ts]:.4e}" for ts in selected_timesteps]) + "\n"
            )


def get_nonempty_cells(
    modelpath: str | Path, allnonemptymgilist: Sequence[int]
) -> tuple[pl.DataFrame, dict[str, t.Any]]:
    """Return the model data of the cells that hold estimator data, with the mid-point velocity of each one."""
    # write_phys reads rho, which a 1D model.txt does not contain. The derivation calculates it from logrho
    lzmodeldata, modelmeta = scan_modeldata(modelpath)
    return (
        add_derived_cols_to_modeldata(lzmodeldata, modelmeta=modelmeta)
        .filter(pl.col("modelgridindex").is_in(allnonemptymgilist))
        .select("modelgridindex", "vel_r_mid", "rho")
        .collect()
    ), modelmeta


def read_cell_estimators(
    modelpath: str | Path, selected_timesteps: Sequence[int], modeldata: pl.DataFrame, modelmeta: dict[str, t.Any]
) -> pl.DataFrame:
    """Return the estimators of the selected timesteps, joined to the model data of each non-empty cell.

    The frame holds one row for each pair of cell and timestep. The rows of one timestep keep the order
    of the model. The density comes from the model snapshot, which the homologous flow expands with the
    cube of the time.
    """
    times = get_timestep_times(modelpath)
    dftimes = pl.LazyFrame(
        {"timestep": range(len(times)), "time_days": times}, schema={"timestep": pl.Int32, "time_days": pl.Float64}
    )

    return (
        modeldata
        .lazy()
        .join(
            scan_estimators(modelpath=modelpath, timestep=tuple(selected_timesteps)),
            on="modelgridindex",
            how="inner",
            maintain_order="left",
        )
        .join(dftimes, on="timestep", how="inner", maintain_order="left")
        .with_columns(rho=pl.col("rho") * (modelmeta["t_model_init_days"] / pl.col("time_days")) ** 3)
        .collect()
    )


def write_edep(
    modelpath: str | Path, selected_timesteps: Sequence[int], dfestimators: pl.DataFrame, outfile: Path
) -> bool:
    """Write the deposition of every cell at the selected timesteps, in the format of the workshop.

    The rate comes from the deposition_ columns, as in deposition.py. A model with no such column gets a warning and no
    file. artistools derives the total_dep of such a model from the heating rate, which is not the deposition rate of
    a cell. Return True if the function wrote the file.
    """
    # scan_estimators refuses a request of timesteps that ARTIS did not write, e.g. the one after the last
    writtentimesteps = set(get_estimator_timesteps(Path(modelpath)))
    readtimesteps = tuple(
        sorted({*selected_timesteps, *(ts + 1 for ts in selected_timesteps if ts + 1 in writtentimesteps)})
    )
    lzestimators = scan_estimators(modelpath=modelpath, timestep=readtimesteps, join_modeldata=True)
    colnames = lzestimators.collect_schema().names()
    if not get_deposition_channels(colnames):
        print_warning(
            f"The estimators of {modelpath} hold no deposition_ column, thus they give no deposition rate of a cell."
            f" The command does not write the file {outfile.name}"
        )
        return False

    dfcellrates = (
        get_cell_deposition_rates(
            lzestimators,
            selected_timesteps,
            select_deposition_channels(colnames, None),
            get_configured_analytic_channels(modelpath),
        )
        .join(
            lzestimators.select("timestep", "modelgridindex", "volume"),
            on=["timestep", "modelgridindex"],
            how="inner",
            maintain_order="left",
        )
        .select("modelgridindex", "timestep", total_dep=pl.col("dep_erg_per_s") / pl.col("volume"))
        .collect()
        .cast(dfestimators.select("modelgridindex", "timestep", total_dep=pl.lit(0.0)).schema)
    )
    if nancount := int(dfcellrates["total_dep"].is_nan().sum()):
        print_warning(f"{nancount} deposition rates are NaN, thus the deposition file gives zero for each of them")
    dfcellrates = dfcellrates.with_columns(pl.col("total_dep").fill_nan(None))
    if withoutnext := sorted(set(selected_timesteps) - set(dfcellrates["timestep"].to_list())):
        print_warning(
            f"ARTIS wrote no timestep after {', '.join(str(ts) for ts in withoutnext)}, thus the deposition file"
            " gives zero at those times"
        )

    # the file gives one row for each cell and one column for each timestep, thus the values of one
    # cell come from several rows. The select puts the columns in the order that the header gives.
    # A cell that a timestep does not hold gives a null, and the format needs a number in every field
    dfdeposition = (
        dfestimators
        .select("modelgridindex", "vel_r_mid", "timestep")
        .join(dfcellrates, on=["modelgridindex", "timestep"], how="left", maintain_order="left")
        .pivot(on="timestep", index=("modelgridindex", "vel_r_mid"), values="total_dep")
        .select("vel_r_mid", *(pl.col(str(timestep)).fill_null(0.0) for timestep in selected_timesteps))
    )

    with Path(outfile).open("w", encoding="utf-8") as f:
        f.write(f"#NTIMES: {len(selected_timesteps)}\n")
        # an empty cell has no estimators, thus the count of the model cells gave more lines than the file holds
        f.write(f"#NVEL: {dfdeposition.height}\n")
        f.write(get_times_line(get_timestep_times(modelpath), selected_timesteps))
        f.write("#vel_mid[km/s] Edep_t0[erg/s/cm^3] Edep_t1[erg/s/cm^3] ... Edep_tn[erg/s/cm^3]\n")
        f.writelines(
            get_cell_line(vel_r_mid, celldepositions) for vel_r_mid, *celldepositions in dfdeposition.iter_rows()
        )

    return True


def get_column_or_zero(dfestimators: pl.DataFrame, colname: str) -> pl.Expr:
    """Return the column of the estimators as Float64, or zero when this model holds no such column.

    ARTIS writes a population only for an ion that a cell holds, and a whole model can hold none. The
    estimator cache stores a population as Float32, and a ratio of two Float32 values loses precision
    below 1e-38.
    """
    return pl.col(colname).cast(pl.Float64).fill_null(0.0) if colname in dfestimators.columns else pl.lit(0.0)


def write_ionfracts(
    modelpath: Path | str,
    model_id: str,
    selected_timesteps: Sequence[int],
    dfestimators: pl.DataFrame,
    outputpath: Path,
) -> list[Path]:
    """Write the ion fractions of every element in code comparison workshop format, one file per element.

    Return the path of each file that the function keeps.
    """
    dfcomposition = get_composition_data(modelpath).select("Z", "nions", "lowermost_ion_stage")
    keptpaths = []
    for atomic_number, nions, lowermost_ion_stage in dfcomposition.iter_rows():
        elsymb = get_elsymbol(atomic_number)
        # ARTIS accepts an element with nions 0, e.g. helium in a kilonova model. Such an element has no ion fractions
        if nions <= 0:
            print(f"The export writes no ion fractions for {elsymb}, because compositiondata.txt gives it no ions")
            continue
        # the format labels the neutral stage 0 and needs a column for each stage up to the highest one. ARTIS
        # holds no population below lowermost_ion_stage, thus those columns hold zero
        nstages = lowermost_ion_stage + nions - 1
        ionstrs = [
            get_ionstring(atomic_number, ion_stage, sep="_", style="spectral")
            for ion_stage in range(lowermost_ion_stage, nstages + 1)
        ]
        expr_elabund = get_column_or_zero(dfestimators, f"nnelement_{elsymb}")
        dfionfracs = dfestimators.select(
            "timestep",
            "vel_r_mid",
            *(pl.lit(0.0).alias(f"stage{stage}") for stage in range(lowermost_ion_stage - 1)),
            *(
                pl
                .when(expr_elabund > 0.0)
                .then(get_column_or_zero(dfestimators, f"nnion_{ionstr}") / expr_elabund)
                .otherwise(0.0)
                .alias(ionstr)
                for ionstr in ionstrs
            ),
        )
        pathfileout = Path(outputpath, f"ionfrac_{elsymb.lower()}_{model_id}_artisnebular.txt")
        write_timestep_blocks(
            pathfileout,
            modelpath,
            dfionfracs,
            selected_timesteps,
            f"#vel_mid[km/s] {' '.join([f'{elsymb.lower()}{stage}' for stage in range(nstages)])}",
            headerlines=[f"#NSTAGES: {nstages}\n"],
        )

        # a file of zeros says nothing about the model, thus the writer takes it away again
        maxionfrac = float(dfionfracs.select(pl.max_horizontal(ionstrs).max().fill_null(0.0)).item())
        if maxionfrac <= 0.0:
            print(f"Deleting {pathfileout} because it is all zeros")
            pathfileout.unlink()
        else:
            keptpaths.append(pathfileout)

    return keptpaths


def write_phys(
    modelpath: str | Path,
    model_id: str,
    selected_timesteps: Sequence[int],
    dfestimators: pl.DataFrame,
    outputpath: Path,
) -> Path:
    """Write the physical conditions of every cell in code comparison workshop format, and return the path."""
    outfile = Path(outputpath, f"phys_{model_id}_artisnebular.txt")
    write_timestep_blocks(
        outfile,
        modelpath,
        dfestimators.select("timestep", "vel_r_mid", "Te", "rho", "nne", "nntot"),
        selected_timesteps,
        "#vel_mid[km/s] temp[K] rho[gcc] ne[/cm^3] natom[/cm^3]",
    )
    return outfile


def write_lbol_edep(modelpath: str | Path, selected_timesteps: Sequence[int], outputpath: Path) -> None:
    """Write the bolometric luminosity and energy deposition rate in code comparison workshop format."""
    # light_curve.out has one row per timestep in order, and deposition.out names its timesteps, so join on the
    # light curve's row index. The columns are time_days and luminosity_Lsun, not the time and lum this used to read
    dflightcurve = (
        scan_lightcurve(find_lightcurve_file(modelpath))[-1]
        .with_row_index("timestep")
        .with_columns(pl.col("timestep").cast(pl.Int32))
        .join(scan_deposition(modelpath), on="timestep", how="inner")
        .filter(pl.col("timestep").is_in(list(selected_timesteps)))
        .sort("timestep")
        .select("timestep", "time_days", "luminosity_Lsun", "total_dep_Lsun")
        .collect()
    )

    if missing := sorted(set(selected_timesteps) - set(dflightcurve["timestep"])):
        print_warning(f"No light curve or deposition data for timesteps {missing}. They are left out of the file")

    with outputpath.open("w", encoding="utf-8") as f:
        # the row count, not len(selected_timesteps): a selected timestep missing from either input is dropped by
        # the join above, and a header promising more times than the file contains would misalign every reader
        f.write(f"#NTIMES: {dflightcurve.height}\n")
        f.write("#time[d] Lbol[erg/s] Edep[erg/s] \n")

        for time_days, luminosity_Lsun, total_dep_Lsun in dflightcurve.drop("timestep").iter_rows():
            f.write(
                f"{time_days:.2f} {luminosity_Lsun * Lsun_to_erg_per_s:.4e} {total_dep_Lsun * Lsun_to_erg_per_s:.4e}\n"
            )


def write_comparison_files(
    modelpath: str | Path,
    model_id: str,
    selected_timesteps: Sequence[int],
    dfestimators: pl.DataFrame,
    outputfolder: Path,
) -> list[Path]:
    """Write the code comparison files of one model, and return the path of each file that the export wrote."""
    writtenpaths = []
    # write_spectra stops if no selected timestep has a spectrum. Thus it runs before a different function writes a file
    spectrapath = Path(outputfolder, f"spectra_{model_id}_artisnebular.txt")
    write_spectra(modelpath, selected_timesteps, spectrapath)
    writtenpaths.append(spectrapath)

    lbolpath = Path(outputfolder, f"lbol_edep_{model_id}_artisnebular.txt")
    try:
        write_lbol_edep(modelpath, selected_timesteps, lbolpath)
    except FileNotFoundError:
        print("Can't write deposition because files are missing")
    else:
        writtenpaths.append(lbolpath)

    edeppath = Path(outputfolder, f"edep_{model_id}_artisnebular.txt")
    if write_edep(modelpath, selected_timesteps, dfestimators, edeppath):
        writtenpaths.append(edeppath)

    writtenpaths.append(write_phys(modelpath, model_id, selected_timesteps, dfestimators, outputfolder))
    writtenpaths.extend(write_ionfracts(modelpath, model_id, selected_timesteps, dfestimators, outputfolder))
    return writtenpaths


def get_comparison_files(outputfolder: Path, model_id: str) -> dict[Path, str]:
    """Return each code comparison file of the model identifier in the folder, with the name that the export gives it.

    The pattern accepts only the names that the export writes. The identifier holds no underscore, thus a file of a
    different identifier does not match, e.g. phys_testmodelb_artisnebular.txt for testmodel. A file system that ignores
    the letter case keeps the name of an earlier export, e.g. phys_Model for the identifier model. Thus the pattern
    ignores the letter case, and the file system decides if the export name opens the same file.
    """
    comparisonfilename = re.compile(
        rf"(edep|lbol_edep|phys|spectra|ionfrac_[a-z]+)_{re.escape(model_id)}_artisnebular\.txt", re.IGNORECASE
    )
    comparisonfiles: dict[Path, str] = {}
    for path in sorted(outputfolder.iterdir()):
        if (match := comparisonfilename.fullmatch(path.name)) is None or not path.is_file():
            continue
        exportname = f"{match[1].lower()}_{model_id}_artisnebular.txt"
        # on a case-sensitive file system, a name in a different letter case is the file of a different identifier
        with contextlib.suppress(FileNotFoundError):
            if path.with_name(exportname).samefile(path):
                comparisonfiles[path] = exportname

    return comparisonfiles


def remove_obsolete_comparison_files(outputfolder: Path, model_id: str, writtenpaths: Sequence[Path]) -> None:
    """Remove each code comparison file of the model identifier that the export did not write.

    An earlier export can give an element or a quantity that this export does not give. A reader then takes that file
    as a result of this export.
    """
    writtennames = {path.name for path in writtenpaths}
    for path, exportname in get_comparison_files(outputfolder, model_id).items():
        if exportname not in writtennames:
            path.unlink()
            print(f"Removed {path}, which an earlier export wrote and this export did not write")


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_modelpath(parser, positional=True, multiplepaths=True, default=[], helptext="Paths of the ARTIS models")

    parser.add_argument("-selected_timesteps", default=[], nargs="*", type=int, help="Selected ARTIS timesteps")

    addarg_output(parser, kind="folder", default=Path())
    addarg_force(parser)


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Write ARTIS model data out in code comparison workshop format."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    args.modelpath = normalize_path_list(args.modelpath)

    modelpathlist = args.modelpath
    # a repeated timestep gives each file a repeated block
    selected_timesteps = list(dict.fromkeys(args.selected_timesteps))
    if not selected_timesteps:
        # for an empty list, the loop below writes a valid file with no rows. Raise an error before the loop
        msg = "Give at least one timestep with --selected-timesteps"
        raise ValueError(msg)

    # the name of "." is empty, thus the model name comes from the absolute path of the folder
    modelids = [Path(modelpath).absolute().name.split("_")[0] for modelpath in modelpathlist]
    # each file name holds the identifier, thus a later model replaces the files of an earlier one.
    # some file systems ignore the letter case, thus "Model" and "model" can be one file
    filekeys = [model_id.casefold() for model_id in modelids]
    sameidpaths = [
        str(modelpath)
        for modelpath, filekey in zip(modelpathlist, filekeys, strict=True)
        if filekeys.count(filekey) > 1
    ]
    if sameidpaths:
        exit_with_error(
            "These model paths have the identifier of a different model path, which is the part of the folder name"
            f" before the first underscore: {', '.join(sameidpaths)}",
            "Run the command for one model at a time, with a different output folder for each model",
        )

    args.outputfile.mkdir(parents=True, exist_ok=True)
    # the export overwrites or removes each code comparison file of its identifiers, thus the question lists these files
    confirm_overwrite_of_files(
        [path for model_id in modelids for path in get_comparison_files(args.outputfile, model_id)], force=args.force
    )

    for modelpath, model_id in zip(modelpathlist, modelids, strict=True):
        print(f"{model_id=}")

        allnonemptymgilist = (
            scan_estimators(modelpath=modelpath, timestep=(selected_timesteps[0],))
            .select(pl.col("modelgridindex").unique())
            .collect()
            .get_column("modelgridindex")
            .to_list()
        )
        modeldata, modelmeta = get_nonempty_cells(modelpath, allnonemptymgilist)
        dfestimators = read_cell_estimators(modelpath, selected_timesteps, modeldata, modelmeta)

        # with no estimator files, the scan gives only the columns of the model, thus each select of Te stops
        if "Te" not in dfestimators.columns:
            exit_with_error(
                f"{modelpath} holds no estimator files, thus the code comparison data has no temperatures",
                "Give a model folder that has estimators_????.out files",
            )

        # a timestep that ARTIS did not write gives an empty block, thus the file promises rows that it has not
        if missingtimesteps := sorted(set(selected_timesteps) - set(dfestimators["timestep"].to_list())):
            exit_with_error(
                f"{modelpath} holds no estimators for the timesteps"
                f" {', '.join(str(timestep) for timestep in missingtimesteps)}",
                "Give --selected-timesteps that the estimator files hold",
            )

        writtenpaths = write_comparison_files(modelpath, model_id, selected_timesteps, dfestimators, args.outputfile)
        remove_obsolete_comparison_files(args.outputfile, model_id, writtenpaths)
