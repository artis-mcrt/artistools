"""Extract a 1D ARTIS model from the cells of a 3D model that lie along one coordinate axis."""

import argparse
import typing as t
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from artistools.constants import day_to_s
from artistools.constants import km_to_cm
from artistools.inputmodel.core import CELL_ID_FILE_NAMES
from artistools.inputmodel.core import find_abundance_file
from artistools.inputmodel.core import get_abundances_of_model_cells
from artistools.inputmodel.core import get_model_file_path
from artistools.inputmodel.core import get_sn3d_model_folder
from artistools.inputmodel.core import LOGRHO_FROM_RHO
from artistools.inputmodel.core import MODEL_FILE_NAMES
from artistools.inputmodel.core import require_no_ye_file_of_earlier_model
from artistools.inputmodel.core import require_valid_cell_densities
from artistools.inputmodel.core import save_modeldata
from artistools.inputmodel.core import scan_initelemabundances
from artistools.inputmodel.core import scan_modeldata
from artistools.inputmodel.core import with_ye_of_column_or_yefile
from artistools.inputmodel.rprocess_from_trajectory import delete_gridparticlecontributions
from artistools.misc import addarg_darkmode
from artistools.misc import addarg_data_output
from artistools.misc import addarg_force
from artistools.misc import addarg_legend
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_output
from artistools.misc import addarg_show
from artistools.misc import confirm_overwrite
from artistools.misc import exit_with_error
from artistools.misc import get_data_file_suffix
from artistools.misc import get_file_copies
from artistools.misc import get_model_folder
from artistools.misc import is_remote_path
from artistools.misc import make_output_folder
from artistools.misc import model_path_from_text
from artistools.misc import output_data
from artistools.misc import output_path_from_text
from artistools.misc import parse_cli_args
from artistools.misc import require_cartesian3d_model
from artistools.misc import without_compressed_extension
from artistools.plottools import make_frame_figure
from artistools.plottools import save_figure
from artistools.plottools import set_legend


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_legend(parser)
    addarg_darkmode(parser)
    addarg_show(parser)
    addarg_data_output(parser)
    addarg_modelpath(parser, positional=True, default=Path(), helptext="Path of the 3D ARTIS model")
    # the earlier name of the model path
    parser.add_argument("-inputfolder", dest="modelpath", type=model_path_from_text, help=argparse.SUPPRESS)

    parser.add_argument("-axis", default="x", choices=["x", "y", "z"], help="Slice axis (x, y, or z)")

    addarg_output(
        parser, kind="folder", default=Path("1dslice"), helptext="The folder for the 1D model.txt and abundances.txt"
    )
    # the earlier name of -o
    parser.add_argument("-outputfolder", dest="outputfile", type=output_path_from_text, help=argparse.SUPPRESS)

    parser.add_argument(
        "-opdf",
        action="store",
        dest="pdfoutputfile",
        help="Path/filename for PDF plot. --show and --open also make the plot (default: 1dslice.pdf in the output"
        " folder)",
    )
    addarg_force(parser)


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Convert abundances.txt and model.txt from a 3D model to a one-dimensional slice."""
    args = parse_cli_args(addargs, main.__doc__, args, argsraw, kwargs)

    if args.pdfoutputfile:
        check_slice_plot_paths(args)
    dfplotted = slice_3dmodel(args.modelpath, Path(args.outputfile), args.axis, force=args.force)
    plotfile = args.pdfoutputfile or Path(args.outputfile, "1dslice.pdf")
    if args.pdfoutputfile or args.show or args.open:
        make_plot(dfplotted, plotfile, args)

    output_data(args, {"": dfplotted}, plotfile)


def check_slice_plot_paths(args: argparse.Namespace) -> None:
    """Stop if the figure or its data can replace a model file."""
    figure = Path(args.pdfoutputfile)
    paths = [figure]
    if args.write_data:
        datafile = figure.with_suffix(get_data_file_suffix(args.output_format))
        if datafile == figure:
            exit_with_error(f"The figure and its data use the same file {figure}", "Give a different path with --opdf")
        paths.append(datafile)
    source = None if is_remote_path(args.modelpath) else get_model_file_path(args.modelpath)
    for path in paths:
        # A new model.txt takes precedence over model.txt.zst in the same folder.
        target = path.resolve()
        ismodelname = without_compressed_extension(target).name in {*MODEL_FILE_NAMES, *CELL_ID_FILE_NAMES}
        issource = source is not None and target.is_file() and target.samefile(source)
        if issource or (
            ismodelname
            and (target.parent == Path(args.outputfile).resolve() or any(p.is_file() for p in get_file_copies(target)))
        ):
            exit_with_error(f"The plot path {path} conflicts with a model file", "Give a different path with --opdf")


def check_slice_output_folder(modelpath: Path | str, outputfolder: Path, force: bool) -> None:
    """Stop if the slice can replace a file of the source model."""
    make_output_folder(outputfolder, "needs")
    if not is_remote_path(modelpath) and (source := get_model_file_path(modelpath)):
        # sn3d can find model.txt and abundances.txt in different folders.
        sourcefolders = {get_model_folder(modelpath), source.parent, source.resolve().parent}
        if abundancefile := find_abundance_file(source.parent):
            sourcefolders.update((abundancefile.parent, abundancefile.resolve().parent))
        samemodel = get_sn3d_model_folder(outputfolder).samefile(get_sn3d_model_folder(source.parent))
        if samemodel or any(outputfolder.samefile(folder) for folder in sourcefolders if folder.is_dir()):
            exit_with_error(
                f"The slice would replace the source model in {modelpath}", "Give a different folder with -o"
            )
    require_no_ye_file_of_earlier_model(outputfolder, modelpath)
    # the slice deletes the gridcontributions.txt of an earlier model, thus the prompt also names that file
    confirm_overwrite([outputfolder], MODEL_FILE_NAMES, force=force)


def slice_3dmodel(inputfolder: Path | str, outputfolder: Path, chosenaxis: str, *, force: bool = False) -> pl.DataFrame:
    """Write the model and the element abundances along one axis. Return the data for the plot."""
    check_slice_output_folder(inputfolder, outputfolder, force)
    dfmodel3d, modelmeta3d = scan_modeldata(inputfolder)
    require_cartesian3d_model(modelmeta3d, f"The slice of {inputfolder} needs", "Give a 3D Cartesian model")
    require_valid_cell_densities(dfmodel3d, str(inputfolder))
    dfmodel3d = with_ye_of_column_or_yefile(dfmodel3d, inputfolder, modelmeta3d)
    t_model_s = modelmeta3d["t_model_init_days"] * day_to_s
    wid_init = modelmeta3d["wid_init"]

    # A grid with an even cell count has a cell face on the axis, and the slice takes the cell on the positive
    # side. With an odd count, the axis goes through the middle of a cell. The reader gives Float32
    # positions, thus a face counts as on the axis within a small part of the cell width
    postolerance = 1e-3 * wid_init
    dfslice = (
        dfmodel3d
        .filter(
            *(
                pl.col(f"pos_{ax}_min").is_between(-wid_init + postolerance, postolerance, closed="left")
                for ax in "xyz"
                if ax != chosenaxis
            ),
            pl.col(f"pos_{chosenaxis}_min") >= -wid_init + postolerance,
        )
        .with_columns(
            # pos_min is the inner face of a cell, but the 1D model gives the outer boundary of a shell.
            # The cell width makes that outer face, thus the first shell holds a volume
            vel_r_max_kmps=(pl.col(f"pos_{chosenaxis}_min") + wid_init) / t_model_s / km_to_cm,
            logrho=LOGRHO_FROM_RHO,
        )
        .collect()
    )
    dict3dcellidto1dcellid = {cellid3d: cellid1d for cellid1d, cellid3d in enumerate(dfslice["inputcellid"], start=1)}
    # A version 2 model holds the element abundances in model.txt. Read both tables before the first write.
    dfelabundances = get_slice_abundances(inputfolder, dfmodel3d, dict3dcellidto1dcellid)
    dfslice = dfslice.with_columns(
        (pl.lit(0.0).alias(col) for col in ("X_Ni56", "X_Co56") if col not in dfslice.columns),
        inputcellid=pl.int_range(1, pl.len() + 1, dtype=pl.Int32),
    )

    save_modeldata(
        dfslice,
        outpath=outputfolder,
        dfelabundances=dfelabundances,
        dimensions=1,
        t_model_init_days=modelmeta3d["t_model_init_days"],
        headercommentlines=[
            *modelmeta3d["headercommentlines"],
            f"slice of a 3D model along the positive {chosenaxis} axis",
        ],
    )
    delete_gridparticlecontributions(outputfolder)
    return dfslice.select("vel_r_max_kmps", "rho", "X_Ni56", "X_Co56")


def get_slice_abundances(
    inputfolder: Path | str, dfmodel3d: pl.LazyFrame, dict3dcellidto1dcellid: dict[int, int]
) -> pl.DataFrame:
    """Return the element abundances of the slice with the cell numbers of the 1D model."""
    dfelabundances = (
        get_abundances_of_model_cells(scan_initelemabundances(inputfolder), dfmodel3d, inputfolder)
        .filter(pl.col("inputcellid").is_in(list(dict3dcellidto1dcellid)))
        .with_columns(pl.col("inputcellid").replace_strict(dict3dcellidto1dcellid, return_dtype=pl.Int32))
        .collect()
    )
    # save_initelemabundances writes 0.0 for a null value, thus an unknown value must stop the command here
    if dfelabundances.null_count().sum_horizontal().item() > 0:
        msg = (
            f"The slice of {inputfolder} needs one full line of mass fractions for each of its "
            f"{len(dict3dcellidto1dcellid)} cells"
        )
        raise ValueError(msg)
    return dfelabundances


def make_plot(dfplotted: pl.DataFrame, pdfoutputfile: Path | str, args: argparse.Namespace) -> None:
    """Plot the density and the mass fractions of Ni56 and Co56 against velocity."""
    fig, axesgrid = make_frame_figure()
    axis = axesgrid[0][0]
    axis.set_xlabel(r"Velocity [km/s]")
    axis.set_ylabel(r"Density [g/cm$^3$] or mass fraction")
    for col, ylabel in (("rho", r"$\rho$"), ("X_Ni56", "fNi56"), ("X_Co56", "fCo56")):
        axis.plot(dfplotted["vel_r_max_kmps"], dfplotted[col], linewidth=1.5, label=ylabel)
    axis.set_yscale("log", nonpositive="clip")
    set_legend(axis, args)
    save_figure(fig, pdfoutputfile, format="pdf", args=args)
