"""Extract a 1D ARTIS model from the cells of a 3D model that lie along one coordinate axis."""

import argparse
import typing as t
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from artistools.constants import day_to_s
from artistools.constants import km_to_cm
from artistools.inputmodel.core import LOGRHO_FROM_RHO
from artistools.inputmodel.core import MODEL_FILE_NAMES
from artistools.inputmodel.core import require_no_ye_file_of_earlier_model
from artistools.inputmodel.core import save_initelemabundances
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
from artistools.misc import model_path_from_text
from artistools.misc import output_data
from artistools.misc import output_path_from_text
from artistools.misc import parse_cli_args
from artistools.misc import require_cartesian3d_model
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

    # the slice deletes the gridcontributions.txt of an earlier model, thus the prompt also names that file
    confirm_overwrite([args.outputfile], MODEL_FILE_NAMES, force=args.force)
    Path(args.outputfile).mkdir(parents=True, exist_ok=True)

    dict3dcellidto1dcellid, xlist, ylists = slice_3dmodel(args.modelpath, args.outputfile, args.axis)

    slice_abundance_file(args.modelpath, args.outputfile, dict3dcellidto1dcellid)

    plotfile = args.pdfoutputfile or Path(args.outputfile, "1dslice.pdf")
    if args.pdfoutputfile or args.show or args.open:
        make_plot(xlist, ylists, plotfile, args)

    dfplotted = pl.DataFrame({"vel_r_max_kmps": xlist, "rho": ylists[0], "X_Ni56": ylists[1], "X_Co56": ylists[2]})
    output_data(args, {"": dfplotted}, plotfile)


def slice_3dmodel(
    inputfolder: Path | str, outputfolder: Path | str, chosenaxis: str
) -> tuple[dict[int, int], list[float], list[list[float]]]:
    """Write a 1D model.txt of the cells along chosenaxis. Return the 3D-to-1D map of cell ids and the plot data.

    The 1D model has format version 1, and its column Ye holds the electron fractions of the 3D model. sn3d reads
    a Ye.txt in the output folder after model.txt, thus the function stops for such a file of an earlier model. The 1D
    model gets no gridcontributions.txt, thus the function deletes the file of an earlier model in the output folder.
    """
    require_no_ye_file_of_earlier_model(Path(outputfolder), inputfolder)
    dfmodel3d, modelmeta3d = scan_modeldata(inputfolder)
    require_cartesian3d_model(modelmeta3d, "The slice needs", "Give a model with 3D Cartesian coordinates")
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
        .sort("inputcellid")
        .with_columns(
            # pos_min is the inner face of a cell, but the 1D model gives the outer boundary of a shell.
            # The cell width makes that outer face, thus the first shell holds a volume
            vel_r_max_kmps=(pl.col(f"pos_{chosenaxis}_min") + wid_init) / t_model_s / km_to_cm,
            logrho=LOGRHO_FROM_RHO,
        )
        .collect()
    )
    dict3dcellidto1dcellid = {cellid3d: cellid1d for cellid1d, cellid3d in enumerate(dfslice["inputcellid"], start=1)}
    dfslice = dfslice.with_columns(inputcellid=pl.int_range(1, pl.len() + 1, dtype=pl.Int32))

    save_modeldata(
        dfslice,
        outpath=outputfolder,
        dimensions=1,
        t_model_init_days=modelmeta3d["t_model_init_days"],
        headercommentlines=[
            *modelmeta3d["headercommentlines"],
            f"slice of a 3D model along the positive {chosenaxis} axis",
        ],
    )
    delete_gridparticlecontributions(Path(outputfolder))

    ylists = [dfslice[col].to_list() for col in ("rho", "X_Ni56", "X_Co56")]
    return dict3dcellidto1dcellid, dfslice["vel_r_max_kmps"].to_list(), ylists


def slice_abundance_file(
    inputfolder: Path | str, outputfolder: Path | str, dict3dcellidto1dcellid: dict[int, int]
) -> None:
    """Write an abundances.txt holding only the cells kept by slice_3dmodel, renumbered to the 1D cell ids."""
    dfelabundances = (
        scan_initelemabundances(inputfolder)
        .filter(pl.col("inputcellid").is_in(list(dict3dcellidto1dcellid)))
        .with_columns(pl.col("inputcellid").replace_strict(dict3dcellidto1dcellid, return_dtype=pl.Int32))
        .collect()
    )
    # save_initelemabundances writes 0.0 for a null value, thus a short line must stop the command here
    if dfelabundances.height != len(dict3dcellidto1dcellid) or dfelabundances.null_count().sum_horizontal().item() > 0:
        msg = (
            f"abundances.txt in {inputfolder} does not hold a full line of mass fractions for each of the "
            f"{len(dict3dcellidto1dcellid)} cells of the slice"
        )
        raise ValueError(msg)
    save_initelemabundances(dfelabundances, outpath=outputfolder)


def make_plot(
    xlist: list[float], ylists: list[list[float]], pdfoutputfile: Path | str, args: argparse.Namespace
) -> None:
    """Plot density and the Ni56 and Co56 mass fractions of the slice against velocity, and save it as a PDF."""
    fig, axesgrid = make_frame_figure()
    axis = axesgrid[0][0]
    axis.set_xlabel(r"Velocity [km/s]")
    axis.set_ylabel(r"Density [g/cm$^3$] or mass fraction")
    ylabels = [r"$\rho$", "fNi56", "fCo56"]
    for ylist, ylabel in zip(ylists, ylabels, strict=False):
        axis.plot(xlist, ylist, linewidth=1.5, label=ylabel)
    axis.set_yscale("log", nonpositive="clip")
    set_legend(axis, args)
    save_figure(fig, pdfoutputfile, format="pdf", args=args)
