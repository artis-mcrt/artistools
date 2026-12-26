"""Write and inspect the grey opacity.txt and Ye.txt input files for an ARTIS model."""

import argparse
import typing as t
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from artistools.inputmodel.core import RHO_FROM_LOGRHO
from artistools.inputmodel.core import scan_modeldata
from artistools.misc import addarg_action
from artistools.misc import addarg_force
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_output
from artistools.misc import confirm_overwrite
from artistools.misc import exit_with_error
from artistools.misc import parse_cli_args
from artistools.misc import print_saved
from artistools.misc import require_action


def opacity_by_ye(outputfilepath: Path | str, griddata: pl.DataFrame) -> None:
    """Opacities from Table 1 Tanaka 2020."""
    print("Getting opacity kappa from Ye")

    Ye = pl.col("Ye")
    # a 1D model gives logrho in place of rho, e.g. the model that a dimension reduction makes
    density = pl.col("rho") if "rho" in griddata.columns else RHO_FROM_LOGRHO
    griddata = griddata.with_columns(
        opacity=pl
        .when((Ye == 0.0) & (density == 0))
        .then(0.0)
        .when(Ye <= 0.1)
        .then(19.5)
        .when(Ye <= 0.15)
        .then(32.2)
        .when(Ye <= 0.2)
        .then(22.3)
        .when(Ye <= 0.25)
        .then(5.6)
        .when(Ye <= 0.3)
        .then(5.36)
        .when(Ye <= 0.35)
        .then(3.3)
        .otherwise(0.96)
    )

    with Path(outputfilepath, "opacity.txt").open("w", encoding="utf-8") as fopacity:
        fopacity.write(f"{griddata.height}\n")
        griddata.select("inputcellid", "opacity").write_csv(
            fopacity, separator="\t", include_header=False, float_precision=10
        )


def write_ye_file(outputfilepath: Path | str, griddata: pl.DataFrame) -> None:
    """Write the per-cell electron fraction to Ye.txt in the given folder."""
    assert griddata.schema["inputcellid"].is_integer()

    with Path(outputfilepath, "Ye.txt").open("w", encoding="utf-8") as fYe:
        fYe.write(f"{griddata.height}\n")
        # ARTIS needs a number in every field, thus write a missing and a NaN electron fraction as zero
        griddata.select("inputcellid", pl.col("Ye").cast(pl.Float64).fill_null(0.0).fill_nan(0.0)).write_csv(
            fYe, separator="\t", include_header=False, float_precision=10
        )

    print_saved(Path(outputfilepath, "Ye.txt"))


def all_cells_same_opacity(outputfolder: str | Path, ngrid: int, kappa: float = 0.1) -> None:
    """Write an opacity.txt into outputfolder that gives every cell the same grey opacity [cm2/g]."""
    with Path(outputfolder, "opacity.txt").open("w", encoding="utf-8") as fopacity:
        fopacity.write(f"{ngrid}\n")
        fopacity.writelines(f"{cellid + 1}    {kappa}\n" for cellid in range(ngrid))

    print_saved(Path(outputfolder, "opacity.txt"))


def get_opacity_from_file(modelpath: Path | str) -> npt.NDArray[np.float64]:
    """Return the per-cell grey opacities [cm2/g] from a model's opacity.txt."""
    # ndmin keeps the (cellid, opacity) columns separate even for a single-cell model
    opacity_file_contents = np.loadtxt(Path(modelpath) / "opacity.txt", unpack=True, skiprows=1, ndmin=2)

    return np.asarray(opacity_file_contents[1], dtype=np.float64)


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_action(
        parser,
        choices=["uniform", "describe"],
        helptext=(
            "uniform: write an opacity.txt with the same opacity in every cell."
            " describe: report the opacities in an existing opacity.txt"
        ),
    )
    addarg_modelpath(parser, positional=True, default=Path())
    addarg_output(parser, kind="folder", default=Path(), helptext="The folder to write opacity.txt into (uniform)")
    addarg_force(parser)
    parser.add_argument("-kappa", type=float, default=0.1, help="Grey opacity for every cell [cm2/g] (uniform)")


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Write or inspect an ARTIS grey opacity.txt."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    require_action(args)

    modelpath = Path(args.modelpath)

    if args.action == "uniform":
        confirm_overwrite([args.outputfile], ("opacity.txt",), force=args.force)
        _, modelmeta = scan_modeldata(modelpath)
        if modelmeta["formatversion"] == 2:
            exit_with_error(
                f"The model.txt of {modelpath} has format version 2, and such a model has no opacity.txt",
                "sn3d does not read opacity.txt",
            )
        all_cells_same_opacity(Path(args.outputfile), modelmeta["npts_model"], kappa=args.kappa)
    else:
        opacities = get_opacity_from_file(modelpath)
        print(f"opacity.txt: {len(opacities)} cells")
        print(
            f"  kappa min {opacities.min():.4g}, max {opacities.max():.4g} cm2/g,"
            f" mean over all cells (no weights) {opacities.mean():.4g} cm2/g"
        )


# the names before the rule non-lowercase-function-name. Each alias gives a DeprecationWarning that names the new
# function
@warnings.deprecated("opacity_by_Ye is deprecated. Use opacity_by_ye.")
def opacity_by_Ye(outputfilepath: Path | str, griddata: pl.DataFrame) -> None:  # ruff:ignore[non-lowercase-function-name]
    """Return the result of opacity_by_ye, the new name of this function."""
    opacity_by_ye(outputfilepath, griddata)


@warnings.deprecated("write_Ye_file is deprecated. Use write_ye_file.")
def write_Ye_file(outputfilepath: Path | str, griddata: pl.DataFrame) -> None:  # ruff:ignore[non-lowercase-function-name]
    """Return the result of write_ye_file, the new name of this function."""
    write_ye_file(outputfilepath, griddata)
