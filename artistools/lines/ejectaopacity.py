"""Script for computing binned expansion opacities and Planck-mean opacities in postprocessing."""

import argparse
import math
import time
import typing as t
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from artistools.lines.core import addarg_excitationtemperature
from artistools.lines.core import check_selected_estimators
from artistools.lines.core import DEFAULT_TAUCAPS
from artistools.lines.core import get_cell_batches
from artistools.lines.core import get_cell_estimators
from artistools.lines.core import get_excitation_temperature_column
from artistools.lines.core import get_expansion_opacities
from artistools.lines.core import get_expopac_grid
from artistools.lines.core import get_lambda_bin_edges
from artistools.lines.core import get_opacity_atomic_data
from artistools.lines.core import get_opacity_columns
from artistools.lines.core import get_opacity_lines
from artistools.lines.core import get_planck_mean_opacities
from artistools.lines.core import print_planck_mean_method
from artistools.misc import addarg_force
from artistools.misc import addarg_modelgridindex
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_output
from artistools.misc import addarg_timedays
from artistools.misc import addarg_timestep
from artistools.misc import confirm_overwrite
from artistools.misc import exit_with_error
from artistools.misc import format_range_list
from artistools.misc import get_bad_timestep_message
from artistools.misc import get_column_description_lines
from artistools.misc import get_model_logname
from artistools.misc import get_progress_class
from artistools.misc import get_provenance_lines
from artistools.misc import get_timestep_of_timedays
from artistools.misc import get_timestep_time
from artistools.misc import get_timestep_times
from artistools.misc import parse_cli_args
from artistools.misc import parse_range_list
from artistools.misc import print_detail
from artistools.misc import print_modelpath
from artistools.misc import print_or_write_table
from artistools.misc import print_product
from artistools.misc import print_saved
from artistools.misc import print_warning
from artistools.misc import wavelength_angstroms_arg
from artistools.misc import WAVELENGTH_UNIT_HELP
from artistools.misc import write_text_file_atomic

# the bins of a model with no ARTIS grid in rpkt.h or rpkt.cc
DEFAULT_LAMBDAMIN_ANGSTROMS: t.Final = 20.0
DEFAULT_LAMBDAMAX_ANGSTROMS: t.Final = 50000.0
DEFAULT_DELTALAMBDA_ANGSTROMS: t.Final = 10.0

PLANCKMEAN_CELLS_FILENAME: t.Final = "ejectaopacity_planckmean_cells.txt"
PLANCKMEAN_MASSWEIGHTED_FILENAME: t.Final = "ejectaopacity_planckmean.txt"

PLANCK_FRACTION_METHOD: t.Final = (
    "planck_fraction_in_range is the exact integral of B_lambda at T_exc over the bins, divided by the integral over"
    " all wavelengths."
)


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_timestep(parser, helptext="Timesteps to select, e.g. 40, a range 30-40, a list 15,22,40, or last")
    addarg_timedays(
        parser,
        kind="str",
        helptext="Times to select, e.g. 5 or a list 0.5,1,5. Each time selects the timestep that holds it",
    )
    addarg_modelpath(parser, positional=True, default=Path(), helptext="Path of the ARTIS model")
    parser.add_argument(
        "--show_binned_opacities",
        action="store_true",
        help=(
            "Show the binned opacities for each cell (can be very large). With -o, write one file of the binned"
            " opacities for each timestep"
        ),
    )
    addarg_modelgridindex(
        parser, helptext="Cells to select, e.g. 12, a range 3-7, or a list 2,10,20. The default is all the cells"
    )

    # every command that reads a range of wavelengths takes both spellings, thus -xmin reaches this
    # command as well. This one bins the opacities over that range, and it draws no plot
    parser.add_argument(
        "-xmin",
        "-lambdamin",
        type=wavelength_angstroms_arg,
        default=None,
        help=(
            "Minimum wavelength of the binned opacities. The default is the ARTIS grid of the model, or"
            f" {DEFAULT_LAMBDAMIN_ANGSTROMS:g} Angstroms. {WAVELENGTH_UNIT_HELP}"
        ),
    )
    parser.add_argument(
        "-xmax",
        "-lambdamax",
        type=wavelength_angstroms_arg,
        default=None,
        help=(
            "Maximum wavelength of the binned opacities. The default is the ARTIS grid of the model, or"
            f" {DEFAULT_LAMBDAMAX_ANGSTROMS:g} Angstroms. {WAVELENGTH_UNIT_HELP}"
        ),
    )
    parser.set_defaults(xrangeisselection=True)
    parser.add_argument(
        "-deltalambda",
        type=float,
        default=None,
        help=(
            "Wavelength bin width in Angstroms for binned opacities. The default is the ARTIS grid of the model, or"
            f" {DEFAULT_DELTALAMBDA_ANGSTROMS:g}"
        ),
    )
    addarg_excitationtemperature(parser)
    addarg_output(
        parser,
        kind="folder",
        helptext=(
            "Folder for the space-separated text files of the opacities. Without -o, the command prints the opacities"
        ),
    )
    addarg_force(parser)


def get_selected_timesteps(
    modelpath: Path | str, timestep: str | int | None, timedays: str | float | None
) -> list[int]:
    """Return the sorted timesteps that --timestep or --timedays names, or exit with an error.

    --timestep reads the text of parse_range_list, in which "last" names the final timestep. Each time of --timedays
    selects the timestep that holds it.
    """
    if timestep is not None and timedays is not None:
        exit_with_error("Specify only one of --timestep and --timedays")
    if timedays is not None:
        return sorted({get_timestep_of_timedays(modelpath, item) for item in str(timedays).split(",")})
    if timestep is None:
        exit_with_error("The command has no time", "Give a time or a timestep, e.g. --timedays 5 or --timestep 30")

    lasttimestep = len(get_timestep_times(modelpath, loc="mid")) - 1
    timesteps = parse_range_list(str(timestep), dictvars={"last": lasttimestep})
    if outsidetimesteps := [ts for ts in timesteps if not 0 <= ts <= lasttimestep]:
        msg = get_bad_timestep_message(modelpath, outsidetimesteps[0])
        raise ValueError(msg)
    return timesteps


def get_bin_edges(
    modelpath: Path | str, lambdamin: float | None, lambdamax: float | None, deltalambda: float | None
) -> list[float]:
    """Return the edges of the wavelength bins in Angstroms, and log them.

    A model with an ARTIS grid in rpkt.h or rpkt.cc takes bins on the lattice of that grid. Each edge is the start of
    the ARTIS grid plus a whole number of bin widths. With the ARTIS width, the bins in the range of the ARTIS bins are
    the ARTIS bins. The bins touch the range from lambdamin to lambdamax, and each argument replaces its value of the
    ARTIS grid. A model with no ARTIS grid takes bins from lambdamin, with the defaults of this module. The first bin
    starts at zero or above, because the Planck function has no value at a wavelength of zero or below.
    """
    if lambdamin is not None and lambdamin < 0.0:
        msg = f"The minimum wavelength {lambdamin:g} Angstroms is below zero. Give a wavelength of zero or above"
        raise ValueError(msg)
    grid = get_expopac_grid(modelpath)
    if grid is None:
        edges = get_lambda_bin_edges(
            DEFAULT_LAMBDAMIN_ANGSTROMS if lambdamin is None else lambdamin,
            DEFAULT_LAMBDAMAX_ANGSTROMS if lambdamax is None else lambdamax,
            DEFAULT_DELTALAMBDA_ANGSTROMS if deltalambda is None else deltalambda,
        )
        print_detail(
            f"The {len(edges) - 1} bins of {edges[1] - edges[0]:g} Angstroms go from {edges[0]:g} to {edges[-1]:g}"
            " Angstroms. The model has no ARTIS grid in artis/rpkt.h or artis/rpkt.cc"
        )
        return edges

    gridstart, gridend, gridwidth = grid
    width = gridwidth if deltalambda is None else deltalambda
    lower = gridstart if lambdamin is None else lambdamin
    upper = gridend if lambdamax is None else lambdamax
    if upper <= lower or width <= 0.0:
        msg = f"The wavelength range {lower:g} to {upper:g} Angstroms holds no bin of width {width:g} Angstroms"
        raise ValueError(msg)

    # a division of a whole number of bins can give e.g. 969.9999999999999, thus the tolerance keeps it whole
    firstbin = max(math.floor((lower - gridstart) / width + 1e-9), math.ceil(-gridstart / width - 1e-9))
    endbin = math.ceil((upper - gridstart) / width - 1e-9)
    artisbincount = round((gridend - gridstart) / gridwidth)
    isartiswidth = width == gridwidth
    if isartiswidth and gridend < upper < gridend + width:
        # the expopac_lambdamax of ARTIS can be after the end of the last ARTIS bin, and ARTIS has no bin there
        endbin = artisbincount
    if endbin <= firstbin:
        msg = (
            f"The range {lower:g} to {upper:g} Angstroms holds no ARTIS bin, because the ARTIS bins go from"
            f" {gridstart:g} to {gridend:g} Angstroms"
        )
        raise ValueError(msg)

    edges = [gridstart + binindex * width for binindex in range(firstbin, endbin + 1)]
    isartisbins = isartiswidth and firstbin >= 0 and endbin <= artisbincount
    bintext = f"The {len(edges) - 1} bins of {width:g} Angstroms from {edges[0]:g} to {edges[-1]:g} Angstroms"
    print_detail(
        f"{bintext} are expansion opacity bins of ARTIS"
        if isartisbins
        else f"{bintext} are on the lattice of the ARTIS bins, which go from {gridstart:g} to {gridend:g} Angstroms"
    )
    return edges


def get_binned_filename(timestep: int, time_days: float) -> str:
    """Return the name of the file of the binned opacities at a timestep, e.g. ejectaopacity_binned_ts15_0.505d.txt."""
    return f"ejectaopacity_binned_ts{timestep:02d}_{time_days:.3f}d.txt"


def get_binned_columns() -> list[str]:
    """Return the columns of the table that get_binned_table returns."""
    return [
        "modelgridindex",
        "lambda_angstroms_lower",
        "lambda_angstroms_upper",
        *(f"{column}_cm2_per_g" for column in get_opacity_columns(DEFAULT_TAUCAPS)),
    ]


def get_binned_table(dfbinnedopacities: pl.DataFrame, lambda_bin_edges: Sequence[float]) -> pl.DataFrame:
    """Return the binned opacities of each cell with the edges of each bin, for the output."""
    deltalambda = lambda_bin_edges[1] - lambda_bin_edges[0]
    lower = lambda_bin_edges[0] + pl.col("lambda_angstroms_binindex") * deltalambda
    return dfbinnedopacities.select(
        "modelgridindex",
        lower.alias("lambda_angstroms_lower"),
        (lower + deltalambda).alias("lambda_angstroms_upper"),
        *(pl.col(column).alias(f"{column}_cm2_per_g") for column in get_opacity_columns(DEFAULT_TAUCAPS)),
    ).select(get_binned_columns())


def get_method_lines(temperaturecolumn: str, lambda_bin_edges: Sequence[float]) -> list[str]:
    """Return the comment lines that give the method of the opacities in an output file."""
    return [
        "The opacities come from the LTE level populations at T_exc and the ion populations of the ARTIS estimators.",
        f"T_exc is the estimator {temperaturecolumn} of each cell.",
        (
            f"The {len(lambda_bin_edges) - 1} bins of {lambda_bin_edges[1] - lambda_bin_edges[0]:g} Angstroms go from"
            f" {lambda_bin_edges[0]:g} to {lambda_bin_edges[-1]:g} Angstroms."
        ),
        "The Planck mean of a cell weights the bins with the Planck function B_lambda at T_exc of the cell.",
        PLANCK_FRACTION_METHOD,
        "The mean over the cells takes the mass of each cell with a T_exc as its weight.",
    ]


def get_timestep_planck_means(
    args: argparse.Namespace,
    adata: pl.DataFrame,
    timestep: int,
    modelgridindices: Sequence[int] | None,
    lambda_bin_edges: Sequence[float],
    temperaturecolumn: str,
    methodlines: Sequence[str],
    binnedfile: Path | None,
) -> pl.DataFrame:
    """Return the Planck mean of the expansion opacity of each cell at the timestep, and give the binned opacities.

    The function reads the estimators of one timestep, thus the memory does not grow with the number of timesteps.
    Each batch of cells goes to binnedfile when its calculation ends, thus the memory does not grow with the number of
    cells. With no binnedfile, --show-binned-opacities prints each batch.
    """
    time_days = get_timestep_time(args.modelpath, timestep)
    dfestimators = get_cell_estimators(args.modelpath, timestep, modelgridindices, temperaturecolumn)
    edges = list(lambda_bin_edges)
    deltalambda = edges[1] - edges[0]
    opacitylines = get_opacity_lines(adata, dfestimators.columns, edges, time_days)
    planckframes: list[pl.DataFrame] = []

    def calculate_batches(binnedstream: t.TextIO | None) -> None:
        if binnedstream is not None:
            binnedstream.writelines(
                f"# {line}\n"
                for line in (
                    *get_provenance_lines(args),
                    f"The binned opacities of each cell at timestep {timestep}, at the mid time {time_days:.6g} days.",
                    *methodlines,
                    *get_column_description_lines(get_binned_columns()),
                )
            )
        # the bar gives the rate and the time until the end of the timestep, which a model of many cells needs
        batches = get_progress_class()(
            get_cell_batches(dfestimators, len(edges) - 1),
            desc=f"Calculating the opacities of timestep {timestep}",
            unit="batch",
        )
        for batchindex, dfcellbatch in enumerate(batches):
            dfbinnedopacities = get_expansion_opacities(opacitylines, dfcellbatch, edges, time_days)
            if binnedstream is not None:
                get_binned_table(dfbinnedopacities, edges).write_csv(
                    binnedstream, separator=" ", null_value="nan", include_header=batchindex == 0
                )
            elif args.show_binned_opacities:
                print_product(args, dfbinnedopacities)
            planckframes.append(get_planck_mean_opacities(dfbinnedopacities, deltalambda))

    if binnedfile is None:
        calculate_batches(None)
    else:
        write_text_file_atomic(binnedfile, calculate_batches)
        print_saved(binnedfile)

    return (
        pl
        .concat(planckframes)
        .join(dfestimators.select("modelgridindex", "vel_r_mid_on_c", "rho", "T_exc"), on="modelgridindex", how="left")
        .select(
            pl.lit(timestep).alias("timestep"),
            pl.lit(time_days).alias("time_days"),
            "modelgridindex",
            "vel_r_mid_on_c",
            "rho",
            "T_exc",
            "mass_g",
            pl.col("planckmean_opacity").alias("planckmean_exopac_cm2_per_g"),
            "planck_fraction_in_range",
        )
    )


def get_massweighted_planck_means(dfplanckcells: pl.DataFrame) -> pl.DataFrame:
    """Return the mass-weighted mean of the Planck means and of the Planck fractions of the cells at each timestep."""
    mass = pl.col("mass_g")
    return dfplanckcells.group_by("timestep", "time_days", maintain_order=True).agg(
        cellcount=pl.len(),
        mass_g=mass.sum(),
        planckmean_exopac_cm2_per_g=(pl.col("planckmean_exopac_cm2_per_g") * mass).sum() / mass.sum(),
        planck_fraction_in_range=(pl.col("planck_fraction_in_range") * mass).sum() / mass.sum(),
    )


def calculate_planck_means(
    args: argparse.Namespace,
    timesteps: Sequence[int],
    modelgridindices: Sequence[int] | None,
    lambda_bin_edges: Sequence[float],
    temperaturecolumn: str,
    methodlines: Sequence[str],
    cellsfile: Path | None,
) -> pl.DataFrame:
    """Return the mass-weighted mean of the Planck means of the cells at each timestep, and print it.

    With cellsfile, the Planck means of the cells of each timestep go to that file when the timestep ends. Thus the
    memory does not grow with the number of timesteps. Without cellsfile, the function prints them. With -o and
    --show-binned-opacities, it also writes one file of the binned opacities for each timestep.
    """
    adata = get_opacity_atomic_data(args.modelpath)
    binnedfolder: Path | None = args.outputfile if args.show_binned_opacities else None
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_rows(5000)
    massweightedframes: list[pl.DataFrame] = []

    def calculate_timesteps(cellsstream: t.TextIO | None) -> None:
        time_start = time.perf_counter()
        for timestepindex, timestep in enumerate(timesteps):
            time_days = get_timestep_time(args.modelpath, timestep)
            print(f"\nTimestep {timestep} at {time_days:.3f}d")
            binnedfile = None if binnedfolder is None else binnedfolder / get_binned_filename(timestep, time_days)
            dfplanckmean = get_timestep_planck_means(
                args, adata, timestep, modelgridindices, lambda_bin_edges, temperaturecolumn, methodlines, binnedfile
            )
            if cellsstream is None:
                print_product(args, dfplanckmean)
            else:
                if timestepindex == 0:
                    cellsstream.writelines(
                        f"# {line}\n"
                        for line in (
                            *get_provenance_lines(args),
                            "The Planck mean of the expansion opacity of each cell.",
                            *methodlines,
                            *get_column_description_lines(dfplanckmean.columns),
                        )
                    )
                dfplanckmean.write_csv(cellsstream, separator=" ", null_value="nan", include_header=timestepindex == 0)
            dfglobalplanckmean = get_massweighted_planck_means(dfplanckmean)
            if dfglobalplanckmean.is_empty():
                print_warning(
                    f"No selected cell has a finite T_exc above zero at timestep {timestep}, thus the timestep has no"
                    " Planck mean"
                )
            else:
                globalplanckmean = dfglobalplanckmean["planckmean_exopac_cm2_per_g"].item()
                print_product(args, f"Global Planck mean opacity: {globalplanckmean:.4g} cm^2/g")
            massweightedframes.append(dfglobalplanckmean)

            secondspertimestep = (time.perf_counter() - time_start) / (timestepindex + 1)
            timesteps_remaining = len(timesteps) - timestepindex - 1
            print_detail(
                f"Average seconds per timestep: {secondspertimestep:.1f}. timesteps remaining: {timesteps_remaining}."
                f" time remaining: {secondspertimestep * timesteps_remaining:.1f}s"
            )

    if cellsfile is None:
        calculate_timesteps(None)
    else:
        write_text_file_atomic(cellsfile, calculate_timesteps)
        print_saved(cellsfile)
    return pl.concat(massweightedframes)


def confirm_output_overwrite(args: argparse.Namespace, outputfolder: Path, timesteps: Sequence[int]) -> None:
    """Stop the command before the calculation if the user does not agree to overwrite the output files."""
    binnedfilenames = (
        [get_binned_filename(ts, get_timestep_time(args.modelpath, ts)) for ts in timesteps]
        if args.show_binned_opacities
        else []
    )
    confirm_overwrite(
        [outputfolder],
        [PLANCKMEAN_CELLS_FILENAME, PLANCKMEAN_MASSWEIGHTED_FILENAME, *binnedfilenames],
        force=args.force,
    )


def write_massweighted_planck_table(
    args: argparse.Namespace, outputfolder: Path, dfmassweighted: pl.DataFrame, methodlines: Sequence[str]
) -> None:
    """Write the mass-weighted means of the Planck means of the cells to the output folder."""
    print_or_write_table(
        args,
        dfmassweighted,
        outputfolder / PLANCKMEAN_MASSWEIGHTED_FILENAME,
        commentlines=[
            "The mass-weighted mean of the Planck means of the expansion opacity of the cells.",
            *methodlines,
            *get_column_description_lines(dfmassweighted.columns),
        ],
    )


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Compute binned expansion opacities and Planck-mean opacities in postprocessing."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    timesteps = get_selected_timesteps(args.modelpath, args.timestep, args.timedays)
    # an empty list of cells from a script selects all the cells, as a command line with no --cell does
    modelgridindices: list[int] | None = args.modelgridindex or None
    print(f"Opacities of {get_model_logname(args.modelpath)} at timesteps {format_range_list(timesteps)}")
    print_modelpath(args.modelpath)
    # the calculation of all the timesteps can take hours, thus a missing timestep or cell stops the command first
    check_selected_estimators(args.modelpath, timesteps, modelgridindices)
    temperaturecolumn = get_excitation_temperature_column(args.modelpath, args.exctemperature)
    lambda_bin_edges = get_bin_edges(args.modelpath, args.xmin, args.xmax, args.deltalambda)
    print_planck_mean_method(lambda_bin_edges[0], lambda_bin_edges[-1])
    print_detail(PLANCK_FRACTION_METHOD)
    outputfolder: Path | None = args.outputfile
    if outputfolder is not None:
        confirm_output_overwrite(args, outputfolder, timesteps)

    methodlines = get_method_lines(temperaturecolumn, lambda_bin_edges)
    dfmassweighted = calculate_planck_means(
        args,
        timesteps,
        modelgridindices,
        lambda_bin_edges,
        temperaturecolumn,
        methodlines,
        cellsfile=None if outputfolder is None else outputfolder / PLANCKMEAN_CELLS_FILENAME,
    )
    if outputfolder is not None:
        write_massweighted_planck_table(args, outputfolder, dfmassweighted, methodlines)
