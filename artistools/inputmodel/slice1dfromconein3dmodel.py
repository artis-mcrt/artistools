"""Extract a 1D ARTIS model from a cone around one axis of a 3D model."""

import argparse
import math
import sys
import typing as t
from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import polars.selectors as cs

from artistools.constants import day_to_s
from artistools.constants import km_to_cm
from artistools.inputmodel.core import add_derived_cols_to_modeldata
from artistools.inputmodel.core import get_middle_layer_lower_edge
from artistools.inputmodel.core import LOGRHO_FROM_RHO
from artistools.inputmodel.core import OTHERSTABLE_SUFFIX
from artistools.inputmodel.core import require_valid_cell_densities
from artistools.inputmodel.core import save_initelemabundances
from artistools.inputmodel.core import save_modeldata
from artistools.inputmodel.core import savetologfile
from artistools.inputmodel.core import scan_modeldata
from artistools.inputmodel.core import with_ye_of_column_or_yefile
from artistools.inputmodel.core import with_zero_for_negative_massfracs
from artistools.misc import addarg_force
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_output
from artistools.misc import addarg_sliceaxis
from artistools.misc import confirm_overwrite
from artistools.misc import get_model_logname
from artistools.misc import normalize_path_list
from artistools.misc import parse_cli_args
from artistools.misc import require_cartesian3d_model
from artistools.misc import resolve_slice_axis


def get_cell_centre_from_layer_index_expr(axis: str, cellwidth: float) -> pl.Expr:
    """Return the position of the centre of each cell on axis, from the index of its layer of cells.

    The index comes from the order of the values of pos_<axis>_min, as in get_profile_along_axis. The centre layer of
    an odd grid then has the position 0 exactly. A rounded pos_<axis>_mid can have either sign there.
    """
    layerindex = pl.col(f"pos_{axis}_min").rank("dense").cast(pl.Int64) - 1
    layercount = layerindex.max() + 1
    return (2 * layerindex + 1 - layercount) * (cellwidth / 2.0)


def make_cone(
    args: argparse.Namespace, dfmodel: pl.LazyFrame, modelmeta: dict[str, t.Any], logprint: Callable[..., None]
) -> pl.DataFrame:
    """Return the cells of the 3D model whose centre lies within args.coneangle / 2 of the chosen half-axis.

    The centre of a cell comes from the index of its layer on each axis and the cell width of modelmeta. Thus the
    centre cell of an odd grid has the position 0, and it is in each cone.
    """
    print("Making cone")

    logprint(f"Using cone angle of {args.coneangle} degrees")
    halfangle_radians = math.radians(args.coneangle / 2)

    # a model of equal cell widths can give only wid_init, as add_derived_cols_to_modeldata reads it
    centre1, centre2, axiscentre = (
        get_cell_centre_from_layer_index_expr(axis, modelmeta.get(f"wid_init_{axis}", modelmeta["wid_init"]))
        for axis in (args.other_axis1, args.other_axis2, args.sliceaxis)
    )
    # the angle from the half-axis is correct also for a cone of more than 180 degrees, where the tangent is negative.
    # The tolerance keeps a cell on the surface of the cone, e.g. at 45 degrees
    radius = (centre1**2 + centre2**2).sqrt()
    signedaxiscentre = axiscentre if args.positive_axis else -axiscentre
    # the centre cell has no direction, and arctan2 gives it the angle pi for a position of -0.0
    angle_from_axis = (
        pl
        .when((radius == 0.0) & (signedaxiscentre == 0.0))
        .then(pl.lit(0.0))
        .otherwise(pl.arctan2(radius, signedaxiscentre))
    )
    cone = dfmodel.filter(angle_from_axis <= halfangle_radians + 1e-12).collect()
    logprint(
        f"The cone holds {cone.height} cells: each cell whose centre lies within {args.coneangle / 2:g} degrees of the"
        f" {'+' if args.positive_axis else '-'}{args.sliceaxis} half-axis. The centre of a cell comes from the index"
        " of its layer, thus the centre cell of an odd grid is in each cone"
    )

    return cone


def get_profile_along_axis(dfmodel: pl.DataFrame, args: argparse.Namespace) -> pl.DataFrame:
    """Return the cells of the 3D model running along the chosen axis, nearest to the other two axes' origin."""
    print("Getting profile along axis")

    # each side of the slice axis takes the middle layer of an odd grid, because that layer holds the origin
    sliceedge = get_middle_layer_lower_edge(dfmodel, args.sliceaxis, positive=args.positive_axis)
    sliceposmin = pl.col(f"pos_{args.sliceaxis}_min")
    sliceaxis_cond = (sliceposmin >= sliceedge) if args.positive_axis else (sliceposmin <= sliceedge)

    return dfmodel.filter(
        (pl.col(f"pos_{args.other_axis1}_min") == get_middle_layer_lower_edge(dfmodel, args.other_axis1, positive=True))
        & (
            pl.col(f"pos_{args.other_axis2}_min")
            == get_middle_layer_lower_edge(dfmodel, args.other_axis2, positive=True)
        )
        & sliceaxis_cond
    )


def get_cone_shells(
    cone: pl.DataFrame, cone1d_bins: Sequence[float], speciescols: Sequence[str], logprint: Callable[..., None]
) -> list[dict[str, float]]:
    """Return the density and the normalised composition of each spherical shell of the cone.

    The shells end at the first empty shell after a shell with mass, because the outer shells have no mass. An empty
    shell before the first shell with mass, e.g. in a hollow core, gets rho = 0 and zero mass fractions. Ye and q are
    mass-weighted means over the cells of a shell, as in dimension_reduce_model, and tracercount is the sum.
    """
    nshells = len(cone1d_bins) - 1
    massweightedcols = [col for col in ("Ye", "q") if col in cone.columns]
    # a cell belongs to the shell with cone1d_bins[i] <= pos_r_mid < cone1d_bins[i + 1]
    shellindex = np.searchsorted(np.asarray(cone1d_bins), cone["pos_r_mid"].to_numpy(), side="right") - 1
    dfshells = (
        cone
        .with_columns(shellindex=pl.Series(shellindex, dtype=pl.Int64))
        .filter(pl.col("shellindex").is_between(0, nshells - 1))
        .group_by("shellindex")
        .agg(
            # mass of each species in each 3D cell, summed over the cells
            (cs.by_name(*speciescols, *massweightedcols) * pl.col("mass_g")).sum(),
            cs.by_name("tracercount", require_all=False).sum(),
            cellcount=pl.len(),
            total_mass_g=pl.col("mass_g").sum(),
            total_volume=pl.col("volume").sum(),
        )
        .join(
            pl.DataFrame({"shellindex": range(nshells)}, schema={"shellindex": pl.Int64}),
            on="shellindex",
            how="right",
            maintain_order="right",
        )
        .with_columns(cs.float().fill_null(0.0), cs.integer().fill_null(0))
    )

    shellrows: list[dict[str, float]] = []
    hasmass = False
    for i, shell in enumerate(dfshells.iter_rows(named=True)):
        total_mass_g = float(shell["total_mass_g"])
        total_volume = float(shell["total_volume"])

        if total_mass_g <= 0:
            assert total_volume > 0, (
                f"\nAssertion Error: No cell midpoints within cone limits for shell {i + 1}.\n"
                "The small volume contained within the cone for the innermost shell means this is quite likely to\n"
                "occur, especially for smaller cone angles and grid spacings where the inner shell radius is\n"
                "small. Also more likely to occur when ncoordgrid/2 is even, resulting in the slice axis being\n"
                "along cell minimums not cell midpoints in the 3D model. If this occurs you can either choose a \n"
                "different grid spacing (using --coneshellspacingexponent or --nshells) or increase --coneangle\n"
                "to ensure at least one cell midpoint is contained within the cone limits of the shell\n"
            )
            if not hasmass:
                # sn3d reads a shell with rho = 0 as empty, and the shells after it keep their mass
                logprint(
                    f"Shell {i + 1} is empty and inside the first shell with mass. The 1D model keeps it with rho = 0"
                    " and zero mass fractions."
                )
                shellrows.append(
                    {"inputcellid": i + 1, "r_bin_max_boundary": cone1d_bins[i + 1], "rho": 0.0}
                    | dict.fromkeys([*speciescols, *massweightedcols], 0.0)
                    | ({"tracercount": shell["tracercount"]} if "tracercount" in shell else {})
                )
                continue
            # Cells exist but all have density=0. The warning goes to the standard error, because
            # --quiet hides the standard output alone, and this warning names shells that go away.
            logprint(
                f"warning: Shell {i + 1} is empty (all 3D grid cells averaged in the shell must have density=0)."
                "This shell and all shells further out in the model will be removed from the model.\n"
                "This is safe provided this empty shell is far enough out in the model: check model file to \n"
                "confirm this is the case. If not there may be an issue with the model being read in.\n"
                "The outer regions of some models can have empty regions before there are more non-empty cells\n"
                "again at higher velocities. This should generally be in the very outer regions of models where\n"
                "the cells are too optically thin to impact the synthetic observables. However if you want cells\n"
                "in these outer regions to be included in the 1D cone can experiment with --coneangle,--nshells and\n"
                "--coneshellspacingexponent to ensure the shells for these outer regions include some non-empty 3D\n"
                "grid cell and thus the shells can be included in the 1D model.\n",
                file=sys.stderr,
            )
            break

        # the species mass summed over the cells, divided by the shell mass
        composition = {species: shell[species] / total_mass_g for species in speciescols}

        # Sum all composition values to ensure compositions are normalised to 1 in 3D model
        if not hasmass:
            logprint(
                "\nSumming all mass weighted compositions in the shells. If these values significantly\n"
                "deviate from 1 there could be an issue with the input model. The compositions for each\n"
                "shell in the output 1D model are normalised here regardless of how close to 1 they are.\n"
                "Also printing how many 3D cells make up each 1D shell in the model generated.\n\n"
                "NOTE: the compositions do not always sum exactly to 1 in the 3D model grid cells.\n"
                "From limited testing this appears to be most pronounced in the outer cells of the 3D\n"
                "models where the composition sum can deviate by ~1% from 1 when averaging the 3D cells\n"
                "into the shells in the 1D model. The composition is normalised before writing out the \n"
                "1D model but worth checking the log file to ensure the normalisation of the cells in the 3D \n"
                "model used in the 1D model shells is close to 1 before this\n"
            )
        # sum the elemental mass fractions alone. A nuclide column such as X_Ni56 already counts in
        # the mass fraction of its element, and X_Fegroup is a sum over several elements. A count of
        # the leading nuclide columns cannot do this: a model can carry X_Ni57 and X_Co57 as well
        elementcols = [col for col in speciescols if col != "X_Fegroup" and not col[-1].isdigit()]
        sum_composition_check = sum(composition[species] for species in elementcols)
        logprint(
            f"Shell {i + 1:<3}     3D cells averaged: {shell['cellcount']:<6}"
            f" composition sum before norm: {sum_composition_check}"
        )
        if sum_composition_check > 0.0:
            composition = {species: massfrac / sum_composition_check for species, massfrac in composition.items()}
        else:
            # ARTIS accepts a cell with mass and no elements, e.g. mass from particles without nucleosynthesis data
            logprint(
                f"warning: Shell {i + 1} has mass but no element mass fractions. The shell keeps zero mass fractions,"
                " thus ARTIS makes it empty.",
                file=sys.stderr,
            )

        shellrows.append(
            {"inputcellid": i + 1, "r_bin_max_boundary": cone1d_bins[i + 1], "rho": total_mass_g / total_volume}
            | composition
            | {col: shell[col] / total_mass_g for col in massweightedcols}
            | ({"tracercount": shell["tracercount"]} if "tracercount" in shell else {})
        )
        hasmass = True

    if not hasmass:
        msg = "The cone holds no cell with density, thus the 1D model has no mass. Give a larger --coneangle"
        raise ValueError(msg)
    return shellrows


def make_1d_profile(args: argparse.Namespace, logprint: Callable[..., None]) -> pl.DataFrame:
    """Make 1D model from 3D model."""
    modelpath = normalize_path_list(args.modelpath)[0]
    logprint("Making 1D model from 3D model:", get_model_logname(modelpath))
    pldfmodel, modelmeta = scan_modeldata(modelpath=modelpath, get_elemabundances=True)
    require_cartesian3d_model(
        modelmeta, "A 1D model from a cone or an axis needs", "Give --dimensionreduce 1 to makeartismodel"
    )
    require_valid_cell_densities(pldfmodel, str(modelpath))
    pldfmodel = with_ye_of_column_or_yefile(pldfmodel, modelpath, modelmeta, logprint)
    args.t_model = modelmeta["t_model_init_days"]
    if args.makefromcone:
        logprint("From a cone")
        # the shells of the cone read the radius of the mid-point and the mass of each cell
        cone = make_cone(args, add_derived_cols_to_modeldata(pldfmodel, modelmeta=modelmeta), modelmeta, logprint)
        cone = with_zero_for_negative_massfracs(cone.lazy(), "The 1D model of the cone").collect()
        N_shells = args.nshells
        # Max radius that still ensures a full shell as the cartesian grid means some
        # radius values will be greater than the max radius of the axis the cone is centred on
        r_max = modelmeta["wid_init"] * (modelmeta["ncoordgrid"] / 2)

        if args.coneshellsequalvolume:
            logprint("Spacing shells in 1D model so they have equal volume")
            V_total = (4 / 3) * np.pi * r_max**3
            cone1d_bins: list[float] = []
            for i in range(N_shells):
                r_inner = 0 if i == 0 else cone1d_bins[i - 1]
                r_outer = ((3 * V_total) / (4 * np.pi * N_shells) + r_inner**3) ** (1 / 3)
                cone1d_bins.append(r_outer)
            cone1d_bins.insert(0, 0.0)
        else:
            shell_spacing_power = args.coneshellspacingexponent  # Change this to get the desired velocity bin spacing
            logprint(f"Spacing shells in 1D model so they are equally spaced on a radius^{shell_spacing_power} grid")
            cone_radius_spacing = np.linspace(0, r_max**shell_spacing_power, N_shells + 1)
            cone1d_bins = list(np.power(cone_radius_spacing, (1 / shell_spacing_power)))
        # the element columns of a version 2 model already hold the mass of its otherstable columns
        speciescols = [
            colname for colname in cone.columns if colname.startswith("X_") and not colname.endswith(OTHERSTABLE_SUFFIX)
        ]
        shellrows = get_cone_shells(cone, cone1d_bins, speciescols, logprint)

        # Combine all bin results into a single DataFrame
        slice1d = pl.DataFrame(shellrows)
        slice1d = slice1d.with_columns(pl.col("r_bin_max_boundary") / (args.t_model * day_to_s * km_to_cm)).rename({
            "r_bin_max_boundary": "vel_r_max_kmps"
        })

    else:  # make from along chosen axis
        logprint("From along the axis")
        slice1d = get_profile_along_axis(pldfmodel.collect(), args)
        # pos_min is the inner edge of a cell. On the positive axis, the outer edge is pos_min plus the
        # cell width of the slice axis. On the negative axis, pos_min is already the outer edge, and
        # the reverse and negate step below makes the velocities positive.
        pos_outer = (
            pl.col(f"pos_{args.sliceaxis}_min") + modelmeta[f"wid_init_{args.sliceaxis}"]
            if args.positive_axis
            else pl.col(f"pos_{args.sliceaxis}_min")
        )
        slice1d = (
            # Convert positions to velocities
            slice1d
            .with_columns((pos_outer / (args.t_model * day_to_s * km_to_cm)).alias(f"pos_{args.sliceaxis}_min"))
            .rename({f"pos_{args.sliceaxis}_min": "vel_r_max_kmps"})
            # Remove columns we don't need
            .drop("inputcellid", f"pos_{args.other_axis1}_min", f"pos_{args.other_axis2}_min")
        )
    logprint("Using axis:", args.axis)

    if args.rhoscale:
        logprint("Scaling density by a factor of:", args.rhoscale)
        slice1d = slice1d.with_columns(pl.col("rho") * args.rhoscale)

    slice1d = slice1d.with_columns(logrho=LOGRHO_FROM_RHO).drop("rho")

    if not args.positive_axis and not args.makefromcone:
        # Invert rows and *velocity by -1 to make velocities positive for slice on negative axis
        slice1d = slice1d.reverse().with_columns(pl.col("vel_r_max_kmps") * -1)

    return slice1d


def make_1d_model_files(args: argparse.Namespace, logprint: Callable[..., None]) -> None:
    """Write the 1D model.txt and abundances.txt for the extracted profile."""
    slice1d = make_1d_profile(args, logprint)

    abundancecolumns = [
        column
        for column in slice1d.columns
        if column.startswith("X_")
        and not any(i.isdigit() for i in column)
        and column != "X_Fegroup"
        and not column.endswith(OTHERSTABLE_SUFFIX)
    ]

    npts_model = slice1d.height
    inputcellid = pl.Series("inputcellid", np.arange(1, npts_model + 1))

    model_df = slice1d.drop(abundancecolumns).with_columns(inputcellid)
    abundances_df = slice1d.select(abundancecolumns).with_columns(inputcellid)

    save_modeldata(dfmodel=model_df, t_model_init_days=args.t_model, outpath=Path(args.outputfile, "model_1d.txt"))

    save_initelemabundances(abundances_df, outpath=Path(args.outputfile, "abundances_1d.txt"))


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_modelpath(parser, positional=True, helptext="Path of the 3D ARTIS model with model.txt and abundances.txt")

    addarg_sliceaxis(parser, default="+x", helptext="Slice axis")

    parser.add_argument(
        "--makefromcone",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Make 1D model from a cone around the axis (--no-makefromcone samples points along the axis instead)",
    )

    parser.add_argument(
        "-coneangle", type=float, default=30.0, help="Cone angle in degrees, cone half angle given by coneangle/2"
    )

    parser.add_argument(
        "-nshells",
        type=int,
        default=100,
        help=(
            "The number of shells used when making 1D model from cone. Note the final number of shells may be lower"
            " as empty outer shells are removed from the output 1D model files"
        ),
    )

    parser.add_argument(
        "-coneshellspacingexponent",
        type=float,
        default=1.5,
        help=(
            "Vary the exponent used when selecting the radius dependence of the shell spacing"
            " when making 1D model from cone. By default the shells are spaced evenly in radius^(1.5)"
        ),
    )

    parser.add_argument(
        "--coneshellsequalvolume", action="store_true", help="Use equal volume shells when making 1D model from cone"
    )

    addarg_output(parser, kind="folder", default=Path())
    addarg_force(parser)

    parser.add_argument("-rhoscale", default=None, type=float, help="Density scale factor")
    # the older short form. The help gives -v one meaning, --verbose, as ruff and uv do
    parser.add_argument("-v", dest="rhoscale", type=float, help=argparse.SUPPRESS)


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Make 1D model from cone in 3D model."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)
    confirm_overwrite([args.outputfile], ("model_1d.txt", "abundances_1d.txt", "make1dmodellog.txt"), force=args.force)

    resolve_slice_axis(args)

    print(f"Making model from slice around {args.axis} axis")

    axes = ["x", "y", "z"]
    args.other_axis1 = next(ax for ax in axes if ax != args.sliceaxis)
    args.other_axis2 = next(ax for ax in axes if ax not in {args.sliceaxis, args.other_axis1})

    # remember: models before scaling down to artis input have x and z axis swapped compared to artis input files

    logprint = savetologfile(outputfolderpath=Path(args.outputfile), logfilename="make1dmodellog.txt")

    make_1d_model_files(args, logprint)
