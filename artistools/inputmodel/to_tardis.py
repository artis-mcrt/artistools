"""Convert an ARTIS input model into a TARDIS model file."""

import argparse
import typing as t
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import polars.selectors as cs

from artistools.atomic import get_atomic_number
from artistools.inputmodel.core import add_derived_cols_to_modeldata
from artistools.inputmodel.core import clamped_nuclide_massfrac
from artistools.inputmodel.core import customcolsortkey
from artistools.inputmodel.core import get_abundances_of_model_cells
from artistools.inputmodel.core import OTHERSTABLE_SUFFIX
from artistools.inputmodel.core import scan_initelemabundances
from artistools.inputmodel.core import scan_modeldata
from artistools.inputmodel.core import with_otherstable_columns
from artistools.inputmodel.core import with_zero_for_negative_massfracs
from artistools.misc import addarg_force
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_output
from artistools.misc import confirm_overwrite
from artistools.misc import exit_with_error
from artistools.misc import get_model_name
from artistools.misc import model_path_from_text
from artistools.misc import parse_cli_args
from artistools.misc import print_saved


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_modelpath(parser, positional=True, default=Path(), helptext="Path of the ARTIS model")
    # the earlier name of the model path
    parser.add_argument("-inputpath", "-i", dest="modelpath", type=model_path_from_text, help=argparse.SUPPRESS)

    parser.add_argument("-temperature", "-T", type=float, default=10000.0, help="Temperature [K] for the TARDIS file")

    parser.add_argument("-dilution_factor", "-W", type=float, default=1.0, help="Dilution factor for the TARDIS file")

    parser.add_argument(
        "-abundtype",
        choices=["nuclear", "elemental"],
        default="elemental",
        help="Output nuclear or elemental abundances",
    )

    parser.add_argument(
        "-maxatomicnumber", type=int, default=92, help="Maximum atomic number of an element column or a nuclide column"
    )

    addarg_output(
        parser,
        kind="folder",
        helptext="The folder for the TARDIS model file, which has the name of the model",
        default=Path(),
    )
    addarg_force(parser)


def get_massfraction_columns(
    dfmodel: pl.DataFrame, nuclear: bool, maxatomicnumber: int, dfelabundances: pl.DataFrame | None
) -> pl.DataFrame:
    """Return the mass fraction columns of the TARDIS file, with the name of the species, e.g. O or Ni56.

    The elemental abundances give one column for each element. The nuclear abundances give each nuclide column and
    one column for each element. Such an element column holds the mass fraction of the element minus the sum of its
    nuclide columns. TARDIS reads an element symbol as an element and a different name as a nuclide. It decays the
    nuclides and adds the result to the elements, thus an element column beside its nuclide columns gives the
    remainder of that element.

    dfelabundances gives the element mass fractions of a model of format version 1. A model.txt of format version 2
    holds the remainder of each element in its column X_<element>_otherstable, and dfelabundances is then None.
    maxatomicnumber removes the columns of the elements above it, if it is above 0.
    """
    if nuclear:
        if dfelabundances is not None:
            dfmodel = with_otherstable_columns(dfmodel, dfelabundances)
        # a nuclide column ends with a mass number, e.g. X_Ni56
        massfraccols = sorted(
            (
                col
                for col in dfmodel.columns
                if col.startswith("X_")
                and col.upper() != "X_FEGROUP"
                and (col[-1].isdigit() or col.endswith(OTHERSTABLE_SUFFIX))
            ),
            key=customcolsortkey,
        )
        print(
            "An element column holds the mass fraction of the element minus the sum of its nuclide columns. TARDIS"
            " decays the nuclide columns from model_isotope_time_0 and adds the result to the elements (TARDIS source:"
            " parse_csv_mass_fractions in tardis/io/model/csvy/readers.py, and convert_to_nuclide_mass_fractions in"
            " tardis/io/model/parse_mass_fraction_configuration.py)"
        )
    else:
        massfraccols = [
            col
            for col in dfmodel.columns
            if col.startswith("X_")
            and col.upper() != "X_FEGROUP"
            and not col.endswith(OTHERSTABLE_SUFFIX)
            and not col[-1].isdigit()
        ]

    return dfmodel.select(
        clamped_nuclide_massfrac(pl.col(col)).alias(col.removeprefix("X_").removesuffix(OTHERSTABLE_SUFFIX))
        for col in massfraccols
        if maxatomicnumber <= 0 or get_atomic_number(col) <= maxatomicnumber
    )


def get_tardis_table(
    dfmodel: pl.DataFrame, dfmassfracs: pl.DataFrame, temperature: float, dilution_factor: float
) -> pl.DataFrame:
    """Return the rows of the CSV part of a TARDIS model: the inner edge, then each ARTIS shell.

    TARDIS reads the velocity of the first row of the CSV part as the inner edge of the innermost shell. It reads the
    velocity of each other row as the outer edge of a shell, and it discards the cell values of the first row. Thus
    the first row holds the inner edge of the innermost ARTIS shell, which is 0 km/s for an ARTIS model. Its cell
    values are a copy of the values of the innermost shell. Each other row holds the outer edge and the values of one
    ARTIS shell.

    TARDIS also takes the first velocity as its inner boundary, if the YAML header of the file gives no
    v_inner_boundary. An inner boundary at 0 km/s has the radius 0, thus the function tells the user to add that key.
    """

    def format_scientific(column: pl.Series) -> pl.Series:
        """Format a column with four decimal digits in the scientific notation, e.g. 1.2345e-03."""
        return pl.Series(column.name, np.char.mod("%.4e", column.cast(pl.Float64).to_numpy()))

    dfshells = pl.DataFrame([
        dfmodel["vel_r_max_kmps"].cast(pl.Float64).alias("velocity"),
        format_scientific(dfmodel["rho"]).alias("density"),
        pl.repeat(str(temperature), dfmodel.height, dtype=pl.String, eager=True).alias("t_rad"),
        pl.repeat(str(dilution_factor), dfmodel.height, dtype=pl.String, eager=True).alias("dilution_factor"),
        *[format_scientific(column) for column in dfmassfracs.iter_columns()],
    ])
    inneredge_kmps = float(dfmodel["vel_r_min_kmps"].item(0))
    print(
        f"The first row gives the inner edge of the innermost shell at {inneredge_kmps} km/s. TARDIS discards the cell"
        " values of that row, and the row holds a copy of the values of the innermost shell. Each other row gives the"
        " outer edge and the values of one ARTIS shell (TARDIS documentation: Edge-Defined and Cell-Defined Values)."
    )
    print(
        "TARDIS takes the first velocity as its inner boundary, if the YAML header gives no v_inner_boundary (TARDIS"
        " source: radial1d_homologous.py and config_reader.py). An inner boundary at 0 km/s has the radius 0. Before a"
        " TARDIS run, add the line `v_inner_boundary: <velocity> km/s` to the YAML header, with a velocity above 0."
    )
    # TARDIS discards the cell values of the first row, thus that row takes the valid values of the innermost shell
    return pl.concat([dfshells.head(1).with_columns(velocity=pl.lit(inneredge_kmps, dtype=pl.Float64)), dfshells])


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Convert an ARTIS format model to TARDIS format."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    temperature = args.temperature
    dilution_factor = args.dilution_factor

    modelpath = Path(args.modelpath)
    # the file has the name of the model, thus the check needs no data and comes before the work
    confirm_overwrite([args.outputfile], (f"{get_model_name(modelpath)}.csvy",), force=args.force)

    pldfmodel, modelmeta = scan_modeldata(modelpath, get_elemabundances=(args.abundtype == "elemental"))
    if modelmeta["dimensions"] != 1:
        # a TARDIS model holds one radial velocity for each shell, which only a 1D model gives
        exit_with_error(
            f"The model is {modelmeta['dimensions']}D, and TARDIS takes a 1D model",
            "Reduce the model to 1D first, e.g. `artistools inputmodel makeartismodel --dimensionreduce 1`",
        )

    t_model_init_days = modelmeta["t_model_init_days"]
    pldfmodel = with_zero_for_negative_massfracs(pldfmodel, "The TARDIS file")

    dfmodel = (
        add_derived_cols_to_modeldata(pldfmodel, modelmeta=modelmeta)
        .select("inputcellid", "vel_r_min_kmps", "vel_r_max_kmps", "rho", cs.starts_with("X_"))
        .collect()
    )
    nuclear = args.abundtype == "nuclear"
    # a model.txt of format version 2 has no abundances.txt. Its otherstable columns hold the remainder of each element
    dfelabundances = (
        get_abundances_of_model_cells(scan_initelemabundances(modelpath), dfmodel.lazy(), modelpath).collect()
        if nuclear and modelmeta.get("formatversion", 1) == 1
        else None
    )
    dfmassfracs = get_massfraction_columns(dfmodel, nuclear, args.maxatomicnumber or 0, dfelabundances)

    modelname = get_model_name(modelpath)
    outputfilepath = Path(args.outputfile, f"{modelname}.csvy")
    dictmeta = {
        "name": modelname,
        "description": "This model was converted from ARTIS format with artistools",
        "model_density_time_0": f"{t_model_init_days} day",
        "model_isotope_time_0": f"{t_model_init_days} day",
        "tardis_model_config_version": "v1.0",
        "datatype": {
            "fields": [
                {
                    "name": "velocity",
                    "unit": "km/s",
                    "desc": (
                        "inner edge of the innermost shell in the first row,"
                        " and outer edge of a shell in each other row"
                    ),
                },
                {"name": "density", "unit": "g/cm^3", "desc": "density of shell"},
                {"name": "t_rad", "unit": "K", "desc": "radiative temperature"},
                {"name": "dilution_factor", "desc": "dilution factor of shell"},
                *[
                    {
                        "name": species,
                        "desc": f"mass fraction of {species} minus the sum of its nuclide columns"
                        if nuclear and species.isalpha()
                        else f"fractional {species} abundance",
                    }
                    for species in dfmassfracs.columns
                ],
            ]
        },
    }
    from yaml import dump as yamldump

    dfout = get_tardis_table(dfmodel, dfmassfracs, temperature, dilution_factor)

    with outputfilepath.open("w", encoding="utf-8") as fileout:
        fileout.write("---\n")
        yamldump(dictmeta, fileout, sort_keys=False)
        fileout.write("---\n")
        fileout.flush()
        dfout.write_csv(fileout, separator=",", quote_style="never")

    print_saved(outputfilepath)
