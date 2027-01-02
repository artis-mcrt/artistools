"""Convert a sub-Chandrasekhar detonation model of Shen et al. (2018) to ARTIS format.

Reference: Shen K. J., Kasen D., Miles B. J., Townsley D. M., 2018, ApJ, 854, 52, doi:10.3847/1538-4357/aaa8de.
"""

import argparse
import math
import typing as t
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from artistools.atomic import get_atomic_number
from artistools.atomic import get_elsymbol
from artistools.constants import day_to_s
from artistools.constants import km_to_cm
from artistools.constants import Msun_to_g
from artistools.inputmodel.core import MODEL_FILE_NAMES
from artistools.inputmodel.core import require_no_ye_file_of_earlier_model
from artistools.inputmodel.core import save_modeldata
from artistools.inputmodel.rprocess_from_trajectory import delete_gridparticlecontributions
from artistools.misc import addarg_force
from artistools.misc import addarg_output
from artistools.misc import confirm_overwrite
from artistools.misc import parse_cli_args
from artistools.misc import read_wsv


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    parser.add_argument("-inputpath", "-i", default="1.00_5050.dat", help="Path of input file")
    addarg_output(parser, kind="folder", default=Path())
    addarg_force(parser)


def get_nuclide_atomic_number(species: str) -> int:
    """Return the atomic number of a nuclide column of the input file, and 0 for the neutron.

    A nuclide list gives a mass number with each element, thus "n" and "p" without one are the free nucleons. The
    function get_atomic_number reads such a name without digits as nitrogen and phosphorus, and "p1" as phosphorus.
    """
    match species.lower():
        case "n":
            return 0
        case "p" | "p1":
            return 1
        case _:
            return get_atomic_number(species)


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Convert Shen et al. 2018 models to ARTIS format."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)
    convert_shen_model(args.inputpath, Path(args.outputfile), force=args.force)


def convert_shen_model(inputpath: Path | str, outputfolder: Path, *, force: bool) -> None:
    """Write the ARTIS model for a detonation model."""
    require_no_ye_file_of_earlier_model(outputfolder, inputpath)
    # the converter deletes the gridcontributions.txt of an earlier model, thus the prompt also names that file
    confirm_overwrite([outputfolder], MODEL_FILE_NAMES, force=force)
    datain = read_wsv(inputpath)
    # If a row disappears, the next shell gets its mass.
    if missing := [name for name, count in datain.null_count().row(0, named=True).items() if count]:
        msg = f"{inputpath} has no value for some shells in the columns {', '.join(missing)}"
        raise ValueError(msg)

    isotopesofelem: dict[int, list[str]] = {}
    for species in datain.columns[5:]:
        atomic_number = get_nuclide_atomic_number(species)
        isotopesofelem.setdefault(atomic_number, []).append(species)

    t_model_init_seconds = 10.0
    t_model_init_days = t_model_init_seconds / day_to_s

    # the shell masses and radii come from the enclosed mass and velocity of each cell's outer boundary
    dfshells = (
        datain
        .with_row_index("cellid", offset=1)  # ARTIS cell ids count from one
        .with_columns(m_enc_outer=pl.col("m") * Msun_to_g, v_outer=pl.col("v") / km_to_cm)
        .with_columns(
            m_shell_grams=pl.col("m_enc_outer") - pl.col("m_enc_outer").shift(1, fill_value=0.0),
            r_outer=pl.col("v_outer") * km_to_cm * t_model_init_seconds,
            r_inner=pl.col("v_outer").shift(1, fill_value=0.0) * km_to_cm * t_model_init_seconds,
        )
        .with_columns(
            rho=pl.col("m_shell_grams") / (4.0 / 3.0 * math.pi * (pl.col("r_outer") ** 3 - pl.col("r_inner") ** 3)),
            X_Fegroup=pl.sum_horizontal([
                pl.col(species)
                for atomic_number, specieslist in isotopesofelem.items()
                if 26 <= atomic_number <= 30
                for species in specieslist
            ]),
        )
    )

    m_enc_outer = float(dfshells["m_enc_outer"].item(-1))
    tot_ni56mass = float((dfshells["m_shell_grams"] * dfshells["ni56"]).sum())

    dfmodel = dfshells.select(
        inputcellid=pl.col("cellid"),
        vel_r_max_kmps=pl.col("v_outer"),
        logrho=pl.col("rho").log10(),
        X_Fegroup=pl.col("X_Fegroup"),
        X_Ni56=pl.col("ni56"),
        X_Co56=pl.col("co56"),
        X_Fe52=pl.col("fe52"),
        X_Cr48=pl.col("cr48"),
        X_Ni57=pl.col("ni57"),
        X_Co57=pl.col("co57"),
    )

    dfelabundances = dfshells.select(
        pl.col("cellid").alias("inputcellid"),
        *(
            # an element with no column in the file has a mass fraction of zero
            (
                pl.sum_horizontal(isotopesofelem[atomic_number]) if atomic_number in isotopesofelem else pl.lit(0.0)
            ).alias(f"X_{get_elsymbol(atomic_number)}")
            for atomic_number in range(1, 31)
        ),
    )

    print(f"M_tot  = {m_enc_outer / Msun_to_g:.3f} solMass")
    print(f"M_Ni56 = {tot_ni56mass / Msun_to_g:.3f} solMass")

    save_modeldata(dfmodel, t_model_init_days=t_model_init_days, outpath=outputfolder, dfelabundances=dfelabundances)
    delete_gridparticlecontributions(outputfolder)
