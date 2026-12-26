"""Convert a CMFGEN SN_HYDRO_DATA snapshot to ARTIS model.txt and abundances.txt."""

import argparse
import typing as t
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import polars as pl

from artistools.atomic import get_elsymbol
from artistools.constants import day_to_s
from artistools.constants import km_to_cm
from artistools.constants import Msun_to_g
from artistools.inputmodel.core import MODEL_FILE_NAMES
from artistools.inputmodel.core import require_no_ye_file_of_earlier_model
from artistools.inputmodel.core import save_modeldata
from artistools.inputmodel.fromcmfgen.rd_cmfgen import rd_sn_hydro_data
from artistools.inputmodel.rprocess_from_trajectory import delete_gridparticlecontributions
from artistools.misc import addarg_force
from artistools.misc import addarg_output
from artistools.misc import confirm_overwrite
from artistools.misc import parse_cli_args

# CMFGEN abbreviates species rather than using element symbols, so get_atomic_number cannot read these
CMFGEN_SPECIES_ATOMIC_NUMBER: t.Final[Mapping[str, int]] = MappingProxyType({
    "HYD": 1,
    "HE": 2,
    "CARB": 6,
    "NIT": 7,
    "OXY": 8,
    "FLU": 9,
    "NEON": 10,
    "SOD": 11,
    "MAG": 12,
    "ALUM": 13,
    "SIL": 14,
    "PHOS": 15,
    "SUL": 16,
    "CHL": 17,
    "ARG": 18,
    "POT": 19,
    "CAL": 20,
    "SCAN": 21,
    "TIT": 22,
    "VAN": 23,
    "CHRO": 24,
    "MAN": 25,
    "IRON": 26,
    "COB": 27,
    "NICK": 28,
    "BAR": 56,
})


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    parser.add_argument("-snapshot", default="SN_HYDRO_DATA_1.300d", help="CMFGEN SN_HYDRO_DATA snapshot file")
    addarg_output(parser, kind="folder", default=Path(), helptext="The folder to write model.txt/abundances.txt to")
    addarg_force(parser)


def get_cmfgen_atomic_numbers(specnames: Sequence[str]) -> list[int]:
    """Return the atomic number of each CMFGEN species name, in the snapshot's own order."""
    unknown = [name for name in specnames if name not in CMFGEN_SPECIES_ATOMIC_NUMBER]
    if unknown:
        msg = f"Unknown CMFGEN species names {unknown}. Add them to CMFGEN_SPECIES_ATOMIC_NUMBER."
        raise ValueError(msg)

    return [CMFGEN_SPECIES_ATOMIC_NUMBER[name] for name in specnames]


def get_isotope_massfracs(
    isonames: Sequence[str],
    massnumbers: Sequence[int],
    isofrac: npt.NDArray[np.floating],
    nuclides: Sequence[tuple[str, int]],
) -> dict[str, npt.NDArray[np.floating]]:
    """Return the per-cell mass fraction column of each (CMFGEN species name, mass number) nuclide.

    The isotope table is looked up by name and mass number rather than by a hardcoded column index, so the
    result does not depend on the isotope ordering of one particular snapshot.
    """
    colof_nuclide: dict[tuple[str, int], int] = {}
    for i, (name, massnumber) in enumerate(zip(isonames, massnumbers, strict=True)):
        if (name, massnumber) in colof_nuclide:
            msg = f"Duplicate {name}{massnumber} isotope column in the snapshot"
            raise ValueError(msg)
        colof_nuclide[name, massnumber] = i

    missing = [
        f"{specname}{massnumber}" for specname, massnumber in nuclides if (specname, massnumber) not in colof_nuclide
    ]
    if missing:
        msg = f"Snapshot has no isotope column for {missing}"
        raise ValueError(msg)

    return {
        f"X_{get_elsymbol(CMFGEN_SPECIES_ATOMIC_NUMBER[specname])}{massnumber}": isofrac[
            :, colof_nuclide[specname, massnumber]
        ]
        for specname, massnumber in nuclides
    }


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Write ARTIS model.txt and abundances.txt from a CMFGEN SN_HYDRO_DATA snapshot.

    The output describes the same time as the input snapshot: abundances are written as they appear in the
    file, with no decay or reverse evolution applied.
    """
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    convert_cmfgen_snapshot(args.snapshot, Path(args.outputfile), force=args.force)


def convert_cmfgen_snapshot(snapshot: str, outputpath: Path, *, force: bool) -> None:
    """Write the ARTIS model for a CMFGEN snapshot."""
    require_no_ye_file_of_earlier_model(outputpath, snapshot)
    # the converter deletes the gridcontributions.txt of an earlier model, thus the prompt also names that file
    confirm_overwrite([outputpath], MODEL_FILE_NAMES, force=force)
    a = rd_sn_hydro_data(snapshot)

    atomic_numbers = get_cmfgen_atomic_numbers(a["spec"])

    # Ba stands in for everything heavier than Ni in these models, so it counts towards the iron-group mass
    # fraction without getting an element column of its own.
    ige_index = np.array(atomic_numbers) > 20

    # The radii and the velocity of the CMFGEN files are zone centred, but in ARTIS they give
    # the outer radius of a given zone. So we need to do a transformation
    r = a["rad"] * 1e10
    rmid = 0.5 * (r[:-1] + r[1:])
    rout = np.append(rmid, r[-1])  # cmfgen uses the radius of the outermost zone as the outer boundary
    rin = np.insert(rmid, 0, 0)  # for artis we use 0 as inner radius for the innermost shell, cmfgen uses
    # the innermost radius r[0], this gives a slight discrepancy (<1%) in the total mass
    mass_msun = (4 / 3 * np.pi * (rout**3 - rin**3) * a["dens"]).sum() / Msun_to_g
    print(f"Total mass {mass_msun:.4f} Msun ({mass_msun / (a['dmass'].sum() / Msun_to_g):.4f} of the snapshot's)")

    inputcellid = np.arange(1, a["nd"] + 1)

    # ARTIS reads model.txt by column position, so build the frame by name and let save_modeldata place the
    # columns rather than relying on the order they are written in
    dfmodel = pl.DataFrame(
        {
            "inputcellid": inputcellid,
            "vel_r_max_kmps": rout / (a["time"] * day_to_s) / km_to_cm,
            "logrho": np.log10(a["dens"]),
            "X_Fegroup": a["specfrac"][:, ige_index].sum(axis=1),
        }
        | get_isotope_massfracs(
            a["iso"], a["aiso"], a["isofrac"], [("NICK", 56), ("COB", 56), ("IRON", 52), ("CHRO", 48)]
        )
    )

    dfelabundances = pl.DataFrame({
        "inputcellid": inputcellid,
        **{
            f"X_{get_elsymbol(Z)}": a["specfrac"][:, i]
            for i, Z in enumerate(atomic_numbers)
            # Ba is folded into X_Fegroup above and has no element column in an ARTIS abundances.txt
            if Z <= 30
        },
    })

    save_modeldata(
        dfmodel, outpath=outputpath, dfelabundances=dfelabundances, t_model_init_days=a["time"], dimensions=1
    )
    delete_gridparticlecontributions(outputpath)
