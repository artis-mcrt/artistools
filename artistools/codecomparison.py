"""File readers for Blondin et al. code comparison file formats.

The model paths are not real file system paths, but take a form like this:
codecomparison/[modelname]/[codename]
e.g., codecomparison/DDC10/artisnebular
"""

import math
import typing as t
import warnings
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from artistools.atomic import get_elsymbol
from artistools.atomic import get_ion_tuple
from artistools.atomic import get_ionstring
from artistools.constants import km_to_cm
from artistools.misc import print_detail
from artistools.misc import read_wsv
from artistools.paths import get_path


def split_codecomparison_path(modelpath: Path | str) -> tuple[Path, str, str]:
    """Return the data folder, the model name, and the code name of a virtual codecomparison path."""
    virtualfolder, inputmodel, codename = Path(modelpath).parts
    assert virtualfolder == "codecomparison"

    return Path(get_path("codecomparisondata1path"), inputmodel), inputmodel, codename


def read_header_int(fileobj: t.TextIO, key: str) -> int:
    """Return the integer value of a header line of the form "#KEY: value"."""
    return int(fileobj.readline().replace(f"#{key}:", ""))


def read_header_times(fileobj: t.TextIO) -> npt.NDArray[np.floating]:
    """Return the times [days] of a header line of the form "#TIMES[d]: t0 t1 ... tn"."""
    return np.array([float(x) for x in fileobj.readline().replace("#TIMES[d]:", "").split()])


def get_timestep_times(modelpath: Path | str, loc: t.Literal["start", "mid", "end", "delta"] = "mid") -> list[float]:
    """Return the timestep times [days] of a code comparison workshop model."""
    inputmodelfolder, modelname, codename = split_codecomparison_path(modelpath)

    filepath = Path(inputmodelfolder, f"phys_{modelname}_{codename}.txt")

    with filepath.open(encoding="utf-8") as fphys:
        _ = read_header_int(fphys, "NTIMES")
        tmids = read_header_times(fphys)

    tstarts = np.zeros_like(tmids)
    tends = np.zeros_like(tmids)
    if len(tmids) == 1:
        # one epoch gives no neighbour to halve the gap with. A width of zero made each cell weight zero, thus the
        # epoch takes one day. The weight of a cell is its volume times this width, and any positive width cancels
        tstarts[0] = tmids[0] - 0.5
        tends[0] = tmids[0] + 0.5
    else:
        tstarts[1:] = (tmids[1:] + tmids[:-1]) / 2.0
        tstarts[0] = tmids[0] - (tstarts[1] - tmids[0])

        tends[:-1] = (tmids[:-1] + tmids[1:]) / 2.0
        tends[-1] = tmids[-1] + (tmids[-1] - tstarts[-1])

    if loc == "mid":
        return list(tmids)
    if loc == "start":
        return list(tstarts)
    if loc == "end":
        return list(tends)
    if loc == "delta":
        return list(tends - tstarts)

    msg = "loc must be one of 'mid', 'start', 'end', or 'delta'"
    raise ValueError(msg)


def read_reference_estimators(modelpath: str | Path) -> dict[tuple[int, int], t.Any]:
    """Read every cell and timestep of a file from the code comparison workshop.

    The caller filters the result. This function always parses the whole phys file.
    """
    inputmodelfolder, inputmodel, codename = split_codecomparison_path(modelpath)

    physfilepath = Path(inputmodelfolder, f"phys_{inputmodel}_{codename}.txt")

    estimators: dict[tuple[int, int], t.Any] = {}
    cur_timestep = -1
    cur_modelgridindex = -1
    with physfilepath.open(encoding="utf-8") as fphys:
        ntimes = read_header_int(fphys, "NTIMES")
        arr_timedays = read_header_times(fphys)
        assert len(arr_timedays) == ntimes

        for line in fphys:
            row = line.split()

            if not row:
                continue

            if row[0] == "#TIME:":
                cur_timestep += 1
                cur_modelgridindex = -1
                timedays = float(row[1])
                assert np.isclose(timedays, arr_timedays[cur_timestep], rtol=0.01)

            elif not line.lstrip().startswith("#"):
                cur_modelgridindex += 1

                key = (cur_timestep, cur_modelgridindex)

                # vel_mid keeps the unit of the file, km/s. add_shell_velocities gives vel_r_mid in cm/s
                estimators[key] = {
                    "vel_mid": float(row[0]),
                    "Te": float(row[1]),
                    "rho": float(row[2]),
                    "nne": float(row[3]),
                    "nntot": float(row[4]),
                }

    ionfracfilepaths = inputmodelfolder.glob(f"ionfrac_*_{inputmodel}_{codename}.txt")
    for ionfracfilepath in ionfracfilepaths:
        with Path(ionfracfilepath).open(encoding="utf-8") as fions:
            print(ionfracfilepath)
            ntimes_2 = read_header_int(fions, "NTIMES")
            assert ntimes_2 == ntimes

            nstages = read_header_int(fions, "NSTAGES")

            arr_timedays_2 = read_header_times(fions)
            assert np.allclose(arr_timedays, arr_timedays_2, rtol=0.01)

            cur_timestep = -1
            cur_modelgridindex = -1
            iontuples: list[tuple[int, int]] = []
            for line in fions:
                row = line.split()

                if not row:
                    continue

                if row[0] == "#TIME:":
                    cur_timestep += 1
                    cur_modelgridindex = -1
                    timedays = float(row[1])
                    assert np.isclose(timedays, arr_timedays[cur_timestep], rtol=0.01)

                elif row[0] == "#vel_mid[km/s]":
                    # a column name of some codes holds a space, e.g. "Fe 2", thus a double space
                    # separates the columns. A header whose names hold no space uses single spaces,
                    # which is what write_ionfracts gives
                    row = [s for s in line.split("  ") if s]
                    if len(row) == 1:
                        row = line.split()
                    iontuples = []
                    ion_startnumber = None
                    for ionstr in row[1:]:
                        # the header of some codes gives the symbol in lower case, e.g. "co2".
                        # The title case gives "Co2"
                        iontuple = get_ion_tuple(ionstr.strip().title())
                        assert isinstance(iontuple, tuple), f"the ion {ionstr} of the header has no stage"
                        atomic_number, ion_number = iontuple

                        # there is unfortunately an inconsistency between codes for
                        # whether the neutral ion is called 0 or 1
                        if ion_startnumber is None:
                            ion_startnumber = ion_number

                        ion_stage = ion_number + 1 if ion_startnumber == 0 else ion_number

                        iontuples.append((atomic_number, ion_stage))

                elif not line.lstrip().startswith("#"):
                    cur_modelgridindex += 1

                    tsmgi = (cur_timestep, cur_modelgridindex)

                    # the TARDIS files of toy06 give only the velocity of a shell with no ion fractions of the element.
                    # An empty text is not a number, thus each ion of the shell gets NaN
                    strionfracs = row[1:] if len(row) > 1 else [""] * nstages
                    if len(strionfracs) != nstages:
                        msg = (
                            f"{ionfracfilepath}: a row of shell {cur_modelgridindex} has {len(row)} columns, but"
                            f" NSTAGES gives {nstages} ion stages and the velocity"
                        )
                        raise ValueError(msg)
                    assert len(iontuples) == nstages
                    rowholdsfraction = False
                    for (atomic_number, ion_stage), strionfrac in zip(iontuples, strionfracs, strict=True):
                        elsym = get_elsymbol(atomic_number)
                        ionstr = get_ionstring(atomic_number, ion_stage, sep="_", style="spectral")
                        try:
                            ionfrac = float(strionfrac)
                        except ValueError:
                            estimators[tsmgi][f"nnion_{ionstr}"] = math.nan
                        else:
                            rowholdsfraction |= math.isfinite(ionfrac)
                            # the format gives n_ion / n_element and no element density. nntot takes its place, thus
                            # only a ratio of two populations of one element is a physical value
                            ionpop = ionfrac * estimators[tsmgi]["nntot"]
                            if ionpop > 1e-80:
                                estimators[tsmgi][f"nnion_{ionstr}"] = ionpop
                                estimators[tsmgi].setdefault(f"nnelement_{elsym}", 0.0)
                                estimators[tsmgi][f"nnelement_{elsym}"] += ionpop

                    if not rowholdsfraction:
                        # a plot of an ion can need the column of its element, e.g. for a ratio of the two
                        for atomic_number, _ in iontuples:
                            estimators[tsmgi][f"nnelement_{get_elsymbol(atomic_number)}"] = math.nan

                    assert np.isclose(float(row[0]), estimators[tsmgi]["vel_mid"], rtol=0.01)
                    assert estimators[tsmgi]["vel_mid"]

    return estimators


def add_shell_velocities(estimators: pl.LazyFrame) -> pl.LazyFrame:
    """Add vel_r_min, vel_r_mid, and vel_r_max [cm/s], the velocities of each shell of each timestep.

    estimators holds the rows of read_reference_estimators. The file gives only the centre velocity vel_mid [km/s] of
    each shell, thus the edges come from the centres of the shells of the same timestep.
    """
    print_detail(
        "The code comparison file gives only the centre velocity of each shell. Thus the edge between two shells is"
        " the midpoint of their centre velocities, and the inner edge of the first shell is 0. The outer edge of the"
        " last shell is its centre plus half of the distance to the previous centre. If the file has only one shell,"
        " its outer edge is two times its centre."
    )
    vel_r_mid = pl.col("vel_mid").cast(pl.Float64) * km_to_cm
    return estimators.with_columns(
        vel_r_mid=vel_r_mid,
        vel_r_min=((vel_r_mid + vel_r_mid.shift(1)) / 2).fill_null(0.0).over("timestep", order_by="modelgridindex"),
    ).with_columns(
        # the last shell has its centre at the middle of its edges
        vel_r_max=pl
        .col("vel_r_min")
        .shift(-1)
        .over("timestep", order_by="modelgridindex")
        .fill_null(2 * pl.col("vel_r_mid") - pl.col("vel_r_min"))
    )


def read_reference_spectra(modelpath: str | Path) -> tuple[pl.DataFrame, npt.NDArray[np.floating]]:
    """Return the spectra of a code comparison workshop model, and the time [days] of each spectrum."""
    inputmodelfolder, inputmodel, codename = split_codecomparison_path(modelpath)

    specfilepath = Path(inputmodelfolder, f"spectra_{inputmodel}_{codename}.txt")
    with specfilepath.open(encoding="utf-8") as fspec:
        ntimes = read_header_int(fspec, "NTIMES")
        # the times line of this file has a leading label, thus read_header_times does not apply
        _ = read_header_int(fspec, "NWAVE")
        arr_timedays = np.array([float(x) for x in fspec.readline().split()[1:]])
        assert len(arr_timedays) == ntimes

    dfspectra = read_wsv(
        specfilepath,
        has_header=False,
        skip_rows=3,
        comment_prefix="#",
        new_columns=["lambda", *(str(timedays) for timedays in arr_timedays)],
    )

    return dfspectra, arr_timedays


# the names before the readers took the prefix scan_ or read_. Each alias keeps the old signature, thus a script
# of a user still runs, and it gives a DeprecationWarning that names the new function
@warnings.deprecated("get_spectra is deprecated. Use read_reference_spectra.")
def get_spectra(modelpath: str | Path) -> tuple[pl.DataFrame, npt.NDArray[np.floating]]:
    """Return the result of read_reference_spectra, the new name of this function."""
    return read_reference_spectra(modelpath)
