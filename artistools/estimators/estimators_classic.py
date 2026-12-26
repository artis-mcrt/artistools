"""Read estimator files written by classic (pre-2020) versions of ARTIS."""

import typing as t
from functools import lru_cache
from pathlib import Path

import polars as pl

from artistools.atomic import get_elsymbol
from artistools.atomic import get_ionstages_from_outputfile
from artistools.atomic import get_ionstring
from artistools.inputmodel import scan_modeldata
from artistools.misc import clear_at_reload
from artistools.misc import COMPRESSED_EXTENSIONS
from artistools.misc import firstexisting
from artistools.misc import firstexisting_or_none
from artistools.misc import get_run_subfolders
from artistools.misc import get_runfolders
from artistools.misc import is_remote_path
from artistools.misc import path_is_codecomparison
from artistools.misc import polars_error_note
from artistools.misc import print_warning
from artistools.misc import resolve_modelpath
from artistools.misc import zopen


def parse_ion_row_classic(row: list[str], outdict: dict[str, t.Any], atomic_composition: dict[int, list[int]]) -> None:
    """Parse the per-ion populations of one estimator row into outdict."""
    i = 6  # skip first 6 numbers in est file. These are n, TR, Te, W, TJ, grey_depth.
    # Numbers after these 6 are populations
    for atomic_number, ion_stages in atomic_composition.items():
        for ion_stage in ion_stages:
            value_thision = float(row[i])
            ionstr = get_ionstring(atomic_number, ion_stage, sep="_")
            outdict[f"nnion_{ionstr}"] = value_thision
            i += 1

            elsymbol = get_elsymbol(atomic_number)
            elpop = outdict.get(f"nnelement_{elsymbol}", 0)
            outdict[f"nnelement_{elsymbol}"] = elpop + value_thision


# the classic code writes these eight rates in this order: heatingrates[tid].ff, .bf, .collisional, and .gamma, then
# coolingrates[tid].ff, .fb, .collisional, and .adiabatic
CLASSIC_RATE_NAMES = (
    "heating_ff",
    "heating_bf",
    "heating_coll",
    "heating_dep",
    "cooling_ff",
    "cooling_fb",
    "cooling_coll",
    "cooling_adiabatic",
)


def get_classic_row_layouts(nions: int) -> dict[int, tuple[bool, bool]]:
    """Return whether a row of the classic code holds the rates and the energy deposition, for each count of numbers.

    nions is the count of ions of all the elements. A row starts with these six numbers:

    - the cell index;
    - TR;
    - Te;
    - W;
    - TJ;
    - grey_depth.

    The row then has one population for each ion. A build without FORCE_LTE then writes corrphotoionrenorm and
    gammaestimator for each ion, and the eight rates. The last number is energy_deposition, which the code wrote from
    2012-08-01. The source is update_grid.c of the classic branch of ARTIS, and of commit e730e7cf for the earlier
    format.
    """
    return {
        15 + 3 * nions: (True, True),
        7 + nions: (False, True),
        14 + 3 * nions: (True, False),
        6 + nions: (False, False),
    }


def get_first_ts_in_run_directory(modelpath: str | Path) -> dict[str, int]:
    """Return the first timestep contained in each job folder, since classic estimator files restart their numbering."""
    first_timesteps_in_dir = {}

    for folder in get_run_subfolders(modelpath):
        outputfile = firstexisting_or_none("output_0-0.txt", folder=folder, tryzipped=True, search_subfolders=False)
        if outputfile is not None:
            with zopen(outputfile, encoding="utf-8") as output_0:
                timesteps_in_dir = [
                    line.strip(".\n").split(" ")[-1]
                    for line in output_0
                    if "[debug] update_packets: updating packet 0 for timestep" in line
                ]
            # a log that records no packet update gives no first timestep, thus the folder is left out and
            # the caller starts it at zero
            if timesteps_in_dir:
                first_timesteps_in_dir[str(folder)] = int(timesteps_in_dir[0])

    return first_timesteps_in_dir


def get_modelgridindex_of_classic_index(modelpath: Path) -> list[int] | None:
    """Return the modelgridindex of each cell index of the classic code, or None when the two indices are the same.

    The classic code reads the rows of model.txt in order. Its 3D reader gives an index only to a cell with matter.
    Its 1D and 2D readers give an index to each cell.
    """
    lzmodel, modelmeta = scan_modeldata(modelpath, printwarningsonly=True)
    if modelmeta["dimensions"] != 3:
        return None
    return lzmodel.sort("inputcellid").filter(pl.col("rho") > 0.0).collect()["modelgridindex"].to_list()


def get_classic_estimator_files(modelpath: Path) -> list[Path]:
    """Return one file for each rank, from the model folder and its job folders.

    The trailing wildcard accepts a compressed file, and also a sibling such as .bak, thus only zopen's
    own formats take part. Two forms of one rank file share a stem, and firstexisting picks between
    them, thus its order rules here as it does in every other reader.
    """
    stems = {
        path.with_suffix("") if path.suffix != ".out" else path
        for folder in get_run_subfolders(modelpath)
        for path in folder.glob("estimators_????.out*")
        if path.suffix == ".out" or path.suffix in COMPRESSED_EXTENSIONS
    }

    return sorted(
        firstexisting(stem.name, folder=stem.parent, tryzipped=True, search_subfolders=False) for stem in stems
    )


def has_classic_estimator_format(modelpath: Path) -> bool:
    """Return True if the estimator files of the model hold the format of the classic ARTIS code.

    A classic file starts each row with the cell number, and a modern file starts with "timestep". A job folder of a
    modern run gives timesteps, thus this function opens no file for a modern model.
    """
    if is_remote_path(modelpath) or path_is_codecomparison(modelpath) or get_runfolders(modelpath):
        return False
    for estimfile in get_classic_estimator_files(modelpath):
        # the error of a damaged file must reach a reader of the data, because the other files alone give wrong data
        with polars_error_note(estimfile), zopen(estimfile) as festimators:
            firstrow = next((row for line in festimators if (row := line.split())), None)
        if firstrow is not None:
            isclassic = firstrow[0].isdigit()
            if isclassic:
                print(f"{modelpath}: the estimator files hold the format of the classic ARTIS code")
            return isclassic
    return False


def get_classic_job_folders(modelpath: Path) -> list[Path]:
    """Return the job folders with estimator files of the classic ARTIS code, in the order of the runs.

    get_runfolders reads the timesteps of the modern format, thus it finds none of these folders. The list is empty for
    a model with the modern format.
    """
    if not has_classic_estimator_format(modelpath):
        return []
    estimatorfolders = {file.parent for file in get_classic_estimator_files(modelpath)}
    return [folder for folder in get_run_subfolders(modelpath) if folder in estimatorfolders]


def read_classic_estimators(modelpath: Path) -> dict[tuple[int, int], t.Any] | None:
    """Return the classic estimators keyed by (timestep, modelgridindex), or None when no files exist.

    The copy of the dictionary and of the dictionary of each cell keeps a caller that changes one of
    them from changing what the next caller reads.
    """
    estimators = read_classic_estimators_cached(resolve_modelpath(modelpath))

    return None if estimators is None else {key: dict(estimcell) for key, estimcell in estimators.items()}


@clear_at_reload("estimators")
@lru_cache(maxsize=2)
def read_classic_estimators_cached(modelpath: Path) -> dict[tuple[int, int], t.Any] | None:
    """Return the classic estimators of a model, and keep them for the next caller.

    The cache serves the no-data report, which reads the model a second time. Do not change the dict
    that this function returns.
    """
    estimfiles = get_classic_estimator_files(modelpath)
    if not estimfiles:
        print("No estimator files found")
        return None
    print(f"Reading {len(estimfiles)} estimator files...")

    first_timesteps_in_dir = get_first_ts_in_run_directory(modelpath)
    # the row of a cell holds one population for each ion line of the log. A count from the lowest and the highest
    # ion stage is wrong for an element with a gap or with no ion line, and it moves every later population
    atomic_composition = get_ionstages_from_outputfile(modelpath)
    modelgridindex_of_classic_index = get_modelgridindex_of_classic_index(modelpath)
    rowlayouts = get_classic_row_layouts(sum(len(ion_stages) for ion_stages in atomic_composition.values()))
    # the first row with a known count of numbers sets the count of each row of the model. The scan gives zero to a rate
    # that a row lacks. Thus the reader refuses a restart with a different format, e.g. of a build with FORCE_LTE
    rowlength: int | None = None

    def get_rowlength_text() -> str:
        return str(rowlength) if rowlength is not None else f"one of {', '.join(map(str, sorted(rowlayouts)))}"

    estimators: dict[tuple[int, int], t.Any] = {}
    # a classic estimator file numbers its timesteps from zero, thus a folder of a restarted run needs
    # the offset that its log gives. Two folders that both start at zero write the same keys, and the
    # later one takes the place of the earlier. folderofkey names the folder that wrote each key, so
    # that this reports the loss rather than passing wrong data to a plot
    folderofkey: dict[tuple[int, int], Path] = {}
    lasttimestep_of_folder: dict[Path, int] = {}
    folderorder = {folder: index for index, folder in enumerate(get_run_subfolders(modelpath))}
    # the first timestep where the rows of the later job replace the rows of the earlier job, for each pair of folders
    firstreplacedtimestep: dict[tuple[Path, Path], int] = {}
    for folder in dict.fromkeys(estfilepath.parent for estfilepath in estimfiles):
        if str(folder) not in first_timesteps_in_dir:
            print_warning(f"No first timestep found for {folder}, assuming the run starts at timestep 0")
    # a restarted job writes its first timestep again, as sn3d does, and the check of a repeated key below decides
    # which row stays
    for estfilepath in estimfiles:
        timestep = first_timesteps_in_dir.get(str(estfilepath.parent), 0)
        with zopen(estfilepath) as estfile:
            previousclassicindex = -1
            # a stopped job can cut only the last row of a file, because sn3d writes a row in one operation. A cut in
            # the last number keeps the count of numbers, thus the line break shows a complete row
            skippedlinenumber: int | None = None
            skippedrowlength = 0
            hasbreak = True
            for linenumber, line in enumerate(estfile, start=1):
                row = line.split()
                # a restart, or the concatenation of two rank files, can leave a blank line
                if not row:
                    continue

                if skippedlinenumber is not None:
                    msg = (
                        f"{estfilepath}: the row at line {skippedlinenumber} has {skippedrowlength} numbers, and"
                        f" another row comes after it. A row of this model has {get_rowlength_text()} numbers. Thus the"
                        " format of the file is unknown, or a job folder comes from a different build of ARTIS, e.g."
                        " with FORCE_LTE"
                    )
                    raise ValueError(msg)

                # a classic ARTIS run writes a row of numbers that starts with the cell index. A modern
                # run writes "timestep 0 modelgridindex 0 ...", and it does so even with the options of
                # the classic code, thus the name of --classicartis misleads
                if row[0] == "timestep":
                    msg = (
                        f"{estfilepath} holds the estimator format of a modern ARTIS run, thus "
                        "--classicartis does not read it. That argument reads the output of the classic "
                        "ARTIS code, which writes one row of numbers for each cell. A modern run that "
                        "takes the classic options still writes the modern format, thus give it no "
                        "--classicartis"
                    )
                    raise ValueError(msg)

                hasbreak = line.endswith("\n")
                if rowlength is None and len(row) in rowlayouts and hasbreak:
                    rowlength = len(row)
                if rowlength is None or len(row) != rowlength or not hasbreak:
                    skippedlinenumber, skippedrowlength = linenumber, len(row)
                    continue

                classicindex = int(row[0])
                if classicindex <= previousclassicindex:
                    timestep += 1
                previousclassicindex = classicindex
                # the timesteps of a file ascend, but a rank can stop one timestep before a different rank
                lasttimestep_of_folder[estfilepath.parent] = max(
                    timestep, lasttimestep_of_folder.get(estfilepath.parent, timestep)
                )
                if modelgridindex_of_classic_index is None:
                    modelgridindex = classicindex
                elif classicindex < len(modelgridindex_of_classic_index):
                    modelgridindex = modelgridindex_of_classic_index[classicindex]
                else:
                    msg = (
                        f"{estfilepath} gives the cell index {classicindex}, but model.txt has only "
                        f"{len(modelgridindex_of_classic_index)} cells with matter. The classic code gives an index "
                        "only to these cells of a 3D model, thus the estimator file does not belong to this model"
                    )
                    raise ValueError(msg)

                estimcell: dict[str, t.Any] = {}
                previousfolder = folderofkey.get((timestep, modelgridindex))
                if previousfolder is not None and previousfolder != estfilepath.parent:
                    previousfirst = first_timesteps_in_dir.get(str(previousfolder))
                    thisfirst = first_timesteps_in_dir.get(str(estfilepath.parent))
                    if previousfirst is None or thisfirst is None:
                        msg = (
                            f"{estfilepath.parent} and {previousfolder} both give timestep {timestep} of cell "
                            f"{modelgridindex}. A restarted run numbers each folder from its own first "
                            "timestep, and output_0-0.txt gives that number. One of these folders holds no "
                            "such record, thus its data would take the place of the other folder's"
                        )
                        raise ValueError(msg)
                    laterfirst = max(previousfirst, thisfirst)
                    if timestep < laterfirst:
                        msg = (
                            f"{estfilepath.parent} and {previousfolder} both give timestep {timestep} of cell "
                            f"{modelgridindex}. A restarted job repeats only its first timestep and the later "
                            "timesteps. Thus the logs of these folders give first timesteps that do not agree with "
                            "their estimator files"
                        )
                        raise ValueError(msg)
                    # sn3d moves the restart point when the update of the grid ends. Thus a job that stopped during
                    # that update leaves rows of one more timestep. The later job writes these rows again. It also
                    # repeats the first timestep, and the earlier job keeps that row if its own first timestep is lower
                    thisjobislater = (thisfirst, folderorder[estfilepath.parent]) > (
                        previousfirst,
                        folderorder[previousfolder],
                    )
                    laterrowstays = timestep > laterfirst or previousfirst == thisfirst
                    if laterrowstays:
                        folderpair = (
                            (previousfolder, estfilepath.parent)
                            if thisjobislater
                            else (estfilepath.parent, previousfolder)
                        )
                        firstreplacedtimestep[folderpair] = min(
                            timestep, firstreplacedtimestep.get(folderpair, timestep)
                        )
                    if thisjobislater != laterrowstays:
                        continue

                folderofkey[timestep, modelgridindex] = estfilepath.parent
                estimators[timestep, modelgridindex] = estimcell

                estimcell["TR"] = float(row[1])
                estimcell["Te"] = float(row[2])
                estimcell["W"] = float(row[3])
                estimcell["TJ"] = float(row[4])

                parse_ion_row_classic(row, estimcell, atomic_composition)

                # a build with FORCE_LTE writes no rates
                hasrates, hasdeposition = rowlayouts[rowlength]
                if hasrates:
                    ratesend = len(row) - hasdeposition
                    estimcell.update(
                        zip(
                            CLASSIC_RATE_NAMES,
                            (float(value) for value in row[ratesend - len(CLASSIC_RATE_NAMES) : ratesend]),
                            strict=True,
                        )
                    )
                if hasdeposition:
                    estimcell["energy_deposition"] = float(row[-1])

            if skippedlinenumber is not None:
                rowiscut = not hasbreak or (rowlength is not None and skippedrowlength < rowlength)
                reason = (
                    "The job stopped during the write of this row" if rowiscut else "The format of the row is unknown"
                )
                print_warning(
                    f"{estfilepath}: the last row (line {skippedlinenumber}) has {skippedrowlength} numbers. A complete"
                    f" row of this model has {get_rowlength_text()} numbers and a line break. {reason}, thus the reader"
                    " skips it."
                )

    if not estimators:
        msg = (
            f"{modelpath}: no estimator file holds a complete row of a known format. A row of this model has"
            f" {get_rowlength_text()} numbers"
        )
        raise ValueError(msg)

    for (earlierfolder, laterfolder), timestep in firstreplacedtimestep.items():
        laterfirst = first_timesteps_in_dir[str(laterfolder)]
        earlierlast = lasttimestep_of_folder[earlierfolder]
        if earlierlast > laterfirst + 1:
            msg = (
                f"{earlierfolder} holds rows up to timestep {earlierlast}, but {laterfolder} starts at timestep"
                f" {laterfirst}. A stopped job of the classic code holds at most one timestep after the restart point."
                " Thus the later job does not continue the earlier job, and the reader cannot join their rows"
            )
            raise ValueError(msg)
        print(
            f"{laterfolder} starts at timestep {laterfirst}, and {earlierfolder} holds rows up to timestep"
            f" {earlierlast}. The reader takes the rows of {laterfolder.name} from timestep {timestep}"
        )

    return estimators
