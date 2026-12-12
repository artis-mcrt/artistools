"""Read the log file of each rank of an ARTIS model: the messages, the ranks, and the time of each stage."""

import filecmp
import io
import itertools
import os
import posixpath
import re
import tarfile
import typing as t
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

import numpy as np
import polars as pl

from artistools.misc import COMPRESSED_EXTENSIONS
from artistools.misc import firstexisting_or_none
from artistools.misc import format_range_list
from artistools.misc import get_decompress_errors
from artistools.misc import get_decompress_open
from artistools.misc import get_npts_model
from artistools.misc import get_ranks_of_cells_in_layout
from artistools.misc import get_run_subfolders
from artistools.misc import natural_sort_key
from artistools.misc import on_model_host
from artistools.misc import parallel_map
from artistools.misc import print_detail
from artistools.misc import print_warning
from artistools.misc import scan_rankassignments
from artistools.misc import without_compressed_extension
from artistools.misc import zopen

# the current ARTIS tags a message with [warning] or [error], and an older ARTIS writes WARNING or ERROR. Before
# artis-mcrt/artis#474 (2026-07-28), a fatal error had the tag [fatal]
RE_LEVEL = re.compile(r"\[(warning|error|fatal)\]|\b(WARNING|ERROR)\b")


# ARTIS writes a failed assertion with no tag, e.g. "[rank 2] grid.cc:123: failed assertion `rho > 0` in ..."
RE_ASSERTION = re.compile(r"(?:\[rank \d+\] )?\S+:\d+: failed assertion\b")


RE_TIMESTEP = re.compile(r"timestep (\d+): time before update grid")


RE_CELL = re.compile(r"\b(?:modelcell|modelgridindex|cell|mgi) (\d+)")


RE_MPIRANKS = re.compile(r"rank \d+ of \[0\.\.(\d+)\] in MPI_COMM_WORLD")


RE_LOGFILENAME = re.compile(r"output_(\d+)-0\.txt(?:\.gz|\.xz|\.zst)?")


RE_THREADLOGFILENAME = re.compile(r"output_\d+-0*[1-9]\d*\.txt(?:\.gz|\.xz|\.zst)?")


RE_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


# tar_rm_logs.sh of ARTIS writes this archive of the logs of the job folders
LOG_ARCHIVE_NAME: t.Final = "logfiles.tar.zst"


# a worker process takes about 150 MB, thus 128 workers took 20 GB. 14 workers read 3840 logs in 8 s, thus 32
# workers need approximately 4 s and 5 GB
MAX_LOG_WORKERS: t.Final = 32


MESSAGESCHEMA: t.Final[Mapping[str, pl.DataType | type[pl.DataType]]] = MappingProxyType({
    "level": pl.String,
    "kind": pl.String,
    "rank": pl.Int32,
    "timestep": pl.Int32,
    "modelgridindex": pl.Int32,
    "message": pl.String,
})


def get_log_rank(logname: str) -> int | None:
    """Return the MPI rank of a log from its file name, e.g. 12 for output_12-0.txt.zst, or None."""
    namematch = RE_LOGFILENAME.fullmatch(posixpath.basename(logname))
    return int(namematch.group(1)) if namematch is not None else None


def is_thread_log(logname: str) -> bool:
    """Return True for the log of an OpenMP thread above 0, e.g. output_12-1.txt.zst."""
    return RE_THREADLOGFILENAME.fullmatch(posixpath.basename(logname)) is not None


def read_log_messages(logpath: Path) -> pl.DataFrame:
    """Return one row for each warning and error of a log file, as parse_log_messages does."""
    with zopen(logpath) as flog:
        return parse_log_messages(flog, get_log_rank(logpath.name))


def get_message_start_and_level(line: str) -> tuple[int, str] | None:
    """Return the start of the message in a log line and its level, "warning" or "error", or None for no message."""
    # RE_ASSERTION reads each token again from each character, thus only a line with the text takes it
    if "failed assertion" in line and (assertionmatch := RE_ASSERTION.search(line)) is not None:
        return assertionmatch.start(), "error"
    if (levelmatch := RE_LEVEL.search(line)) is None:
        return None
    tag = (levelmatch.group(1) or levelmatch.group(2)).lower()
    return levelmatch.start(), "error" if tag == "fatal" else tag


def parse_log_messages(lines: Iterable[str], rank: int | None) -> pl.DataFrame:
    """Return one row for each warning and error in the lines of a log, with the columns of MESSAGESCHEMA.

    A progress text can come before the tag on the same line, e.g. "Finding T_e in cell 4...[warning] ...", thus the
    message starts at the tag. A message before the first timestep has no timestep.
    """
    rows: list[tuple[str, str, int | None, int | None, int | None, str]] = []
    timestep: int | None = None
    for line in lines:
        # a tag can follow the progress text on the line of a timestep, thus the line can also hold a message
        if (timestepmatch := RE_TIMESTEP.search(line)) is not None:
            timestep = int(timestepmatch.group(1))
        if (startandlevel := get_message_start_and_level(line)) is None:
            continue
        messagestart, level = startandlevel
        message = line[messagestart:].strip()
        # the progress text before the tag can name the cell, e.g. "Finding T_e in cell 4...[warning] ...". Thus
        # the search reads the message first and then the whole line
        cellmatch = RE_CELL.search(message) or RE_CELL.search(line)
        rows.append((
            level,
            RE_NUMBER.sub("N", message),
            rank,
            timestep,
            int(cellmatch.group(1)) if cellmatch is not None else None,
            message,
        ))
    return pl.DataFrame(rows, schema=MESSAGESCHEMA, orient="row")


@on_model_host
def get_logfiles(modelpath: Path, ranks: Sequence[int] | None) -> list[Path]:
    """Return the log files that find_logs finds in the job folders, and not the logs in the archive.

    None gives each rank with a log file. A rank with no log file gives no warning, because the archive can hold its
    log.
    """
    return find_logs(modelpath, ranks, None, archivedlognames={}, archivedrankcounts={}, allrunranks=False)[0]


@on_model_host
def get_logs_with_archive(
    modelpath: Path, ranks: Sequence[int] | None, cells: Sequence[int] | None = None
) -> tuple[list[Path], list[str]]:
    """Return the log files of get_logfiles, and the names of the logs of the other selected ranks in the archive.

    After the last timestep, tar_rm_logs.sh of ARTIS puts the logs of the job folders into logfiles.tar.zst. It then
    removes each log except the log of rank 0. Thus a run of 1920 ranks keeps 1919 of its logs only in the archive.
    Each selection reads the list of the archive, because only that list names a job folder that a copy of the model
    left out. The log files leave out a copy of an archived log, thus each caller counts the logs that the summary
    reads.
    """
    logfiles, archivedlogs, archiveerror = get_logs_and_archive_error(modelpath, ranks, cells)
    if archiveerror:
        print_warning(archiveerror)
    return logfiles, archivedlogs


def get_logs_and_archive_error(
    modelpath: Path, ranks: Sequence[int] | None, cells: Sequence[int] | None
) -> tuple[list[Path], list[str], str]:
    """Return the logs of get_logs_with_archive, and the error text of an unreadable archive or "".

    A check of the logs needs the error text, because it must not certify the logs that it could not read.
    """
    archivedlognames, archivedrankcounts, archivedthreadlogs, archiveerror = get_archived_log_names(modelpath)
    logfiles, archivedlogs = find_logs(modelpath, ranks, cells, archivedlognames, archivedrankcounts, allrunranks=True)
    warn_of_thread_logs(modelpath, archivedthreadlogs)
    return without_copies_of_archived_logs(modelpath, logfiles, archivedlogs), archivedlogs, archiveerror


def warn_of_thread_logs(modelpath: Path, archivedthreadlogs: Iterable[str]) -> None:
    """Print one warning if the job folders or the archive hold a log of an OpenMP thread above 0.

    An ARTIS build with OpenMP writes output_{rank}-{thread}.txt for each thread, and a thread above 0 can write the
    warnings of a cell. The search reads only the log of thread 0 of each rank.
    """
    threadlogs = {posixpath.normpath(logname) for logname in archivedthreadlogs}
    for folder in get_run_subfolders(modelpath):
        threadlogs |= {
            path.relative_to(modelpath).as_posix()
            for path in folder.glob("output_*-*.txt*")
            if is_thread_log(path.name)
        }
    if threadlogs:
        print_warning(
            f"{modelpath} has logs of OpenMP threads above 0 (number of logs: {len(threadlogs)}, e.g."
            f" {min(threadlogs)}). The search reads only the log of thread 0 of each rank, thus it leaves out the"
            " messages of these logs"
        )


def find_logs(
    modelpath: Path,
    ranks: Sequence[int] | None,
    cells: Sequence[int] | None,
    archivedlognames: Mapping[Path, Mapping[int, str]],
    archivedrankcounts: Mapping[Path, int],
    allrunranks: bool,
) -> tuple[list[Path], list[str]]:
    """Return the log of each selected rank in each job folder, or of each rank if ranks is None.

    The first list holds the log files. The second list holds the archive name of each log that has no file in its
    job folder.

    A run that stops before it writes an estimator file has no folder in get_runfolders, but its log can hold the
    error. Thus the search reads each subfolder of the model folder. A copy of a model can leave out a job folder and
    keep the archive, thus the search also reads the folders of the archive. A restart can use a different number of
    ranks. Thus get_folder_ranks gives the ranks of each folder, and its docstring gives the effect of allrunranks.

    A folder with logs gives a warning if it has no log of a selected rank. The logs of that run are then not
    complete. sn3d makes a link to the rank-0 log of the run in the model folder. Thus a model folder with a rank-0
    log alone gives this warning only if it also holds the estimator files of a local run.
    """
    logfiles: list[Path] = []
    archivedlogs: list[str] = []
    folders = sorted({*get_run_subfolders(modelpath), *archivedlognames} - {modelpath}, key=natural_sort_key)
    modelfolderisrun = model_folder_is_run_folder(modelpath)
    # the model folder comes last, thus get_unique_logfiles keeps the log of a run and not its copy
    for folder in (*folders, modelpath):
        folderarchivedlogs = archivedlognames.get(folder, {})
        folderfileranks = set(get_folder_log_ranks(folder))
        folderlogranks = sorted(folderfileranks | folderarchivedlogs.keys())
        missingranks: list[int] = []
        folderranks = get_folder_ranks(
            modelpath, folder, ranks, cells, folderlogranks, archivedrankcounts.get(folder), allrunranks
        )
        for rank in folderranks:
            # the archive also holds the rank-0 log that stays in the job folder, thus the log file has priority. The
            # list of the folder gives the ranks with a file, thus a rank of the archive needs no test of four names
            logpath = (
                firstexisting_or_none(f"output_{rank}-0.txt", folder=folder, search_subfolders=False)
                if rank in folderfileranks
                else None
            )
            if logpath is not None:
                logfiles.append(logpath)
            elif rank in folderarchivedlogs:
                archivedlogs.append(folderarchivedlogs[rank])
            else:
                missingranks.append(rank)
        # a folder with no log is not a job folder, e.g. a folder of plots, thus only a folder with logs gives a warning
        if missingranks and folderlogranks and (folder != modelpath or modelfolderisrun or folderlogranks != [0]):
            print_warning(
                f"{folder} has no log of the ranks {format_range_list(missingranks)}, thus the logs of this run are not"
                " complete"
            )
    return get_unique_logfiles(modelpath, logfiles), archivedlogs


def get_archived_log_names(modelpath: Path) -> tuple[dict[Path, dict[int, str]], dict[Path, int], list[str], str]:
    """Return the archived logs by job folder and rank, the numbers of ranks, the thread logs, and an error text.

    A .zst file has no index of its members, thus the function reads the full archive. For a model of two runs with
    1920 ranks, the archive holds 300 MB of compressed logs. The archived rank-0 log of a folder gives its number of
    ranks, because a copy of the model can leave out the folder. A damaged or unreadable archive gives no names and
    an error text, because the logs on disk must still give their summary. The error text is "" for no error. A
    thread log is the log of an OpenMP thread above 0, e.g. output_12-1.txt, which the search does not read.
    """
    archivepath = modelpath / LOG_ARCHIVE_NAME
    if not archivepath.is_file():
        return {}, {}, [], ""
    try:
        lognames, rankcounts, threadlognames = list_archived_logs(archivepath, modelpath)
    except (OSError, EOFError, tarfile.TarError, *get_decompress_errors()) as exc:
        return {}, {}, [], f"{archivepath} is unreadable ({exc}), thus the search leaves out the logs in the archive"
    return lognames, rankcounts, threadlognames, ""


def get_archived_log_folder(modelpath: Path, logname: str) -> Path:
    """Return the job folder of an archived log, e.g. job_from_ts0010 of ./job_from_ts0010/output_1-0.txt."""
    return modelpath / posixpath.dirname(posixpath.normpath(logname))


def list_archived_logs(
    archivepath: Path, modelpath: Path
) -> tuple[dict[Path, dict[int, str]], dict[Path, int], list[str]]:
    """Return the logs, the numbers of ranks, and the thread logs of a log archive, as get_archived_log_names does."""
    lognames: dict[Path, dict[int, str]] = {}
    rankcounts: dict[Path, int] = {}
    threadlognames: list[str] = []
    with zopen(archivepath, mode="rb") as archivestream, tarfile.open(fileobj=archivestream, mode="r|") as archive:
        for member in archive:
            # tar_rm_logs.sh gives names such as ./job_from_ts0010/output_12-0.txt.zst
            foldername = posixpath.dirname(posixpath.normpath(member.name))
            # the search for the log files reads the model folder and its subfolders. The list skips the logs of a
            # different folder, e.g. backup/job_from_ts0010 or ../model2, which is not a job folder of the model
            if "/" in foldername or foldername == ".." or not member.isfile():
                continue
            if is_thread_log(member.name):
                threadlognames.append(member.name)
            elif (rank := get_log_rank(member.name)) is not None:
                folder = get_archived_log_folder(modelpath, member.name)
                lognames.setdefault(folder, {})[rank] = member.name
                if rank == 0 and (rankcount := get_archived_rank_count(archive, member)) is not None:
                    rankcounts[folder] = rankcount
        check_end_of_archive(archive)
    return lognames, rankcounts, threadlognames


def check_end_of_archive(archive: tarfile.TarFile) -> None:
    """Raise tarfile.ReadError if the members of a tar archive did not end at the end marker of the archive.

    tarfile ends the list of the members with no error at a damaged header and at the end of a cut archive. The list
    of the logs then left out each later log with no warning. The end marker is a block of zeros, and only zeros
    follow it.
    """
    assert archive.fileobj is not None, "an open archive has a stream"
    hasendmarker = archive.fileobj.tell() - archive.offset == tarfile.BLOCKSIZE
    while hasendmarker and (chunk := archive.fileobj.read(1 << 20)):
        hasendmarker = not chunk.strip(b"\0")
    if not hasendmarker:
        msg = f"the list of the members ends at byte {archive.offset} with no end marker"
        raise tarfile.ReadError(msg)


def get_archived_rank_count(archive: tarfile.TarFile, member: tarfile.TarInfo) -> int | None:
    """Return the number of MPI ranks that an archived rank-0 log gives, as get_logged_rank_count does for a file."""
    if (memberfile := archive.extractfile(member)) is None:
        return None
    logbytes = memberfile.read()
    try:
        with open_archived_log(member.name, logbytes) as flog:
            return find_logged_rank_count(flog)
    except (OSError, EOFError, UnicodeDecodeError, *get_decompress_errors()):
        # a damaged log gives no number of ranks, and read_log_summary then reports the log
        return None


def model_folder_is_run_folder(modelpath: Path) -> bool:
    """Return True if a local run wrote its estimator files, and thus also its logs, into the model folder."""
    return any(modelpath.glob("estimators_*.out*"))


def get_unique_logfiles(modelpath: Path, logfiles: Sequence[Path]) -> list[Path]:
    """Return each log that is not a copy of a different log.

    A copy is a link to a different log, or a log of the model folder that repeats the log of a run. A model folder
    can hold a copy or a link of the log of its last run, e.g. output_0-0.txt. The summary must count the messages of
    that log one time. The job folders come first in get_run_subfolders, thus the log in the job folder stays.

    Two retries in two job folders can stop with the same error and write the same text. Thus only a log of the model
    folder can be a copy by its text. A copy has the name of its log, thus only logs of one name need a comparison,
    and a run of 2000 ranks stays fast. The copy can have a different compression, thus the name leaves out that
    extension.
    """
    uniquelogs: list[Path] = []
    uniquelogsofname: dict[str, list[Path]] = {}
    # a local run writes its logs into the model folder, thus such a log is not a copy
    modelfolderisrun = model_folder_is_run_folder(modelpath)
    for logfile in logfiles:
        samename = uniquelogsofname.setdefault(without_compressed_extension(logfile).name, [])
        comparetext = logfile.parent == modelpath and not modelfolderisrun
        if all(not are_copies(logfile, uniquelog, comparetext=comparetext) for uniquelog in samename):
            samename.append(logfile)
            uniquelogs.append(logfile)
    return uniquelogs


def are_copies(logfile: Path, otherlogfile: Path, comparetext: bool) -> bool:
    """Return True if two logs are one file, or, with comparetext, if they hold the same text after decompression."""
    if logfile.resolve() == otherlogfile.resolve():
        return True
    if not comparetext:
        return False
    try:
        if logfile == without_compressed_extension(logfile) and otherlogfile == without_compressed_extension(
            otherlogfile
        ):
            # two text files with the same text have the same bytes, thus a different size is a different log
            return logfile.stat().st_size == otherlogfile.stat().st_size and filecmp.cmp(
                logfile, otherlogfile, shallow=False
            )
        # two compressed files of one text can have different bytes, e.g. a different header of gzip
        with zopen(logfile) as flog, zopen(otherlogfile) as fotherlog:
            return all(line == otherline for line, otherline in itertools.zip_longest(flog, fotherlog))
    except (OSError, EOFError, UnicodeDecodeError, *get_decompress_errors()):
        # an unreadable log is not a copy, and the reader of that log then reports the problem
        return False


def get_folder_ranks(
    modelpath: Path,
    folder: Path,
    ranks: Sequence[int] | None,
    cells: Sequence[int] | None,
    folderlogranks: Sequence[int],
    archivedrankcount: int | None,
    allrunranks: bool,
) -> Sequence[int]:
    """Return the ranks to read in a job folder.

    The ranks are the given ranks, the ranks of the cells, or each rank of the run. A folder with no log gives no
    ranks, e.g. the folder of the packets. The rank-0 log gives the number of ranks of the run. archivedrankcount gives
    it when the log file gives none, e.g. for a folder that only the archive holds.

    Before 2026-09, sn3d removed only the log of each rank that ran. Thus a folder can keep the logs of an earlier run
    with more ranks. Each run writes the rank-0 log again, thus that log gives the number of ranks of the run. Each
    selection takes only the ranks below that number.

    With allrunranks, None gives each rank of the run. A rank whose log is gone then gives the warning of find_logs,
    e.g. in a finished model with no archive. Without it, None gives each rank with a log.
    """
    if not folderlogranks:
        return []
    nprocs = get_logged_rank_count(folder)
    if nprocs is None:
        nprocs = archivedrankcount
    if cells is not None:
        return get_ranks_of_cells_in_run(modelpath, folder, cells, nprocs)
    if nprocs is None:
        return folderlogranks if ranks is None else ranks
    if staleranks := [rank for rank in folderlogranks if rank >= nprocs and (ranks is None or rank in ranks)]:
        print_warning(
            f"{folder} has logs of the ranks {format_range_list(staleranks)}, but its rank-0 log gives {nprocs} ranks,"
            " thus the search leaves out these logs of an earlier run"
        )
    if ranks is None:
        ranks = range(nprocs) if allrunranks else folderlogranks
    return [rank for rank in ranks if rank < nprocs]


def get_ranks_of_cells_in_run(modelpath: Path, folder: Path, cells: Sequence[int], nprocs: int | None) -> list[int]:
    """Return the ranks that update the cells in the run of a job folder, which had nprocs ranks.

    Since 2022-03, sn3d gives each rank the same number of cells with matter. It writes the cells of each rank into
    modelgridrankassignments.out of the model folder at the start of each run. Thus that file gives the layout of each
    run that had the number of ranks of the file.

    A run with a different number of ranks has a different layout, which no file gives. Its job folder gives a warning
    and no ranks, because equal blocks of the cells can give the rank of a different cell. An older ARTIS writes no
    such file, and it divides all the cells into equal blocks for the ranks. A model with no such file takes these
    blocks and gives a warning, because a copy of a model can also leave out the file.
    """
    lzrankassignments = scan_rankassignments(folder)
    dfrankassignments = lzrankassignments.collect() if lzrankassignments is not None else None
    layoutsource = "modelgridrankassignments.out of this folder"
    if dfrankassignments is None and nprocs is None:
        # the logs of the highest ranks can be missing, thus the names of the logs do not give the number of ranks
        print_warning(
            f"{folder} has no modelgridrankassignments.out, and no readable rank-0 log gives its number of ranks."
            " Thus nothing gives the ranks of the cells, and the summary leaves out the logs of this folder"
        )
        return []
    if dfrankassignments is None and (lzmodelrankassignments := scan_rankassignments(modelpath)) is not None:
        dfrankassignments = lzmodelrankassignments.collect()
        layoutsource = "modelgridrankassignments.out of the model folder"
        if dfrankassignments.height != nprocs:
            print_warning(
                f"The run of {folder} had {nprocs} ranks, but modelgridrankassignments.out of the model folder gives"
                f" the cells of {dfrankassignments.height} ranks. No file gives the cells of each rank of this run."
                " Thus the summary leaves out the logs of this folder"
            )
            return []
    if dfrankassignments is None:
        # an ARTIS before 2022-03 writes no modelgridrankassignments.out, and a copy of a model can leave out the file
        print_warning(
            f"No modelgridrankassignments.out gives the cells of each rank of the run of {folder}. Thus the ranks come"
            f" from equal blocks of the cells for {nprocs} ranks, which are correct only for an ARTIS before 2022-03"
        )
    else:
        print_detail(f"{folder}: the ranks of the cells come from {layoutsource}")

    def get_nprocs_of_folder() -> int:
        assert nprocs is not None, "the branch above returns when the folder gives no number of ranks"
        return nprocs

    cellranks = get_ranks_of_cells_in_layout(
        np.asarray(cells, dtype=np.int64), get_npts_model(modelpath), dfrankassignments, get_nprocs_of_folder
    )
    return sorted({int(rank) for rank in cellranks})


def get_logged_rank_count(folder: Path) -> int | None:
    """Return the number of MPI ranks that the rank-0 log of a job folder gives, or None.

    The log gives the ranks in a line such as "rank 0 of [0..3] in MPI_COMM_WORLD". A damaged log gives None, because
    the search for the number of ranks must not stop the summary.
    """
    logpath = firstexisting_or_none("output_0-0.txt", folder=folder, search_subfolders=False)
    if logpath is None:
        return None
    try:
        with zopen(logpath) as flog:
            return find_logged_rank_count(flog)
    except (OSError, EOFError, UnicodeDecodeError, *get_decompress_errors()):
        return None


def find_logged_rank_count(lines: Iterable[str]) -> int | None:
    """Return the number of MPI ranks from the lines of a rank-0 log, e.g. "rank 0 of [0..3]", or None."""
    # ARTIS writes the MPI layout near the start of the log, thus the search reads only the first lines
    for _, line in zip(range(200), lines, strict=False):
        if (rankmatch := RE_MPIRANKS.search(line)) is not None:
            return int(rankmatch.group(1)) + 1
    return None


def get_folder_log_ranks(folder: Path) -> list[int]:
    """Return the MPI rank of each log in a folder, from the file names, e.g. 12 for output_12-0.txt.gz.

    A link with no target is not a log, e.g. the link of sn3d to a rank-0 log that a script then compressed. Each
    entry of os.scandir tells if it is a link, thus only a link needs a test of its target. A folder of the archive
    can be absent from the disk, and it then has no log file.
    """
    try:
        with os.scandir(folder) as entries:
            return sorted({
                rank
                for entry in entries
                if (rank := get_log_rank(entry.name)) is not None
                and (not entry.is_symlink() or Path(entry.path).exists())
            })
    except FileNotFoundError:
        return []
    except PermissionError:
        print_warning(f"{folder} is not readable, thus the command reads no log of this folder")
        return []


def get_partial_log_summary(dfmessages: pl.DataFrame) -> pl.DataFrame:
    """Return one row for each kind of message of one log, with its count, its timesteps, its cells, and an example.

    The ranks and the cells stay a list, thus combine_log_summaries can count each of them one time for all the logs.
    """
    return dfmessages.group_by("level", "kind", maintain_order=True).agg(
        count=pl.len(),
        ranks=pl.col("rank").drop_nulls().unique(),
        first_timestep=pl.col("timestep").min(),
        last_timestep=pl.col("timestep").max(),
        cells=pl.col("modelgridindex").drop_nulls().unique(),
        example=pl.col("message").first(),
    )


def combine_log_summaries(partialsummaries: Sequence[pl.DataFrame]) -> pl.DataFrame:
    """Return the summary of all the logs from the partial summaries, with the example of the first log.

    A restart repeats the ranks, thus the column ranks counts each rank one time for all the job folders.
    """
    return (
        pl
        .concat(partialsummaries)
        .group_by("level", "kind", maintain_order=True)
        .agg(
            pl.col("count").sum(),
            pl.col("ranks").list.explode(keep_nulls=False, empty_as_null=False).n_unique(),
            pl.col("first_timestep").min(),
            pl.col("last_timestep").max(),
            pl.col("cells").list.explode(keep_nulls=False, empty_as_null=False).n_unique(),
            pl.col("example").first(),
        )
        .sort(["count", "kind"], descending=[True, False])
        .select("level", "count", "ranks", "first_timestep", "last_timestep", "cells", "kind", "example")
    )


def read_archived_logs(archivepath: Path, lognames: Sequence[str]) -> list[tuple[str, bytes]]:
    """Return the name and the bytes of each named log in the archive, in the order of the names.

    The function reads the archive one time. The bytes of all the logs stay in the memory until the workers of
    get_log_summary read them. exspec-after.sh compresses each log above 200 kB, thus the 3840 logs of two runs
    with 1920 ranks take 300 MB. An archive from 2024 holds mostly plain logs, and its 11520 logs took 2.1 GB. The
    order of the names, and not of the archive, gives the example of a kind.
    """
    wantednames = set(lognames)
    bytesoflog: dict[str, bytes] = {}
    with zopen(archivepath, mode="rb") as archivestream, tarfile.open(fileobj=archivestream, mode="r|") as archive:
        for member in archive:
            if member.name in wantednames and (memberfile := archive.extractfile(member)) is not None:
                bytesoflog[member.name] = memberfile.read()
    return [(logname, bytesoflog[logname]) for logname in lognames if logname in bytesoflog]


def open_archived_log(logname: str, logbytes: bytes) -> t.IO[str]:
    """Return the text stream of an archived log from its name and its bytes, which can be compressed."""
    suffix = posixpath.splitext(logname)[1]
    bytestream = io.BytesIO(logbytes)
    if suffix in COMPRESSED_EXTENSIONS:
        return get_decompress_open(suffix)(bytestream, mode="rt", encoding="utf-8")
    return io.TextIOWrapper(bytestream, encoding="utf-8")


def parse_archived_log(logname: str, logbytes: bytes) -> pl.DataFrame:
    """Return the messages of an archived log from its name and its bytes, as parse_log_messages does."""
    with open_archived_log(logname, logbytes) as flog:
        return parse_log_messages(flog, get_log_rank(logname))


def is_copy_of_archived_log(logfile: Path, logname: str, logbytes: bytes) -> bool:
    """Return True if a log file has the name and the text of an archived log, after decompression."""
    if without_compressed_extension(Path(logname)).name != without_compressed_extension(logfile).name:
        return False
    try:
        with zopen(logfile) as flog, open_archived_log(logname, logbytes) as farchivedlog:
            return all(line == otherline for line, otherline in itertools.zip_longest(flog, farchivedlog))
    except (OSError, EOFError, UnicodeDecodeError, *get_decompress_errors()):
        # an unreadable log is not a copy, and read_log_summary then reports the problem
        return False


def without_copies_of_archived_logs(
    modelpath: Path, logfiles: Sequence[Path], archivedlogs: Sequence[str]
) -> list[Path]:
    """Return the log files without each log of the model folder that is a copy of an archived log.

    "cp model/* destination" leaves out the job folders and keeps the archive. It also copies the target of the link
    to the rank-0 log of the last run, thus the summary counted that log two times. A local run writes its own logs
    into the model folder, thus these logs are not copies. The function reads only the archived logs with the name
    of a log of the model folder. A finished model keeps its rank-0 logs in the job folders, thus the function reads
    no archived log.
    """
    modelfolderlogs = [logfile for logfile in logfiles if logfile.parent == modelpath]
    modelfolderlognames = {without_compressed_extension(logfile).name for logfile in modelfolderlogs}
    samenamelogs = [
        logname for logname in archivedlogs if without_compressed_extension(Path(logname)).name in modelfolderlognames
    ]
    if model_folder_is_run_folder(modelpath) or not samenamelogs:
        return list(logfiles)
    samenamelogbytes = read_archived_logs(modelpath / LOG_ARCHIVE_NAME, samenamelogs)
    copies = {
        logfile
        for logfile in modelfolderlogs
        if any(is_copy_of_archived_log(logfile, logname, logbytes) for logname, logbytes in samenamelogbytes)
    }
    return [logfile for logfile in logfiles if logfile not in copies]


def read_log_summary(log: Path | tuple[str, bytes]) -> tuple[pl.DataFrame, str]:
    """Return the partial summary of a log file or an archived log, and the error text of a damaged log.

    A damaged log gives an empty summary, because one cut log of 3840 logs must not stop the summary. The error text
    is empty for a log with no damage. The caller prints the error texts, thus the warnings come in the order of the
    logs.
    """
    try:
        dfmessages = read_log_messages(log) if isinstance(log, Path) else parse_archived_log(*log)
    except (OSError, EOFError, UnicodeDecodeError, *get_decompress_errors()) as exc:
        logsource = log if isinstance(log, Path) else f"{log[0]} in {LOG_ARCHIVE_NAME}"
        return (
            get_partial_log_summary(pl.DataFrame(schema=MESSAGESCHEMA)),
            f"{logsource} is unreadable ({exc}), thus the summary leaves out its messages",
        )
    return get_partial_log_summary(dfmessages), ""


@on_model_host
def get_log_summary(
    logfiles: list[Path], archivepath: Path | None = None, archivedlogs: Sequence[str] = ()
) -> pl.DataFrame:
    """Return the summary of the messages of the log files, and of the named logs in the archive.

    A run of 2000 ranks can repeat a warning of each cell at each timestep. The messages of all the logs then did not
    fit in the memory. Each log gives its own summary first, and the summaries then combine. The host of remote logs
    reads them, because only the summary goes through ssh. The workers decompress the logs of the archive, because
    one process takes 100 s for 3840 logs. The log files come first, thus a log file gives the example of its kinds.
    """
    dfsummary, errortexts = get_log_summary_and_errors(logfiles, archivepath, archivedlogs)
    for errortext in errortexts:
        print_warning(errortext)
    return dfsummary


def get_log_summary_and_errors(
    logfiles: Sequence[Path], archivepath: Path | None, archivedlogs: Sequence[str]
) -> tuple[pl.DataFrame, list[str]]:
    """Return the summary of the logs, as get_log_summary does, and the error text of each damaged log.

    A damaged log gives no messages. Thus a check of the logs needs the error texts, because it must not certify a log
    that it could not read.
    """
    logs: list[Path | tuple[str, bytes]] = list(logfiles)
    if archivepath is not None and archivedlogs:
        logs.extend(read_archived_logs(archivepath, archivedlogs))
    maxworkers = min(os.process_cpu_count() or 1, MAX_LOG_WORKERS)
    results = parallel_map(read_log_summary, logs, desc="logs", unit="log", max_workers=maxworkers)
    return (
        combine_log_summaries([partialsummary for partialsummary, _ in results]),
        [errortext for _, errortext in results if errortext],
    )


# ARTIS writes two forms of each line. The old form holds a Unix time and whole seconds:
# "timestep 3: time after update grid for all processes 1699974033 (rank 0 took 1s, waited 0s, total 1s)".
# The current form holds decimal seconds, and the grid line says "on" in place of "for":
# "timestep 3: time after update grid on all processes (rank 0 took 1.2s, waited 0.3s, total 1.5s)"
RE_STAGE_PERRANK = re.compile(
    r"timestep (?P<timestep>\d+): time after (?P<stage>update grid|update packets) (?:for|on) all processes "
    r"(?:\d+ )?\(rank (?P<rank>\d+) took (?P<seconds>\d+(?:\.\d*)?)s"
)


# "timestep 3: time after estimators have been communicated 1699974033 (took 0 seconds)" in the old form, and
# "timestep 3: time after estimators have been communicated (took 0.4 seconds)" in the current form
RE_ESTIMATORS = re.compile(
    r"timestep (?P<timestep>\d+): time after estimators have been communicated (?:\d+ )?"
    r"\(took (?P<seconds>\d+(?:\.\d*)?) seconds\)"
)


def read_log_lines(log: Path | str | tuple[str, bytes]) -> Iterator[str]:
    """Yield each line of a log file or an archived log. Damaged data gives a warning and ends the lines."""
    try:
        with open_archived_log(*log) if isinstance(log, tuple) else zopen(log, encoding="utf-8") as logfile:
            yield from logfile
    except (OSError, EOFError, UnicodeDecodeError, *get_decompress_errors()) as exc:
        logsource = f"{log[0]} in {LOG_ARCHIVE_NAME}" if isinstance(log, tuple) else log
        print_warning(f"{logsource} is unreadable ({exc}), thus the times after the damage are missing")


def read_time_taken(logs: Iterable[Path | str | tuple[str, bytes]]) -> dict[str, dict[int, dict[int, float]]]:
    """Return {stage: {timestep: {mpi rank: seconds taken}}} parsed from ARTIS log files and archived logs.

    An archived log is a tuple of the name and the bytes, as read_archived_logs returns it. The stage
    communicate_estimators is the time of the MPI reduction of the estimators. One cut log of a run with 1920 ranks
    must not stop the plot, thus such a log gives the times before the cut.
    """
    timetaken: dict[str, dict[int, dict[int, float]]] = {
        "update_grid": {},
        "update_packets": {},
        "communicate_estimators": {},
    }

    for log in logs:
        logname = log[0] if isinstance(log, tuple) else str(log)
        # the rank that wrote the file, e.g. output_12-0.txt -> 12
        filerank = int(Path(logname).name.split("-")[0].split("_")[-1])
        for line in read_log_lines(log):
            if "took" not in line:
                continue
            if match := RE_STAGE_PERRANK.search(line):
                stage = match["stage"].replace(" ", "_")
                rank = int(match["rank"])
            elif match := RE_ESTIMATORS.search(line):
                stage = "communicate_estimators"
                rank = filerank
            else:
                continue
            timetaken[stage].setdefault(int(match["timestep"]), {}).setdefault(rank, float(match["seconds"]))

    return timetaken
