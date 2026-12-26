"""Make, list, or delete the parquet caches that artistools reads in place of the text output of an ARTIS model.

A reader of artistools converts a text file to a parquet cache when it first reads the file. Later commands read the
cache. "make" does all the conversions at one time, e.g. in the job script after a run of ARTIS. Each later command
then reads its data quickly. "list" gives the caches and their sizes. "delete" deletes the caches and the leftover
files, which are the temporary files and folders of a conversion that stopped.

A cache whose text files are absent, or older than the text of the cache, is the only copy of its data. "delete"
keeps it unless the user gives --include-only-copies.
"""

import argparse
import contextlib
import os
import re
import shutil
import typing as t
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from artistools.atomic import scan_linelist
from artistools.estimators import get_estimator_cache_only_copy_state
from artistools.estimators import scan_estimators
from artistools.estimators.estimators_classic import has_classic_estimator_format
from artistools.inputmodel import find_abundance_file
from artistools.inputmodel import get_model_file_path
from artistools.inputmodel import scan_initelemabundances
from artistools.inputmodel import scan_modeldata
from artistools.misc import addarg_action
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_table_output
from artistools.misc import check_local_path
from artistools.misc import confirm_deletion
from artistools.misc import exit_with_error
from artistools.misc import firstexisting_or_none
from artistools.misc import folder_is_artis_model
from artistools.misc import format_range_list
from artistools.misc import get_decompress_errors
from artistools.misc import get_file_copies
from artistools.misc import get_model_folder
from artistools.misc import get_run_subfolders
from artistools.misc import get_runfolders
from artistools.misc import get_text_compression
from artistools.misc import is_remote_path
from artistools.misc import parse_cli_args
from artistools.misc import path_is_dir
from artistools.misc import print_detail
from artistools.misc import print_or_write_table
from artistools.misc import print_warning
from artistools.misc import require_action
from artistools.misc import resolve_table_outputfile
from artistools.misc import SN3D_INPUT_FOLDERS
from artistools.misc import write_is_in_progress
from artistools.nltepops import get_nltepops_cache_only_copy_state
from artistools.nltepops import NLTE_CACHE_FILENAME
from artistools.packets import get_packets_batch_parquet_paths
from artistools.packets import get_packets_cache_missing_ranks

if t.TYPE_CHECKING:
    from collections.abc import Callable

    from artistools.estimators import RankFileStat

# the names of the caches that the readers write: the input model, the line list, the estimators, and the batches of
# the packets and the virtual packets. A file of a different name, e.g. science.out.parquet, belongs to the user
CACHE_BASENAME: t.Final = (
    r"(?:model\.txt|abundances\.txt|linelist\.out|estimators_allranks\.out|nltepops_allranks\.out|estimbatch\d+_\d+_\d+\.out"
    r"|v?packetsbatch\d+_\d+_\d+\.out)\.parquet"
)

# a cache of an artistools version before 2026-10 also has the suffix .tmp
CACHE_NAME_PATTERN: t.Final = re.compile(rf"{CACHE_BASENAME}(?:\.tmp)?")

# write_parquet_atomic writes a cache to a temporary file of the name of mkstemp, and a conversion of estimators
# writes its parts into a temporary folder. A conversion that stops, e.g. at the time limit of a job, can leave them.
# The reader of a cut rank file, e.g. nlte_0000.out.zst, writes the complete lines into such a folder
LEFTOVER_NAME_PATTERN: t.Final = re.compile(
    rf"\.{CACHE_BASENAME}\.(?:partial\w+\.partial|parts\w+)|\.\w+_(?:\d+|allranks)\.out\.(?:gz|xz|zst)\.parts\w+"
)


def get_cache_folders(modelfolder: Path) -> list[Path]:
    """Return the model folder and its subfolders, e.g. packets and the job folders, where the readers put caches.

    The reader of abundances.txt takes the file that sn3d reads, which can be in artis/data/. The reader puts the
    cache beside that file. A subfolder with an input.txt holds a different model, e.g. a copy in lowres_test/, thus
    the result does not include it. The result always includes a data/ folder, because sn3d reads the input files of
    the model there.
    """
    subfolders = [child for child in modelfolder.iterdir() if child.is_dir() and not folder_is_artis_model(child)]
    sn3dfolders = [modelfolder / folder for folder in SN3D_INPUT_FOLDERS[1:] if (modelfolder / folder).is_dir()]
    return [modelfolder, *sorted(dict.fromkeys([*subfolders, *sn3dfolders]))]


def find_cache_files(modelfolder: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """Return the caches, the leftover files of the stopped conversions, and the files of the conversions that run.

    The lock files of the caches stay out of all lists. A process that waits for a lock keeps the lock file open,
    thus a deletion can give the lock to two writers at one time.
    """
    caches: list[Path] = []
    leftovers: list[Path] = []
    inprogress: list[Path] = []
    for folder in get_cache_folders(modelfolder):
        try:
            paths = sorted(folder.iterdir())
        except PermissionError:
            # e.g. a job folder of a different user in a shared model folder. The readers also skip such a folder
            print_warning(f"The user cannot read the folder {folder}, thus artistools does not examine its caches")
            continue
        for path in paths:
            if CACHE_NAME_PATTERN.fullmatch(path.name) and path.is_file():
                caches.append(path)
            elif LEFTOVER_NAME_PATTERN.fullmatch(path.name):
                (inprogress if write_is_in_progress(path) else leftovers).append(path)
    return caches, leftovers, inprogress


def get_inprogress_text(inprogress: Sequence[Path]) -> str:
    """Return the text for the temporary files that artistools does not delete.

    artistools cannot test the lock of a temporary file of a different user. Such a file can thus be a leftover.
    """
    return (
        f"{len(inprogress)} temporary files belong to a conversion that runs now or to a different user, e.g."
        f" {inprogress[0]}. artistools does not delete them. Only their owner can delete a file that a stopped"
        " conversion left"
    )


def get_size_bytes(path: Path) -> int:
    """Return the size of a file, or the total size of the files in a folder.

    A conversion that runs deletes its temporary files, thus a file that is gone counts as zero bytes.
    """
    sizebytes = 0
    for filepath in path.rglob("*") if path.is_dir() else [path]:
        with contextlib.suppress(FileNotFoundError):
            sizebytes += filepath.stat().st_size if filepath.is_file() else 0
    return sizebytes


def get_cache_table(modelfolder: Path) -> pl.DataFrame:
    """Return one row for each cache and each temporary file, with the columns path, kind, and size_mb."""
    caches, leftovers, inprogress = find_cache_files(modelfolder)
    rows = [
        (str(path.relative_to(modelfolder)), kind, get_size_bytes(path) / 1e6)
        for paths, kind in ((caches, "cache"), (leftovers, "leftover"), (inprogress, "in progress"))
        for path in paths
    ]
    return pl.DataFrame(rows, schema={"path": pl.String, "kind": pl.String, "size_mb": pl.Float64}, orient="row")


def make_inputmodel_caches(modelfolder: Path) -> str | None:
    """Read model.txt and abundances.txt. The readers then write a cache of each large file.

    Return None for a model folder with no model.txt.
    """
    # the readers also open a model.txt in data/, and an abundances.txt that sn3d reads, e.g. in artis/data/
    modelfile = get_model_file_path(modelfolder)
    if modelfile is None:
        return None
    scan_modeldata(modelfolder, printwarningsonly=True)
    if find_abundance_file(modelfile.parent) is not None:
        scan_initelemabundances(modelfolder, printwarningsonly=True)
    return "the reader keeps a cache of each input file larger than 2 MiB"


def make_linelist_cache(modelfolder: Path) -> str | None:
    """Read the line list. The reader then writes its cache. Return None for a model with no line list."""
    if firstexisting_or_none(["linelist.out", "linestat.out"], folder=modelfolder, search_subfolders=False) is None:
        return None
    scan_linelist(modelfolder)
    return "linelist.out.parquet"


def make_estimator_caches(modelfolder: Path) -> str | None:
    """Scan the estimators. The reader then converts the files of each job folder.

    Return None for a model with no estimator files.
    """
    if not get_runfolders(modelfolder):
        # a scan of the classic files writes no cache, thus this function does not read them
        return (
            "the estimators of the classic ARTIS code have no cache. Each command reads their text files"
            if has_classic_estimator_format(modelfolder)
            else None
        )
    scan_estimators(modelfolder)
    return "one cache for each batch of ranks in each job folder"


def has_packet_files(modelfolder: Path, virtual: bool) -> bool:
    """Return whether the model folder or one of its subfolders holds a packet text file or a batch cache.

    The readers search the same folders. A model with only some of the files is not a model with no data, thus the
    conversion then gives an error that names the missing file.
    """
    # the text files are vpackets_<rank>.out and packets00_<rank>.out, plain or compressed
    textpattern, strpacket = ("vpackets_*.out*", "vpackets") if virtual else ("packets00_*.out*", "packets")
    return any(
        any(folder.glob(pattern))
        for folder in get_run_subfolders(modelfolder)
        for pattern in (textpattern, f"{strpacket}batch*.parquet*")
    )


def make_packet_caches(modelfolder: Path, virtual: bool) -> str | None:
    """Convert the packet files of each batch of ranks. Return None for a model with no such packet files.

    ARTIS writes the virtual packet files only with VPKT_WRITE_CONTRIBS. A model with vpkt.txt can thus have none.
    """
    # the conversion runs on this host, thus a remote model gives an error and not "no data"
    check_local_path(modelfolder)
    if not has_packet_files(modelfolder, virtual=virtual):
        return None
    nprocs_read, parquetfiles = get_packets_batch_parquet_paths(modelfolder, virtual=virtual)
    return f"{len(parquetfiles)} caches of the packets of {nprocs_read} ranks"


def make_caches(modelfolder: Path) -> pl.DataFrame:
    """Make each cache of the model, and return one row for each kind of data, with its status and its detail.

    Each kind of data has a separate conversion, thus an error in one kind gives the status "error", and the others
    still convert. The status is "ok", "no data", or "error".
    """
    steps: list[tuple[str, Callable[[], str | None], str]] = [
        ("input model", lambda: make_inputmodel_caches(modelfolder), "the model folder holds no model.txt"),
        ("line list", lambda: make_linelist_cache(modelfolder), "the model folder holds no linelist.out"),
        ("estimators", lambda: make_estimator_caches(modelfolder), "the model holds no estimator files"),
        ("packets", lambda: make_packet_caches(modelfolder, virtual=False), "the model holds no packet files"),
        (
            "virtual packets",
            lambda: make_packet_caches(modelfolder, virtual=True),
            "the model holds no virtual packet files",
        ),
    ]
    rows: list[tuple[str, str, str]] = []
    for kind, step, nodatadetail in steps:
        try:
            detail = step()
        except (
            OSError,
            EOFError,
            ValueError,
            AssertionError,
            pl.exceptions.PolarsError,
            pl.exceptions.PanicException,
            # a damaged .gz, .xz, or .zst file
            *get_decompress_errors(),
        ) as exc:
            rows.append((kind, "error", f"{type(exc).__name__}: {exc}"))
            continue
        rows.append((kind, "no data", nodatadetail) if detail is None else (kind, "ok", detail))
    return pl.DataFrame(rows, schema={"data": pl.String, "status": pl.String, "detail": pl.String}, orient="row")


class CacheOnlyCopyState(t.NamedTuple):
    """The state of the text files of a cache, which shows if a conversion can make the cache again."""

    missingranks: list[int]
    # None when no folder holds the text files of the cache
    textfolder: Path | None
    # the reader then keeps the cache, because older text cannot hold newer data
    text_is_older: bool


def get_cache_only_copy_state(
    modelfolder: Path,
    cachepath: Path,
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]],
    rankfilestats: "dict[Path, dict[int, RankFileStat]]",
) -> CacheOnlyCopyState:
    """Return each rank whose text file is absent, the folder of the text files, and whether the text is older.

    No conversion can make a cache with an absent rank or with older text again. The readers of the packets, the
    estimators, and the NLTE populations read their caches with no text files, e.g. in an archived model folder. The
    readers of the other caches need the text file, thus such a cache gives no rank and no folder.
    """
    if cachepath.name.startswith(("packetsbatch", "vpacketsbatch")):
        missingranks, textfolder = get_packets_cache_missing_ranks(modelfolder, cachepath, folderlistings)
        return CacheOnlyCopyState(missingranks, textfolder, text_is_older=False)
    if cachepath.name.startswith(("estimbatch", "estimators_allranks")):
        missingranks, text_is_older = get_estimator_cache_only_copy_state(modelfolder, cachepath, rankfilestats)
        return CacheOnlyCopyState(missingranks, cachepath.parent, text_is_older)
    if cachepath.name.removesuffix(".tmp") == NLTE_CACHE_FILENAME:
        missingranks, text_is_older = get_nltepops_cache_only_copy_state(modelfolder, cachepath.parent, cachepath.name)
        return CacheOnlyCopyState(missingranks, cachepath.parent, text_is_older)
    return CacheOnlyCopyState([], None, text_is_older=False)


def input_cache_only_copy_reason(cachepath: Path, source: str, metadata: dict[str, str]) -> str | None:
    """Return the reason to keep an input cache if the original text is absent or too old."""
    if source == "linelist.out":
        source = metadata.get("textsource", source)
        if source not in {"linelist.out", "linestat.out"}:
            return "the cache names an unknown line list"
    textfile = next((p for p in get_file_copies(cachepath.parent / source) if p.is_file()), None)
    if textfile is None:
        return f"the text file {source} is absent"
    stat = textfile.stat()
    if not stat.st_size or (
        metadata.get("textsource_compression") == get_text_compression([textfile])
        and stat.st_size < int(metadata.get("textsource_size", "0"))
    ):
        return f"the text file {source} can be incomplete"
    stamp = metadata.get("textsource_mtime")
    if stamp is not None and stat.st_mtime < float(stamp):
        return f"the text file {source} is older than the text of the cache"
    return None


def get_only_copies(modelfolder: Path, caches: Sequence[Path]) -> dict[Path, str]:
    """Return each cache that is the only copy of its data, with the reason.

    The text files of such a cache are absent, or they are older than the text of the cache. A cache that polars
    cannot read holds no data. If artistools cannot identify the text files of a cache, e.g. because input.txt is
    absent, the cache is also an only copy. A user can have the permission to delete a cache that the user cannot
    read, e.g. in a shared model folder. Such a cache is also an only copy, because artistools cannot examine it. The
    deletion must not lose data.
    """
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]] = {}
    rankfilestats: dict[Path, dict[int, RankFileStat]] = {}
    onlycopies: dict[Path, str] = {}
    for cachepath in caches:
        try:
            metadata = pl.read_parquet_metadata(cachepath)
        except FileNotFoundError:
            continue
        except PermissionError:
            onlycopies[cachepath] = "the user cannot read it, thus artistools cannot examine it"
            continue
        except pl.exceptions.PolarsError:
            # polars gives ComputeError for a damaged file. Such a file holds no data
            continue
        except OSError as exc:
            # e.g. a timeout of a network drive. The file can hold data
            onlycopies[cachepath] = f"artistools cannot read it. {type(exc).__name__}: {exc}"
            continue
        source = cachepath.name.removesuffix(".tmp").removesuffix(".parquet")
        try:
            if source in {"model.txt", "abundances.txt", "linelist.out"}:
                if reason := input_cache_only_copy_reason(cachepath, source, metadata):
                    onlycopies[cachepath] = reason
                continue
            missingranks, textfolder, text_is_older = get_cache_only_copy_state(
                modelfolder, cachepath, folderlistings, rankfilestats
            )
        except (OSError, ValueError, EOFError, IndexError, pl.exceptions.PolarsError, *get_decompress_errors()) as exc:
            # e.g. an input.txt with too few lines, or an empty model.txt
            onlycopies[cachepath] = f"artistools cannot identify its text files. {type(exc).__name__}: {exc}"
            continue
        if missingranks:
            ranktext = (
                f"rank {missingranks[0]}" if len(missingranks) == 1 else f"ranks {format_range_list(missingranks)}"
            )
            # the folder shows that a different folder with files of the same ranks is not the source of the cache
            if textfolder is None:
                foldertext = ""
            elif textfolder == modelfolder:
                foldertext = " from the model folder"
            elif textfolder.is_relative_to(modelfolder):
                foldertext = f" from {textfolder.relative_to(modelfolder)}"
            else:
                foldertext = f" from {textfolder}"
            onlycopies[cachepath] = f"the text files of {ranktext} are absent{foldertext} or incomplete"
        elif text_is_older:
            onlycopies[cachepath] = "its text files are older than the text of the cache and cannot hold newer data"
    return onlycopies


def delete_caches(modelfolder: Path, force: bool, include_only_copies: bool) -> None:
    """Delete the caches and the leftover files of the model after the user agrees.

    A cache that is the only copy of its data stays, unless include_only_copies is True, as git clean keeps an ignored
    file without -x. force skips only the question, as rm -f does.
    """
    caches, leftovers, inprogress = find_cache_files(modelfolder)
    if inprogress:
        print_warning(get_inprogress_text(inprogress))
    onlycopies = get_only_copies(modelfolder, caches)
    for cachepath, reason in onlycopies.items():
        print_warning(f"{cachepath} is the only copy of its data, because {reason}")
    if onlycopies and not include_only_copies:
        print_warning(
            "artistools does not delete an only copy. Give --include-only-copies to delete the only copies too. Their"
            " data is then lost"
        )
    paths = [*(path for path in caches if include_only_copies or path not in onlycopies), *leftovers]
    if not paths:
        print(f"{modelfolder} holds no other cache" if onlycopies else f"{modelfolder} holds no cache")
        return
    confirm_deletion(paths, force)
    for path in paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    print(f"Deleted {len(paths)} files. The next command that reads each kind of data converts the text files again")
    if include_only_copies and onlycopies:
        print_warning(f"{len(onlycopies)} of the deleted files were the only copies of their data")


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_action(
        parser,
        choices=["make", "list", "delete"],
        helptext=(
            "make: convert the text output to the parquet caches. list: give the caches and their sizes. delete:"
            " delete the caches and the leftover files of the conversions that stopped. delete keeps each cache that"
            " is the only copy of its data"
        ),
    )
    addarg_modelpath(parser, positional=True, default=Path())
    parser.add_argument(
        "--include-only-copies",
        action="store_true",
        help=(
            "With delete: also delete each cache that is the only copy of its data. The text files of such a cache are"
            " absent or older than the text of the cache. The data is then lost"
        ),
    )
    addarg_table_output(parser)


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Make, list, or delete the parquet caches that artistools reads in place of the text output of a model."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)
    require_action(args)
    if is_remote_path(args.modelpath):
        exit_with_error("The cache command needs a local model folder", "Run the command on the model host")
    modelfolder = get_model_folder(args.modelpath)
    if not path_is_dir(modelfolder):
        exit_with_error(f"The model folder {modelfolder} does not exist", "Give a model folder")

    outputfile = resolve_table_outputfile(args, f"cache_{args.action}.txt") if args.action != "delete" else None
    match args.action:
        case "make":
            dfresults = make_caches(modelfolder)
            print_or_write_table(args, dfresults, outputfile)
            if (dfresults["status"] == "error").any():
                exit_with_error("artistools could not make all the caches", "The table above gives each error")
        case "list":
            dftable = get_cache_table(modelfolder)
            print_or_write_table(args, dftable, outputfile)
            print_detail(f"Total: {dftable['size_mb'].sum():.1f} MB in {dftable.height} files")
            if (dftable["kind"] == "leftover").any():
                print_warning("A conversion stopped and left files. Run `artistools cache delete` to delete them")
            if inprogress := dftable.filter(pl.col("kind") == "in progress")["path"].to_list():
                print_detail(get_inprogress_text([modelfolder / path for path in inprogress]))
        case "delete":
            delete_caches(modelfolder, args.force, args.include_only_copies)
