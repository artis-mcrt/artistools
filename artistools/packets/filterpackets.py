"""Remove each packet except the escaped r-packets from the packets files of a model."""

import argparse
import stat
import typing as t
from pathlib import Path

import polars as pl

from artistools.misc import addarg_force
from artistools.misc import addarg_modelpath
from artistools.misc import confirm_overwrite
from artistools.misc import exit_with_error
from artistools.misc import get_artis_option
from artistools.misc import get_decompress_errors
from artistools.misc import get_file_copies
from artistools.misc import get_model_folder
from artistools.misc import get_nprocs
from artistools.misc import normalize_path_list
from artistools.misc import parquet_is_readable
from artistools.misc import parse_cli_args
from artistools.misc import print_detail
from artistools.misc import print_warning
from artistools.misc import with_compressed_extension
from artistools.misc import without_compressed_extension
from artistools.misc import write_file_atomic
from artistools.misc import write_zstd_lines
from artistools.misc import zopen
from artistools.packets.core import find_packets_textsources
from artistools.packets.core import get_packets_mpirank_groups
from artistools.packets.core import get_packets_record_folder
from artistools.packets.core import get_packets_text_columns
from artistools.packets.core import get_packets_textfilename
from artistools.packets.core import packets_text_is_older_than_record
from artistools.packets.core import select_packets_rankbatch_parquetpath
from artistools.packets.core import select_packets_textfolder
from artistools.packets.core import type_ids
from artistools.packets.core import warn_of_other_packets_textfolders

if t.TYPE_CHECKING:
    import os
    from collections.abc import Sequence

# the zstd level of the filtered files. A higher level gives a smaller file, but the compression takes more time
ZSTD_LEVEL = 12

# the number of kept lines in one zstd frame. A frame of this size holds approximately 30 MB of text, thus the
# memory of the filter does not increase with the size of a packets file
LINES_PER_FRAME = 100_000

ESCAPED_RPKT_TYPES = (str(type_ids["TYPE_ESCAPE"]), str(type_ids["TYPE_RPKT"]))


class PacketCounts(t.NamedTuple):
    """The counts of the packets and the characters of one packets file, and of the packets that the filter keeps."""

    packets_in: int
    packets_kept: int
    chars_in: int
    chars_kept: int


def format_size(size_bytes: float) -> str:
    """Give a size in bytes as a short string, e.g. '1.2 GB'."""
    for unit in ("B", "kB", "MB", "GB"):
        if abs(size_bytes) < 1000:
            return f"{size_bytes:.0f} {unit}" if unit == "B" else f"{size_bytes:.1f} {unit}"
        size_bytes /= 1000
    return f"{size_bytes:.1f} TB"


def get_packets_files(modelfolder: Path) -> dict[int, Path]:
    """Return the packets file of each rank that the packets reader reads.

    The reader reads the files of one folder, thus the filter changes no file in a different folder.
    """
    nprocs = get_nprocs(modelfolder)
    filenames = {get_packets_textfilename(rank, virtual=False): rank for rank in range(nprocs)}
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]] = {}
    textfolder, rankcounts = select_packets_textfolder(
        modelfolder, nprocs, virtual=False, folderlistings=folderlistings
    )
    warn_of_other_packets_textfolders(modelfolder, textfolder, rankcounts, nprocs, virtual=False)
    return {
        filenames[filename]: Path(entry.path)
        for filename, entry in find_packets_textsources(textfolder, list(filenames), folderlistings).items()
    }


def filter_packets_file(packetsfile: Path, modelfolder: Path, fout: t.IO[bytes] | None = None) -> PacketCounts:
    """Count the packets and the escaped r-packets of a packets file.

    With fout, the function also writes the comment lines and the lines of the escaped r-packets to fout as zstd.
    ARTIS ends each line with a line end. Thus the function raises a ValueError for a last line with no line end, and
    for a packet line with more or fewer values than the header. Such a file is not complete.
    """
    columns = get_packets_text_columns(packetsfile, modelfolder)
    if "escape_type_id" not in columns:
        # an empty file, or a cut in the only line
        raise_cut_packets_file(packetsfile)
    type_id_index = columns.index("type_id")
    escape_type_id_index = columns.index("escape_type_id")
    keptlines: list[str] = []
    packets_in = packets_kept = chars_in = chars_kept = 0
    line = ""
    with zopen(packetsfile, mode="rt", encoding="utf-8") as fpackets:
        for line in fpackets:
            linesplit = line.split()
            if not linesplit or linesplit[0].startswith("#"):
                if fout is not None:
                    keptlines.append(line.removesuffix("\n"))
                continue
            if len(linesplit) != len(columns):
                raise_cut_packets_file(packetsfile)
            packets_in += 1
            chars_in += len(line)
            if (linesplit[type_id_index], linesplit[escape_type_id_index]) == ESCAPED_RPKT_TYPES:
                packets_kept += 1
                chars_kept += len(line)
                if fout is not None:
                    keptlines.append(line.removesuffix("\n"))
            if fout is not None and len(keptlines) >= LINES_PER_FRAME:
                write_zstd_lines(fout, keptlines, compression_level=ZSTD_LEVEL)
                keptlines.clear()

    # after the loop, line holds the last line of the file. A cut inside the last value keeps each value of the line,
    # thus only the missing line end shows the cut
    if not line.endswith("\n"):
        raise_cut_packets_file(packetsfile)

    if fout is not None and keptlines:
        write_zstd_lines(fout, keptlines, compression_level=ZSTD_LEVEL)

    return PacketCounts(packets_in, packets_kept, chars_in, chars_kept)


def raise_cut_packets_file(packetsfile: Path) -> t.NoReturn:
    """Raise the ValueError of a packets file that is not complete."""
    msg = (
        f"The file {packetsfile} has a line whose number of values differs from the header, or its last line has no"
        " line end. Possibly ARTIS still writes the file, or a program still copies it, or a part of the file is"
        " missing"
    )
    raise ValueError(msg)


def get_written_packet_count(modelfolder: Path, rank: int) -> int | None:
    """Return the number of packets that ARTIS writes for a rank, or None if the number is not known.

    MPKTS of artisoptions.h is the number of packets of each rank. NUM_PACKETS is the number of packets of all the
    ranks, and rank r gets a share as get_range_chunk of ARTIS gives it. ARTIS writes each packet of the rank, except
    an escaped gamma packet with KEEP_ESCAPED_GAMMAS = false. Thus the function cannot know the number of packets of
    such a model. The text of an option can also be an expression of C++, e.g. 1000 * 960, and its value is then not
    known.
    """
    from artistools.catalog import parse_packet_count

    if get_artis_option(modelfolder, "KEEP_ESCAPED_GAMMAS") == "false":
        return None
    mpkts = get_artis_option(modelfolder, "MPKTS")
    optiontext = get_artis_option(modelfolder, "NUM_PACKETS") if mpkts is None else mpkts
    if optiontext is None:
        return None
    try:
        packetcount = parse_packet_count(optiontext)
    except ValueError:
        return None
    if mpkts is not None:
        return packetcount
    rankcount, extrapackets = divmod(packetcount, get_nprocs(modelfolder))
    return rankcount + (1 if rank < extrapackets else 0)


def count_packets_or_warn(packetsfile: Path, modelfolder: Path) -> PacketCounts | None:
    """Return the counts of a packets file, or give a warning and return None for a file that is not complete."""
    try:
        return filter_packets_file(packetsfile, modelfolder)
    except (OSError, EOFError, UnicodeDecodeError, *get_decompress_errors()) as exc:
        print_warning(f"The file {packetsfile} is unreadable ({exc})")
    except ValueError as exc:
        print_warning(str(exc))
    return None


def copies_hold_more_packets(packetsfile: Path, modelfolder: Path, packets_in: int) -> bool:
    """Return True if a copy of a packets file holds more packets than the file, or if a copy is not complete.

    The filter removes each copy, e.g. a .gz file. A cut at a line end gives a file that seems complete, and only the
    copy then shows the cut. A copy that is not complete can also hold a packet that the file does not hold.
    """
    for filecopy in get_file_copies(packetsfile):
        if filecopy == packetsfile or not filecopy.is_file():
            continue
        copycounts = count_packets_or_warn(filecopy, modelfolder)
        if copycounts is None:
            return True
        if copycounts.packets_in > packets_in:
            print_warning(
                f"The file {packetsfile} holds {packets_in} packets, but its copy {filecopy} holds"
                f" {copycounts.packets_in} packets"
            )
            return True
    return False


def count_packets_of_model(modelfolder: Path, packetsfiles: dict[int, Path]) -> dict[int, PacketCounts] | None:
    """Return the counts of each packets file, or None if a file that the filter changes is not complete.

    A file with fewer packets than get_written_packet_count is not complete. A file that holds only escaped r-packets
    can have fewer packets, e.g. a file that the filter changed before. The filter does not change such a file, thus
    the count and the copies do not apply to it. A cut file can have a complete copy, e.g. a .gz file, and a batch
    cache can hold its packets. The filter removes these, thus a model with a file that is not complete gets no
    change.
    """
    countsofrank: dict[int, PacketCounts] = {}
    hascutfile = False
    for rank, packetsfile in packetsfiles.items():
        counts = count_packets_or_warn(packetsfile, modelfolder)
        if counts is None:
            hascutfile = True
            continue
        countsofrank[rank] = counts
        if counts.packets_kept == counts.packets_in:
            continue
        writtencount = get_written_packet_count(modelfolder, rank)
        if writtencount is not None and counts.packets_in < writtencount:
            print_warning(
                f"The file {packetsfile} holds {counts.packets_in} packets, but artisoptions.h gives {writtencount}"
                f" packets for rank {rank}. Possibly ARTIS still writes the file, or a program still copies it, or"
                " the end of the file is missing, or artisoptions.h is not the file of this model"
            )
            hascutfile = True
        elif copies_hold_more_packets(packetsfile, modelfolder, counts.packets_in):
            hascutfile = True
    if hascutfile:
        print_warning(
            f"The filter changes no file of {modelfolder}, because a packets file is not complete. A cut file can have"
            " a complete copy, e.g. a .gz file, and the filter removes such copies"
        )
        return None
    return countsofrank


def write_filtered_packets_file(packetsfile: Path, modelfolder: Path) -> Path:
    """Replace a packets file with a zstd file of its comment lines and its escaped r-packets.

    The function returns the path of the new file. The new file gets a temporary name first. A stop during the write
    thus leaves the original file.
    """
    outpath = with_compressed_extension(without_compressed_extension(packetsfile), ".zst")
    # the new file takes the mode of the packets file, also when it replaces a file of a different name
    filemode = stat.S_IMODE(packetsfile.stat().st_mode)
    write_file_atomic(outpath, lambda fout: filter_packets_file(packetsfile, modelfolder, fout), mode=filemode)
    # another copy of the rank, e.g. a .gz file, still holds the removed packets
    for filecopy in get_file_copies(outpath):
        if filecopy != outpath and filecopy.is_file():
            filecopy.unlink(missing_ok=True)
    return outpath


def get_rebuildable_packets_caches(modelfolder: Path, packetsfiles: dict[int, Path]) -> dict[int, Path | None]:
    """Return each rank that the filter can change and the cache to remove, if applicable.

    The reader continues to use the cache of an incomplete batch, or a cache with older text files. The filter then
    skips the batch. The new text files of the filter would be newer than the cache, thus they would replace it.
    """
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]] = {}
    textfolder = next((path.parent for path in packetsfiles.values()), None)
    caches: dict[int, Path | None] = {}
    for batchindex, batch_mpiranks in get_packets_mpirank_groups(modelfolder, maxpacketfiles=None):
        ranks = [rank for rank in batch_mpiranks if rank in packetsfiles]
        if not ranks:
            continue
        cachepath = select_packets_rankbatch_parquetpath(
            modelfolder, batch_mpiranks, batchindex, virtual=False, textfolder=textfolder, folderlistings=folderlistings
        )
        if len(ranks) < len(batch_mpiranks):
            # the reader refuses a damaged cache, and a cache of the text files of a different folder
            readerusescache = parquet_is_readable(cachepath) and get_packets_record_folder(modelfolder, cachepath) in {
                None,
                textfolder,
            }
            if readerusescache:
                print_warning(
                    f"The filter skips ranks {batch_mpiranks[0]} to {batch_mpiranks[-1]} because a text file is absent."
                    f" The reader continues to use {cachepath}."
                )
                continue
            caches.update(dict.fromkeys(ranks))
        elif packets_text_is_older_than_record(modelfolder, cachepath, folderlistings):
            print_warning(
                f"The filter skips ranks {batch_mpiranks[0]} to {batch_mpiranks[-1]} because their text files are older"
                f" than the cache {cachepath}. The reader continues to use the cache."
            )
        else:
            caches.update(dict.fromkeys(ranks, cachepath))
    return caches


def remove_packets_cache(parquetcache: Path | None) -> None:
    """Remove the parquet cache of a batch of packets files, if it exists."""
    if parquetcache is not None and parquetcache.is_file():
        parquetcache.unlink(missing_ok=True)
        print_detail(f"Removed the cache {parquetcache}")


class FilteredFileSizes(t.NamedTuple):
    """The packet counts and the sizes of one packets file that the filter changes."""

    packets_in: int
    packets_removed: int
    size_in: int
    size_out: float


def filter_and_report_packets_file(
    packetsfile: Path, modelfolder: Path, counts: PacketCounts, dry_run: bool, parquetcache: Path | None
) -> FilteredFileSizes | None:
    """Filter one packets file, or only count its packets with dry_run, and print the result.

    counts holds the packet counts of the file, from filter_packets_file. The function returns None for a file that the
    filter does not change. With dry_run, size_out is an estimate from the fraction of the text that the filter keeps.
    The function removes parquetcache before it replaces the file, thus a stop after the replacement leaves no cache
    of the removed packets. The function removes parquetcache again after the replacement, because a reader in
    another process can make the cache again during the write.
    """
    if counts.packets_kept == counts.packets_in:
        print(f"{packetsfile}: only escaped r-packets")
        return None
    if counts.packets_kept == 0:
        # the readers of the packets need a packet after the header line
        print(f"{packetsfile}: no escaped r-packets, thus the filter keeps the file")
        return None

    size_in = packetsfile.stat().st_size
    removed = counts.packets_in - counts.packets_kept
    removed_fraction = 1 - counts.chars_kept / counts.chars_in
    print(f"{packetsfile}: the filter removes {removed} of {counts.packets_in} packets")
    print_detail(
        f"The removed packets are {removed_fraction * 100:.1f}% of the text, or about"
        f" {format_size(removed_fraction * size_in)} of {format_size(size_in)}"
    )
    if dry_run:
        return FilteredFileSizes(counts.packets_in, removed, size_in, (1 - removed_fraction) * size_in)

    remove_packets_cache(parquetcache)
    outpath = write_filtered_packets_file(packetsfile, modelfolder)
    remove_packets_cache(parquetcache)
    size_out = outpath.stat().st_size
    print_detail(f"Wrote {outpath}: {format_size(size_out)} ({size_out / size_in * 100:.1f}% of the input)")
    return FilteredFileSizes(counts.packets_in, removed, size_in, size_out)


def print_filter_summary(results: "Sequence[FilteredFileSizes]", nfiles: int, dry_run: bool) -> None:
    """Print the sums of the packet counts and of the sizes of the files that the filter changes."""
    if not results:
        print(f"The filter changes none of the {nfiles} packets files")
        return

    packets_total = sum(result.packets_in for result in results)
    packets_removed = sum(result.packets_removed for result in results)
    removes, changes, about = ("removes", "changes", "about ") if dry_run else ("removed", "changed", "")
    print(
        f"In {len(results)} of {nfiles} packets files, the filter {removes} {packets_removed} of"
        f" {packets_total} packets ({packets_removed / packets_total * 100:.1f}%). The size {changes} from"
        f" {format_size(sum(result.size_in for result in results))} to"
        f" {about}{format_size(sum(result.size_out for result in results))}."
    )


def filter_packets_of_models(modelfolders: "Sequence[Path]", dry_run: bool, force: bool) -> None:
    """Filter the packets files of each model, or only count their packets with dry_run.

    A model with a file that is not complete gets no change. The command then gives a failing exit status after it
    filters the other models, as gzip does, thus a script sees the problem.
    """
    packetsfiles_of_model = {modelfolder: get_packets_files(modelfolder) for modelfolder in modelfolders}
    packetsfiles = [path for packetsfiles in packetsfiles_of_model.values() for path in packetsfiles.values()]
    if not packetsfiles:
        print(f"No packets files in {', '.join(str(folder) for folder in modelfolders)}")
        return

    if not dry_run:
        confirm_overwrite(
            sorted({path.parent for path in packetsfiles}),
            sorted({without_compressed_extension(path).name for path in packetsfiles}),
            force=force,
        )

    results: list[FilteredFileSizes] = []
    skippedmodels: list[Path] = []
    for modelfolder, packetsfiles_of_rank in packetsfiles_of_model.items():
        countsofrank = count_packets_of_model(modelfolder, packetsfiles_of_rank)
        if countsofrank is None:
            skippedmodels.append(modelfolder)
            continue
        try:
            parquetcaches = get_rebuildable_packets_caches(modelfolder, packetsfiles_of_rank)
        except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
            print_warning(str(exc))
            skippedmodels.append(modelfolder)
            continue
        for rank, parquetcache in parquetcaches.items():
            result = filter_and_report_packets_file(
                packetsfiles_of_rank[rank], modelfolder, countsofrank[rank], dry_run, parquetcache
            )
            if result is not None:
                results.append(result)

    print_filter_summary(results, len(packetsfiles), dry_run)
    if skippedmodels:
        exit_with_error(
            f"The filter changed no file of {', '.join(str(folder) for folder in skippedmodels)}",
            "Check the text files and the caches before you run the command again",
        )


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_modelpath(
        parser, positional=True, multiplepaths=True, helptext="Paths of the ARTIS models (default: the working folder)"
    )
    parser.add_argument("-n", "--dry-run", action="store_true", help="Show what the filter removes, and change no file")
    addarg_force(parser)


def main(args: argparse.Namespace | None = None, argsraw: "Sequence[str] | None" = None, **kwargs: t.Any) -> None:
    """Remove each packet except the escaped r-packets from the packets files of a model."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)
    modelfolders = [get_model_folder(modelpath) for modelpath in normalize_path_list(args.modelpath)]
    filter_packets_of_models(modelfolders, dry_run=args.dry_run, force=args.force)
