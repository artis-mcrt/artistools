import shutil
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import polars as pl
import pytest

import artistools as at


@pytest.mark.parametrize("filename", ["model.txt", "abundances.txt", "linelist.out"])
def test_cache_delete_keeps_an_input_without_current_text(tmp_path: Path, filename: str) -> None:
    """Keep the only copy of an input table until the user gives --include-only-copies."""
    import os

    from artistools.cache import main as cachemain

    cachepath = tmp_path / f"{filename}.parquet"
    pl.DataFrame({"cell": [1]}).write_parquet(cachepath, metadata={"textsource_mtime": "10000"})
    cachemain(argsraw=["delete", "-f", str(tmp_path)])
    assert cachepath.is_file()

    textfile = tmp_path / f"{filename}.zst"
    textfile.write_bytes(b"some data")
    os.utime(textfile, (1000, 1000))
    cachemain(argsraw=["delete", "-f", str(tmp_path)])
    assert cachepath.is_file()
    os.utime(textfile, (9995, 9995))
    cachemain(argsraw=["delete", "-f", str(tmp_path)])
    assert cachepath.is_file()
    os.utime(textfile, (10000, 10000))
    cachemain(argsraw=["delete", "-f", str(tmp_path)])
    assert not cachepath.exists()


def test_cache_delete_keeps_a_model_with_a_shorter_text_file(tmp_path: Path) -> None:
    from artistools.cache import main as cachemain

    cachepath = tmp_path / "model.txt.parquet"
    pl.DataFrame({"cell": [1]}).write_parquet(
        cachepath, metadata={"textsource_size": "80", "textsource_compression": ""}
    )
    (tmp_path / "model.txt").write_text("10\n1.0\n", encoding="utf-8")
    cachemain(argsraw=["delete", "-f", str(tmp_path)])
    assert cachepath.is_file()


def test_cache_delete_refuses_a_remote_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the cache command protects the local folder when the model path names a remote file."""
    from artistools import cache
    from artistools.misc import modelpaths

    monkeypatch.chdir(tmp_path)
    with (
        mock.patch.object(modelpaths, "get_remote_path_kind", return_value=(False, True, False)),
        mock.patch.object(cache, "delete_caches") as delete,
    ):
        with pytest.raises(SystemExit) as error:
            cache.main(argsraw=["delete", "-f", "host:light_curve.out"])
        assert at.misc.get_model_folder("host:light_curve.out") == Path("host:~")
    assert error.value.code
    delete.assert_not_called()


def test_cache_delete_keeps_the_lock_files_and_other_parquet_files(tmp_path: Path) -> None:
    """Delete the caches and the leftover files of a stopped conversion, and keep each file that is not a cache.

    A deleted lock file can give the lock to two writers. A parquet file of a different name belongs to the user, also
    when it ends in .out.parquet. The reader of abundances.txt puts its cache beside the file that sn3d reads, which
    can be in artis/data/, and the command did not find that cache.
    """
    from artistools.cache import main as cachemain

    deleted = [
        "model.txt.parquet",
        "artis/data/abundances.txt.parquet",
        "linelist.out.parquet.tmp",
        "packets/packetsbatch00_0000_0003.out.parquet",
        "12411848.slurm/estimbatch00_0000_0003.out.parquet",
        "packets/.packetsbatch01_0004_0007.out.parquet.partialab12.partial",
        "12411848.slurm/.estimators_allranks.out.parquet.parts9x/ts00001_part00000.parquet",
    ]
    kept = [
        "packets/.packetsbatch00_0000_0003.out.parquet.replace-lock",
        "spectrum_data.parquet",
        "science.out.parquet",
        "analysis/.analysis.parts.backup/notes.txt",
        "model.txt",
    ]
    for name in [*deleted, *kept]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")

    cachemain(argsraw=["delete", "-f", str(tmp_path)])

    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*") if path.is_file()) == sorted(kept)


def test_cache_delete_keeps_the_files_of_a_conversion_that_runs(tmp_path: Path) -> None:
    """Keep the temporary file and the parts folder of a conversion that runs.

    The command took them as the leftover files of a conversion that stopped. The deletion then stopped the conversion.
    """
    from artistools.cache import get_cache_table
    from artistools.cache import main as cachemain
    from artistools.misc import temporary_parts_folder
    from artistools.misc import write_parquet_atomic

    cachepath = tmp_path / "linelist.out.parquet"
    tablekinds: list[list[str]] = []

    def delete_the_caches(dfbatch: pl.DataFrame) -> pl.DataFrame:
        tablekinds.append(get_cache_table(tmp_path)["kind"].to_list())
        cachemain(argsraw=["delete", "-f", str(tmp_path)])
        return dfbatch

    with temporary_parts_folder(cachepath) as partsfolder:
        (partsfolder / "ts00000.parquet").write_text("x")
        write_parquet_atomic(pl.LazyFrame({"a": [1, 2]}).map_batches(delete_the_caches), cachepath)
        assert (partsfolder / "ts00000.parquet").is_file()

    assert tablekinds == [["in progress", "in progress"]]
    assert pl.read_parquet(cachepath)["a"].to_list() == [1, 2]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["linelist.out.parquet"]


def test_find_cache_files_skips_a_subfolder_that_holds_a_different_model(tmp_path: Path) -> None:
    """Return the caches of the model alone, and not the caches of a model in a subfolder, e.g. lowres_test/.

    A subfolder with an input.txt holds a different model. The command `artistools cache delete` in the model folder
    must keep the caches of that model. find_cache_files still reads a data/ folder with an input.txt, because sn3d
    reads the input files of the model there.
    """
    from artistools.cache import find_cache_files

    owncaches = [
        "12411848.slurm/estimbatch00_0000_0003.out.parquet",
        "artis/data/abundances.txt.parquet",
        "data/model.txt.parquet",
        "linelist.out.parquet",
        "packets/packetsbatch00_0000_0003.out.parquet",
    ]
    ownleftovers = ["packets/.packetsbatch01_0004_0007.out.parquet.partialab12.partial"]
    nestedmodelfiles = ["lowres_test/model.txt.parquet", "lowres_test/.linelist.out.parquet.partialcd34.partial"]
    for name in [*owncaches, *ownleftovers, *nestedmodelfiles, "input.txt", "data/input.txt", "lowres_test/input.txt"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")

    caches, leftovers, _ = find_cache_files(tmp_path)

    assert sorted(str(path.relative_to(tmp_path)) for path in caches) == owncaches
    assert [str(path.relative_to(tmp_path)) for path in leftovers] == ownleftovers


def test_cache_delete_keeps_the_only_copy_of_the_packets(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Keep a packets cache whose text files are absent, because the cache is then the only copy of the packets.

    The reader takes such a cache, e.g. in an archived model folder. The command deleted such a cache with the other
    caches. The command then said that the next read converts the text files again.
    """
    from unittest import mock

    from artistools.cache import main as cachemain

    sourcemodel = at.get_path("testdata") / "test-classicmode_3d"
    shutil.copy(sourcemodel / "input.txt", tmp_path)
    (tmp_path / "packets").mkdir()
    for rank in (0, 1):
        shutil.copy(sourcemodel / "packets" / f"packets00_{rank:04d}.out.zst", tmp_path / "packets")

    with mock.patch("artistools.packets.core.RANKS_PER_BATCH", 1):
        _, caches = at.packets.get_packets_batch_parquet_paths(tmp_path)
        assert len(caches) == 2
        packetcount = at.packets.scan_packets(tmp_path)[1].select(pl.len()).collect().item()
        (tmp_path / "packets" / "packets00_0001.out.zst").unlink()

        cachemain(argsraw=["delete", "-f", str(tmp_path)])
        assert not caches[0].exists()
        assert caches[1].is_file()
        assert f"{caches[1]} is the only copy of its data, because the text files of rank 1" in capsys.readouterr().err
        assert at.packets.scan_packets(tmp_path)[1].select(pl.len()).collect().item() == packetcount

        cachemain(argsraw=["delete", "-f", "--include-only-copies", str(tmp_path)])
        assert not any((tmp_path / "packets").glob("packetsbatch*"))


def test_cache_delete_keeps_packets_after_a_cut(
    tmp_path: Path, write_packets_runfolder: Callable[[Path, str, float], None]
) -> None:
    from artistools.cache import main as cachemain

    write_packets_runfolder(tmp_path, "100.slurm", 1e40)
    _, (cachepath,) = at.packets.get_packets_batch_parquet_paths(tmp_path)
    textfile = tmp_path / "100.slurm" / "packets00_0001.out"
    textfile.write_bytes(textfile.read_bytes().splitlines(keepends=True)[0])
    cachemain(argsraw=["delete", "-f", str(tmp_path)])
    assert cachepath.is_file()


def test_cache_delete_keeps_a_packets_cache_of_a_run_whose_text_files_are_absent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], write_packets_runfolder: Callable[[Path, str, float], None]
) -> None:
    """Keep a packets cache with absent text files when a different job folder holds files of the same ranks.

    The check took the folder that the reader reads now. The files of the later run there are not the source of the
    cache, but the command deleted the cache as a copy of them. The packets of each run here have a different energy.
    """
    from artistools.cache import main as cachemain

    write_packets_runfolder(tmp_path, "100.slurm", 1e40)
    _, (cachepath,) = at.packets.get_packets_batch_parquet_paths(tmp_path)
    shutil.rmtree(tmp_path / "100.slurm")
    write_packets_runfolder(tmp_path, "200.slurm", 2e40)

    cachemain(argsraw=["delete", "-f", str(tmp_path)])

    assert pl.read_parquet(cachepath)["e_rf"].unique().to_list() == pytest.approx([1e40], rel=1e-6)
    assert "the text files of ranks 0-1 are absent from 100.slurm" in capsys.readouterr().err


def copy_model_with_estimator_caches(modelfolder: Path) -> list[Path]:
    """Copy a model with two job folders, convert its estimators, and return the cache of each job folder."""
    sourcemodel = at.get_path("testdata") / "test-classicmode_3d"
    for filename in ("input.txt", "model.txt", "modelgridrankassignments.out"):
        shutil.copy(sourcemodel / filename, modelfolder)
    # the copy leaves out the caches that earlier tests wrote
    for runfolder in ("job0", "job1"):
        shutil.copytree(
            sourcemodel / runfolder, modelfolder / runfolder, ignore=shutil.ignore_patterns(".*", "*.parquet*")
        )
    at.estimators.scan_estimators(modelfolder).collect()
    estimatorcaches = [modelfolder / runfolder / "estimators_allranks.out.parquet" for runfolder in ("job0", "job1")]
    assert all(cachepath.is_file() for cachepath in estimatorcaches)
    return estimatorcaches


def test_cache_delete_keeps_the_only_copy_of_the_estimators_and_the_nlte_populations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Keep a cache of a job folder whose text files are absent. The readers then take the cache as the only copy."""
    import os

    from artistools.cache import main as cachemain

    estimatorcaches = copy_model_with_estimator_caches(tmp_path)
    (tmp_path / "job0" / "estimators_0001.out.zst").unlink()
    # a file of all ranks that is older than the file of rank 0 is not the text that the reader takes
    (tmp_path / "job0" / "estimators_allranks.out").touch()
    os.utime(tmp_path / "job0" / "estimators_allranks.out", (1e9, 1e9))
    nltecache = tmp_path / "job1" / "nltepops_allranks.out.parquet"
    pl.DataFrame({"timestep": [0]}).write_parquet(nltecache)
    oldname = nltecache.with_suffix(".parquet.tmp")
    shutil.copy(nltecache, oldname)

    cachemain(argsraw=["delete", "-f", str(tmp_path)])

    assert estimatorcaches[0].is_file()
    assert not estimatorcaches[1].exists()
    assert nltecache.is_file()
    assert oldname.is_file()
    stderr = capsys.readouterr().err
    assert "the text files of rank 1 are absent from job0" in stderr
    assert "the text files of ranks 0-1 are absent from job1" in stderr
    assert at.estimators.scan_estimators(tmp_path).select(pl.len()).collect().item() > 0


def test_cache_delete_takes_the_ranks_of_an_estimator_cache_from_its_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Keep an estimator cache when the text file of one of its ranks is absent.

    A run can have more ranks than input.txt gives now. The command took the ranks of the model for each job folder.
    Thus it deleted the only copy of the estimators of a rank that only the earlier run had.
    """
    from artistools.cache import main as cachemain

    estimatorcaches = copy_model_with_estimator_caches(tmp_path)
    metadata = pl.read_parquet_metadata(estimatorcaches[0])
    assert metadata["rank_max"] == "1"
    dfestimators = pl.read_parquet(estimatorcaches[0])
    # write_parquet_atomic keeps a file that exists
    estimatorcaches[0].unlink()
    at.misc.write_parquet_atomic(
        dfestimators,
        estimatorcaches[0],
        metadata={key: value for key, value in metadata.items() if not key.startswith("ARROW")} | {"rank_max": "2"},
    )

    cachemain(argsraw=["delete", "-f", str(tmp_path)])

    assert estimatorcaches[0].is_file()
    assert not estimatorcaches[1].exists()
    assert "the text files of rank 2 are absent from job0" in capsys.readouterr().err


def test_cache_delete_keeps_a_packets_cache_whose_text_files_it_cannot_identify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], write_packets_runfolder: Callable[[Path, str, float], None]
) -> None:
    """Keep a packets cache with no record when a later run holds text files of the same ranks.

    A cache of an earlier artistools version has no record of its text files. The command took the text files of a
    different run as a copy of such a cache. It also deleted a cache that the user cannot read. A cache with no record
    whose text files have the time of its stamp is a copy of these files, thus the command deletes it.
    """
    import os

    from artistools.cache import main as cachemain

    def remove_record(cachepath: Path) -> None:
        dfpackets = pl.read_parquet(cachepath)
        metadata = {
            key: value
            for key, value in pl.read_parquet_metadata(cachepath).items()
            if not key.startswith("ARROW") and key != "textsource_states"
        }
        # write_parquet_atomic keeps a file that exists
        cachepath.unlink()
        at.misc.write_parquet_atomic(dfpackets, cachepath, metadata=metadata)

    currentmodel, othermodel, unreadablemodel = (tmp_path / name for name in ("current", "other", "unreadable"))
    cachepaths: list[Path] = []
    for modelfolder in (currentmodel, othermodel, unreadablemodel):
        modelfolder.mkdir()
        write_packets_runfolder(modelfolder, "100.slurm", 1e40)
        cachepaths.append(at.packets.get_packets_batch_parquet_paths(modelfolder)[1][0])
    for cachepath in cachepaths[:2]:
        remove_record(cachepath)
    shutil.rmtree(othermodel / "100.slurm")
    write_packets_runfolder(othermodel, "200.slurm", 2e40)
    for textfile in (othermodel / "200.slurm").iterdir():
        latertime = textfile.stat().st_mtime + 3600
        os.utime(textfile, (latertime, latertime))
    shutil.rmtree(unreadablemodel / "100.slurm")
    cachepaths[2].chmod(0)
    capsys.readouterr()

    try:
        if os.access(cachepaths[2], os.R_OK):
            pytest.skip("the user can read a file with no read permission, e.g. root")
        for modelfolder in (currentmodel, othermodel, unreadablemodel):
            cachemain(argsraw=["delete", "-f", str(modelfolder)])
    finally:
        cachepaths[2].chmod(0o600)

    assert [cachepath.exists() for cachepath in cachepaths] == [False, True, True]
    stderr = capsys.readouterr().err
    assert "The text files in 200.slurm do not have the time of the stamp of the cache" in stderr
    assert "the user cannot read it" in stderr


def test_cache_delete_keeps_a_cache_after_an_error_that_is_not_damage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], write_packets_runfolder: Callable[[Path, str, float], None]
) -> None:
    """Keep an only copy when a read fails, and pass a folder that the user cannot read.

    The command took a timeout of the metadata read as a damaged cache, and it deleted the only copy. An input.txt
    with too few lines stopped the command with a traceback. So did a subfolder that the user cannot read.
    """
    import errno
    from unittest import mock

    from artistools.cache import main as cachemain

    timeoutmodel, shortinputmodel = tmp_path / "timeout", tmp_path / "shortinput"
    timeoutmodel.mkdir()
    write_packets_runfolder(timeoutmodel, "100.slurm", 1e40)
    _, (timeoutcache,) = at.packets.get_packets_batch_parquet_paths(timeoutmodel)
    shutil.rmtree(timeoutmodel / "100.slurm")
    # a read keeps the number of ranks in memory, thus the model with the short input.txt gets a copy of the cache
    shortinputcache = shortinputmodel / "packets" / timeoutcache.name
    shortinputcache.parent.mkdir(parents=True)
    shutil.copy(timeoutcache, shortinputcache)
    inputlines = (timeoutmodel / "input.txt").read_text(encoding="utf-8").splitlines()
    (shortinputmodel / "input.txt").write_text("\n".join(inputlines[:10]) + "\n", encoding="utf-8")
    cachepaths = [timeoutcache, shortinputcache]
    (timeoutmodel / "private").mkdir()
    (timeoutmodel / "private").chmod(0)
    capsys.readouterr()

    read_parquet_metadata = pl.read_parquet_metadata

    def read_metadata_with_timeout(source: Path) -> dict[str, str]:
        if Path(source) == cachepaths[0]:
            raise TimeoutError(errno.ETIMEDOUT, "Operation timed out")
        return read_parquet_metadata(source)

    try:
        with mock.patch.object(pl, "read_parquet_metadata", side_effect=read_metadata_with_timeout):
            cachemain(argsraw=["delete", "-f", str(timeoutmodel)])
    finally:
        # pytest must delete the folder after the test
        (timeoutmodel / "private").chmod(0o700)
    cachemain(argsraw=["delete", "-f", str(shortinputmodel)])

    assert all(cachepath.is_file() for cachepath in cachepaths)
    stderr = capsys.readouterr().err
    assert "artistools cannot read it. TimeoutError" in stderr
    assert "artistools cannot identify its text files. IndexError" in stderr


def test_cache_delete_leaves_no_path_of_a_deleted_cache_in_memory(
    tmp_path: Path, write_packets_runfolder: Callable[[Path, str, float], None]
) -> None:
    """Give a cache that exists after cache delete deletes a cache that a read in the same process wrote.

    The key of the result in memory held the state before the conversion. A deletion of the new cache gave that key
    again, thus the next read gave the path of the deleted cache.
    """
    from artistools.cache import main as cachemain

    write_packets_runfolder(tmp_path, "100.slurm", 1e40)
    at.packets.get_packets_batch_parquet_paths(tmp_path)
    shutil.rmtree(tmp_path / "100.slurm")
    write_packets_runfolder(tmp_path, "200.slurm", 2e40)
    _, (latercache,) = at.packets.get_packets_batch_parquet_paths(tmp_path)
    assert latercache.parent.name == "200.slurm"

    cachemain(argsraw=["delete", "-f", str(tmp_path)])
    assert not latercache.exists()

    _, cachepaths = at.packets.get_packets_batch_parquet_paths(tmp_path)
    assert all(cachepath.is_file() for cachepath in cachepaths)


def test_cache_delete_keeps_a_cache_with_older_text_or_with_a_link_to_an_absent_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Keep a cache that its text files cannot make again.

    The readers keep a cache when the text is older than the text of the cache, because older text holds fewer
    timesteps. A link to an absent file is not a text file. The command counted the names of the files, thus it
    deleted the cache in each of these cases.
    """
    import os

    from artistools.cache import main as cachemain
    from artistools.misc.modelinfo import RANK_CACHE_VERSION

    estimatorcaches = copy_model_with_estimator_caches(tmp_path)
    nltecaches = [tmp_path / runfolder / "nltepops_allranks.out.parquet" for runfolder in ("job0", "job1")]
    olderfiles = list((tmp_path / "job0").glob("estimators_????.out*"))
    for rank in (0, 1):
        olderfiles.append(tmp_path / "job0" / f"nlte_{rank:04d}.out")
        olderfiles[-1].touch()
        (tmp_path / "job1" / f"nlte_{rank:04d}.out").symlink_to(tmp_path / "absent")
    (tmp_path / "job1" / "estimators_0001.out.zst").unlink()
    (tmp_path / "job1" / "estimators_0001.out.zst").symlink_to(tmp_path / "absent")
    # an earlier artistools version wrote a cache of each batch. An older file of all ranks cannot make it again
    (tmp_path / "job1" / "estimators_allranks.out").touch()
    os.utime(tmp_path / "job1" / "estimators_allranks.out", (1e9, 1e9))
    batchcache = tmp_path / "job1" / "estimbatch00_0000_0001.out.parquet"
    pl.DataFrame({"timestep": [0]}).write_parquet(batchcache)
    for nltecache in nltecaches:
        at.misc.write_parquet_atomic(
            pl.DataFrame({"timestep": [0]}),
            nltecache,
            metadata={
                "cacheversion": str(RANK_CACHE_VERSION),
                "textsource_mtime": str(nltecache.parent.stat().st_mtime),
            },
        )
    for olderfile in olderfiles:
        oldertime = olderfile.stat().st_mtime - 3600
        os.utime(olderfile, (oldertime, oldertime))

    cachemain(argsraw=["delete", "-f", str(tmp_path)])

    assert all(cachepath.is_file() for cachepath in (*estimatorcaches, *nltecaches, batchcache))
    stderr = capsys.readouterr().err
    assert stderr.count("its text files are older than the text of the cache") == 2
    assert "the text files of rank 1 are absent from job1" in stderr
    assert "the text files of ranks 0-1 are absent from job1" in stderr


def test_cache_make_reads_the_input_files_that_the_readers_take(tmp_path: Path) -> None:
    """The readers take a model.txt in data/ and an abundances.txt that sn3d reads, e.g. in artis/data/.

    The cache command searched the model folder alone, thus it made no cache for such a model.
    """
    from unittest import mock

    from artistools.cache import make_inputmodel_caches

    (tmp_path / "input.txt").write_text("", encoding="utf-8")
    for filename, folder in (("model.txt", "data"), ("abundances.txt", "artis/data")):
        (tmp_path / folder).mkdir(parents=True)
        shutil.copy2(at.get_path("testdata") / "test-classicmode_1d" / filename, tmp_path / folder / filename)
    with mock.patch("artistools.cache.scan_initelemabundances") as mockscan:
        assert make_inputmodel_caches(tmp_path) is not None
    mockscan.assert_called_once()


def test_cache_make_gives_an_error_row_for_a_damaged_compressed_file(tmp_path: Path) -> None:
    """A damaged .xz file must give the status "error" for its kind of data, and the other kinds must still convert.

    lzma raises LZMAError for damaged data, which is not an OSError. The command then stopped with a traceback.
    """
    import lzma

    from artistools.cache import make_caches

    (tmp_path / "input.txt").write_text("", encoding="utf-8")
    compressed = bytearray(lzma.compress(b"".join(f"{cell} 1.0 2.0 3.0 4.0\n".encode() for cell in range(1000))))
    compressed[len(compressed) // 2] ^= 0xFF
    (tmp_path / "model.txt.xz").write_bytes(bytes(compressed))

    dfresults = make_caches(tmp_path)
    assert dfresults.filter(pl.col("data") == "input model")["status"].item() == "error"
    assert dfresults.filter(pl.col("data") == "line list")["status"].item() == "no data"


def test_cache_make_gives_no_data_for_virtual_packets_without_their_files(tmp_path: Path) -> None:
    """Give no data, and not an error, for a model that has vpkt.txt but no virtual packet files.

    sn3d writes the virtual packet files only with VPKT_WRITE_CONTRIBS, thus vspecpolmodel has vpkt.txt and none of
    these files. vpktcontrib has the files, thus it gets its cache.
    """
    from artistools.cache import make_caches

    vspecpolmodel = tmp_path / "vspecpolmodel"
    shutil.copytree(at.get_path("testdata") / "vspecpolmodel", vspecpolmodel)
    assert (vspecpolmodel / "vpkt.txt").is_file()
    dfresults = make_caches(vspecpolmodel)
    assert dfresults.filter(pl.col("data") == "virtual packets").row(0) == (
        "virtual packets",
        "no data",
        "the model holds no virtual packet files",
    )
    assert "error" not in dfresults["status"].to_list()

    # the copy leaves out the caches that earlier tests wrote
    vpktmodel = tmp_path / "vpktcontrib"
    shutil.copytree(at.get_path("testdata") / "vpktcontrib", vpktmodel, ignore=shutil.ignore_patterns("vpackets"))
    dfresults = make_caches(vpktmodel)
    assert dfresults.filter(pl.col("data") == "virtual packets").row(0) == (
        "virtual packets",
        "ok",
        "1 caches of the packets of 2 ranks",
    )


def test_cache_make_gives_an_error_for_incomplete_or_remote_packet_files(tmp_path: Path) -> None:
    """Give an error, and not "no data", when the file of the first rank is missing or the model is remote.

    The other files of the model show that it has data. A remote model needs a run of the command on its host.
    """
    from artistools.cache import make_caches
    from artistools.cache import make_packet_caches

    vpktmodel = tmp_path / "vpktcontrib"
    shutil.copytree(at.get_path("testdata") / "vpktcontrib", vpktmodel, ignore=shutil.ignore_patterns("vpackets"))
    (vpktmodel / "vpackets_0000.out.zst").unlink()
    dfresults = make_caches(vpktmodel)
    assert dfresults.filter(pl.col("data") == "virtual packets")["status"].item() == "error"

    with pytest.raises(ValueError, match="on a different host"):
        make_packet_caches(Path("modelhost:/models/kilonova"), virtual=True)
