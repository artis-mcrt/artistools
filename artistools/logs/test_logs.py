import io
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import matplotlib.axes as mplax
import numpy as np
import polars as pl
import polars.testing as pltest
import pytest

import artistools as at

modelpath = at.get_path("testdata") / "testmodel"
modelpath_classic_3d = at.get_path("testdata") / "test-classicmode_3d"


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
@pytest.mark.benchmark
def test_logfiles(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """Log file timings are parsed for every stage and rank, and plotted one page per timestep."""
    logfilepaths = at.logs.get_logfiles(Path(modelpath_classic_3d), None)
    # compressed log files must be read too, not skipped
    assert sorted(path.name for path in logfilepaths) == [
        "output_0-0.txt",
        "output_0-0.txt",
        "output_1-0.txt.zst",
        "output_1-0.txt.zst",
    ]

    timetaken = at.logs.core.read_time_taken(logfilepaths)
    assert set(timetaken) == {"update_grid", "update_packets", "communicate_estimators"}
    for stage, bytimestep in timetaken.items():
        assert len(bytimestep) == 30, f"expected 30 timesteps of {stage} timings"
        for byrank in bytimestep.values():
            assert set(byrank) == {0, 1}, f"expected both mpi ranks for {stage}"
    assert timetaken["update_grid"][0] == {0: 2, 1: 2}
    assert timetaken["update_packets"][0] == {0: 1, 1: 1}
    assert timetaken["communicate_estimators"][2] == {0: 1, 1: 1}

    at.logs.plotlogfiles.main(argsraw=[], modelpath=[modelpath_classic_3d], outputfile=tmp_path / "logfiles.pdf")

    # one line per stage on each of the 30 per-timestep pages
    assert len(mockplot.call_args_list) == 3 * 30


def test_logfiles_read_the_old_and_the_current_log_format(tmp_path: Path) -> None:
    """The timings of the current ARTIS log lines and of the old log lines must both be read.

    The patterns held the Unix time and the whole seconds of the old lines. The current lines hold no Unix time,
    the grid line says "on all processes", and the seconds have decimals. Thus the command found no timing data.
    """
    (tmp_path / "output_0-0.txt").write_text(
        "2026-10-04T12:00:00Z timestep 3: time after update grid on all processes"
        " (rank 0 took 1.2s, waited 0.3s, total 1.5s)\n"
        "2026-10-04T12:00:05Z timestep 3: time after update packets for all processes"
        " (rank 0 took 3.5s, waited 0.1s, total 3.6s)\n"
        "2026-10-04T12:00:06Z timestep 3: time after estimators have been communicated (took 0.4 seconds)\n"
        "2023-11-14T15:01:59Z timestep 2: time after update grid for all processes 1699974119"
        " (rank 0 took 2s, waited 0s, total 2s)\n"
        "2023-11-14T15:02:09Z timestep 2: time after update packets for all processes 1699974129"
        " (rank 0 took 7s, waited 0s, total 7s)\n"
        "2023-11-14T15:02:10Z timestep 2: time after estimators have been communicated 1699974130 (took 1 seconds)\n",
        encoding="utf-8",
    )

    timetaken = at.logs.core.read_time_taken([tmp_path / "output_0-0.txt"])

    assert timetaken["update_grid"] == {3: {0: pytest.approx(1.2)}, 2: {0: pytest.approx(2.0)}}
    assert timetaken["update_packets"] == {3: {0: pytest.approx(3.5)}, 2: {0: pytest.approx(7.0)}}
    assert timetaken["communicate_estimators"] == {3: {0: pytest.approx(0.4)}, 2: {0: pytest.approx(1.0)}}


def test_corehours_counts_the_link_to_a_log_one_time(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The model folder holds a link to the rank-0 log of the last run, and the sum counts that run one time.

    The second run stopped early and has no last line with its core hours, thus its value is an estimate from the
    timestamps: 1 hour * 4 processes * 1 thread.
    """
    import json

    import artistools.__main__

    modelfolder = tmp_path / "model"
    nprocsline = "Simulation propagates 100 packets on this rank (total 400 with nprocs 4)"
    logtext_of_runfolder = {
        "job_from_ts0000": (
            f"2026-10-15T09:00:00Z sn3d launched\n2026-10-15T09:00:00Z {nprocsline}\n"
            "2026-10-15T11:00:00Z sn3d finished (job: pktprop ts 0 to ts 9 grid-preprop, 2.000 wallclock hours"
            " * 4 processes * 1 threads = 8.000 core hours)\n"
        ),
        "job_from_ts0010": (
            f"2026-10-15T12:00:00Z sn3d launched\n2026-10-15T12:00:00Z {nprocsline}\n"
            "2026-10-15T12:30:00Z timestep 10: start update_packets\n"
            "2026-10-15T13:00:00Z timestep 10: time after update grid on all processes\n"
        ),
    }
    for runfolder, logtext in logtext_of_runfolder.items():
        (modelfolder / runfolder).mkdir(parents=True)
        (modelfolder / runfolder / "output_0-0.txt").write_text(logtext, encoding="utf-8")
    (modelfolder / "output_0-0.txt").symlink_to(Path("job_from_ts0010", "output_0-0.txt"))

    artistools.__main__.main(argsraw=["corehours", str(modelfolder), "--json"])
    corehours = json.loads(capsys.readouterr().out)
    assert [job["duplicate"] for job in corehours["jobs"]] == [False, False, True]
    assert [job["estimate"] for job in corehours["jobs"]] == [False, True, False]
    # the JSON gives the inputs of the estimate
    assert np.isclose(corehours["jobs"][1]["wallclock_hours"], 1.0)
    assert corehours["jobs"][1]["tasks"] == 4
    assert np.isclose(corehours["total_core_hours"], 12.0)
    assert np.isclose(corehours["wallclock_hours"], 3.0)
    assert corehours["tasks"] == 4
    assert corehours["timestep_ranges"] == [[0, 9], [10, 10]]

    artistools.__main__.main(argsraw=["corehours", str(modelfolder)])
    table = capsys.readouterr().out
    assert "ignored duplicate log" in table
    assert "warning: sn3d did not finish. Estimated: (job: pktprop ts 10 to ts 10 grid-preprop" in table
    assert "CPU time:             12.000  core-h" in table

    # a damaged log gives no core hours and no task count, thus the sum is not complete and the tasks are not known.
    # The job folder comes before the target of the link, thus the search for the copy also reads the damaged log
    (modelfolder / "job_from_ts0005").mkdir()
    (modelfolder / "job_from_ts0005" / "output_0-0.txt.gz").write_bytes(b"not gzip data")
    # a job folder with no rank-0 log and a last line with no number also give a run with no core hours
    (modelfolder / "job_from_ts0030").mkdir()
    (modelfolder / "job_from_ts0030" / "output_1-0.txt").write_text(
        logtext_of_runfolder["job_from_ts0000"], encoding="utf-8"
    )
    (modelfolder / "job_from_ts0040").mkdir()
    (modelfolder / "job_from_ts0040" / "output_0-0.txt").write_text("sn3d finished = core hours\n", encoding="utf-8")
    (modelfolder / "light_curve.out").write_text("", encoding="utf-8")
    artistools.__main__.main(argsraw=["corehours", str(modelfolder / "light_curve.out"), "--json"])
    captured = capsys.readouterr()
    corehours = json.loads(captured.out)
    assert "output_0-0.txt.gz is unreadable" in captured.err
    assert "job_from_ts0030 has the logs of other ranks and no rank-0 log" in captured.err
    assert "job_from_ts0040/output_0-0.txt has a line with values that the command cannot read" in captured.err
    assert [job["core_hours"] is None for job in corehours["jobs"]] == [False, True, False, True, True, True]
    assert corehours["total_core_hours"] is None
    assert corehours["tasks"] is None

    artistools.__main__.main(argsraw=["corehours", str(modelfolder)])
    table = capsys.readouterr().out
    assert "warning: The log is missing, empty, or unreadable." in table
    assert "warning: Some logs give no core hours. The CPU time omits their runs." in table
    assert "Tasks:" not in table


def test_corehours_reads_the_last_line_of_an_artis_before_2024() -> None:
    """The last line of an ARTIS before v2024.04.26 gives the wallclock hours and the MPI processes as CPUs.

    The command read only the CPU hours from that line, thus a log with no nprocs line gave no wallclock hours and no
    tasks.
    """
    from artistools.logs.corehours import get_run_core_hours

    run = get_run_core_hours([
        "Initialising...\n",
        "sn3d finished at 1700000000 (this job wallclock hours 45.90 * 960 CPUs = 44064.0 CPU hours)\n",
    ])
    assert np.isclose(run.core_hours or 0.0, 44064.0)
    assert np.isclose(run.wallclock_hours or 0.0, 45.9)
    assert run.ntasks == 960


def test_corehours_ignores_a_link_with_no_target(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A script compressed the rank-0 log, thus the link of sn3d in the model folder has no target.

    The command took the model folder as the job folder of another run with no rank-0 log, thus the totals of the
    JSON became null.
    """
    import gzip
    import json

    import artistools.__main__

    modelfolder = tmp_path / "model"
    (modelfolder / "job_from_ts0000").mkdir(parents=True)
    (modelfolder / "job_from_ts0000" / "output_0-0.txt.gz").write_bytes(
        gzip.compress(
            b"2026-10-15T09:00:00Z sn3d launched\n"
            b"2026-10-15T09:00:00Z Simulation propagates 100 packets on this rank (total 400 with nprocs 4)\n"
            b"2026-10-15T11:00:00Z sn3d finished (job: pktprop ts 0 to ts 9 grid-preprop, 2.000 wallclock hours"
            b" * 4 processes * 1 threads = 8.000 core hours)\n"
        )
    )
    (modelfolder / "output_0-0.txt").symlink_to(Path("job_from_ts0000", "output_0-0.txt"))

    artistools.__main__.main(argsraw=["corehours", str(modelfolder), "--json"])
    captured = capsys.readouterr()
    corehours = json.loads(captured.out)
    assert "no rank-0 log" not in captured.err
    assert len(corehours["jobs"]) == 1
    assert np.isclose(corehours["total_core_hours"], 8.0)
    assert corehours["tasks"] == 4


def test_logsummary_reads_a_run_that_stopped_before_its_estimators(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], read_data_file: Callable[[Path | io.StringIO], pl.DataFrame]
) -> None:
    """A run that stops early writes a log and no estimator file, and its log holds the error that stopped it."""
    import artistools.__main__

    modelfolder = tmp_path / "model"
    (modelfolder / "12411848.slurm").mkdir(parents=True)
    shutil.copy(modelpath / "input.txt", modelfolder / "input.txt")
    (modelfolder / "12411848.slurm" / "output_0-0.txt").write_text(
        "timestep 0: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n[error] cell 3 has no matter\n",
        encoding="utf-8",
    )

    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "--quiet"])
    dfsummary = read_data_file(io.StringIO(capsys.readouterr().out))
    assert dfsummary["level"].to_list() == ["error"]
    assert dfsummary["first_timestep"].item() == 0

    # sn3d makes a link in the model folder to the rank-0 log of the last run. A model folder whose only log is this
    # link is not a job folder
    (modelfolder / "output_0-0.txt").symlink_to(Path("12411848.slurm", "output_0-0.txt"))
    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "-ranks", "0-1", "--quiet"])
    assert f"{modelfolder} has no log" not in capsys.readouterr().err
    # a local run writes its logs into the model folder. The folder had no estimator file, and the command then gave
    # no warning for the logs of the ranks 2 and 3 that are missing
    (modelfolder / "output_0-0.txt").unlink()
    for rank in (0, 1):
        (modelfolder / f"output_{rank}-0.txt").write_text("[error] cell 4 has no matter\n", encoding="utf-8")
    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "-ranks", "0-3", "--quiet"])
    assert f"{modelfolder} has no log of the ranks 2-3" in capsys.readouterr().err


def test_logsummary_all_ranks_reads_the_ranks_of_each_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], read_data_file: Callable[[Path | io.StringIO], pl.DataFrame]
) -> None:
    """A restart can use fewer ranks, and -ranks all read only the ranks of input.txt, which left out an error."""
    import artistools.__main__

    modelfolder = tmp_path / "model"
    modelfolder.mkdir()
    shutil.copy(modelpath / "input.txt", modelfolder / "input.txt")
    for runfolder, rank, text in [
        ("100.slurm", 7, "[error] cell 3 has no matter\n"),
        ("200.slurm", 0, "[warning] cell 4 is cold\n"),
    ]:
        (modelfolder / runfolder).mkdir()
        (modelfolder / runfolder / f"output_{rank}-0.txt").write_text(
            f"timestep 0: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n{text}", encoding="utf-8"
        )

    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "-ranks", "all", "--quiet"])
    dfsummary = read_data_file(io.StringIO(capsys.readouterr().out))
    assert sorted(dfsummary["level"].to_list()) == ["error", "warning"]


def test_logsummary_reads_the_logs_in_the_archive(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    read_data_file: Callable[[Path | io.StringIO], pl.DataFrame],
    write_log_archive: Callable[[Path, dict[str, str]], None],
) -> None:
    """A finished model keeps most of its logs only in logfiles.tar.zst, and the command read only the rank-0 logs.

    tar_rm_logs.sh of ARTIS archives each log of a job folder, and then it removes each log except the rank-0 log. Thus
    the rank-0 log is also in the archive, and it must count one time. A copy of a model can leave out a job folder,
    and the archive then holds the only logs of that run.
    """
    import artistools.__main__

    logtext = "timestep 0: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n[warning] cell 5 is cold\n"
    modelfolder = tmp_path / "model"
    (modelfolder / "job_from_ts0000").mkdir(parents=True)
    shutil.copy(modelpath / "input.txt", modelfolder / "input.txt")
    (modelfolder / "job_from_ts0000" / "output_0-0.txt").write_text(logtext, encoding="utf-8")
    archivedlogtexts = {
        "job_from_ts0000/output_0-0.txt": logtext,
        "job_from_ts0000/output_1-0.txt.zst": logtext,
        "job_from_ts0000/output_2-0.txt": logtext,
    }
    write_log_archive(modelfolder / "logfiles.tar.zst", archivedlogtexts)

    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "--quiet"])
    dfsummary = read_data_file(io.StringIO(capsys.readouterr().out))
    assert dfsummary.select("count", "ranks", "cells").rows() == [(3, 3, 1)]

    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "-ranks", "1-3", "--quiet"])
    captured = capsys.readouterr()
    assert read_data_file(io.StringIO(captured.out)).select("count", "ranks").rows() == [(2, 2)]
    # the archive holds the logs of the ranks 1 and 2, thus the warning names rank 3 alone
    assert "job_from_ts0000 has no log of the ranks 3," in captured.err

    # the folder job_from_ts0010 is not on disk, and the command left out its logs with no warning. "cp model/*"
    # leaves out the job folders, and it copies the target of the link to the rank-0 log, which then counted two times
    logtext10 = logtext.replace("cell 5", "cell 6")
    archivedlogtexts |= {"job_from_ts0010/output_0-0.txt": logtext10, "job_from_ts0010/output_1-0.txt.zst": logtext10}
    (modelfolder / "output_0-0.txt").write_text(logtext10, encoding="utf-8")
    # the archive can hold a log of a folder that is not a job folder of the model, e.g. backup/100.slurm. The
    # command read such a log, and also the log files of that folder
    errortext = "[error] cell 3 has no matter\n"
    for foldername in ("../outside", "backup/100.slurm"):
        archivedlogtexts[f"{foldername}/output_1-0.txt"] = errortext
        (modelfolder / foldername).mkdir(parents=True)
        (modelfolder / foldername / "output_1-0.txt").write_text(errortext, encoding="utf-8")
    write_log_archive(modelfolder / "logfiles.tar.zst", archivedlogtexts)
    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "--quiet"])
    dfsummary = read_data_file(io.StringIO(capsys.readouterr().out))
    assert dfsummary.select("level", "count", "ranks", "cells").rows() == [("warning", 5, 3, 2)]

    # job_from_ts0000 holds its rank-0 log as a file, and --ranks 0 then left out the archive and job_from_ts0010
    (modelfolder / "output_0-0.txt").unlink()
    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "-ranks", "0", "--quiet"])
    dfsummary = read_data_file(io.StringIO(capsys.readouterr().out))
    assert dfsummary.select("count", "ranks", "cells").rows() == [(2, 1, 2)]


def test_logsummary_gives_a_warning_for_the_logs_of_the_other_threads(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    read_data_file: Callable[[Path | io.StringIO], pl.DataFrame],
    write_log_archive: Callable[[Path, dict[str, str]], None],
) -> None:
    """An ARTIS build with OpenMP writes one log for each thread, and the command reads only the log of thread 0.

    The command left out the messages of the other threads with no warning. A thread log must not replace the log of
    thread 0 of its rank, and one warning must name the thread logs of the job folders and of the archive.
    """
    import artistools.__main__

    logtext = "timestep 0: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n[warning] cell 5 is cold\n"
    threadlogtext = "[error] cell 3 has no matter\n"
    modelfolder = tmp_path / "model"
    (modelfolder / "job_from_ts0000").mkdir(parents=True)
    shutil.copy(modelpath / "input.txt", modelfolder / "input.txt")
    (modelfolder / "job_from_ts0000" / "output_0-0.txt").write_text(logtext, encoding="utf-8")
    (modelfolder / "job_from_ts0000" / "output_0-1.txt").write_text(threadlogtext, encoding="utf-8")
    archivedlogtexts = {
        "job_from_ts0000/output_1-1.txt.zst": threadlogtext,
        "job_from_ts0000/output_1-0.txt": logtext,
        "job_from_ts0000/output_1-10.txt": threadlogtext,
        # the folder backup/100.slurm is not a job folder of the model, thus its thread log gives no warning
        "backup/100.slurm/output_0-1.txt": threadlogtext,
    }
    write_log_archive(modelfolder / "logfiles.tar.zst", archivedlogtexts)

    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "--quiet"])
    captured = capsys.readouterr()
    dfsummary = read_data_file(io.StringIO(captured.out))
    assert dfsummary.select("level", "count", "ranks").rows() == [("warning", 2, 2)]
    assert captured.err.count("logs of OpenMP threads above 0") == 1
    assert "(number of logs: 3, e.g. job_from_ts0000/output_0-1.txt)" in captured.err.replace("\n", " ")


def test_logsummary_gives_a_warning_for_a_damaged_log_or_archive(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    read_data_file: Callable[[Path | io.StringIO], pl.DataFrame],
    write_log_archive: Callable[[Path, dict[str, str]], None],
) -> None:
    """A cut log or a cut logfiles.tar.zst stopped the summary of all the other logs, and the error named no file.

    A partial copy can cut a file.
    """
    import artistools.__main__

    logtext = "timestep 0: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n[warning] cell 5 is cold\n"
    modelfolder = tmp_path / "model"
    (modelfolder / "job_from_ts0000").mkdir(parents=True)
    shutil.copy(modelpath / "input.txt", modelfolder / "input.txt")
    (modelfolder / "job_from_ts0000" / "output_0-0.txt").write_text(logtext, encoding="utf-8")
    # a block of a reserved type after the header of gzip gives zlib.error, which is not an OSError
    (modelfolder / "job_from_ts0000" / "output_1-0.txt.gz").write_bytes(
        b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03\x06" + bytes(16)
    )
    # the count of the ranks of the default reads the rank-0 log, and a damaged rank-0 log stopped the command there
    (modelfolder / "job_from_ts0010").mkdir()
    (modelfolder / "job_from_ts0010" / "output_0-0.txt.gz").write_bytes(b"not gzip data")
    archivepath = modelfolder / "logfiles.tar.zst"
    write_log_archive(archivepath, {"job_from_ts0000/output_2-0.txt": logtext * 1000})
    archivepath.write_bytes(archivepath.read_bytes()[: archivepath.stat().st_size // 2])

    for selection in ((), ("-ranks", "0")):
        artistools.__main__.main(argsraw=["logsummary", str(modelfolder), *selection, "--quiet"])
        captured = capsys.readouterr()
        assert read_data_file(io.StringIO(captured.out))["count"].to_list() == [1]
        assert f"{archivepath} is unreadable" in captured.err
        assert ("output_1-0.txt.gz is unreadable" in captured.err) == (not selection)
        assert "job_from_ts0010/output_0-0.txt.gz is unreadable" in captured.err

    # tarfile ends the list of an archive with no error at a damaged header and at the end of a cut archive. The
    # summary then counted the logs before that point, and it left out the later logs with no warning
    write_log_archive(archivepath, {f"job_from_ts0000/output_{rank}-0.txt": logtext for rank in (2, 3)})
    with at.zopen(archivepath, mode="rb") as farchive:
        tarbytes = farchive.read()
    # each log takes one block of 512 bytes for its header and one block for its text
    for damagedtarbytes in (tarbytes[:1024], tarbytes[:1024] + b"X" + tarbytes[1025:]):
        with at.misc.get_decompress_open(".zst")(archivepath, "wb") as farchive:
            farchive.write(damagedtarbytes)
        artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "--quiet"])
        captured = capsys.readouterr()
        assert read_data_file(io.StringIO(captured.out))["count"].to_list() == [1]
        assert f"{archivepath} is unreadable" in captured.err


def test_logsummary_compares_the_logs_with_the_rank_count_of_the_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    read_data_file: Callable[[Path | io.StringIO], pl.DataFrame],
    write_log_archive: Callable[[Path, dict[str, str]], None],
) -> None:
    """A folder kept the logs of the higher ranks of an earlier run, and the summary counted their messages.

    Before 2026-09, sn3d removed only the log of each rank that ran. Each run writes the rank-0 log again, thus that
    log gives the number of ranks of the current run. A folder can also lack the log of a rank of the run, and the
    default then gave no warning.
    """
    import artistools.__main__

    modelfolder = tmp_path / "model"
    (modelfolder / "job_from_ts0000").mkdir(parents=True)
    shutil.copy(modelpath / "input.txt", modelfolder / "input.txt")
    header = "timestep 0: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n"
    # the current run has 2 ranks, and the logs of the ranks 2 and 3 come from an earlier run with 4 ranks
    for rank, rankcount, message in [
        (0, 2, "[warning] cell 5 is cold"),
        (1, 2, "[warning] cell 5 is cold"),
        (2, 4, "[error] cell 3 has no matter"),
        (3, 4, "[error] cell 3 has no matter"),
    ]:
        (modelfolder / "job_from_ts0000" / f"output_{rank}-0.txt").write_text(
            f"  rank {rank} of [0..{rankcount - 1}] in MPI_COMM_WORLD\n{header}{message}\n", encoding="utf-8"
        )

    for selection in ((), ("-ranks", "0-3")):
        artistools.__main__.main(argsraw=["logsummary", str(modelfolder), *selection, "--quiet"])
        captured = capsys.readouterr()
        assert read_data_file(io.StringIO(captured.out)).select("level", "count", "ranks").rows() == [("warning", 2, 2)]
        assert "job_from_ts0000 has logs of the ranks 2-3, but its rank-0 log gives 2 ranks" in captured.err

    # a copy of the model left out job_from_ts0010, and its stale logs in the archive then counted
    write_log_archive(
        modelfolder / "logfiles.tar.zst",
        {
            f"job_from_ts0010/{logfile.name}": logfile.read_text(encoding="utf-8")
            for logfile in sorted((modelfolder / "job_from_ts0000").iterdir())
        },
    )
    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "--quiet"])
    captured = capsys.readouterr()
    assert read_data_file(io.StringIO(captured.out)).select("level", "count", "ranks").rows() == [("warning", 4, 2)]
    assert "job_from_ts0010 has logs of the ranks 2-3, but its rank-0 log gives 2 ranks" in captured.err

    # tar_rm_logs.sh removes each log except the rank-0 log. A copy of the model with no archive then gave the summary
    # of rank 0 alone, with no warning
    (modelfolder / "logfiles.tar.zst").unlink()
    for rank in (1, 2, 3):
        (modelfolder / "job_from_ts0000" / f"output_{rank}-0.txt").unlink()
    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "--quiet"])
    assert "job_from_ts0000 has no log of the ranks 1, thus the logs of this run are not complete" in (
        capsys.readouterr().err
    )


def test_logsummary_of_the_home_folder_of_a_remote_host(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    read_data_file: Callable[[Path | io.StringIO], pl.DataFrame],
    write_log_archive: Callable[[Path, dict[str, str]], None],
) -> None:
    """The command joined the name of the archive to "host:", and the host then read /logfiles.tar.zst.

    As for rsync, "host:" names the home folder of the host, thus the archive is "host:~/logfiles.tar.zst".
    """
    import sys

    import artistools.__main__
    from artistools.misc import remote

    logtext = "timestep 0: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n[warning] cell 5 is cold\n"
    homefolder = tmp_path / "home"
    (homefolder / "job_from_ts0000").mkdir(parents=True)
    shutil.copy(modelpath / "input.txt", homefolder / "input.txt")
    (homefolder / "job_from_ts0000" / "output_0-0.txt").write_text(logtext, encoding="utf-8")
    write_log_archive(
        homefolder / "logfiles.tar.zst",
        {"job_from_ts0000/output_0-0.txt": logtext, "job_from_ts0000/output_1-0.txt.zst": logtext},
    )

    remote.forget_server("testhost")
    # the server starts with the model folder as its home folder, and the client keeps its own home folder
    with (
        mock.patch.dict(os.environ, {"HOME": str(homefolder)}),
        mock.patch.object(remote, "get_server_argv", return_value=[sys.executable, "-m", "artistools", "server"]),
    ):
        process, _ = remote.get_server("testhost")
    # the start of the server prints its command and its protocol, and the table must come alone
    capsys.readouterr()
    try:
        artistools.__main__.main(argsraw=["logsummary", "testhost:", "--quiet"])
        dfsummary = read_data_file(io.StringIO(capsys.readouterr().out))
    finally:
        assert process.stdin is not None
        process.stdin.close()
        assert process.wait(timeout=30) == 0
        remote.forget_server("testhost")
    assert dfsummary.select("count", "ranks").rows() == [(2, 2)]


def test_logsummary_cell_reads_the_rank_of_the_cell_in_each_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    read_data_file: Callable[[Path | io.StringIO], pl.DataFrame],
    write_log_archive: Callable[[Path, dict[str, str]], None],
) -> None:
    """A restart can use more ranks, and the rank of a cell in the current input.txt is a different cell in a run.

    With 1000 cells, the blocks of ARTIS give cell 999 to rank 1 of 2 ranks, and to rank 3 of 4 ranks.
    """
    import artistools.__main__

    modelfolder = tmp_path / "model"
    modelfolder.mkdir()
    shutil.copy(modelpath / "input.txt", modelfolder / "input.txt")
    (modelfolder / "model.txt").write_text("1000\n", encoding="utf-8")
    header = "timestep 0: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n"
    for runfolder, rankcount, cellrank in [("100.slurm", 2, 1), ("200.slurm", 4, 3)]:
        (modelfolder / runfolder).mkdir()
        for rank in range(rankcount):
            # ARTIS writes the MPI layout near the start of each log
            mpiline = f"  rank {rank} of [0..{rankcount - 1}] in MPI_COMM_WORLD\n"
            message = "[error] cell 999 has no matter\n" if rank == cellrank else "[warning] cell 5 is cold\n"
            (modelfolder / runfolder / f"output_{rank}-0.txt").write_text(mpiline + header + message, encoding="utf-8")

    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "-modelgridindex", "999", "--quiet"])
    dfsummary = read_data_file(io.StringIO(capsys.readouterr().out))
    assert dfsummary["level"].to_list() == ["error"]
    assert dfsummary["count"].item() == 2

    # the names of the logs gave 2 ranks when the logs of ranks 2 and 3 were missing, and then rank 1 took cell 999
    for rank in (2, 3):
        (modelfolder / "200.slurm" / f"output_{rank}-0.txt").unlink()
    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "-modelgridindex", "999", "--quiet"])
    captured = capsys.readouterr()
    assert read_data_file(io.StringIO(captured.out))["count"].item() == 1
    # the summary left out the run of 200.slurm with no message
    assert "200.slurm has no log of the ranks 3" in captured.err

    # a folder that gives no number of ranks gives a warning, and the summary leaves out its logs
    (modelfolder / "300.slurm").mkdir()
    (modelfolder / "300.slurm" / "output_0-0.txt").write_text(header + "[error] cell 999 is odd\n", encoding="utf-8")
    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "-modelgridindex", "999", "--quiet"])
    captured = capsys.readouterr()
    assert "300.slurm has no modelgridrankassignments.out" in captured.err
    assert read_data_file(io.StringIO(captured.out))["count"].item() == 1

    # a copy of the model left out 400.slurm, and its archived rank-0 log gives the number of ranks for the blocks. The
    # archived rank-0 log of 300.slurm also gives the number of ranks that its log file does not give
    write_log_archive(
        modelfolder / "logfiles.tar.zst",
        {
            f"{foldername}/output_{rank}-0.txt": f"  rank {rank} of [0..{rankcount - 1}] in MPI_COMM_WORLD\n{header}"
            + ("[error] cell 999 has no matter\n" if rank == rankcount - 1 else "[warning] cell 5 is cold\n")
            for foldername, rankcount in (("300.slurm", 2), ("400.slurm", 4))
            for rank in range(rankcount)
        },
    )
    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "-modelgridindex", "999", "--quiet"])
    assert read_data_file(io.StringIO(capsys.readouterr().out))["count"].item() == 3


def test_logsummary_cell_takes_the_cells_of_each_rank_from_the_model_folder(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    read_data_file: Callable[[Path | io.StringIO], pl.DataFrame],
    write_log_archive: Callable[[Path, dict[str, str]], None],
) -> None:
    """sn3d gives each rank the same number of cells with matter, and the command took equal blocks of all the cells.

    sn3d writes the cells of each rank into modelgridrankassignments.out of the model folder. A job folder holds no
    such file. In the 3D test model, rank 1 updates the cells from 497, and the equal blocks gave the cells below 500
    to rank 0. A run with a different number of ranks has a different layout, which no file gives.
    """
    import artistools.__main__
    from artistools.logs.core import get_logs_with_archive

    logfiles, _ = get_logs_with_archive(modelpath_classic_3d, None, [498])
    assert [logfile.name for logfile in logfiles] == ["output_1-0.txt.zst", "output_1-0.txt.zst"]
    # the search prints the source of the ranks, which is not a part of the table below
    capsys.readouterr()

    modelfolder = tmp_path / "model"
    modelfolder.mkdir()
    shutil.copy(modelpath / "input.txt", modelfolder / "input.txt")
    (modelfolder / "model.txt").write_text("1000\n", encoding="utf-8")
    # the last run had 4 ranks, and rank 2 updates cell 250. Equal blocks give cell 250 to rank 1 of 4 ranks
    (modelfolder / "modelgridrankassignments.out").write_text(
        "#rank nstart ndo ndo_nonempty\n0 0 100 50\n1 100 100 50\n2 200 100 50\n3 300 700 50\n", encoding="utf-8"
    )
    header = "timestep 0: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n"

    def get_logtexts(foldername: str, rankcount: int) -> dict[str, str]:
        return {
            f"{foldername}/output_{rank}-0.txt": f"  rank {rank} of [0..{rankcount - 1}] in MPI_COMM_WORLD\n{header}"
            + ("[error] cell 250 has no matter\n" if rank == 2 else f"[warning] cell 5 is cold in {foldername}\n")
            for rank in range(rankcount)
        }

    # the run of 100.slurm had 2 ranks before a restart with 4 ranks, and a copy of the model left out 300.slurm
    for logname, logtext in (get_logtexts("100.slurm", 2) | get_logtexts("200.slurm", 4)).items():
        (modelfolder / logname).parent.mkdir(exist_ok=True)
        (modelfolder / logname).write_text(logtext, encoding="utf-8")
    write_log_archive(modelfolder / "logfiles.tar.zst", get_logtexts("300.slurm", 4))

    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "-modelgridindex", "250", "--quiet"])
    captured = capsys.readouterr()
    assert read_data_file(io.StringIO(captured.out)).select("level", "count").rows() == [("error", 2)]
    assert "100.slurm had 2 ranks, but modelgridrankassignments.out of the model folder gives the cells of 4 ranks" in (
        captured.err
    )

    # "cp model/*" also copies the rank-0 log of the last run into the model folder. The copy counted as one more log,
    # because the model folder and its job folders took the ranks of the cells from different sources
    (modelfolder / "output_0-0.txt").write_text(
        get_logtexts("300.slurm", 4)["300.slurm/output_0-0.txt"], encoding="utf-8"
    )
    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "-modelgridindex", "5", "--quiet"])
    assert read_data_file(io.StringIO(capsys.readouterr().out)).select("level", "count").rows() == [("warning", 2)]


def test_logsummary_log_that_cannot_be_read_is_not_a_copy(tmp_path: Path) -> None:
    """A log with no read permission stopped the search for a copy, and the reader of that log reports the problem."""
    from artistools.logs.core import are_copies

    modellog = tmp_path / "output_0-0.txt"
    modellog.write_text("sn3d launched\n", encoding="utf-8")
    (tmp_path / "100.slurm").mkdir()
    runlog = tmp_path / "100.slurm" / "output_0-0.txt"
    runlog.write_text("sn3d launched\n", encoding="utf-8")
    runlog.chmod(0)
    try:
        if os.access(runlog, os.R_OK):
            pytest.skip("the user can read a file with no read permission, e.g. root")
        assert not are_copies(modellog, runlog, comparetext=True)
    finally:
        runlog.chmod(0o644)


def test_logsummary_reads_a_compressed_copy_of_a_log_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], read_data_file: Callable[[Path | io.StringIO], pl.DataFrame]
) -> None:
    """A gzip copy of the log of a run in the model folder had a different name, and its messages counted twice.

    Two gzip files of one text can have different bytes, e.g. another time in the header of gzip.
    """
    import gzip

    import artistools.__main__

    modelfolder = tmp_path / "model"
    (modelfolder / "100.slurm").mkdir(parents=True)
    shutil.copy(modelpath / "input.txt", modelfolder / "input.txt")
    logtext = "timestep 0: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n[error] cell 3 has no matter\n"
    (modelfolder / "100.slurm" / "output_0-0.txt").write_text(logtext, encoding="utf-8")
    with gzip.open(modelfolder / "output_0-0.txt.gz", "wt", encoding="utf-8") as fcopy:
        fcopy.write(logtext)

    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "--quiet"])
    dfsummary = read_data_file(io.StringIO(capsys.readouterr().out))
    assert dfsummary["count"].to_list() == [1]

    (modelfolder / "100.slurm" / "output_0-0.txt").unlink()
    for folder, mtime in ((modelfolder / "100.slurm", 1), (modelfolder, 2)):
        with gzip.GzipFile(folder / "output_0-0.txt.gz", "wb", mtime=mtime) as fcopy:
            fcopy.write(logtext.encode())
    assert (modelfolder / "output_0-0.txt.gz").read_bytes() != (
        modelfolder / "100.slurm" / "output_0-0.txt.gz"
    ).read_bytes()

    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "--quiet"])
    dfsummary = read_data_file(io.StringIO(capsys.readouterr().out))
    assert dfsummary["count"].to_list() == [1]


def test_logsummary_combines_the_summary_of_each_log() -> None:
    """The messages of all the logs did not fit in the memory, thus each log gives its own summary first.

    The combination must give the summary of all the messages: the sums, the bounds, the cells, and the first example.
    """
    from artistools.logs.core import combine_log_summaries
    from artistools.logs.core import get_log_summary
    from artistools.logs.core import get_logfiles
    from artistools.logs.core import get_partial_log_summary
    from artistools.logs.core import read_log_messages

    logfiles = get_logfiles(modelpath_classic_3d, None)
    assert len(logfiles) > 2
    dfmessages = pl.concat([read_log_messages(logfile) for logfile in logfiles])
    dfall = combine_log_summaries([get_partial_log_summary(dfmessages)])
    pltest.assert_frame_equal(get_log_summary(logfiles), dfall)


def test_log_reader_finds_a_message_on_the_line_of_a_timestep(tmp_path: Path) -> None:
    """The reader took the timestep from the line and went on to the next line, thus it left out the message."""
    from artistools.logs.core import read_log_messages

    logfile = tmp_path / "output_0-0.txt"
    logfile.write_text(
        "timestep 3: time before update grid 0.1 (tstart + tdelta/2) 2.0 days ...[error] cell 7 has no matter\n",
        encoding="utf-8",
    )
    dfmessages = read_log_messages(logfile)
    assert dfmessages.select("level", "timestep", "modelgridindex").rows() == [("error", 3, 7)]

    # the progress text names the cell, and the text after the tag does not
    logfile.write_text("Finding T_e in cell 4...[warning] the solver did not converge\n", encoding="utf-8")
    assert read_log_messages(logfile).select("level", "modelgridindex").rows() == [("warning", 4)]


def test_log_reader_takes_a_failed_assertion_and_a_fatal_tag_as_errors(tmp_path: Path) -> None:
    """The commands check and logsummary counted no error for a failed assertion or a [fatal] tag.

    ARTIS writes a failed assertion with no tag, and ARTIS before artis-mcrt/artis#474 tagged a fatal error with
    [fatal]. The reader also found no cell in 'mgi 7'.
    """
    from artistools.logs.core import read_log_messages

    logfile = tmp_path / "output_0-0.txt"
    logfile.write_text(
        "timestep 3: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n"
        "[warning] NLTE (Spencer-Fano/Te/pops) solver mgi 7 timestep 3 iteration 2: failed to converge\n"
        "\n[rank 2] grid.cc:123: failed assertion `rho > 0` in function void grid::read()\n"
        "update_grid.cc:45: failed assertion `T_e > 0' in function update_grid\n"
        "[fatal] read_grid_restart_data: read cellnumber 5, expected cellnumber 6\n",
        encoding="utf-8",
    )
    dfmessages = read_log_messages(logfile)
    assert dfmessages.select("level", "timestep", "modelgridindex").rows() == [
        ("warning", 3, 7),
        ("error", 3, None),
        ("error", 3, None),
        ("error", 3, None),
    ]
    # the message keeps the rank, the file, and the line of the assertion
    assert dfmessages["message"][1].startswith("[rank 2] grid.cc:123: failed assertion")


def test_logsummary_keeps_identical_logs_of_two_run_folders(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], read_data_file: Callable[[Path | io.StringIO], pl.DataFrame]
) -> None:
    """Two retries can stop with the same error and write the same text, and the second retry counted as a copy."""
    import artistools.__main__

    modelfolder = tmp_path / "model"
    logtext = "timestep 0: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n[error] cell 3 has no matter\n"
    for foldername in ("100.slurm", "200.slurm"):
        (modelfolder / foldername).mkdir(parents=True)
        (modelfolder / foldername / "output_0-0.txt").write_text(logtext, encoding="utf-8")
    shutil.copy(modelpath / "input.txt", modelfolder / "input.txt")

    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "--quiet"])
    dfsummary = read_data_file(io.StringIO(capsys.readouterr().out))
    assert dfsummary["count"].to_list() == [2]

    # a local run writes its estimators and its log into the model folder, and its log is a run and not a copy
    (modelfolder / "output_0-0.txt").write_text(logtext, encoding="utf-8")
    (modelfolder / "estimators_0000.out").write_text("", encoding="utf-8")
    artistools.__main__.main(argsraw=["logsummary", str(modelfolder), "--quiet"])
    dfsummary = read_data_file(io.StringIO(capsys.readouterr().out))
    assert dfsummary["count"].to_list() == [3]


def test_logsummary_counts_each_kind_of_warning(
    capsys: pytest.CaptureFixture[str], read_data_file: Callable[[Path | io.StringIO], pl.DataFrame]
) -> None:
    """A log holds thousands of warnings of a few kinds, thus the table names each kind, its timesteps, and its cells.

    In the classic-mode 3D test, heating is bigger than cooling in many cells, thus ARTIS sets Te to MAXTEMP. The first
    timesteps are in LTE, where ARTIS solves no thermal balance.
    """
    import artistools.__main__

    artistools.__main__.main(argsraw=["logsummary", str(modelpath_classic_3d), "--quiet"])
    dfsummary = read_data_file(io.StringIO(capsys.readouterr().out))
    dfmaxtemp = dfsummary.filter(pl.col("kind").str.contains("T_e forced to be MAXTEMP"))
    assert dfmaxtemp.height == 1
    assert dfmaxtemp["count"].item() > 1000
    assert dfmaxtemp["first_timestep"].item() == 5
    assert dfmaxtemp["cells"].item() > 100
    assert dfsummary["count"].is_sorted(descending=True)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_logfiles_write_data_holds_the_plotted_times(
    mockplot: mock.MagicMock, tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """The table of --write_data must give each line of each page: the mpi ranks and the seconds of each stage."""
    at.logs.plotlogfiles.main(
        argsraw=[], modelpath=[modelpath_classic_3d], outputfile=tmp_path / "logfiles.pdf", write_data=True
    )

    dftable = read_data_file(tmp_path / "logfiles.txt")
    assert dftable.columns == ["timestep", "mpirank", "update_grid_s", "update_packets_s", "communicate_estimators_s"]
    assert len(mockplot.call_args_list) == 3 * 30
    for call in mockplot.call_args_list:
        axis, mpirank, timetaken = call.args
        timestep = int(axis.get_title().split()[-1])
        dfpage = dftable.filter(pl.col("timestep") == timestep).sort("mpirank")
        assert dfpage["mpirank"].to_list() == list(mpirank)
        assert np.allclose(dfpage[f"{call.kwargs['label']}_s"].to_numpy(), timetaken, rtol=1e-12, atol=0)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_plotlogfiles_reads_the_logs_in_the_archive(
    mockplot: mock.MagicMock, tmp_path: Path, write_log_archive: Callable[[Path, dict[str, str]], None]
) -> None:
    """tar_rm_logs.sh of ARTIS keeps only the rank-0 log of each job folder, and the archive holds the other logs.

    The command read only the log files. Thus each line had the point of rank 0 alone, and each page was blank.
    """
    modelfolder = tmp_path / "model"
    (modelfolder / "job0").mkdir(parents=True)
    rank0text = (modelpath_classic_3d / "job0" / "output_0-0.txt").read_text(encoding="utf-8")
    (modelfolder / "job0" / "output_0-0.txt").write_text(rank0text, encoding="utf-8")
    with at.zopen(modelpath_classic_3d / "job0" / "output_1-0.txt.zst") as frank1:
        rank1text = frank1.read()
    write_log_archive(
        modelfolder / "logfiles.tar.zst", {"job0/output_0-0.txt": rank0text, "job0/output_1-0.txt.zst": rank1text}
    )

    at.logs.plotlogfiles.main(argsraw=[], modelpath=[modelfolder], outputfile=tmp_path / "logfiles.pdf")

    assert mockplot.call_args_list
    assert {tuple(call.args[1]) for call in mockplot.call_args_list} == {(0, 1)}


def test_plotlogfiles_takes_the_ranks_of_a_timestep_from_one_job(
    tmp_path: Path, write_log_archive: Callable[[Path, dict[str, str]], None]
) -> None:
    """A restart repeats timestep 5, and the archive holds the logs of the first job only.

    The archived logs came after all the log files. Thus rank 0 took its time from the first job, and rank 1 took its
    time from the second job.
    """
    from artistools.logs.plotlogfiles import read_model_time_taken

    def get_logtext(rank: int, seconds: int) -> str:
        return f"timestep 5: time after update packets on all processes (rank {rank} took {seconds}s, waited 0s)\n"

    # the lexical order puts job10 before job9
    for jobname, seconds, ranks in (("job9", 100, (0,)), ("job10", 200, (0, 1))):
        (tmp_path / jobname).mkdir()
        for rank in ranks:
            (tmp_path / jobname / f"output_{rank}-0.txt").write_text(
                get_logtext(rank, seconds + rank), encoding="utf-8"
            )
    write_log_archive(
        tmp_path / "logfiles.tar.zst",
        {"job9/output_0-0.txt": get_logtext(0, 100), "job9/output_1-0.txt.zst": get_logtext(1, 101)},
    )

    assert read_model_time_taken(tmp_path)["update_packets"] == {5: {0: 100.0, 1: 101.0}}

    # a later job with more ranks gave its time to rank 2 alone
    (tmp_path / "job11").mkdir()
    for rank in range(3):
        (tmp_path / "job11" / f"output_{rank}-0.txt").write_text(get_logtext(rank, 300 + rank), encoding="utf-8")
    assert read_model_time_taken(tmp_path)["update_packets"] == {5: {0: 300.0, 1: 301.0, 2: 302.0}}


def test_read_time_taken_keeps_the_times_before_a_cut(capsys: pytest.CaptureFixture[str]) -> None:
    """One cut log in the archive raised an EOFError, and plotlogfiles then gave no plot of the other logs."""
    import gzip

    with at.zopen(modelpath_classic_3d / "job0" / "output_1-0.txt.zst") as flog:
        logbytes = gzip.compress(flog.read().encode())

    complete = at.logs.core.read_time_taken([("job0/output_1-0.txt.gz", logbytes)])["update_packets"]
    cut = at.logs.core.read_time_taken([("job0/output_1-0.txt.gz", logbytes[: len(logbytes) // 2])])["update_packets"]

    assert 0 < len(cut) < len(complete)
    assert cut == {timestep: complete[timestep] for timestep in cut}
    assert "job0/output_1-0.txt.gz in logfiles.tar.zst is unreadable" in " ".join(capsys.readouterr().err.split())


def test_plotlogfiles_refuses_one_file_for_two_models(tmp_path: Path) -> None:
    """Two models can have one name, and the file of the second model then replaced the file of the first."""
    with pytest.raises(ValueError, match="Two figures of this command get the path"):
        at.logs.plotlogfiles.main(
            argsraw=[], modelpath=[modelpath_classic_3d] * 2, outputfile=tmp_path / "logs_{modelname}.pdf"
        )
    assert not list(tmp_path.iterdir())


def test_plotlogfiles_refuses_a_name_that_is_not_a_pdf_file(tmp_path: Path) -> None:
    """The command wrote the PDF data of 30 pages to logfiles.png, thus the name gave an incorrect format."""
    with pytest.raises(ValueError, match=r"'logfiles\.png' does not name a PDF file") as excinfo:
        at.logs.plotlogfiles.main(argsraw=[], modelpath=[modelpath_classic_3d], outputfile=tmp_path / "logfiles.png")
    assert "ends with .pdf" in "".join(excinfo.value.__notes__)
    # the check comes before the command reads the logs, and it writes no file
    assert not list(tmp_path.iterdir())

    # a new name with a dot is a file for the output argument, thus the help line must say how to name a folder
    with pytest.raises(ValueError, match=r"'results\.v2' does not name a PDF file") as excinfo:
        at.logs.plotlogfiles.main(argsraw=[], modelpath=[modelpath_classic_3d], outputfile=tmp_path / "results.v2")
    assert "new folder must have no dot" in "".join(excinfo.value.__notes__)

    at.logs.plotlogfiles.main(argsraw=[], modelpath=[modelpath_classic_3d], outputfile=tmp_path / "logfiles.PDF")
    assert (tmp_path / "logfiles.PDF").read_bytes().startswith(b"%PDF")


def test_plotlogfiles_output_template_names_a_field_that_the_command_does_not_give(tmp_path: Path) -> None:
    """The command plotlogfiles refuses a field of -o that it does not give, and {} still takes the model name.

    The command filled the template with str.format, thus it stopped with the traceback of a KeyError.
    """
    with pytest.raises(ValueError, match=r"holds the field 'foo'"):
        at.logs.plotlogfiles.main(argsraw=[], modelpath=[modelpath_classic_3d], outputfile=tmp_path / "logs_{foo}.pdf")
    assert at.misc.format_frame_path(tmp_path / "logs_{}.pdf", "mymodel", modelname="mymodel").endswith(
        "logs_mymodel.pdf"
    )
