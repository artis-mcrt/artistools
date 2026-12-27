import typing as t
from pathlib import Path

import pytest

if t.TYPE_CHECKING:
    import io
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Sequence

    import matplotlib.figure as mplfig
    import numpy as np
    import polars as pl


def pytest_configure(config: t.Any) -> None:
    """Select the matplotlib backend of the tests, and clear the test output of previous runs."""
    import os
    import shutil

    # some viewer tests leave a QCoreApplication in the process. matplotlib then selects its Qt backend, and the next
    # plt.figure() stops the process, because a Qt widget needs a QApplication. matplotlib reads the variable one time,
    # thus this line comes before the import of artistools, which imports matplotlib
    os.environ["MPLBACKEND"] = "agg"

    from artistools.paths import get_path

    # pytest-xdist runs this function in the controller and in each worker. A worker that starts
    # after another worker starts its tests would delete the output of those tests. Thus the
    # controller alone clears the folder
    if hasattr(config, "workerinput"):
        return

    outputpath = get_path("testoutput")
    repopath = get_path("artistools_repository")

    if outputpath.exists():
        # a command that writes a folder of frames keeps that folder, thus this loop reads
        # every entry and not the files alone
        for entry in outputpath.iterdir():
            if repopath.resolve() not in entry.resolve().parents:
                print(
                    f"Refusing to delete {entry.resolve()} because it is not a descendant "
                    f"of the repository {repopath.resolve()}"
                )
            # dotfiles are left alone, except the temp files write_parquet_atomic names with a leading dot,
            # which only survive if a run was killed before its cleanup ran
            elif not entry.stem.startswith(".") or entry.name.endswith(".partial"):
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)

    outputpath.mkdir(exist_ok=True)


@pytest.fixture
def close_figures() -> "Generator[None]":
    """Close pyplot figures after each test that requests this fixture."""
    import matplotlib.pyplot as plt

    yield
    plt.close("all")


@pytest.fixture
def trajectory_copy(tmp_path: Path) -> Path:
    """Return a copy of the folder of the test trajectories.

    A read of a trajectory writes its parquet cache beside the archive. A copy keeps the caches out of tests/data,
    and each test session then also tests the read of the archive.
    """
    import shutil

    from artistools.paths import get_path

    testdatapath = get_path("testdata")
    trajectorypath = tmp_path / "trajectories"
    # CodSpeed runs a benchmark test more than one time in one process, with the same tmp_path
    trajectorypath.mkdir(exist_ok=True)
    for filepath in (testdatapath / "kilonova" / "trajectories").iterdir():
        if filepath.is_file() and filepath.name != ".gitignore":
            shutil.copy(filepath, trajectorypath)

    return trajectorypath


@pytest.fixture
def get_plot_xy() -> "Callable[[t.Any], tuple[np.ndarray, np.ndarray]]":
    """Return a function that gives the x values and the y values of a call of Axes.plot or Axes.step."""
    import numpy as np

    def get_plot_xy(callargs: t.Any) -> "tuple[np.ndarray, np.ndarray]":
        return np.array(callargs[0][1], dtype=float), np.array(callargs[0][2], dtype=float)

    return get_plot_xy


@pytest.fixture
def package_modules() -> list[Path]:
    """Return the path of each module of the package artistools, with no test module, in the order of the paths.

    A file with a space in its name is an iCloud conflict copy, thus the list leaves it out.
    """
    import artistools as at

    packagefolder = Path(at.__file__).parent
    return [
        path
        for path in sorted(packagefolder.rglob("*.py"))
        if not path.name.startswith("test_") and " " not in path.name
    ]


@pytest.fixture
def read_data_file() -> "Callable[[Path | io.StringIO], pl.DataFrame]":
    """Return a function that reads a table that --write-data wrote or that --print-data printed."""
    import polars as pl

    def read_data_file(source: "Path | io.StringIO") -> pl.DataFrame:
        return pl.read_csv(source, separator=" ", null_values="nan", comment_prefix="#")

    return read_data_file


@pytest.fixture
def read_rank_estimators() -> "Callable[[Path, int, int], pl.DataFrame]":
    """Return a function that reads the estimator files of a range of ranks in one text batch."""
    import sys

    from artistools.rustext import estimparse_textbatches

    def read_rank_estimators(folderpath: Path, rankmin: int, rankmax: int) -> "pl.DataFrame":
        textbatches: list[pl.DataFrame] = []
        estimparse_textbatches(folderpath, rankmin, rankmax, sys.maxsize, textbatches.append)
        return textbatches[0]

    return read_rank_estimators


@pytest.fixture
def read_allranks_estimators() -> "Callable[[Path], pl.DataFrame]":
    """Return a function that reads the estimator file of all ranks in one text batch."""
    import sys

    from artistools.rustext import estimparse_allranks_textbatches

    def read_allranks_estimators(filepath: Path) -> "pl.DataFrame":
        textbatches: list[pl.DataFrame] = []
        estimparse_allranks_textbatches(filepath, sys.maxsize, textbatches.append)
        return textbatches[0]

    return read_allranks_estimators


@pytest.fixture
def copy_model_inputs() -> "Callable[[Path, Path, Sequence[str]], None]":
    """Return a function that copies the input files and the extra files of a model folder to a folder.

    The caller gives the model folder, the folder of the copies, and the names of the extra files, e.g. spec.out.
    """
    import shutil

    def copy_model_inputs(source: Path, folder: Path, extranames: "Sequence[str]") -> None:
        for name in ("model.txt", "abundances.txt", "input.txt", "compositiondata.txt", *extranames):
            shutil.copy(source / name, folder / name)

    return copy_model_inputs


@pytest.fixture
def link_model_files() -> "Callable[[Path, Path, tuple[str, ...]], None]":
    """Return a function that makes a folder with a link to each file of a model folder.

    The function leaves out each file whose name starts with one of the excluded prefixes.
    """

    def link_model_files(source: Path, folder: Path, excludedprefixes: tuple[str, ...]) -> None:
        folder.mkdir()
        for path in source.iterdir():
            if not path.name.startswith(excludedprefixes):
                (folder / path.name).symlink_to(path)

    return link_model_files


@pytest.fixture
def write_packets_runfolder() -> "Callable[[Path, str, float], None]":
    """Return a function that writes the packets text files of two ranks into a job folder.

    The caller gives the model folder, the name of the job folder, and the e_rf value of each packet. A different
    value for each run shows which run a cache holds. The function also copies an input.txt of two ranks to a model
    folder that has none.
    """
    import shutil

    from artistools.misc import zopen
    from artistools.paths import get_path

    def write_packets_runfolder(modelfolder: Path, runfolder: str, energy: float) -> None:
        testdatapath = get_path("testdata")
        sourcemodel = testdatapath / "test-classicmode_3d"
        if not (modelfolder / "input.txt").exists():
            shutil.copy(sourcemodel / "input.txt", modelfolder)
        with zopen(sourcemodel / "packets" / "packets00_0000.out.zst", mode="rt", encoding="utf-8") as fsource:
            headerline, *sourcelines = fsource.readlines()
        # the file has the packets in the order of their types, thus a step of 100 lines gives packets of each type
        packetlines = sourcelines[::100]
        energycolumn = headerline.lstrip("#").split().index("e_rf")
        (modelfolder / runfolder).mkdir()
        for rank in (0, 1):
            with (modelfolder / runfolder / f"packets00_{rank:04d}.out").open("w", encoding="utf-8") as fpackets:
                fpackets.write(headerline)
                for packetline in packetlines:
                    values = packetline.split()
                    values[energycolumn] = str(energy)
                    fpackets.write(" ".join(values) + "\n")

    return write_packets_runfolder


@pytest.fixture
def copy_vpktcontrib_model() -> "Callable[[Path, str, str], Path]":
    """Return a function that copies the vpktcontrib model, with a new time window and new wavelength ranges.

    The function takes the folder of the copy, the time window line, and the wavelength range line of vpkt.txt.
    """
    import shutil

    from artistools.paths import get_path

    def copy_vpktcontrib_model(modelfolder: Path, timewindowline: str, rangesline: str) -> Path:
        testdatapath = get_path("testdata")
        sourcedir = testdatapath / "vpktcontrib"
        modelfolder.mkdir()
        for filename in ("input.txt", "vpackets_0000.out.zst", "vpackets_0001.out.zst"):
            shutil.copy(sourcedir / filename, modelfolder / filename)
        vpktlines = (sourcedir / "vpkt.txt").read_text(encoding="utf-8").splitlines()
        # the fifth line of vpkt.txt gives the time window, and the sixth line gives the wavelength ranges
        vpktlines[4:6] = [timewindowline, rangesline]
        (modelfolder / "vpkt.txt").write_text("\n".join(vpktlines) + "\n", encoding="utf-8")
        return modelfolder

    return copy_vpktcontrib_model


@pytest.fixture
def get_cell_texts() -> "Callable[[str], list[str]]":
    """Return a function that splits the text of an estimator file into the text of each cell.

    The line of a timestep starts the text of a cell.
    """

    def get_cell_texts(estimatortext: str) -> list[str]:
        celltexts: list[str] = []
        for line in estimatortext.splitlines(keepends=True):
            if line.startswith("timestep ") or not celltexts:
                celltexts.append(line)
            else:
                celltexts[-1] += line
        return celltexts

    return get_cell_texts


@pytest.fixture
def write_zstd_frames() -> "Callable[[Path, Sequence[str]], None]":
    """Return a function that writes each text as one zstd frame.

    ARTIS writes the estimator file of all ranks in this form, one frame after the other.
    """
    from artistools.misc import write_zstd_lines

    def write_zstd_frames(filepath: Path, texts: "Sequence[str]") -> None:
        with filepath.open("wb") as framefile:
            for text in texts:
                write_zstd_lines(framefile, text.splitlines())

    return write_zstd_frames


@pytest.fixture
def write_trajectory_archive() -> "Callable[[Path, int, dict[str, str], str], Path]":
    """Return a function that writes a small trajectory archive, e.g. {particleid}.tar.xz.

    The members of the archive are the files of its Run_rprocess folder. The suffix gives the format of the archive.
    """
    import io
    import tarfile

    from artistools.misc import get_decompress_open

    def write_trajectory_archive(traj_root: Path, particleid: int, members: dict[str, str], suffix: str) -> Path:
        traj_root.mkdir(parents=True, exist_ok=True)
        archivepath = traj_root / f"{particleid}{suffix}"
        tarbytes = io.BytesIO()
        with tarfile.open(fileobj=tarbytes, mode="w") as tarfilehandle:
            for filename, text in members.items():
                data = text.encode("utf-8")
                tarinfo = tarfile.TarInfo(name=f"./Run_rprocess/{filename}")
                tarinfo.size = len(data)
                tarfilehandle.addfile(tarinfo, io.BytesIO(data))

        if suffix == ".tar":
            archivepath.write_bytes(tarbytes.getvalue())
        else:
            with get_decompress_open(archivepath.suffix)(archivepath, "wb") as archivefile:
                archivefile.write(tarbytes.getvalue())

        return archivepath

    return write_trajectory_archive


@pytest.fixture
def write_log_archive() -> "Callable[[Path, dict[str, str]], None]":
    """Return a function that writes a log archive as tar_rm_logs.sh does, with the text of each log.

    A name of a log is relative to the model folder, e.g. job_from_ts0000/output_1-0.txt. A name that ends with .zst
    gets the zstd data of its text, because exspec-after.sh compresses a large log first.
    """
    import io
    import tarfile

    from artistools.misc import get_decompress_open
    from artistools.misc import write_zstd_lines

    def write_log_archive(archivepath: Path, logtexts: dict[str, str]) -> None:
        tarbytes = io.BytesIO()
        with tarfile.open(fileobj=tarbytes, mode="w") as archive:
            for logname, logtext in logtexts.items():
                memberbytes = io.BytesIO()
                if logname.endswith(".zst"):
                    write_zstd_lines(memberbytes, logtext.splitlines())
                else:
                    memberbytes.write(logtext.encode("utf-8"))
                tarinfo = tarfile.TarInfo(name=f"./{logname}")
                tarinfo.size = memberbytes.tell()
                memberbytes.seek(0)
                archive.addfile(tarinfo, memberbytes)
        with get_decompress_open(".zst")(archivepath, "wb") as farchive:
            farchive.write(tarbytes.getvalue())

    return write_log_archive


@pytest.fixture
def get_plotestimators_figure() -> "Callable[[Sequence[str], Path], mplfig.Figure]":
    """Return a function that runs plotestimators for the tokens and gives the figure that it saves."""
    from unittest import mock

    import artistools as at
    from artistools.estimators import plotestimators

    def get_plotestimators_figure(tokens: "Sequence[str]", outputfile: Path) -> "mplfig.Figure":
        savedfigures: list[mplfig.Figure] = []

        def keep_figure(fig: "mplfig.Figure", *_: t.Any, **__: t.Any) -> None:
            savedfigures.append(fig)

        with mock.patch.object(plotestimators, "save_figure", side_effect=keep_figure):
            at.estimators.plot(argsraw=[*tokens, "-o", str(outputfile)])
        [savedfigure] = savedfigures
        return savedfigure

    return get_plotestimators_figure


@pytest.fixture
def make_viewer() -> "Callable[[str, list[str]], t.Any]":
    """Return a function that gives the viewer of a package, e.g. "spectra", with a canvas and no window.

    The function draws the first plot of the viewer before it returns the viewer.
    """
    import importlib

    import matplotlib.figure as mplfig
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from artistools.viewertools.window import draw_values

    def make_viewer(kind: str, tokens: list[str]) -> t.Any:
        module = importlib.import_module(f"artistools.{kind}.interactive")
        viewerclass = next(
            value for name, value in vars(module).items() if name.endswith("Viewer") and isinstance(value, type)
        )
        fig = mplfig.Figure()
        FigureCanvasAgg(fig)
        viewer = viewerclass(tokens, fig)
        assert draw_values(viewer) is None
        return viewer

    return make_viewer


@pytest.fixture
def run_window_check() -> "Callable[[str, Sequence[str]], str]":
    """Return a function that runs code in a new interpreter with the offscreen platform of Qt, and gives its output.

    A QCoreApplication of a different test in this process cannot show a widget.
    """
    import os
    import subprocess  # ruff:ignore[suspicious-subprocess-import]
    import sys

    from artistools.viewertools.core import MACOS_BUNDLE_VARIABLE

    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

    def run_window_check(code: str, arguments: "Sequence[str]") -> str:
        result = subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
            [sys.executable, "-c", code, *arguments],
            capture_output=True,
            text=True,
            check=False,
            env=os.environ | {"QT_QPA_PLATFORM": "offscreen", MACOS_BUNDLE_VARIABLE: "1"},
            timeout=300,
        )
        assert result.returncode == 0, result.stderr[-3000:]
        return result.stdout

    return run_window_check


@pytest.fixture
def toy_codecomparison_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Write a code comparison model of one epoch and three shells, and return its virtual path."""
    import artistools as at
    import artistools.inputmodel.core

    physdir = tmp_path / "ccdata" / "toymodel"
    physdir.mkdir(parents=True)
    (physdir / "phys_toymodel_toycode.txt").write_text(
        "#NTIMES: 1\n"
        "#TIMES[d]: 10.0\n"
        "#TIME: 10.0\n"
        "#NVEL: 3\n"
        "#vel_mid Te rho nne nntot\n"
        "1000.0 5000.0 1e-13 1e6 1e6\n"
        "2000.0 5100.0 2e-13 2e6 2e6\n"
        "3000.0 5200.0 3e-13 3e6 3e6\n"
    )

    artismodeldir = tmp_path / "ccmodel" / "toymodel"
    artismodeldir.mkdir(parents=True)
    (artismodeldir / "model.txt").write_text(
        "3\n10.0\n1 1000.0 -13.0 0.5 0.3 0.1 0.0 0.0\n2 2000.0 -13.0 0.5 0.3 0.1 0.0 0.0\n"
        "3 3000.0 -13.0 0.5 0.3 0.1 0.0 0.0\n"
    )
    abundrow = " ".join(["0.0"] * 25 + ["0.1", "0.0", "0.9", "0.0", "0.0"])
    (artismodeldir / "abundances.txt").write_text("".join(f"{cellid} {abundrow}\n" for cellid in (1, 2, 3)))

    realgetpath = at.get_path

    def fake_get_path(key: str) -> Path:
        if key == "codecomparisondata1path":
            return tmp_path / "ccdata"
        if key == "codecomparisonmodelartismodelpath":
            return tmp_path / "ccmodel"
        return realgetpath(key)

    # codecomparison.py and inputmodel/core.py each hold their own import of the name
    monkeypatch.setattr(at.codecomparison, "get_path", fake_get_path)
    monkeypatch.setattr(artistools.inputmodel.core, "get_path", fake_get_path)

    return "codecomparison/toymodel/toycode"
