"""Unit tests for the shared helpers in artistools.misc.

Most tests write synthetic data under tmp_path. Some tests read the test models that setuptestdata.sh extracts into
tests/data, e.g. testmodel and test-classicmode_3d.
"""

import argparse
import contextlib
import errno
import gzip
import importlib.metadata
import io
import lzma
import math
import os
import subprocess
import sys
import typing as t
from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path
from unittest import mock

import matplotlib.figure as mplfig
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import polars.testing as pltest
import pytest

import artistools as at
from artistools.estimators import plotestimators
from artistools.estimators.core import join_cell_modeldata
from artistools.misc import dirbins
from artistools.misc import parquetcache
from artistools.misc import parse_cli_args
from artistools.misc import remote
from artistools.misc.columns import get_column_description_lines
from artistools.misc.fileio import scan_lines
from artistools.misc.general import get_bin_index_expr
from artistools.misc.general import get_weighted_quantile_expr
from artistools.viewertools.core import run_command_step_with_warning

pytestmark = pytest.mark.usefixtures("close_figures")

modelpath = at.get_path("testdata") / "testmodel"
modelpath_3d = at.get_path("testdata") / "testmodel_3d_10^3"


def write_timesteps_out(modeldir: Path) -> None:
    """Write a minimal timesteps.out with 5 evenly spaced timesteps (mids 105..145)."""
    lines = ["#timestep tmid_days tstart_days twidth_days"]
    for ts in range(5):
        tstart = 100 + ts * 10
        lines.append(f"{ts} {tstart + 5} {tstart} 10")
    (modeldir / "timesteps.out").write_text("\n".join(lines) + "\n")


# --- cliutils.py -------------------------------------------------------------------------------


def get_frame_sizes(fig: t.Any, axes: t.Any) -> set[tuple[float, float]]:
    """Return the size in inches of each frame of a figure, to four decimal places."""
    fig.canvas.draw()
    figwidth, figheight = fig.get_size_inches()
    return {
        (round(axis.get_position().width * figwidth, 4), round(axis.get_position().height * figheight, 4))
        for axis in axes.flat
    }


@pytest.mark.parametrize(
    ("name", "rows", "cols", "ylabel", "sharex"),
    [
        ("one frame", 1, 1, "T$_e$ [K]", True),
        ("a y label that is long", 1, 1, "T$_e$ [K] " + "x" * 30, True),
        ("three rows that share an x axis", 3, 1, "T$_e$ [K]", True),
        ("three rows with an x label each", 3, 1, "T$_e$ [K]", False),
        ("two rows and three columns", 2, 3, "T$_e$ [K]", True),
    ],
)
def test_a_frame_figure_holds_the_size_of_every_frame(
    name: str, rows: int, cols: int, ylabel: str, sharex: bool
) -> None:
    """Every frame takes the same size in inches, whatever the labels and the number of rows.

    A paper puts these files in a grid that the author builds by hand, thus a frame that follows the
    length of a tick number or the number of rows draws a panel of the wrong size beside its
    neighbour.
    """
    import artistools.plottools as pt

    args = argparse.Namespace(figscale=1.0, figwidthscale=1.0)
    fig, axes = pt.make_frame_figure(args, rows=rows, cols=cols, sharex=sharex)
    for axis in axes.flat:
        axis.plot([0, 1e7], [0, 1e-12])
        axis.set_ylabel(ylabel)
        axis.set_xlabel("velocity [km/s]")

    assert get_frame_sizes(fig, axes) == {(pt.FRAMEWIDTH_INCHES, pt.FRAMEHEIGHT_INCHES)}, name
    plt.close(fig)


def test_a_frame_figure_keeps_its_frame_when_a_command_hides_the_labels(tmp_path: Path) -> None:
    """The frame and the width of a file hold when the x tick labels go, and the height falls.

    A crop takes the part of a margin that no label fills, thus the file loses the height of the
    labels that went. It moves no artist, thus the frame keeps the size that it holds in inches, and
    each panel of a grid draws the same frame.
    """
    import pypdf

    import artistools.plottools as pt

    args = argparse.Namespace(figscale=1.0, figwidthscale=1.0)
    sizes = {}
    for name, hide in (("shown", False), ("hidden", True)):
        fig, axes = pt.make_frame_figure(args)
        axes[0][0].plot([0, 1e7], [0, 1e-12])
        axes[0][0].set_ylabel("T$_e$ [K]")
        axes[0][0].set_xlabel("velocity [km/s]")
        if hide:
            axes[0][0].tick_params(axis="x", which="both", labelbottom=False)

        frames = get_frame_sizes(fig, axes)
        outpath = tmp_path / f"{name}.pdf"
        pt.save_figure(fig, outpath)
        page = pypdf.PdfReader(outpath).pages[0].mediabox
        sizes[name] = (round(float(page.width) / 72.0, 3), round(float(page.height) / 72.0, 3), frames)

    # the width and the frame hold, and the height falls by the labels that the file no longer draws
    assert sizes["shown"][0] == sizes["hidden"][0], sizes
    assert sizes["shown"][2] == sizes["hidden"][2], sizes
    assert sizes["hidden"][1] < sizes["shown"][1], sizes


def test_a_saved_figure_keeps_an_artist_that_reaches_past_it(tmp_path: Path) -> None:
    """A file of a plot holds every artist, thus a long label or an annotation is not cut.

    The page took the size of the figure, thus an artist outside it went. It takes the size of the
    artists now, which also leaves no border of white around the plot.
    """
    import pypdf
    from PIL import Image

    import artistools.plottools as pt

    figwidth, figheight = 3.0, 2.0
    sizes = {}
    for name, overflows in (("plain", False), ("overflowing", True)):
        fig, axis = plt.subplots(figsize=(figwidth, figheight), tight_layout={"pad": 0.2})
        axis.plot([0, 1], [0, 1])
        if overflows:
            # annotation_clip=False draws the text outside the axes, and outside the figure
            axis.annotate("A" * 30, xy=(0.5, 1.6), xycoords="axes fraction", annotation_clip=False, fontsize=14)

        outpath = tmp_path / f"{name}.png"
        pt.save_figure(fig, outpath)
        sizes[name] = Image.open(outpath).size

    # the figure of both is the same size, thus the file grows only because it holds the annotation
    assert sizes["overflowing"][1] > sizes["plain"][1], sizes

    # a pdf of a plot that fits carries no border: its page is the size of the artists and no more
    fig, axis = plt.subplots(figsize=(figwidth, figheight), tight_layout={"pad": 0.2})
    axis.plot([0, 1], [0, 1])
    pdfpath = tmp_path / "plot.pdf"
    pt.save_figure(fig, pdfpath)
    page = pypdf.PdfReader(pdfpath).pages[0].mediabox
    assert float(page.width) / 72.0 < figwidth, "the page must lose the border of the figure"
    assert float(page.height) / 72.0 < figheight, "the page must lose the border of the figure"


def test_a_gif_holds_the_largest_of_its_frames(tmp_path: Path) -> None:
    """Every frame of a gif keeps its content, whatever size the other frames take.

    A gif holds one canvas, and the first frame gave its size, thus a frame that is wider or taller
    lost what lay outside it.
    """
    from PIL import Image

    framepaths = []
    for index, figsize in enumerate(((3, 2), (4, 3))):
        fig, axis = plt.subplots(figsize=figsize)
        axis.plot([0, 1], [0, 1])
        framepath = tmp_path / f"frame{index}.png"
        fig.savefig(framepath)
        plt.close(fig)
        framepaths.append(framepath)

    widths, heights = zip(*(Image.open(framepath).size for framepath in framepaths), strict=True)
    assert len(set(widths)) > 1, "this test needs frames that differ in size"

    gifpath = tmp_path / "frames.gif"
    at.misc.write_gif(gifpath, framepaths, duration=200.0)

    assert Image.open(gifpath).size == (max(widths), max(heights))


def test_one_rule_finds_the_reference_data_of_each_kind(tmp_path: Path) -> None:
    """The light curves and the spectra hold reference data in folders of their own, under one rule.

    Each command carried its own copy of "look here, then in the folder of the package, and accept a
    compressed name", thus a change to that rule reached one command and not the other.
    """
    # the folder of the package holds the reference data of both kinds
    assert at.misc.find_reference_data_file("2003du_20031213_3219_8822_00.txt", "data/refspectra") is not None
    assert (
        at.misc.find_reference_data_file("AT2017gfo_smarttetal2017.txt", "data/lightcurves/bollightcurves") is not None
    )

    # a name that no folder holds gives None, and the kind of the data selects the folder
    assert (
        at.misc.find_reference_data_file("2003du_20031213_3219_8822_00.txt", "data/lightcurves/bollightcurves") is None
    )
    assert at.misc.find_reference_data_file("nosuchfile.txt", "data/refspectra") is None

    # a file of the working folder comes first, and a compressed name of it counts
    reffile = tmp_path / "myref.txt.xz"
    reffile.write_bytes(b"")
    assert at.misc.find_reference_data_file(tmp_path / "myref.txt", "data/refspectra") == reffile

    # a folder is no file of reference data, and neither is a name that no folder holds
    assert not at.misc.path_is_reference_data(tmp_path, "data/refspectra")
    assert not at.misc.path_is_reference_data(tmp_path / "nosuchfile.txt", "data/refspectra")


def test_reference_data_search_follows_the_working_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A relative name must not match after a change of the working folder.

    A cache held the full result. Thus the first answer kept a working folder that no longer
    applied, and a miss stayed None after the file appeared.
    """
    folder_with_file = tmp_path / "a"
    folder_with_file.mkdir()
    (folder_with_file / "myref.txt").write_bytes(b"")
    empty_folder = tmp_path / "b"
    empty_folder.mkdir()

    monkeypatch.chdir(empty_folder)
    assert at.misc.find_reference_data_file("myref.txt", "data/refspectra") is None

    monkeypatch.chdir(folder_with_file)
    assert at.misc.find_reference_data_file("myref.txt", "data/refspectra") == Path("myref.txt")

    monkeypatch.chdir(empty_folder)
    assert at.misc.find_reference_data_file("myref.txt", "data/refspectra") is None


def test_a_rejected_parquet_cache_gives_the_reason(tmp_path: Path) -> None:
    """A rejected cache must say which check failed, because a regeneration costs minutes.

    The message said only that the cache was not current. Thus a user could not see whether a new
    cache format version, a rewritten text file, or a damaged file caused the conversion.
    """
    from artistools.misc.parquetcache import MTIME_TOLERANCE_S

    cacheversion = 3
    mtime = 1000.0

    current = tmp_path / "current.parquet"
    at.misc.write_parquet_atomic(
        pl.DataFrame({"timestep": [0]}),
        current,
        metadata={"cacheversion": str(cacheversion), "textsource_mtime": str(mtime)},
    )
    pqmetadata, stalereason = at.misc.read_parquet_cache_metadata(current, cacheversion, mtime)
    assert stalereason is None
    assert pqmetadata is not None

    # with no text source, the function compares no times, but the version still applies. The estimator reader
    # skipped every check for such a cache, thus the columns of a new schema became zero
    assert at.misc.read_parquet_cache_metadata(current, cacheversion, None)[1] is None
    assert "cache format version" in str(at.misc.read_parquet_cache_metadata(current, cacheversion + 1, None)[1])
    # a reader of a new version can also read the older version, e.g. the packets cache of version 1
    assert at.misc.read_parquet_cache_metadata(current, cacheversion + 1, None, oldversions=(cacheversion,))[1] is None

    def get_reason(parquetfilepath: Path, textsource_mtime: float) -> str:
        pqmetadata, stalereason = at.misc.read_parquet_cache_metadata(parquetfilepath, cacheversion, textsource_mtime)
        assert pqmetadata is None
        assert stalereason is not None
        return stalereason

    # a file system can move the time of a file, even when the run wrote nothing. Thus a small
    # difference counts as the same time
    assert at.misc.read_parquet_cache_metadata(current, cacheversion, mtime + 6.0)[1] is None

    # a difference above the tolerance is a rewrite, in either direction
    assert "the text source changed" in str(
        at.misc.read_parquet_cache_metadata(current, cacheversion, mtime - MTIME_TOLERANCE_S - 10.0)[1]
    )

    # the text file changed after the run wrote the cache, thus the reason names both times
    changedmtime = mtime + MTIME_TOLERANCE_S + 10.0
    changedsource = get_reason(current, changedmtime)
    assert "the text source changed" in changedsource
    assert str(mtime) in changedsource
    assert str(changedmtime) in changedsource

    # a cache that holds no stamp is stale by default, because a rebuild of a cheap cache costs less
    # than a wrong number. Only a reader that gives accept_unstamped keeps it
    unstamped = tmp_path / "unstamped.parquet"
    at.misc.write_parquet_atomic(pl.DataFrame({"timestep": [0]}), unstamped)
    assert "no cacheversion stamp" in get_reason(unstamped, mtime)
    assert at.misc.read_parquet_cache_metadata(unstamped, cacheversion, mtime, accept_unstamped=True)[1] is None

    # a cache with a version but no time dates its text source in no way, thus it matches no time
    notime = tmp_path / "notime.parquet"
    at.misc.write_parquet_atomic(pl.DataFrame({"timestep": [0]}), notime, metadata={"cacheversion": str(cacheversion)})
    assert "the text source changed" in get_reason(notime, mtime)

    oldversion = tmp_path / "oldversion.parquet"
    at.misc.write_parquet_atomic(
        pl.DataFrame({"timestep": [0]}), oldversion, metadata={"cacheversion": "0", "textsource_mtime": str(mtime)}
    )
    assert f"version is 0, but this artistools version writes {cacheversion}" in get_reason(oldversion, mtime)

    unreadable = tmp_path / "unreadable.parquet"
    unreadable.write_bytes(b"not parquet")
    assert "not a readable parquet file" in get_reason(unreadable, mtime)

    assert get_reason(tmp_path / "nosuchfile.parquet", mtime) == "the file does not exist"


def test_a_stale_estimator_cache_does_not_hide_new_timesteps(tmp_path: Path) -> None:
    """A run that appends timesteps makes the batch cache stale, thus the text files answer.

    get_runfolder_timesteps read the first batch cache with no freshness check. Thus a plot during
    a run excluded the new timesteps of the folder.
    """
    from artistools.estimators import CACHEVERSION
    from artistools.misc.modelinfo import get_runfolder_timesteps

    stale_folder = tmp_path / "stale"
    stale_folder.mkdir()
    (stale_folder / "estimators_0000.out").write_text("timestep 0 header\n\ntimestep 1 header\n\n")
    at.misc.write_parquet_atomic(
        pl.DataFrame({"timestep": [0]}),
        stale_folder / "estimbatch00_0000_0000.out.parquet.tmp",
        metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": "1.0"},
    )
    assert get_runfolder_timesteps(stale_folder) == (0, 1)

    current_folder = tmp_path / "current"
    current_folder.mkdir()
    textfile = current_folder / "estimators_0000.out"
    textfile.write_text("timestep 0 header\n\ntimestep 1 header\n\n")
    at.misc.write_parquet_atomic(
        pl.DataFrame({"timestep": [0]}),
        current_folder / "estimbatch00_0000_0000.out.parquet.tmp",
        metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": str(textfile.stat().st_mtime)},
    )
    # the current cache answers, thus the extra timestep of the text file stays unread
    assert get_runfolder_timesteps(current_folder) == (0,)


def test_each_batch_cache_gives_the_timesteps_of_a_job_folder(tmp_path: Path) -> None:
    """The first batch cache can be of empty cells, or it can hold fewer timesteps than the next one.

    The function read the first batch cache alone. Thus it stopped with the error of an absent column, or the folder
    did not show its last timesteps. A copy of the user with the suffix .bak is not a cache.
    """
    from artistools.estimators import CACHEVERSION
    from artistools.misc.modelinfo import get_runfolder_timesteps
    from artistools.misc.modelinfo import get_runfolders

    for batchindex, dfcache in enumerate((
        pl.DataFrame(),
        pl.DataFrame({"timestep": [0]}),
        pl.DataFrame({"timestep": [0, 1]}),
    )):
        at.misc.write_parquet_atomic(
            dfcache,
            tmp_path / f"estimbatch{batchindex:02d}_{batchindex:04d}_{batchindex:04d}.out.parquet",
            metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": "1000.0"},
        )
    (tmp_path / "estimbatch00_0000_0000.out.parquet.bak").write_bytes(b"damaged")

    assert get_runfolder_timesteps(tmp_path) == (0, 1)
    # a numpy array has no truth value
    assert get_runfolders(tmp_path, timesteps=np.array([1, 2])) == [tmp_path]
    assert get_runfolders(tmp_path, timesteps=np.array([2])) == []


def test_add_cli_arg_helpers() -> None:
    """The shared argument helpers must define the standard flags and types."""
    parser = argparse.ArgumentParser()
    at.misc.addarg_modelpath(parser, multiplepaths=True, default=[])
    at.misc.addarg_output(parser, kind="file", default=Path("out.pdf"))
    at.misc.addarg_timestep(parser)
    at.misc.addarg_timedays(parser)
    at.misc.addarg_timeminmax(parser)
    at.misc.addarg_axislimits(parser, xmindefault=1000, xmaxdefault=2000)
    at.misc.addarg_seriesstyle(parser, colordefault=["C0", "C1"], include_linealpha=True)
    at.misc.addarg_figscale(parser, include_figwidthscale=True)
    at.misc.addarg_filter(parser)
    at.packets.core.addarg_maxpacketfiles(parser)

    args = parser.parse_args([
        "-modelpath",
        "model1",
        "model2",
        "-ts",
        "45-65",
        "-t",
        "50-100",
        "-colors",
        "red",
        "blue",
        "-o",
        "other.pdf",
        "-maxpacketsfiles",
        "5",
        "-xmin",
        "1500",
        "-filtersavgol",
        "5",
        "3",
    ])
    assert args.modelpath == [Path("model1"), Path("model2")]
    assert args.timestep == "45-65"
    assert args.timedays == "50-100"
    assert args.color == ["red", "blue"]
    assert args.outputfile == Path("other.pdf")
    assert args.maxpacketfiles == 5
    assert args.xmin == 1500
    assert args.filtersavgol == ["5", "3"]

    # the token default gives no value to its series, thus a list can give a value to a later series only
    styles = {"-label": "Two", "-colors": "blue", "-linewidth": "2", "-linealpha": "0.5", "-dashes": "5,2"}
    args = parser.parse_args([
        *(token for flag, value in {**styles, "-linestyle": ":"}.items() for token in (flag, "default", value))
    ])
    assert args.label == [None, "Two"]
    # the parser gives the colours C0 and C1 by default, thus a default entry takes the colour of its place
    assert args.color == ["C0", "blue"]
    assert args.linewidth == [None, 2.0]
    assert args.linealpha == [None, 0.5]
    assert args.dashes == [None, (5.0, 2.0)]
    assert args.linestyle == [None, ":"]
    with pytest.raises(SystemExit):
        parser.parse_args(["-linewidth", "thick"])


def test_add_cli_arg_helper_variants() -> None:
    """The non-default helper modes must reproduce the per-command argument shapes."""
    parser = argparse.ArgumentParser()
    at.misc.addarg_modelpath(parser, positional=True, multiplepaths=True, default=[])
    at.misc.addarg_timestep(parser, default=70)
    at.misc.addarg_timedays(parser, kind="float")
    at.misc.addarg_output(parser, kind="folder", default=Path())
    args = parser.parse_args(["model1", "-timestep", "12", "-timedays", "45.5"])
    assert args.modelpath == [Path("model1")]
    # -timestep holds the text that the user wrote, and get_single_timestep reads one timestep
    assert args.timestep == "12"
    assert args.timedays == pytest.approx(45.5)
    # one helper serves both kinds, thus the folder of a command is a Path as the file of one is
    assert args.outputfile == Path()
    assert args.outputkind == "folder"

    # a repeated flag joins with a comma, thus no occurrence takes the place of an earlier one
    parserrepeat = argparse.ArgumentParser()
    at.misc.addarg_timestep(parserrepeat, default=70)
    at.misc.addarg_modelgridindex(parserrepeat)
    argsrepeat = parserrepeat.parse_args(["-ts", "5", "-ts", "6", "-mgi", "3", "-mgi", "5-7"])
    assert argsrepeat.timestep == "5,6"
    assert argsrepeat.modelgridindex == [3, 5, 6, 7]
    # one occurrence replaces the default and does not join to it
    assert parserrepeat.parse_args(["-ts", "5"]).timestep == "5"


def test_the_cells_of_modelgridindex_are_a_list_from_every_source() -> None:
    """The parser, the default, and a keyword argument each give -modelgridindex as a sorted list of cells.

    The parser stored the text, thus each command expanded it again, and the defaults had four different types.
    """
    parser = argparse.ArgumentParser()
    at.misc.addarg_modelgridindex(parser, default=[0])
    assert parser.parse_args([]).modelgridindex == [0]
    assert parser.parse_args(["-cell", "7-9", "-mgi", "4", "-cell", "8"]).modelgridindex == [4, 7, 8, 9]

    for keywordvalue, expectedcells in ((5, [5]), ("0,2-3", [0, 2, 3]), ([6, 2], [2, 6])):
        keywordparser = argparse.ArgumentParser()
        at.misc.addarg_modelgridindex(keywordparser)
        at.misc.set_args_from_dict(keywordparser, {"cell": keywordvalue})
        assert keywordparser.parse_args([]).modelgridindex == expectedcells

    assert at.misc.general.format_range_list([9, 3, 4, 5, 7, 6, 12]) == "3-7,9,12"
    assert at.misc.parse_range_list(at.misc.general.format_range_list([-1, 0, 2])) == [-1, 0, 2]


def test_get_cell_list_takes_a_numpy_integer_and_rejects_a_float() -> None:
    """A numpy integer is one cell, and a float is an error, because a cell index is an integer.

    The function took only an int as a number, thus set() iterated a numpy integer and raised a TypeError.
    """
    assert at.misc.cliutils.get_cell_list(np.int64(5)) == [5]
    assert at.misc.cliutils.get_cell_list(np.array([7, 3])) == [3, 7]
    assert at.misc.cliutils.get_cell_list([np.int32(4), "6-7"]) == [4, 6, 7]
    with pytest.raises(TypeError):
        at.misc.cliutils.get_cell_list(5.0)  # ty:ignore[invalid-argument-type]  # pyrefly: ignore[bad-argument-type]


def test_the_old_spelling_of_the_phi_average_sets_the_phi_average(capsys: pytest.CaptureFixture[str]) -> None:
    """--average_every_tenth_viewing_angle sets average_over_phi_angle, thus no command copies it to that dest."""
    parser = argparse.ArgumentParser()
    at.misc.addarg_viewingangle(parser)
    args = parser.parse_args(["--average_every_tenth_viewing_angle"])
    assert args.average_over_phi_angle
    assert not hasattr(args, "average_every_tenth_viewing_angle")
    assert "is deprecated" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parser.parse_args(["--average_every_tenth_viewing_angle", "--average_over_theta_angle"])


def test_set_args_from_dict_keeps_one_dash_pattern_as_one_series() -> None:
    """A dash pattern from the Python API must give one series, also after the type of -dashes became a wrapper."""
    parser = argparse.ArgumentParser()
    at.lightcurve.addargs(parser)
    at.misc.set_args_from_dict(parser, {"dashes": (5, 2)})
    assert parser.parse_args([]).dashes == [(5, 2)]
    at.misc.set_args_from_dict(parser, {"dashes": [(5, 2), (1, 1)]})
    assert parser.parse_args([]).dashes == [(5, 2), (1, 1)]


def test_set_args_from_dict_does_not_mutate_caller() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-outputfile", "-o", type=Path)
    kwargs = {"o": "somefile.pdf"}
    at.misc.set_args_from_dict(parser, kwargs)
    assert kwargs == {"o": "somefile.pdf"}
    assert parser.parse_args([]).outputfile == Path("somefile.pdf")

    with pytest.raises(ValueError, match="badargname"):
        at.misc.set_args_from_dict(parser, {"badargname": 1})


# --- commandoutput.py (print_saved) ------------------------------------------------------------


def test_print_saved(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """print_saved must emit a runnable open command with a path relative to the working directory."""
    monkeypatch.chdir(tmp_path)

    at.misc.print_saved(tmp_path / "subdir" / "out.pdf")
    opencommand = "open" if sys.platform == "darwin" else "xdg-open"
    assert capsys.readouterr().out == f"{opencommand} subdir/out.pdf\n"

    at.misc.print_saved("out.pdf")
    assert capsys.readouterr().out == f"{opencommand} out.pdf\n"

    at.misc.print_saved(tmp_path / "subdir" / ".." / "out.pdf")
    assert capsys.readouterr().out == f"{opencommand} out.pdf\n"

    at.misc.print_saved(tmp_path / "with space.pdf")
    assert capsys.readouterr().out == f"{opencommand} 'with space.pdf'\n"

    # a file outside the working folder gave a chain of "..", which is longer than the full path
    farpath = Path("/figure.pdf").resolve()
    at.misc.print_saved(farpath)
    assert capsys.readouterr().out == f"{opencommand} {farpath}\n"

    # each platform gets its own verb, thus a run on one of them covers the lines of the others.
    # cmd.exe reads the first quoted argument of start as the title of a window, thus an empty title
    # stands in front of the path there
    for platform, verb, line in (
        ("darwin", "open", "open out.pdf"),
        ("linux", "xdg-open", "xdg-open out.pdf"),
        ("win32", "start", 'start "" out.pdf'),
    ):
        monkeypatch.setattr(sys, "platform", platform)
        assert at.misc.commandoutput.get_open_command() == verb
        at.misc.print_saved("out.pdf")
        assert capsys.readouterr().out == f"{line}\n"

    # a name that holds a space takes the quotation marks that the platform reads
    monkeypatch.setattr(sys, "platform", "win32")
    at.misc.print_saved("with space.pdf")
    assert capsys.readouterr().out == 'start "" "with space.pdf"\n'

    monkeypatch.setattr(sys, "platform", "linux")
    at.misc.print_saved("with space.pdf")
    assert capsys.readouterr().out == "xdg-open 'with space.pdf'\n"


def test_the_positional_items_read_the_folder_last(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Every command that takes positional items reads the ARTIS folder as the last one."""
    (tmp_path / "mymodel").mkdir()
    monkeypatch.chdir(tmp_path)

    def parse(argsraw: list[str]) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        at.misc.addarg_positional_items(parser, dest="items", metavar="item", helptext="items")
        at.misc.addarg_modelpath(parser)  # the default of None shows that the user named no folder
        args = parser.parse_args(argsraw)
        at.misc.resolve_positional_modelpath(args, "items")

        return args

    args = parse(["Te", "TR", "mymodel"])
    assert args.modelpath == Path("mymodel")
    assert args.items == ["Te", "TR"]

    # host:model and host:~/model name one remote model, and the comparison gave "two different models"
    args = argparse.Namespace(items=["Te", "testhost:model"], modelpath=Path("testhost:model"))
    assert at.misc.resolve_positional_modelpath(args, "items") == ["Te"]

    # no folder at the end leaves every item, and the working folder stays the default
    args = parse(["Te", "TR"])
    assert args.modelpath == Path()
    assert args.items == ["Te", "TR"]

    # a path before the last item names a folder in the wrong place
    (tmp_path / "models").mkdir()
    with pytest.raises(SystemExit):
        parse(["models/mymodel", "Te"])

    # a name that has a separator but no parent folder is an item, e.g. heating_dep/total_dep
    args = parse(["heating_dep/total_dep"])
    assert args.items == ["heating_dep/total_dep"]

    # a bare name that holds an ARTIS model is a folder that the user wrote too early
    (tmp_path / "mymodel" / "input.txt").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        parse(["mymodel", "Te"])

    # a folder that holds no model keeps the meaning of the item, e.g. a folder of the name of a variable
    (tmp_path / "Te").mkdir()
    args = parse(["Te", "TR"])
    assert args.items == ["Te", "TR"]


def test_artis_subfolders_names_the_models_of_a_folder(tmp_path: Path) -> None:
    """A folder that holds input.txt is a model folder, thus an error can name the model folders that are near."""
    for name in ("model1", "model2"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "input.txt").write_text("", encoding="utf-8")
    (tmp_path / "notamodel").mkdir()

    assert at.misc.artis_subfolders(tmp_path) == ["model1", "model2"]
    assert at.misc.artis_subfolders(tmp_path / "absent") == []
    assert at.misc.folder_is_artis_model(tmp_path / "model1")
    assert not at.misc.folder_is_artis_model(tmp_path / "notamodel")


# --- fileio.py ---------------------------------------------------------------------------------


def test_zopen_zopenpl(tmp_path: Path) -> None:
    # plaintext with no compressed sibling
    (tmp_path / "plain.txt").write_text("plain contents\n")
    # gzip and xz siblings, addressed by their bare name
    with gzip.open(tmp_path / "gz.txt.gz", "wt", encoding="utf-8") as f:
        f.write("gzip contents\n")
    with lzma.open(tmp_path / "xz.txt.xz", "wt", encoding="utf-8") as f:
        f.write("xz contents\n")

    with at.zopen(tmp_path / "plain.txt") as f:
        assert f.read() == "plain contents\n"
    # bare name resolves to the compressed sibling
    with at.zopen(tmp_path / "gz.txt") as f:
        assert f.read() == "gzip contents\n"
    with at.zopen(tmp_path / "xz.txt") as f:
        assert f.read() == "xz contents\n"

    # zopenpl returns a Path for formats polars can read directly (uncompressed and .gz)...
    assert at.misc.zopenpl(tmp_path / "plain.txt") == tmp_path / "plain.txt"
    assert at.misc.zopenpl(tmp_path / "gz.txt") == tmp_path / "gz.txt.gz"
    # ...but an opened file object for .xz
    result_xz = at.misc.zopenpl(tmp_path / "xz.txt")
    assert not isinstance(result_xz, Path)
    with result_xz as f:
        assert f.read().decode("utf-8") == "xz contents\n"


def test_zopen_does_not_let_a_stale_compressed_sibling_shadow_a_named_file(tmp_path: Path) -> None:
    """A stale compressed sibling never shadows a freshly written uncompressed file."""
    (tmp_path / "both.txt").write_text("fresh contents\n")
    with gzip.open(tmp_path / "both.txt.gz", "wt", encoding="utf-8") as f:
        f.write("stale contents\n")

    # the named file wins, thus re-running the simulation is enough to change what a plot shows
    with at.zopen(tmp_path / "both.txt") as f:
        assert f.read() == "fresh contents\n"

    # zopenpl applies the same precedence, so the two readers never disagree about which file to read
    assert at.misc.zopenpl(tmp_path / "both.txt") == tmp_path / "both.txt"

    # with the plain file gone, the compressed sibling is used after all
    (tmp_path / "both.txt").unlink()
    with at.zopen(tmp_path / "both.txt") as f:
        assert f.read() == "stale contents\n"
    assert at.misc.zopenpl(tmp_path / "both.txt") == tmp_path / "both.txt.gz"

    # a compressed file addressed by its own name is decompressed, not opened raw
    with at.zopen(tmp_path / "both.txt.gz") as f:
        assert f.read() == "stale contents\n"

    # a name with no file and no compressed sibling reports the name the caller asked for
    with pytest.raises(FileNotFoundError):
        at.zopen(tmp_path / "absent.txt")


def test_read_wsv(tmp_path: Path) -> None:
    """Columns aligned with variable whitespace parse correctly, with comments and blank lines removed."""
    filepath = tmp_path / "aligned.txt"
    filepath.write_text("# file header comment\n  colA   colB  colC\n1    2.5  x # inline comment\n\n 4\t5\ty\n")

    df = at.misc.read_wsv(filepath, comment_prefix="#")
    pltest.assert_frame_equal(df, pl.DataFrame({"colA": [1, 4], "colB": [2.5, 5.0], "colC": ["x", "y"]}))

    # skip_rows applies before comment handling, and new_columns names a headerless read
    df_noheader = at.misc.read_wsv(
        filepath, has_header=False, skip_rows=2, new_columns=["a", "b", "c"], comment_prefix="#"
    )
    assert df_noheader.columns == ["a", "b", "c"]
    assert df_noheader.height == 2

    # a compressed file is read transparently
    with gzip.open(tmp_path / "data.txt.gz", "wt", encoding="utf-8") as f:
        f.write("p   q\n1   2\n")
    pltest.assert_frame_equal(at.misc.read_wsv(tmp_path / "data.txt"), pl.DataFrame({"p": [1], "q": [2]}))

    # trailing whitespace on every line must not become a trailing null column
    (tmp_path / "trailing.txt").write_text("colA colB  \n1 2 \n3 4 \t\n", encoding="utf-8")
    pltest.assert_frame_equal(
        at.misc.read_wsv(tmp_path / "trailing.txt"), pl.DataFrame({"colA": [1, 3], "colB": [2, 4]})
    )

    # a name-based projection parses only the requested columns, in the requested order
    dfprojected = at.misc.read_wsv(
        tmp_path / "aligned.txt",
        has_header=False,
        skip_rows=2,
        new_columns=["a", "b", "c"],
        columns=["c", "a"],
        comment_prefix="#",
    )
    assert dfprojected.columns == ["c", "a"]
    assert dfprojected["a"].to_list() == [1, 4]
    assert dfprojected["c"].to_list() == ["x", "y"]


def test_read_wsv_keeps_the_lines_of_the_line_filter(tmp_path: Path) -> None:
    """A line filter keeps the header line and the selected rows of the raw text, before the parse."""
    filepath = tmp_path / "rows.txt"
    filepath.write_text("timestep modelgridindex value\n0 1 1.5\n0  2 2.5\n1 2 3.5\n", encoding="utf-8")

    line = pl.col("line")
    dfout = at.misc.read_wsv(filepath, line_filter=line.str.starts_with("timestep ") | line.str.contains("^0 +2 "))
    assert dfout.columns == ["timestep", "modelgridindex", "value"]
    assert dfout["value"].to_list() == pytest.approx([2.5])


def test_read_wsv_whitespace_runs(tmp_path: Path) -> None:
    """A run of ASCII whitespace between two fields acts as a single separator."""
    filepath = tmp_path / "whitespace.txt"
    # line 3 holds whitespace only, and line 5 holds a carriage return between two fields
    filepath.write_bytes(b"a\t\tb   c\r\n 1 \t 2\t\t\t3 \r\n\t \r\n4\t5     6\r\n7 8\r9\n")

    df = at.misc.read_wsv(filepath)
    pltest.assert_frame_equal(df, pl.DataFrame({"a": [1, 4, 7], "b": [2, 5, 8], "c": [3, 6, 9]}))

    # a no-break space is not ASCII whitespace, thus it must stay inside its field
    (tmp_path / "nbsp.txt").write_bytes("ion pop\nFe\u00a0II 1.0\n".encode())
    dfnbsp = at.misc.read_wsv(tmp_path / "nbsp.txt")
    assert dfnbsp.columns == ["ion", "pop"]
    assert dfnbsp["ion"].to_list() == ["Fe\u00a0II"]

    # a compressed file gives the same result, including an xz file, which polars cannot read itself
    with lzma.open(tmp_path / "whitespace_xz.txt.xz", "wb") as f:
        f.write(filepath.read_bytes())
    pltest.assert_frame_equal(at.misc.read_wsv(tmp_path / "whitespace_xz.txt"), df)


def test_read_wsv_invalid_utf8(tmp_path: Path) -> None:
    """A byte that is not valid UTF-8 stops the read, unless a comment holds it."""
    # a comment of a file from a different source can hold e.g. a degree sign in Latin-1
    (tmp_path / "latin1comment.txt").write_bytes(b"colA colB\n1 2   # 30\xb0C\n3 4\n")
    pltest.assert_frame_equal(
        at.misc.read_wsv(tmp_path / "latin1comment.txt", comment_prefix="#"),
        pl.DataFrame({"colA": [1, 3], "colB": [2, 4]}),
    )

    # the header comment holds the column names, thus it must take a bad byte as the other comments do
    (tmp_path / "latin1header.txt").write_bytes(b"# t_days mag_30\xb0C\n1.0 2.0\n")
    dfheader = at.misc.read_wsv(tmp_path / "latin1header.txt", header_from_comment=True, comment_prefix="#")
    assert dfheader.columns == ["t_days", "mag_30\ufffdC"]
    assert dfheader["t_days"].to_list() == [1.0]

    # the same byte in the data of a column gives an error, and not a value that holds bad text
    (tmp_path / "latin1data.txt").write_bytes(b"colA colB\n1 2\n3 4\xb0\n")
    with pytest.raises(pl.exceptions.ComputeError):
        at.misc.read_wsv(tmp_path / "latin1data.txt", comment_prefix="#")

    # a column can hold the replacement character as data, even when a comment holds a bad byte. The
    # check reads the bytes, thus it tells the two apart
    (tmp_path / "mixed.txt").write_bytes("colA name\n1 x\ufffdy  # 30".encode() + b"\xb0C\n2 z\n")
    dfmixed = at.misc.read_wsv(tmp_path / "mixed.txt", comment_prefix="#")
    assert dfmixed["name"].to_list() == ["x\ufffdy", "z"]


def test_read_wsv_no_data(tmp_path: Path) -> None:
    """A file that holds no data raises a polars error that names the file."""
    for filename, contents in (("empty.txt", b""), ("comments.txt", b"# only a comment\n")):
        filepath = tmp_path / filename
        filepath.write_bytes(contents)

        with pytest.raises(pl.exceptions.PolarsError) as excinfo:
            at.misc.read_wsv(filepath, comment_prefix="#")

        assert any(str(filepath) in note for note in excinfo.value.__notes__ or [])


def test_read_wsv_prefers_uncompressed_file(tmp_path: Path) -> None:
    """A freshly written uncompressed file must win over a stale compressed sibling of the same name."""
    (tmp_path / "f.txt").write_text("v\n2\n", encoding="utf-8")
    with gzip.open(tmp_path / "f.txt.gz", "wt", encoding="utf-8") as f:
        f.write("v\n1\n")

    assert at.misc.read_wsv(tmp_path / "f.txt")["v"].to_list() == [2]

    # the header comment is read through a second open, which must apply the same precedence: reading it
    # from the stale sibling would label the fresh data with the stale column names
    (tmp_path / "h.txt").write_text("# freshA freshB\n1 2\n", encoding="utf-8")
    with gzip.open(tmp_path / "h.txt.gz", "wt", encoding="utf-8") as f:
        f.write("# staleX staleY\n9 9\n")

    dfheader = at.misc.read_wsv(tmp_path / "h.txt", header_from_comment=True, comment_prefix="#")
    pltest.assert_frame_equal(dfheader, pl.DataFrame({"freshA": [1], "freshB": [2]}))


def test_read_wsv_takes_the_header_comment_after_a_citation(tmp_path: Path) -> None:
    """A bolometric reference light curve can start with a citation, and its column names come in the next comment.

    The first comment gave the names. A citation of 7 words gave a SchemaError for the 4 columns of the data.
    """
    filepath = tmp_path / "bol.txt"
    filepath.write_text(
        "# Waxman et al. (2018), MNRAS 481, 3423\n"
        "#time_days luminosity_erg/s luminosity_errminus_erg/s luminosity_errplus_erg/s\n"
        "0.5 7.82e41 9.6e40 2.9e40\n"
    )
    dfdata = at.misc.read_wsv(filepath, has_header=False, comment_prefix="#", header_from_comment=True)
    assert dfdata.columns == ["time_days", "luminosity_erg/s", "luminosity_errminus_erg/s", "luminosity_errplus_erg/s"]

    # a line of units after the names has the same count of words, and the names come first
    filepath.write_text("# Waxman et al. (2018), MNRAS 481, 3423\n#time_days lum\n#days erg/s\n1 2\n")
    assert at.misc.read_wsv(filepath, comment_prefix="#", header_from_comment=True).columns == ["time_days", "lum"]

    # a first comment with the count of the columns gives the names, also when a later comment has the same count
    filepath.write_text("#a b\n#c d\n1 2\n")
    assert at.misc.read_wsv(filepath, comment_prefix="#", header_from_comment=True).columns == ["a", "b"]

    # a blank line above the names made the first row of the data the header
    filepath.write_text("\n# a b\n1 2\n3 4\n")
    dfdata = at.misc.read_wsv(filepath, comment_prefix="#", header_from_comment=True)
    pltest.assert_frame_equal(dfdata, pl.DataFrame({"a": [1, 3], "b": [2, 4]}))


def test_read_wsv_all_null_inference_sample(tmp_path: Path) -> None:
    """A column whose first 10000 rows are all null tokens must still infer as numeric from the later rows."""
    filepath = tmp_path / "nullsample.txt"
    nnullrows = 12000  # more rows than the schema inference sample
    filepath.write_text("a b\n" + "".join(f"{i} nan\n" for i in range(nnullrows)) + f"{nnullrows} 3.5\n")

    df = at.misc.read_wsv(filepath)
    assert df["b"].dtype == pl.Float64
    assert df["b"].item(-1) == pytest.approx(3.5)
    assert df["b"].null_count() == nnullrows


def test_read_wsv_late_type_change(tmp_path: Path) -> None:
    """A column that turns from integer to float beyond the schema inference sample is read as floats."""
    filepath = tmp_path / "latefloat.txt"
    nintrows = 20000  # more rows than the schema inference sample
    filepath.write_text("a b\n" + "".join(f"{i} 1\n" for i in range(nintrows)) + f"{nintrows} 2.5\n")

    df = at.misc.read_wsv(filepath)
    assert df["b"].dtype == pl.Float64
    assert df["b"].item(-1) == pytest.approx(2.5)
    assert df.height == nintrows + 1


def test_firstexisting_anyexist(tmp_path: Path) -> None:
    # first existing entry in the list wins
    firstdir = tmp_path / "first"
    firstdir.mkdir()
    (firstdir / "a.txt").write_text("a")
    (firstdir / "b.txt").write_text("b")
    assert at.firstexisting(["a.txt", "b.txt"], folder=firstdir) == firstdir / "a.txt"
    assert at.firstexisting(["missing.txt", "b.txt"], folder=firstdir) == firstdir / "b.txt"

    # search one level into subfolders
    subdir = tmp_path / "sub"
    (subdir / "nested").mkdir(parents=True)
    (subdir / "nested" / "deep.txt").write_text("deep")
    assert at.firstexisting(["deep.txt"], folder=subdir) == subdir / "nested" / "deep.txt"

    # tryzipped locates a compressed variant
    zipdir = tmp_path / "zipped"
    zipdir.mkdir()
    (zipdir / "data.txt.xz").write_text("compressed")
    assert at.firstexisting(["data.txt"], folder=zipdir, tryzipped=True) == zipdir / "data.txt.xz"

    # nothing found raises with a helpful message
    with pytest.raises(FileNotFoundError, match="None of these files exist"):
        at.firstexisting(["nope.txt"], folder=zipdir)

    # firstexisting_or_none returns the path if found, else None
    assert at.misc.firstexisting_or_none(["a.txt"], folder=firstdir) == firstdir / "a.txt"
    assert at.misc.firstexisting_or_none(["nope.txt"], folder=firstdir) is None


def test_firstexisting_and_the_packets_cache_take_one_folder_order(tmp_path: Path) -> None:
    """The reader and the freshness check of the packets cache must take the file from one folder.

    firstexisting sorted the paths of the files, thus run2/x came before run/x, but the check sorted the
    folders. The cache then took the time stamp of a file that the conversion did not read.
    """
    from artistools.packets.core import select_packets_textfolder

    for foldername, mtime in (("run", 1000.0), ("run2", 2000.0)):
        (tmp_path / foldername).mkdir()
        packetsfile = tmp_path / foldername / "packets00_0000.out"
        packetsfile.write_text("")
        os.utime(packetsfile, (mtime, mtime))

    assert at.firstexisting("packets00_0000.out", folder=tmp_path) == tmp_path / "run" / "packets00_0000.out"
    assert select_packets_textfolder(tmp_path, nranks=1, virtual=False, folderlistings={})[0] == tmp_path / "run"


def test_firstexisting_with_an_absolute_path(tmp_path: Path) -> None:
    """An absolute path is not below the default folder, but the message must not raise a ValueError."""
    (tmp_path / "here.txt").write_text("here")
    assert at.firstexisting(tmp_path / "here.txt") == tmp_path / "here.txt"

    missingpath = tmp_path / "notafile.txt"
    with pytest.raises(FileNotFoundError, match=str(missingpath)):
        at.firstexisting(missingpath)

    assert at.misc.firstexisting_or_none(missingpath) is None


def test_firstexisting_sends_a_str_remote_folder_to_the_host(tmp_path: Path) -> None:
    """A str folder of the form host:path must go to the host, as a Path folder does.

    on_model_host did not convert a str folder. Thus a str folder stayed local, and the search did not find the file
    on the host. The substitute of the transport runs the reader of the server in this process.
    """
    (tmp_path / "spec.out").write_text("0\n", encoding="utf-8")
    remotefolder = f"testhost:{tmp_path}"
    hosts: list[str] = []

    def call_in_this_process(
        host: str, modulename: str, qualname: str, args: tuple[t.Any, ...], kwargs: dict[str, t.Any]
    ) -> Path:
        hosts.append(host)
        return Path(f"{host}:{remote.get_server_function(modulename, qualname)(*args, **kwargs)}")

    with mock.patch.object(remote, "call_on_host", side_effect=call_in_this_process):
        foundpaths = [
            at.misc.firstexisting_or_none("spec.out", folder=folder) for folder in (remotefolder, Path(remotefolder))
        ]
        foundpaths.append(at.firstexisting("spec.out", folder=remotefolder))

    assert foundpaths == [Path(remotefolder, "spec.out")] * 3
    assert hosts == ["testhost"] * 3


def test_readers_send_a_str_remote_modelpath_to_the_host() -> None:
    """A reader must send a str model path of the form host:path to the host, as it sends a Path.

    on_model_host found a remote path only in a Path argument. Thus the reader ran on the client with the str, and it
    stopped with an error, e.g. the ValueError of check_local_path.
    """
    from artistools.lightcurve import scan_lightcurve_from_packets
    from artistools.spectra import make_virtual_spectra_summed_file
    from artistools.spectra import scan_spectra_from_packets
    from artistools.spectra.core import get_default_radialvelocity_shells

    # the model does not exist, thus a reader that runs on the client cannot write a file
    remotemodel = "testhost:/nonexistent_model"
    # a str of a different parameter can be a label of the form name:text, thus it must stay a str
    readers: list[tuple[t.Any, dict[str, t.Any]]] = [
        (scan_lightcurve_from_packets, {"escape_type": "name:text"}),
        (scan_spectra_from_packets, {"timelowdays": 1.0, "timehighdays": 2.0}),
        (make_virtual_spectra_summed_file, {}),
        (get_default_radialvelocity_shells, {}),
    ]
    reply = object()
    for reader, otherkwargs in readers:
        with mock.patch.object(remote, "call_on_host", return_value=reply) as mockcall:
            for modelpath in (remotemodel, Path(remotemodel)):
                assert reader(modelpath, **otherkwargs) is reply
                assert reader(modelpath=modelpath, **otherkwargs) is reply

        strpositional, strkeyword, pathpositional, pathkeyword = (call.args for call in mockcall.call_args_list)
        assert strpositional == pathpositional
        assert strkeyword == pathkeyword
        host, _, qualname, serverargs, serverkwargs = strpositional
        assert (host, qualname) == ("testhost", reader.__qualname__)
        assert serverargs == (Path("/nonexistent_model"),)
        assert serverkwargs == otherkwargs
        assert strkeyword[4] == {"modelpath": Path("/nonexistent_model"), **otherkwargs}


def test_get_file_metadata(tmp_path: Path) -> None:
    # r_v is derived from a_v and e_bminusv
    (tmp_path / "rv.txt").write_text("data")
    (tmp_path / "rv.txt.meta.yml").write_text("a_v: 1.0\ne_bminusv: 0.5\n")
    assert at.misc.get_file_metadata(tmp_path / "rv.txt")["r_v"] == pytest.approx(2.0)

    # a_v is derived from e_bminusv and r_v
    (tmp_path / "av.txt").write_text("data")
    (tmp_path / "av.txt.meta.yml").write_text("e_bminusv: 0.4\nr_v: 3.0\n")
    assert at.misc.get_file_metadata(tmp_path / "av.txt")["a_v"] == pytest.approx(1.2)

    # e_bminusv is derived from a_v and r_v
    (tmp_path / "ebv.txt").write_text("data")
    (tmp_path / "ebv.txt.meta.yml").write_text("a_v: 2.0\nr_v: 4.0\n")
    assert at.misc.get_file_metadata(tmp_path / "ebv.txt")["e_bminusv"] == pytest.approx(0.5)

    # a source with no extinction gives no R_V. The division gave a ZeroDivisionError, also for a caller of the label
    (tmp_path / "noext.txt").write_text("data")
    (tmp_path / "noext.txt.meta.yml").write_text("label: no extinction\na_v: 0\ne_bminusv: 0\n")
    assert "r_v" not in at.misc.get_file_metadata(tmp_path / "noext.txt")

    # the extinction law divides by R_V, thus an r_v of zero gave a flux of infinity. An a_v alone gives no R_V
    (tmp_path / "zerorv.txt.meta.yml").write_text("a_v: 1.0\nr_v: 0\n")
    assert at.misc.get_file_metadata(tmp_path / "zerorv.txt") == {"a_v": 1.0}

    # an a_v of zero gave an r_v of zero, and the extinction law then gave a flux of NaN
    (tmp_path / "zeroav.txt.meta.yml").write_text("a_v: 0\ne_bminusv: 0.3\n")
    assert "r_v" not in at.misc.get_file_metadata(tmp_path / "zeroav.txt")

    # no metadata file present -> empty dict
    (tmp_path / "nometa.txt").write_text("data")
    assert at.misc.get_file_metadata(tmp_path / "nometa.txt") == {}

    # YAML 1.1 reads a number with an exponent and no dot as a string, and the magnitude of a light curve then failed
    (tmp_path / "exponent.txt.meta.yml").write_text("dist_mpc: 4e1\nz: -1E-3\n", encoding="utf-8")
    assert at.misc.get_file_metadata(tmp_path / "exponent.txt") == {"dist_mpc": 40.0, "z": -0.001}

    (tmp_path / "scalar.txt.meta.yml").write_text("a scalar\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        at.misc.get_file_metadata(tmp_path / "scalar.txt")


def test_get_file_metadata_reads_an_edited_metadata_file(tmp_path: Path) -> None:
    """A viewer kept the old metadata after a user edited a metadata file, until the process stopped.

    The two edits have the same size and can have the same modification time, thus only the text tells them apart.
    """
    metafile = tmp_path / "spec.txt.meta.yml"
    metafile.write_text("z: 0.01\n", encoding="utf-8")
    assert at.misc.get_file_metadata(tmp_path / "spec.txt")["z"] == pytest.approx(0.01)

    metafile.write_text("z: 0.02\n", encoding="utf-8")
    assert at.misc.get_file_metadata(tmp_path / "spec.txt")["z"] == pytest.approx(0.02)


def test_write_parquet_atomic_names_a_read_only_mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A read-only mount gives errno EROFS, which is no PermissionError, thus the message came as a traceback."""
    import errno
    import tempfile

    def readonly_mkstemp(*_args: t.Any, **_kwargs: t.Any) -> tuple[int, str]:
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(tempfile, "mkstemp", readonly_mkstemp)
    with pytest.raises(PermissionError, match="is read-only"):
        at.misc.write_parquet_atomic(pl.DataFrame({"a": [1]}), tmp_path / "out.parquet")


def test_write_parquet_atomic_temp_file_is_invisible_to_globs(tmp_path: Path) -> None:
    """A reader globbing for the destination name must not pick up the in-flight temporary file."""
    # get_runfolder_timesteps() scans the first match of this pattern, so a match on the temporary means
    # reading a file that is empty, half-written, or already renamed away
    parquetpath = tmp_path / "estimbatch00_0000_0000.out.parquet.tmp"
    seen_midwrite: list[str] = []
    real_sink_parquet = pl.LazyFrame.sink_parquet

    def spy_sink_parquet(self: pl.LazyFrame, path: t.Any, **kwargs: t.Any) -> t.Any:
        seen_midwrite.extend(p.name for p in tmp_path.glob("estimbatch*.out.parquet*"))
        return real_sink_parquet(self, path, **kwargs)

    with mock.patch.object(pl.LazyFrame, "sink_parquet", spy_sink_parquet):
        at.misc.write_parquet_atomic(pl.DataFrame({"timestep": [0, 1]}), parquetpath)

    assert not seen_midwrite, f"a concurrent reader would have globbed the in-flight temporary file {seen_midwrite}"
    assert pl.read_parquet(parquetpath)["timestep"].to_list() == [0, 1]


def test_write_parquet_atomic_is_readable_in_a_shared_directory(tmp_path: Path) -> None:
    """A cache written into a group-shared model directory must not inherit mkstemp's private 0600 mode."""
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o775)  # chmod, not mkdir(mode=...), which the process umask would mask off
    parquetpath = shared / "out.parquet"

    at.misc.write_parquet_atomic(pl.DataFrame({"a": [1]}), parquetpath)
    assert parquetpath.stat().st_mode & 0o777 == 0o664

    # a private directory must stay private, and rewriting keeps whatever mode the destination already had
    private = tmp_path / "private"
    private.mkdir()
    private.chmod(0o700)
    privatepath = private / "out.parquet"
    at.misc.write_parquet_atomic(pl.DataFrame({"a": [1]}), privatepath)
    assert privatepath.stat().st_mode & 0o777 == 0o600

    privatepath.chmod(0o640)
    at.misc.write_parquet_atomic(pl.DataFrame({"a": [2]}), privatepath, replaces=at.misc.get_file_identity(privatepath))
    assert privatepath.stat().st_mode & 0o777 == 0o640
    assert pl.read_parquet(privatepath)["a"].item() == 2


def test_write_parquet_atomic_keeps_a_concurrently_written_file(tmp_path: Path) -> None:
    """A cache another process finished first is kept, because a reader may already be streaming it.

    polars opens a parquet file again by its path between reading the metadata and reading the row groups,
    so renaming a second copy of the same data onto the path makes every scan in progress read the new file
    with the offsets of the old one.
    """
    parquetpath = tmp_path / "batch.out.parquet.tmp"
    theirs = pl.DataFrame({"a": [1, 2, 3]})
    real_sink_parquet = pl.LazyFrame.sink_parquet

    def sink_parquet_after_another_process_finished(self: pl.LazyFrame, path: t.Any, **kwargs: t.Any) -> t.Any:
        result = real_sink_parquet(self, path, **kwargs)
        # the other process finishes while this one writes, so the destination appears from nowhere.
        # DataFrame.write_parquet() would re-enter the patched method
        real_sink_parquet(theirs.lazy(), parquetpath)
        return result

    with mock.patch.object(pl.LazyFrame, "sink_parquet", sink_parquet_after_another_process_finished):
        at.misc.write_parquet_atomic(pl.DataFrame({"a": [4, 5, 6]}), parquetpath)

    assert pl.read_parquet(parquetpath)["a"].to_list() == [1, 2, 3], "the file a reader may hold was replaced"
    assert list(tmp_path.glob("*.partial*")) == []


def test_write_parquet_atomic_replaces_an_outdated_file(tmp_path: Path) -> None:
    """The file whose identity the caller passes as replaces gets replaced, since its data is out of date."""
    parquetpath = tmp_path / "batch.out.parquet.tmp"
    pl.DataFrame({"a": [1, 2, 3]}).write_parquet(parquetpath)

    at.misc.write_parquet_atomic(
        pl.DataFrame({"a": [4, 5, 6]}), parquetpath, replaces=at.misc.get_file_identity(parquetpath)
    )

    assert pl.read_parquet(parquetpath)["a"].to_list() == [4, 5, 6]
    assert list(tmp_path.glob("*.partial*")) == []

    # without replaces, an existing file is kept: this write does not claim to supersede anything
    at.misc.write_parquet_atomic(pl.DataFrame({"a": [7, 8, 9]}), parquetpath)
    assert pl.read_parquet(parquetpath)["a"].to_list() == [4, 5, 6]


def test_write_parquet_atomic_replaces_only_the_file_found_outdated(tmp_path: Path) -> None:
    """A rival that already replaced the out-of-date file is kept, whenever this writer started.

    The identity comes from the stat that showed the caller its cache was out of date. Taking it at the
    start of the write instead would snapshot the rival's fresh file as the one to replace, and rename over
    it while a reader scans it.
    """
    parquetpath = tmp_path / "batch.out.parquet.tmp"
    pl.DataFrame({"a": [1, 2, 3]}).write_parquet(parquetpath)
    outdated = at.misc.get_file_identity(parquetpath)

    # the rival reads the same inputs and finishes its replacement first
    pl.DataFrame({"a": [4, 5, 6]}).write_parquet(tmp_path / "rival")
    (tmp_path / "rival").replace(parquetpath)
    rival = at.misc.get_file_identity(parquetpath)

    at.misc.write_parquet_atomic(pl.DataFrame({"a": [4, 5, 6]}), parquetpath, replaces=outdated)

    # tmpfs does not give the freed inode of the outdated file to the next file. A comparison with that inode thus
    # passed there when the writer replaced the file of the rival
    assert at.misc.get_file_identity(parquetpath) == rival, "the rival's file must still be in place"
    assert list(tmp_path.glob("*.partial*")) == []


def test_replace_outdated_file_keeps_a_rivals_fresh_replacement(tmp_path: Path) -> None:
    """The second of two writers that found the same out-of-date file must not replace the first's file.

    Both writers pass the identity check taken before their own write, so only the re-check under the lock
    separates "still the out-of-date file" from "already the other writer's fresh replacement".
    """
    destpath = tmp_path / "cache"
    destpath.write_text("outdated", encoding="utf-8")
    outdated = at.misc.get_file_identity(destpath)

    # the first writer replaces the out-of-date file, changing its identity
    first = tmp_path / "first"
    first.write_text("first replacement", encoding="utf-8")
    parquetcache.replace_outdated_file(first, destpath, outdated)
    assert destpath.read_text(encoding="utf-8") == "first replacement"

    # the second writer still holds the identity of the file both of them found out of date
    second = tmp_path / "second"
    second.write_text("second replacement", encoding="utf-8")
    parquetcache.replace_outdated_file(second, destpath, outdated)
    assert destpath.read_text(encoding="utf-8") == "first replacement"


def test_replace_outdated_file_waits_for_the_lock_holder(tmp_path: Path) -> None:
    """A writer that finds the replacement lock taken waits, so its caller reads the holder's fresh file.

    Returning at once would let the caller open the out-of-date file in the moment before the holder's
    rename lands. The wait is the blocking flock call, so the holder's rename is simulated inside it.
    """
    destpath = tmp_path / "cache"
    destpath.write_text("outdated", encoding="utf-8")
    outdated = at.misc.get_file_identity(destpath)

    holders_file = tmp_path / "holders_replacement"
    holders_file.write_text("holders replacement", encoding="utf-8")

    def holder_finishes_first(_fd: int, _operation: int) -> None:
        holders_file.replace(destpath)

    replacement = tmp_path / "replacement"
    replacement.write_text("replacement", encoding="utf-8")
    with mock.patch("fcntl.flock", side_effect=holder_finishes_first) as mockflock:
        parquetcache.replace_outdated_file(replacement, destpath, outdated)

    assert mockflock.call_count == 1
    assert destpath.read_text(encoding="utf-8") == "holders replacement"


def test_replace_outdated_file_installs_at_an_empty_destination(tmp_path: Path) -> None:
    """An empty destination takes the new file, so a file system without hard links can still create it."""
    destpath = tmp_path / "cache"
    replacement = tmp_path / "replacement"
    replacement.write_text("replacement", encoding="utf-8")

    parquetcache.replace_outdated_file(replacement, destpath, None)

    assert destpath.read_text(encoding="utf-8") == "replacement"

    # a file that is already there is kept when this write does not claim to replace anything
    another = tmp_path / "another"
    another.write_text("another", encoding="utf-8")
    parquetcache.replace_outdated_file(another, destpath, None)
    assert destpath.read_text(encoding="utf-8") == "replacement"


def test_write_parquet_atomic_applies_the_identity_rule_without_hard_links(tmp_path: Path) -> None:
    """A file system that rejects hard links gets the same locked identity rule, not a bare rename."""
    parquetpath = tmp_path / "batch.out.parquet.tmp"
    theirs = pl.DataFrame({"a": [1, 2, 3]})
    real_sink_parquet = pl.LazyFrame.sink_parquet

    def sink_parquet_after_another_process_finished(self: pl.LazyFrame, path: t.Any, **kwargs: t.Any) -> t.Any:
        result = real_sink_parquet(self, path, **kwargs)
        real_sink_parquet(theirs.lazy(), parquetpath)
        return result

    with (
        mock.patch.object(parquetcache.os, "link", side_effect=OSError),
        mock.patch.object(pl.LazyFrame, "sink_parquet", sink_parquet_after_another_process_finished),
    ):
        at.misc.write_parquet_atomic(pl.DataFrame({"a": [4, 5, 6]}), parquetpath)

    assert pl.read_parquet(parquetpath)["a"].to_list() == [1, 2, 3], "the file a reader may hold was replaced"

    # the fallback still replaces the file the caller found out of date
    with mock.patch.object(parquetcache.os, "link", side_effect=OSError):
        at.misc.write_parquet_atomic(
            pl.DataFrame({"a": [7, 8, 9]}), parquetpath, replaces=at.misc.get_file_identity(parquetpath)
        )
    assert pl.read_parquet(parquetpath)["a"].to_list() == [7, 8, 9]


def test_write_parquet_atomic_replaces_an_outdated_file_without_a_lock(tmp_path: Path) -> None:
    """A file system with no locks, e.g. NFS with no lock service, stopped the replacement of a stale cache."""
    fcntl = pytest.importorskip("fcntl")
    parquetpath = tmp_path / "model.txt.parquet"
    pl.DataFrame({"a": [1]}).write_parquet(parquetpath)
    with mock.patch.object(fcntl, "flock", side_effect=OSError(errno.ENOLCK, "No locks available")):
        at.misc.write_parquet_atomic(
            pl.DataFrame({"a": [2]}), parquetpath, replaces=at.misc.get_file_identity(parquetpath)
        )
    assert pl.read_parquet(parquetpath)["a"].to_list() == [2]


def test_replace_outdated_file_ignores_a_leftover_lock_file(tmp_path: Path) -> None:
    """A lock file that no process holds does not block: the flock, not the file, is the lock.

    The operating system releases the flock of a holder that dies, so a leftover file from an earlier
    replacement carries no lock. The file stays in place: removing it while a rival waits on it would
    hand out a second lock on a new inode.
    """
    destpath = tmp_path / "cache"
    destpath.write_text("outdated", encoding="utf-8")
    outdated = at.misc.get_file_identity(destpath)
    lockpath = tmp_path / ".cache.replace-lock"
    lockpath.touch()

    replacement = tmp_path / "replacement"
    replacement.write_text("replacement", encoding="utf-8")
    parquetcache.replace_outdated_file(replacement, destpath, outdated)

    assert destpath.read_text(encoding="utf-8") == "replacement"
    assert lockpath.exists()
    # a different user in a shared model directory opens the lock for writing, because NFS needs that for an
    # exclusive flock. The chmod gives that access whatever the umask
    assert lockpath.stat().st_mode & 0o666 == 0o666


# --- general.py --------------------------------------------------------------------------------


def test_bin_index_of_nan_is_null_and_of_an_outside_value_is_outside_the_bins() -> None:
    """Polars bin_intervals() puts NaN into the last bin, and cut() gave NaN no bin."""
    x = pl.col("x")
    df = pl.DataFrame({"x": [-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, None, math.nan]})

    leftclosed = df.select(get_bin_index_expr(x, [0.0, 1.0, 2.0])).to_series().to_list()
    assert leftclosed == [-1, 0, 0, 1, 2, 2, None, None]

    rightclosed = df.select(get_bin_index_expr(x, [0.0, 1.0, 2.0], right_closed=True)).to_series().to_list()
    assert rightclosed == [-1, -1, 0, 0, 1, 2, None, None]

    # plotestimators bins an integer column for -x timestep or -x modelgridindex, and the NaN test must accept it
    dfint = pl.DataFrame({"x": [0, 1, 2, None]}, schema={"x": pl.Int32})
    assert dfint.lazy().select(get_bin_index_expr(x, [0.5, 1.5])).collect().to_series().to_list() == [-1, 0, 1, None]


def test_weighted_quantile_ignores_a_value_with_no_weight() -> None:
    """Each quantile took the value at a NaN weight, and a group with no positive weight gave its smallest value.

    A value with a weight of zero, null, or NaN has no effect, and a group with no positive weight gives null. Thus a
    line with no emission in any cell has no velocity quartiles of its emission.
    """
    df = pl.DataFrame({
        "group": [1, 1, 1, 1, 2, 2, 2, 3, 3],
        "value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, math.nan],
        "weight": [1.0, math.nan, 1.0, 1.0, 0.0, None, 0.0, 1.0, 1.0],
    })
    dfquantiles = df.group_by("group", maintain_order=True).agg(
        q25=get_weighted_quantile_expr("value", "weight", 0.25),
        q50=get_weighted_quantile_expr("value", "weight", 0.5),
        q75=get_weighted_quantile_expr("value", "weight", 0.75),
    )
    expected = pl.DataFrame({
        "group": [1, 2, 3],
        "q25": [1.0, None, 8.0],
        "q50": [3.0, None, 8.0],
        "q75": [4.0, None, 8.0],
    })
    pltest.assert_frame_equal(dfquantiles, expected)


def test_df_filter_minmax_bracketed() -> None:
    df = pl.DataFrame({"x": list(range(11))})  # 0..10

    # both bounds: keep the interior plus the nearest exterior row on each side (for interpolation)
    bounded = at.misc.df_filter_minmax_bracketed(df, "x", 2.5, 7.5).collect()
    assert bounded["x"].to_list() == [2, 3, 4, 5, 6, 7, 8]

    # no bounds is a pass-through
    unbounded = at.misc.df_filter_minmax_bracketed(df, "x", None, None).collect()
    assert unbounded["x"].to_list() == list(range(11))

    # single-sided bounds
    minonly = at.misc.df_filter_minmax_bracketed(df, "x", 2.5, None).collect()
    assert minonly["x"].to_list() == [2, 3, 4, 5, 6, 7, 8, 9, 10]
    maxonly = at.misc.df_filter_minmax_bracketed(df, "x", None, 7.5).collect()
    assert maxonly["x"].to_list() == [0, 1, 2, 3, 4, 5, 6, 7, 8]


# --- cliutils.py -------------------------------------------------------------------------------


def test_parse_range() -> None:
    assert list(at.misc.parse_range("3-5", {})) == [3, 4, 5]
    assert list(at.misc.parse_range("5", {})) == [5]
    assert list(at.misc.parse_range("5-3", {})) == [3, 4, 5]  # reversed range is sorted
    assert list(at.misc.parse_range("start-end", {"start": 2, "end": 4})) == [2, 3, 4]

    with pytest.raises(ValueError, match="Bad range"):
        at.misc.parse_range("1-2-3", {})

    # "last-1" means the timestep before the last to a user. A swap gave timesteps 1 to last
    with pytest.raises(ValueError, match="ends before it starts"):
        at.misc.parse_range("last-1", {"last": 99})


def test_resolve_outputfile(tmp_path: Path) -> None:
    # no outputfile falls back to the default filename
    assert at.misc.resolve_outputfile(None, "default.pdf") == Path("default.pdf")

    # an existing directory gets the default filename appended
    existingdir = tmp_path / "existing"
    existingdir.mkdir()
    assert at.misc.resolve_outputfile(existingdir, "default.pdf") == existingdir / "default.pdf"

    # a path with a file extension is returned unchanged
    assert at.misc.resolve_outputfile(tmp_path / "chosen.pdf", "default.pdf") == tmp_path / "chosen.pdf"

    # a suffixless path is treated as a folder, created, and the default filename appended
    newdir = tmp_path / "newfolder"
    assert at.misc.resolve_outputfile(newdir, "default.pdf") == newdir / "default.pdf"
    assert newdir.is_dir()


@pytest.mark.parametrize("reverseorder", [False, True])
def test_keyword_destination_has_priority_over_an_option_alias(reverseorder: bool) -> None:
    """Keep a keyword at its destination when another option uses its name as an alias."""
    parser = argparse.ArgumentParser()
    arguments = [("-old", "baseline"), ("-selected", "old")]
    for flag, dest in reversed(arguments) if reverseorder else arguments:
        parser.add_argument(flag, dest=dest, type=int)
    at.misc.set_args_from_dict(parser, {"baseline": 1, "old": 2})
    args = parser.parse_args([])
    assert args.baseline == 1
    assert args.old == 2


@pytest.mark.parametrize("kind", ["spectra", "lightcurve"])
@pytest.mark.parametrize("keyword", ["residuals", "residual"])
@pytest.mark.parametrize("selection", [None, [], 2, [0, 2], ["0", "2"]])
def test_residual_keywords_keep_the_baseline_separate(
    kind: str, keyword: str, selection: int | list[int] | list[str] | None
) -> None:
    """Both commands accept a baseline keyword and a separate selection of residual series."""
    addargs = at.spectra.plotspectra.addargs if kind == "spectra" else at.lightcurve.plotlightcurve.addargs
    args = parse_cli_args(addargs, None, None, [], {"residualbaselineseries": 1, keyword: selection})
    expected = [2] if isinstance(selection, int) else None if selection is None else list(map(int, selection))
    assert args.residualbaselineseries == 1
    assert args.residuals == expected


def test_remote_path_follows_the_rule_of_rsync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A colon before the first slash makes a remote path, whether a local file of that name exists or not.

    Path removes the "./" that marks a local path, thus the text of the argument decides.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model:2").mkdir()
    assert remote.split_remote_path("user@vae26:model") == ("user@vae26", Path("~/model"))
    assert remote.split_remote_path(Path("vae26:/lustre/model")) == ("vae26", Path("/lustre/model"))
    assert remote.is_remote_path("model:2")
    assert not remote.is_remote_path("./model:2")
    assert not remote.is_remote_path("models/model:2")
    assert remote.model_path_from_text("./model:2") == tmp_path / "model:2"
    assert at.misc.normalize_path_list(["./model:2", "vae26:model"]) == [tmp_path / "model:2", Path("vae26:~/model")]
    # rsync takes an IPv6 address in brackets, and ssh takes it with no brackets
    assert remote.split_remote_path("user@[2001:db8::1]:/model") == ("user@[2001:db8::1]", Path("/model"))
    assert remote.get_server_argv("user@[2001:db8::1]", "artistools server")[1:3] == ["--", "user@2001:db8::1"]
    # a label of a list option can have the form host:path, thus only a remote path that is clearly a folder counts
    assert remote.names_a_remote_folder("vae26:~/model")
    assert not remote.names_a_remote_folder("second:label")
    # a series style of plotestimators holds "=" before its colon, and a host holds no "="
    for styleditem in ("TR@color=tab:red", "Te@linestyle=:", "Te@label=T:e", "Te@color=xkcd:sky/blue"):
        assert not remote.is_remote_path(styleditem)
    # a band plot of two hosts gives each call the Namespace with both models. Only the argument of the model counts
    commandargs = argparse.Namespace(modelpath=[Path("hosta:~/x"), Path("hostb:~/y")], stream=sys.stdout)
    host, (serverargs, _) = remote.to_server_arguments(((Path("hosta:~/x"), commandargs), {}))
    assert host == "hosta"
    assert not hasattr(serverargs[1], "stream")


def test_reply_of_the_server_cannot_call_a_function(tmp_path: Path) -> None:
    """The client refuses a reply that calls a function, because a different user can control the remote host.

    subprocess.call runs a command on the client, and subprocess is not a module of the replies.
    numpy.memmap is a class of numpy that writes a file, thus only the numpy classes of a result pass.
    """
    import pickle  # ruff:ignore[suspicious-pickle-import]

    class CommandOnClient:
        @t.override
        def __reduce__(self) -> tuple[t.Any, ...]:
            return (subprocess.call, (["true"],))

    with pytest.raises(pickle.UnpicklingError, match="does not accept"):
        remote.load_reply(pickle.dumps((True, CommandOnClient())))

    class FileOnClient:
        @t.override
        def __reduce__(self) -> tuple[t.Any, ...]:
            return (np.memmap, (str(tmp_path / "overwritten"), "float64", "w+", 0, (1,)))

    with pytest.raises(pickle.UnpicklingError, match="does not accept"):
        remote.load_reply(pickle.dumps((True, FileOnClient())))
    assert not (tmp_path / "overwritten").exists()

    # the __setstate__ of a polars frame unpickles a plan with the plain unpickler, thus a reply holds no polars object
    with pytest.raises(pickle.UnpicklingError, match="does not accept"):
        remote.load_reply(pickle.dumps((True, pl.LazyFrame({"a": [1]}))))
    succeeded, frames = remote.load_reply(
        remote.dump_message((True, {-1: pl.LazyFrame({"a": [1.0]}), 0: pl.DataFrame()}))
    )
    assert isinstance(frames[-1], pl.LazyFrame)
    assert isinstance(frames[0], pl.DataFrame)

    result = {"array": np.arange(3.0), "value": np.float64(2.5), "dtype": np.dtype("f8")}
    succeeded, reply = remote.load_reply(remote.dump_message((True, result)))
    assert succeeded
    np.testing.assert_array_equal(reply["array"], result["array"])
    assert reply["value"] == result["value"]
    assert reply["dtype"] == result["dtype"]


def test_server_command_of_a_git_install_names_its_commit() -> None:
    """A git install gives the commit for the server command, and a release gives no suggestion.

    uvx --from git+... records the commit in direct_url.json. An install of a clone gives the commit of the folder
    of the code that runs, which can differ from the folder in direct_url.json.
    """
    import json

    def mock_direct_url(directurl: str | None) -> t.Any:
        distribution = mock.Mock()
        distribution.read_text.return_value = directurl
        return mock.patch("importlib.metadata.distribution", return_value=distribution)

    vcsinstall = {"url": "https://github.com/fork/artistools", "vcs_info": {"vcs": "git", "commit_id": "abc123"}}
    with mock_direct_url(json.dumps(vcsinstall)):
        gitsource = remote.get_git_source()
    assert gitsource is not None
    assert gitsource == remote.GitSource(
        "https://github.com/fork/artistools", "abc123", ispushed=True, releaseprotocol=None, releasechanges=[], notes=[]
    )
    expected = (
        f"POLARS_MAX_THREADS=16 uvx --with polars=={pl.__version__}"
        ' --from "artistools @ git+https://github.com/fork/artistools@abc123" artistools server'
    )
    assert remote.get_git_command(gitsource) == expected
    suggestion = remote.get_git_server_suggestion("vae26", None, gitsource)
    assert f"export ARTISTOOLS_REMOTE_COMMAND='{expected}'" in suggestion
    assert f"its server protocol is {remote.SERVER_PROTOCOL}" in suggestion
    # a command of ARTISTOOLS_REMOTE_COMMAND can name an old commit, thus the help tells whether it names this one
    oldcommand = "uvx --from 'artistools @ git+https://x@0ld' artistools server"
    assert "does not name this commit" in remote.get_git_server_suggestion("vae26", oldcommand, gitsource)
    assert "names this commit. The usual command" in remote.get_git_server_suggestion("vae26", expected, gitsource)

    # the server command goes to the output and to the process list of the host, thus a token must not go with it
    tokeninstall = vcsinstall | {"url": "https://user:ghp_secret@github.com/fork/artistools"}
    with mock_direct_url(json.dumps(tokeninstall)):
        tokensource = remote.get_git_source()
    assert tokensource is not None
    assert tokensource.url == "https://github.com/fork/artistools"
    assert remote.without_url_credentials("ssh://git@github.com/a/b") == "ssh://git@github.com/a/b"

    # an install from PyPI records no direct_url.json, thus its server is the release of the same version
    with mock_direct_url(None):
        assert remote.get_git_source() is None
    command, _ = remote.choose_server_command(None, None)
    assert command.endswith(f" artistools@{importlib.metadata.version('artistools')} server")

    packagefolder = Path(remote.__file__).resolve().parents[2]
    headcommit = subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
        ["git", "-C", str(packagefolder), "rev-parse", "HEAD"],  # ruff:ignore[start-process-with-partial-path]
        capture_output=True,
        text=True,
        check=False,
    )
    if headcommit.returncode != 0:
        pytest.skip("artistools does not run from a git clone")
    with mock_direct_url(json.dumps({"url": "file:///somewhere/else", "dir_info": {"editable": True}})):
        gitsource = remote.get_git_source()
    assert gitsource is not None
    # the URL is the one of the remote that holds the commit, which can be a fork
    assert gitsource.commit == headcommit.stdout.strip()


def test_git_source_ignores_a_remote_ref_that_has_no_remote(tmp_path: Path) -> None:
    """A checkout of GitHub Actions for a pull request holds its commit only in refs/remotes/pull/<n>/merge.

    No remote has the name "pull", thus the commit counts as a commit that is only on this host.
    """
    import json

    def run_git(*gitargs: str) -> str:
        return subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
            ["git", "-C", str(tmp_path), "-c", "user.name=test", "-c", "user.email=test@localhost", *gitargs],  # ruff:ignore[start-process-with-partial-path]
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    modulefile = tmp_path / "artistools" / "misc" / "remote.py"
    modulefile.parent.mkdir(parents=True)
    modulefile.touch()
    run_git("init")
    run_git("add", ".")
    run_git("commit", "--no-gpg-sign", "--no-verify", "-m", "the commit of the test")
    commit = run_git("rev-parse", "HEAD")
    run_git("update-ref", "refs/remotes/pull/1/merge", commit)

    def get_git_source_of_clone() -> remote.GitSource | None:
        distribution = mock.Mock()
        distribution.read_text.return_value = json.dumps({"url": "file:///somewhere", "dir_info": {"editable": True}})
        with (
            mock.patch("importlib.metadata.distribution", return_value=distribution),
            mock.patch.object(remote, "__file__", str(modulefile)),
        ):
            return remote.get_git_source()

    gitsource = get_git_source_of_clone()
    assert gitsource is not None
    assert gitsource.commit == commit
    assert not gitsource.ispushed
    assert gitsource.url == remote.REPOSITORY_URL

    run_git("remote", "add", "fork", "https://github.com/fork/artistools")
    run_git("update-ref", "refs/remotes/fork/mybranch", commit)
    gitsource = get_git_source_of_clone()
    assert gitsource is not None
    assert gitsource.ispushed
    assert gitsource.url == "https://github.com/fork/artistools"


def test_server_command_runs_the_code_of_this_artistools() -> None:
    """Choose a given command first, else the release if it has the server protocol of this commit.

    The server of a commit needs a build on the host, thus the release is the choice for the same server protocol. A
    host cannot get a commit that is only in the local clone, thus the release is also the choice for such a commit.
    """
    releasecommand = remote.get_release_command()
    olderrelease = remote.GitSource(
        "https://github.com/a/b",
        "abc123",
        ispushed=True,
        releaseprotocol=remote.SERVER_PROTOCOL - 1,
        releasechanges=[],
        notes=[],
    )
    gitcommand = remote.get_git_command(olderrelease)
    assert remote.choose_server_command(None, None)[0] == releasecommand
    assert remote.choose_server_command("my command", olderrelease)[0] == "my command"
    samerelease = olderrelease._replace(releaseprotocol=remote.SERVER_PROTOCOL)
    assert remote.choose_server_command(None, samerelease)[0] == releasecommand
    assert remote.choose_server_command(None, olderrelease)[0] == gitcommand
    # a commit with no release tag to compare with, e.g. an install from git, runs from git
    assert remote.choose_server_command(None, olderrelease._replace(releaseprotocol=None))[0] == gitcommand
    assert remote.choose_server_command(None, olderrelease._replace(ispushed=False))[0] == releasecommand

    # get_git_source reads the server protocol of the release from the source of its tag. A different form of the
    # assignment, e.g. with an annotation, makes the server protocol of each release unknown
    thissource = Path(remote.__file__).read_text(encoding="utf-8")
    assert remote.parse_server_protocol(thissource) == remote.SERVER_PROTOCOL
    # a release before the constant, e.g. 2026.10.13, gives its server protocol only in the start line
    assert remote.parse_server_protocol('SERVER_START_LINE = SERVER_PROTOCOL_PREFIX + b"2\\n"\n') == 2
    assert remote.parse_server_protocol("") is None


def test_server_of_a_commit_falls_back_to_the_release(capsys: pytest.CaptureFixture[str]) -> None:
    """A host with no Rust cannot build the commit, thus the release starts if its server protocol is unknown.

    PyPI gets a release some time after its tag, thus a release that does not start makes a pushed commit start. A
    release with a known server protocol that differs cannot be the server, thus the start then stops with an
    error. For a commit that is only in the local clone, the client stops before the start of such a release.
    """
    from importlib.metadata import version

    unknownrelease = remote.GitSource(
        "https://github.com/a/b", "abc123", ispushed=True, releaseprotocol=None, releasechanges=[], notes=[]
    )
    samerelease = unknownrelease._replace(releaseprotocol=remote.SERVER_PROTOCOL)
    gitcommand = remote.get_git_command(unknownrelease)
    releasecommand = remote.get_release_command()
    for gitsource, commands in (
        (unknownrelease, [gitcommand, releasecommand]),
        (samerelease, [releasecommand, gitcommand]),
    ):
        started = mock.Mock()
        with (
            mock.patch.object(remote, "get_git_source", return_value=gitsource),
            mock.patch.object(
                remote, "launch_server", side_effect=[EOFError(), (started, version("artistools"), pl.__version__)]
            ) as launch,
            mock.patch("atexit.register"),
            mock.patch.dict("os.environ", {"ARTISTOOLS_REMOTE_COMMAND": ""}),
        ):
            process, _ = remote.start_server("vae26")
        assert process is started
        assert [call.args[0][-1] for call in launch.call_args_list] == commands

    # the help after a failed fallback names the remedy of the fallback command, and not of the first command
    for gitsource, helptext in ((unknownrelease, "Install uv on vae26."), (samerelease, "Install uv, git, and Rust")):
        with (
            mock.patch.object(remote, "get_git_source", return_value=gitsource),
            mock.patch.object(remote, "launch_server", side_effect=[EOFError(), EOFError()]),
            mock.patch.dict("os.environ", {"ARTISTOOLS_REMOTE_COMMAND": ""}),
            pytest.raises(SystemExit),
        ):
            remote.start_server("vae26")
        assert helptext in capsys.readouterr().err

    olderrelease = unknownrelease._replace(releaseprotocol=remote.SERVER_PROTOCOL - 1)
    for gitsource, launchcount in ((olderrelease, 1), (olderrelease._replace(ispushed=False), 0)):
        with (
            mock.patch.object(remote, "get_git_source", return_value=gitsource),
            mock.patch.object(remote, "launch_server", side_effect=[EOFError()]) as launch,
            mock.patch.dict("os.environ", {"ARTISTOOLS_REMOTE_COMMAND": ""}),
            pytest.raises(SystemExit),
        ):
            remote.start_server("vae26")
        assert launch.call_count == launchcount


def test_release_for_changed_code_gives_a_warning(capsys: pytest.CaptureFixture[str]) -> None:
    """Warn when the release runs for a commit whose package code differs from the release.

    The server protocol finds only a change of the arguments, thus the user must know that the host runs older code.
    """
    from importlib.metadata import version

    changedcode = remote.GitSource(
        "https://github.com/a/b",
        "abc123",
        ispushed=True,
        releaseprotocol=remote.SERVER_PROTOCOL,
        releasechanges=["artistools/spectra/core.py"],
        notes=[],
    )
    for gitsource, haswarning in ((changedcode, True), (changedcode._replace(releasechanges=[]), False)):
        with (
            mock.patch.object(remote, "get_git_source", return_value=gitsource),
            mock.patch.object(
                remote, "launch_server", return_value=(mock.Mock(), version("artistools"), pl.__version__)
            ),
            mock.patch("atexit.register"),
            mock.patch.dict("os.environ", {"ARTISTOOLS_REMOTE_COMMAND": ""}),
        ):
            remote.start_server("vae26")
        stderr = capsys.readouterr().err
        assert ("artistools/spectra/core.py" in stderr) == haswarning
        assert (remote.get_git_command(gitsource) in stderr) == haswarning


def test_server_protocol_changes_with_the_readers(package_modules: list[Path]) -> None:
    """Increase SERVER_PROTOCOL when a reader on the server or the code of a message changes.

    A clone with the server protocol of the release uses the release on the host. Pickle rebuilds a NamedTuple by the
    position of its fields, thus a changed field gives an error or an incorrect value. The test finds a change of a
    signature, of a type that a signature names, and of the code that makes and reads a message. It does not find a
    change of an option that a reader reads from args, or of a column. Such a change also needs a new server protocol.
    """
    import ast
    import hashlib
    import re

    packagefolder = Path(at.__file__).parent
    signatures: list[str] = []
    typedefinitions: dict[str, list[str]] = {}
    for path in package_modules:
        modulepath = path.relative_to(packagefolder).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and any(
                ast.unparse(decorator).rsplit(".", maxsplit=1)[-1] == "on_model_host"
                for decorator in node.decorator_list
            ):
                returns = "" if node.returns is None else ast.unparse(node.returns)
                signatures.append(f"{modulepath} {node.name}({ast.unparse(node.args)}) -> {returns}")
            elif isinstance(node, ast.ClassDef) and any(
                ast.unparse(base).endswith("NamedTuple") for base in node.bases
            ):
                fields = "; ".join(ast.unparse(item) for item in node.body if isinstance(item, ast.AnnAssign))
                typedefinitions.setdefault(node.name, []).append(f"{modulepath} {node.name}: {fields}")
            elif isinstance(node, ast.TypeAlias):
                typedefinitions.setdefault(ast.unparse(node.name), []).append(f"{modulepath} {ast.unparse(node)}")

    # follow each name in the signatures to its NamedTuple or type alias, and from there to the names that it uses
    pendingnames = re.findall(r"\w+", "\n".join(signatures))
    usednames: set[str] = set()
    while pendingnames:
        name = pendingnames.pop()
        if name in typedefinitions and name not in usednames:
            usednames.add(name)
            pendingnames.extend(re.findall(r"\w+", "\n".join(typedefinitions[name])))
    hashedlines = sorted(signatures) + sorted(line for name in usednames for line in typedefinitions[name])

    # the two sides make and read each message with this code, thus a change of it can change the message format.
    # unparse drops the comments and the test drops the docstrings, thus a change of the text only keeps the digest
    messagenames = {
        "FRAME_MARKER",
        "MESSAGE_LENGTH_BYTES",
        "call_on_host",
        "dump_message",
        "get_ipc_bytes",
        "load_reply",
        "read_message",
        "read_server_versions",
        "reduce_dataframe",
        "reduce_lazyframe",
        "restore_frames",
        "run_function",
        "run_request",
        "serve",
        "write_message",
    }
    messagecode: dict[str, str] = {}
    for node in ast.parse(Path(remote.__file__).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name in messagenames:
            if ast.get_docstring(node) is not None:
                node.body = node.body[1:]
            messagecode[node.name] = ast.unparse(node)
        elif isinstance(node, ast.Assign) and (name := ast.unparse(node.targets[0])) in messagenames:
            messagecode[name] = ast.unparse(node)
    assert messagecode.keys() == messagenames, "Give the test the new name of each function of the message format"
    hashedlines += [messagecode[name] for name in sorted(messagenames)]
    digest = hashlib.sha256("\n".join(hashedlines).encode()).hexdigest()[:16]

    # each release keeps its server protocol, thus give each new digest a new number
    assert (remote.SERVER_PROTOCOL, digest) == (54, "e077c469e0b08808"), (
        f"The readers on the server have the digest {digest}. Increase SERVER_PROTOCOL in remote.py. Then write the"
        " new number and the digest in this test"
    )


def test_server_of_a_different_protocol_stops_the_start() -> None:
    """The start line of a different protocol must give an error at once.

    That server waits for a request after its start line, thus a search for the next line would wait for ever.
    """
    fakescript = (
        "import sys, time; sys.stdout.buffer.write(b'motd\\nartistools server protocol 1\\n'); sys.stdout.flush()"
    )
    fakeserver = subprocess.Popen([sys.executable, "-c", f"{fakescript}; time.sleep(60)"], stdout=subprocess.PIPE)  # ruff:ignore[subprocess-without-shell-equals-true]
    try:
        with pytest.raises(ConnectionError, match="protocol 1"):
            remote.read_server_versions(fakeserver)
    finally:
        fakeserver.kill()
        fakeserver.wait()


def test_reader_of_a_remote_model_runs_on_the_server(tmp_path: Path) -> None:
    """A reader that gets a host:path runs on the server, and it gives the same data as for the local path.

    A local server process takes the place of ssh. The filter function and the exception must go
    through pickle, and the LazyFrames come back collected. The command runs through the dispatcher,
    because its Namespace holds the parser and, with --quiet, a stream that pickle cannot send. The
    folder comes after a list option, thus the dispatcher must see that it names the model.
    """
    from artistools.__main__ import main

    modelpath = at.get_path("testartismodel").resolve()
    # the dispatcher reads a remote folder with a space as a label, see names_a_remote_folder. A checkout can have a
    # space in its path, e.g. in iCloud Drive, thus the remote path goes through a link in tmp_path
    modellink = tmp_path / "testmodel"
    modellink.symlink_to(modelpath)
    remotepath = Path(f"testhost:{modellink}")
    filterfunc = at.misc.get_filterfunc(argparse.Namespace(filtersavgol=["5", "3"]))

    remote.forget_server("testhost")
    with mock.patch.object(remote, "get_server_argv", return_value=[sys.executable, "-m", "artistools", "server"]):
        process, _ = remote.get_server("testhost")
        try:
            assert at.misc.path_is_dir(remotepath)
            assert not at.misc.path_is_file(remotepath)
            remotespectra = at.spectra.scan_spectra(remotepath, timestepmin=40, fluxfilterfunc=filterfunc)
            remotelightcurve = at.lightcurve.scan_lightcurve(remotepath / "light_curve.out")
            # a caller skips a model on FileNotFoundError, thus the server must give back the same type
            with pytest.raises(FileNotFoundError, match="nosuchfile"):
                at.misc.firstexisting("nosuchfile.out", folder=remotepath, search_subfolders=False)
            main(argsraw=["plotlightcurve", "-label", "mylabel", str(remotepath), "--quiet", "-o", str(tmp_path)])
            # a collect, e.g. in a script, asks the host for the rows of the filter and the columns of the query
            dfremoteestimators = (
                at
                .scan_estimators(remotepath, timestep=[40, 41], join_modeldata=True)
                .filter(pl.col("Te") > 5000.0)
                .select("timestep", "modelgridindex", "Te", "rho")
                .collect()
            )
            # the host collects the data of all the subplots of plotestimators in one call, and the client draws
            with mock.patch.object(remote, "call_on_host", wraps=remote.call_on_host) as mockcall:
                main(
                    argsraw=[
                        *("plotestimators", "Te", "-plot", "TR", "nne", "-plot", "populations", "Fe II", "Fe III"),
                        *(str(remotepath), "-timestep", "40", "-x", "velocity", "-o", str(tmp_path / "est.pdf")),
                    ]
                )
            assert [call.args[2] for call in mockcall.call_args_list].count("get_figures_data") == 1
            # an empty selection comes back from the host as its own error, and the command then names the data
            emptyargs = parse_cli_args(
                plotestimators.addargs,
                None,
                None,
                ["Te", str(remotepath), "-ts", "40", "-x", "velocity", "-xmin", "1e9"],
            )
            emptymodelpath, emptytimesteps = plotestimators.resolve_plot_args(emptyargs)
            with pytest.raises(plotestimators.NoEstimatorRowsError):
                plotestimators.get_figures_data(emptymodelpath, emptyargs, emptytimesteps)
            # a window reads the first line of an error and the last warning from the buffer of its thread, thus a quiet
            # request brings back the standard error of the host
            for tokens, expected in (
                (["nosuchvariable"], ("'nosuchvariable' is not an estimator variable", "")),
                (["-plot", "populations", "Fe II", "Zz IX"], (None, "Can't plot populations for Zz IX")),
            ):

                def draw_remote_plot(plottokens: list[str] = tokens) -> None:
                    plotargs = parse_cli_args(plotestimators.addargs, None, None, [*plottokens, str(remotepath)])
                    plotestimators.draw_plot(plotargs, mplfig.Figure())

                message, warning = run_command_step_with_warning(draw_remote_plot, quiet=True)
                assert message == expected[0]
                assert warning.startswith(expected[1])
            estimatorscore = sys.modules["artistools.estimators.core"]
            read_estimator_rows_on_host = estimatorscore.read_estimator_rows_on_host
            hostframes: list[pl.DataFrame] = []

            def read_rows_on_host(*args: t.Any) -> pl.DataFrame:
                hostframes.append(read_estimator_rows_on_host(*args))
                return hostframes[-1]

            with mock.patch.object(estimatorscore, "read_estimator_rows_on_host", side_effect=read_rows_on_host):
                dfremotecell = (
                    at
                    .scan_estimators(str(remotepath))
                    .filter(pl.col("timestep") == 41)
                    .filter(pl.col("modelgridindex") == 0)
                    .select("nne")
                    .collect()
                )
            # the host applies the filter, thus only the row of the cell comes back through ssh
            assert [frame.height for frame in hostframes] == [1]
            # the band light curves take the Namespace of the command as an argument
            main(argsraw=["plotlightcurve", str(remotepath), "-filter", "B", "--quiet", "-o", str(tmp_path)])
        finally:
            assert process.stdin is not None
            process.stdin.close()
            assert process.wait(timeout=30) == 0
            remote.forget_server("testhost")

    assert (tmp_path / "plotlightcurves.pdf").is_file()
    assert (tmp_path / "est.pdf").is_file()
    localestimators, _ = join_cell_modeldata(at.estimators.scan_estimators(modelpath, timestep=[40, 41]), modelpath)
    pltest.assert_frame_equal(
        dfremoteestimators,
        localestimators.filter(pl.col("Te") > 5000.0).select("timestep", "modelgridindex", "Te", "rho").collect(),
        abs_tol=0.0,
    )
    dflocalcell = (
        at
        .scan_estimators(modelpath)
        .filter(pl.col("timestep") == 41)
        .filter(pl.col("modelgridindex") == 0)
        .select("nne")
        .collect()
    )
    assert dflocalcell.height == 1
    pltest.assert_frame_equal(dfremotecell, dflocalcell, abs_tol=0.0)
    assert (tmp_path / "plotBlightcurves.pdf").is_file()
    localspectra = at.spectra.scan_spectra(modelpath, timestepmin=40, fluxfilterfunc=filterfunc)
    # the fluxes are far below the default absolute tolerance, thus the comparison has none
    pltest.assert_frame_equal(remotespectra[-1].collect(), localspectra[-1].collect(), abs_tol=0.0)
    pltest.assert_frame_equal(
        remotelightcurve[-1].collect(),
        at.lightcurve.scan_lightcurve(modelpath / "light_curve.out")[-1].collect(),
        abs_tol=0.0,
    )


def test_model_readers_of_a_remote_model_run_on_the_server(tmp_path: Path) -> None:
    """The readers of the model and the NLTE populations, the options, describe, and check give the local data.

    A read of all the NLTE populations can send several GB through ssh, thus a remote read needs a timestep or a
    modelgridindex.
    """
    from artistools.check import get_check_results
    from artistools.describemodel import get_model_settings
    from artistools.describemodel import get_model_summary
    from artistools.logs.core import get_log_summary
    from artistools.logs.core import get_logfiles
    from artistools.logs.corehours import read_model_core_hours

    def link_files(sourcefolder: Path, folder: Path) -> None:
        folder.mkdir()
        for source in sourcefolder.iterdir():
            if source.is_dir():
                link_files(source, folder / source.name)
            elif not source.name.startswith("."):
                (folder / source.name).symlink_to(source)

    # check counts the caches of the model, and other workers of pytest write caches into the shared test model. A
    # cache that a worker wrote between the remote check and the local check gave two counts. A folder of links keeps
    # the files of one moment, and a reader writes a new cache into tmp_path
    modelpath = tmp_path / "testmodel"
    link_files(at.get_path("testartismodel").resolve(), modelpath)
    remotepath = Path(f"testhost:{modelpath}")
    # the 1D test model has no artisoptions.h, thus a folder of its own holds one
    optionsfolder = tmp_path / "optionsmodel"
    optionsfolder.mkdir()
    (optionsfolder / "artisoptions.h").write_text("constexpr double MINTEMP = 3500.;\n", encoding="utf-8")
    # the test model has no log, thus a folder of its own holds one
    logfolder = tmp_path / "logmodel"
    logfolder.mkdir()
    (logfolder / "output_0-0.txt").write_text(
        "timestep 0: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n[warning] cell 4 is cold\n",
        encoding="utf-8",
    )

    remote.forget_server("testhost")
    with mock.patch.object(remote, "get_server_argv", return_value=[sys.executable, "-m", "artistools", "server"]):
        process, _ = remote.get_server("testhost")
        try:
            # a str path stayed on this host, and check_local_path then stopped the read
            dfremotemodel, remotemodelmeta = at.scan_modeldata(str(remotepath))
            dfremotemodel = dfremotemodel.collect()
            # the host collected the full frame, thus a select of one column sent each column through ssh
            with mock.patch.object(remote, "call_on_host", wraps=remote.call_on_host) as mockcall:
                at.scan_modeldata(remotepath)[0].select("inputcellid").collect()
            rowcalls = [call for call in mockcall.call_args_list if call.args[2] == "read_modeldata_rows_on_host"]
            assert [call.args[3][2] for call in rowcalls] == [["inputcellid"]]
            remoteinputparams = at.get_inputparams(remotepath)
            # these readers opened host:path on this host, and check_local_path then stopped plotnltepops
            remotecounts = (at.misc.get_npts_model(remotepath), at.misc.get_nprocs(remotepath))
            remotegridmapping = at.misc.get_grid_mapping(str(remotepath))
            dfremotenltepops = at.nltepops.read_nltepops(remotepath, timestep=40, modelgridindex=0)
            remoteoptions = at.misc.get_artis_options(Path(f"testhost:{optionsfolder}"))
            # a str path stayed on this host, and the missing local folder then gave no options and no error
            remotemintemp = at.misc.get_artis_option(f"testhost:{optionsfolder}", "MINTEMP")
            remotesummary = get_model_summary(remotepath)
            remotesettings = get_model_settings(remotepath)
            # the check of a local model folder stopped for host:path, because the folder is not on this host
            dfremotechecks = get_check_results(remotepath)
            # the logs of host:path were not found, because the search ran on this host
            remotelogfiles = get_logfiles(Path(f"testhost:{logfolder}"), [0])
            dfremotelogsummary = get_log_summary(remotelogfiles)
            remotecorehours = read_model_core_hours(Path(f"testhost:{logfolder}"))
            # a negative cell and an empty list also select all the cells
            allcellselections: tuple[int | list[int] | None, ...] = (None, -1, [])
            for allcells in allcellselections:
                with pytest.raises(ValueError, match="Give a timestep or a modelgridindex"):
                    at.nltepops.read_nltepops(remotepath, timestep=-1, modelgridindex=allcells)
        finally:
            assert process.stdin is not None
            process.stdin.close()
            assert process.wait(timeout=30) == 0
            remote.forget_server("testhost")

    dflocalmodel, localmodelmeta = at.scan_modeldata(modelpath)
    pltest.assert_frame_equal(dfremotemodel, dflocalmodel.collect(), abs_tol=0.0)
    assert remotemodelmeta == localmodelmeta
    assert remoteinputparams == at.get_inputparams(modelpath)
    assert remotecounts == (at.misc.get_npts_model(modelpath), at.misc.get_nprocs(modelpath))
    assert remotegridmapping == at.misc.get_grid_mapping(modelpath)
    pltest.assert_frame_equal(
        dfremotenltepops, at.nltepops.read_nltepops(modelpath, timestep=40, modelgridindex=0), abs_tol=0.0
    )
    assert dfremotenltepops.height > 0
    assert remoteoptions == {"MINTEMP": "3500."}
    assert remotemintemp == "3500."
    # scan_modeldata stopped with an error for a remote path, thus the summary said only that the model was missing
    assert remotesummary == get_model_summary(modelpath)
    assert remotesettings == get_model_settings(modelpath)
    pltest.assert_frame_equal(dfremotechecks, get_check_results(modelpath))
    assert remotelogfiles == [Path(f"testhost:{logfolder / 'output_0-0.txt'}")]
    pltest.assert_frame_equal(dfremotelogsummary, get_log_summary(get_logfiles(logfolder, [0])))
    assert dfremotelogsummary["level"].to_list() == ["warning"]
    # the logs of host:path were not found, because get_run_subfolders ran on this host
    assert [(logfile, iscopy) for logfile, iscopy, _ in remotecorehours] == [
        (Path(f"testhost:{logfolder / 'output_0-0.txt'}"), False)
    ]
    assert [run for _, _, run in remotecorehours] == [run for _, _, run in read_model_core_hours(logfolder)]


def test_report_names_the_logs_of_a_remote_model_below_home(tmp_path: Path) -> None:
    """The host expands "~" in the paths of the logs, thus a relative name on this host stopped the report."""
    from artistools.report import get_log_summary_table

    logfolder = tmp_path / "logmodel"
    (logfolder / "100.slurm").mkdir(parents=True)
    (logfolder / "100.slurm" / "output_0-0.txt").write_text(
        "timestep 0: time before update grid 0.1 (tstart + tdelta/2) 2.0 days\n[warning] cell 4 is cold\n",
        encoding="utf-8",
    )

    remote.forget_server("testhost")
    with (
        mock.patch.dict("os.environ", {"HOME": str(tmp_path)}),
        mock.patch.object(remote, "get_server_argv", return_value=[sys.executable, "-m", "artistools", "server"]),
    ):
        process, _ = remote.get_server("testhost")
        try:
            lognames, dfsummary = get_log_summary_table(Path("testhost:~/logmodel"))
        finally:
            assert process.stdin is not None
            process.stdin.close()
            assert process.wait(timeout=30) == 0
            remote.forget_server("testhost")

    assert lognames == ["100.slurm/output_0-0.txt"]
    assert dfsummary is not None
    assert dfsummary["level"].to_list() == ["warning"]


def test_output_data_replaces_the_file_of_a_table_that_is_now_empty(tmp_path: Path) -> None:
    """An empty table wrote no file, thus the file of an earlier run stayed and seemed to hold the data of this run."""
    from artistools.misc import output_data

    args = argparse.Namespace(write_data=True, print_data=False)
    stalefile = tmp_path / "plot_residuals.txt"
    stalefile.write_text("model value\nold 1.0\n", encoding="utf-8")

    output_data(
        args,
        {"": pl.DataFrame({"value": [2.0]}), "_residuals": pl.DataFrame(), "_other": pl.DataFrame()},
        tmp_path / "plot.pdf",
    )

    staletext = stalefile.read_text(encoding="utf-8")
    assert "old 1.0" not in staletext
    assert "the table has no rows" in staletext
    # an empty table with no earlier file gives no file
    assert not (tmp_path / "plot_other.txt").exists()
    assert (tmp_path / "plot.txt").is_file()


def test_write_data_table_replaces_a_link_and_leaves_its_target(tmp_path: Path) -> None:
    """A model folder of a different user can hold a link with the name of a data file, e.g. to ~/.bashrc.

    The table went through the link into its target, thus a label of the model could reach a file of the user.
    """
    from artistools.misc.commandoutput import write_data_table

    target = tmp_path / "bashrc"
    target.write_text("export KEEP=1\n", encoding="utf-8")
    datafile = tmp_path / "densityprofile.txt"
    datafile.symlink_to(target)

    write_data_table(pl.DataFrame({"label": ["$(touch pwned)"], "value": [1.0]}), datafile, commentlines=["note"])

    assert target.read_text(encoding="utf-8") == "export KEEP=1\n"
    assert not datafile.is_symlink()
    assert datafile.read_text(encoding="utf-8").startswith("# note\nlabel value\n")
    assert not list(tmp_path.glob(".*partial*"))

    # a new file took the mode of the folder, thus a umask of 077 gave a table that other users can read
    oldumask = os.umask(0o077)
    try:
        write_data_table(pl.DataFrame({"value": [1.0]}), tmp_path / "private.txt")
    finally:
        os.umask(oldumask)
    assert (tmp_path / "private.txt").stat().st_mode & 0o777 == 0o600


def test_get_filterfunc() -> None:
    # no filter arguments -> no filter function
    assert at.misc.get_filterfunc(argparse.Namespace()) is None

    # a moving-average filter reproduces a windowed mean (with edge padding)
    filterfunc = at.misc.get_filterfunc(argparse.Namespace(filtermovingavg=3))
    assert filterfunc is not None
    assert filterfunc([1.0, 2.0, 3.0, 4.0, 5.0]) == pytest.approx([4 / 3, 2.0, 3.0, 4.0, 14 / 3])

    # the Savitzky-Golay filter matches scipy.signal.savgol_filter(y, window_length=5, polyorder=3, mode="interp"),
    # which it replaced
    # each filter argument selects one filter, thus a command line that gives both is a user error
    # and not an internal fault
    with pytest.raises(ValueError, match="only one of --filtermovingavg and --filtersavgol"):
        at.misc.get_filterfunc(argparse.Namespace(filtermovingavg=3, filtersavgol=["5", "3"]))

    filterfunc = at.misc.get_filterfunc(argparse.Namespace(filtersavgol=["5", "3"]))
    assert filterfunc is not None
    yvalues = np.sin(np.linspace(0.0, 3.0, num=12)) + np.linspace(0.0, 0.5, num=12) ** 2
    expected = [
        -4.0498103264955503e-05,
        2.7158701565113680e-01,
        5.2682820534895669e-01,
        7.4815740267140873e-01,
        9.1968938266004074e-01,
        1.0298135494226284e00,
        1.0717640450420927e00,
        1.0441198836391163e00,
        9.5090999103591567e-01,
        8.0131538546057457e-01,
        6.0937710159007052e-01,
        3.9107049789170700e-01,
    ]
    assert np.allclose(filterfunc(yvalues), expected, rtol=1e-10, atol=1e-12)


def test_moving_average_of_an_even_window_keeps_the_centre_of_a_peak() -> None:
    """An even window had one more point on one side, thus the filter moved each line of a spectrum by half a bin.

    For an even n, the window holds n + 1 points, and the two end points have half the weight of the other points.
    """
    assert np.allclose(
        at.misc.moving_average_filter([1.0, 2.0, 3.0, 4.0, 5.0], 2), [1.25, 2.0, 3.0, 4.0, 4.75], rtol=1e-12, atol=0
    )

    xindex = np.arange(41, dtype=np.float64)
    peak = np.exp(-0.5 * ((xindex - 20.0) / 3.0) ** 2)
    ramp = 3.0 * xindex + 1.0
    for n in (2, 4, 6):
        smoothedpeak = at.misc.moving_average_filter(peak, n)
        assert np.isclose(np.sum(xindex * smoothedpeak) / np.sum(smoothedpeak), 20.0, rtol=1e-12, atol=0), n
        # the edge values fill the windows at the ends, thus the ramp is unchanged only away from the ends
        assert np.allclose(at.misc.moving_average_filter(ramp, n)[n:-n], ramp[n:-n], rtol=1e-12, atol=0), n


def test_gaussian_filter_wrap() -> None:
    """The smoothing must match scipy.ndimage.gaussian_filter(data, sigma=1.2, mode="wrap"), which it replaced."""
    data = np.outer(np.sin(np.linspace(0.0, np.pi, 4)), np.cos(np.linspace(0.0, 2 * np.pi, 6, endpoint=False)))
    expected = np.array([
        [
            0.16333386804037386,
            0.08166693402018696,
            -0.08166693402018693,
            -0.16333386804037395,
            -0.08166693402018704,
            0.08166693402018683,
        ],
        [
            0.22987577583564325,
            0.11493788791782167,
            -0.11493788791782165,
            -0.22987577583564336,
            -0.11493788791782181,
            0.11493788791782150,
        ],
        [
            0.22987577583564328,
            0.11493788791782168,
            -0.11493788791782164,
            -0.22987577583564340,
            -0.11493788791782182,
            0.11493788791782152,
        ],
        [
            0.16333386804037386,
            0.08166693402018697,
            -0.08166693402018695,
            -0.16333386804037395,
            -0.08166693402018706,
            0.08166693402018685,
        ],
    ])
    assert np.allclose(at.misc.gaussian_filter_wrap(data, sigma=1.2), expected, rtol=1e-10, atol=1e-12)


# --- timesteps.py ------------------------------------------------------------------------------


def test_get_timestep_of_timedays(tmp_path: Path) -> None:
    write_timesteps_out(tmp_path)

    # timesteps span [100,110), [110,120), ... [140,150)
    assert at.get_timestep_of_timedays(tmp_path, 125) == 2
    assert at.get_timestep_of_timedays(tmp_path, 100) == 0
    assert at.get_timestep_of_timedays(tmp_path, 149) == 4
    assert at.get_timestep_of_timedays(tmp_path, "125d") == 2  # accepts a "<days>d" string

    # the message says the model covers up to 150 days, thus exactly 150 names the last timestep
    assert at.get_timestep_of_timedays(tmp_path, 150) == 4

    # the message names the range that the model covers, so that the user can correct the value
    with pytest.raises(ValueError, match=r"No timestep of this model covers 500 days.*100 to 150 days"):
        at.get_timestep_of_timedays(tmp_path, 500)


def test_get_timestep_of_timedays_takes_the_end_of_a_rounded_timesteps_out(tmp_path: Path) -> None:
    """The end of the last timestep is a time of the model, also with the rounded times of timesteps.out.

    ARTIS writes timesteps.out with 6 significant digits. Thus tstart plus twidth gave 349.99967 for an end of 350
    days, and the command refused the end time that its message gave.
    """
    (tmp_path / "timesteps.out").write_text(
        "#timestep tstart_days tmid_days twidth_days\n0 347.653 348.238 1.17172\n1 348.824 349.412 1.17567\n"
    )

    assert at.get_timestep_of_timedays(tmp_path, 350) == 1
    with pytest.raises(ValueError, match="No timestep of this model covers 351 days"):
        at.get_timestep_of_timedays(tmp_path, 351)


def test_scan_deposition(tmp_path: Path) -> None:
    write_timesteps_out(tmp_path)
    deplines = ["#tmid_days gammadep_Lsun positrondep_Lsun total_dep_Lsun"]
    for ts in range(5):
        tmid = 105 + ts * 10
        deplines.append(f"{tmid} {ts + 1.0} {(ts + 1) * 0.1} {(ts + 1) * 1.1}")
    (tmp_path / "deposition.out").write_text("\n".join(deplines) + "\n")

    dep = at.scan_deposition(tmp_path).collect()

    assert dep.height == 5
    assert {"timestep", "tmid_days", "gammadep_Lsun", "positrondep_Lsun", "total_dep_Lsun"} <= set(dep.columns)
    row = dep.filter(pl.col("timestep") == 2)
    assert row["tmid_days"].item() == pytest.approx(125.0)
    assert row["total_dep_Lsun"].item() == pytest.approx(3.3)

    # deposition times that don't line up with the timesteps are rejected
    baddir = tmp_path / "bad"
    baddir.mkdir()
    write_timesteps_out(baddir)
    badlines = ["#tmid_days gammadep_Lsun positrondep_Lsun total_dep_Lsun"]
    badlines.extend(f"{999 + ts} {ts + 1.0} {(ts + 1) * 0.1} {(ts + 1) * 1.1}" for ts in range(5))
    (baddir / "deposition.out").write_text("\n".join(badlines) + "\n")

    with pytest.raises(ValueError, match="Deposition times do not match"):
        at.scan_deposition(baddir).collect()

    # a file with more rows than the model has timesteps gets the same message, not a broadcast error
    longdir = tmp_path / "long"
    longdir.mkdir()
    write_timesteps_out(longdir)
    longlines = deplines + [f"{155 + ts * 10} 1.0 0.1 1.1" for ts in range(2)]
    (longdir / "deposition.out").write_text("\n".join(longlines) + "\n")

    with pytest.raises(ValueError, match="Deposition times do not match"):
        at.scan_deposition(longdir).collect()


def test_escaped_arrivalrange_takes_all_timesteps_for_a_deposition_file_of_a_different_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A deposition.out whose times do not match the timesteps gives the arrival range a warning, not a stop.

    Only the energy rates need deposition.out, but the check of its times stopped every light curve plot of the model.
    """
    from artistools.misc import get_escaped_arrivalrange

    modelcopy = tmp_path / "model"
    modelcopy.mkdir()
    for sourcefile in (at.get_path("testdata") / "testmodel").iterdir():
        (modelcopy / sourcefile.name).symlink_to(sourcefile)
    ntimesteps = len(at.get_timestep_times(modelcopy, loc="mid"))
    deplines = ["#tmid_days gammadep_Lsun positrondep_Lsun total_dep_Lsun"]
    deplines.extend(f"{999 + ts} 1.0 0.1 1.1" for ts in range(ntimesteps))
    (modelcopy / "deposition.out").write_text("\n".join(deplines) + "\n")

    get_escaped_arrivalrange.cache_clear()
    nts_last, _, _ = get_escaped_arrivalrange(modelcopy)
    assert nts_last == ntimesteps - 1
    assert "Deposition times do not match the timesteps. The plot takes every timestep as complete" in (
        capsys.readouterr().err
    )


ESCAPE_SURFACE_MODELS: t.Final = {
    "spherical1d": ("vel_r_edges_kmps 0 1000 3000",),
    "cylindrical2d": ("vel_rcyl_edges_kmps 0 1500 3000", "vel_z_edges_kmps -3000 0 3000"),
    "spherical2d": ("vel_r_edges_kmps 0 1000 3000", "costheta_edges -1 0.1 1"),
    # the two cells of a mirror pair have the same model cell
    "cylindrical2d mirror": ("vel_rcyl_edges_kmps 0 1500 3000", "vel_z_edges_kmps 0 3000", "mirror_plane z=0"),
    "spherical2d mirror": ("vel_r_edges_kmps 0 1000 3000", "costheta_edges 0 1", "mirror_plane z=0"),
}
DIRECT_GRID_OUT: t.Final = "0 0\n1 1\n"
# a model cell with two propagation cells shows a Cartesian grid
CARTESIAN_GRID_OUT: t.Final = "0 0\n1 0\n2 1\n"
# the propagation grid of a mirrored model has the cells of both halves, and a mirror pair has one model cell
MIRROR_GRID_OUT: t.Final = "0 0\n1 1\n2 0\n3 1\n"
CARTESIAN_OVERRIDE_OPTIONS: t.Final = "constexpr std::optional<GridType> GRID_TYPE_OVERRIDE = GridType::CARTESIAN3D;\n"
FORCE_SPHERICAL_OPTIONS: t.Final = (
    "constexpr bool FORCE_SPHERICAL_ESCAPE_SURFACE = true;\n"
    "constexpr int CUBOID_NCOORDGRID_X = 50;\nconstexpr int CUBOID_NCOORDGRID_Y = 50;\n"
    "constexpr int CUBOID_NCOORDGRID_Z = 50;\n"
)


CARTESIAN_COUNT_OPTIONS: t.Final = (
    "constexpr int CUBOID_NCOORDGRID_X = 50;\nconstexpr int CUBOID_NCOORDGRID_Y = 50;\n"
    "constexpr int CUBOID_NCOORDGRID_Z = 50;\n"
)


def write_escape_surface_model(tmp_path: Path, coordinates: str, gridout: str | None, options: str | None) -> Path:
    """Write a model of the time grid of the test model, with vmax = 3000 km/s, grid.out, and artisoptions.h."""
    modelfolder = tmp_path / "model"
    modelfolder.mkdir()
    for sourcefile in (at.get_path("testdata") / "testmodel").iterdir():
        if not sourcefile.name.startswith(("model.txt", "abundances.txt", "grid.out")):
            (modelfolder / sourcefile.name).symlink_to(sourcefile)
    modellines = [
        "format_version 2",
        f"coordinates {coordinates.split(maxsplit=1)[0]}",
        "t_model_init_days 1.0",
        *ESCAPE_SURFACE_MODELS[coordinates],
        "columns inputcellid rho",
        "0 1e-12",
        "1 1e-12",
    ]
    (modelfolder / "model.txt").write_text("\n".join(modellines) + "\n", encoding="utf-8")
    if gridout is not None:
        (modelfolder / "grid.out").write_text(gridout, encoding="utf-8")
    if options is not None:
        (modelfolder / "artisoptions.h").write_text(options, encoding="utf-8")
    return modelfolder


@pytest.mark.parametrize(
    ("coordinates", "gridout", "options", "escapefactor"),
    [
        # without grid.out, the grid of the run is not known, and the Cartesian corner is the safe value
        ("spherical1d", None, None, math.sqrt(3.0)),
        ("spherical1d", DIRECT_GRID_OUT, None, 1.0),
        ("spherical1d", CARTESIAN_GRID_OUT, None, math.sqrt(3.0)),
        # a job that stops early can leave an empty grid.out, which shows no map
        ("spherical1d", "", None, math.sqrt(3.0)),
        ("cylindrical2d", DIRECT_GRID_OUT, None, math.sqrt(2.0)),
        ("cylindrical2d", CARTESIAN_GRID_OUT, None, math.sqrt(3.0)),
        ("spherical2d", None, None, math.sqrt(3.0)),
        ("spherical2d", DIRECT_GRID_OUT, None, 1.0),
        ("spherical2d", CARTESIAN_GRID_OUT, None, math.sqrt(3.0)),
        ("cylindrical2d mirror", MIRROR_GRID_OUT, None, math.sqrt(2.0)),
        # grid.out lists only the cells with matter, and GRID_TYPE_OVERRIDE gives the grid of the run
        ("spherical2d", DIRECT_GRID_OUT, CARTESIAN_OVERRIDE_OPTIONS, math.sqrt(3.0)),
        ("spherical2d", CARTESIAN_GRID_OUT, "constexpr std::optional<GridType> GRID_TYPE_OVERRIDE;\n", 1.0),
        # a different spelling of the Cartesian option gave the grid of the model
        (
            "spherical1d",
            CARTESIAN_GRID_OUT,
            "constexpr std::optional<GridType> GRID_TYPE_OVERRIDE = std::optional{GridType::CARTESIAN3D};\n",
            math.sqrt(3.0),
        ),
        ("spherical2d mirror", MIRROR_GRID_OUT, None, 1.0),
        # a packet escapes at vmax plus one cell diagonal or less: the cell width is 2 vmax / 50 on each axis
        ("spherical1d", CARTESIAN_GRID_OUT, FORCE_SPHERICAL_OPTIONS, 1.0 + math.sqrt(3.0) * 2.0 / 50.0),
        # the option does not apply to a spherical grid
        ("spherical1d", DIRECT_GRID_OUT, FORCE_SPHERICAL_OPTIONS, 1.0),
    ],
)
def test_valid_range_takes_the_escape_surface_of_the_grid_of_the_run(
    tmp_path: Path, coordinates: str, gridout: str | None, options: str | None, escapefactor: float
) -> None:
    """The valid range of the arrival times is t_start (1 + v / c) to t_end (1 - v / c), with v at the escape surface.

    The packets escape at the outer edge of the propagation grid, which has the cells of the model or is a Cartesian
    grid. grid.out shows the grid of a run with its map of the model cells. A spherical grid ends at vmax, a corner
    of a cylindrical grid is at sqrt(2) vmax, and a corner of a Cartesian grid is at sqrt(3) vmax. The range took
    the Cartesian corner for each run, thus it ended too early for a run on a different grid. The start took the
    matter of the largest radius, which is not the corner of the escape surface.
    """
    from artistools.misc import get_escaped_arrivalrange

    modelfolder = write_escape_surface_model(tmp_path, coordinates, gridout, options)
    firststart_days = at.get_timestep_times(modelfolder, loc="start")[0]
    lastend_days = at.get_timestep_times(modelfolder, loc="end")[-1]
    vmax_on_c = 3000.0 * at.constants.km_to_cm / at.constants.C_cm_per_s
    get_escaped_arrivalrange.cache_clear()
    _, validrange_start_days, validrange_end_days = get_escaped_arrivalrange(modelfolder)
    assert validrange_start_days is not None
    assert validrange_end_days is not None
    assert math.isclose(validrange_start_days, firststart_days * (1.0 + escapefactor * vmax_on_c), rel_tol=1e-12)
    assert math.isclose(validrange_end_days, lastend_days * (1.0 - escapefactor * vmax_on_c), rel_tol=1e-12)


@pytest.mark.parametrize(
    ("coordinates", "gridout", "isdirect"),
    [
        ("spherical2d", DIRECT_GRID_OUT, True),
        ("spherical1d", CARTESIAN_GRID_OUT, False),
        ("cylindrical2d mirror", MIRROR_GRID_OUT, True),
        ("spherical2d mirror", MIRROR_GRID_OUT, True),
    ],
)
def test_grid_mapping_of_a_mirrored_model_on_its_own_grid_is_direct(
    tmp_path: Path, coordinates: str, gridout: str, isdirect: bool
) -> None:
    """A mirrored model on its own grid has two propagation cells for each model cell, and sn3d corrects no mass.

    get_grid_mapping gave such a map as not direct. describeinputmodel and comparetogsinetwork then took a Cartesian
    grid of CUBOID_NCOORDGRID_X cells, and they gave a mapped mass and abundance corrections that were not correct.
    """
    modelfolder = write_escape_surface_model(tmp_path, coordinates, gridout, CARTESIAN_COUNT_OPTIONS)
    assert at.misc.get_grid_mapping(modelfolder)[2] == isdirect


def test_average_direction_bins_unequal_bincounts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Averaging must group bins by the phi bin count, which is only distinguishable when the two counts differ."""
    nphibins = 4
    ncosthetabins = 3

    monkeypatch.setattr(dirbins, "get_viewingdirection_phibincount", lambda: nphibins)
    monkeypatch.setattr(dirbins, "get_viewingdirection_costhetabincount", lambda: ncosthetabins)

    # dirbin == costheta_index * nphibins + phi_index, and each frame carries its own dirbin as the value
    dirbindataframes = {
        dirbin: pl.DataFrame({"timestep": [0, 1], "value": [float(dirbin), float(dirbin)]})
        for dirbin in range(nphibins * ncosthetabins)
    }

    # averaging over theta collapses each phi index over all costheta rings: bins p, p + nphibins, p + 2 * nphibins
    averaged = dirbins.average_direction_bins(dirbindataframes, overangle="theta")
    assert sorted(averaged.keys()) == [0, 1, 2, 3]
    for phibin in range(nphibins):
        expected = sum(phibin + n * nphibins for n in range(ncosthetabins)) / ncosthetabins
        assert averaged[phibin].collect()["value"].to_list() == pytest.approx([expected, expected])

    # averaging over phi collapses each contiguous run of nphibins bins
    averaged_phi = dirbins.average_direction_bins(dirbindataframes, overangle="phi")
    assert sorted(averaged_phi.keys()) == [0, 4, 8]
    for start_bin in (0, 4, 8):
        expected = sum(start_bin + n for n in range(nphibins)) / nphibins
        assert averaged_phi[start_bin].collect()["value"].to_list() == pytest.approx([expected, expected])


def test_average_direction_bins_averages_every_column(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every column is averaged, so a column that is not linear in the bins must be derived afterwards.

    This is why scan_lightcurve() derives the magnitude only once the bins are averaged: the mean of the
    magnitudes of the bins is not the magnitude of their mean luminosity.
    """
    nphibins = 4
    ncosthetabins = 3

    monkeypatch.setattr(dirbins, "get_viewingdirection_phibincount", lambda: nphibins)
    monkeypatch.setattr(dirbins, "get_viewingdirection_costhetabincount", lambda: ncosthetabins)

    # one bin of every group is dark, so the mean of the logs is -inf while the log of the mean is finite
    logcol = (pl.col("value").log10()).alias("logvalue")
    dirbindataframes = {
        dirbin: pl.DataFrame({"timestep": [0], "value": [float(dirbin % nphibins)]}).with_columns(logcol)
        for dirbin in range(nphibins * ncosthetabins)
    }

    averaged = dirbins.average_direction_bins(dirbindataframes, overangle="phi")

    meanvalue = sum(range(nphibins)) / nphibins
    for start_bin in (0, 4, 8):
        row = averaged[start_bin].collect()
        assert row["value"].item() == pytest.approx(meanvalue)
        # the column carried through the averaging holds the mean of the logs, which the dark bin sends to -inf
        assert row["logvalue"].item() == -math.inf
        # deriving it from the averaged value instead gives the finite answer that a caller wants
        assert averaged[start_bin].with_columns(logcol).collect()["logvalue"].item() == pytest.approx(
            math.log10(meanvalue)
        )


def test_average_direction_bins_gives_one_row_for_each_rounded_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Times that differ because the file rounds them gave extra rows, each with a partial sum."""
    monkeypatch.setattr(dirbins, "get_viewingdirection_phibincount", lambda: 2)
    monkeypatch.setattr(dirbins, "get_viewingdirection_costhetabincount", lambda: 1)

    averaged = dirbins.average_direction_bins(
        {
            0: pl.DataFrame({"time_days": [3.17156, 4.0], "value": [2.0, 2.0]}),
            1: pl.DataFrame({"time_days": [3.17155, 4.0], "value": [4.0, 4.0]}),
        },
        overangle="phi",
    )[0].collect()
    assert averaged["time_days"].to_list() == [3.17156, 4.0]
    assert averaged["value"].to_list() == pytest.approx([3.0, 3.0])

    with pytest.raises(ValueError, match="does not agree"):
        dirbins.average_direction_bins(
            {
                0: pl.DataFrame({"time_days": [3.0, 4.0], "value": [2.0, 2.0]}),
                1: pl.DataFrame({"time_days": [3.1, 4.0], "value": [4.0, 4.0]}),
            },
            overangle="phi",
        )


def test_glob_characters_in_a_model_path_are_literal(tmp_path: Path) -> None:
    """A model folder named model[12] gave the rows of the folders model1 and model2."""
    for foldername, tstart in (("model1", 10), ("model2", 20), ("model[12]", 99)):
        (tmp_path / foldername).mkdir()
        (tmp_path / foldername / "timesteps.out").write_text(
            f"#timestep tstart_days tmid_days twidth_days\n0 {tstart} {tstart + 0.5} 1\n"
        )

    modelfolder = tmp_path / "model[12]"
    assert at.misc.scan_timesteps(modelfolder).collect()["tstart_days"].to_list() == [99.0]
    assert scan_lines(modelfolder / "timesteps.out").collect().height == 2


def test_centre_direction_of_each_dirbin_is_in_that_dirbin() -> None:
    """The packet binning of ARTIS puts the centre direction of each direction bin into that bin.

    The trough estimate of plotlinecontributions took phi = 2 pi (phibin + 0.5) / nphibins. The phi bins of ARTIS
    descend and reverse at the middle bin, thus -troughdirbin 90 put the observer in a different direction bin.
    """
    from artistools.packets.core import add_packet_directions_lazypolars
    from artistools.packets.core import bin_packet_directions_polars

    ndirbins = at.misc.get_viewingdirectionbincount()
    directions = np.array([dirbins.get_dirbin_centre_direction(dirbin) for dirbin in range(ndirbins)])
    dfdirections = pl.DataFrame({"dirx": directions[:, 0], "diry": directions[:, 1], "dirz": directions[:, 2]})
    dfbinned = bin_packet_directions_polars(add_packet_directions_lazypolars(dfdirections)).collect()
    assert dfbinned["dirbin"].to_list() == list(range(ndirbins))


def test_get_time_range_without_clamping_inside_the_outer_half_timesteps(tmp_path: Path) -> None:
    """A range after the last mid time or before the first mid time is inside the timesteps of the model."""
    write_timesteps_out(tmp_path)

    assert at.misc.get_time_range(tmp_path, timedays_range_str="147-149", clamp_to_timesteps=False)[:2] == (4, 4)
    assert at.misc.get_time_range(tmp_path, timedays_range_str="101-103", clamp_to_timesteps=False)[:2] == (0, 0)

    with pytest.raises(ValueError, match="greater than all timesteps"):
        at.misc.get_time_range(tmp_path, timedays_range_str="151-152", clamp_to_timesteps=False)
    with pytest.raises(ValueError, match="less than all timesteps"):
        at.misc.get_time_range(tmp_path, timedays_range_str="90-95", clamp_to_timesteps=False)


def test_get_time_range_refuses_a_reversed_range_and_a_range_with_no_width(tmp_path: Path) -> None:
    """A caller divides by the width of the range in days.

    Without the clamp, 130-120 gave a negative width and a plot of zeros, and 130-130 gave a width of zero.
    """
    write_timesteps_out(tmp_path)

    for clamp in (True, False):
        with pytest.raises(ValueError, match="starts after its end"):
            at.misc.get_time_range(tmp_path, timedays_range_str="130-120", clamp_to_timesteps=clamp)

    with pytest.raises(ValueError, match="has no width"):
        at.misc.get_time_range(tmp_path, timedays_range_str="130-130", clamp_to_timesteps=False)

    # -timemin and -timemax reach the same bounds
    with pytest.raises(ValueError, match="has no width"):
        at.misc.get_time_range(tmp_path, timemin=130, timemax=130, clamp_to_timesteps=False)
    with pytest.raises(ValueError, match="starts after its end"):
        at.misc.get_time_range(tmp_path, timemin=130, timemax=125, clamp_to_timesteps=False)

    # a bound that only touches the model gives the result of a time outside it. An error stopped a plot of several
    # models, and the plot must skip this model alone
    for clamp in (True, False):
        assert at.misc.get_time_range(tmp_path, timemin=150, clamp_to_timesteps=clamp)[:2] == (-1, -1)
        assert at.misc.get_time_range(tmp_path, timemax=100, clamp_to_timesteps=clamp)[:2] == (-1, -1)


def test_get_time_range_timesteps_without_clamping(tmp_path: Path) -> None:
    """A timestep range gives no times in days, so the timestep bounds must be used even when not clamping."""
    write_timesteps_out(tmp_path)

    for clamp in (True, False):
        timestepmin, timestepmax, tlow, thigh = at.misc.get_time_range(
            tmp_path, timestep_range_str="1-3", clamp_to_timesteps=clamp
        )
        assert (timestepmin, timestepmax) == (1, 3)
        assert tlow == pytest.approx(at.get_timestep_times(tmp_path, loc="start")[1])
        assert thigh == pytest.approx(at.get_timestep_times(tmp_path, loc="end")[3])

    # a plot reads one range of timesteps. A list gave the range between its ends, thus the plot
    # held the timesteps that the user left out as well
    with pytest.raises(ValueError, match="names no single range"):
        at.misc.get_time_range(tmp_path, timestep_range_str="1,3")

    # the ends of a range in either order name the same timesteps
    assert at.misc.get_time_range(tmp_path, timestep_range_str="3-1")[:2] == (1, 3)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs a platform with a fork start method")
def test_parallel_map_works_when_fork_is_the_default_start_method(tmp_path: Path) -> None:
    """parallel_map must run its workers under spawn even when the interpreter default is fork.

    process_map shares one progress-bar lock with its workers, and tqdm builds that lock from the default
    context, so the pool has to run in that same context. Passing an mp_context to the pool instead of setting
    the default raises "A SemLock created in a fork context is being shared with a process in a spawn context"
    wherever fork is the default, which was every Linux run before Python 3.14.

    This runs in a subprocess: the default start method is process-wide state, so setting it here would leak
    into the rest of the session, and a broken parallel_map would fork a pytest process full of threads.
    """
    script = tmp_path / "forkdefault.py"
    script.write_text(
        """
import multiprocessing as mp
import sys

import artistools as at


def square(x):
    return x * x


if __name__ == "__main__":
    mp.set_start_method("fork", force=True)

    # a bar comes first, as the estimator reader and the packet reader make one. Its lock must come
    # from a spawn context, or the pool below meets a lock of the fork context
    bar = at.misc.general.get_progress_class()
    for _ in bar(range(2), desc="a bar before the pool"):
        pass

    # a bar starts no process, thus the default start method of the caller stands
    assert mp.get_start_method() == "fork", mp.get_start_method()

    assert at.misc.parallel_map(square, range(4)) == [0, 1, 4, 9]

    # the pool takes a spawn context of its own, thus the default of the process stays for the code of the user
    assert mp.get_start_method() == "fork", mp.get_start_method()
    print("OK")
""",
        encoding="utf-8",
    )

    # put the package's parent on the child's path, so this works from an editable or a plain install
    env = os.environ.copy()
    packageparent = str(at.get_path("artistools_repository"))
    env["PYTHONPATH"] = os.pathsep.join([packageparent, env["PYTHONPATH"]]) if "PYTHONPATH" in env else packageparent

    proc = subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
        [sys.executable, str(script)], capture_output=True, text=True, check=False, cwd=tmp_path, env=env
    )

    assert proc.returncode == 0, f"parallel_map failed under a fork default:\n{proc.stderr}"
    assert "OK" in proc.stdout


def test_drop_trailing_null_column() -> None:
    """The all-null trailing column must go, but only when there is data to judge it by.

    is_null().all() is vacuously true over an empty column, so a file with no data rows would otherwise lose a
    real column and no longer match the schema of its sibling rank files.
    """
    # a genuine trailing null column, as a line-ending space produces
    assert at.misc.drop_trailing_null_column(pl.DataFrame({"a": [1, 2], "b": [None, None]})).columns == ["a"]
    assert at.misc.drop_trailing_null_column(
        pl.LazyFrame({"a": [1, 2], "b": [None, None]})
    ).collect_schema().names() == ["a"]

    # a real last column, including one that is only partly null, must stay
    assert at.misc.drop_trailing_null_column(pl.DataFrame({"a": [1, 2], "b": [3, 4]})).columns == ["a", "b"]
    assert at.misc.drop_trailing_null_column(pl.DataFrame({"a": [1, 2], "b": [None, 4]})).columns == ["a", "b"]

    # no rows means nothing to judge, so keep every column
    emptyschema = {"a": pl.Int64, "b": pl.Float64}
    assert at.misc.drop_trailing_null_column(pl.DataFrame({"a": [], "b": []}, schema=emptyschema)).columns == ["a", "b"]
    assert at.misc.drop_trailing_null_column(
        pl.LazyFrame({"a": [], "b": []}, schema=emptyschema)
    ).collect_schema().names() == ["a", "b"]


def test_shorten_middle_keeps_both_ends() -> None:
    """A long name of a model folder keeps the name of the model at the start and the details at the end."""
    name = "w7_outercut_20260816_150_410d_2e9pkt_develop_3dgrid50_virgo"
    short = at.misc.modelinfo.shorten_middle(name, 50)

    assert len(short) == 50
    assert short.startswith("w7_outercut")
    assert short.endswith("virgo")
    assert "..." in short

    # a name that fits stays whole, and no maximum length leaves it alone
    assert at.misc.modelinfo.shorten_middle("testmodel", 50) == "testmodel"
    assert at.misc.modelinfo.shorten_middle(name, None) == name


def test_check_time_selection_refuses_two_ways_to_name_one_range() -> None:
    """-timestep, -timedays, and the pair -timemin/-timemax each name a time range, thus one may come.

    get_time_range reads the range of -timedays alone, thus "-timedays 250-300 -timemin 280" gave the
    range of -timedays and took no notice of the bound.
    """
    import artistools.spectra.plotspectra

    parser = at.misc.argparser.SuggestingArgumentParser()
    artistools.spectra.plotspectra.addargs(parser)

    for argsraw in (
        [".", "-timestep", "40", "-timemin", "100", "-timemax", "200"],
        [".", "-timedays", "250-300", "-timemin", "280"],
        [".", "-timestep", "40", "-timedays", "300"],
        [".", "-timedays", "250-300", "-timemax", "280"],
        # plotspectra replaced -timedays with the first time of the list, and gave no message
        [".", "-timedayslist", "280", "300", "-timedays", "290"],
    ):
        with pytest.raises(SystemExit) as excinfo:
            at.misc.check_time_selection(parser, parser.parse_args(argsraw), argsraw)
        assert excinfo.value.code == 1, argsraw

    # each way on its own is accepted
    for argsraw in ([".", "-timestep", "40"], [".", "-timedays", "300"], [".", "-timemin", "290", "-timemax", "310"]):
        at.misc.check_time_selection(parser, parser.parse_args(argsraw))


def get_parser_with_a_default_timestep() -> "at.misc.argparser.SuggestingArgumentParser":
    """Return a parser of -timestep with the default last, and of -timedays."""
    parser = at.misc.argparser.SuggestingArgumentParser()
    at.misc.addarg_timestep(parser, default="last")
    at.misc.addarg_timedays(parser, kind="float")
    return parser


def test_check_time_selection_reads_a_flag_that_repeats_its_default() -> None:
    """A value that the user typed counts, even when it is the same as the default of the parser."""
    parser = get_parser_with_a_default_timestep()
    default = parser.get_default("timestep")

    # the user names both, and the timestep happens to be the default, thus a test of the value alone
    # would miss the conflict
    argsraw = ["-timestep", str(default), "-timedays", "300"]
    with pytest.raises(SystemExit) as excinfo:
        at.misc.check_time_selection(parser, parser.parse_args(argsraw), argsraw)
    assert excinfo.value.code == 1


@pytest.mark.parametrize("has_allranks_file", [False, True])
def test_read_rank_outputfiles_names_an_empty_cell(tmp_path: Path, has_allranks_file: bool) -> None:
    """A cell that holds no matter must say so, and not name a file that it never had.

    A file of all ranks has no row for such a cell, and the reader then gave an empty frame without a message. A list
    of such cells gave FileNotFoundError from the files of the ranks, but an empty frame from a file of all ranks.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    (tmp_path / "modelgridrankassignments.out").write_text("#rank nstart ndo ndo_nonempty\n0 0 1 0\n")
    # a folder counts as a job folder when it holds an estimators file
    # ARTIS ends each cell of an estimator file with an empty line, and a reader takes a cell without it as cut
    (tmp_path / "estimators_0000.out").write_text("timestep 0 modelgridindex 0\n\n")
    (tmp_path / "model.txt").write_text("1\n1.0\n0 0.0 0.0 0.0 0.0\n")
    if has_allranks_file:
        (tmp_path / "nlte_allranks.out").write_text("timestep modelgridindex n_NLTE\n")

    for modelgridindex in (0, [0]):
        with pytest.raises(ValueError, match="Cell 0 holds no matter"):
            read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", modelgridindex=modelgridindex)


def write_rank_output_model(modelpath: Path, rowsoffolder: dict[str, list[tuple[int, int, float]]]) -> None:
    """Write a model of five cells whose job folders hold one nlte file each.

    rowsoffolder names each job folder, and it gives the timestep, the cell, and the value of each
    row of the nlte file of that folder. A name of "." puts the files in the model folder itself.
    """
    modelpath.mkdir(parents=True, exist_ok=True)
    (modelpath / "model.txt").write_text(
        "5\n1.0\n" + "".join(f"{cell} {cell + 1}.0 0.0 0.0 0.0\n" for cell in range(5)), encoding="utf-8"
    )
    # get_nprocs reads the number of MPI processes from line 22 of input.txt
    (modelpath / "input.txt").write_text("\n".join(["0"] * 21 + ["1"]) + "\n", encoding="utf-8")

    for foldername, rows in rowsoffolder.items():
        folderpath = modelpath / foldername
        folderpath.mkdir(parents=True, exist_ok=True)
        # a folder counts as a job folder when it holds an estimators file. ARTIS ends each cell with an empty line
        timesteps = sorted({timestep for timestep, _, _ in rows})
        (folderpath / "estimators_0000.out").write_text(
            "".join(f"timestep {timestep} modelgridindex 0\n\n" for timestep in timesteps), encoding="utf-8"
        )
        (folderpath / "nlte_0000.out").write_text(
            "timestep modelgridindex n_NLTE\n"
            + "".join(f"{timestep} {cell} {value}\n" for timestep, cell, value in rows),
            encoding="utf-8",
        )


def test_read_rank_outputfiles_takes_a_cell_list(tmp_path: Path) -> None:
    """A sequence of cells must give the same rows as the single-cell call that it replaces.

    A model of one cell gives the same rows for every selection, thus this model holds five.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    write_rank_output_model(tmp_path, {".": [(0, cell, cell + 0.5) for cell in range(5)]})

    df_single = read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", timestep=0, modelgridindex=3)
    df_list = read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", timestep=0, modelgridindex=[3])
    pltest.assert_frame_equal(df_list, df_single)
    assert df_single.height == 1

    # a negative cell number means no filter, also inside a sequence
    df_all = read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", timestep=0, modelgridindex=[3, -1])
    assert df_all.height == 5, "a negative cell number must take every cell"
    pltest.assert_frame_equal(df_all, read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", timestep=0))


def test_read_rank_outputfiles_drops_the_repeated_timestep_of_a_restart(tmp_path: Path) -> None:
    """A restarted run writes its first timestep again, thus the rows of the earlier folder stay.

    The code concatenated every job folder, thus each row of the repeated timestep appeared two times.
    A plot of that timestep then read two values for one cell.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    write_rank_output_model(
        tmp_path,
        {
            "job0": [(0, 0, 1.0), (1, 0, 2.0)],
            # the restart computes timestep 1 again, and it writes another value for it. It also
            # writes cell 4, which the folder before it never held
            "job1": [(1, 0, 9.0), (1, 4, 8.0), (2, 0, 3.0)],
        },
    )

    dfout = read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out")

    assert dfout.filter(modelgridindex=0)["timestep"].to_list() == [0, 1, 2], "each timestep must appear one time"
    assert dfout.filter(timestep=1, modelgridindex=0)["n_NLTE"].item() == 2, "the rows of the earlier folder stay"

    # the earlier folder holds no row for cell 4, thus the row of the later folder stays
    assert dfout.filter(timestep=1, modelgridindex=4)["n_NLTE"].item() == 8


def write_restart_rank_files(
    modelpath: Path,
    filename: str,
    timestepsoffolder: dict[str, list[int]],
    rowsoffolder: dict[str, list[tuple[int, int]]],
) -> None:
    """Write a model of two cells with a rank file and an estimator file in each job folder.

    rowsoffolder gives the timestep and the cell of each row. The value of a row is the index of its folder.
    """
    write_rank_output_model(modelpath, {})
    for folderindex, (foldername, rows) in enumerate(rowsoffolder.items()):
        (modelpath / foldername).mkdir()
        (modelpath / foldername / "estimators_0000.out").write_text(
            "".join(f"timestep {timestep} modelgridindex 0\n\n" for timestep in timestepsoffolder[foldername]),
            encoding="utf-8",
        )
        (modelpath / foldername / filename).write_text(
            "timestep modelgridindex value\n"
            + "".join(f"{timestep} {cell} {folderindex}\n" for timestep, cell in rows),
            encoding="utf-8",
        )


@pytest.mark.parametrize("job0timesteps", [[0, 1, 2], [0, 1]])
def test_read_rank_outputfiles_takes_the_last_timestep_of_a_stopped_job_from_the_restart(
    tmp_path: Path, job0timesteps: list[int]
) -> None:
    """A job that stops in the update of the grid at timestep 2 restarts at 1. Thus the restart gives timestep 2.

    The earliest folder of each cell and timestep kept its rows, thus a cell of the stopped job kept its partial rows.
    The conversion of the estimators drops the incomplete timestep 2 of the stopped job.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    fullrows = [(timestep, cell) for timestep in (1, 2, 3) for cell in (0, 1) for _ in range(3)]
    write_restart_rank_files(
        tmp_path,
        "nlte_0000.out",
        {"job0": job0timesteps, "job1": [1, 2, 3]},
        {
            # the job stopped after it wrote two of the three rows of cell 1 at timestep 2
            "job0": [(timestep, cell) for timestep in (0, 1) for cell in (0, 1) for _ in range(3)]
            + [(2, 0)] * 3
            + [(2, 1)] * 2,
            "job1": fullrows,
        },
    )

    dfout = read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out")

    dfcounts = dfout.group_by("timestep", "modelgridindex").agg(pl.len(), pl.col("value").max()).sort(pl.all())
    assert dfcounts.rows() == [
        (0, 0, 3, 0),
        (0, 1, 3, 0),
        (1, 0, 3, 0),
        (1, 1, 3, 0),
        (2, 0, 3, 1),
        (2, 1, 3, 1),
        (3, 0, 3, 1),
        (3, 1, 3, 1),
    ]


def test_read_rank_outputfiles_takes_the_complete_cell_of_two_jobs_that_stopped_at_one_timestep(tmp_path: Path) -> None:
    """The last timestep of the stopped job and of its restart can both be partial, thus the count of the rows decides.

    The reader took the rows of the restart, also when the restart still wrote the cell. The estimators of the stopped
    job can lack the timestep, and a selection of the timestep then left out the complete cell.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    completecell = [(2, 0, 0.5), (2, 0, 1.5)]
    partialcell = [(2, 0, 10.5)]
    earlierrows = [(timestep, 0, 0.5) for timestep in (0, 1)]
    for modelname, stoppedrows, restartrows in (
        ("partialrestart", completecell, partialcell),
        ("droppedtimestep", completecell, partialcell),
        ("partialstoppedjob", partialcell, completecell),
    ):
        write_rank_output_model(
            tmp_path / modelname, {"job0": [*earlierrows, *stoppedrows], "job1": [(1, 0, 10.5), *restartrows]}
        )
        if modelname == "droppedtimestep":
            (tmp_path / modelname / "job0" / "estimators_0000.out").write_text(
                "timestep 0 modelgridindex 0\n\ntimestep 1 modelgridindex 0\n\n", encoding="utf-8"
            )
        dfout = read_rank_outputfiles(tmp_path / modelname, "nlte_{mpirank:04d}.out", timestep=2)
        assert dfout.rows() == completecell

    # the stopped job possibly holds rows of timestep 2, thus a user can delete its files and still read the timestep
    (tmp_path / "droppedtimestep" / "job0" / "nlte_0000.out").unlink()
    dfout = read_rank_outputfiles(tmp_path / "droppedtimestep", "nlte_{mpirank:04d}.out", timestep=2)
    assert dfout.rows() == partialcell


def test_read_rank_outputfiles_takes_the_earlier_of_two_complete_folders(tmp_path: Path) -> None:
    """The earlier folder gives a timestep that two folders hold completely, as in scan_estimators.

    ARTIS writes no rows for an element with no NLTE solution. Thus the rows of two complete cells can differ in number,
    and the count of the rows selected the later folder.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    rowsoffolder = {
        "job0": [(0, 0, 0.5), (1, 0, 0.5)],
        "job1": [(timestep, 0, value) for timestep in (0, 1, 2) for value in (10.5, 11.5)],
    }
    write_rank_output_model(tmp_path, rowsoffolder)
    assert read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", timestep=0).rows() == [(0, 0, 0.5)]


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("laterlevels", ["1 -1\n1 0 26 2 -1", "0 2\n1 0 26 1 -1", "0 2\n1 0 28 0 3"])
def test_nlte_solution_states_select_the_same_job_as_the_level_populations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: bool, laterlevels: str
) -> None:
    """Check that solution states and level populations come from the same job at a partial timestep."""
    from artistools.misc import modelinfo
    from artistools.nltepops.core import read_nlte_solution_states
    from artistools.nltepops.core import read_nltepops_cached

    if cache:
        monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(tmp_path, {job: [(0, 0, 1.0), (1, 0, 1.0)] for job in ("job0", "job1")})
    for job, levels in (("job0", "1 2"), ("job1", laterlevels)):
        (tmp_path / job / "nlte_0000.out").write_text(
            f"timestep modelgridindex Z level n_NLTE\n0 0 26 1 1\n1 0 26 {levels}\n", encoding="utf-8"
        )
    # read_nltepops leaves out each element with no solution
    populations = read_nltepops_cached(tmp_path, None, None)
    assert populations.filter(timestep=1).height == 2
    expected = (
        populations
        .lazy()
        .filter(pl.col("level") != 0)
        .group_by("timestep", "modelgridindex", "Z")
        .agg(holdssolution=(pl.col("n_NLTE") >= 0).all())
        .collect()
    )
    pltest.assert_frame_equal(read_nlte_solution_states(tmp_path), expected, check_row_order=False)


def test_the_cache_of_the_rank_files_keeps_the_type_of_a_column_that_ends_with_nan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch of the last line alone can give a column the type String, which changed the type in the cache."""
    from artistools.misc import modelinfo

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(tmp_path, {".": [(0, 0, 0.5), (1, 0, math.nan)]})
    (tmp_path / "nlte_0000.out").rename(tmp_path / "nlte_allranks.out")
    dfout = modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename="nltecache.parquet")
    assert (tmp_path / "nltecache.parquet").is_file()
    assert dfout["n_NLTE"].dtype == pl.Float64


@pytest.mark.parametrize("restarttimesteps", [[2, 3], [2]])
def test_read_rank_outputfiles_takes_the_packet_events_of_a_repeated_timestep_from_the_restart(
    tmp_path: Path, restarttimesteps: list[int]
) -> None:
    """A restart at timestep 2 does the propagation of timestep 2 again, thus it gives the macro atom rows of 2.

    A job that stops during the propagation leaves part of the macro atom rows of that timestep. The restart gives all
    the rows of timestep 2. Thus a cell with no row in the restart had no event, and the row of the stopped job is
    incorrect, also when a selection of the cell removes the rows of the restart.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    write_restart_rank_files(
        tmp_path,
        "macroatom_0000.out",
        {"job0": [0, 1, 2], "job1": restarttimesteps},
        {
            "job0": [(0, 0), (0, 0), (1, 0), (1, 0), (2, 0), (2, 1)],
            "job1": [(timestep, 0) for timestep in restarttimesteps for _ in range(2)],
        },
    )

    dfout = read_rank_outputfiles(tmp_path, "macroatom_{mpirank:04d}.out")

    assert dfout.rows() == [
        *[(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0)],
        *((timestep, 0, 1) for timestep in restarttimesteps for _ in range(2)),
    ]
    assert read_rank_outputfiles(tmp_path, "macroatom_{mpirank:04d}.out", modelgridindex=1).is_empty()


def test_read_rank_outputfiles_takes_the_packet_events_of_a_timestep_from_one_job_folder(tmp_path: Path) -> None:
    """One job folder gives the packet events of a timestep, also after a restart at an earlier timestep.

    The comparison of each folder with the next folder alone gave two complete folders for timesteps 1 and 2. Thus the
    result held their rows two times. With no estimator files, the first folder gave the partial rows of cell 0.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    timestepsoffolder = {"job0": [0, 1, 2, 3], "job1": [3, 4], "job2": [1, 2, 3, 4, 5]}
    write_restart_rank_files(
        tmp_path,
        "macroatom_0000.out",
        timestepsoffolder,
        {
            foldername: [
                (timestep, cell) for timestep in timesteps for cell in ((0,) if foldername == "job0" else (0, 1))
            ]
            for foldername, timesteps in timestepsoffolder.items()
        },
    )

    def get_folders_of_timesteps() -> list[tuple[int, list[int]]]:
        dfout = read_rank_outputfiles(tmp_path, "macroatom_{mpirank:04d}.out")
        return dfout.group_by("timestep").agg(pl.col("value")).sort("timestep").rows()

    assert get_folders_of_timesteps() == [(0, [0]), (1, [0]), (2, [0]), (3, [1, 1]), (4, [2, 2]), (5, [2, 2])]

    for estimatorfile in tmp_path.glob("*/estimators_*.out"):
        estimatorfile.unlink()
    at.misc.get_runfolder_timesteps.cache_clear()
    # a restart repeats the propagation, thus the last folder with a timestep gives all its packet events
    assert get_folders_of_timesteps() == [(0, [0]), *((timestep, [2, 2]) for timestep in range(1, 6))]

    # the last folder has no event in cell 0 at timestep 1, thus the event of the first folder is not in the result
    (tmp_path / "job2" / "macroatom_0000.out").write_text("timestep modelgridindex value\n1 1 2\n", encoding="utf-8")
    dfcell = read_rank_outputfiles(tmp_path, "macroatom_{mpirank:04d}.out", modelgridindex=0)
    assert dfcell.rows() == [(0, 0, 0), (2, 0, 0), (3, 0, 1), (4, 0, 1)]


def test_read_rank_outputfiles_reads_a_model_with_no_estimator_files(tmp_path: Path) -> None:
    """A model with nlte files and no estimator files gives its rows. plotnltepops -exc-temperature needs this.

    The estimator files give the timesteps of each job folder, thus the reader found no job folder and no file.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    write_rank_output_model(tmp_path, {"job0": [(0, 0, 1.0), (1, 0, 2.0)], "job1": [(1, 0, 9.0), (2, 0, 3.0)]})
    for estimatorfile in tmp_path.glob("*/estimators_*.out"):
        estimatorfile.unlink()

    dfout = read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out")
    assert dfout["timestep"].to_list() == [0, 1, 2]
    assert dfout["n_NLTE"].to_list() == pytest.approx([1.0, 2.0, 3.0])
    assert read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", timestep=2)["n_NLTE"].to_list() == pytest.approx([
        3.0
    ])


def test_read_rank_outputfiles_reads_the_cache_of_a_model_with_no_text_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An archived model with the nlte cache alone gives its rows. The search took only the names of the text files."""
    from artistools.misc import modelinfo

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(tmp_path, {"job0": [(0, 0, 1.0), (1, 0, 2.0)]})
    cachefilename = "nltecache.parquet"
    dffromtext = modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename=cachefilename)
    for textfile in (tmp_path / "job0").glob("*.out"):
        textfile.unlink()
    modelinfo.get_runfolder_timesteps.cache_clear()

    dffromcache = modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename=cachefilename)
    pltest.assert_frame_equal(dffromcache, dffromtext)


def test_read_rank_outputfiles_of_a_timestep_list_equals_the_filter_of_a_full_read(tmp_path: Path) -> None:
    """A list of timesteps must give the rows of a read of all timesteps, and also for a restart."""
    from artistools.misc.modelinfo import read_rank_outputfiles

    write_rank_output_model(
        tmp_path, {"job0": [(0, 0, 1.0), (1, 0, 2.0)], "job1": [(1, 0, 9.0), (1, 4, 8.0), (2, 0, 3.0)]}
    )
    filename = "nlte_{mpirank:04d}.out"
    for timesteps in ([0, 2], [1, 2], [1, 7]):
        pltest.assert_frame_equal(
            read_rank_outputfiles(tmp_path, filename, timestep=timesteps),
            read_rank_outputfiles(tmp_path, filename).filter(pl.col("timestep").is_in(timesteps)),
        )

    dfnotimestep = read_rank_outputfiles(tmp_path, filename, timestep=[6, 7])
    assert dfnotimestep.is_empty()
    assert dfnotimestep.schema["n_NLTE"] == pl.Float64


@pytest.mark.parametrize("timestep", [1, [1]])
def test_read_nltepops_of_one_timestep_keeps_the_cells_of_a_restart(tmp_path: Path, timestep: int | list[int]) -> None:
    """A read of one timestep must read each job folder, because a later job folder can hold more cells."""
    # the restart stopped after its repeated timestep, thus its folder holds no new timestep
    write_rank_output_model(tmp_path, {"job0": [(1, 0, 2.0)], "job1": [(1, 0, 9.0), (1, 4, 8.0)]})

    dfpops = at.nltepops.read_nltepops(tmp_path, timestep=timestep).sort("modelgridindex")

    assert dfpops["modelgridindex"].to_list() == [0, 4]
    assert dfpops["n_NLTE"].to_list() == [2, 8]
    pltest.assert_frame_equal(at.nltepops.read_nltepops(tmp_path).sort("modelgridindex"), dfpops)


@pytest.mark.parametrize("textform", ["rank_file", "compressed_rank_file", "allranks_file"])
def test_parquet_cache_of_the_rank_text_gives_the_rows_of_the_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, textform: str
) -> None:
    """The cache must give the rows of the text for each selection and for a restart, and a new text must replace it."""
    from artistools.misc.modelinfo import read_rank_outputfiles

    monkeypatch.setattr("artistools.misc.modelinfo.MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(
        tmp_path,
        {
            "job0": [(0, cell, cell + 0.5) for cell in range(3)] + [(1, 0, 2.0)],
            "job1": [(1, 0, 9.0), (1, 4, 8.0), (2, 2, 3.0), (2, 0, 4.0)],
        },
    )
    if textform == "compressed_rank_file":
        for rankfile in tmp_path.glob("job*/nlte_0000.out"):
            with gzip.open(rankfile.with_suffix(".out.gz"), "wb") as fout:
                fout.write(rankfile.read_bytes())
            rankfile.unlink()
    elif textform == "allranks_file":
        for rankfile in tmp_path.glob("job*/nlte_0000.out"):
            rankfile.rename(rankfile.with_name("nlte_allranks.out"))

    filename = "nlte_{mpirank:04d}.out"
    cachename = "nltecache.parquet"
    sortkeys = ["timestep", "modelgridindex", "n_NLTE"]
    for timestep, cells in ((None, None), (1, None), ([0, 2], None), (None, 2), (1, [0, 4])):
        pltest.assert_frame_equal(
            read_rank_outputfiles(
                tmp_path, filename, timestep=timestep, modelgridindex=cells, cachefilename=cachename
            ).sort(sortkeys),
            read_rank_outputfiles(tmp_path, filename, timestep=timestep, modelgridindex=cells).sort(sortkeys),
        )
    assert (tmp_path / "job0" / cachename).is_file()
    assert (tmp_path / "job1" / cachename).is_file()

    # a text that a new job writes must replace the rows of the cache
    textfile = next((tmp_path / "job0").glob("nlte_*.out*"))
    newtext = "timestep modelgridindex n_NLTE\n0 0 77.5\n"
    if textform == "compressed_rank_file":
        with gzip.open(textfile, "wb") as fout:
            fout.write(newtext.encode())
    else:
        textfile.write_text(newtext, encoding="utf-8")
    os.utime(textfile, (textfile.stat().st_atime, textfile.stat().st_mtime + 100.0))
    dfnew = read_rank_outputfiles(tmp_path, filename, timestep=0, cachefilename=cachename)
    assert dfnew["n_NLTE"].to_list() == [77.5]


def test_parquet_cache_of_the_rank_text_follows_the_state_of_the_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change during a conversion, a change inside the tolerance, and archived text must give the correct rows."""
    from artistools.misc import modelinfo

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(tmp_path, {"job0": [(0, cell, cell + 0.5) for cell in range(3)]})
    cachefile = tmp_path / "job0" / "nltecache.parquet"
    textfile = tmp_path / "job0" / "nlte_0000.out"

    def read_rows() -> pl.DataFrame:
        return modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename=cachefile.name).sort(
            "timestep", "modelgridindex"
        )

    with mock.patch.object(modelinfo, "get_rank_text_state", side_effect=[(1.0, 1), (2.0, 1)]):
        assert read_rows()["n_NLTE"].to_list() == [0.5, 1.5, 2.5]
    assert not cachefile.exists()

    assert read_rows().height == 3
    assert cachefile.is_file()

    # an append that keeps the time of the file changes only the size
    mtime = textfile.stat().st_mtime
    with textfile.open("a", encoding="utf-8") as ftext:
        ftext.write("1 0 8.5\n")
    os.utime(textfile, (mtime, mtime))
    dfappended = read_rows()
    assert dfappended["n_NLTE"].to_list() == [0.5, 1.5, 2.5, 8.5]

    textfile.unlink()
    pltest.assert_frame_equal(read_rows(), dfappended)


def test_parquet_cache_of_the_rank_text_stays_for_a_slightly_older_file_of_all_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file of all ranks that is 10 s older than the files of the ranks replaced the only copy of a timestep."""
    from artistools.misc import modelinfo

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(tmp_path, {"job0": [(0, 0, 1.0), (1, 0, 2.0)]})
    filename, cachename = "nlte_{mpirank:04d}.out", "nltecache.parquet"
    rankfile = tmp_path / "job0" / "nlte_0000.out"
    dfranks = modelinfo.read_rank_outputfiles(tmp_path, filename, cachefilename=cachename)
    allranksfile = rankfile.with_name("nlte_allranks.out")
    allranksfile.write_text("timestep modelgridindex n_NLTE\n0 0 1.0\n", encoding="utf-8")
    oldertime = rankfile.stat().st_mtime - 10.0
    os.utime(allranksfile, (oldertime, oldertime))
    rankfile.unlink()

    pltest.assert_frame_equal(modelinfo.read_rank_outputfiles(tmp_path, filename, cachefilename=cachename), dfranks)
    onlycopystate = modelinfo.get_rank_text_cache_only_copy_state(tmp_path, tmp_path / "job0", filename, cachename)
    assert onlycopystate == ([], True)


def test_parquet_cache_of_the_rank_text_warns_of_newer_text_with_absent_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A read that must use the cache must warn when a file of a rank that remains is newer than the cache."""
    from artistools.misc import modelinfo

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(tmp_path, {"job0": [(0, cell, cell + 0.5) for cell in range(2)]})
    runfolder = tmp_path / "job0"
    # line 22 of input.txt gives the number of MPI processes
    (tmp_path / "input.txt").write_text("\n".join(["0"] * 21 + ["2"]) + "\n", encoding="utf-8")
    rankzero = runfolder / "nlte_0000.out"
    rankone = runfolder / "nlte_0001.out"
    rankone.write_text("timestep modelgridindex n_NLTE\n0 3 3.5\n0 4 4.5\n", encoding="utf-8")

    def read_values() -> list[float]:
        dfrows = modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename="nltecache.parquet")
        return dfrows.sort("modelgridindex")["n_NLTE"].to_list()

    assert read_values() == [0.5, 1.5, 3.5, 4.5]
    assert (runfolder / "nltecache.parquet").is_file()

    rankone.unlink()
    capsys.readouterr()
    assert read_values() == [0.5, 1.5, 3.5, 4.5]
    assert "uses the cache as it is" not in capsys.readouterr().err

    newtime = rankzero.stat().st_mtime + 1000.0
    os.utime(rankzero, (newtime, newtime))
    assert read_values() == [0.5, 1.5, 3.5, 4.5]
    assert "uses the cache as it is" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("newrows", "expectedrows", "warning"),
    [
        (("0 0 1.55\n1 0 2.55\n", ""), [(0, 0, 1.55), (1, 0, 2.55)], None),
        (("0 0 1.5\n1 0 2.5\n1 1 2.", "0 4 4.5\n"), [(0, 0, 1.5), (0, 4, 4.5), (1, 0, 2.5)], "cut line"),
        (("0 0 7.5\n", "0 4 8.5\n"), [(0, 0, 7.5), (0, 4, 8.5)], "replaces the cache"),
    ],
    ids=["header-only-rank", "cut-line", "less-text"],
)
def test_newer_rank_text_replaces_the_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    newrows: tuple[str, str],
    expectedrows: list[tuple[int, int, float]],
    warning: str | None,
) -> None:
    """Check that the reader shows the new rows of a job that continues, and of a new simulation in the same folder.

    ARTIS writes the header at the start of a job, thus a rank file with only a header is usual.
    """
    import os

    from artistools.cache import main as cachemain
    from artistools.misc import modelinfo
    from artistools.nltepops.core import NLTE_CACHE_FILENAME
    from artistools.nltepops.core import NLTE_RANK_FILENAME_FORMAT

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(tmp_path, {"job0": []})
    (tmp_path / "input.txt").write_text("0\n" * 21 + "2\n", encoding="utf-8")

    def read_rows_of_text(ranktexts: tuple[str, str], mtime: float) -> list[tuple[t.Any, ...]]:
        for rank, ranktext in enumerate(ranktexts):
            textfile = tmp_path / "job0" / NLTE_RANK_FILENAME_FORMAT.format(mpirank=rank)
            textfile.write_text(f"timestep modelgridindex n_NLTE\n{ranktext}", encoding="utf-8")
            os.utime(textfile, (mtime, mtime))
        rows = modelinfo.read_rank_outputfiles(tmp_path, NLTE_RANK_FILENAME_FORMAT, cachefilename=NLTE_CACHE_FILENAME)
        return sorted(rows.rows())

    assert read_rows_of_text(("0 0 1.55\n", "0 4 4.55\n"), 1e9) == [(0, 0, 1.55), (0, 4, 4.55)]
    assert read_rows_of_text(newrows, 1e9 + 3600) == expectedrows
    stderr = capsys.readouterr().err
    assert warning in stderr if warning is not None else not stderr

    cachefile = tmp_path / "job0" / NLTE_CACHE_FILENAME
    assert cachefile.is_file()
    cachemain(argsraw=["delete", "-f", str(tmp_path)])
    assert not cachefile.exists()


@pytest.mark.parametrize("stamp", [None, "invalid", "inf"])
def test_rank_text_cache_with_an_invalid_time_uses_the_text(tmp_path: Path, stamp: str | None) -> None:
    """Check that the reader uses the complete text files when the cache has no valid time."""
    from artistools.misc import modelinfo

    write_rank_output_model(tmp_path, {".": [(0, 0, 0.5)]})
    cachefile = tmp_path / "nltecache.parquet"
    metadata = {"cacheversion": str(modelinfo.RANK_CACHE_VERSION), "textsource": "nlte_0000.out"}
    if stamp is not None:
        metadata["textsource_mtime"] = stamp
    pl.DataFrame({"timestep": [0], "modelgridindex": [0], "n_NLTE": [2.5]}).write_parquet(cachefile, metadata=metadata)
    rows = modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename=cachefile.name)
    assert rows["n_NLTE"].to_list() == pytest.approx([0.5])


def test_parquet_cache_of_the_rank_text_stays_after_a_compression_of_the_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A compression keeps the time of the text and changes its size, thus the cache must stay in use."""
    from artistools.misc import modelinfo

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(tmp_path, {"job0": [(0, cell, cell + 0.5) for cell in range(3)]})
    textfile = tmp_path / "job0" / "nlte_0000.out"

    def read_values() -> list[float]:
        dfrows = modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename="nltecache.parquet")
        return dfrows.sort("modelgridindex")["n_NLTE"].to_list()

    assert read_values() == [0.5, 1.5, 2.5]

    filestat = textfile.stat()
    compressedfile = textfile.with_name(f"{textfile.name}.gz")
    compressedfile.write_bytes(gzip.compress(textfile.read_bytes()))
    os.utime(compressedfile, (filestat.st_atime, filestat.st_mtime))
    textfile.unlink()

    # the compressed text can be below the limit of the size, and the cache must still serve the read
    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 10**12)
    with (
        mock.patch.object(modelinfo, "convert_rank_text_to_parquet") as mockconvert,
        mock.patch.object(modelinfo, "read_rank_file_rows") as mockreadtext,
    ):
        assert read_values() == [0.5, 1.5, 2.5]
    mockconvert.assert_not_called()
    mockreadtext.assert_not_called()


def test_stale_parquet_cache_of_the_rank_text_is_replaced_for_small_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New text below the limit must replace a stale cache, because a read serves the cache after an archive."""
    from artistools.misc import modelinfo

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(tmp_path, {"job0": [(0, 0, 0.5)]})
    textfile = tmp_path / "job0" / "nlte_0000.out"

    def read_values() -> list[float]:
        dfrows = modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename="nltecache.parquet")
        return dfrows["n_NLTE"].to_list()

    assert read_values() == [0.5]

    newtime = textfile.stat().st_mtime + 1000.0
    textfile.write_text("timestep modelgridindex n_NLTE\n0 0 7.5\n", encoding="utf-8")
    os.utime(textfile, (newtime, newtime))
    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 10**12)
    assert read_values() == [7.5]

    textfile.unlink()
    assert read_values() == [7.5]


def test_parquet_cache_conversion_of_a_file_of_all_ranks_with_no_rows_gives_an_empty_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new file of all ranks that holds only its header must give no rows, and the read must not stop."""
    from artistools.misc import modelinfo

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(tmp_path, {"job0": [(0, 0, 0.5)]})
    textfile = tmp_path / "job0" / "nlte_0000.out"

    def read_rows() -> pl.DataFrame:
        return modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename="nltecache.parquet")

    assert read_rows()["n_NLTE"].to_list() == [0.5]

    allranksfile = tmp_path / "job0" / "nlte_allranks.out"
    allranksfile.write_text("timestep modelgridindex n_NLTE\n", encoding="utf-8")
    newtime = textfile.stat().st_mtime + 1000.0
    os.utime(allranksfile, (newtime, newtime))

    assert read_rows().is_empty()


def test_parquet_cache_of_the_rank_text_stays_for_older_text_of_all_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An old file of all ranks must not replace the cache after a user archives the file of a rank."""
    from artistools.misc import modelinfo

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(tmp_path, {"job0": [(0, cell, cell + 0.5) for cell in range(2)]})
    runfolder = tmp_path / "job0"
    # line 22 of input.txt gives the number of MPI processes
    (tmp_path / "input.txt").write_text("\n".join(["0"] * 21 + ["2"]) + "\n", encoding="utf-8")
    rankone = runfolder / "nlte_0001.out"
    rankone.write_text("timestep modelgridindex n_NLTE\n0 3 3.5\n0 4 4.5\n", encoding="utf-8")

    def read_values() -> list[float]:
        dfrows = modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename="nltecache.parquet")
        return dfrows.sort("modelgridindex")["n_NLTE"].to_list()

    assert read_values() == [0.5, 1.5, 3.5, 4.5]

    rankone.unlink()
    write_allranks_nlte_file(runfolder, mtime=2000.0)

    assert read_values() == [0.5, 1.5, 3.5, 4.5]


def write_allranks_nlte_file(modelpath: Path, mtime: float) -> Path:
    """Write the nlte file of all ranks for timestep 0 of the model of write_rank_output_model, with other values."""
    allranksfile = modelpath / "nlte_allranks.out"
    allranksfile.write_text(
        "timestep modelgridindex n_NLTE\n" + "".join(f"0 {cell} {cell + 10.5}\n" for cell in range(5)), encoding="utf-8"
    )
    os.utime(allranksfile, (mtime, mtime))
    return allranksfile


def test_read_rank_outputfiles_takes_the_rank_files_for_some_cells(tmp_path: Path) -> None:
    """A read of some cells takes the files of their ranks, and a read of all cells takes a current file of all ranks.

    The ARTIS script that combines the files keeps the files of the ranks. It gives the combined file the time of the
    newest file of a rank. A read of one cell then parsed every cell of the file of all ranks.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    write_rank_output_model(tmp_path, {".": [(0, cell, cell + 0.5) for cell in range(5)]})
    rankfile = tmp_path / "nlte_0000.out"
    os.utime(rankfile, (2000.0, 2000.0))
    write_allranks_nlte_file(tmp_path, mtime=2000.0)

    def read_values(modelgridindex: int | None = None) -> list[float]:
        dfout = read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", timestep=0, modelgridindex=modelgridindex)
        return dfout["n_NLTE"].to_list()

    # the script gives the combined file the time of the newest file of a rank
    assert read_values() == pytest.approx([cell + 10.5 for cell in range(5)])
    assert read_values(modelgridindex=3) == pytest.approx([3.5])

    # a newer file of a rank shows that the script combined the files of a job that still ran
    os.utime(rankfile, (3000.0, 3000.0))
    assert read_values() == pytest.approx([cell + 0.5 for cell in range(5)])

    # the reader takes the plain file of a rank before a compressed copy, thus a newer stale copy does not count
    os.utime(rankfile, (1000.0, 1000.0))
    (tmp_path / "nlte_0000.out.zst").write_bytes(b"")
    os.utime(tmp_path / "nlte_0000.out.zst", (3000.0, 3000.0))
    assert read_values() == pytest.approx([cell + 10.5 for cell in range(5)])

    # with the option WRITE_COMBINED_ALLRANK_OUT_FILES, ARTIS writes no file of a rank
    rankfile.unlink()
    (tmp_path / "nlte_0000.out.zst").unlink()
    assert read_values(modelgridindex=3) == pytest.approx([13.5])


def test_read_rank_outputfiles_takes_the_file_of_all_ranks_for_a_missing_rank_file(tmp_path: Path) -> None:
    """A file of all ranks gives the rows of a rank whose file is missing, also when the other rank files are newer.

    A user can keep only the file of rank 0, and a copy without the times can make it newer. The reader then raised
    FileNotFoundError for the file of rank 1, although the file of all ranks held its rows.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    write_rank_output_model(tmp_path, {".": [(0, cell, cell + 0.5) for cell in range(3)]})
    # two ranks share the five cells, thus rank 0 handles cells 0 to 2 and rank 1 handles cells 3 and 4
    (tmp_path / "input.txt").write_text("\n".join(["0"] * 21 + ["2"]) + "\n", encoding="utf-8")
    os.utime(tmp_path / "nlte_0000.out", (2000.0, 2000.0))
    write_allranks_nlte_file(tmp_path, mtime=1000.0)

    dfall = read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out")
    assert dfall["n_NLTE"].to_list() == pytest.approx([cell + 10.5 for cell in range(5)])
    dfcell = read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", modelgridindex=4)
    assert dfcell["n_NLTE"].to_list() == pytest.approx([14.5])


def test_read_rank_outputfiles_takes_the_macroatom_rows_of_each_rank(tmp_path: Path) -> None:
    """Each rank writes macro atom rows for the cells that its packets reach, also a rank with no cell.

    The reader took only the ranks that hold cells, and for a cell selection only the rank of the cell. It then left out
    the rows of the other ranks.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    write_rank_output_model(tmp_path, {".": [(0, cell, cell + 0.5) for cell in range(5)]})
    (tmp_path / "input.txt").write_text("\n".join(["0"] * 21 + ["4"]) + "\n", encoding="utf-8")
    (tmp_path / "modelgridrankassignments.out").write_text(
        "#rank nstart ndo ndo_nonempty\n0 0 3 3\n1 3 2 2\n2 5 0 0\n3 5 0 0\n", encoding="utf-8"
    )
    for rank in range(4):
        (tmp_path / f"macroatom_{rank:04d}.out").write_text(
            "timestep modelgridindex Z activline\n" + "".join(f"0 {cell} 26 {100 * rank + cell}\n" for cell in (0, 4)),
            encoding="utf-8",
        )

    dfall = read_rank_outputfiles(tmp_path, "macroatom_{mpirank:04d}.out")
    assert sorted(dfall["activline"].to_list()) == [0, 4, 100, 104, 200, 204, 300, 304]
    dfcell = read_rank_outputfiles(tmp_path, "macroatom_{mpirank:04d}.out", modelgridindex=4)
    assert sorted(dfcell["activline"].to_list()) == [4, 104, 204, 304]


def test_read_rank_outputfiles_names_a_cell_outside_the_model_with_a_file_of_all_ranks(tmp_path: Path) -> None:
    """A cell that is not in the model stops the read, also when a file of all ranks holds the rows.

    The reader took the file of all ranks without the test of the cells, thus it gave no row and no message.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    write_rank_output_model(tmp_path, {".": [(0, cell, cell + 0.5) for cell in range(5)]})
    (tmp_path / "nlte_0000.out").rename(tmp_path / "nlte_allranks.out")

    with pytest.raises(ValueError, match="Cell 99 is not in this model"):
        read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", modelgridindex=[2, 99])


def test_read_rank_outputfiles_keeps_the_numbers_beside_a_file_with_only_the_header(tmp_path: Path) -> None:
    """A job folder whose file holds only the header line leaves the values of the other job folders as numbers.

    ARTIS writes the header at the start of a job, and a job of LTE timesteps writes no NLTE population. The frame of
    such a file had a String column for each value. The concat of the job folders then made each value a String.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    write_rank_output_model(tmp_path, {"job0": [(0, 0, 1.0)], "job1": [(1, 0, 2.0)]})
    (tmp_path / "job0" / "nlte_0000.out").write_text("timestep modelgridindex n_NLTE\n", encoding="utf-8")

    dfout = read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out")
    assert dfout.schema["n_NLTE"] == pl.Float64
    assert dfout["n_NLTE"].to_list() == pytest.approx([2.0])

    # a timestep of the job folder with only the header gives no row, thus a caller can read all timesteps instead
    assert read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", timestep=0).is_empty()


def test_addarg_modelpath_positional_also_takes_the_option() -> None:
    """A command whose path is positional must also accept -modelpath.

    Some commands take -modelpath and others take a positional path. A user who learns one form must
    not meet "unrecognized arguments" with the other.
    """

    def build() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser()
        at.misc.addarg_modelpath(parser, positional=True, multiplepaths=True, default=[])
        return parser

    assert build().parse_args([]).modelpath == []
    assert build().parse_args(["a", "b"]).modelpath == [Path("a"), Path("b")]
    assert build().parse_args(["-modelpath", "a"]).modelpath == [Path("a")]
    assert build().parse_args(["-modelpath", "a", "b"]).modelpath == [Path("a"), Path("b")]

    # the positional already names the paths in the help, thus the option stays out of it
    assert "-modelpath" not in build().format_help()


def test_out_of_range_cell_names_the_cells_of_the_model() -> None:
    """A cell that the model does not hold must name the cells that it does hold.

    The check was a bare assert, thus the dispatcher reported "an internal check of artistools failed",
    which points a user away from their own argument.
    """
    from artistools.misc.modelinfo import get_mpirankofcell

    modelpath = at.get_path("testdata") / "testmodel"
    with pytest.raises(ValueError, match=r"Cell 999 is not in this model\. Its cells are 0 to 0"):
        get_mpirankofcell(999, modelpath=modelpath)

    with pytest.raises(ValueError, match="Cell -1 is not in this model"):
        get_mpirankofcell(-1, modelpath=modelpath)

    # the one cell of the test model still resolves
    assert get_mpirankofcell(0, modelpath=modelpath) >= 0


@pytest.mark.parametrize("blocks", ["0 1 2\n1 3 2\n", "0 0 0\n"])
def test_the_rank_search_rejects_a_cell_before_the_first_block(tmp_path: Path, blocks: str) -> None:
    """Reject a cell before the first block. An index of -1 selects the last block."""
    from artistools.misc.modelinfo import get_mpirankofcell

    write_rank_output_model(tmp_path, {})
    (tmp_path / "modelgridrankassignments.out").write_text(f"#rank nstart ndo\n{blocks}", encoding="utf-8")
    with pytest.raises(ValueError, match="gives no rank"):
        get_mpirankofcell(0, tmp_path)


def test_the_rank_search_of_many_cells_agrees_with_the_blocks_of_each_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    """One search gives the rank of every cell, in place of a lookup for each cell.

    The lookup for each cell took 2 to 10 s for the 125 000 cells of a 3D snapshot.
    """
    from artistools.misc.modelinfo import get_mpiranks_of_cells
    from artistools.misc.modelinfo import get_rankassignments

    # this model has modelgridrankassignments.out, thus each rank holds the cells of its own row
    modelpath = at.get_path("testdata") / "test-classicmode_3d"
    dfrankassignments = get_rankassignments(modelpath)
    assert dfrankassignments is not None
    expected = np.full(at.misc.get_npts_model(modelpath), -1)
    for rank, nstart, ndo in dfrankassignments.select("rank", "nstart", "ndo").iter_rows():
        expected[nstart : nstart + ndo] = rank
    cells = np.arange(len(expected), dtype=np.int64)
    assert np.array_equal(get_mpiranks_of_cells(modelpath, cells), expected)

    # with no such file, the blocks of the formula give the rank of each cell. No test model has fewer
    # ranks than cells, thus 7 ranks for 100 cells give blocks of 15 and 14 cells
    from artistools.misc import modelinfo

    monkeypatch.setattr(modelinfo, "get_rankassignments", mock.Mock(return_value=None))
    monkeypatch.setattr(modelinfo, "get_nprocs", mock.Mock(return_value=7))
    monkeypatch.setattr(modelinfo, "get_npts_model", mock.Mock(return_value=100))
    ranks = get_mpiranks_of_cells(modelpath, np.arange(100, dtype=np.int64)).tolist()
    assert ranks == [rank for rank in range(7) for _ in range(15 if rank < 2 else 14)]


def test_check_time_selection_reads_each_spelling_as_argparse_does() -> None:
    """The test of the command line must give each string the reading that the parser gives it.

    A value joined to a flag of more than one letter counts for that flag, e.g. -ts70 names the
    timestep 70. The command took such a value for -t, thus "-ts70 -t 300" named the time range two
    times and ran without a word, on a command whose -timestep holds that value as its default.
    """

    def parse(argsraw: list[str]) -> tuple[at.misc.argparser.SuggestingArgumentParser, argparse.Namespace]:
        parser = at.misc.argparser.SuggestingArgumentParser()
        at.misc.addarg_timedays(parser, kind="str")
        at.misc.addarg_timestep(parser, default=70)
        return parser, parser.parse_args(argsraw)

    # each spelling of the timestep names the range beside -t, and the value is the default here
    for argsraw in (
        ["-t300", "-ts", "70"],
        ["-ts=70", "-t", "300"],
        ["-ts", "70", "-t", "300"],
        ["-ts70", "-t", "300"],
        ["-timestep70", "-t", "300"],
    ):
        parser, namespace = parse(argsraw)
        assert str(namespace.timestep) == str(parser.get_default("timestep")), argsraw
        with pytest.raises(SystemExit) as excinfo:
            at.misc.check_time_selection(parser, namespace, argsraw)
        assert excinfo.value.code == 1, argsraw

    # the default of -timestep is no second range when the user names only -t
    parser, namespace = parse(["-t", "300"])
    at.misc.check_time_selection(parser, namespace, ["-t", "300"])


def test_import_optional_names_the_install_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing optional dependency must say how to install it, and a broken one must give its real cause.

    The test patched builtins.__import__, which import_module does not call, thus it passed only when
    pyvista was not yet imported.
    """
    import importlib
    import sys

    # a None entry in sys.modules makes the next import raise ModuleNotFoundError, whatever ran before
    monkeypatch.setitem(sys.modules, "pyvista", None)
    with pytest.raises(ModuleNotFoundError, match=r"needs pyvista.*artistools\[extras\]"):
        at.misc.import_optional("pyvista")

    # an installed package that fails, e.g. on a missing system library, must not be called missing
    def broken_import(name: str) -> object:
        msg = f"{name}: libGL.so.1: cannot open shared object file"
        raise ImportError(msg)

    monkeypatch.setattr(importlib, "import_module", broken_import)
    with pytest.raises(ImportError, match=r"installed but did not import: pyvista: libGL"):
        at.misc.import_optional("pyvista")
    monkeypatch.undo()

    # an installed module comes back as the import statement gives it
    assert at.misc.import_optional("math").sqrt(4.0) == 2


def test_print_warning_reaches_stderr_and_survives_quiet(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """A warning goes to the standard error, thus --quiet keeps it and a script reads a clean product.

    Every warning went to the standard output before, thus --quiet discarded all of them.
    """
    at.misc.print_warning("the model is on fire")
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err == "warning: the model is on fire\n"

    # the dispatcher redirects the standard output alone, thus the warning of a --quiet run appears
    import artistools.__main__

    artistools.__main__.main(
        argsraw=[
            "plotestimators",
            "-modelpath",
            str(at.get_path("testdata") / "testmodel"),
            "--listvariables",
            "--quiet",
        ]
    )
    captured = capsys.readouterr()
    assert "estimator variables" in captured.out

    # the warning of a command must also reach the standard error. The test model holds no
    # deposition.out, thus get_escaped_arrivalrange gives a warning. That function caches its
    # answer, thus this test clears the cache. An earlier test in this process would otherwise
    # keep the warning
    from artistools.misc.timesteps import get_escaped_arrivalrange

    get_escaped_arrivalrange.cache_clear()
    artistools.__main__.main(
        argsraw=[
            "plotlightcurves",
            str(at.get_path("testdata") / "testmodel"),
            "--quiet",
            "-o",
            str(tmp_path / "quietwarning.pdf"),
        ]
    )
    captured = capsys.readouterr()
    assert "warning: No deposition.out file found" in captured.err


def test_resolve_frameset_paths(tmp_path: Path) -> None:
    """The path arithmetic of a set of frames must give one answer for every command.

    Three commands wrote this by hand, and each one broke the rule of -o in its own way.
    """
    framename = "plot_{timestep:03d}.png"

    # a -o path with no file extension names a folder, which holds the frames and the product
    frameset = at.misc.resolve_frameset_paths(
        tmp_path / "frames", framecount=3, framename=framename, productname="movie.gif"
    )
    assert frameset.frametemplate == tmp_path / "frames" / framename
    assert frameset.productpath == tmp_path / "frames" / "movie.gif"
    assert (tmp_path / "frames").is_dir(), "the folder of the frames must exist"

    # a -o path that has a file extension names the product, thus the frames go beside it
    frameset = at.misc.resolve_frameset_paths(
        tmp_path / "out" / "movie.gif",
        framecount=3,
        framename=framename,
        productname="movie.gif",
        combines=True,
        gifduration=500,
    )
    assert frameset.productpath == tmp_path / "out" / "movie.gif"
    assert frameset.frametemplate == tmp_path / "out" / framename

    # the folder of the product can carry a suffix of its own
    frameset = at.misc.resolve_frameset_paths(
        tmp_path / "results.v1" / "movie.gif",
        framecount=3,
        framename=framename,
        productname="movie.gif",
        combines=True,
        gifduration=500,
    )
    assert frameset.productpath == tmp_path / "results.v1" / "movie.gif"
    assert (tmp_path / "results.v1").is_dir()

    # a merge names its own product, thus a folder gives no name to it
    frameset = at.misc.resolve_frameset_paths(
        tmp_path / "m", framecount=2, framename="plot_{timestep:03d}.pdf", combines=True
    )
    assert frameset.productpath is None
    assert frameset.frametemplate == tmp_path / "m" / "plot_{timestep:03d}.pdf"
    assert frameset.combines

    # a merge reads pdf files, thus png frames stay separate files. pypdf gave a traceback when it read them
    frameset = at.misc.resolve_frameset_paths(
        tmp_path / "r_{timestep}.png", framecount=2, framename="plot_{timestep:03d}.pdf", combines=True
    )
    assert frameset.frametemplate == tmp_path / "r_{timestep}.png"
    assert not frameset.combines

    # the command gives the format of a suffix with a field, and it merges only pdf frames
    frameset = at.misc.resolve_frameset_paths(
        tmp_path / "m", framecount=2, framename="plot_{timestep}.{format}", combines=True
    )
    assert frameset.combines

    # a -o path that has a file extension names the merged product, and the frames go beside it
    frameset = at.misc.resolve_frameset_paths(tmp_path / "merged.pdf", framecount=2, framename=framename, combines=True)
    assert frameset.productpath == tmp_path / "merged.pdf"
    assert frameset.frametemplate == tmp_path / framename

    # a merge writes pdf data, thus a product name with a different suffix stops before the plots
    with pytest.raises(ValueError, match="a merge writes a pdf file"):
        at.misc.resolve_frameset_paths(tmp_path / "merged.png", framecount=2, framename=framename, combines=True)

    # a name that holds no field cannot take more than one frame
    with pytest.raises(ValueError, match="names one file, and this command writes 3 frames"):
        at.misc.resolve_frameset_paths(tmp_path / "one.png", framecount=3, framename=framename)

    # one frame alone may take such a name
    frameset = at.misc.resolve_frameset_paths(tmp_path / "one.png", framecount=1, framename=framename)
    assert frameset.frametemplate == tmp_path / "one.png"


def test_combine_frames_opens_the_product_alone(tmp_path: Path) -> None:
    """The frames of a run do not open one at a time, thus the product opens in their place."""
    framepaths = [tmp_path / f"frame{i}.png" for i in range(3)]
    for framepath in framepaths:
        framepath.write_bytes(b"")

    # one frame alone is the product of the run, and it takes the name that -o gave that product
    named = tmp_path / "named.pdf"
    with mock.patch("artistools.misc.commandoutput.open_file") as mockopen:
        product = at.misc.combine_frames(framepaths[:1], named, openfile=True)
    assert product == named
    assert named.is_file(), "the one frame must carry the name of the product"
    assert not framepaths[0].exists(), "the frame moves to that name"
    assert mockopen.call_args.args[0] == named

    # without such a name, that frame is the product as it stands
    framepaths[0].write_bytes(b"")
    with mock.patch("artistools.misc.commandoutput.open_file") as mockopen:
        product = at.misc.combine_frames(framepaths[:1], None, openfile=True)
    assert product == framepaths[0]
    assert mockopen.call_args.args[0] == framepaths[0]

    # a gif of one frame is still the gif that the caller asked for
    gifpath = tmp_path / "movie.gif"
    with mock.patch("artistools.misc.commandoutput.write_gif") as mockgif:
        product = at.misc.combine_frames(framepaths[:1], gifpath, openfile=False, gifduration=1000.0)
    assert product == gifpath
    assert mockgif.call_args.args[0] == gifpath, "one frame must still make the gif"

    # no frame gives no product
    assert at.misc.combine_frames([], None, openfile=True) is None

    # --open takes nothing when the caller does not ask for it
    with mock.patch("artistools.misc.commandoutput.open_file") as mockopen:
        at.misc.combine_frames(framepaths[:1], None, openfile=False)
    assert not mockopen.called


def test_a_keyword_that_the_command_does_not_take_raises() -> None:
    """A name that names no argument of the command must raise.

    A declared name that only stops the command gave argparse a dest. Thus the test for an unknown keyword
    took that name for an argument of the command, and a wrong keyword gave no error.
    """
    import artistools.listtimesteps

    testmodel = at.get_path("testdata") / "testmodel"
    with pytest.raises(ValueError, match="Unknown argument names"):
        artistools.listtimesteps.main(argsraw=[], modelpath=testmodel, timemin=5.0)

    # a real argument of the command still reaches it
    artistools.listtimesteps.main(argsraw=[], modelpath=testmodel, timedays=300)


def test_a_range_keeps_a_negative_number_whole() -> None:
    """A hyphen in front of a number is no separator of a range.

    "-timestep -1" split into an empty text and "1", thus it raised "invalid literal for int()".
    """
    assert at.misc.parse_range_list("40-42") == [40, 41, 42]
    assert at.misc.parse_range_list("-1") == [-1]
    assert at.misc.parse_range_list("last", dictvars={"last": 99}) == [99]
    assert at.misc.parse_range_list("40-last", dictvars={"last": 42}) == [40, 41, 42]

    with pytest.raises(ValueError, match="Bad range"):
        at.misc.parse_range_list("10-20-30")


def test_get_runfolder_timesteps_of_a_classic_estimator_file_gives_no_timesteps() -> None:
    """A classic-mode estimator file has no timestep header line, thus the code must not index the empty result."""
    from artistools.misc.modelinfo import get_runfolder_timesteps

    modelfolder = at.get_path("testdata") / "test-classicmode_1d" / "32086771.slurm"

    assert get_runfolder_timesteps(modelfolder) == ()


def test_a_nested_model_is_not_a_run_folder(tmp_path: Path) -> None:
    """A subfolder with an input.txt holds a different model, thus its output is not the output of this model.

    A copy of a different model in lowres_test/ came before the model folder in the order of the runs. Thus Te of
    the copy replaced Te of this model, and firstexisting gave the files of the copy.
    """
    modelfolder = tmp_path / "model"
    nestedmodelfolder = modelfolder / "lowres_test"
    jobfolder = modelfolder / "job_from_ts0000"
    for folder in (nestedmodelfolder, jobfolder):
        folder.mkdir(parents=True)
    for filename in ("input.txt", "model.txt", "abundances.txt", "compositiondata.txt"):
        for folder in (modelfolder, nestedmodelfolder):
            (folder / filename).write_bytes((modelpath / filename).read_bytes())
    estimatortext = (modelpath / "estimators_0000.out").read_text(encoding="utf-8")
    (modelfolder / "estimators_0000.out").write_text(estimatortext, encoding="utf-8")
    (nestedmodelfolder / "estimators_0000.out").write_text(
        estimatortext.replace(" Te 5856.71 ", " Te 1234.5 "), encoding="utf-8"
    )
    (nestedmodelfolder / "light_curve.out").write_text("0.0 1.0 1.0\n", encoding="utf-8")
    # the folder of a cluster job holds no input.txt, thus it stays a job folder. `sn3d -c` writes its logs into
    # inputcheck/, and firstexisting gave the log of the check in place of the log of the run
    (modelfolder / "inputcheck").mkdir()
    for folder in (modelfolder / "inputcheck", jobfolder):
        (folder / "output_0-0.txt").write_text("log\n", encoding="utf-8")

    assert at.misc.get_run_subfolders(modelfolder) == (jobfolder, modelfolder)
    assert at.misc.firstexisting_or_none("light_curve.out", folder=modelfolder) is None
    assert at.firstexisting("output_0-0.txt", folder=modelfolder) == jobfolder / "output_0-0.txt"

    dfestimators = at.scan_estimators(modelfolder, timestep=40).select("Te").collect()
    assert np.isclose(dfestimators["Te"].item(), 5856.71, rtol=1e-6, atol=0)


def test_get_runfolder_timesteps_tries_every_rank_stem(tmp_path: Path) -> None:
    """The lowest rank can exist only as a sibling that zopen does not read, e.g. a .bak file.

    A later rank then still holds a readable file. A test of the lowest stem alone returned no
    timestep, thus get_runfolders dropped a folder whose data is present.
    """
    from artistools.misc.modelinfo import get_runfolder_timesteps

    (tmp_path / "estimators_0000.out.bak").write_text("junk\n", encoding="utf-8")
    (tmp_path / "estimators_0001.out").write_text(
        "timestep 7 modelgridindex 0\n\ntimestep 8 modelgridindex 0\n\n", encoding="utf-8"
    )

    # the result holds the first timestep of the folder, also when an earlier folder holds it
    assert get_runfolder_timesteps(tmp_path) == (7, 8)


def test_gaussian_filter_wrap_passes_over_a_nan() -> None:
    """A NaN element holds no data, thus the filter must keep it in its own element and give it no weight.

    A direction bin that received no packet holds a NaN. The old filter made every bin within four
    standard deviations of it a NaN too.
    """
    data = np.outer(np.sin(np.linspace(0.0, np.pi, 4)), np.cos(np.linspace(0.0, 2 * np.pi, 6, endpoint=False)))
    withnan = data.copy()
    withnan[1, 2] = np.nan

    smoothed = at.misc.gaussian_filter_wrap(withnan, sigma=1.2)
    assert np.isfinite(smoothed).all()

    # an element that holds data keeps a value close to the smoothing of the array without the NaN
    assert np.allclose(smoothed[0, 0], at.misc.gaussian_filter_wrap(data, sigma=1.2)[0, 0], rtol=0.2)

    # an infinite element holds no data either, thus it takes the mean of its neighbours
    withinf = data.copy()
    withinf[1, 2] = np.inf
    assert np.isfinite(at.misc.gaussian_filter_wrap(withinf, sigma=1.2)).all()

    # an element that has no neighbour with data stays a NaN
    allnan = np.full_like(data, np.nan)
    assert np.isnan(at.misc.gaussian_filter_wrap(allnan, sigma=1.2)).all()


def test_get_model_name_follows_the_working_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The name of the default model path must change with the working folder.

    A cache held the relative Path("."). Thus every plot after a change of the working folder kept
    the name of the first model.
    """
    for foldername in ("modelA", "modelB"):
        (tmp_path / foldername).mkdir()

    monkeypatch.chdir(tmp_path / "modelA")
    assert at.get_model_name(Path()) == "modelA"

    monkeypatch.chdir(tmp_path / "modelB")
    assert at.get_model_name(Path()) == "modelB"


def test_phibin_rank_ascends_with_phi() -> None:
    """The rank of a phi bin must ascend with phi, because the ARTIS bin index does not.

    A colour bar that ascends with phi gave every series the label of the mirrored phi bin.
    """
    nphibins = at.misc.get_viewingdirection_phibincount()
    ranks = [at.misc.get_phibin_rank_ascending(phibin) for phibin in range(nphibins)]
    assert sorted(ranks) == list(range(nphibins))

    phi_lower, _, binlabels = at.misc.get_phi_bins(usedegrees=False)
    binsbyrank = sorted(range(nphibins), key=at.misc.get_phibin_rank_ascending)
    assert [phi_lower[phibin] for phibin in binsbyrank] == sorted(phi_lower)

    # the bins of ARTIS are half-open, and the label of each one must say which end it holds. A
    # packet that travels along +X has phi = 0, and the binning puts it in a bin that holds 0
    dfpackets = at.packets.add_packet_directions_lazypolars(pl.DataFrame({"dirx": [1.0], "diry": [0.0], "dirz": [0.0]}))
    phibin = at.packets.bin_packet_directions_polars(dfpackets).collect()["phibin"].item()
    assert binlabels[phibin].startswith("0 \u2264"), binlabels[phibin]


def test_split_multitable_dataframe_tables_collect_together() -> None:
    """A collect_all of filtered tables gives the same rows as a collect of each table.

    With polars 2.0.0rc2, collect_all of filtered slices of one scan gave incorrect rows. For example, the second
    direction bin of a light curve then had other times and luminosities. head and tail avoid this.
    """
    times = list(range(10))
    dfres = pl.DataFrame({"time": times * 3, "value": [*times, *(t + 100 for t in times), *(t + 200 for t in times)]})
    tables = dirbins.split_multitable_dataframe(dfres.lazy())
    plans = [table.filter(pl.col("time").is_between(3, 6)) for table in tables.values()]

    for together, table in zip(pl.collect_all(plans), plans, strict=True):
        pltest.assert_frame_equal(together, table.collect())
    assert pl.collect_all(plans)[1]["value"].to_list() == [103, 104, 105, 106]


def test_remote_path_is_not_reference_data_and_needs_no_connection() -> None:
    """A remote path is an ARTIS model, and its test must not start ssh.

    The menu of the recent models tested each remote model in the window thread, and each ssh call stopped the window.
    """
    with mock.patch("artistools.misc.remote.call_on_host", side_effect=AssertionError("ssh started")):
        assert not at.misc.modelpaths.path_is_reference_data("nohost.invalid:/models/model", "data/refspectra")


def test_a_windows_drive_letter_is_no_remote_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """A path such as C:/Users/me/model names a drive on Windows, and not a host of one letter.

    The pattern of a remote path read the drive letter as a host. Thus each absolute path on Windows went to ssh.
    """
    monkeypatch.setattr(remote, "REMOTEPATH_PATTERN", remote.make_remotepath_pattern(windows=True))
    assert not remote.is_remote_path("C:/Users/me/model")
    assert not remote.is_remote_path("C:\\Users\\me\\model")
    assert not remote.names_a_remote_folder("C:/Users/me/model")
    assert remote.split_remote_path("host:/path") == ("host", Path("/path"))
    assert remote.split_remote_path("user@host:path") == ("user@host", Path("~/path"))
    assert remote.split_remote_path("[::1]:path") == ("[::1]", Path("~/path"))


def test_a_host_alias_of_one_letter_stays_remote_outside_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """An ssh host alias of one letter with an absolute path must stay remote on Linux and macOS.

    The lookahead of the Windows drive applied on each system, thus "a:/lustre/model" became a local path.
    """
    monkeypatch.setattr(remote, "REMOTEPATH_PATTERN", remote.make_remotepath_pattern(windows=False))
    assert remote.split_remote_path("a:/lustre/model") == ("a", Path("/lustre/model"))
    assert remote.names_a_remote_folder("a:/lustre/model")


def test_get_file_metadata_reads_the_sidecar_of_a_link(tmp_path: Path) -> None:
    """A metadata file beside a symbolic link must give the metadata.

    The function resolved the link before the lookup, thus it looked beside the target.
    """
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / "spec.txt").write_text("data", encoding="utf-8")
    linkfolder = tmp_path / "links"
    linkfolder.mkdir()
    (linkfolder / "spec.txt").symlink_to(tmp_path / "store" / "spec.txt")
    (linkfolder / "spec.txt.meta.yml").write_text("a_v: 1.5\n", encoding="utf-8")
    assert at.misc.get_file_metadata(linkfolder / "spec.txt")["a_v"] == pytest.approx(1.5)


def test_get_file_metadata_follows_the_working_folder_and_takes_an_empty_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The metadata of a relative path must change with the working folder, and a file of comments gives no metadata.

    A cache held the relative path, thus a second file of the same name got the metadata of the first one. A file
    of comments alone gave a TypeError, because yaml gives None for it.
    """
    for foldername, a_v in (("modelA", 1.0), ("modelB", 2.0)):
        (tmp_path / foldername).mkdir()
        (tmp_path / foldername / "ref.txt").write_text("data", encoding="utf-8")
        (tmp_path / foldername / "ref.txt.meta.yml").write_text(f"a_v: {a_v}\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path / "modelA")
    assert at.misc.get_file_metadata("ref.txt")["a_v"] == pytest.approx(1.0)
    monkeypatch.chdir(tmp_path / "modelB")
    assert at.misc.get_file_metadata("ref.txt")["a_v"] == pytest.approx(2.0)

    (tmp_path / "empty.txt").write_text("data", encoding="utf-8")
    (tmp_path / "empty.txt.meta.yml").write_text("# a comment alone\n", encoding="utf-8")
    assert at.misc.get_file_metadata(tmp_path / "empty.txt") == {}


def test_get_mpiranklist_takes_a_numpy_array_of_cells() -> None:
    """A numpy array of cells must give the same ranks as a list, and an empty array gives all the ranks.

    A comparison of a numpy array with an empty list raises, thus the function stopped before it read the cells.
    """
    modelpath = at.get_path("testdata") / "testmodel"
    assert list(at.misc.get_mpiranklist(modelpath, modelgridindex=np.array([0]))) == list(
        at.misc.get_mpiranklist(modelpath, modelgridindex=[0])
    )
    assert list(at.misc.get_mpiranklist(modelpath, modelgridindex=np.array([], dtype=np.int64))) == list(
        at.misc.get_mpiranklist(modelpath)
    )


def test_addarg_modelpath_positional_single_path_takes_the_option() -> None:
    """A command with a positional path of one model must also accept -modelpath, and the path is not required.

    The positional argument had no nargs, thus argparse made it required and the option could never stand in
    for it.
    """

    def addargs(parser: argparse.ArgumentParser) -> None:
        at.misc.addarg_modelpath(parser, positional=True, multiplepaths=False)

    assert parse_cli_args(addargs, "x", None, ["-modelpath", "mymodel"]).modelpath == Path("mymodel")
    assert parse_cli_args(addargs, "x", None, ["mymodel"]).modelpath == Path("mymodel")
    assert parse_cli_args(addargs, "x", None, []).modelpath is None


def test_the_option_form_of_the_model_path_names_the_path_that_it_replaces(capsys: pytest.CaptureFixture[str]) -> None:
    """The option form wins over the positional path in either order, and the user gets a warning.

    The option stored its paths in place of the positional paths, thus a model that the user wrote went away with no
    message. A positional path after the option replaced the option for a command of one path.
    """

    def addargs_many(parser: argparse.ArgumentParser) -> None:
        at.misc.addarg_modelpath(parser, positional=True, multiplepaths=True, default=[])

    def addargs_one(parser: argparse.ArgumentParser) -> None:
        at.misc.addarg_modelpath(parser, positional=True, multiplepaths=False)

    for addargs, argsraw, expected in (
        (addargs_many, ["model1", "-modelpath", "model2"], [Path("model2")]),
        (addargs_many, ["-modelpath", "model2", "--quiet", "model1"], [Path("model2")]),
        (addargs_one, ["model1", "-modelpath", "model2"], Path("model2")),
        (addargs_one, ["-modelpath", "model2", "model1"], Path("model2")),
    ):
        assert parse_cli_args(addargs, "x", None, argsraw).modelpath == expected
        assert "ignores the path 'model1'" in capsys.readouterr().err

    assert parse_cli_args(addargs_one, "x", None, ["model1", "-modelpath", "model1"]).modelpath == Path("model1")
    assert "ignores" not in capsys.readouterr().err


def test_the_option_form_names_a_positional_path_that_equals_the_default(capsys: pytest.CaptureFixture[str]) -> None:
    """A positional path that the user writes must get the warning also when it equals the default.

    The actions compared the value with the default, thus "." of writebollightcurvedata counted as no path.
    """

    def addargs(parser: argparse.ArgumentParser) -> None:
        at.misc.addarg_modelpath(parser, positional=True, multiplepaths=True, default=[Path()])

    for argsraw in ([".", "-modelpath", "model2"], ["-modelpath", "model2", "--quiet", "."]):
        assert parse_cli_args(addargs, "x", None, argsraw).modelpath == [Path("model2")]
        assert "ignores the path '.'" in capsys.readouterr().err

    assert parse_cli_args(addargs, "x", None, ["-modelpath", "model2"]).modelpath == [Path("model2")]
    assert parse_cli_args(addargs, "x", None, []).modelpath == [Path()]
    assert "ignores" not in capsys.readouterr().err


# --- the command line: remote paths, list options, the dispatcher, and the command tree ------------------------


def test_a_label_with_a_colon_is_no_remote_folder_and_starts_no_ssh() -> None:
    """A -label value with a colon must stay a label, and the test of the trailing folders must not start ssh.

    The host of a remote path took a space, thus "Model B: Fe/Ni" named the host "Model B". A label such as
    "W7:Kasen" went to folder_is_artis_model, which asked the host W7 through ssh and stopped the command.
    """
    from artistools.lightcurve import plotlightcurve
    from artistools.spectra import plotspectra

    modelpath = at.get_path("testdata") / "testmodel"
    assert not remote.is_remote_path("Model B: Fe/Ni")
    assert not remote.names_a_remote_folder("W7: 56Ni/56Co")
    # a real remote path keeps its host
    assert remote.split_remote_path("host:/path") == ("host", Path("/path"))
    assert remote.split_remote_path("user@host:path") == ("user@host", Path("~/path"))
    assert remote.split_remote_path("[::1]:path") == ("[::1]", Path("~/path"))
    assert remote.names_a_remote_folder("user@vae26:/lustre/model")

    with mock.patch.object(remote, "call_on_host", side_effect=AssertionError("ssh started")):
        for label in ("W7: 56Ni/56Co", "W7:Kasen", "Model B: Fe/Ni"):
            args = parse_cli_args(plotspectra.addargs, None, None, ["-label", label, str(modelpath)])
            assert args.specpath == [modelpath], label
            assert args.label == [label]

            args = parse_cli_args(plotlightcurve.addargs, None, None, [str(modelpath), "-label", "A", label])
            assert args.modelpath == [modelpath], label
            assert args.label == ["A", label]

    # an empty label at the end is a label, and not the working folder
    assert at.misc.argparser.trailing_folder_count(["A", ""]) == 0


def test_a_list_option_that_takes_a_file_or_a_folder_gives_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reference file or a model folder with no input.txt after -label must not go away with no message.

    -label took "model1" and "sn2011fe.txt" as labels, and the command then plotted the working folder.
    """
    from artistools.spectra import plotspectra

    (tmp_path / "model1").mkdir()
    (tmp_path / "sn2011fe.txt").write_text("4000 1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    args = parse_cli_args(plotspectra.addargs, None, None, ["-label", "ARTIS", "SN 2011fe", "model1", "sn2011fe.txt"])
    assert args.label == ["ARTIS", "SN 2011fe", "model1", "sn2011fe.txt"]
    assert "-label read 'model1', 'sn2011fe.txt' as values" in capsys.readouterr().err

    # every value names a path, thus the option can read paths, e.g. -reflightcurves
    parse_cli_args(plotspectra.addargs, None, None, ["-label", "model1", "sn2011fe.txt"])
    assert "warning" not in capsys.readouterr().err


def test_the_option_form_keeps_its_path_when_a_list_option_ends_with_a_folder() -> None:
    """A -modelpath that equals the default must keep its path, thus no folder of -label replaces it.

    The take-back compared the value with the default, thus "-modelpath ." counted as no path.
    """
    modelpath = at.get_path("testdata") / "testmodel"
    parser = at.misc.argparser.SuggestingArgumentParser()
    at.misc.addarg_modelpath(parser, positional=True, multiplepaths=True, default=[Path()])
    at.misc.addarg_seriesstyle(parser)

    args = parser.parse_args(["-modelpath", ".", "-label", "A", str(modelpath)])
    assert args.modelpath == [Path()]
    assert args.label == ["A", str(modelpath)]


def test_the_remote_path_pattern_follows_this_system() -> None:
    """The module pattern must apply the drive rule on Windows alone, with no patch of the pattern.

    The other tests replace the pattern, thus a wrong choice at the module level passed them.
    """
    windows = os.name == "nt"
    assert remote.REMOTEPATH_PATTERN.pattern == remote.make_remotepath_pattern(windows=windows).pattern
    assert remote.is_remote_path("a:/lustre/model") is not windows


def test_resolve_frameset_paths_gives_o_to_one_frame_and_fields_to_the_frames(tmp_path: Path) -> None:
    """-o names the one frame of a run that combines nothing, and a name with fields names each frame.

    plotestimators gives a gif name for --makegif also for one figure, and -o then named a product that never came.
    A -o name with fields became the literal name of the product, and the frames kept the default names.
    """
    framename = "plot_{timestep:03d}.pdf"
    frameset = at.misc.resolve_frameset_paths(
        tmp_path / "est.pdf", framecount=1, framename=framename, productname="evo.gif", combines=False
    )
    assert frameset.frametemplate == tmp_path / "est.pdf"
    assert frameset.finish([tmp_path / "est.pdf"], argparse.Namespace()) is None

    template = tmp_path / "rf_{cell:05d}_{timestep}.pdf"
    frameset = at.misc.resolve_frameset_paths(template, framecount=2, framename=framename, combines=True)
    assert frameset.frametemplate == template
    assert frameset.productpath is None

    template = tmp_path / "frame_{timemindays:.1f}.png"
    frameset = at.misc.resolve_frameset_paths(
        template, framecount=2, framename=framename, productname="sphericalplot.gif", combines=True, gifduration=500
    )
    assert frameset.frametemplate == template
    assert frameset.productpath == tmp_path / "sphericalplot.gif"

    # each frame has its own folder, and no folder has the literal name with the field
    template = tmp_path / "ts_{timestep}" / "frame_{timestep}.png"
    frameset = at.misc.resolve_frameset_paths(
        template, framecount=2, framename=framename, productname="evo.gif", combines=True, gifduration=500
    )
    assert frameset.productpath == tmp_path / "evo.gif"


def test_a_list_keyword_takes_the_type_of_its_argument() -> None:
    """A list keyword must give the same values as the command line, e.g. "default" for the default of a series.

    argparse converts a default of one text alone, thus label=["default", "B"] drew the label "default", and
    color=["default", "red"] stopped with "Invalid RGBA argument".
    """
    from artistools.inputmodel import plotdensity
    from artistools.spectra import plotspectra

    args = parse_cli_args(
        plotspectra.addargs, None, None, [], {"label": ["default", "B"], "color": ["default", "red"], "linewidth": "2"}
    )
    assert args.label == [None, "B"]
    assert args.color == [None, "red"]
    assert args.linewidth == [2.0]

    # a command with a default colour for each series gives that colour to an entry "default"
    args = parse_cli_args(plotdensity.addargs, None, None, [], {"color": ["default", "red"]})
    assert args.color == ["C0", "red"]

    with pytest.raises(ValueError, match="-color"):
        parse_cli_args(plotspectra.addargs, None, None, [], {"color": ["notacolour"]})


def test_keywords_and_argsraw_combine() -> None:
    """The text of argsraw must give its arguments also when the call gives a keyword. The parser dropped it then."""
    from artistools.spectra import plotspectra

    modelpath = at.get_path("testdata") / "testmodel"
    args = parse_cli_args(plotspectra.addargs, None, None, ["-t", "300"], {"specpath": [modelpath]})
    assert args.timedays == "300"
    assert args.specpath == [modelpath]


@pytest.mark.parametrize(
    ("error", "code", "expected"),
    [
        (KeyboardInterrupt(), 130, "stopped at a keyboard interrupt"),
        (BrokenPipeError(), 1, ""),
        (ImportError("This command needs plotly, which is installed but did not import: libGL"), 1, "needs plotly"),
        (OSError("unexpected end of file"), 1, "A compressed file can be incomplete"),
        (pl.exceptions.PanicException("PyErr { type: <class 'EOFError'> }"), 1, "ends before the end of its data"),
        # a damaged .xz file that Python reads, and one that polars reads through a Python reader
        (lzma.LZMAError("Corrupt input data"), 1, "A compressed file has damaged data"),
        (pl.exceptions.PanicException("PyErr { type: <class '_lzma.LZMAError'> }"), 1, "has damaged data"),
        # polars gives NoDataError for an empty input file
        (pl.exceptions.NoDataError("empty CSV"), 1, "empty CSV"),
    ],
)
def test_the_dispatcher_reports_an_error_with_no_traceback(
    error: BaseException, code: int, expected: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each of these errors must give a short message and an exit status, and no traceback."""
    import artistools.__main__

    monkeypatch.delenv("ARTISTOOLS_TRACEBACK", raising=False)
    # the handler of a closed pipe sends the standard output to the null device, thus it must not be the one of pytest
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="utf-8"))
    with mock.patch("artistools.commands.show_version", side_effect=error), pytest.raises(SystemExit) as exitinfo:
        artistools.__main__.main(argsraw=["version"])

    assert exitinfo.value.code == code
    assert expected in capsys.readouterr().err


def test_the_dispatcher_shows_the_context_notes_of_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A note of one line names the host or the file of an error, and a note of more lines is a traceback."""
    import artistools.__main__

    monkeypatch.delenv("ARTISTOOLS_TRACEBACK", raising=False)
    error = OSError("The artistools server on vae26 stopped during a call of scan_spectra")
    error.add_note("The traceback on the server:\nTraceback (most recent call last)")
    error.add_note("The error came from scan_spectra on the artistools server of vae26")
    with mock.patch("artistools.commands.show_version", side_effect=error), pytest.raises(SystemExit):
        artistools.__main__.main(argsraw=["version"])

    message = capsys.readouterr().err
    assert "stopped during a call of scan_spectra" in message
    assert "The error came from scan_spectra on the artistools server of vae26" in message
    assert "Traceback" not in message

    # a panic of polars that has a different cause keeps its traceback
    with (
        mock.patch("artistools.commands.show_version", side_effect=pl.exceptions.PanicException("other")),
        pytest.raises(pl.exceptions.PanicException),
    ):
        artistools.__main__.main(argsraw=["version"])


def test_getpath_and_version_keep_their_product_with_quiet(capsys: pytest.CaptureFixture[str]) -> None:
    """The text of getpath and version is the product of the command, thus --quiet must keep it."""
    import artistools.__main__

    artistools.__main__.main(argsraw=["getpath", "--quiet"])
    assert capsys.readouterr().out.strip() == str(at.get_path("artistools_dir"))

    artistools.__main__.main(argsraw=["version", "-q"])
    # a git checkout also gives the commit and its date, as ruff does
    assert capsys.readouterr().out.strip().startswith(f"artistools {importlib.metadata.version('artistools')}")


def test_a_hidden_command_stays_out_of_the_suggestions(capsys: pytest.CaptureFixture[str]) -> None:
    """The help hides server and describeinputmodel, thus a suggestion, the list, and tab completion leave them out."""
    import artistools.__main__

    assert set(at.commands.get_hidden_commands()) == {"describeinputmodel", "server"}
    for command in ("serve", "xyzzy"):
        with pytest.raises(SystemExit):
            artistools.__main__.main(argsraw=[command])
        message = capsys.readouterr().err
        assert "server" not in message
        assert "describeinputmodel" not in message

    with pytest.raises(SystemExit):
        artistools.__main__.main(argsraw=["plotspetcra"])
    assert "Did you mean plotspectra" in capsys.readouterr().err


def test_the_examples_name_the_full_command_in_each_help() -> None:
    """A per-command script shows the examples, and an example of a command in a group names the group."""
    spec = at.commands.CommandSpec("inputmodel.describeinputmodel", examples=(("-modelpath .", "the model"),))
    epilog = at.commands.get_command_epilog(("inputmodel", "describe"), spec)
    assert epilog is not None
    assert "artistools inputmodel describe -modelpath ." in epilog

    parser = at.commands.build_script_parser("plotartisestimators")
    assert parser is not None
    assert "artistools plotestimators Te TR . -t 300" in parser.format_help()


def test_the_server_gives_false_for_a_folder_that_the_user_cannot_search(tmp_path: Path) -> None:
    """Path.is_file raises PermissionError in such a folder on Python 3.13, and the client raised it again."""
    isfile = Path.is_file

    def is_file_of_python_313(path: Path) -> bool:
        if path.name == "input.txt":
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return isfile(path)

    with mock.patch.object(Path, "is_file", is_file_of_python_313):
        assert at.misc.modelpaths.get_remote_path_kind(tmp_path) == (True, False, False)


def test_the_server_answers_each_request_in_this_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The main function of the server must answer each request on a copy of the standard output.

    The server ran only in a subprocess of a test, thus no test of this process covered it.
    """
    modelpath = at.get_path("testdata") / "testmodel"
    requests = io.BytesIO()
    for request in (
        ("artistools.misc.modelpaths", "get_remote_path_kind", (modelpath,), dict[str, t.Any](), False),
        ("artistools.misc.modelpaths", "nosuchfunction", (), dict[str, t.Any](), False),
    ):
        remote.write_message(requests, remote.dump_message(request))
    requests.seek(0)
    monkeypatch.setattr(sys, "stdin", argparse.Namespace(buffer=requests))
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="utf-8"))

    resultpath = tmp_path / "results.bin"
    savedfds = os.dup(1), os.dup(2)
    try:
        with resultpath.open("wb") as resultfile, (tmp_path / "stderr.txt").open("wb") as errorfile:
            os.dup2(resultfile.fileno(), 1)
            os.dup2(errorfile.fileno(), 2)
            with pytest.raises(SystemExit) as exitinfo:
                remote.main(argsraw=[])
    finally:
        for fd, savedfd in enumerate(savedfds, start=1):
            os.dup2(savedfd, fd)
            os.close(savedfd)

    assert exitinfo.value.code == 0
    data = resultpath.read_bytes()
    assert data.startswith(remote.SERVER_START_LINE)
    replies = io.BytesIO(data[len(remote.SERVER_START_LINE) :])
    assert remote.load_reply(remote.read_message(replies))[1] == pl.__version__
    assert remote.load_reply(remote.read_message(replies))[:2] == (True, (True, False, True))
    succeeded, error, _ = remote.load_reply(remote.read_message(replies))
    assert not succeeded
    assert "nosuchfunction" in str(error)


# --- round three of the review: fileio.py, modelinfo.py, timesteps.py, dirbins.py ----------------------------------


def write_input_txt(
    modelpath: Path, tmin: float = 2.0, tmax: float = 300.0, nprocs: int = 4, ntimesteps: int = 100
) -> None:
    """Write an input.txt with logarithmic timesteps from tmin to tmax, and nprocs on the 22nd value line."""
    valuelines = [
        "-1",
        str(ntimesteps),
        f"0 {ntimesteps - 1}",
        f"{tmin} {tmax}",
        "0.1 10",
        "80",
        "3 250",
        "3",
        *(["0"] * 13),
        str(nprocs),
    ]
    (modelpath / "input.txt").write_text("\n".join(valuelines) + "\n", encoding="utf-8")


def test_a_cached_reader_takes_the_model_path_by_keyword(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A reader of modelpath_cache takes the path by position or by keyword, and both calls share one cache entry.

    The cache took the path by position alone, thus at.get_nprocs(modelpath=...) raised a TypeError. A reader also
    takes the name of its own first parameter, e.g. the filename of get_composition_data.
    """
    write_input_txt(tmp_path)
    (tmp_path / "model.txt").write_text("20\n", encoding="utf-8")
    (tmp_path / "compositiondata.txt").write_text("1\n0\n0\n26 2 1 2 300 1.0 56.0\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    at.get_nprocs.cache_clear()
    assert at.get_nprocs(modelpath=Path()) == 4
    assert at.get_nprocs(tmp_path) == 4
    assert at.get_nprocs.cache_info().hits == 1, "a relative keyword path and the absolute path share one entry"

    assert at.get_inputparams(modelpath=tmp_path)["ntstep"] == 100
    assert at.get_inputparams(modelpath=tmp_path) is at.get_inputparams(tmp_path)
    assert at.misc.get_npts_model(modelpath=tmp_path) == 20
    assert at.get_composition_data(modelpath=tmp_path)["Z"].to_list() == [26]
    # the type checkers know only the keyword modelpath, because a ParamSpec cannot rename a parameter
    getcompositiondata: t.Any = at.get_composition_data
    assert getcompositiondata(filename=tmp_path)["Z"].to_list() == [26]


def test_a_cached_reader_shares_one_entry_for_each_form_of_a_call() -> None:
    """A call by position, a call by keyword, and a call with the default of an argument share one cache entry.

    The cache took the arguments in the form of the call, thus a keyword or a default gave a new entry. For this
    reason, writebollightcurvedata --fromspectra read spec_res.out two times.
    """
    modelpath = at.get_path("testdata") / "testmodel"
    at.get_timestep_times.cache_clear()
    times = at.get_timestep_times(modelpath)
    assert at.get_timestep_times(modelpath, "mid") is times
    assert at.get_timestep_times(modelpath, loc="mid") is times
    assert at.get_timestep_times(modelpath=modelpath, loc="mid") is times
    assert at.get_timestep_times.cache_info().misses == 1


def test_a_cached_reader_goes_through_pickle_and_to_the_server(tmp_path: Path) -> None:
    """The pickle of a reader of modelpath_cache holds its name, and the server calls the reader below the cache."""
    import pickle  # ruff:ignore[suspicious-pickle-import]

    assert pickle.loads(pickle.dumps(at.get_nprocs)) is at.get_nprocs  # ruff:ignore[suspicious-pickle-usage]

    write_input_txt(tmp_path)
    (tmp_path / "compositiondata.txt").write_text("1\n0\n0\n28 2 1 2 300 1.0 58.0\n", encoding="utf-8")
    servernprocs = remote.get_server_function("artistools.misc.modelinfo", "get_nprocs")
    assert not hasattr(servernprocs, "cache_clear")
    assert servernprocs(tmp_path) == 4
    servercomposition = remote.get_server_function("artistools.atomic.core", "get_composition_data")
    assert not hasattr(servercomposition, "cache_clear")
    assert servercomposition(tmp_path)["Z"].to_list() == [28]


def test_get_runfolders_gives_each_folder_of_a_repeated_timestep(tmp_path: Path) -> None:
    """A restarted run repeats the last timestep of the folder before it, and the result holds both folders.

    The earlier folder can hold that timestep with some cells only, thus a scan needs the two folders. This also
    applies to a restart that stopped after the repeated timestep. A folder with no earlier folder keeps its first
    timestep, e.g. a model whose first job folder is gone. The rule of a restart dropped that timestep, thus no folder
    held it, and a plot of that timestep stopped.
    """
    import shutil

    for foldername, timesteps in (("job0", (0, 1, 2)), ("job1", (2, 3, 4)), ("job2", (4,))):
        (tmp_path / foldername).mkdir()
        (tmp_path / foldername / "estimators_0000.out").write_text(
            "".join(f"timestep {timestep} modelgridindex 0\n\n" for timestep in timesteps), encoding="utf-8"
        )

    job0, job1, job2 = (tmp_path / foldername for foldername in ("job0", "job1", "job2"))
    assert at.misc.get_runfolders(tmp_path) == [job0, job1, job2]
    assert at.misc.get_runfolders(tmp_path, timesteps=[1]) == [job0]
    assert at.misc.get_runfolders(tmp_path, timesteps=[2]) == [job0, job1]
    assert at.misc.get_runfolders(tmp_path, timesteps=[4]) == [job1, job2]

    shutil.rmtree(job0)
    assert at.misc.get_runfolders(tmp_path, timesteps=[2]) == [job1]


def test_get_runfolders_finds_a_job_folder_after_its_first_timestep_appears(
    tmp_path: Path, write_zstd_frames: Callable[[Path, Sequence[str]], None]
) -> None:
    """A new job folder holds no timestep at first, and the cache kept its empty list of timesteps.

    The folder then stayed out of the list until a reload, also after ARTIS wrote its first timestep. ARTIS makes the
    estimator file at the start of the job. A later write into that file does not change the modification time of the
    folder.
    """
    jobfolder = tmp_path / "job0"
    jobfolder.mkdir()
    assert at.misc.get_runfolders(tmp_path) == []

    # a leftover file with a name in front of the estimator file shows no new timestep
    (jobfolder / "estimators_0000.out.bak").touch()
    (jobfolder / "estimators_0000.out.bak.gz").touch()
    estimatorfile = jobfolder / "estimators_0000.out.zst"
    estimatorfile.touch()
    # a file system with a time resolution of one second can give the folder the same time after the write
    foldermtime_ns = jobfolder.stat().st_mtime_ns + 2_000_000_000
    os.utime(jobfolder, ns=(foldermtime_ns, foldermtime_ns))
    assert at.misc.get_runfolders(tmp_path) == []

    framepath = tmp_path / "frame.zst"
    write_zstd_frames(framepath, ["timestep 0 modelgridindex 0\n\n"])
    estimatorfile.write_bytes(framepath.read_bytes())
    assert jobfolder.stat().st_mtime_ns == foldermtime_ns
    assert at.misc.get_runfolders(tmp_path) == [jobfolder]
    assert at.misc.get_runfolder_timesteps(jobfolder) == (0,)


def test_replace_outdated_file_locks_a_descriptor_that_can_write(tmp_path: Path) -> None:
    """The lock takes a descriptor that can write, because NFS refuses an exclusive flock on a read-only descriptor.

    A user who cannot write the lock file of a different user still opens it to read, which a local file system
    accepts.
    """
    import fcntl

    accessmodes: list[int] = []

    def record_access_mode(fd: int, _operation: int) -> None:
        accessmodes.append(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE)

    realopen = os.open

    def open_without_write_access(path: t.Any, flags: int, mode: int = 0o777) -> int:
        if flags & os.O_ACCMODE != os.O_RDONLY:
            raise PermissionError(path)
        return realopen(path, flags, mode)

    def replace(text: str) -> None:
        destpath.write_text("outdated", encoding="utf-8")
        replacement = tmp_path / "replacement"
        replacement.write_text(text, encoding="utf-8")
        parquetcache.replace_outdated_file(replacement, destpath, at.misc.get_file_identity(destpath))
        assert destpath.read_text(encoding="utf-8") == text

    destpath = tmp_path / "cache"
    with mock.patch("fcntl.flock", side_effect=record_access_mode):
        replace("first")
        # a test can run as root, and root can write a file of any mode, thus a mock refuses the write access
        with mock.patch.object(parquetcache.os, "open", side_effect=open_without_write_access):
            replace("second")

    assert accessmodes == [os.O_RDWR, os.O_RDONLY]


def test_read_rank_outputfiles_names_a_timestep_that_no_run_folder_holds(tmp_path: Path) -> None:
    """A timestep after the last timestep of a model names the timesteps of the job folders, and not a missing file.

    The files were there, and the message "No nlte_*.out files found" sent the user to look for them.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    write_rank_output_model(tmp_path, {".": [(0, 0, 1.0), (1, 0, 2.0)]})

    with pytest.raises(ValueError, match=r"holds timestep 5\. .* give timesteps 0 to 1"):
        read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", timestep=5)


def test_read_rank_outputfiles_skips_an_empty_rank_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A rank file of no bytes gives no rows, and the other ranks still give theirs.

    ARTIS writes the header of a rank file at the end of the first timestep, thus a job that stopped earlier leaves
    an empty file. polars then stopped the read of all the cells with an "empty CSV" error.
    """
    from artistools.misc.modelinfo import read_rank_outputfiles

    write_rank_output_model(tmp_path, {".": [(0, cell, cell + 0.5) for cell in range(3)]})
    # two ranks share the five cells, thus rank 0 handles cells 0 to 2 and rank 1 handles cells 3 and 4
    (tmp_path / "input.txt").write_text("\n".join(["0"] * 21 + ["2"]) + "\n", encoding="utf-8")
    (tmp_path / "nlte_0001.out").write_bytes(b"")

    dfout = read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out")

    assert dfout["modelgridindex"].to_list() == [0, 1, 2]
    assert "nlte_0001.out is empty" in capsys.readouterr().err


@pytest.mark.parametrize(
    "filename", ["nlte_0000.out", "nlte_0000.out.zst", "nlte_allranks.out", "nlte_allranks.out.zst"]
)
def test_read_rank_outputfiles_drops_the_cut_last_line_of_a_stopped_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], filename: str
) -> None:
    """A rank file that a stopped job cut gives its complete lines, also in the conversion to the cache.

    The cut value 41 of 417.9 is a valid number, thus the read gave an incorrect value. A cut zstd frame stopped the
    read of all the timesteps. The conversion of a file of all ranks kept the cut line.
    """
    from artistools.misc import modelinfo
    from artistools.misc.fileio import write_zstd_lines

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    # a batch of two lines also tests the last line of each batch
    monkeypatch.setattr(modelinfo, "TEXT_BATCH_ROWS", 2)
    write_rank_output_model(tmp_path, {".": [(0, 0, 0.5), (1, 0, 10.5)]})
    (tmp_path / "nlte_0000.out").unlink()
    # ARTIS ends a zstd frame at the flush of each timestep
    timesteplines = [["timestep modelgridindex n_NLTE"], ["0 0 0.5", "0 1 1.5", "0 2 2.5"], ["1 0 10.5", "1 1 417.9"]]
    textfile = tmp_path / filename
    if filename.endswith(".zst"):
        with textfile.open("wb") as fout:
            for lines in timesteplines:
                write_zstd_lines(fout, lines)
        # the cut goes into the data of the last frame, and not only into its checksum
        textfile.write_bytes(textfile.read_bytes()[:-8])
    else:
        textfile.write_text("\n".join(line for lines in timesteplines for line in lines)[:-3], encoding="utf-8")
    completerows = [(0, 0, 0.5), (0, 1, 1.5), (0, 2, 2.5), (1, 0, 10.5)]

    for cachefilename in (None, "nltecache.parquet"):
        rows = modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename=cachefilename).rows()
        assert rows[:3] == completerows[:3], "the timesteps before the cut give each row"
        assert rows == completerows[: len(rows)], "no row comes from the cut line"
        assert f"{filename} ends with a cut line" in capsys.readouterr().err


@pytest.mark.parametrize("stem", ["nlte_0000.out", "nlte_allranks.out"])
@pytest.mark.parametrize("suffix", [".gz", ".xz", ".zst"])
def test_read_rank_outputfiles_drops_a_cut_line_in_a_complete_compressed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stem: str, suffix: str
) -> None:
    """Check that the reader omits a cut line after compression of the file."""
    from artistools.misc import modelinfo

    write_rank_output_model(tmp_path, {".": [(0, 0, 0.5)]})
    textfile = tmp_path / "nlte_0000.out"
    with at.misc.get_decompress_open(suffix)(tmp_path / (stem + suffix), "wb") as compressed:
        compressed.write(textfile.read_bytes() + b"0 1 41")
    textfile.unlink()
    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    monkeypatch.setattr(modelinfo, "TEXT_BATCH_ROWS", 2)
    for cachefilename in (None, "nltecache.parquet"):
        rows = modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename=cachefilename)
        assert rows["n_NLTE"].to_list() == pytest.approx([0.5])
    assert pl.read_parquet(tmp_path / "nltecache.parquet")["modelgridindex"].to_list() == [0]


@pytest.mark.parametrize(
    ("filename", "content"),
    # the second file is the cut start of the zstd frame of the header
    [("nlte_allranks.out", b""), ("nlte_allranks.out.zst", b"\x28\xb5\x2f\xfd\x04")],
)
def test_read_rank_outputfiles_skips_a_file_of_all_ranks_with_no_complete_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], filename: str, content: bytes
) -> None:
    """A job that stops before its first write leaves no complete line. The other job folders must give their rows.

    The conversion to the cache gave the error "empty CSV". A read of the text gives a warning for the same file.
    """
    from artistools.misc import modelinfo

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 0)
    write_rank_output_model(tmp_path, {"job0": [(0, 0, 1.0), (1, 0, 2.0)], "job1": [(1, 0, 9.0)]})
    (tmp_path / "job1" / "nlte_0000.out").unlink()
    (tmp_path / "job1" / filename).write_bytes(content)

    dfout = modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename="nltecache.parquet")
    assert dfout["n_NLTE"].to_list() == pytest.approx([1.0, 2.0])
    assert f"{filename} is empty" in capsys.readouterr().err


def test_read_rank_outputfiles_keeps_the_row_before_a_last_line_of_spaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A last line of spaces holds no data. The conversion to the cache took the row before it as the cut line."""
    from artistools.misc import modelinfo

    write_rank_output_model(tmp_path, {".": [(0, 0, 0.5), (1, 0, 10.5)]})
    (tmp_path / "nlte_0000.out").rename(tmp_path / "nlte_allranks.out")
    with (tmp_path / "nlte_allranks.out").open("a", encoding="utf-8") as fout:
        fout.write("  ")

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    for cachefilename in (None, "nltecache.parquet"):
        dfout = modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename=cachefilename)
        assert dfout["n_NLTE"].to_list() == pytest.approx([0.5, 10.5])


@pytest.mark.parametrize("filename", ["nlte_0000.out.xz", "nlte_allranks.out.xz"])
def test_read_rank_outputfiles_gives_an_error_for_damaged_compressed_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    """Damaged data in a compressed rank file gives an error, also in the conversion to the cache.

    The reader took each error of the decompression as a cut. It then gave the rows before the damage, and the cache
    kept them. polars reads an .xz file through the lzma module, thus the reader gets its error.
    """
    from artistools.misc import modelinfo
    from artistools.misc.fileio import get_decompress_errors

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(tmp_path, {".": [(0, 0, 0.5), (1, 0, 10.5)]})
    (tmp_path / "nlte_0000.out").unlink()
    rng = np.random.default_rng(seed=1)
    text = "timestep modelgridindex n_NLTE\n" + "".join(
        f"{timestep} {cell} {value}\n" for timestep in range(20) for cell in (0, 1, 2) for value in rng.random(1000)
    )
    # the damage goes into the compressed data, before the check and the index at the end of the stream
    damageddata = bytearray(lzma.compress(text.encode()))
    damageddata[len(damageddata) * 3 // 4] ^= 0xFF
    (tmp_path / filename).write_bytes(damageddata)

    for cachefilename in (None, "nltecache.parquet"):
        with pytest.raises((OSError, pl.exceptions.PolarsError, *get_decompress_errors())):
            modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename=cachefilename)
        assert not list(tmp_path.glob("**/*.parquet")), "no cache keeps the rows before the damage"


def test_damaged_data_that_is_not_text_gives_the_error_of_the_decompression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The conversion to the cache gave "invalid utf-8 sequence", because polars read the damaged data as text.

    The checksum is at the end of the file, thus polars finds the damage in a large file before the checksum test.
    """
    from artistools.__main__ import is_damaged_file_oserror
    from artistools.misc import modelinfo

    monkeypatch.setattr(modelinfo, "MIN_TEXT_BYTES_FOR_RANK_CACHE", 1)
    write_rank_output_model(tmp_path, {".": [(0, 0, 0.5)]})
    (tmp_path / "nlte_0000.out").unlink()
    header = b"timestep modelgridindex n_NLTE\n"
    damageddata = bytearray(gzip.compress(header + b"0 0 \xff\xfe\n" + b"0 0 0.5\n" * 100_000))
    damageddata[-5] ^= 0xFF
    (tmp_path / "nlte_allranks.out.gz").write_bytes(damageddata)
    for cachefilename in (None, "nltecache.parquet"):
        with pytest.raises(gzip.BadGzipFile):
            modelinfo.read_rank_outputfiles(tmp_path, "nlte_{mpirank:04d}.out", cachefilename=cachefilename)

    # polars gives an OSError for a damaged file that it reads itself
    damageddata = bytearray(gzip.compress(header + b"0 0 0.5\n"))
    damageddata[-5] ^= 0xFF
    (tmp_path / "small.out.gz").write_bytes(damageddata)
    with pytest.raises(OSError, match="checksum") as excinfo:
        at.misc.read_wsv(tmp_path / "small.out.gz")
    assert is_damaged_file_oserror(excinfo.value)


def test_one_timestep_grid_from_timesteps_out_and_from_input_txt_gives_one_range(tmp_path: Path) -> None:
    """A timestep of two models with one grid names one range, also when only one model holds timesteps.out.

    ARTIS writes timesteps.out with 6 significant digits, and the times of input.txt have more. The test of the grids
    took a difference of 1e-4 d as a different grid, thus -timestep stopped with two equal ranges in its message.
    """
    from artistools.misc.timesteps import apply_time_range_args

    modelpaths = [tmp_path / "frominput", tmp_path / "fromfile", tmp_path / "othergrid"]
    for modelpath, tmax in zip(modelpaths, (350.0, 350.0, 360.0), strict=True):
        modelpath.mkdir()
        write_input_txt(modelpath, tmin=250.0, tmax=tmax)

    dlogt = (math.log(350.0) - math.log(250.0)) / 100
    (modelpaths[1] / "timesteps.out").write_text(
        "#timestep tstart_days tmid_days twidth_days\n"
        + "".join(
            f"{timestep} {250.0 * math.exp(timestep * dlogt):g} {250.0 * math.exp((timestep + 0.5) * dlogt):g} "
            f"{250.0 * (math.exp((timestep + 1) * dlogt) - math.exp(timestep * dlogt)):g}\n"
            for timestep in range(100)
        ),
        encoding="utf-8",
    )

    args = argparse.Namespace(timestep="90", timedays=None, timemin=None, timemax=None)
    apply_time_range_args(args, modelpaths[:2])
    assert math.isclose(args.timemin, 250.0 * math.exp(90 * dlogt), rel_tol=1e-9)

    # a grid that is different still stops the command
    with pytest.raises(SystemExit):
        apply_time_range_args(
            argparse.Namespace(timestep="90", timedays=None, timemin=None, timemax=None), modelpaths[::2]
        )


def test_timedays_range_spans_each_model_that_holds_a_part_of_it(tmp_path: Path) -> None:
    """The axis range of --timedays spans the clamped ranges of all the models that hold a timestep of the range.

    The first model that covered a part of 300-400 d gave the range, thus a later model lost its times after 350 d.
    The model with the largest part then gave it, thus a model of 40-55 d lost all of 40-105 d to a model of 80-105 d.
    """
    from artistools.misc.timesteps import apply_time_range_args

    modelpaths = [tmp_path / "early", tmp_path / "partial", tmp_path / "full"]
    for modelpath, (tmin, tmax) in zip(modelpaths, ((100.0, 200.0), (250.0, 350.0), (280.0, 420.0)), strict=True):
        modelpath.mkdir()
        write_input_txt(modelpath, tmin=tmin, tmax=tmax)

    args = argparse.Namespace(timestep=None, timedays="300-400", timemin=None, timemax=None)
    apply_time_range_args(args, modelpaths)
    assert args.timemin < 301.0
    assert args.timemax > 399.0

    shortearly, longlate = tmp_path / "shortearly", tmp_path / "longlate"
    for modelpath, (tmin, tmax) in ((shortearly, (40.0, 55.0)), (longlate, (80.0, 105.0))):
        modelpath.mkdir()
        write_input_txt(modelpath, tmin=tmin, tmax=tmax)
    args = argparse.Namespace(timestep=None, timedays="40-105", timemin=None, timemax=None)
    apply_time_range_args(args, [shortearly, longlate])
    assert args.timemin < 41.0
    assert args.timemax > 104.0

    # one timestep of 40 to 1000 d covers 100-110 d, but its midpoint is outside, thus it gives no range
    widestep, narrowsteps = tmp_path / "widestep", tmp_path / "narrowsteps"
    for modelpath, (tmin, tmax, ntimesteps) in ((widestep, (40.0, 1000.0, 1)), (narrowsteps, (100.0, 105.0, 100))):
        modelpath.mkdir()
        write_input_txt(modelpath, tmin=tmin, tmax=tmax, ntimesteps=ntimesteps)
    args = argparse.Namespace(timestep=None, timedays="100-110", timemin=None, timemax=None)
    apply_time_range_args(args, [widestep, narrowsteps])
    assert 100.0 <= args.timemin < args.timemax <= 105.0

    # plotlightcurve gives no clamp, because a timestep of the wide model would add points of the narrow model
    args = argparse.Namespace(timestep=None, timedays="101-102", timemin=None, timemax=None)
    apply_time_range_args(args, [widestep, narrowsteps], clamp_to_timesteps=False)
    assert (args.timemin, args.timemax) == (101.0, 102.0)


def test_the_last_costheta_bin_holds_cos_theta_of_one() -> None:
    """ARTIS puts a packet with cos θ = 1 in the last bin, thus the label of that bin includes its upper edge.

    The labels in degrees give the same edges. θ decreases as cos θ increases, thus a bin is closed at its upper θ.
    """
    from artistools.misc.dirbins import get_costheta_bins

    _, _, labels = get_costheta_bins(usedegrees=False)
    assert labels[-1] == "0.8 ≤ cos θ ≤ 1.0"
    assert labels[-2] == "0.6 ≤ cos θ < 0.8"
    # np.arange gave -1.1e-16 for the middle edge, and the format of one decimal wrote "-0.0"
    assert labels[4] == "-0.2 ≤ cos θ < 0.0"
    assert labels[5] == "0.0 ≤ cos θ < 0.2"

    # the average over phi of a cos θ ring takes the label of that ring
    assert dirbins.get_dirbin_labels([10], average_over_phi=True) == {10: labels[1]}

    _, _, degreelabels = get_costheta_bins(usedegrees=True)
    assert degreelabels[-1] == "0° ≤ θ ≤ 37°"
    assert degreelabels[5] == "78° < θ ≤ 90°"
    assert degreelabels[0] == "143° < θ ≤ 180°"


def test_split_multitable_dataframe_takes_tables_that_round_their_first_column_differently() -> None:
    """A count of the different values gave the wrong table length when two tables rounded a value differently."""
    tables = dirbins.split_multitable_dataframe(
        pl.LazyFrame({"nu": ["1.00000", "2.00001", "1.00001", "2.00000"], "f": [1.0, 2.0, 3.0, 4.0]})
    )

    assert [table.collect()["f"].to_list() for table in tables.values()] == [[1.0, 2.0], [3.0, 4.0]]


def test_output_data_prints_and_writes_each_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A reader that splits on spaces moves each later value of a row with an empty field, thus a null must be nan.

    Two tables on the standard output need an empty line between them, and an empty table gives no file.
    """
    args = argparse.Namespace(print_data=True, write_data=True)
    tables = {
        "": pl.DataFrame({"x": [1.0, 2.0], "label": ["a b", None]}),
        "_residuals": pl.DataFrame({"rms": [0.5]}),
        "_unused": pl.DataFrame(),
    }
    at.misc.output_data(args, tables, tmp_path / "myplot.pdf")

    maintable = 'x label\n1.0 "a b"\n2.0 nan\n'
    # a pipe reads the standard output, thus only a file has the comment lines that tell how the command made it
    stdout = capsys.readouterr().out
    assert stdout.startswith(f"{maintable}\nrms\n0.5\n")
    assert "# " not in stdout

    def get_datalines(filename: str) -> str:
        filelines = (tmp_path / filename).read_text(encoding="utf-8").splitlines(keepends=True)
        return "".join(line for line in filelines if not line.startswith("#"))

    assert get_datalines("myplot.txt") == maintable
    assert get_datalines("myplot_residuals.txt") == "rms\n0.5\n"
    assert not (tmp_path / "myplot_unused.txt").exists()


def test_column_families_have_distinct_patterns() -> None:
    """Two families with one pattern hid the second one, e.g. the line emissivity of linecontributions."""
    from artistools.misc.columns import COLUMN_FAMILIES

    patterns = [pattern for pattern, _, _ in COLUMN_FAMILIES]
    assert len(patterns) == len(set(patterns))


def test_column_description_lines_give_the_meaning_and_the_unit_of_each_known_column() -> None:
    """The columns come from tables that the plot commands write, and an unknown column must get no line.

    A family with a model suffix, e.g. f_lambda.<model>, must take the description of its family, and a longer family,
    e.g. emission_flux_plotted, must win over a shorter one. An estimator variable takes the unit of the estimator
    table, and a log10_ column takes the description of the column without the prefix.
    """
    columns = [
        "lambda_angstroms",
        "x_plotted_nm",
        "f_lambda.TEST MODEL_dirbin05",
        "flux_plotted.TEST MODEL",
        "emission_flux_plotted.Fe II bound-free",
        "luminosity_erg/s",
        "mag_errlower",
        "log10_rho_Fe_g_per_cm3",
        "Te",
        "nnion_Fe_II",
        "log_lbol",
        "linebinned_cap1_movingaverage_cm2_per_g",
        "linebinned_cap1_cm2_per_g",
    ]
    fluxperx = "flux per unit of x_plotted, at the distance of --distmpc"
    assert get_column_description_lines(columns) == [
        "column lambda_angstroms: the wavelength, in the rest frame of the source for an emergent spectrum [Å]",
        (
            "column x_plotted_nm: the plotted horizontal value: the rest-frame wavelength, frequency, or photon"
            " energy [nm]"
        ),
        "column f_lambda.TEST MODEL_dirbin05: the flux per unit wavelength at 1 Mpc [erg/s/cm^2/Å]",
        (
            f"column flux_plotted.TEST MODEL: the plotted {fluxperx}, or divided by the peak with --normalised"
            " [erg/s/cm^2/(unit of x_plotted)]"
        ),
        (
            f"column emission_flux_plotted.Fe II bound-free: the plotted {fluxperx}, from the packets with their last"
            " emission in the suffix group [erg/s/cm^2/(unit of x_plotted)]"
        ),
        (
            "column luminosity_erg/s: the luminosity in the observer frame. A direction bin gives the"
            " isotropic-equivalent luminosity [erg/s]"
        ),
        "column mag_errlower: the lower error bar of the magnitude of the reference data [mag]",
        (
            "column log10_rho_Fe_g_per_cm3: the base-10 logarithm of the density of Fe in the cell at the time of"
            " the model snapshot [log10(g/cm^3)]"
        ),
        "column Te: the electron temperature of the cell [K]",
        "column nnion_Fe_II: the number density of the ion Fe_II [cm^-3]",
        # the pattern of the capped opacity also matched its moving average, and gave "capped at 1_movingaverage"
        (
            "column linebinned_cap1_movingaverage_cm2_per_g: the moving average over the wavelength of the opacity"
            " linebinned_cap1 [cm^2/g]"
        ),
        (
            "column linebinned_cap1_cm2_per_g: the line-binned opacity with each Sobolev optical depth capped at 1,"
            " of one cell or as the mass-weighted mean or median of the cells (--cellaverage) [cm^2/g]"
        ),
    ]


def test_artis_option_comes_from_the_artisoptions_of_the_model_folder(tmp_path: Path) -> None:
    """The model folder of an ARTIS test holds artisoptions.h, and the reader looked only in the folder artis.

    For a local test, artis can link to the ARTIS repository, which holds a different preset. Thus the copy in the
    model folder comes first.
    """
    (tmp_path / "artis").mkdir()
    (tmp_path / "artis" / "artisoptions.h").write_text("constexpr double MINTEMP = 1000.;\n", encoding="utf-8")
    assert at.misc.get_artis_option(tmp_path, "MINTEMP") == "1000."

    (tmp_path / "artisoptions.h").write_text("constexpr double MINTEMP = 3500.;\n", encoding="utf-8")
    assert at.misc.get_artis_option(tmp_path, "MINTEMP") == "3500."


def test_artis_option_function_keeps_its_nested_blocks() -> None:
    """The body of ION_NLEVELS_EXCITED_NLTE holds an if block, and the pattern stopped at the brace of that block."""
    from artistools.misc.modelinfo import parse_artis_options

    options = parse_artis_options(
        "constexpr int ION_NLEVELS_EXCITED_NLTE(int element_z, int ionstage) {\n"
        "  if (element_z == 26 && ionstage == 2) {\n    return 197;\n  }\n  return 80;\n}\n"
        "constexpr double MINTEMP = 3500.;\n"
        # an optional with no initialiser has no value, and the pattern gave no entry for it
        "constexpr std::optional<double> GAMMA_USE_KAPPA_GREY;\n"
        "constexpr std::int64_t NUM_PACKETS = 1e9;\n"
        # a type with a comma, a space, or a pointer has more than one word
        "constexpr std::array<int, 2> SELECTED_IONS = {26, 2};\n"
        'constexpr const char *GRID_NAME = "cartesian";\n'
        # a disabled alternative in a comment replaced the option that ARTIS compiles
        "/*\nconstexpr double MINTEMP = 1000.;\n*/\n"
        "// constexpr std::int64_t NUM_PACKETS = 5;\n"
        # a string literal can hold a comment marker, and the removal of a comment cut the string
        'constexpr const char *URL = "https://example.org/*x*/"; // a comment\n'
        "constexpr int MAXITER = 4;\n"
        # a string literal can hold a semicolon, and the value stopped at it
        'constexpr const char *TEXT = "a;b";\n'
        "constexpr int NCELLS = 1'000;\n"
    )
    assert options == {
        "ION_NLEVELS_EXCITED_NLTE": (
            "(int element_z, int ionstage) { if (element_z == 26 && ionstage == 2) { return 197; } return 80; }"
        ),
        "MINTEMP": "3500.",
        "GAMMA_USE_KAPPA_GREY": "std::nullopt",
        "NUM_PACKETS": "1e9",
        "SELECTED_IONS": "{26, 2}",
        "GRID_NAME": '"cartesian"',
        "URL": '"https://example.org/*x*/"',
        "MAXITER": "4",
        "TEXT": '"a;b"',
        "NCELLS": "1'000",
    }


@pytest.mark.parametrize(
    ("optionline", "expectedvalue"),
    [
        ("constexpr std::optional<int> X;", "std::nullopt"),
        ("constexpr std::optional<int> X = 12;", "12"),
        ("constexpr std::optional<int> X{12};", "12"),
        ("constexpr std::optional<int> X = {12};", "12"),
        ("constexpr std::optional<int> X(12);", "12"),
        ("constexpr std::optional<double> X {\n  1e-9\n};", "1e-9"),
        ("constexpr std::optional<int> X{};", "std::nullopt"),
        ("constexpr std::optional<int> X = {};", "std::nullopt"),
        ("constexpr std::optional<int> X = std::nullopt;", "std::nullopt"),
        ("constexpr std::optional<int> X{std::nullopt};", "std::nullopt"),
        ("constexpr std::optional<int> X = std::optional<int>{12};", "12"),
        ("constexpr std::optional<int> X = std::make_optional(12);", "12"),
        ("constexpr auto X = std::optional<int>{12};", "12"),
        ("constexpr auto X = std::optional<int>{};", "std::nullopt"),
        ("constexpr bool X{true};", "true"),
        ("constexpr int X{};", "{}"),
        # a list of more than one element keeps its braces, also with a comma in a string literal of one element
        ("constexpr std::array<int, 2> X{26, 2};", "{26, 2}"),
        ('constexpr const char *X{"a,b"};', '"a,b"'),
        # the first and the last parenthesis are not one pair
        ("constexpr int X = (1) * (2);", "(1) * (2)"),
    ],
)
def test_artis_option_initialisation_forms(optionline: str, expectedvalue: str) -> None:
    """Each form of the initialisation of a C++ option gives one value for each meaning.

    An option in the brace or the parenthesis form gave no entry, and "= {12}" gave "{12}", which a caller
    took as a value that is not a number.
    """
    from artistools.misc.modelinfo import parse_artis_options

    assert parse_artis_options(f"{optionline}\n") == {"X": expectedvalue}


def test_artis_option_function_with_trailing_return_type_is_not_a_value() -> None:
    """The parenthesis form of a value must not take the parameters and the body of a function."""
    from artistools.misc.modelinfo import parse_artis_options

    assert parse_artis_options("constexpr auto F(int a) -> bool { return f(a); }\n") == {}


def test_selected_timestep_takes_a_default_only_when_no_time_is_given() -> None:
    """-timedays gives its time when the command has a default timestep. The default applies only when there is no time.

    plottransitions gave -timestep the default last, thus a shared check would take each -timedays as a second time.
    """
    modelpath = at.get_path("testdata") / "testmodel"
    lasttimestep = len(at.get_timestep_times(modelpath)) - 1
    assert at.misc.get_selected_timestep(modelpath, None, None, defaulttimestep="last") == lasttimestep
    assert at.misc.get_selected_timestep(modelpath, None, 300.0, defaulttimestep="last") == (
        at.misc.get_timestep_of_timedays(modelpath, 300.0)
    )
    with pytest.raises(SystemExit):
        at.misc.get_selected_timestep(modelpath, "5", 300.0)
    with pytest.raises(SystemExit):
        at.misc.get_selected_timestep(modelpath, None, None)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("250-300", "250-300"),
        ("1e-2-2e-2", "1e-2-2e-2"),
        ("250d-300d", "250-300"),
        ("12h-36h", "0.5-1.5"),
        ("86400s", "1"),
        ("1,5,30", "1,5,30"),
        ("1d,12h-36h,30", "1,0.5-1.5,30"),
    ],
)
def test_time_days_range_arg_splits_at_the_range_hyphen_only(text: str, expected: str) -> None:
    """Convert a time range with units to days, and keep a text with no unit, which a plot label can show.

    A hyphen of an exponent, e.g. 1e-2, is not the hyphen of the range. deposition reads a list such as 1,5,30.
    """
    from artistools.misc.units import time_days_range_arg

    assert time_days_range_arg(text) == expected


def test_wavelength_and_time_units_convert_to_the_unit_of_the_command() -> None:
    """Give a wavelength in Angstroms and a time in days, and refuse a unit of a different quantity."""
    from artistools.misc.units import time_days_arg
    from artistools.misc.units import wavelength_angstroms_arg

    assert [wavelength_angstroms_arg(text) for text in ("6000", "600nm", "0.6micron", "6000Å")] == [6000.0] * 4
    # the Greek letter mu (U+03BC) and the micro sign (U+00B5, from Option-m on macOS) both give the micron
    assert [wavelength_angstroms_arg(text) for text in ("0.6\u03bcm", "0.6\u00b5m")] == [6000.0] * 2
    assert np.isclose(time_days_arg("2.592e6s"), 30.0, rtol=1e-12)
    for convert, text in ((wavelength_angstroms_arg, "2keV"), (time_days_arg, "3yr")):
        with pytest.raises(argparse.ArgumentTypeError):
            convert(text)


def test_explain_reads_no_packets_and_gives_the_timesteps(capsys: pytest.CaptureFixture[str]) -> None:
    """Print the timesteps of the selection for --explain, and stop before the command reads a packet."""
    from artistools.__main__ import main

    modelfolder = at.get_path("testdata") / "test-classicmode_3d"
    with mock.patch("artistools.packets.core.get_packets_batch_parquet_paths", side_effect=AssertionError):
        main(argsraw=["plotlastpacketinteraction", str(modelfolder), "-t", "6.5d", "-lambdamin", "300nm", "--explain"])
    stdout = capsys.readouterr().out
    assert "-xmin = 3000.0" in stdout
    assert f"Model: {modelfolder}" in stdout
    assert "Time: timesteps" in stdout


def test_explain_gives_the_timesteps_of_each_time_of_a_list(capsys: pytest.CaptureFixture[str]) -> None:
    """The deposition command takes a list of times, and --explain reported an error for such a list."""
    from artistools.__main__ import main

    main(argsraw=["deposition", str(at.get_path("testartismodel")), "-t", "300,330", "--explain"])
    timelines = [line.strip() for line in capsys.readouterr().out.splitlines() if "Time:" in line]
    assert [line.split(",")[0] for line in timelines] == ["Time: timesteps 54 to 54", "Time: timesteps 82 to 82"]


@pytest.mark.parametrize("command", [["plotspectra", "--frompackets", "--notimeclamp"], ["plotlightcurves"]])
def test_explain_keeps_the_time_range_that_the_command_does_not_clamp(
    command: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """--explain reported an error for a range inside one timestep, which the command accepts with no clamp."""
    from artistools.__main__ import main

    main(argsraw=[*command, str(at.get_path("testartismodel")), "-t", "299.9-300.2", "--explain"])
    assert "Time: 299.900 to 300.200 d" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("arguments", "expectedtext"),
    [
        (["plotlightcurves", "--timestep", "20-30"], "timesteps 20 to 30, which cover"),
        (["plotlightcurves", "-t", "290-293"], "(timesteps 44 to 46 have a mid time in this range)"),
        (["plotlightcurves", "-t", "300"], "one time of --timedays only with --brightnessattime"),
        (["plotspherical", "--timemin", "299.9", "--timemax", "300.2"], "299.900 to 300.200 d, with no clamp"),
        (["plotspherical", "--timestep", "50-52"], "timesteps 50 to 52, which cover"),
    ],
)
def test_explain_agrees_with_a_command_that_does_not_clamp(
    arguments: list[str], expectedtext: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """--explain gave no timesteps for a selection of whole timesteps, and an error for the exact days of a map."""
    from artistools.__main__ import main

    main(argsraw=[*arguments, str(modelpath), "--explain"])
    assert expectedtext in capsys.readouterr().out


def test_explain_says_that_a_plot_command_overwrites_its_figure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--explain said that a plot command asks before it overwrites a file, but only a command with --force asks."""
    from artistools.__main__ import main

    outputfile = tmp_path / "plot.pdf"
    outputfile.touch()
    main(argsraw=["plotspectra", str(at.get_path("testartismodel")), "-t", "300", "-o", str(outputfile), "--explain"])
    assert f"Output: {outputfile} (the file exists, and the command overwrites it)" in capsys.readouterr().out

    # a folder gave no text, but a command such as maptogrid asks before it overwrites grid.dat in that folder
    from artistools.misc.cliutils import get_overwrite_text

    assert "asks before it overwrites a file that exists in this folder" in get_overwrite_text(
        tmp_path, argparse.Namespace(force=False)
    )
    assert "--force overwrites" in get_overwrite_text(tmp_path, argparse.Namespace(force=True))
    assert "the command overwrites the files" in get_overwrite_text(tmp_path, argparse.Namespace())


@pytest.mark.parametrize("command", [["writespectra"], ["plotopacity", "-t", "300"]])
def test_explain_makes_no_output_folder(command: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """--explain made the folder of -o, although it only prints the plan."""
    from artistools.__main__ import main

    outputfolder = tmp_path / "newfolder"
    main(argsraw=[*command, str(at.get_path("testartismodel")), "-o", str(outputfolder), "--explain"])
    assert f"Output: {outputfolder}" in capsys.readouterr().out
    assert not outputfolder.exists()


def test_explain_gives_one_line_for_an_argument_with_hidden_spellings(capsys: pytest.CaptureFixture[str]) -> None:
    """--explain gave a line for each older spelling that is a separate action, e.g. --xunits and -x."""
    from artistools.__main__ import main

    main(argsraw=["plotspectra", str(at.get_path("testartismodel")), "-t", "300", "-xunits", "nm", "--explain"])
    lines = [line.strip() for line in capsys.readouterr().out.splitlines() if line.endswith("= nm")]
    assert lines == ["--xunit = nm"]


def test_figure_size_and_resolution_must_be_positive(capsys: pytest.CaptureFixture[str]) -> None:
    """A value of 0 passed the parse. The command then failed after the read, or it wrote a figure with no message."""
    from artistools.__main__ import main

    for flag, badvalue in (("--figscale", "0"), ("--figwidthscale", "-1"), ("--dpi", "0")):
        with pytest.raises(SystemExit):
            main(argsraw=["plotestimators", "Te", flag, badvalue, str(at.get_path("testartismodel"))])
        assert f"Argument {flag}: " in capsys.readouterr().err


def test_explain_takes_the_model_folder_from_the_end_of_the_items(capsys: pytest.CaptureFixture[str]) -> None:
    """Give the model of the last positional item, because --explain stops before main removes that item."""
    from artistools.__main__ import main

    modelfolder = at.get_path("testdata") / "test-classicmode_3d"
    main(argsraw=["plotestimators", "Te", str(modelfolder), "--explain", "-ts", "20"])
    stdout = capsys.readouterr().out
    assert "plotitems = ['Te']" in stdout
    assert f"Model: {modelfolder}" in stdout


def test_reversed_wavelength_selection_stops_before_the_read(capsys: pytest.CaptureFixture[str]) -> None:
    """Stop at the parse when -lambdamin is above -lambdamax, because such a range selects no packet."""
    from artistools.__main__ import main

    modelfolder = at.get_path("testdata") / "test-classicmode_3d"
    with (
        mock.patch("artistools.packets.core.get_packets_batch_parquet_paths", side_effect=AssertionError),
        pytest.raises(SystemExit) as excinfo,
    ):
        main(argsraw=["plotlastpacketinteraction", str(modelfolder), "-lambdamin", "8000", "-lambdamax", "3000"])
    assert excinfo.value.code == 1
    assert "--lambdamin 8000 is above --lambdamax 3000" in capsys.readouterr().err


def test_write_data_table_takes_the_format_of_the_suffix(tmp_path: Path) -> None:
    """Write JSON with null for NaN, because JSON has no NaN, and keep the comment lines in each format."""
    import json

    from artistools.misc.commandoutput import write_data_table

    dftable = pl.DataFrame({"name": ["a", "b", "c"], "value": [1.5, math.nan, math.inf]})
    write_data_table(dftable, tmp_path / "table.json", commentlines=["made by a test"])
    content = json.loads((tmp_path / "table.json").read_text(encoding="utf-8"))
    # a strict parser of JSON refuses Infinity, thus an infinite value is also null
    assert content == {
        "comments": ["made by a test"],
        "rows": [{"name": "a", "value": 1.5}, {"name": "b", "value": None}, {"name": "c", "value": None}],
    }

    write_data_table(dftable, tmp_path / "table.parquet", commentlines=["made by a test"])
    pltest.assert_frame_equal(pl.read_parquet(tmp_path / "table.parquet"), dftable)
    assert pl.read_parquet_metadata(tmp_path / "table.parquet")["comments"] == "made by a test"


def test_progress_on_the_standard_error_is_not_hidden_output() -> None:
    """Without --quiet, run_command sends the progress to the standard error, and a remote reader must keep it.

    output_is_hidden took each stream except the terminal for --quiet. A remote read then sent quiet=True to the server,
    and the server discarded the progress messages of the reader.
    """
    from artistools.misc.remote import output_is_hidden

    with contextlib.redirect_stdout(sys.__stderr__):
        assert not output_is_hidden()
    with contextlib.redirect_stdout(io.StringIO()):
        assert output_is_hidden()


def test_timestep_times() -> None:
    timestartarray = at.get_timestep_times(modelpath, loc="start")
    timedeltarray = at.get_timestep_times(modelpath, loc="delta")
    timemidarray = at.get_timestep_times(modelpath, loc="mid")
    assert len(timestartarray) == 100
    assert math.isclose(timemidarray[0], 250.421, abs_tol=1e-3)
    assert math.isclose(timemidarray[-1], 349.412, abs_tol=1e-3)

    assert all(
        tstart < tmid < (tstart + tdelta)
        for tstart, tdelta, tmid in zip(timestartarray, timedeltarray, timemidarray, strict=False)
    )


def test_get_inputparams() -> None:
    assert at.get_inputparams(modelpath) == {
        "pre_zseed": 1281360349,
        "ntstep": 100,
        "itstep": 99,
        "ftstep": 100,
        "tmin": 250.0,
        "tmax": 350.0,
    }


def test_readers_of_input_txt_accept_text_after_the_values(tmp_path: Path) -> None:
    """sn3d reads only the values that it needs from a line. The readers gave an error for text with no "#".

    sn3d also ignores the twelve lines after tmax. get_inputparams gave an error for text in the first four of them.
    """
    sourcefolder = at.get_path("testdata") / "test-classicmode_1d"
    inputlines = (sourcefolder / "input.txt").read_text(encoding="utf-8").splitlines()
    firstunusedline = inputlines.index("1.33  1.330000001")
    inputlines[firstunusedline : firstunusedline + 4] = ["unused"] * 4
    (tmp_path / "input.txt").write_text(
        "\n".join(line if "#" in line or not line.strip() else f"{line} text of 1 user" for line in inputlines),
        encoding="utf-8",
    )
    assert at.get_inputparams(tmp_path) == at.get_inputparams(sourcefolder)
    assert at.get_nprocs(tmp_path) == at.get_nprocs(sourcefolder)


def test_opacity_condition_labels_match_artis() -> None:
    """The codes must match trace_vpkt_direction() in vpkt.cc: -2 bound-free, -3 free-free, -4 electron scattering."""
    assert not at.misc.get_opacity_condition_label(0)
    assert at.misc.get_opacity_condition_label(-1) == "no-bb"
    assert at.misc.get_opacity_condition_label(-2) == "no-bf"
    assert at.misc.get_opacity_condition_label(-3) == "no-ff"
    assert at.misc.get_opacity_condition_label(-4) == "no-es"
    assert at.misc.get_opacity_condition_label(26) == "no-Fe"


def test_get_npts_model(tmp_path: Path) -> None:
    # The 3D test model has 10^3 = 1000 cells
    assert at.misc.get_npts_model(modelpath_3d) == 1000

    # Single-number format used by 1D models
    (tmp_path / "model.txt").write_text("20\n")
    assert at.misc.get_npts_model(tmp_path) == 20

    # Two-number format (Nx Ny): total cells = Nx * Ny
    two_num_dir = tmp_path / "twonum"
    two_num_dir.mkdir()
    (two_num_dir / "model.txt").write_text("10 10\n")
    assert at.misc.get_npts_model(two_num_dir) == 100


def test_get_nprocs(tmp_path: Path) -> None:
    """The 22nd line that holds a value gives nprocs. ARTIS skips comment and blank lines, and keeps them."""
    lines = ["# a comment of the user\n", "\n", *(["placeholder\n"] * 21), "4 #nprocs\n"]
    (tmp_path / "input.txt").write_text("".join(lines))
    assert at.get_nprocs(tmp_path) == 4
