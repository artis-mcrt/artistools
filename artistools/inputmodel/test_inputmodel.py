import argparse
import hashlib
import itertools
import json
import math
import multiprocessing
import os
import re
import shutil
import tarfile
import time
import typing as t
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest import mock

import matplotlib.axes as mplax
import numpy as np
import polars as pl
import polars.selectors as cs
import polars.testing as pltest
import pytest
from pytest_codspeed.plugin import BenchmarkFixture

import artistools as at
from artistools.constants import day_to_s
from artistools.inputmodel.core import CACHEVERSION
from artistools.inputmodel.core import CREATED_COMMENT_PREFIX
from artistools.inputmodel.core import get_standard_columns

pytestmark = pytest.mark.usefixtures("close_figures")


def get_empty_3d_model(
    ncoordgrid: int, vmax: float, t_model_init_days: float, includenico57: bool = False
) -> tuple[pl.LazyFrame, dict[str, t.Any]]:
    """Return a zero-density 3D model of ncoordgrid^3 cells, and its metadata, ready to be filled in."""
    xmax = vmax * t_model_init_days * day_to_s

    modelmeta: dict[str, t.Any] = {
        "dimensions": 3,
        "t_model_init_days": t_model_init_days,
        "vmax_cmps": vmax,
        "npts_model": ncoordgrid**3,
        "wid_init": 2 * xmax / ncoordgrid,
        "wid_init_x": 2 * xmax / ncoordgrid,
        "wid_init_y": 2 * xmax / ncoordgrid,
        "wid_init_z": 2 * xmax / ncoordgrid,
        "ncoordgrid": ncoordgrid,
        "ncoordgridx": ncoordgrid,
        "ncoordgridy": ncoordgrid,
        "ncoordgridz": ncoordgrid,
        "headercommentlines": [],
    }

    dfmodel = (
        pl
        .DataFrame(
            {"modelgridindex": range(ncoordgrid**3), "inputcellid": range(1, 1 + ncoordgrid**3)},
            schema={"modelgridindex": pl.Int32, "inputcellid": pl.Int32},
        )
        .lazy()
        .with_columns([
            pl.col("modelgridindex").mod(ncoordgrid).alias("n_x"),
            (pl.col("modelgridindex") // ncoordgrid).mod(ncoordgrid).alias("n_y"),
            (pl.col("modelgridindex") // (ncoordgrid**2)).mod(ncoordgrid).alias("n_z"),
        ])
        .with_columns([
            (-xmax + 2.0 * pl.col("n_x") * xmax / ncoordgrid).cast(pl.Float32).alias("pos_x_min"),
            (-xmax + 2.0 * pl.col("n_y") * xmax / ncoordgrid).cast(pl.Float32).alias("pos_y_min"),
            (-xmax + 2.0 * pl.col("n_z") * xmax / ncoordgrid).cast(pl.Float32).alias("pos_z_min"),
        ])
    )

    standardcols = get_standard_columns("cartesian3d", includenico57=includenico57)

    dfmodel = dfmodel.with_columns([
        pl.lit(0.0, dtype=pl.Float32).alias(colname)
        for colname in standardcols
        if colname not in dfmodel.collect_schema().names()
    ]).select([*standardcols, "modelgridindex"])

    return dfmodel, modelmeta


modelpath = at.get_path("testdata") / "testmodel"
modelpath_3d = at.get_path("testdata") / "testmodel_3d_10^3"
outputpath = at.get_path("testoutput")
testdatapath = at.get_path("testdata")
modelpath_classic_3d = testdatapath / "test-classicmode_3d"


def get_derived_modeldata(modelpath: Path, **kwargs: t.Any) -> tuple[pl.LazyFrame, dict[str, t.Any]]:
    """Return the model with the derived columns, e.g. the mass of each cell, and the metadata."""
    lzdfmodel, modelmeta = at.inputmodel.scan_modeldata(modelpath, **kwargs)
    return at.inputmodel.add_derived_cols_to_modeldata(lzdfmodel, modelmeta=modelmeta), modelmeta


def total_mass_g(model: pl.DataFrame | pl.LazyFrame, modelmeta: dict[str, t.Any]) -> float:
    derived = at.inputmodel.add_derived_cols_to_modeldata(model, modelmeta)
    return float(derived.select(pl.col("mass_g").sum()).collect().item())


def test_trajectory_archive_formats_give_the_same_table(
    tmp_path: Path, write_trajectory_archive: Callable[[Path, int, dict[str, str], str], Path]
) -> None:
    """A .tar.zst, a .tar.xz, and a .tar give the same table, and a .tar.zst comes before a .tar.xz."""
    members = {
        "energy_thermo.dat": "#count time/s Qdot\n     1  1.000000E+00  1.500000E+21\n",
        "nz-plane00001": "  1  1.000000E+00   1.0E-06   2.0E-12   0.0E+00   6.3E-06\n  2   2 -1.27404E+00  0.0  0.0\n",
    }
    tables = {
        suffix: at.inputmodel.rprocess_from_trajectory.read_trajectory_network_data(
            write_trajectory_archive(tmp_path / suffix.lstrip("."), 3, members, suffix)
        )[0]
        for suffix in (".tar", ".tar.zst", ".tar.xz")
    }
    pltest.assert_frame_equal(tables[".tar.zst"], tables[".tar.xz"])
    pltest.assert_frame_equal(tables[".tar"], tables[".tar.xz"])

    write_trajectory_archive(tmp_path / "both", 3, members, ".tar.xz")
    write_trajectory_archive(tmp_path / "both", 3, members, ".tar.zst")
    archivepath = at.inputmodel.rprocess_from_trajectory.get_trajectory_archive_path(tmp_path / "both", 3)
    assert archivepath is not None
    assert archivepath.name == "3.tar.zst"


def test_trajectory_qdotintegral_is_zero_before_one_second(
    tmp_path: Path, write_trajectory_archive: Callable[[Path, int, dict[str, str], str], Path]
) -> None:
    """A last timestep before one second gives a zero integral, because the integration starts at one second.

    The filter on the last timestep came before the check for a time of one second or more, thus the check
    failed with an incorrect message.
    """
    write_trajectory_archive(
        tmp_path,
        6,
        {
            "energy_thermo.dat": (
                "#count time/s Qdot\n"
                "     1  5.000000E-01  1.000000E+20\n"
                "     2  2.000000E+00  2.000000E+10\n"
                "     3  4.000000E+00  1.000000E+10\n"
            )
        },
        ".tar.xz",
    )
    qdotintegral = at.inputmodel.rprocess_from_trajectory.get_trajectory_qdotintegral
    assert qdotintegral(6, tmp_path, nts_max=1, t_model_s=4.0) == 0
    # Qdot * t / t_model is 1e10 at both timesteps, thus the trapezoid over two seconds gives 2e10
    assert qdotintegral(6, tmp_path, nts_max=3, t_model_s=4.0) == pytest.approx(2.0e10)

    # a corrupt Qdot value makes energy_thermo.dat corrupt, and the cache leaves out the table, thus the particle
    # has no network data for a reader of Qdot
    write_trajectory_archive(
        tmp_path / "corrupt",
        6,
        {
            "energy_thermo.dat": (
                "#count time/s Qdot\n"
                "     1  2.000000E+00  2.000000E+10\n"
                "     2  3.000000E+00  **********\n"
                "     3  4.000000E+00  1.000000E+10\n"
            )
        },
        ".tar.xz",
    )
    with pytest.raises(FileNotFoundError, match="no column Qdot"):
        qdotintegral(6, tmp_path / "corrupt", nts_max=3, t_model_s=4.0)

    # a missing timestep in the range of the integral stops the integral, because a trapezoid across the gap
    # would give a wrong energy with no sign of the problem
    write_trajectory_archive(
        tmp_path / "gap",
        6,
        {
            "energy_thermo.dat": (
                "#count time/s Qdot\n     1  2.000000E+00  2.000000E+10\n     3  4.000000E+00  1.000000E+10\n"
            )
        },
        ".tar.xz",
    )
    with pytest.raises(ValueError, match="no Qdot value at each timestep up to 3"):
        qdotintegral(6, tmp_path / "gap", nts_max=3, t_model_s=4.0)
    # the missing timestep is the last timestep of the integral, thus the timesteps before it are consecutive
    with pytest.raises(ValueError, match="no Qdot value at each timestep up to 2"):
        qdotintegral(6, tmp_path / "gap", nts_max=2, t_model_s=4.0)
    assert qdotintegral(6, tmp_path / "gap", nts_max=1, t_model_s=4.0) == pytest.approx(0.0)

    write_trajectory_archive(
        tmp_path / "negative",
        6,
        {
            "energy_thermo.dat": (
                "#count time/s Qdot\n     1  2.000000E+00  2.000000E+10\n     2  4.000000E+00  -1.000000E+10\n"
            )
        },
        ".tar.xz",
    )
    with pytest.raises(ValueError, match="particle 6 has a Qdot value that is negative"):
        qdotintegral(6, tmp_path / "negative", nts_max=2, t_model_s=4.0)

    # the last timestep has an abundance file and no row in energy_thermo.dat, thus the integral would stop early
    write_trajectory_archive(
        tmp_path / "short",
        6,
        {
            "energy_thermo.dat": (
                "#count time/s Qdot\n     1  2.000000E+00  2.000000E+10\n     2  3.000000E+00  2.000000E+10\n"
            ),
            "nz-plane00003": (
                "  3  4.000000E+00   1.0E-06   2.0E-12   0.0E+00   6.3E-06\n  2   2 -1.27404E+00  0.0  0.0\n"
            ),
        },
        ".tar.xz",
    )
    # the trajectory has no network data at that timestep, thus the particle is one with no network data
    with pytest.raises(FileNotFoundError, match="ends at timestep 2 before timestep 3"):
        qdotintegral(6, tmp_path / "short", nts_max=3, t_model_s=4.0)


def trajectory_step_count(traj_root: Path, _worker: int) -> int:
    """Return the number of rows that one process reads for a trajectory, after it builds the cache if necessary."""
    # a worker keeps the timesteps of the previous trial for the same archive, thus the test clears them
    at.inputmodel.rprocess_from_trajectory.collect_trajectory_timesteps.cache_clear()
    return at.inputmodel.rprocess_from_trajectory.get_trajectory_timesteps(traj_root, 114511).height


def test_trajectory_cache_write_is_atomic(tmp_path: Path) -> None:
    """Processes that build the cache of the same trajectory at the same time must all read a complete table.

    The write goes through a temporary file, thus a reader sees either no cache or a complete one. If a different
    process wrote a complete cache first, the function keeps that cache.
    """
    nworkers = 16
    traj_root = tmp_path / "trajectories"
    # a group that can write the trajectory root must be able to add a cache, thus the cache folder takes this mode
    traj_root.mkdir()
    traj_root.chmod(0o775)
    shutil.copy(testdatapath / "kilonova" / "trajectories" / "114511.tar.xz", traj_root)
    nrows = at.inputmodel.rprocess_from_trajectory.read_trajectory_network_data(traj_root / "114511.tar.xz")[0].height

    readrows = partial(trajectory_step_count, traj_root)
    # at.misc.parallel_map would give a thread pool on free-threaded builds, and only separate processes can race on
    # the filesystem. Spawn for the same reason parallel_map does: forking with polars/rayon threads live is unsafe.
    with ProcessPoolExecutor(max_workers=nworkers, mp_context=multiprocessing.get_context("spawn")) as executor:
        # start the workers before the trials, because then each trial tests the cache write and not the process start
        list(executor.map(time.sleep, [0.0] * nworkers))

        for _trial in range(20):
            shutil.rmtree(traj_root / "parquetcaches", ignore_errors=True)
            assert list(executor.map(readrows, range(nworkers), chunksize=1)) == [nrows] * nworkers

    assert (traj_root / "parquetcaches" / "114511.parquet").is_file()
    assert (traj_root / "parquetcaches").stat().st_mode & 0o777 == 0o775


def test_trajectory_cache_replaces_a_stale_cache_and_outlives_its_archive(tmp_path: Path) -> None:
    """The read rebuilds a cache from a different artistools version, and it uses a cache whose archive is absent.

    A user can delete the archives after artistools reads them one time, because the cache then holds all the data
    that artistools reads.
    """
    from artistools.inputmodel.rprocess_from_trajectory import scan_trajectory_network_data
    from artistools.inputmodel.rprocess_from_trajectory import TRAJECTORY_CACHEVERSION

    traj_root = tmp_path / "trajectories"
    traj_root.mkdir()
    with pytest.raises(FileNotFoundError, match="114511"):
        scan_trajectory_network_data(traj_root, 114511)

    archivepath = shutil.copy(testdatapath / "kilonova" / "trajectories" / "114511.tar.xz", traj_root)
    parquetpath = traj_root / "parquetcaches" / "114511.parquet"
    parquetpath.parent.mkdir()
    pl.DataFrame({"nstep": [1]}).write_parquet(
        parquetpath, metadata={"cacheversion": "0", "textsource_mtime": str(Path(archivepath).stat().st_mtime)}
    )

    dftrajectory = scan_trajectory_network_data(traj_root, 114511).collect()
    assert dftrajectory.height > 300
    pqmetadata = pl.read_parquet_metadata(parquetpath)
    assert pqmetadata["cacheversion"] == str(TRAJECTORY_CACHEVERSION)

    assert pqmetadata["textsource"] == "114511.tar.xz"

    # a copy with cp -p keeps the modification time, thus the size of the archive shows the change

    archivetime = Path(archivepath).stat().st_mtime
    shutil.copy(testdatapath / "kilonova" / "trajectories" / "109215.tar.xz", archivepath)
    os.utime(archivepath, (archivetime, archivetime))
    dfreplaced = scan_trajectory_network_data(traj_root, 114511).collect()
    assert dfreplaced.height != dftrajectory.height
    assert dfreplaced["abundancefile"].drop_nulls().to_list() == ["nz-plane00434"]

    Path(archivepath).unlink()
    pltest.assert_frame_equal(scan_trajectory_network_data(traj_root, 114511).collect(), dfreplaced)


def test_describeinputmodel(capsys: pytest.CaptureFixture[str]) -> None:
    at.inputmodel.describeinputmodel.main(argsraw=[], modelpath=[modelpath], isotopes=True)

    output = capsys.readouterr().out
    assert "Model contains 1 1D spherical shells" in output
    # the mass of the one cell, 1.416963e33 g, is 0.71240 Msun
    assert "M_tot_rho           0.71240 MSun" in output


@pytest.mark.benchmark
def test_describeinputmodel_3d(capsys: pytest.CaptureFixture[str]) -> None:
    at.inputmodel.describeinputmodel.main(argsraw=[], modelpath=modelpath_3d, isotopes=True)

    output = capsys.readouterr().out
    assert "Model contains 1000 grid cells (695 nonempty)" in output
    assert "M_tot_rho" in output


def test_scan_modeldata_1d() -> None:
    lzdfmodel, modelmeta = get_derived_modeldata(modelpath)
    assert math.isclose(modelmeta["t_model_init_days"], 0.00115740740741, rel_tol=0.0001)
    assert math.isclose(modelmeta["vmax_cmps"], 800000000.0)
    assert modelmeta["dimensions"] == 1
    assert modelmeta["npts_model"] == 1

    assert math.isclose(lzdfmodel.select(pl.col("mass_g").sum()).collect().item(), 1.416963e33, rel_tol=1e-05)


@pytest.mark.benchmark
def test_scan_modeldata_3d() -> None:
    lzdfmodel, modelmeta = get_derived_modeldata(modelpath_3d)
    assert math.isclose(modelmeta["vmax_cmps"], 2892020000.0)
    assert modelmeta["dimensions"] == 3
    assert modelmeta["npts_model"] == 1000
    assert modelmeta["ncoordgridx"] == 10

    assert math.isclose(lzdfmodel.select(pl.col("mass_g").sum()).collect().item(), 2.7861855e33, rel_tol=1e-05)


def test_get_spatial_scales() -> None:
    # the inner shell of this 1D model is 1259 km/s wide and the other 69 shells are 315 km/s wide
    smallest, largest, description = at.inputmodel.get_spatial_scales(testdatapath / "test-classicmode_1d")
    assert math.isclose(smallest, 314.84e5, rel_tol=1e-4)
    assert math.isclose(largest, 1259.375e5, rel_tol=1e-4)
    assert "the width of the narrowest shell, 315 km/s" in description
    # the grid has 10 cells on each axis from -vmax to vmax, thus the diagonal of a cell is sqrt(3) times its width
    smallest, largest, description = at.inputmodel.get_spatial_scales(modelpath_3d)
    assert math.isclose(smallest, 2 * 2892020000.0 / 10)
    assert math.isclose(largest, math.sqrt(3) * smallest)
    assert "the diagonal of a cell" in description


def test_get_spatial_scales_follows_the_working_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default model path "." gives the model of the current working folder.

    The cache held the relative path, thus the scales of the first folder stayed after a change of the working folder.
    """
    monkeypatch.chdir(testdatapath / "test-classicmode_1d")
    smallest_1d, _, _ = at.inputmodel.get_spatial_scales(Path())
    monkeypatch.chdir(modelpath_3d)
    smallest_3d, _, description_3d = at.inputmodel.get_spatial_scales(Path())

    assert math.isclose(smallest_1d, 314.84e5, rel_tol=1e-4)
    assert math.isclose(smallest_3d, 2 * 2892020000.0 / 10)
    assert "the diagonal of a cell" in description_3d


@pytest.mark.parametrize("cachecontents", [b"", b"not a parquet file", b"PAR1" + bytes(64)])
def test_scan_modeldata_replaces_unreadable_cache(tmp_path: Path, cachecontents: bytes) -> None:
    """A damaged parquet cache must be deleted and rebuilt, not raise from read_parquet_metadata."""
    shutil.copy(modelpath / "model.txt", tmp_path)
    cachefilepath = tmp_path / "model.txt.parquet.tmp"
    cachefilepath.write_bytes(cachecontents)

    lzdfmodel, modelmeta = at.scan_modeldata(modelpath=tmp_path)
    assert modelmeta["npts_model"] == 1

    # the rebuilt cache is written even though the text model is far under the 2 MiB threshold
    cachemetadata = pl.read_parquet_metadata(cachefilepath)
    assert cachemetadata["cacheversion"] == str(CACHEVERSION)
    assert cachemetadata["textsource_mtime"] == str((tmp_path / "model.txt").stat().st_mtime)
    pltest.assert_frame_equal(lzdfmodel.collect(), at.scan_modeldata(modelpath=tmp_path)[0].collect())


def test_scan_modeldata_rejects_cache_without_metadata(tmp_path: Path) -> None:
    """A readable parquet file that is missing the artistools metadata keys must not be trusted."""
    shutil.copy(modelpath / "model.txt", tmp_path)
    textfilepath = tmp_path / "model.txt"
    cachefilepath = tmp_path / "model.txt.parquet.tmp"
    # the version and the mtime match, thus the reader rejects the cache for the absent modelmeta_json alone
    at.misc.write_parquet_atomic(
        pl.DataFrame({"inputcellid": [1]}),
        cachefilepath,
        metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": str(textfilepath.stat().st_mtime)},
    )

    _, modelmeta = at.scan_modeldata(modelpath=tmp_path)
    assert modelmeta["npts_model"] == 1
    assert "modelmeta_json" in pl.read_parquet_metadata(cachefilepath)


def test_scan_modeldata_refreshes_stale_cache(tmp_path: Path) -> None:
    """A cache whose recorded text-source mtime no longer matches must be rewritten from the text source."""
    shutil.copy(modelpath / "model.txt", tmp_path)
    textfilepath = tmp_path / "model.txt"
    cachefilepath = tmp_path / "model.txt.parquet.tmp"
    lzdfmodel, modelmeta = at.scan_modeldata(modelpath=tmp_path)
    # the version matches, thus the reader rejects the cache for the stale mtime alone
    at.misc.write_parquet_atomic(
        lzdfmodel.collect(),
        cachefilepath,
        metadata={"cacheversion": str(CACHEVERSION), "textsource_mtime": "0", "modelmeta_json": json.dumps(modelmeta)},
    )

    assert at.scan_modeldata(modelpath=tmp_path)[1]["npts_model"] == 1
    assert pl.read_parquet_metadata(cachefilepath)["textsource_mtime"] == str(textfilepath.stat().st_mtime)


def read_hydrogen_and_density(modelfolder: Path) -> tuple[float, float]:
    """Return the hydrogen mass fraction and the density of the first cell of a model."""
    dfmodel = get_derived_modeldata(modelfolder, get_elemabundances=True)[0].collect()
    return float(dfmodel["X_H"].item(0)), float(dfmodel["rho"].item(0))


def test_model_and_abundance_caches_find_an_edit_within_the_time_tolerance(tmp_path: Path) -> None:
    """A new process reads the new values of model.txt and abundances.txt after an edit that adds 5 s to their times.

    The check of a cache compared only the time of the text source, with a tolerance of MTIME_TOLERANCE_S. Thus the
    cache gave the old density and the old mass fractions. A compression keeps the time and changes the size, thus
    the cache of model.txt stays in use for model.txt.zst.
    """
    from artistools.inputmodel.core import get_parquet_cache_path

    modelfolder = tmp_path / "model"
    modelfolder.mkdir()
    shutil.copy(modelpath / "model.txt", modelfolder)
    (modelfolder / "abundances.txt").write_text("1 0.2 0.8\n", encoding="utf-8")
    # a text file below 2 MiB gets a cache only if a cache file exists, thus the first read replaces these files
    for textfilename in ("model.txt", "abundances.txt"):
        get_parquet_cache_path(modelfolder / textfilename).write_bytes(b"")
    assert read_hydrogen_and_density(modelfolder) == pytest.approx((0.2, 10**-0.18), rel=1e-6)

    # each edit changes a physical value and the size of the file
    edits = {"model.txt": ("-0.18", "-0.5"), "abundances.txt": ("0.2 0.8", "0.775 0.225")}
    for textfilename, (oldtext, newtext) in edits.items():
        textfilepath = modelfolder / textfilename
        cachedmtime = textfilepath.stat().st_mtime
        textfilepath.write_text(textfilepath.read_text(encoding="utf-8").replace(oldtext, newtext), encoding="utf-8")
        os.utime(textfilepath, (cachedmtime + 5.0, cachedmtime + 5.0))

    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as executor:
        newvalues = executor.submit(read_hydrogen_and_density, modelfolder).result()
    assert newvalues == pytest.approx((0.775, 10**-0.5), rel=1e-6)

    # zstd keeps the time of the file, thus the copy of the same text uses the cache of model.txt
    modeltextpath = modelfolder / "model.txt"
    modelzstpath = modelfolder / "model.txt.zst"
    with modelzstpath.open("wb") as fzst:
        at.misc.write_zstd_lines(fzst, modeltextpath.read_text(encoding="utf-8").splitlines())
    os.utime(modelzstpath, ns=(modeltextpath.stat().st_atime_ns, modeltextpath.stat().st_mtime_ns))
    modeltextpath.unlink()
    modelcachepath = get_parquet_cache_path(modelzstpath)
    cacheidentity = at.misc.get_file_identity(modelcachepath)
    assert read_hydrogen_and_density(modelfolder) == pytest.approx((0.775, 10**-0.5), rel=1e-6)
    assert at.misc.get_file_identity(modelcachepath) == cacheidentity


def test_downscale_3dmodel(tmp_path: Path) -> None:
    lzdfmodel, modelmeta = get_derived_modeldata(modelpath_3d, get_elemabundances=True)
    modelpath_3d_small = at.inputmodel.downscale3dgrid.make_downscaled_3d_grid(
        modelpath_3d, outputgridsize=2, outputfolder=tmp_path
    )
    dfmodel = lzdfmodel.collect()
    lzdfmodel_small, modelmeta_small = get_derived_modeldata(modelpath_3d_small, get_elemabundances=True)
    dfmodel_small = lzdfmodel_small.collect()
    assert math.isclose(dfmodel["mass_g"].sum(), dfmodel_small["mass_g"].sum(), rel_tol=1e-5)
    assert math.isclose(modelmeta["vmax_cmps"], modelmeta_small["vmax_cmps"], rel_tol=1e-5)
    assert math.isclose(modelmeta["t_model_init_days"], modelmeta_small["t_model_init_days"], rel_tol=1e-5)

    abundcols = (x for x in dfmodel.columns if x.startswith("X_"))
    for abundcol in abundcols:
        assert math.isclose(
            (dfmodel[abundcol] * dfmodel["mass_g"]).sum(),
            (dfmodel_small[abundcol] * dfmodel_small["mass_g"]).sum(),
            rel_tol=1e-5,
        )


def decompress_file(zstdpath: Path) -> Path:
    """Replace a zstd file with its uncompressed copy, e.g. model.txt for model.txt.zst, and return its path."""
    uncompressedpath = zstdpath.with_suffix("")
    with at.zopen(zstdpath, encoding="utf-8") as fzst:
        uncompressedpath.write_text(fzst.read(), encoding="utf-8")
    zstdpath.unlink()
    return uncompressedpath


def verify_file_checksums(
    checksums_expected: dict[t.Any, t.Any], digest: str = "sha256", folder: Path | str = "."
) -> None:
    checksums_actual: dict[Path, str] = {}

    createdprefix = f"# {CREATED_COMMENT_PREFIX}"
    for filename, checksum_expected in checksums_expected.items():
        fullpath = Path(folder) / filename
        m = hashlib.new(digest)
        # the checksum uses the decompressed text, because two zstd libraries can make different bytes from one text
        with at.zopen(fullpath, encoding="utf-8") as f:
            for line in f:
                # the creation time is different in each run
                if not line.startswith(createdprefix):
                    m.update(line.encode())

        checksums_actual[fullpath] = m.hexdigest()
        strpassfail = "pass" if checksums_actual[fullpath] == checksum_expected else "FAILED"
        print(f"{filename}: {strpassfail} expected {checksum_expected} actual {checksums_actual[fullpath]}")

    for filename, checksum_expected in checksums_expected.items():
        fullpath = Path(folder) / filename
        assert checksums_actual[fullpath] == checksum_expected, (
            f"{folder}/{filename} checksum mismatch. Expecting {checksum_expected}"
            f" but calculated {checksums_actual[fullpath]}"
        )


def test_makeartismodelfrom_sph_particles(tmp_path: Path, trajectory_copy: Path) -> None:
    gridfolderpath = tmp_path / "kilonova"

    config: dict[str, dict[str, t.Any]] = {
        "maptogridargs": {"ncoordgrid": 16},
        "maptogrid_sums": {
            "ejectapartanalysis.dat": "e8694a679515c54c2b4867122122263a375d9ffa144a77310873ea053bb5a8b4",
            "grid.dat": "2e4ff3708d8e0703fb50513386ead4b5549116895d29bf927a37de6a84a7760c",
            "gridcontributions.txt.zst": "dbe2427f88f5f8a8490b3a6523a24ef30cdb1def0b0bd5a1e5b8e69e8b227891",
        },
        # the model and abundance files carry eight significant figures, and the vmax header nine, so
        # that a model round-trips through the Float32 of the reader.
        "makeartismodel_sums": {
            "gridcontributions.txt.zst": "b3de0a54d97c45421d204d6b24e0bfd6400a00a9810df9c520f52a52d235c734",
            "abundances.txt.zst": "e931d575bfbe2b442fad45a09d5f2acf68306f36e93966c3ac797200f52cf7bb",
            "model.txt.zst": "974244ad5b89999cf1a82c045ba220ed8aab3893cd3680d79964a0f07a0ef9d8",
        },
    }

    shutil.copytree(
        testdatapath / "kilonova", gridfolderpath, dirs_exist_ok=True, ignore=shutil.ignore_patterns("trajectories")
    )

    at.inputmodel.maptogrid.main(
        argsraw=[], inputpath=gridfolderpath, outputpath=gridfolderpath, force=True, **config["maptogridargs"]
    )

    verify_file_checksums(config["maptogrid_sums"], digest="sha256", folder=gridfolderpath)

    dfcontribs = {}
    for dimensions in (3, 2, 1, 0):
        outpath_kn = tmp_path / f"kilonova_{dimensions:d}d"
        outpath_kn.mkdir(exist_ok=True, parents=True)

        at.inputmodel.modelfromhydro.main(
            argsraw=[],
            gridfolderpath=gridfolderpath,
            trajectoryroot=trajectory_copy,
            outputpath=outpath_kn,
            dimensions=dimensions,
            timedays=0.1,
        )

        dfcontribs[dimensions] = at.inputmodel.rprocess_from_trajectory.get_gridparticlecontributions(outpath_kn)

        if dimensions == 3:
            verify_file_checksums(config["makeartismodel_sums"], digest="sha256", folder=outpath_kn)
            dfcontrib_source = at.inputmodel.rprocess_from_trajectory.get_gridparticlecontributions(gridfolderpath)

            pltest.assert_frame_equal(
                dfcontrib_source,
                dfcontribs[3].drop("frac_of_cellmass").rename({"frac_of_cellmass_includemissing": "frac_of_cellmass"}),
                rel_tol=1e-4,
                abs_tol=1e-4,
            )
        else:
            dfmodel3lz, _ = get_derived_modeldata(tmp_path / f"kilonova_{3:d}d")
            dfmodel3 = dfmodel3lz.collect()
            dfmodel_lowerdlz, _ = get_derived_modeldata(tmp_path / f"kilonova_{dimensions:d}d")
            dfmodel_lowerd = dfmodel_lowerdlz.collect()

            # check that the total mass is conserved
            assert math.isclose(dfmodel_lowerd["mass_g"].sum(), dfmodel3["mass_g"].sum(), rel_tol=5e-2)
            assert math.isclose(dfmodel_lowerd["tracercount"].sum(), dfmodel3["tracercount"].sum(), rel_tol=1e-1)

            # check that the total mass of each species and total internal energy are conserved
            for col in dfmodel3.columns:
                if col.startswith("X_") or col == "q":
                    lowerd_mass = dfmodel_lowerd.select(pl.col("mass_g").dot(pl.col(col))).item()
                    model3_mass = dfmodel3.select(pl.col("mass_g").dot(pl.col(col))).item()
                    assert math.isclose(lowerd_mass, model3_mass, rel_tol=5e-2)


def test_geometric_units_agree_with_one_solar_mass() -> None:
    """The geometric units of the hydrodynamic models have G = c = Msun = 1, thus the three units agree.

    The length unit was 1.478 km. G Msun / c^2 is 1.47663 km, thus each mapped model had 0.28 % too much mass. The time
    and the density units have four significant figures.
    """
    from artistools.constants import C_cm_per_s
    from artistools.constants import geometric_density_to_g_per_cm3
    from artistools.constants import geometric_length_to_km
    from artistools.constants import geometric_time_to_s
    from artistools.constants import km_to_cm
    from artistools.constants import Msun_to_g

    length_cm = geometric_length_to_km * km_to_cm
    assert length_cm == pytest.approx(C_cm_per_s * geometric_time_to_s, rel=2e-4)
    assert Msun_to_g / length_cm**3 == pytest.approx(geometric_density_to_g_per_cm3, rel=5e-4)


def test_downsampled_snapshot_keeps_the_total_mass() -> None:
    """A random sample of the SPH particles has the total mass of the snapshot.

    The sample kept the mass of each particle, thus -downsamplefactor N gave a model with approximately 1/N of the mass.
    """
    snapshotpath = testdatapath / "kilonova" / "ejectasnapshot.dat"
    dfsnapshot = at.inputmodel.modelfromhydro.read_ejectasnapshot(snapshotpath, usecols=None, downsamplefactor=None)
    dfsample = at.inputmodel.modelfromhydro.read_ejectasnapshot(
        snapshotpath, usecols=["id", "pmass"], downsamplefactor=3
    )
    assert dfsample.height == dfsnapshot.height // 3
    assert dfsample["pmass"].sum() == pytest.approx(dfsnapshot["pmass"].sum(), rel=1e-12)


def test_lower_corner_sample_makes_the_grid_of_an_older_version_again(tmp_path: Path, trajectory_copy: Path) -> None:
    """The option --sample_cell_lower_corner of maptogrid gives the grid files of the older version.

    The test of the SPH particles expected these checksums of the grid files before the kernel took the centre of each
    cell. A user can thus make a historical grid again from the same particles. The model is not the historical model,
    because the geometric length unit changed from 1.478 km to G Msun / c^2.
    """
    gridfolderpath = tmp_path / "kilonova"
    shutil.copytree(
        testdatapath / "kilonova", gridfolderpath, dirs_exist_ok=True, ignore=shutil.ignore_patterns("trajectories")
    )
    at.inputmodel.maptogrid.main(
        argsraw=[],
        inputpath=gridfolderpath,
        outputpath=gridfolderpath,
        ncoordgrid=16,
        sample_cell_lower_corner=True,
        force=True,
    )
    verify_file_checksums(
        {
            "grid.dat": "d7dbe63efe3544f5d6f77acc202e110e197b02dcfa953d8f2bf84b24d9b8e76d",
            "gridcontributions.txt.zst": "63e6331666c4928bdc6b7d0f59165e96d6555736243ea8998a779519052a425f",
        },
        digest="sha256",
        folder=gridfolderpath,
    )

    outpath = tmp_path / "kilonova_3d"
    outpath.mkdir()
    at.inputmodel.modelfromhydro.main(
        argsraw=[],
        gridfolderpath=gridfolderpath,
        trajectoryroot=trajectory_copy,
        outputpath=outpath,
        dimensions=3,
        timedays=0.1,
    )
    verify_file_checksums(
        {
            "gridcontributions.txt.zst": "f7ddda0c8789a642ad2399e2ae67acc15e2fac519bbddfcdaa65b93d32e3edeb",
            "abundances.txt.zst": "fb8b4f7c81e6b223ec9506d625cfc78cb778ad2056b8143078d7bfeb9451c1d2",
            "model.txt.zst": "ff37a8be4e3a52db20be2a5a56754f10a5a5a466e9082767d004c1d8d1984797",
        },
        digest="sha256",
        folder=outpath,
    )


@pytest.mark.benchmark
def test_makeartismodelfrom_fortrangriddat(tmp_path: Path) -> None:
    gridfolderpath = testdatapath / "kilonova"
    outpath_kn = tmp_path / "kilonova_fromfortrangriddat"
    # CodSpeed runs the body of a benchmark more than once in the same tmp_path, thus the command overwrites its files
    at.inputmodel.modelfromhydro.main(
        argsraw=[], gridfolderpath=gridfolderpath, outputpath=outpath_kn, dimensions=3, timedays=0.1, force=True
    )

    # grid.dat gives 8 cells, and the command expands the grid to the time of the snapshot
    _, modelmeta = at.inputmodel.scan_modeldata(outpath_kn, printwarningsonly=True)
    assert modelmeta["dimensions"] == 3
    assert modelmeta["npts_model"] == 8
    assert np.isclose(modelmeta["t_model_init_days"], 0.1)
    # grid.dat names the electron fraction cellYe, and the command writes Ye.txt only for a column Ye
    assert (outpath_kn / "Ye.txt").is_file()


def test_makeartismodel_from_a_map_with_no_contributions_deletes_an_old_gridcontributions(tmp_path: Path) -> None:
    """A map with no gridcontributions.txt gives a model that has no such file.

    The old file gave the particles of the cells of an earlier model, thus it stayed beside a new model.txt.
    """
    gridfolder = tmp_path / "map"
    gridfolder.mkdir()
    for filename in ("grid.dat", "sfho_info.dat494", "tmerger.txt"):
        shutil.copy(testdatapath / "kilonova" / filename, gridfolder / filename)
    outputfolder = tmp_path / "model"
    outputfolder.mkdir()
    (outputfolder / "gridcontributions.txt").write_text("particleid cellindex frac_of_cellmass\n1 1 1.0\n")

    at.inputmodel.modelfromhydro.main(
        argsraw=[], gridfolderpath=gridfolder, outputpath=outputfolder, dimensions=3, timedays=0.1, force=True
    )

    assert (outputfolder / "model.txt.zst").is_file()
    assert not list(outputfolder.glob("gridcontributions.txt*"))


def test_make1dmodelfromcone(tmp_path: Path) -> None:
    at.inputmodel.slice1dfromconein3dmodel.main(
        argsraw=[],
        modelpath=[modelpath_3d],
        outputpath=tmp_path,
        axis="-z",
        coneshellspacingexponent=2.0,
        nshells=4,
        coneangle=60,
    )

    dfmodel, modelmeta = at.inputmodel.scan_modeldata(tmp_path / "model_1d.txt", printwarningsonly=True)
    assert modelmeta["dimensions"] == 1
    assert 1 <= modelmeta["npts_model"] <= 4
    assert dfmodel.select(pl.col("logrho").max()).collect().item() > -90.0
    assert (tmp_path / "abundances_1d.txt.zst").is_file()


def test_make1dmodelfromcone_takes_one_model_path(tmp_path: Path) -> None:
    """The command ignored each model path after the first one."""
    with pytest.raises(SystemExit):
        at.inputmodel.slice1dfromconein3dmodel.main(argsraw=[str(modelpath_3d), str(tmp_path), "-o", str(tmp_path)])


@pytest.mark.parametrize("makefromcone", [True, False])
def test_make1dmodelfromcone_takes_an_element_symbol_of_three_letters(tmp_path: Path, makefromcone: bool) -> None:
    """The length of the column name selected the elements, thus X_Uut stayed with the nuclides."""
    lzdfmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1e9, t_model_init_days=1.0)
    dfmodel = lzdfmodel.collect().with_columns(rho=pl.lit(1e-10), X_Fegroup=pl.lit(0.5))
    at.inputmodel.save_modeldata(
        dfmodel,
        outpath=tmp_path / "model",
        modelmeta=modelmeta,
        dfelabundances=dfmodel.select("inputcellid", X_Fe=pl.lit(0.75), X_Uut=pl.lit(0.25)),
    )
    at.inputmodel.slice1dfromconein3dmodel.main(
        argsraw=[],
        modelpath=tmp_path / "model",
        outputpath=tmp_path,
        nshells=2,
        coneangle=120,
        makefromcone=makefromcone,
    )
    dfabundances = at.inputmodel.core.scan_abundance_file(tmp_path / "abundances_1d.txt.zst").collect()
    assert dfabundances["X_Uut"].to_list() == pytest.approx([0.25, 0.25])
    dfmodel1d = at.inputmodel.scan_modeldata(tmp_path / "model_1d.txt")[0].collect()
    assert dfmodel1d["X_Fegroup"].to_list() == pytest.approx([0.5, 0.5])


def test_make1dmodelfromcone_of_a_version_2_model_gives_the_mass_fractions_of_version_1(tmp_path: Path) -> None:
    """A version 2 model holds each X_<el>_otherstable beside an element column that already includes it.

    The sum of the normalisation counted the otherstable columns twice, thus each mass fraction was too low.
    """
    version2folder = tmp_path / "version2"
    at.inputmodel.makeartismodel.main(argsraw=[], modelpath=[modelpath_3d], format_version=2, outputfile=version2folder)
    massfractions = []
    for sourcefolder in (modelpath_3d, version2folder):
        conefolder = tmp_path / f"cone_{sourcefolder.name}"
        conefolder.mkdir()
        at.inputmodel.slice1dfromconein3dmodel.main(
            argsraw=[],
            modelpath=[sourcefolder],
            outputpath=conefolder,
            axis="-z",
            coneshellspacingexponent=2.0,
            nshells=4,
            coneangle=60,
        )
        dfmodel, _ = at.inputmodel.scan_modeldata(conefolder / "model_1d.txt", printwarningsonly=True)
        with at.zopen(conefolder / "abundances_1d.txt.zst") as abundfile:
            elementfractions = np.loadtxt(abundfile)[:, 1:]
        massfractions.append((dfmodel.select(cs.starts_with("X_")).collect(), elementfractions))

    (nuclides_v1, elements_v1), (nuclides_v2, elements_v2) = massfractions
    assert nuclides_v1.columns == nuclides_v2.columns
    for colname in nuclides_v1.columns:
        assert np.allclose(nuclides_v2[colname], nuclides_v1[colname], rtol=1e-6, atol=0.0), colname
    assert np.allclose(elements_v2, elements_v1, rtol=1e-6, atol=0.0)
    assert np.allclose(elements_v2.sum(axis=1), 1.0, rtol=1e-6, atol=0.0)


def test_empty_shell_warning_goes_to_the_standard_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """--quiet hides the standard output alone, thus the warning for an empty shell takes the standard error.

    The command removes the empty shell and every shell outside it. A run with --quiet gave the new
    model and no warning, because the warning went to the standard output that --quiet hides.
    """
    dfmodel, modelmeta = get_derived_modeldata(modelpath_3d)
    dfmodel = dfmodel.collect()
    vmax = dfmodel["vel_r_mid"].max()
    assert isinstance(vmax, float)

    # empty the outer part of the model, thus every cell of an outer shell has a density of zero
    dfmodel = dfmodel.with_columns(
        pl.when(pl.col("vel_r_mid") > 0.4 * vmax).then(pl.lit(0.0)).otherwise(pl.col("rho")).alias("rho")
    )
    at.inputmodel.save_modeldata(dfmodel=dfmodel, outpath=tmp_path, modelmeta=modelmeta)
    shutil.copy(modelpath_3d / "abundances.txt.xz", tmp_path / "abundances.txt.xz")

    outputpath_cone = tmp_path / "out"
    outputpath_cone.mkdir()
    at.inputmodel.slice1dfromconein3dmodel.main(
        argsraw=[],
        modelpath=[tmp_path],
        outputpath=outputpath_cone,
        axis="-z",
        coneshellspacingexponent=2.0,
        nshells=4,
        coneangle=60,
    )

    captured = capsys.readouterr()
    assert "warning: Shell" in captured.err
    assert "warning: Shell" not in captured.out
    logtext = "".join(logfile.read_text(encoding="utf-8") for logfile in outputpath_cone.rglob("make1dmodellog.txt"))
    assert "warning: Shell" in logtext, "the log file must keep the warning"


def test_makemodel_energyfiles(tmp_path: Path) -> None:
    at.inputmodel.makeartismodel.main(argsraw=[], modelpath=modelpath, makeenergyinputfiles=True, outputpath=tmp_path)

    assert (tmp_path / "energydistribution.txt").is_file()
    assert (tmp_path / "energyrate.txt").is_file()


def test_makemodel_dimensionreduce_writes_the_gridcontributions(tmp_path: Path) -> None:
    """-dimensionreduce writes the particle contributions of the reduced grid as makeartismodelfromparticlegridmap does.

    The command discarded the remapped contributions, thus the reduced model folder held no gridcontributions.txt.
    """
    modelfolder = tmp_path / "model3d"
    modelfolder.mkdir()
    for filename in ("model.txt.xz", "abundances.txt.xz"):
        shutil.copy(modelpath_3d / filename, modelfolder)
    dfmodel = at.inputmodel.scan_modeldata(modelfolder, printwarningsonly=True)[0].collect()
    nonemptyids = dfmodel.filter(pl.col("rho") > 0)["inputcellid"].to_list()
    (modelfolder / "gridcontributions.txt").write_text(
        "particleid cellindex frac_of_cellmass\n" + "".join(f"7 {cellid} 1.0\n" for cellid in nonemptyids),
        encoding="utf-8",
    )

    outfolder = tmp_path / "out"
    at.inputmodel.makeartismodel.main(argsraw=[], modelpath=[modelfolder], dimensionreduce=1, outputpath=outfolder)

    reducedfolder = outfolder / "model3d_dimreduce_1d"
    dfcontribs = at.inputmodel.rprocess_from_trajectory.get_gridparticlecontributions(reducedfolder)
    _, modelmeta = at.inputmodel.scan_modeldata(reducedfolder, printwarningsonly=True)
    assert set(dfcontribs["particleid"].to_list()) == {7}
    assert dfcontribs["cellindex"].max() <= modelmeta["npts_model"]


def test_makemodel_dimensionreduce_subcells_divide_the_cells(tmp_path: Path) -> None:
    """--subcells-per-axis 2 gives each quarter of a 3D cell to the 2D cell that holds it, in each output file.

    Each particle has the number of its 3D cell, thus the particles of a 2D cell name the 3D cells that it holds.
    In each z layer of a 4^3 grid, an inner cell gives 3/4 of its mass to ring 0 and 1/4 to ring 1. An edge cell
    gives all its mass to ring 1. A corner cell gives 1/4 to ring 1, and the other 3/4 is outside the 2D grid.
    """
    dfmodel, modelmeta = get_empty_3d_model(4, 1e9, 1.0, includenico57=True)
    dfmodel = dfmodel.with_columns(rho=pl.col("inputcellid").cast(pl.Float32), tracercount=pl.lit(4))
    abundances = dfmodel.select("inputcellid").with_columns(
        X_Fe=1.0 - pl.col("inputcellid") / 100, X_Ni=pl.col("inputcellid") / 100
    )
    modelfolder = tmp_path / "model3d"
    modelfolder.mkdir()
    at.inputmodel.save_modeldata(dfmodel, outpath=modelfolder, modelmeta=modelmeta)
    at.inputmodel.save_initelemabundances(abundances, outpath=modelfolder)
    (modelfolder / "gridcontributions.txt").write_text(
        "particleid cellindex frac_of_cellmass\n" + "".join(f"{cellid} {cellid} 1.0\n" for cellid in range(1, 65)),
        encoding="utf-8",
    )

    at.inputmodel.makeartismodel.main(
        argsraw=[
            "-modelpath",
            str(modelfolder),
            "-dimensionreduce",
            "2",
            "--subcells-per-axis",
            "2",
            "--format-version",
            "1",
            "-o",
            str(tmp_path / "out"),
        ]
    )

    massfractions: dict[int, dict[int, float]] = {outcellid: {} for outcellid in range(1, 9)}
    for n_x, n_y, n_z in itertools.product(range(4), repeat=3):
        cellid = 1 + n_x + 4 * n_y + 16 * n_z
        ring0cellid = 1 + 2 * n_z
        match (n_x in {0, 3}) + (n_y in {0, 3}):
            case 0:
                massfractions[ring0cellid][cellid] = 0.75
                massfractions[ring0cellid + 1][cellid] = 0.25
            case 1:
                massfractions[ring0cellid + 1][cellid] = 1.0
            case _:
                massfractions[ring0cellid + 1][cellid] = 0.25
    # rho is the number of the 3D cell, and each 3D cell has the same volume
    cellmasses = {
        outcellid: sum(cellid * fraction for cellid, fraction in fractions.items())
        for outcellid, fractions in massfractions.items()
    }

    outfolder = tmp_path / "out" / "model3d_dimreduce_2d"
    dfcontribs = at.inputmodel.rprocess_from_trajectory.get_gridparticlecontributions(outfolder)
    dfparticles = dfcontribs.group_by("cellindex").agg(pl.col("particleid"))
    particleids = dict(zip(dfparticles["cellindex"], dfparticles["particleid"].to_list(), strict=True))
    assert {outcellid: set(cellids) for outcellid, cellids in particleids.items()} == {
        outcellid: set(fractions) for outcellid, fractions in massfractions.items()
    }
    np.testing.assert_allclose(
        dfcontribs["frac_of_cellmass"],
        [
            cellid * massfractions[outcellid][cellid] / cellmasses[outcellid]
            for outcellid, cellid in zip(dfcontribs["cellindex"], dfcontribs["particleid"], strict=True)
        ],
        rtol=1e-5,
        atol=0,
    )

    lzdfmodel_out, modelmeta_out = get_derived_modeldata(outfolder)
    dfmodel_out = lzdfmodel_out.sort("inputcellid").collect()
    np.testing.assert_allclose(
        dfmodel_out["mass_g"],
        [cellmass * modelmeta["wid_init"] ** 3 for cellmass in cellmasses.values()],
        rtol=1e-5,
        atol=0,
    )
    assert dfmodel_out["tracercount"].to_list() == [4 * 3, 4 * 8 + 4 + 4] * 4
    assert any("2 x 2 sub-cells" in line for line in modelmeta_out["headercommentlines"])
    dfabundances_out = at.inputmodel.scan_initelemabundances(outfolder).sort("inputcellid").collect()
    np.testing.assert_allclose(
        dfabundances_out["X_Ni"],
        [
            sum(cellid**2 * fraction for cellid, fraction in massfractions[outcellid].items())
            / (100 * cellmasses[outcellid])
            for outcellid in massfractions
        ],
        rtol=1e-5,
        atol=0,
    )


@pytest.mark.parametrize(("sliceaxis", "radialaxis"), [("x", "+y"), ("x", "-y"), ("y", "+x"), ("z", "-x")])
def test_make_cylindrical_slice_preserves_selected_cells(sliceaxis: str, radialaxis: str) -> None:
    from artistools.inputmodel.makeartismodel import make_cylindrical_slice

    dfmodel, modelmeta = get_empty_3d_model(4, 1e9, 1.0, includenico57=True)
    dfmodel = dfmodel.with_columns(
        rho=pl.col("inputcellid").cast(pl.Float32), X_Ni57=pl.col("inputcellid").cast(pl.Float32) / 100
    )
    abundances = dfmodel.select("inputcellid").with_columns(X_Ni=pl.col("inputcellid") / 100)
    contributions = dfmodel.select(
        particleid=pl.col("inputcellid"), cellindex=pl.col("inputcellid"), frac_of_cellmass=pl.lit(0.75)
    ).collect()
    result, resultabundances, resultcontributions, metadata = make_cylindrical_slice(
        dfmodel, modelmeta, abundances, contributions, sliceaxis, radialaxis
    )

    verticalaxis = next(axis for axis in "xyz" if axis not in {sliceaxis, radialaxis[1]})
    radialindices = [2, 3] if radialaxis[0] == "+" else [1, 0]
    sourceids = []
    for verticalindex in range(4):
        for radialindex in radialindices:
            indices = {sliceaxis: 2, radialaxis[1]: radialindex, verticalaxis: verticalindex}
            sourceids.append(1 + indices["x"] + 4 * indices["y"] + 16 * indices["z"])

    np.testing.assert_allclose(result["rho"], sourceids)
    np.testing.assert_allclose(result["X_Ni57"], np.array(sourceids) / 100, rtol=1e-6)
    np.testing.assert_allclose(resultabundances["X_Ni"], np.array(sourceids) / 100, rtol=1e-6)
    assert resultcontributions is not None
    assert resultcontributions["particleid"].to_list() == sourceids
    assert resultcontributions["cellindex"].to_list() == list(range(1, 9))
    np.testing.assert_allclose(resultcontributions["frac_of_cellmass"], 0.75)
    assert metadata["coordinates"] == "cylindrical2d"
    assert (metadata["ncoordgridrcyl"], metadata["ncoordgridz"]) == (2, 4)


@pytest.mark.parametrize("outputformat", [1, 2])
def test_makemodel_cylindrical_slice_command(tmp_path: Path, outputformat: int) -> None:
    dfmodel, modelmeta = get_empty_3d_model(4, 1e9, 1.0, includenico57=True)
    dfmodel = dfmodel.with_columns(
        rho=pl.col("inputcellid").cast(pl.Float32),
        X_Ni57=pl.lit(0.1),
        slice_test_property=pl.col("inputcellid").cast(pl.Float32) / 100,
    )
    abundances = dfmodel.select("inputcellid").with_columns(X_Ni=pl.lit(0.2))
    modelfolder = tmp_path / "model3d"
    modelfolder.mkdir()
    at.inputmodel.save_modeldata(dfmodel, outpath=modelfolder, modelmeta=modelmeta, extracols=["slice_test_property"])
    at.inputmodel.save_initelemabundances(abundances, outpath=modelfolder)
    (modelfolder / "gridcontributions.txt").write_text(
        "particleid cellindex frac_of_cellmass\n" + "".join(f"{cellid} {cellid} 1.0\n" for cellid in range(1, 65)),
        encoding="utf-8",
    )

    at.inputmodel.makeartismodel.main(
        argsraw=[
            "-modelpath",
            str(modelfolder),
            "-dimensionreduce",
            "2",
            "--make2dmodelfromsliceaxis",
            "x",
            "--modelrcoordaxis2d=+y",
            "--format-version",
            str(outputformat),
            "-o",
            str(tmp_path / "out"),
        ]
    )
    outfolder = tmp_path / "out" / "model3d_dimreduce_2d"
    result, metadata = at.inputmodel.scan_modeldata(outfolder)
    result = result.collect()
    expectedids = [1 + 2 + 4 * y + 16 * z for z in range(4) for y in (2, 3)]
    np.testing.assert_allclose(result["rho"], expectedids)
    np.testing.assert_allclose(result["X_Ni57"], 0.1, rtol=1e-6)
    np.testing.assert_allclose(result["slice_test_property"], np.array(expectedids) / 100, rtol=1e-6)
    resultabundances = at.inputmodel.scan_initelemabundances(outfolder).collect()
    np.testing.assert_allclose(resultabundances["X_Ni"], 0.2, rtol=1e-6)
    resultcontributions = at.inputmodel.rprocess_from_trajectory.get_gridparticlecontributions(outfolder)
    assert resultcontributions["particleid"].to_list() == expectedids
    assert resultcontributions["cellindex"].to_list() == list(range(outputformat == 1, 8 + (outputformat == 1)))
    assert metadata["coordinates"] == "cylindrical2d"


def test_makemodel_cylindrical_slice_requires_both_different_axes() -> None:
    for args in (
        ["--dimensionreduce", "2", "--make2dmodelfromsliceaxis", "x"],
        ["--dimensionreduce", "2", "--modelrcoordaxis2d=+y"],
        ["--dimensionreduce", "1", "--make2dmodelfromsliceaxis", "x", "--modelrcoordaxis2d=+y"],
        ["--dimensionreduce", "2", "--make2dmodelfromsliceaxis", "x", "--modelrcoordaxis2d=+x"],
    ):
        with pytest.raises(SystemExit):
            at.inputmodel.makeartismodel.main(argsraw=args)


def test_make_cylindrical_slice_checks_the_grid_and_abundances() -> None:
    from artistools.inputmodel.makeartismodel import make_cylindrical_slice

    dfmodel, modelmeta = get_empty_3d_model(4, 1e9, 1.0)
    abundances = dfmodel.select("inputcellid").with_columns(X_Ni=pl.lit(0.1))
    _, _, contributions, _ = make_cylindrical_slice(dfmodel, modelmeta, abundances, None, "x", "+y")
    assert contributions is None

    duplicatedabundances = pl.concat((
        abundances.filter(pl.col("inputcellid") != 11),
        abundances.filter(pl.col("inputcellid") == 15),
    ))
    with pytest.raises(ValueError, match="one row for each cell"):
        make_cylindrical_slice(dfmodel, modelmeta, duplicatedabundances, None, "x", "+y")

    # sn3d ignores a row after the last cell
    _, sliceabundances, _, _ = make_cylindrical_slice(
        dfmodel, modelmeta, pl.concat((abundances, abundances.filter(pl.col("inputcellid") == 11))), None, "x", "+y"
    )
    assert sliceabundances["X_Ni"].to_list() == pytest.approx([0.1] * 8)

    oddmodel, oddmeta = get_empty_3d_model(3, 1e9, 1.0)
    with pytest.raises(ValueError, match="even number of cells"):
        make_cylindrical_slice(oddmodel, oddmeta, abundances, None, "x", "+y")


def test_opacity_by_ye_file(tmp_path: Path) -> None:
    griddata = pl.DataFrame({
        "Ye": [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.5],
        "rho": [0.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0],
        "inputcellid": range(1, 9),
    })
    at.inputmodel.opacityinputfile.opacity_by_ye(tmp_path, griddata=griddata)

    # Table 1 of Tanaka et al. (2020), and zero for the empty cell
    opacities = np.loadtxt(tmp_path / "opacity.txt", skiprows=1)[:, 1]
    assert np.allclose(opacities, [0.0, 19.5, 32.2, 22.3, 5.6, 5.36, 3.3, 0.96])


def test_opacity_by_integer_ye(tmp_path: Path) -> None:
    griddata = pl.DataFrame({"Ye": [0, 1], "rho": [1.0, 1.0], "inputcellid": [1, 2]})
    at.inputmodel.opacityinputfile.opacity_by_ye(tmp_path, griddata=griddata)
    assert np.allclose(np.loadtxt(tmp_path / "opacity.txt", skiprows=1)[:, 1], [19.5, 0.96])


def test_get_elemabund_from_nucabund() -> None:
    dfnucabund = pl.DataFrame({
        "Z": [26, 26, 28, 28, 1, 1],  # Fe, Fe, Ni, Ni, H, H
        "N": [30, 32, 30, 32, 0, 1],  # Corresponds to A = 56, 58, 58, 60, 1, 2
        "massfrac": [0.1, 0.2, 0.3, 0.4, 0.05, 0.05],
    })

    expected_abunds = {"X_H": 0.05 + 0.05, "X_Fe": 0.1 + 0.2, "X_Ni": 0.3 + 0.4}

    # Determine the maximum Z in the input to generate all element symbols up to it
    max_z = dfnucabund["Z"].max()
    assert isinstance(max_z, int)

    # Populate expected_abunds with all elements up to max_Z, defaulting to 0.0
    all_expected_abunds = {}
    for z_val in range(1, int(max_z) + 1):
        el_sym = at.get_elsymbol(z_val)
        all_expected_abunds[f"X_{el_sym}"] = expected_abunds.get(f"X_{el_sym}", 0.0)

    result_abunds = at.inputmodel.rprocess_from_trajectory.get_elemabund_from_nucabund(dfnucabund)

    assert result_abunds == all_expected_abunds


def test_trajectory_archive_joins_the_timestep_tables_and_the_named_abundance_file(
    tmp_path: Path, write_trajectory_archive: Callable[[Path, int, dict[str, str], str], Path]
) -> None:
    """A row holds energy_thermo.dat and heating.dat for its timestep, and a named abundance file is a row of its own.

    The named file tday_nz-plane has the timestep number of nz-plane00002 in its header, but its time differs. A
    full join on the timestep must keep both rows, and the duplicate time column of heating.dat must not replace
    the time of energy_thermo.dat.
    """
    nuclidelines = "  0   1 -1.11798E+01  0.00000E+00  0.00000E+00\n  2   2 -1.27404E+00  2.05770E+01  0.00000E+00\n"
    archivepath = write_trajectory_archive(
        tmp_path,
        7,
        {
            "energy_thermo.dat": (
                "#count       time/s            T9     rho(g/cc)            Ye          Qdot\n"
                "     1  1.000000E+00  1.000000E+01  2.000000E+07  4.600000E-01  1.500000E+21\n"
                "     2  9.000000E+04  1.000000E-06  2.000000E-12  4.600000E-01  2.000000E+10\n"
            ),
            # a restart of the network writes the header again and writes timestep 2 again, and it adds a timestep
            # that energy_thermo.dat does not have
            "heating.dat": (
                "#count       time/s            T9     rho(g/cc)         hbeta          htot\n"
                "     1  1.000000E+00  1.000000E+01  2.000000E+07  1.842623-281  3.000000E+14\n"
                "     2  9.000000E+04  1.000000E-06  2.000000E-12  1.000000E+00  1.000000E+00\n"
                "#count       time/s            T9     rho(g/cc)         hbeta          htot\n"
                "     2  9.000000E+04  1.000000E-06  2.000000E-12  4.000000E+09  5.000000E+09\n"
                "     3  1.000000E+05  1.000000E-06  2.000000E-12  6.000000E+09  7.000000E+09\n"
            ),
            "nz-plane00002": "  2  9.000000E+04   1.0E-06   2.0E-12   0.0E+00   6.3E-06\n" + nuclidelines,
            "tday_nz-plane": "  2  8.640000E+04   1.0E-06   2.0E-12   0.0E+00   6.3E-06\n" + nuclidelines,
            "._nz-plane00002": "resource fork\n",
        },
        ".tar.xz",
    )

    dftrajectory, leftoutfiles = at.inputmodel.rprocess_from_trajectory.read_trajectory_network_data(archivepath)

    assert leftoutfiles == []
    assert dftrajectory["nstep"].to_list() == [1, 2, 3, None]
    assert dftrajectory["abundancefile"].to_list() == [None, "nz-plane00002", None, "tday_nz-plane"]
    # timestep 3 takes its time from heating.dat, because energy_thermo.dat does not have timestep 3
    # the named file has no timestep, and its time comes from its header
    assert dftrajectory["time_s"].to_list() == [1.0, 9.0e4, 1.0e5, 8.64e4]
    assert dftrajectory["abundancetime_s"].to_list() == [None, 9.0e4, None, 8.64e4]
    # the Fortran exponent of hbeta has no "e", and the later row of timestep 2 replaces the earlier row
    assert dftrajectory["hbeta"].to_list()[:3] == pytest.approx([1.842623e-281, 4.0e9, 6.0e9])
    assert dftrajectory["Qdot"].to_list() == [pytest.approx(1.5e21), pytest.approx(2.0e10), None, None]
    # a timestep with no abundance file has null lists, and a file with no nuclide lines has empty lists
    assert dftrajectory["N"].to_list() == [None, [0, 2], None, [0, 2]]

    # a reader of heating.dat gets the rows of that file, and a reader of energy_thermo.dat gets its rows
    dfheating = at.inputmodel.rprocess_from_trajectory.get_network_timesteps_table(tmp_path, 7, ("hbeta",))
    assert dfheating["nstep"].to_list() == [1, 2, 3]
    dfthermo = at.inputmodel.rprocess_from_trajectory.get_network_timesteps_table(tmp_path, 7, ("Qdot",))
    assert dfthermo["nstep"].to_list() == [1, 2]
    # the search for the closest timestep sees timestep 2 alone, because the other timesteps have no abundance file
    assert at.inputmodel.rprocess_from_trajectory.get_traj_network_timesteps(tmp_path, 7)["nstep"].to_list() == [2]
    assert at.inputmodel.rprocess_from_trajectory.get_closest_network_timesteps(tmp_path, 7, [1.0, 1.0e5]) == [2, 2]
    with pytest.raises(FileNotFoundError, match="no column halpha"):
        at.inputmodel.rprocess_from_trajectory.get_network_timesteps_table(tmp_path, 7, ("halpha",))

    dfnucabund, timesecs = at.inputmodel.rprocess_from_trajectory.get_trajectory_timestepfiles_nuc_abund(
        tmp_path, 7, ["tday_nz-plane", "nz-plane00002"]
    )
    assert timesecs == [8.64e4, 9.0e4]
    assert dfnucabund["fileindex"].to_list() == [0, 0, 1, 1]
    assert dfnucabund["massfrac"].to_list() == pytest.approx([10**-11.1798, 4 * 10**-1.27404] * 2)

    with pytest.raises(FileNotFoundError, match="nz-plane00003"):
        at.inputmodel.rprocess_from_trajectory.get_trajectory_timestepfiles_nuc_abund(tmp_path, 7, ["nz-plane00003"])


def test_trajectory_archive_leaves_out_a_corrupt_timestep_table(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    write_trajectory_archive: Callable[[Path, int, dict[str, str], str], Path],
) -> None:
    """A corrupt time in heating.dat must not stop a read of the abundance files, which do not need that table."""
    nuclidelines = "  0   1 -1.11798E+01  0.00000E+00  0.00000E+00\n"
    write_trajectory_archive(
        tmp_path,
        5,
        {
            # the last line of energy_thermo.dat is incomplete, as a network run that stopped during a write leaves
            # it. The cut is in the Qdot column, which a reader uses
            "energy_thermo.dat": (
                "#count time/s Qdot Ye\n     1  1.000000E+00  1.500000E+21  **********\n     2  2.000000E+00\n"
            ),
            "heating.dat": "#count time/s hbeta\n     1  corrupt  2.000000E+09\n",
            "nz-plane00001": "  1  1.000000E+00   1.0E-06   2.0E-12   0.0E+00   6.3E-06\n" + nuclidelines,
        },
        ".tar.xz",
    )
    _, timesecs = at.inputmodel.rprocess_from_trajectory.get_trajectory_timestepfiles_nuc_abund(
        tmp_path, 5, ["nz-plane00001"]
    )
    assert timesecs == [1.0]
    warnings = capsys.readouterr().err
    assert "heating.dat in 5.tar.xz" in warnings
    assert "The last line of energy_thermo.dat in 5.tar.xz is incomplete" in warnings
    assert at.inputmodel.rprocess_from_trajectory.get_traj_network_timesteps(tmp_path, 5)["nstep"].to_list() == [1]
    # a Fortran overflow token in a column that no reader uses does no harm, because the cache holds the columns of
    # the readers alone
    dfthermo = at.inputmodel.rprocess_from_trajectory.get_network_timesteps_table(tmp_path, 5, ("Qdot",))
    assert dfthermo["Qdot"].to_list() == pytest.approx([1.5e21])
    with pytest.raises(FileNotFoundError, match="no column Ye"):
        at.inputmodel.rprocess_from_trajectory.get_network_timesteps_table(tmp_path, 5, ("Ye",))
    # the error of a later run names the file that the cache left out
    with pytest.raises(FileNotFoundError, match=r"no column hbeta.*left out.*heating\.dat"):
        at.inputmodel.rprocess_from_trajectory.get_network_timesteps_table(tmp_path, 5, ("hbeta",))


def test_trajectory_timestep_files_reject_a_blank_header_line(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    write_trajectory_archive: Callable[[Path, int, dict[str, str], str], Path],
) -> None:
    """A timestep file whose first line is blank gives no time, thus the cache leaves it out and names that file.

    A blank line gave a null field count, which the check for six fields passed. The reader then returned None
    for the time. The check runs when artistools builds the cache. The other files of the archive stay readable,
    because a network run that stopped can leave one file with no header.
    """
    abundlines = "  0   1 -1.11798E+01  0.00000E+00  0.00000E+00\n  2   2 -1.27404E+00  2.05770E+01  0.00000E+00\n"
    goodfile = "  1  8.873645E+03   6.601614E-06   2.981756E-12   0.000000E+00   6.377000E-06\n" + abundlines
    reader = at.inputmodel.rprocess_from_trajectory.get_trajectory_timestepfiles_nuc_abund

    write_trajectory_archive(tmp_path / "good", 1, {"nz-plane00001": goodfile}, ".tar.xz")
    _, timesecs = reader(tmp_path / "good", 1, ["nz-plane00001"])
    assert timesecs == [8873.645]

    # a network run that stopped can leave a file with no header, and a file with a cut nuclide line
    write_trajectory_archive(
        tmp_path / "bad",
        1,
        {
            "nz-plane00001": goodfile,
            "nz-plane00002": "\n" + abundlines,
            "nz-plane00003": goodfile + "  3   4 -1.2E+",
            "nz-plane00004": "  4  8.87x645E+03   6.6E-06   2.9E-12   0.0E+00   6.3E-06\n" + abundlines,
            "nz-plane00005": "  5  8.873645E+03   6.601614E-06   2.981756E-12   0.000000E+00   6.377000E-06\n",
        },
        ".tar.xz",
    )
    _, timesecs = reader(tmp_path / "bad", 1, ["nz-plane00001"])
    assert timesecs == [8873.645]
    warnings = capsys.readouterr().err
    for filename in ("nz-plane00002", "nz-plane00003", "nz-plane00004", "nz-plane00005"):
        assert f"{filename} in 1.tar.xz" in warnings
    with pytest.raises(FileNotFoundError, match="nz-plane00002"):
        reader(tmp_path / "bad", 1, ["nz-plane00001", "nz-plane00002"])
    with pytest.raises(FileNotFoundError, match="nz-plane00003"):
        reader(tmp_path / "bad", 1, ["nz-plane00003"])


def test_get_trajectory_abund_q(trajectory_copy: Path) -> None:
    particleid = 109215

    abund_q = at.inputmodel.rprocess_from_trajectory.get_trajectory_abund_q(
        particleid=particleid, traj_root=trajectory_copy, t_model_s=0.1 * 86400
    )

    dfexpected = pl.read_csv(at.get_path("testdata") / "kilonova" / f"trajectory_{particleid}_massfractions.csv")
    nuclidekeys = list(zip(dfexpected["Z"], dfexpected["N"], strict=True))
    missingkeys = [key for key in nuclidekeys if key not in abund_q]
    assert not missingkeys, f"Keys {missingkeys} not found in abund_q"
    massfracs = np.array([abund_q[key] for key in nuclidekeys])
    assert np.allclose(massfracs, dfexpected["massfrac"].to_numpy(), rtol=1e-9, atol=0.0)

    # this value needs float64. An earlier reader gave time/s at float32, and the integration lost precision
    assert math.isclose(abund_q["q"], 5351333204182925.0)


def test_plotdensity_grid_with_one_cell_radius(tmp_path: Path) -> None:
    """A grid of 2 x 2 x 2 cells has one mid-point velocity, thus the bins have one step of zero.

    The bin width was the largest step of the mid-point velocities, thus the bin count divided by zero.
    """
    smallmodelpath = at.inputmodel.downscale3dgrid.make_downscaled_3d_grid(
        modelpath_3d, outputgridsize=2, outputfolder=tmp_path
    )

    at.inputmodel.plotdensity.main(argsraw=[], modelpath=[smallmodelpath], outputpath=tmp_path / "plot")

    assert (tmp_path / "plot" / "densityprofile.pdf").is_file()


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_plotdensity_nbins_covers_the_model_below_xmax(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """The fixed bins of -nbins must hold every cell, also the cells above -xmax.

    The bins ended at -xmax, thus get_binned_profile dropped each cell above it. The profile then gave
    no mass above -xmax, which a reader takes for an empty outer model.
    """
    _, modelmeta = at.inputmodel.scan_modeldata(modelpath_3d, printwarningsonly=True)
    vmax_on_c = modelmeta["vmax_cmps"] / at.constants.C_cm_per_s
    xmax = vmax_on_c / 2.0

    at.inputmodel.plotdensity.main(
        argsraw=[], modelpath=[modelpath_3d], outputpath=tmp_path, nbins=20, xmax=xmax, quiet=True
    )

    # main names the axes after it draws on them, thus the label of the axes gives the dM/dv profile
    massprofiles = [call for call in mockplot.call_args_list if call.args[0].get_ylabel().startswith(r"$\Delta$M")]
    assert len(massprofiles) == 1
    xvalues = np.asarray(massprofiles[0].args[1], dtype=float)
    massvalues = np.asarray(massprofiles[0].args[2], dtype=float)

    assert xvalues.max() > xmax, "the bins must reach past -xmax"
    assert massvalues[xvalues > xmax].max() > 0.0, "the outer cells must keep their mass"


@pytest.mark.benchmark
def test_plotinitialcomposition(tmp_path: Path) -> None:
    at.inputmodel.plotinitialcomposition.main(
        argsraw=["-modelpath", str(modelpath_3d), "-o", str(tmp_path), "rho", "Fe"]
    )

    assert (tmp_path / "plotcomposition_rho,fe.pdf").is_file()


@pytest.mark.parametrize(
    ("logscale", "expectedlimits"),
    [(False, [(1e-12, 1e-8), (0.1, 0.5)]), (True, [(-12.0, -8.0), (math.log10(0.1), math.log10(0.5))])],
)
def test_plotinitialcomposition_colorbar_limits_reach_imshow(
    tmp_path: Path, logscale: bool, expectedlimits: list[tuple[float, float]]
) -> None:
    """Each panel takes its own limits, and a log colour scale takes the logarithm of the limits."""
    with mock.patch.object(mplax.Axes, "imshow", side_effect=mplax.Axes.imshow, autospec=True) as mockimshow:
        at.inputmodel.plotinitialcomposition.main(
            argsraw=[
                "rho",
                "Fe",
                str(modelpath_3d),
                "-o",
                str(tmp_path),
                "-colorbarmin",
                "1e-12",
                "0.1",
                "-colorbarmax",
                "1e-8",
                "0.5",
                *(["--logcolorscale"] if logscale else []),
            ]
        )

    assert mockimshow.call_count == 2
    for call, (vmin, vmax) in zip(mockimshow.call_args_list, expectedlimits, strict=True):
        assert call.kwargs["vmin"] == pytest.approx(vmin)
        assert call.kwargs["vmax"] == pytest.approx(vmax)


@pytest.mark.parametrize(
    ("extraargs", "match"),
    [
        (["-colorbarmin", "1e-12"], "one value for each plotvar"),
        (["-colorbarmin", "nan", "0.1"], "finite"),
        (["-colorbarmax", "inf", "0.5"], "finite"),
        (["-colorbarmin", "0", "0.1", "--logcolorscale"], "positive"),
        (["-colorbarmax", "-1", "0.5", "--logcolorscale"], "positive"),
        (["-colorbarmin", "2", "2", "-colorbarmax", "1", "3"], "less than"),
        (["-colorbarmin", "1", "2", "--plot3d"], "2D plots only"),
        # one limit replaced its default, and the other default of rho gave a minimum above the maximum
        (["-colorbarmin", "1e-6", "0.1"], "minimum must be less than the maximum"),
        (["-colorbarmin", "1e-6", "0.1", "--logcolorscale"], "minimum must be less than the maximum"),
        (["-floorval", "1e-6"], "minimum must be less than the maximum"),
        (["-floorval", "1e-9", "-colorbarmax", "1e-10", "0.5"], "minimum must be less than the maximum"),
    ],
)
def test_plotinitialcomposition_rejects_invalid_colorbar_limits(
    tmp_path: Path, extraargs: list[str], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        at.inputmodel.plotinitialcomposition.main(
            argsraw=["rho", "Fe", str(modelpath_3d), "-o", str(tmp_path), *extraargs]
        )


def test_plotinitialcomposition_vmin_masks_only_the_named_plotvar(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """-vmin hides a cell of its plotvar below the given velocity, and leaves an unnamed plotvar whole."""
    minvelocity_c = 0.04
    at.inputmodel.plotinitialcomposition.main(
        argsraw=["rho", "Fe", str(modelpath_3d), "-o", str(tmp_path), "-vmin", "rho", str(minvelocity_c)],
        write_data=True,
    )

    dftable = read_data_file(tmp_path / "plotcomposition_rho,fe.txt")
    cellvelocity_c = np.sqrt(dftable["vel_x_on_c"] ** 2 + dftable["vel_y_on_c"] ** 2)
    isbelowvmin = cellvelocity_c < minvelocity_c

    assert isbelowvmin.any(), "the test needs at least one cell below -vmin, to show that -vmin hides a cell"
    assert not isbelowvmin.all(), "the test needs at least one cell above -vmin, to show that -vmin keeps a cell"
    np.testing.assert_array_equal(dftable["rho_g_per_cm3"].is_null().to_numpy(), isbelowvmin)
    assert dftable["rho_Fe_g_per_cm3"].null_count() == 0


@pytest.mark.parametrize(
    ("extraargs", "match"),
    [
        (["-vmin", "Xx", "0.01"], "not one of the plotvars"),
        (["-vmin", "rho", "0.01", "-vmin", "rho", "0.02"], "more than once"),
        (["-vmin", "rho", "notanumber"], "finite velocity"),
        (["-vmin", "rho", "nan"], "non-negative"),
        (["-vmin", "rho", "-0.01"], "non-negative"),
        (["-vmin", "rho", "0.01", "--plot3d"], "2D plots only"),
    ],
)
def test_plotinitialcomposition_rejects_invalid_vmin(tmp_path: Path, extraargs: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        at.inputmodel.plotinitialcomposition.main(
            argsraw=["rho", "Fe", str(modelpath_3d), "-o", str(tmp_path), *extraargs]
        )


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_plotdensity_write_data_gives_the_plotted_profiles(
    mockplot: mock.MagicMock, tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """--write_data gives the points of each curve of each panel, and a model with no Ye has a null Ye.

    The enclosed mass and the dM/dv profile have different velocity grids, thus each one has its own table.
    """
    yemodelpath = tmp_path / "yemodel"
    dfyemodel = pl.DataFrame({
        "inputcellid": [1, 2, 3, 4],
        "vel_r_max_kmps": [5000.0, 10000.0, 15000.0, 20000.0],
        "logrho": [-10.0, -10.5, -11.0, -12.0],
        "X_Fegroup": [1.0, 1.0, 1.0, 1.0],
        "X_Ni56": [0.5, 0.4, 0.3, 0.2],
        "X_Co56": [0.0, 0.0, 0.0, 0.0],
        "X_Fe52": [0.0, 0.0, 0.0, 0.0],
        "X_Cr48": [0.0, 0.0, 0.0, 0.0],
        "Ye": [0.25, 0.3, 0.35, 0.45],
    })
    at.inputmodel.save_modeldata(dfyemodel, outpath=yemodelpath, modelmeta={"dimensions": 1, "t_model_init_days": 1.0})

    at.inputmodel.plotdensity.main(
        argsraw=[],
        modelpath=[yemodelpath, modelpath],
        label=["withye", "noye"],
        outputpath=tmp_path,
        plotye=True,
        write_data=True,
        quiet=True,
    )

    dfenclosed = read_data_file(tmp_path / "densityprofile.txt")
    dfprofile = read_data_file(tmp_path / "densityprofile_massprofile.txt")
    assert dfprofile.filter(pl.col("model") == "noye")["Ye"].is_null().all()

    # main names the axes after it draws on them, thus the label of the axes gives the panel of each call
    panels = {"Mass Enclosed": (dfenclosed, "mass_enclosed_msun"), r"$\Delta$M": (dfprofile, "dmass_dv_msun_per_c")}
    panels["Electron fraction"] = (dfprofile.drop_nulls("Ye"), "Ye")
    ncurves = 0
    for call in mockplot.call_args_list:
        ylabel = call.args[0].get_ylabel()
        dftable, ycolumn = next(value for key, value in panels.items() if ylabel.startswith(key))
        dfcurve = dftable.filter(pl.col("model") == call.kwargs["label"])
        np.testing.assert_allclose(dfcurve["vel_r_on_c"], np.asarray(call.args[1], dtype=float), rtol=1e-12)
        np.testing.assert_allclose(dfcurve[ycolumn], np.asarray(call.args[2], dtype=float), rtol=1e-12, atol=0.0)
        ncurves += 1
    # two models on each of the two mass panels, and one model with Ye on the Ye panel
    assert ncurves == 5


def test_plotinitialcomposition_write_data_gives_each_pixel_of_the_slice(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """--write_data gives one row for each pixel, with the velocities of the cell and the value of each panel.

    The values are the values of the images, thus they have the log10 of the colour scale, and a hidden empty cell
    has a null value.
    """
    from artistools.inputmodel.plotinitialcomposition import get_2d_slice_through_3d_model

    with mock.patch.object(mplax.Axes, "imshow", side_effect=mplax.Axes.imshow, autospec=True) as mockimshow:
        at.inputmodel.plotinitialcomposition.main(
            argsraw=[
                "rho",
                "Fe",
                str(modelpath_3d),
                "-o",
                str(tmp_path),
                "--logcolorscale",
                "--hideemptycells",
                "-vmax",
                "0.02",
            ],
            write_data=True,
        )

    dftable = read_data_file(tmp_path / "plotcomposition_rho,fe.txt")
    assert mockimshow.call_count == 2
    for call, column in zip(mockimshow.call_args_list, ["log10_rho_g_per_cm3", "log10_rho_Fe_g_per_cm3"], strict=True):
        ax = call.args[0]
        assert ax.get_xlim() == pytest.approx((-0.02, 0.02))
        assert ax.get_ylim() == pytest.approx((-0.02, 0.02))
        valuegrid = call.args[1]
        isshown = ~np.ma.getmaskarray(valuegrid).ravel()
        assert not isshown.all(), "the 3D test model holds an empty cell to hide"
        np.testing.assert_array_equal(dftable[column].is_not_null().to_numpy(), isshown)
        np.testing.assert_allclose(dftable[column].to_numpy()[isshown], np.ma.getdata(valuegrid).ravel()[isshown])

    # the default slice is the layer above the origin along z, which shows x against y
    dfmodel, modelmeta = get_derived_modeldata(modelpath_3d)
    dfslice = get_2d_slice_through_3d_model(dfmodel.collect(), "z")
    t_model_s = modelmeta["t_model_init_days"] * day_to_s
    for axis in ("x", "y"):
        vel_mid_on_c = (
            (dfslice[f"pos_{axis}_min"] + dfslice[f"pos_{axis}_max"]) / 2.0 / t_model_s / at.constants.C_cm_per_s
        )
        np.testing.assert_allclose(dftable[f"vel_{axis}_on_c"], vel_mid_on_c, rtol=1e-5)

    model2d = tmp_path / "model2d"
    model2d.mkdir()
    write_2d_model(model2d, ncoordgridrcyl=4, ncoordgridz=6, vmax_cmps=1.0e9, t_model_days=1.0)
    at.inputmodel.save_empty_abundance_file(npts_model=24, outputfilepath=model2d)
    with mock.patch.object(mplax.Axes, "imshow", side_effect=mplax.Axes.imshow, autospec=True) as mockimshow:
        at.inputmodel.plotinitialcomposition.main(
            argsraw=["rho", str(model2d), "-o", str(tmp_path), "-velocityunitplot", "kmps", "-vmax", "5000"],
            write_data=True,
        )
    ax = mockimshow.call_args.args[0]
    assert ax.get_xlim() == pytest.approx((0.0, 5000.0))
    assert ax.get_ylim() == pytest.approx((-5000.0, 5000.0))
    dftable2d = read_data_file(tmp_path / "plotcomposition_rho.txt")
    assert dftable2d.height == 24
    assert dftable2d.filter(pl.col("vel_rcyl_kmps") > 5000.0).height > 0
    assert dftable2d.filter(pl.col("vel_z_kmps") < -5000.0).height > 0


def test_a_cache_of_the_earlier_name_stays_in_use(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Use a cache named *.parquet.tmp, from before the caches took the name *.parquet, and do not convert again.

    If a rename of the caches had no such rule, artistools would convert the data of each model again. This takes a
    long time for a large model. A cache of the current name wins when both exist.
    """
    textfile = tmp_path / "model.txt"
    textfile.write_text("x", encoding="utf-8")
    legacycache = tmp_path / "model.txt.parquet.tmp"
    legacycache.write_bytes(b"")
    assert at.inputmodel.core.get_parquet_cache_path(textfile) == legacycache

    currentcache = tmp_path / "model.txt.parquet"
    currentcache.write_bytes(b"")
    assert at.inputmodel.core.get_parquet_cache_path(textfile) == currentcache

    at.inputmodel.core.remove_parquet_cache(textfile)
    assert not currentcache.exists()
    assert not legacycache.exists()
    capsys.readouterr()


@pytest.mark.benchmark
def test_save_load_3d_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lzdfmodel, modelmeta = get_empty_3d_model(ncoordgrid=25, vmax=1000, t_model_init_days=1, includenico57=True)
    dfmodel = lzdfmodel.collect()

    # CodSpeed runs a benchmark test more than one time in one process, and each run writes to the
    # same folder. A seed gives the same model each time, thus a cache of an earlier run still matches
    rng = np.random.default_rng(seed=6021)

    # give a random rho to half of the cells
    dfmodel[rng.integers(0, dfmodel.height, dfmodel.height // 2), "rho"] = 10.0 * rng.random(
        dfmodel.height // 2, dtype=np.float32
    )

    dfelements = (
        at.atomic
        .get_elsymbols_df()
        .filter(
            pl.col("atomic_number").is_between(1, 50) | (pl.col("atomic_number") == 113)
        )  # Z=113 Uut has three chars, so test that that too
        .sort(by="atomic_number")
        .with_columns(
            elemcolname="X_" + pl.col("elsymbol"), mass_number_example=(pl.col("atomic_number") * 2).cast(pl.Int32)
        )
        .collect()
    )

    elcolnames = dfelements["elemcolname"].to_list()

    # this give us several isotopes for each element (doesn't matter if they are real or not)
    isocolnames = pl.concat(
        dfelements.select(
            (pl.col("elemcolname") + (pl.col("mass_number_example") + i).cast(pl.String)).alias("isocolname")
        )
        for i in range(2)
    ).get_column("isocolname")

    # give random abundances to the cells
    randommassfracs = rng.random(dfmodel.height, dtype=np.float32)
    assert isinstance(randommassfracs, np.ndarray)
    dfmodel = dfmodel.with_columns([
        pl.Series(name=isocol, values=randommassfracs, dtype=pl.Float32) for isocol in isocolnames
    ])

    # an abundance counts for nothing when rho is zero. Set each one to zero, so that the values
    # match the dataframe that the reader gives
    dfmodel = dfmodel.with_columns(
        pl.when(dfmodel["rho"] > 0).then(pl.col(col)).otherwise(0) for col in dfmodel.columns if col.startswith("X_")
    )

    # sum isotopic abundances to get elemental abundances
    dfelemabundances = dfmodel.select([
        "inputcellid",
        *[pl.sum_horizontal(cs.starts_with(elcol)).cast(pl.Float32).alias(elcol) for elcol in elcolnames],
    ])

    outpath = tmp_path
    at.inputmodel.save_modeldata(outpath=outpath, dfmodel=dfmodel, modelmeta=modelmeta)
    at.inputmodel.save_initelemabundances(outpath=outpath, dfelabundances=dfelemabundances)
    # the reader writes no cache for a file below 2 MiB, thus the test reads an uncompressed copy of the zstd file
    decompress_file(outpath / "model.txt.zst")

    # the first load reads the text file, and it writes a cache, because the file is larger than 2 MiB.
    # The second load reads that cache
    cachefilepath = outpath / "model.txt.parquet"
    for loadnumber in (0, 1):
        assert cachefilepath.is_file() == (loadnumber == 1)
        capsys.readouterr()
        dfmodel_loaded, modelmeta_loaded = at.inputmodel.scan_modeldata(modelpath=outpath)
        output = capsys.readouterr().out
        assert (f"Reading table from {cachefilepath}" in output) == (loadnumber == 1)
        assert (f"Saving {cachefilepath}" in output) == (loadnumber == 0)
        assert set(dfmodel_loaded.collect_schema().names()) == set(dfmodel.columns)
        pltest.assert_frame_equal(
            dfmodel, dfmodel_loaded.collect(), check_column_order=False, check_dtypes=False, rel_tol=1e-4, abs_tol=1e-4
        )
        assert modelmeta_loaded == modelmeta | {"coordinates": "cartesian3d", "formatversion": 1}

        dfelemabundances_loaded = at.inputmodel.scan_initelemabundances(outpath)
        pltest.assert_frame_equal(
            dfelemabundances,
            dfelemabundances_loaded.select(
                # the file holds each atomic number from 1 to at least 30, thus the loaded dataframe has more
                # columns than dfelemabundances
                dfelemabundances.columns
            ).collect(),
            check_column_order=False,
            check_dtypes=False,
            rel_tol=1e-3,
            abs_tol=1e-3,
        )


@pytest.mark.parametrize("outputdimensions", [2, 1, 0])
def test_dimension_reduce(outputdimensions: int, benchmark: BenchmarkFixture) -> None:
    dfmodel3d_pl_lazy, modelmeta_3d = get_empty_3d_model(ncoordgrid=50, vmax=100000, t_model_init_days=1)
    dfmodel3d_pl = dfmodel3d_pl_lazy.collect()

    # it's important that we don't fill cells in the cube corners, as they will be lost when reducing dimensions
    mgi1 = 26 * 26 * 26 + 26 * 26 + 26
    dfmodel3d_pl[mgi1, "rho"] = 2
    dfmodel3d_pl[mgi1, "X_Ni56"] = 0.5
    mgi2 = 25 * 25 * 25 + 25 * 25 + 25
    dfmodel3d_pl[mgi2, "rho"] = 1
    dfmodel3d_pl[mgi2, "X_Ni56"] = 0.75

    dfmodel3d_derived = at.inputmodel.add_derived_cols_to_modeldata(dfmodel=dfmodel3d_pl, modelmeta=modelmeta_3d)
    mass_g_3d, ejecta_ke_erg = dfmodel3d_derived.select(pl.sum("mass_g"), pl.sum("kinetic_en_erg")).collect().row(0)
    dfmodel3d_pl = (
        dfmodel3d_derived
        .select(*dfmodel3d_pl.columns, "mass_g")
        .collect()
        .with_columns(tracercount=pl.lit(1, dtype=pl.Int32))
    )

    outpath = outputpath / f"test_dimension_reduce_3d_{outputdimensions:d}d"

    outpath.mkdir(exist_ok=True, parents=True)

    tracercountdtypes: list[pl.DataType] = []

    def run_dimension_reduce() -> None:
        (dfmodel_lowerd, _, _, modelmeta_lowerd) = (at.inputmodel.dimension_reduce_model)(
            dfmodel=dfmodel3d_pl, modelmeta=modelmeta_3d, outputdimensions=outputdimensions
        )
        tracercountdtypes.append(dfmodel_lowerd.schema["tracercount"])
        at.inputmodel.save_modeldata(outpath=outpath, dfmodel=dfmodel_lowerd, modelmeta=modelmeta_lowerd)

    benchmark(run_dimension_reduce)

    # tracercount counts the trajectories of a cell. A float fill of the empty output cells made the
    # column a float, and the writer then gave 0.0 in place of 0
    assert tracercountdtypes[0].is_integer()

    dfmodel_lowerd_lz, _ = get_derived_modeldata(outpath)
    dfmodel_lowerd = dfmodel_lowerd_lz.collect()

    # check that the total mass is conserved
    assert math.isclose(dfmodel_lowerd["mass_g"].sum(), mass_g_3d, rel_tol=1e-3)

    lowerd_ejecta_ke_erg: float | int = dfmodel_lowerd.select("kinetic_en_erg").sum().item()

    # check that kinetic energy very roughly matches (we conserved mass, not kinetic energy)
    assert math.isclose(lowerd_ejecta_ke_erg, ejecta_ke_erg, rel_tol=0.04), f"{lowerd_ejecta_ke_erg} {ejecta_ke_erg}"

    # check that the total mass of each species is conserved
    for col in dfmodel3d_pl.columns:
        if col.startswith("X_"):
            assert math.isclose(
                (dfmodel_lowerd["mass_g"] * dfmodel_lowerd[col]).sum(),
                (dfmodel3d_pl["mass_g"] * dfmodel3d_pl[col]).sum(),
                rel_tol=1e-5,
            )


def test_pos_r_min_straddling_cells() -> None:
    """A cell that straddles a coordinate plane reaches zero along that axis, so pos_r_min must account for it."""
    # an odd ncoordgrid puts a cell centred on the origin, and rings of cells straddling each coordinate plane
    ncoordgrid = 5
    dfmodel, modelmeta = get_empty_3d_model(ncoordgrid=ncoordgrid, vmax=1e9, t_model_init_days=1.0)

    dfmodel = at.inputmodel.add_derived_cols_to_modeldata(dfmodel, modelmeta=modelmeta).collect()

    for ax in ("x", "y", "z"):
        straddles = (dfmodel[f"pos_{ax}_min"] < 0) & (dfmodel[f"pos_{ax}_max"] > 0)
        assert straddles.any(), f"expected some cells straddling the {ax} plane"

    straddles_all = (
        ((dfmodel["pos_x_min"] < 0) & (dfmodel["pos_x_max"] > 0))
        & ((dfmodel["pos_y_min"] < 0) & (dfmodel["pos_y_max"] > 0))
        & ((dfmodel["pos_z_min"] < 0) & (dfmodel["pos_z_max"] > 0))
    )
    # the cell containing the origin has zero closest approach
    assert dfmodel.filter(straddles_all)["pos_r_min"].to_list() == pytest.approx([0.0])

    # pos_r_min can never exceed the distance to any corner of its own cell, nor pos_r_mid
    assert (dfmodel["pos_r_min"] <= dfmodel["pos_r_mid"] * (1.0 + 1e-9)).all()
    assert (dfmodel["pos_r_min"] <= dfmodel["pos_r_max"]).all()


def test_min_abs_coordinate() -> None:
    dfpos = pl.DataFrame({"pos_x_min": [-3.0, 1.0, -5.0, 0.0], "pos_x_max": [-1.0, 4.0, 2.0, 3.0]})

    result = dfpos.select(at.inputmodel.core.min_abs_coordinate("x")).to_series().to_list()

    # entirely negative -> 1, entirely positive -> 1, straddling -> 0, touching the plane -> 0
    assert result == pytest.approx([1.0, 1.0, 0.0, 0.0])


def test_vel_on_c_excludes_kmps_columns() -> None:
    """The vel_*_kmps columns are in km/s, so they must not be divided by c as if they were cm/s."""
    dfmodel, _modelmeta = get_derived_modeldata(modelpath)
    dfmodel = dfmodel.collect()

    assert "vel_r_max_kmps" in dfmodel.columns
    assert "vel_r_max_kmps_on_c" not in dfmodel.columns
    assert "vel_r_max_on_c" in dfmodel.columns

    # vel_r_max is in cm/s, so its fraction of c must stay below 1 for a physical model
    assert dfmodel["vel_r_max_on_c"].to_numpy().max() < 1.0
    assert dfmodel["vel_r_max_on_c"].to_numpy() == pytest.approx(
        dfmodel["vel_r_max_kmps"].to_numpy() * 1e5 / at.constants.C_cm_per_s
    )


def test_scale_model_to_time_keeps_empty_cells_and_scales_volume() -> None:
    """A shrink keeps the empty-cell marker logrho = -99, and the volume follows the positions.

    The marker moved to -97.8 for a factor of 0.4, thus the empty cell got a density. The volume did not change.
    """
    dfmodel = pl.DataFrame({"logrho": [-99.0, 1.0], "volume": [1.0, 2.0]})

    dfscaled = at.inputmodel.scale_model_to_time(dfmodel=dfmodel, targetmodeltime_days=0.4, t_model_days=1.0)

    assert dfscaled["logrho"].to_list() == pytest.approx([-99.0, 1.0 - 3 * math.log10(0.4)])
    assert dfscaled["volume"].to_list() == pytest.approx([0.4**3, 2.0 * 0.4**3])


def test_scan_initelemabundances_reads_both_delimiter_formats(tmp_path: Path) -> None:
    """Read an abundances.txt that has one space between two values with no call of read_wsv.

    An older file with more spaces, and a file with a nan token, must give the same table as read_wsv gives.
    """
    rng = np.random.default_rng(seed=11)
    dfelabundances = pl.DataFrame(
        {"inputcellid": range(1, 6)}
        | {f"X_{at.get_elsymbol(z)}": rng.random(5, dtype=np.float32) for z in range(1, 31)}
    )
    onespacefolder = tmp_path / "onespace"
    at.inputmodel.save_initelemabundances(dfelabundances, outpath=onespacefolder)
    with mock.patch("artistools.inputmodel.core.read_wsv", side_effect=AssertionError("the slow reader ran")):
        dfonespace = at.inputmodel.scan_initelemabundances(onespacefolder).collect()

    morespacesfolder = tmp_path / "morespaces"
    morespacesfolder.mkdir()
    with at.zopen(onespacefolder / "abundances.txt.zst", encoding="utf-8") as fabund:
        lines = fabund.read().splitlines()
    (morespacesfolder / "abundances.txt").write_text(
        "\n".join(line if line.startswith("#") else "   " + line.replace(" ", "   ") for line in lines) + "\n",
        encoding="utf-8",
    )
    pltest.assert_frame_equal(dfonespace, at.inputmodel.scan_initelemabundances(morespacesfolder).collect())
    pltest.assert_frame_equal(dfonespace, dfelabundances.with_columns(pl.col("inputcellid").cast(pl.Int32)))

    # read_wsv gives null and not NaN for a nan token, and the fast reader must not change that
    nanfolder = tmp_path / "nan"
    nanfolder.mkdir()
    (nanfolder / "abundances.txt").write_text("1 nan 0.5\n2 0.25 0.75\n", encoding="utf-8")
    assert at.inputmodel.scan_initelemabundances(nanfolder).collect()["X_H"].to_list() == [None, 0.25]


def test_scan_initelemabundances_gives_zero_after_the_end_of_a_short_row(tmp_path: Path) -> None:
    """sn3d gives 0 to each element after the end of a short row, and a nan token before the last value stays null.

    Each element after the end of a short row was null, thus the conversion to format version 2 stopped for it.
    """
    (tmp_path / "abundances.txt").write_text("1 0.75 0.25\n2 0.25 0.5 0.25\n3 nan 0.5 0.5\n", encoding="utf-8")

    dfelabundances = at.inputmodel.scan_initelemabundances(tmp_path).collect()

    assert dfelabundances["X_Li"].to_list() == [0.0, 0.25, 0.5]
    assert dfelabundances["X_H"].to_list() == [0.75, 0.25, None]


def test_scan_initelemabundances_keeps_a_null_before_the_last_value_of_a_short_row(tmp_path: Path) -> None:
    """A null before the last value of a short row stays null, also when the row has fewer values than that place.

    The reader compared the count of the values with the place of each column. The row 2 below has one value, thus
    the null of X_He got 0. A file of the cell ids alone then gave a ComputeError, because it has no element column.
    """
    (tmp_path / "abundances.txt").write_text("1 .1 .2 .3 .4\n2 nan nan .5\n", encoding="utf-8")

    dfelabundances = at.inputmodel.scan_initelemabundances(tmp_path).collect()

    row = dfelabundances.row(1, named=True)
    assert (row["inputcellid"], row["X_H"], row["X_He"]) == (2, None, None)
    assert np.allclose([row["X_Li"], row["X_Be"]], [0.5, 0.0], rtol=1e-6, atol=0.0)

    # the space before each id sends the file to read_wsv
    (tmp_path / "idsonly").mkdir()
    (tmp_path / "idsonly" / "abundances.txt").write_text(" 1\n 2\n", encoding="utf-8")
    dfidsonly = at.inputmodel.scan_initelemabundances(tmp_path / "idsonly").collect()
    assert dfidsonly["inputcellid"].to_list() == [1, 2]


def test_slice_abundances_renumber_the_cells(tmp_path: Path) -> None:
    """Keep the cells of the slice, also the last cell of the input.

    The cells of the output must have the 1D cell numbers.
    """
    from artistools.inputmodel.make1dslicefrom3d import get_slice_abundances

    inputfolder = tmp_path / "in"
    at.inputmodel.save_initelemabundances(
        pl.DataFrame({"inputcellid": [1, 2, 3], "X_H": [0.001, 0.002, 0.003]}), outpath=inputfolder
    )

    dfelabundances = get_slice_abundances(inputfolder, pl.LazyFrame({"inputcellid": [1, 2, 3]}), {1: 1, 3: 2})
    assert dfelabundances["inputcellid"].to_list() == [1, 2]
    assert np.allclose(dfelabundances["X_H"], [0.001, 0.003], rtol=1e-6)

    # a cell of the slice that the input does not hold must stop the command
    with pytest.raises(ValueError, match="one row for each cell"):
        get_slice_abundances(inputfolder, pl.LazyFrame({"inputcellid": [1, 2, 4]}), {1: 1, 4: 2})


@pytest.mark.parametrize(("ncoordgrid", "cellids3d"), [(3, [14, 15]), (4, [43, 44])])
def test_slice_3dmodel_takes_the_cells_that_hold_the_axis(
    tmp_path: Path, ncoordgrid: int, cellids3d: list[int]
) -> None:
    """Select the cells that hold the positive x axis.

    A grid with an even cell count has a cell face on the axis. With an odd count, the axis goes through
    the middle of a cell, and the first shell reaches half a cell width.
    """
    from artistools.inputmodel.make1dslicefrom3d import slice_3dmodel

    vmax_cmps, t_model_days = 1.0e9, 1.0
    lzdfmodel, modelmeta = get_empty_3d_model(ncoordgrid=ncoordgrid, vmax=vmax_cmps, t_model_init_days=t_model_days)
    inputfolder = tmp_path / "in"
    outputfolder = inputfolder / "slice.1"
    at.inputmodel.save_modeldata(
        lzdfmodel.with_columns(rho=pl.lit(1.0e-10)),
        outpath=inputfolder,
        modelmeta=modelmeta,
        dfelabundances=lzdfmodel.select("inputcellid", X_H=pl.col("inputcellid") / 100),
    )

    dfplotted = slice_3dmodel(inputfolder, outputfolder, "x")
    assert outputfolder.is_dir()
    assert at.inputmodel.scan_initelemabundances(inputfolder).collect().height == ncoordgrid**3

    dfabundances = at.inputmodel.scan_initelemabundances(outputfolder).collect()
    assert dfabundances["inputcellid"].to_list() == [1, 2]
    assert dfabundances["X_H"].to_list() == pytest.approx([cellid / 100 for cellid in cellids3d])
    xlist = dfplotted["vel_r_max_kmps"].to_list()
    wid_init_kmps = 2 * vmax_cmps / ncoordgrid / at.constants.km_to_cm
    vel_r_max_first = wid_init_kmps / 2 if ncoordgrid % 2 else wid_init_kmps
    assert xlist == pytest.approx([vel_r_max_first, vel_r_max_first + wid_init_kmps], rel=1e-5)
    dfmodel1d, modelmeta1d = at.inputmodel.scan_modeldata(outputfolder)
    assert modelmeta1d["dimensions"] == 1
    assert dfmodel1d.collect()["vel_r_max_kmps"].to_list() == pytest.approx(xlist, rel=1e-5)


def test_axis_slice_protects_the_version_2_source(tmp_path: Path) -> None:
    """Check that the slice keeps the version 2 source file intact."""
    from artistools.inputmodel import make1dslicefrom3d

    source = tmp_path / "source"
    dfmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1.0e9, t_model_init_days=1.0)
    at.inputmodel.save_modeldata(
        dfmodel.with_columns(inputcellid=pl.col("modelgridindex"), rho=pl.lit(1.0e-10), X_Ni56=pl.lit(0.4)),
        outpath=source,
        modelmeta=modelmeta | {"formatversion": 2},
    )
    sourcefile = source / "model.txt.zst"
    original = sourcefile.read_bytes()
    alias = tmp_path / "link"
    alias.symlink_to(source, target_is_directory=True)
    for modelpath_in, outputfolder in ((source, source), (sourcefile, alias)):
        with pytest.raises(SystemExit):
            make1dslicefrom3d.main(argsraw=[str(modelpath_in), "-o", str(outputfolder), "--force"])
        assert sourcefile.read_bytes() == original
        assert list(source.iterdir()) == [sourcefile]

    outputfolder = tmp_path / "slice"
    for plotpath, flags in (
        (sourcefile, ()),
        (alias / "model.pdf", ("--write-data",)),
        (outputfolder / "abundances.pdf", ("--write-data",)),
        (outputfolder / "figure.txt", ("--write-data",)),
    ):
        with pytest.raises(SystemExit):
            make1dslicefrom3d.main(argsraw=[str(source), "-o", str(outputfolder), "-opdf", str(plotpath), *flags])
        assert sourcefile.read_bytes() == original
        assert list(source.iterdir()) == [sourcefile]
        assert not list(outputfolder.glob("*"))

    make1dslicefrom3d.main(argsraw=[str(source), "-o", str(outputfolder)])
    dfabundances = at.inputmodel.scan_initelemabundances(outputfolder).collect()
    assert dfabundances["X_Ni"].to_list() == pytest.approx([0.4, 0.4])
    assert sourcefile.read_bytes() == original


def test_axis_slice_protects_the_abundances_in_a_subfolder(tmp_path: Path) -> None:
    """Protect the source abundances when model.txt and abundances.txt have different folders."""
    from artistools.inputmodel import make1dslicefrom3d

    dfmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1.0e9, t_model_init_days=1.0)
    at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta=modelmeta)
    datafolder = tmp_path / "data"
    datafolder.mkdir()
    (datafolder / "abundances.txt").write_bytes(b"43 0.2\n44 0.4\n")
    with pytest.raises(SystemExit):
        make1dslicefrom3d.main(argsraw=[str(tmp_path), "-o", str(datafolder), "--force"])
    assert (datafolder / "abundances.txt").read_bytes() == b"43 0.2\n44 0.4\n"
    assert not list(datafolder.glob("model.txt*"))


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("43 1.0\n", "one row for each cell"),
        ("".join(f"{i} {'nan' if i == 43 else 0.5} 0.5\n" for i in range(1, 65)), "full line of mass fractions"),
    ],
)
def test_axis_slice_checks_the_abundances_before_the_first_write(tmp_path: Path, rows: str, message: str) -> None:
    """Check the cells of abundances.txt before the slice replaces the earlier model."""
    from artistools.inputmodel import make1dslicefrom3d

    dfmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1.0e9, t_model_init_days=1.0)
    at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta=modelmeta)
    (tmp_path / "abundances.txt").write_text(rows, encoding="utf-8")
    outputfolder = tmp_path / "slice"
    outputfolder.mkdir()
    (outputfolder / "model.txt").write_text("old model", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        make1dslicefrom3d.main(argsraw=[str(tmp_path), "-o", str(outputfolder), "--force"])
    assert (outputfolder / "model.txt").read_text(encoding="utf-8") == "old model"


def test_axis_slice_gives_zero_for_an_absent_cobalt_column(tmp_path: Path) -> None:
    """Check for zero in the slice and its plot data when the source omits X_Co56."""
    from artistools.inputmodel import make1dslicefrom3d

    dfmodel, _ = get_empty_3d_model(ncoordgrid=4, vmax=1.0e9, t_model_init_days=1.0)
    dfsource = dfmodel.drop("modelgridindex", "X_Co56").with_columns(rho=pl.lit(1.0e-10), X_Ni56=pl.lit(0.2))
    (tmp_path / "model.txt").write_text(
        "64\n1.0\n1.0e9\n#" + dfsource.collect().write_csv(separator=" "), encoding="utf-8"
    )
    at.inputmodel.save_initelemabundances(dfsource.select("inputcellid", X_Ni=pl.col("X_Ni56")), outpath=tmp_path)
    outputfolder = tmp_path / "slice"
    make1dslicefrom3d.main(argsraw=[str(tmp_path), "-o", str(outputfolder), "--write-data"])
    dfplotted = pl.read_csv(outputfolder / "1dslice.txt", separator=" ", comment_prefix="#")
    for df in (dfplotted, at.inputmodel.scan_modeldata(outputfolder)[0].collect()):
        assert df["X_Ni56"].to_list() == pytest.approx([0.2, 0.2])
        assert df["X_Co56"].to_list() == pytest.approx([0.0, 0.0])


def test_opacityfile_uniform_multicell(tmp_path: Path) -> None:
    """A uniform opacity.txt reads back with the same opacity in each of the 1000 cells of the model."""
    at.inputmodel.opacityinputfile.main(
        argsraw=[], action="uniform", modelpath=modelpath_classic_3d, outputpath=tmp_path, kappa=0.1
    )

    opacities = at.inputmodel.opacityinputfile.get_opacity_from_file(tmp_path)
    assert len(opacities) == 1000
    assert np.allclose(opacities, 0.1)


def test_energyfiles_written_then_described(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The energy files must read back with the totals and rate bounds they were written with.

    Each cell gets the energy per gram times its mass. A share in proportion to the density gave a shell
    of a 1D model 0.063 to 16.4 times the intended energy per gram.
    """
    cellmass_grams = np.array([1.0e32, 2.0e32, 7.0e32])
    mtot_grams = float(cellmass_grams.sum())
    at.inputmodel.energyinputfiles.make_energy_files(cellmass_grams, tmp_path)

    etot, energydistribution = at.inputmodel.energyinputfiles.get_etot_fromfile(tmp_path)
    assert len(energydistribution) == len(cellmass_grams)
    # the files hold six significant figures, thus the shares agree only to that precision
    assert np.allclose(
        energydistribution["cell_energy"].to_numpy() / etot, cellmass_grams / mtot_grams, rtol=1e-5, atol=0.0
    )

    # the analytic integral of 5e9 t^-1.3 erg/g/s over the seconds between 1e-4 days and 50 days.
    # An integration over the times in days gave a total that was 2.8 per cent too small
    analytic_etot_per_gram = 5e9 * at.constants.day_to_s / 0.3 * (0.0001**-0.3 - 50.0**-0.3)
    assert etot / mtot_grams == pytest.approx(analytic_etot_per_gram, rel=1e-3)

    dfrate = at.inputmodel.energyinputfiles.get_energy_rate_fromfile(tmp_path)
    assert dfrate["rate"].min() == pytest.approx(0.0)
    assert dfrate["rate"].max() == pytest.approx(1.0), "the cumulative energy fraction must reach one"

    at.inputmodel.energyinputfiles.main(argsraw=[], action="describe", modelpath=tmp_path)
    assert "energydistribution.txt" in capsys.readouterr().out


def test_plotrate_shows_the_heating_law_of_the_energy_files() -> None:
    """The plot of plotrate drew a different law from energyrate.txt, with approximately two times the rate."""
    import matplotlib.pyplot as plt

    from artistools.inputmodel import energyinputfiles

    fig, axis = plt.subplots()
    dfplotted = energyinputfiles.plot_energy_rate(modelpath, axis)
    plt.close(fig)
    lzmodel, modelmeta = at.inputmodel.scan_modeldata(modelpath)
    mass_g = (
        at.inputmodel
        .add_derived_cols_to_modeldata(lzmodel, modelmeta=modelmeta)
        .select(pl.col("mass_g").sum())
        .collect()
        .item()
    )
    times_days = dfplotted["time_days"].to_numpy()
    heatingrate = dfplotted["nuclear_heating_power"].to_numpy() / mass_g
    assert np.allclose(heatingrate, 5e9 * times_days**-1.3, rtol=1e-12, atol=0.0)

    # the total energy of the files is the integral of the plotted rate
    dfcumulative, e_tot_per_gram = energyinputfiles.get_cumulative_heating_fraction()
    assert np.allclose(dfcumulative["times"].to_numpy(), times_days, rtol=1e-12, atol=0.0)
    assert np.isclose(e_tot_per_gram, np.trapezoid(heatingrate, times_days * day_to_s), rtol=1e-12)


def test_abundances_that_lack_a_cell_of_the_model_stop_the_read(tmp_path: Path) -> None:
    """The join with abundances.txt dropped a cell that the file does not give, and each mass left that cell out."""
    dfmodel = pl.DataFrame({
        "inputcellid": [1, 2],
        "vel_r_max_kmps": [1000.0, 2000.0],
        "logrho": [-10.0, -11.0],
        "X_Fegroup": [1.0, 1.0],
        "X_Ni56": [0.5, 0.5],
        "X_Co56": [0.0, 0.0],
        "X_Fe52": [0.0, 0.0],
        "X_Cr48": [0.0, 0.0],
    })
    at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta={"dimensions": 1, "t_model_init_days": 1.0})
    at.inputmodel.save_empty_abundance_file(npts_model=1, outputfilepath=tmp_path)

    assert at.inputmodel.scan_modeldata(tmp_path)[0].select(pl.len()).collect().item() == 2
    with pytest.raises(ValueError, match="no abundances for 1 of the 2 cells"):
        at.inputmodel.scan_modeldata(tmp_path, get_elemabundances=True)


def test_scan_modeldata_rejects_a_repeated_abundance_row(tmp_path: Path) -> None:
    """Check that the join counts the mass of each Cartesian cell only once."""
    lzmodel, modelmeta = get_empty_3d_model(ncoordgrid=2, vmax=1e9, t_model_init_days=1.0)
    at.inputmodel.save_modeldata(lzmodel.with_columns(rho=pl.lit(1e-10)), outpath=tmp_path, modelmeta=modelmeta)
    (tmp_path / "abundances.txt").write_text("1 1\n" + "".join(f"{i} 1\n" for i in range(1, 9)), encoding="utf-8")
    with pytest.raises(ValueError, match="one row for each cell"):
        at.inputmodel.scan_modeldata(tmp_path, get_elemabundances=True)


def test_abundance_rows_after_the_last_cell_have_no_effect(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """sn3d reads one row for each cell of model.txt, thus a model with more rows in abundances.txt is valid.

    The last extra row repeats a cell, and it must not replace or repeat the first row of that cell.
    """
    from artistools.inputmodel import make1dslicefrom3d

    lzmodel, modelmeta = get_empty_3d_model(ncoordgrid=2, vmax=1e9, t_model_init_days=1.0)
    at.inputmodel.save_modeldata(lzmodel.with_columns(rho=pl.lit(1e-10)), outpath=tmp_path, modelmeta=modelmeta)
    rows = [*(f"{i} 0.25\n" for i in range(1, 9)), "9 1\n", "10 1\n", "1 1\n"]
    (tmp_path / "abundances.txt").write_text("".join(rows), encoding="utf-8")

    dfmodel = at.inputmodel.scan_modeldata(tmp_path, get_elemabundances=True)[0].collect()
    assert dfmodel["inputcellid"].to_list() == list(range(1, 9))
    assert dfmodel["X_H"].to_list() == [0.25] * 8
    assert "ignores the last 3 rows" in " ".join(capsys.readouterr().err.split())

    source, modelmeta = at.inputmodel.scan_modeldata(tmp_path)
    _, dfreduced, _, _ = at.inputmodel.dimension_reduce_model(
        source, outputdimensions=0, dfelabundances=at.inputmodel.scan_initelemabundances(tmp_path), modelmeta=modelmeta
    )
    assert dfreduced is not None
    assert dfreduced["X_H"].to_list() == pytest.approx([0.25])

    output = at.inputmodel.downscale3dgrid.make_downscaled_3d_grid(tmp_path, outputgridsize=1)
    assert at.inputmodel.scan_initelemabundances(output).collect()["X_H"].to_list() == pytest.approx([0.25])

    # the slice along the x axis holds cell 8 alone
    (tmp_path / "abundances.txt").write_text("".join([*rows, "8 1\n"]), encoding="utf-8")
    make1dslicefrom3d.main(argsraw=[str(tmp_path), "-o", str(tmp_path / "slice")])
    slicefolder = tmp_path / "slice"
    assert at.inputmodel.scan_initelemabundances(slicefolder).collect()["X_H"].to_list() == pytest.approx([0.25])


def test_tardis_ignores_abundance_rows_after_the_last_shell(tmp_path: Path) -> None:
    """The nuclear abundances stopped with an error of polars for an abundances.txt with one more row."""
    modelfolder = tmp_path / "model"
    modelfolder.mkdir()
    (modelfolder / "model.txt").write_text("2\n1.0\n1 1000 -10 0 0 0 0 0\n2 2000 -10 0 0 0 0 0\n", encoding="utf-8")
    (modelfolder / "abundances.txt").write_text("1 0.25\n2 0.25\n1 0.9\n", encoding="utf-8")
    at.inputmodel.to_tardis.main(argsraw=[str(modelfolder), "-abundtype", "nuclear", "-o", str(tmp_path)])
    csvtext = (tmp_path / "model.csvy").read_text(encoding="utf-8").split("---\n")[-1]
    header, *_, lastrow = [line.split(",") for line in csvtext.splitlines()]
    assert float(dict(zip(header, lastrow, strict=True))["H"]) == pytest.approx(0.25)


def test_dimension_reduction_logs_the_mass_outside_the_output_grid(capsys: pytest.CaptureFixture[str]) -> None:
    """The log must give the mass that the output model leaves out.

    The radial bins end at vmax, thus the output model leaves out the corner cells of a 3D model.
    """
    lzdfmodel, modelmeta = at.inputmodel.scan_modeldata(modelpath_classic_3d)
    mass_g_in = total_mass_g(lzdfmodel, modelmeta)
    capsys.readouterr()
    dfmodel1d, _, _, modelmeta1d = at.inputmodel.dimension_reduce_model(
        lzdfmodel, outputdimensions=1, modelmeta=modelmeta
    )
    mass_g_out = total_mass_g(dfmodel1d, modelmeta1d)
    match = re.search(r"outside this grid hold (\S+) Msun", capsys.readouterr().out)
    assert match is not None
    assert mass_g_in > mass_g_out
    assert np.isclose(float(match[1]) * at.constants.Msun_to_g, mass_g_in - mass_g_out, rtol=1e-3)


def test_snapshot_electron_fraction_leaves_out_the_free_neutrons() -> None:
    """A free neutron (X_n1 or X_N1) is not in the sum, and a nitrogen nuclide in lower case (X_n14) is."""
    from artistools.inputmodel.describeinputmodel import calculate_model_electron_frac

    for neutroncolumn in ("X_n1", "X_N1"):
        dfmodel = pl.LazyFrame({neutroncolumn: [0.5], "X_He4": [0.25], "X_Li7": [0.25], "mass_g": [1.0]})
        assert calculate_model_electron_frac(dfmodel) == pytest.approx((0.25 * 2 / 4 + 0.25 * 3 / 7) / 0.5)
        assert calculate_model_electron_frac(pl.LazyFrame({neutroncolumn: [1.0], "mass_g": [1.0]})) is None

    for nitrogencolumn in ("X_n14", "X_N14"):
        dfmodel = pl.LazyFrame({nitrogencolumn: [1.0], "mass_g": [1.0]})
        assert calculate_model_electron_frac(dfmodel) == pytest.approx(0.5)


def test_energyfiles_from_trajectory(trajectory_copy: Path) -> None:
    """Integrating a trajectory's heating rate must give a positive total energy."""
    thermofile = trajectory_copy / "energy_thermo.dat"
    with tarfile.open(trajectory_copy / "109215.tar.xz", "r:*") as tarfilehandle:
        memberfile = tarfilehandle.extractfile("./Run_rprocess/energy_thermo.dat")
        assert memberfile is not None
        thermofile.write_bytes(memberfile.read())
    dfthermo = at.inputmodel.energyinputfiles.read_trajectory_thermo(thermofile)
    assert dfthermo["time/s"].to_numpy().min() >= 1.0, "the unphysical sub-second Qdot values must be dropped"

    dftimes_and_rate, e_tot = at.inputmodel.energyinputfiles.energy_from_rprocess_calculation(dfthermo)
    assert e_tot > 0.0
    assert dftimes_and_rate["rate"].max() == pytest.approx(1.0)


def write_2d_model(
    modeldir: Path,
    ncoordgridrcyl: int,
    ncoordgridz: int,
    vmax_cmps: float,
    t_model_days: float,
    zshift: float = 0.0,
    x_ni56_upper: float = 0.4,
    firstcellid: int = 1,
) -> Path:
    """Write a 2D cylindrical model.txt whose cell midpoints follow the ARTIS grid definition.

    The cells with a negative z take a Ni56 mass fraction of 0.4, and the cells with a positive z take
    x_ni56_upper. A test that gives a different x_ni56_upper can then find the half of the model that a
    selection kept.
    """
    t_model_s = t_model_days * at.constants.day_to_s
    wid_init_rcyl = vmax_cmps * t_model_s / ncoordgridrcyl
    wid_init_z = 2 * vmax_cmps * t_model_s / ncoordgridz

    x_ni56_lower = 0.4
    lines = [f"{ncoordgridrcyl} {ncoordgridz}", str(t_model_days), f"{vmax_cmps:.4e}"]
    for modelgridindex in range(ncoordgridrcyl * ncoordgridz):
        n_r = modelgridindex % ncoordgridrcyl
        n_z = modelgridindex // ncoordgridrcyl
        pos_rcyl_mid = wid_init_rcyl * n_r + 0.5 * wid_init_rcyl
        pos_z_mid = -vmax_cmps * t_model_s + wid_init_z * n_z + 0.5 * wid_init_z + zshift
        x_ni56 = x_ni56_upper if pos_z_mid > 0 else x_ni56_lower
        lines.append(
            f"{modelgridindex + firstcellid} {pos_rcyl_mid:.6e} {pos_z_mid:.6e} 1.0e-10 0.5 {x_ni56} 0.05 0.03 0.02"
        )

    modelfile = modeldir / "model.txt"
    modelfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return modelfile


def test_scan_modeldata_2d(tmp_path: Path) -> None:
    """A 2D cylindrical model must be read with the right grid metadata and cell positions."""
    ncoordgridrcyl, ncoordgridz = 4, 6
    vmax_cmps, t_model_days = 1.0e9, 1.0
    modelfile = write_2d_model(tmp_path, ncoordgridrcyl, ncoordgridz, vmax_cmps, t_model_days)

    dfmodel, modelmeta = at.inputmodel.scan_modeldata(modelfile)

    assert modelmeta["dimensions"] == 2
    assert modelmeta["ncoordgridrcyl"] == ncoordgridrcyl
    assert modelmeta["ncoordgridz"] == ncoordgridz
    assert modelmeta["npts_model"] == ncoordgridrcyl * ncoordgridz
    assert math.isclose(modelmeta["vmax_cmps"], vmax_cmps)

    t_model_s = t_model_days * at.constants.day_to_s
    assert math.isclose(modelmeta["wid_init_rcyl"], vmax_cmps * t_model_s / ncoordgridrcyl)
    assert math.isclose(modelmeta["wid_init_z"], 2 * vmax_cmps * t_model_s / ncoordgridz)

    dfcollect = dfmodel.collect()
    assert dfcollect.height == ncoordgridrcyl * ncoordgridz
    assert dfcollect["modelgridindex"].to_list() == list(range(ncoordgridrcyl * ncoordgridz))
    # innermost cell of the lowest z row sits half a cell width from the axis and from the -z boundary
    assert dfcollect.item(0, "pos_rcyl_mid") == pytest.approx(0.5 * modelmeta["wid_init_rcyl"], rel=1e-5)
    assert dfcollect.item(0, "pos_z_mid") == pytest.approx(
        -vmax_cmps * t_model_s + 0.5 * modelmeta["wid_init_z"], rel=1e-5
    )


def test_model_header_comments_round_trip(tmp_path: Path) -> None:
    """Keep a user comment that starts as a line of the writer does.

    The reader must drop the lines that the writer adds again.
    """
    ncoordgridrcyl, ncoordgridz = 4, 6
    sourcefolder = tmp_path / "source"
    sourcefolder.mkdir()
    modelfile = write_2d_model(sourcefolder, ncoordgridrcyl, ncoordgridz, vmax_cmps=1.0e9, t_model_days=1.0)
    dfmodel, modelmeta = at.inputmodel.scan_modeldata(modelfile)
    # a comment of a user can start with the same words as a line of the writer
    usercomments = ["created: by hand from a test model", "column units: calibrated by hand"]
    modelmeta["headercommentlines"] = usercomments.copy()

    at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta=modelmeta)

    _, modelmeta_saved = at.inputmodel.scan_modeldata(tmp_path)
    assert modelmeta_saved["headercommentlines"] == usercomments
    assert modelmeta_saved["ncoordgridrcyl"] == ncoordgridrcyl
    assert modelmeta_saved["ncoordgridz"] == ncoordgridz
    assert math.isclose(modelmeta_saved["t_model_init_days"], 1.0)
    assert math.isclose(modelmeta_saved["vmax_cmps"], 1.0e9)


def test_scan_modeldata_2d_rejects_misplaced_cells(tmp_path: Path) -> None:
    """Cell midpoints inconsistent with vmax and the grid size must be rejected rather than read silently."""
    ncoordgridrcyl, ncoordgridz = 4, 6
    vmax_cmps, t_model_days = 1.0e9, 1.0
    wid_init_z = 2 * vmax_cmps * t_model_days * at.constants.day_to_s / ncoordgridz
    # shift every cell by one and a half cell widths along z, which no cell centre can be
    modelfile = write_2d_model(tmp_path, ncoordgridrcyl, ncoordgridz, vmax_cmps, t_model_days, zshift=1.5 * wid_init_z)

    with pytest.raises(ValueError, match="pos_z_mid"):
        at.inputmodel.scan_modeldata(modelfile)


@pytest.mark.parametrize("density", ["", "Density\n1e-10 0\n", "Density\n1e-10 nan\n"])
def test_fromcmfgen_requires_a_density_for_each_shell(tmp_path: Path, density: str) -> None:
    from artistools.inputmodel.fromcmfgen.rd_cmfgen import rd_sn_hydro_data

    snapshot = tmp_path / "SN_HYDRO_DATA"
    snapshot.write_text(
        "Number of data points: 2\nNumber of mass fractions: 1\nNumber of isotopes: 1\nTime(days) since explosion: 1\n"
        f"Radius grid\n2 1\nTemperature\n1 1\n{density}Atom density\n2 2\nElectron density\n2 2\n"
        "HE mass fraction\n1 1\nHE 4 mass fraction\n1 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Density"):
        rd_sn_hydro_data(str(snapshot))


def test_fromcmfgen_writes_named_columns(tmp_path: Path) -> None:
    """The CMFGEN converter must resolve isotopes by name, not by a snapshot-specific column index.

    CMFGEN's isotope table holds Fe52 and Cr48 at the indices the original writer labelled cr48frac and
    v48frac, so the values were right but the names were not. Writing through save_modeldata by column name
    means the reader's X_Fe52/X_Cr48 slots are filled from the Fe52/Cr48 isotopes by construction.
    """
    from artistools.inputmodel.fromcmfgen import convert_to_artis as cmfgen

    nd = 3
    specnames = ["OXY", "CHRO", "IRON", "COB", "NICK", "BAR"]
    isonames = ["CHRO", "IRON", "COB", "NICK"]
    massnumbers = [48, 52, 56, 56]

    snapshot = {
        "nd": nd,
        "time": 1.3,
        "spec": specnames,
        "iso": isonames,
        "aiso": np.array(massnumbers),
        "rad": np.array([1.0, 2.0, 3.0]),
        "dens": np.array([1e-10, 1e-11, 1e-12]),
        "dmass": np.ones(nd),
        "specfrac": np.array([[0.5, 0.1, 0.2, 0.05, 0.1, 0.05]] * nd),
        "isofrac": np.array([[0.011, 0.022, 0.033, 0.044]] * nd),
    }

    contributions = tmp_path / "gridcontributions.txt.zst"
    contributions.write_bytes(b"old model")
    with mock.patch.object(cmfgen, "rd_sn_hydro_data", return_value=snapshot):
        cmfgen.main(argsraw=["-snapshot", "unused", "-o", str(tmp_path), "--force"])
    assert not contributions.exists()

    dfmodel, modelmeta = at.scan_modeldata(tmp_path)
    dfmodel = dfmodel.collect()

    assert modelmeta["npts_model"] == nd
    assert np.isclose(modelmeta["t_model_init_days"], 1.3)

    # each isotope must reach the column named after it, not the one that shares its table position
    assert np.allclose(dfmodel["X_Cr48"].to_numpy(), 0.011, rtol=1e-4)
    assert np.allclose(dfmodel["X_Fe52"].to_numpy(), 0.022, rtol=1e-4)
    assert np.allclose(dfmodel["X_Co56"].to_numpy(), 0.033, rtol=1e-4)
    assert np.allclose(dfmodel["X_Ni56"].to_numpy(), 0.044, rtol=1e-4)

    # Cr, Fe, Co, Ni and Ba are all Z > 20, so the iron-group fraction is their sum
    assert np.allclose(dfmodel["X_Fegroup"].to_numpy(), 0.1 + 0.2 + 0.05 + 0.1 + 0.05, rtol=1e-4)

    dfabund = at.inputmodel.scan_initelemabundances(tmp_path).collect()
    assert np.allclose(dfabund["X_O"].to_numpy(), 0.5, rtol=1e-4)
    assert np.allclose(dfabund["X_Fe"].to_numpy(), 0.2, rtol=1e-4)
    # Ba is folded into X_Fegroup and gets no element column
    assert "X_Ba" not in dfabund.columns

    # sn3d would read the Ye.txt of an earlier model for the new cells
    (tmp_path / "Ye.txt").write_text("3\n1 0.1\n2 0.1\n3 0.1\n", encoding="utf-8")
    with mock.patch.object(cmfgen, "rd_sn_hydro_data", return_value=snapshot), pytest.raises(SystemExit):
        cmfgen.main(argsraw=["-snapshot", "unused", "-o", str(tmp_path), "--force"])


def test_energyfiles_plotrate_makes_the_output_folder(tmp_path: Path) -> None:
    """A -o path that has no file extension names a folder, which the command makes.

    The path went to save_or_show as it came, thus the command wrote a file that had the name of the
    folder and no extension.
    """
    outfolder = tmp_path / "plots"
    at.inputmodel.energyinputfiles.main(argsraw=[], action="plotrate", modelpath=modelpath, outputfile=str(outfolder))

    assert outfolder.is_dir(), "the command must make the folder that -o names"
    assert (outfolder / "energyfiles_plotrate.pdf").is_file(), f"no plot in {list(outfolder.iterdir())}"


def test_make1dmodelfromaxis(tmp_path: Path) -> None:
    """--no-makefromcone samples the cells along the axis, and both axis directions agree.

    The positive-axis branch renamed the inner cell edge to vel_r_max_kmps and dropped the cell
    with pos_min == 0. Thus the velocity of each shell was low by one cell width. The branch also
    read args.t_model, which only the cone branch set, and passed a list of paths to scan_modeldata.
    """
    _, modelmeta3d = at.inputmodel.scan_modeldata(modelpath_3d)
    outdirs = {}
    for axis in ("+z", "-z"):
        outdir = tmp_path / f"axis_{axis[1]}_{'pos' if axis[0] == '+' else 'neg'}"
        outdir.mkdir()
        at.inputmodel.slice1dfromconein3dmodel.main(
            argsraw=[], modelpath=[modelpath_3d], outputpath=outdir, axis=axis, makefromcone=False
        )
        outdirs[axis] = outdir

    dfpos = at.inputmodel.scan_modeldata(outdirs["+z"] / "model_1d.txt")[0].collect()
    dfneg = at.inputmodel.scan_modeldata(outdirs["-z"] / "model_1d.txt")[0].collect()

    ncells_along_axis = int(modelmeta3d["ncoordgrid"]) // 2
    assert dfpos.height == ncells_along_axis
    assert dfneg.height == ncells_along_axis

    # the outer velocity of the outermost shell is the maximum velocity of the model
    vmax_kmps = modelmeta3d["vmax_cmps"] / 1.0e5
    assert np.isclose(dfpos["vel_r_max_kmps"].item(-1), vmax_kmps, rtol=1e-4)

    assert np.allclose(dfpos["vel_r_max_kmps"], dfneg["vel_r_max_kmps"], rtol=1e-6)


def test_profile_along_axis_takes_the_middle_cell_by_index() -> None:
    """For an odd cell count, the profile takes the middle cell of each other axis, also after a float rounding.

    The function took the lower edge with the smallest magnitude. The rounding of -dx/2 and +dx/2 then
    selected the cells from +dx/2 to 3dx/2, which do not hold the axis.
    """
    from artistools.inputmodel.slice1dfromconein3dmodel import get_profile_along_axis

    loweredges = [-1.5, -0.5000001, 0.4999999]
    dfmodel = pl.DataFrame(
        [
            {"pos_x_min": x, "pos_y_min": y, "pos_z_min": z}
            for z, y, x in itertools.product(loweredges, loweredges, loweredges)
        ],
        schema=dict.fromkeys(("pos_x_min", "pos_y_min", "pos_z_min"), pl.Float32),
    )
    args = argparse.Namespace(sliceaxis="z", other_axis1="x", other_axis2="y", positive_axis=False)

    dfprofile = get_profile_along_axis(dfmodel, args)

    assert dfprofile.height == 2
    assert np.allclose(dfprofile["pos_x_min"], -0.5, rtol=1e-6)
    assert np.allclose(dfprofile["pos_y_min"], -0.5, rtol=1e-6)


def test_from_e2e_model_interpolation_weights_of_an_empty_cell() -> None:
    """A cell that both models leave empty gets a weight of zero for each model, and not a NaN.

    The weight was a plain quotient of the density of one model and the combined density. That gave
    0/0 for such a cell, and the NaN went into each isotope column and into model.txt.
    """
    from artistools.inputmodel.from_e2e_model import get_model_interpolation_weights

    dfweights = get_model_interpolation_weights(dens_3D=pl.Series([2.0, 0.0]), dens_2D=pl.Series([6.0, 0.0]))

    assert not any(dfweights.select(cs.float().is_nan().any()).row(0))
    assert dfweights["rho"].to_list() == [8.0, 0.0]
    assert dfweights["beta_3D"].to_list() == [0.25, 0.0]
    assert dfweights["beta_2D"].to_list() == [0.75, 0.0]


def test_from_e2e_model_2d_equatorial_symmetry_contributions_name_the_cells_with_mass(tmp_path: Path) -> None:
    """The particle contributions of a 2D model with equatorial symmetry must name the cells of both halves.

    The contributions numbered the rows of the half grid from the equator, but the model reflects that grid in z.
    Thus every contribution named a cell below the equator, which was not its mirror cell, and the upper half had none.
    The fractions took the weights of the density, thus the particles of a cell near the axis gave another composition.
    """
    from artistools.inputmodel.from_e2e_model import get_grid
    from artistools.inputmodel.from_e2e_model import t_model_init_s
    from artistools.inputmodel.from_e2e_model import z_reflect

    rng = np.random.default_rng(seed=1)
    ntraj = 40
    ntimes = 8
    datpath = tmp_path / "e2emodel.npz"
    isopath = tmp_path / "iso_table.npy"
    numberfractions = rng.uniform(0.01, 0.2, size=(ntraj, 2))
    # every polar angle is below pi / 2, thus the model takes equatorial symmetry
    np.savez(
        datpath,
        pos=np.column_stack([rng.uniform(0.05, 0.3, ntraj), rng.uniform(0.2, 1.4, ntraj)]),
        idx=np.arange(1, ntraj + 1, dtype=float),
        state=np.zeros(ntraj),
        mass=np.full(ntraj, 1e-3),
        qdot=np.full((ntraj, ntimes), 1e10),
        hnuloss=np.zeros((ntraj, ntimes)),
        time=np.linspace(0.0, 2.0 * t_model_init_s, ntimes),
        nz=numberfractions,
        t5out=np.column_stack([np.zeros((ntraj, 4)), np.full(ntraj, 0.3)]),
    )
    np.save(isopath, np.array([[2.0, 2.0], [30.0, 26.0]]))

    _rgrid, _zgrid, rhoint, xint, _iso, _q, _ye, eqsymfac, dfcontribs = get_grid(
        datpath,
        isopath,
        0.4,
        model_dim=2,
        grid_dims=np.array([4, 8]),
        nodynej=False,
        nohmns=False,
        notorus=False,
        no_nu_trapping=False,
    )

    assert eqsymfac == 2
    # map_to_artis reflects the half grid in z, and the cell numbers follow that full grid in Fortran order
    rhofull = z_reflect(rhoint).flatten(order="F")
    cellswithmass = {int(index) + 1 for index in np.nonzero(rhofull > 0.0)[0]}
    assert set(dfcontribs["cellindex"].to_list()) == cellswithmass

    # the mass numbers of the two isotopes are 4 and 56
    particlemassfractions = numberfractions[dfcontribs["particleid"].to_numpy() - 1] * np.array([4.0, 56.0])
    for isotope, massfractions in enumerate(xint):
        cellmassfractions = np.bincount(
            dfcontribs["cellindex"].to_numpy() - 1,
            weights=dfcontribs["frac_of_cellmass"].to_numpy() * particlemassfractions[:, isotope],
            minlength=rhofull.size,
        )
        assert np.allclose(cellmassfractions, z_reflect(massfractions).flatten(order="F"), rtol=1e-6, atol=0.0)


@pytest.mark.parametrize(("ncoordgrid", "isaligned"), [(None, True), ((25, 40, 128), False)])
def test_spherical_cells_each_lie_in_one_direction_bin(
    ncoordgrid: tuple[int, int, int] | None, isaligned: bool
) -> None:
    """Each cell of the default spherical3d grid is in one viewing-direction bin, and a grid of 128 phi cells is not.

    The grid and the bins measure theta from +z and phi from +x towards +y. The test bins points
    near the corners of each cell with the bin code of the packets. A point at 2 % of a cell width from an edge stays
    clear of the Float32 rounding of phi.
    """
    from artistools.inputmodel.maptogrid import get_spherical_grid_edges
    from artistools.inputmodel.maptogrid import NCOORDGRID_DEFAULTS

    shape = NCOORDGRID_DEFAULTS["spherical3d"] if ncoordgrid is None else ncoordgrid
    _, costheta_edges, phi_edges = get_spherical_grid_edges(1.0, *shape)
    fractions = np.array([0.02, 0.5, 0.98])
    costhetapoints = costheta_edges[:-1, np.newaxis] + np.diff(costheta_edges)[:, np.newaxis] * fractions
    phipoints = phi_edges[:-1, np.newaxis] + np.diff(phi_edges)[:, np.newaxis] * fractions
    ncostheta, nphi = len(costheta_edges) - 1, len(phi_edges) - 1
    icostheta, ipointcostheta, iphi, ipointphi = np.meshgrid(
        np.arange(ncostheta), np.arange(3), np.arange(nphi), np.arange(3), indexing="ij"
    )
    costheta = costhetapoints[icostheta, ipointcostheta].ravel()
    phi = phipoints[iphi, ipointphi].ravel()
    sintheta = np.sqrt(1.0 - costheta**2)
    dfpoints = at.packets.bin_packet_directions_polars(
        pl.DataFrame({
            "cell": (icostheta + ncostheta * iphi).ravel(),
            "dirx": sintheta * np.cos(phi),
            "diry": sintheta * np.sin(phi),
            "dirz": costheta,
        })
    ).collect()
    nbinsofcell = dfpoints.group_by("cell").agg(pl.col("dirbin").n_unique().alias("nbins"))["nbins"]
    assert (nbinsofcell.max() == 1) == isaligned
    assert dfpoints["dirbin"].n_unique() == at.misc.get_viewingdirectionbincount()


def test_cell_width_lines_give_the_widths_of_the_uniform_costheta_cells() -> None:
    """The log gives the widths in theta of the cells at the equator and at a pole of the uniform cos(theta) edges.

    With 35 cells, the equatorial cell goes from cos(theta) = -1/35 to 1/35, and a polar cell from 1 - 2/35 to 1.
    """
    from artistools.inputmodel.maptogrid import get_cell_width_lines

    lines = get_cell_width_lines("spherical3d", (50, 35, 70), 1000.0, "km")
    equatorwidth = 1000.0 * 2.0 * math.asin(1.0 / 35)
    polewidth = 1000.0 * math.acos(1.0 - 2.0 / 35)
    assert lines[0].startswith("Cell widths: 20 km in r")
    assert f"{equatorwidth:.3g} km" in lines[1]
    assert f"{polewidth:.3g} km" in lines[1]
    assert f"{1000.0 * 2.0 * math.pi / 70:.3g} km" in lines[2]
    assert lines[3].endswith("cell width 40 km")


def test_from_e2e_model_3d_grid_takes_the_arguments(tmp_path: Path) -> None:
    """The 3D grid of the map comes from -vmax_on_c and --ncoordgrid.

    The 3D branch held vminr, vmaxr, nvr = -0.5, 0.5, 50, thus the arguments had no effect, and a
    grid size other than 50 stopped with a broadcast error.
    """
    from artistools.constants import C_cm_per_s
    from artistools.inputmodel.from_e2e_model import get_grid
    from artistools.inputmodel.from_e2e_model import t_model_init_s

    rng = np.random.default_rng(seed=1)
    ntraj = 4
    ntimes = 8
    datpath = tmp_path / "e2emodel.npz"
    isopath = tmp_path / "iso_table.npy"
    np.savez(
        datpath,
        pos=np.column_stack([np.array([0.10, 0.15, 0.20, 0.25]), np.array([0.5, 1.0, 2.0, 2.5])]),
        idx=np.arange(1, ntraj + 1, dtype=float),
        state=np.array([-1.0, 0.0, 0.0, 1.0]),
        mass=np.full(ntraj, 1e-3),
        qdot=np.full((ntraj, ntimes), 1e10),
        hnuloss=np.zeros((ntraj, ntimes)),
        time=np.linspace(0.0, 2.0 * t_model_init_s, ntimes),
        nz=rng.uniform(0.01, 0.2, size=(ntraj, 2)),
        t5out=np.column_stack([np.zeros((ntraj, 4)), np.full(ntraj, 0.3)]),
    )
    np.save(isopath, np.array([[2.0, 2.0], [30.0, 26.0]]))

    vmax_on_c = 0.4
    ncells = 6
    x3d_min, _y3d_min, z3d_min, rhoint, xint, _iso, _q, _ye, _bs, eqsymfac, _dfcontribs = get_grid(
        datpath,
        isopath,
        vmax_on_c,
        model_dim=3,
        grid_dims=np.array([ncells, ncells, ncells]),
        nodynej=False,
        nohmns=False,
        notorus=False,
        no_nu_trapping=False,
    )

    assert eqsymfac == 1
    assert rhoint.shape == (ncells, ncells, ncells)
    assert xint.shape == (2, ncells, ncells, ncells)

    # the cell edges span -vmax to +vmax, thus the smallest left edge is -vmax and the largest is
    # one cell width below +vmax
    xmax_cm = vmax_on_c * C_cm_per_s * t_model_init_s
    wid_cm = 2.0 * xmax_cm / ncells
    assert np.isclose(x3d_min.min(), -xmax_cm, rtol=1e-10)
    assert np.isclose(x3d_min.max(), xmax_cm - wid_cm, rtol=1e-10)
    assert np.isclose(z3d_min.min(), -xmax_cm, rtol=1e-10)
    assert np.amax(rhoint) > 0.0

    # an odd count in x or y puts a cell centre on the symmetry axis, where the mapping divides by
    # the cylindrical radius. The command must reject such a grid with a message
    with pytest.raises(ValueError, match="must be even"):
        get_grid(
            datpath,
            isopath,
            vmax_on_c,
            model_dim=3,
            grid_dims=np.array([5, 6, 6]),
            nodynej=False,
            nohmns=False,
            notorus=False,
            no_nu_trapping=False,
        )


def test_maketardismodel_maxatomicnumber_from_command_line(tmp_path: Path) -> None:
    """-maxatomicnumber reads an integer from the command line.

    The argument had no type, thus the command compared a string with an integer and stopped with
    TypeError before this test existed.
    """
    at.inputmodel.to_tardis.main(argsraw=["-inputpath", str(modelpath), "-o", str(tmp_path), "-maxatomicnumber", "26"])

    csvypath = tmp_path / f"{at.get_model_name(modelpath)}.csvy"
    assert csvypath.is_file()
    csvytext = csvypath.read_text(encoding="utf-8")
    assert csvytext.startswith("---\n")
    assert "velocity,density,t_rad,dilution_factor" in csvytext
    assert "Fe" in csvytext
    assert "Co" not in csvytext
    assert "Ni" not in csvytext


def test_tardis_model_holds_the_inner_edge_and_each_artis_shell(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The TARDIS model starts at the inner edge of the innermost ARTIS shell, and it holds each shell.

    TARDIS reads the velocity of the first row of the CSV part as the inner edge of the innermost shell. It discards
    the cell values of that row. The file had one row for each shell, thus TARDIS lost the innermost shell. The model
    of one shell gave no shell.

    TARDIS also takes the first velocity as its inner boundary, and a boundary at 0 km/s has the radius 0. The command
    gave no message about the key v_inner_boundary, which TARDIS then needs.
    """
    import yaml

    at.inputmodel.to_tardis.main(argsraw=[str(modelpath), "-o", str(tmp_path)])
    assert "v_inner_boundary" in capsys.readouterr().out

    csvytext = (tmp_path / f"{at.get_model_name(modelpath)}.csvy").read_text(encoding="utf-8")
    _, yamltext, csvtext = csvytext.split("---\n")
    dfcsv = pl.read_csv(csvtext.encode())
    assert [field["name"] for field in yaml.safe_load(yamltext)["datatype"]["fields"]] == dfcsv.columns
    assert dfcsv["velocity"].to_list() == pytest.approx([0.0, 8000.0], rel=1e-6)

    dfartis = get_derived_modeldata(modelpath, get_elemabundances=True)[0].collect()
    elementcols = dfcsv.columns[4:]
    assert "Ni" in elementcols
    # the second row gives the density and the composition of the shell from 0 to 8000 km/s
    assert dfcsv["density"][1] == pytest.approx(dfartis["rho"][0], rel=1e-4)
    for element in elementcols:
        assert dfcsv[element][1] == pytest.approx(dfartis[f"X_{element}"][0], rel=1e-4, abs=1e-12), element
    # TARDIS discards the cell values of the first row, and the file gives them the values of the innermost shell
    pltest.assert_frame_equal(dfcsv.drop("velocity").head(1), dfcsv.drop("velocity").slice(1, 1))


@pytest.mark.parametrize("formatversion", [1, 2])
def test_tardis_nuclear_abundances_keep_the_mass_of_each_element(tmp_path: Path, formatversion: int) -> None:
    """--abundtype nuclear gives each nuclide column, and an element column for the rest of each element.

    The file held the nuclide columns alone: Ni56, Co56, Fe52, and Cr48 for test-classicmode_1d. These hold 53 % of
    the mass. TARDIS normalises each shell to 1, thus an outer shell of 44 % O and 22 % C became 99.8 % Cr48.
    """
    classicmodelpath = testdatapath / "test-classicmode_1d"
    lzmodel, modelmeta = at.inputmodel.scan_modeldata(classicmodelpath)
    dfmodel = at.inputmodel.add_derived_cols_to_modeldata(lzmodel, modelmeta=modelmeta).collect()
    dfelabundances = at.inputmodel.scan_initelemabundances(classicmodelpath).collect()
    elementsums = dfelabundances.select(pl.sum_horizontal(cs.starts_with("X_"))).to_series().to_numpy()
    if formatversion == 1:
        tardismodelpath = classicmodelpath
    else:
        # the same model in format version 2, which holds the remainder of each element in its otherstable columns
        tardismodelpath = tmp_path / "formatversion2"
        at.inputmodel.save_modeldata(
            lzmodel.drop("modelgridindex").with_columns(pl.col("inputcellid") - 1),
            outpath=tardismodelpath,
            modelmeta=modelmeta | {"formatversion": 2},
            dfelabundances=dfelabundances.with_columns(pl.col("inputcellid") - 1),
        )
        lzmodel, modelmeta = at.inputmodel.scan_modeldata(tardismodelpath)
        assert modelmeta["formatversion"] == 2
        dfmodel = at.inputmodel.add_derived_cols_to_modeldata(lzmodel, modelmeta=modelmeta).collect()

    at.inputmodel.to_tardis.main(argsraw=[str(tardismodelpath), "-o", str(tmp_path), "--abundtype", "nuclear", "-f"])
    csvytext = (tmp_path / f"{at.get_model_name(tardismodelpath)}.csvy").read_text(encoding="utf-8")
    # the first row of the CSV part is a copy of the innermost shell
    dfcsv = pl.read_csv(csvytext.split("---\n")[2].encode()).slice(1)
    filesums = dfcsv.select(pl.sum_horizontal(pl.all().exclude("velocity", "density", "t_rad", "dilution_factor")))
    # the file gives each value with 5 significant digits
    np.testing.assert_allclose(filesums.to_series(), elementsums, rtol=1e-4)
    np.testing.assert_allclose(dfcsv["Ni56"], dfmodel["X_Ni56"], rtol=1e-4, atol=0.0)

    from artistools.inputmodel.to_tardis import get_massfraction_columns

    dfmassfracs = get_massfraction_columns(
        dfmodel, nuclear=True, maxatomicnumber=92, dfelabundances=dfelabundances if formatversion == 1 else None
    )
    np.testing.assert_allclose(dfmassfracs.select(pl.sum_horizontal(pl.all())).to_series(), elementsums, rtol=1e-6)
    assert {"Ni56", "Co56", "Fe52", "Cr48", "O", "C", "Ni"} <= set(dfmassfracs.columns)

    # the maximum atomic number applies to the element columns and to the nuclide columns
    ironcolumns = get_massfraction_columns(
        dfmodel, nuclear=True, maxatomicnumber=26, dfelabundances=dfelabundances if formatversion == 1 else None
    ).columns
    assert {"Fe52", "Fe"} <= set(ironcolumns)
    assert not {"Co56", "Co", "Ni56", "Ni"} & set(ironcolumns)


def test_an_unreadable_model_cache_is_not_deleted(tmp_path: Path) -> None:
    """A rejected cache must stay in place, because a rival process possibly replaced it.

    The reader deleted an unreadable file with a bare unlink, outside the identity rule of
    write_parquet_atomic. That unlink can remove the fresh cache that a rival process installed.
    """
    from artistools.inputmodel.core import scan_parquet_cache

    parquetfilepath = tmp_path / "model.txt.parquet.tmp"
    parquetfilepath.write_bytes(b"not parquet")

    assert scan_parquet_cache(parquetfilepath, 1.0, textsource_size=11, textsource_compression="") is None
    assert parquetfilepath.is_file(), "the unreadable cache must stay for the identity-checked rewrite"


def test_downscale_mass_fractions_matches_cell_loop() -> None:
    """The reshape and sum must give the same result as a loop over the cells of each block."""
    from artistools.inputmodel.downscale3dgrid import downscale_cell_sums
    from artistools.inputmodel.downscale3dgrid import downscale_mass_fractions

    rng = np.random.default_rng(seed=3)
    grid, merge, nabund = 6, 3, 4
    smallgrid = grid // merge
    rho = rng.uniform(0.0, 1.0, size=(grid, grid, grid))
    rho[:merge, :merge, :merge] = 0.0
    massfracs = rng.uniform(0.0, 1.0, size=(grid, grid, grid, nabund))

    rho_small_expected = np.zeros((smallgrid, smallgrid, smallgrid))
    massfracs_small_expected = np.zeros((smallgrid, smallgrid, smallgrid, nabund))
    for x, y, z in itertools.product(range(smallgrid), repeat=3):
        for xx, yy, zz in itertools.product(range(merge), repeat=3):
            rho_cell = rho[x * merge + xx, y * merge + yy, z * merge + zz]
            rho_small_expected[x, y, z] += rho_cell
            massfracs_small_expected[x, y, z, :] += massfracs[x * merge + xx, y * merge + yy, z * merge + zz] * rho_cell
        if rho_small_expected[x, y, z] > 0:
            massfracs_small_expected[x, y, z, :] /= rho_small_expected[x, y, z]

    assert np.allclose(downscale_cell_sums(rho, merge), rho_small_expected, rtol=1e-12, atol=0.0)
    assert np.allclose(downscale_mass_fractions(massfracs, rho, merge), massfracs_small_expected, rtol=1e-12, atol=0.0)
    assert np.all(downscale_mass_fractions(massfracs, rho, merge)[0, 0, 0] == 0)


def test_remap_mass_weighted_quantity_matches_cell_loop() -> None:
    """The reshape to the merge axes must give the same result as the loop over the fine cells of each coarse cell."""
    from artistools.inputmodel.from_e2e_model import remap_mass_weighted_quantity

    rng = np.random.default_rng(seed=5)
    red_fact, n_r_new, n_z_new = 2, 3, 4
    n_r_old, n_z_old = red_fact * n_r_new, red_fact * n_z_new
    delta_r, delta_z = 1.5, 1.5
    dfmodel = pl.DataFrame({
        "mass_g": rng.uniform(1.0, 2.0, size=n_r_old * n_z_old),
        "Ye": rng.uniform(0.1, 0.5, size=n_r_old * n_z_old),
    })

    expected_rho = np.zeros(n_r_new * n_z_new)
    expected_ye = np.zeros(n_r_new * n_z_new)
    for new_z in range(1, n_z_new + 1):
        for new_r in range(1, n_r_new + 1):
            old_r_indices = np.arange(red_fact * (new_r - 1) + 1, red_fact * new_r + 1)
            old_z_indices = np.arange(red_fact * (new_z - 1), red_fact * new_z) * n_r_old
            old_idxs = np.add.outer(old_r_indices, old_z_indices).flatten() - 1
            masses = dfmodel["mass_g"].to_numpy()[old_idxs]
            new_cell_idx = new_r + n_r_new * (new_z - 1)
            r_i, r_o = (new_r - 1) * delta_r, new_r * delta_r
            expected_rho[new_cell_idx - 1] = masses.sum() / (np.pi * (r_o**2 - r_i**2) * delta_z)
            expected_ye[new_cell_idx - 1] = np.average(dfmodel["Ye"].to_numpy()[old_idxs], weights=masses)

    remap_args = (red_fact, n_r_new, n_z_new, n_r_old, delta_r, delta_z)
    assert np.allclose(remap_mass_weighted_quantity(dfmodel, "mass_g", *remap_args), expected_rho, rtol=1e-12, atol=0.0)
    assert np.allclose(remap_mass_weighted_quantity(dfmodel, "Ye", *remap_args), expected_ye, rtol=1e-12, atol=0.0)


def test_remap_mass_weighted_quantity_gives_zero_for_an_empty_coarse_cell() -> None:
    """A coarse cell in the empty corner of a model holds no mass, thus its average is zero and not an error."""
    from artistools.inputmodel.from_e2e_model import remap_mass_weighted_quantity

    red_fact, n_r_new, n_z_new = 2, 2, 1
    n_r_old = red_fact * n_r_new
    masses = np.array([0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 1.0, 1.0])
    dfmodel = pl.DataFrame({"mass_g": masses, "Ye": np.array([0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4])})

    ye = remap_mass_weighted_quantity(dfmodel, "Ye", red_fact, n_r_new, n_z_new, n_r_old, 1.0, 1.0)

    assert ye[0] == 0
    assert ye[1] == pytest.approx((0.3 * 1.0 + 0.4 * 3.0 + 0.3 * 1.0 + 0.4 * 1.0) / 6.0)


@pytest.mark.parametrize(("ngrid_rcyl", "ngrid_z"), [(4, 8), (4, 4)])
def test_merge_neighbour_cells_keeps_the_mass_of_each_element(ngrid_rcyl: int, ngrid_z: int) -> None:
    """The merge of the cells of a 2D model keeps the total mass and the mass of each element.

    The merge took the element columns from Z = 1 to 100, thus the abundances lost rutherfordium (Z = 104). An
    assertion stopped the merge of a grid with n_z different from 2 n_rcyl, which has cells that are not square.
    """
    from artistools.constants import C_cm_per_s
    from artistools.inputmodel.from_e2e_model import map_to_artis
    from artistools.inputmodel.from_e2e_model import merge_neighbour_cells
    from artistools.inputmodel.from_e2e_model import t_model_init_s

    vmax_on_c = 0.4
    rmax_cm = vmax_on_c * C_cm_per_s * t_model_init_s
    rmid = (np.arange(ngrid_rcyl) + 0.5) * rmax_cm / ngrid_rcyl
    zmid = -rmax_cm + (np.arange(ngrid_z) + 0.5) * 2.0 * rmax_cm / ngrid_z
    rgrid, zgrid = np.meshgrid(rmid, zmid, indexing="ij")
    rng = np.random.default_rng(seed=1)
    gridshape = (ngrid_rcyl, ngrid_z)
    rho = rng.uniform(1e-10, 2e-10, gridshape)
    xrf264 = rng.uniform(0.1, 0.9, gridshape)
    # the nuclides He4 and Rf264
    dfmodel, _, modelmeta, _ = map_to_artis(
        2,
        np.array(gridshape),
        vmax_on_c,
        rho,
        np.array([1.0 - xrf264, xrf264]),
        np.array([[2, 2], [160, 104]]),
        np.full(gridshape, 1e13),
        np.full(gridshape, 0.3),
        1,
        pos_t_s_grid_rad=rgrid,
        pos_t_s_grid_z=zgrid,
    )

    dfmerged, dfelmerged, modelmetamerged, _ = merge_neighbour_cells(
        dfmodel, modelmeta, 4, ngrid_rcyl, ngrid_z, vmax_on_c
    )

    def get_masses(dfcells: pl.DataFrame, meta: dict[str, t.Any], dfel: pl.DataFrame | None) -> tuple[float, float]:
        dfcells = at.inputmodel.add_derived_cols_to_modeldata(dfcells, modelmeta=meta).collect()
        rfmassfrac = dfcells["X_Rf264"] if dfel is None else dfel["X_Rf"]
        return float(dfcells["mass_g"].sum()), float((dfcells["mass_g"] * rfmassfrac).sum())

    assert dfmerged.height == ngrid_rcyl * ngrid_z // 4
    np.testing.assert_allclose(
        get_masses(dfmerged, modelmetamerged, dfelmerged), get_masses(dfmodel, modelmeta, None), rtol=1e-10
    )


def test_scan_modeldata_regenerates_a_cache_with_malformed_metadata(tmp_path: Path) -> None:
    """A cache with a current stamp but an unreadable modelmeta_json must be regenerated from model.txt."""
    modelfile = tmp_path / "model.txt"
    shutil.copy(at.firstexisting("model.txt", folder=modelpath, tryzipped=True), modelfile)

    dfmodel_expected, modelmeta_expected = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)

    # a cache whose stamps are current, thus only the malformed json can reject it
    parquetfile = tmp_path / "model.txt.parquet.tmp"
    at.misc.write_parquet_atomic(
        dfmodel_expected.collect(),
        parquetfile,
        metadata={
            "cacheversion": str(at.inputmodel.core.CACHEVERSION),
            "textsource_mtime": str(modelfile.stat().st_mtime),
            "modelmeta_json": "{this is not json",
        },
    )
    assert parquetfile.is_file()

    dfmodel, modelmeta = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)

    assert modelmeta == modelmeta_expected
    pltest.assert_frame_equal(dfmodel.collect(), dfmodel_expected.collect())


def test_describeinputmodel_prints_the_selected_cell(capsys: pytest.CaptureFixture[str]) -> None:
    """The -cell option must print the row of the cell, and not the plan of the query."""
    at.inputmodel.describeinputmodel.main(argsraw=[], modelpath=[modelpath], cell=0)

    output = capsys.readouterr().out
    assert "Selected single cell mgi 0:" in output
    assert "naive plan" not in output
    # the table has a header row and one row for the one cell
    tablelines = output.split("Selected single cell mgi 0:\n", 1)[1].splitlines()
    assert tablelines[0].startswith("inputcellid ")
    assert tablelines[1].split()[0] == "1"


def test_plotinitialcomposition_reads_the_model_folder_last(tmp_path: Path) -> None:
    """The model folder is the last positional argument, and rho is the default variable."""
    at.inputmodel.plotinitialcomposition.main(argsraw=["-o", str(tmp_path), str(modelpath_3d)])

    assert (tmp_path / "plotcomposition_rho.pdf").is_file()


def test_plotinitialcomposition_takes_a_zero_floor_value(tmp_path: Path) -> None:
    """A floor value of zero is a value, thus the colour scale must start there and not at the default."""
    import matplotlib.axes as mplax

    with mock.patch.object(mplax.Axes, "imshow", side_effect=mplax.Axes.imshow, autospec=True) as mockimshow:
        at.inputmodel.plotinitialcomposition.main(
            argsraw=["-modelpath", str(modelpath_3d), "-o", str(tmp_path), "-floorval", "0", "rho"]
        )

    assert mockimshow.call_args.kwargs["vmin"] == 0


def test_plotinitialcomposition_log_scale_takes_a_linear_floor_value(tmp_path: Path) -> None:
    """With --logcolorscale, the floor is a linear density, and the colour scale starts at its logarithm."""
    import matplotlib.axes as mplax

    with mock.patch.object(mplax.Axes, "imshow", side_effect=mplax.Axes.imshow, autospec=True) as mockimshow:
        at.inputmodel.plotinitialcomposition.main(
            argsraw=[
                "-modelpath",
                str(modelpath_3d),
                "-o",
                str(tmp_path),
                "-floorval",
                "1e-12",
                "--logcolorscale",
                "rho",
            ]
        )

    assert mockimshow.call_args.kwargs["vmin"] == pytest.approx(-12.0)

    # a floor of zero has no logarithm, thus it is an error and not a colour scale with vmin above vmax
    with pytest.raises(ValueError, match="must be positive"):
        at.inputmodel.plotinitialcomposition.main(
            argsraw=["-modelpath", str(modelpath_3d), "-o", str(tmp_path), "-floorval", "0", "--logcolorscale", "rho"]
        )


def test_model_reader_renames_the_cellye_column_of_an_old_model(tmp_path: Path) -> None:
    """An old model.txt names the electron fraction cellYe, and scan_modeldata returns the column as Ye."""
    dfmodel = pl.DataFrame({
        "inputcellid": [1, 2],
        "vel_r_max_kmps": [1000.0, 2000.0],
        "logrho": [-10.0, -11.0],
        "X_Fegroup": [1.0, 1.0],
        "X_Ni56": [0.5, 0.4],
        "X_Co56": [0.0, 0.0],
        "X_Fe52": [0.0, 0.0],
        "X_Cr48": [0.0, 0.0],
        "Ye": [0.3, 0.4],
    })
    at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta={"dimensions": 1, "t_model_init_days": 1.0})
    modelfile = decompress_file(tmp_path / "model.txt.zst")
    modeltext = modelfile.read_text(encoding="utf-8")
    assert " Ye\n" in modeltext
    modelfile.write_text(modeltext.replace(" Ye\n", " cellYe\n"), encoding="utf-8")

    lzdfmodel, _modelmeta = at.inputmodel.scan_modeldata(tmp_path)

    columns = lzdfmodel.collect_schema().names()
    assert "Ye" in columns
    assert "cellYe" not in columns
    assert lzdfmodel.select("Ye").collect().to_series().to_list() == pytest.approx([0.3, 0.4])


@pytest.mark.parametrize("sourcemodelpath", [modelpath, modelpath_3d])
def test_scan_modeldata_gives_only_the_file_columns(sourcemodelpath: Path) -> None:
    """Give only the file columns. A change to a file column then keeps each derived column current."""
    lzdfmodel_file, _ = at.inputmodel.core.scan_modelfile_text(sourcemodelpath / "model.txt")
    lzdfmodel, _ = at.inputmodel.scan_modeldata(sourcemodelpath)
    assert lzdfmodel.collect_schema().names() == [*lzdfmodel_file.collect_schema().names(), "modelgridindex"]


@pytest.mark.parametrize("sourcemodelpath", [modelpath, modelpath_3d])
def test_add_derived_cols_calculates_each_column_again(sourcemodelpath: Path) -> None:
    """A second call after a change to the density gives current values, and it adds no column."""
    lzdfmodel, modelmeta = get_derived_modeldata(sourcemodelpath)
    lzdfmodel_changed = lzdfmodel.with_columns(pl.col("rho") * 10.0)
    lzdfmodel_derivedagain = at.inputmodel.add_derived_cols_to_modeldata(lzdfmodel_changed, modelmeta=modelmeta)

    assert lzdfmodel_derivedagain.collect_schema().names() == lzdfmodel.collect_schema().names()
    mass_g = lzdfmodel.select(pl.sum("mass_g")).collect().item()
    # the mass_g of the changed dataframe is out of date, and the second derivation gives the current value
    assert lzdfmodel_changed.select(pl.sum("mass_g")).collect().item() == pytest.approx(mass_g)
    assert lzdfmodel_derivedagain.select(pl.sum("mass_g")).collect().item() == pytest.approx(10.0 * mass_g, rel=1e-5)


def test_add_derived_cols_recalculates_the_inner_velocity_of_a_1d_shell() -> None:
    """A change to the outer velocities must also change the inner velocities, which come from the row before."""
    modelmeta = {"dimensions": 1, "t_model_init_days": 1.0}
    dfmodel = pl.DataFrame({
        "inputcellid": [1, 2, 3],
        "vel_r_max_kmps": [1000.0, 2000.0, 3000.0],
        "logrho": [-10.0] * 3,
    })
    lzdfmodel = at.inputmodel.add_derived_cols_to_modeldata(dfmodel, modelmeta=modelmeta)
    lzdfmodel_stretched = at.inputmodel.add_derived_cols_to_modeldata(
        lzdfmodel.with_columns(pl.col("vel_r_max_kmps") * 2.0), modelmeta=modelmeta
    )
    dfvelocities = lzdfmodel_stretched.select("vel_r_min_kmps", "vel_r_max_kmps").collect()
    assert dfvelocities["vel_r_min_kmps"].to_list() == [0.0, *dfvelocities["vel_r_max_kmps"].to_list()[:-1]]


def test_add_derived_cols_before_a_filter_keeps_the_inner_velocity_of_a_1d_shell() -> None:
    """A filter after the derivation keeps the inner velocity of a shell, which comes from the row before."""
    modelmeta = {"dimensions": 1, "t_model_init_days": 1.0}
    dfmodel = pl.DataFrame({
        "inputcellid": [1, 2, 3],
        "vel_r_max_kmps": [1000.0, 2000.0, 3000.0],
        "logrho": [-10.0, -99.0, -10.0],
    })
    dfshells = (
        at.inputmodel
        .add_derived_cols_to_modeldata(dfmodel, modelmeta=modelmeta)
        .filter(pl.col("logrho") > -98)
        .select("inputcellid", "vel_r_min_kmps")
        .collect()
    )
    assert dfshells["vel_r_min_kmps"].to_list() == [0.0, 2000.0]


def test_dimension_reduce_takes_a_model_with_a_volume_column() -> None:
    """A dataframe that already holds volume, e.g. from an earlier derivation, must reduce without an error."""
    lzdfmodel, modelmeta = get_derived_modeldata(modelpath_3d)
    dfmodel_out, _, _, _ = at.inputmodel.dimension_reduce_model(
        dfmodel=lzdfmodel.select(
            cs.by_name(at.inputmodel.scan_modeldata(modelpath_3d)[0].collect_schema().names()) | cs.by_name("volume")
        ),
        outputdimensions=1,
        modelmeta=modelmeta.copy(),
    )
    assert "volume" not in dfmodel_out.columns


@pytest.mark.parametrize("sourcemodelpath", [modelpath, modelpath_3d])
def test_save_modeldata_writes_the_same_columns_with_the_derived_columns(sourcemodelpath: Path, tmp_path: Path) -> None:
    """model.txt must be the same from the file columns alone and from a dataframe that holds every derived column.

    The dataframe also holds rho and logrho, and pos_ and vel_ columns of other dimensions.
    """
    lzdfmodel_file, _ = at.inputmodel.core.scan_modelfile_text(sourcemodelpath / "model.txt")
    lzdfmodel, modelmeta = get_derived_modeldata(sourcemodelpath)
    lzdfmodel_allderived = lzdfmodel.with_columns(
        pl.lit(1.0).alias(col) for col in ("pos_rcyl_mid", "pos_x_mid", "vel_x_mid_on_c", "kinetic_en_erg_x")
    )
    assert {"rho", "logrho"} <= set(lzdfmodel_allderived.collect_schema().names())

    dfmodel_written = {}
    for label, dfmodel in (("filecolumns", lzdfmodel_file), ("allderived", lzdfmodel_allderived)):
        outpath = tmp_path / label
        outpath.mkdir()
        at.inputmodel.save_modeldata(dfmodel.collect(), outpath=outpath, modelmeta=modelmeta.copy())
        dfmodel_written[label] = at.inputmodel.core.scan_modelfile_text(outpath / "model.txt.zst")[0].collect()

    pltest.assert_frame_equal(dfmodel_written["filecolumns"], dfmodel_written["allderived"])


@pytest.mark.parametrize(
    ("extracols", "expectedcustomcols"),
    [(None, ["Ye", "tracercount"]), (["mycolumn"], ["Ye", "tracercount", "mycolumn"])],
)
def test_save_modeldata_writes_the_extra_columns(
    extracols: list[str] | None, expectedcustomcols: list[str], tmp_path: Path
) -> None:
    """model.txt always gets Ye, q, and tracercount. It gets a different custom column only if a caller names it.

    The custom columns keep the order of the dataframe.
    """
    dfmodel = pl.DataFrame({
        "inputcellid": [1, 2],
        "vel_r_max_kmps": [1000.0, 2000.0],
        "logrho": [-10.0, -11.0],
        "X_Fegroup": [1.0, 1.0],
        "X_Ni56": [0.5, 0.4],
        "X_Sr89": [0.1, 0.2],
        "Ye": [0.3, 0.4],
        "tracercount": [3, 4],
        "mycolumn": [5.0, 6.0],
    })
    at.inputmodel.save_modeldata(
        dfmodel,
        outpath=tmp_path,
        modelmeta={"dimensions": 1, "t_model_init_days": 1.0},
        extracols=() if extracols is None else extracols,
    )

    lzdfmodel_written, _ = at.inputmodel.core.scan_modelfile_text(tmp_path / "model.txt.zst")
    standardcols = at.inputmodel.core.get_standard_columns("spherical1d")
    assert lzdfmodel_written.collect_schema().names() == [*standardcols, "X_Sr89", *expectedcustomcols]


@pytest.mark.parametrize(("sourcemodelpath", "outputdimensions"), [(modelpath_3d, 1), (modelpath, 0)])
def test_dimension_reduce_takes_the_other_density_column(sourcemodelpath: Path, outputdimensions: int) -> None:
    """A model can give rho in place of logrho, or logrho in place of rho, and the reduction makes the other one."""
    lzdfmodel, modelmeta = at.inputmodel.core.scan_modelfile_text(sourcemodelpath / "model.txt")
    dfmodel = lzdfmodel.collect()
    densitycol, otherdensitycol = ("rho", "logrho") if modelmeta["dimensions"] == 3 else ("logrho", "rho")
    dfmodel_otherdensity = at.inputmodel.add_derived_cols_to_modeldata(dfmodel, modelmeta=modelmeta).select(
        *[col for col in dfmodel.columns if col != densitycol], otherdensitycol
    )

    dfmodel_out, _, _, _ = at.inputmodel.dimension_reduce_model(
        dfmodel=dfmodel, outputdimensions=outputdimensions, modelmeta=modelmeta.copy()
    )
    dfmodel_out_otherdensity, _, _, _ = at.inputmodel.dimension_reduce_model(
        dfmodel=dfmodel_otherdensity, outputdimensions=outputdimensions, modelmeta=modelmeta.copy()
    )

    pltest.assert_frame_equal(dfmodel_out, dfmodel_out_otherdensity, check_column_order=False, rel_tol=1e-6)


def test_model_files_with_dotted_names_keep_separate_caches(tmp_path: Path) -> None:
    """model_a.1.txt and model_a.2.txt must not share one parquet cache."""
    for variant, logrho in (("1", -10.0), ("2", -12.0)):
        dfmodel = pl.DataFrame({
            "inputcellid": [1, 2],
            "vel_r_max_kmps": [1000.0, 2000.0],
            "logrho": [logrho, logrho],
            "X_Fegroup": [1.0, 1.0],
            "X_Ni56": [0.5, 0.4],
            "X_Co56": [0.0, 0.0],
            "X_Fe52": [0.0, 0.0],
            "X_Cr48": [0.0, 0.0],
        })
        at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta={"dimensions": 1, "t_model_init_days": 1.0})
        (tmp_path / "model.txt.zst").rename(tmp_path / f"model_a.{variant}.txt.zst")
        # a cache file that exists makes the reader write a new cache, whatever the size of the model
        (tmp_path / f"model_a.{variant}.txt.parquet.tmp").touch()

    lzdfmodel1, _meta1 = at.inputmodel.scan_modeldata(tmp_path / "model_a.1.txt")
    lzdfmodel2, _meta2 = at.inputmodel.scan_modeldata(tmp_path / "model_a.2.txt")

    assert lzdfmodel1.select("logrho").collect().to_series().to_list() == pytest.approx([-10.0, -10.0])
    assert lzdfmodel2.select("logrho").collect().to_series().to_list() == pytest.approx([-12.0, -12.0])
    assert (tmp_path / "model_a.1.txt.parquet.tmp").stat().st_size > 0
    assert (tmp_path / "model_a.2.txt.parquet.tmp").stat().st_size > 0


def test_save_modeldata_deletes_an_old_uncompressed_file(tmp_path: Path) -> None:
    """If model.txt and model.txt.zst both exist, a reader uses model.txt. Thus an old uncompressed file must go."""
    for logrho in (-10.0, -12.0):
        dfmodel = pl.DataFrame({
            "inputcellid": [1],
            "vel_r_max_kmps": [1000.0],
            "logrho": [logrho],
            "X_Fegroup": [1.0],
            "X_Ni56": [0.5],
            "X_Co56": [0.0],
            "X_Fe52": [0.0],
            "X_Cr48": [0.0],
        })
        at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta={"dimensions": 1, "t_model_init_days": 1.0})
        at.inputmodel.save_empty_abundance_file(npts_model=1, outputfilepath=tmp_path)
        if logrho == -10:
            for filename in ("model.txt", "abundances.txt"):
                decompress_file(tmp_path / f"{filename}.zst")

    assert sorted(path.name for path in tmp_path.iterdir() if ".parquet" not in path.name) == [
        "abundances.txt.zst",
        "model.txt.zst",
    ]
    lzdfmodel, _ = at.inputmodel.scan_modeldata(tmp_path, get_elemabundances=True)
    assert lzdfmodel.select("logrho").collect().item() == pytest.approx(-12.0)

    # a name with a different compression extension gave model.txt.gz.zst, and the writer deleted model.txt.gz
    (tmp_path / "model.txt.gz").write_bytes(b"")
    at.inputmodel.save_modeldata(
        dfmodel, outpath=tmp_path / "model.txt.gz", modelmeta={"dimensions": 1, "t_model_init_days": 1.0}
    )
    assert sorted(path.name for path in tmp_path.iterdir() if ".parquet" not in path.name) == [
        "abundances.txt.zst",
        "model.txt.zst",
    ]


def test_command_asks_before_it_overwrites_a_compressed_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An output name also finds its compressed copy, and the command stops before the work if nobody agrees."""
    (tmp_path / "abundances.txt.zst").write_bytes(b"")
    filenames = ("model.txt", "abundances.txt")

    # stdin of pytest is not a terminal, thus nobody can answer
    with pytest.raises(SystemExit):
        at.misc.confirm_overwrite([tmp_path], filenames, force=False)
    assert f"{tmp_path / 'abundances.txt.zst'} exists" in capsys.readouterr().err

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    for reply, agrees in (("y", True), ("n", False), ("", False)):
        with mock.patch("builtins.input", return_value=reply):
            if agrees:
                at.misc.confirm_overwrite([tmp_path], filenames, force=False)
            else:
                with pytest.raises(SystemExit):
                    at.misc.confirm_overwrite([tmp_path], filenames, force=False)

    at.misc.confirm_overwrite([tmp_path], filenames, force=True)

    from artistools.inputmodel import shen2018

    with mock.patch("artistools.inputmodel.shen2018.read_wsv", side_effect=AssertionError("the work started")):
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)
        capsys.readouterr()
        with pytest.raises(SystemExit):
            shen2018.main(argsraw=["-o", str(tmp_path)])
        assert "Give -f or --force to overwrite them" in capsys.readouterr().err


def test_converters_stop_for_ye_of_an_earlier_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Check that the converters keep the old model intact if sn3d can read an earlier Ye.txt."""
    from artistools.inputmodel import shen2018
    from artistools.inputmodel.fromcmfgen import convert_to_artis

    (tmp_path / "data").mkdir()
    yefile = tmp_path / "data" / "Ye.txt"
    yefile.write_text("1\n1 0.3\n", encoding="utf-8")
    (tmp_path / "model.txt").write_bytes(b"old model")
    for command in (convert_to_artis.main, shen2018.main, at.inputmodel.rprocess_from_trajectory.main):
        with pytest.raises(SystemExit):
            command(argsraw=["-o", str(tmp_path), "--force"])
        assert str(yefile) in capsys.readouterr().err
        assert (tmp_path / "model.txt").read_bytes() == b"old model"
        assert yefile.read_text(encoding="utf-8") == "1\n1 0.3\n"
        assert not list(tmp_path.glob("abundances.txt*"))


def test_converters_ask_before_deletion_of_old_contributions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that the command asks before it deletes the particle contributions of an earlier model."""
    from artistools.inputmodel import shen2018
    from artistools.inputmodel.fromcmfgen import convert_to_artis

    contributions = tmp_path / "gridcontributions.txt.zst"
    contributions.write_bytes(b"old model")
    for command in (convert_to_artis.main, shen2018.main):
        with pytest.raises(SystemExit):
            command(argsraw=["-o", str(tmp_path)])
        assert f"{contributions} exists" in capsys.readouterr().err
        assert contributions.read_bytes() == b"old model"


@pytest.mark.parametrize(
    ("command", "filename"),
    [
        (at.inputmodel.maptogrid.main, "maptogridlog.txt"),
        (at.inputmodel.maptogrid.main, "ejectapartanalysis.dat"),
        (at.inputmodel.slice1dfromconein3dmodel.main, "make1dmodellog.txt"),
    ],
)
def test_command_asks_before_it_replaces_a_log_or_analysis_file(
    tmp_path: Path, command: Callable[..., None], filename: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that the command asks before it replaces the only log or analysis file."""
    path = tmp_path / filename
    path.write_bytes(b"old data")
    with pytest.raises(SystemExit):
        command(argsraw=["-o", str(tmp_path)])
    assert f"{path} exists" in capsys.readouterr().err
    assert path.read_bytes() == b"old data"


def test_plotinitialcomposition_floor_value_keeps_the_hidden_empty_cells(tmp_path: Path) -> None:
    """--hideemptycells must still hide an empty cell when -floorval also applies.

    The clamp of the floor gave a plain array. Thus every cell that the mask hid came back on the
    plot at the floor value, and only this combination of the options showed it.
    """
    with mock.patch.object(mplax.Axes, "imshow", side_effect=mplax.Axes.imshow, autospec=True) as mockimshow:
        at.inputmodel.plotinitialcomposition.main(
            argsraw=[
                "-modelpath",
                str(modelpath_3d),
                "-o",
                str(tmp_path),
                "-floorval",
                "1e-12",
                "--logcolorscale",
                "--hideemptycells",
                "rho",
            ]
        )

    colorscale = mockimshow.call_args.args[1]
    assert np.ma.isMaskedArray(colorscale), "the mask of --hideemptycells must survive the floor clamp"
    assert np.ma.getmaskarray(colorscale).any(), "the 3D test model holds an empty cell to hide"


def test_plotinitialabundances_takes_a_velocity_with_a_unit(tmp_path: Path) -> None:
    """-vmin and -vmax take a value with a unit, as in plotopacity, and a bare number is still a fraction of c.

    plotopacity takes "0.1c or 5000km/s", and plotinitialabundances took only a bare float in c. A bare number must
    give the same float as before, because a cell exactly at a limit can otherwise change its side.
    """
    from artistools.constants import C_cm_per_s
    from artistools.constants import km_to_cm
    from artistools.inputmodel import plotinitialabundances

    parser = argparse.ArgumentParser()
    plotinitialabundances.addargs(parser)
    assert np.isclose(parser.parse_args(["-vmin", "0.1"]).vmin, 0.1, rtol=0.0, atol=0.0)
    assert np.isclose(parser.parse_args(["-vmin", "0.1c"]).vmin, 0.1, rtol=0.0, atol=0.0)
    vmax_kmps = 0.02 * C_cm_per_s / km_to_cm
    assert np.isclose(parser.parse_args(["-vmax", f"{vmax_kmps!r}km/s"]).vmax, 0.02, rtol=1e-12, atol=0.0)
    with pytest.raises(SystemExit):
        parser.parse_args(["-vmin", "fast"])

    # a keyword of main gives the float directly, and the parser type converts only a text
    with mock.patch.object(
        plotinitialabundances, "get_nuclide_massfractions", wraps=plotinitialabundances.get_nuclide_massfractions
    ) as reader:
        plotinitialabundances.main(argsraw=["-vmax", "0.02c"], modelpath=[modelpath_classic_3d], outputfile=tmp_path)
        plotinitialabundances.main(argsraw=[], modelpath=[modelpath_classic_3d], vmax=0.02, outputfile=tmp_path)
    assert [call.kwargs["vmax"] for call in reader.call_args_list] == [0.02, 0.02]


def test_plotinitialabundances_filters_cells_by_velocity_and_polar_angle(tmp_path: Path) -> None:
    """A velocity range and a polar angle range select the expected cells of a 1D, a 2D, and a 3D model.

    A selection with no cell raises an error. A selection of empty cells raises a different error that
    names the mass. A 1D model rejects a polar angle range.
    """
    from artistools.inputmodel import get_cell_selection
    from artistools.inputmodel.plotinitialabundances import get_nuclide_massfractions

    def massfrac_ni56(dfcells: pl.DataFrame) -> float:
        return float((dfcells["X_Ni56"] * dfcells["mass_g"]).sum()) / float(dfcells["mass_g"].sum())

    def selected_massfrac_ni56(dfnuclides: pl.DataFrame) -> float:
        return float(dfnuclides.filter(pl.col("nuclide") == "X_Ni56")["massfraction"].item())

    dfmodel = get_derived_modeldata(modelpath_classic_3d)[0].collect()

    dfall = get_nuclide_massfractions(modelpath_classic_3d)
    assert np.isclose(selected_massfrac_ni56(dfall), massfrac_ni56(dfmodel))

    dfupper = get_nuclide_massfractions(modelpath_classic_3d, thetamax=90.0)
    cellsupper = dfmodel.filter(pl.col("vel_z_mid_on_c") >= 0.0)
    assert np.isclose(selected_massfrac_ni56(dfupper), massfrac_ni56(cellsupper))

    dfslow = get_nuclide_massfractions(modelpath_classic_3d, vmax=0.02, thetamin=90.0)
    cellsslow = dfmodel.filter((pl.col("vel_z_mid_on_c") <= 0.0) & (pl.col("vel_r_mid_on_c") <= 0.02))
    assert 0 < len(cellsslow) < len(dfmodel)
    assert np.isclose(selected_massfrac_ni56(dfslow), massfrac_ni56(cellsslow))

    with pytest.raises(ValueError, match=r"Every cell of .* is outside the selection \(vmin=0.5\)"):
        get_nuclide_massfractions(modelpath_classic_3d, vmin=0.5)

    # the corner cells beyond 0.15 c are empty, thus the message must name the mass and not the range
    assert len(dfmodel.filter(pl.col("vel_r_mid_on_c") >= 0.15)) > 0
    with pytest.raises(ValueError, match=r"The 8 selected cells of .* hold no mass \(vmin=0.15\)"):
        get_nuclide_massfractions(modelpath_classic_3d, vmin=0.15)

    with pytest.raises(ValueError, match="vmin must be less than or equal to vmax"):
        get_nuclide_massfractions(modelpath_classic_3d, vmin=0.1, vmax=0.01)
    with pytest.raises(ValueError, match="thetamax must be between 0 and 180 degrees"):
        get_nuclide_massfractions(modelpath_classic_3d, thetamax=190.0)

    modelpath_1d = testdatapath / "test-classicmode_1d"
    dfmodel_1d = get_derived_modeldata(modelpath_1d)[0].collect()
    dffast_1d = get_nuclide_massfractions(modelpath_1d, vmin=0.01)
    cellsfast_1d = dfmodel_1d.filter(pl.col("vel_r_mid_on_c") >= 0.01)
    assert 0 < len(cellsfast_1d) < len(dfmodel_1d)
    assert np.isclose(selected_massfrac_ni56(dffast_1d), massfrac_ni56(cellsfast_1d))
    with pytest.raises(ValueError, match=r"needs a 2D or 3D model, but .* is 1D"):
        get_nuclide_massfractions(modelpath_1d, thetamax=90.0)

    write_2d_model(tmp_path, ncoordgridrcyl=4, ncoordgridz=6, vmax_cmps=1.0e9, t_model_days=1.0, x_ni56_upper=0.1)
    dfmodel_2d = get_derived_modeldata(tmp_path)[0].collect()
    assert np.isclose(selected_massfrac_ni56(get_nuclide_massfractions(tmp_path, thetamax=90.0)), 0.1)
    assert np.isclose(selected_massfrac_ni56(get_nuclide_massfractions(tmp_path, thetamin=90.0)), 0.4)
    dfslow_2d = get_nuclide_massfractions(tmp_path, vmax=0.02, thetamin=45.0, thetamax=135.0)
    cellsslow_2d = dfmodel_2d.filter(
        (pl.col("vel_r_mid_on_c") <= 0.02) & (pl.col("vel_z_mid_on_c").abs() <= pl.col("vel_rcyl_mid_on_c"))
    )
    assert 0 < len(cellsslow_2d) < len(dfmodel_2d)
    assert np.isclose(selected_massfrac_ni56(dfslow_2d), massfrac_ni56(cellsslow_2d))

    # a grid with an odd cell count on each axis has a cell at the origin. No polar angle range keeps that cell
    dfmodel_origin, modelmeta_origin = get_empty_3d_model(ncoordgrid=3, vmax=1e9, t_model_init_days=1.0)
    dfcells_origin = at.inputmodel.add_derived_cols_to_modeldata(dfmodel_origin, modelmeta=modelmeta_origin).collect()
    assert len(dfcells_origin.filter(pl.col("vel_r_mid_on_c") == 0)) == 1
    assert len(dfcells_origin.filter(get_cell_selection())) == 27
    assert len(dfcells_origin.filter(get_cell_selection(thetamin=0.0))) == 26
    assert len(dfcells_origin.filter(get_cell_selection(thetamax=180.0))) == 26


def test_plotinitialabundances_bounds_keep_the_cells_on_the_bound(tmp_path: Path) -> None:
    """A cell whose midpoint lies on a bound stays inside the range, but the columns are Float32.

    A 2D grid of square cells has a diagonal of cells at 45 degrees. Their Float32 angles differ from 45
    degrees by approximately 1e-5 degrees. Polars casts a velocity bound down to Float32 for the
    comparison, thus each velocity probe below is one Float32 step off the bound.
    """
    from artistools.inputmodel import get_cell_selection

    write_2d_model(tmp_path, ncoordgridrcyl=4, ncoordgridz=8, vmax_cmps=1.0e9, t_model_days=1.0)
    dfcells = get_derived_modeldata(tmp_path)[0].collect()
    oncone = dfcells.filter(np.isclose(dfcells["vel_z_mid_on_c"].abs(), dfcells["vel_rcyl_mid_on_c"]))
    assert len(oncone) == 8
    assert len(oncone.filter(get_cell_selection(thetamax=45.0))) == 4
    assert len(oncone.filter(get_cell_selection(thetamin=45.0))) == 8
    assert len(oncone.filter(get_cell_selection(thetamin=135.0))) == 4
    assert len(oncone.filter(get_cell_selection(thetamin=45.0, thetamax=135.0))) == 8

    dfbound = pl.DataFrame({
        "vel_r_mid_on_c": pl.Series(
            [np.nextafter(np.float32(0.7), np.float32(0.0)), np.nextafter(np.float32(0.7), np.float32(1.0))],
            dtype=pl.Float32,
        ),
        "vel_z_mid_on_c": [0.0, 0.0],
    })
    assert len(dfbound.filter(get_cell_selection(vmin=0.7))) == 2
    assert len(dfbound.filter(get_cell_selection(vmax=0.7))) == 2


def test_dirbin_selects_the_cells_that_the_packet_binning_puts_in_the_bin(tmp_path: Path) -> None:
    """-dirbin selects the cells whose centre direction ARTIS puts in the bin. Thus it also applies the ϕ range.

    The selection took the cos θ range alone, thus -dirbin 93 gave the cells of each ϕ bin from 90 to 99. A 2D model
    is symmetric around the z axis, and its range has no ϕ range, thus the title gives the cells that it selects.
    """
    from artistools.inputmodel import get_cell_direction_selection
    from artistools.packets import add_packet_directions_lazypolars
    from artistools.packets import bin_packet_directions_polars

    # the packet code takes each direction as a unit vector, as ARTIS writes it
    vel_r = (pl.col("vel_x_mid_on_c") ** 2 + pl.col("vel_y_mid_on_c") ** 2 + pl.col("vel_z_mid_on_c") ** 2).sqrt()
    lzmodel, modelmeta = at.scan_modeldata(modelpath_3d, printwarningsonly=True)
    dfcells = (
        at.inputmodel
        .add_derived_cols_to_modeldata(lzmodel, modelmeta=modelmeta)
        .filter(pl.col("vel_r_mid_on_c") > 0.0)
        .collect()
    )
    dfbinned = (
        bin_packet_directions_polars(
            add_packet_directions_lazypolars(
                dfcells.select(
                    "modelgridindex",
                    dirx=pl.col("vel_x_mid_on_c") / vel_r,
                    diry=pl.col("vel_y_mid_on_c") / vel_r,
                    dirz=pl.col("vel_z_mid_on_c") / vel_r,
                )
            )
        )
        .select("modelgridindex", "dirbin", "costhetabin")
        .collect()
    )
    for dirbin in (5, 34, 50, 59, 90, 93, 99):
        args = argparse.Namespace(dirbin=dirbin, costhetamin=None, costhetamax=None, average_over_phi_angle=False)
        directionrange = at.misc.get_cell_direction_range(args, quiet=True)
        assert directionrange is not None
        selected = dfcells.filter(get_cell_direction_selection(directionrange, dfcells.columns))["modelgridindex"]
        expected = dfbinned.filter(pl.col("dirbin") == dirbin)["modelgridindex"]
        assert len(expected) > 0
        assert sorted(selected) == sorted(expected)
        if dirbin == 93:
            assert at.misc.format_cell_direction_range(directionrange) == "0.8 ≤ cos θ ≤ 1.0, 6π/5 < ϕ ≤ 7π/5"

    args = argparse.Namespace(dirbin=90, costhetamin=None, costhetamax=None, average_over_phi_angle=True)
    directionrange = at.misc.get_cell_direction_range(args, quiet=True)
    assert directionrange is not None
    assert directionrange.phibin is None
    selected = dfcells.filter(get_cell_direction_selection(directionrange, dfcells.columns))["modelgridindex"]
    assert sorted(selected) == sorted(dfbinned.filter(pl.col("costhetabin") == 9)["modelgridindex"])

    write_2d_model(tmp_path, ncoordgridrcyl=4, ncoordgridz=6, vmax_cmps=1.0e9, t_model_days=1.0)
    args = argparse.Namespace(dirbin=93, costhetamin=None, costhetamax=None, average_over_phi_angle=False)
    directionrange = at.inputmodel.resolve_cell_direction_range(args, tmp_path, quiet=True)
    assert directionrange is not None
    assert directionrange.phibin is None
    assert at.misc.format_cell_direction_range(directionrange) == "0.8 ≤ cos θ ≤ 1.0"
    # a 2D model has no ϕ, thus a ϕ bin at each cos θ would select each cell
    args = argparse.Namespace(dirbin=3, costhetamin=None, costhetamax=None, average_over_theta_angle=True)
    with pytest.raises(SystemExit):
        at.inputmodel.resolve_cell_direction_range(args, tmp_path, quiet=True)
    directionrange = at.inputmodel.resolve_cell_direction_range(args, modelpath_3d, quiet=True)
    assert directionrange is not None
    assert at.misc.format_cell_direction_range(directionrange) == "6π/5 < ϕ ≤ 7π/5"
    directionrange = at.inputmodel.resolve_cell_direction_range(args, modelpath_3d, quiet=True)
    assert directionrange is not None
    assert directionrange.phibin is not None


def test_dirbin_puts_each_cell_of_an_odd_grid_in_one_bin() -> None:
    """Each cell of an odd grid is in the one bin that the packet binning gives, except the cell at the origin.

    An odd grid has cell centres on the edges of the bins, e.g. at ϕ = 0 and on the z axis. The selection included
    both edges, thus such a cell was in two bins, e.g. in bin 90 and in bin 95. On the 11 x 11 x 11 grid,
    vel_r_mid_on_c gave cell 148 the cos θ -0.79999995, and the packet code gave -0.80000001 from the three parts.
    """
    from artistools.inputmodel import get_cell_direction_selection
    from artistools.packets import add_packet_directions_lazypolars
    from artistools.packets import bin_packet_directions_polars

    # the packet code takes each direction as a unit vector, as ARTIS writes it
    vel_r = (pl.col("vel_x_mid_on_c") ** 2 + pl.col("vel_y_mid_on_c") ** 2 + pl.col("vel_z_mid_on_c") ** 2).sqrt()
    centres = np.arange(-2.0, 3.0)
    vel_x, vel_y, vel_z = (axis.ravel() for axis in np.meshgrid(centres, centres, centres, indexing="ij"))
    dfcells_5 = pl.DataFrame({
        "modelgridindex": np.arange(len(vel_x)),
        "vel_x_mid_on_c": vel_x,
        "vel_y_mid_on_c": vel_y,
        "vel_z_mid_on_c": vel_z,
        "vel_r_mid_on_c": np.sqrt(vel_x**2 + vel_y**2 + vel_z**2),
    })
    lzmodel_11, modelmeta_11 = get_empty_3d_model(11, 1e9, 1.0)
    dfcells_11 = (
        at.inputmodel
        .add_derived_cols_to_modeldata(lzmodel_11, modelmeta=modelmeta_11)
        .select("modelgridindex", "vel_x_mid_on_c", "vel_y_mid_on_c", "vel_z_mid_on_c", "vel_r_mid_on_c")
        .collect()
    )

    for dfcells_all in (dfcells_5, dfcells_11):
        dfcells = dfcells_all.filter(pl.col("vel_r_mid_on_c") > 0.0)
        dfbinned = (
            bin_packet_directions_polars(
                add_packet_directions_lazypolars(
                    dfcells.select(
                        "modelgridindex",
                        dirx=pl.col("vel_x_mid_on_c") / vel_r,
                        diry=pl.col("vel_y_mid_on_c") / vel_r,
                        dirz=pl.col("vel_z_mid_on_c") / vel_r,
                    )
                )
            )
            .select("modelgridindex", "dirbin", "phibin")
            .collect()
        )
        expectedbins = dict(zip(dfbinned["modelgridindex"], dfbinned["dirbin"], strict=True))
        expectedphibins = dict(zip(dfbinned["modelgridindex"], dfbinned["phibin"], strict=True))

        selectedbins: dict[int, list[int]] = {}
        for dirbin in range(at.misc.get_viewingdirectionbincount()):
            args = argparse.Namespace(dirbin=dirbin, costhetamin=None, costhetamax=None, average_over_phi_angle=False)
            directionrange = at.misc.get_cell_direction_range(args, quiet=True)
            assert directionrange is not None
            for cell in dfcells.filter(get_cell_direction_selection(directionrange, dfcells.columns))["modelgridindex"]:
                selectedbins.setdefault(cell, []).append(dirbin)

        assert selectedbins == {cell: [dirbin] for cell, dirbin in expectedbins.items()}

        # --average-over-theta-angle selects the ϕ bin at each cos θ, e.g. the cells on the z axis are in ϕ bin 5
        selectedphibins: dict[int, list[int]] = {}
        for dirbin in range(at.misc.get_viewingdirection_phibincount()):
            args = argparse.Namespace(dirbin=dirbin, costhetamin=None, costhetamax=None, average_over_theta_angle=True)
            directionrange = at.misc.get_cell_direction_range(args, quiet=True)
            assert directionrange is not None
            for cell in dfcells.filter(get_cell_direction_selection(directionrange, dfcells.columns))["modelgridindex"]:
                selectedphibins.setdefault(cell, []).append(dirbin)

        assert selectedphibins == {cell: [phibin] for cell, phibin in expectedphibins.items()}


def test_plotinitialabundances_main_passes_the_selection(tmp_path: Path) -> None:
    """The command sends the four range arguments to the data function, and the file name records them."""
    import matplotlib.axes as mplax

    from artistools.inputmodel.plotinitialabundances import get_nuclide_massfractions

    with mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True) as mockplot:
        at.inputmodel.plotinitialabundances.main(
            argsraw=[str(modelpath_classic_3d), "-vmax", "0.02", "-thetamin", "90", "-o", str(tmp_path)]
        )

    expected = (
        get_nuclide_massfractions(modelpath_classic_3d, vmax=0.02, thetamin=90.0)
        .group_by("A")
        .agg(pl.col("massfraction").sum())
        .sort("A")
    )
    assert mockplot.call_count == 1
    plotted_x, plotted_y = mockplot.call_args.args[1:3]
    assert np.allclose(plotted_x, expected["A"])
    assert np.allclose(plotted_y, expected["massfraction"])
    assert (tmp_path / "plotinitialabundances_XvsA_vmax0.02_thetamin90.0.pdf").is_file()


def test_plotinitialabundances_write_data_gives_the_plotted_curves(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """--write_data gives one table with the points of the curve of each model, which have different nuclides."""
    with mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True) as mockplot:
        at.inputmodel.plotinitialabundances.main(
            argsraw=[str(modelpath), str(modelpath_classic_3d), "-x", "Z", "-y", "abundance", "-o", str(tmp_path)],
            write_data=True,
        )

    dftable = read_data_file(tmp_path / "plotinitialabundances_abundancevsZ.txt")
    assert dftable.columns == ["model", "modelpath", "Z", "abundance"]
    assert mockplot.call_count == 2
    for call in mockplot.call_args_list:
        dfcurve = dftable.filter(pl.col("model") == call.kwargs["label"])
        dfdrawn = pl.DataFrame({"Z": np.asarray(call.args[1]), "abundance": np.asarray(call.args[2], dtype=float)})
        dfdrawn = dfdrawn.cast(dfcurve.select("Z", "abundance").schema)
        assert dfcurve.height == dfdrawn.height > 0
        assert dfcurve.join(dfdrawn, on=["Z", "abundance"], how="anti").is_empty()


def test_plotinitialabundances_table_keeps_two_models_of_one_name_apart(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """Two models of one name gave one value of the column model, and the filter took them for one line."""
    modelcopy = tmp_path / "copy" / modelpath.name
    modelcopy.mkdir(parents=True)
    for filepath in modelpath.iterdir():
        if filepath.name != "plotlabel.txt":
            (modelcopy / filepath.name).symlink_to(filepath)
    at.inputmodel.plotinitialabundances.main(
        argsraw=[str(modelpath), str(modelcopy), "-x", "Z", "-y", "abundance", "-o", str(tmp_path)], write_data=True
    )

    dftable = read_data_file(tmp_path / "plotinitialabundances_abundancevsZ.txt")
    assert sorted(dftable["modelpath"].unique().to_list()) == sorted([str(modelpath), str(modelcopy)])
    curvesizes = dftable.group_by("modelpath").len()["len"].to_list()
    assert len(set(curvesizes)) == 1


def test_from_e2e_model_3d_equatorial_symmetry_with_nodyn(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A 3D grid of an equatorially symmetric model holds both halves, and --nodyn removes the dynamical ejecta.

    The 3D mapping scaled each isotope with the mass of every tracer, thus the excluded Zn56 came back. It
    scaled the grid to the mass of one half, and map_to_artis mirrored the 3D arrays, which stopped it.
    """
    from artistools.constants import C_cm_per_s
    from artistools.constants import Msun_to_g
    from artistools.inputmodel.from_e2e_model import get_grid
    from artistools.inputmodel.from_e2e_model import map_to_artis
    from artistools.inputmodel.from_e2e_model import t_model_init_s

    rng = np.random.default_rng(seed=2)
    ntraj = 40
    ntimes = 8
    state = np.where(np.arange(ntraj) < 20, -1.0, 0.0)
    # the dynamical tracers hold Zn56 alone, and the torus tracers hold He4 alone
    numberfractions = np.zeros((ntraj, 2))
    numberfractions[state == -1, 1] = 1.0 / 56
    numberfractions[state == 0, 0] = 1.0 / 4
    datpath = tmp_path / "e2emodel.npz"
    isopath = tmp_path / "iso_table.npy"
    np.savez(
        datpath,
        # every polar angle is below pi/2, thus the model has equatorial symmetry
        pos=np.column_stack([rng.uniform(0.05, 0.3, ntraj), rng.uniform(0.2, 1.4, ntraj)]),
        idx=np.arange(1, ntraj + 1, dtype=float),
        state=state,
        mass=np.full(ntraj, 1e-3),
        qdot=np.full((ntraj, ntimes), 1e10),
        hnuloss=np.zeros((ntraj, ntimes)),
        time=np.linspace(0.0, 2.0 * t_model_init_s, ntimes),
        nz=numberfractions,
        t5out=np.column_stack([np.zeros((ntraj, 4)), np.full(ntraj, 0.3)]),
    )
    np.save(isopath, np.array([[2, 2], [26, 30]]))

    vmax_on_c = 0.4
    dims = np.array([6, 6, 6])
    x3d, y3d, z3d, rhoint, xint, iso, q, ye, bs, eqsymfac, _ = get_grid(
        datpath, isopath, vmax_on_c, 3, dims, nodynej=True, nohmns=False, notorus=False, no_nu_trapping=False
    )
    assert eqsymfac == 2

    # the mapped data and the tracer data must print one total mass, or a correct mapping looks wrong
    printedmasses = [
        float(line.split(":")[1]) for line in capsys.readouterr().out.splitlines() if line.startswith("Total mass  ")
    ]
    assert printedmasses == pytest.approx([2 * 20 * 1e-3] * 2, rel=1e-6)

    cellvolume = (2 * vmax_on_c * C_cm_per_s * t_model_init_s / dims[0]) ** 3
    gridmass_msun = (rhoint * cellvolume).sum() / Msun_to_g
    # 20 torus tracers of 1e-3 Msun each, for both halves of the grid
    assert gridmass_msun == pytest.approx(2 * 20 * 1e-3, rel=1e-6)
    zn56mass_msun = (xint[1] * rhoint * cellvolume).sum() / Msun_to_g
    assert zn56mass_msun < 1e-20

    dfmodel, _, modelmeta, _ = map_to_artis(
        3, dims, vmax_on_c, rhoint, xint, iso, q, ye, eqsymfac, x3d=x3d, y3d=y3d, z3d=z3d, bin_state=bs
    )
    assert dfmodel.height == dims.prod()
    assert "wid_init" in modelmeta


# the bin state of each cell of the 2x2x2 grid of map_grid_with_donor, in the order of the cell ids
DONOR_TEST_BIN_STATES = [0.0, 0.25, 0.5, 0.75, 1.0, 0.5, 0.5, 0.5]


def map_grid_with_donor(
    tmp_path: Path,
    donorformatversion: int,
    interpolate: bool,
    bs_thr: float = 0.5,
    dfgridcontributions: pl.DataFrame | None = None,
    dfdonorcontributions: pl.DataFrame | None = None,
    emptydonor: bool = False,
    donorcolswithoutdata: tuple[str, ...] = (),
    extradonorabundancerow: str = "",
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame | None]:
    """Return the cells, the abundances, and the particle contributions of a 2x2x2 grid with a model of --replacedyn.

    map_to_artis mixes the grid with the model of --replacedyn. Each cell of the grid holds He4 and Zn56 with mass
    fractions of 0.5. The model of --replacedyn holds He4 with 0.75, and its element abundances give O with 0.25. Each
    of its cells has the density of the grid, thus its weight in a cell is the bin state of the cell. If emptydonor is
    true, each of its cells is empty. dfdonorcontributions gives its gridcontributions.txt, with the cell ids of the
    grid. Its model.txt does not hold the columns of donorcolswithoutdata. Its abundances.txt ends with
    extradonorabundancerow.
    """
    from artistools.constants import C_cm_per_s
    from artistools.inputmodel.from_e2e_model import map_to_artis
    from artistools.inputmodel.from_e2e_model import t_model_init_s
    from artistools.inputmodel.rprocess_from_trajectory import save_gridparticlecontributions

    vmax_on_c = 0.4
    dims = np.array([2, 2, 2])
    ncells = int(dims.prod())
    # a Float32 value, thus the model.txt of the model of --replacedyn holds the same density
    rho = 2.0**-33
    lzdonor, donormeta = get_empty_3d_model(2, vmax_on_c * C_cm_per_s, t_model_init_s / day_to_s)
    donorfolder = tmp_path / "donor"
    at.inputmodel.save_modeldata(
        lzdonor
        .collect()
        .with_columns(rho=pl.lit(0.0 if emptydonor else rho), q=pl.lit(1e13), Ye=pl.lit(0.3), X_He4=pl.lit(0.75))
        .drop(donorcolswithoutdata),
        modelmeta=donormeta,
        outpath=donorfolder,
        dfelabundances=pl.DataFrame({
            "inputcellid": range(1, ncells + 1),
            "X_He": [0.75] * ncells,
            "X_O": [0.25] * ncells,
        }),
    )
    if dfdonorcontributions is not None:
        save_gridparticlecontributions(dfdonorcontributions, donorfolder)
    if extradonorabundancerow:
        compressedfile = donorfolder / "abundances.txt.zst"
        with at.zopen(compressedfile) as fileobj:
            abundancerows = fileobj.read()
        compressedfile.unlink()
        (donorfolder / "abundances.txt").write_text(f"{abundancerows}{extradonorabundancerow}\n", encoding="utf-8")
    if donorformatversion == 2:
        at.inputmodel.makeartismodel.main(
            argsraw=[], modelpath=[donorfolder], format_version=2, outputfile=tmp_path / "donor_v2"
        )
        donorfolder = tmp_path / "donor_v2"

    corners = np.array([-vmax_on_c, 0.0]) * C_cm_per_s * t_model_init_s
    x3d, y3d, z3d = np.meshgrid(corners, corners, corners, indexing="ij")
    ones = np.ones(tuple(dims))
    outputfolder = tmp_path / "out"
    outputfolder.mkdir()
    dfmodel, dfelabundances, _, dfgridcontributions_out = map_to_artis(
        3,
        dims,
        vmax_on_c,
        rho * ones,
        np.array([0.5 * ones, 0.5 * ones]),
        np.array([[2, 2], [26, 30]]),
        1e13 * ones,
        0.3 * ones,
        1,
        x3d=x3d,
        y3d=y3d,
        z3d=z3d,
        # the first index of the grid changes fastest in the cell ids
        bin_state=np.array(DONOR_TEST_BIN_STATES).reshape(tuple(dims), order="F"),
        replacedyn=str(donorfolder),
        bs_thr=bs_thr,
        interpolate=interpolate,
        outputfolder=outputfolder,
        dfgridcontributions=dfgridcontributions,
    )
    return dfmodel, dfelabundances, dfgridcontributions_out


@pytest.mark.parametrize("donorformatversion", [1, 2])
def test_from_e2e_model_interpolation_keeps_the_elements_of_the_donor(tmp_path: Path, donorformatversion: int) -> None:
    """The interpolation with the model of --replacedyn keeps an element of that model that has no nuclide column.

    The element mass fractions came from the nuclide columns alone, thus the output lost the oxygen of that model. The
    normalisation of the nuclide columns to a sum of 1 then gave the mass of the oxygen to the other nuclides.
    """
    dfmodel, dfelabundances, _ = map_grid_with_donor(tmp_path, donorformatversion, interpolate=True)

    donorweight = np.array(DONOR_TEST_BIN_STATES)
    assert dfelabundances["inputcellid"].to_list() == list(range(1, donorweight.size + 1))
    np.testing.assert_allclose(dfelabundances["X_O"], 0.25 * donorweight, rtol=1e-6)
    np.testing.assert_allclose(dfelabundances["X_He"], 0.75 * donorweight + 0.5 * (1.0 - donorweight), rtol=1e-6)
    np.testing.assert_allclose(dfelabundances["X_Zn"], 0.5 * (1.0 - donorweight), rtol=1e-6)
    np.testing.assert_allclose(dfmodel["X_He4"], 0.75 * donorweight + 0.5 * (1.0 - donorweight), rtol=1e-6)
    np.testing.assert_allclose(dfmodel["X_Zn56"], 0.5 * (1.0 - donorweight), rtol=1e-6)


def test_from_e2e_model_ignores_donor_abundance_rows_after_the_last_cell(tmp_path: Path) -> None:
    """A row that repeats a cell of the model of --replacedyn gave the output two rows for that cell."""
    _, dfelabundances, _ = map_grid_with_donor(tmp_path, 1, interpolate=True, extradonorabundancerow="8 0.9")
    assert dfelabundances["inputcellid"].to_list() == list(range(1, 9))
    np.testing.assert_allclose(dfelabundances["X_O"], 0.25 * np.array(DONOR_TEST_BIN_STATES), rtol=1e-6)


@pytest.mark.parametrize("missingcols", [("q",), ("q", "Ye")])
def test_from_e2e_model_interpolation_with_a_donor_without_q_or_ye(
    tmp_path: Path, missingcols: tuple[str, ...]
) -> None:
    """The interpolation leaves out q or Ye if the model of --replacedyn does not hold it, and keeps the other column.

    The interpolation stopped with a ColumnNotFoundError.
    """
    dfmodel, _, _ = map_grid_with_donor(tmp_path, 1, interpolate=True, donorcolswithoutdata=missingcols)

    assert {"q", "Ye"} - set(dfmodel.columns) == set(missingcols)
    for col, value in (("q", 1e13), ("Ye", 0.3)):
        if col not in missingcols:
            np.testing.assert_allclose(dfmodel[col], value, rtol=1e-6)


@pytest.mark.parametrize("mass_msun", [0.0, -0.01, math.nan])
def test_from_e2e_model_interpolrescale_needs_a_mass_above_zero(
    mass_msun: float, capsys: pytest.CaptureFixture[str]
) -> None:
    """A mass that is not above 0 stops the command, also when a script gives it as a number.

    A mass of 0 removed the dynamical ejecta from the model, and a negative mass gave negative densities.
    """
    from artistools.inputmodel import from_e2e_model

    with pytest.raises(SystemExit):
        from_e2e_model.main(
            argsraw=[],
            npz="none.npz",
            replacedyn="none",
            coordinates="cartesian3d",
            interpolate=True,
            interpolrescale=mass_msun,
        )
    assert "--interpolrescale needs a finite mass above 0" in capsys.readouterr().err


def test_dyn_mass_scaling_gives_the_mass_before_the_replacement() -> None:
    """The factor gives the model its mass before the replacement, and a factor of zero or less stops the command.

    -localdynscale gave a factor of -6.2, thus the model had negative densities. --globaldynscale with --nodyn gave a
    factor of 9e-9 from the rounding of the Float32 densities, which removed the dynamical ejecta.
    """
    from artistools.inputmodel.from_e2e_model import get_dyn_mass_scaling

    factor = get_dyn_mass_scaling(0.03, 0.036, 0.008, "replaced cells", "")
    assert 0.036 - 0.008 + factor * 0.008 == pytest.approx(0.03)

    for mass_before, mass_after, mass_scaled in (
        (0.03, 0.036, 0.0),  # no mass in the scaled cells
        (0.03, 0.04, 0.005),  # the other cells hold 0.035 Msun
        (0.03, 0.036 - 5e-11, 0.006),  # the rounding alone gives the scaled cells a mass
    ):
        with pytest.raises(SystemExit):
            get_dyn_mass_scaling(mass_before, mass_after, mass_scaled, "replaced cells", "")


def test_from_e2e_model_mix_keeps_an_element_where_the_dynamical_ejecta_have_no_value() -> None:
    """An element of this model stays in a cell where the model of --replacedyn is empty and has a null value.

    The element mix multiplied the null by the weight 0, which gives a null. The writer then gave the cell a mass
    fraction of 0.
    """
    from artistools.inputmodel.from_e2e_model import mix_composition

    dfmodel = pl.DataFrame({
        "inputcellid": [1, 2],
        "rho": [1.0, 1.0],
        "beta_3D": [0.5, 0.0],
        "beta_2D": [0.5, 1.0],
        "X_He4": [1.0, 1.0],
    })
    dfelabundances = pl.DataFrame({"inputcellid": [1, 2], "X_He": [1.0, 1.0]})
    dyn_model = pl.DataFrame({"inputcellid": [1, 2], "rho": [1.0, 0.0], "X_He4": [1.0, 0.0]})
    # the second cell of the model of --replacedyn is empty, and its element abundances hold a null there
    dyn_abunds = pl.DataFrame({"inputcellid": [1, 2], "X_He": [1.0, None]})

    _, dfabundances = mix_composition(dfmodel, dfelabundances, dyn_model, dyn_abunds)

    assert dfabundances["X_He"].to_list() == pytest.approx([1.0, 1.0])


@pytest.mark.parametrize("donorformatversion", [1, 2])
def test_from_e2e_model_replacedyn_gives_the_cells_the_particles_of_the_donor(
    tmp_path: Path, donorformatversion: int, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cell with material of the model of --replacedyn gets the particle contributions of that model.

    gridcontributions.txt kept the tracers of the e2e model in each cell. Thus the network comparison read the
    trajectories of the e2e model for a cell that held the material of the model of --replacedyn.
    """
    cellids = list(range(1, len(DONOR_TEST_BIN_STATES) + 1))

    def get_contributions(particleids: tuple[int, int], fracs: tuple[float, float]) -> pl.DataFrame:
        return pl.DataFrame({
            "particleid": [particleid for _ in cellids for particleid in particleids],
            "cellindex": [cellid for cellid in cellids for _ in particleids],
            "frac_of_cellmass": [frac for _ in cellids for frac in fracs],
        }).with_columns(frac_of_cellmass_includemissing=pl.col("frac_of_cellmass"))

    dfgridcontributions = get_contributions((2, 3), (0.25, 0.75))
    dfdonorcontributions = get_contributions((5002, 5003), (0.4, 0.6))
    map_with_both_maps = partial(
        map_grid_with_donor,
        donorformatversion=donorformatversion,
        dfgridcontributions=dfgridcontributions,
        dfdonorcontributions=dfdonorcontributions,
    )

    # a threshold below each bin state replaces each cell
    _, _, dfreplaced = map_with_both_maps(tmp_path / "replaced", interpolate=False, bs_thr=-1.0)
    assert dfreplaced is not None
    pltest.assert_frame_equal(dfreplaced, dfdonorcontributions, check_dtypes=False, rel_tol=1e-6)

    donorweights = pl.DataFrame({"cellindex": cellids, "donorweight": DONOR_TEST_BIN_STATES})
    dfexpected = (
        pl
        .concat([
            dfcontribs
            .join(donorweights, on="cellindex", how="left")
            .with_columns(cs.starts_with("frac_") * weight)
            .drop("donorweight")
            for dfcontribs, weight in (
                (dfgridcontributions, 1.0 - pl.col("donorweight")),
                (dfdonorcontributions, pl.col("donorweight")),
            )
        ])
        .filter(pl.col("frac_of_cellmass") > 0.0)
        .sort("cellindex", "particleid")
    )
    _, _, dfmixed = map_with_both_maps(tmp_path / "mixed", interpolate=True)
    assert dfmixed is not None
    pltest.assert_frame_equal(dfmixed, dfexpected, check_dtypes=False, rel_tol=1e-6)

    capsys.readouterr()
    _, _, dfwithnodonormap = map_grid_with_donor(
        tmp_path / "nodonormap", donorformatversion, interpolate=True, dfgridcontributions=dfgridcontributions
    )
    assert dfwithnodonormap is None
    assert "has no gridcontributions.txt" in capsys.readouterr().err

    # a threshold at the highest bin state replaces no cell, thus the particle contributions of the grid stay valid
    _, _, dfnocellreplaced = map_grid_with_donor(
        tmp_path / "nocellreplaced",
        donorformatversion,
        interpolate=False,
        bs_thr=max(DONOR_TEST_BIN_STATES),
        dfgridcontributions=dfgridcontributions,
    )
    assert dfnocellreplaced is not None
    pltest.assert_frame_equal(dfnocellreplaced, dfgridcontributions)

    # the empty model of --replacedyn makes each replaced cell empty, thus such a cell keeps no particle
    _, _, dfemptiedcells = map_grid_with_donor(
        tmp_path / "emptiedcells",
        donorformatversion,
        interpolate=False,
        dfgridcontributions=dfgridcontributions,
        emptydonor=True,
    )
    replacedcellids = [
        cellid for cellid, binstate in zip(cellids, DONOR_TEST_BIN_STATES, strict=True) if binstate > 0.5
    ]
    assert dfemptiedcells is not None
    pltest.assert_frame_equal(dfemptiedcells, dfgridcontributions.filter(~pl.col("cellindex").is_in(replacedcellids)))


@pytest.mark.parametrize("firstcellid", [0, 1])
def test_from_e2e_model_mixed_particle_contributions_give_the_mixed_composition(firstcellid: int) -> None:
    """The particle contributions of --replacedyn --interpolate give the mixed composition of the two models.

    The composition of a cell from its particles uses frac_of_cellmass as the weights, thus the mix takes the
    mass-weighted mean. A normalisation over the particles with data gave a different composition if a particle of the
    model of --replacedyn had no data. Cell ids from 0 gave two source cells the same id.
    """
    from artistools.inputmodel.from_e2e_model import mix_gridcontributions

    cellids = [firstcellid, firstcellid + 1]
    dfgridcontributions = pl.DataFrame({"particleid": [2, 2], "cellindex": cellids, "frac_of_cellmass": [1.0, 1.0]})
    # particle 5002 has no abundance data. It holds half of the first cell of the model of --replacedyn and all of
    # the second cell
    dyn_gridcontributions = pl.DataFrame({
        "particleid": [5002, 5003, 5002],
        "cellindex": [cellids[0], cellids[0], cellids[1]],
        "frac_of_cellmass": [0.0, 1.0, 0.0],
        "frac_of_cellmass_includemissing": [0.5, 0.5, 1.0],
    })
    dfcellmasses = pl.DataFrame({"inputcellid": cellids, "mass_g": [1.0, 1.0], "dyn_mass_g": [1.0, 3.0]})

    dfmixed = mix_gridcontributions(dfgridcontributions, dyn_gridcontributions, dfcellmasses)

    # the weights of the two models are 1/2 and 1/2 in the first cell, and 1/4 and 3/4 in the second cell. The model
    # of --replacedyn has no composition in the second cell, thus the mixed composition of that cell has the sum 1/4
    dfexpected = pl.DataFrame({
        "particleid": [2, 5002, 5003, 2, 5002],
        "cellindex": [cellids[0], cellids[0], cellids[0], cellids[1], cellids[1]],
        "frac_of_cellmass": [0.5, 0.0, 0.5, 0.25, 0.0],
        "frac_of_cellmass_includemissing": [0.5, 0.25, 0.25, 0.25, 0.75],
    })
    pltest.assert_frame_equal(dfmixed, dfexpected, check_dtypes=False, rel_tol=1e-10)


@pytest.mark.parametrize(("prefix", "suffix"), [(" ", ""), ("", " "), ("\t", "")])
def test_scan_modeldata_1d_reads_a_line_with_one_leading_space(tmp_path: Path, prefix: str, suffix: str) -> None:
    """A model.txt whose lines start or end with a space must give the cell ids and the velocities.

    The fast reader only tested for a double space. A single leading space gave polars an empty first
    field, thus each cell id became null and each value moved one column to the right.
    """
    (tmp_path / "model.txt").write_text(
        "3\n1.0\n"
        + "".join(f"{prefix}{cellid} {cellid}000.0 -5.0 1.0 0.5 0.0 0.0 0.0{suffix}\n" for cellid in (1, 2, 3)),
        encoding="utf-8",
    )

    dfmodel, modelmeta = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)
    dfmodel = dfmodel.collect()

    assert dfmodel["inputcellid"].to_list() == [1, 2, 3]
    assert dfmodel["vel_r_max_kmps"].to_list() == pytest.approx([1000.0, 2000.0, 3000.0])
    assert dfmodel["logrho"].to_list() == pytest.approx([-5.0, -5.0, -5.0])
    assert np.isclose(modelmeta["vmax_cmps"], 3000.0 * 1e5)


def test_scan_modeldata_1d_with_one_cell_uses_the_fast_reader(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A model.txt with one cell must use the fast reader.

    The second data line of such a file is empty, and the check of the separators rejected an empty line.
    """
    (tmp_path / "model.txt").write_text("1\n1.0\n1 1000.0 -5.0 1.0 0.5 0.0 0.0 0.0\n", encoding="utf-8")

    dfmodel, _ = at.inputmodel.scan_modeldata(tmp_path)

    assert "Using fast method" in capsys.readouterr().out
    assert dfmodel.collect()["vel_r_max_kmps"].to_list() == pytest.approx([1000.0])


def test_scan_modeldata_reads_an_extra_space_in_a_later_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A later line with a double space must give the same values as the other lines.

    The fast reader tests only the first two data lines. A double space later gave a null and moved the values.
    """
    (tmp_path / "model.txt").write_text(
        "3\n1.0\n1 1000.0 -5.0 1.0 0.5 0.0 0.0 0.0\n2 2000.0 -6.0 1.0 0.5 0.0 0.0 0.0\n"
        "3  3000.0 -7.0 1.0 0.5 0.0 0.0 0.0\n",
        encoding="utf-8",
    )

    dfmodel, _ = at.inputmodel.scan_modeldata(tmp_path)

    assert "Using fast method" not in capsys.readouterr().out
    assert dfmodel.collect()["logrho"].to_list() == pytest.approx([-5.0, -6.0, -7.0])


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("-1.735904-244", -1.735904e-244),
        ("-0.5", -0.5),
        ("1.735904-244", 1.735904e-244),
        ("-4.165372E-31", -4.165372e-31),
        ("1.5+100", 1.5e100),
    ],
)
def test_fix_fortran_exponents_keeps_a_negative_mantissa(token: str, expected: float) -> None:
    """Only the sign before a three-digit exponent gets the "e".

    The repair replaced each hyphen of a token whose fourth-last character was a hyphen. A negative
    mantissa then became e-1.735904e-244, and the strict cast of the heating column raised.
    """
    from artistools.inputmodel.rprocess_from_trajectory import fix_fortran_exponents

    value = pl.DataFrame({"htot": [token]}).select(fix_fortran_exponents(pl.Float64)).item()

    assert value == pytest.approx(expected, rel=1e-12)


def test_from_e2e_model_split_trajectory_pieces_give_the_same_heating(tmp_path: Path) -> None:
    """A dynamical trajectory that the e2e model splits into pieces gives the heating of the whole trajectory.

    The merge summed the specific heating rate of the pieces, which counted the heating one time for each
    piece. The mass fractions, Ye, and the velocity of the pieces were mass-averaged, and q now is too.
    """
    from artistools.inputmodel.from_e2e_model import get_grid
    from artistools.inputmodel.from_e2e_model import t_model_init_s

    rng = np.random.default_rng(seed=1)
    ntimes = 8
    isopath = tmp_path / "iso_table.npy"
    np.save(isopath, np.array([[2.0, 2.0], [30.0, 26.0]]))
    numberfractions = rng.uniform(0.01, 0.2, size=2)

    def write_dat(datpath: Path, idx: list[int], masses: list[float], qdots: list[float]) -> None:
        ntraj = len(idx)
        np.savez(
            datpath,
            pos=np.column_stack([np.full(ntraj, 0.2), np.full(ntraj, 1.0)]),
            idx=np.array(idx, dtype=float),
            state=np.full(ntraj, -1.0),
            mass=np.array(masses),
            qdot=np.tile(np.array(qdots)[:, np.newaxis], (1, ntimes)),
            hnuloss=np.zeros((ntraj, ntimes)),
            time=np.linspace(0.0, 2.0 * t_model_init_s, ntimes),
            nz=np.tile(numberfractions, (ntraj, 1)),
            t5out=np.column_stack([np.zeros((ntraj, 4)), np.full(ntraj, 0.3)]),
        )

    datpath_whole = tmp_path / "whole.npz"
    datpath_split = tmp_path / "split.npz"
    # the pieces have different masses and heating rates, thus a plain mean and a sum differ from the mass-weighted
    # mean of the whole trajectory, (1 * 1 + 2 * 2 + 3 * 4) / 6 = 17 / 6
    write_dat(datpath_whole, idx=[7], masses=[6e-3], qdots=[17.0 / 6.0 * 1e10])
    write_dat(datpath_split, idx=[7, 10007, 20007], masses=[1e-3, 2e-3, 3e-3], qdots=[1e10, 2e10, 4e10])

    results = [
        get_grid(
            datpath,
            isopath,
            0.4,
            model_dim=2,
            grid_dims=np.array([4, 8]),
            nodynej=False,
            nohmns=False,
            notorus=False,
            no_nu_trapping=False,
        )
        for datpath in (datpath_whole, datpath_split)
    ]
    (_, _, rho_whole, _, _, q_whole, _, _, _), (_, _, rho_split, _, _, q_split, _, _, _) = results

    assert np.amax(rho_whole) > 0.0
    np.testing.assert_allclose(rho_split, rho_whole, rtol=1e-10)
    np.testing.assert_allclose(q_split, q_whole, rtol=1e-10)
    for result in results:
        assert result[-1]["particleid"].unique().to_list() == [7]


@pytest.mark.parametrize(
    ("idx", "state", "masses"),
    [([1], [0.0], [1e-3]), ([2, 10002], [-1.0, -1.0], [1e-3, 2e-3])],
    ids=["unsplit", "split"],
)
def test_from_e2e_model_integrates_the_heating_to_the_model_time(
    tmp_path: Path, idx: list[int], state: list[float], masses: list[float]
) -> None:
    """The integral of qdot t / T ends at the model time T, between two network times.

    The integral ended at the network time nearest to T, which is 1.1 T here. A constant qdot then gave 0.605 qdot T
    and not qdot T / 2.
    """
    from artistools.inputmodel.from_e2e_model import get_grid
    from artistools.inputmodel.from_e2e_model import t_model_init_s

    qdot_ergpergps = 1e10
    isopath = tmp_path / "iso_table.npy"
    np.save(isopath, np.array([[2.0, 2.0], [30.0, 26.0]]))
    ntraj = len(idx)

    def write_dat(datpath: Path, time_by_t_model: list[float]) -> None:
        np.savez(
            datpath,
            pos=np.column_stack([np.full(ntraj, 0.2), np.full(ntraj, 1.0)]),
            idx=np.array(idx, dtype=float),
            state=np.array(state),
            mass=np.array(masses),
            qdot=np.full((ntraj, len(time_by_t_model)), qdot_ergpergps),
            hnuloss=np.zeros((ntraj, len(time_by_t_model))),
            time=np.array(time_by_t_model) * t_model_init_s,
            nz=np.full((ntraj, 2), 0.1),
            t5out=np.column_stack([np.zeros((ntraj, 4)), np.full(ntraj, 0.3)]),
        )

    def get_q(datpath: Path) -> list[float]:
        result = get_grid(
            datpath,
            isopath,
            0.4,
            model_dim=2,
            grid_dims=np.array([4, 8]),
            nodynej=False,
            nohmns=False,
            notorus=False,
            no_nu_trapping=False,
        )
        rho, q = result[2], result[5]
        assert np.any(rho > 0.0)
        qvalues: list[float] = q[rho > 0.0].tolist()
        return qvalues

    datpath = tmp_path / "e2emodel.npz"
    write_dat(datpath, [0.0, 0.3, 0.7, 1.1, 2.0])
    np.testing.assert_allclose(get_q(datpath), qdot_ergpergps * t_model_init_s / 2.0, rtol=1e-10)

    write_dat(datpath, [0.0, 0.3, 0.7, 0.9])
    with pytest.raises(ValueError, match="has an interval with no data"):
        get_q(datpath)

    # a single network time at T gives an interval of zero width. The interpolation then read a second network time,
    # which did not exist
    write_dat(datpath, [1.0])
    np.testing.assert_allclose(get_q(datpath), 0.0)


def write_e2e_tracers(datpath: Path, dftracers: pl.DataFrame) -> None:
    """Write a tracer file of an end-to-end model, and the nuclide table of He4 and W190 in the same folder.

    dftracers has one row for each tracer, with the columns idx, state, vel_on_c, theta, mass_msun, ye, qdot0, and
    X_W190. The mass fraction of He4 is 1 - X_W190. The specific heating rate is qdot0 at the first network time, and
    it decreases as t^-1.3. hnuloss is 0.1 of the heating rate.
    """
    time_s = np.geomspace(1e-2, 2e4, 40)
    qdot = np.outer(dftracers["qdot0"].to_numpy(), (time_s / time_s[0]) ** -1.3)
    massfracs = np.column_stack([1.0 - dftracers["X_W190"].to_numpy(), dftracers["X_W190"].to_numpy()])
    np.savez(
        datpath,
        pos=dftracers.select("vel_on_c", "theta").to_numpy(),
        idx=dftracers["idx"].cast(pl.Float64).to_numpy(),
        state=dftracers["state"].cast(pl.Float64).to_numpy(),
        mass=dftracers["mass_msun"].to_numpy(),
        qdot=qdot,
        hnuloss=0.1 * qdot,
        time=time_s,
        # the tracer file gives number fractions, which are the mass fractions divided by the mass numbers
        nz=massfracs / np.array([4.0, 190.0]),
        t5out=np.column_stack([np.zeros((dftracers.height, 4)), dftracers["ye"].to_numpy()]),
    )
    # the neutron number and the atomic number of He4 and W190
    np.save(datpath.parent / "iso_table.npy", np.array([[2, 2], [116, 74]]))


@pytest.mark.parametrize("excludedstates", [(-1,), (0, 1)], ids=["nodyn", "nohmns-notorus"])
def test_from_e2e_model_excluded_tracers_give_the_model_of_the_other_tracers(
    tmp_path: Path, excludedstates: tuple[int, ...]
) -> None:
    """The model with excluded tracers is the model of a tracer file without these tracers.

    --nodyn, --nohmns, and --notorus gave each excluded tracer a mass of 1e-30 Msun, but its kernel weight stayed
    almost the same. Thus the excluded tracers gave their Ye to the cells and decreased the heating. A cell with
    excluded tracers alone got a small density and not zero.
    """
    from artistools.inputmodel.from_e2e_model import get_grid

    rng = np.random.default_rng(seed=5)
    ndyn, nsecular = 100, 200
    ntraj = ndyn + nsecular
    state = np.concatenate([np.full(ndyn, -1), rng.choice([0, 1], size=nsecular)])
    isdyn = state == -1
    # the dynamical ejecta are faster than the secular ejecta, and the two types overlap from 0.1c to 0.2c
    dftracers = pl.DataFrame({
        "idx": np.arange(1, ntraj + 1),
        "state": state,
        "vel_on_c": np.where(isdyn, rng.uniform(0.1, 0.45, ntraj), rng.uniform(0.02, 0.2, ntraj)),
        "theta": np.arccos(rng.uniform(-1.0, 1.0, ntraj)),
        "mass_msun": np.where(isdyn, 6e-3 / ndyn, 3e-2 / nsecular),
        "ye": np.where(isdyn, 0.2, 0.4),
        "qdot0": np.where(isdyn, 2e18, 1e18),
        "X_W190": np.where(isdyn, 0.9, 0.1),
    })
    write_e2e_tracers(tmp_path / "all.npz", dftracers)
    # the kept tracers keep their ids
    write_e2e_tracers(tmp_path / "kept.npz", dftracers.filter(~pl.col("state").is_in(excludedstates)))

    for model_dim, grid_dims in ((2, (16, 32)), (3, (10, 10, 10))):
        withexclusion, withdeletion = (
            get_grid(
                tmp_path / filename,
                tmp_path / "iso_table.npy",
                0.5,
                model_dim,
                np.array(grid_dims),
                nodynej=isexcluded and -1 in excludedstates,
                nohmns=isexcluded and 0 in excludedstates,
                notorus=isexcluded and 1 in excludedstates,
                no_nu_trapping=True,
            )
            for filename, isexcluded in (("all.npz", True), ("kept.npz", False))
        )
        # the result gives the grid positions, then rho, the mass fractions, the nuclides, q, and Ye
        rhoindex = model_dim
        np.testing.assert_array_equal(withexclusion[rhoindex] > 0.0, withdeletion[rhoindex] > 0.0)
        for offset, name in ((0, "rho"), (1, "X"), (3, "q"), (4, "Ye")):
            np.testing.assert_allclose(
                withexclusion[rhoindex + offset],
                withdeletion[rhoindex + offset],
                rtol=1e-10,
                atol=0.0,
                err_msg=f"{model_dim}D {name}",
            )
        pltest.assert_frame_equal(
            withexclusion[-1].sort("cellindex", "particleid"),
            withdeletion[-1].sort("cellindex", "particleid"),
            rel_tol=1e-10,
        )


@pytest.mark.parametrize(
    ("model_dim", "grid_dims", "theta_max"),
    [(2, (6, 10), np.pi / 2), (2, (6, 10), np.pi), (3, (8, 8, 8), np.pi)],
    ids=["2d-equatorial-symmetry", "2d", "3d"],
)
def test_from_e2e_model_blocks_of_cells_give_the_map_of_one_block(
    tmp_path: Path, model_dim: int, grid_dims: tuple[int, ...], theta_max: float
) -> None:
    """The interpolation in blocks of cells gives the map and the particle contributions of one block of all cells.

    The interpolation held arrays of all the pairs of a cell and a tracer, thus the default 3D grid needed
    approximately 19 GB. A block of 7 cells does not divide the number of cells, thus the last block is smaller. The
    tracers of the first case are above the equator, thus the map takes equatorial symmetry.
    """
    from artistools.inputmodel.from_e2e_model import get_grid

    rng = np.random.default_rng(seed=3)
    ntraj = 90
    isdyn = np.arange(ntraj) < 30
    write_e2e_tracers(
        tmp_path / "e2emodel.npz",
        pl.DataFrame({
            "idx": np.arange(1, ntraj + 1),
            "state": np.where(isdyn, -1, rng.choice([0, 1], size=ntraj)),
            "vel_on_c": rng.uniform(0.02, 0.5, ntraj),
            "theta": rng.uniform(0.0, theta_max, ntraj),
            "mass_msun": rng.uniform(1e-4, 3e-4, ntraj),
            "ye": np.where(isdyn, 0.2, 0.4),
            "qdot0": np.where(isdyn, 2e18, 1e18),
            "X_W190": np.where(isdyn, 0.9, 0.1),
        }),
    )

    oneblock, blocks = (
        get_grid(
            tmp_path / "e2emodel.npz",
            tmp_path / "iso_table.npy",
            0.4,
            model_dim,
            np.array(grid_dims),
            nodynej=True,
            nohmns=False,
            notorus=False,
            no_nu_trapping=True,
            ncellsperblock=ncellsperblock,
        )
        for ncellsperblock in (math.prod(grid_dims), 7)
    )

    assert oneblock[-2] == (2 if theta_max < np.pi else 1)
    for oneblockvalues, blockvalues in zip(oneblock[:-2], blocks[:-2], strict=True):
        np.testing.assert_allclose(blockvalues, oneblockvalues, rtol=1e-12, atol=0.0)
    pltest.assert_frame_equal(blocks[-1], oneblock[-1], rel_tol=1e-12, abs_tol=0.0)
    # the rows of a cylindrical grid run over z, then rcyl, then the particle id
    if model_dim == 2:
        assert blocks[-1]["cellindex"].is_sorted()


@pytest.mark.parametrize("coordinates", ["cylindrical2d", "spherical2d", "cartesian3d"])
def test_from_e2e_model_equatorial_symmetry_gives_the_model_of_the_mirrored_tracers(
    tmp_path: Path, coordinates: str
) -> None:
    """The tracers above the equator give the model of these tracers and their mirror images below the equator.

    The kernel sums of a model with equatorial symmetry left out the mirror image (rcyl, -z) of each tracer. Thus
    the cells next to the equator got too little density. The normalisation of the total mass then gave too much
    density to the other cells.
    """
    from artistools.constants import C_cm_per_s
    from artistools.inputmodel.from_e2e_model import get_grid
    from artistools.inputmodel.from_e2e_model import t_model_init_s
    from artistools.inputmodel.maptogrid import get_spherical_grid_edges

    rng = np.random.default_rng(seed=3)
    ntraj = 200
    vmax_on_c = 0.5
    costheta = rng.uniform(0.01, 1.0, ntraj)
    dfupper = pl.DataFrame({
        "idx": np.arange(1, ntraj + 1),
        "state": np.zeros(ntraj, dtype=np.int64),
        # dm/dv is proportional to v^-2 from 0.03c to 0.45c
        "vel_on_c": 1.0 / (1.0 / 0.03 - rng.uniform(size=ntraj) * (1.0 / 0.03 - 1.0 / 0.45)),
        "theta": np.arccos(costheta),
        "mass_msun": np.full(ntraj, 1e-2 / ntraj),
        "ye": 0.1 + 0.3 * costheta**2,
        "qdot0": 1e18 * (1.0 + costheta),
        "X_W190": 0.9 * (1.0 - costheta**2),
    })
    write_e2e_tracers(tmp_path / "upper.npz", dfupper)
    write_e2e_tracers(
        tmp_path / "mirrored.npz",
        pl.concat([dfupper, dfupper.with_columns(idx=pl.col("idx") + ntraj, theta=np.pi - pl.col("theta"))]),
    )

    model_dim = 3 if coordinates == "cartesian3d" else 2
    grid_dims = {"cylindrical2d": (16, 32), "spherical2d": (16, 20), "cartesian3d": (12, 12, 12)}[coordinates]
    sphericaledges_cm = (
        get_spherical_grid_edges(vmax_on_c * C_cm_per_s * t_model_init_s, grid_dims[0], grid_dims[1], 1)
        if coordinates == "spherical2d"
        else None
    )
    upperresult, mirroredresult = (
        get_grid(
            tmp_path / filename,
            tmp_path / "iso_table.npy",
            vmax_on_c,
            model_dim,
            np.array(grid_dims),
            nodynej=False,
            nohmns=False,
            notorus=False,
            no_nu_trapping=False,
            sphericaledges_cm=sphericaledges_cm,
        )
        for filename in ("upper.npz", "mirrored.npz")
    )
    assert (upperresult[-2], mirroredresult[-2]) == (2, 1)

    # the result gives the grid positions, then rho, the mass fractions, the nuclides, q, and Ye. The cylindrical grid
    # of a model with equatorial symmetry holds the upper half alone
    rhoindex = {"cylindrical2d": 2, "spherical2d": 0, "cartesian3d": 3}[coordinates]
    firstupperrow = grid_dims[1] // 2 if coordinates == "cylindrical2d" else 0
    rho_mirrored = mirroredresult[rhoindex][..., firstupperrow:]
    # the rounding of the positions of the mirror tracers changes a kernel value near its edge by more than 1e-12. Over
    # 30 seeds, the cells above 1e-9 of the largest density agreed to 1.3e-13
    hasmass = rho_mirrored > 1e-9 * rho_mirrored.max()
    for offset, name in ((0, "rho"), (1, "X"), (3, "q"), (4, "Ye")):
        np.testing.assert_allclose(
            upperresult[rhoindex + offset][..., hasmass],
            mirroredresult[rhoindex + offset][..., firstupperrow:][..., hasmass],
            rtol=1e-12,
            atol=0.0,
            err_msg=name,
        )


def test_maptogrid_keeps_the_mirror_symmetry_of_the_particles(tmp_path: Path) -> None:
    """Two equal particles at x = -1000 and x = +1000 give a grid that is symmetric under x, y, z -> -x, -y, -z.

    The kernel sampled each cell at its lower corner, which grid.dat gives as pos_x_min. Thus the cell
    [-1000, -500] held the kernel peak, and its mirror cell [500, 1000] held the kernel value 500 away.
    """
    from artistools.inputmodel.maptogrid import maptogrid

    def snapshotline(particleid: int, x: float) -> str:
        values = [0.0] * 31
        values[0] = particleid
        values[1] = 300.0  # h
        values[2] = x
        for column in (14, 15, 16, 17):  # pmass, rho, p, rho_rst
            values[column] = 1.0
        values[20] = 0.3  # ye
        return " ".join(str(value) for value in values)

    snapshotpath = tmp_path / "ejectasnapshot.dat"
    snapshotpath.write_text(snapshotline(1, -1000.0) + "\n" + snapshotline(2, 1000.0) + "\n", encoding="utf-8")

    ncoordgrid = 4
    maptogrid(
        snapshotpath,
        tmp_path,
        ncoordgrid=(ncoordgrid,) * 3,
        dtextra_seconds=0.0,
        setgrid_fractionrmax=1.0,
        modifysmoothinglength="none",
    )

    dfgrid = at.misc.read_wsv(tmp_path / "grid.dat", skip_rows=3)
    rho = dfgrid["rho"].to_numpy().reshape((ncoordgrid, ncoordgrid, ncoordgrid), order="F")

    assert rho.max() > 0.0
    np.testing.assert_allclose(rho, rho[::-1, ::-1, ::-1], rtol=1e-10)
    # the lower edges of the cells span -rmax to rmax minus one cell width
    assert dfgrid["pos_x_min"].min() == pytest.approx(-1000.0)
    assert dfgrid["pos_x_min"].max() == pytest.approx(500.0)


@pytest.mark.parametrize(
    ("ncoordgrid", "positive_axis", "expectedlayer"), [(4, True, 2), (4, False, 1), (5, True, 2), (5, False, 2)]
)
def test_get_2d_slice_takes_the_side_of_the_axis(ncoordgrid: int, positive_axis: bool, expectedlayer: int) -> None:
    """-axis=-z takes the layer below the origin, and -axis=+z the layer above it.

    The parser read the sign of -axis, but the slice ignored it. Thus both signs gave the layer with pos_z_min == 0.
    The centre layer of an odd grid holds the origin, thus both signs give that layer.
    """
    from artistools.inputmodel.plotinitialcomposition import get_2d_slice_through_3d_model

    dfmodel, modelmeta = get_empty_3d_model(ncoordgrid=ncoordgrid, vmax=1e9, t_model_init_days=1.0)
    dfmodel = dfmodel.collect()
    wid = modelmeta["wid_init_z"]

    dfslice = get_2d_slice_through_3d_model(dfmodel, "z", modelmeta, "x", "y", positive_axis=positive_axis)

    assert dfslice.height == ncoordgrid**2
    assert dfslice["pos_z_min"].to_numpy() == pytest.approx(-modelmeta["vmax_cmps"] * day_to_s + expectedlayer * wid)


def test_plotinitialcomposition_negative_axis_plots_the_layer_below_the_origin(tmp_path: Path) -> None:
    """The command with -axis=-z draws the densities of the layer whose upper edge is the origin."""
    with mock.patch.object(mplax.Axes, "imshow", side_effect=mplax.Axes.imshow, autospec=True) as mockimshow:
        at.inputmodel.plotinitialcomposition.main(argsraw=["rho", str(modelpath_3d), "-axis=-z", "-o", str(tmp_path)])

    dfmodel, modelmeta = get_derived_modeldata(modelpath_3d)
    dfmodel = dfmodel.collect()
    # the cells of a layer go with x fastest, thus a reshape gives the rows of y and the columns of x
    shape = (modelmeta["ncoordgridy"], modelmeta["ncoordgridx"])
    layerbelow, layerabove = (
        dfmodel.filter(selection).sort("inputcellid")["rho"].to_numpy().reshape(shape)
        for selection in (
            pl.col("pos_z_max").abs() < 0.01 * modelmeta["wid_init_z"],
            pl.col("pos_z_min").abs() < 0.01 * modelmeta["wid_init_z"],
        )
    )
    # the two layers differ, thus the plot of the wrong layer gives other values
    assert not np.allclose(layerbelow, layerabove)
    np.testing.assert_allclose(np.asarray(mockimshow.call_args.args[1]), layerbelow, rtol=1e-6)


def test_save_modeldata_1d_keeps_a_negative_custom_value(tmp_path: Path) -> None:
    """A negative value of a custom column of a 1D model survives a write and a read.

    The writer gave 0.0 to each value that was not above zero, thus it lost a negative value. The 3D
    writer kept the sign. A NaN value still becomes zero. A negative mass fraction, e.g. from the noise of an
    interpolation, still becomes zero, because ARTIS needs a valid composition.
    """
    dfmodel = pl.DataFrame({
        "inputcellid": [1, 2, 3],
        "vel_r_max_kmps": [1000.0, 2000.0, 3000.0],
        "logrho": [-10.0, -11.0, -12.0],
        "X_Fegroup": [1.0, 1.0, 1.0],
        "X_Ni56": [0.5, -1.0e-12, 0.3],
        "mycolumn": [-3.2e4, 6.0, float("nan")],
    })
    at.inputmodel.save_modeldata(
        dfmodel, outpath=tmp_path, modelmeta={"dimensions": 1, "t_model_init_days": 1.0}, extracols=["mycolumn"]
    )

    dfwritten = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[0].collect()

    assert dfwritten["mycolumn"].to_list() == pytest.approx([-3.2e4, 6.0, 0.0])
    assert dfwritten["X_Ni56"].to_list() == pytest.approx([0.5, 0.0, 0.3])


def test_save_modeldata_3d_gives_zero_for_a_nan_and_for_a_negative_mass_fraction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A 3D model of format version 1 follows the rules of the 1D writer, because sn3d stops for a NaN.

    A warning gives the number of the changed values, because the true values are not known. abundances.txt has the
    same rule. A NaN density gives an error, because the writer cannot tell if the cell is empty.
    """
    dfmodel, modelmeta = get_empty_3d_model(ncoordgrid=2, vmax=1e9, t_model_init_days=1.0)
    values = [0.5, *[0.25] * 6, 0.5]
    dfmodel = dfmodel.with_columns(
        rho=pl.lit(1e-12),
        X_Ni56=pl.Series([math.nan, *values[1:]]),
        X_Co56=pl.Series([-1e-3, *values[1:]]),
        mycolumn=pl.Series([math.nan, -2.0, *values[2:]]),
    )
    dfelabundances = dfmodel.select("inputcellid", X_Ni=pl.col("X_Ni56"), X_Co=pl.col("X_Co56"))
    at.inputmodel.save_modeldata(
        dfmodel, outpath=tmp_path, modelmeta=modelmeta, extracols=["mycolumn"], dfelabundances=dfelabundances
    )
    warnings = capsys.readouterr().err
    assert "model.txt gets 0 for 3 values" in warnings
    assert "X_Ni56 (1), X_Co56 (1), mycolumn (1)" in warnings
    assert "abundances.txt gets 0 for 2 values" in warnings

    for filename in ("model.txt", "abundances.txt"):
        with at.zopen(tmp_path / filename) as fwritten:
            celllines = [line for line in fwritten.read().splitlines() if not line.startswith("#")]
        assert "nan" not in " ".join(celllines).lower()
    dfabundwritten = at.inputmodel.scan_initelemabundances(tmp_path).collect()
    assert dfabundwritten["X_Ni"].to_list() == pytest.approx([0.0, *values[1:]])
    assert dfabundwritten["X_Co"].to_list() == pytest.approx([0.0, *values[1:]])

    for density in (-1e-12, math.nan, None):
        with pytest.raises(ValueError, match="The number of cells with an invalid density is 1"):
            at.inputmodel.save_modeldata(
                dfmodel.with_columns(rho=pl.Series([density, *[1e-12] * 7])), outpath=tmp_path, modelmeta=modelmeta
            )
    dfwritten = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[0].collect()
    assert dfwritten["X_Ni56"].to_list() == pytest.approx([0.0, *values[1:]])
    assert dfwritten["X_Co56"].to_list() == pytest.approx([0.0, *values[1:]])
    assert dfwritten["mycolumn"].to_list() == pytest.approx([0.0, -2.0, *values[2:]])


def test_add_mass_to_center_fills_a_sphere_symmetric_about_the_origin() -> None:
    """The hole takes each cell whose centre lies inside 0.1 c, and the filled set is mirror-symmetric.

    The lower corner of each cell set its radius, thus the hole reached one cell further on the positive
    side of each axis than on the negative side.
    """
    from artistools.constants import C_cm_per_s as CLIGHT
    from artistools.inputmodel.modelfromhydro import add_mass_to_center

    ncoordgrid = 8
    t_model_days = 1.0
    xmax = 0.2 * CLIGHT * t_model_days * day_to_s
    wid = 2 * xmax / ncoordgrid
    indices = np.arange(ncoordgrid)
    posmin = -xmax + wid * indices
    gridx, gridy, gridz = np.meshgrid(posmin, posmin, posmin, indexing="ij")
    griddata = pl.DataFrame({
        "inputcellid": np.arange(1, ncoordgrid**3 + 1),
        "pos_x_min": gridx.flatten(order="F"),
        "pos_y_min": gridy.flatten(order="F"),
        "pos_z_min": gridz.flatten(order="F"),
        "rho": np.zeros(ncoordgrid**3),
        "Ye": np.zeros(ncoordgrid**3),
    })

    modelmeta = {"dimensions": 3, "t_model_init_days": t_model_days, "wid_init": wid}
    dffilled = add_mass_to_center(griddata, modelmeta)

    filled = (dffilled["rho"].to_numpy() > 0.0).reshape((ncoordgrid, ncoordgrid, ncoordgrid), order="F")
    assert filled.any()
    np.testing.assert_array_equal(filled, filled[::-1, ::-1, ::-1])
    centreradius = np.sqrt((gridx + wid / 2) ** 2 + (gridy + wid / 2) ** 2 + (gridz + wid / 2) ** 2)
    np.testing.assert_array_equal(filled, centreradius < 0.1 * CLIGHT * t_model_days * day_to_s)


@pytest.mark.parametrize(("nbins", "vmax_cmps"), [(None, 6.5e9), (5, 4.0e9)])
def test_get_coarse_velocity_bins_cover_the_outermost_cell(nbins: int | None, vmax_cmps: float) -> None:
    """The last coarse bin ends above the largest mid-point velocity, thus the outer cells keep their mass.

    The number of bins was the integer part of the velocity range over the bin width. Thus the last bin ended
    at or below the outermost cell, and get_binned_profile dropped that cell. The bins of -nbins ended at vmax, and the
    corner cells of a 3D grid are beyond it.
    """
    from artistools.inputmodel.plotdensity import get_binned_profile
    from artistools.inputmodel.plotdensity import get_coarse_velocity_bins

    dfmodel = pl.DataFrame({"vel_r_mid": [1.0e9, 2.0e9, 4.0e9, 5.0e9, 6.5e9], "mass_g": [1.0, 1.0, 1.0, 1.0, 1.0]})

    binedges = get_coarse_velocity_bins(dfmodel, nbins=nbins, vmax_cmps=vmax_cmps)
    assert binedges[-1] > 6.5e9

    _, binned_massvals, _ = get_binned_profile(dfmodel, binedges, plotye=False)
    binwidths_on_c = np.diff([0.0, *binedges]) / at.constants.C_cm_per_s
    assert np.sum(binned_massvals[::2] * binwidths_on_c) * at.constants.Msun_to_g == pytest.approx(5.0)


def test_apply_density_perturbations_keeps_the_cells_outside_vmax() -> None:
    """The sinusoidal perturbation changes a cell inside the sphere of radius vmax and no cell outside it.

    The mask compared the radius with 1, but the coordinates are in units of c and span only -vmax to
    vmax. Thus the mask had no effect, and the radius had no z component.
    """
    from artistools.inputmodel.from_e2e_model import apply_density_perturbations

    ncoordgrid = 4
    vmax = 0.5
    dfmodel = pl.DataFrame({"rho": np.ones(ncoordgrid**3)})

    dfperturbed = apply_density_perturbations(dfmodel, vmax, ("sinusoidal", 0.3, 0.3))

    rho = dfperturbed["rho"].to_numpy().reshape((ncoordgrid, ncoordgrid, ncoordgrid), order="F")
    posmid = -vmax + (np.arange(ncoordgrid) + 0.5) * (2 * vmax / ncoordgrid)
    gridx, gridy, gridz = np.meshgrid(posmid, posmid, posmid, indexing="ij")
    outside = np.sqrt(gridx**2 + gridy**2 + gridz**2) > vmax

    assert outside.any()
    assert (~outside).any()
    np.testing.assert_allclose(rho[outside], 1.0)
    assert np.all(np.abs(rho[~outside] - 1.0) > 0.1)


@pytest.mark.parametrize("outputdimensions", [0, 1])
def test_dimension_reduce_keeps_the_centre_cell_of_an_odd_grid(outputdimensions: int) -> None:
    """A 5^3 model has a centre cell with a mid-point velocity of zero, and the reduction keeps its mass.

    The bins were closed on the right, thus a velocity of exactly zero fell below the first bin and the
    filter dropped the cell.
    """
    ncoordgrid = 5
    dfmodel3d, modelmeta_3d = get_empty_3d_model(ncoordgrid=ncoordgrid, vmax=1e9, t_model_init_days=1.0)
    dfmodel3d = dfmodel3d.collect().with_columns(rho=pl.lit(1.0))
    dfmodel3d_derived = at.inputmodel.add_derived_cols_to_modeldata(dfmodel3d, modelmeta=modelmeta_3d).collect()
    assert dfmodel3d_derived.filter(pl.col("vel_r_mid") == 0).height == 1

    mass_inside_vmax = dfmodel3d_derived.filter(pl.col("vel_r_mid") <= modelmeta_3d["vmax_cmps"])["mass_g"].sum()
    dfmodel_lowerd, _, _, _ = at.inputmodel.dimension_reduce_model(
        dfmodel=dfmodel3d_derived.select([*dfmodel3d.columns, "mass_g"]),
        modelmeta=modelmeta_3d,
        outputdimensions=outputdimensions,
    )

    assert dfmodel_lowerd["mass_g"].sum() == pytest.approx(mass_inside_vmax, rel=1e-10)


@pytest.mark.parametrize("zero_density", [False, True])
def test_dimension_reduce_keeps_abundances_of_empty_shells(tmp_path: Path, zero_density: bool) -> None:
    """Keep abundance rows for shells with no source cells and shells with zero mass."""
    xmax = 1e9 * day_to_s
    cellindices = np.arange(8)
    dfmodel = pl.DataFrame({
        "inputcellid": cellindices + 1,
        "pos_rcyl_mid": (cellindices % 4 + 0.5) * xmax / 4,
        "pos_z_mid": (cellindices // 4 - 0.5) * xmax,
        "rho": [0.0] * 8 if zero_density else [1.0, 1.0, 2.0, 1.0, 3.0, 2.0, 1.0, 4.0],
    })
    modelmeta = {
        "dimensions": 2,
        "npts_model": 8,
        "ncoordgridrcyl": 4,
        "ncoordgridz": 2,
        "wid_init_rcyl": xmax / 4,
        "wid_init_z": xmax,
        "t_model_init_days": 1.0,
        "vmax_cmps": 1e9,
    }
    dfabundances = dfmodel.select("inputcellid").with_columns(
        X_Fe=pl.Series([0.0] * 4 + [1.0] * 4), X_Ni=pl.Series([1.0] * 4 + [0.0] * 4)
    )
    dfmodel_out, dfabundances_out, _, modelmeta_out = at.inputmodel.dimension_reduce_model(
        dfmodel, outputdimensions=1, dfelabundances=dfabundances, modelmeta=modelmeta
    )
    assert dfabundances_out is not None

    expected_abundances = pl.DataFrame({
        "inputcellid": [1, 2, 3, 4],
        "X_Fe": [0.0] * 4 if zero_density else [0.0, 0.0, 9 / 13, 1 / 3],
        "X_Ni": [0.0] * 4 if zero_density else [0.0, 0.0, 4 / 13, 2 / 3],
    })
    # The cylindrical cell volumes are proportional to 1, 3, 5, and 7 at each height.
    expected_masses = np.array([0.0] * 4 if zero_density else [0.0, 0.0, 13.0, 15.0]) * math.pi * xmax**3 / 16
    assert modelmeta_out["npts_model"] == 4
    pltest.assert_frame_equal(dfmodel_out.select("inputcellid"), expected_abundances.select("inputcellid"))
    pltest.assert_frame_equal(dfabundances_out.select(expected_abundances.columns), expected_abundances)
    np.testing.assert_allclose(dfabundances_out["mass_g"], expected_masses)
    np.testing.assert_allclose(dfmodel_out["mass_g"], expected_masses)

    modelfolder = tmp_path / "model2d"
    modelfolder.mkdir()
    at.inputmodel.save_modeldata(dfmodel, outpath=modelfolder, modelmeta=modelmeta)
    at.inputmodel.save_initelemabundances(dfabundances, outpath=modelfolder)
    at.inputmodel.makeartismodel.main(
        argsraw=[], modelpath=[modelfolder], dimensionreduce=1, outputpath=tmp_path / "output"
    )
    reducedfolder = tmp_path / "output" / "model2d_dimreduce_1d"
    dfmodel_read, modelmeta_read = at.inputmodel.scan_modeldata(reducedfolder)
    dfabundances_read = at.inputmodel.scan_initelemabundances(reducedfolder)
    assert modelmeta_read["npts_model"] == 4
    pltest.assert_frame_equal(
        dfmodel_read.select("inputcellid").collect(), expected_abundances.select("inputcellid"), check_dtypes=False
    )
    pltest.assert_frame_equal(
        dfabundances_read.select(expected_abundances.columns).collect(),
        expected_abundances,
        check_dtypes=False,
        rel_tol=1e-6,
    )

    # Cells 3 and 7 supply the outer shell. A single missing row can change its composition.
    for missing in ([3], [3, 7]):
        with pytest.raises(ValueError, match="one row for each cell"):
            at.inputmodel.dimension_reduce_model(
                dfmodel,
                outputdimensions=1,
                dfelabundances=dfabundances.filter(~pl.col("inputcellid").is_in(missing)),
                modelmeta=modelmeta,
            )


def test_scan_modeldata_reads_a_header_comment_with_a_quotation_mark(tmp_path: Path) -> None:
    """A header comment with one quotation mark must not hide the cells from the fast reader.

    The reader took the quotation mark as the start of a quoted field. Thus it skipped the cells after the
    header, and it gave an error for an empty file. save_modeldata writes such a comment again.
    """
    dfmodel, modelmeta = at.inputmodel.scan_modeldata(modelpath_3d, printwarningsonly=True)
    dfmodel = dfmodel.collect()
    at.inputmodel.save_modeldata(
        dfmodel, outpath=tmp_path, modelmeta=modelmeta | {"headercommentlines": ['DDT "N100 model']}
    )

    dfmodel_read, modelmeta_read = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)

    assert modelmeta_read["headercommentlines"] == ['DDT "N100 model']
    pltest.assert_frame_equal(dfmodel_read.collect(), dfmodel, rel_tol=1e-6)


@pytest.mark.parametrize(
    "modeltext",
    [
        "3\n1.0\n0 1000 -10 0.1 0.2 0 0 0\n1 2000 -11 0.3 0.4 0 0 0\n2 3000 -12 0.5 0.6 0 0 0\n",
        "3\n1.0\n0 1000 -10\n0.1 0.2 0 0 0\n1 2000 -11\n0.3 0.4 0 0 0\n2 3000 -12\n0.5 0.6 0 0 0\n",
    ],
    ids=["onelinepercell", "twolinespercell"],
)
def test_scan_modeldata_1d_cell_ids_can_start_at_zero(tmp_path: Path, modeltext: str) -> None:
    """sn3d takes the id of the first cell, 0 or 1, as the start of the cell index.

    The reader took each id as one more than the cell index. Thus the first cell got the index -1, and the
    second line of each cell of a file with two lines for each cell went to the next cell.
    """
    (tmp_path / "model.txt").write_text(modeltext, encoding="utf-8")

    dfmodel = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[0].collect()

    assert dfmodel["inputcellid"].to_list() == [0, 1, 2]
    assert dfmodel["modelgridindex"].to_list() == [0, 1, 2]
    assert dfmodel["X_Ni56"].to_list() == pytest.approx([0.2, 0.4, 0.6])


def test_scan_modeldata_2d_cell_ids_can_start_at_zero(tmp_path: Path) -> None:
    """A 2D model with the ids 0 to 7 reads, and its cell positions agree with the cell index from 0."""
    write_2d_model(tmp_path, ncoordgridrcyl=2, ncoordgridz=4, vmax_cmps=1e9, t_model_days=1.0, firstcellid=0)

    dfmodel = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[0].collect()

    assert dfmodel["modelgridindex"].to_list() == list(range(8))


@pytest.mark.parametrize(("inner", "outer"), [(2000, 1000), (1000, 1000), (0, 1000)])
def test_model_shells_need_positive_widths(tmp_path: Path, inner: int, outer: int) -> None:
    (tmp_path / "model.txt").write_text(f"2\n1.0\n1 {inner} -10 0 0 0 0 0\n2 {outer} -10 0 0 0 0 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="vel_r_max_kmps"):
        at.inputmodel.scan_modeldata(tmp_path)


def test_thin_shells_can_have_one_float32_velocity(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """sn3d compares the velocities as doubles, thus it accepts these two shells."""
    cellrows = "1 49999.999 -10 0 0 0 0 0\n2 50000.000 -10 0 0 0 0 0\n"
    (tmp_path / "model.txt").write_text(f"2\n1.0\n{cellrows}", encoding="utf-8")
    assert np.float32(49999.999) == np.float32(50000.0)
    dfmodel, modelmeta = at.inputmodel.scan_modeldata(tmp_path)
    assert modelmeta["npts_model"] == 2
    assert dfmodel.collect_schema()["vel_r_max_kmps"] == pl.Float32

    # a cache that the reader rejects gets a replacement, thus the first read below writes a valid cache
    (tmp_path / "model.txt.parquet").write_bytes(b"not a cache")
    at.inputmodel.scan_modeldata(tmp_path)
    capsys.readouterr()
    assert at.inputmodel.scan_modeldata(tmp_path)[1]["npts_model"] == 2
    assert "Will regenerate" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("shells", "message"),
    [
        ({"logrho": [-10.0, math.nan]}, "Cell 2 has logrho = nan"),
        ({"logrho": [-10.0, math.inf]}, "Cell 2 has logrho = inf"),
        ({"logrho": [-10.0, None]}, "Cell 2 has logrho = None"),
        ({"rho": [1e-10, math.nan], "logrho": [-10.0, -99.0]}, "Cell 2 has rho = nan"),
        ({"vel_r_max_kmps": [2000.0, 1000.0]}, "strictly increasing order"),
        # the writer gives two decimals, thus these two shells get one velocity
        ({"vel_r_max_kmps": [1000.001, 1000.002]}, "strictly increasing order"),
    ],
)
def test_save_modeldata_1d_stops_for_shells_that_the_reader_refuses(
    tmp_path: Path, shells: dict[str, list[float | None]], message: str
) -> None:
    """The check must come before the write, thus the earlier model stays."""
    values = {"inputcellid": [1, 2], "vel_r_max_kmps": [1000.0, 2000.0], "logrho": [-10.0, -10.0]}
    at.inputmodel.save_modeldata(pl.DataFrame(values), outpath=tmp_path, dimensions=1, t_model_init_days=1.0)
    oldmodel = (tmp_path / "model.txt.zst").read_bytes()
    with pytest.raises(ValueError, match=message):
        at.inputmodel.save_modeldata(
            pl.DataFrame(values | shells), outpath=tmp_path, dimensions=1, t_model_init_days=1.0
        )
    assert (tmp_path / "model.txt.zst").read_bytes() == oldmodel


@pytest.mark.parametrize("density", ["nan", "-5e-11"])
def test_conversions_stop_for_an_invalid_density_in_the_source(tmp_path: Path, density: str) -> None:
    """The logarithm changed a NaN density to an empty shell, and a mean hid a negative density."""
    from artistools.inputmodel import make1dslicefrom3d

    source = tmp_path / "source"
    source.mkdir()
    write_version_1_nickel_model(source, "1e-7")
    modelfile = source / "model.txt"
    lines = modelfile.read_text(encoding="utf-8").splitlines()
    cellvalues = lines[-1].split()
    cellvalues[4] = density
    modelfile.write_text("\n".join([*lines[:-1], " ".join(cellvalues)]) + "\n", encoding="utf-8")
    makemodel = at.inputmodel.makeartismodel.main
    output = tmp_path / "output"
    for command, flags in (
        (makemodel, ["--dimensionreduce", "1"]),
        (makemodel, ["--dimensionreduce", "0"]),
        (makemodel, ["--downscale3dgrid", "-outputgridsize", "1"]),
        (make1dslicefrom3d.main, ["--force"]),
        (at.inputmodel.slice1dfromconein3dmodel.main, ["--nshells", "1", "--coneangle", "170", "--force"]),
    ):
        with pytest.raises(ValueError, match="number of cells with an invalid density is 1"):
            command(argsraw=[*flags, "-o", str(output), str(source)])
        assert not list(output.rglob("model*.txt*"))


def test_cached_model_needs_positive_shell_widths(tmp_path: Path) -> None:
    textfile = tmp_path / "model.txt"
    textfile.write_text("2\n1.0\n1 2000 -10 0 0 0 0 0\n2 1000 -10 0 0 0 0 0\n", encoding="utf-8")
    metadata = {"formatversion": 1, "dimensions": 1, "npts_model": 2, "vmax_cmps": 2e8, "t_model_init_days": 1.0}
    pl.DataFrame({"inputcellid": [1, 2], "vel_r_max_kmps": [2000.0, 1000.0]}).write_parquet(
        tmp_path / "model.txt.parquet",
        metadata={
            "cacheversion": str(CACHEVERSION),
            "textsource_mtime": str(textfile.stat().st_mtime),
            "modelmeta_json": json.dumps(metadata),
        },
    )
    with pytest.raises(ValueError, match="vel_r_max_kmps"):
        at.inputmodel.scan_modeldata(tmp_path)


def test_scan_modeldata_3d_cell_ids_can_start_at_zero(tmp_path: Path) -> None:
    """A 3D model with the ids 0 to 7 gives the cell index 0 to 7."""
    lzdfmodel, modelmeta = get_empty_3d_model(ncoordgrid=2, vmax=1e9, t_model_init_days=1.0)
    dfmodel = lzdfmodel.collect().with_columns(pl.col("inputcellid") - 1, rho=pl.lit(1e-10))
    at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta=modelmeta)

    dfmodel_read = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[0].collect()

    assert dfmodel_read["inputcellid"].to_list() == list(range(8))
    assert dfmodel_read["modelgridindex"].to_list() == list(range(8))


@pytest.mark.parametrize(
    ("modeltext", "match"),
    [
        ("5\n1.0\n1 1000 -10 0 0 0 0 0\n2 2000 -10 0 0 0 0 0\n3 3000 -10 0 0 0 0 0\n", "found only 3 cells"),
        ("5\n1.0\n1  1000 -10 0 0 0 0 0\n2  2000 -10 0 0 0 0 0\n", "found only 2 cells"),
        ("3\n1.0\n1 1000 -10\n0 0 0 0 0\n2 2000 -10\n0 0 0 0 0\n3 3000 -10\n", "found only 2 cells"),
        ("3\n1.0\n", "found only 0 cells"),
        ("3\n1.0\n1 1000 -10 0 0 0 0 0\n2 2000 -10 0 0 0 0 0\n4 3000 -10 0 0 0 0 0\n", "increase by one"),
    ],
    ids=["fastreader", "slowreader", "twolinespercell", "nocells", "missingid"],
)
def test_scan_modeldata_rejects_a_model_with_missing_cells(tmp_path: Path, modeltext: str, match: str) -> None:
    """A model.txt with fewer cells than its header gives, or with a gap in the ids, stops with a message, as in sn3d.

    The reader gave the cells that the file held, and the vmax of a 1D model then came from the last of them.
    """
    (tmp_path / "model.txt").write_text(modeltext, encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)


@pytest.mark.parametrize(
    ("modeltext", "match"),
    [
        ("9\n1.0\n1e9\n1 0 0 0 1e-10 1 0 0 0 0\n", "needs n x n x n cells, but the header gives 9 cells"),
        ("2 2\n1.0\n1 0 0 1e-10 1 0 0 0 0\n", "must give vmax"),
        ("1\n1.0\n1e9\n1 0 0 0 1e-10 1 0 0 0 0 0\n", "has 11 values, but a file with no column names needs 10 or 12"),
        ("1\n1.0\n#inputcellid vel_r_max_kmps logrho\n1 1000 -10 0\n", "but the header gives 3 column names"),
    ],
)
def test_scan_modeldata_names_the_fault_of_a_malformed_file(tmp_path: Path, modeltext: str, match: str) -> None:
    """A wrong cell count or a wrong number of columns gave an AssertionError with no text."""
    (tmp_path / "model.txt").write_text(modeltext, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        at.inputmodel.scan_modeldata(tmp_path)


def test_model_from_a_map_names_the_fault_of_a_malformed_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A grid.dat that is not a cube and a tmerger.txt with no comment line gave an AssertionError with no text."""
    (tmp_path / "test_info.dat").write_text("0 0 20000.0\n", encoding="utf-8")
    (tmp_path / "tmerger.txt").write_text("# time of merger in geom units\n0.0\n", encoding="utf-8")
    (tmp_path / "grid.dat").write_text(
        "2\n0.0\n1000.0\ngridindex pos_x_min pos_y_min pos_z_min rho Ye tracercount\n"
        "1 -1000 -1000 -1000 1e-10 0.1 1\n2 0 -1000 -1000 1e-10 0.1 1\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        at.inputmodel.modelfromhydro.read_griddat_file(tmp_path)
    assert "needs n x n x n cells" in capsys.readouterr().err

    # the command wrote Ye.txt and abundances.txt before the check of the density in save_modeldata
    cellrows = "".join(
        f"{i} {x} {y} {z} {-1e-20 if i == 8 else 1e-20} 0.1 1\n"
        for i, (z, y, x) in enumerate(itertools.product((-1000, 0), repeat=3), start=1)
    )
    (tmp_path / "grid.dat").write_text(
        f"8\n0.0\n1000.0\ngridindex pos_x_min pos_y_min pos_z_min rho Ye tracercount\n{cellrows}", encoding="utf-8"
    )
    outputfolder = tmp_path / "model"
    with pytest.raises(ValueError, match="number of cells with an invalid density is 1"):
        at.inputmodel.modelfromhydro.main(argsraw=["-gridfolderpath", str(tmp_path), "-o", str(outputfolder)])
    assert not list(outputfolder.iterdir())

    (tmp_path / "tmerger.txt").write_text("0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a comment"):
        at.inputmodel.modelfromhydro.read_griddat_file(tmp_path)


def test_trajectory_with_an_incomplete_abundance_file_stops_with_a_message(
    tmp_path: Path, write_trajectory_archive: Callable[[Path, int, dict[str, str], str], Path]
) -> None:
    """Mass fractions that do not sum to 1 gave an AssertionError with no text."""
    # He4 with a mass fraction of 0.5
    text = f"  1  1.000000E+01   6.6E-06   2.9E-12   0.0E+00   6.3E-06\n{2:4d}{2:4d}{math.log10(0.5 / 4):13.5E}\n"
    write_trajectory_archive(tmp_path, 6, {"tday_nz-plane": text, "nz-plane00001": text}, ".tar.xz")
    with pytest.raises(ValueError, match=r"of particle 6 sum to 0\.5 and not to 1"):
        at.inputmodel.rprocess_from_trajectory.get_trajectory_abund_q(6, tmp_path, t_model_s=10.0)


def test_scan_modeldata_3d_reads_one_cell_with_no_header(tmp_path: Path) -> None:
    """A model with one cell gave an index outside the table."""
    xmax = 1e9 * day_to_s
    (tmp_path / "model.txt").write_text(f"1\n1.0\n1e9\n1 {-xmax} {-xmax} {-xmax} 1e-10 1 0 0 0 0\n", encoding="utf-8")
    dfmodel, modelmeta = at.inputmodel.scan_modeldata(tmp_path)
    assert modelmeta["ncoordgridx"] == 1
    assert dfmodel.select(cs.starts_with("pos_")).collect().row(0) == pytest.approx((-xmax,) * 3)


@pytest.mark.parametrize("skippedline", ["# time of the snapshot [days]\n", "\n", "   # an indented comment\n"])
def test_scan_modeldata_skips_a_comment_before_the_time(tmp_path: Path, skippedline: str) -> None:
    """sn3d skips a comment line and an empty line before the time of the model, thus the reader must also skip it."""
    (tmp_path / "model.txt").write_text(
        f"3\n{skippedline}2.5\n1 1000 -10 0 0 0 0 0\n2 2000 -10 0 0 0 0 0\n3 3000 -10 0 0 0 0 0\n", encoding="utf-8"
    )

    dfmodel, modelmeta = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)

    assert modelmeta["t_model_init_days"] == pytest.approx(2.5)
    assert dfmodel.collect()["vel_r_max_kmps"].to_list() == pytest.approx([1000.0, 2000.0, 3000.0])


def test_scan_modeldata_3d_header_with_mid_point_positions(tmp_path: Path) -> None:
    """A 3D header can name the positions pos_x_mid, pos_y_mid, and pos_z_mid, which sn3d accepts.

    Only the name pos_x_min selected the header names. Each other name went to the code for a file with no
    header, which looked for the columns inputpos_a, inputpos_b, and inputpos_c.
    """
    lzdfmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1e9, t_model_init_days=1.0)
    dfmodel = lzdfmodel.collect()
    wid = modelmeta["wid_init_x"]
    dfmid = dfmodel.select(
        "inputcellid", *[(pl.col(f"pos_{ax}_min") + wid / 2).alias(f"pos_{ax}_mid") for ax in "xyz"], rho=pl.lit(1e-10)
    )
    lines = [str(modelmeta["npts_model"]), "1.0", f"{modelmeta['vmax_cmps']}"]
    lines.append("#inputcellid pos_x_mid pos_y_mid pos_z_mid rho X_Fegroup X_Ni56 X_Co56 X_Fe52 X_Cr48")
    lines.extend(f"{cellid} {x:.7e} {y:.7e} {z:.7e} {rho} 0 0 0 0 0" for cellid, x, y, z, rho in dfmid.iter_rows())
    (tmp_path / "model.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    dfmodel_read = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[0].collect()

    for ax in "xyz":
        np.testing.assert_allclose(
            dfmodel_read[f"pos_{ax}_min"].to_numpy(), dfmodel[f"pos_{ax}_min"].to_numpy(), atol=1e-4 * wid
        )


def test_scan_modeldata_3d_header_with_positions_in_the_order_z_y_x(tmp_path: Path) -> None:
    """sn3d takes the position of a cell from its index, thus the values of pos_x_min can be the z positions.

    The reader took the header names, and the density then changed along z and not along x as in sn3d.
    """
    lzdfmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1e9, t_model_init_days=1.0)
    dfmodel = lzdfmodel.collect().with_columns(rho=1e-10 * (pl.col("pos_x_min").rank("dense") + 1))
    lines = [str(modelmeta["npts_model"]), "1.0", f"{modelmeta['vmax_cmps']}"]
    lines.append("#inputcellid pos_x_min pos_y_min pos_z_min rho X_Fegroup X_Ni56 X_Co56 X_Fe52 X_Cr48")
    lines.extend(
        f"{cellid} {z:.7e} {y:.7e} {x:.7e} {rho} 0 0 0 0 0"
        for cellid, x, y, z, rho in dfmodel.select(
            "inputcellid", "pos_x_min", "pos_y_min", "pos_z_min", "rho"
        ).iter_rows()
    )
    (tmp_path / "model.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    dfmodel_read = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[0].collect()

    pltest.assert_frame_equal(
        dfmodel_read.select("inputcellid", "pos_x_min", "pos_z_min", "rho"),
        dfmodel.select("inputcellid", "pos_x_min", "pos_z_min", "rho"),
        check_dtypes=False,
        rel_tol=1e-6,
    )


@pytest.mark.parametrize("separator", [" ", "  "])
def test_scan_modeldata_gives_zero_for_a_nan_in_an_empty_cell(tmp_path: Path, separator: str) -> None:
    """sn3d reads no value after the density of an empty cell, thus a nan there gives 0 with both text readers.

    pl.read_csv gave NaN for the nan of the empty cell, and the mass-weighted mean of a shell was then NaN.
    """
    rows = [
        [1, 1000.0, -10, 0.5, 0.4, 0, 0, 0],
        [2, 2000.0, -99, "nan", "nan", 0, 0, 0],
        [3, 3000.0, -10, 0.5, 0.4, 0, 0, 0],
    ]
    (tmp_path / "model.txt").write_text(
        "3\n1.0\n" + "".join(separator.join(map(str, row)) + "\n" for row in rows), encoding="utf-8"
    )

    dfmodel = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[0].collect()

    assert dfmodel["X_Fegroup"].to_list() == [0.5, 0.0, 0.5]
    assert dfmodel["X_Ni56"].to_list() == pytest.approx([0.4, 0.0, 0.4])


@pytest.mark.parametrize(
    "modeltext",
    [
        "3\n1.0\n#inputcellid vel_r_max_kmps logrho X_Fegroup X_ni56\n"
        + "".join(f"{i} {i * 1000.0} -10 0.5 0.4\n" for i in range(1, 4)),
        "format_version 2\ncoordinates spherical1d\nt_model_init_days 1.0\nvel_r_edges_kmps 0 1000 2000 3000\n"
        "columns inputcellid rho X_Fegroup X_ni56\n" + "".join(f"{i} 1e-10 0.5 0.4\n" for i in range(3)),
    ],
)
def test_scan_modeldata_gives_the_standard_name_to_a_nuclide_column(tmp_path: Path, modeltext: str) -> None:
    """sn3d reads the name of a nuclide in each letter case, thus X_ni56 becomes X_Ni56.

    The reader kept X_ni56, and the reader then added X_Ni56 with 0. A writer wrote the two columns.
    """
    (tmp_path / "model.txt").write_text(modeltext, encoding="utf-8")

    dfmodel = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[0].collect()

    assert "X_ni56" not in dfmodel.columns
    assert dfmodel["X_Ni56"].to_list() == pytest.approx([0.4] * 3)

    # sn3d stops for two columns of one nuclide
    (tmp_path / "model.txt").write_text(modeltext.replace("X_Fegroup", "X_Ni56"), encoding="utf-8")
    with pytest.raises(ValueError, match="X_Ni56 and X_ni56 are the same nuclide"):
        at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[0].collect()


def test_remote_model_source_applies_the_row_limit_before_the_filter() -> None:
    """Polars gives the row limit of head().filter() to the IO source as n_rows, which applies before the predicate.

    The reader on the host applied the filter first, and it then gave the first rows that the filter kept. On a local
    path, the reader on the host runs in this process.
    """
    from artistools.inputmodel.core import scan_remote_modeldata

    dfremote = scan_remote_modeldata(modelpath_3d, get_elemabundances=False, printwarningsonly=True)[0]
    dflocal = at.inputmodel.scan_modeldata(modelpath_3d, printwarningsonly=True)[0]
    hasdensity = pl.col("rho") > 0.0
    # the first cell of the grid is a corner, which is empty
    assert dfremote.head(1).filter(hasdensity).collect().is_empty()
    pltest.assert_frame_equal(
        dfremote.filter(hasdensity).head(3).collect(), dflocal.filter(hasdensity).head(3).collect(), abs_tol=0.0
    )


def test_save_modeldata_1d_writes_zero_for_a_null(tmp_path: Path) -> None:
    """The 1D writer writes 0.0 for a null value, as the writer of a 2D or a 3D model does.

    The writer called math.isnan on each value, which raised TypeError for a null.
    """
    dfmodel = pl.DataFrame({
        "inputcellid": [1, 2],
        "vel_r_max_kmps": [1000.0, 2000.0],
        "logrho": [-10.0, -11.0],
        "X_Ni56": [0.5, None],
    })
    at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta={"t_model_init_days": 1.0})

    dfwritten = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[0].collect()

    assert dfwritten["X_Ni56"].to_list() == pytest.approx([0.5, 0.0])


def test_save_modeldata_does_not_change_the_metadata_of_the_caller(tmp_path: Path) -> None:
    """One dictionary must serve two models with different cell counts.

    The function added npts_model to the dictionary, and the write of the second model then failed.
    """
    modelmeta = {"t_model_init_days": 1.0}
    for npts_model in (2, 3):
        dfmodel = pl.DataFrame({"inputcellid": range(1, npts_model + 1)}).with_columns(
            vel_r_max_kmps=pl.col("inputcellid") * 1000.0, logrho=pl.lit(-10.0)
        )
        at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta=modelmeta)
        assert at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[1]["npts_model"] == npts_model

    assert modelmeta == {"t_model_init_days": 1.0}


def test_describeinputmodel_empty_cell_and_cell_outside_the_model(capsys: pytest.CaptureFixture[str]) -> None:
    """-modelgridindex of an empty cell gives a message, and a cell outside the model gives an error.

    The description divided by the mass of the selected cells, thus both raised ZeroDivisionError.
    """
    at.inputmodel.describeinputmodel.main(argsraw=[], modelpath=[modelpath_3d], modelgridindex="0")
    assert "cell 0 is empty" in capsys.readouterr().out

    with pytest.raises(ValueError, match="names no cell"):
        at.inputmodel.describeinputmodel.main(argsraw=[], modelpath=[modelpath], modelgridindex="5")


def test_describeinputmodel_of_a_model_with_no_density(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A model with no density stopped with a TypeError at the density range."""
    (tmp_path / "model.txt").write_text("2\n1.0\n1 1000 -99 0 0 0 0 0\n2 2000 -99 0 0 0 0 0\n", encoding="utf-8")
    at.inputmodel.describeinputmodel.main(argsraw=[str(tmp_path), "--noabund"])
    assert "no cell with density" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("loweredges", "expectedcellcount"),
    [
        # an odd count: the middle cell holds the origin, thus each side takes it
        ([-1.0, -0.6, -0.2, 0.2, 0.6], 3),
        # an even count with a rounding error at the origin, as a grid of -xmax + 2 xmax i / n can give
        ([-1.5, -1.0, -0.5, -1e-7, 0.5, 1.0], 3),
    ],
    ids=["odd", "evenwithrounding"],
)
def test_profile_along_axis_takes_half_of_the_cells_on_each_side(
    loweredges: list[float], expectedcellcount: int
) -> None:
    """Each side of the slice axis takes the same number of cells, and the middle cell of an odd grid on both sides.

    The positive side took the cells with pos_min >= 0, thus it lost the middle cell of an odd grid. An edge at
    the origin with a rounding error below zero moved a cell to the negative side.
    """
    from artistools.inputmodel.slice1dfromconein3dmodel import get_profile_along_axis

    middle = loweredges[len(loweredges) // 2]
    dfmodel = pl.DataFrame({"pos_x_min": middle, "pos_y_min": middle, "pos_z_min": z} for z in loweredges).cast(
        pl.Float32
    )

    for positive_axis in (True, False):
        args = argparse.Namespace(sliceaxis="z", other_axis1="x", other_axis2="y", positive_axis=positive_axis)
        dfprofile = get_profile_along_axis(dfmodel, args)
        assert dfprofile.height == expectedcellcount, positive_axis


def test_make1dmodelfromcone_keeps_ye_q_and_tracercount(tmp_path: Path) -> None:
    """The 1D model of a cone keeps Ye and q as mass-weighted means and tracercount as a sum, as the axis path does.

    The cone took only the X_ columns. A kilonova model then had no initial energy and no Ye.
    """
    dfmodel, modelmeta = at.inputmodel.scan_modeldata(modelpath_3d, printwarningsonly=True)
    dfmodel = dfmodel.collect().with_columns(Ye=pl.lit(0.25), q=pl.lit(1e12), tracercount=pl.lit(2, dtype=pl.Int32))
    modelfolder = tmp_path / "model3d"
    at.inputmodel.save_modeldata(dfmodel, outpath=modelfolder, modelmeta=modelmeta)
    shutil.copy(modelpath_3d / "abundances.txt.xz", modelfolder)

    at.inputmodel.slice1dfromconein3dmodel.main(
        argsraw=[], modelpath=[modelfolder], outputpath=tmp_path, axis="-z", nshells=4, coneangle=60
    )

    dfcone = at.inputmodel.scan_modeldata(tmp_path / "model_1d.txt", printwarningsonly=True)[0].collect()
    assert dfcone["Ye"].to_list() == pytest.approx([0.25] * dfcone.height)
    assert dfcone["q"].to_list() == pytest.approx([1e12] * dfcone.height, rel=1e-6)
    # each 3D cell gives 2 tracers, thus a shell has an even sum above zero
    assert all(count > 0 and count % 2 == 0 for count in dfcone["tracercount"].to_list())


def test_makeartismodelfromparticlegridmap_trajectory_q_replaces_the_grid_q(
    tmp_path: Path, trajectory_copy: Path
) -> None:
    """The model takes the q of the trajectories, and the Q column of an old grid.dat has no effect.

    The reader gave that column as q. A join then kept both columns, thus the model held the grid.dat value and
    the reduction to 1D stopped at the column q_right.
    """
    gridfolderpath = tmp_path / "grid"
    shutil.copytree(
        testdatapath / "kilonova", gridfolderpath, ignore=shutil.ignore_patterns("trajectories"), dirs_exist_ok=True
    )
    at.inputmodel.maptogrid.main(
        argsraw=[], inputpath=gridfolderpath, outputpath=gridfolderpath, ncoordgrid=4, force=True
    )
    gridlines = (gridfolderpath / "grid.dat").read_text(encoding="utf-8").splitlines()
    gridlines = [*gridlines[:3], f"{gridlines[3]} Q", *(f"{line} 1e10" for line in gridlines[4:])]
    (gridfolderpath / "grid.dat").write_text("\n".join(gridlines) + "\n", encoding="utf-8")

    for dimensions in (3, 1):
        outpath = tmp_path / f"model_{dimensions}d"
        at.inputmodel.modelfromhydro.main(
            argsraw=[],
            gridfolderpath=gridfolderpath,
            trajectoryroot=trajectory_copy,
            outputpath=outpath,
            dimensions=dimensions,
            timedays=0.1,
        )
        dfmodel = at.inputmodel.scan_modeldata(outpath, printwarningsonly=True)[0].collect()
        qvalues = dfmodel.filter(pl.col("q") > 0)["q"].to_numpy()
        assert qvalues.size > 0
        assert not np.allclose(qvalues, 1e10, rtol=1e-3), "the model holds the q of grid.dat"
        assert "Q" not in dfmodel.columns


def test_plotinitialcomposition_gives_each_panel_its_colour_bar(tmp_path: Path) -> None:
    """Each panel gets a colour bar with its own colour limits and a label of its own quantity.

    One colour bar came from the last panel, with a label that came from the list of the variables. Thus the
    bar of "rho Fe" gave the colours of Fe and the label of rho.
    """
    import matplotlib.colorbar as mplcolorbar

    with mock.patch.object(
        mplcolorbar.Colorbar, "set_label", side_effect=mplcolorbar.Colorbar.set_label, autospec=True
    ) as mocksetlabel:
        at.inputmodel.plotinitialcomposition.main(argsraw=["rho", "Fe", str(modelpath_3d), "-o", str(tmp_path)])

    # matplotlib makes each colour bar with an empty label first
    labelsandlimits = [
        (call.args[1], call.args[0].mappable.get_clim()) for call in mocksetlabel.call_args_list if call.args[1]
    ]
    assert len(labelsandlimits) == 2
    (rholabel, rholimits), (felabel, felimits) = labelsandlimits
    assert rholabel == r"$\rho$ [g/cm³]"
    assert rholimits == pytest.approx((1e-15, 1e-7))
    assert "Fe" in felabel
    assert felimits != pytest.approx((1e-15, 1e-7))


def test_plotinitialcomposition_2d_slice_reads_ye_from_the_ye_file(tmp_path: Path) -> None:
    """A model with no Ye column gets Ye from Ye.txt for the 2D slice, as for the 3D plot.

    The 2D slice looked for the column X_Ye, which does not exist.
    """
    modelfolder = tmp_path / "model"
    modelfolder.mkdir()
    for filename in ("model.txt.xz", "abundances.txt.xz"):
        shutil.copy(modelpath_3d / filename, modelfolder)
    dfmodel = get_derived_modeldata(modelfolder)[0].collect()
    dfmodel = dfmodel.with_columns(Ye=(0.1 + 0.4 * pl.col("modelgridindex") / pl.len()).cast(pl.Float32))
    at.inputmodel.opacityinputfile.write_ye_file(modelfolder, dfmodel)

    with mock.patch.object(mplax.Axes, "imshow", side_effect=mplax.Axes.imshow, autospec=True) as mockimshow:
        at.inputmodel.plotinitialcomposition.main(argsraw=["Ye", str(modelfolder), "-o", str(tmp_path)])

    # the default slice is the layer above the origin along z
    expected = dfmodel.filter(pl.col("pos_z_min").abs() < 1.0).sort("inputcellid")["Ye"].to_numpy()
    np.testing.assert_allclose(np.asarray(mockimshow.call_args.args[1]).ravel(), expected, rtol=1e-6)


def test_plotinitialcomposition_rejects_a_column_or_a_model_that_it_cannot_plot(tmp_path: Path) -> None:
    """An unknown element and a 1D model give a message, not a polars error or an internal check."""
    with pytest.raises(ValueError, match="holds no column X_Xx"):
        at.inputmodel.plotinitialcomposition.main(argsraw=["Xx", str(modelpath_3d), "-o", str(tmp_path)])

    with pytest.raises(ValueError, match="2D or a 3D model"):
        at.inputmodel.plotinitialcomposition.main(argsraw=["rho", str(modelpath), "-o", str(tmp_path)])

    # the model has no column Ye and no Ye.txt, and the message must name the two sources and not a column X_Ye
    with pytest.raises(ValueError, match=r"no column Ye.*no Ye\.txt"):
        at.inputmodel.plotinitialcomposition.main(argsraw=["Ye", str(modelpath_3d), "-o", str(tmp_path)])

    for vmax in ("0", "-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            at.inputmodel.plotinitialcomposition.main(argsraw=["-vmax", vmax])

    with pytest.raises(ValueError, match="-vmax applies to 2D plots only"):
        at.inputmodel.plotinitialcomposition.main(argsraw=["--plot3d", "-vmax", "0.1"])


def test_plotinitialcomposition_of_density_and_ye_needs_no_abundances(tmp_path: Path) -> None:
    """A plot of rho or Ye stopped for a model with no abundances.txt."""
    modelfolder = tmp_path / "model"
    write_3d_model_with_ye_file(modelfolder, columnye=None)
    at.firstexisting("abundances.txt", folder=modelfolder, tryzipped=True).unlink()
    at.inputmodel.plotinitialcomposition.main(argsraw=["rho", "Ye", str(modelfolder), "-o", str(tmp_path)])
    assert (tmp_path / "plotcomposition_rho,ye.pdf").is_file()


def test_plotinitialcomposition_3d_plot_of_a_model_file_and_of_an_absent_species(tmp_path: Path) -> None:
    """The default image was below model.txt, and a species with no mass gave an error of polars or numpy."""
    pytest.importorskip("pyvista")
    modelfolder = tmp_path / "model"
    write_3d_model_with_ye_file(modelfolder, columnye=None)
    imagepaths = {modelfolder: modelfolder / "3Dplot.png", modelfolder / "model.txt": Path("3Dplot.png")}
    with mock.patch("pyvista.Plotter") as mockplotter:
        for path, imagepath in imagepaths.items():
            at.inputmodel.plotinitialcomposition.main(argsraw=["rho", str(path), "--plot3d"])
            assert mockplotter.return_value.show.call_args.kwargs["screenshot"] == imagepath
        for species, match in (("Cr48", "X_Cr48 is zero in every cell"), ("Xyz", "holds no column X_Xyz to plot")):
            with pytest.raises(ValueError, match=match):
                at.inputmodel.plotinitialcomposition.main(argsraw=[species, str(modelfolder), "--plot3d"])


def test_shen2018_nitrogen_in_lower_case_is_no_neutron() -> None:
    """The names of a Shen et al. 2018 file are in lower case, thus n14 is nitrogen and only n and n1 are the neutron.

    A rule that read the case of the name gave the atomic number 0 to the nitrogen columns, and the written abundance
    of nitrogen was zero.
    """
    from artistools.inputmodel.shen2018 import get_nuclide_atomic_number

    names = ("n", "n1", "n14", "n15", "p", "ni56")
    assert [get_nuclide_atomic_number(name) for name in names] == [0, 0, 7, 7, 1, 28]


def test_makeartismodelfromshen2018(tmp_path: Path) -> None:
    """The command writes the model and the abundances, with the free nucleons n and p as neutrons and hydrogen.

    get_atomic_number reads "n" as nitrogen and "p" as phosphorus, thus the neutron mass went to nitrogen and the
    proton mass went to phosphorus. An element with no column stopped the command with KeyError.
    """
    from artistools.inputmodel import shen2018

    species = ["n", "p", "he4", "ni56", "co56", "fe52", "cr48", "ni57", "co57"]
    massfracs = [0.1, 0.2, 0.3, 0.2, 0.1, 0.05, 0.03, 0.01, 0.01]
    lines = [" ".join(["m", "v", "rho", "temp", "ye", *species])]
    lines.extend(
        " ".join(str(value) for value in [enclosedmass, velocity, 1.0, 1.0, 0.5, *massfracs])
        for enclosedmass, velocity in ((0.5, 5e8), (1.0, 1e9))
    )
    inputpath = tmp_path / "shen.dat"

    outfolder = tmp_path / "out"
    contributions = outfolder / "gridcontributions.txt"
    outfolder.mkdir()
    contributions.write_bytes(b"old model")
    incomplete = lines[1].split()
    incomplete[lines[0].split().index("ni56")] = "NA"
    inputpath.write_text("\n".join([lines[0], " ".join(incomplete), lines[2]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ni56"):
        shen2018.main(argsraw=["-i", str(inputpath), "-o", str(outfolder), "--force"])
    assert contributions.read_bytes() == b"old model"
    inputpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    shen2018.main(argsraw=["-i", str(inputpath), "-o", str(outfolder), "--force"])
    assert not contributions.exists()

    dfmodel = get_derived_modeldata(tmp_path / "out", get_elemabundances=True)[0].collect()
    assert dfmodel.height == 2
    assert float(dfmodel["mass_g"].sum()) / at.constants.Msun_to_g == pytest.approx(1.0, rel=1e-5)
    assert dfmodel["X_Ni56"].to_list() == pytest.approx([0.2, 0.2])
    assert dfmodel["X_H"].to_list() == pytest.approx([0.2, 0.2])
    assert dfmodel["X_He"].to_list() == pytest.approx([0.3, 0.3])
    assert dfmodel["X_N"].to_list() == pytest.approx([0.0, 0.0])
    assert dfmodel["X_P"].to_list() == pytest.approx([0.0, 0.0])
    assert dfmodel["X_Ni"].to_list() == pytest.approx([0.21, 0.21])

    # sn3d would read the Ye.txt of an earlier model for the new cells
    (outfolder / "Ye.txt").write_text("2\n1 0.1\n2 0.1\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        shen2018.main(argsraw=["-i", str(inputpath), "-o", str(outfolder), "--force"])


def test_make1dslicefrom3dmodel(tmp_path: Path) -> None:
    """The command writes a 1D model and its abundances from the cells on the positive x axis of a 3D model."""
    from artistools.inputmodel import make1dslicefrom3d

    outfolder = tmp_path / "slice"
    with mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True) as mockplot:
        make1dslicefrom3d.main(argsraw=[str(modelpath_3d), "-o", str(outfolder), "-opdf", str(tmp_path / "slice.pdf")])
    assert "fCo56" in [call.kwargs.get("label") for call in mockplot.call_args_list]

    dfmodel, modelmeta = at.inputmodel.scan_modeldata(outfolder, get_elemabundances=True, printwarningsonly=True)
    # the 10 x 10 x 10 grid has 5 cells on each side of the origin
    assert modelmeta["dimensions"] == 1
    assert dfmodel.collect().height == 5
    assert (tmp_path / "slice.pdf").is_file()


def test_makeartismodelfromsingletrajectory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_trajectory_archive: Callable[[Path, int, dict[str, str], str], Path],
) -> None:
    """The command takes the trajectory folder and the particle id as arguments, and it writes a one-cell model."""
    particleid = 42
    # N, Z, and the log10 of the number abundance: He4 and Ni56 have a mass fraction of 0.5 each
    nuclidelines = [f"{2:4d}{2:4d}{math.log10(0.5 / 4):13.5E}", f"{28:4d}{28:4d}{math.log10(0.5 / 56):13.5E}"]
    timeseconds = 86400.0
    write_trajectory_archive(
        tmp_path / "trajectories",
        particleid,
        {
            "tday_nz-plane": f"  1  {timeseconds:.6E}   6.6E-06   2.9E-12   0.0E+00   6.3E-06\n"
            + "\n".join(nuclidelines)
            + "\n"
        },
        ".tar.xz",
    )
    # the command reads a density profile from the working folder if one exists
    monkeypatch.chdir(tmp_path)

    at.inputmodel.rprocess_from_trajectory.main(
        argsraw=["-trajectoryroot", str(tmp_path / "trajectories"), "-particleid", str(particleid), "-o", "out"]
    )

    dfmodel, modelmeta = at.inputmodel.scan_modeldata(tmp_path / "out", get_elemabundances=True, printwarningsonly=True)
    dfmodel = dfmodel.collect()
    assert modelmeta["t_model_init_days"] == pytest.approx(1.0)
    assert dfmodel["X_Ni56"].to_list() == pytest.approx([0.5], rel=1e-4)
    assert dfmodel["X_Ni"].to_list() == pytest.approx([0.5], rel=1e-4)
    assert dfmodel["X_He"].to_list() == pytest.approx([0.5], rel=1e-4)
    with at.zopen(tmp_path / "out" / "gridcontributions.txt.zst", encoding="utf-8") as fcontribs:
        assert fcontribs.read().splitlines()[1] == "42 1 1.0"


def write_e2e_model(datpath: Path, isopath: Path) -> None:
    """Write a small end-to-end model of 40 tracers with dynamical and torus ejecta, and its nuclide table."""
    from artistools.inputmodel.from_e2e_model import t_model_init_s

    rng = np.random.default_rng(seed=3)
    ntraj = 40
    ntimes = 8
    np.savez(
        datpath,
        # the polar angles reach below the equator, thus the model has no equatorial symmetry
        pos=np.column_stack([rng.uniform(0.05, 0.3, ntraj), rng.uniform(0.2, 2.9, ntraj)]),
        idx=np.arange(1, ntraj + 1, dtype=float),
        state=np.where(np.arange(ntraj) < 20, -1.0, 0.0),
        mass=np.full(ntraj, 1e-3),
        qdot=np.full((ntraj, ntimes), 1e10),
        hnuloss=np.zeros((ntraj, ntimes)),
        time=np.linspace(0.0, 2.0 * t_model_init_s, ntimes),
        # number fractions whose mass fractions sum to less than 1, because sn3d stops for a larger sum
        nz=rng.uniform(0.01, 0.2, size=(ntraj, 2)) * np.array([0.5, 0.01]),
        t5out=np.column_stack([np.zeros((ntraj, 4)), np.full(ntraj, 0.3)]),
    )
    # the neutron number and the atomic number of He4 and Zn56
    np.save(isopath, np.array([[2, 2], [26, 30]]))


def test_from_e2e_model_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command writes a 2D model and a 3D model, and --interpolate writes its check files to the -o folder.

    The interpolation with the dynamical ejecta wrote dyn_abunds.txt and dyn_model_*.txt to the working folder.
    The overwrite check before the work covered only the model files, thus it did not protect the check files.
    """
    datpath = tmp_path / "e2emodel.npz"
    write_e2e_model(datpath, tmp_path / "iso_table.npy")
    workingfolder = tmp_path / "workingfolder"
    workingfolder.mkdir()
    monkeypatch.chdir(workingfolder)

    gridargs = ["-npz", str(datpath), "-vmax_on_c", "0.4"]
    at.inputmodel.from_e2e_model.main(argsraw=[*gridargs, "--ncoordgrid", "4", "8", "-o", str(tmp_path / "model2d")])
    _, modelmeta2d = at.inputmodel.scan_modeldata(tmp_path / "model2d", printwarningsonly=True)
    assert modelmeta2d["dimensions"] == 2
    assert modelmeta2d["npts_model"] == 32

    gridargs3d = [*gridargs, "--coordinates", "cartesian3d", "--ncoordgrid", "4"]
    at.inputmodel.from_e2e_model.main(argsraw=[*gridargs3d, "-o", str(tmp_path / "dyn3d")])
    at.inputmodel.from_e2e_model.main(
        argsraw=[
            *gridargs3d,
            "-replacedyn",
            str(tmp_path / "dyn3d"),
            "--interpolate",
            "-o",
            str(tmp_path / "interpolated"),
        ]
    )

    _, modelmeta3d = at.inputmodel.scan_modeldata(tmp_path / "interpolated", printwarningsonly=True)
    assert modelmeta3d["npts_model"] == 64
    for filename in ("dyn_abunds.txt.zst", "dyn_model_notrescaled.txt.zst", "dyn_model_rescaled.txt.zst"):
        assert (tmp_path / "interpolated" / filename).is_file(), filename
    assert not list(workingfolder.iterdir())

    # the replacement with no --interpolate stopped at a duplicate column, and a Float32 cell volume then gave rho = NaN
    at.inputmodel.from_e2e_model.main(
        argsraw=[
            *gridargs3d,
            "-replacedyn",
            str(tmp_path / "dyn3d"),
            "--globaldynscale",
            "-o",
            str(tmp_path / "replaced"),
        ]
    )
    lzreplaced, _ = at.inputmodel.scan_modeldata(tmp_path / "replaced", printwarningsonly=True)
    assert lzreplaced.select(pl.col("rho").is_finite().all()).collect().item()

    # a model of format version 2 has the cell ids 0 to N - 1, and the joins then gave each cell the next cell
    at.inputmodel.makeartismodel.main(
        argsraw=[], modelpath=[tmp_path / "dyn3d"], format_version=2, outputfile=tmp_path / "dyn3d_v2"
    )
    for outfoldername, modeargs in (("replaced", ["--globaldynscale"]), ("interpolated", ["--interpolate"])):
        at.inputmodel.from_e2e_model.main(
            argsraw=[
                *gridargs3d,
                "-replacedyn",
                str(tmp_path / "dyn3d_v2"),
                *modeargs,
                "-o",
                str(tmp_path / f"{outfoldername}_v2"),
            ]
        )
        for reader in (at.inputmodel.scan_modeldata, at.inputmodel.scan_initelemabundances):
            dfresults = []
            for folder in (tmp_path / outfoldername, tmp_path / f"{outfoldername}_v2"):
                result = reader(folder, printwarningsonly=True)
                lzresult = result[0] if isinstance(result, tuple) else result
                dfresults.append(lzresult.select(cs.by_name("rho", require_all=False) | cs.starts_with("X_")).collect())
            dfresult_v1, dfresult_v2 = dfresults
            assert dfresult_v1.columns == dfresult_v2.columns
            for colname in dfresult_v1.columns:
                assert np.allclose(dfresult_v2[colname], dfresult_v1[colname], rtol=1e-5, atol=0.0), (
                    outfoldername,
                    colname,
                )

    for filename in at.inputmodel.core.MODEL_FILE_NAMES:
        (tmp_path / "interpolated" / f"{filename}.zst").unlink(missing_ok=True)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        at.inputmodel.from_e2e_model.main(
            argsraw=[
                *gridargs3d,
                "-replacedyn",
                str(tmp_path / "dyn3d"),
                "--interpolate",
                "-o",
                str(tmp_path / "interpolated"),
            ]
        )
    assert f"{tmp_path / 'interpolated' / 'dyn_abunds.txt.zst'} exists" in capsys.readouterr().err
    assert not (tmp_path / "interpolated" / "model.txt.zst").exists()


def test_describeinputmodel_keeps_its_description_with_quiet(capsys: pytest.CaptureFixture[str]) -> None:
    """The description is the product of the command, thus --quiet must keep it."""
    import artistools.__main__

    artistools.__main__.main(argsraw=["describeinputmodel", str(at.get_path("testdata") / "testmodel"), "--quiet"])

    assert "kinetic energy" in capsys.readouterr().out


def test_closest_network_timesteps_agree_with_a_filter_of_each_time(trajectory_copy: Path) -> None:
    """One binary search for all the times must give the steps that one filter for each time gives."""
    from artistools.inputmodel.rprocess_from_trajectory import get_closest_network_timesteps
    from artistools.inputmodel.rprocess_from_trajectory import get_traj_network_timesteps

    dfevol = get_traj_network_timesteps(trajectory_copy, 114511).unique(subset=["timesec"], keep="first")
    arrtimesec = np.sort(dfevol["timesec"].to_numpy())
    # the times of the steps, the mid-points between them, and a time on each side of the whole range
    times = [
        float(arrtimesec[0]) * 0.5,
        *arrtimesec[::7].tolist(),
        *((arrtimesec[:-1:5] + arrtimesec[1::5]) / 2).tolist(),
        float(arrtimesec[-1]) * 2.0,
    ]

    def get_reference_step(timesec: float, cond: str) -> int | None:
        dftime = dfevol.with_columns(pl.lit(timesec, dtype=pl.Float32).alias("t"))
        if cond == "lessorequal":
            expr = pl.col("nstep").filter(pl.col("timesec") <= pl.col("t")).max()
        elif cond == "greaterorequal":
            expr = pl.col("nstep").filter(pl.col("timesec") >= pl.col("t")).min()
        else:
            dftime = dftime.sort("timesec")
            expr = pl.col("nstep").get((pl.col("timesec") - pl.col("t")).abs().arg_min())
        step: int | None = dftime.select(expr).item()
        return step

    for cond in ("lessorequal", "greaterorequal", "nearest"):
        steps = get_closest_network_timesteps(trajectory_copy, 114511, times, cond=cond)
        assert steps == [get_reference_step(timesec, cond) for timesec in times], cond

    assert get_closest_network_timesteps(trajectory_copy, 114511, times[1:2], cond="lessorequal") == [
        get_reference_step(times[1], "lessorequal")
    ]
    assert get_closest_network_timesteps(trajectory_copy, 114511, times[:1], cond="lessorequal") == [None]
    assert get_closest_network_timesteps(trajectory_copy, 114511, times[-1:], cond="greaterorequal") == [None]


def test_plotdensity_fixed_bins_keep_the_mass_of_the_corner_cells(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """Check that the velocity bins include the mass of the corner cells."""
    lzmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1e9, t_model_init_days=1.0)
    at.inputmodel.save_modeldata(lzmodel.with_columns(rho=pl.lit(1e-10)), outpath=tmp_path, modelmeta=modelmeta)
    at.inputmodel.plotdensity.main(
        argsraw=[], modelpath=[tmp_path], outputpath=tmp_path, nbins=10, write_data=True, quiet=True
    )
    enclosed = read_data_file(tmp_path / "densityprofile.txt")
    profile = read_data_file(tmp_path / "densityprofile_massprofile.txt")
    mass = np.trapezoid(profile["dmass_dv_msun_per_c"].to_numpy(), profile["vel_r_on_c"].to_numpy())
    assert mass == pytest.approx(enclosed["mass_enclosed_msun"][-1], rel=1e-6)


def test_plotdensity_plotye_reads_the_ye_file_and_warns_with_no_ye(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame], capsys: pytest.CaptureFixture[str]
) -> None:
    """A model with a Ye.txt and no column Ye gave an empty Ye panel with no message."""
    modelfolder = tmp_path / "model"
    write_3d_model_with_ye_file(modelfolder, columnye=None)
    argsraw = [str(modelfolder), "--plotye", "--write-data", "-o", str(tmp_path / "ye.pdf")]
    at.inputmodel.plotdensity.main(argsraw=argsraw)
    yevalues = read_data_file(tmp_path / "ye_massprofile.txt")["Ye"].cast(pl.Float64).drop_nans()
    assert yevalues.min() == pytest.approx(0.2)
    assert "no electron fraction" not in capsys.readouterr().err

    (modelfolder / "Ye.txt").unlink()
    at.inputmodel.plotdensity.main(argsraw=argsraw)
    assert "gives no electron fraction" in capsys.readouterr().err


@pytest.mark.parametrize("nbins", ["0", "-5"])
def test_plotdensity_nbins_needs_a_positive_count(tmp_path: Path, nbins: str) -> None:
    """A negative count gave an IndexError, and 0 selected the automatic bins with no message."""
    with pytest.raises(SystemExit):
        at.inputmodel.plotdensity.main(argsraw=[str(modelpath), "-nbins", nbins, "-o", str(tmp_path)])


def test_plotdensity_table_keeps_two_models_of_one_label_apart(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """Two models of one label gave one value of the column model, and the filter took them for one line."""
    modelcopy = tmp_path / "copy"
    modelcopy.mkdir()
    for filepath in modelpath.iterdir():
        (modelcopy / filepath.name).symlink_to(filepath)
    at.inputmodel.plotdensity.main(
        argsraw=[],
        modelpath=[modelpath, modelcopy],
        label=["same", "same"],
        outputpath=tmp_path,
        write_data=True,
        quiet=True,
    )
    for filename in ("densityprofile.txt", "densityprofile_massprofile.txt"):
        dftable = read_data_file(tmp_path / filename)
        assert sorted(dftable["modelpath"].unique().to_list()) == sorted([str(modelpath), str(modelcopy)]), filename
        assert len(set(dftable.group_by("modelpath").len()["len"].to_list())) == 1, filename


def test_plotdensity_write_data_gives_only_the_velocities_of_the_axis(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """The axis shows the velocities from -xmin to -xmax, and the tables also gave the points far outside the axis.

    A point outside the axis stays only as the end of a segment that crosses an edge of the axis.
    """
    at.inputmodel.plotdensity.main(
        argsraw=[], modelpath=[modelpath], outputpath=tmp_path, xmin=0.01, xmax=0.05, write_data=True, quiet=True
    )
    for filename in ("densityprofile.txt", "densityprofile_massprofile.txt"):
        dftable = read_data_file(tmp_path / filename)
        isinside = pl.col("vel_r_on_c").is_between(0.01, 0.05)
        hasinsideneighbour = isinside.shift(1).fill_null(value=False) | isinside.shift(-1).fill_null(value=False)
        assert dftable.filter(isinside).height > 0, filename
        assert dftable.select((isinside | hasinsideneighbour).all()).item(), filename


def test_isosurface_table_leaves_out_a_level_with_no_surface() -> None:
    """A level of -surfaces3d outside the range of the data gives no surface, and the table gave it."""
    pv = pytest.importorskip("pyvista")
    from artistools.inputmodel.plotinitialcomposition import get_levels_with_surface

    x, y, z = np.meshgrid(*[np.arange(4.0)] * 3, indexing="ij")
    mesh = pv.StructuredGrid(x, y, z)
    mesh["value"] = (x + y + z).ravel(order="F")
    surf = mesh.contour([1.5, 4.0, 20.0], scalars="value")
    assert get_levels_with_surface(surf, "value", [1.5, 4.0, 20.0]).tolist() == [1.5, 4.0]


def test_plotinitialcomposition_3d_tables_follow_the_order_of_the_cells() -> None:
    """--plot3d gave no table. The cells of a model change x first, thus each row must keep the velocity of its cell."""
    from artistools.inputmodel.plotinitialcomposition import get_3d_tables

    xgrid = np.array([-0.2, 0.0])
    cellvalues = np.arange(8.0)
    tables = get_3d_tables(xgrid, cellvalues.reshape((2, 2, 2), order="F"), "rho", np.array([1.0, 5.0]), "c")
    dfcells = tables[""]
    assert dfcells["rho"].to_list() == cellvalues.tolist()
    assert dfcells["vel_x_mid_on_c"].to_list() == [-0.2, 0.0] * 4
    assert dfcells["vel_z_mid_on_c"].to_list() == [-0.2] * 4 + [0.0] * 4
    assert tables["_isosurfaces"]["rho_of_isosurface"].to_list() == [1.0, 5.0]


def test_plotinitialcomposition_3d_plot_puts_each_value_at_its_cell_centre_and_takes_the_output_path(
    tmp_path: Path,
) -> None:
    """--plot3d gives the value of each cell to the centre of the cell, and it writes its files to the path of -o.

    The mesh gave each value to the lower corner of its cell, which moved each surface by half a cell. The image and
    the data went to the model folder for each -o.
    """
    pv = pytest.importorskip("pyvista")
    modelfolder = tmp_path / "model"
    write_3d_model_with_ye_file(modelfolder, columnye=None)
    outputfile = tmp_path / "output" / "composition3d.png"

    with (
        mock.patch("pyvista.Plotter") as mockplotter,
        mock.patch("pyvista.StructuredGrid", side_effect=pv.StructuredGrid) as mockgrid,
    ):
        at.inputmodel.plotinitialcomposition.main(
            argsraw=["rho", str(modelfolder), "--plot3d", "-o", str(outputfile)], write_data=True
        )

    assert mockplotter.return_value.show.call_args.kwargs["screenshot"] == outputfile
    assert (tmp_path / "output" / "composition3d.txt").is_file()
    # the 4 cells of an axis have their centres at -3/4, -1/4, 1/4, and 3/4 of vmax
    vmax_on_c = 1.0e9 / at.constants.C_cm_per_s
    np.testing.assert_allclose(
        np.unique(mockgrid.call_args.args[0]), vmax_on_c * np.array([-0.75, -0.25, 0.25, 0.75]), rtol=1e-12, atol=0.0
    )


def test_describeinputmodel_reads_the_grid_size_from_artisoptions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The mapped mass uses the grid size of artisoptions.h, because grid.out holds only the non-empty cells.

    Here only the bottom z layer of a 4^3 grid is non-empty. The size from the top cell index of grid.out was 3.
    """
    shutil.copy(modelpath / "model.txt", tmp_path)
    at.inputmodel.save_empty_abundance_file(npts_model=1, outputfilepath=tmp_path)
    Path(tmp_path, "grid.out").write_text("".join(f"{cellindex} 0\n" for cellindex in range(16)), encoding="utf-8")

    at.inputmodel.describeinputmodel.main(argsraw=[], modelpath=[tmp_path])
    assert "gives CUBOID_NCOORDGRID_X" in capsys.readouterr().err

    Path(tmp_path, "artisoptions.h").write_text("constexpr int CUBOID_NCOORDGRID_X = 4;\n", encoding="utf-8")
    at.inputmodel.describeinputmodel.main(argsraw=[], modelpath=[tmp_path])
    # 16 cells of width vmax t / 2 hold 16 / 8 / (4 pi / 3) = 0.4775 of the mass of the sphere
    assert "when mapped to 4^3 cubic grid, error -52.25%" in capsys.readouterr().out


def test_cone_shell_with_mass_and_no_elements_keeps_zero_mass_fractions(capsys: pytest.CaptureFixture[str]) -> None:
    """A shell with mass and only zero element mass fractions gets zero mass fractions and a warning.

    The normalisation divided by the zero sum, thus it raised ZeroDivisionError.
    """
    cone = pl.DataFrame({
        "pos_r_mid": [0.5, 1.5],
        "mass_g": [1.0, 2.0],
        "volume": [1.0, 1.0],
        "X_Fe": [0.5, 0.0],
        "X_Ni": [0.0, 0.0],
    })

    shellrows = at.inputmodel.slice1dfromconein3dmodel.get_cone_shells(
        cone, cone1d_bins=[0.0, 1.0, 2.0], speciescols=["X_Fe", "X_Ni"], logprint=print
    )

    assert shellrows[0]["X_Fe"] == pytest.approx(1.0)
    assert (shellrows[1]["X_Fe"], shellrows[1]["X_Ni"]) == (0.0, 0.0)
    assert shellrows[1]["rho"] == pytest.approx(2.0)
    assert "Shell 2 has mass but no element mass fractions" in capsys.readouterr().err


def test_each_cone_of_an_odd_grid_holds_the_centre_cell(tmp_path: Path) -> None:
    """The centre cell of an odd grid is in the cone of each half-axis.

    A model.txt gives rounded positions. The centre cell then had a small negative pos_*_mid on each axis, thus it was
    in no cone. The cone now takes the centre of each cell from the index of its layer.
    """
    from artistools.inputmodel.slice1dfromconein3dmodel import make_cone

    ncoordgrid = 5
    xmax = 7.77e8 * day_to_s
    cellwidth = 2 * xmax / ncoordgrid
    lines = [f"{ncoordgrid**3}", "1.0", "7.77e8"]
    for cellindex in range(ncoordgrid**3):
        indices = (cellindex % ncoordgrid, (cellindex // ncoordgrid) % ncoordgrid, cellindex // ncoordgrid**2)
        positions = " ".join(f"{-xmax + index * cellwidth:.5g}" for index in indices)
        lines.extend([f"{cellindex + 1} {positions} 1e-10", "1.0 0.0 0.0 0.0 0.0"])
    (tmp_path / "model.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "abundances.txt").write_text("".join(f"{i + 1} 1.0\n" for i in range(ncoordgrid**3)))
    lzmodel, modelmeta = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)
    centrecell = (ncoordgrid**3 - 1) // 2
    # the rounded positions give the centre a negative pos_x_mid, or the test shows nothing
    centrelowedge = lzmodel.filter(pl.col("modelgridindex") == centrecell).select("pos_x_min").collect().item()
    assert centrelowedge + 0.5 * modelmeta["wid_init_x"] < 0.0

    for sliceaxis, other_axis1, other_axis2 in ("xyz", "yzx", "zxy"):
        for positive_axis in (True, False):
            args = argparse.Namespace(
                coneangle=30.0,
                sliceaxis=sliceaxis,
                other_axis1=other_axis1,
                other_axis2=other_axis2,
                positive_axis=positive_axis,
            )
            cone = make_cone(args, lzmodel, modelmeta, logprint=print)
            assert centrecell in cone["modelgridindex"].to_list(), (sliceaxis, positive_axis)
            # a 30 degree cone of a 5^3 grid holds the centre cell and the two cells on the half-axis
            assert cone.height == 3

    # a cone of 90 degrees holds the 8 cells on its surface. Above 180 degrees, the tangent of the half angle is
    # negative. A cone of 270 degrees leaves out the 10 cells below 45 degrees from the other half-axis
    for coneangle, cellcount in ((90.0, 19), (270.0, ncoordgrid**3 - 10), (360.0, ncoordgrid**3)):
        args = argparse.Namespace(
            coneangle=coneangle, sliceaxis="z", other_axis1="x", other_axis2="y", positive_axis=False
        )
        assert make_cone(args, lzmodel, modelmeta, logprint=print).height == cellcount, coneangle


def test_dimension_reduce_model_to_2d_of_an_odd_grid_keeps_the_mass() -> None:
    """A 3D grid with an odd number of cells on each axis gives a 2D model, as it gives a 1D model.

    The reduction to 2D stopped with an AssertionError, which the command gave as a fault in artistools.
    """
    dfmodel, modelmeta = get_empty_3d_model(ncoordgrid=5, vmax=1e9, t_model_init_days=1.0)
    rng = np.random.default_rng(seed=5)
    dfmodel = dfmodel.with_columns(
        rho=pl.Series(rng.uniform(1.0, 2.0, 5**3), dtype=pl.Float32), X_Fegroup=pl.lit(1.0, dtype=pl.Float32)
    )
    dfcells = at.inputmodel.add_derived_cols_to_modeldata(dfmodel, modelmeta=modelmeta).collect()
    # the 2D grid holds each cell whose mid-point has a cylindrical radius below vmax
    massinsidevmax = float(
        dfcells.filter((pl.col("vel_x_mid") ** 2 + pl.col("vel_y_mid") ** 2).sqrt() < 1e9)["mass_g"].sum()
    )

    dfmodel2d, _, _, modelmeta2d = at.inputmodel.dimension_reduce_model(dfmodel, 2, modelmeta=modelmeta)

    assert (modelmeta2d["ncoordgridrcyl"], modelmeta2d["ncoordgridz"]) == (2, 5)
    assert math.isclose(float(dfmodel2d["mass_g"].sum()), massinsidevmax, rel_tol=1e-6)


def test_cone_shells_of_a_hollow_core_start_with_an_empty_shell() -> None:
    """An empty shell before the first shell with mass stays as a shell with rho = 0, and an empty cone gives an error.

    The shells ended at the first empty shell, thus a hollow core gave no shell and make_1d_profile stopped.
    """
    cone = pl.DataFrame({
        "pos_r_mid": [0.5, 1.5, 2.5],
        "mass_g": [0.0, 2.0, 0.0],
        "volume": [1.0, 1.0, 1.0],
        "X_Fe": [0.0, 0.5, 0.0],
        "Ye": [0.0, 0.4, 0.0],
    })

    shellrows = at.inputmodel.slice1dfromconein3dmodel.get_cone_shells(
        cone, cone1d_bins=[0.0, 1.0, 2.0, 3.0], speciescols=["X_Fe"], logprint=print
    )

    assert [shell["rho"] for shell in shellrows] == [0.0, 2.0]
    assert (shellrows[0]["X_Fe"], shellrows[0]["Ye"]) == (0.0, 0.0)
    assert (shellrows[1]["X_Fe"], shellrows[1]["Ye"]) == (pytest.approx(1.0), pytest.approx(0.4))

    with pytest.raises(ValueError, match="no cell with density"):
        at.inputmodel.slice1dfromconein3dmodel.get_cone_shells(
            cone.with_columns(mass_g=pl.lit(0.0)),
            cone1d_bins=[0.0, 1.0, 2.0, 3.0],
            speciescols=["X_Fe"],
            logprint=print,
        )


@pytest.mark.parametrize(
    ("idx", "state"),
    [
        # two non-dynamical tracers with the same id modulo 10000 merged, and the merge lost the mass of one
        ([1, 10001], [0, 0]),
        # a non-dynamical id equal to a dynamical id took the mass of the dynamical pieces
        ([1, 1, 10001], [0, -1, -1]),
    ],
)
def test_from_e2e_model_refuses_tracer_ids_that_merge(tmp_path: Path, idx: list[int], state: list[int]) -> None:
    """get_grid stops with an error for tracer ids that id % 10000 merges, because the merge loses mass."""
    from artistools.inputmodel.from_e2e_model import get_grid
    from artistools.inputmodel.from_e2e_model import t_model_init_s

    ntraj = len(idx)
    ntimes = 8
    datpath = tmp_path / "e2emodel.npz"
    isopath = tmp_path / "iso_table.npy"
    np.savez(
        datpath,
        pos=np.column_stack([np.full(ntraj, 0.1), np.full(ntraj, 1.0)]),
        idx=np.array(idx, dtype=float),
        state=np.array(state, dtype=float),
        mass=np.full(ntraj, 1e-3),
        qdot=np.full((ntraj, ntimes), 1e10),
        hnuloss=np.zeros((ntraj, ntimes)),
        time=np.linspace(0.0, 2.0 * t_model_init_s, ntimes),
        nz=np.full((ntraj, 2), 0.1),
        t5out=np.column_stack([np.zeros((ntraj, 4)), np.full(ntraj, 0.3)]),
    )
    np.save(isopath, np.array([[2.0, 2.0], [30.0, 26.0]]))

    with pytest.raises(ValueError, match="unique id below 10000"):
        get_grid(
            datpath,
            isopath,
            0.4,
            model_dim=2,
            grid_dims=np.array([4, 8]),
            nodynej=False,
            nohmns=False,
            notorus=False,
            no_nu_trapping=False,
        )


def test_describeinputmodel_1d_model_without_grid_out_warns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A 1D model without grid.out gives a warning and no mapped mass, because ARTIS can map it to a 3D grid.

    describeinputmodel took a direct map when grid.out did not exist, and it gave no reason.
    """
    shutil.copy(modelpath / "model.txt", tmp_path)
    at.inputmodel.save_empty_abundance_file(npts_model=1, outputfilepath=tmp_path)

    at.inputmodel.describeinputmodel.main(argsraw=[], modelpath=[tmp_path])

    output = capsys.readouterr()
    assert "grid.out does not exist" in output.err
    assert "is direct" not in output.out
    assert "M_tot_rho_map" not in output.out
    assert "M_tot_rho " in output.out
    # abundances.txt holds zeros only. The list of the species masses was empty, and min() of it raised ValueError
    assert "no species has a mass above zero" in output.out


def test_describeinputmodel_of_a_model_with_no_column_x_fegroup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """sn3d reads a model.txt with no column X_Fegroup, and it gives 0 to the Fe-group mass fraction of each cell.

    describeinputmodel selected the column X_Fegroup by name, thus it raised ColumnNotFoundError.
    """
    (tmp_path / "model.txt").write_text(
        "3\n1.0\n#inputcellid vel_r_max_kmps logrho X_Ni56 X_Co56 X_Fe52 X_Cr48\n"
        + "".join(f"{i} {i * 1000.0} -10 0.4 0 0 0\n" for i in range(1, 4)),
        encoding="utf-8",
    )
    at.inputmodel.save_initelemabundances(
        pl.DataFrame({"inputcellid": [1, 2, 3], "X_Fe": 0.5, "X_Ni": 0.5}), outpath=tmp_path
    )

    at.inputmodel.describeinputmodel.main(argsraw=[str(tmp_path)])

    assert re.search(r"M_Fegroup +0\.00000 MSun", capsys.readouterr().out)


def test_add_mass_to_center_adds_the_mass_below_0p1c() -> None:
    """The cells of the hole get m(0) - m(0.1 c) = 3e-4 Msun, because m(v) of the source is the mass above v.

    The integral of m(v) over v/c gave 1.8e-5 Msun. The density came from the volume of the sphere of 0.1 c, but
    the 8 inner cubes of this 4^3 grid hold 0.81 of that volume, thus the cells got 0.81 of the mass.
    """
    from artistools.constants import C_cm_per_s as CLIGHT
    from artistools.constants import Msun_to_g
    from artistools.inputmodel.modelfromhydro import add_mass_to_center

    t_model_days = 1.0
    ncoordgrid = 4
    xmax = 0.15 * CLIGHT * t_model_days * day_to_s
    wid_init = 2 * xmax / ncoordgrid
    axisposmin = [-xmax + index * wid_init for index in range(ncoordgrid)]
    cellpositions = [(x, y, z) for z in axisposmin for y in axisposmin for x in axisposmin]
    griddata = pl.DataFrame({
        "inputcellid": range(1, ncoordgrid**3 + 1),
        "pos_x_min": [pos[0] for pos in cellpositions],
        "pos_y_min": [pos[1] for pos in cellpositions],
        "pos_z_min": [pos[2] for pos in cellpositions],
        "rho": [0.0] * ncoordgrid**3,
        "Ye": [0.0] * ncoordgrid**3,
    })
    modelmeta = {
        "dimensions": 3,
        "t_model_init_days": t_model_days,
        "vmax_cmps": xmax / (t_model_days * day_to_s),
        "ncoordgridx": ncoordgrid,
        "ncoordgridy": ncoordgrid,
        "ncoordgridz": ncoordgrid,
        "wid_init_x": wid_init,
        "wid_init_y": wid_init,
        "wid_init_z": wid_init,
    }

    dffilled = add_mass_to_center(griddata, modelmeta)

    assert (dffilled["rho"] > 0.0).sum() == 8
    added_mass_msun = float((dffilled["rho"] * wid_init**3).sum()) / Msun_to_g
    assert added_mass_msun == pytest.approx(3e-4 - 1e-9, rel=1e-9)


@pytest.mark.parametrize("model_dim", [2, 3])
def test_from_e2e_model_keeps_original_particle_ids(tmp_path: Path, model_dim: int) -> None:
    from artistools.inputmodel.from_e2e_model import get_grid

    datpath = tmp_path / "tracers.npz"
    isopath = tmp_path / "iso_table.npy"
    write_e2e_model(datpath, isopath)
    with np.load(datpath) as source:
        data = {name: source[name] for name in source.files}
    original_ids = np.arange(len(data["idx"])) * 13 + 17
    data["idx"] = original_ids
    np.savez(datpath, **data)
    shuffledpath = tmp_path / "shuffled.npz"
    order = np.random.default_rng(seed=123).permutation(len(original_ids))
    np.savez(shuffledpath, **{name: values if name == "time" else values[order] for name, values in data.items()})
    contributions = [
        get_grid(
            path,
            isopath,
            0.4,
            model_dim=model_dim,
            grid_dims=np.array([4, 4] if model_dim == 2 else [4, 4, 4]),
            nodynej=False,
            nohmns=False,
            notorus=False,
            no_nu_trapping=False,
        )[-1].sort("cellindex", "particleid")
        for path in (datpath, shuffledpath)
    ]
    assert len(contributions[0]) > 0
    assert set(contributions[0]["particleid"]) <= set(original_ids)
    pltest.assert_frame_equal(contributions[0], contributions[1])


@pytest.mark.parametrize("extension", ["", ".zst"])
@pytest.mark.parametrize("failure", ["validation", "write"])
def test_abundance_write_failure_keeps_the_previous_file(tmp_path: Path, extension: str, failure: str) -> None:
    output = tmp_path / f"abundances.txt{extension}"
    original = b"previous abundance data"
    output.write_bytes(original)
    abundance = pl.DataFrame({"inputcellid": [1], "X_H": [1.0]})
    if failure == "validation":
        abundance = abundance.with_columns(pl.lit(2).alias("inputcellid"))
        with pytest.raises(ValueError, match="must start at 0 or 1"):
            at.inputmodel.save_initelemabundances(abundance, outpath=output)
    else:
        msg = "Write failed"
        with (
            mock.patch("artistools.inputmodel.core.write_artis_csv", side_effect=OSError(msg)),
            pytest.raises(OSError, match=msg),
        ):
            at.inputmodel.save_initelemabundances(abundance, outpath=output)
    assert output.read_bytes() == original
    assert sorted(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("extension", ["", ".zst"])
def test_model_write_failure_keeps_the_previous_file(tmp_path: Path, extension: str) -> None:
    """A write of model.txt that stops early leaves the old model.txt, e.g. of a conversion in its model folder.

    The writer deleted the old file and then wrote the new file at its place, thus a stop left a part of the file.
    """
    output = tmp_path / f"model.txt{extension}"
    original = b"previous model data"
    output.write_bytes(original)
    dfmodel = pl.DataFrame({"inputcellid": [0], "rho": [1e-12]})
    modelmeta = {"coordinates": "spherical1d", "formatversion": 2, "t_model_init_days": 1.0}
    msg = "Write failed"
    with (
        mock.patch("artistools.inputmodel.core.write_artis_csv", side_effect=OSError(msg)),
        pytest.raises(OSError, match=msg),
    ):
        at.inputmodel.save_modeldata(
            dfmodel.with_columns(vel_r_max_kmps=pl.lit(1000.0), logrho=pl.lit(-12.0)),
            outpath=tmp_path,
            modelmeta=modelmeta,
        )
    assert output.read_bytes() == original
    assert sorted(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize(
    ("perturbation", "message"),
    [
        (("sinusoid", 0.5, 0.2), "cannot read sinusoid 0.5 0.2"),
        ((0.5, 0.2), "cannot read 0.5 0.2"),
        (("sinusoidal", 0.5), "cannot read sinusoidal 0.5"),
        (("random", 2.0), "can give negative densities"),
        (("random", math.nan), "can give negative densities"),
        (("sinusoidal", 0.5, 0.0), "must be a finite number other than 0"),
        (("sinusoidal 0.5 0.2",), "cannot read 'sinusoidal 0.5 0.2'"),
    ],
)
def test_density_perturbations_stop_for_unusable_values(perturbation: tuple[float | str, ...], message: str) -> None:
    """Each value gives an error. Before, some values gave no perturbation, negative densities, or NaN densities."""
    from artistools.inputmodel.from_e2e_model import apply_density_perturbations

    with pytest.raises(ValueError, match=message):
        apply_density_perturbations(pl.DataFrame({"rho": np.ones(64)}), 0.5, perturbation)


def test_density_perturbations_take_numbers_as_text() -> None:
    """A direct call can give the numbers as text, as the command line does before its conversion."""
    from artistools.inputmodel.from_e2e_model import apply_density_perturbations

    model = pl.DataFrame({"rho": np.ones(64)})
    fromtext = apply_density_perturbations(model, 0.5, ("sinusoidal", "0.3", "0.3"))
    fromnumbers = apply_density_perturbations(model, 0.5, ("sinusoidal", 0.3, 0.3))
    assert np.allclose(fromtext["rho"], fromnumbers["rho"], rtol=1e-12, atol=0.0)
    assert not np.allclose(fromtext["rho"], 1.0)


@pytest.mark.parametrize("empty_slice", [False, True])
def test_random_density_perturbations_preserve_each_slice_mass(empty_slice: bool) -> None:
    from artistools.inputmodel.from_e2e_model import apply_density_perturbations

    x, y = np.meshgrid(np.arange(4) - 1.5, np.arange(4) - 1.5)
    rho = np.tile((1.0 + x**2 + y**2).ravel(), 4).reshape((4, 16))
    if empty_slice:
        rho[-1] = 0.0
    model = pl.DataFrame({"rho": rho.ravel()})
    with mock.patch("numpy.random.default_rng", return_value=np.random.default_rng(seed=123)):
        perturbed = apply_density_perturbations(model, 0.5, ("random", 0.5))
    rho_perturbed = perturbed["rho"].to_numpy().reshape((4, 16))
    np.testing.assert_allclose(rho_perturbed.sum(axis=1), rho.sum(axis=1), rtol=1e-12)
    assert not np.allclose(rho_perturbed, rho)
    assert np.all(np.isfinite(rho_perturbed))


def test_from_e2e_model_rejects_unequal_3d_dimensions_before_a_write(tmp_path: Path) -> None:
    """The model writer needs a cubic grid, thus only a model that stays 3D needs equal dimensions.

    The command did the map and wrote abundances.txt before the model writer stopped at the unequal dimensions.
    """
    datpath = tmp_path / "e2emodel.npz"
    write_e2e_model(datpath, tmp_path / "iso_table.npy")
    gridargs = [
        "-npz",
        str(datpath),
        "-vmax_on_c",
        "0.4",
        "--coordinates",
        "cartesian3d",
        "--ncoordgrid",
        "4",
        "6",
        "8",
    ]

    with pytest.raises(ValueError, match="same number of cells on each axis"):
        at.inputmodel.from_e2e_model.main(argsraw=[*gridargs, "-o", str(tmp_path / "model3d")])
    # parse_cli_args makes the -o folder of each command, thus the folder exists
    assert not list((tmp_path / "model3d").iterdir())

    at.inputmodel.from_e2e_model.main(argsraw=[*gridargs, "-dimensions", "1", "-o", str(tmp_path / "model1d")])
    _, modelmeta1d = at.inputmodel.scan_modeldata(tmp_path / "model1d", printwarningsonly=True)
    assert modelmeta1d["dimensions"] == 1


def test_from_e2e_model_checks_the_perturbation_only_for_a_grid_that_gets_it(tmp_path: Path) -> None:
    """The early check of --perturb3Dmodel reads the values and the cell counts of a cartesian3d grid alone.

    A cylindrical grid ignores the perturbation with a warning, thus an unusable value must not stop that command.
    Unequal counts with -dimensions passed the early checks, and the command stopped after the map of the tracers.
    """
    datpath = tmp_path / "e2emodel.npz"
    write_e2e_model(datpath, tmp_path / "iso_table.npy")
    commonargs = ["-npz", str(datpath), "-vmax_on_c", "0.4", "--perturb3Dmodel", "random", "2"]

    at.inputmodel.from_e2e_model.main(
        argsraw=[*commonargs, "--coordinates", "cylindrical2d", "--ncoordgrid", "4", "8", "-o", str(tmp_path / "2d")]
    )
    assert at.inputmodel.scan_modeldata(tmp_path / "2d", printwarningsonly=True)[1]["dimensions"] == 2

    cartesianargs = [*commonargs[:-1], "0.3", "--coordinates", "cartesian3d", "-dimensions", "1"]
    with pytest.raises(SystemExit):
        at.inputmodel.from_e2e_model.main(
            argsraw=[*cartesianargs, "--ncoordgrid", "2", "4", "8", "-o", str(tmp_path / "unequal")]
        )
    assert not list((tmp_path / "unequal").iterdir())


@pytest.mark.parametrize("mergecells", ["0", "3", "4"])
def test_from_e2e_model_checks_mergecells_before_the_map(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mergecells: str
) -> None:
    """An unusable --mergecells value stopped the command only after the map of all the tracers."""
    gridargs = ["--ncoordgrid", "5", "10", "-mergecells", mergecells]
    with mock.patch("artistools.inputmodel.from_e2e_model.get_grid") as mockgrid, pytest.raises(SystemExit):
        at.inputmodel.from_e2e_model.main(argsraw=["-npz", str(tmp_path / "model.npz"), *gridargs, "-o", str(tmp_path)])
    mockgrid.assert_not_called()
    assert f"--mergecells {mergecells} does not fit" in capsys.readouterr().err


def get_random_spherical_model(coordinates: str) -> tuple[pl.DataFrame, dict[str, t.Any]]:
    """Return a model with spherical cell edges that are not uniform and random cell values, and its metadata."""
    rng = np.random.default_rng(seed=1)
    modelmeta: dict[str, t.Any] = {
        "coordinates": coordinates,
        "dimensions": int(coordinates[-2]),
        "t_model_init_days": 0.5,
        "vel_r_edges_kmps": [0.0, 2000.0, 4500.0, 9000.0, 30000.0],
        "costheta_edges": [-1.0, -0.2, 0.4, 1.0],
        "vmax_cmps": 30000.0 * at.constants.km_to_cm,
        "firstinputcellid": 0,
        "headercommentlines": ["a comment of the user"],
    }
    ncells = 4 * 3
    if coordinates == "spherical3d":
        modelmeta["phi_edges_radians"] = [0.0, 1.0, 2.5, 4.0, 5.5, 2.0 * math.pi]
        ncells *= 5
    dfmodel = pl.DataFrame({
        "inputcellid": pl.int_range(ncells, eager=True, dtype=pl.Int32),
        "rho": rng.random(ncells) * 1e-12,
        "X_Fegroup": np.ones(ncells),
        "X_Ni56": rng.random(ncells),
        "X_Co56": np.zeros(ncells),
        "X_Fe52": np.zeros(ncells),
        "X_Cr48": np.zeros(ncells),
        "Ye": rng.random(ncells),
        "tracercount": rng.integers(0, 5, ncells).astype(np.int32),
    })
    return dfmodel, modelmeta


@pytest.mark.parametrize("coordinates", ["spherical2d", "spherical3d"])
def test_spherical_model_round_trip(tmp_path: Path, coordinates: str) -> None:
    """A spherical2d or spherical3d model keeps its edges, its cells, and its volume through a write and a read.

    model.txt has no position column for these coordinates. Thus the edges of the header and the id of a cell give
    each position. An error in the cell order or in an edge shows in the volume and in the mid-points.
    """
    dfmodel, modelmeta = get_random_spherical_model(coordinates)
    # The reader gives Float32 values, and the nine significant figures of version 2 give each of them again. Eight
    # figures give a different Float32 for the density of the first cell
    dfmodel = dfmodel.with_columns(
        rho=pl.when(pl.col("inputcellid") == 0).then(1.04083036e-13).otherwise(pl.col("rho"))
    ).with_columns(cs.float().cast(pl.Float32))
    edgekeys = [key for key in ("vel_r_edges_kmps", "costheta_edges", "phi_edges_radians") if key in modelmeta]
    edges_written = {key: list(modelmeta[key]) for key in edgekeys}

    # a version 2 model has no opacity.txt. The file can hold the only copy of its values, thus the writer deletes it
    # only when the caller agrees
    (tmp_path / "opacity.txt").write_text("1\n1 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"opacity\.txt gives values of the cells"):
        at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta=dict(modelmeta))
    assert (tmp_path / "opacity.txt").is_file()
    assert not list(tmp_path.glob("model.txt*"))
    at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta=modelmeta, deletecellidfiles=True)
    assert not (tmp_path / "opacity.txt").exists()
    lzmodel_read, modelmeta_read = at.inputmodel.scan_modeldata(tmp_path)

    # the file has no composition column that holds zero in each cell, and the reader gives such a column again
    with at.zopen(tmp_path / "model.txt.zst") as fmodel:
        headerlines = fmodel.read().splitlines()[: -dfmodel.height]
    assert headerlines[-2:] == [
        f"cell_line_count {dfmodel.height}",
        "columns inputcellid rho X_Fegroup X_Ni56 Ye tracercount",
    ]
    # the key cells_per_axis gives the cell counts, thus the line of the coordinates has no comment
    coordinatesindex = headerlines.index(f"coordinates {coordinates}")
    gridcounts = " ".join(str(len(modelmeta[key]) - 1) for key in edgekeys)
    assert headerlines[coordinatesindex + 1] == f"cells_per_axis {gridcounts}"

    # the writer gives 17 significant digits, thus each edge comes back with no change
    assert {key: modelmeta_read[key] for key in edgekeys} == edges_written
    assert modelmeta_read["coordinates"] == coordinates
    assert modelmeta_read["headercommentlines"] == ["a comment of the user"]
    assert modelmeta_read["npts_model"] == dfmodel.height == at.misc.get_npts_model(tmp_path)
    pltest.assert_frame_equal(
        lzmodel_read.drop("modelgridindex").collect(), dfmodel, check_dtypes=False, check_exact=True
    )

    dfderived = at.inputmodel.add_derived_cols_to_modeldata(lzmodel_read, modelmeta_read).collect()
    radius_outer = modelmeta_read["vmax_cmps"] * modelmeta_read["t_model_init_days"] * day_to_s
    assert math.isclose(dfderived["volume"].sum(), 4.0 / 3.0 * math.pi * radius_outer**3, rel_tol=1e-12)
    assert np.allclose(
        np.hypot(dfderived["vel_rcyl_mid"].to_numpy(), dfderived["vel_z_mid"].to_numpy()),
        dfderived["vel_r_mid"].to_numpy(),
        rtol=1e-12,
        atol=0.0,
    )
    if coordinates == "spherical3d":
        assert np.allclose(
            np.hypot(dfderived["vel_x_mid"].to_numpy(), dfderived["vel_y_mid"].to_numpy()),
            dfderived["vel_rcyl_mid"].to_numpy(),
            rtol=1e-12,
            atol=0.0,
        )

    # the id of a cell gives its index in the grid. Thus a selection of the rows in a different order gives the
    # same values
    isselected = pl.col("inputcellid") % 3 == 0
    pltest.assert_frame_equal(
        at.inputmodel.add_derived_cols_to_modeldata(
            lzmodel_read.filter(isselected).sort("rho"), modelmeta_read
        ).collect(),
        dfderived.filter(isselected).sort("rho"),
    )


SPHERICAL2D_MODEL_LINES = (
    "format_version 2",
    "# a comment before the keys",
    "coordinates spherical2d",
    "# a comment between two keys",
    "t_model_init_days 1.0  # an inline comment",
    "cell_line_count 4",
    "vel_r_edges_kmps 0 1000 3000",
    "costheta_edges -1 0.1 1",
    "columns inputcellid rho X_Fegroup",
    "0 1e-12 1",
    "1 2e-12 1",
    "2 3e-12 1",
    "3 4e-12 1",
)


def test_spherical_model_reader_takes_cell_ids_from_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The first cell id of a file sets the index of each cell, also with no modelgridindex column.

    The reader also takes a comment line before each key line.
    """
    (tmp_path / "model.txt").write_text("\n".join(SPHERICAL2D_MODEL_LINES) + "\n", encoding="utf-8")
    lzmodel, modelmeta = at.inputmodel.scan_modeldata(tmp_path)

    assert modelmeta["firstinputcellid"] == 0
    assert modelmeta["headercommentlines"] == ["a comment before the keys", "a comment between two keys"]

    # the keys can come in any sequence before the key columns, and a key that artistools does not know gets a warning
    lines = [SPHERICAL2D_MODEL_LINES[0], "key_of_a_later_version 1", *reversed(SPHERICAL2D_MODEL_LINES[1:8])]
    # a comment line or an empty line can come before each cell line
    celllines = [SPHERICAL2D_MODEL_LINES[8], "# a comment before the first cell", "", SPHERICAL2D_MODEL_LINES[9]]
    (tmp_path / "model.txt").write_text(
        "\n".join([*lines, *celllines, "# a comment", "", *SPHERICAL2D_MODEL_LINES[10:]]) + "\n", encoding="utf-8"
    )
    dfreordered, metareordered = at.inputmodel.scan_modeldata(tmp_path)
    pltest.assert_frame_equal(dfreordered.collect(), lzmodel.collect())
    assert metareordered["costheta_edges"] == modelmeta["costheta_edges"]
    captured = capsys.readouterr()
    assert "does not know the key key_of_a_later_version" in captured.out + captured.err

    # a model with no density keeps one cell line, because a file with no cell line is not valid
    emptyfolder = tmp_path / "empty"
    emptyfolder.mkdir()
    # a version 2 model has no Ye.txt, thus the file of an earlier model goes, also for a model with no column Ye
    (emptyfolder / "Ye.txt").write_text("1\n1 0.3\n", encoding="utf-8")
    at.inputmodel.save_modeldata(
        lzmodel.with_columns(rho=pl.lit(0.0, dtype=pl.Float32)).collect(),
        outpath=emptyfolder,
        modelmeta=dict(modelmeta),
        deletecellidfiles=True,
    )
    assert not (emptyfolder / "Ye.txt").exists()
    # the count of the cell lines is 1, and the file has no composition column that is zero in each cell with density
    with at.zopen(emptyfolder / "model.txt.zst") as fmodel:
        assert fmodel.read().splitlines()[-3:-1] == ["cell_line_count 1", "columns inputcellid rho"]
    dfempty = at.inputmodel.scan_modeldata(emptyfolder)[0].collect()
    assert dfempty["inputcellid"].to_list() == [0, 1, 2, 3]
    assert dfempty["rho"].to_list() == [0.0, 0.0, 0.0, 0.0]

    # a cell with no line is empty in format version 2, and the count of the cell lines agrees with the file
    lines = [
        line.replace("cell_line_count 4", "cell_line_count 3")
        for line in SPHERICAL2D_MODEL_LINES
        if line != "2 3e-12 1"
    ]
    (tmp_path / "model.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    dfwithabsentcell = at.inputmodel.scan_modeldata(tmp_path)[0].collect()
    assert dfwithabsentcell["inputcellid"].to_list() == [0, 1, 2, 3]
    assert dfwithabsentcell["rho"].to_list() == pytest.approx([1e-12, 2e-12, 0.0, 4e-12])
    assert dfwithabsentcell["X_Fegroup"].to_list() == [1.0, 1.0, 0.0, 1.0]
    # a composition column that the file does not have holds zero, at its place in a version 1 file
    assert dfwithabsentcell.columns[:7] == ["inputcellid", "rho", "X_Fegroup", "X_Ni56", "X_Co56", "X_Fe52", "X_Cr48"]
    assert dfwithabsentcell["X_Ni56"].to_list() == [0.0, 0.0, 0.0, 0.0]
    dfderived = at.inputmodel.add_derived_cols_to_modeldata(lzmodel.drop("modelgridindex"), modelmeta).collect()
    # the radial index changes fastest, thus the cells 0 and 2 are in the inner shell
    assert dfderived["vel_r_max"].to_list() == pytest.approx([1e8, 3e8, 1e8, 3e8])
    assert dfderived["costheta_min"].to_list() == pytest.approx([-1.0, -1.0, 0.1, 0.1])
    # metadata with no key firstinputcellid gave the first cell the edges of the last cell. The cell ids of format
    # version 2 start at 0
    metawithoutkey = {key: value for key, value in modelmeta.items() if key != "firstinputcellid"}
    pltest.assert_frame_equal(
        at.inputmodel.add_derived_cols_to_modeldata(lzmodel.drop("modelgridindex"), metawithoutkey).collect(), dfderived
    )


def get_mirrored_model_and_twin(
    coordinates: str,
) -> tuple[pl.DataFrame, dict[str, t.Any], pl.DataFrame, dict[str, t.Any], np.ndarray[t.Any, np.dtype[np.int64]]]:
    """Return a model with mirror symmetry in the plane z = 0, its full twin, and the half cell of each twin cell.

    The twin has the cells of both halves, and each pair of mirror cells has the values of the cell of the mirrored
    model. The cell index of each list is the model grid index, in which the first axis changes fastest.
    """
    rng = np.random.default_rng(seed=3)
    # the position columns of a cylindrical model. A spherical model has none
    mirrorpos: dict[str, np.ndarray[t.Any, np.dtype[np.floating]]]
    twinpos: dict[str, np.ndarray[t.Any, np.dtype[np.floating]]]
    if coordinates == "cylindrical2d":
        n0, nhalf, n2 = 3, 2, 1
        vmax_cmps = 3e9
        tmodel_s = 0.5 * day_to_s
        rcylwidth_cm = vmax_cmps * tmodel_s / n0
        zwidth_cm = vmax_cmps * tmodel_s / nhalf
        index0, index1 = np.arange(n0 * nhalf) % n0, np.arange(n0 * nhalf) // n0
        common = {"coordinates": coordinates, "t_model_init_days": 0.5, "vmax_cmps": vmax_cmps, "ncoordgridrcyl": n0}
        mirrormeta = common | {"ncoordgridz": nhalf, "mirror_plane": "z=0"}
        twinmeta = common | {"ncoordgridz": 2 * nhalf}
        mirrorpos = {"pos_rcyl_mid": (index0 + 0.5) * rcylwidth_cm, "pos_z_mid": (index1 + 0.5) * zwidth_cm}
        twinindex0, twinindex1 = np.arange(n0 * 2 * nhalf) % n0, np.arange(n0 * 2 * nhalf) // n0
        twinpos = {
            "pos_rcyl_mid": (twinindex0 + 0.5) * rcylwidth_cm,
            "pos_z_mid": (twinindex1 + 0.5) * zwidth_cm - vmax_cmps * tmodel_s,
        }
        # the z index of the half starts at the plane z = 0
        halfindex1 = np.where(twinindex1 >= nhalf, twinindex1 - nhalf, nhalf - 1 - twinindex1)
    else:
        n0, nhalf, n2 = 4, 2, 3
        halfcosthetaedges = [0.0, 0.6, 1.0]
        common = {
            "coordinates": coordinates,
            "t_model_init_days": 0.5,
            "vel_r_edges_kmps": [0.0, 2000.0, 4500.0, 9000.0, 30000.0],
            "phi_edges_radians": [0.0, 1.0, 4.5, 2.0 * math.pi],
        }
        mirrormeta = common | {"costheta_edges": halfcosthetaedges, "mirror_plane": "z=0"}
        twinmeta = common | {"costheta_edges": [-1.0, -0.6, *halfcosthetaedges]}
        mirrorpos = dict[str, np.ndarray[t.Any, np.dtype[np.floating]]]()
        twinpos = mirrorpos
        twinindex0 = np.arange(n0 * 2 * nhalf * n2) % n0
        twinindex1 = (np.arange(n0 * 2 * nhalf * n2) // n0) % (2 * nhalf)
        # the polar index of the half also starts at the plane z = 0
        halfindex1 = np.where(twinindex1 >= nhalf, twinindex1 - nhalf, nhalf - 1 - twinindex1)
    twinindex2 = np.arange(n0 * 2 * nhalf * n2) // (n0 * 2 * nhalf)
    halfcell = twinindex0 + n0 * (halfindex1 + nhalf * twinindex2)
    ncells = n0 * nhalf * n2
    mirrorcells = pl.DataFrame({
        "inputcellid": np.arange(ncells, dtype=np.int32),
        **mirrorpos,
        "rho": rng.random(ncells) * 1e-12,
        "X_Ni56": rng.random(ncells),
    })
    twincells = pl.DataFrame({
        "inputcellid": np.arange(2 * ncells, dtype=np.int32),
        **twinpos,
        "rho": mirrorcells["rho"].to_numpy()[halfcell],
        "X_Ni56": mirrorcells["X_Ni56"].to_numpy()[halfcell],
    })
    return mirrorcells, mirrormeta, twincells, twinmeta, halfcell


@pytest.mark.parametrize("coordinates", ["cylindrical2d", "spherical3d"])
def test_mirrored_model_has_the_masses_and_the_cells_of_its_full_twin(tmp_path: Path, coordinates: str) -> None:
    """A model with the key mirror_plane z=0 gives the masses and the cell search of the full model of both halves.

    Each cell of the file also fills its mirror cell. Thus its volume and its mass are two times the values of the
    half cell, and a velocity with z < 0 is in the cell of its mirror velocity.
    """
    mirrorcells, mirrormeta, twincells, twinmeta, halfcell = get_mirrored_model_and_twin(coordinates)
    readmodels: dict[str, tuple[pl.DataFrame, dict[str, t.Any]]] = {}
    for name, dfcells, meta in (("mirror", mirrorcells, mirrormeta), ("twin", twincells, twinmeta)):
        at.inputmodel.save_modeldata(dfcells, outpath=tmp_path / name, modelmeta=meta | {"formatversion": 2})
        lzmodel, modelmeta = at.inputmodel.scan_modeldata(tmp_path / name)
        readmodels[name] = (at.inputmodel.add_derived_cols_to_modeldata(lzmodel, modelmeta).collect(), modelmeta)
    dfmirror, metamirror = readmodels["mirror"]
    dftwin, metatwin = readmodels["twin"]

    with at.zopen(tmp_path / "mirror" / "model.txt.zst") as fmodel:
        assert "mirror_plane z=0" in fmodel.read().splitlines()
    assert at.misc.has_mirror_plane(metamirror)
    assert not at.misc.has_mirror_plane(metatwin)
    # the cells of a mirror pair together have the mass of their cell in the mirrored model
    twinpairmass = np.bincount(halfcell, weights=dftwin.sort("modelgridindex")["mass_g"].to_numpy())
    np.testing.assert_allclose(dfmirror.sort("modelgridindex")["mass_g"].to_numpy(), twinpairmass, rtol=1e-6)
    assert math.isclose(dfmirror["volume"].sum(), dftwin["volume"].sum(), rel_tol=1e-6)

    # a velocity with z < 0 is in the mirror cell, thus the twin cell of each velocity has the half cell of the file
    rng = np.random.default_rng(seed=4)
    velocities = rng.uniform(-2.9e9, 2.9e9, size=(3000, 3))
    if coordinates == "cylindrical2d":
        positions = {f"em_pos{axis}": velocities[:, i] * 1e5 for i, axis in enumerate("xyz")}
        dfpackets = pl.DataFrame(positions | {"em_time": np.full(len(velocities), 1e5)})
        cellsof = {
            name: dfpackets
            .select(at.packets.core.get_modelgridindex_expr("em", meta, pl.LazyFrame()).fill_null(-1))
            .to_series()
            .to_numpy()
            for name, meta in (("mirror", metamirror), ("twin", metatwin))
        }
    else:
        cellsof = {
            name: at.inputmodel.get_spherical_cell_index_of_velocities(
                velocities[:, 0], velocities[:, 1], velocities[:, 2], meta
            )
            for name, meta in (("mirror", metamirror), ("twin", metatwin))
        }
        dfvelocities = pl.DataFrame({"vel_x": velocities[:, 0], "vel_y": velocities[:, 1], "vel_z": velocities[:, 2]})
        vel_r = (pl.col("vel_x") ** 2 + pl.col("vel_y") ** 2 + pl.col("vel_z") ** 2).sqrt()
        packetcells = (
            dfvelocities
            .select(
                at.packets.get_spherical_modelgridindex_expr(
                    vel_r, pl.col("vel_x"), pl.col("vel_y"), pl.col("vel_z"), metamirror
                ).fill_null(-1)
            )
            .to_series()
            .to_numpy()
        )
        assert np.array_equal(packetcells, cellsof["mirror"])
    isingrid = cellsof["twin"] >= 0
    assert isingrid.sum() > 100
    assert np.array_equal(cellsof["mirror"][isingrid], halfcell[cellsof["twin"][isingrid]])

    # each cell fills both halves, thus a range of directions cannot select the part of a cell in the range
    args = argparse.Namespace(
        dirbin=0, costhetamin=None, costhetamax=None, average_over_phi_angle=True, average_over_theta_angle=False
    )
    assert at.inputmodel.resolve_cell_direction_range(args, tmp_path / "twin", quiet=True) is not None
    with pytest.raises(SystemExit):
        at.inputmodel.resolve_cell_direction_range(args, tmp_path / "mirror", quiet=True)

    if coordinates == "cylindrical2d":
        # the image shows both halves, thus the full grid of the mirrored model has the cells of the twin
        from artistools.inputmodel.plotinitialcomposition import get_full_grid_of_cylindrical_model

        dffull, metafull = get_full_grid_of_cylindrical_model(dfmirror, metamirror)
        assert metafull["ncoordgridz"] == metatwin["ncoordgridz"]
        np.testing.assert_allclose(dffull["rho"].to_numpy(), dftwin.sort("modelgridindex")["rho"].to_numpy())
        np.testing.assert_allclose(
            dffull["pos_z_mid"].to_numpy(), dftwin.sort("modelgridindex")["pos_z_mid"].to_numpy()
        )
        # format version 1 has no mirror symmetry
        with pytest.raises(ValueError, match="has no mirror symmetry"):
            at.inputmodel.save_modeldata(
                mirrorcells, outpath=tmp_path / "v1", modelmeta=mirrormeta | {"formatversion": 1}
            )
    else:
        # a reduction to 2D keeps the mirror plane, and a reduction to 1D gives the shells of both halves
        for outputdimensions, keepsmirror in ((2, True), (1, False)):
            dfreduced, _, _, metareduced = at.inputmodel.dimension_reduce_model(
                dfmirror.select(*mirrorcells.columns, "modelgridindex"), outputdimensions, modelmeta=dict(metamirror)
            )
            assert at.misc.has_mirror_plane(metareduced) == keepsmirror
            assert math.isclose(dfreduced["mass_g"].sum(), dftwin["mass_g"].sum(), rel_tol=1e-6)


def test_spherical_cell_search_of_an_image_agrees_with_the_cell_search_of_the_packets() -> None:
    """The cell of a velocity vector is the same for the points of an image and for the packets.

    The packets take the rules of sn3d. The points are random, and some are at the centre, on the z axis, in the
    plane z = 0, in the half-plane of phi = 0, and outside the grid.
    """
    _, modelmeta = get_random_spherical_model("spherical3d")
    rng = np.random.default_rng(seed=2)
    velocities = rng.uniform(-3.2e9, 3.2e9, size=(4000, 3))
    # the two inner shells are small, thus a part of the points is near the centre
    velocities[2000:] *= rng.uniform(0.0, 0.3, size=(2000, 1))
    velocities[:50, 2] = 0.0
    velocities[50:100, :2] = 0.0
    velocities[100:150, 1] = 0.0
    velocities[150] = 0.0
    cellindices = at.inputmodel.get_spherical_cell_index_of_velocities(
        velocities[:, 0], velocities[:, 1], velocities[:, 2], modelmeta
    )
    dfpackets = pl.DataFrame({"vel_x": velocities[:, 0], "vel_y": velocities[:, 1], "vel_z": velocities[:, 2]})
    vel_r = (pl.col("vel_x") ** 2 + pl.col("vel_y") ** 2 + pl.col("vel_z") ** 2).sqrt()
    packetcells = dfpackets.select(
        at.packets
        .get_spherical_modelgridindex_expr(vel_r, pl.col("vel_x"), pl.col("vel_y"), pl.col("vel_z"), modelmeta)
        .fill_null(-1)
        .alias("cellindex")
    )["cellindex"].to_numpy()
    assert np.array_equal(cellindices, packetcells)
    # a part of the points is outside the grid, and the points inside it find each cell
    assert (cellindices == -1).sum() > 100
    assert set(cellindices.tolist()) == {-1, *range(4 * 3 * 5)}


def test_plotinitialcomposition_of_a_spherical_model_gives_each_point_the_value_of_its_cell(tmp_path: Path) -> None:
    """The image of a spherical2d model is a grid of points, and each point has the density of the cell that holds it.

    The model has two shells with the outer velocities 1000 and 3000 km/s and two polar cells with the edge at
    cos(theta) = 0.1. The index of a cell is i_r + 2 * i_costheta, and its density is (index + 1) * 1e-12 g/cm3.
    """
    (tmp_path / "model.txt").write_text("\n".join(SPHERICAL2D_MODEL_LINES) + "\n", encoding="utf-8")
    with mock.patch.object(mplax.Axes, "imshow", side_effect=mplax.Axes.imshow, autospec=True) as mockimshow:
        at.inputmodel.plotinitialcomposition.main(argsraw=["rho", str(tmp_path), "-o", str(tmp_path / "plot.pdf")])

    valuegrid = mockimshow.call_args.args[1]
    assert valuegrid.shape == (400, 200)
    xmin, xmax, ymin, ymax = mockimshow.call_args.kwargs["extent"]
    vmax_on_c = 3000.0 * at.constants.km_to_cm / at.constants.C_cm_per_s
    assert (xmin, xmax, ymin, ymax) == pytest.approx((0.0, vmax_on_c, -vmax_on_c, vmax_on_c), rel=1e-6)

    def get_density(vel_rcyl_kmps: float, vel_z_kmps: float) -> float:
        return float(valuegrid[int((vel_z_kmps + 3000.0) / (6000.0 / 400)), int(vel_rcyl_kmps / (3000.0 / 200))])

    # the first polar cell has cos(theta) < 0.1, which holds -z, and the second one holds +z
    assert get_density(100.0, -500.0) == pytest.approx(1e-12, rel=1e-6)
    assert get_density(2000.0, -500.0) == pytest.approx(2e-12, rel=1e-6)
    assert get_density(100.0, 500.0) == pytest.approx(3e-12, rel=1e-6)
    assert get_density(100.0, 2000.0) == pytest.approx(4e-12, rel=1e-6)
    # a point outside the sphere has no cell
    assert np.ma.is_masked(valuegrid[399, 199])


@pytest.mark.parametrize(
    ("oldline", "newlines", "errortext"),
    [
        ("3 4e-12 1", ("3 4e-12 1", "4 5e-12 1"), "more than 4 cells"),
        ("3 4e-12 1", ("2 4e-12 1",), "must increase from each cell line to the next"),
        ("3 4e-12 1", ("4 4e-12 1",), "each inputcellid must be from 0 to 3"),
        ("3 4e-12 1", ("3 4e-12 1 0.5",), "a cell line has more values than the key columns"),
        ("3 4e-12 1", ("3 4e-12",), "a cell line has fewer values than the key columns"),
        # the writer does not write such a density, thus the reader also stops for it
        ("3 4e-12 1", ("3 nan 1",), "The number of cells with an invalid density is 1"),
        ("3 4e-12 1", ("3 inf 1",), "The number of cells with an invalid density is 1"),
        ("3 4e-12 1", ("3 -4e-12 1",), "The number of cells with an invalid density is 1"),
        ("3 4e-12 1", ("3 4e-12 nan",), "the columns X_Fegroup hold a value that is not finite"),
        ("3 4e-12 1", ("3 4e-12 inf",), "the columns X_Fegroup hold a value that is not finite"),
        # sn3d stops for a mass fraction of -1e-6 or less, and it reads a smaller negative value as 0
        ("3 4e-12 1", ("3 4e-12 -0.1",), "the columns X_Fegroup hold a mass fraction of -1e-06 or less"),
        # the slow reader truncated the id 3.5 to 3, and it removed the text after # of a later cell line
        ("3 4e-12 1", ("3.5 4e-12 1",), "the inputcellid 3.5 is not a whole number"),
        ("3 4e-12 1", ("3 4e-12 1 # a note",), "or text after its values"),
        # sn3d stops for X_Fegroup above 1.001
        ("3 4e-12 1", ("3 4e-12 1.5",), "the columns X_Fegroup hold a mass fraction above 1"),
        # a cell with no line is empty, thus only the count finds a file that lost its last line
        ("3 4e-12 1", (), "the key cell_line_count gives 4 cell lines, but the file has 3"),
        ("cell_line_count 4", ("cell_line_count 5",), "cell_line_count must have one integer from 1 to 4"),
        # the polar axis of a mirrored model starts at the plane z = 0
        (
            "cell_line_count 4",
            ("cell_line_count 4", "mirror_plane z=0"),
            "the values of costheta_edges must go from 0 to 1, not from -1.0 to 1.0",
        ),
        (
            "cell_line_count 4",
            ("cell_line_count 4", "mirror_plane z=1"),
            "the key mirror_plane must have the value z=0",
        ),
        # the key cells_per_axis is optional, and a different count stops the reader
        (
            "cell_line_count 4",
            ("cell_line_count 4", "cells_per_axis 2 3"),
            "cells_per_axis gives the cell counts '2 3', but the cell edges give '2 2'",
        ),
        (
            "columns inputcellid rho X_Fegroup",
            ("phi_edges_radians 0 6.283185307179586", "columns inputcellid rho X_Fegroup"),
            "takes no phi_edges_radians",
        ),
        ("columns inputcellid rho X_Fegroup", (), "must end with the key columns"),
        ("t_model_init_days 1.0  # an inline comment", (), "the header has no key t_model_init_days"),
        ("t_model_init_days 1.0  # an inline comment", ("t_model_init_days inf",), "one finite value above 0"),
        ("vel_r_edges_kmps 0 1000 3000", ("vel_r_edges_kmps 0 3000 1000",), "must increase"),
        (
            "costheta_edges -1 0.1 1",
            ("costheta_edges -1 0.1 0.1000000001 1",),
            "each cell of costheta_edges must be wider than 1e-08",
        ),
        ("format_version 2", (), "needs the line 'format_version 2' as the first line"),
        ("format_version 2", ("# a comment", "format_version 2"), "must be the first line of the file"),
        ("format_version 2", ("format_version 3",), "the format version '3' is not known"),
        # the list of cos(theta) goes from exactly -1 to exactly 1, and it increases
        (
            "costheta_edges -1 0.1 1",
            ("costheta_edges -1 0.1 0.9",),
            "the values of costheta_edges must go from -1 to 1",
        ),
        ("costheta_edges -1 0.1 1", ("costheta_edges -1 0.5 0.1 1",), "costheta_edges must increase"),
    ],
)
def test_spherical_model_reader_stops_for_a_wrong_file(
    tmp_path: Path, oldline: str, newlines: tuple[str, ...], errortext: str
) -> None:
    """The reader checks the cell lines against the cell edges and against the key cell_line_count of the header."""
    lines = [newline for line in SPHERICAL2D_MODEL_LINES for newline in (newlines if line == oldline else (line,))]
    (tmp_path / "model.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=errortext):
        at.inputmodel.scan_modeldata(tmp_path)


@pytest.mark.parametrize("formatversion", [1, 2])
def test_model_reader_keeps_each_digit_of_a_tracer_count(tmp_path: Path, formatversion: int) -> None:
    """The reader gave tracercount as Float32, thus a count of 16777217 became 16777216."""
    # the cell ids start at 1 in version 1 and at 0 in version 2
    dfmodel = pl.DataFrame({
        "inputcellid": [2 - formatversion, 3 - formatversion],
        "vel_r_max_kmps": [1000.0, 2000.0],
        "logrho": [-12.0, -12.0],
        "tracercount": [16777217, 123456789],
    })
    at.inputmodel.save_modeldata(
        dfmodel, outpath=tmp_path, modelmeta={"t_model_init_days": 1.0, "formatversion": formatversion}
    )
    dfread = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[0].collect()
    assert dfread["tracercount"].to_list() == [16777217, 123456789]
    assert dfread.schema["tracercount"] == pl.Int64


@pytest.mark.parametrize(
    ("qvalue", "match"),
    [("nan", "the columns q hold a value that is not finite"), ("-5", "a cell with density has a negative q")],
)
def test_spherical_model_reader_stops_for_a_q_that_sn3d_stops_for(tmp_path: Path, qvalue: str, match: str) -> None:
    """sn3d stops for a q that is not finite, and for a negative q in a cell with density. The reader accepted both."""
    qlines = [
        "columns inputcellid rho X_Fegroup q"
        if line.startswith("columns ")
        else f"{line} {qvalue if line.startswith('3 ') else '1e10'}"
        if line[:1].isdigit()
        else line
        for line in SPHERICAL2D_MODEL_LINES
    ]
    (tmp_path / "model.txt").write_text("\n".join(qlines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        at.inputmodel.scan_modeldata(tmp_path)


def test_spherical_model_reader_stops_for_a_cut_line_or_a_large_element_sum(tmp_path: Path) -> None:
    """The reader stops for a file that sn3d stops for, or that is not complete.

    A cut inside the last value gives a valid number, e.g. 1.0 of 1.0e-12, thus only the missing line end shows it.
    The key cell_line_count finds a lost line, and the reader accepted a file that ended inside its last line. The
    reader also accepted a cell whose element mass fractions sum to 1.2, which sn3d stops for.
    """
    (tmp_path / "model.txt").write_text("\n".join(SPHERICAL2D_MODEL_LINES), encoding="utf-8")
    with pytest.raises(ValueError, match="does not end with a line end"):
        at.inputmodel.scan_modeldata(tmp_path)

    largesumlines = [
        "columns inputcellid rho X_Fegroup X_Ni56 X_Fe52"
        if line.startswith("columns ")
        else f"{line} {'0.6 0.6' if line.startswith('3 ') else '0.5 0.0'}"
        if line[:1].isdigit()
        else line
        for line in SPHERICAL2D_MODEL_LINES
    ]
    (tmp_path / "model.txt").write_text("\n".join(largesumlines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"sum to more than 1\.001, up to 1\.2 in the cell with inputcellid 3"):
        at.inputmodel.scan_modeldata(tmp_path)


@pytest.mark.parametrize("coordinates", ["spherical1d", "cylindrical2d", "cartesian3d"])
def test_format_version_2_gives_the_cells_of_version_1(coordinates: str, tmp_path: Path) -> None:
    """A model in format version 2 gives the cells and the metadata of the same model in format version 1.

    A version 2 file has the cell edges in its header and no position column, thus the reader makes the position
    columns of version 1 from the edges. sn3d makes the grid of a 2D cylindrical or a 3D Cartesian model from vmax,
    thus that value must be exactly equal in the two versions.
    """
    lzmodel, modelmeta = at.inputmodel.scan_modeldata(
        at.get_path("testdata") / ("test-classicmode_1d" if coordinates == "spherical1d" else "test-classicmode_3d")
    )
    dfmodel = lzmodel.collect()
    if coordinates == "cylindrical2d":
        dfmodel, _, _, modelmeta = at.inputmodel.dimension_reduce_model(
            dfmodel, outputdimensions=2, modelmeta=modelmeta
        )

    cells: dict[int, pl.DataFrame] = {}
    metas: dict[int, dict[str, t.Any]] = {}
    for formatversion in (1, 2):
        folder = tmp_path / f"version{formatversion}"
        folder.mkdir()
        # the cell ids of the test model start at 1, and version 2 has cell ids from 0
        dfcells = at.inputmodel.with_cell_ids_from_zero(dfmodel)[0] if formatversion == 2 else dfmodel
        at.inputmodel.save_modeldata(dfcells, outpath=folder, modelmeta=modelmeta | {"formatversion": formatversion})
        lzcells, metas[formatversion] = at.inputmodel.scan_modeldata(folder)
        cells[formatversion] = lzcells.collect()

    with at.zopen(tmp_path / "version2" / "model.txt.zst") as fmodel:
        assert fmodel.readline() == "format_version 2\n"
    assert metas[1]["formatversion"] == 1
    assert metas[2]["formatversion"] == 2
    assert metas[2]["coordinates"] == coordinates

    positioncols = [col for col in cells[1].columns if col.startswith(("pos_", "vel_")) or col == "logrho"]
    assert positioncols
    othercols = [col for col in cells[1].columns if col not in {*positioncols, "inputcellid"}]
    pltest.assert_frame_equal(cells[1].select(othercols), cells[2].select(othercols))
    assert cells[1]["inputcellid"].to_list() == [inputcellid + 1 for inputcellid in cells[2]["inputcellid"]]
    if coordinates == "spherical1d":
        # version 1 gives vel_r_max_kmps with two decimal places and logrho with eight
        assert np.allclose(cells[1]["vel_r_max_kmps"], cells[2]["vel_r_max_kmps"], rtol=0.0, atol=0.006)
        assert np.allclose(cells[1]["logrho"], cells[2]["logrho"], rtol=0.0, atol=1e-6)
        assert metas[2]["vmax_cmps"] == pytest.approx(metas[1]["vmax_cmps"], rel=1e-6)
    else:
        xmax = metas[1]["vmax_cmps"] * metas[1]["t_model_init_days"] * day_to_s
        for col in positioncols:
            assert np.allclose(cells[1][col], cells[2][col], rtol=0.0, atol=1e-6 * xmax), col
        assert metas[2]["vmax_cmps"] == metas[1]["vmax_cmps"]

    edgekeys = at.misc.MODEL_EDGE_KEYS[coordinates]
    assert {key for key in metas[2] if key not in metas[1]} == set(edgekeys)
    for key, value in metas[1].items():
        if key not in {"formatversion", "vmax_cmps"}:
            assert metas[2][key] == value, key

    # version 2 keeps each value that it holds, thus a second write gives the same cells
    at.inputmodel.save_modeldata(cells[2], outpath=tmp_path, modelmeta=metas[2])
    pltest.assert_frame_equal(at.inputmodel.scan_modeldata(tmp_path)[0].collect(), cells[2])


def test_otherstable_columns_give_the_element_mass_fractions() -> None:
    """A version 2 model.txt has no abundances.txt, and sn3d sums the nuclide columns and the otherstable column.

    Thus the otherstable column of an element holds the mass fraction that its nuclide columns do not hold. An
    element gets no column if its nuclide columns hold its mass fraction to the Float32 rounding.
    """
    dfmodel = pl.DataFrame({
        "inputcellid": [0, 1],
        "rho": [1e-12, 2e-12],
        "X_Fegroup": [1.0, 1.0],
        "X_Ni56": [0.5, 0.25],
        "X_Ni57": [0.0, 0.25],
        "X_Co56": [0.25, 0.125],
    })
    dfelabundances = pl.DataFrame({
        "inputcellid": [0, 1],
        "X_Fe": [0.125, 0.0],
        "X_Co": [0.25, 0.125 * (1 + 1e-7)],
        "X_Ni": [0.625, 0.5],
    })
    dfwithotherstable = at.inputmodel.core.with_otherstable_columns(dfmodel, dfelabundances)
    assert [col for col in dfwithotherstable.columns if col.endswith("_otherstable")] == [
        "X_Fe_otherstable",
        "X_Ni_otherstable",
    ]
    assert dfwithotherstable["X_Fe_otherstable"].to_list() == pytest.approx([0.125, 0.0], rel=1e-6)
    assert dfwithotherstable["X_Ni_otherstable"].to_list() == pytest.approx([0.125, 0.0], rel=1e-6)
    dfelements = at.inputmodel.core.get_elemabundances_of_model_columns(dfwithotherstable.lazy()).collect()
    for elcol in ("X_Fe", "X_Co", "X_Ni"):
        assert dfelements[elcol].to_list() == pytest.approx(dfelabundances[elcol].to_list(), rel=1e-6)

    # sn3d reads a small negative nuclide mass fraction as 0, thus the otherstable value must not take it
    dfnegative = at.inputmodel.core.with_otherstable_columns(
        dfmodel.with_columns(X_Ni57=pl.Series([-5e-7, 0.25])), dfelabundances
    )
    assert dfnegative["X_Ni_otherstable"].to_list() == pytest.approx([0.125, 0.0], rel=1e-9)
    # the sum of the element also takes such a value as 0, as sn3d does
    dfnegativeelements = at.inputmodel.core.get_elemabundances_of_model_columns(dfnegative.lazy()).collect()
    assert dfnegativeelements["X_Ni"].to_list() == pytest.approx([0.625, 0.5], rel=1e-9)
    # the writer gives a NaN nuclide value as 0. polars puts a NaN above each number, thus the sum check stopped
    dfnan = at.inputmodel.core.with_otherstable_columns(
        dfmodel.with_columns(X_Ni57=pl.Series([float("nan"), 0.25])), dfelabundances
    )
    assert dfnan["X_Ni_otherstable"].to_list() == pytest.approx([0.125, 0.0], rel=1e-9)

    # a null or a NaN mass fraction is not known, and the otherstable column would give it as 0
    for unknownvalue in (None, float("nan")):
        with pytest.raises(ValueError, match="The element abundances have no finite value for 1 cells with density"):
            at.inputmodel.core.with_otherstable_columns(
                dfmodel, dfelabundances.with_columns(X_Fe=pl.Series([0.125, unknownvalue], dtype=pl.Float64))
            )

    # sn3d stops if the nuclide columns of an element hold more than the element
    with pytest.raises(ValueError, match=r"The nuclide columns of Ni hold up to 0\.125 more"):
        at.inputmodel.core.with_otherstable_columns(dfmodel, dfelabundances.with_columns(X_Ni=pl.lit(0.375)))

    # A cell with density and no row of element mass fractions got no otherstable value, thus it lost the elements
    # that its nuclide columns do not hold. An empty cell needs no row
    firstcellid = dfmodel["inputcellid"][0]
    with pytest.raises(ValueError, match="no row for 1 cells with density"):
        at.inputmodel.core.with_otherstable_columns(
            dfmodel, dfelabundances.filter(pl.col("inputcellid") != firstcellid)
        )
    isfirstcell = pl.col("inputcellid") == firstcellid
    at.inputmodel.core.with_otherstable_columns(
        dfmodel.with_columns(rho=pl.when(isfirstcell).then(0.0).otherwise(pl.col("rho"))),
        dfelabundances.filter(~isfirstcell),
    )

    # X_n gives the free neutrons, but the reader of an otherstable column takes the symbol n as nitrogen
    with_otherstable_columns = at.inputmodel.core.with_otherstable_columns
    dfneutrons = with_otherstable_columns(
        pl.DataFrame({"inputcellid": [0], "rho": [1e-12], "X_n1": [0.2], "X_He4": [0.8]}),
        pl.DataFrame({"inputcellid": [0], "X_n": [0.2], "X_He": [0.8]}),
    )
    assert not [col for col in dfneutrons.columns if col.endswith("_otherstable")]

    # The nuclide columns of nickel hold more than its element mass fraction, within the tolerance of sn3d. Thus the
    # otherstable value of nickel is 0, and the elements sum to 1.005, which sn3d stops for
    with pytest.raises(ValueError, match=r"sum to more than 1\.001, up to 1\.005"):
        with_otherstable_columns(
            pl.DataFrame({"inputcellid": [0], "rho": [1e-12], "X_Ni56": [0.505]}),
            pl.DataFrame({"inputcellid": [0], "X_Fe": [0.5], "X_Ni": [0.5]}),
        )

    # a 1D model of version 1 gives logrho, and a cell with logrho -99 is empty and needs no row
    df1d = with_otherstable_columns(
        pl.DataFrame({"inputcellid": [1, 2], "logrho": [-10.0, -99.0], "X_Ni56": [0.25, 0.0]}),
        pl.DataFrame({"inputcellid": [1], "X_Fe": [0.5], "X_Ni": [0.5]}),
    )
    assert df1d["X_Ni_otherstable"].to_list() == pytest.approx([0.25, 0.0])


def test_renormalise_composition_divides_both_tables_by_the_element_sum() -> None:
    """Only a cell with density and a sum above the sn3d limit changes, and its model.txt columns use the same sum.

    The cells of the model table come in a different sequence from the element table. Thus the function must find
    the sum of each cell by its inputcellid. sn3d ignores the composition of a cell with no density. Thus such a cell
    keeps its values, also when they sum to more than the limit.
    """
    dfmodel = pl.DataFrame({
        "inputcellid": [3, 1, 2],
        "rho": [0.0, 1.0, 1.0],
        "X_Fegroup": [0.9, 0.5, 0.4],
        "X_Ni56": [0.9, 0.25, 0.2],
    })
    dfelabundances = pl.DataFrame({"inputcellid": [1, 2, 3], "X_Fe": [0.6, 0.4, 0.9], "X_Ni": [0.7, 0.6005, 0.9]})
    dfmodel_out, dfelabundances_out, _ = at.inputmodel.core.renormalise_composition(
        dfmodel, dfelabundances, formatversion=1, outputfolder=Path("model")
    )

    expected_model = dfmodel.with_columns(
        pl.when(pl.col("inputcellid") == 1).then(pl.col("^X_.*$") / 1.3).otherwise(pl.col("^X_.*$")).name.keep()
    )
    expected_abundances = dfelabundances.with_columns(
        pl.when(pl.col("inputcellid") == 1).then(pl.col("^X_.*$") / 1.3).otherwise(pl.col("^X_.*$")).name.keep()
    )
    pltest.assert_frame_equal(dfmodel_out, expected_model)
    pltest.assert_frame_equal(dfelabundances_out, expected_abundances)


def test_makeartismodel_divides_the_composition_of_the_cells_that_sn3d_stops_for(tmp_path: Path) -> None:
    """In a downscaled grid and in a reduced model, makeartismodel divides each X_ column by the sn3d element sum.

    The elements of cell 6 sum to 1.3. The elements of cell 43 sum to 1.0, but its X_Ni56 holds more than its X_Ni.
    Thus cell 43 sums to 1.005 in format version 2 only, where an element is not less than its nuclide columns. The
    reduction to version 2 stopped for such a cell, and the version 1 output keeps the values of the cell.
    """
    lzdfmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1.0e9, t_model_init_days=1.0)
    # cell 6 and cell 43 are in different coarse cells and in different shells
    massfracs = {"X_Fe": {6: 0.6, 43: 0.4}, "X_Ni": {6: 0.7, 43: 0.6}, "X_Ni56": {6: 0.35, 43: 0.605}}
    massfracexprs = {
        col: pl.col("inputcellid").replace_strict(values, default=0.0, return_dtype=pl.Float64)
        for col, values in massfracs.items()
    }
    dfmodel = lzdfmodel.collect().with_columns(
        rho=pl.col("inputcellid").replace_strict({6: 1.0e-10, 43: 1.0e-10}, default=0.0, return_dtype=pl.Float64),
        X_Ni56=massfracexprs["X_Ni56"],
    )
    sourcefolder = tmp_path / "source"
    at.inputmodel.save_modeldata(
        dfmodel,
        outpath=sourcefolder,
        modelmeta=modelmeta,
        dfelabundances=dfmodel.select("inputcellid", X_Fe=massfracexprs["X_Fe"], X_Ni=massfracexprs["X_Ni"]),
    )

    smallfolder = tmp_path / "small"
    at.inputmodel.makeartismodel.main(
        argsraw=[], modelpath=[sourcefolder], downscale3dgrid=True, outputgridsize=2, outputfile=smallfolder
    )
    at.inputmodel.makeartismodel.main(
        argsraw=[], modelpath=[sourcefolder], dimensionreduce=1, format_version=2, outputfile=tmp_path / "reduced"
    )
    reducedfolder = tmp_path / "reduced" / "source_dimreduce_1d"

    # each inner list holds one column, and its values are for the cell from cell 6, then for the cell from cell 43
    expected = {
        smallfolder: [[0.6 / 1.3, 0.4], [0.7 / 1.3, 0.6], [0.35 / 1.3, 0.605]],
        reducedfolder: [[0.6 / 1.3, 0.4 / 1.005], [0.7 / 1.3, 0.605 / 1.005], [0.35 / 1.3, 0.605 / 1.005]],
    }
    for folder, (expected_fe, expected_ni, expected_ni56) in expected.items():
        lzdfmodel_out, modelmeta_out = at.inputmodel.scan_modeldata(folder)
        dfcells = (
            lzdfmodel_out
            .filter(at.inputmodel.core.get_has_density_expr(lzdfmodel_out.collect_schema().names()))
            .join(at.inputmodel.scan_initelemabundances(folder), on="inputcellid", how="inner")
            .sort("X_Ni56")
            .collect()
        )
        assert dfcells["X_Fe"].to_list() == pytest.approx(expected_fe, rel=1e-5)
        assert dfcells["X_Ni"].to_list() == pytest.approx(expected_ni, rel=1e-5)
        assert dfcells["X_Ni56"].to_list() == pytest.approx(expected_ni56, rel=1e-5)
        assert sum("divided each X_ column" in line for line in modelmeta_out["headercommentlines"]) == 1


def test_conversion_takes_a_folder_name_with_a_different_letter_case_as_the_same_folder(tmp_path: Path) -> None:
    """A file system that ignores the letter case gives one folder to modelA and MODELA.

    The conversion compared the text of the paths, thus -o MODELA took a different folder, and the conversion deleted
    the opacity.txt that the check of the same folder protects.
    """
    sourcefolder = tmp_path / "modelA"
    sourcefolder.mkdir()
    for filename in ("model.txt", "abundances.txt"):
        shutil.copy2(at.get_path("testdata") / "test-classicmode_1d" / filename, sourcefolder / filename)
    (sourcefolder / "opacity.txt").write_text("1\n1 0.5\n", encoding="utf-8")
    if not (tmp_path / "MODELA").is_dir():
        pytest.skip("the file system takes the letter case into account")

    with pytest.raises(SystemExit):
        at.inputmodel.makeartismodel.main(
            argsraw=[], modelpath=[sourcefolder], format_version=2, outputfile=tmp_path / "MODELA", force=True
        )
    assert (sourcefolder / "opacity.txt").is_file()


def test_makeartismodel_converts_the_format_version_into_a_new_folder(tmp_path: Path) -> None:
    """--format-version writes the model in the other format version into a folder that holds no model file.

    The cell ids of version 2 start at 0, and its model.txt holds the element mass fractions and the electron
    fractions of Ye.txt. A conversion changes no file of a model, thus it stops for an output folder with a model
    file and for a command with no -o.
    """
    sourcefolder = tmp_path / "source"
    shutil.copytree(at.get_path("testdata") / "test-classicmode_3d", sourcefolder)
    dfsource = at.inputmodel.scan_modeldata(sourcefolder, get_elemabundances=True)[0]
    # the cell ids of this model start at 1, and Ye.txt holds two of the cells with density
    idswithdensity = dfsource.filter(pl.col("rho") > 0).select("inputcellid").collect().to_series()
    firstid, lastid = idswithdensity.item(0), idswithdensity.item(-1)
    (sourcefolder / "Ye.txt").write_text(f"2\n{firstid}\t0.25\n{lastid}\t0.45\n", encoding="utf-8")
    (sourcefolder / "opacity.txt").write_text("2\n1 0.1\n1000 3.3\n", encoding="utf-8")
    sourcefiles = {path.name: path.read_bytes() for path in sourcefolder.iterdir() if path.is_file()}

    version2folder = tmp_path / "version2"
    at.inputmodel.makeartismodel.main(argsraw=[], modelpath=[sourcefolder], format_version=2, outputfile=version2folder)
    dfversion2, metaversion2 = at.inputmodel.scan_modeldata(version2folder, get_elemabundances=True)
    assert metaversion2["formatversion"] == 2
    assert dfversion2.filter(pl.col("Ye") > 0).select("inputcellid", "Ye").collect().rows() == [
        (firstid - 1, pytest.approx(0.25)),
        (lastid - 1, pytest.approx(0.45)),
    ]
    assert sorted(path.name for path in version2folder.iterdir()) == ["model.txt.zst"]
    pltest.assert_series_equal(
        dfversion2.select("X_Fe").collect().to_series(), dfsource.select("X_Fe").collect().to_series()
    )

    version1folder = tmp_path / "version1"
    at.inputmodel.makeartismodel.main(
        argsraw=[], modelpath=[version2folder], format_version=1, outputfile=version1folder
    )
    dfversion1, metaversion1 = at.inputmodel.scan_modeldata(version1folder, get_elemabundances=True)
    assert metaversion1["formatversion"] == 1
    pltest.assert_series_equal(
        dfversion1.select("X_Fe").collect().to_series(), dfsource.select("X_Fe").collect().to_series()
    )

    # a reader also finds a model file in a subfolder, and the conversion wrote a second model.txt beside it
    nestedfolder = tmp_path / "nested"
    (nestedfolder / "data").mkdir(parents=True)
    shutil.copy(sourcefolder / "Ye.txt", nestedfolder / "data" / "Ye.txt")
    for outputfolder in (version2folder, nestedfolder, None):
        with pytest.raises(SystemExit):
            at.inputmodel.makeartismodel.main(
                argsraw=[], modelpath=[sourcefolder], format_version=2, outputfile=outputfolder
            )
    assert {path.name: path.read_bytes() for path in sourcefolder.iterdir() if path.is_file()} == sourcefiles
    assert [path.name for path in nestedfolder.iterdir()] == ["data"]


def test_ye_merge_and_version_2_writer_follow_the_rules_of_sn3d(tmp_path: Path) -> None:
    """The values of Ye.txt and a NaN mass fraction of a version 2 file follow the rules of sn3d.

    The merge of Ye.txt ignored the count of its first line, thus a file that lost its last lines gave the old value
    of the column to the cells of those lines. sn3d stops for such a file, and it reads no value after the count.
    The writer of version 2 wrote a NaN mass fraction as NaN, which sn3d stops for.
    """
    dfmodel = pl.DataFrame({"inputcellid": [1, 2], "rho": [1e-12, 1e-12], "Ye": [0.3, 0.3]})
    yefile = tmp_path / "Ye.txt"
    yefile.write_text("3\n1 0.4\n2 0.4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ends after 2 of its 3 cell lines"):
        at.inputmodel.core.with_ye_of_yefile(dfmodel, yefile)
    yefile.write_text("1\n1 0.4\n2 0.45\n", encoding="utf-8")
    assert at.inputmodel.core.with_ye_of_yefile(dfmodel, yefile)["Ye"].to_list() == pytest.approx([0.4, 0.3])
    # a conversion to version 2 gives these values to the column Ye
    for invalidye in ("nan", "inf", "1.5", "-0.1"):
        yefile.write_text(f"1\n1 {invalidye}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Each electron fraction must be a finite number from 0 to 1"):
            at.inputmodel.core.with_ye_of_yefile(dfmodel, yefile)

    at.inputmodel.save_modeldata(
        pl.DataFrame({"inputcellid": [0, 1], "rho": [1e-12, 1e-12], "X_Ni56": [0.5, float("nan")]}),
        outpath=tmp_path,
        modelmeta={
            "coordinates": "spherical2d",
            "t_model_init_days": 1.0,
            "vel_r_edges_kmps": [0.0, 1000.0, 2000.0],
            "costheta_edges": [-1.0, 1.0],
        },
        deletecellidfiles=True,
    )
    dfwritten = at.inputmodel.scan_modeldata(tmp_path)[0].collect()
    assert dfwritten["X_Ni56"].to_list() == [0.5, 0.0]

    # the column Ye of a version 2 file holds an electron fraction from 0 to 1, as Ye.txt does
    yemeta = {
        "coordinates": "spherical2d",
        "t_model_init_days": 1.0,
        "vel_r_edges_kmps": [0.0, 1000.0, 2000.0],
        "costheta_edges": [-1.0, 1.0],
    }
    yefolder = tmp_path / "ye"
    yelines = [
        "format_version 2",
        "coordinates spherical2d",
        "t_model_init_days 1.0",
        "vel_r_edges_kmps 0 1000 2000",
        "costheta_edges -1 1",
        "columns inputcellid rho Ye",
        "0 1e-12 0.4",
    ]
    yefolder.mkdir()
    for invalidye in (float("nan"), float("inf"), 1.5, -0.1):
        with pytest.raises(ValueError, match="Each value of the column Ye must be a finite number from 0 to 1"):
            at.inputmodel.save_modeldata(
                pl.DataFrame({"inputcellid": [0, 1], "rho": [1e-12, 1e-12], "Ye": [0.4, invalidye]}),
                outpath=yefolder,
                modelmeta=dict(yemeta),
            )
        (yefolder / "model.txt").write_text("\n".join([*yelines, f"1 1e-12 {invalidye}"]) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Each value of the column Ye must be a finite number from 0 to 1"):
            at.inputmodel.scan_modeldata(yefolder)
    # a null Ye is not known, and the writer gave it as 0.0
    with pytest.raises(ValueError, match="Each value of the column Ye must be a finite number from 0 to 1"):
        at.inputmodel.save_modeldata(
            pl.DataFrame({
                "inputcellid": [0, 1],
                "rho": [1e-12, 1e-12],
                "Ye": pl.Series([0.4, None], dtype=pl.Float64),
            }),
            outpath=yefolder,
            modelmeta=dict(yemeta),
        )
    # .all() takes no account of a null, and the writer gave a null cell id as 0.0
    with pytest.raises(ValueError, match="the cell ids are 0 to 1"):
        at.inputmodel.core.get_version2_headerlines(pl.Series([None, 1], dtype=pl.Int64), dict(yemeta))
    # a comparison of two series of different lengths raised ShapeError, and not this message
    with pytest.raises(ValueError, match="but the model has 3 cells"):
        at.inputmodel.core.get_version2_headerlines(pl.Series([0, 1, 2], dtype=pl.Int64), dict(yemeta))
    # sn3d checks the range of Ye in a cell with density only, thus an empty cell can have Ye = -1
    (yefolder / "model.txt").write_text("\n".join([*yelines, "1 0 -1.0"]) + "\n", encoding="utf-8")
    assert at.inputmodel.scan_modeldata(yefolder)[0].collect()["Ye"].to_list() == pytest.approx([0.4, -1.0])


def test_gridcontributions_are_beside_model_txt_or_in_the_model_folder(tmp_path: Path) -> None:
    """gridcontributions.txt is beside the model.txt that the reader opens, or in the model folder.

    The search took only the folder of model.txt, thus a model with data/model.txt lost the contributions of its model
    folder, and comparetogsinetwork and the reduction found no file.
    """
    modelfolder = tmp_path / "model"
    (modelfolder / "data").mkdir(parents=True)
    shutil.copy2(at.get_path("testdata") / "test-classicmode_1d" / "model.txt", modelfolder / "data" / "model.txt")
    (modelfolder / "gridcontributions.txt").write_text("particleid cellindex frac_of_cellmass\n1 1 1.0\n")
    assert at.inputmodel.get_gridcontributions_folder(modelfolder) == modelfolder
    (modelfolder / "data" / "gridcontributions.txt").write_text("particleid cellindex frac_of_cellmass\n1 1 1.0\n")
    assert at.inputmodel.get_gridcontributions_folder(modelfolder) == modelfolder / "data"


@pytest.mark.parametrize("inputfolder", ["artis/data", "data"])
def test_model_readers_follow_the_search_of_sn3d(tmp_path: Path, inputfolder: str) -> None:
    """Check that both readers select the same model as sn3d when a backup folder comes first."""
    (tmp_path / inputfolder).mkdir(parents=True)
    modelfile = tmp_path / inputfolder / "model.txt"
    modelfile.write_text("2\n1.0\n1 1000 -10 0 0 0 0 0\n2 2000 -10 0 0 0 0 0\n", encoding="utf-8")
    if inputfolder == "data":
        (tmp_path / "backup").mkdir()
        (tmp_path / "backup" / "model.txt").write_text("1\n1.0\n1 1000 -10 0 0 0 0 0\n", encoding="utf-8")
    assert at.inputmodel.get_model_file_path(tmp_path) == modelfile
    assert at.inputmodel.scan_modeldata(tmp_path)[1]["npts_model"] == 2
    assert at.misc.get_npts_model(tmp_path) == 2


def test_abundances_and_old_ye_files_follow_the_search_of_sn3d(tmp_path: Path) -> None:
    """sn3d searches the model folder, data/, and artis/data/ for each input file, also for a model.txt in data/.

    The search for abundances.txt took only the folder of model.txt, thus a conversion of data/model.txt stopped.
    The check for the Ye.txt of an earlier model took only the output folder, and sn3d then read a data/Ye.txt.
    """
    from artistools.inputmodel.core import find_abundance_file
    from artistools.inputmodel.core import require_no_ye_file_of_earlier_model

    modelfolder = tmp_path / "model"
    (modelfolder / "data").mkdir(parents=True)
    (modelfolder / "input.txt").write_text("", encoding="utf-8")
    (modelfolder / "abundances.txt").write_text("1 1.0\n", encoding="utf-8")
    assert find_abundance_file(modelfolder / "data") == modelfolder / "abundances.txt"

    (modelfolder / "data" / "Ye.txt").write_text("1\n1 0.3\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        require_no_ye_file_of_earlier_model(modelfolder, tmp_path / "source")


def write_3d_model_with_ye_file(modelfolder: Path, columnye: float | None) -> None:
    """Write a 4^3 model of format version 1 with a Ye.txt, and with the column Ye if columnye is a value.

    Ye.txt holds 0.4 for the cells 43 and 54, and 0.2 for each other cell. Cell 43 is on the positive x axis and in
    the layer above z = 0. The cone around the positive z axis holds the cells 54, 55, 58, and 59. Cell 54 has three
    times the mass of each other cell.
    """
    lzdfmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1.0e9, t_model_init_days=1.0)
    dfmodel = lzdfmodel.collect().with_columns(
        rho=pl.when(pl.col("inputcellid") == 54).then(3.0e-10).otherwise(1.0e-10),
        X_Fegroup=pl.lit(1.0),
        X_Ni56=pl.lit(1.0),
    )
    if columnye is not None:
        dfmodel = dfmodel.with_columns(Ye=pl.lit(columnye))
    at.inputmodel.save_modeldata(
        dfmodel,
        outpath=modelfolder,
        modelmeta=modelmeta,
        dfelabundances=pl.DataFrame({"inputcellid": dfmodel["inputcellid"], "X_Ni": 1.0}),
    )
    yelines = [f"{cellid} {0.4 if cellid in {43, 54} else 0.2}" for cellid in range(1, 65)]
    (modelfolder / "Ye.txt").write_text("\n".join(["64", *yelines]) + "\n", encoding="utf-8")


@pytest.mark.parametrize("columnye", [None, 0.3])
def test_slices_and_composition_plot_take_ye_file_only_for_a_model_with_no_column_ye(
    tmp_path: Path, columnye: float | None
) -> None:
    """The axis slice, the cone, and the composition plot take the column Ye, or Ye.txt for a model with no column.

    Ye.txt is obsolete, thus the column Ye of model.txt gives the electron fractions and Ye.txt is then ignored. The
    two slices read only the column, thus a model with Ye.txt alone gave a slice with no column Ye.
    """
    from artistools.inputmodel.core import with_ye_of_column_or_yefile
    from artistools.inputmodel.make1dslicefrom3d import slice_3dmodel

    modelfolder = tmp_path / "model"
    write_3d_model_with_ye_file(modelfolder, columnye)
    # Ye.txt gives 0.4 for the cells 43 and 54, and the column gives one value for each cell
    ye43, ye54, yeother = (0.4, 0.4, 0.2) if columnye is None else (columnye, columnye, columnye)

    slice_3dmodel(modelfolder, tmp_path / "axisslice", "x")
    dfaxisslice = at.inputmodel.scan_modeldata(tmp_path / "axisslice", printwarningsonly=True)[0].collect()
    # the slice holds the cells 43 and 44
    assert dfaxisslice["Ye"].to_list() == pytest.approx([ye43, yeother], rel=1e-6)

    at.inputmodel.slice1dfromconein3dmodel.main(
        argsraw=[], modelpath=[modelfolder], outputpath=tmp_path / "cone", axis="+z", nshells=1, coneangle=60
    )
    dfcone = at.inputmodel.scan_modeldata(tmp_path / "cone" / "model_1d.txt", printwarningsonly=True)[0].collect()
    massweightedye = np.average([ye54, yeother, yeother, yeother], weights=[3.0, 1.0, 1.0, 1.0])
    assert dfcone["Ye"].to_list() == pytest.approx([massweightedye], rel=1e-6)
    # the log file of the cone gives the source of the electron fractions
    conelog = (tmp_path / "cone" / "make1dmodellog.txt").read_text(encoding="utf-8")
    assert ("gets the 64 electron fractions of Ye.txt" if columnye is None else "ignores") in conelog

    with mock.patch.object(mplax.Axes, "imshow", side_effect=mplax.Axes.imshow, autospec=True) as mockimshow:
        at.inputmodel.plotinitialcomposition.main(argsraw=["Ye", str(modelfolder), "-o", str(tmp_path)])
    # the default image is the layer above z = 0, which holds the cells 33 to 48
    expectedlayer = [ye43 if cellid == 43 else yeother for cellid in range(33, 49)]
    assert np.asarray(mockimshow.call_args.args[1]).ravel().tolist() == pytest.approx(expectedlayer, rel=1e-6)

    # the search of a model file of a remote model starts a server, thus the function keeps the column of such a model
    lzremotemodel = pl.LazyFrame({"inputcellid": [1], "rho": [1.0e-10], "Ye": [0.2]})
    dfremotemodel = with_ye_of_column_or_yefile(lzremotemodel, Path("somehost:/model"), {"formatversion": 1}).collect()
    assert dfremotemodel["Ye"].to_list() == pytest.approx([0.2], rel=1e-6)


def test_ye_file_search_takes_an_xz_copy_only_in_a_compressed_model_folder(tmp_path: Path) -> None:
    """The search takes Ye.txt.xz only where sn3d reads no model.txt, and a file that sn3d reads comes first.

    A user can compress a model folder with xz after the run. The readers take model.txt.xz and abundances.txt.xz of
    such a folder, but the search for Ye.txt took only the plain file and the zstd copy. Thus the slices and the
    plots ignored the Ye.txt.xz of a model with no column Ye, with no message.
    """
    import lzma

    from artistools.inputmodel.core import find_ye_file
    from artistools.inputmodel.core import with_ye_of_column_or_yefile

    archivefolder = tmp_path / "archive"
    write_3d_model_with_ye_file(archivefolder, columnye=None)
    for textfilename in ("model.txt", "abundances.txt", "Ye.txt"):
        textfilepath = at.firstexisting(textfilename, folder=archivefolder, tryzipped=True)
        xzfilepath = archivefolder / f"{textfilename}.xz"
        with at.zopen(textfilepath) as ftext, lzma.open(xzfilepath, "wt", encoding="utf-8") as fxz:
            fxz.write(ftext.read())
        textfilepath.unlink()

    lzdfmodel, modelmeta = at.inputmodel.scan_modeldata(archivefolder, printwarningsonly=True)
    dfmodel = with_ye_of_column_or_yefile(lzdfmodel, archivefolder, modelmeta).collect()
    dfaxiscells = dfmodel.filter(pl.col("inputcellid").is_in([43, 44])).sort("inputcellid")
    assert dfaxiscells["Ye"].to_list() == pytest.approx([0.4, 0.2], rel=1e-6)

    # sn3d reads model.txt.zst and no Ye.txt.xz, thus the copy is not a file of that model
    sn3dfolder = tmp_path / "sn3d"
    write_3d_model_with_ye_file(sn3dfolder, columnye=None)
    (sn3dfolder / "Ye.txt").unlink()
    shutil.copy(archivefolder / "Ye.txt.xz", sn3dfolder)
    assert find_ye_file(sn3dfolder) is None

    (archivefolder / "Ye.txt").write_text("1\n43 0.9\n", encoding="utf-8")
    yefilepath = find_ye_file(archivefolder)
    assert yefilepath is not None
    assert yefilepath.name == "Ye.txt"


def test_axis_slice_stops_for_the_ye_file_of_an_earlier_model_in_the_output_folder(tmp_path: Path) -> None:
    """The axis slice stops for the Ye.txt of an earlier model, and it deletes such a gridcontributions.txt.

    sn3d reads Ye.txt after model.txt. Thus the Ye.txt of an earlier model replaced the electron fractions of the new
    slice. The cell ids of such a gridcontributions.txt are of the earlier model.
    """
    from artistools.inputmodel.make1dslicefrom3d import slice_3dmodel

    modelfolder = tmp_path / "model"
    write_3d_model_with_ye_file(modelfolder, columnye=0.3)
    slicefolder = tmp_path / "axisslice"
    slicefolder.mkdir()
    (slicefolder / "gridcontributions.txt").write_text(
        "particleid cellindex frac_of_cellmass\n7 60 1.0\n", encoding="utf-8"
    )

    slice_3dmodel(modelfolder, slicefolder, "x", force=True)
    assert not list(slicefolder.glob("gridcontributions.txt*"))

    (slicefolder / "Ye.txt").write_text("2\n1 0.9\n2 0.9\n", encoding="utf-8")
    slicemodelpath = at.firstexisting("model.txt", folder=slicefolder, tryzipped=True)
    slicemodeltime_ns = slicemodelpath.stat().st_mtime_ns
    with pytest.raises(SystemExit):
        slice_3dmodel(modelfolder, slicefolder, "x", force=True)
    assert slicemodelpath.stat().st_mtime_ns == slicemodeltime_ns


@pytest.mark.parametrize("columnye", [None, 0.3])
def test_3d_composition_plot_takes_ye_file_only_for_a_model_with_no_column_ye(
    tmp_path: Path, columnye: float | None
) -> None:
    """The 3D plot takes the column Ye, or the values of Ye.txt for a model with no column Ye."""
    pytest.importorskip("pyvista")
    from artistools.inputmodel.plotinitialcomposition import get_3d_tables

    modelfolder = tmp_path / "model"
    write_3d_model_with_ye_file(modelfolder, columnye)

    with (
        mock.patch("pyvista.Plotter"),
        mock.patch.object(
            at.inputmodel.plotinitialcomposition, "get_3d_tables", side_effect=get_3d_tables, autospec=True
        ) as mocktables,
    ):
        at.inputmodel.plotinitialcomposition.main(argsraw=["Ye", str(modelfolder), "--plot3d", "--print-data"])
    # the axes of the values are x, y, and z, and the cell ids change x first
    fileye = np.array([0.4 if cellid in {43, 54} else 0.2 for cellid in range(1, 65)])
    expectedcells = fileye if columnye is None else np.full(64, columnye)
    assert np.allclose(mocktables.call_args.args[1], expectedcells.reshape((4, 4, 4), order="F"), rtol=1e-6, atol=0.0)

    # a model with no column Ye and no Ye.txt gave a polars error for the absent column
    with pytest.raises(ValueError, match=r"no column Ye.*no Ye\.txt"):
        at.inputmodel.plotinitialcomposition.main(argsraw=["Ye", str(modelpath_3d), "--plot3d"])


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"t_model_init_days": 0.0}, "t_model_init_days must be one finite value above 0"),
        ({"t_model_init_days": float("nan")}, "t_model_init_days must be one finite value above 0"),
        ({"rho": [1e-12, float("nan")]}, "The number of cells with an invalid density is 1"),
        ({"rho": [1e-12, -1e-12]}, "The number of cells with an invalid density is 1"),
        ({"rho": [1e-12, float("inf")]}, "The number of cells with an invalid density is 1"),
        ({"X_Ni56": [0.5, float("inf")]}, "the columns X_Ni56 hold a value that is not finite"),
        # sn3d stops for this sum, and the writer with no element abundances did not check it
        ({"X_Ni56": [0.6, 0.0], "X_Fe52": [0.6, 0.0]}, r"sum to more than 1\.001, up to 1\.2 in the cell with"),
        # sn3d stops for a value of -1e-6 or less, and the writer wrote it
        ({"X_Ni56": [0.5, -0.1]}, r"the columns X_Ni56 hold a mass fraction of -1e-06 or less"),
        # the cast to an integer gave the ids 0 and 1, which the check of the ids accepted
        ({"inputcellid": [0.5, 1.5]}, "Each inputcellid must be a whole number"),
        # sn3d stops for a nuclide mass fraction above 1, for a q that is not finite, and for a negative q
        ({"X_Ni56": [1.0005, 0.0]}, "the columns X_Ni56 hold a mass fraction above 1"),
        ({"q": [1e10, float("nan")]}, "the columns q hold a value that is not finite"),
        ({"q": [1e10, -5.0]}, "a cell with density has a negative q"),
        # .any() took no account of a null, and the writer gave the null as 0.0
        ({"q": [1e10, None]}, "the columns q hold a value that is not finite"),
    ],
)
def test_version_2_writer_stops_for_a_value_that_the_reader_rejects(
    change: dict[str, t.Any], match: str, tmp_path: Path
) -> None:
    """The writer of version 2 wrote a model time that its reader rejects, and it lost a NaN or negative density.

    A cell with such a density got no line, thus the reader gave it rho = 0. The writer now stops before it writes.
    """
    modelmeta = {
        "coordinates": "spherical2d",
        "t_model_init_days": 1.0,
        "vel_r_edges_kmps": [0.0, 1000.0, 2000.0],
        "costheta_edges": [-1.0, 1.0],
    }
    dfmodel = pl.DataFrame({"inputcellid": [0, 1], "rho": [1e-12, 1e-12]})
    if "t_model_init_days" not in change:
        dfmodel = dfmodel.with_columns(itertools.starmap(pl.Series, change.items()))
    else:
        modelmeta |= change
    with pytest.raises(ValueError, match=match):
        at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path, modelmeta=modelmeta)
    assert not list(tmp_path.glob("model.txt*"))


def test_version_2_writer_gives_zeros_to_the_kept_line_of_a_model_with_no_density(tmp_path: Path) -> None:
    """A model with no density keeps its first cell line, and the checks of the writer apply to cells with density.

    The writer gave that line its tracercount of -1 and its q of NaN, and the reader then refused the file.
    """
    at.inputmodel.save_modeldata(
        pl.DataFrame({"inputcellid": [0, 1], "rho": [0.0, 0.0], "tracercount": [-1, 2], "q": [float("nan"), 1.0]}),
        outpath=tmp_path,
        modelmeta={
            "coordinates": "spherical2d",
            "t_model_init_days": 1.0,
            "vel_r_edges_kmps": [0.0, 1000.0, 2000.0],
            "costheta_edges": [-1.0, 1.0],
        },
    )
    dfread = at.inputmodel.scan_modeldata(tmp_path, printwarningsonly=True)[0].collect()
    assert dfread.select("tracercount", "q").row(0) == (0, 0.0)


def test_version_2_file_with_a_different_name_keeps_the_files_of_model_txt(tmp_path: Path) -> None:
    """A version 2 file with a different name keeps abundances.txt, Ye.txt, and opacity.txt beside model.txt.

    sn3d reads these files beside model.txt. The writer of model_v2.txt deleted them, thus the model.txt of version 1
    in the same folder had no abundances.txt.
    """
    oldfiles = dict.fromkeys(("abundances.txt", "Ye.txt", "opacity.txt"), "1\n1 0.5\n")
    for name, text in oldfiles.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    dfmodel, modelmeta = get_random_spherical_model("spherical2d")
    at.inputmodel.save_modeldata(dfmodel, outpath=tmp_path / "model_v2.txt", modelmeta=modelmeta)

    assert (tmp_path / "model_v2.txt.zst").is_file()
    assert {name: (tmp_path / name).read_text(encoding="utf-8") for name in oldfiles} == oldfiles


def test_reduction_and_downscale_take_the_elements_of_the_selected_model_file(tmp_path: Path) -> None:
    """A reduction and a downscale of a selected model file take its elements, also beside a different model.txt.

    The reader of the element mass fractions opened the model.txt of the folder again, thus the output got the
    elements of a different model.
    """
    version2folder = tmp_path / "version2"
    at.inputmodel.makeartismodel.main(
        argsraw=[],
        modelpath=[at.get_path("testdata") / "test-classicmode_3d"],
        format_version=2,
        outputfile=version2folder,
    )
    lzselected, metaselected = at.inputmodel.scan_modeldata(version2folder, get_elemabundances=True)
    selectedmodel = at.inputmodel.add_derived_cols_to_modeldata(lzselected, metaselected).collect()
    hydrogenmass = float((selectedmodel["X_H"] * selectedmodel["mass_g"]).sum())
    assert hydrogenmass > 0.0

    # the folder holds the selected model as model_alt.txt.zst and a model.txt with half of its hydrogen
    altfolder = tmp_path / "alt"
    otherfolder = tmp_path / "other"
    altfolder.mkdir()
    (version2folder / "model.txt.zst").rename(altfolder / "model_alt.txt.zst")
    dfother = at.inputmodel.scan_modeldata(altfolder / "model_alt.txt.zst")[0].drop("modelgridindex").collect()
    at.inputmodel.save_modeldata(
        dfother.with_columns(pl.col("X_H_otherstable") * 0.5), outpath=otherfolder, modelmeta=dict(metaselected)
    )
    with at.zopen(otherfolder / "model.txt.zst") as fmodel:
        (altfolder / "model.txt").write_text(fmodel.read(), encoding="utf-8")

    def get_hydrogen_mass(modelfolder: Path) -> float:
        lzmodel, modelmeta = at.inputmodel.scan_modeldata(modelfolder, get_elemabundances=True)
        dfmodel = at.inputmodel.add_derived_cols_to_modeldata(lzmodel, modelmeta).collect()
        return float((dfmodel["X_H"] * dfmodel["mass_g"]).sum())

    reducedfolder = tmp_path / "reduced"
    at.inputmodel.makeartismodel.main(
        argsraw=[],
        modelpath=[altfolder / "model_alt.txt.zst"],
        dimensionreduce=1,
        format_version=2,
        outputfile=reducedfolder,
    )
    assert math.isclose(get_hydrogen_mass(next(reducedfolder.iterdir())), hydrogenmass, rel_tol=1e-5)

    smallfolder = tmp_path / "small"
    at.inputmodel.makeartismodel.main(
        argsraw=[],
        modelpath=[altfolder / "model_alt.txt.zst"],
        downscale3dgrid=True,
        outputgridsize=5,
        format_version=2,
        outputfile=smallfolder,
    )
    assert math.isclose(get_hydrogen_mass(smallfolder), hydrogenmass, rel_tol=1e-5)
    # the model reader also takes the elements of the selected file
    assert math.isclose(get_hydrogen_mass(altfolder / "model_alt.txt.zst"), hydrogenmass, rel_tol=1e-6)

    # a conversion in the folder writes model.txt, thus it replaced the model.txt of the folder with the selected file
    modeltextbefore = (altfolder / "model.txt").read_bytes()
    with pytest.raises(SystemExit):
        at.inputmodel.makeartismodel.main(
            argsraw=[], modelpath=[altfolder / "model_alt.txt.zst"], format_version=1, force=True
        )
    assert (altfolder / "model.txt").read_bytes() == modeltextbefore

    # sn3d reads the abundances.txt beside model.txt, and a file in a subfolder is of a different model
    version1folder = tmp_path / "version1"
    (version1folder / "sub").mkdir(parents=True)
    for sourcefile in (at.get_path("testdata") / "test-classicmode_3d").glob("model.txt*"):
        shutil.copy(sourcefile, version1folder)
    for sourcefile in (at.get_path("testdata") / "test-classicmode_3d").glob("abundances.txt*"):
        shutil.copy(sourcefile, version1folder / "sub")
    with pytest.raises(FileNotFoundError):
        at.inputmodel.scan_initelemabundances(version1folder).collect()


def test_reduction_and_downscale_write_the_format_version_of_the_prompt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reduction and a downscale write the format version that the (y/n) prompt took, and version 2 takes Ye.txt.

    A downscale with --format-version wrote the version of the source model, thus it deleted a Ye.txt that the
    prompt did not name. A reduction to version 2 ignored the Ye.txt of the source model, which sn3d uses.
    """
    sourcefolder = tmp_path / "source"
    shutil.copytree(at.get_path("testdata") / "test-classicmode_3d", sourcefolder)
    dfsource = at.inputmodel.scan_modeldata(sourcefolder)[0].collect()
    (sourcefolder / "Ye.txt").write_text(
        f"{dfsource.height}\n" + "".join(f"{cellid} 0.49\n" for cellid in dfsource["inputcellid"]), encoding="utf-8"
    )
    # The output folder of the reduction is a subfolder of the source folder, and it holds the particle contributions
    # of an earlier model. The source model has none, thus the reduced model gets none
    reducedfolder = sourcefolder / f"{sourcefolder.name}_dimreduce_1d"
    reducedfolder.mkdir()
    (reducedfolder / "gridcontributions.txt").write_text(
        "particleid cellindex frac_of_cellmass\n42 1 1.0\n", encoding="utf-8"
    )
    at.inputmodel.makeartismodel.main(
        argsraw=[], modelpath=[sourcefolder], dimensionreduce=1, format_version=2, outputfile=sourcefolder, force=True
    )
    dfreduced = at.inputmodel.scan_modeldata(reducedfolder)[0].collect()
    assert dfreduced.filter(pl.col("rho") > 0)["Ye"].to_list() == pytest.approx([0.49] * 5, rel=1e-6)
    assert not list(reducedfolder.glob("gridcontributions.txt*"))

    version2folder = tmp_path / "version2"
    at.inputmodel.makeartismodel.main(argsraw=[], modelpath=[sourcefolder], format_version=2, outputfile=version2folder)
    downscaleargs: dict[str, t.Any] = {"argsraw": [], "downscale3dgrid": True, "outputgridsize": 5, "force": True}
    for formatversion in (1, 2):
        sourceversion = 2 if formatversion == 1 else 1
        smallfolder = tmp_path / f"small{formatversion}"
        smallfolder.mkdir()
        at.inputmodel.makeartismodel.main(
            **downscaleargs,
            modelpath=[version2folder if sourceversion == 2 else sourcefolder],
            format_version=formatversion,
            outputfile=smallfolder,
        )
        dfsmall, metasmall = at.inputmodel.scan_modeldata(smallfolder)
        assert metasmall["formatversion"] == formatversion
        # the small model of version 2 gets the values of the Ye.txt of the source model
        if formatversion == 2:
            yevalues = dfsmall.filter(pl.col("rho") > 0).collect()["Ye"].to_numpy()
            assert yevalues.size > 0
            assert np.allclose(yevalues, 0.49, rtol=1e-6, atol=0.0)

    # Ye.txt has the cells of the source model, thus a small model and a reduced model of version 1 also get its
    # values in the column Ye. The two commands lost the values of Ye.txt for version 1
    smallfromyefile = tmp_path / "smallfromyefile"
    smallfromyefile.mkdir()
    at.inputmodel.makeartismodel.main(
        **downscaleargs, modelpath=[sourcefolder], format_version=1, outputfile=smallfromyefile
    )
    reducedversion1 = tmp_path / "reducedversion1"
    at.inputmodel.makeartismodel.main(
        argsraw=[],
        modelpath=[sourcefolder],
        dimensionreduce=1,
        format_version=1,
        outputfile=reducedversion1,
        force=True,
    )
    for version1folder in (smallfromyefile, next(reducedversion1.iterdir())):
        dfversion1, metaversion1 = at.inputmodel.scan_modeldata(version1folder)
        assert metaversion1["formatversion"] == 1
        # a 1D model of version 1 has logrho and no rho, thus the filter takes the cells with an electron fraction
        yevalues = dfversion1.filter(pl.col("Ye") > 0).collect()["Ye"].to_numpy()
        assert yevalues.size > 0
        assert np.allclose(yevalues, 0.49, rtol=1e-6, atol=0.0)

    # sn3d stops for a Ye.txt beside a model.txt of version 2, thus the file is not of the model. The reduction and
    # the downscale gave its values to the new model. The model has the column Ye, thus they now ignore the file
    (version2folder / "Ye.txt").write_text("1\n0 0.9\n", encoding="utf-8")
    staleyecommands: list[dict[str, t.Any]] = [
        {"argsraw": [], "dimensionreduce": 1, "outputfile": tmp_path / "reducedfromstale", "force": True},
        {**downscaleargs, "outputfile": tmp_path / "smallfromstale"},
    ]
    capsys.readouterr()
    for commandargs in staleyecommands:
        at.inputmodel.makeartismodel.main(**commandargs, modelpath=[version2folder], format_version=2)
        assert "ignores" in capsys.readouterr().out
    for fromstalefolder in (next((tmp_path / "reducedfromstale").iterdir()), tmp_path / "smallfromstale"):
        yevalues = at.inputmodel.scan_modeldata(fromstalefolder)[0].filter(pl.col("rho") > 0).collect()["Ye"].to_numpy()
        assert yevalues.size > 0
        assert np.allclose(yevalues, 0.49, rtol=1e-6, atol=0.0)
    (version2folder / "Ye.txt").unlink()

    # a Ye.txt in the output folder of a small model of version 1 is of a different model, thus the command stops
    (tmp_path / "small1" / "Ye.txt").write_text("1\n1 0.9\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        at.inputmodel.makeartismodel.main(
            **downscaleargs, modelpath=[version2folder], format_version=1, outputfile=tmp_path / "small1"
        )


def test_downscale_remaps_the_particle_contributions_with_the_cell_masses(tmp_path: Path) -> None:
    """The downscale gives each coarse cell the particle contributions of its fine cells.

    The weight of each fine cell is its mass. The downscale wrote no gridcontributions.txt. A new output folder thus
    had no gridcontributions.txt, and an output folder of an earlier model kept the file of that model.
    """
    lzdfmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1.0e9, t_model_init_days=1.0)
    # the fine cells 1 and 2 are the only cells with mass in the coarse cell of the corner. Cell 2 has three times the
    # mass of cell 1. Cell 9 is two cells along y from cell 1, and cell 33 is two cells along z
    finecelldensities = {1: 1.0e-10, 2: 3.0e-10, 9: 1.0e-10, 33: 1.0e-10}
    dfmodel = lzdfmodel.collect().with_columns(
        rho=pl.col("inputcellid").replace_strict(finecelldensities, default=0.0, return_dtype=pl.Float64),
        X_Fegroup=pl.lit(1.0),
        X_Ni56=pl.lit(1.0),
    )
    sourcefolder = tmp_path / "source"
    at.inputmodel.save_modeldata(
        dfmodel,
        outpath=sourcefolder,
        modelmeta=modelmeta,
        dfelabundances=pl.DataFrame({"inputcellid": dfmodel["inputcellid"], "X_Ni": 1.0}),
    )
    contributionspath = sourcefolder / "gridcontributions.txt"
    contributionstext = "particleid cellindex frac_of_cellmass\n7 1 1.0\n8 2 1.0\n9 9 1.0\n10 33 1.0\n"
    contributionspath.write_text(contributionstext, encoding="utf-8")

    downscaleargs: dict[str, t.Any] = {"argsraw": [], "downscale3dgrid": True, "outputgridsize": 2, "force": True}
    # the coarse cells along x, y, and z from the corner have the indices 1, 2, and 4 after the first cell id
    for formatversion, firstcellid in ((1, 1), (2, 0)):
        smallfolder = tmp_path / f"small{formatversion}"
        at.inputmodel.makeartismodel.main(
            **downscaleargs, modelpath=[sourcefolder], format_version=formatversion, outputfile=smallfolder
        )
        dfcontribs = at.inputmodel.rprocess_from_trajectory.get_gridparticlecontributions(smallfolder)
        assert dfcontribs["particleid"].to_list() == [7, 8, 9, 10]
        assert dfcontribs["cellindex"].to_list() == [firstcellid, firstcellid, firstcellid + 2, firstcellid + 4]
        assert dfcontribs["frac_of_cellmass"].to_list() == pytest.approx([0.25, 0.75, 1.0, 1.0], rel=1e-6)

    # a cellindex that model.txt does not hold shows a file of a different model, and the remap dropped its row
    contributionspath.write_text(f"{contributionstext}11 65 1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"the cellindex of 1 of its rows is not a cell id of model\.txt, e\.g\. 65"):
        at.inputmodel.makeartismodel.main(**downscaleargs, modelpath=[sourcefolder], outputfile=tmp_path / "small3")
    assert not list((tmp_path / "small3").iterdir())

    # a count of 3 cells does not divide the 4 cells of the model, and -2 passed the earlier check
    for outputgridsize in (3, -2):
        gridsizeargs: dict[str, t.Any] = downscaleargs | {"outputgridsize": outputgridsize}
        with pytest.raises(ValueError, match="must divide the 4 cells"):
            at.inputmodel.makeartismodel.main(**gridsizeargs, modelpath=[sourcefolder], outputfile=tmp_path / "small3")

    # the gridcontributions.txt of the earlier model does not agree with the cells of a model from a source with none
    contributionspath.unlink()
    at.inputmodel.makeartismodel.main(**downscaleargs, modelpath=[sourcefolder], outputfile=tmp_path / "small1")
    assert not list((tmp_path / "small1").glob("gridcontributions.txt*"))


@pytest.mark.parametrize(("formatversion", "flag"), [(1, "--downscale2dgrid"), (2, "--downscale-2d-grid")])
def test_downscale_2d_conserves_mass_and_particle_contributions(tmp_path: Path, formatversion: int, flag: str) -> None:
    source = tmp_path / "source"
    source.mkdir()
    write_2d_model(source, ncoordgridrcyl=4, ncoordgridz=8, vmax_cmps=1.0e9, t_model_days=1.0)
    lzmodel, modelmeta = at.inputmodel.scan_modeldata(source)
    dfmodel = lzmodel.collect().with_columns(
        X_Ni56=pl.when((pl.col("inputcellid") - 1) % 4 % 2 == 0).then(0.1).otherwise(0.4),
        X_Co56=pl.lit(0.0),
        X_Fe52=pl.lit(0.0),
        X_Cr48=pl.lit(0.0),
        Ye=pl.when((pl.col("inputcellid") - 1) % 4 % 2 == 0).then(0.2).otherwise(0.6),
        q=pl.when((pl.col("inputcellid") - 1) % 4 % 2 == 0).then(1.0).otherwise(3.0),
        tracercount=pl.lit(1),
    )
    at.inputmodel.save_modeldata(
        dfmodel,
        outpath=source,
        modelmeta=modelmeta,
        dfelabundances=pl.DataFrame({"inputcellid": dfmodel["inputcellid"], "X_Ni": 1.0}),
    )
    (source / "gridcontributions.txt").write_text(
        "particleid cellindex frac_of_cellmass\n7 1 1.0\n8 2 1.0\n9 5 1.0\n10 6 1.0\n", encoding="utf-8"
    )
    output = tmp_path / "small"
    at.inputmodel.makeartismodel.main(
        argsraw=[
            "--modelpath",
            str(source),
            flag,
            "--outputgridsize",
            "4",
            "--format-version",
            str(formatversion),
            "-o",
            str(output),
        ]
    )
    lzsmall, metasmall = at.inputmodel.scan_modeldata(output)
    dfsmall = lzsmall.collect()
    assert (metasmall["ncoordgridrcyl"], metasmall["ncoordgridz"]) == (2, 4)
    assert metasmall["formatversion"] == formatversion
    assert dfsmall["X_Ni56"][0] == pytest.approx(0.325, rel=1e-5)
    assert dfsmall["Ye"][0] == pytest.approx(0.5, rel=1e-5)
    assert dfsmall["q"][0] == pytest.approx(2.5, rel=1e-5)
    assert dfsmall["tracercount"][0] == 4
    sourcemass = total_mass_g(dfmodel, modelmeta)
    smallmass = total_mass_g(dfsmall, metasmall)
    assert smallmass == pytest.approx(sourcemass, rel=1e-5)
    contributions = at.inputmodel.rprocess_from_trajectory.get_gridparticlecontributions(output)
    assert contributions["cellindex"].to_list() == [0 if formatversion == 2 else 1] * 4
    assert contributions["frac_of_cellmass"].to_list() == pytest.approx([0.125, 0.375, 0.125, 0.375], rel=1e-6)


def test_downscale_2d_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as help_exit:
        at.inputmodel.makeartismodel.main(argsraw=["--help"])
    assert help_exit.value.code == 0
    helptext = capsys.readouterr().out
    assert "--downscale-2d-grid" in helptext
    assert "--downscale2dgrid" not in helptext


@pytest.mark.parametrize("flag", ["--downscale3dgrid", "--downscale-2d-grid", "--makeenergyinputfiles"])
def test_makeartismodel_stops_for_more_model_paths_than_the_action_reads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    """A downscale and --makeenergyinputfiles read one model path, thus a second one gives an error (R7 of #862)."""
    modelfolders = [tmp_path / "first", tmp_path / "second"]
    output = tmp_path / "output"
    with pytest.raises(SystemExit) as error_exit:
        at.inputmodel.makeartismodel.main(
            argsraw=[flag, "-outputgridsize", "2", "-o", str(output), *(str(folder) for folder in modelfolders)]
        )
    assert error_exit.value.code == 1
    assert f"Give one model path with {flag}" in capsys.readouterr().err
    assert not list(output.glob("*"))


def test_makemodelfromgriddata_without_output_folder_stops_for_more_model_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without -o, the first model path was the output folder, and the command ignored the other paths (R7 of #862)."""
    with pytest.raises(SystemExit) as error_exit:
        at.inputmodel.makeartismodel.main(
            argsraw=["--makemodelfromgriddata", str(tmp_path / "first"), str(tmp_path / "second")]
        )
    assert error_exit.value.code == 1
    assert "thus it needs one model path" in capsys.readouterr().err


@pytest.mark.parametrize("downscaleflag", ["--downscale3dgrid", "--downscale-2d-grid"])
@pytest.mark.parametrize(
    ("otheraction", "otherflag"),
    [
        (["-dimensionreduce", "1"], "--dimensionreduce"),
        (["--makeenergyinputfiles"], "--makeenergyinputfiles"),
        (["--makemodelfromgriddata"], "--makemodelfromgriddata"),
    ],
)
def test_downscale_stops_for_a_second_action(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], downscaleflag: str, otheraction: list[str], otherflag: str
) -> None:
    """A downscale was the only action that ran, thus the command ignored each other action (R7 of #862)."""
    modelfolder = tmp_path
    with pytest.raises(SystemExit) as error_exit:
        at.inputmodel.makeartismodel.main(
            argsraw=[downscaleflag, *otheraction, "-outputgridsize", "2", "--modelpath", str(modelfolder)]
        )
    assert error_exit.value.code == 1
    assert f"Give {downscaleflag} without {otherflag}" in capsys.readouterr().err
    assert not [path for path in modelfolder.iterdir() if path.is_dir()]


def test_downscale_3d_of_a_model_file_writes_into_the_model_folder(tmp_path: Path) -> None:
    """A model path that names model.txt gave the output folder model.txt/downscale_2^3, which cannot exist."""
    modelfolder = tmp_path / "source"
    lzmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1.0e9, t_model_init_days=1.0)
    dfmodel = lzmodel.collect().with_columns(rho=pl.lit(1.0e-10))
    at.inputmodel.save_modeldata(
        dfmodel, outpath=modelfolder, modelmeta=modelmeta, dfelabundances=dfmodel.select("inputcellid", X_H=pl.lit(1.0))
    )
    at.inputmodel.makeartismodel.main(
        argsraw=[str(modelfolder / "model.txt"), "--downscale3dgrid", "-outputgridsize", "2"]
    )
    assert at.inputmodel.scan_modeldata(modelfolder / "downscale_2^3")[1]["ncoordgridx"] == 2


def test_downscale_3d_ignores_a_null_in_an_empty_cell(tmp_path: Path) -> None:
    lzmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1e9, t_model_init_days=1.0)
    lzmodel = lzmodel.with_columns(rho=pl.when(pl.col("inputcellid") == 1).then(0.0).otherwise(1e-10))
    at.inputmodel.save_modeldata(lzmodel, outpath=tmp_path, modelmeta=modelmeta)
    rows = "1 NaN 0\n" + "".join(f"{i} 1 0\n" for i in range(2, 65))
    (tmp_path / "abundances.txt").write_text(rows, encoding="utf-8")
    output = at.inputmodel.downscale3dgrid.make_downscaled_3d_grid(tmp_path, outputgridsize=2)
    abundances = at.inputmodel.scan_initelemabundances(output).collect()
    assert abundances["X_H"].to_list() == pytest.approx([1.0] * 8)


@pytest.fixture
def nickel_model(tmp_path: Path) -> Path:
    """Give equal masses to the cells with small positive and small negative nickel fractions."""
    lzmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1e9, t_model_init_days=1.0)
    lzmodel = lzmodel.with_columns(
        rho=pl.lit(1e-10),
        inputcellid=pl.col("inputcellid") - 1,
        X_Ni56=pl.when(pl.col("inputcellid") % 2 == 1).then(1e-7).otherwise(-5e-7),
    )
    at.inputmodel.save_modeldata(lzmodel, outpath=tmp_path, modelmeta=modelmeta | {"formatversion": 2})
    return tmp_path


@pytest.mark.parametrize("downscale", [False, True])
def test_merge_of_3d_cells_keeps_the_positive_nickel_fractions(nickel_model: Path, downscale: bool) -> None:
    """Check that the merge treats small negative mass fractions as zero in format version 2."""
    if downscale:
        output = at.inputmodel.downscale3dgrid.make_downscaled_3d_grid(nickel_model, outputgridsize=2)
        small = at.inputmodel.scan_modeldata(output)[0].collect()
    else:
        source, metadata = at.inputmodel.scan_modeldata(nickel_model)
        small, _, _, _ = at.inputmodel.dimension_reduce_model(source, outputdimensions=1, modelmeta=metadata)
    np.testing.assert_allclose(small["X_Ni56"].to_numpy(), 5e-8, rtol=1e-6)


def write_version_1_nickel_model(folder: Path, negativefraction: str) -> None:
    """Write a 3D model of 8 cells with equal masses. Every second cell has the negative nickel fraction."""
    lzmodel, modelmeta = get_empty_3d_model(ncoordgrid=2, vmax=1e9, t_model_init_days=1.0)
    celllines = [
        f"{cellid} {x:.6e} {y:.6e} {z:.6e} 1e-10 0.5 {negativefraction if cellid % 2 else '1e-7'} 0 0 0\n"
        for cellid, x, y, z in lzmodel
        .select("inputcellid", "pos_x_min", "pos_y_min", "pos_z_min")
        .collect()
        .iter_rows()
    ]
    header = f"8\n{modelmeta['t_model_init_days']}\n{modelmeta['vmax_cmps']}\n"
    (folder / "model.txt").write_text(header + "".join(celllines), encoding="utf-8")
    (folder / "abundances.txt").write_text("".join(f"{i} 1\n" for i in range(1, 9)), encoding="utf-8")


@pytest.mark.parametrize("downscale", [False, True])
@pytest.mark.parametrize("negativefraction", ["-5e-7", "-1e-3"])
def test_merge_of_version_1_cells_uses_zero_for_negative_fractions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], negativefraction: str, downscale: bool
) -> None:
    """sn3d reads a fraction from -1e-6 to 0 as 0 in each format version, and it stops for a lower fraction."""
    write_version_1_nickel_model(tmp_path, negativefraction)
    if downscale:
        output = at.inputmodel.downscale3dgrid.make_downscaled_3d_grid(tmp_path, outputgridsize=1)
        small = at.inputmodel.scan_modeldata(output)[0].collect()
    else:
        source, modelmeta = at.inputmodel.scan_modeldata(tmp_path)
        small, _, _, _ = at.inputmodel.dimension_reduce_model(source, outputdimensions=0, modelmeta=modelmeta)
    np.testing.assert_allclose(small["X_Ni56"].to_numpy(), 5e-8, rtol=1e-6)
    assert ("X_Ni56 (4)" in " ".join(capsys.readouterr().err.split())) == (negativefraction == "-1e-3")


def test_downscale_2d_of_version_1_uses_zero_for_negative_fractions(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    modelfile = write_2d_model(source, ncoordgridrcyl=2, ncoordgridz=4, vmax_cmps=1.0e9, t_model_days=1.0)
    lines = modelfile.read_text(encoding="utf-8").splitlines()
    for index in range(8):
        values = lines[3 + index].split()
        # each output cell merges two z rows of equal mass, one with -5e-7 and one with 1e-7, thus its mean is 5e-8
        values[5] = "1e-7" if (index // 2) % 2 else "-5e-7"
        lines[3 + index] = " ".join(values)
    modelfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (source / "abundances.txt").write_text("".join(f"{i} 1\n" for i in range(1, 9)), encoding="utf-8")
    small = at.inputmodel.scan_modeldata(downscale_2d_model(source))[0].collect()
    np.testing.assert_allclose(small["X_Ni56"].to_numpy(), 5e-8, rtol=1e-6)


def test_initial_abundances_keep_the_positive_nickel_fractions(nickel_model: Path) -> None:
    from artistools.inputmodel.plotinitialabundances import get_nuclide_massfractions

    fractions = get_nuclide_massfractions(nickel_model)
    assert fractions.filter(nuclide="X_Ni56")["massfraction"].item() == pytest.approx(5e-8, rel=1e-6, abs=0.0)


def test_tardis_uses_zero_for_negative_nickel_fractions(nickel_model: Path) -> None:
    from artistools.inputmodel.to_tardis import get_massfraction_columns

    cells = at.scan_modeldata(nickel_model)[0].collect()
    fractions = get_massfraction_columns(cells, nuclear=True, maxatomicnumber=92, dfelabundances=None)
    np.testing.assert_allclose(fractions["Ni56"], [1e-7, 0.0] * 32, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("negativefraction", ["-5e-7", "-1e-3", "nan"])
def test_cone_and_abundance_plot_use_zero_for_an_invalid_fraction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], negativefraction: str
) -> None:
    """The result hides a NaN and a fraction that sn3d refuses, thus each command needs a warning."""
    from artistools.inputmodel.plotinitialabundances import get_nuclide_massfractions

    write_version_1_nickel_model(tmp_path, negativefraction)

    def has_warning() -> bool:
        return "X_Ni56 (" in " ".join(capsys.readouterr().err.split())

    fractions = get_nuclide_massfractions(tmp_path)
    assert fractions.filter(nuclide="X_Ni56")["massfraction"].item() == pytest.approx(5e-8, rel=1e-6, abs=0.0)
    assert has_warning() == (negativefraction != "-5e-7")

    # a cone of 360 degrees holds the 8 cells
    at.inputmodel.slice1dfromconein3dmodel.main(
        argsraw=[str(tmp_path), "-o", str(tmp_path), "--nshells", "1", "--coneangle", "360"]
    )
    dfshells = at.inputmodel.scan_modeldata(tmp_path / "model_1d.txt")[0].collect()
    assert dfshells["X_Ni56"].item() == pytest.approx(5e-8, rel=1e-6, abs=0.0)
    assert has_warning() == (negativefraction != "-5e-7")


def test_tardis_warns_about_an_invalid_fraction(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The TARDIS file gets zero for a fraction that sn3d refuses."""
    (tmp_path / "model.txt").write_text("2\n1\n1 1000 -10 0 -0.2 0 0 0\n2 2000 -10 0 0.1 0 0 0\n", encoding="utf-8")
    (tmp_path / "abundances.txt").write_text("1 0.5\n2 0.5\n", encoding="utf-8")
    at.inputmodel.to_tardis.main(argsraw=[str(tmp_path), "-abundtype", "nuclear", "-o", str(tmp_path)])
    assert "The TARDIS file gets 0 for 1 values" in " ".join(capsys.readouterr().err.split())


def downscale_2d_model(source: Path) -> Path:
    output = source.parent / "small"
    at.inputmodel.makeartismodel.main(
        argsraw=[], modelpath=[source], downscale2dgrid=True, outputgridsize=2, outputfile=output
    )
    return output


def test_downscale_2d_matches_element_abundances_by_cell_id(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    write_2d_model(source, ncoordgridrcyl=2, ncoordgridz=4, vmax_cmps=1.0e9, t_model_days=1.0)
    abundancefile = source / "abundances.txt"
    abundancefile.write_text("5 0\n6 0\n7 0\n8 0\n1 1\n2 1\n3 1\n4 1\n", encoding="utf-8")
    output = downscale_2d_model(source)
    abundances = at.inputmodel.scan_initelemabundances(output).collect()
    assert abundances["X_H"].to_list() == pytest.approx([1.0, 0.0])

    abundancefile.write_text("1 1\n2 1\n3 1\n4 1\n5 0\n6 0\n7 0\n7 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must give one row for each cell"):
        at.inputmodel.makeartismodel.main(
            argsraw=[], modelpath=[source], downscale2dgrid=True, outputgridsize=2, outputfile=tmp_path / "invalid"
        )


def test_downscale_3d_matches_element_abundances_by_cell_id(tmp_path: Path) -> None:
    """The downscale took the rows of abundances.txt in the order of the file, and it ignored the cell ids."""
    source = tmp_path / "source"
    lzmodel, modelmeta = get_empty_3d_model(ncoordgrid=4, vmax=1.0e9, t_model_init_days=1.0)
    at.inputmodel.save_modeldata(lzmodel.with_columns(rho=pl.lit(1.0e-10)), outpath=source, modelmeta=modelmeta)
    rows = [f"{cellid} {int(cellid <= 32)}\n" for cellid in (*range(33, 65), *range(1, 33))]
    (source / "abundances.txt").write_text("".join(rows), encoding="utf-8")
    make_downscaled_3d_grid = at.inputmodel.downscale3dgrid.make_downscaled_3d_grid
    with mock.patch.object(mplax.Axes, "imshow", side_effect=mplax.Axes.imshow, autospec=True) as mockimshow:
        make_downscaled_3d_grid(source, outputgridsize=2, outputfolder=tmp_path / "small", plot=True)
    abundances = at.inputmodel.scan_initelemabundances(tmp_path / "small").collect()
    assert abundances["X_H"].to_list() == pytest.approx([1.0] * 4 + [0.0] * 4)
    # the vertical axis of the diagnostic plot must increase upwards
    assert [callargs.kwargs.get("origin") for callargs in mockimshow.call_args_list] == ["lower", "lower"]

    rows[-1] = rows[-2]
    (source / "abundances.txt").write_text("".join(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="must give one row for each cell"):
        make_downscaled_3d_grid(source, outputgridsize=2, outputfolder=tmp_path / "invalid")


def test_downscale_2d_ignores_missing_abundances_in_empty_cells(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    modelfile = write_2d_model(source, ncoordgridrcyl=2, ncoordgridz=4, vmax_cmps=1.0e9, t_model_days=1.0)
    lines = modelfile.read_text(encoding="utf-8").splitlines()
    firstcell = lines[3].split()
    firstcell[3] = "0"
    lines[3] = " ".join(firstcell)
    modelfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (source / "abundances.txt").write_text("1 NaN\n2 1\n3 1\n4 1\n5 1\n6 1\n7 1\n8 1\n", encoding="utf-8")
    output = downscale_2d_model(source)
    abundances = at.inputmodel.scan_initelemabundances(output).collect()
    assert abundances["X_H"].to_list() == pytest.approx([1.0, 1.0])


def test_downscale_2d_conserves_nickel_mass_with_negative_version_2_fraction(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    write_2d_model(source, ncoordgridrcyl=2, ncoordgridz=4, vmax_cmps=1.0e9, t_model_days=1.0)
    lzmodel, modelmeta = at.inputmodel.scan_modeldata(source)
    dfmodel = lzmodel.collect().with_columns(
        X_Ni56=pl.when(pl.col("inputcellid") % 2 == 1).then(1.0e-7).otherwise(-5.0e-7),
        inputcellid=pl.col("inputcellid") - 1,
    )
    at.inputmodel.save_modeldata(dfmodel, outpath=source, modelmeta=modelmeta | {"formatversion": 2})
    lzsource, metasource = at.inputmodel.scan_modeldata(source)
    assert lzsource.select(pl.col("X_Ni56").min()).collect().item() == pytest.approx(-5.0e-7)
    sourcenickelmass = (
        at.inputmodel
        .add_derived_cols_to_modeldata(lzsource, metasource)
        .select((pl.col("X_Ni56").clip(lower_bound=0.0) * pl.col("mass_g")).sum())
        .collect()
        .item()
    )
    output = downscale_2d_model(source)
    lzsmall, metasmall = at.inputmodel.scan_modeldata(output)
    nickelmass = (
        at.inputmodel
        .add_derived_cols_to_modeldata(lzsmall, metasmall)
        .select((pl.col("X_Ni56") * pl.col("mass_g")).sum())
        .collect()
        .item()
    )
    assert nickelmass == pytest.approx(sourcenickelmass, rel=1e-6)


def test_downscale_2d_conserves_mass_from_legacy_radial_centres(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    write_2d_model(source, ncoordgridrcyl=2, ncoordgridz=4, vmax_cmps=1.0e9, t_model_days=1.0)
    lzmodel, modelmeta = at.inputmodel.scan_modeldata(source)
    dfmodel = lzmodel.collect().with_columns(
        pos_rcyl_mid=pl.col("pos_rcyl_mid") + 0.25 * modelmeta["wid_init_rcyl"],
        rho=pl.when(pl.col("inputcellid") == 1).then(pl.col("rho")).otherwise(0.0),
    )
    at.inputmodel.save_modeldata(
        dfmodel,
        outpath=source,
        modelmeta=modelmeta,
        dfelabundances=pl.DataFrame({"inputcellid": dfmodel["inputcellid"], "X_Ni": 1.0}),
    )
    lzsource, metasource = at.inputmodel.scan_modeldata(source)
    sourcemass = total_mass_g(lzsource, metasource)
    output = downscale_2d_model(source)
    lzsmall, metasmall = at.inputmodel.scan_modeldata(output)
    smallmass = total_mass_g(lzsmall, metasmall)
    assert smallmass == pytest.approx(sourcemass, rel=1e-6)


def test_downscale_2d_spherical_and_invalid_sizes(tmp_path: Path) -> None:
    dfmodel, modelmeta = get_random_spherical_model("spherical2d")
    modelmeta["costheta_edges"] = [-1.0, -0.5, 0.0, 0.5, 1.0]
    dfmodel = pl.concat([dfmodel, dfmodel.head(4).with_columns(pl.col("inputcellid") + 12)])
    source = tmp_path / "source"
    at.inputmodel.save_modeldata(dfmodel, outpath=source, modelmeta=modelmeta)
    output = downscale_2d_model(source)
    lzsmall, metasmall = at.inputmodel.scan_modeldata(output)
    assert metasmall["vel_r_edges_kmps"] == pytest.approx([0.0, 4500.0, 30000.0])
    assert metasmall["costheta_edges"] == pytest.approx([-1.0, 0.0, 1.0])
    sourcemass = total_mass_g(dfmodel, modelmeta)
    smallmass = total_mass_g(lzsmall, metasmall)
    assert smallmass == pytest.approx(sourcemass, rel=1e-5)
    for size in (0, -1, 3, 5):
        with pytest.raises(ValueError, match="must divide"):
            at.inputmodel.makeartismodel.main(
                argsraw=[], modelpath=[source], downscale2dgrid=True, outputgridsize=size, outputfile=tmp_path / "bad"
            )
    unequal = tmp_path / "unequal"
    dfunequal, unequalmeta = get_random_spherical_model("spherical2d")
    at.inputmodel.save_modeldata(dfunequal, outpath=unequal, modelmeta=unequalmeta)
    with pytest.raises(ValueError, match="must divide both axis sizes"):
        at.inputmodel.makeartismodel.main(
            argsraw=[], modelpath=[unequal], downscale2dgrid=True, outputgridsize=2, outputfile=tmp_path / "bad"
        )


def test_downscale_2d_mirror_and_empty_cells(tmp_path: Path) -> None:
    xmax = 1.0e9 * day_to_s
    indices = np.arange(16)
    dfmodel = pl.DataFrame({
        "inputcellid": indices,
        "pos_rcyl_mid": (indices % 4 + 0.5) * xmax / 4,
        "pos_z_mid": (indices // 4 + 0.5) * xmax / 4,
        "rho": np.where(indices == 0, 1e-10, 0.0),
        "X_Ni56": np.where(indices == 0, 1.0, 0.0),
    })
    modelmeta = {
        "coordinates": "cylindrical2d",
        "formatversion": 2,
        "mirror_plane": "z=0",
        "ncoordgridrcyl": 4,
        "ncoordgridz": 4,
        "vmax_cmps": 1.0e9,
        "t_model_init_days": 1.0,
    }
    source = tmp_path / "source"
    at.inputmodel.save_modeldata(dfmodel, outpath=source, modelmeta=modelmeta)
    output = tmp_path / "small"
    at.inputmodel.makeartismodel.main(
        argsraw=[], modelpath=[source], downscale2dgrid=True, outputgridsize=2, outputfile=output, downscaleplot=True
    )
    lzsmall, metasmall = at.inputmodel.scan_modeldata(output)
    dfsmall = lzsmall.collect()
    assert metasmall["mirror_plane"] == "z=0"
    assert dfsmall["rho"].to_list() == pytest.approx([1.25e-11, 0.0, 0.0, 0.0], rel=1e-6, abs=1e-18)
    assert dfsmall["X_Ni56"].to_list() == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert (output / "downscaled_density_diagnostic.png").is_file()
    assert not (source / "model.txt").exists()
    at.inputmodel.makeartismodel.main(
        argsraw=[], modelpath=[source / "model.txt"], downscale2dgrid=True, outputgridsize=2
    )
    assert (source / "downscale_2_2d" / "model.txt.zst").is_file()
    with pytest.raises(ValueError, match="mirror plane"):
        at.inputmodel.makeartismodel.main(
            argsraw=[],
            modelpath=[source],
            downscale2dgrid=True,
            outputgridsize=2,
            format_version=1,
            outputfile=tmp_path / "bad",
        )


def test_version_2_edges_of_a_cartesian_grid_must_have_equal_steps() -> None:
    """A Cartesian grid has equal cells to one vmax in sn3d and in artistools, thus other edges are an error."""
    edgekeys = at.misc.MODEL_EDGE_KEYS["cartesian3d"]
    uniformedges = {key: [-3000.0, -1000.0, 1000.0, 3000.0] for key in edgekeys}
    assert at.misc.validate_model_edges("cartesian3d", uniformedges, "test") == uniformedges

    for wrongedges in ([-3000.0, -1500.0, 1000.0, 3000.0], [-2000.0, -666.0, 666.0, 2000.0]):
        with pytest.raises(ValueError, match="must have equal steps"):
            at.misc.validate_model_edges("cartesian3d", uniformedges | {"vel_z_edges_kmps": wrongedges}, "test")
    with pytest.raises(ValueError, match="same count of values"):
        at.misc.validate_model_edges("cartesian3d", uniformedges | {"vel_y_edges_kmps": [-3000.0, 0.0, 3000.0]}, "test")


def test_dimension_reduce_of_a_spherical_model_sums_complete_cells() -> None:
    """A spherical3d model gives a spherical2d model, a 1D model, and one zone, each as a sum of complete cells.

    Thus each output mass is exact. The contributions of the particles change with the masses of the cells.
    """
    dfmodel, modelmeta = get_random_spherical_model("spherical3d")
    gridshape = (4, 3, 5)
    cellmass = (
        at.inputmodel
        .add_derived_cols_to_modeldata(dfmodel, modelmeta)
        .select("mass_g")
        .collect()
        .to_series()
        .to_numpy()
        .reshape(gridshape, order="F")
    )
    cellni56 = dfmodel["X_Ni56"].to_numpy().reshape(gridshape, order="F")
    # the first particle gives 0.25 of the mass of each cell, and a second particle of each cell gives the other part
    dfgridcontributions = pl.DataFrame({
        "particleid": [*([1] * dfmodel.height), *range(2, dfmodel.height + 2)],
        "cellindex": [*dfmodel["inputcellid"], *dfmodel["inputcellid"]],
        "frac_of_cellmass": [*([0.25] * dfmodel.height), *([0.75] * dfmodel.height)],
    })

    expectedcoordinates = {2: "spherical2d", 1: "spherical1d", 0: "spherical1d"}
    summedaxes: dict[int, tuple[int, ...]] = {2: (2,), 1: (1, 2), 0: (0, 1, 2)}
    for outputdimensions, axes in summedaxes.items():
        dfmodel_out, _, dfcontributions_out, modelmeta_out = at.inputmodel.dimension_reduce_model(
            dfmodel, outputdimensions, dfgridcontributions=dfgridcontributions, modelmeta=dict(modelmeta)
        )
        assert dfcontributions_out is not None
        expectedmass = cellmass.sum(axis=axes).ravel(order="F")
        np.testing.assert_allclose(dfmodel_out["mass_g"].to_numpy(), expectedmass, rtol=1e-12)
        np.testing.assert_allclose(
            dfmodel_out["X_Ni56"].to_numpy(),
            (cellmass * cellni56).sum(axis=axes).ravel(order="F") / expectedmass,
            rtol=1e-12,
        )
        # the density of an output cell and the volume from the output metadata give the same mass again
        np.testing.assert_allclose(
            at.inputmodel
            .add_derived_cols_to_modeldata(dfmodel_out.drop("mass_g"), modelmeta_out)
            .select("mass_g")
            .collect()
            .to_series()
            .to_numpy(),
            expectedmass,
            rtol=1e-12,
        )
        assert modelmeta_out["coordinates"] == expectedcoordinates[outputdimensions]
        assert "phi_edges_radians" not in modelmeta_out
        if outputdimensions == 1:
            assert dfmodel_out["vel_r_max_kmps"].to_list() == modelmeta["vel_r_edges_kmps"][1:]

        np.testing.assert_allclose(
            dfcontributions_out.filter(pl.col("particleid") == 1).sort("cellindex")["frac_of_cellmass"].to_numpy(),
            0.25,
            rtol=1e-12,
        )
        # the second particle of the first input cell gives a part of the first output cell. The cell ids start at 0
        # for a spherical2d model (format version 2), and at 1 for the 1D model that artistools writes
        assert dfcontributions_out.filter(pl.col("particleid") == 2).row(0, named=True) == pytest.approx({
            "particleid": 2,
            "cellindex": 0 if outputdimensions == 2 else 1,
            "frac_of_cellmass": 0.75 * cellmass[0, 0, 0] / expectedmass[0],
        })


@pytest.mark.parametrize("normalisekernelweights", [False, True])
def test_spherical_deposit_agrees_with_a_sum_over_all_cells(normalisekernelweights: bool) -> None:
    """The deposit of the spherical map finds each cell mid-point in a kernel, for both deposit methods.

    The deposit searches a region of r, theta, and phi around a particle. The region must hold the kernel also at
    the polar axis, across phi = 0, and at the centre. The default method is the kernel sum of the Cartesian map.
    With normalised weights, the grid keeps the mass of each particle inside it, and a particle with no cell
    mid-point in its kernel gives its mass to the cell that holds it.
    """
    from artistools.inputmodel.maptogrid import get_spherical_cell_volumes
    from artistools.inputmodel.maptogrid import get_spherical_deposit
    from artistools.inputmodel.maptogrid import get_spherical_grid_edges
    from artistools.inputmodel.maptogrid import get_wij
    from artistools.inputmodel.maptogrid import kernelvals2

    # -setgrid_fractionrmax 0 gave edges that do not increase, and cells with no volume
    with pytest.raises(ValueError, match="must be a finite number above 0"):
        get_spherical_grid_edges(0.0, 6, 5, 8)
    r_outer = 1000.0
    edges = get_spherical_grid_edges(r_outer, 6, 5, 8)
    rng = np.random.default_rng(seed=3)
    position = np.vstack((
        [
            [5.0, 3.0, 600.0],  # near the +z axis
            [400.0, 2.0, 50.0],  # on one side of phi = 0
            [400.0, -2.0, 50.0],  # on the other side of phi = 0
            [3.0, -4.0, 5.0],  # near the centre
            [0.0, 990.0, 10.0],  # near the outer radius
            [0.0, 0.0, 1200.0],  # outside the grid
            [-300.0, 200.0, -100.0],  # a kernel that holds no cell mid-point
            [1.0, 0.0, -700.0],  # near the -z axis
            [0.0, 0.0, 0.0],  # at the centre, with the mid-points of the second shell at the edge of its kernel
        ],
        rng.uniform(-550.0, 550.0, (40, 3)),
    ))
    # the kernel radius 2h of the particle at the centre is the mid-point radius of the second shell
    h_centre = (edges[0][1] + edges[0][2]) / 4.0
    h = np.concatenate(([150.0, 80.0, 80.0, 100.0, 60.0, 400.0, 1e-3, 120.0, h_centre], rng.uniform(20.0, 300.0, 40)))
    mass = rng.uniform(1.0, 2.0, len(h))
    wij = get_wij()

    pairparticle, paircell, pairmass, weightsums = get_spherical_deposit(
        position, h, mass, edges, wij, normalisekernelweights
    )
    # A cell mid-point at the edge of a kernel has a weight of zero. Such a pair counted as a tracer of the cell, and
    # a cell with only such pairs got 0 / 0 as the fraction of its mass
    assert (pairmass > 0.0).all()

    r_mid, costheta_mid, phi_mid = np.meshgrid(*((edge[:-1] + edge[1:]) / 2.0 for edge in edges), indexing="ij")
    sintheta_mid = np.sqrt(1.0 - costheta_mid**2)
    cellposition = np.stack(
        (r_mid * sintheta_mid * np.cos(phi_mid), r_mid * sintheta_mid * np.sin(phi_mid), r_mid * costheta_mid), axis=-1
    ).reshape((-1, 3), order="F")
    volumes = get_spherical_cell_volumes(*edges).ravel(order="F")
    expected = np.zeros((len(h), volumes.size))
    for n in range(len(h)):
        dis2 = np.sum((cellposition - position[n]) ** 2, axis=1)
        weights = np.where(dis2 < (2.0 * h[n]) ** 2, kernelvals2(np.minimum(dis2, 4.0 * h[n] ** 2), h[n], wij), 0.0)
        weights *= volumes
        if not normalisekernelweights:
            # the density of a cell is the sum of mass times kernel value, as in the Cartesian map
            expected[n] = mass[n] * weights
        elif np.linalg.norm(position[n]) > r_outer:
            continue
        elif weights.sum() > 0.0:
            expected[n] = mass[n] * weights / weights.sum()
        else:
            radius = float(np.linalg.norm(position[n]))
            index_r, index_costheta, index_phi = (
                int(np.searchsorted(edge, value, side="right")) - 1
                for edge, value in zip(
                    edges,
                    (radius, position[n, 2] / radius, math.atan2(position[n, 1], position[n, 0]) % (2.0 * math.pi)),
                    strict=True,
                )
            )
            expected[n, index_r + 6 * (index_costheta + 5 * index_phi)] = mass[n]

    actual = np.zeros_like(expected)
    np.add.at(actual, (pairparticle, paircell), pairmass)
    # a cell mid-point at the edge of a kernel has a weight near zero. The two distance formulas can put it on
    # different sides of the edge
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)

    isinside = np.linalg.norm(position, axis=1) <= r_outer
    assert weightsums[6] == pytest.approx(0.0, abs=0.0)
    if normalisekernelweights:
        assert np.isnan(weightsums[~isinside]).all()
        assert not actual[~isinside].any()
        np.testing.assert_allclose(actual.sum(axis=1)[isinside], mass[isinside], rtol=1e-12)
    else:
        # the particle outside the grid has cell mid-points in its kernel, and the particle with a very small
        # kernel has none
        assert actual[~isinside].any()
        assert not actual[6].any()
        np.testing.assert_allclose(actual.sum(axis=1), mass * weightsums, rtol=1e-12)

    # A particle at the centre has no direction. Its mass went to the last polar cell, and the other cell searches
    # give the centre to the first polar cell
    _, centrecell, centremass, _ = get_spherical_deposit(
        np.zeros((1, 3)), np.array([1e-3]), np.array([2.0]), edges, wij, normalisekernelweights=True
    )
    assert centrecell.tolist() == [0]
    assert centremass.tolist() == pytest.approx([2.0])


def test_spherical_map_gives_each_particle_the_cell_of_its_direction(tmp_path: Path) -> None:
    """The cell order and the angles of the spherical map agree with the reader of the model.

    A particle on the +z axis has cos(theta) = 1. A particle near the -y axis has phi = atan2(y, x) near 3 pi / 2. The
    kernels hold no cell mid-point. With normalised kernel weights, each particle then gives its mass to the cell
    that holds it.
    """
    from artistools.inputmodel.maptogrid import maptogrid

    def snapshotline(particleid: int, position: tuple[float, float, float]) -> str:
        values = [0.0] * 31
        values[0] = particleid
        values[1] = 1.0  # h
        values[2:5] = position
        for column in (14, 15, 16, 17):  # pmass, rho, p, rho_rst
            values[column] = 1.0
        values[20] = 0.3  # ye
        return " ".join(str(value) for value in values)

    (tmp_path / "ejectasnapshot.dat").write_text(
        snapshotline(1, (0.0, 0.0, 1000.0)) + "\n" + snapshotline(2, (100.0, -1000.0, 100.0)) + "\n", encoding="utf-8"
    )
    # the snapshot is 20000 time units after the merger, thus the velocities are below the speed of light
    (tmp_path / "test_info.dat").write_text("0 0 20000.0\n", encoding="utf-8")
    (tmp_path / "tmerger.txt").write_text("# time of merger in geom units\n0.0\n", encoding="utf-8")

    gridshape = (4, 4, 8)
    maptogrid(
        tmp_path / "ejectasnapshot.dat",
        tmp_path,
        dtextra_seconds=0.0,
        setgrid_fractionrmax=1.5,
        modifysmoothinglength="none",
        coordinates="spherical3d",
        ncoordgrid=gridshape,
        normalisekernelweights=True,
    )
    at.inputmodel.modelfromhydro.main(
        argsraw=[], gridfolderpath=tmp_path, outputpath=tmp_path / "model", dimensions=3, timedays=0.1
    )

    lzmodel, modelmeta = at.inputmodel.scan_modeldata(tmp_path / "model")
    assert tuple(modelmeta[f"ncoordgrid{axis}"] for axis in ("r", "costheta", "phi")) == gridshape
    dfcells = (
        at.inputmodel
        .add_derived_cols_to_modeldata(lzmodel, modelmeta)
        .filter(pl.col("rho") > 0.0)
        .sort("modelgridindex")
        .collect()
    )
    # both particles are in the third shell. The first one is in the last cell of cos(theta) and the first cell of
    # phi. The second one is in the cell with 0 <= cos(theta) < 0.5 and 270 <= phi < 315 degrees
    assert dfcells["modelgridindex"].to_list() == [2 + 4 * (3 + 4 * 0), 2 + 4 * (2 + 4 * 6)]
    onaxis, nearminusy = dfcells.rows(named=True)
    assert onaxis["vel_z_mid"] > onaxis["vel_rcyl_mid"] > 0.0
    assert nearminusy["vel_y_mid"] < 0.0 < nearminusy["vel_x_mid"] < -nearminusy["vel_y_mid"]
    assert nearminusy["vel_z_mid"] > 0.0
    np.testing.assert_allclose(dfcells["mass_g"].to_numpy(), dfcells.item(0, "mass_g"), rtol=1e-6)


def test_map_logs_count_the_particles_inside_the_grid_apart(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The logs gave the pairs and the kernels of the particles outside the grid to the particles inside it."""
    from artistools.inputmodel.maptogrid import maptogrid

    lines = []
    for particleid, x in enumerate((100.0, 700.0, 1000.0), start=1):
        values = [0.0] * 31
        values[0], values[1], values[2] = particleid, 200.0, x  # id, h, and x
        values[14] = values[15] = values[17] = 1.0  # pmass, rho, and rho_rst
        lines.append(" ".join(str(value) for value in values))
    (tmp_path / "ejectasnapshot.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")
    output = {}
    for coordinates, ncoordgrid in (("cartesian3d", (20, 20, 20)), ("spherical3d", (10, 10, 20))):
        maptogrid(
            tmp_path / "ejectasnapshot.dat",
            tmp_path,
            ncoordgrid=ncoordgrid,
            dtextra_seconds=0.0,
            setgrid_fractionrmax=0.5,
            modifysmoothinglength="none",
            coordinates=coordinates,
        )
        output[coordinates] = capsys.readouterr().out

    assert "with a kernel box that reaches the grid, out of 3 total" in output["cartesian3d"]
    dfcontribs = at.inputmodel.rprocess_from_trajectory.get_gridparticlecontributions(tmp_path)
    insidepaircount = dfcontribs.filter(pl.col("particleid") == 1).height
    assert 0 < insidepaircount < dfcontribs.height
    assert (
        f"cell: {dfcontribs.height}. The particles inside the outer radius have {insidepaircount} of them"
        in output["spherical3d"]
    )
    # the grid holds almost all of the kernel of the one particle inside it, and a small part of the other kernels
    median = re.search(r"weights of a particle inside the outer radius: .*median ([\d.]+)", output["spherical3d"])
    assert median is not None
    assert float(median[1]) == pytest.approx(1.0, abs=0.1)


def test_spherical_map_and_cartesian_map_give_the_same_shell_masses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The two maps of one snapshot estimate the same density field, thus their radial shells hold equal masses.

    The kernel of each particle is inside both grids and wider than a cell. The kernel sum of the Cartesian map then
    gives the mass pmass * rho / rho_rst of the particles to 1e-3. The spherical map has the same method by default,
    and its cells have different sizes, thus it gives that mass to 0.03. With normalised kernel weights, the
    spherical map keeps that mass exactly.

    The cumulative mass of the shells of each spherical map agrees with the Cartesian map to less than 0.05 of the
    total mass. The values are not equal, because the Cartesian cells do not follow the shells.
    """
    from artistools.inputmodel.maptogrid import get_spherical_cell_volumes
    from artistools.inputmodel.maptogrid import maptogrid

    rng = np.random.default_rng(seed=7)
    particlecount, ncoordgrid, r_outer = 400, 20, 1000.0
    direction = rng.normal(size=(particlecount, 3))
    position = direction / np.linalg.norm(direction, axis=1)[:, np.newaxis]
    position *= (600.0 * np.cbrt(rng.random(particlecount)))[:, np.newaxis]
    # the largest radius of the particles sets the size of the grids
    position[0] = (600.0, 0.0, 0.0)
    pmass = 1.0 + rng.random(particlecount)
    rho_on_rho_rst = 0.5 + 0.5 * rng.random(particlecount)
    snapshotlines = []
    for particleindex in range(particlecount):
        values = [0.0] * 31
        values[0] = particleindex + 1
        values[1] = 150.0  # h
        values[2:5] = position[particleindex].tolist()
        values[14] = pmass[particleindex]
        values[15] = rho_on_rho_rst[particleindex]  # rho
        values[17] = 1.0  # rho_rst
        values[20] = 0.3  # ye
        snapshotlines.append(" ".join(str(value) for value in values))

    for foldername, coordinates, normalisekernelweights in (
        ("cartesian", "cartesian3d", False),
        ("spherical", "spherical3d", False),
        ("spherical_normalised", "spherical3d", True),
    ):
        folder = tmp_path / foldername
        folder.mkdir()
        (folder / "ejectasnapshot.dat").write_text("\n".join(snapshotlines) + "\n", encoding="utf-8")
        maptogrid(
            folder / "ejectasnapshot.dat",
            folder,
            ncoordgrid=(ncoordgrid,) * 3 if coordinates == "cartesian3d" else (ncoordgrid // 2, 10, 20),
            dtextra_seconds=0.0,
            setgrid_fractionrmax=r_outer / 600.0,
            modifysmoothinglength="none",
            coordinates=coordinates,
            normalisekernelweights=normalisekernelweights,
        )

    dfcartesian = at.misc.read_wsv(tmp_path / "cartesian" / "grid.dat", skip_rows=3)
    cellwidth = 2.0 * r_outer / ncoordgrid
    cellradius = np.sqrt(
        sum((dfcartesian[f"pos_{axis}_min"].to_numpy() + cellwidth / 2.0) ** 2 for axis in ("x", "y", "z"))
    )
    cellmass_cartesian = dfcartesian["rho"].to_numpy() * cellwidth**3

    headerlines = (tmp_path / "spherical" / "grid_spherical.dat").read_text(encoding="utf-8").splitlines()[2:5]
    r_edges, costheta_edges, phi_edges = (np.array(line.split()[1:], dtype=np.float64) for line in headerlines)
    cellvolumes = get_spherical_cell_volumes(r_edges, costheta_edges, phi_edges).ravel(order="F")
    shellmass_cartesian, _ = np.histogram(cellradius, bins=r_edges, weights=cellmass_cartesian)

    particlemass = float(np.sum(pmass * rho_on_rho_rst))
    assert math.isclose(cellmass_cartesian.sum(), particlemass, rel_tol=1e-3)
    for foldername, mass_rtol in (("spherical", 0.03), ("spherical_normalised", 1e-12)):
        dfspherical = at.misc.read_wsv(tmp_path / foldername / "grid_spherical.dat", skip_rows=5)
        shellmass_spherical = (
            (dfspherical["rho"].to_numpy() * cellvolumes).reshape((len(r_edges) - 1, -1), order="F").sum(axis=1)
        )
        assert math.isclose(shellmass_spherical.sum(), particlemass, rel_tol=mass_rtol), foldername
        cumulativedifference = np.cumsum(shellmass_spherical - shellmass_cartesian) / particlemass
        assert np.abs(cumulativedifference).max() < 0.05, foldername

    # maptogrid writes a number for each cell, thus the reader stops for a damaged value and does not give it rho = 0
    damagedfolder = tmp_path / "damaged"
    shutil.copytree(tmp_path / "spherical", damagedfolder)
    (damagedfolder / "test_info.dat").write_text("0 0 20000.0\n", encoding="utf-8")
    (damagedfolder / "tmerger.txt").write_text("# time of merger in geom units\n0.0\n", encoding="utf-8")
    gridlines = (tmp_path / "spherical" / "grid_spherical.dat").read_text(encoding="utf-8").splitlines()
    gridindex, _, ye, tracercount = gridlines[-1].split()
    gridlines[-1] = f"{gridindex} nan {ye} {tracercount}"
    (damagedfolder / "grid_spherical.dat").write_text("\n".join(gridlines) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        at.inputmodel.modelfromhydro.read_griddat_file(damagedfolder)
    captured = capsys.readouterr()
    assert "1 cells have no valid rho, Ye, or tracercount" in captured.out + captured.err

    # a grid index that occurs two times and one that is absent give the same count of rows
    gridlines[-1] = " ".join([gridlines[-2].split()[0], *gridlines[-1].split()[1:]]).replace("nan", "0.0")
    (damagedfolder / "grid_spherical.dat").write_text("\n".join(gridlines) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        at.inputmodel.modelfromhydro.read_griddat_file(damagedfolder)
    captured = capsys.readouterr()
    assert "the grid indices must be 0 to" in captured.out + captured.err

    # a cut inside the last line keeps a valid prefix of Ye, and the reader gave the cell no tracercount
    cutlines = (tmp_path / "spherical" / "grid_spherical.dat").read_text(encoding="utf-8").splitlines()
    cutlines[-1] = " ".join([*cutlines[-1].split()[:2], "0.1"])
    (damagedfolder / "grid_spherical.dat").write_text("\n".join(cutlines), encoding="utf-8")
    with pytest.raises(ValueError, match="does not end with a line end"):
        at.inputmodel.modelfromhydro.read_griddat_file(damagedfolder)

    # the model writer gave a tracer count that is not available as 0
    for tracercountvalue in ("nan", "-1"):
        damagedlines = (tmp_path / "spherical" / "grid_spherical.dat").read_text(encoding="utf-8").splitlines()
        damagedlines[-2] = " ".join([*damagedlines[-2].split()[:3], tracercountvalue])
        (damagedfolder / "grid_spherical.dat").write_text("\n".join(damagedlines) + "\n", encoding="utf-8")
        with pytest.raises(SystemExit):
            at.inputmodel.modelfromhydro.read_griddat_file(damagedfolder)
        captured = capsys.readouterr()
        assert "1 cells have no valid rho, Ye, or tracercount" in captured.out + captured.err

    # a stop before the new grid file is complete leaves no grid file, and not the old grid with new contributions
    with (
        mock.patch("artistools.inputmodel.maptogrid.save_gridparticlecontributions", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        maptogrid(
            tmp_path / "spherical" / "ejectasnapshot.dat",
            tmp_path / "spherical",
            ncoordgrid=(ncoordgrid // 2, 10, 20),
            dtextra_seconds=0.0,
            setgrid_fractionrmax=r_outer / 600.0,
            modifysmoothinglength="none",
            coordinates="spherical3d",
        )
    assert not list((tmp_path / "spherical").glob("*grid_spherical.dat*"))

    # a Cartesian map deleted the grid of an earlier spherical map only after its grid.dat, thus a stop between
    # left the old grid_spherical.dat with the Cartesian contributions
    with (
        mock.patch("artistools.inputmodel.maptogrid.save_gridparticlecontributions", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        maptogrid(
            tmp_path / "spherical_normalised" / "ejectasnapshot.dat",
            tmp_path / "spherical_normalised",
            ncoordgrid=(ncoordgrid,) * 3,
            dtextra_seconds=0.0,
            setgrid_fractionrmax=r_outer / 600.0,
            modifysmoothinglength="none",
        )
    assert not list((tmp_path / "spherical_normalised").glob("grid*.dat*"))


@pytest.mark.parametrize("mapto3d", [False, True])
def test_from_e2e_model_spherical_grid_holds_both_halves_of_a_symmetric_model(tmp_path: Path, mapto3d: bool) -> None:
    """A spherical grid holds both halves of a model with equatorial symmetry, with two times the tracer mass.

    The tracers of such a model are above the plane z = 0. The cylindrical grid maps one half and reflects it. A
    spherical grid has no reflection: the map reads each cell at |z|, and the normalisation takes two times the
    tracer mass. The contributions of the particles then name each cell of both halves.
    """
    from artistools.inputmodel.from_e2e_model import t_model_init_s

    rng = np.random.default_rng(seed=5)
    ntraj, ntimes = 60, 8
    datpath = tmp_path / "e2emodel.npz"
    np.savez(
        datpath,
        # each polar angle is below pi / 2, thus the model has equatorial symmetry
        pos=np.column_stack([rng.uniform(0.05, 0.3, ntraj), rng.uniform(0.2, 1.5, ntraj)]),
        idx=np.arange(1, ntraj + 1, dtype=float),
        state=np.zeros(ntraj),
        mass=np.full(ntraj, 1e-3),
        qdot=np.full((ntraj, ntimes), 1e10),
        hnuloss=np.zeros((ntraj, ntimes)),
        time=np.linspace(0.0, 2.0 * t_model_init_s, ntimes),
        # number fractions whose mass fractions sum to less than 1, because sn3d stops for a larger sum
        nz=rng.uniform(0.01, 0.2, size=(ntraj, 2)) * np.array([0.5, 0.01]),
        t5out=np.column_stack([np.zeros((ntraj, 4)), np.full(ntraj, 0.3)]),
    )
    np.save(tmp_path / "iso_table.npy", np.array([[2, 2], [26, 30]]))

    gridshape = (6, 8, 4) if mapto3d else (6, 8)
    argsraw = ["-npz", str(datpath), "-vmax_on_c", "0.4", "--coordinates", "spherical3d" if mapto3d else "spherical2d"]
    argsraw += ["--ncoordgrid", *(str(count) for count in gridshape)]
    at.inputmodel.from_e2e_model.main(argsraw=[*argsraw, "-o", str(tmp_path / "model")])

    lzmodel, modelmeta = at.inputmodel.scan_modeldata(tmp_path / "model", printwarningsonly=True)
    assert modelmeta["coordinates"] == ("spherical3d" if mapto3d else "spherical2d")
    dfmodel = at.inputmodel.add_derived_cols_to_modeldata(lzmodel, modelmeta).collect()
    cellmass = dfmodel["mass_g"].to_numpy().reshape(gridshape, order="F")

    tracermass_g = ntraj * 1e-3 * at.constants.Msun_to_g
    assert math.isclose(cellmass.sum(), 2.0 * tracermass_g, rel_tol=1e-6)
    # the polar cells are uniform in cos(theta), thus cell i_costheta and cell n_costheta - 1 - i_costheta are mirror
    # cells
    np.testing.assert_allclose(cellmass, cellmass[:, ::-1], rtol=1e-6)
    if mapto3d:
        # the tracers have rotational symmetry around the z axis
        np.testing.assert_allclose(cellmass, np.broadcast_to(cellmass[:, :, :1], cellmass.shape), rtol=1e-6)

    dfcontributions = at.inputmodel.rprocess_from_trajectory.get_gridparticlecontributions(tmp_path / "model")
    dfcellfractions = dfcontributions.group_by("cellindex").agg(pl.col("frac_of_cellmass").sum()).sort("cellindex")
    assert dfcellfractions["cellindex"].to_list() == dfmodel.filter(pl.col("rho") > 0)["inputcellid"].to_list()
    np.testing.assert_allclose(dfcellfractions["frac_of_cellmass"].to_numpy(), 1.0, rtol=1e-6)


def test_from_e2e_model_of_version_1_stops_for_a_ye_file_of_an_earlier_model(tmp_path: Path) -> None:
    """A reduced spherical model has format version 1, and its model.txt holds the electron fractions.

    The command kept the Ye.txt of an earlier model in the output folder, and sn3d then took its values.
    """
    datpath = tmp_path / "e2emodel.npz"
    write_e2e_model(datpath, tmp_path / "iso_table.npy")
    outputfolder = tmp_path / "model1d"
    outputfolder.mkdir()
    (outputfolder / "Ye.txt").write_text("1\n1 0.3\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        at.inputmodel.from_e2e_model.main(
            argsraw=["-npz", str(datpath), "-vmax_on_c", "0.4", "--coordinates", "spherical2d", "-dimensions", "1"],
            outputfile=outputfolder,
            force=True,
        )
    assert (outputfolder / "Ye.txt").read_text(encoding="utf-8") == "1\n1 0.3\n"
    assert not list(outputfolder.glob("model.txt*"))


def test_from_e2e_model_spherical_grid_agrees_with_the_cylindrical_grid(tmp_path: Path) -> None:
    """A 2D spherical map and a 2D cylindrical map of one model give the same mass in each radial shell.

    The spherical map has the method of the cylindrical map, and both hold the tracer mass after the normalisation.
    The cumulative mass of the shells agrees to less than 0.05 of the total mass. The values are not equal, because
    the cylindrical cells do not follow the shells.
    """
    datpath = tmp_path / "e2emodel.npz"
    write_e2e_model(datpath, tmp_path / "iso_table.npy")
    baseargs = ["-npz", str(datpath), "-vmax_on_c", "0.4"]
    gridargs = {
        "cylindrical": ["--ncoordgrid", "24", "48"],
        "spherical": ["--coordinates", "spherical2d", "--ncoordgrid", "24", "24"],
    }
    shelledges_on_c = np.linspace(0.0, 0.4, 9)
    shellmassfractions = {}
    for coordinates, coordinateargs in gridargs.items():
        at.inputmodel.from_e2e_model.main(argsraw=[*baseargs, *coordinateargs, "-o", str(tmp_path / coordinates)])
        lzmodel, modelmeta = at.inputmodel.scan_modeldata(tmp_path / coordinates, printwarningsonly=True)
        dfmodel = at.inputmodel.add_derived_cols_to_modeldata(lzmodel, modelmeta).collect()
        shellmass, _ = np.histogram(
            dfmodel["vel_r_mid_on_c"].to_numpy(), bins=shelledges_on_c, weights=dfmodel["mass_g"].to_numpy()
        )
        # 40 tracers of 1e-3 Msun
        assert math.isclose(dfmodel["mass_g"].sum(), 0.04 * at.constants.Msun_to_g, rel_tol=1e-6), coordinates
        shellmassfractions[coordinates] = shellmass / dfmodel["mass_g"].sum()

    cumulativedifference = np.cumsum(shellmassfractions["spherical"] - shellmassfractions["cylindrical"])
    assert np.abs(cumulativedifference).max() < 0.05


def test_scan_modeldata_of_a_model_file_reads_the_abundances_beside_it() -> None:
    """The path of a model file, e.g. model.txt, takes the abundances.txt of its folder.

    The reader searched the path of the file as a folder, thus it found no abundances.txt.
    """
    dffromfolder, _ = at.inputmodel.scan_modeldata(modelpath, get_elemabundances=True, printwarningsonly=True)
    dffromfile, _ = at.inputmodel.scan_modeldata(
        modelpath / "model.txt", get_elemabundances=True, printwarningsonly=True
    )
    pltest.assert_frame_equal(dffromfile.collect(), dffromfolder.collect())
