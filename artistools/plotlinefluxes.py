"""Plotting of emission line fluxes and flux ratios."""

import argparse
import json
import math
import re
import typing as t
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import matplotlib.axes as mplax
import matplotlib.colors as mplcolors
import matplotlib.typing as mplt
import numpy as np
import numpy.typing as npt
import polars as pl
from matplotlib.typing import MarkerType

from artistools.atomic import get_ionstring
from artistools.atomic import get_levels
from artistools.atomic import scan_linelist
from artistools.constants import day_to_s
from artistools.constants import EV_to_erg
from artistools.estimators import scan_estimators
from artistools.inputmodel import add_derived_cols_to_modeldata
from artistools.inputmodel import scan_modeldata
from artistools.misc import addarg_axislimits
from artistools.misc import addarg_darkmode
from artistools.misc import addarg_data_output
from artistools.misc import addarg_figscale
from artistools.misc import addarg_legend
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_output
from artistools.misc import addarg_seriesstyle
from artistools.misc import addarg_show
from artistools.misc import addarg_verbose
from artistools.misc import exit_with_error
from artistools.misc import find_reference_data_file
from artistools.misc import get_bin_index_expr
from artistools.misc import get_model_logname
from artistools.misc import get_model_name
from artistools.misc import get_series_label
from artistools.misc import get_series_plotkwargs
from artistools.misc import get_timestep_of_timedays
from artistools.misc import get_timestep_times
from artistools.misc import is_in_range
from artistools.misc import modelpath_cache
from artistools.misc import normalize_path_list
from artistools.misc import output_data
from artistools.misc import parse_cli_args
from artistools.misc import print_detail
from artistools.misc import print_heading
from artistools.misc import print_warning
from artistools.misc import raise_if_frame_paths_repeat
from artistools.misc import resolve_outputfile
from artistools.misc import zopen
from artistools.nltepops import read_nltepops
from artistools.packets import add_derived_columns_lazy
from artistools.packets import addarg_maxpacketfiles
from artistools.packets import scan_packets
from artistools.packets.core import get_relative_error_expr
from artistools.packets.core import NOISY_RELATIVE_ERROR
from artistools.plottools import make_frame_figure
from artistools.plottools import resolve_series_styles
from artistools.plottools import save_figure
from artistools.plottools import set_axis_properties
from artistools.plottools import set_legend

# the Fe II 7155 Å / 12570 Å pair used for the Flörs et al. (2020) ratio comparison
DEFAULT_EMFEATURESEARCH: tuple[tuple[int, ...], ...] = ((26, 2, 7155, 7150, 7160), (26, 2, 12570, 12470, 12670))


def parse_emfeaturesearch(strfeature: str) -> tuple[int | float, ...]:
    """Parse an emission feature given on the command line, e.g. '(26, 2, 7155, 7150, 7160)'."""
    import ast

    try:
        feature = ast.literal_eval(strfeature)
    except (ValueError, SyntaxError) as exc:
        msg = f"Could not parse emission feature {strfeature!r}. Expected e.g. '(26, 2, 7155, 7150, 7160)'"
        raise argparse.ArgumentTypeError(msg) from exc

    # the atomic number, ion stage, and level indices must be integers, but the wavelengths (entries 2 to 4) may be
    # fractional. Exact type checks, because bool is a subclass of int and would otherwise be accepted
    if (
        not isinstance(feature, (tuple, list))
        or not (3 <= len(feature) <= 7)
        or not all(type(x) in {int, float} for x in feature)
        or not all(type(x) is int for x in (*feature[:2], *feature[5:]))
    ):
        msg = (
            f"Emission feature {strfeature!r} must be 3 to 7 numbers:"
            " (atomic_number, ion_stage, feature_wavelength[, lambdamin, lambdamax, lowerlevelindex,"
            " upperlevelindex]), with integer atomic number, ion stage, and level indices"
        )
        raise argparse.ArgumentTypeError(msg)

    return tuple(feature)


class FeatureTuple(t.NamedTuple):
    """A spectral feature: its label and wavelength range, and the line list entries that make it up."""

    colname: str
    featurelabel: str
    approxlambda: float | str
    linelistindices: Sequence[int]
    lowestlambda: float
    highestlambda: float
    atomic_number: int
    ion_stage: int
    upperlevelindices: Sequence[int]
    lowerlevelindices: Sequence[int]


def get_timebins(
    modelpath: Path | str, arr_tstart: Sequence[float] | None, arr_tend: Sequence[float] | None
) -> tuple[Sequence[float], Sequence[float], npt.NDArray[np.floating]]:
    """Return the start, the end, and the mid time in days of each time bin.

    A bin that covers one timestep of the model takes the mid time of that timestep, which is
    logarithmic. A bin that the caller gives covers no single timestep, thus it takes the mean of
    its own two edges.
    """
    arr_tstart_model = get_timestep_times(modelpath, loc="start")
    arr_tend_model = get_timestep_times(modelpath, loc="end")
    if arr_tstart is None:
        arr_tstart = arr_tstart_model
    if arr_tend is None:
        arr_tend = arr_tend_model

    ismodeltimesteps = list(arr_tstart) == arr_tstart_model and list(arr_tend) == arr_tend_model
    arr_tmid = (
        np.array(get_timestep_times(modelpath, loc="mid"))
        if ismodeltimesteps
        else (np.array(arr_tstart) + np.array(arr_tend)) / 2.0
    )

    return arr_tstart, arr_tend, arr_tmid


def get_timebin_expr(timeexpr: pl.Expr, arr_tstart: Sequence[float], arr_tend: Sequence[float]) -> pl.Expr:
    """Return the index of the time bin [tstart, tend) that holds each time, or null for a time in no bin.

    The last bin in time also holds its upper edge. A gap between two bins holds no time, but an end that
    differs from the next start by rounding alone meets that start, e.g. the times of timesteps.out. The
    user can give the bins in any order, thus these rules take the order in time and not the list order.
    """
    # timeorder[k] is the index in the list of the bin that is k-th in time
    timeorder = np.argsort(np.asarray(arr_tstart, dtype=np.float64), kind="stable")
    arr_binedge_start = np.asarray(arr_tstart, dtype=np.float64)[timeorder]
    arr_binedge_end = np.asarray(arr_tend, dtype=np.float64)[timeorder]
    endsmeetnextstart = np.isclose(arr_binedge_end[:-1], arr_binedge_start[1:], rtol=1e-5, atol=0.0)
    arr_binedge_end[:-1][endsmeetnextstart] = arr_binedge_start[1:][endsmeetnextstart]
    if np.any(arr_binedge_start[1:] < arr_binedge_end[:-1]):
        msg = "The time bins overlap, thus a packet in both bins would count in one bin only. Give separate bins"
        raise ValueError(msg)

    # use one bin index on all the edges. A when() test for each bin made one column for each bin
    edges = np.unique(np.concatenate([arr_binedge_start, arr_binedge_end]))
    binofinterval: dict[int, int] = {}
    for listindex, tstart, tend in zip(timeorder.tolist(), arr_binedge_start, arr_binedge_end, strict=True):
        for intervalindex in range(int(np.searchsorted(edges, tstart)), int(np.searchsorted(edges, tend))):
            binofinterval[intervalindex] = listindex

    intervalindex = get_bin_index_expr(timeexpr, edges.tolist())
    return (
        pl
        .when(timeexpr == edges[-1])
        .then(pl.lit(int(timeorder[-1]), dtype=pl.Int32))
        .otherwise(intervalindex.replace_strict(binofinterval, default=None, return_dtype=pl.Int32))
    )


def get_line_luminosities_from_packets(
    emtypecolumn: str,
    emfeatures: Sequence[FeatureTuple],
    modelpath: Path | str,
    maxpacketfiles: int | None = None,
    arr_tstart: Sequence[float] | None = None,
    arr_tend: Sequence[float] | None = None,
) -> pl.DataFrame:
    """Get the emission line luminosities of the requested features vs time.

    The values are luminosities in erg/s. The function does not divide them by 4 pi d^2, because they are for no
    specific observer distance. The
    column {colname}_relnoise of each feature gives the relative Monte Carlo noise sqrt(sum(e^2)) / sum(e) of the
    luminosity. A bin with no packet has no noise value.
    """
    arr_tstart, arr_tend, arr_tmid = get_timebins(modelpath, arr_tstart, arr_tend)
    arr_timedelta = np.array(arr_tend) - np.array(arr_tstart)
    timebin_expr = get_timebin_expr(pl.col("t_arrive_d"), arr_tstart, arr_tend)

    linelistindices_allfeatures = tuple(lineindex for feature in emfeatures for lineindex in feature.linelistindices)

    nprocs_read, dfpackets = scan_packets(
        modelpath=modelpath, maxpacketfiles=maxpacketfiles, packet_type="TYPE_ESCAPE", escape_type="TYPE_RPKT"
    )

    # the lines of the features hold a small part of the packets, thus one collect keeps them in memory and
    # each feature bins the frame there. A lazy plan for each feature would scan the parquet files again
    dfpackets = (
        dfpackets
        .filter(pl.col(emtypecolumn).is_in(linelistindices_allfeatures))
        .with_columns(timebin=timebin_expr)
        .filter(pl.col("timebin").is_not_null())
        .collect()
        .lazy()
    )

    # a bin that holds no packet must still give a row, thus the bin list leads the join
    dftimebins = pl.LazyFrame({"timebin": np.arange(len(arr_tstart), dtype=np.int32), "timedelta_days": arr_timedelta})

    dfluminosities = pl.collect_all([
        dftimebins
        .join(
            dfpackets
            .filter(pl.col(emtypecolumn).is_in(feature.linelistindices))
            .group_by("timebin")
            .agg(e_rf_sum=pl.col("e_rf").sum(), relnoise=get_relative_error_expr(pl.col("e_rf"))),
            on="timebin",
            how="left",
        )
        .sort("timebin")
        .select(
            (pl.col("e_rf_sum").fill_null(0.0) / nprocs_read / (day_to_s * pl.col("timedelta_days"))).alias(
                feature.colname
            ),
            pl.col("relnoise").alias(f"{feature.colname}_relnoise"),
        )
        for feature in emfeatures
    ])

    return pl.concat([pl.DataFrame({"time": arr_tmid}), *dfluminosities], how="horizontal")


def get_shell_volumes_at_1s(modeldata: pl.DataFrame, t_model_s: float) -> npt.NDArray[np.floating]:
    """Return the volume of each cell at a time of 1 s. A cell with rho = 0 holds no atoms, thus its volume is 0.

    The flow is homologous, thus the volume of a cell scales with t^3.
    """
    return (
        modeldata
        .select(pl.when(pl.col("rho") > 0.0).then(pl.col("volume").cast(pl.Float64)).otherwise(0.0))
        .to_series()
        .to_numpy()
        / t_model_s**3
    )


def get_line_luminosities_from_pops(
    emfeatures: Sequence[FeatureTuple],
    modelpath: Path | str,
    arr_tstart: Sequence[float] | None = None,
    arr_tend: Sequence[float] | None = None,
) -> pl.DataFrame:
    """Return each feature's luminosity against time, computed from the NLTE level populations."""
    _arr_tstart, _arr_tend, arr_tmid = get_timebins(modelpath, arr_tstart, arr_tend)

    # the volume column holds the volume of each cell at the model time for a model of any dimension. A 1D model
    # also has shell velocities, but a 2D or 3D model has none
    lzmodel, modelmeta = scan_modeldata(modelpath)
    modeldata = (
        add_derived_cols_to_modeldata(lzmodel, modelmeta=modelmeta)
        .select("modelgridindex", "volume", "rho")
        .sort("modelgridindex")
        .collect()
    )

    ionlist = [(feature.atomic_number, feature.ion_stage) for feature in emfeatures]
    adata = get_levels(modelpath, ionlist=tuple(ionlist), get_transitions=True)

    shell_volumes_at_1s = get_shell_volumes_at_1s(modeldata, modelmeta["t_model_init_days"] * day_to_s)
    if modelmeta["dimensions"] == 1:
        print_detail(
            "A shell with NLTE populations also takes the volume of the shells inside it with matter and with no"
            " populations. ARTIS writes no NLTE populations for a thick cell (nltepop.cc). A shell with rho = 0"
            " gives no volume"
        )

    timesteps = [get_timestep_of_timedays(modelpath, float(timedays)) for timedays in arr_tmid]
    dftimes = pl.DataFrame({
        "timeindex": range(len(arr_tmid)),
        "timestep": timesteps,
        "t_sec_cubed": [(timedays * day_to_s) ** 3 for timedays in arr_tmid],
    })

    # one read gives the populations of every ion in the time bins, thus each feature filters this frame
    dfnltepops_allions = read_nltepops(modelpath, timestep=sorted(set(timesteps)))

    dictlcdata = {"time": arr_tmid}
    for feature in emfeatures:
        dfnltepops = (
            dfnltepops_allions
            .filter(
                (pl.col("Z") == feature.atomic_number)
                & (pl.col("ion_stage") == feature.ion_stage)
                & pl.col("level").is_in(feature.upperlevelindices)
            )
            .select("timestep", "level", "modelgridindex", "n_NLTE")
            .unique(subset=["timestep", "level", "modelgridindex"], keep="first", maintain_order=True)
        )

        ion = adata.filter((pl.col("Z") == feature.atomic_number) & (pl.col("ion_stage") == feature.ion_stage)).row(
            0, named=True
        )

        # the transition data is the same for every cell and timestep, so look it up once per line. An IndexError
        # here is a missing transition rather than an empty cell, and must not be silently absorbed below
        dftransitions_ion = ion["transitions"].collect()
        A_values = []
        delta_ergs_values = []
        for upperlevelindex, lowerlevelindex in zip(feature.upperlevelindices, feature.lowerlevelindices, strict=False):
            pairA = dftransitions_ion.filter(
                (pl.col("upper") == upperlevelindex) & (pl.col("lower") == lowerlevelindex)
            )["A"]
            if pairA.is_empty():
                msg = f"transitiondata.txt holds no transition from level {upperlevelindex} to level {lowerlevelindex}"
                raise IndexError(msg)
            # ARTIS merges the rows of one pair of levels into one line with the sum of their A values
            A_values.append(pairA.sum())

            delta_ergs_values.append(
                (ion["levels"]["energy_ev"].item(upperlevelindex) - ion["levels"]["energy_ev"].item(lowerlevelindex))
                * EV_to_erg
            )

        dflines = pl.DataFrame({
            "lineindex": range(len(A_values)),
            "level": feature.upperlevelindices[: len(A_values)],
            "A": A_values,
            "delta_ergs": delta_ergs_values,
        })

        for timedays, timestep in zip(arr_tmid, timesteps, strict=True):
            print(f"{feature.approxlambda}A {timedays}d (ts {timestep})")

        dictlcdata[feature.colname] = sum_line_luminosities(
            dfnltepops, dflines, dftimes, shell_volumes_at_1s, fillshellgaps=modelmeta["dimensions"] == 1
        )

    return pl.DataFrame(dictlcdata)


def raise_no_population_error(timestep: int, level: int) -> t.NoReturn:
    """Stop with the message for a line that has no population in any cell at one time."""
    msg = (
        f"The NLTE populations hold no value of the upper level {level} at timestep {timestep} in any cell."
        " ARTIS writes the populations of the NLTE levels alone, at the timesteps of its NLTE output. Give"
        " --timebins-tstart and --timebins-tend that hold such timesteps, and features of lines with an NLTE"
        " upper level"
    )
    raise ValueError(msg)


def sum_line_luminosities_of_cells(
    dfnltepops: pl.DataFrame,
    dflines: pl.DataFrame,
    dftimes: pl.DataFrame,
    shell_volumes_at_1s: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """Return the luminosity of the lines at each time for a 2D or 3D model. A cell with no data adds zero.

    The sum over the cells for each timestep and level comes first, thus the memory holds no row for each time, line,
    and cell. The arguments are those of sum_line_luminosities.
    """
    dtypes = dfnltepops.schema
    dfcellvolumes = pl.DataFrame({
        "modelgridindex": pl.Series(range(len(shell_volumes_at_1s)), dtype=dtypes["modelgridindex"]),
        "volume_at_1s": shell_volumes_at_1s,
    })
    dflevelsums = (
        dfnltepops
        .lazy()
        .filter(pl.col("n_NLTE").is_finite(), pl.col("n_NLTE") >= 0)
        .join(dfcellvolumes.lazy(), on="modelgridindex", how="inner")
        .group_by("timestep", "level")
        .agg(n_times_volume_at_1s=(pl.col("n_NLTE") * pl.col("volume_at_1s")).sum(), cellswithdata=pl.len())
        .collect()
    )
    dfluminosity = (
        dftimes
        .with_columns(pl.col("timestep").cast(dtypes["timestep"]))
        .join(dflines.with_columns(pl.col("level").cast(dtypes["level"])), how="cross")
        .join(dflevelsums, on=["timestep", "level"], how="left")
        .sort("timeindex", "lineindex")
    )

    for timestep, level, cellswithdata in dfluminosity.select("timestep", "level", "cellswithdata").iter_rows():
        if cellswithdata is None:
            raise_no_population_error(timestep, level)
        if cellswithdata < len(shell_volumes_at_1s):
            print(
                f"No data for {len(shell_volumes_at_1s) - cellswithdata} of {len(shell_volumes_at_1s)} cells at"
                f" timestep {timestep} and level {level} (expected for empty cells)"
            )

    dftimeluminosity = (
        dfluminosity
        .with_columns(
            luminosity=pl.col("delta_ergs") * pl.col("A") * pl.col("n_times_volume_at_1s") * pl.col("t_sec_cubed")
        )
        .group_by("timeindex", maintain_order=True)
        .agg(pl.col("luminosity").sum())
    )
    lumdata = np.zeros(dftimes.height, dtype=float)
    lumdata[dftimeluminosity["timeindex"].to_numpy()] = dftimeluminosity["luminosity"].to_numpy()
    return lumdata


def sum_line_luminosities(
    dfnltepops: pl.DataFrame,
    dflines: pl.DataFrame,
    dftimes: pl.DataFrame,
    shell_volumes_at_1s: npt.NDArray[np.floating],
    *,
    fillshellgaps: bool,
) -> npt.NDArray[np.floating]:
    """Return the luminosity of the lines at each time, summed over the lines and the cells.

    dfnltepops gives the population of each upper level (timestep, level, modelgridindex, n_NLTE).
    dflines gives each line (lineindex, level, A, delta_ergs), and dftimes gives each time
    (timeindex, timestep, t_sec_cubed). Each time must have data for at least one cell.

    With fillshellgaps, the cells are the radial shells of a 1D model, in order. A shell with no population data
    then gives its volume to the next shell outward that has data. Thus a thick shell inside the ejecta counts, and
    the outermost shells with no data do not. shell_volumes_at_1s gives zero for a shell with rho = 0, thus such a
    shell gives no volume. The cells of a 2D or 3D model have no radial order. Thus each cell with data counts its
    own volume, and a cell with no data counts nothing.
    """
    if not fillshellgaps:
        return sum_line_luminosities_of_cells(dfnltepops, dflines, dftimes, shell_volumes_at_1s)

    keydtypes = {colname: dfnltepops.schema[colname] for colname in ("timestep", "level", "modelgridindex")}
    dfshells = pl.DataFrame({
        "modelgridindex": pl.Series(range(len(shell_volumes_at_1s)), dtype=keydtypes["modelgridindex"]),
        "shell_volume_at_1s": shell_volumes_at_1s,
    })

    hasdata = (pl.col("n_NLTE").is_finite() & (pl.col("n_NLTE") >= 0)).fill_null(value=False)
    dfcells = (
        dftimes
        .with_columns(pl.col("timestep").cast(keydtypes["timestep"]))
        .join(dflines.with_columns(pl.col("level").cast(keydtypes["level"])), how="cross", maintain_order="left")
        .join(dfshells, how="cross", maintain_order="left")
        .join(dfnltepops, on=["timestep", "level", "modelgridindex"], how="left", maintain_order="left")
        .sort("timeindex", "lineindex", "modelgridindex")
        .with_columns(
            shell_volume=pl.col("shell_volume_at_1s") * pl.col("t_sec_cubed"),
            # the empty shells in front of a shell with data belong to its volume segment
            volumesegment=hasdata.cast(pl.Int32).cum_sum().shift(1, fill_value=0).over("timeindex", "lineindex"),
        )
        .with_columns(effective_volume=pl.col("shell_volume").cum_sum().over("timeindex", "lineindex", "volumesegment"))
    )

    emptycells = (
        dfcells
        .filter(~hasdata)
        .group_by("timeindex", "lineindex", maintain_order=True)
        .agg(pl.col("modelgridindex"), pl.col("timestep").first(), pl.col("level").first(), emptycellcount=pl.len())
    )
    for modelgridindices in emptycells["modelgridindex"]:
        print(f"No data for cells {modelgridindices.to_list()} (expected for empty cells)")

    if not (nocelldata := emptycells.filter(pl.col("emptycellcount") >= len(shell_volumes_at_1s))).is_empty():
        raise_no_population_error(*nocelldata.select("timestep", "level").row(0))

    # a cumulative sum adds the terms in the order of the lines and the cells, as a loop does
    dfluminosity = (
        dfcells
        .filter(hasdata)
        .with_columns(luminosity=pl.col("delta_ergs") * pl.col("A") * pl.col("n_NLTE") * pl.col("effective_volume"))
        .group_by("timeindex", maintain_order=True)
        .agg(pl.col("luminosity").cum_sum().last())
    )

    lumdata = np.zeros(dftimes.height, dtype=float)
    lumdata[dfluminosity["timeindex"].to_numpy()] = dfluminosity["luminosity"].to_numpy()
    return lumdata


def get_closelines(
    modelpath: Path | str,
    atomic_number: int,
    ion_stage: int,
    approxlambdalabel: str | int,
    lambdamin: float | None = None,
    lambdamax: float | None = None,
    lowerlevelindex: int | None = None,
    upperlevelindex: int | None = None,
) -> FeatureTuple:
    """Return the feature made up of one ion's lines matching the given wavelength range and level indices.

    The wavelength range includes its two bounds. A wavelength bound of zero or less, or a level index below zero,
    applies no limit.
    """
    lzdflinelistclosematches = scan_linelist(modelpath).filter(
        pl.col("atomic_number") == atomic_number, pl.col("ion_stage") == ion_stage
    )

    if lambdamin is not None and lambdamin > 0:
        lzdflinelistclosematches = lzdflinelistclosematches.filter(pl.col("lambda_angstroms") >= lambdamin)
    if lambdamax is not None and lambdamax > 0:
        lzdflinelistclosematches = lzdflinelistclosematches.filter(pl.col("lambda_angstroms") <= lambdamax)
    if lowerlevelindex is not None and lowerlevelindex >= 0:
        lzdflinelistclosematches = lzdflinelistclosematches.filter(pl.col("lowerlevelindex") == lowerlevelindex)
    if upperlevelindex is not None and upperlevelindex >= 0:
        lzdflinelistclosematches = lzdflinelistclosematches.filter(pl.col("upperlevelindex") == upperlevelindex)

    dflinelistclosematches = lzdflinelistclosematches.collect()
    if dflinelistclosematches.is_empty():
        msg = (
            f"The line list holds no {get_ionstring(atomic_number, ion_stage)} line for the feature"
            f" {approxlambdalabel} Å (lambdamin {lambdamin}, lambdamax {lambdamax}, lower level {lowerlevelindex},"
            f" upper level {upperlevelindex}). The line list gives vacuum wavelengths"
        )
        raise ValueError(msg)

    colname = f"lum_{get_ionstring(atomic_number, ion_stage, sep='')}_{approxlambdalabel}"
    featurelabel = f"{get_ionstring(atomic_number, ion_stage)} {approxlambdalabel} Å"
    lowestlambda = dflinelistclosematches["lambda_angstroms"].min()
    assert isinstance(lowestlambda, float | np.floating)
    highestlambda = dflinelistclosematches["lambda_angstroms"].max()
    assert isinstance(highestlambda, float | np.floating)

    return FeatureTuple(
        colname=colname,
        featurelabel=featurelabel,
        approxlambda=approxlambdalabel,
        linelistindices=tuple(dflinelistclosematches["lineindex"].to_list()),
        lowestlambda=float(lowestlambda),
        highestlambda=float(highestlambda),
        atomic_number=atomic_number,
        ion_stage=ion_stage,
        upperlevelindices=tuple(dflinelistclosematches["upperlevelindex"].to_list()),
        lowerlevelindices=tuple(dflinelistclosematches["lowerlevelindex"].to_list()),
    )


def get_labelandlineindices(
    modelpath: Path | str, emfeaturesearch: Sequence[t.Any], *, ratio: bool = False
) -> list[FeatureTuple]:
    """Return one feature per search specification in emfeaturesearch."""
    features = get_labelandlineindices_cached(modelpath, tuple(tuple(params) for params in emfeaturesearch))
    if ratio:
        check_ratio_features_share_no_line(features[0], features[1])
    if len({feature.colname for feature in features}) != len(features):
        exit_with_error(
            "Two emission features have the same label",
            "Give each --emfeaturesearch value for the same ion a different feature wavelength",
        )
    return list(features)


@modelpath_cache(maxsize=16)
def get_labelandlineindices_cached(
    modelpath: Path, emfeaturesearch: tuple[tuple[t.Any, ...], ...]
) -> tuple[FeatureTuple, ...]:
    """Return one feature per search specification, and keep them for the next caller.

    The emitting regions plot asks for the features of each model at each epoch, and each search
    reads the line list of the model.
    """
    labelandlineindices = []
    for params in emfeaturesearch:
        feature = get_closelines(modelpath, params[0], params[1], params[2], *params[3:])
        print(
            f"{feature.featurelabel} includes {len(feature.linelistindices)} lines "
            f"[{feature.lowestlambda:.1f} Å, {feature.highestlambda:.1f} Å]"
        )
        labelandlineindices.append(feature)

    return tuple(labelandlineindices)


def plot_floers_model_ratios(axis: mplax.Axes, floersmodelratiopath: Path, args: argparse.Namespace) -> pl.DataFrame:
    """Overplot the NIR/VIS ratios of the Flörs models from a CSV of columns file, epoch, NIR_VIS_ratio.

    Return the drawn points in the form of get_comparison_table, which has no row if the file has no W7 model.
    """
    if not floersmodelratiopath.is_file():
        msg = f"{floersmodelratiopath} not found"
        raise FileNotFoundError(msg)

    # the 263 d epoch is excluded because those models were not run to that epoch with the same setup
    dffloers = (
        pl
        .read_csv(floersmodelratiopath, glob=False)
        .filter(pl.col("epoch").cast(pl.Int32) != 263)
        .with_columns(
            modelname=pl
            .col("file")
            .str.replace("fig-nne_Te_allcells-", "", literal=True)
            .str.replace(r"-\d+d\.txt$", "")
        )
    )

    # the modelname column also holds the sub-Chandrasekhar variants (subch, subch_shen2018,
    # subch_shen2018_electronlossboost{4,8,12}x), but only W7 is overplotted
    dfmodel = dffloers.filter(pl.col("modelname") == "w7").sort("epoch")
    if dfmodel.is_empty():
        print_warning(f"No rows for Flörs model w7 in {floersmodelratiopath}")
        # an empty frame of the comparison schema concatenates with the other comparison series
        return get_comparison_table("Flörs W7", [], [])

    axis.plot(
        dfmodel["epoch"].to_list(),
        dfmodel["NIR_VIS_ratio"].to_list(),
        color=args.color[0] if args.color else None,
        label="Flörs W7",
        marker="+",
        markersize=10,
        markeredgewidth=2,
        lw=0,
        alpha=0.8,
    )
    return get_comparison_table("Flörs W7", dfmodel["epoch"].to_list(), dfmodel["NIR_VIS_ratio"].to_list())


def add_ratio_noise(dflcdata: pl.DataFrame, featurecolnames: Sequence[str]) -> pl.DataFrame:
    """Add the relative Monte Carlo noise of the ratio of two features, and log the method and each noisy time.

    A ratio of two independent sums has the relative noise sqrt(r1^2 + r2^2), where r1 and r2 are the relative noises
    of the sums. A table with no noise column, e.g. from --frompops, stays the same.
    """
    noisecolumns = [f"{colname}_relnoise" for colname in featurecolnames]
    if not set(noisecolumns) <= set(dflcdata.columns):
        return dflcdata

    # the + of an expression gives null when one noise is null. pl.sum_horizontal leaves out a null
    dflcdata = dflcdata.with_columns(
        fratio_relnoise=sum((pl.col(column) ** 2 for column in noisecolumns), start=pl.lit(0.0)).sqrt()
    )
    print(
        "  Noise: the relative Monte Carlo noise of a feature is sqrt(Σ e²) / Σ e over its packet energies e. The noise"
        " of the ratio is the root of the sum of the squares of the two noises"
    )
    noisytimes = dflcdata.filter(pl.col("fratio_relnoise") > NOISY_RELATIVE_ERROR)["time"].to_list()
    if noisytimes:
        print_warning(
            f"The ratio has a relative noise above {NOISY_RELATIVE_ERROR:.0%} at {len(noisytimes)} of"
            f" {dflcdata.height} times, e.g. {noisytimes[0]:.1f} d. Read more packet files, or give wider time bins"
        )
    return dflcdata


def check_ratio_features_share_no_line(feature0: FeatureTuple, feature1: FeatureTuple) -> None:
    """Stop the command if the two features of the ratio share a line.

    A packet of a shared line counts in both luminosities. Thus the two sums are not independent, and the ratio and its
    noise are not correct, e.g. two identical features give a ratio of 1 and a noise above 0.
    """
    sharedlines = set(feature0.linelistindices) & set(feature1.linelistindices)
    if sharedlines:
        exit_with_error(
            f"The features {feature0.featurelabel} and {feature1.featurelabel} of the ratio share {len(sharedlines)}"
            " lines, thus a packet of such a line counts in both luminosities",
            "Give the first two --emfeaturesearch values wavelength ranges with no common line",
        )


def get_comparison_table(series: str, time_days: Sequence[float], fratios: Sequence[float]) -> pl.DataFrame:
    """Return the points of one comparison series of the line ratio plot, e.g. a fit of observations."""
    return pl.DataFrame(
        {"series": series, "time": time_days, "fratio": fratios},
        schema={"series": pl.String, "time": pl.Float64, "fratio": pl.Float64},
    )


def make_luminosity_ratio_plot(args: argparse.Namespace) -> None:
    """Plot the luminosity ratio of pairs of spectral features against time, and save the figure."""
    fig, axesgrid = make_frame_figure(args, rows=1, sharey=False)
    axes = axesgrid[:, 0]
    axis = axes[0]
    axis.set_yscale("log")

    tmin = math.inf
    tmax = -math.inf
    plotteddata: list[pl.DataFrame] = []
    dfcomparisons: list[pl.DataFrame] = []
    tablemodelnames: set[str] = set()

    for modelindex, (modelpath, modellabel) in enumerate(zip(args.modelpath, args.label, strict=True)):
        print_heading(get_model_logname(modelpath, modellabel))

        emfeatures = get_labelandlineindices(modelpath, tuple(args.emfeaturesearch), ratio=True)

        dflcdata = (
            get_line_luminosities_from_pops(
                emfeatures, modelpath, arr_tstart=args.timebins_tstart, arr_tend=args.timebins_tend
            )
            if args.frompops
            else get_line_luminosities_from_packets(
                args.emtypecolumn,
                emfeatures,
                modelpath,
                maxpacketfiles=args.maxpacketfiles,
                arr_tstart=args.timebins_tstart,
                arr_tend=args.timebins_tend,
            )
        )

        dflcdata = dflcdata.with_columns(fratio=pl.col(emfeatures[1].colname) / pl.col(emfeatures[0].colname))
        # fratio divides the second feature by the first, thus a later feature takes no part in its noise
        dflcdata = add_ratio_noise(dflcdata, [emfeatures[0].colname, emfeatures[1].colname])
        axis.set_ylabel(
            r"F$_{\mathrm{" + emfeatures[1].featurelabel + r"}}$ / F$_{\mathrm{" + emfeatures[0].featurelabel + r"}}$"
        )

        print(dflcdata)

        seriesplotkwargs = get_series_plotkwargs(args, modelindex)
        # the legend takes the label of main, which names a series with no -label after its model
        seriesplotkwargs.pop("label", None)
        plotkwargs: dict[str, t.Any] = {
            "marker": "x",
            # the markers have no line between them unless -linestyle gives one
            "linewidth": 1.0 if "linestyle" in seriesplotkwargs else 0,
            "markersize": 10,
            "markeredgewidth": 2,
            "alpha": 0.8,
            "fillstyle": "none",
            **seriesplotkwargs,
        }

        if "fratio_relnoise" in dflcdata.columns:
            # check_ratio_features_share_no_line makes the packets of the two features differ, thus their noises add
            # in quadrature
            axis.errorbar(
                dflcdata["time"],
                dflcdata["fratio"],
                yerr=(dflcdata["fratio"] * dflcdata["fratio_relnoise"].fill_null(np.nan)).to_numpy(),
                label=modellabel,
                elinewidth=1.0,
                capsize=0,
                **plotkwargs,
            )
        else:
            axis.plot(dflcdata["time"], dflcdata["fratio"], label=modellabel, **plotkwargs)

        tablemodelname = get_model_name(modelpath)
        if tablemodelname in tablemodelnames:
            # two models can have the same name, and the join of their columns stopped with a repeated column
            tablemodelname = f"{tablemodelname}_{modelindex}"
            print_warning(f"The data table gives the column of {modelpath} the model name {tablemodelname}")
        tablemodelnames.add(tablemodelname)
        plotteddata.append(
            dflcdata.select(
                "time", "fratio", *(["fratio_relnoise"] if "fratio_relnoise" in dflcdata.columns else [])
            ).rename(
                {"fratio": f"fratio_{tablemodelname}", "fratio_relnoise": f"fratio_relnoise_{tablemodelname}"},
                strict=False,
            )
        )

        tmin = min(tmin, dflcdata.select(pl.col("time").min()).item())
        tmax = max(tmax, dflcdata.select(pl.col("time").max()).item())

    if args.emfeaturesearch[0][:3] == (26, 2, 7155) and args.emfeaturesearch[1][:3] == (26, 2, 12570):
        axis.set_ylim(0.05, 7)
        arr_tdays = np.linspace(tmin, tmax, 3)
        arr_floersfit = [10 ** (0.0043 * timedays - 1.65) for timedays in arr_tdays]
        for ax in axes:
            ax.plot(arr_tdays, arr_floersfit, color="black", label="Flörs+2020 fit", lw=2.0)
        dfcomparisons.append(get_comparison_table("Flörs+2020 fit", arr_tdays.tolist(), arr_floersfit))

        if args.floersmodelratiofile:
            dfcomparisons.append(plot_floers_model_ratios(axis, Path(args.floersmodelratiofile), args))
    elif args.floersmodelratiofile:
        print_warning("--floersmodelratiofile has no effect, because only the Fe II 7155/12570 ratio plot reads it")
    m18_tdays = np.array([206, 229, 303, 339])
    m18_pew = {(26, 2, 7155): np.array([618, 417, 406, 474]), (28, 2, 7378): np.array([157, 256, 236, 309])}
    if args.emfeaturesearch[1][:3] in m18_pew and args.emfeaturesearch[0][:3] in m18_pew:
        axis.set_ylim(ymax=12)
        arr_fratio = m18_pew[args.emfeaturesearch[1][:3]] / m18_pew[args.emfeaturesearch[0][:3]]
        for ax in axes:
            ax.plot(m18_tdays, arr_fratio, color="black", label="Maguire et al. (2018)", lw=2.0, marker="s")
        dfcomparisons.append(get_comparison_table("Maguire et al. (2018)", m18_tdays.tolist(), arr_fratio.tolist()))

    for ax in axes:
        ax.set_xlabel(r"Time [days]")
        set_legend(ax, args, loc="upper right", frameon=False, handlelength=1, ncol=2, numpoints=1)

    # the x axis of this plot is a time in days, thus -xmin and -xmax give a range of days. This call
    # follows the fixed limits above, thus a limit that the user gave replaces the fixed limit
    set_axis_properties(axes, args)

    args.outputfile = resolve_outputfile(args.outputfile, "linefluxes.pdf")

    if plotteddata and (args.print_data or args.write_data):
        # a fit or an observation has its own times, thus the comparison series go in a second table. Both tables
        # take the times of -xmin and -xmax
        intimerange = is_in_range("time", args.xmin, args.xmax)
        output_data(
            args,
            {
                "": get_plotted_data_table(plotteddata).filter(intimerange),
                "_comparisons": pl.concat(dfcomparisons).filter(intimerange) if dfcomparisons else pl.DataFrame(),
            },
            args.outputfile,
        )

    save_figure(fig, args.outputfile, args=args)


def get_plotted_data_table(plotteddata: Sequence[pl.DataFrame]) -> pl.DataFrame:
    """Return one table with one column of times and one column for each model."""
    dfalldata = plotteddata[0]
    for dfmodel in plotteddata[1:]:
        dfalldata = dfalldata.join(dfmodel, on="time", how="full", coalesce=True)

    return dfalldata.sort("time")


def plot_nne_te_points(
    axis: mplax.Axes,
    serieslabel: str,
    em_log10nne: Sequence[float] | npt.NDArray[np.floating],
    em_Te: Sequence[float] | npt.NDArray[np.floating],
    normtotalpackets: float,
    color: mplt.ColorType,
    marker: MarkerType,
) -> None:
    """Plot the electron density and the temperature of the emitting cells, with a marker size from the packet count."""
    color_adj = [(c + 0.1) / 1.1 for c in mplcolors.to_rgb(color)]
    hitcount: Counter[tuple[float, float]] = Counter(
        zip(np.asarray(em_log10nne, dtype=float).tolist(), np.asarray(em_Te, dtype=float).tolist(), strict=True)
    )

    arr_log10nne = [log10nne for log10nne, _ in hitcount]
    arr_te = [te for _, te in hitcount]
    arr_size = np.sqrt(np.array(list(hitcount.values())) / normtotalpackets * 500) * 10

    alpha = 0.8
    axis.scatter(arr_log10nne, arr_te, s=arr_size, marker=marker, color=color_adj, lw=0, alpha=alpha)

    # make an invisible plot series to appear in the legend with a fixed marker size
    axis.plot([0], [0], marker=marker, markersize=3, color=color_adj, linestyle="None", label=serieslabel, alpha=alpha)


def read_te_nne_refdata(
    refdatafilename: str,
) -> tuple[list[str], npt.NDArray[np.floating], list[dict[str, list[float]]]]:
    """Return the time keys, the times in days, and the points of one file of reference data.

    The file is either in the working folder or in the data folder of the package. The package holds no copy
    of the data, thus the message names the option that plots the model data alone.
    """
    refdatapath = find_reference_data_file(refdatafilename, "data")
    if refdatapath is None:
        exit_with_error(
            f"Could not find the reference data file {refdatafilename}",
            f"Put {refdatafilename} in the working folder, or give --norefdata to plot the model data alone",
        )

    with zopen(refdatapath, encoding="utf-8") as refdatafile:
        te_nne: dict[str, dict[str, list[float]]] = json.load(refdatafile)
    # the keys are strings and not floats, thus the sort takes a key function
    refdatakeys = sorted(te_nne, key=float)
    print(f"{refdatafilename} data available for times: {refdatakeys}")

    return refdatakeys, np.array([float(timekey) for timekey in refdatakeys]), [te_nne[key] for key in refdatakeys]


def get_emission_columns(dfpackets: pl.LazyFrame, emtypecolumn: str) -> tuple[str, str]:
    """Return the timestep column and the cell column of the emission that emtypecolumn selects.

    The cell and the timestep must come from the same event. The last interaction (em) and the last thermal
    emission (trueem) of a packet can be in different cells and in different timesteps. A packets file that does
    not give both the time and the cell of the thermal emission gives the timestep and the cell of the last
    interaction.
    """
    if emtypecolumn == "emissiontype":
        return "em_timestep", "em_modelgridindex"

    # add_derived_columns_lazy adds emtrue_timestep from trueem_time. It adds emtrue_modelgridindex from the
    # position of the thermal emission, or from its velocity for a 1D model
    columnnames = dfpackets.collect_schema().names()
    if missing := [column for column in ("emtrue_timestep", "emtrue_modelgridindex") if column not in columnnames]:
        print_warning(
            f"The packets give no {' and no '.join(missing)} of the thermal emission, thus the timestep and the cell"
            " come from the last interaction"
        )
        return "em_timestep", "em_modelgridindex"

    return "emtrue_timestep", "emtrue_modelgridindex"


def get_emitting_regions_data(
    modelpath: Path, args: argparse.Namespace
) -> dict[tuple[int, str], dict[str, npt.NDArray[np.floating]]]:
    """Return the electron density and the temperature of the cells that emit each feature in each time bin."""
    emfeatures = get_labelandlineindices(modelpath, tuple(args.emfeaturesearch))

    linelistindices_allfeatures = tuple(lineindex for feature in emfeatures for lineindex in feature.linelistindices)

    _nprocs_read, dfpackets = scan_packets(
        modelpath=modelpath, maxpacketfiles=args.maxpacketfiles, packet_type="TYPE_ESCAPE", escape_type="TYPE_RPKT"
    )

    dfpackets = add_derived_columns_lazy(
        dfpackets.filter(pl.col(args.emtypecolumn).is_in(linelistindices_allfeatures)), modelpath=modelpath
    )

    em_tscolumn, em_mgicolumn = get_emission_columns(dfpackets, args.emtypecolumn)

    dfestimators = (
        scan_estimators(modelpath=modelpath, verbose=args.verbose)
        .select(["timestep", "modelgridindex", "Te", "nne"])
        .drop_nulls()
        .rename({"timestep": em_tscolumn, "modelgridindex": em_mgicolumn, "Te": "em_Te", "nne": "em_nne"})
    ).with_columns(em_log10nne=pl.col("em_nne").log10())

    dfpackets = dfpackets.join(dfestimators, on=[em_tscolumn, em_mgicolumn], how="inner", maintain_order="left")

    # one collect gives all the time bins and features, then the loop filters the eager frame
    dfpackets_collected = dfpackets.select("t_arrive_d", args.emtypecolumn, "em_log10nne", "em_Te").collect()

    # each time bin has its own figure, thus two bins can overlap. A bin is half open as in the flux plot, thus
    # a packet on the edge of two adjacent bins counts in one of them
    emdata: dict[tuple[int, str], dict[str, npt.NDArray[np.floating]]] = {}
    for binindex, (tstart, tend) in enumerate(zip(args.timebins_tstart, args.timebins_tend, strict=True)):
        dfpackets_timebin = dfpackets_collected.filter(pl.col("t_arrive_d").is_between(tstart, tend, closed="left"))
        for feature in emfeatures:
            dfpackets_selected = dfpackets_timebin.filter(pl.col(args.emtypecolumn).is_in(feature.linelistindices))
            emdata[binindex, feature.colname] = {
                "em_log10nne": dfpackets_selected["em_log10nne"].to_numpy(),
                "em_Te": dfpackets_selected["em_Te"].to_numpy(),
            }

    return emdata


def format_label_fields(template: str, **fields: t.Any) -> str:
    """Return the template with each field of these names replaced, e.g. {timeavg} or {timeavg:.0f}.

    A label can hold LaTeX braces, e.g. $M_{ej}$, which str.format reads as a field. Thus only the named
    fields change, and every other brace stays.
    """

    def replace_field(match: re.Match[str]) -> str:
        return format(fields[match["name"]], match["spec"] or "")

    fieldnames = "|".join(re.escape(name) for name in fields)
    return re.sub(rf"\{{(?P<name>{fieldnames})(?::(?P<spec>[^{{}}]*))?\}}", replace_field, template)


def set_emitting_regions_limits(
    axis: mplax.Axes,
    emdata_all: Sequence[dict[tuple[int, str], dict[str, npt.NDArray[np.floating]]]],
    binindex: int,
    args: argparse.Namespace,
) -> None:
    """Set the limits of the emitting regions plot, which grow to show all the points of the time bin.

    The default limits are the range of the reference data of Flörs et al. (2020). --ymin and --ymax set the
    temperature range. The x axis gives the log of the electron density, thus --xmin and --xmax, which give a time
    in days, do not apply.
    """
    allpoints = [
        emdata[key] for emdata in emdata_all for key in emdata if key[0] == binindex and len(emdata[key]["em_Te"]) > 0
    ]
    log10nne = np.concatenate([[4.5, 7.15], *(points["em_log10nne"] for points in allpoints)])
    te = np.concatenate([[3000.0, 10000.0], *(points["em_Te"] for points in allpoints)])
    axis.set_xlim(float(np.min(log10nne)), float(np.max(log10nne)))
    axis.set_ylim(
        args.ymin if args.ymin is not None else float(np.min(te)),
        args.ymax if args.ymax is not None else float(np.max(te)),
    )


def get_emitting_region_table(
    modelpath: str | None,
    label: str,
    feature: str,
    time_days: float,
    log10nne: Sequence[float] | npt.NDArray[np.floating],
    te: Sequence[float] | npt.NDArray[np.floating],
) -> pl.DataFrame:
    """Return the drawn points of one series of the emitting regions, e.g. the packets of a feature or a reference.

    A feature with no packet gives an empty frame, thus the schema gives the types of the columns. Two models can
    have one label, thus the model path identifies the model. A reference curve has no model path.
    """
    return pl.DataFrame(
        {
            "modelpath": modelpath,
            "label": label,
            "feature": feature,
            "time_days": time_days,
            "log10nne": np.asarray(log10nne, dtype=np.float64),
            "Te": np.asarray(te, dtype=np.float64),
        },
        schema={
            "modelpath": pl.String,
            "label": pl.String,
            "feature": pl.String,
            "time_days": pl.Float64,
            "log10nne": pl.Float64,
            "Te": pl.Float64,
        },
    )


def get_emitting_region_files(template: Path, times_days: Sequence[float], filetag: str) -> list[Path]:
    """Give each bin a separate file, even if two mid times give the same name."""
    paths = [Path(format_label_fields(str(template), timeavg=tmid, modeltag=filetag)) for tmid in times_days]
    if len(times_days) > 1 and "{timeavg" not in str(template):
        distincttimes = set(times_days)
        ndecimals = next(
            (n for n in range(1, 7) if len({f"{t:.{n}f}" for t in distincttimes}) == len(distincttimes)), 6
        )
        paths = [
            path.with_stem(f"{path.stem}_{tmid:.{ndecimals}f}d") for path, tmid in zip(paths, times_days, strict=True)
        ]
        counts = Counter(paths)
        paths = [
            path.with_stem(f"{path.stem}_bin{index}") if counts[path] > 1 else path
            for index, path in enumerate(paths, start=1)
        ]
    raise_if_frame_paths_repeat(paths, hint="Give -o a folder or a name without {timeavg}")
    return paths


def make_emitting_regions_plot(args: argparse.Namespace) -> None:
    """Plot the electron density and the temperature of the cells that emit each feature, and save the figure.

    --print-data and --write-data give one row for each packet in each figure. Each row holds the log10nne and the Te of
    the cell that emitted the packet. The points of each reference curve have the feature "reference".
    """
    refdatafilenames: list[str] = [] if args.norefdata else ["floers_te_nne.json"]
    refdatalabels = ["Flörs+2020"]
    refdatacolors = ["0.0", "C1", "C2", "C4"]
    refdata = [read_te_nne_refdata(refdatafilename) for refdatafilename in refdatafilenames]

    # the flux plot takes the same mid times, e.g. the logarithmic mid time of a timestep of the model
    times_days: list[float] = get_timebins(args.modelpath[0], args.timebins_tstart, args.timebins_tend)[2].tolist()

    print(f"Chosen times: {times_days}")

    args.outputfile = resolve_outputfile(args.outputfile, "emittingregions.pdf")
    filetag = "_".join(tag for tag in args.modeltag if tag) or "all"
    outputfiles = get_emitting_region_files(args.outputfile, times_days, filetag)

    emdata_all = []
    for modelpath, modellabel in zip(args.modelpath, args.label, strict=False):
        print(f"Getting packets/nne/Te data for ARTIS model: '{get_model_logname(modelpath, modellabel)}'")
        emdata_all.append(get_emitting_regions_data(modelpath, args))

    # each time bin writes its own data file, and the standard output gets one table of all the bins at the end. A
    # table for each bin gave a JSON document for each bin, which a parser of JSON refused
    printedpoints: list[pl.DataFrame] = []
    for binindex, (tmid, outputfile) in enumerate(zip(times_days, outputfiles, strict=True)):
        print(f"  Plot at {tmid} days")

        fig, axesgrid = make_frame_figure(args, rows=1, aspect=0.955, sharex=False, sharey=False)
        axis = axesgrid[0][0]
        assert isinstance(axis, mplax.Axes)

        dfpoints: list[pl.DataFrame] = []
        # the table has one row for each packet, which a large model has millions of, thus only a data output makes it
        makestable = args.print_data or args.write_data
        for refdataindex, (refdatakeys, refdatatimes, refdatapoints) in enumerate(refdata):
            timeindex = int(np.abs(refdatatimes - tmid).argmin())
            timeindexb = int(np.abs(refdatatimes - tmid - 50).argmin())
            drawncurves = [(timeindex, refdatacolors[refdataindex])]
            if timeindexb != timeindex:
                drawncurves.append((timeindexb, "0.4"))
            for drawnindex, colour in drawncurves:
                reflabel = f"{refdatalabels[refdataindex]} +{refdatakeys[drawnindex]}d"
                axis.plot(
                    refdatapoints[drawnindex]["ne"],
                    refdatapoints[drawnindex]["temp"],
                    color=colour,
                    lw=2,
                    label=reflabel,
                )
                if makestable:
                    dfpoints.append(
                        get_emitting_region_table(
                            None,
                            reflabel,
                            "reference",
                            float(refdatatimes[drawnindex]),
                            refdatapoints[drawnindex]["ne"],
                            refdatapoints[drawnindex]["temp"],
                        )
                    )

        for modelindex, emdata in enumerate(emdata_all):
            emfeatures = get_labelandlineindices(args.modelpath[modelindex], tuple(args.emfeaturesearch))
            label = format_label_fields(
                args.label[modelindex], timeavg=tmid, modeltag=args.modeltag[modelindex] or "all"
            )
            if makestable:
                dfpoints.extend(
                    get_emitting_region_table(
                        str(args.modelpath[modelindex]),
                        label,
                        feature.colname,
                        tmid,
                        emdata[binindex, feature.colname]["em_log10nne"],
                        emdata[binindex, feature.colname]["em_Te"],
                    )
                    for feature in emfeatures
                )

            em_log10nne = np.concatenate([emdata[binindex, feature.colname]["em_log10nne"] for feature in emfeatures])
            em_Te = np.concatenate([emdata[binindex, feature.colname]["em_Te"] for feature in emfeatures])

            normtotalpackets = len(em_log10nne) * 8.0
            plot_nne_te_points(axis, label, em_log10nne, em_Te, normtotalpackets, args.color[modelindex], marker="s")

        # each time bin has its own figure, thus each figure needs its own legend
        set_legend(axis, args, loc="best", frameon=False, handlelength=1, borderpad=0, numpoints=1, markerscale=2.5)

        set_emitting_regions_limits(axis, emdata_all, binindex, args)

        axis.set_xlabel(r"log$_{10}$(n$_{\mathrm{e}}$ [cm$^{-3}$])")
        axis.set_ylabel(r"Electron Temperature [K]")

        dfbinpoints = pl.concat(dfpoints) if dfpoints else pl.DataFrame()
        output_data(argparse.Namespace(**(vars(args) | {"print_data": False})), {"": dfbinpoints}, outputfile)
        if not dfbinpoints.is_empty():
            printedpoints.append(
                dfbinpoints.with_columns(figure_time_days=pl.lit(tmid), figure_bin=pl.lit(binindex + 1))
            )
        save_figure(fig, outputfile, args=args)

    output_data(
        argparse.Namespace(**(vars(args) | {"write_data": False})),
        {"": pl.concat(printedpoints) if printedpoints else pl.DataFrame()},
        args.outputfile,
    )


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_modelpath(
        parser,
        positional=True,
        multiplepaths=True,
        default=[],
        helptext="Paths of the ARTIS models with spec.out or packets files",
    )

    addarg_seriesstyle(parser, colordefault=[f"C{i}" for i in range(10)])

    addarg_legend(parser)
    addarg_show(parser)
    addarg_darkmode(parser)
    addarg_verbose(parser)

    parser.add_argument("-modeltag", default=[], nargs="*", help="A list of model tags for file names")

    addarg_maxpacketfiles(parser)

    parser.add_argument(
        "-emfeaturesearch",
        default=list(DEFAULT_EMFEATURESEARCH),
        nargs="*",
        type=parse_emfeaturesearch,
        help=(
            "Emission features as (atomic_number, ion_stage, feature_wavelength, lower_wavelength, upper_wavelength,"
            " lowerlevelindex, upperlevelindex) tuples, e.g. '(26, 2, 7155, 7150, 7160)' for the Fe II 7155 Å"
            " feature. The last four values are optional. A feature takes the lines of the ion from lower_wavelength"
            " to upper_wavelength. This range includes the two bounds. A wavelength of zero or less, or a level index"
            " below zero, applies no limit. The flux ratio plot needs at least two features"
        ),
    )

    parser.add_argument(
        "--frompops", action="store_true", help="Sum up internal emissivity instead of outgoing packets"
    )

    parser.add_argument(
        "-floersmodelratiofile",
        type=Path,
        default=None,
        help=(
            "The path to a CSV of Flörs model NIR/VIS ratios (columns: file, epoch, NIR_VIS_ratio) to overplot on the"
            " Fe II 7155/12570 ratio plot"
        ),
    )

    parser.add_argument(
        "--use_lastemissiontype",
        action="store_true",
        help="Tag packets by their last scattering rather than thermal emission type",
    )

    # the x axis of this command is a time in days, thus it takes no wavelength aliases
    addarg_axislimits(
        parser,
        xmindefault=None,
        xmaxdefault=None,
        xminhelp="Plot range: minimum time in days (default: the data range)",
        xmaxhelp="Plot range: maximum time in days (default: the data range)",
    )

    parser.add_argument(
        "-timebins_tstart",
        default=None,
        nargs="*",
        type=float,
        help="Time bin start values in days. Defaults to the model timestep starts",
    )

    parser.add_argument(
        "-timebins_tend",
        default=None,
        nargs="*",
        type=float,
        help="Time bin end values in days. Defaults to the model timestep ends",
    )

    addarg_figscale(parser)

    addarg_data_output(parser)

    parser.add_argument(
        "--plotemittingregions",
        action="store_true",
        help=(
            "Plot conditions where flux line is emitted. The plot shows the reference data of floers_te_nne.json,"
            " which the package does not hold. Put that file in the working folder, or give --norefdata"
        ),
    )

    parser.add_argument(
        "--norefdata",
        action="store_true",
        help="Plot the emitting regions without the reference data of Flörs et al. (2020)",
    )

    addarg_output(
        parser, kind="file", helptext="Path/filename for the plot file. The suffix sets the format, e.g. .pdf or .png"
    )


def resolve_plot_args(args: argparse.Namespace) -> None:
    """Give args the values that the plot reads.

    The values are:

    - the paths;
    - the styles;
    - the emission features;
    - the time bins.
    """
    args.modelpath = normalize_path_list(args.modelpath)

    args.color = resolve_series_styles(
        args, [False] * len(args.modelpath), args.color, "label", "modeltag", "linestyle", "linewidth", "dashes"
    )

    args.emtypecolumn = "emissiontype" if args.use_lastemissiontype else "trueemissiontype"

    args.emfeaturesearch = [parse_emfeaturesearch(f) if isinstance(f, str) else tuple(f) for f in args.emfeaturesearch]
    # the emitting regions plot shows each feature by itself, thus it needs only one feature
    if args.plotemittingregions and not args.emfeaturesearch:
        msg = "The emitting regions plot needs at least one emission feature, but got none"
        raise ValueError(msg)
    if not args.plotemittingregions and len(args.emfeaturesearch) < 2:
        msg = f"At least two emission features are needed for a flux ratio, but got {len(args.emfeaturesearch)}"
        raise ValueError(msg)
    if args.plotemittingregions and args.frompops:
        msg = (
            "--plotemittingregions takes the cells of the packets that each feature emits, and --frompops reads no"
            " packets. Remove one of the two options"
        )
        raise ValueError(msg)

    if (args.timebins_tstart is None) != (args.timebins_tend is None):
        msg = "timebins_tstart and timebins_tend must be given together"
        raise ValueError(msg)

    if args.timebins_tstart is not None and len(args.timebins_tstart) != len(args.timebins_tend):
        msg = (
            f"timebins_tstart has {len(args.timebins_tstart)} values but timebins_tend has"
            f" {len(args.timebins_tend)}. They must match"
        )
        raise ValueError(msg)

    for tstart, tend in zip(args.timebins_tstart or (), args.timebins_tend or (), strict=True):
        if tstart >= tend:
            msg = f"The time bin from {tstart:g} to {tend:g} days must start before it ends"
            raise ValueError(msg)

    if args.plotemittingregions:
        if args.xmin is not None or args.xmax is not None:
            print_warning(
                "--xmin and --xmax have no effect, because they give a time in days, and the horizontal axis of"
                " --plotemittingregions is the electron density"
            )
        if args.floersmodelratiofile:
            print_warning("--floersmodelratiofile has no effect, because --plotemittingregions plots no flux ratio")

    if args.plotemittingregions and args.timebins_tstart is None:
        # this plot needs concrete time bins, so fall back to the first model's timesteps. The flux ratio plot
        # leaves them as None, which makes each model use its own timesteps
        # copy the lists, because get_timestep_times() is lru_cached
        args.timebins_tstart = get_timestep_times(args.modelpath[0], loc="start").copy()
        args.timebins_tend = get_timestep_times(args.modelpath[0], loc="end").copy()

    args.label = [
        get_series_label(args.label, index, get_model_name(modelpath)) for index, modelpath in enumerate(args.modelpath)
    ]


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Plot line flux ratios for comparisons to Floers."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)
    resolve_plot_args(args)

    if args.plotemittingregions:
        make_emitting_regions_plot(args)
    else:
        make_luminosity_ratio_plot(args)
