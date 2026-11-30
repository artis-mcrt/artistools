"""Compute the Sobolev opacities of the lines in the ejecta from the estimators and the atomic data."""

import argparse
import math
import re
import typing as t
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

import polars as pl
import polars.selectors as cs

from artistools.atomic import get_ionstring
from artistools.atomic import get_kept_level_counts
from artistools.atomic import get_kept_levels
from artistools.atomic import get_levels
from artistools.atomic import get_single_level_top_ion_stages
from artistools.constants import angstroms_per_cm
from artistools.constants import c_ang_per_s
from artistools.constants import C_cm_per_s
from artistools.constants import day_to_s
from artistools.constants import h_erg_s
from artistools.constants import K_B_erg_per_K
from artistools.constants import K_B_ev_per_K
from artistools.estimators import scan_estimators
from artistools.misc import format_range_list
from artistools.misc import get_artis_option
from artistools.misc import get_artis_source_text
from artistools.misc import get_bin_index_expr
from artistools.misc import get_npts_model
from artistools.misc import on_model_host
from artistools.misc import print_detail
from artistools.misc import print_warning
from artistools.misc import resolve_modelpath
from artistools.rustext import sum_binned_line_opacities

HCLIGHTOVERFOURPI = h_erg_s * C_cm_per_s / 4 / math.pi


# the caps of tau_sobolev of the capped line-binned opacities, if the caller gives no caps
DEFAULT_TAUCAPS: t.Final = (1.0,)


# the estimator columns that can give the excitation temperature T_exc of the LTE level populations
EXCITATIONTEMPERATURE_NAMES: t.Final = MappingProxyType({
    "TJ": "the temperature of the mean intensity J",
    "Te": "the electron temperature",
})


# sum_binned_line_opacities() gives each group of 32 cells to a thread, thus a batch of 4096 cells gives each
# core work. A batch has one row for each cell and bin, and 4096 cells of 1200 bins took 0.8 GB. 4096 cells of
# the 4998 bins of ejectaopacity took 3.6 GB, thus a batch of more bins holds fewer cells
CELLSPERBATCH = 4096


ROWSPERBATCH = CELLSPERBATCH * 1200

# the files of the copy of the ARTIS source code that can define the expansion opacity bins, in the order of the search
EXPOPAC_SOURCE_FILES: t.Final = ("rpkt.h", "rpkt.cc")


class OpacityLines(t.NamedTuple):
    """The levels and the binned lines of the ions that the estimators hold, for all the cells of a model."""

    ionstrs: list[str]
    """The ion of each ionindex in dflevels."""

    dflevels: pl.DataFrame
    """The levels of all the ions, with the ionindex, the statistical weight, and the energy of each level."""

    dflines: pl.DataFrame
    """The lines in the wavelength range, in the order of the upper level and then the lower level.

    lower and upper give the row of each level in dflevels. The Sobolev optical depth of a line is
    pop_lower * sobolev_lower - pop_upper * sobolev_upper.
    """


def format_taucap(taucap: float) -> str:
    """Return the shortest text that gives the cap again, e.g. "1", "0.1", or "1234567".

    The :g format keeps six significant digits, thus 1234567 and 1234568 gave one column name.
    """
    return repr(float(taucap)).removesuffix(".0")


def get_capped_column(taucap: float) -> str:
    """Return the name of the column of the line-binned opacity with each tau_sobolev capped at taucap."""
    return f"linebinned_cap{format_taucap(taucap)}"


def get_capped_columns(taucaps: Sequence[float]) -> dict[str, float]:
    """Return the cap of each capped column, in the order of the caps.

    Two equal caps give one column, because a dataframe cannot hold two columns with one name.
    """
    return {get_capped_column(taucap): taucap for taucap in taucaps}


def get_opacity_columns(taucaps: Sequence[float]) -> list[str]:
    """Return the names of the opacity columns.

    exopac is the expansion opacity. linebinned is the sum of tau_sobolev. Each capped column caps each tau_sobolev
    at one value of taucaps.
    """
    return ["exopac", "linebinned", *get_capped_columns(taucaps)]


def get_expopac_grid(modelpath: Path | str) -> tuple[float, float, float] | None:
    """Return the minimum, the maximum, and the width of the expansion opacity bins of ARTIS in Angstroms.

    The values come from rpkt.h in the artis folder of the model. That folder holds a copy of the ARTIS source code
    that the model used. The ARTIS versions of early 2026 define the values in rpkt.cc, thus that file is the second
    choice. A model with no such file, or a file with no expopac constants, gives None.

    on_model_host finds a remote path only in a Path argument, thus a str path becomes a Path first.
    """
    return read_expopac_grid(resolve_modelpath(modelpath))


@on_model_host
def read_expopac_grid(modelpath: Path) -> tuple[float, float, float] | None:
    """Return the result of get_expopac_grid for a model path. The read runs on the host of a remote model."""
    for filename in EXPOPAC_SOURCE_FILES:
        sourcetext = get_artis_source_text(modelpath, filename)
        if sourcetext is None:
            continue
        values = dict(re.findall(r"expopac_(lambdamin|lambdamax|deltalambda)\s*=\s*([-+0-9.eE]+)", sourcetext))
        if set(values) == {"lambdamin", "lambdamax", "deltalambda"}:
            return float(values["lambdamin"]), float(values["lambdamax"]), float(values["deltalambda"])
    return None


def get_expopac_bin_edges(lambdamin: float, lambdamax: float, deltalambda: float) -> list[float]:
    """Return the edges of the expansion opacity bins of ARTIS in Angstroms.

    ARTIS truncates (lambdamax - lambdamin) / deltalambda to the number of bins. Thus the last bin ends at or below
    lambdamax, and get_lambda_bin_edges can give one bin more than ARTIS.
    """
    numbins = int((lambdamax - lambdamin) / deltalambda + 1e-9)
    if numbins < 1:
        msg = (
            f"The wavelength range {lambdamin:g} to {lambdamax:g} Angstroms holds no bin of width {deltalambda:g}"
            " Angstroms"
        )
        raise ValueError(msg)
    return [lambdamin + i * deltalambda for i in range(numbins + 1)]


def get_lambda_bin_edges(lambdamin: float, lambdamax: float, deltalambda: float) -> list[float]:
    """Return the edges of the wavelength bins in Angstroms.

    The last bin ends at lambdamax. If the range does not hold a whole number of bins, the last bin ends
    above lambdamax, thus the bins cover the full range.
    """
    if lambdamax <= lambdamin or deltalambda <= 0.0:
        msg = (
            f"The wavelength range {lambdamin:g} to {lambdamax:g} Angstroms holds no bin of width {deltalambda:g}"
            " Angstroms"
        )
        raise ValueError(msg)

    # int() of 999.9999999999999 is 999, thus the tolerance keeps a range of whole bins whole
    numbins = math.ceil((lambdamax - lambdamin) / deltalambda - 1e-9)
    return [lambdamin + i * deltalambda for i in range(numbins + 1)]


def get_opacity_lines(
    adata: pl.DataFrame, estimatorcolumns: Sequence[str], lambda_bin_edges: list[float], time_days: float
) -> OpacityLines:
    """Return the levels and the lines of each ion that the estimators give a population for.

    The lines do not depend on a cell, thus the command prepares them one time for all the cells.
    """
    sobolevfactor = HCLIGHTOVERFOURPI * time_days * day_to_s
    ionstrs: list[str] = []
    levelframes: list[pl.DataFrame] = []
    lineframes: list[pl.LazyFrame] = []
    levelcount = 0
    for Z, ion_stage, dflevels, dftransitions in adata.select("Z", "ion_stage", "levels", "transitions").iter_rows():
        ionstr = get_ionstring(Z, ion_stage, sep="_")
        if f"nnion_{ionstr}" not in estimatorcolumns:
            continue

        if "lambda_angstroms" not in dftransitions.collect_schema().names():
            msg = (
                f"transitiondata.txt holds no table for {ionstr}, but ARTIS needs one. A copy that was cut short can"
                " lose the tables of the last ions"
            )
            raise ValueError(msg)

        # a line reads its level populations by the position of the level
        if not dflevels.select((pl.col("levelindex") == pl.int_range(pl.len())).all()).item():
            msg = f"The levels of {ionstr} do not have the level indices 0 to {dflevels.height - 1} in order"
            raise ValueError(msg)

        levelframes.append(
            dflevels.select(
                pl.lit(len(ionstrs), dtype=pl.UInt32).alias("ionindex"), pl.col("g").cast(pl.Float64), "energy_ev"
            )
        )
        lineframes.append(
            dftransitions
            .lazy()
            .filter(
                pl.col("lambda_angstroms").is_between(lambda_bin_edges[0], lambda_bin_edges[-1]),
                pl.col("lower").is_between(0, dflevels.height - 1),
                pl.col("upper").is_between(0, dflevels.height - 1),
            )
            .with_columns(nu_trans=c_ang_per_s / (pl.col("lambda_angstroms")))
            .with_columns(B_ul=C_cm_per_s**2 / 2 / h_erg_s / pl.col("nu_trans").pow(3) * pl.col("A"))
            .with_columns(B_lu=pl.col("upper_g") / pl.col("lower_g") * pl.col("B_ul"))
            .select(
                # the function gets only the interior edges. Thus a line at an outer edge goes into the first or the
                # last bin
                (get_bin_index_expr(pl.col("lambda_angstroms"), lambda_bin_edges[1:-1], right_closed=True) + 1)
                .cast(pl.UInt32)
                .alias("lambda_angstroms_binindex"),
                "lambda_angstroms",
                lower=(pl.col("lower") + levelcount).cast(pl.UInt32),
                upper=(pl.col("upper") + levelcount).cast(pl.UInt32),
                sobolev_lower=pl.col("B_lu") * sobolevfactor,
                sobolev_upper=pl.col("B_ul") * sobolevfactor,
            )
            # a null A value or a null statistical weight gives no optical depth, and the kernel reads no nulls
            .drop_nulls(["sobolev_lower", "sobolev_upper"])
        )
        ionstrs.append(ionstr)
        levelcount += dflevels.height

    if not ionstrs:
        msg = "The estimators hold no ion population column for any ion of the atomic data"
        raise ValueError(msg)

    return OpacityLines(
        ionstrs=ionstrs,
        dflevels=pl.concat(levelframes),
        # in this order, the kernel reads nearby rows of the level populations. For 40.7 million lines, this took
        # 20 % less time than the order of the bins
        dflines=pl.concat(lineframes).sort("upper", "lower").collect(),
    )


def get_expansion_opacities(
    opacitylines: OpacityLines,
    dfcells: pl.DataFrame,
    lambda_bin_edges: list[float],
    time_days: float,
    taucaps: Sequence[float] = DEFAULT_TAUCAPS,
) -> pl.DataFrame:
    """Return the binned expansion opacity and the line-binned opacities of each cell.

    The columns of the opacities have the names that get_opacity_columns(taucaps) gives.

    The Rust function sum_binned_line_opacities() calculates the LTE level populations and sums the lines of
    each bin. A query in polars took 12 times longer, because each operation writes a full column.
    """
    numbins = len(lambda_bin_edges) - 1
    deltalambda = lambda_bin_edges[1] - lambda_bin_edges[0]
    time_s = time_days * day_to_s
    nnioncolumns = [f"nnion_{ionstr}" for ionstr in opacitylines.ionstrs]
    opacitycolumns = get_opacity_columns(taucaps)

    dfsums = sum_binned_line_opacities(
        opacitylines.dflevels,
        opacitylines.dflines,
        # the kernel gives no opacity to a cell with a T_exc of zero or below, and no opacity to an ion with no
        # population. Thus a null temperature and a null population take a zero
        dfcells.select(pl.col("T_exc", *nnioncolumns).cast(pl.Float64).fill_null(0.0)),
        nnioncolumns,
        list(get_capped_columns(taucaps).items()),
        numbins,
        K_B_ev_per_K,
    )

    return (
        dfcells
        .select("modelgridindex", "T_exc", "mass_g", "rho")
        .join(pl.DataFrame({"lambda_angstroms_binindex": range(numbins)}), how="cross", maintain_order="left_right")
        .with_columns(
            lambda_angstroms_bin_mid=lambda_bin_edges[0]
            + pl.col("lambda_angstroms_binindex") * deltalambda
            + deltalambda / 2,
            **{
                column: dfsums[column] / deltalambda / (C_cm_per_s * time_s * pl.col("rho"))
                for column in opacitycolumns
            },
        )
        .select(
            "modelgridindex",
            "lambda_angstroms_binindex",
            "lambda_angstroms_bin_mid",
            "T_exc",
            "mass_g",
            *opacitycolumns,
        )
    )


def get_planck_mean_opacities(dfbinnedopacities: pl.DataFrame, deltalambda_angstroms: float) -> pl.DataFrame:
    """Return the Planck mean of the expansion opacity of each cell, with the mass of the cell.

    The Planck function at the excitation temperature T_exc of the cell gives the weight of each bin. A cell with no
    T_exc has no Planck function, thus it has no row.

    planck_fraction_in_range is the midpoint sum of the Planck function B_lambda over the bins, divided by the
    integral of B_lambda over all wavelengths, (k T / h c)^4 pi^4 / 15 without the factor 2 h c^2. A small fraction
    shows that the bins hold only a part of the Planck function, e.g. at a low T_exc.
    """
    deltalambda_cm = deltalambda_angstroms / angstroms_per_cm
    planckintegral = (K_B_erg_per_K * pl.col("T_exc").first() / (h_erg_s * C_cm_per_s)).pow(4) * math.pi**4 / 15
    return (
        dfbinnedopacities
        .lazy()
        .filter(pl.col("T_exc") > 0.0)
        .with_columns(lambda_cm_bin_mid=pl.col("lambda_angstroms_bin_mid") / angstroms_per_cm)
        .with_columns(
            planckfactor=(
                (pl.col("lambda_cm_bin_mid").pow(-5))
                / ((h_erg_s * C_cm_per_s / pl.col("lambda_cm_bin_mid") / pl.col("T_exc") / K_B_erg_per_K).exp() - 1)
            )
        )
        .group_by("modelgridindex", "mass_g")
        .agg(
            planckmean_opacity=((pl.col("planckfactor") * pl.col("exopac")).sum() / pl.col("planckfactor").sum()),
            planck_fraction_in_range=pl.col("planckfactor").sum() * deltalambda_cm / planckintegral,
        )
        .sort("modelgridindex")
        .collect()
    )


def get_artis_excitation_uses_tj(modelpath: Path | str) -> bool | None:
    """Return LTEPOP_EXCITATION_USE_TJ of the artisoptions.h of the model.

    A model with no such file, or a file with no such option, gives None.
    """
    value = get_artis_option(modelpath, "LTEPOP_EXCITATION_USE_TJ")
    return value == "true" if value in {"true", "false"} else None


def get_excitation_temperature_column(
    modelpath: Path | str, selection: str, usetext: str = "The level populations are LTE populations at"
) -> str:
    """Return the estimator column that gives T_exc, and log the column and the reason for it.

    A selection of "auto" takes the temperature that ARTIS used for the LTE level populations of the model. usetext
    starts the log line, and it names what takes T_exc.
    """
    if selection != "auto":
        column, reason = selection, f"--exctemperature {selection}"
    elif (usestj := get_artis_excitation_uses_tj(modelpath)) is None:
        column, reason = "Te", "the default"
        print_warning(
            "The artisoptions.h of the model gives no LTEPOP_EXCITATION_USE_TJ, thus the level populations take Te."
            " Give --exctemperature TJ or --exctemperature Te to select the temperature"
        )
    else:
        column = "TJ" if usestj else "Te"
        reason = f"ARTIS used it, because artisoptions.h sets LTEPOP_EXCITATION_USE_TJ = {str(usestj).lower()}"

    print_detail(f"{usetext} T_exc = {column}, {EXCITATIONTEMPERATURE_NAMES[column]} of each cell ({reason})")
    return column


def print_planck_mean_method(xmin: float, xmax: float) -> None:
    """Log the wavelength range and the weights of the Planck mean of each cell and of the cells."""
    print_detail(
        f"The Planck mean of each cell weights the bins from {xmin:g} to {xmax:g} Angstroms with the Planck function"
        " at T_exc. The mean of the cells takes the mass of each cell as its weight"
    )


def get_cell_estimators(
    modelpath: Path | str,
    timestep: int | Sequence[int],
    modelgridindex: int | Sequence[int] | None,
    temperaturecolumn: str,
) -> pl.DataFrame:
    """Return the estimators, the mass, and the mid-point velocity of each cell at the timestep or the timesteps.

    The column T_exc holds the values of temperaturecolumn. A modelgridindex of None selects all the cells.
    """
    dfestimators = (
        scan_estimators(modelpath, timestep=timestep, modelgridindex=modelgridindex, join_modeldata=True)
        .select(
            "modelgridindex",
            "timestep",
            pl.col(temperaturecolumn).alias("T_exc"),
            "rho",
            "mass_g",
            "vel_r_mid_on_c",
            # a 2D or 3D model gives the direction of a cell, e.g. for --dirbin of plotopacity
            cs.by_name("vel_x_mid_on_c", "vel_y_mid_on_c", "vel_z_mid_on_c", require_all=False),
            cs.starts_with("nnion_"),
        )
        .collect()
    )
    # ARTIS writes no estimators for a cell that holds no matter
    if dfestimators.is_empty():
        cellstr = "any cell" if modelgridindex is None else f"cell {format_range_list(as_int_list(modelgridindex))}"
        msg = (
            f"The estimators hold no values for {cellstr} at timestep {format_range_list(as_int_list(timestep))}."
            " An empty cell has no estimators"
        )
        if isinstance(modelgridindex, int) and isinstance(timestep, int):
            msg += f". {get_next_cell_with_estimators_text(modelpath, timestep, modelgridindex)}"
        raise ValueError(msg)

    # the list of a user names each cell on purpose, thus a cell with no estimators gives an error and not a smaller
    # table. With no list, the table has no row for an empty cell, because ARTIS writes no estimators for it
    if modelgridindex is not None and not isinstance(modelgridindex, int):
        missingpairs = get_missing_cell_timesteps(dfestimators, as_int_list(timestep), modelgridindex)
        if missingpairs:
            pairstext = ", ".join(f"cell {cell} at timestep {ts}" for ts, cell in missingpairs[:10])
            moretext = f" and {len(missingpairs) - 10} more" if len(missingpairs) > 10 else ""
            msg = f"The estimators hold no values for {pairstext}{moretext}. An empty cell has no estimators"
            raise ValueError(msg)

    return dfestimators


def get_missing_cell_timesteps(
    dfestimators: pl.DataFrame, timesteps: Sequence[int], modelgridindices: Sequence[int]
) -> list[tuple[int, int]]:
    """Return each pair of a timestep and a cell of the selection that has no row in the estimators."""
    dfselected = pl.DataFrame({"timestep": timesteps}, schema={"timestep": pl.Int64}).join(
        pl.DataFrame({"modelgridindex": modelgridindices}, schema={"modelgridindex": pl.Int64}), how="cross"
    )
    return (
        dfselected
        .join(
            dfestimators.select(pl.col("timestep", "modelgridindex").cast(pl.Int64)),
            on=["timestep", "modelgridindex"],
            how="anti",
        )
        .sort("timestep", "modelgridindex")
        .rows()
    )


def as_int_list(values: int | Sequence[int]) -> list[int]:
    """Return a list of one or more integers, e.g. of the timesteps or of the cells."""
    return [values] if isinstance(values, int) else list(values)


def get_next_cell_with_estimators_text(modelpath: Path | str, timestep: int, modelgridindex: int) -> str:
    """Return a sentence that names the first cell after modelgridindex that has estimators at the timestep.

    A scan of a range of cells reads only the batches of the ranks that update them. Thus the search starts with a
    small range, and it doubles the range until it finds a cell. A first use of a large model then converts few batches.
    """
    npts_model = get_npts_model(modelpath)
    firstcell, cellcount = modelgridindex + 1, 64
    while firstcell < npts_model:
        lastcell = min(firstcell + cellcount, npts_model) - 1
        nextcell = (
            scan_estimators(modelpath, timestep=timestep, modelgridindex=range(firstcell, lastcell + 1))
            .select(pl.col("modelgridindex").min())
            .collect()
            .item()
        )
        if nextcell is not None:
            return f"The next cell with estimators is cell {nextcell}"
        firstcell, cellcount = lastcell + 1, 2 * cellcount

    return f"No cell after cell {modelgridindex} has estimators"


def get_opacity_atomic_data(
    modelpath: Path | str,
    ionlist: tuple[tuple[int, int], ...] | None = None,
    derived_transitions_columns: tuple[str, ...] = ("lambda_angstroms", "lower_g", "upper_g"),
) -> pl.DataFrame:
    """Return the levels that ARTIS keeps and the transitions of each ion, with the derived columns of the transitions.

    The default columns are those that the opacities need.

    ARTIS keeps the first nlevelsmax_readin levels of each ion from compositiondata.txt, or all the levels for a
    negative value. With the option SINGLE_LEVEL_TOP_ION, ARTIS keeps only the first level of the top ion of each
    element. The partition function then sums only the kept levels. get_opacity_lines() drops each line to a level
    that ARTIS does not keep.
    """
    # get_opacity_lines() needs the statistical weights as well as the wavelength, and
    # add_transition_columns() drops each derived column that this call does not request
    adata = get_levels(
        modelpath, ionlist, get_transitions=True, derived_transitions_columns=derived_transitions_columns
    )

    keptlevelcount_of_element = get_kept_level_counts(modelpath)
    singleleveltopion_of_element = get_single_level_top_ion_stages(modelpath)
    if singleleveltopion_of_element:
        print("  ARTIS keeps one level and no lines of each top ion (SINGLE_LEVEL_TOP_ION in artisoptions.h)")
    keptlevels = [
        dflevels.head(1)
        if singleleveltopion_of_element.get(Z) == ion_stage
        else get_kept_levels(dflevels, keptlevelcount_of_element.get(Z))
        for Z, ion_stage, dflevels in zip(adata["Z"], adata["ion_stage"], adata["levels"], strict=True)
    ]
    mergedtransitions = [merge_transitions_of_level_pairs(dftransitions) for dftransitions in adata["transitions"]]
    repeatedrowcounts = pl.collect_all([
        dftransitions.lazy().select(pl.struct("lower", "upper").is_duplicated().sum())
        for dftransitions in adata["transitions"]
        if {"lower", "upper"} <= set(dftransitions.lazy().collect_schema().names())
    ])
    repeatedrowcount = sum(dfcount.item() for dfcount in repeatedrowcounts)
    if repeatedrowcount:
        print(
            f"  {repeatedrowcount} rows of transitiondata.txt share a pair of levels with a different row. Each such"
            " group is one line with the sum of the A values, as in ARTIS (input.cc)"
        )
    return adata.with_columns(
        pl.Series("levels", keptlevels, dtype=pl.Object), pl.Series("transitions", mergedtransitions, dtype=pl.Object)
    )


def merge_transitions_of_level_pairs(dftransitions: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    """Return the transitions of an ion with one row for each pair of levels, as ARTIS has them.

    transitiondata.txt can hold more than one row for a pair of levels. ARTIS sums the A values of such rows, takes
    their largest collision strength, and keeps the forbidden flag of the first row (input.cc). Thus a line has the
    optical depth of the summed A, and the rows do not each add an escape probability.
    """
    lztransitions = dftransitions.lazy()
    columns = lztransitions.collect_schema().names()
    if not {"lower", "upper", "A"} <= set(columns):
        return lztransitions
    otherexprs = [
        pl.col(col).max() if col == "collstr" else pl.col(col).first()
        for col in columns
        if col not in {"lower", "upper", "A"}
    ]
    return (
        lztransitions
        .group_by("lower", "upper", maintain_order=True)
        .agg(pl.col("A").sum(), *otherexprs)
        .select(columns)
    )


def get_cell_batches(dfestimators: pl.DataFrame, numbins: int) -> list[pl.DataFrame]:
    """Split the cells into batches for get_expansion_opacities().

    A batch holds a maximum of CELLSPERBATCH cells and ROWSPERBATCH pairs of a cell and a bin. It holds whole groups of
    32 cells.
    """
    cellsperbatch = max(32, min(CELLSPERBATCH, ROWSPERBATCH // numbins) // 32 * 32)
    return [dfestimators.slice(firstcell, cellsperbatch) for firstcell in range(0, dfestimators.height, cellsperbatch)]


def addarg_excitationtemperature(parser: argparse.ArgumentParser) -> None:
    """Add the --exctemperature argument, which selects the temperature of the LTE level populations."""
    parser.add_argument(
        "-exctemperature",
        choices=("auto", *EXCITATIONTEMPERATURE_NAMES),
        default="auto",
        help=(
            "Estimator temperature of the LTE level populations: "
            + " or ".join(f"{column}, {name}" for column, name in EXCITATIONTEMPERATURE_NAMES.items())
            + ". auto takes the temperature that ARTIS used, from LTEPOP_EXCITATION_USE_TJ in the artisoptions.h of"
            " the model, or Te if the model has no such option"
        ),
    )
