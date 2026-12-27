"""Artistools - NLTE population related functions."""

import re
import string
import typing as t
from collections.abc import Mapping
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from artistools.atomic import get_boltzmann_factor_expr
from artistools.atomic import get_elsymbol
from artistools.atomic import get_ionstring
from artistools.atomic import get_kept_levels
from artistools.misc import clear_at_reload
from artistools.misc import folder_holds_match
from artistools.misc import format_range_list
from artistools.misc import get_rank_text_cache_only_copy_state
from artistools.misc import is_remote_path
from artistools.misc import on_model_host
from artistools.misc import print_warning
from artistools.misc import read_rank_outputfiles
from artistools.misc import resolve_modelpath

# a term of jK coupling or of jj coupling, e.g. "2{7/2}o[4]" or "(1/2,3/2)o[1]"
BRACKET_TERM: t.Final = re.compile(r"[a-z]?(\d?)(\{[\d/]+\}|\([\d/,]+\))([eo]?)(?:\[([^\]]+)\])?")


def texifyterm(strterm: str) -> str:
    """Replace a term string with TeX notation equivalent."""
    if bracketterm := BRACKET_TERM.fullmatch(strterm):
        multiplicity, coupling, parity, jvalue = bracketterm.groups()
        # braces are a group in TeX, and the usual notation of jK coupling has square brackets
        return (
            (f"$^{{{multiplicity}}}$" if multiplicity else "")
            + coupling.replace("{", "[").replace("}", "]")
            + (r"$^{\rm o}$" if parity == "o" else "")
            + (f"$_{{{jvalue}}}$" if jvalue else "")
        ).replace("$$", "")

    strtermtex = ""
    passed_term_Lchar = False

    for termpiece in re.split(r"([_A-Za-z])", strterm):
        if re.match(r"[0-9]", termpiece) is not None and not passed_term_Lchar:
            # 2S + 1 number
            strtermtex += r"$^{" + termpiece + r"}$"
        elif re.match(r"[A-Z]", termpiece) is not None:
            # L character - SPDFGH...
            strtermtex += termpiece
            passed_term_Lchar = True
        elif re.match(r"[eo]", termpiece) is not None and passed_term_Lchar:
            # odd flag, but don't want to confuse it with the energy index (e.g. o4Fo[2])
            if termpiece != "e":  # even is assumed by default (and looks neater with all the 'e's)
                strtermtex += r"$^{\rm " + termpiece + r"}$"
        elif re.match(r"[0-9]?.*\]", termpiece) is not None:
            # J value
            strtermtex += termpiece.split("[")[0] + r"$_{" + termpiece.lstrip(string.digits).strip("[]") + r"}$"
        elif re.match(r"[0-9]", termpiece) is not None and passed_term_Lchar:
            # extra number after S char
            strtermtex += termpiece

    return strtermtex.replace("$$", "")


# a configuration and a term with no underscore between them, e.g. "1s2s1Se[0]", "4s21Se[0]", or "3d3(2D)1Pbo[1]".
# After a parenthesis, a letter in front of the term is the index of the term, e.g. "4p(3P)z8Po[5/2]"
JOINED_CONFIGURATION_AND_TERM: t.Final = re.compile(
    r"(\d+[a-z]\S*?)((?:(?<=\))[a-z])?\d[A-Z][a-z]?[eo]?(?:\[[^\]]+\])?)"
)


# a level name of a term alone, e.g. "v5Po[3]"
TERM_WITH_J: t.Final = re.compile(r"[a-z]?\d[A-Z][a-z]?[eo]?\[[^\]]+\]")


def split_configuration_and_term(levelname: str) -> tuple[str, str]:
    """Return the configuration and the term of a level name, e.g. "3s2_13w" and "2W" for "3s2_13w2W".

    The configuration is empty for a name in an unknown format.
    """
    levelname = levelname.strip()
    if re.search(r"[\s=]", levelname):
        # only a name of a different data set than CMFGEN holds an underscore and also a space or "="
        return "", levelname
    configuration, separator, term = levelname.rpartition("_")
    if joinedname := JOINED_CONFIGURATION_AND_TERM.fullmatch(term):
        return f"{configuration}{separator}{joinedname[1]}", joinedname[2]
    return configuration, term


def texifyconfiguration(levelname: str) -> str:
    """Replace a level configuration with the formatted LaTeX equivalent.

    A name in an unknown format, e.g. "5s2 1S,enpercm=0.0,j=0.0", stays as plain text. Its digits have no known
    meaning, and a superscript for each number gave text that matplotlib cannot draw. Some names hold many
    spaces in sequence, which become one space. A name of a term alone, e.g. "v5Po[3]", gives the term.
    """
    configuration, strterm = split_configuration_and_term(levelname)
    if not configuration and TERM_WITH_J.fullmatch(strterm):
        return texifyterm(strterm)
    if not configuration:
        return " ".join(levelname.split()).replace("$", r"\$")

    # the underscore gets confused with LaTeX subscript operator, so switch it to the hash symbol
    strout = configuration.replace("_", "#") + "#"
    for strorbitalocc in re.findall(r"[0-9][a-z][0-9]{0,2}[#(]", strout):
        n, lchar, occ = re.split(r"([a-z])", strorbitalocc)
        lastchar = "(" if occ.endswith("(") else "#"
        occ = occ.rstrip("#(")
        strorbitalocctex = n + lchar + (r"$^{" + occ + r"}$" if occ else "") + lastchar
        strout = strout.replace(strorbitalocc, strorbitalocctex)

    for parentterm in re.findall(r"\([0-9][A-Z][^)]?\)", strout):
        parentermtex = f"({texifyterm(parentterm.strip('()'))})"
        strout = strout.replace(parentterm, parentermtex)
    strout += " " + texifyterm(strterm)

    return strout.replace("#", "").replace("$$", "")


def add_lte_pops(
    dfpop: pl.DataFrame,
    adata: pl.DataFrame,
    columntemperature_tuples: Sequence[tuple[str, float | int]],
    noprint: bool = False,
    maxlevel: int = -1,
    keptlevelcount_of_element: Mapping[int, int | None] | None = None,
) -> pl.DataFrame:
    """Add columns to dfpop with LTE populations.

    columntemperature_tuples is a sequence of tuples of column name and temperature, e.g., ('mycolumn', 3000)

    keptlevelcount_of_element gives the count of levels that ARTIS keeps for each ion of an element, see
    get_kept_level_counts. The superlevel holds no level above them. A value of None keeps every level of the
    atomic data. An element that the mapping does not hold also keeps every level.
    """
    ionlevels_of_ion = {
        (Z, ion_stage): adata.filter((pl.col("Z") == Z) & (pl.col("ion_stage") == ion_stage))["levels"].item(0)
        for Z, ion_stage in dfpop.select("Z", "ion_stage").unique(maintain_order=True).iter_rows()
    }

    def ltepop_exprs(ionlevels: pl.DataFrame) -> list[pl.Expr]:
        """Return one expression per output column giving each level's LTE population relative to the ground state."""
        gs_g = float(ionlevels["g"].item(0))
        gs_energy = float(ionlevels["energy_ev"].item(0))
        return [
            get_boltzmann_factor_expr(pl.col("g") / gs_g, pl.col("energy_ev") - gs_energy, T_exc).alias(columnname)
            for columnname, T_exc in columntemperature_tuples
        ]

    # the LTE populations depend only on the ion and level index, so build one lookup frame and join it on.
    # Superlevel rows (level -1) and levels beyond the atomic data are left null
    dflte = pl.concat([
        ionlevels.select(
            pl.lit(Z, dtype=dfpop.schema["Z"]).alias("Z"),
            pl.lit(ion_stage, dtype=dfpop.schema["ion_stage"]).alias("ion_stage"),
            pl.int_range(pl.len()).cast(dfpop.schema["level"]).alias("level"),
            *ltepop_exprs(ionlevels),
        )
        for (Z, ion_stage), ionlevels in ionlevels_of_ion.items()
    ])
    dfpop = dfpop.join(dflte, on=["Z", "ion_stage", "level"], how="left", maintain_order="left")

    # a superlevel row (level -1) holds every level above the highest level of its ion in the cell. Its
    # LTE population is the sum over those levels, and it takes a level number above every level
    issuperlevel = pl.col("level") == -1
    dfpop = dfpop.with_columns(
        levelnumber_sl=pl.col("level").max().over("modelgridindex", "timestep", "Z", "ion_stage") + 1
    )

    superlevels = (
        dfpop
        .filter(issuperlevel)
        .select("modelgridindex", "timestep", "Z", "ion_stage", "levelnumber_sl")
        .unique(maintain_order=True)
    )
    if superlevels.is_empty():
        return dfpop.drop("levelnumber_sl")

    superlevelpops_of_ion: dict[tuple[int, int, int], pl.DataFrame] = {}
    for _modelgridindex, _timestep, Z, ion_stage, levelnumber_sl in superlevels.iter_rows():
        if maxlevel >= 0 and levelnumber_sl > maxlevel:
            continue

        if not noprint:
            ionstr = get_ionstring(Z, ion_stage, style="spectral")
            print(f"{ionstr} has a superlevel at level {levelnumber_sl}")

        if (Z, ion_stage, levelnumber_sl) not in superlevelpops_of_ion:
            ionlevels = ionlevels_of_ion[Z, ion_stage]
            keptlevels = get_kept_levels(ionlevels, (keptlevelcount_of_element or {}).get(Z))
            superlevelpops_of_ion[Z, ion_stage, levelnumber_sl] = (
                keptlevels[levelnumber_sl:].select(ltepop_exprs(ionlevels)).sum()
            )

    lte_columns = [columnname for columnname, _ in columntemperature_tuples]
    superlevelschema = {
        "Z": dfpop.schema["Z"],
        "ion_stage": dfpop.schema["ion_stage"],
        "levelnumber_sl": dfpop.schema["level"],
        **{f"{columnname}_superlevel": pl.Float64 for columnname in lte_columns},
    }
    # the level limit can exclude every superlevel, thus the lookup can be empty
    dfsuperlevelpops = pl.concat([
        pl.DataFrame(schema=superlevelschema),
        *(
            superlevelpops.select(
                pl.lit(Z, dtype=dfpop.schema["Z"]).alias("Z"),
                pl.lit(ion_stage, dtype=dfpop.schema["ion_stage"]).alias("ion_stage"),
                pl.lit(levelnumber_sl, dtype=dfpop.schema["level"]).alias("levelnumber_sl"),
                pl.col(lte_columns).cast(pl.Float64).name.suffix("_superlevel"),
            )
            for (Z, ion_stage, levelnumber_sl), superlevelpops in superlevelpops_of_ion.items()
        ),
    ])

    return (
        dfpop
        .join(dfsuperlevelpops, on=["Z", "ion_stage", "levelnumber_sl"], how="left", maintain_order="left")
        .with_columns(
            *[
                pl
                .when(issuperlevel & pl.col(f"{columnname}_superlevel").is_not_null())
                .then(pl.col(f"{columnname}_superlevel"))
                .otherwise(pl.col(columnname))
                .alias(columnname)
                for columnname in lte_columns
            ],
            # the superlevel takes the position two places above the highest resolved level. Thus the plot
            # keeps one blank position between the resolved levels and the superlevel
            level=pl.when(issuperlevel).then(pl.col("levelnumber_sl") + 1).otherwise(pl.col("level")),
        )
        .drop("levelnumber_sl", *(f"{columnname}_superlevel" for columnname in lte_columns))
    )


# the parquet cache of the NLTE text of a job folder. This name does not match the glob nlte_*.out* of the text files
NLTE_CACHE_FILENAME = "nltepops_allranks.out.parquet"

NLTE_RANK_FILENAME_FORMAT = "nlte_{mpirank:04d}.out"


def get_nltepops_cache_only_copy_state(modelpath: Path, runfolder: Path, cachefilename: str) -> tuple[list[int], bool]:
    """Return each rank with no NLTE text, and whether the text is older than the text of the cache.

    No conversion can make the cache again in each of the two cases.
    """
    return get_rank_text_cache_only_copy_state(modelpath, runfolder, NLTE_RANK_FILENAME_FORMAT, cachefilename)


def read_nltepops(
    modelpath: str | Path,
    timestep: int | np.integer | Sequence[int | np.integer] | None = None,
    modelgridindex: int | np.integer | Sequence[int | np.integer] | None = None,
) -> pl.DataFrame:
    """Read the NLTE populations of a model for one or more timesteps and one or more cells.

    The default is all timesteps and all cells, which takes minutes for a large model. A remote model needs a
    timestep or a modelgridindex.

    The DataFrame has one row for each level, with these columns:

    - timestep, modelgridindex, Z, ion_stage, and level. A level of -1 is a superlevel;
    - n_NLTE, the number density of the level in cm^-3;
    - n_LTE, the Boltzmann population relative to the NLTE population of the ground level.

    The last reads stay in memory. Do not change the frame that this function returns.
    """
    # a numpy integer is not iterable, thus the test of a sequence decides between one cell and a list of cells
    if modelgridindex is None:
        cells = None
    elif isinstance(modelgridindex, Sequence):
        cells = tuple(int(mgi) for mgi in modelgridindex)
    else:
        cells = int(modelgridindex)
    # read_rank_outputfiles reads all the timesteps for a negative timestep, and all the cells for a negative cell or
    # an empty list
    timesteps: int | tuple[int, ...] | None
    if timestep is None:
        timesteps = None
    elif isinstance(timestep, Sequence):
        timesteps = tuple(sorted({int(ts) for ts in timestep}))
    else:
        timesteps = int(timestep)
    if isinstance(timesteps, tuple):
        selectstimestep = len(timesteps) > 0 and all(ts >= 0 for ts in timesteps)
    else:
        selectstimestep = timesteps is not None and timesteps >= 0
    if isinstance(cells, int):
        selectscells = cells >= 0
    else:
        selectscells = cells is not None and len(cells) > 0 and all(mgi >= 0 for mgi in cells)
    if not selectstimestep and not selectscells and is_remote_path(modelpath):
        msg = (
            f"Give a timestep or a modelgridindex to read the NLTE populations of {modelpath}. The populations of all"
            " the timesteps and cells of a remote model can be several GB"
        )
        raise ValueError(msg)
    return remove_failed_nlte_solutions(read_nltepops_cached(resolve_modelpath(modelpath), timesteps, cells))


def remove_failed_nlte_solutions(dfpops: pl.DataFrame) -> pl.DataFrame:
    """Return the rows without the elements that fell back to LTE in a cell at a timestep, and give a warning for them.

    An ARTIS before 23 September 2026 then wrote the marker -1 times the density as the population of each excited
    level. A later ARTIS writes no rows, thus the function also removes the ground levels of such an element.
    """
    keys = ["timestep", "modelgridindex", "Z"]
    dfmarkers = dfpops.filter(pl.col("n_NLTE") < 0)
    if dfmarkers.is_empty():
        return dfpops
    dffailed = dfmarkers.select(keys).unique()
    elements = ", ".join(get_elsymbol(Z) for Z in dffailed["Z"].unique().sort())
    print_warning(
        f"ARTIS found no NLTE solution of {elements} in one or more of the cells"
        f" {format_range_list(dffailed['modelgridindex'].unique().sort().to_list())} at the timesteps"
        f" {format_range_list(dffailed['timestep'].unique().sort().to_list())}, thus it took LTE populations."
        " artistools leaves out the rows of these elements"
    )
    return dfpops.join(dffailed, on=keys, how="anti", maintain_order="left")


# a window reads the levels of one cell for its menu, and a cache of one read would then drop the frame of the plot.
# A frame of a large model can hold several GB, thus the cache keeps only these two reads
@clear_at_reload("estimators")
@lru_cache(maxsize=2)
@on_model_host
def read_nltepops_cached(
    modelpath: Path, timestep: int | tuple[int, ...] | None, cells: int | tuple[int, ...] | None
) -> pl.DataFrame:
    """Read the NLTE populations of the model at an absolute path. One read of a large model takes minutes."""
    modelgridindex = list(cells) if isinstance(cells, tuple) else cells
    return read_rank_outputfiles(
        modelpath,
        NLTE_RANK_FILENAME_FORMAT,
        timestep=list(timestep) if isinstance(timestep, tuple) else timestep,
        modelgridindex=modelgridindex,
        cachefilename=NLTE_CACHE_FILENAME,
    )


def has_nlte_populations(modelpath: Path | str) -> bool:
    """Return True if the model holds NLTE populations, e.g. nlte_0001.out or nlte_allranks.out.zst.

    A rank whose cells all hold no matter writes no file, thus the file of any rank counts. The search also reads the
    job folders of the model, e.g. job_from_ts0000. The host of a remote model gives the answer.
    """
    return folder_holds_match(Path(modelpath), "**/nlte_*.out*") or folder_holds_match(
        Path(modelpath), f"**/{NLTE_CACHE_FILENAME}"
    )


def read_nlte_solution_states(modelpath: Path) -> pl.DataFrame:
    """Return the timestep, the cell, and the element of each set of excited NLTE levels, and if it is a solution.

    holdssolution is false if the element fell back to LTE. An ARTIS before 23 September 2026 then wrote the marker -1
    times the density as the population of each excited level. A later ARTIS writes no rows. The rows of a ground level
    alone give no result, because an ARTIS before April 2024 wrote them also for an element with no NLTE levels.
    """
    # A ground level counts for the choice of a job after a restart. Only excited levels show a solution.
    excited = pl.col("level") != 0
    dfstates = read_rank_outputfiles(
        modelpath,
        NLTE_RANK_FILENAME_FORMAT,
        cachefilename=NLTE_CACHE_FILENAME,
        reducerows=lambda rows: rows.group_by("timestep", "modelgridindex", "Z").agg(
            sourcerowcount=pl.len(),
            holdssolution=pl.when(excited.any()).then((pl.col("n_NLTE").filter(excited) >= 0).all()),
        ),
    )
    # files with no row keep the columns of the text
    return (
        dfstates.drop_nulls("holdssolution").drop("sourcerowcount")
        if "holdssolution" in dfstates.columns
        else pl.DataFrame(
            schema={"timestep": pl.Int64, "modelgridindex": pl.Int64, "Z": pl.Int64, "holdssolution": pl.Boolean}
        )
    )
