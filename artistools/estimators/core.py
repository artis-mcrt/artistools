"""Functions for reading and processing estimator files.

Examples are temperatures, populations, and heating/cooling rates.
"""

import argparse
import contextlib
import dataclasses as dc
import datetime as dt
import math
import re
import stat
import string
import textwrap
import time
import typing as t
from collections import defaultdict
from collections.abc import Collection
from collections.abc import Mapping
from collections.abc import Sequence
from functools import lru_cache
from itertools import batched
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType

import numpy as np
import polars as pl
from polars import selectors as cs
from polars.io.plugins import register_io_source

from artistools.atomic import decode_roman_numeral
from artistools.atomic import get_atomic_number
from artistools.atomic import get_boltzmann_factor_expr
from artistools.atomic import get_elsymbol
from artistools.atomic import get_elsymbolset
from artistools.atomic import get_ion_levels
from artistools.atomic import get_kept_level_counts
from artistools.atomic import get_kept_levels
from artistools.atomic import roman_numerals
from artistools.codecomparison import add_shell_velocities
from artistools.codecomparison import read_reference_estimators
from artistools.constants import C_cm_per_s
from artistools.constants import day_to_s
from artistools.constants import km_to_cm
from artistools.inputmodel import add_derived_cols_to_modeldata
from artistools.inputmodel import get_spherical_image_cell_indices
from artistools.inputmodel import get_spherical_slice_velocity_cmps
from artistools.inputmodel import scan_modeldata
from artistools.inputmodel.slice1dfromconein3dmodel import get_profile_along_axis
from artistools.inputmodel.slice1dfromconein3dmodel import make_cone
from artistools.misc import add_help_note
from artistools.misc import clear_at_reload
from artistools.misc import contiguous_runs
from artistools.misc import exit_with_error
from artistools.misc import firstexisting_or_none
from artistools.misc import get_artis_option
from artistools.misc import get_file_identity
from artistools.misc import get_file_state
from artistools.misc import get_model_coordinates
from artistools.misc import get_mpiranklist
from artistools.misc import get_nonempty_cellcounts
from artistools.misc import get_npts_model
from artistools.misc import get_parquet_cache_name
from artistools.misc import get_rank_outputfiles
from artistools.misc import get_runfolder_timesteps
from artistools.misc import get_runfolders
from artistools.misc import get_text_compression
from artistools.misc import get_velocity_label
from artistools.misc import is_remote_path
from artistools.misc import mtime_matches_stamp
from artistools.misc import MTIME_TOLERANCE_S
from artistools.misc import on_model_host
from artistools.misc import parquet_is_readable
from artistools.misc import parse_velocity_argument
from artistools.misc import path_is_codecomparison
from artistools.misc import print_warning
from artistools.misc import rankbatch_parquet_staleness
from artistools.misc import require_cartesian3d_model
from artistools.misc import scan_rankassignments
from artistools.misc import scan_timesteps
from artistools.misc import SPHERICAL_EDGE_COORDINATES
from artistools.misc import temporary_parts_folder
from artistools.misc import write_parquet_atomic
from artistools.rustext import estimparse_allranks_textbatches
from artistools.rustext import estimparse_textbatches
from artistools.rustext import estimtimesteps

if t.TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from concurrent.futures import Future

    import numpy.typing as npt


# Suffixes that give the units of a derived name, e.g. vel_r_min_kmps and init_kinetic_en_erg. A name
# carries its quantity at its end more often than at its start, thus get_units tries these first.
UNITS_BY_SUFFIX: Mapping[str, str] = MappingProxyType({
    "_kmps": "km/s",
    "_on_c": "c",
    "_en_erg": "erg",
    "_days": "days",
})

# The first and the last atomic number of each group of add_element_group_mass_fractions
ELEMENT_GROUP_Z_RANGES: Mapping[str, tuple[int, int]] = MappingProxyType({
    "lanthanides": (57, 71),
    "actinides": (89, 103),
})

# Suffixes that make a variant of one quantity in other units, e.g. vel_r_mid, vel_r_mid_on_c, and
# vel_r_mid_kmps. The listing names the variants one time rather than once for each base name.
VARIANT_SUFFIXES = ("", "_on_c", "_kmps")


@dc.dataclass(frozen=True, slots=True)
class VariableInfo:
    """What the plot commands and the listing of the variables know about one estimator variable.

    An empty field means that the reader falls back: an empty name gives the key itself, and an empty
    longlabel gives the name joined to the units.
    """

    units: str = ""
    """The units in the LaTeX of a plot label, e.g. "cm$^{-3}$"."""

    name: str = ""
    """The name in the LaTeX of a plot label, e.g. "T$_{\\rm e}$"."""

    longlabel: str = ""
    """A whole axis label that replaces the name and the units, e.g. "Temperature [K]"."""

    note: str = ""
    """What a variable of no units holds, e.g. "dilution factor". The listing gives this in its place."""

    group: str = ""
    """What the family <key>_<name> holds. The listing gives one line for the family and this text."""


# One record for each estimator variable. A key can name a whole column, e.g. "Te", or the start of a
# family, e.g. "nnion" for nnion_Fe_II. get_units walks the shorter starts and endings of a name, thus
# one record serves every column of a family.
VARIABLES: Mapping[str, VariableInfo] = MappingProxyType({
    "Alpha_R": VariableInfo(units="cm$^3$/s"),
    "Alpha_R*nne": VariableInfo(units="s$^{-1}$"),
    "RRC_LTE_Nahar": VariableInfo(units="cm$^3$/s"),
    "TJ": VariableInfo(units="K", name=r"T$_{\rm J}$", longlabel="Temperature [K]"),
    "TR": VariableInfo(units="K", name=r"T$_{\rm R}$", longlabel="Temperature [K]"),
    "Te": VariableInfo(units="K", name=r"T$_{\rm e}$", longlabel="Temperature [K]"),
    "W": VariableInfo(note="dilution factor"),
    "Ye": VariableInfo(note="electrons per nucleon"),
    "beta": VariableInfo(units="v/c", name=r"$\beta$"),
    "cellid": VariableInfo(name="Model grid index"),
    "cooling": VariableInfo(units="erg/s/cm$^3$", group="cooling rate of each process"),
    "deltavol_deltat": VariableInfo(units="cm$^3$ days"),
    "deposition": VariableInfo(units="erg/s/cm$^3$", group="energy deposition rate of each particle"),
    "emission_ana": VariableInfo(units="erg/s/cm$^3$", group="analytic energy emission rate of each particle"),
    "gamma_NT": VariableInfo(units="s$^{-1}$", name=r"$\Gamma_{\rm non-thermal}$"),
    "gamma_dep": VariableInfo(units="erg/s/cm$^3$"),
    "gamma_R": VariableInfo(units="s$^{-1}$"),
    "gamma_R_bfest": VariableInfo(units="s$^{-1}$", name=r"$\Gamma_{\rm phot}$"),
    "grey_depth": VariableInfo(note="grey optical depth"),
    "heating": VariableInfo(units="erg/s/cm$^3$", group="heating rate of each process"),
    "heating_dep/total_dep": VariableInfo(units="Ratio", name="Heating fraction", note="ratio"),
    "heating_gamma/gamma_dep": VariableInfo(units="Ratio", name="Gamma-ray heating fraction", note="ratio"),
    "init": VariableInfo(group="value of the model snapshot model.txt, before the first timestep"),
    "init_X": VariableInfo(units="mass fraction"),
    # the radial name init_kinetic_en_erg_r ends in _r, thus no suffix rule reaches it
    "init_kinetic_en_erg": VariableInfo(units="erg"),
    "inputcellid": VariableInfo(note="index"),
    "lognne": VariableInfo(name=r"Log n$_{\rm e}$"),
    "logrho": VariableInfo(units="log10(g/cm$^3$)"),
    "mass": VariableInfo(units="g"),
    "modelgridindex": VariableInfo(name="Model grid index", note="index"),
    "nne": VariableInfo(units="e$^-$/cm$^3$", name=r"n$_{\rm e}$"),
    "nnelement": VariableInfo(units="cm$^{-3}$"),
    "nnion": VariableInfo(units="cm$^{-3}$"),
    "nniso": VariableInfo(units="cm$^{-3}$"),
    "nntot": VariableInfo(units="cm$^{-3}$"),
    "rho": VariableInfo(units="g/cm$^3$", name=r"$\rho$"),
    "tdays": VariableInfo(units="days"),
    "thick": VariableInfo(note="flag"),
    "time": VariableInfo(units="days", name="Time"),
    "timestep": VariableInfo(name="Timestep", note="index"),
    "titeration": VariableInfo(note="index"),
    "total_dep": VariableInfo(units="erg/s/cm$^3$"),
    "vel": VariableInfo(units="cm/s", group="velocity coordinates of the cell"),
    "velocity": VariableInfo(units="km/s", name="Velocity"),
    "volume": VariableInfo(units="cm$^3$"),
    **{f"vel_{ax}_mid": VariableInfo(units="cm/s", name=f"$v_{{{ax}}}$") for ax in ("x", "y", "z", "r", "rcyl")},
    **{f"vel_{ax}_mid_on_c": VariableInfo(units="c", name=f"$v_{{{ax}}}$") for ax in ("x", "y", "z", "r", "rcyl")},
})

# The families whose columns share a start, e.g. cooling_ff and cooling_coll. A longer start wins, thus
# emission_ana_ beats emission_.
PREFIX_GROUPS: Mapping[str, str] = MappingProxyType({
    f"{key}_": info.group for key, info in sorted(VARIABLES.items()) if info.group
})


def get_prefix_group(colname: str) -> str | None:
    """Return the start of the family of PREFIX_GROUPS that holds the column, e.g. "heating_", or None."""
    return next((prefix for prefix in sorted(PREFIX_GROUPS, key=len, reverse=True) if colname.startswith(prefix)), None)


def get_variable(name: str) -> VariableInfo:
    """Return the record of a variable, or an empty record when the table does not name it."""
    return VARIABLES.get(name.rstrip("_").removesuffix("_prevtimestep"), VariableInfo())


# The descriptions that the table VARIABLES does not give. A key that ends with _ names a family of columns, e.g.
# nnion_Fe_II. The longest key that matches wins
LISTING_DESCRIPTIONS: Mapping[str, str] = MappingProxyType({
    "Te": "electron temperature",
    "TR": "radiation temperature",
    "TJ": "temperature of a black body with the mean intensity J",
    "Ye": "electron fraction, which is the number of electrons per nucleon",
    "nne": "number density of the free electrons",
    "nntot": "total number density of the ions",
    "rho": "mass density",
    "total_dep": "total energy deposition rate",
    "mass_g": "mass of the cell",
    "volume": "volume of the cell",
    "volume_prevtimestep": "volume of the cell at the timestep before",
    "tstart_days": "start time of the timestep",
    "tmid_days": "mid time of the timestep",
    "tmid_days_prevtimestep": "mid time of the timestep before",
    "twidth_days": "duration of the timestep",
    "deltavol_deltat": "volume of the cell multiplied by the duration of the timestep",
    "heating_heating_dep/total_dep": "fraction of the deposited energy that heats the gas",
    "init_rho": "mass density of the model snapshot model.txt, before the first timestep",
    "init_X_": "mass fraction in the model snapshot model.txt, before the first timestep",
    "init_X_lanthanides": "sum of the mass fractions of the lanthanides La to Lu (Z = 57 to 71) in the model file",
    "init_X_actinides": "sum of the mass fractions of the actinides Ac to Lr (Z = 89 to 103) in the model file",
    "nnelement_": "number density of an element",
    "nnion_": "number density of an ion",
    "nniso_": "number density of a nuclide",
    "gamma_R_": "photoionisation rate of each ion of this ion",
    "gamma_NT_": "non-thermal ionisation rate of each ion of this ion",
    "Alpha_R_": "recombination coefficient of this ion to the ion below it",
    "Alpha_R*nne_": "recombination rate of each ion of this ion to the ion below it",
})


# the viewer searches all the columns after each key, and a kilonova model has more than 5000 columns
@lru_cache(maxsize=2**14)
def get_description(column: str) -> str:
    """Return what an estimator column or the start of a family holds, or an empty string when no table gives it."""
    listingkey = max(
        (key for key in LISTING_DESCRIPTIONS if column == key or (key.endswith("_") and column.startswith(key))),
        key=len,
        default=None,
    )
    if listingkey is not None:
        return LISTING_DESCRIPTIONS[listingkey]
    info = get_variable(column)
    prefix = get_prefix_group(column)
    return info.note or (PREFIX_GROUPS[prefix] if prefix is not None else "") or info.longlabel.split(" [")[0]


def get_described_name(column: str) -> str:
    """Return the name of an estimator column with its units and its description, for a search result."""
    units = get_units(column, latex=False)
    description = get_description(column)
    return column + (f" [{units}]" if units else "") + (f": {description}" if description else "")


# a shorter term is often the name of a variable, e.g. Te, and many descriptions hold a word such as "temperature"
MIN_WORD_START_LENGTH = 4


@lru_cache(maxsize=4096)
def description_matches(description: str, searchterm: str) -> bool:
    """Return whether the description holds each word of the search term.

    A word of the term can be the start of a word of the description, e.g. "electron temp" in the field of the viewer.
    A term of fewer than MIN_WORD_START_LENGTH characters must be a whole word.
    """
    termwords = re.findall(r"\w+", searchterm.lower())
    words = re.findall(r"\w+", description.lower())
    if len(searchterm.strip()) < MIN_WORD_START_LENGTH:
        return bool(termwords) and set(termwords) <= set(words)

    return bool(termwords) and all(any(word.startswith(start) for word in words) for start in termwords)


def search_variables(columns: Sequence[str], searchterms: Collection[str]) -> list[str]:
    """Return the columns whose name or description matches a search term, or every column when there is no term.

    The terminal and the viewer use this search. It ignores the case. An exact name comes first, then each name that
    holds a term, then each description that description_matches accepts. Each of these groups keeps the order of the
    columns.
    """
    terms = [term.strip().lower() for term in searchterms if term.strip()]
    if not terms:
        return list(columns)

    exactnames: list[str] = []
    names: list[str] = []
    described: list[str] = []
    for column in columns:
        name = column.lower()
        if name in terms:
            exactnames.append(column)
        elif any(term in name for term in terms):
            names.append(column)
        elif any(description_matches(get_description(column), term) for term in terms):
            described.append(column)

    return [*exactnames, *names, *described]


def get_units(name: str, *, latex: bool = True) -> str | None:
    """Return the units of an estimator variable, or None when it carries none.

    The name can be a whole column name such as nniso_Fe56, or the start of a family such as nniso. A
    trailing underscore makes no difference. With latex=False the units come back without the
    mathematics marks that a plot label needs.
    """
    key = name.rstrip("_").removesuffix("_prevtimestep")
    parts = key.split("_")

    units = unitsof(key)
    if not units:
        units = next((value for suffix, value in UNITS_BY_SUFFIX.items() if key.endswith(suffix)), "")
    if not units:
        # a name can carry the whole quantity at its end, e.g. init_volume and heating_heating_dep/total_dep, or at its
        # start, e.g. gamma_NT_Ar_I. An element at the end names no quantity, e.g. Te in nnelement_Te is tellurium
        endings = ["_".join(parts[start:]) for start in range(1, len(parts))]
        starts = ["_".join(parts[:stop]) for stop in range(len(parts) - 1, 0, -1)]
        candidates = [*starts, *endings] if parts[-1] in get_elsymbolset() else [*endings, *starts]
        units = next((found for candidate in candidates if (found := unitsof(candidate))), "")

    if not units:
        return None

    return units if latex else units.translate(str.maketrans("", "", "${}"))


def unitsof(key: str) -> str:
    """Return the units that the table gives for an exact key, or an empty string."""
    return VARIABLES[key].units if key in VARIABLES else ""


def parse_species(suffix: str) -> str | None:
    """Return the species that the suffix names, or None when it names no element, ion, or isotope."""
    elsymbol, sep, rest = suffix.partition("_")
    if elsymbol not in get_elsymbolset():
        # an isotope joins the mass number to the symbol, e.g. Ni56
        stem = suffix.rstrip(string.digits)
        return suffix if not sep and stem != suffix and stem in get_elsymbolset() else None

    if not sep:
        return elsymbol

    # an ion stage takes a space, e.g. nnion_Fe_II names the ion "Fe II"
    if decode_roman_numeral(rest) > 0:
        return f"{elsymbol} {rest}"

    # any other suffix keeps its underscore, because that is how the column name joins it
    return suffix if rest == "otherstable" else None


def split_species_suffix(colname: str) -> tuple[str, str] | None:
    """Return the family and the species of a column such as nnion_Fe_II, or None when it has no species.

    The families that name one species for each column are the largest part of the estimator columns, thus
    a listing that repeats every one of them is hard to read.

    Each split of the name is tried, from the longest suffix to the shortest. One regular expression is
    not enough, because a symbol such as C or V is also a Roman numeral: in init_X_C the first reading
    takes X as the element and _C as the ion stage, and that reading has to give way to init_X and C.
    """
    parts = colname.split("_")
    for index in range(1, len(parts)):
        if species := parse_species("_".join(parts[index:])):
            return ("_".join(parts[:index]), species)

    return None


def summarise_ions(species: Collection[str]) -> str:
    """Return a compact listing of ions, e.g. "Fe I-V", or the plain names when they are not all ions."""
    stages: dict[str, list[int]] = defaultdict(list)
    for name in species:
        elsymbol, _, stage = name.partition(" ")
        stagenumber = decode_roman_numeral(stage)
        if stagenumber < 1:
            return ", ".join(sorted(species))
        stages[elsymbol].append(stagenumber)

    romans = roman_numerals
    parts = []
    for elsymbol in sorted(stages):
        # a gap must break the range, e.g. Fe I and Fe III without Fe II give "Fe I, Fe III". One range
        # from the lowest to the highest stage would name nnion_Fe_II, which the model does not hold
        for run in contiguous_runs(sorted(set(stages[elsymbol]))):
            low, high = run[0], run[-1]
            parts.append(f"{elsymbol} {romans[low]}" if low == high else f"{elsymbol} {romans[low]}-{romans[high]}")

    return ", ".join(parts)


def format_units(name: str) -> str:
    """Return the units of a variable in square brackets, ready for a terminal, or an empty string.

    A variable that carries no unit gives its note instead.
    """
    # get_units normalises the name before it looks it up, thus the note must use the same key
    units = get_units(name, latex=False) or get_variable(name).note

    return f" [{units}]" if units else ""


# Above this count, a family of nuclides gives a summary rather than every name. A kilonova model holds
# more than 2000 of them, which no terminal can show.
MAXSPECIES_LISTED = 60


def species_placeholder(species: Collection[str]) -> str:
    """Return the name of what a family takes, e.g. "ion", or "element or nuclide" for a mixed family.

    The family init_X_ takes the mass fraction of an element such as init_X_Fe, and also of one nuclide
    such as init_X_Fe52, thus one word cannot name what it takes.
    """
    kinds = {"ion" if " " in name else "element" if name in get_elsymbolset() else "nuclide" for name in species}

    return " or ".join(sorted(kinds))


def summarise_nuclides(species: Collection[str]) -> str:
    """Return one line that counts the species of a family and names the elements that they cover."""
    symbols = {name.removesuffix("_otherstable").rstrip(string.digits) for name in species}
    known = sorted((one for one in symbols if one in get_elsymbolset()), key=get_atomic_number)
    across = f", {known[0]} to {known[-1]}" if known else ""

    # a family that names an element as well as a nuclide counts both, and the count of the elements
    # then makes the phrase "of N elements" repeat itself
    bare = sum(name in get_elsymbolset() for name in species)
    counts = (
        f"{bare} elements and {len(species) - bare} nuclides"
        if bare
        else f"{len(species)} nuclides of {len(symbols)} elements"
    )

    return f"{counts}{across}. For a full list pass --listnuclides"


def wrap_listing(text: str) -> str:
    """Return the text in indented lines that a terminal can show."""
    return textwrap.fill(text, width=110, initial_indent="    ", subsequent_indent="    ")


def summarise_family(family: str, species: Collection[str], *, fullnuclides: bool) -> list[str]:
    """Return a heading with the units and the description of a family such as nnion, and the list of its species."""
    listing = summarise_ions(species)
    # summarise_ions gives back the plain names when the species are nuclides and not ions, thus a
    # family of thousands of nuclides would fill the terminal. A family of bare element symbols stays
    # whole, because 83 of them take three lines and no name of them is a nuclide
    nuclides = [one for one in species if one not in get_elsymbolset()]
    if not fullnuclides and nuclides and len(species) > MAXSPECIES_LISTED and listing == ", ".join(sorted(species)):
        listing = summarise_nuclides(species)

    heading = f"  {family}_<{species_placeholder(species)}>  ({len(species)}){format_units(family)}"
    return [f"{heading}: {get_description(f'{family}_')}".rstrip(), wrap_listing(listing)]


def describe_columns(columns: Collection[str], *, fullnuclides: bool = False) -> str:
    """Return a listing with the units and the description of each column, in the order of the columns.

    The columns of a family such as nnion_Fe_II share one entry, because a model can hold thousands of them.
    """
    families: dict[str, list[str]] = defaultdict(list)
    for colname in columns:
        if split := split_species_suffix(colname):
            families[split[0]].append(split[1])

    lines = [f"{len(columns)} estimator variable{'' if len(columns) == 1 else 's'}:", ""]
    for colname in columns:
        family = split[0] if (split := split_species_suffix(colname)) else ""
        if len(families.get(family, ())) < 2:
            lines.append(f"  {get_described_name(colname)}")
        elif split and split[1] == families[family][0]:
            lines.extend(summarise_family(family, families[family], fullnuclides=fullnuclides))

    return "\n".join(lines)


def summarise_columns(columns: Collection[str], *, fullnuclides: bool = False) -> str:
    """Return a listing of the estimator columns, with each family and each group on one line."""
    families: dict[str, list[str]] = defaultdict(list)
    groups: dict[str, list[str]] = defaultdict(list)
    plain: list[str] = []
    for colname in columns:
        if split := split_species_suffix(colname):
            families[split[0]].append(split[1])
        elif prefix := get_prefix_group(colname):
            groups[prefix].append(colname.removeprefix(prefix))
        else:
            plain.append(colname)

    lines = [f"{len(columns)} estimator variables:"]
    # a search of the listing can remove every plain column, thus write this section only when one stays
    if plain:
        lines.extend([
            "",
            f"  ({len(plain)}): one value for each cell and timestep",
            wrap_listing(", ".join(f"{name}{format_units(name)}" for name in sorted(plain))),
        ])

    for prefix in sorted(groups):
        members = sorted(groups[prefix])
        # a variant gives the same quantity in other units, thus name the variants in the heading and
        # leave the base names alone, e.g. vel_<name>, vel_<name>_on_c, and vel_<name>_kmps
        bases: dict[str, list[str]] = defaultdict(list)
        for name in members:
            suffix = next(one for one in reversed(VARIANT_SUFFIXES) if name.endswith(one))
            bases[name.removesuffix(suffix)].append(suffix)

        variants = [one for one in VARIANT_SUFFIXES if any(one in found for found in bases.values())]

        # The heading names each base against each variant, thus it describes the group only when the
        # model holds every one of those columns. A model that holds vel_r_max_kmps and vel_r_min_kmps
        # but no vel_r_mid_kmps takes the full listing below, which names each column that it holds.
        if len(variants) > 1 and len(members) == len(bases) * len(variants):
            # each variant gives the same quantity in one unit, thus the heading names them in order and
            # the base names stay bare
            names = ", ".join(f"{prefix}<name>{one}" for one in variants)
            headingunits = " " + ", ".join(format_units(prefix + next(iter(bases)) + one).strip() for one in variants)
            memberlist = sorted(bases)
        else:
            names = f"{prefix}<name>"
            # otherwise the members can disagree, e.g. init_rho and init_kinetic_en_erg, thus one heading
            # cannot name their units and each member takes its own
            memberunits = {format_units(prefix + name) for name in members}
            headingunits = memberunits.pop() if len(memberunits) == 1 else ""
            memberlist = [name + ("" if headingunits else format_units(prefix + name)) for name in members]

        lines.extend([
            "",
            f"  {names}  ({len(members)}){headingunits}: {PREFIX_GROUPS[prefix]}",
            wrap_listing(", ".join(memberlist)),
        ])

    for family in sorted(families):
        lines.extend(["", *summarise_family(family, families[family], fullnuclides=fullnuclides)])

    return "\n".join(lines)


def get_varname_formatted(varname: str) -> str:
    """Return the name of an estimator variable in LaTeX, or the name unchanged when the table has none."""
    return get_variable(varname).name or varname


def get_units_string(variable: str) -> str:
    """Return an estimator variable's units in square brackets, or an empty string when it has none."""
    return f" [{units}]" if (units := get_units(variable)) else ""


def estimator_colsortkey(col: str) -> str:
    """Sort timestep, modelgridindex, and titeration first, then the remaining columns alphabetically."""
    return f"-{col!r}" if col in {"timestep", "modelgridindex", "titeration"} else col


def get_rankbatch_parquetpath(folderpath: Path | str, batch_mpiranks: Sequence[int], batchindex: int) -> Path:
    """Return the path of the parquet cache for one batch of MPI ranks."""
    filename = f"estimbatch{batchindex:02d}_{batch_mpiranks[0]:04d}_{batch_mpiranks[-1]:04d}.out.parquet"
    return get_parquet_cache_name(Path(folderpath) / filename)


# With the option WRITE_COMBINED_ALLRANK_OUT_FILES, ARTIS writes the estimators of all ranks into this file of a job
# folder. Without the option, ARTIS writes one file for each rank. scripts/combine_allrank_out_files.py of ARTIS makes
# the same file from the files of the ranks.
ALLRANKS_TEXTFILENAME = "estimators_allranks.out"

# get_rank_outputfiles selects the same file of each rank as find_estimator_file() in rust/src/estimators.rs
RANK_TEXTFILENAME_FORMAT = "estimators_{mpirank:04d}.out"


def get_allranks_textfile(folderpath: Path | str) -> Path | None:
    """Return the estimator file of all ranks in a job folder, e.g. estimators_allranks.out.zst, or None."""
    return firstexisting_or_none(ALLRANKS_TEXTFILENAME, folder=folderpath, tryzipped=True, search_subfolders=False)


def get_allranks_parquetpath(folderpath: Path | str) -> Path:
    """Return the path of the parquet cache of all the estimators of a job folder.

    A conversion writes this one cache from either form of text: the file of all ranks or the files of the ranks.
    """
    return Path(folderpath) / f"{ALLRANKS_TEXTFILENAME}.parquet"


class RankFileStat(t.NamedTuple):
    """The path of the estimator file of a rank, the time of its last change, and its size."""

    path: Path
    mtime: float
    size: int


def get_rankfile_stats(folderpath: Path | str) -> dict[int, RankFileStat]:
    """Return the state of each rank's estimator file, keyed by MPI rank.

    get_rank_outputfiles selects the file of each rank, thus a leftover sibling cannot decide the freshness. Each stat
    on Lustre is a request to a server, thus one check of a cache takes one result of this function. Do not keep the
    result after a conversion or for a later check. A job can change the files.
    """
    stats = {}
    for rank, rankfile in get_rank_outputfiles(Path(folderpath), RANK_TEXTFILENAME_FORMAT).items():
        filestat = rankfile.stat()
        stats[rank] = RankFileStat(rankfile, filestat.st_mtime, filestat.st_size)
    return stats


def get_estimator_textsource(
    folderpath: Path | str, mpiranks: Sequence[int], rankfile_stats: Mapping[int, RankFileStat]
) -> tuple[Path | None, float | None, bool]:
    """Return the estimator text of a job folder, the newest time of its change, and whether the text is complete.

    The first value is the estimator file of all ranks, or None for the files of the ranks. The files of the ranks win
    over an older file of all ranks. The script of ARTIS can combine the files of a job that still runs. sn3d then adds
    timesteps to the files of the ranks, thus a newer file of a rank shows that the file of all ranks is stale.
    mpiranks gives the ranks that the files of the ranks must hold. An empty sequence checks no rank.

    An incomplete set of files of the ranks cannot give a cache, e.g. when a user keeps only the file of rank 0. When no
    cache holds their text, the file of all ranks then gives the cache. An existing cache stays, because the file of
    all ranks can be older than the text of that cache. rankfile_stats comes from get_rankfile_stats.
    """
    rankfile_mtimes = {rank: filestat.mtime for rank, filestat in rankfile_stats.items()}
    if mpiranks:
        mtime, complete = get_batch_textsource_state(rankfile_mtimes, min(mpiranks), max(mpiranks))
    else:
        mtime, complete = max(rankfile_mtimes.values(), default=None), False

    textfile = get_allranks_textfile(folderpath)
    if textfile is not None:
        textfile_mtime = textfile.stat().st_mtime
        # no tolerance here: a rank file that sn3d wrote soon after the script combined the files holds more timesteps
        if not rankfile_mtimes or max(rankfile_mtimes.values()) <= textfile_mtime:
            return textfile, textfile_mtime, True
        if mpiranks and not complete and not folder_has_estimator_cache(folderpath):
            return textfile, textfile_mtime, True

    return None, mtime, complete


def get_estimator_cache_only_copy_state(
    modelpath: Path, parquetfilepath: Path, rankfilestats: dict[Path, dict[int, RankFileStat]]
) -> tuple[list[int], bool]:
    """Return each rank with no estimator file, and whether the text is older than the text of the cache.

    No conversion can make the cache again in each of the two cases. A conversion reads the estimator file of all
    ranks, or the files of the ranks of the cache. The name of a batch cache gives its ranks, e.g.
    estimbatch00_0000_0099.out.parquet. The metadata of the cache of all the estimators names its ranks. An earlier
    run can have more ranks than input.txt gives now. Thus the ranks of the model apply only to a cache with no such
    metadata.

    get_estimator_textsource gives the text that the reader takes. A file of all ranks that is older than a file of a
    rank is not that text. An absent file of a rank then counts. The reader also keeps a cache when the text is older
    than the text of the cache. Older text cannot hold newer data.

    rankfilestats keeps the stat results of the rank files of each job folder. A job folder of an earlier artistools
    version can hold one batch cache for each 100 ranks. One scan of the folder then serves all of them.
    """
    runfolder = parquetfilepath.parent
    allranks = not parquetfilepath.name.startswith("estimbatch")
    pqmetadata = read_parquet_metadata_or_none(parquetfilepath) if allranks else None
    rankmin, rankmax = (pqmetadata or {}).get("rank_min"), (pqmetadata or {}).get("rank_max")
    if not allranks:
        nameparts = parquetfilepath.name.split("_")
        mpiranks: Sequence[int] = range(int(nameparts[1]), int(nameparts[2].split(".")[0]) + 1)
    elif rankmin is not None and rankmax is not None:
        mpiranks = range(int(rankmin), int(rankmax) + 1)
    else:
        mpiranks = get_mpiranklist(modelpath, only_ranks_withgridcells=True)

    if runfolder not in rankfilestats:
        rankfile_stats: dict[int, RankFileStat] = {}
        for rank, rankfile in get_rank_outputfiles(runfolder, RANK_TEXTFILENAME_FORMAT).items():
            # get_rank_outputfiles takes the names of the files, thus a link to an absent file gives no stat result
            try:
                filestat = rankfile.stat()
            except OSError:
                continue
            if stat.S_ISREG(filestat.st_mode):
                rankfile_stats[rank] = RankFileStat(rankfile, filestat.st_mtime, filestat.st_size)
        rankfilestats[runfolder] = rankfile_stats
    rankfile_stats = rankfilestats[runfolder]
    textfile, textsource_mtime, complete = get_estimator_textsource(runfolder, mpiranks, rankfile_stats)
    if textfile is None and not complete:
        return [rank for rank in mpiranks if rank not in rankfile_stats], False
    if not allranks:
        return [], bool(get_newer_batch_caches(runfolder, [parquetfilepath], textfile, rankfile_stats))
    return [], text_is_older_than_cache(pqmetadata, textfile, textsource_mtime)


def folder_has_estimator_cache(folderpath: Path | str) -> bool:
    """Return True when a job folder holds a readable cache of all the estimators, or a batch cache."""
    return parquet_is_readable(get_allranks_parquetpath(folderpath)) or bool(get_batch_caches(folderpath))


# The name of a column of a quantity of one ion, element, or isotope, e.g. gamma_R_Fe_II, nnelement_Fe, or nniso_Ni56.
# ARTIS omits a species with no abundance, thus the reader gives a zero where a cell does not write such a column.
# The element "n" is the neutron.
SPECIES_COLUMN_PATTERN = r"_(?:n|[A-Z][a-z]{0,2})_[IVXLC]+$|^nnelement_|^nniso_"

# The version of the estimator parquet cache format. Increase it for a change that makes an older
# cache file incorrect, e.g. a new column, a removed column, or a different data type.
CACHEVERSION = 1

# The reader also reads these versions. The code of #914 wrote the same format as version 2, and such a cache can hold
# the only copy of its timesteps. Thus the next version of the format is 3
CACHE_OTHERVERSIONS: t.Final = (2,)

DEPOSITIONPREFIX = "deposition_"


def get_textsource_mtimes(folderpath: Path | str) -> dict[int, float]:
    """Return the time of the last change of each rank's estimator file, keyed by MPI rank."""
    return {rank: filestat.mtime for rank, filestat in get_rankfile_stats(folderpath).items()}


def get_batch_textsource_state(
    textsource_mtimes: Mapping[int, float], rankmin: int, rankmax: int
) -> tuple[float | None, bool]:
    """Return the newest change time of the text files of a batch, and whether the batch holds them all.

    Every file of the batch counts. One rank file that a restart rewrote makes the whole batch cache
    stale, thus no single file can decide for the others. A user keeps the cache of a job folder and drops
    the text files, sometimes every file except the one of rank 0. Such a batch is incomplete: the
    files that remain say nothing about the files that are gone, and no conversion can take place.
    """
    batchmtimes = [mtime for rank, mtime in textsource_mtimes.items() if rankmin <= rank <= rankmax]
    return max(batchmtimes, default=None), len(batchmtimes) == rankmax - rankmin + 1


def rankbatch_cache_cannot_be_rebuilt(parquetfilepath: Path, *, textsource_complete: bool) -> bool:
    """Return True when the cache is readable and the estimator text files cannot replace it.

    A conversion needs the text file of every rank of the batch. The archive of a model folder removes those files,
    sometimes every file except the one of rank 0, thus no conversion can take place. A damaged cache
    is no source at all, thus only a readable parquet counts.
    """
    return not textsource_complete and parquet_is_readable(parquetfilepath)


def rankbatch_parquet_is_current(
    parquetfilepath: Path, textsource_mtime: float | None, *, textsource_complete: bool
) -> bool:
    """Return True when the reader takes the data of a batch from the parquet cache.

    get_runfolder_timesteps() must name the timesteps that a scan of the model then gives it. A batch
    that holds no full set of text files keeps its cache, because no conversion can replace it, thus
    a readable cache of such a batch answers here even when it is stale. A complete batch converts
    its text files again, thus only a current cache answers there.
    """
    staleness = rankbatch_parquet_staleness(
        parquetfilepath,
        CACHEVERSION,
        textsource_mtime,
        textsource_complete=textsource_complete,
        oldversions=CACHE_OTHERVERSIONS,
    )
    if staleness is None:
        return True

    # the same rule that get_estimators_parquetfile() applies, so that the two agree
    return rankbatch_cache_cannot_be_rebuilt(parquetfilepath, textsource_complete=textsource_complete)


# a batch cache of an artistools version before 2026-10 can have the suffix .tmp. A copy of the user has a different
# suffix, e.g. .bak
BATCH_CACHE_NAME_PATTERN = re.compile(r"estimbatch\d+_(\d+)_(\d+)\.out\.parquet(?:\.tmp)?")


def get_batch_caches(folderpath: Path | str) -> list[Path]:
    """Return the path of each batch cache of a job folder."""
    return sorted(
        path
        for path in Path(folderpath).glob("estimbatch*.out.parquet*")
        if BATCH_CACHE_NAME_PATTERN.fullmatch(path.name)
    )


def get_batch_cache_textsource_state(
    batchcache: Path, textsource_mtimes: Mapping[int, float]
) -> tuple[float | None, bool]:
    """Return the newest time of the files of the ranks of a batch cache, and whether the folder holds them all.

    The name of the cache gives the range of its ranks, e.g. estimbatch00_0000_0099, thus no caller needs a rank list.
    """
    match = BATCH_CACHE_NAME_PATTERN.fullmatch(batchcache.name)
    assert match is not None
    return get_batch_textsource_state(textsource_mtimes, int(match[1]), int(match[2]))


def get_current_batch_caches(folderpath: Path | str) -> list[Path]:
    """Return each batch cache of a job folder whose data the reader takes in place of the files of its ranks."""
    batchcaches = get_batch_caches(folderpath)
    if not batchcaches:
        return []
    textsource_mtimes = get_textsource_mtimes(folderpath)
    currentcaches = []
    for batchcache in batchcaches:
        mtime, complete = get_batch_cache_textsource_state(batchcache, textsource_mtimes)
        if rankbatch_parquet_is_current(batchcache, mtime, textsource_complete=complete) or text_is_older_than_cache(
            read_parquet_metadata_or_none(batchcache), None, mtime
        ):
            currentcaches.append(batchcache)
    return currentcaches


def get_textsource_name(textfile: Path | None) -> str:
    """Return the name of the form of the estimator text. The cache of all the estimators keeps it in its metadata."""
    return "rank files" if textfile is None else "allranks file"


def read_parquet_metadata_or_none(parquetfilepath: Path) -> dict[str, str] | None:
    """Return the metadata of a parquet file, or None for a file that is absent or damaged."""
    try:
        return pl.read_parquet_metadata(parquetfilepath)
    except (FileNotFoundError, pl.exceptions.PolarsError, OSError):
        return None


def allranks_textsource_change(
    pqmetadata: Mapping[str, str] | None, textfile: Path | None, rankfile_stats: Mapping[int, RankFileStat]
) -> str | None:
    """Return the reason why the cache of all the estimators is stale although its stamp is current, else None.

    The tolerance of MTIME_TOLERANCE_S hides two changes of the text. The form of the text can change. For example, a
    user removes the file of all ranks, and sn3d then writes the files of the ranks. sn3d can also add to the text
    after the read of the conversion, e.g. during the write of the cache, or it can write the rest of a timestep that
    the conversion dropped as incomplete. The cache thus keeps the form and the size of its text. A cache without these
    stamps gives no reason. pqmetadata holds the metadata of the cache, or None for a cache that is absent or damaged.
    """
    if pqmetadata is None:
        return None
    foundsource = pqmetadata.get("textsource")
    expectedsource = get_textsource_name(textfile)
    if foundsource is not None and foundsource != expectedsource:
        return f"the cache holds the {foundsource}, but the text is now the {expectedsource}"
    stampedsize = pqmetadata.get("textsource_size")
    if stampedsize is None:
        return None
    # a compression of the text after the conversion keeps its time and changes its size, thus the size can show a
    # change only in a text with the same compression as the stamp
    textfiles = [textfile] if textfile is not None else [filestat.path for filestat in rankfile_stats.values()]
    stampedcompression = pqmetadata.get("textsource_compression")
    if stampedcompression is not None and stampedcompression != get_text_compression(textfiles):
        return None
    textbytes = (
        textfile.stat().st_size if textfile is not None else sum(filestat.size for filestat in rankfile_stats.values())
    )
    if (textsize := str(textbytes)) != stampedsize:
        return f"the text changed from {stampedsize} to {textsize} bytes after the conversion"
    return None


# zstd and the ustar format of tar keep only the whole seconds of the time of a file, e.g. of estimators_allranks.out
CUT_MTIME_TOLERANCE_S = 1.0


def text_is_older_than_cache(
    pqmetadata: Mapping[str, str] | None, textfile: Path | None, textsource_mtime: float | None
) -> bool:
    """Return True when the estimator text is older than the text of a cache of the estimators.

    Older text cannot hold newer data. For example, the script of ARTIS combined the files of the ranks while the job
    still ran, and the user later removed the files of the ranks. A conversion of the older text would then replace
    the cache with fewer timesteps, thus the cache stays. A cache of a different format version cannot stay, because
    the reader cannot read it. The conversion of the older text then replaces it. A cache with no format version comes
    from an earlier artistools version, and the reader can read it.

    A file system can move the time of a file. Thus a cache of the same form of the text has the tolerance
    MTIME_TOLERANCE_S. The two forms are different files, and a short timestep takes a few seconds. Thus the files of
    the ranks can hold one more timestep than a file of all ranks that is a few seconds older. A cache of the other form
    has only the tolerance CUT_MTIME_TOLERANCE_S.

    pqmetadata holds the metadata of the cache, or None for a cache that is absent or damaged. The text of a batch
    cache is always the files of the ranks. textfile is the file of all ranks, or None for the files of the ranks.
    """
    if textsource_mtime is None or pqmetadata is None:
        return False
    if pqmetadata.get("cacheversion", str(CACHEVERSION)) not in {str(v) for v in (CACHEVERSION, *CACHE_OTHERVERSIONS)}:
        return False
    stampedmtime = get_stamped_mtime(pqmetadata)
    issameform = pqmetadata.get("textsource", get_textsource_name(None)) == get_textsource_name(textfile)
    tolerance_s = MTIME_TOLERANCE_S if issameform else CUT_MTIME_TOLERANCE_S
    return stampedmtime is not None and textsource_mtime < stampedmtime - tolerance_s


def get_stamped_mtime(pqmetadata: Mapping[str, str] | None) -> float | None:
    """Return the time of the text of a cache from its metadata, or None for a cache with no such time."""
    try:
        return None if pqmetadata is None else float(pqmetadata["textsource_mtime"])
    except (KeyError, ValueError):
        return None


def get_newer_batch_caches(
    folderpath: Path | str,
    batchcaches: Sequence[Path],
    textfile: Path | None,
    rankfile_stats: Mapping[int, RankFileStat],
) -> list[Path]:
    """Return each of the batch caches that holds newer text than the folder and the cache of all the estimators.

    An earlier artistools version made the batch caches from the files of the ranks. A user can later remove these
    files and keep an older file of all ranks. An example is a file that the script of ARTIS combined while the job
    still ran. That file holds fewer timesteps, thus such a batch cache is the only copy of its data. textfile is the
    file of all ranks that is the text source, or None for the files of the ranks.
    """
    if not batchcaches:
        return []
    allranks_stamp = get_stamped_mtime(read_parquet_metadata_or_none(get_allranks_parquetpath(folderpath)))
    allranks_mtime = None if textfile is None else textfile.stat().st_mtime
    rankfile_mtimes = {rank: filestat.mtime for rank, filestat in rankfile_stats.items()}
    newercaches = []
    for batchcache in batchcaches:
        text_mtime = allranks_mtime
        if textfile is None:
            rankfiles_mtime, complete = get_batch_cache_textsource_state(batchcache, rankfile_mtimes)
            text_mtime = rankfiles_mtime if complete else None
        othermtimes = [mtime for mtime in (text_mtime, allranks_stamp) if mtime is not None]
        if othermtimes and text_is_older_than_cache(
            read_parquet_metadata_or_none(batchcache), textfile, max(othermtimes)
        ):
            newercaches.append(batchcache)
    return newercaches


def is_complete_set_of_batch_caches(
    folderpath: Path | str, batchcaches: Sequence[Path], newercaches: Sequence[Path], mpiranklist: Sequence[int]
) -> bool:
    """Return True if the reader takes the newer batch caches as the only source of a job folder.

    batchcaches holds each batch cache of the folder, and newercaches comes from get_newer_batch_caches. The folder
    must hold one newer cache for each batch of the ranks, and no other batch cache. An older cache can hold fewer
    timesteps than the text. A cache of other ranks comes from an earlier run with a different count of ranks.

    The check is the same for a scan of a few cells. Otherwise the selection of the cells changes the source of the
    data.
    """
    batches = enumerate(batched(mpiranklist, 100, strict=False))
    expectedcaches = [get_rankbatch_parquetpath(folderpath, mpiranks, batchindex) for batchindex, mpiranks in batches]
    return bool(newercaches) and set(newercaches) == set(expectedcaches) == set(batchcaches)


def get_parquet_timesteps(parquetfilepath: Path) -> tuple[int, ...]:
    """Return the sorted timesteps of a cache of the estimators. A cache of empty cells can hold no columns."""
    lzcache = pl.scan_parquet(parquetfilepath, glob=False)
    if "timestep" not in lzcache.collect_schema():
        return ()
    return tuple(lzcache.select("timestep").unique().sort("timestep").collect()["timestep"].to_list())


def allranks_parquet_is_current(folderpath: Path | str) -> bool:
    """Return True when the reader takes the data of a job folder from its cache of all the estimators.

    The metadata of the cache names its ranks, thus a caller such as get_runfolder_timesteps() needs no rank list.
    """
    parquetfilepath = get_allranks_parquetpath(folderpath)
    if (pqmetadata := read_parquet_metadata_or_none(parquetfilepath)) is None:
        return False

    rankmin, rankmax = pqmetadata.get("rank_min"), pqmetadata.get("rank_max")
    mpiranks = range(int(rankmin), int(rankmax) + 1) if rankmin is not None and rankmax is not None else ()
    rankfile_stats = get_rankfile_stats(folderpath)
    textfile, textsource_mtime, textsource_complete = get_estimator_textsource(folderpath, mpiranks, rankfile_stats)
    if text_is_older_than_cache(pqmetadata, textfile, textsource_mtime):
        return True
    if textsource_complete and allranks_textsource_change(pqmetadata, textfile, rankfile_stats) is not None:
        return False
    return rankbatch_parquet_is_current(parquetfilepath, textsource_mtime, textsource_complete=textsource_complete)


def get_allranks_timesteps(folderpath: Path, modelfolder: Path) -> tuple[int, ...] | None:
    """Return the timesteps of the cache of all the estimators, or of the estimator file of all ranks.

    The batch caches can hold newer text than both. The function then returns their timesteps, if
    is_complete_set_of_batch_caches() accepts them. The function reads a current cache before the text. A stale cache
    can hold fewer timesteps than the text, e.g. while ARTIS still runs. The function then reads the file of all ranks.

    None says that the folder has neither, thus the caller reads the batch caches or the files of the ranks. The tuple
    keeps the repeated timestep of a restart. modelfolder gives the ranks. The folder of folderpath can be a link to a
    different disk, thus its parent is not always the model folder.
    """
    hastextfile = get_allranks_textfile(folderpath) is not None
    batchcaches = get_batch_caches(folderpath)
    if batchcaches and (hastextfile or get_allranks_parquetpath(folderpath).is_file()):
        rankfile_stats = get_rankfile_stats(folderpath)
        textfile = get_folder_textfile(folderpath, modelfolder, rankfile_stats)
        newercaches = get_newer_batch_caches(folderpath, batchcaches, textfile, rankfile_stats)
        if newercaches:
            metadata = read_parquet_metadata_or_none(get_allranks_parquetpath(folderpath))
            ranks = get_estimator_job_ranks(folderpath, modelfolder, rankfile_stats, metadata, batchcaches)
            if is_complete_set_of_batch_caches(folderpath, batchcaches, newercaches, ranks):
                return tuple(sorted({ts for batchcache in newercaches for ts in get_parquet_timesteps(batchcache)}))

    if allranks_parquet_is_current(folderpath):
        return get_parquet_timesteps(get_allranks_parquetpath(folderpath))
    textfile = get_folder_textfile(folderpath, modelfolder, get_rankfile_stats(folderpath)) if hastextfile else None
    return None if textfile is None else tuple(estimtimesteps(textfile))


def get_folder_textfile(folderpath: Path, modelfolder: Path, rankfile_stats: Mapping[int, RankFileStat]) -> Path | None:
    """Return the estimator file of all ranks if it is the text source of a job folder, else None.

    Only a newer file of a rank makes the ranks of the model necessary. Thus the timesteps of most folders need no
    input.txt and no model.txt.
    """
    textfile, _, _ = get_estimator_textsource(folderpath, (), rankfile_stats)
    if textfile is None and get_allranks_textfile(folderpath) is not None:
        ranks = get_estimator_job_ranks(folderpath, modelfolder, rankfile_stats, None, ())
        textfile, _, _ = get_estimator_textsource(folderpath, ranks, rankfile_stats)
    return textfile


def get_ranks_of_model_folder(modelfolder: Path) -> Sequence[int]:
    """Return the ranks that write estimators, or no rank for a folder with no input files, e.g. a copied job folder."""
    try:
        return get_mpiranklist(modelfolder, only_ranks_withgridcells=True)
    except FileNotFoundError:
        return ()


def get_estimator_job_ranks(
    jobfolder: Path,
    modelfolder: Path,
    rankfile_stats: Mapping[int, RankFileStat],
    cachemetadata: Mapping[str, str] | None,
    batchcaches: Sequence[Path],
) -> range:
    """Return the contiguous range of ranks that wrote the estimators of this job.

    A restart can change the rank count in input.txt. The log and the assignments give the count for this job.
    Without them, the files can show extra ranks. A conversion must also cover each rank of the cache it replaces.
    """
    from artistools.logs import get_logged_rank_count

    rankcount = get_logged_rank_count(jobfolder)
    if rankcount is None and (assignments := scan_rankassignments(jobfolder)) is not None:
        rankcount = assignments.filter(pl.col("ndo") > 0).select(pl.col("rank").max() + 1).collect().item()
    if rankcount is None:
        rankcount = max(len(get_ranks_of_model_folder(modelfolder)), max(rankfile_stats, default=-1) + 1)
    else:
        # a copied job folder can have no model.txt, thus the count of its log or its assignments applies as it is
        with contextlib.suppress(FileNotFoundError):
            rankcount = min(rankcount, get_npts_model(modelfolder))

    if cachemetadata is not None and "rank_max" in cachemetadata:
        rankcount = max(rankcount, int(cachemetadata["rank_max"]) + 1)
    if batchcaches:
        # A separate batch beyond the ranks of a combined file can come from a different run.
        combinedonly = not rankfile_stats and get_allranks_textfile(jobfolder) is not None
        for batchcache in batchcaches:
            match = BATCH_CACHE_NAME_PATTERN.fullmatch(batchcache.name)
            assert match is not None
            if not combinedonly or int(match[1]) < rankcount:
                rankcount = max(rankcount, int(match[2]) + 1)
    return range(rankcount)


# The minimum size of one text batch. 1 GiB of the text of a 3D kilonova model gives a table of about 0.35 GB. On a
# Mac, text batches of 1 GiB gave the same speed as text batches of 2 GiB. The peak memory was 3.7 GB in place of
# 4.9 GB
MIN_TEXTBATCH_BYTES = 1024**3

# The zstd level of the cache. For the cache of 4.0 GB of text, level 9 took 1.2 s and level 13 took 2.3 s, and each
# cache was 0.62 GB
CACHE_ZSTD_LEVEL = 9

# A part exists only during the conversion, thus the speed is more important than the size. On Leonardo, the parts
# of 4.6 GB of text took 1.8 s to write and 3.6 s to read with no compression. With lz4, they took 4.6 s and 7.1 s,
# and they were half as large
PART_COMPRESSION: t.Final = "uncompressed"


class ParquetPart(t.NamedTuple):
    """A parquet part of one timestep of a conversion, and the facts about its rows that the later steps need.

    The facts come from the rows in memory. A read of each part on Lustre took 24 s for a large model, because the
    footer of a parquet file of 2620 columns is large.
    """

    path: Path
    cellcount: int
    firstcell: int
    lastcell: int
    cellsinorder: bool
    schema: pl.Schema


# The parts of a conversion of the estimator text. Each key is a timestep, and each value lists the parts of that
# timestep in the order of the text
type TimestepParts = dict[int, list[ParquetPart]]


def write_parquet_part(dftimestep: pl.DataFrame, partpath: Path) -> ParquetPart:
    """Write the rows of one timestep to a parquet part, and return the part."""
    dftimestep.write_parquet(partpath, compression=PART_COMPRESSION)
    cells = dftimestep["modelgridindex"]
    return ParquetPart(
        path=partpath,
        cellcount=cells.n_unique(),
        firstcell=int(cells[0]),
        lastcell=int(cells[-1]),
        cellsinorder=cells.is_sorted(),
        schema=dftimestep.schema,
    )


def write_text_batch_parts(dftextbatch: pl.DataFrame, partsfolder: Path, timestepparts: TimestepParts) -> None:
    """Write each timestep of a text batch to a parquet part, and add each part to timestepparts.

    A cache holds the rows in the order of the timesteps. One part for each timestep and text batch gives that order to
    a scan of the parts, thus a sort of the full table is not necessary.
    """
    if dftextbatch.height == 0:
        return
    dftextbatch = dftextbatch.with_columns(
        cs.by_name("titeration", "timestep", "modelgridindex", require_all=False).cast(pl.Int32)
    )
    timestepcol = dftextbatch["timestep"]
    if timestepcol.is_sorted():
        # a slice shares the memory of the text batch, and partition_by copies it. The file of all ranks gives the
        # timesteps in ascending order
        runlengths = timestepcol.rle().struct.unnest()
        runstarts = runlengths["len"].cum_sum() - runlengths["len"]
        timestepframes = [
            (timestep, dftextbatch.slice(runstart, runlength))
            for timestep, runstart, runlength in zip(runlengths["value"], runstarts, runlengths["len"], strict=True)
        ]
    else:
        timestepframes = [
            (timestep, dftimestep)
            for (timestep,), dftimestep in dftextbatch.partition_by(
                "timestep", maintain_order=True, as_dict=True
            ).items()
        ]
    for timestep, dftimestep in timestepframes:
        assert isinstance(timestep, int)
        parts = timestepparts.setdefault(timestep, [])
        parts.append(write_parquet_part(dftimestep, partsfolder / f"ts{timestep:05d}_part{len(parts):05d}.parquet"))


def convert_text_to_parts(state: "EstimatorBatchState", partsfolder: Path) -> TimestepParts:
    """Convert the estimator text of a cache to parquet files of each timestep in partsfolder.

    The text is the estimator file of all ranks, or the files of the ranks of the cache. The memory holds a maximum of
    two text batches, thus the size of the table has no limit. The table of a large 3D model is larger than the
    memory that a login node gives to one user.
    """
    from concurrent.futures import ThreadPoolExecutor

    timestepparts: TimestepParts = {}
    # a text of empty cells gives the key columns and no row. Only a text with no complete cell gives no column
    textholdscell = False
    pendingwrite: Future[None] | None = None

    with ThreadPoolExecutor(max_workers=1) as partwriter:

        def submit_text_batch(dftextbatch: pl.DataFrame) -> None:
            # one thread writes a text batch while the reader parses the next one. This function first waits for the
            # write of the previous text batch, thus the memory holds a maximum of two text batches
            nonlocal textholdscell, pendingwrite
            textholdscell |= dftextbatch.width > 0
            if pendingwrite is not None:
                pendingwrite.result()
            pendingwrite = partwriter.submit(write_text_batch_parts, dftextbatch, partsfolder, timestepparts)

        if state.textfile is not None:
            textsize_mib = state.textfile.stat().st_size / 1024 / 1024
            print(
                f"    Reading {state.textfile.name} ({textsize_mib:.1f} MiB) in {state.runfolder.name}...",
                end="",
                flush=True,
            )
            estimparse_allranks_textbatches(state.textfile, MIN_TEXTBATCH_BYTES, submit_text_batch)
        else:
            print(f"    Reading {len(state.mpiranks)} estimator files in {state.runfolder.name}...", end="", flush=True)
            estimparse_textbatches(
                state.runfolder, min(state.mpiranks), max(state.mpiranks), MIN_TEXTBATCH_BYTES, submit_text_batch
            )
        if pendingwrite is not None:
            pendingwrite.result()

    if not textholdscell:
        # a job that stopped during the write of the first cell leaves a text with no complete cell. A cache with no
        # row adds nothing to a scan
        print_warning(f"{state.runfolder}: the estimator text holds no complete cell, thus the cache holds no row")
    return timestepparts


def get_timestep_cellcount(parts: Sequence[ParquetPart]) -> int:
    """Return the count of the cells of a timestep.

    A text can hold a cell more than one time, e.g. a text that a user joined from two jobs. Thus the count of the
    rows can be larger. The parts hold different cells if their ranges of cells are apart. Otherwise the function
    reads the cells of the parts.
    """
    if all(part.cellsinorder for part in parts) and all(
        earlier.lastcell < later.firstcell for earlier, later in pairwise(sorted(parts, key=get_firstcell))
    ):
        return sum(part.cellcount for part in parts)
    if len(parts) == 1:
        return parts[0].cellcount
    return pl.concat([pl.read_parquet(part.path, columns=["modelgridindex"]) for part in parts]).n_unique()


def get_firstcell(part: ParquetPart) -> int:
    """Return the cell of the first row of a parquet part."""
    return part.firstcell


def sort_timestep_parts(timestepparts: TimestepParts, schema: pl.Schema) -> None:
    """Sort the rows of each timestep by cell, if the text gives the cells of a timestep in a different order.

    sn3d and the script of ARTIS write the file of all ranks in the order of the cells, and the files of the ranks
    in a different order. The sort reads one timestep at a time and keeps the order of the text for equal cells.
    """
    for timestep, parts in timestepparts.items():
        if all(part.cellsinorder for part in parts) and all(
            earlier.lastcell <= later.firstcell for earlier, later in pairwise(parts)
        ):
            continue
        dftimestep = (
            scan_timestep_parts({timestep: parts}, schema).sort("modelgridindex", maintain_order=True).collect()
        )
        for part in parts:
            part.path.unlink()
        timestepparts[timestep] = [
            write_parquet_part(dftimestep, parts[0].path.with_name(f"ts{timestep:05d}_sorted.parquet"))
        ]


def get_parts_schema(timestepparts: TimestepParts) -> pl.Schema:
    """Return the columns of all the parts of a conversion, in the order of the cache.

    The conversion takes the schema before it drops the incomplete last timesteps.
    Thus the cache keeps a column even if only those timesteps supply it.
    """
    columntypes: dict[str, pl.DataType] = {"timestep": pl.Int32(), "modelgridindex": pl.Int32()}
    for parts in timestepparts.values():
        for part in parts:
            columntypes.update(part.schema)
    return pl.Schema({colname: columntypes[colname] for colname in sorted(columntypes, key=estimator_colsortkey)})


def scan_timestep_parts(timestepparts: TimestepParts, schema: pl.Schema) -> pl.LazyFrame:
    """Scan the parquet files of a conversion as one table with the columns of schema, in the order of the timesteps.

    ARTIS omits species with zero abundance. Other columns keep their nulls until the reader calculates the deposition.
    """
    parts = [part for timestep in sorted(timestepparts) for part in timestepparts[timestep]]
    if not parts:
        return pl.LazyFrame(schema=schema)
    return pl.scan_parquet(
        [part.path for part in parts], schema=schema, missing_columns="insert", glob=False
    ).with_columns((cs.float() & cs.matches(SPECIES_COLUMN_PATTERN)).fill_null(0))


def get_estimator_textfiles(runfolder: Path, textfile: Path | None) -> list[Path]:
    """Return the files of the estimator text: the file of all ranks, or the file of each rank that the reader reads.

    A leftover sibling, e.g. estimators_0000.out.bak, is not in the list.
    """
    return (
        [textfile] if textfile is not None else list(get_rank_outputfiles(runfolder, RANK_TEXTFILENAME_FORMAT).values())
    )


def get_estimator_textsize(textfiles: Sequence[Path]) -> int:
    """Return the size of the estimator text, which is the sum of the sizes of its files."""
    return sum(file.stat().st_size for file in textfiles)


def convert_unchanged_text_to_parts(
    state: "EstimatorBatchState", partsfolder: Path
) -> tuple[TimestepParts, "EstimatorBatchState", list[Path], int]:
    """Convert the estimator text of a cache to parts, and do it again if a job changed the text.

    sn3d can add a timestep to the text during the read. The time of the text then moves by less than the tolerance
    of the cache stamp, thus a cache with the earlier time would stay current without that timestep. The size of the
    text shows such a change. The returned state holds the form and the time of the text before the last read. The
    third value is the list of the files of that text, and the fourth value is its size. After three reads with a
    change, the state holds a time of zero, which makes the cache stale at the next scan.
    """
    timestepparts: TimestepParts = {}
    for _ in range(3):
        # the parts of the read before this one hold the older text
        for part in partsfolder.iterdir():
            part.unlink()
        # the text source comes just before each read. A change before the read, e.g. while the conversion of an
        # earlier job folder took minutes, thus needs no second read
        textfile, textsource_mtime, textsource_complete = get_estimator_textsource(
            state.runfolder, state.mpiranks, get_rankfile_stats(state.runfolder)
        )
        state = state._replace(
            textfile=textfile, textsource_mtime=textsource_mtime, textsource_complete=textsource_complete
        )
        textfiles = get_estimator_textfiles(state.runfolder, textfile)
        textsize = get_estimator_textsize(textfiles)
        timestepparts = convert_text_to_parts(state, partsfolder)
        textfile_after, textsource_mtime_after, _ = get_estimator_textsource(
            state.runfolder, state.mpiranks, get_rankfile_stats(state.runfolder)
        )
        if (
            textfile_after == textfile
            and get_estimator_textsize(get_estimator_textfiles(state.runfolder, textfile)) == textsize
            and textsource_mtime_after is not None
            and mtime_matches_stamp(str(textsource_mtime), textsource_mtime_after)
        ):
            return timestepparts, state, textfiles, textsize
        print("The text changed during the read.", flush=True)

    print_warning(
        f"{state.runfolder}: the estimator text changed during each of three reads. The cache can lack the last"
        " timestep, thus artistools converts the text again at the next scan."
    )
    return timestepparts, state._replace(textsource_mtime=0.0), textfiles, textsize


def drop_incomplete_last_timesteps(
    timestepparts: TimestepParts, runfolder: Path, nonempty_cellcounts: Mapping[int, int] | None
) -> None:
    """Remove the parts of the last timesteps that hold fewer cells than a complete timestep.

    Each timestep holds a row for each cell that holds matter. A job that stopped during the write of a timestep leaves
    that timestep with the cells of some ranks only. If a restart continues the job, the next job writes the timestep
    again. A file of a rank that is shorter than the others leaves more than one such timestep. The cache then also
    lacks the rows of the other ranks for these timesteps.

    nonempty_cellcounts gives the count of cells that hold matter for each rank. The sum is the same for each number of
    ranks, thus it also finds an incomplete timestep in a job of only one timestep. Without these counts, the other
    timesteps of the job give the count. They also give it when no timestep holds the sum, e.g. because the file of all
    ranks lacks a rank. Otherwise the cache would hold no timestep.
    """
    if not timestepparts:
        return
    cellcounts = {timestep: get_timestep_cellcount(parts) for timestep, parts in timestepparts.items()}
    largest_cellcount = max(cellcounts.values())
    largesttext = f"the largest timestep of the text holds {largest_cellcount} cells"
    if nonempty_cellcounts is not None:
        complete_cellcount = sum(nonempty_cellcounts.values())
        sourcetext = f"modelgridrankassignments.out gives {complete_cellcount} cells for a complete timestep"
        if len(cellcounts) >= 2 and largest_cellcount < complete_cellcount:
            print_warning(
                f"{runfolder}: modelgridrankassignments.out gives {complete_cellcount} cells that hold matter, but no"
                f" timestep of the estimator text holds more than {largest_cellcount} cells. The text possibly lacks"
                " the cells of a rank. Thus each timestep of the cache lacks these cells."
            )
            complete_cellcount = largest_cellcount
            sourcetext = largesttext
    elif len(cellcounts) >= 2:
        complete_cellcount = largest_cellcount
        sourcetext = largesttext
    else:
        return
    incompletetimesteps: list[int] = []
    for timestep in sorted(cellcounts, reverse=True):
        if cellcounts[timestep] >= complete_cellcount:
            break
        incompletetimesteps.insert(0, timestep)
    if not incompletetimesteps:
        return

    counttexts = ", ".join(f"{cellcounts[timestep]} in timestep {timestep}" for timestep in incompletetimesteps)
    print_warning(
        f"{runfolder}: {sourcetext}. The last timesteps hold fewer cells: {counttexts}. The job stopped during the"
        " write of the text, a file of a rank is short, or the job still writes the text. Thus artistools drops these"
        " timesteps."
    )
    for timestep in incompletetimesteps:
        del timestepparts[timestep]


def write_estimator_cache(
    state: "EstimatorBatchState",
    timestepparts: TimestepParts,
    schema: pl.Schema,
    textfiles: Sequence[Path],
    textsize: int,
) -> None:
    """Write the parquet cache of a batch of MPI ranks or of the file of all ranks from the parts.

    The streaming engine of polars reads the parts, thus the memory holds only some rows of the table at a time.
    """
    rankmetadata = (
        {
            "rank_min": str(min(state.mpiranks)),
            "rank_max": str(max(state.mpiranks)),
            "textsource": get_textsource_name(state.textfile),
            # a job that still runs can add to the text after the read, within the tolerance of the cache stamp.
            # The size of the text then shows the change, see allranks_textsource_change()
            "textsource_size": str(textsize),
            "textsource_compression": get_text_compression(textfiles),
        }
        if state.allranks
        else {"batch_rank_min": str(min(state.mpiranks)), "batch_rank_max": str(max(state.mpiranks))}
    )
    write_parquet_atomic(
        scan_timestep_parts(timestepparts, schema),
        state.parquetfile,
        metadata={
            "creationtimeutc": str(dt.datetime.now(dt.UTC)),
            "cacheversion": str(CACHEVERSION),
            "textsource_mtime": str(state.textsource_mtime),
            **rankmetadata,
            "batchindex": str(state.batchindex),
        },
        replaces=state.outdatedparquet,
        compression_level=CACHE_ZSTD_LEVEL,
    )


def get_estimators_parquetfile(
    modelpath: Path, state: "EstimatorBatchState", verbose: bool = False, conversionlabel: str = ""
) -> Path:
    """Return the parquet cache of a batch of MPI ranks or of the file of all ranks, and make it if it is stale.

    The state gives the reason why the cache is stale, because the caller reads the freshness of every cache one time
    with rankbatch_parquet_staleness. A reason of None says that the cache is current. The state also gives the
    identity of the file that the caller saw, because only that file can take the place of a new cache.
    conversionlabel follows the path in the log line of a conversion, e.g. " (2 of 5)".
    """
    parquetfilepath = state.parquetfile
    stalereason = state.stalereason

    assert len(state.mpiranks) == max(state.mpiranks) - min(state.mpiranks) + 1, (
        "mpiranks must be a contiguous range of ranks"
    )
    assert len(set(state.mpiranks)) == len(state.mpiranks), "mpiranks must not contain duplicates"

    if stalereason is not None and rankbatch_cache_cannot_be_rebuilt(
        parquetfilepath, textsource_complete=state.textsource_complete
    ):
        # the text files are incomplete or absent, thus no conversion can correct the fault. Keep the cache.
        # Without it, the job folder shows no data.
        print_warning(
            f"{parquetfilepath.relative_to(modelpath.parent)} is not a current cache of the estimator text"
            f" files, because {stalereason}. The text files are incomplete or absent, thus artistools"
            " uses the cache as it is."
        )
        stalereason = None

    if stalereason is not None:
        # leave a stale file in place: write_parquet_atomic() puts the new one at the path in one step, so
        # the path always resolves to a complete parquet. A delete first opens a window in which a
        # concurrent reader finds the file missing or half-swapped
        if state.outdatedparquet is not None:
            print(
                f"  {parquetfilepath.relative_to(modelpath.parent)} is not a current cache of the estimator"
                f" text files, because {stalereason}. File will be regenerated..."
            )

        print(f"  Generating {parquetfilepath.relative_to(modelpath.parent)}{conversionlabel}...")

        time_start = time.perf_counter()

        with temporary_parts_folder(parquetfilepath) as partsfolder:
            timestepparts, state, textfiles, textsize = convert_unchanged_text_to_parts(state, partsfolder)
            schema = get_parts_schema(timestepparts)
            if state.allranks:
                # The text holds the cells of each rank of the job, thus of the full model. The current assignments can
                # have a different rank count, thus only their sum applies to an earlier job
                drop_incomplete_last_timesteps(timestepparts, state.runfolder, get_nonempty_cellcounts(modelpath))
                sort_timestep_parts(timestepparts, schema)

            print(f"Took {time.perf_counter() - time_start:.1f} s. Writing parquet file...", end="", flush=True)
            time_start = time.perf_counter()
            write_estimator_cache(state, timestepparts, schema, textfiles, textsize)

        print(f"Took {time.perf_counter() - time_start:.1f} s.")

        # the new cache holds the data of every batch cache of the folder
        for batchcache in state.obsolete_batchcaches:
            batchcache.unlink(missing_ok=True)
            print(f"  Removed the batch cache {batchcache.relative_to(modelpath.parent)}")

    if verbose:
        filesize = parquetfilepath.stat().st_size / 1024 / 1024
        print(f"  scanning {parquetfilepath.relative_to(modelpath.parent)} ({filesize:.2f} MiB)")

    return parquetfilepath


@on_model_host
def get_levelpop_modeldata(modelpath: Path) -> tuple[pl.DataFrame, float]:
    """Return the index, the shell velocities [km/s], and the volume of each cell, and the time [d] of the model.

    A level population plot reads only these columns of the model, thus the host of a remote model sends no other.
    Only a 1D model gives the shell velocities.
    """
    lzmodel, modelmeta = scan_modeldata(modelpath)
    modeldata = (
        add_derived_cols_to_modeldata(lzmodel, modelmeta=modelmeta)
        .select(
            pl.col("modelgridindex").cast(pl.Int64),
            cs.by_name("vel_r_min_kmps", "vel_r_max_kmps", "volume", require_all=False),
        )
        .collect()
    )
    return modeldata, float(modelmeta["t_model_init_days"])


class RemoteEstimatorSource(t.NamedTuple):
    """The selection of the estimators of a remote model, which each query of its IO source reads on the host.

    batchcaches holds the paths on the host. on_model_host maps no path inside a NamedTuple, thus these paths go back
    to the host as they are.
    """

    cells: tuple[int, ...] | None
    timesteps: tuple[int, ...] | None
    classicartis: bool
    join_modeldata: bool
    batchcaches: "tuple[EstimatorBatchCache, ...] | None"


def get_remote_source_query(hostpath: Path, source: RemoteEstimatorSource) -> pl.LazyFrame:
    """Return the estimators of the source of a remote model. This runs on the host of the model."""
    estimators = scan_estimators(
        hostpath,
        modelgridindex=source.cells,
        timestep=source.timesteps,
        classicartis=source.classicartis,
        batchcaches=source.batchcaches,
    )
    return join_cell_modeldata(estimators, hostpath)[0] if source.join_modeldata else estimators


@on_model_host
def get_remote_estimator_schema(
    modelpath: Path, source: RemoteEstimatorSource
) -> tuple[pl.DataFrame, RemoteEstimatorSource]:
    """Return an empty frame with the columns of the source of a remote model, and the source.

    If the source has no batch caches, this checks the text files of the selection and converts the stale batches.
    The source that comes back holds the caches of the selection, and each query then reads them with no check of the
    text files. A check of a large model on Lustre takes 0.7 s for 3842 text files.
    """
    if source.batchcaches is None and not source.classicartis and not path_is_codecomparison(modelpath):
        batchcaches = convert_selected_estimator_batches(modelpath, source.cells, source.timesteps, verbose=False)
        source = source._replace(batchcaches=tuple(batchcaches))
    return get_remote_source_query(modelpath, source).clear().collect(), source


@on_model_host
def read_estimator_rows_on_host(
    modelpath: Path,
    source: RemoteEstimatorSource,
    with_columns: list[str] | None,
    predicate: bytes | None,
    n_rows: int | None,
) -> pl.DataFrame:
    """Return the rows that a query of the client reads from the source of a remote model.

    The predicate is a serialised polars expression. The client and the server have the same polars, see start_server.
    """
    import io

    estimators = get_remote_source_query(modelpath, source)
    # polars gives n_rows as a slice of the source before the predicate, e.g. for head(20).filter()
    if n_rows is not None:
        estimators = estimators.head(n_rows)
    if predicate is not None:
        estimators = estimators.filter(pl.Expr.deserialize(io.BytesIO(predicate)))
    if with_columns is not None:
        estimators = estimators.select(with_columns)
    return estimators.collect()


def read_remote_estimator_rows(
    modelpath: Path,
    source: RemoteEstimatorSource,
    with_columns: list[str] | None,
    predicate: pl.Expr | None,
    n_rows: int | None,
    batch_size: int | None,
) -> "Iterator[pl.DataFrame]":
    """Yield the rows of a query of a remote model, for the polars IO source of the model.

    polars gives the projection, the filter, and the row limit of the query. The host applies them, and only the rows
    of the query come back through ssh.
    """
    del batch_size
    predicatedata = None if predicate is None else predicate.meta.serialize()
    yield read_estimator_rows_on_host(modelpath, source, with_columns, predicatedata, n_rows)


def scan_remote_estimators(
    modelpath: Path,
    modelgridindex: Sequence[int] | None,
    timesteps: Sequence[int] | None,
    *,
    classicartis: bool,
    join_modeldata: bool,
    batchcaches: "Sequence[EstimatorBatchCache] | None" = None,
) -> pl.LazyFrame:
    """Return a LazyFrame of the estimators of a remote model.

    A script builds its queries on this frame as for a local model. When the script collects the frame, the host
    sends the rows and the columns of the query. batchcaches gives the caches of the model on the host.
    """
    import functools

    template, source = get_remote_estimator_schema(
        modelpath,
        RemoteEstimatorSource(
            cells=None if modelgridindex is None else tuple(modelgridindex),
            timesteps=None if timesteps is None else tuple(timesteps),
            classicartis=classicartis,
            join_modeldata=join_modeldata,
            batchcaches=None if batchcaches is None else tuple(batchcaches),
        ),
    )
    reader = functools.partial(read_remote_estimator_rows, modelpath, source)
    return register_io_source(reader, schema=template.schema, is_pure=True)


def join_cell_modeldata(
    estimators: pl.LazyFrame, modelpath: Path | str, verbose: bool = False
) -> tuple[pl.LazyFrame, dict[str, t.Any]]:
    """Join the estimator data with data from model.txt and derived quantities, e.g. density, volume, etc.

    The join reads no model.txt for a code comparison path. The density and the velocities come from the file.
    """
    estimators = estimators.join(
        scan_timesteps(Path(modelpath))
        .select("timestep", "tstart_days", "tmid_days", "twidth_days")
        .with_columns(tmid_days_prevtimestep=pl.col("tmid_days").shift(1)),
        on="timestep",
        how="left",
        maintain_order="left",
    )
    if path_is_codecomparison(modelpath):
        return add_codecomparison_shell_volumes(estimators)

    dfmodel, modelmeta = scan_modeldata(modelpath, get_elemabundances=True, printwarningsonly=not verbose)
    dfmodel = add_derived_cols_to_modeldata(dfmodel, modelmeta=modelmeta)

    dfmodel = dfmodel.rename({
        colname: f"init_{colname}"
        for colname in dfmodel.collect_schema().names()
        if not colname.startswith("vel_") and colname not in {"inputcellid", "modelgridindex", "mass_g"}
    })
    dfmodel = add_element_group_mass_fractions(dfmodel)
    return estimators.join(
        dfmodel, on="modelgridindex", how="inner", suffix="_initmodel", maintain_order="left"
    ).with_columns(
        rho=pl.col("init_rho") * (modelmeta["t_model_init_days"] / pl.col("tmid_days")) ** 3,
        volume=pl.col("init_volume") * (pl.col("tmid_days") / modelmeta["t_model_init_days"]) ** 3,
        volume_prevtimestep=pl.col("init_volume")
        * (pl.col("tmid_days_prevtimestep") / modelmeta["t_model_init_days"]) ** 3,
    ), modelmeta


def add_codecomparison_shell_volumes(estimators: pl.LazyFrame) -> tuple[pl.LazyFrame, dict[str, t.Any]]:
    """Return the estimators of a code comparison file with the volume of each shell, and the metadata of the shells.

    The rows of the file are not the cells of an ARTIS model, thus model.txt gives no column. The file gives the
    density of each shell, and add_shell_velocities gives its edges. The metadata describes the shells of the file.
    """
    # the velocities and the times are Float64. A volume of about 1e48 cm^3 is larger than the maximum of Float32
    shellvolume_per_t3 = 4.0 / 3.0 * math.pi * (pl.col("vel_r_max").pow(3) - pl.col("vel_r_min").pow(3))
    estimators = estimators.with_columns(
        volume=shellvolume_per_t3 * (pl.col("tmid_days") * day_to_s).pow(3),
        volume_prevtimestep=shellvolume_per_t3 * (pl.col("tmid_days_prevtimestep") * day_to_s).pow(3),
    )
    vmax_cmps = estimators.select(pl.col("vel_r_max").max()).collect().item()
    return estimators, {"dimensions": 1, "vmax_cmps": 0.0 if vmax_cmps is None else float(vmax_cmps)}


def add_element_group_mass_fractions(dfmodel: pl.LazyFrame) -> pl.LazyFrame:
    """Add init_X_lanthanides and init_X_actinides, the sums of the mass fractions of the elements of each group.

    The model data must hold the mass fraction of each element as init_X_<element>, e.g. init_X_La from abundances.txt.
    A group gets no column when the model data has no element of it. An element with no column counts as zero.
    """
    columns = set(dfmodel.collect_schema().names())
    groupfractions = {}
    for groupname, (zmin, zmax) in ELEMENT_GROUP_Z_RANGES.items():
        elementcolumns = [colname for z in range(zmin, zmax + 1) if (colname := f"init_X_{get_elsymbol(z)}") in columns]
        if elementcolumns:
            groupfractions[f"init_X_{groupname}"] = pl.sum_horizontal(elementcolumns)
    return dfmodel.with_columns(**groupfractions)


def lazyframe_from_estimator_dict(estimators: dict[tuple[int, int], t.Any]) -> pl.LazyFrame:
    """Return a LazyFrame of the estimators of a back-end that reads into a dict keyed by (timestep, cell).

    The index columns take the same dtype as the ARTIS file reader gives them, so that a join with the model
    data matches on either path.
    """
    return pl.LazyFrame(
        [{"timestep": ts, "modelgridindex": mgi, **estimvals} for (ts, mgi), estimvals in estimators.items()],
        orient="row",
        # a back-end writes a key only for the ions that a cell holds, thus a column can first appear
        # in a late row. Read every row for the schema. The default of 100 rows drops such a column
        infer_schema_length=None,
    ).with_columns(pl.col("timestep").cast(pl.Int32), pl.col("modelgridindex").cast(pl.Int32))


def get_deposition_channels(colnames: "Iterable[str]") -> list[str]:
    """Return the deposition channels that the estimators of a model give, in alphabetical order.

    A channel in this list shows a deposition rate of the cell. A model with no channel gives total_dep from the heating
    rate alone, thus a calculation of a deposition must test this list and not total_dep. The reader of the estimator
    files keeps the columns in a hash map, thus the sort gives one order to the listing and to each message.
    """
    return sorted(name.removeprefix(DEPOSITIONPREFIX) for name in colnames if name.startswith(DEPOSITIONPREFIX))


def add_derived_estimator_columns(pldflazy: pl.LazyFrame) -> pl.LazyFrame:
    """Add quantities derived from the estimator columns that were read from file."""
    colnames = pldflazy.collect_schema().names()

    if "heating_gamma/gamma_dep" in colnames and "heating_gamma" in colnames:
        fraction = pl.col("heating_gamma/gamma_dep")
        pldflazy = pldflazy.with_columns(gamma_dep=pl.col("heating_gamma") / pl.when(fraction != 0).then(fraction))

    # Older jobs give only the heat fraction. A later job can add deposition channels to the same model.
    total_dep = None
    if "heating_heating_dep/total_dep" in colnames and "heating_dep" in colnames:
        fraction = pl.col("heating_heating_dep/total_dep")
        total_dep = pl.col("heating_dep") / pl.when(fraction != 0).then(fraction)
    if get_deposition_channels(colnames):
        channels = cs.starts_with(DEPOSITIONPREFIX)
        channel_sum = pl.sum_horizontal(channels)
        total_dep = (
            channel_sum
            if total_dep is None
            # an absent channel is zero, thus a row with no channel and no usable heat fraction has no deposition
            else pl.when(pl.any_horizontal(channels.is_not_null())).then(channel_sum).otherwise(total_dep).fill_null(0)
        )
    if total_dep is not None:
        pldflazy = pldflazy.with_columns(total_dep=total_dep)

    # ARTIS omits a zero-abundance ion and an absent channel of a process from the estimator files, thus a null
    # in these columns means zero. This fill makes a column that a whole rank omitted agree with the file reader.
    # The heating ratios stay out, because a ratio of zero makes gamma_dep and total_dep a division by zero.
    # Every other column (Te, TR, nne, ...) keeps its nulls, because a null there is missing data and not a zero
    # a selector that matches nothing makes this a no-op, so no guard is needed here
    zerowhenabsent = cs.starts_with("nnelement_", "nnion_", "nniso_", "deposition_", "heating_", "cooling_")
    pldflazy = pldflazy.with_columns((zerowhenabsent - cs.contains("/")).fill_null(0))

    # a back-end that read a real total number density from file keeps it. Deriving nntot there would
    # replace it with a sum over only the elements that the back-end happened to supply.
    if "nntot" not in colnames and any(col.startswith("nnelement_") for col in colnames):
        pldflazy = pldflazy.with_columns(nntot=pl.sum_horizontal(cs.starts_with("nnelement_")))

    return pldflazy


# the key of the cache includes filestate, thus a new file gets a new entry. Reload Data still clears the cache,
# because a kept scan also holds the metadata of its file, e.g. 8 MB for 5335 columns
@clear_at_reload("estimators")
@lru_cache(maxsize=1024)
def scan_parquet_file(
    parquetfile: Path,
    filestate: tuple[int, int, int, int],  # ruff:ignore[unused-function-parameter]
) -> pl.LazyFrame:
    """Return a scan of a parquet cache, which a window keeps for all its plots.

    A scan keeps the metadata that it got when it first read the file. The key thus holds these values of the file:

    - the device;
    - the inode;
    - the modification time;
    - the size.

    A copy onto the file, or a new cache that takes a freed inode, then gets a new scan.
    """
    return pl.scan_parquet(parquetfile, glob=False)


def scan_kept_parquet_file(parquetfile: Path) -> pl.LazyFrame:
    """Return the kept scan of a parquet cache, or a new scan if the file changed."""
    return scan_parquet_file(parquetfile, get_file_state(parquetfile))


def drop_restart_duplicates(
    scans: "Sequence[pl.LazyFrame]", runfolder_of_file: "Sequence[Path]", match_timestep: "Sequence[int] | None"
) -> pl.LazyFrame:
    """Return the rows of the estimator caches, with one row for each timestep and cell of a restarted run.

    The first timestep of a restarted run repeats the last timestep of the run before it, and the row of the
    earlier file stays. Only a timestep that more than one job folder holds can repeat, thus the search reads
    those timesteps alone. Each file then drops its own repeats with a filter that needs no row index. A
    filter of the row index of every file took 0.4 to 2.9 s for each collect of 25 million rows.
    """
    if len(set(runfolder_of_file)) < 2:
        return pl.concat(scans, how="diagonal_relaxed")

    folderindex_of_folder = {runfolder: index for index, runfolder in enumerate(dict.fromkeys(runfolder_of_file))}
    # a cache of a batch of empty cells holds no columns, thus the diagonal concat gives it a null timestep
    lzkeys = pl.concat(
        [
            scan.with_columns(
                fileindex=pl.lit(fileindex, dtype=pl.Int32),
                folderindex=pl.lit(folderindex_of_folder[runfolder], dtype=pl.Int32),
            )
            for fileindex, (scan, runfolder) in enumerate(zip(scans, runfolder_of_file, strict=True))
        ],
        how="diagonal_relaxed",
    )
    repeated = (
        lzkeys
        .group_by("timestep")
        .agg(pl.col("folderindex").n_unique())
        .filter(pl.col("timestep").is_not_null() & (pl.col("folderindex") > 1))
        .collect()
        .get_column("timestep")
        .to_list()
    )
    if match_timestep is not None:
        repeated = [timestep for timestep in repeated if timestep in match_timestep]

    if not repeated:
        return pl.concat(scans, how="diagonal_relaxed")

    # the row of the first file that holds a timestep and a cell stays
    dfrepeats = (
        lzkeys
        .filter(pl.col("timestep").is_in(repeated))
        .select("fileindex", "timestep", "modelgridindex")
        .filter(pl.col("fileindex") != pl.col("fileindex").min().over("timestep", "modelgridindex"))
        .collect()
    )
    repeatsoffile = dfrepeats.partition_by("fileindex", as_dict=True, include_key=False)
    keyexpr = pl.col("timestep").cast(pl.Int64) * 2**32 + pl.col("modelgridindex").cast(pl.Int64)
    return pl.concat(
        [
            scan
            if (dfrepeatsthisfile := repeatsoffile.get((fileindex,))) is None
            else scan.filter(~keyexpr.is_in(dfrepeatsthisfile.select(keyexpr).to_series().implode()))
            for fileindex, scan in enumerate(scans)
        ],
        how="diagonal_relaxed",
    )


def as_tuple_or_none(values: int | Sequence[int] | None) -> tuple[int, ...] | None:
    """Return one value or a sequence of values as a tuple, or None for None."""
    if values is None:
        return None
    return (values,) if isinstance(values, int) else tuple(values)


def scan_estimators(
    modelpath: Path | str = ".",
    modelgridindex: int | Sequence[int] | None = None,
    timestep: int | Sequence[int] | None = None,
    join_modeldata: bool = False,
    verbose: bool = False,
    classicartis: bool = False,
    batchcaches: "Sequence[EstimatorBatchCache] | None" = None,
) -> pl.LazyFrame:
    """Return the estimators of all the job folders of a model as a LazyFrame, with one row for each timestep and cell.

    The main columns are:

    - timestep and modelgridindex;
    - Te, TR, and TJ (K), and W (the dilution factor);
    - nne, nnelement_<El>, nnion_<El>_<ion stage>, and nniso_<nuclide> (number densities, cm^-3);
    - heating_<process>, cooling_<process>, and deposition_<particle> (rates, erg/s/cm^3). A null rate is 0, because
      ARTIS writes no value for a rate of 0.

    join_modeldata adds these columns:

    - tmid_days;
    - rho (g/cm^3) at the time of the timestep;
    - volume and volume_prevtimestep (cm^3);
    - mass_g;
    - the values of model.txt with the prefix init_.

    A code comparison path gives the rho of its file, and the velocities and the volume of each shell of its file. The
    join adds no column of model.txt to it.

    modelgridindex and timestep take one value or a sequence. A selection reads fewer files, thus the scan is faster.

    Before it returns, the scan converts each text file of the selection that has no current cache to a parquet cache
    in its job folder.
    batchcaches gives the current caches, as convert_estimator_batch_caches gives them. The scan then checks and
    converts no file. classicartis reads the estimators of the classic version of ARTIS. docs/data.md gives each column.
    """
    modelpath = Path(modelpath)
    match_modelgridindex = as_tuple_or_none(modelgridindex)
    match_timestep = as_tuple_or_none(timestep)

    # estimators_classic imports this module
    from artistools.estimators.estimators_classic import has_classic_estimator_format
    from artistools.estimators.estimators_classic import read_classic_estimators

    if is_remote_path(modelpath):
        # the host of the model reads the files, and only the rows of each query come back
        return scan_remote_estimators(
            modelpath,
            match_modelgridindex,
            match_timestep,
            classicartis=classicartis,
            join_modeldata=join_modeldata,
            batchcaches=batchcaches,
        )

    # a codecomparison path has no ARTIS job folders to scan, so build the frame from the reference file and
    # fall through to the shared filter/derive/join tail rather than returning early and skipping it.
    # The edges of a shell come from its neighbours, thus the scan calculates them before it selects the shells
    is_codecomparison = path_is_codecomparison(modelpath)

    if is_codecomparison:
        pldflazy = add_shell_velocities(lazyframe_from_estimator_dict(read_reference_estimators(modelpath)))
    elif classicartis or (not batchcaches and has_classic_estimator_format(modelpath)):
        estimatorsdict = read_classic_estimators(modelpath)
        if estimatorsdict is None:
            msg = (
                f"{modelpath} and its job folders hold no estimators_????.out file, thus --classicartis has no data"
                " to read"
            )
            raise FileNotFoundError(msg)
        pldflazy = lazyframe_from_estimator_dict(estimatorsdict)
    else:
        pldflazy = scan_artis_estimators(
            modelpath,
            match_modelgridindex=match_modelgridindex,
            match_timestep=match_timestep,
            verbose=verbose,
            batchcaches=batchcaches,
        )

    pldflazy = select_timesteps_and_cells(pldflazy, timesteps=match_timestep, modelgridindices=match_modelgridindex)
    pldflazy = add_derived_estimator_columns(pldflazy)

    if join_modeldata:
        pldflazy, _ = join_cell_modeldata(estimators=pldflazy, modelpath=modelpath, verbose=verbose)

    return pldflazy


def select_timesteps_and_cells(
    estimators: pl.LazyFrame, timesteps: Sequence[int] | None, modelgridindices: Sequence[int] | None
) -> pl.LazyFrame:
    """Return the rows of the timesteps and the cells. None selects all the timesteps or all the cells.

    polars casts a column for is_in with a list of integers, and the parquet statistics of a cast column cannot skip
    a file. The integer bounds of is_between take the dtype of each column, thus a contiguous selection uses it.
    """
    for column, values in (("timestep", timesteps), ("modelgridindex", modelgridindices)):
        if values is None:
            continue
        uniquevalues = sorted(set(values))
        iscontiguous = bool(uniquevalues) and uniquevalues[-1] - uniquevalues[0] == len(uniquevalues) - 1
        estimators = estimators.filter(
            pl.col(column).is_between(uniquevalues[0], uniquevalues[-1])
            if iscontiguous
            else pl.col(column).is_in(uniquevalues)
        )
    return estimators


class EstimatorBatchCache(t.NamedTuple):
    """The parquet cache of the estimators of one batch of MPI ranks in one job folder, or of all its ranks.

    For a remote model, the paths are the paths on the host. on_model_host maps no path inside a NamedTuple, thus a
    window gives these caches back to the host as they are, and only the host reads them.
    """

    runfolder: Path
    mpiranks: tuple[int, ...]
    parquetfile: Path


class EstimatorBatchState(t.NamedTuple):
    """The state of a parquet cache of the estimators in one job folder: current or stale.

    A cache holds one batch of MPI ranks, or all the ranks of the folder. A conversion always makes the cache of all
    the ranks. The reader takes the caches of the batches only when an earlier artistools version made them and all of
    them are current.
    """

    runfolder: Path
    batchindex: int
    mpiranks: tuple[int, ...]
    allranks: bool
    textfile: Path | None
    """The estimator file of all ranks that is the text source, or None for the files of the ranks."""
    parquetfile: Path
    obsolete_batchcaches: tuple[Path, ...]
    """The caches of the batches that the conversion of this cache replaces and removes."""
    textsource_mtime: float | None
    textsource_complete: bool
    stalereason: str | None
    outdatedparquet: tuple[int, int] | None
    rebuild: bool


def get_estimator_batch_states(
    modelpath: Path, match_modelgridindex: Sequence[int] | None, match_timestep: Sequence[int] | None
) -> list[EstimatorBatchState]:
    """Return the state of the cache of each batch of MPI ranks that holds the timesteps and the cells.

    The state says whether a conversion of the text files must replace the cache. A model with no job folders has no
    batches. The check reads the metadata of each cache and the modification times of the text files, thus it takes
    less than one second. A caller can then run the conversion elsewhere, e.g. in a child process.
    """
    runfolders = get_runfolders(modelpath, timesteps=match_timestep)
    if not runfolders:
        return []
    selectedranks = (
        set(get_mpiranklist(modelpath, modelgridindex=match_modelgridindex, only_ranks_withgridcells=True))
        if match_modelgridindex
        else None
    )

    def get_state(
        runfolder: Path,
        batchindex: int,
        mpiranks: tuple[int, ...],
        textsource: tuple[Path | None, float | None, bool],
        rankfile_stats: Mapping[int, RankFileStat],
        cachepath: Path,
        *,
        allranks: bool,
        outdatedparquet: tuple[int, int] | None = None,
        pqmetadata: Mapping[str, str] | None = None,
        obsolete_batchcaches: tuple[Path, ...] = (),
    ) -> EstimatorBatchState:
        textfile, mtime, complete = textsource
        # get the identity of the cache before the check of its age. A rewrite replaces only the file that
        # the check saw. Thus a new cache that a different process writes after the check stays
        if not allranks:
            outdatedparquet = get_file_identity(cachepath)
        stalereason = rankbatch_parquet_staleness(
            cachepath, CACHEVERSION, mtime, textsource_complete=complete, oldversions=CACHE_OTHERVERSIONS
        )
        if not allranks and stalereason is not None:
            pqmetadata = read_parquet_metadata_or_none(cachepath)
        if stalereason is None and allranks and complete:
            stalereason = allranks_textsource_change(pqmetadata, textfile, rankfile_stats)
        if stalereason is not None and text_is_older_than_cache(pqmetadata, textfile, mtime):
            # the message below applies to the set of batch caches, thus one batch cache gives no message here
            if allranks:
                print_warning(
                    f"{runfolder}: the estimator text is older than {cachepath.name}, thus artistools keeps it."
                )
            stalereason = None
        return EstimatorBatchState(
            runfolder=runfolder,
            batchindex=batchindex,
            mpiranks=mpiranks,
            allranks=allranks,
            textfile=textfile,
            parquetfile=cachepath,
            obsolete_batchcaches=obsolete_batchcaches,
            textsource_mtime=mtime,
            textsource_complete=complete,
            stalereason=stalereason,
            outdatedparquet=outdatedparquet,
            # a conversion cannot rebuild some caches. Such a cache stays in use, thus it counts as no conversion
            rebuild=stalereason is not None
            and not rankbatch_cache_cannot_be_rebuilt(cachepath, textsource_complete=complete),
        )

    def get_folder_states(runfolder: Path) -> list[EstimatorBatchState]:
        rankfile_stats = get_rankfile_stats(runfolder)
        allranks_parquetpath = get_allranks_parquetpath(runfolder)
        cacheidentity = get_file_identity(allranks_parquetpath)
        cachemetadata = read_parquet_metadata_or_none(allranks_parquetpath)
        batchcaches = get_batch_caches(runfolder)
        mpiranklist = get_estimator_job_ranks(runfolder, modelpath, rankfile_stats, cachemetadata, batchcaches)
        textsource = get_estimator_textsource(runfolder, mpiranklist, rankfile_stats)
        # incomplete files of the ranks do not make the file of all ranks stale, see get_estimator_textsource()
        if textsource[0] is None and textsource[2] and get_allranks_textfile(runfolder) is not None:
            print_warning(
                f"{runfolder}: a file of a rank is newer than {ALLRANKS_TEXTFILENAME}, thus artistools reads the files"
                " of the ranks. Remove the stale file of all ranks, or combine the files of the ranks again."
            )

        newercaches = get_newer_batch_caches(runfolder, batchcaches, textsource[0], rankfile_stats)
        usesnewercaches = is_complete_set_of_batch_caches(runfolder, batchcaches, newercaches, mpiranklist)
        if usesnewercaches or (textsource[0] is None and batchcaches and cachemetadata is None):
            # an earlier artistools version made the batch caches. They stay in use while they are all current. They
            # also stay while some files of the ranks are absent, e.g. after a user archived them. A conversion then
            # rebuilds only the stale batches. Otherwise the whole folder goes into one cache
            rankfile_mtimes = {rank: filestat.mtime for rank, filestat in rankfile_stats.items()}
            # Only the model folder has the current assignments. The row filter selects cells of earlier jobs.
            batchstates = [
                get_state(
                    runfolder,
                    batchindex,
                    mpiranks,
                    (None, *get_batch_textsource_state(rankfile_mtimes, min(mpiranks), max(mpiranks))),
                    rankfile_stats,
                    get_rankbatch_parquetpath(runfolder, mpiranks, batchindex),
                    allranks=False,
                )
                for batchindex, mpiranks in enumerate(batched(mpiranklist, 100, strict=False))
                if runfolder != modelpath or selectedranks is None or selectedranks.intersection(mpiranks)
            ]
            if not textsource[2] or all(not state.rebuild and state.parquetfile.is_file() for state in batchstates):
                if usesnewercaches:
                    print_warning(
                        f"{runfolder}: the batch caches hold newer text than the other estimator files, thus artistools"
                        " reads the batch caches."
                    )
                return batchstates
        elif newercaches:
            print_warning(
                f"{runfolder}: {newercaches[0].name} holds newer text than the other estimator files. artistools reads"
                " the batch caches only if the folder holds one newer cache for each batch of ranks and no other batch"
                " cache. Thus it reads the older text or its cache, which can hold fewer timesteps. It does not remove"
                " the newer caches."
            )

        return [
            get_state(
                runfolder,
                0,
                tuple(mpiranklist),
                textsource,
                rankfile_stats,
                allranks_parquetpath,
                allranks=True,
                outdatedparquet=cacheidentity,
                pqmetadata=cachemetadata,
                # older text cannot give the data of a newer batch cache again
                obsolete_batchcaches=tuple(batchcache for batchcache in batchcaches if batchcache not in newercaches),
            )
        ]

    states: list[EstimatorBatchState] = []
    earliertimesteps: set[int] = set()
    for runfolder in runfolders:
        folderstates = get_folder_states(runfolder)
        foldertimesteps = set(get_runfolder_timesteps(runfolder, Path(modelpath)))
        if match_timestep:
            foldertimesteps.intersection_update(match_timestep)
        # a user can copy only some files of a restart. The scan must not stop for timesteps that the earlier folders
        # hold
        if foldertimesteps <= earliertimesteps and any(
            state.rebuild and not state.textsource_complete for state in folderstates
        ):
            print_warning(
                f"{runfolder}: the files of some ranks are absent, thus artistools cannot convert the estimators."
                " It skips this folder, because earlier job folders hold each timestep that the scan needs from it."
            )
            continue
        earliertimesteps |= foldertimesteps
        states.extend(folderstates)

    return states


def convert_estimator_batch_caches(
    modelpath: Path, states: Sequence[EstimatorBatchState], verbose: bool
) -> list[EstimatorBatchCache]:
    """Return the parquet cache of each batch in states, and convert the text files of each stale batch.

    A conversion of one job folder can take minutes. The log line of each conversion thus gives its number and the
    count of the conversions.
    """
    conversioncount = sum(state.rebuild for state in states)
    conversionindex = 0
    batchcaches: list[EstimatorBatchCache] = []
    for state in states:
        conversionindex += state.rebuild
        conversionlabel = f" ({conversionindex} of {conversioncount})" if state.rebuild and conversioncount > 1 else ""
        batchcaches.append(
            EstimatorBatchCache(
                runfolder=state.runfolder,
                mpiranks=state.mpiranks,
                parquetfile=get_estimators_parquetfile(
                    modelpath=modelpath, state=state, verbose=verbose, conversionlabel=conversionlabel
                ),
            )
        )
    if conversioncount > 0:
        # get_runfolders() read the timesteps from the text before the conversion, which can drop an incomplete last
        # timestep. The next call of get_runfolder_timesteps() then reads the timesteps of the new caches
        get_runfolder_timesteps.cache_clear()
    return batchcaches


def convert_selected_estimator_batches(
    modelpath: Path, match_modelgridindex: Sequence[int] | None, match_timestep: Sequence[int] | None, verbose: bool
) -> list[EstimatorBatchCache]:
    """Return the caches of a selection of cells and timesteps, after the conversion of the stale batches.

    get_estimator_batch_states selects the job folders from the timesteps of the text. A conversion can drop an
    incomplete last timestep, and the job folder then no longer holds that timestep. Thus the selection runs again
    after a conversion until it finds no new job folder. If no job folder then holds the timesteps, the result has no
    rows.
    """
    batchcaches: list[EstimatorBatchCache] = []
    seenrunfolders: set[Path] = set()
    while True:
        states = get_estimator_batch_states(modelpath, match_modelgridindex, match_timestep)
        if not states:
            # a conversion can drop each timestep of a model. The caches of that conversion hold the empty result
            return batchcaches
        batchcaches = convert_estimator_batch_caches(modelpath, states, verbose)
        runfolders = {state.runfolder for state in states}
        if not any(state.rebuild for state in states) or runfolders <= seenrunfolders:
            return batchcaches
        seenrunfolders |= runfolders


def select_estimator_batch_caches(
    modelpath: Path,
    batchcaches: Sequence[EstimatorBatchCache],
    match_modelgridindex: Sequence[int] | None,
    match_timestep: Sequence[int] | None,
) -> list[EstimatorBatchCache]:
    """Return the caches of the job folders of the timesteps and of the batches of the cells.

    get_estimator_batch_states gives the same caches for a selection, thus a scan of these caches reads the same rows.
    """
    runfolders = set(get_runfolders(modelpath, timesteps=match_timestep))
    mpiranks_matched = set(
        get_mpiranklist(modelpath, modelgridindex=match_modelgridindex or None, only_ranks_withgridcells=True)
    )
    return [
        batchcache
        for batchcache in batchcaches
        if batchcache.runfolder in runfolders
        and (batchcache.runfolder != modelpath or mpiranks_matched.intersection(batchcache.mpiranks))
    ]


def scan_artis_estimators(
    modelpath: Path,
    match_modelgridindex: Sequence[int] | None,
    match_timestep: Sequence[int] | None,
    verbose: bool,
    batchcaches: Sequence[EstimatorBatchCache] | None = None,
) -> pl.LazyFrame:
    """Scan the parquet estimator caches of an ARTIS model, or cross join model cells with timesteps if there are none.

    batchcaches gives the current caches of all the batches of the model. The scan then selects from them, and it
    checks and converts no file. When a different process removed one of these caches, the scan checks the caches of
    the model again.
    """
    if batchcaches is not None and not all(batchcache.parquetfile.is_file() for batchcache in batchcaches):
        # the conversion of a different process can remove the batch caches of an earlier artistools version, because
        # the cache of all the estimators replaces them. The scan thus checks the caches of the model again
        batchcaches = None
    selectedcaches = (
        convert_selected_estimator_batches(modelpath, match_modelgridindex, match_timestep, verbose)
        if batchcaches is None
        else select_estimator_batch_caches(modelpath, batchcaches, match_modelgridindex, match_timestep)
    )
    if selectedcaches:
        parquetfiles = [batchcache.parquetfile for batchcache in selectedcaches]
        runfolder_of_file = [batchcache.runfolder for batchcache in selectedcaches]
        if not verbose:
            datasize_GB = sum(pfile.stat().st_size for pfile in parquetfiles) / 1024 / 1024 / 1024
            str_runfolders = ", ".join(
                Path(x).relative_to(modelpath).as_posix() for x in dict.fromkeys(runfolder_of_file)
            )
            print(
                f"  Scanning {len(parquetfiles)} parquet estimator files ({datasize_GB:.1f} GB)"
                f" from {str_runfolders}..."
            )
        # a window keeps the scans for its many plots. A command reads each file one time
        scans = [
            pl.scan_parquet(pfile, glob=False) if batchcaches is None else scan_kept_parquet_file(pfile)
            for pfile in parquetfiles
        ]
        # The reader gives zero to a species that a cell does not write. A batch cache of an earlier artistools
        # version gives a null to such a species when a whole rank lacks it. Thus a zero replaces that null.
        # The quantities of a cell, e.g. Te, keep their nulls, because a null there is missing data
        pldflazy = drop_restart_duplicates(scans, runfolder_of_file, match_timestep).with_columns(
            (cs.float() & cs.matches(SPECIES_COLUMN_PATTERN)).fill_null(0)
        )
    else:
        # get_runfolders() gives no folder for two different reasons. Name the one that applies.
        # A run that stopped early gives a plot of a timestep that the run never reached
        if match_timestep is not None and get_runfolders(modelpath):
            msg = (
                f"The job folders of {modelpath} hold none of the timesteps"
                f" {min(match_timestep)} to {max(match_timestep)}."
            )
            raise ValueError(msg)

        print_warning(
            f"No job folders found in {modelpath}. Enabling fallback to cross join of all model data and timesteps."
        )
        pldflazy = (
            scan_timesteps(modelpath)
            .select("timestep", "tmid_days", "twidth_days")
            .join(scan_modeldata(modelpath)[0].select("modelgridindex"), how="cross", maintain_order="left")
        )

    return pldflazy


def read_estimators(
    modelpath: Path | str = ".",
    modelgridindex: int | Sequence[int] | None = None,
    timestep: int | Sequence[int] | None = None,
) -> dict[tuple[int, int], dict[str, t.Any]]:
    """Read ARTIS estimator data into a dictionary keyed by (timestep, modelgridindex).

    This function is very slow for many cells and timesteps. Use scan_estimators for such a selection.
    """
    pldfestimators = scan_estimators(modelpath, modelgridindex, timestep).collect()

    estimators: dict[tuple[int, int], dict[str, t.Any]] = {}
    for estimtsmgi in pldfestimators.iter_rows(named=True):
        ts, mgi = estimtsmgi["timestep"], estimtsmgi["modelgridindex"]
        estimators[ts, mgi] = {
            k: v for k, v in estimtsmgi.items() if k not in {"timestep", "modelgridindex"} and v is not None
        }

    return estimators


def get_averageexcitation(
    modelpath: Path | str, atomic_number: int, ion_stage: int, dftexc: pl.LazyFrame, dfnltepops: pl.LazyFrame
) -> pl.LazyFrame:
    """Return the population-weighted mean level excitation energy [eV] of an ion per timestep and cell.

    dftexc gives the excitation temperature (columns timestep, modelgridindex, T_exc) used to spread
    the superlevel population over the levels that it replaces. These are the levels above the NLTE levels that
    ARTIS keeps, see get_kept_levels. dfnltepops holds the NLTE populations of every ion, which a caller that
    asks for several ions reads one time.
    """
    dfpops = dfnltepops.filter((pl.col("Z") == atomic_number) & (pl.col("ion_stage") == ion_stage))

    dfionlevels = get_ion_levels(Path(modelpath), atomic_number, ion_stage)
    if dfionlevels is None:
        msg = f"No level data for Z={atomic_number} ion_stage={ion_stage}"
        raise ValueError(msg)
    try:
        keptlevelcount = get_kept_level_counts(modelpath).get(atomic_number)
    except FileNotFoundError:
        print_warning(f"{modelpath} holds no compositiondata.txt, thus each superlevel holds all the levels above it")
        keptlevelcount = None
    dflevels = (
        get_kept_levels(dfionlevels, keptlevelcount)
        .lazy()
        .select(level=pl.col("levelindex").cast(pl.Int64), energy_ev=pl.col("energy_ev"), g=pl.col("g"))
    )

    groupcols = ["timestep", "modelgridindex"]

    # resolved levels contribute their own energy; the superlevel is added below
    dfresolved = (
        dfpops
        .filter(pl.col("level") >= 0)
        .join(dflevels, on="level", how="inner", maintain_order="left")
        .group_by(groupcols)
        .agg(energypopsum=(pl.col("energy_ev") * pl.col("n_NLTE")).sum(), levelnumber_sl=pl.col("level").max() + 1)
    )

    dfionpopsum = dfpops.group_by(groupcols).agg(ionpopsum=pl.col("n_NLTE").sum())

    dfsuperlevel = (
        dfpops
        .filter(pl.col("level") < 0)
        .group_by(groupcols)
        .agg(n_NLTE_sl=pl.col("n_NLTE").sum())
        .join(dfresolved.select([*groupcols, "levelnumber_sl"]), on=groupcols, how="inner", maintain_order="left")
        .join(dftexc, on=groupcols, how="inner", maintain_order="left")
        .collect()
    )

    dfsuperlevelenergy = superlevel_energy(dfsuperlevel, dflevels.collect(), groupcols)

    # inner join on dftexc, so the result covers exactly the cells a temperature was given for and a
    # missing one cannot silently drop the superlevel term
    return (
        dfresolved
        .join(dftexc.select(groupcols), on=groupcols, how="inner", maintain_order="left")
        .join(dfionpopsum, on=groupcols, how="inner", maintain_order="left")
        .join(dfsuperlevelenergy.lazy(), on=groupcols, how="left", maintain_order="left")
        .with_columns(
            averageexcitation=(pl.col("energypopsum") + pl.col("energypopsum_sl").fill_null(0.0)) / pl.col("ionpopsum")
        )
        .select([*groupcols, "averageexcitation"])
    )


def superlevel_energy(dfsuperlevel: pl.DataFrame, dflevels: pl.DataFrame, groupcols: list[str]) -> pl.DataFrame:
    """Return the energy the superlevel population contributes, Boltzmann-distributed at T_exc.

    The Boltzmann factors take the energy above the lowest energy of the superlevel. Thus the sum of the factors stays
    above zero for a high superlevel at a low T_exc. superlevel_boltzmann() of ARTIS takes the first level of the
    superlevel as the reference, and the reference cancels in the mean. The mean takes the absolute energies. ARTIS
    leaves the autoionising levels out of the Boltzmann sum of the superlevel, but this function includes them.
    warn_about_autoionising_levels gives a warning for such a model.
    """
    schema: dict[str, pl.DataType] = {
        **{col: dfsuperlevel.schema[col] for col in groupcols},
        "energypopsum_sl": pl.Float64(),
    }
    if dfsuperlevel.is_empty():
        return pl.DataFrame(schema=schema)

    # the largest number of rows that one cross join may make. The batch loop below keeps the peak
    # memory near this value, whatever the cell count of the model
    maxcrossrows = 2_000_000

    # levelnumber_sl is the same for every cell in practice, so this loops once
    contributions = []
    for levelnumber_sl in dfsuperlevel["levelnumber_sl"].unique().sort():
        dflevels_above = dflevels.filter(pl.col("level") >= levelnumber_sl)
        if dflevels_above.is_empty():
            continue

        dfsuperlevel_thislevel = dfsuperlevel.filter(pl.col("levelnumber_sl") == levelnumber_sl)
        excitation_ev = pl.col("energy_ev") - dflevels_above["energy_ev"].min()

        # the cross join makes one row for each pair of superlevel row and level above it. A 3D
        # model with 100k NLTE cells and a few hundred levels would need tens of GB. Thus each
        # query takes a batch of the superlevel rows. Each row is one group, thus a batch never
        # splits a group
        batchheight = max(1, maxcrossrows // dflevels_above.height)
        contributions.extend(
            dfsuperlevel_thislevel
            .slice(batchstart, batchheight)
            .join(dflevels_above, how="cross", maintain_order="left")
            .with_columns(boltzfac=get_boltzmann_factor_expr(pl.col("g"), excitation_ev, pl.col("T_exc")))
            .group_by(groupcols)
            .agg(
                energypopsum_sl=pl.col("n_NLTE_sl").first()
                * (pl.col("energy_ev") * pl.col("boltzfac")).sum()
                / pl.col("boltzfac").sum()
            )
            for batchstart in range(0, dfsuperlevel_thislevel.height, batchheight)
        )

    return pl.concat(contributions) if contributions else pl.DataFrame(schema=schema)


def get_temperature_limits(modelpath: Path | str) -> dict[str, float]:
    """Return MINTEMP and MAXTEMP of the artisoptions.h of a model, with no entry for a limit that it does not give."""
    limits: dict[str, float] = {}
    for name in ("MINTEMP", "MAXTEMP"):
        value = get_artis_option(modelpath, name)
        with contextlib.suppress(TypeError, ValueError):
            limits[name] = float(str(value).rstrip("fF"))
    return limits


def get_layer_index(velocity_cmps: float, vmax_cmps: float, ncells: int) -> int:
    """Return the index of the layer of cells that holds a velocity on one axis of a 3D model.

    A velocity between two layers takes the layer above it. The quotient of such a velocity can lie one
    rounding step below the whole number, e.g. 24.999999999999996 for vmax = 6724085530.798534 cm/s and 50
    cells, thus a small part of a cell goes on before the floor.
    """
    return min(math.floor((velocity_cmps + vmax_cmps) / (2.0 * vmax_cmps / ncells) + 1e-6), ncells - 1)


@on_model_host
def get_cells_of_slice(modelpath: Path, conditions: Sequence[tuple[str, float, str]]) -> list[int]:
    """Return the cells of a 3D model that hold the plane or the line of --slice.

    The cells of a 3D spherical model for a plane are the cells that hold the points of the image, which
    get_spherical_image_cell_indices gives. The host of a remote model reads the model.
    """
    lzmodel, modelmeta = scan_modeldata(modelpath)
    vmax_cmps = float(modelmeta["vmax_cmps"])
    for _, velocity_cmps, label in conditions:
        if abs(velocity_cmps) >= vmax_cmps:
            msg = f"{label} lies outside the model, which ends at {vmax_cmps / C_cm_per_s:.3g}c"
            raise add_help_note(ValueError(msg), "Give a velocity inside the model")
    if get_model_coordinates(modelmeta) == "spherical3d":
        if len(conditions) != 1:
            msg = "A line of --slice needs a model with 3D Cartesian coordinates, and this model has spherical3d"
            msg += " coordinates"
            raise add_help_note(ValueError(msg), "Give one axis for a plane, e.g. --slice z=0")
        axisname, velocity_cmps, _ = conditions[0]
        # the image of plotestimators moves the plane in the same way, thus it reads only these cells
        planevelocity_cmps = get_spherical_slice_velocity_cmps(velocity_cmps, vmax_cmps)
        cellindices = np.unique(get_spherical_image_cell_indices(modelmeta, axisname, planevelocity_cmps))
        return [int(cellindex) for cellindex in cellindices if cellindex >= 0]

    require_cartesian3d_model(
        modelmeta,
        "--slice needs a model with 3D spherical coordinates or",
        "Remove --slice to plot the variables against the velocity",
    )
    for axisname, velocity_cmps, _ in conditions:
        layerindex = get_layer_index(velocity_cmps, vmax_cmps, int(modelmeta[f"ncoordgrid{axisname}"]))
        poscolumn = pl.col(f"pos_{axisname}_min")
        lzmodel = lzmodel.filter(poscolumn == poscolumn.unique().sort().get(layerindex))

    return lzmodel.select("modelgridindex").collect()["modelgridindex"].to_list()


@on_model_host
def get_cells_along_axis(modelpath: Path, args: argparse.Namespace) -> list[int]:
    """Return the cells with matter on an axis or in a cone of a 3D model. The host of a remote model reads it."""
    lzmodel, modelmeta = scan_modeldata(modelpath)
    # the selection reads the positions of the cells on three axes, which only a 3D model gives
    require_cartesian3d_model(
        modelmeta,
        f"--readonlymgi {args.readonlymgi} needs",
        "Remove --readonlymgi to plot every cell against the velocity",
    )
    if args.readonlymgi == "alongaxis":
        print(f"Getting mgi along {args.axis} axis")
        dfmodel = lzmodel.select("modelgridindex", "rho", "pos_x_min", "pos_y_min", "pos_z_min").collect()
        dfselectedcells = get_profile_along_axis(dfmodel, args)
    elif args.readonlymgi == "cone":
        print(f"Getting mgi lying within a cone around the {args.axis} half-axis")
        dfselectedcells = make_cone(args, lzmodel, modelmeta, logprint=print)
    else:
        msg = f"Invalid args.readonlymgi: {args.readonlymgi}"
        raise ValueError(msg)

    # the estimators hold the zero-based modelgridindex, not the one-based inputcellid
    return list(dfselectedcells.filter(pl.col("rho") > 0)["modelgridindex"])


def format_cell_edge(velocity_cmps: float, unit: str) -> str:
    """Return a velocity in the unit of the user, "c" or "kmps", with the digits that the edge of a cell needs."""
    if velocity_cmps == 0.0:
        return "0"
    return f"{velocity_cmps / C_cm_per_s:.4g}c" if unit == "c" else f"{velocity_cmps / km_to_cm:.6g} km/s"


def get_cell_edges(axisname: str, modelmeta: Mapping[str, t.Any]) -> "npt.NDArray[np.float64]":
    """Return the edges of the cells of a 3D model on one axis [cm/s], from -vmax to vmax."""
    vmax_cmps = float(modelmeta["vmax_cmps"])
    edges = np.linspace(-vmax_cmps, vmax_cmps, int(modelmeta[f"ncoordgrid{axisname}"]) + 1)
    # the middle edge of an even number of cells lies at zero, and the arithmetic leaves a rounding error there
    return np.where(np.abs(edges) < 1e-9 * vmax_cmps, 0.0, edges)


def get_layer_bounds(condition: tuple[str, float, str], modelmeta: Mapping[str, t.Any]) -> str:
    """Return the edges of the layer of cells that holds a condition of --slice, e.g. "-0.01c ≤ z < 0.01c".

    parse_slice_argument gives the condition with a label in the unit of the user, e.g. "z = 5000 km/s". The edges
    take km/s for a position in km/s, and c for each other position. get_cells_of_slice rejects a position outside the
    grid, thus the text then gives the range of the grid.
    """
    axisname, velocity_cmps, label = condition
    unit = "kmps" if label.endswith("km/s") else "c"
    edges = get_cell_edges(axisname, modelmeta)
    vmax_cmps = float(edges[-1])
    if abs(velocity_cmps) >= vmax_cmps:
        return f"{label}, outside the grid of |{axisname}| < {format_cell_edge(vmax_cmps, unit)}"
    index = get_layer_index(velocity_cmps, vmax_cmps, len(edges) - 1)
    return f"{format_cell_edge(edges[index], unit)} ≤ {axisname} < {format_cell_edge(edges[index + 1], unit)}"


# the weight of a cell in each mean over the cells and the timesteps of a colour image
MEAN_WEIGHT_TEXT: t.Final = (
    "The weight is the volume times the timestep duration. A quantity for each unit of mass, e.g. a mass fraction,"
    " takes the mass in place of the volume. The weight also has the factor n_element for an average ion charge and"
    " a fraction of the element. It has the factor n_tot for a fraction of all the nuclei, and n_ion for a rate for"
    " each ion, e.g. gamma_NT."
)


def get_cell_selection_description(args: argparse.Namespace, modelmeta: Mapping[str, t.Any]) -> str:
    """Return the cells that the plot reads in the terms of the model grid, or an empty text for listed cells.

    args holds the arguments after resolve_snapshot_arguments of plotestimators. x, y, and z are the velocity
    coordinates of the grid, and (x_c, y_c, z_c) is the centre of a cell. The edges of the cells come from the model
    grid. Thus the text gives the range of each coordinate of the selected cells. plotestimators logs this text, and
    its window shows it.
    """
    conditions = parse_slice_argument(args.slice) if args.slice is not None else []
    coordinates = get_model_coordinates(modelmeta)
    if coordinates in SPHERICAL_EDGE_COORDINATES:
        # a grid with spherical edges has no corners, and plotestimators stops for a line or a projection of it
        pointtext = "Each point of the image takes the value of the cell of r, θ, and φ that holds it."
        if len(conditions) == 1:
            normal = conditions[0][0]
            first, second = (axisname for axisname in "xyz" if axisname != normal)
            return f"The cells that hold the plane {conditions[0][2]}, as an image in {first} and {second}. {pointtext}"
        if args.dimensionreduce == 2 and not conditions and not args.projection:
            if coordinates == "spherical2d":
                return (
                    "The cells of the model grid, as an image in the cylindrical radius and z. Each point of the image"
                    " takes the value of the cell of r and θ that holds it."
                )
            return (
                "The mean over φ of the cells in each ring of r and θ around the z axis. The image has the"
                " cylindrical radius and z as its axes. Each point of the image takes the value of the ring that"
                f" holds it. {MEAN_WEIGHT_TEXT}"
            )
        return ""
    dimensions = int(modelmeta["dimensions"])
    vmaxtext = format_cell_edge(float(modelmeta["vmax_cmps"]), "c")
    if len(conditions) == 1:
        normal = conditions[0][0]
        plane = [axisname for axisname in "xyz" if axisname != normal]
        bounds = get_layer_bounds(conditions[0], modelmeta)
        return f"The 2D plane slice of cells with {bounds}, as an image in {plane[0]} and {plane[1]}."
    if conditions:
        lineaxis = next(axisname for axisname in "xyz" if axisname not in {condition[0] for condition in conditions})
        bounds = " and ".join(get_layer_bounds(condition, modelmeta) for condition in sorted(conditions))
        xtext = f"v_{lineaxis}" if args.x == f"vel_{lineaxis}_mid_on_c" else f"-x {args.x}"
        return f"The full line of cells through the grid along the {lineaxis} axis with {bounds}, against {xtext}."
    if args.projection:
        # prepare_snapshot of plotestimators rejects a projection of a model that is not 3D
        if dimensions != 3:
            return ""
        first, second = (axisname for axisname in "xyz" if axisname != args.projection)
        width = format_cell_edge(float(np.diff(get_cell_edges(first, modelmeta))[0]), "c")
        return (
            f"Pixel (i, j) is the mean of the line of cells along {args.projection} in layer i of {first} and layer j"
            f" of {second}. Each layer is {width} wide. {MEAN_WEIGHT_TEXT}"
        )
    if args.dimensionreduce == 2:
        if dimensions == 1:
            return "At each cylindrical radius r and each z, the value of the shell at the radius √(r² + z²)."
        if dimensions == 2:
            return f"The cells of the model grid in the cylindrical radius r and z. {MEAN_WEIGHT_TEXT}"
        ringwidth = format_cell_edge(float(modelmeta["vmax_cmps"]) / (int(modelmeta["ncoordgridx"]) // 2), "c")
        return (
            f"Pixel (i, j) is the mean of the cells in layer j of z whose centre has i Δr ≤ √(x_c² + y_c²) < (i + 1)"
            f" Δr, with Δr = {ringwidth}. The image leaves out the cells with √(x_c² + y_c²) ≥ v_max = {vmaxtext}."
            f" A cell or a timestep with no value does not count. {MEAN_WEIGHT_TEXT}"
        )
    ispositive = not args.axis.startswith("-")
    axisname = args.axis.lstrip("+-")
    first, second = (other for other in "xyz" if other != axisname)
    if args.readonlymgi == "alongaxis":
        # get_profile_along_axis takes the lower cell edge nearest to 0 on the second axis for both of the other
        # axes. That edge is 0 for an even number of cells, and -Δ/2 for an odd number
        secondedges = get_cell_edges(second, modelmeta)
        middle = (len(secondedges) - 1) // 2
        lowertext = format_cell_edge(float(secondedges[middle]), "c")
        uppertext = format_cell_edge(float(secondedges[middle + 1]), "c")
        axisedges = get_cell_edges(axisname, modelmeta)
        if ispositive:
            start = float(axisedges[:-1][axisedges[1:] > 0.0].min())
            axisrange = f"{format_cell_edge(start, 'c')} ≤ {axisname} < {format_cell_edge(float(axisedges[-1]), 'c')}"
        else:
            end = float(axisedges[1:][axisedges[:-1] < 0.0].max())
            axisrange = f"{format_cell_edge(float(axisedges[0]), 'c')} ≤ {axisname} < {format_cell_edge(end, 'c')}"
        return (
            f"The half line of cells from the centre along the {args.axis} axis, with {lowertext} ≤ {first} <"
            f" {uppertext}, {lowertext} ≤ {second} < {uppertext}, and {axisrange}."
        )
    if args.readonlymgi == "cone":
        halfangle = args.coneangle / 2.0
        signedname = f"{axisname}_c" if ispositive else f"-{axisname}_c"
        # make_cone compares the angle of each cell from the half-axis, thus the central plane of an odd grid is at
        # 90° and in the cone of 180°. The tangent of a half angle of 90° or 180° gives no condition in the text
        if halfangle >= 180.0 or math.isclose(halfangle, 180.0):
            return f"All the cells, because a cone of {args.coneangle:g}° holds each cell."
        if math.isclose(halfangle, 90.0):
            return f"The cells on the side of the {args.axis} half-axis and in the central plane: {signedname} ≥ 0."
        return (
            f"The cells whose centre lies within {halfangle:g}° of the {args.axis} half-axis:"
            f" {signedname} ≥ √({first}_c² + {second}_c²) / tan {halfangle:g}°."
        )
    if args.modelgridindex is not None or dimensions == 1:
        return ""
    # add_plot_columns of plotestimators leaves out each cell with a centre beyond vmax
    return (
        f"The cells whose centre has √(x_c² + y_c² + z_c²) ≤ v_max = {vmaxtext}. The plot leaves out the cells in"
        " the corners of the grid."
    )


def get_estimator_timesteps(modelpath: Path, estimators: pl.LazyFrame | None = None) -> list[int]:
    """Return the timesteps that the estimators of the model hold.

    The first parquet cache of each job folder gives its timesteps, thus a large model needs no scan of all its rows. A
    model with no such cache, e.g. a model of classic ARTIS, reads the timestep column of estimators. With no
    estimators, the function scans the estimators of the model.
    """
    # a codecomparison path names a reference file and not a folder, thus it has no job folders
    runfolders: Sequence[Path] = () if path_is_codecomparison(modelpath) else get_runfolders(modelpath)
    timesteps = {
        timestep for runfolder in runfolders for timestep in get_runfolder_timesteps(runfolder, Path(modelpath))
    }
    if not timesteps:
        if estimators is None:
            estimators = scan_estimators(modelpath=modelpath)
        timesteps = set(estimators.select(pl.col("timestep").unique()).collect().to_series().to_list())
    return sorted(timesteps)


def parse_slice_argument(slicetext: str) -> list[tuple[str, float, str]]:
    """Return the axis, its velocity [cm/s], and the label of each condition of --slice.

    "xy" and "z=-0.2c" give one condition, which is a plane. "z=0,y=0" gives two, which is a line.
    """
    text = slicetext.strip().lower()
    helptext = (
        "Give a plane through the origin, e.g. --slice xy. As an alternative, give an axis and its velocity,"
        " e.g. --slice z=-0.2c. Two axes give a line, e.g. --slice z=0,y=0"
    )
    if len(text) == 2 and text[0] != text[1] and set(text) <= set("xyz"):
        normalaxis = next(axisname for axisname in "xyz" if axisname not in text)
        return [(normalaxis, 0.0, f"{normalaxis} = 0")]

    conditions: list[tuple[str, float, str]] = []
    for conditiontext in text.split(","):
        axisname, separator, velocitytext = (part.strip() for part in conditiontext.partition("="))
        if axisname not in {"x", "y", "z"} or not separator:
            exit_with_error(f"'{slicetext}' is not a plane or a line of the model", helptext)
        try:
            velocity_kmps, unit = parse_velocity_argument(velocitytext)
        except argparse.ArgumentTypeError as err:
            exit_with_error(str(err), helptext)

        label = get_velocity_label(velocity_kmps, unit)
        if velocity_kmps == 0.0:
            label = "0"
        conditions.append((axisname, velocity_kmps * km_to_cm, f"{axisname} = {label}"))

    if len(conditions) > 2 or len({axisname for axisname, _, _ in conditions}) < len(conditions):
        exit_with_error(f"'{slicetext}' must give one axis for a plane, or two different axes for a line", helptext)
    return conditions
