"""Name the methods that gave the ion populations and the level populations of each element of an ARTIS model.

The methods come from artisoptions.h. The count of the solutions that fell back to local thermodynamic equilibrium
(LTE) comes from the nlte files and the estimators.
"""

import itertools
import re
from collections.abc import Mapping
from pathlib import Path

import polars as pl

from artistools.atomic import get_composition_data
from artistools.atomic import get_elsymbol
from artistools.atomic import get_kept_level_counts
from artistools.atomic import get_levels
from artistools.atomic import get_single_level_top_ion_stages
from artistools.estimators import scan_estimators
from artistools.misc import get_artis_options
from artistools.misc import get_timestep_times
from artistools.misc import on_model_host
from artistools.misc import scan_deposition
from artistools.nltepops import has_nlte_populations
from artistools.nltepops import read_nlte_solution_states

LTECELLCOUNTCOLUMN = "cells with an LTE or a grey update"

CPP_TOKEN = re.compile(r"\s*(\d+|[A-Za-z_]\w*|&&|\|\||[=!<>]=|[-<>!?:(){};,])")


def take_token(tokens: list[str], expected: str) -> None:
    """Remove the next token, which must be the expected token."""
    if not tokens or tokens[0] != expected:
        msg = f"expected {expected!r} before {' '.join(tokens[:5])!r}"
        raise ValueError(msg)
    del tokens[0]


def evaluate_operand(tokens: list[str], values: Mapping[str, int]) -> int:
    """Return the value of the number, the name, or the expression in parentheses at the start of the tokens."""
    if not tokens:
        msg = "the expression has no operand"
        raise ValueError(msg)
    word = tokens.pop(0)
    if word == "!":
        return int(not evaluate_operand(tokens, values))
    if word == "-":
        return -evaluate_operand(tokens, values)
    if word == "(":
        value = evaluate_expression(tokens, values)
        take_token(tokens, ")")
        return value
    if word.isdigit():
        return int(word)
    if word not in values:
        msg = f"{word!r} has no known value"
        raise ValueError(msg)
    return values[word]


def evaluate_expression(tokens: list[str], values: Mapping[str, int], level: int = 0) -> int:
    """Return the value of the C++ expression at the start of the tokens, and remove its tokens.

    The levels are the precedence of the C++ operators, from the conditional operator to the relational operators.
    """
    if level == 0:
        condition = evaluate_expression(tokens, values, 1)
        if tokens[:1] != ["?"]:
            return condition
        del tokens[0]
        valueiftrue = evaluate_expression(tokens, values)
        take_token(tokens, ":")
        valueiffalse = evaluate_expression(tokens, values)
        return valueiftrue if condition else valueiffalse

    operators = {1: ("||",), 2: ("&&",), 3: ("==", "!="), 4: ("<", ">", "<=", ">=")}
    if level not in operators:
        return evaluate_operand(tokens, values)
    left = evaluate_expression(tokens, values, level + 1)
    while tokens and tokens[0] in operators[level]:
        operator = tokens.pop(0)
        right = evaluate_expression(tokens, values, level + 1)
        left = int(
            {
                "||": bool(left or right),
                "&&": bool(left and right),
                "==": left == right,
                "!=": left != right,
                "<": left < right,
                ">": left > right,
                "<=": left <= right,
                ">=": left >= right,
            }[operator]
        )
    return left


def evaluate_statement(tokens: list[str], values: Mapping[str, int]) -> int | None:
    """Return the value that a C++ statement returns, or None if it reaches no return, and remove its tokens."""
    if tokens[:1] == ["{"]:
        del tokens[0]
        result: int | None = None
        while tokens and tokens[0] != "}":
            value = evaluate_statement(tokens, values)
            result = value if result is None else result
        take_token(tokens, "}")
        return result
    if tokens[:1] == ["if"]:
        del tokens[0]
        take_token(tokens, "(")
        condition = evaluate_expression(tokens, values)
        take_token(tokens, ")")
        resultiftrue = evaluate_statement(tokens, values)
        resultiffalse: int | None = None
        if tokens[:1] == ["else"]:
            del tokens[0]
            resultiffalse = evaluate_statement(tokens, values)
        return resultiftrue if condition else resultiffalse
    take_token(tokens, "return")
    result = evaluate_expression(tokens, values)
    take_token(tokens, ";")
    return result


def evaluate_option_function(optiontext: str, *arguments: int) -> int | None:
    """Return the result of a function option of artisoptions.h, or None if the code cannot read the function.

    The text holds the parameters and the body, e.g. "(int element_z) { return element_z < 38; }". The code reads the
    integers, the parameters, the comparisons, the logical operators, the conditional operator, if, and return. It
    gives None for each other function, because a guess can name an incorrect method.
    """
    tokens = CPP_TOKEN.findall(optiontext)
    if "".join(tokens) != "".join(optiontext.split()) or ")" not in tokens:
        return None
    parametersend = tokens.index(")")
    # each parameter is a type and a name, e.g. "int element_z"
    parameters = "".join(f"{token} " for token in tokens[1:parametersend]).split(",")
    names = [match.group(1) for text in parameters if (match := re.fullmatch(r"\s*int (\w+)\s*", text))]
    if len(names) != len(arguments) or len(names) != len(parameters):
        return None
    values = {"true": 1, "false": 0, **dict(zip(names, arguments, strict=True))}
    body = tokens[parametersend + 1 :]
    try:
        result = evaluate_statement(body, values)
    except ValueError:
        return None
    return None if body else result


def element_has_nlte_levels(options: Mapping[str, str], Z: int, ion_stages: range) -> bool | None:
    """Return whether ARTIS solves the rate equations of the levels of an element, or None if it is not known.

    The rate matrix holds all the ions of an element, thus one ion with an excited NLTE level is sufficient. An older
    ARTIS has the option LEVEL_IS_NLTE, which selects each level. ARTIS needs NLTE levels that are consecutive from
    level 1, thus level 1 shows if an ion has them. An ARTIS of 2023 ignores this option if NLTE_POPS_ON is false.
    """
    if options.get("NLTE_POPS_ON") == "false":
        return False
    if (countoption := options.get("ION_NLEVELS_EXCITED_NLTE")) is not None:
        results = [evaluate_option_function(countoption, Z, ion_stage) for ion_stage in ion_stages]
    elif (leveloption := options.get("LEVEL_IS_NLTE")) is not None:
        results = [evaluate_option_function(leveloption, Z, ion_stage, 1) for ion_stage in ion_stages]
    else:
        return None
    return None if None in results else any(result is not None and result > 0 for result in results)


def atomic_data_give_nlte_levels(modelpath: Path, options: Mapping[str, str], Z: int, ion_stages: range) -> bool | None:
    """Return whether ARTIS keeps an excited level that the options select, or None if it is not known.

    compositiondata.txt or SINGLE_LEVEL_TOP_ION can limit an ion to its ground level. An ion of adata.txt can also
    have no excited level. An element with only ground levels has no NLTE solution.
    """
    if get_kept_level_counts(modelpath)[Z] in {0, 1}:
        return False
    singlelevelstage = get_single_level_top_ion_stages(modelpath).get(Z)
    selected = {
        ion_stage: isselected
        for ion_stage in ion_stages
        if ion_stage != singlelevelstage
        and (isselected := element_has_nlte_levels(options, Z, range(ion_stage, ion_stage + 1))) is not False
    }
    if not selected:
        return False
    try:
        dflevels = get_levels(modelpath, ionlist=[(Z, ion_stage) for ion_stage in selected], quiet=True)
    except FileNotFoundError:
        return None
    results = [selected[ion_stage] for ion_stage in dflevels.filter(pl.col("level_count") > 1)["ion_stage"]]
    return None if None in results else bool(results)


def get_unknown_text(options: Mapping[str, str], *names: str) -> str:
    """Return the text for a method that the options do not give, with the text of the option."""
    if not options:
        return "unknown: the model has no artisoptions.h"
    found = [f"{name} = {options[name]}" for name in names if name in options]
    return f"unknown: {'; '.join(found) or f'artisoptions.h has no option {names[0]}'}"


def get_element_methods(
    options: Mapping[str, str], Z: int, ion_stages: range, *, hasnltelevels: bool | None
) -> tuple[str, str, str]:
    """Return the ionisation method, the excitation method, and the change of them in an LTE or a grey update."""
    if not ion_stages:
        return "no ions", "no ions", "no change"
    # an ARTIS before October 2023 has no FORCE_SAHA_ION_BALANCE, and it uses the Saha equation only in an LTE or a
    # grey update
    sahaoption = options.get("FORCE_SAHA_ION_BALANCE")
    forcesaha = evaluate_option_function(sahaoption, Z) if sahaoption is not None else (0 if options else None)
    nltenames = ("ION_NLEVELS_EXCITED_NLTE", "LEVEL_IS_NLTE")

    if forcesaha is None:
        ionisation = get_unknown_text(options, "FORCE_SAHA_ION_BALANCE")
    elif forcesaha:
        ionisation = "Saha equation at Te"
        if hasnltelevels:
            ionisation += ", as a constraint in the NLTE rate equations"
    elif hasnltelevels is None:
        ionisation = get_unknown_text(options, *nltenames)
    else:
        ionisation = "NLTE rate equations" if hasnltelevels else "ionisation and recombination rates"

    boltzmann = {"true": "Boltzmann distribution at TJ", "false": "Boltzmann distribution at Te"}.get(
        options.get("LTEPOP_EXCITATION_USE_TJ", ""), "Boltzmann distribution at an unknown temperature"
    )
    if hasnltelevels is None:
        excitation = get_unknown_text(options, *nltenames)
    elif hasnltelevels:
        excitation = f"NLTE rate equations. {boltzmann} inside a superlevel"
    else:
        excitation = boltzmann

    changes = [*(["Saha ionisation"] if forcesaha == 0 else []), *(["Boltzmann excitation"] if hasnltelevels else [])]
    if forcesaha is None or hasnltelevels is None:
        change = "Saha ionisation and Boltzmann excitation"
    else:
        change = f"changes to {' and '.join(changes)}" if changes else "no change"
    return ionisation, excitation, change


def get_complete_timesteps(modelpath: Path, estimatortimesteps: pl.Series) -> list[int]:
    """Return the timesteps of the estimators whose nlte rows are all in the files.

    ARTIS writes the nlte rows of a timestep after its estimators. Thus the last timestep of a run that stopped or
    still runs can lack some rows. ARTIS writes the row of deposition.out at the end of a timestep.
    """
    timesteps = estimatortimesteps.unique().sort().to_list()
    try:
        finishedtimesteps = set(scan_deposition(modelpath).select("timestep").collect()["timestep"].to_list())
    except (FileNotFoundError, ValueError):
        finishedtimesteps = set()
    return [timestep for timestep in timesteps if timestep != timesteps[-1] or timestep in finishedtimesteps]


def get_cell_updates(modelpath: Path, elements: list[int]) -> pl.DataFrame:
    """Return one row for each timestep and cell: the method of its grid update, and the elements that it holds.

    isltecell is true if the cell got the LTE method or the grey method. The grid update then sets Te and TR to TJ and
    W to 1 (update_grid_cell in update_grid.cc of ARTIS). A thermal balance gives such a row only by chance. The column
    thick is no test of its row, because ARTIS sets it for the next timestep. ismissingcellfallback is true if ARTIS
    writes the rows of each solution of the cell, thus a cell with no rows has no solution. An ARTIS from October 2023
    to September 2026 wrote no rows for a cell with thick = 1. An ARTIS before August 2022 has no column thick, and
    the ARTIS of 2017 wrote the rows of each second timestep.
    """
    estimators = scan_estimators(modelpath)
    columns = estimators.collect_schema().names()
    if missingcolumns := [column for column in ("Te", "TR", "TJ", "W") if column not in columns]:
        msg = f"the estimators have no column {', '.join(missingcolumns)}"
        raise ValueError(msg)
    return (
        estimators
        .filter(pl.col("Te").is_not_null())
        .select(
            pl.col("timestep").cast(pl.Int64),
            pl.col("modelgridindex").cast(pl.Int64),
            isltecell=(pl.col("Te") == pl.col("TJ")) & (pl.col("TR") == pl.col("TJ")) & (pl.col("W") == 1.0),
            ismissingcellfallback=(pl.col("thick") != 1).fill_null(value=False)
            if "thick" in columns
            else pl.lit(value=False),
            # the estimators have no populations of an element with no mass in the cell
            **{
                f"holds_{Z}": (pl.col(f"nnelement_{get_elsymbol(Z)}") > 0).fill_null(value=False)
                for Z in elements
                if f"nnelement_{get_elsymbol(Z)}" in columns
            },
        )
        .collect()
    )


def count_lte_fallbacks(
    dfcells: pl.DataFrame, dfstates: pl.DataFrame, Z: int, completetimesteps: list[int]
) -> pl.DataFrame:
    """Return the counts of the NLTE solutions of an element in each timestep: all, fallback, and unknown.

    A solution is one cell with mass of the element in an update with no LTE method and no grey method. The state is
    the state after the last iteration of the solver, because ARTIS writes the nlte files after the grid update. An
    element that fell back to LTE has no rows. An ARTIS before 23 September 2026 wrote rows with a negative n_NLTE.
    Absent rows show a fallback only in the timesteps of get_complete_timesteps.
    """
    return (
        dfcells
        .lazy()
        .filter(~pl.col("isltecell") & pl.col(f"holds_{Z}"))
        .join(
            dfstates.lazy().select("timestep", "modelgridindex").unique().with_columns(cellhasrows=pl.lit(value=True)),
            on=["timestep", "modelgridindex"],
            how="left",
        )
        .join(
            dfstates.lazy().filter(pl.col("Z") == Z).select("timestep", "modelgridindex", "holdssolution"),
            on=["timestep", "modelgridindex"],
            how="left",
        )
        .with_columns(
            # each ARTIS version writes all the solutions of a cell together
            isfallback=pl
            .when(pl.col("holdssolution").is_not_null())
            .then(~pl.col("holdssolution"))
            .when(
                pl.col("timestep").is_in(completetimesteps)
                & (pl.col("cellhasrows").is_not_null() | pl.col("ismissingcellfallback"))
            )
            .then(statement=True)
        )
        .group_by("timestep")
        .agg(
            solutions=pl.len().cast(pl.Int64),
            fallbacks=pl.col("isfallback").sum().cast(pl.Int64),
            unknown=pl.col("isfallback").is_null().sum().cast(pl.Int64),
        )
        .sort("timestep")
        .collect()
    )


def get_count_text(solutions: int, fallbacks: int, unknown: int) -> str:
    """Return the count of the fallbacks as text, e.g. "3 of 120" or "unknown"."""
    if solutions == 0:
        return "no NLTE solution"
    if unknown == solutions:
        return "unknown"
    knowntext = f"{fallbacks} of {solutions - unknown}"
    return f"{knowntext}, and {unknown} unknown" if unknown else knowntext


@on_model_host
def get_population_tables(modelpath: Path) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Return the table of the population methods of each element, and the table of the LTE cells of each timestep.

    The second table is None if the model has no estimators that name the LTE cells. A count that the files do not
    give has the text "unknown", and never the number 0.
    """
    options = get_artis_options(modelpath)
    dfcomposition = get_composition_data(modelpath)
    ion_stages_of_element = {
        Z: range(lowest, top + 1) if nions > 0 else range(0)
        for Z, nions, lowest, top in dfcomposition.select(
            "Z", "nions", "lowermost_ion_stage", "uppermost_ion_stage"
        ).iter_rows()
    }
    atomicdataresults = {
        Z: atomic_data_give_nlte_levels(modelpath, options, Z, ion_stages)
        for Z, ion_stages in ion_stages_of_element.items()
    }
    # with no adata.txt, only the options tell if an element has NLTE levels
    hasnltelevels = {
        Z: result if result is not None else element_has_nlte_levels(options, Z, ion_stages_of_element[Z])
        for Z, result in atomicdataresults.items()
    }
    # an element with an option that the code cannot read can have NLTE levels
    nlteelements = [Z for Z, result in hasnltelevels.items() if result is not False]

    dfcells: pl.DataFrame | None = None
    dfstates: pl.DataFrame | None = None
    unknownreason = "the model has no nlte files"
    try:
        # the estimators come first, because a job that still runs writes the nlte rows of a timestep after them
        dfcells = get_cell_updates(modelpath, nlteelements)
        if nlteelements and has_nlte_populations(modelpath):
            dfstates = read_nlte_solution_states(modelpath)
    except (FileNotFoundError, ValueError) as exc:
        unknownreason = str(exc)

    dftimesteps: pl.DataFrame | None = None
    completetimesteps: list[int] = []
    if dfcells is not None:
        dftimesteps = (
            dfcells
            .group_by("timestep")
            .agg(pl.len().alias("cells"), pl.col("isltecell").sum().alias(LTECELLCOUNTCOLUMN))
            .sort("timestep")
        )
        tmids = get_timestep_times(modelpath, loc="mid")
        completetimesteps = get_complete_timesteps(modelpath, dfcells["timestep"])
        dftimesteps.insert_column(
            1, pl.Series("mid-time [days]", [f"{tmids[timestep]:.4g}" for timestep in dftimesteps["timestep"]])
        )

    fallbacktexts: dict[int, str] = {}
    for Z in nlteelements:
        if dfcells is None or dfstates is None or dftimesteps is None:
            fallbacktexts[Z] = f"unknown: {unknownreason}"
        elif (
            f"holds_{Z}" not in dfcells.columns
            or dfcells.filter(~pl.col("isltecell") & pl.col(f"holds_{Z}")).is_empty()
        ):
            fallbacktexts[Z] = "no NLTE solution"
        elif dfstates.filter(pl.col("Z") == Z).is_empty() and atomicdataresults[Z] is None:
            fallbacktexts[Z] = "unknown: the nlte files hold no excited level of the element"
        else:
            dfcounts = count_lte_fallbacks(dfcells, dfstates, Z, completetimesteps)
            fallbacktexts[Z] = get_count_text(*dfcounts.select("solutions", "fallbacks", "unknown").sum().row(0))
            texts = {
                timestep: get_count_text(solutions, fallbacks, unknown)
                for timestep, solutions, fallbacks, unknown in dfcounts.iter_rows()
            }
            dftimesteps = dftimesteps.with_columns(
                pl
                .col("timestep")
                .replace_strict(
                    list(texts), list(texts.values()), default=get_count_text(0, 0, 0), return_dtype=pl.String
                )
                .alias(f"LTE fallbacks of {get_elsymbol(Z)}")
            )

    dfelements = pl.DataFrame(
        [
            (
                f"{get_elsymbol(Z)} (Z={Z})",
                *get_element_methods(options, Z, ion_stages, hasnltelevels=hasnltelevels[Z]),
                fallbacktexts.get(Z, "none, because the element has no NLTE levels"),
            )
            for Z, ion_stages in ion_stages_of_element.items()
        ],
        schema=dict.fromkeys(
            ("element", "ionisation", "excitation", "in an LTE or a grey update", "LTE fallbacks"), pl.String
        ),
        orient="row",
    )
    return dfelements, dftimesteps


def get_timestep_ranges_text(timesteps: list[int]) -> str:
    """Return the timesteps with each run of consecutive timesteps as a range, e.g. "0 to 4, 7"."""
    ranges: list[str] = []
    for _, group in itertools.groupby(enumerate(timesteps), key=lambda pair: pair[1] - pair[0]):
        members = [timestep for _, timestep in group]
        ranges.append(f"{members[0]} to {members[-1]}" if len(members) > 1 else str(members[0]))
    return ", ".join(ranges) or "none"
