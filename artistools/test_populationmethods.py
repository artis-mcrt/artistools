from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

import artistools as at
from artistools.nltepops import read_nltepops
from artistools.populationmethods import evaluate_option_function
from artistools.populationmethods import get_population_tables

modelpath = at.get_path("testdata") / "testmodel"

# the options of three ARTIS versions that select the population methods
OPTIONS_KILONOVA_LTE = """
constexpr int ION_NLEVELS_EXCITED_NLTE(int element_z, int ionstage) { return 0; }
constexpr bool LTEPOP_EXCITATION_USE_TJ = false;
constexpr bool FORCE_SAHA_ION_BALANCE(int element_z) { return element_z < 38 || element_z > 40; }
"""
OPTIONS_KILONOVA_NLTE = """
constexpr int ION_NLEVELS_EXCITED_NLTE(int element_z, int ionstage) {
  if (element_z == 38 || element_z == 39 || element_z == 40) {
    return 250;
  }
  return 0;
}
constexpr bool LTEPOP_EXCITATION_USE_TJ = false;
constexpr bool FORCE_SAHA_ION_BALANCE(int element_z) { return element_z != 38; }
"""
OPTIONS_NEBULAR_2023 = """
constexpr bool LEVEL_IS_NLTE(int element_z, int ionstage, int level) {
  if (element_z == 26 && ionstage == 2) {
    return (level <= 197);
  }
  return (level <= 80);
}
constexpr bool LTEPOP_EXCITATION_USE_TJ = false;
"""


@pytest.mark.parametrize(
    ("optiontext", "arguments", "expected"),
    [
        ("(int Z, int ionstage) { return ((Z == 26 || Z == 28) && ionstage >= 1) ? 80 : 0; }", (28, 1), 80),
        ("(int Z, int ionstage) { return ((Z == 26 || Z == 28) && ionstage >= 1) ? 80 : 0; }", (27, 1), 0),
        ("(int Z) { if (Z < 20) return 1; else if (!(Z != 26)) { return 2; } return 3; }", (26,), 2),
        ("(int Z) { if (Z < 20) return 1; else if (!(Z != 26)) { return 2; } return 3; }", (30,), 3),
        # && comes before ||
        ("(int Z) { return true || false && Z == 0; }", (5,), 1),
        # the code must not guess the result of a form that it cannot read
        ("(int Z) { return is_lanthanide(Z); }", (57,), None),
        ("(int Z) { return Z % 2 == 0; }", (26,), None),
        ("(int Z) { if (Z == 26) { return true; } }", (28,), None),
        ("(int Z) { const int x = 1; return x; }", (28,), None),
        ("(int Z) { return true; }", (26, 1), None),
    ],
)
def test_evaluate_option_function(optiontext: str, arguments: tuple[int, ...], expected: int | None) -> None:
    assert evaluate_option_function(optiontext, *arguments) == expected


def get_method_rows(modelfolder: Path, optionstext: str) -> dict[str, tuple[str, ...]]:
    """Return the ionisation, the excitation, and the change of each element of a model with no output files."""
    (modelfolder / "artisoptions.h").write_text(optionstext, encoding="utf-8")
    (modelfolder / "compositiondata.txt").write_text(
        "7\n0\n0\n"
        "2 0 0 0 -1 0.0 4.0026\n"
        "26 5 1 5 -1 0.0 55.8450\n"
        "38 4 1 4 -1 0.0 87.6200\n"
        "39 4 1 4 -1 0.0 88.9058\n"
        "40 4 1 4 -1 0.0 91.2240\n"
        "57 4 1 4 -1 0.0 138.9055\n"
        "92 4 1 4 -1 0.0 238.0289\n",
        encoding="utf-8",
    )
    dfelements, dftimesteps = get_population_tables(modelfolder)
    assert dftimesteps is None
    return {row[0].split()[0]: row[1:] for row in dfelements.iter_rows()}


def test_population_methods_name_the_method_of_each_element(tmp_path: Path) -> None:
    """The model summary said that a conditional Saha rule applies to "some elements", with no names."""
    rows = get_method_rows(tmp_path, OPTIONS_KILONOVA_LTE)
    noneltelevels = "none, because the element has no NLTE levels"
    assert rows.pop("He")[:3] == ("no ions", "no ions", "no change")
    for element in ("Sr", "Y", "Zr"):
        assert rows.pop(element) == (
            "ionisation and recombination rates",
            "Boltzmann distribution at Te",
            "changes to Saha ionisation",
            noneltelevels,
        )
    assert rows.keys() == {"Fe", "La", "U"}
    assert set(rows.values()) == {("Saha equation at Te", "Boltzmann distribution at Te", "no change", noneltelevels)}

    # the Saha rule of an element with NLTE levels sets only the balance of its ions
    rows = get_method_rows(tmp_path, OPTIONS_KILONOVA_NLTE)
    nlteexcitation = "NLTE rate equations. Boltzmann distribution at Te inside a superlevel"
    assert rows["Sr"][:3] == (
        "NLTE rate equations",
        nlteexcitation,
        "changes to Saha ionisation and Boltzmann excitation",
    )
    assert rows["Y"][:3] == (
        "Saha equation at Te, as a constraint in the NLTE rate equations",
        nlteexcitation,
        "changes to Boltzmann excitation",
    )
    assert rows["Y"][3].startswith("unknown")
    assert rows["La"][:3] == ("Saha equation at Te", "Boltzmann distribution at Te", "no change")

    assert get_method_rows(tmp_path, OPTIONS_NEBULAR_2023)["Fe"][:2] == ("NLTE rate equations", nlteexcitation)

    sahaline = "constexpr bool FORCE_SAHA_ION_BALANCE(int element_z) { return is_heavy(element_z); }"
    rows = get_method_rows(tmp_path, OPTIONS_NEBULAR_2023 + sahaline)
    assert rows["Fe"][0] == ("unknown: FORCE_SAHA_ION_BALANCE = (int element_z) { return is_heavy(element_z); }")


def test_lte_fallback_count_excludes_the_other_causes_of_absent_rows(
    tmp_path: Path, copy_model_inputs: Callable[[Path, Path, Sequence[str]], None]
) -> None:
    """Absent rows show a fallback only for a cell that got the NLTE solver and holds the element.

    The test model has one cell, thus each timestep of the copy holds one case.
    """
    copy_model_inputs(modelpath, tmp_path, [])
    (tmp_path / "artisoptions.h").write_text(OPTIONS_NEBULAR_2023, encoding="utf-8")

    nosolution, solution, fallback, unknown = "no NLTE solution", "0 of 1", "1 of 1", "unknown"
    expected = {
        9: (nosolution, nosolution),  # an LTE timestep
        10: (solution, fallback),  # no rows of Co
        12: (fallback, fallback),  # no rows
        14: (unknown, unknown),  # no rows, and the cell is grey in the next timestep
        16: (solution, nosolution),  # no rows of Co, and no mass of Co
        18: (nosolution, nosolution),  # no rows after a grey update
        20: (solution, fallback),  # an older ARTIS wrote the marker of a fallback as the populations of Co
        22: (solution, solution),
    }
    blocks = (modelpath / "estimators_0000.out").read_text(encoding="utf-8").split("\ntimestep ")
    estimatorblocks: list[str] = []
    for block in blocks:
        text = "timestep " + block.removeprefix("timestep ").strip("\n") + "\n\n"
        timestep = int(text.split()[1])
        if timestep not in expected:
            continue
        header, _, remainder = text.partition("\n")
        words = header.split()
        if timestep == 18:
            for name, value in (("TR", "5000"), ("Te", "5000"), ("TJ", "5000"), ("W", "1")):
                words[words.index(name) + 1] = value
        lines = remainder.splitlines(keepends=True)
        if timestep == 16:
            lines = [line for line in lines if "Z=27" not in line]
        estimatorblocks.append(" ".join([*words, "thick", str(int(timestep == 14))]) + "\n" + "".join(lines))
    (tmp_path / "estimators_0000.out").write_text("".join(estimatorblocks), encoding="utf-8")

    iscobalt = pl.col("Z") == 27
    (
        read_nltepops(modelpath)
        .filter(pl.col("timestep").is_in([10, 16, 20, 22]))
        .filter(~(iscobalt & pl.col("timestep").is_in([10, 16])))
        .with_columns(
            n_NLTE=pl
            .when(iscobalt & (pl.col("timestep") == 20) & (pl.col("level") != 0))
            .then(-1e-17)
            .otherwise("n_NLTE")
        )
        .write_csv(tmp_path / "nlte_0000.out", separator=" ")
    )

    dfelements, dftimesteps = get_population_tables(tmp_path)

    assert dftimesteps is not None
    assert {
        timestep: (iron, cobalt)
        for timestep, iron, cobalt in dftimesteps.select(
            "timestep", "LTE fallbacks of Fe", "LTE fallbacks of Co"
        ).iter_rows()
    } == expected
    assert dfelements["LTE fallbacks"].to_list() == ["1 of 5, and 1 unknown", "3 of 4, and 1 unknown"]
