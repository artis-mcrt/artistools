import json

import numpy as np
import pytest

import artistools as at

modelpath = at.get_path("testdata") / "testmodel"


def test_timesteps_command_lists_the_days_of_each_timestep(capsys: pytest.CaptureFixture[str]) -> None:
    """The timesteps command gives the table that a user needs to select a -timestep value.

    Before this command, the mapping from a timestep to its days appeared only inside the error message
    for a wrong value.
    """
    at.listtimesteps.main(argsraw=["-modelpath", str(modelpath)])
    table = capsys.readouterr().out

    lines = table.splitlines()
    assert lines[0] == "TEST MODEL (folder testmodel): 100 timesteps from 250.000 to 350.000 days"
    assert lines[1].split() == ["timestep", "start_days", "mid_days", "end_days", "width_days"]
    assert len(lines) == 103, "a header, a column line, 100 rows, and a closing hint"

    firstrow = lines[2].split()
    assert firstrow[0] == "0"
    assert np.isclose(float(firstrow[1]), 250.0)

    # the hint names the ways to select a time, and the keyword that names the final timestep
    assert "-timestep" in lines[-1]
    assert "`--timedays 296.302`" in lines[-1]
    assert "`last` names timestep 99" in lines[-1]


def test_timesteps_command_answers_a_reverse_lookup(capsys: pytest.CaptureFixture[str]) -> None:
    """-timedays names the timestep that covers a time, and -timestep gives the days of one timestep."""
    at.listtimesteps.main(argsraw=["-modelpath", str(modelpath), "-t", "300"])
    assert capsys.readouterr().out.strip() == "300 days falls in timestep 54, which covers 299.812 to 300.823 days"

    # a model path can also name a file in the model folder
    at.listtimesteps.main(argsraw=["-modelpath", str(modelpath / "input.txt"), "-ts", "last"])
    assert capsys.readouterr().out.strip() == "Timestep 99 covers 348.824 to 350.000 days"


def test_timesteps_command_gives_json_for_a_selected_timestep(capsys: pytest.CaptureFixture[str]) -> None:
    """--output-format json gives the rows of the selected timesteps. With -t or --ts, the command gave text."""
    at.listtimesteps.main(argsraw=["-modelpath", str(modelpath), "-t", "300", "--output-format", "json"])
    rows = json.loads(capsys.readouterr().out)["rows"]
    assert [row["timestep"] for row in rows] == [54]
    assert np.isclose(rows[0]["start_days"], 299.812, rtol=1e-5)

    at.listtimesteps.main(argsraw=["-modelpath", str(modelpath), "-ts", "5-6", "--output-format", "json"])
    assert [row["timestep"] for row in json.loads(capsys.readouterr().out)["rows"]] == [5, 6]


def test_timesteps_command_refuses_a_timestep_outside_the_model() -> None:
    """A timestep that the model does not hold must name the range that it holds.

    The command indexed the list of times with the given value, thus 999 gave an IndexError and -1
    read the last row of the list and gave it the wrong label.
    """
    for timestep in ("999", "-1"):
        with pytest.raises(ValueError, match=r"is not in this model\. It has 100 timesteps, 0 to 99"):
            at.listtimesteps.main(argsraw=["-modelpath", str(modelpath), "-timestep", timestep])

    # the timesteps at each end of the model are in it
    for timestep in ("0", "99", "last"):
        at.listtimesteps.main(argsraw=["-modelpath", str(modelpath), "-timestep", timestep])
