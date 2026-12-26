import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import typing as t
from pathlib import Path

import pytest

import artistools as at

REPOSITORY: t.Final = Path(at.__file__).parent.parent


def run_fresh_python(code: str, *pythonflags: str) -> subprocess.CompletedProcess[str]:
    """Run code in a new interpreter, because the test session already holds the modules that a test examines."""
    return subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
        [sys.executable, *pythonflags, "-c", code], capture_output=True, text=True, check=False
    )


# an attribute access resolves a lazy import, thus each import runs in the order of the code. With
# -X lazy_imports=all, polars itself fails with ImportCycleError when it loads first, thus that case is absent
NUMPYCASES = [
    pytest.param("", (), id="artistools_first"),
    pytest.param("import polars; polars.__name__; ", (), id="polars_first"),
    *(
        [pytest.param("", ("-X", "lazy_imports=all"), id="artistools_first_lazy_imports_all")]
        if sys.version_info >= (3, 15)
        else []
    ),
]


@pytest.mark.parametrize(("firstimport", "pythonflags"), NUMPYCASES)
def test_polars_holds_the_real_numpy(firstimport: str, pythonflags: tuple[str, ...]) -> None:
    """Check that polars reads the names of numpy itself, and not through its lazy proxy.

    On a free-threaded build, two threads that resolve that proxy at once raise with "'module' object
    does not support item assignment". gsinetworkdecayproducts did this in parallel_map. The proxy
    also stays in the modules of polars that imported it, thus the test reads one of them too.
    """
    code = (
        f"{firstimport}import artistools; artistools.__name__; "
        "import numpy, polars._dependencies, polars.series.series; "
        "print(type(polars._dependencies.numpy).__name__, polars.series.series.np.ndarray is numpy.ndarray)"
    )
    result = run_fresh_python(code, *pythonflags)

    assert result.stdout.split() == ["module", "True"], result.stderr


@pytest.mark.skipif(sys.version_info < (3, 15), reason="lazy imports start with Python 3.15")
def test_an_import_with_no_module_name_still_works() -> None:
    """The lazy-import filter applies to the whole process, thus it must take code that has no __name__.

    Python gives such code no name of the module that does the import. jinja2 runs its templates in this way.
    """
    result = run_fresh_python('import artistools; exec("import json", {}); print("ok")')

    assert result.stdout.strip() == "ok", result.stderr


@pytest.mark.skipif(sys.version_info < (3, 15), reason="lazy imports start with Python 3.15")
def test_matplotlib_saves_eps_with_type42_fonts() -> None:
    """backend_ps reads fontTools.ttLib, which only an import of fontTools.subset in matplotlib gives.

    A lazy import of fontTools.subset gave "module 'fontTools' has no attribute 'ttLib'".
    """
    code = (
        "import io, artistools, matplotlib.pyplot as plt; plt.rcParams['ps.fonttype'] = 42; "
        "fig, ax = plt.subplots(); ax.set_title('eps'); fig.savefig(io.BytesIO(), format='eps'); print('ok')"
    )
    result = run_fresh_python(code)

    assert result.stdout.strip() == "ok", result.stderr


def test_external_packages_find_their_names() -> None:
    """The packages pynonthermal and artisatomic read these names, thus a release that moves one stops them."""
    import importlib

    externalnames = {
        "artistools": ["get_elsymbol", "get_ionstring", "get_path"],  # pynonthermal, artisatomic
        "artistools.atomic": ["get_composition_data", "get_levels"],  # artisatomic, pynonthermal
    }
    for modulename, names in externalnames.items():
        module = importlib.import_module(modulename)
        assert not [name for name in names if not callable(getattr(module, name, None))], modulename

    # download_gammaspec_betaminus_alpha.py of artisatomic reads these two files
    assert (at.get_path("datadir") / "betaminusdecays.txt").is_file()
    assert (at.get_path("datadir") / "alphadecays.txt").is_file()


TOPLEVEL_API: t.Final[frozenset[str]] = frozenset({
    "add_derived_cols_to_modeldata", "decode_roman_numeral", "firstexisting", "get_atomic_number",
    "get_composition_data", "scan_deposition", "get_elsymbol", "get_inputparams", "get_ion_tuple", "get_ionstring",
    "get_model_name", "scan_modeldata", "get_nprocs", "get_path", "get_timestep_of_timedays", "get_timestep_times",
    "get_z_a_nucname", "scan_estimators", "zopen",
})  # fmt: skip


def test_top_level_api_is_the_documented_list() -> None:
    """The top level holds the names that a user types in a script, and docs/python.md lists each of them.

    A different name stays in its package, e.g. at.misc.addarg_modelpath. To add a name to the top level,
    add it here and to the table in docs/python.md. The Python reference of the site then also gives the name.

    No page of the documentation and no file of the artis-data skill can name a different top-level name. The test
    read only the README, thus the text that moved to docs/remote.md and the examples of the skill had no check.
    """
    import types

    # getattr and not vars: on Python 3.15 an entry of vars is a lazy proxy until its first use
    # a deprecated alias keeps an old name for the scripts of the users, and docs/python.md does not list it
    public = {
        name
        for name in vars(at)
        if not name.startswith("_")
        and not isinstance(getattr(at, name), types.ModuleType)
        and not hasattr(getattr(at, name), "__deprecated__")
    }
    assert public == TOPLEVEL_API

    # an installed wheel has no documentation pages
    pythonpage = REPOSITORY / "docs" / "python.md"
    if pythonpage.is_file():
        pagetext = pythonpage.read_text(encoding="utf-8")
        assert not [name for name in sorted(TOPLEVEL_API) if f"`at.{name}`" not in pagetext]

    pages = [
        REPOSITORY / "README.md",
        *sorted((REPOSITORY / "docs").glob("*.md")),
        *sorted((Path(at.__file__).parent / "data" / "skills").rglob("*.md")),
    ]
    for page in pages:
        if not page.is_file():
            continue
        # A name that left the top level tells the user to call a name that does not exist. The pattern also finds
        # a call in a code block, e.g. at.scan_estimators(modelpath)
        pagenames = {
            name
            for name in re.findall(r"(?<![\w.])at\.(\w+)", page.read_text(encoding="utf-8"))
            if not isinstance(getattr(at, name, None), types.ModuleType)
        }
        assert pagenames <= TOPLEVEL_API, f"{page.name} names {sorted(pagenames - TOPLEVEL_API)} at the top level"


def test_help_shows_the_top_level_names_and_the_readers() -> None:
    """help(at) and help(at.spectra) list the readers.

    pydoc lists only the names of __all__ for a function that a different module defines. The top level had no
    __all__, thus help(at) listed no function. Five packages had __all__ = ["plot"], thus their help listed only plot.
    """
    import pydoc
    import types

    # a star import takes __all__, thus __all__ also keeps the deprecated aliases and the modules that it gave before
    namespace: dict[str, t.Any] = {}
    exec("from artistools import *", namespace)  # ruff:ignore[exec]
    deprecatedaliases = {"get_deposition", "get_modeldata"}
    assert TOPLEVEL_API | deprecatedaliases | {"inputmodel", "misc", "paths", "spectra"} <= namespace.keys()
    othernames = set(at.__all__) - TOPLEVEL_API - deprecatedaliases
    assert not [name for name in othernames if not isinstance(getattr(at, name), types.ModuleType)]
    packagereaders = [
        (at, sorted(TOPLEVEL_API)),
        (at.estimators, ["read_estimators", "scan_estimators"]),
        (at.lightcurve, ["scan_lightcurve", "scan_lightcurve_from_packets"]),
        (at.nltepops, ["read_nltepops"]),
        (at.packets, ["scan_packets"]),
        (at.spectra, ["scan_spectra", "scan_spectra_from_packets"]),
    ]
    for package, readers in packagereaders:
        assert not [name for name in package.__all__ if getattr(package, name, None) is None], package.__name__
        helptext = pydoc.plain(pydoc.render_doc(package))
        # a cached reader is an object and not a function, thus pydoc lists it as "name = <...>"
        assert not [name for name in readers if not re.search(rf"^    {name}[ (]", helptext, re.MULTILINE)], (
            package.__name__
        )


def test_python_page_examples_run_on_the_test_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each Python block of docs/python.md must run, because a change of a reader can break a block.

    No other test fails then. A test of the names alone passed an example that read all of spec_res.out for
    direction bin -1. The blocks share one namespace, because a later block uses the modelpath of the first block.
    """
    page = REPOSITORY / "docs" / "python.md"
    if not page.is_file():
        pytest.skip("an installed wheel has no documentation pages")

    blocks = re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.DOTALL)
    assert len(blocks) >= 2
    modelpath = at.get_path("testdata") / "testmodel"
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, t.Any] = {}
    for block in blocks:
        assert 'Path("mymodel")' in block or "modelpath" in block, block
        exec(block.replace('Path("mymodel")', f"Path({str(modelpath)!r})"), namespace)  # ruff:ignore[exec]

    assert namespace["dfspectrum"].height > 0
    # a time range outside the model gave the timestep -1 and an infinite flux on every row
    assert namespace["dfspectrum"]["f_nu"].is_finite().all()
    assert namespace["dflightcurve"].height > 0


# the model folders that the commands of the documentation name, and the test model that stands for each of them
DOCUMENTATION_MODELS: t.Final = {
    "mymodel": "testmodel",
    "modelA": "testmodel",
    "modelB": "testmodel",
    "testmodel": "testmodel",
    "test-classicmode_3d": "test-classicmode_3d",
}


def get_documentation_commands() -> list[tuple[str, str]]:
    """Return (page, command) for each artistools command of a sh block in a Markdown page of the repository.

    The pages are README.md, CONTRIBUTING.md, and the pages of docs. commands.md and api.md stay out, because
    docs/generatepages.py writes them from the code. test_help_examples_run runs the examples of the help text.
    """
    pages = [REPOSITORY / "README.md", REPOSITORY / "CONTRIBUTING.md", *sorted((REPOSITORY / "docs").glob("*.md"))]
    return [
        (page.name, line)
        for page in pages
        if page.is_file() and page.name not in {"commands.md", "api.md"}
        for block in re.findall(r"```sh\n(.*?)```", page.read_text(encoding="utf-8"), re.DOTALL)
        # a long command has a backslash at the end of each line except the last one
        for line in block.replace("\\\n", " ").splitlines()
        if line.startswith("artistools ")
    ]


def test_documentation_commands_parse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each command of a page must parse, thus a page cannot name an argument that a later commit takes away.

    The parser finds a model folder at the end of a command only if the folder exists. Thus each model folder of
    the pages is a link to a test model. A model on a different host needs ssh, thus such a command stays out.
    """
    import shlex

    import artistools.__main__

    commands = get_documentation_commands()
    if not (REPOSITORY / "docs").is_dir():
        pytest.skip("an installed wheel has no documentation pages")

    assert len(commands) > 30
    for name, testmodel in DOCUMENTATION_MODELS.items():
        (tmp_path / name).symlink_to(at.get_path("testdata") / testmodel, target_is_directory=True)
    monkeypatch.chdir(tmp_path)

    parser = artistools.__main__.build_parser()
    for page, command in commands:
        argv = shlex.split(command)[1:]
        if any(at.misc.is_remote_path(word) for word in argv if not word.startswith("-")):
            continue
        try:
            args = parser.parse_args(at.misc.separate_trailing_folders(argv))
        except SystemExit as exc:
            pytest.fail(f"{page}: the parser refused `{command}` with the exit status {exc.code}")
        assert args.subcommand, f"{page}: `{command}` names no command"


def test_each_deprecated_name_gives_its_replacement(package_modules: list[Path]) -> None:
    """The message of a deprecated alias starts with "<old> is deprecated. Use <new>".

    docs/changes.md shows a table of the old names and the new names. docs/generatepages.py reads the new name
    from this form of the message. More text can come after the new name, e.g. ", which returns the same values.".
    """
    import ast

    packagefolder = Path(at.__file__).parent
    # two packages can each have a core.py with a deprecated function of the same name, e.g. get_from_packets
    messages = {
        f"{path.relative_to(packagefolder)}:{node.name}": str(decorator.args[0].value)
        for path in package_modules
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef)
        for decorator in node.decorator_list
        if isinstance(decorator, ast.Call)
        and ast.unparse(decorator.func) == "warnings.deprecated"
        and isinstance(decorator.args[0], ast.Constant)
    }
    assert len(messages) > 10
    assert not {
        name: message
        for name, message in messages.items()
        if not re.fullmatch(rf"{name.rpartition(':')[2]} is deprecated\. Use [\w.]*\w([.,] .*|\.)", message)
    }


def test_reader_prefix_tells_lazy_from_eager(package_modules: list[Path]) -> None:
    """A reader with the prefix scan_ returns a LazyFrame, and a reader with the prefix read_ returns eager data.

    docs/python.md gives this rule to the users. read_spec returned a LazyFrame, and get_spectra returned a dictionary
    of them, thus the name did not tell a user when the reader read the data. The test read only the core modules and
    misc, thus it did not find scan_cell_estimators in writecomparisondata, which returned a DataFrame.
    """
    import ast

    packagefolder = Path(at.__file__).parent
    wrongnames = []
    for module in package_modules:
        for node in ast.parse(module.read_text(encoding="utf-8")).body:
            if not isinstance(node, ast.FunctionDef) or node.returns is None:
                continue
            # a deprecated alias keeps the old name, e.g. read_spec, which returned a LazyFrame
            if any("deprecated" in ast.unparse(decorator) for decorator in node.decorator_list):
                continue
            islazy = "LazyFrame" in ast.unparse(node.returns)
            if (node.name.startswith("read_") and islazy) or (node.name.startswith("scan_") and not islazy):
                wrongnames.append(f"{module.relative_to(packagefolder)}:{node.name}")

    assert not wrongnames


def test_each_deprecated_alias_names_a_function_of_its_module(package_modules: list[Path]) -> None:
    """The message of each deprecated alias names the new function, and that function is in the same module."""
    import ast

    packagefolder = Path(at.__file__).parent
    aliascount = 0
    wrongaliases = []
    for module in package_modules:
        modulename = ".".join(module.relative_to(packagefolder.parent).with_suffix("").parts)
        for node in ast.parse(module.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef) and any(
                "deprecated" in ast.unparse(decorator) for decorator in node.decorator_list
            ):
                aliascount += 1
                alias = getattr(importlib.import_module(modulename), node.name)
                newname = re.search(r"Use (\w+)\.", alias.__deprecated__)
                if newname is None or not callable(getattr(importlib.import_module(modulename), newname[1], None)):
                    wrongaliases.append(f"{modulename}.{node.name}")

    assert aliascount > 0
    assert not wrongaliases


def test_deprecated_alias_gives_the_result_of_the_new_name() -> None:
    """A script that calls an old name gets a DeprecationWarning and the result of the new name."""
    modelpath = at.get_path("testartismodel")
    with pytest.warns(DeprecationWarning, match="Use scan_modeldata"):
        dfmodel, modelmeta = at.get_modeldata(modelpath)  # pyrefly: ignore[deprecated]  # ty:ignore[deprecated]
    dfnew, modelmetanew = at.scan_modeldata(modelpath)
    assert dfmodel.collect().equals(dfnew.collect())
    assert modelmeta == modelmetanew

    # the alias keeps the old order of the parameters, in which dirbin came before the model path
    vspecpolmodel = at.get_path("testdata") / "vspecpolmodel"
    with pytest.warns(DeprecationWarning, match="Use scan_specpol_data"):
        oldorder = at.spectra.get_specpol_data(-1, vspecpolmodel)  # pyrefly: ignore[deprecated]  # ty:ignore[deprecated]
    assert oldorder.keys() == at.spectra.scan_specpol_data(vspecpolmodel).keys()


def test_each_package_command_is_named_plot() -> None:
    """A package that has a plot command gives it as plot, thus a user finds it under one name."""
    for package in (
        at.estimators,
        at.gsinetwork,
        at.lightcurve,
        at.logs,
        at.nltepops,
        at.nonthermal,
        at.packets,
        at.radfield,
        at.spectra,
    ):
        # the main function of a module of the package, and not a different callable with that name
        assert package.plot.__name__ == "main", package.__name__
        assert package.plot.__module__.startswith(f"{package.__name__}."), package.__name__


def test_package_modules_import_no_package_alias(package_modules: list[Path]) -> None:
    """A package module must import each name from the module that defines it.

    An alias of the top-level package hides an import cycle until a different module comes first. Python 3.15
    binds "import artistools.spectra.core as atspectra" to the package, thus only a re-exported name resolves.
    """
    aliasimport = re.compile(r"^\s*import artistools(\.[\w.]+)? as \w+", re.MULTILINE)
    packagedir = Path(at.__file__).parent
    # package_modules leaves out the test modules, because a test can use the alias
    offenders = [
        str(path.relative_to(packagedir))
        for path in package_modules
        if aliasimport.search(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, f"these package modules import a package alias: {offenders}"


def test_codex_finds_the_claude_setup() -> None:
    """Codex reads the skill, the hooks, and the reviewer of Claude Code through links and one small file.

    Codex rejects a key of hooks.json other than description and hooks, e.g. the attribution of Claude Code, and it
    then runs no hook.
    """
    import tomllib

    repo = Path(at.__file__).resolve().parent.parent
    assert (repo / ".agents" / "skills" / "artis-data").resolve() == at.get_path(
        "artistools_dir"
    ) / "data" / "skills" / "artis-data"
    assert (repo / ".codex" / "hooks.json").resolve() == (repo / ".claude" / "settings.json").resolve()
    settings = json.loads((repo / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert set(settings) <= {"description", "hooks"}
    # Codex sets no CLAUDE_PROJECT_DIR, thus each command finds the root of the checkout with git
    prefix = '"${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel)}"/.claude/hooks/'
    commands = {
        event: {hook["command"] for group in groups for hook in group["hooks"]}
        for event, groups in settings["hooks"].items()
    }
    assert all(command.startswith(prefix) for eventcommands in commands.values() for command in eventcommands)
    for event, scripts in {
        "PostToolUse": {"check-python-file.sh", "check-rust-file.sh"},
        "PreToolUse": {"guard-uv-lock.sh"},
        "SessionStart": {"warn-conflict-copies.sh"},
        "Stop": {"verify-tree.sh"},
    }.items():
        assert {prefix + script for script in scripts} <= commands[event]

    agentrole = tomllib.loads((repo / ".codex" / "agents" / "ste-style-reviewer.toml").read_text(encoding="utf-8"))
    agentmd = (repo / ".claude" / "agents" / "ste-style-reviewer.md").read_text(encoding="utf-8")
    descriptionline = next(line for line in agentmd.splitlines() if line.startswith("description: "))
    assert agentrole["description"] == descriptionline.removeprefix("description: ")

    # Codex edits with apply_patch, and the hooks read the files from the text of the patch
    if shutil.which("jq") is None:
        pytest.skip("the hooks need jq")
    hookinput = json.dumps({
        "cwd": "/repo",
        "tool_input": {
            "command": "*** Begin Patch\n*** Update File: a.py\n*** Update File: b.py\n*** Move to: c.py\n"
            "*** Delete File: uv.lock\n"
        },
    })
    # the command is a script of this repository with a fixed input, and no shell
    completed = subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
        [repo / ".claude" / "hooks" / "get-edited-files.sh"],
        input=hookinput,
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.splitlines() == ["/repo/a.py", "/repo/b.py", "/repo/c.py", "/repo/uv.lock"]

    # Codex reads a JSON object from the stdout of a Stop hook, and an empty stdout is not one
    completed = subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
        [repo / ".claude" / "hooks" / "verify-tree.sh"],
        input=json.dumps({"stop_hook_active": True}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(completed.stdout) == {}


def test_hooks_check_the_checkout_of_the_session(tmp_path: Path) -> None:
    """The hooks checked the main checkout during a session in a worktree, thus nothing checked the worktree."""
    gitpath = shutil.which("git")
    if gitpath is None or shutil.which("jq") is None:
        pytest.skip("the hook needs git and jq")
    repo = Path(at.__file__).resolve().parent.parent
    checkout = tmp_path.resolve() / "checkout"
    # Claude Code puts a worktree below the main checkout, thus the path of the checkout is a prefix of its files
    worktree = checkout / ".claude" / "worktrees" / "worktree"
    checkout.mkdir()
    (checkout / "module.py").write_text("x = 1\n", encoding="utf-8")
    # the stand-in for uv makes each check fail fast, and it changes no file
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "uv").write_text('#!/bin/sh\necho "an error in $PWD"\nexit 1\n', encoding="utf-8")
    (bindir / "uv").chmod(0o755)
    # git reads no configuration of the user, e.g. a signature requirement that needs an agent
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "CLAUDE_PROJECT_DIR": str(checkout),
        "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
        "TMPDIR": str(tmp_path),
    }
    # the commands are git and a script of this repository with fixed arguments, and no shell
    for gitargs in (
        ["init", "-q"],
        ["add", "module.py"],
        ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "commit", "-qm", "a"],
        ["update-ref", "refs/remotes/origin/main", "HEAD"],
        ["worktree", "add", "-q", "--detach", str(worktree)],
    ):
        subprocess.run([gitpath, *gitargs], cwd=checkout, check=True, env=env)  # ruff:ignore[subprocess-without-shell-equals-true]

    def run_hook(name: str, cwd: Path, toolinput: dict[str, str], **extraenv: str) -> tuple[int, str]:
        completed = subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
            [repo / ".claude" / "hooks" / name],
            input=json.dumps({"cwd": str(cwd), "session_id": "s", "tool_input": toolinput}),
            capture_output=True,
            text=True,
            env=env | extraenv,
            check=False,
        )
        # Claude Code can ignore exit code 2 if stdout is empty
        assert completed.stdout
        return completed.returncode, completed.stderr

    def run_stop_hook(cwd: Path, **extraenv: str) -> tuple[int, str]:
        return run_hook("verify-tree.sh", cwd, {}, **extraenv)

    # a session that changed no Python file needs no .venv
    assert run_stop_hook(worktree) == (0, "")
    (worktree / "module.py").write_text("x = 2\n", encoding="utf-8")
    returncode, stderr = run_stop_hook(worktree)
    assert returncode == 2
    assert f"{worktree}/.venv does not hold these tools: ruff ty pyrefly" in stderr

    for environment in (tmp_path / "env", checkout / ".venv", worktree / ".venv"):
        toolsdir = environment / "bin"
        toolsdir.mkdir(parents=True)
        for tool in ("ruff", "ty", "pyrefly"):
            (toolsdir / tool).touch(mode=0o755)
        if environment.name == "env":
            # uv can keep the environment outside the checkout
            assert f"an error in {worktree}\n" in run_stop_hook(worktree, UV_PROJECT_ENVIRONMENT=str(environment))[1]
    # a failed tree gets a second check, although no file changed
    for _ in range(2):
        returncode, stderr = run_stop_hook(worktree)
        assert returncode == 2
        assert f"an error in {worktree}\n" in stderr
        assert f"an error in {checkout}\n" not in stderr
    # a cwd outside the repository selects the project folder
    assert f"an error in {checkout}\n" in run_stop_hook(tmp_path)[1]

    # the edited file selects the checkout, also through a symbolic link and with a cwd in a different checkout
    (tmp_path / "link").symlink_to(worktree)
    returncode, stderr = run_hook("check-python-file.sh", checkout, {"file_path": str(tmp_path / "link" / "module.py")})
    assert returncode == 2
    assert f"an error in {worktree}\n" in stderr
    # one patch of Codex can change files in two checkouts
    patchinput = {"command": f"*** Update File: module.py\n*** Update File: {worktree}/module.py\n"}
    returncode, stderr = run_hook("check-python-file.sh", checkout, patchinput)
    assert returncode == 2
    # ruff and pyrefly each check one file in each checkout
    assert stderr.count(f"an error in {checkout}\n") == 2
    assert stderr.count(f"an error in {worktree}\n") == 2
    # the stop then checks both checkouts
    stderr = run_stop_hook(tmp_path)[1]
    assert f"an error in {worktree}\n" in stderr
    assert f"an error in {checkout}\n" in stderr


# the code of each order of import, which checks the names that broke after PySide6 loaded
LAZY_IMPORT_CHECK_CODE: t.Final = """
import importlib.util
import sys
import types

qtfirst = sys.argv[1] == "qtfirst"
hasqt = importlib.util.find_spec("PySide6") is not None
if qtfirst:
    from PySide6 import QtCore
import artistools
if not qtfirst:
    # a search loads no Qt package, thus the imports of artistools stay lazy
    importlib.util.find_spec("PySide6")
    assert sys.get_lazy_imports() == "all"
    if hasqt:
        # the imports of a script are eager, thus PySide6 runs one time and keeps each of its modules
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from PySide6 import QtCore
        from PySide6 import QtWidgets
        import PySide6
        assert PySide6.QtCore is QtCore and PySide6.QtWidgets is QtWidgets
    else:
        # the loader of a Qt package runs this function, and the test calls it in place of that load
        artistools.lazyimports.resolve_lazy_imports()
pending = [
    f"{module.__name__}.{name}"
    for module in list(sys.modules.values())
    if module.__name__.startswith("artistools")
    for name, value in list(vars(module).items())
    if isinstance(value, getattr(types, "LazyImportType", ()))
]
assert not pending, pending
from artistools.misc import print_error
assert callable(print_error)
if hasqt:
    import kiwisolver
    assert isinstance(kiwisolver.__version__, str)
"""


@pytest.mark.skipif(not hasattr(sys, "set_lazy_imports"), reason="only Python 3.15 and later have lazy imports")
@pytest.mark.parametrize("order", ["qtfirst", "artistoolsfirst"])
def test_lazy_imports_survive_the_qt_bindings(order: str) -> None:
    """No lazy import of artistools stays pending when PySide6 loads, in either order of import.

    After PySide6 loads, the attribute of a module gave a pending lazy import as it was, e.g. print_error of artistools
    and the version of kiwisolver. A window then stopped with "'lazy_import' object is not callable". The guard then
    resolved the imports inside the search of PySide6. A lazy import of PySide6 in a script thus ran the package two
    times, and a search alone made the imports eager. The test runs in a new interpreter, because the order of the
    imports decides the result.
    """
    if order == "qtfirst" and importlib.util.find_spec("PySide6") is None:
        pytest.skip("the import of PySide6 before artistools needs PySide6")
    result = subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", LAZY_IMPORT_CHECK_CODE, order], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
