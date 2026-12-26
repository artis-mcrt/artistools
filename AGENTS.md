# Instructions for LLM coding agents

Artistools is a toolkit that plots data, analyses data, and converts files for the [ARTIS](https://github.com/artis-mcrt/artis) radiative transfer code. It is a Python package (`artistools/`) and a small Rust extension (`rust/`, imported as `artistools.rustext`).

The package has **no public API**. You can delete code that has no callers. This includes a function parameter that no call passes. A `quiet` flag or a `verbose` flag is never dead code, even when no call passes it, because a user sets it at the point of use. You can rename or refactor a function freely.

A script of a user can call a renamed function, parameter, or module by its old name. You can keep the old name as an
alias, but you must mark the alias as deprecated. The alias then gives a `DeprecationWarning` that names the new name.
For a function, give the alias the decorator `warnings.deprecated`. The type checkers then also report each use. Do
not use a deprecated alias in the code of artistools. A later release can delete the alias.

```python
@warnings.deprecated("get_modeldata is deprecated. Use scan_modeldata.")
def get_modeldata(
    modelpath: Path | str = ".", get_elemabundances: bool = False, printwarningsonly: bool = False
) -> tuple[pl.LazyFrame, dict[t.Any, t.Any]]:
    """Return the result of scan_modeldata, which is the new name of this function."""
    return scan_modeldata(modelpath, get_elemabundances=get_elemabundances, printwarningsonly=printwarningsonly)
```

Two packages outside this repository read artistools:

- `pynonthermal` reads `at.get_elsymbol`, `at.get_ionstring`, and `at.atomic.get_levels`.
- `artisatomic` reads `get_composition_data` as `from artistools.atomic import get_composition_data`. It also
  reads `betaminusdecays.txt` and `alphadecays.txt` in `at.get_path("datadir")`.

Keep these names and their paths, because a release that moves one of them stops the installed package. The test `test_external_packages_find_their_names` holds this list.

A command-line argument always keeps its old spelling. A user writes such an argument in a script and in a note, thus a
new spelling that takes the old one away stops that work. Keep the old spelling of a renamed argument
as an alias, and give it `help=argparse.SUPPRESS`. The help text then gives one spelling, and a script
that holds the old one still runs.

Give a new flag the standard spelling. A short flag has one dash and one letter, e.g. `-t`. A long flag has
two dashes and a name with hyphens, e.g. `--print-data`. `SuggestingArgumentParser.add_standard_flags` also gives this spelling to each older
flag, e.g. `-timedays` and `--print_data`. The help, the usage line, and the errors then show the standard
spelling alone.

## Writing style

Write all English in ASD-STE100 (Simplified Technical English). This applies to comments, docstrings, documentation, commit messages, pull request text, and new log, warning, and error strings.

- Use the active voice. Write "the Makefile writes `version.h`" and not "`version.h` is written by the Makefile".
- Use the simple tenses. Do not use the -ing form as a noun or as an adjective if a simple form is possible.
- Use one term for one thing. Write "cell" and not "grid cell". Write "timestep" and not "time step".
- Write short sentences. Use a maximum of 20 words in an instruction and a maximum of 25 words in descriptive text.
- Give one instruction in one sentence. Write the reason in a different sentence.
- Keep the articles "a", "an", and "the".
- Use a maximum of three words in a noun cluster. Write "the checksums of the output files" and not "output file checksum comparison".
- Write positive statements. Do not use slang, idioms, or jokes. Do not use an abbreviation that the text does not define.
- Use a vertical list for more than three related items or conditions.
- Write a maximum of 6 sentences in a descriptive paragraph.

Use the British spellings that this repository uses, e.g. "normalise", "parallelise", "colour", and "centre". Use an American spelling only when an external interface makes it necessary, e.g. the matplotlib keywords `color=` and `center=`, and the named colour `"gray"`. STE controls the choice of words and the structure of the sentences. It does not control the spelling variant.

These rules do not apply to:

- Identifiers in the code, e.g. the names of variables, functions, and namespaces. Keep the conventions of the file that you change, e.g. `at.misc.normalize_path_list`.
- The names of the columns and the keys in the ARTIS files that artistools reads and writes.
- A log string that a script reads. Do not change such a string.
- Quoted text from an external source, e.g. a compiler message or a title of a publication.
- A technical name or a technical verb, e.g. `sn3d`, `MPI_shared_array`, "packet",
  "opacity", "estimator", and "to sample".

## Setup

```sh
uv sync --all-extras                       # make or update .venv (needs a rust compiler)
cd tests/data && source ./setuptestdata.sh # get the simulation data for most tests
```

Most tests read data that the repository does not contain. Run the setup script above if a test fails because a path below `tests/data/testmodel` does not exist.

The value `required-version` in `[tool.uv]` gives the minimum version of uv. An older uv stops each `uv` command of the repository with an error. Update uv in that case.

## Verify before you commit

Run every check that applies to the files that you changed. Run each check from the repository root.

```sh
uv run -- ruff format
uv run -- ruff check --no-fix     # --no-fix shows the same errors as CI (the config sets fix = true)
uv run -- pyrefly check
uv run -- ty check
uv run -- vulture                               # informational, see below
uv run -- python -m pytest artistools/<area>    # e.g. artistools/spectra
cargo fmt --check                               # in rust/, for a Rust change
cargo clippy --all-features -- -D warnings      # in rust/, for a Rust change
```

The type checkers pyrefly and ty must both give no errors. A change that satisfies one checker must not cause an error in a different checker. The file `.github/workflows/pytest.yml` defines what CI runs. CI also runs the `prek` hooks from `.pre-commit-config.yaml`. The vulture check gives information only. It reports code that possibly has no callers, but some of these reports are incorrect, thus CI does not fail on them.

Run the tests on one interpreter, which is the `.venv` of the repository. Do not run them again on
each version that CI tests. Two versions give a different result very rarely, and CI finds such a
case. A local run of every version costs minutes and finds almost nothing.

Do not report that a check passed if you did not run it. Tell the user which checks you did not run, and give the reason for each one.

## Python and type annotations

- Write code for Python 3.13 or a later version. The syntax must also be correct on the later versions and on the free-threaded builds that CI tests. The file `.github/workflows/pytest.yml` gives the list of versions. Do not add mutable state at module level. Do not use the GIL for thread safety.
- Give a full annotation to every function. The type checkers run in strict mode, and they report an untyped def or an untyped call as an error.
- Do not prefix a function name with an underscore.
- Do not add a class unless it makes the code much simpler or much more robust. Three fields is the minimum for a `NamedTuple` or a dataclass. For two values, use a plain tuple or separate variables.
- A type alias takes the same minimum of three items. Below that, write the type itself: `tuple[float, float]` needs no name. A shorter alias is permitted only when its parts are long and many signatures repeat them, e.g. `type LevelSeries = tuple[str, Sequence[int] | pl.Series, Sequence[float] | npt.NDArray[np.floating] | pl.Series]`.
- Use the modern generics: `list[str]`, `X | None`, and PEP 695 (`def f[T](...)`, `type Alias = ...`). Do not use `typing.List` or `typing.Optional`. Use `Any` only if no more accurate type is possible.
- Pyrefly must infer the parameter types of a lambda from the call site (`implicit-any-lambda`). A lambda accepts no annotations. Thus, if pyrefly cannot infer the types of the key of `sorted`, `min`, or `max`, write an annotated `def`. Use a comprehension in place of `filter(lambda ...)`.
- Put the message of an exception in a variable. Do not use a literal:
  ```python
  msg = f"Unknown path key: {key}"
  raise KeyError(msg)
  ```
- The maximum line length is 120 characters. `ruff format` does not reflow a comment, thus you must keep a comment inside the limit.
- Prefer readable code to a comment. Give each symbol a name that says what it holds, e.g. `isfirstoccurrence`, and delete the comment that the name replaces.
- Give each name one clear meaning. A reader must know what the name holds or does without the code. Do not use a vague word that can have more than one meaning. For example, `get_plain_path` can give a path with no compression extension or a path to a text file. Write `without_compressed_extension`, which is the opposite of `with_compressed_extension` in the same module. Use the words of the names near it.
- A comment must give the reason for the code. Do not repeat what the code does. Write one or two lines. A comment of three lines or more must earn each one, e.g. a measurement that justifies a number. Give the numbers alone and not the full account of the experiment.
- Write a docstring of one line for a simple function. For a more complex function, write a summary of one line, then an empty line, then a longer description. Write the summary as an instruction: "Return the sum" and not "Returns the sum". Use the `"""` quotes and not `'''`.

## Suppress lint and type errors

Correct the initial problem first. Add a suppression only if you cannot correct the problem. Each tool has a different syntax. Always give the name of the applicable rule, because the tools reject a suppression that has no rule name.

| Tool | Syntax |
| --- | --- |
| ruff | `# ruff:ignore[rule-name]`, file-level `# ruff:file-ignore[rule-name]` |
| pyrefly | `# pyrefly: ignore[rule-name]` |
| pyright | `# pyright: ignore[rule-name]` |
| ty | `# ty:ignore[rule-name]` |

The configuration gives each ruff rule by **name** and not by code (`"any-type"` and not `"ANN401"`). Use the name in a suppression. The setting `enableTypeIgnoreComments` is off for pyright, thus a `# type: ignore` comment does not apply to pyright. One line can need more than one comment. For an example, see `get_next_color` in `artistools/plottools.py`.

## Imports and module layout

- Use only absolute imports. A relative import is not permitted.
- Write one import on each line (`force-single-line`). Do not write `from x import a, b`.
- Use the aliases in `[tool.ruff.lint.flake8-import-conventions.extend-aliases]`, e.g. `artistools as at`, `polars as pl`, and `typing as t`. Ruff rejects a different alias.
- A package that has shared functions holds them in `core.py`, e.g. `artistools/lightcurve/core.py`. From a different package, import a name from the package, e.g. `from artistools.inputmodel import scan_modeldata`. Inside the package, import it from the core module, e.g. `from artistools.inputmodel.core import scan_modeldata`, because the package is not complete at that moment.
- For a name that no core module holds, import it from the module that defines it, e.g. `from artistools.plottools import make_colorbar_viewingangles`.
- `artistools/misc` has no `core.py`, because other packages use each of its modules. Outside `misc`, import a `misc` name from the package, e.g. `from artistools.misc import zopen`. `misc/__init__.py` re-exports each name that a different package uses. Inside `misc`, import the name from the module that defines it, e.g. `from artistools.misc.console import print_warning`.
- The `__init__.py` of a package re-exports the core names first and imports its other modules after an `# isort: split` line. A plot module can import a module of a different package that imports from this package, thus a name must exist before that cycle comes back.
- Use `import artistools as at` only in a test or a top-level script. Do not write `import artistools.x.y as z` in a package module, because Python 3.15 binds that alias to the package. A test enforces both rules.
- If two modules need a name from each other, import the name in the function that uses it. First try to move the shared functions to a module that both can import, e.g. `artistools/plottools.py`.
- Import a large or optional dependency in the function that uses it. Examples are pyvista, plotly, imageio, pynonthermal, and argcomplete. The rule `import-outside-top-level` is off for this reason, because the CLI must start quickly.
- flake8-type-checking runs in `strict` mode. Put an import that only the annotations use in an `if t.TYPE_CHECKING:` block after the usual imports. This also decreases the start time. If the code then uses that name at run time, move the import out of the block.
- Pyrefly reports `missing-import` as an error, and ty reports `unresolved-import`. Thus CI fails if you rename a module or make an error in its name. A plain `uv sync` does not install an optional dependency. If the code imports such a dependency with an `import` statement, put it in `ignore-missing-imports` in `[tool.pyrefly]` and in `allowed-unresolved-imports` in `[tool.ty.analysis]`. A dependency that `import_optional` loads needs no entry.
- Re-export a name in the parent `__init__.py` only when a test or a top-level script reads it through the package, e.g. `at.spectra.scan_spectra`. Use the form `from module import name as name`. The ruff rule `unused-import` reports a plain import in an `__init__.py`. Keep the alphabetical order of the other lines. A package module does not need a re-export, because it imports the name from the module that defines it.
- The top level holds only the names that a user types in a script, e.g. `at.scan_modeldata` and `at.scan_estimators`. The test `test_top_level_api_is_the_documented_list` holds that list, and `docs/python.md` gives a table of it. The Python reference of the site shows the docstring of each name in the tables of that page. A different name stays in its package, e.g. `at.misc.addarg_modelpath`.

## Polars

Use polars (`import polars as pl`) for all dataframe code. The package has no pandas dependency. Do not add one.

- There is no `.group_by().filter()`. Do the aggregation first, then apply the filter.
- In an expression, write a column as `pl.col("colname")` and a literal as `pl.lit(...)`.
- A `None` value and a `float("nan")` value are different. `None` shows that the value is not available.
- Use a native expression in place of `.map_elements()`, which is slow and prevents the optimisation of the query. If no expression can do the same operation, always give `return_dtype`.
- Do not read a dataframe one row at a time. Use a vectorised expression, a join, or `dict(zip(df["a"], df["b"], strict=True))`. To put a flat array of cells on a 3D grid, use `arr.reshape((nx, ny, nz), order="F")` with `np.linspace`. Do not write nested loops over `nx`, `ny`, and `nz`.
- Use lazy evaluation. Build a `pl.LazyFrame` pipeline, accept a `pl.LazyFrame` in an internal function, and call `.collect()` one time at the end. Do not call `.collect()` in a loop over cells, timesteps, or ions, because this runs the full query again at each step. Call `.collect()` before the loop, then index the `pl.DataFrame`.
- Give the `on=` argument and the `how=` argument for each join.
- A method returns a new dataframe. There is no in-place operation, thus you must use the value that the method returns.
- In a test, compare two dataframes with `pltest.assert_frame_equal`.

## Physics and units

A test on a small model can pass with an incorrect unit or physical factor. Thus a review must examine each formula.

- Use cgs units. Put a different unit at the end of the name, e.g. `time_days` and `lambda_angstroms`.
- Import each constant and conversion factor from `artistools/constants.py`. Do not write the number as a literal.
- Log each physical assumption that a command applies, and its source.
- Make the method of each number in the console output clear, e.g. the range, the weights, and the integration rule.
  A reader must know how the command got the number, because the number is not useful for science without this.

## Model paths, model folders, and job folders

Use each of these terms with one meaning only:

- A **model** is one ARTIS simulation: its input and all of its output.
- A **run** is one job of ARTIS. A model can have more than one run, e.g. after a restart.
- A **model path** is the path that a user gives. It names a model folder, a file in a model folder (e.g.
  `light_curve.out`), or a remote model as `host:path`. `get_model_folder` returns the model folder of a model path.
- A **model folder** holds the input of one model, e.g. `input.txt`, and its output, e.g. `light_curve.out`.
  `folder_is_artis_model` tests for `input.txt`, and `get_artis_model_folders` returns the model folder of each model
  path.
- A **job folder** is a folder where one run writes its rank files. ARTIS gives this name to the folder. A run on a
  cluster writes into a subfolder of the model folder, e.g. `job_from_ts0010/estimators_0000.out` or the older
  `12411848.slurm/estimators_0000.out`. A local run writes its rank files into the model folder, which is then also a
  job folder. `get_runfolders` and `get_run_subfolders` in `artistools/misc/modelinfo.py` return the job folders.
  These names of functions are older than the term, and they keep "run".

Do not call a model or a model folder a run. For example, give a variable that holds a model folder the name
`modelfolder`, and not `runfolder`.

## Command-line entry points

A module that supplies a subcommand has this structure:

```python
from artistools.misc import parse_cli_args


def addargs(parser: argparse.ArgumentParser) -> None: ...


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Give a description of one line for the CLI help text."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)
```

Add a new subcommand to `subcommandtree` in `artistools/commands.py`. Do not add a new console script. The CLI cannot find a module that has the `addargs` and `main` functions but no entry in `subcommandtree`. Such a module becomes incorrect, because no user and no test calls it. Add the entry or delete the module, but do not add more code to it.

Put the code that reads the data in functions that are separate from the plot code. A test can then call `main(argsraw=[], **kwargs)` for both parts. The `main` function must parse the arguments and then make a small number of calls. No rule limits the number of lines in a function. Let the structure of the code set the length.

A `main` function can already contain the data code, the physics code, and the plot code. Move the part that you change into a new function. Do not add more code to `main`.

Use the shared functions to build a parser, to find a path, to get the times, and to set the axes. Import them from `artistools.misc`, e.g. `from artistools.misc import addarg_modelpath`. The functions for the axes are in `artistools.plottools`. Do not write this code again:

- `addarg_modelpath(parser)` adds a `--modelpath` argument or a positional model path.
- `addarg_positional_items(parser, ...)` adds the positional arguments of a command that names its items on the command line, e.g. the estimator variables of `plotestimators`. `resolve_positional_modelpath(args, dest)` then removes the model path from the end. Such a command adds `--modelpath` with the default of `addarg_modelpath`, which is `None`. A value that is not `None` then shows that the user gave `--modelpath`.
- `normalize_path_list(args.modelpath)` applies the default and returns a `list[Path]`. Do not write `if not args.modelpath: args.modelpath = Path()`.
- `addarg_data_output(parser)` adds `--print-data` and `--write-data` to a plot command. `output_data(args, tables, outputfile)` then prints or writes the plotted data. Give each plot command these two flags. Use `output_data` for each data output of a plot command.
- `get_timestep_times(modelpath, loc="mid")` gives the mid-point times. Do not calculate the mean of the `start` array and the `end` array.
- `set_axis_properties` and `set_axis_labels` set the usual axis and tick properties. In a package module, import them from `artistools.plottools`. In a test or a top-level script, use `at.plottools.*`. The top level re-exports none of the names of this module. Read that module before you write new plot code.

A command that takes only paths as positional arguments reads them first, e.g. `artistools plotlightcurves mymodel`. A command that also names its items reads the model path as the **last** positional argument, e.g. `artistools plotestimators Te TR mymodel`. Only the last argument can name a folder. A folder in an earlier place gives an error. Keep this order for each new command.

Use the conventions of common Linux tools for CLI behaviour. A user then knows the behaviour already. For example, a command
that writes a file that exists asks `(y/n)` before the work starts, as `gzip` does. The flag `-f` or `--force` permits a
destructive action with no prompt, as `rm -f` does. Use `addarg_force` and `confirm_overwrite` from `artistools.misc` for
this behaviour. A plot command is the exception. It replaces its figure and its `--write-data` files with no prompt,
thus it needs no `--force`. Do not keep an old file as a `.bak` copy.

## Viewers of `--interactive`

The commands plotspectra, plotlightcurves, and plotestimators each have a viewer in `artistools/<area>/interactive.py`. A viewer makes the command from its controls, then it parses the command and draws it with the code of the command. Thus the plot always agrees with the command that the window shows.

- Put a new plot feature in the command first, with an option. Then give the viewer a control for that option. Do not give a viewer a feature that the command does not have.
- A viewer calls the functions of its command in this sequence: `resolve_plot_args`, `make_plot_figure`, and `draw_plot`. Do not copy their code into the viewer. plotestimators has no `make_plot_figure`, because the data sets the number of its subplots. Thus its `draw_plot` takes an empty figure and calls `resolve_plot_args` itself.
- Put the code that two viewers need in the package `artistools/viewertools/`. Use it in each viewer that has the feature. Before you write a control, search that package for one that exists. An import in an `if t.TYPE_CHECKING:` block does not run, thus it can name each module. Each other import names only a module above it in this list:
  1. `core.py` makes, parses, and changes the command tokens;
  2. `application.py` starts the Qt application, and it opens and remembers the windows;
  3. `widgets.py` makes the widgets, e.g. the sections, the option table, and the status bar;
  4. `sections.py` makes the sections of the viewing direction, the axes, and the time;
  5. `series.py` makes the list of the series and the popup of the line properties;
  6. `menus.py` makes the menus and the actions of the figure;
  7. `window.py` builds the window and draws the plot in a worker thread.
- Examples of the shared code:
  - `add_window_actions` gives the menus, the copy actions, and the save action;
  - `add_series_list` gives the list of the models and the reference files;
  - `add_direction_section` gives the section of the viewing direction;
  - `add_y_limits_row` and `add_y_axis_actions` give the controls of the y range and the y scale;
  - `edit_series_properties` gives the popup of the line properties of a series, e.g. the label and the colour;
  - `reload_models` reads the models again.
- Use the same heading for the same section in each viewer. plotlightcurves uses "Horizontal axis: Time [d]" for its x section, because its x axis is always the time. plotspectra gives the quantity and the unit of its x axis in the same form, e.g. "Horizontal axis: Rest-frame wavelength [Å]". The headings are:
  - "Data sources", which comes first and holds the list of the models and the reference files;
  - "Time";
  - "Horizontal axis";
  - "Vertical axis";
  - "Viewing direction";
  - "Appearance";
  - "Figure";
  - "Other options".
- Give a label or a check box the text of its flag, e.g. `--logscalex`. `FLAG_LABELS` gives the readable text that the window shows. When you add a label that shows a new flag, add the flag to `FLAG_LABELS`.
- Give each control the help text of its option as its tooltip. `get_helptexts(parser)` gives these texts.
- Test a viewer without Qt. Make an instance of its viewer class with a `FigureCanvasAgg`. Then call `draw_values` and `apply_values` from `artistools/viewertools/window.py`. Add each new viewer to `VIEWER_CASES` in `artistools/viewertools/test_viewertools.py`. The tests there check the rules of all the viewers.
- To check a change of a window without a display, do these steps:
  1. Call `QSettings.setDefaultFormat` and `QSettings.setPath`. Then the check writes no settings of the user.
  2. Set `QT_QPA_PLATFORM=offscreen` and `ARTISTOOLS_VIEWER_IN_BUNDLE=1`.
  3. Call `open_window`.
  4. Save an image with `window.grab()`.

## Tests

- Put a test in the same directory as the code that it tests: `artistools/<area>/test_<area>.py`. Give each test function a `test_` prefix. pytest collects only a function whose name starts with `test`.
- Put a helper that two or more test modules use in the root `conftest.py` as a fixture. Examples are `read_data_file` and `write_trajectory_archive`. The root `conftest.py` is outside the wheel, thus the helpers stay out of the installed package.
- Do not import a name from a different test module. Such an import also runs the module-level code of that module.
- Find the data with `at.get_path("testdata")` or `at.get_path("testoutput")`. As an alternative, use the pytest `tmp_path` fixture. Do not write a file outside the test output directory of the repository.
- Compare a number with `np.isclose` or an `rtol` value. Do not compare two floats for exact equality. A physics result changes by a small quantity on a different platform or with a different version of a library.
- You can test a plot without an image. Patch the axes method and examine the arguments of the call:
  ```python
  @mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
  def test_something(mockplot: mock.MagicMock) -> None: ...
  ```
- Add `@pytest.mark.benchmark` to a slow test that is representative. As an alternative, give the test a `benchmark: BenchmarkFixture` argument. CodSpeed then monitors that test.
- Write a regression test for each bug that you correct. If you change a numerical result deliberately, change the expected value in the same commit. Give the reason in the commit message.

## Performance and data access

- The code puts `@lru_cache` on a pure function that reads data for a given path or a given set of arguments. Each argument must be hashable. Do not change the object that a cached function returns. Make a copy first. For an example, see `artistools/misc/dirbins.py`.
- Write the cache of a parsed text file as parquet with `write_parquet_atomic` from `artistools.misc`. This function writes a temporary file, then changes its name. Thus a run that stops early cannot leave a corrupt cache.
- Use `parallel_map` from `artistools.misc`. Do not make a multiprocessing pool directly. This function selects threads or processes, because the GIL can be on or off.
- Read a compressed ARTIS output file with `at.zopen` for text, or give polars a source with `polars_source` from `artistools.misc`. `polars_source` takes the path of a file that exists, e.g. the path that `at.firstexisting` returns. Use `polars_source_open(with_compressed_sibling(name))` from `artistools.misc` when the caller gives a name that can need a compressed sibling. Do not write your own code for the `.gz`, `.xz`, and `.zst` formats. A reader that is faster is permitted: give the measurements in the commit message.
- Do not add rows to a dataframe in a loop. A repeated `pl.concat` call has a cost of O(n²) for n steps. Collect the parts in a list, then concatenate them one time after the loop.
- Before you write a join or a reshape (`pivot`, `unpivot`, or `explode`), calculate the result size for a large model. A join on a key that repeats on both sides multiplies the rows. For example, a kilonova model on a 50³ grid has 125 000 cells, 2500 nuclides, and 500 000 pairs of particle and cell in `gridcontributions.txt`. Commit 3cc0d9fb joined these pairs with a dataframe in long format, which had approximately 800 nuclides for each particle. That join made approximately 400 million rows, thus `makeartismodelfromparticlegridmap` used more than 16 GB of memory until the operating system stopped it. The streaming engine did not prevent this, because the `group_by` after the join held one group for each pair of cell and nuclide.
- If a dataframe in long format has too many rows, use the wide format, e.g. one column for each nuclide. If a join of all the columns is still too large, join one batch of columns in each query. A loop that calls `.collect()` for each batch is then permitted, because each query reads only dataframes in memory. For an example, see `get_dfnucabundances` in `artistools/inputmodel/rprocess_from_trajectory.py`.
- The tests use small models, thus they do not find a problem with the time or the memory on a large model. After you rewrite a query that joins or reshapes dataframes, run the command on a large model. If you do not know the path of a large model, ask the user. Measure the time and the maximum memory, e.g. with `/usr/bin/time -l` on macOS or `/usr/bin/time -v` on Linux. Measure the same values for the code before your change. Give both sets of values in the commit message.
- Use the lazy scanner that reads all the cells and timesteps of a model, e.g. `at.scan_estimators`. The eager reader `at.estimators.read_estimators` makes a Python dict for each row, thus it is very slow for many cells and timesteps. Do not call an eager reader in a loop over the cells.
- A reader with the decorator `on_model_host` runs on the host of a remote model. A clone can then start the release on that host. Increase `SERVER_PROTOCOL` in `artistools/misc/remote.py` when such a reader changes its arguments or its result. Examples are a new column, and a new option that the reader reads from `args`. Also increase it when the format of a message changes. A test finds a change of a signature, of a type that a signature names, and of the code of a message. It does not find the other changes.

## Documentation

The site at artistools.readthedocs.io comes from `README.md` and the folder `docs`. `CONTRIBUTING.md` gives the commands that build it.

- Change the text of a command, an argument, or a function in the code. `docs/generatepages.py` writes these pages at each build:
  - the page of each command, from `subcommandtree` and the help text;
  - the Python reference, from the docstring of each name in the tables of `docs/python.md`;
  - the tables of the direction bins and of the deprecated names.
- To show the output of a command in a page, give the command in a `sh` block. Put the figure or the `literalinclude` of `docs/examples` directly below it. `docs/make_examples.py` then runs the command in `tests/data` and writes that file. Do not commit a file of `docs/examples`.
- Use a model folder of `tests/data` in a command with an output, e.g. `testmodel`. Use `mymodel` in a command with no output. The test `test_documentation_commands_parse` parses each command of the pages.
- A new plot option needs a line in the guide of its command, e.g. `docs/guide-spectra.md`. A new term needs an entry in `docs/glossary.md`, and a new environment variable needs a row in `docs/environment.md`.
- The home page of the site shows the parts of the README between the HTML comments. Keep these comments. Keep the README short. Put the details in a page of `docs`.
- The pages `data.md`, `quantities.md`, `recipes.md`, and `physics.md` show the files of the skill `artis-data`. Change the text in the folder of the skill.

## Repository rules

- The file `pyproject.toml` holds all the tool configuration. Do not add a configuration file for one tool. Do not add an inline setting that repeats a value from `pyproject.toml`.
- Claude Code and Codex use one set of agent files in `.claude`: the hooks, the skill link, and the reviewer. `.codex/hooks.json` is a link to `.claude/settings.json`, and `.codex/agents/ste-style-reviewer.toml` points to the reviewer. Change the hooks and the reviewer in `.claude` only. Keep `.claude/settings.json` to the keys `hooks` and `description`, because Codex rejects a different key and then runs no hook. A hook reads the edited files with `.claude/hooks/get-edited-files.sh`, because Codex gives the text of a patch and not a file path. Codex runs the project hooks only after the user trusts them.
- The skill is in `artistools/data/skills/artis-data`, because the wheel contains it. `.claude/skills/artis-data` and `.agents/skills/artis-data` are links to that folder. Change the skill in that folder only.
- Run each GitHub Actions job on an arm64 runner, e.g. `ubuntu-26.04-arm`. An arm64 runner costs less and is faster than an x86 runner. Use an x86 runner only for a job that needs one, e.g. the x86_64 wheel or a container image that exists for x86_64 alone. Give the reason in a comment beside `runs-on`.
- Add a dependency only if it is necessary. Put a run-time dependency in `[project.dependencies]`. Put a large optional dependency in `[project.optional-dependencies].extras`. Put a tool in `[dependency-groups].dev`. Then run `uv lock` and commit `uv.lock`.
- Do not commit a plot file. The PNG files in `images` are the only exception, because the README shows them.
- Do not commit a file larger than 1 MB, because the pre-commit hook rejects it. Simulation output below that limit is permitted, e.g. the small test models in `tests/data`.
- Before you rename or delete a name, search the full repository for it. Examine `artistools/commands.py`, the re-exports in each `__init__.py`, and the tests. Change all the occurrences in one commit.
- Delete the old code when you replace it or make it inactive. Do not keep it as a comment, because git holds the old version. The ruff rule `commented-out-code` is off and it has no fix, thus no tool finds such code for you. A comment block that is documentation is different: an example that shows the permitted values of a setting, or a published benchmark configuration that a user can run again. Keep such an example, but delete code that a new version replaced. If you are not sure which type a block is, keep it and ask the user.
