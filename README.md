# artistools

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.6418832.svg)](https://doi.org/10.5281/zenodo.6418832)
[![PyPI - Version](https://img.shields.io/pypi/v/artistools)](https://pypi.org/project/artistools)
[![License](https://img.shields.io/github/license/artis-mcrt/artistools)](https://github.com/artis-mcrt/artistools/blob/main/LICENSE.txt)

[![Supported Python versions](https://img.shields.io/pypi/pyversions/artistools)](https://pypi.org/project/artistools/)
[![Installation and pytest](https://github.com/artis-mcrt/artistools/actions/workflows/pytest.yml/badge.svg)](https://github.com/artis-mcrt/artistools/actions/workflows/pytest.yml)

Artistools is a collection of tools that plot data, analyse data, and convert files for the [ARTIS](https://github.com/artis-mcrt/artis) radiative transfer code.

<!-- The home page of the documentation site shows the text above this line. -->

The documentation is at [artistools.readthedocs.io](https://artistools.readthedocs.io/en/latest/). The links of this file go to the pages for the main branch. For the latest release, read [the stable version](https://artistools.readthedocs.io/en/stable/). The main pages are:

- the guides of [plotspectra](https://artistools.readthedocs.io/en/latest/guide-spectra.html), [plotlightcurves](https://artistools.readthedocs.io/en/latest/guide-lightcurves.html), and
  [plotestimators](https://artistools.readthedocs.io/en/latest/guide-estimators.html);
- [the windows of `--interactive`](https://artistools.readthedocs.io/en/latest/viewers.html);
- [each command](https://artistools.readthedocs.io/en/latest/commands.html), with its examples and its arguments;
- [the example outputs](https://artistools.readthedocs.io/en/latest/examples.html);
- [the use from Python](https://artistools.readthedocs.io/en/latest/python.html), with [the functions](https://artistools.readthedocs.io/en/latest/api.html) and
  [the columns and the units of the data](https://artistools.readthedocs.io/en/latest/data.html);
- [the terms](https://artistools.readthedocs.io/en/latest/glossary.html), e.g. the model path and the direction bins;
- [how to plot observed spectra and light curves](https://artistools.readthedocs.io/en/latest/reference-data.html);
- [the caches and the common problems](https://artistools.readthedocs.io/en/latest/troubleshooting.html).

<!-- The home page of the documentation site shows the text from this line to the comment "end of the first steps". -->

## Installation
artistools requires Python 3.13 or a later version. A free-threaded Python requires version 3.15 or later, e.g. Python 3.15t.

Use one of these ways to get the artistools command:

- `uvx artistools` runs it with no installation. It needs [uv](https://docs.astral.sh/uv/getting-started/installation/).
- `uv tool install artistools` installs it for your user.
- `pip install artistools` installs it into the active Python environment.

Some features need the optional packages of `artistools[extras]`:

- the windows of `--interactive` need PySide6;
- `plotviewingangles` needs plotly, and an image file also needs kaleido, which `artistools[extras]` does not hold;
- `spencerfano` needs pynonthermal;
- the 3D view of `plotinitialcomposition` needs pyvista.

To install them, run `uv tool install 'artistools[extras]'` or `pip install 'artistools[extras]'`. Keep the quotes. Without them, zsh reads the square brackets as a pattern.

A free-threaded Python cannot install `artistools[extras]`, because PySide6 has no wheels for it. On such a Python, install each other package that you need, e.g. `pip install plotly`. The windows of `--interactive` then do not work.

To enable tab completion, run `artistools completions`. The command detects your shell and gives the steps for it.

## Get started

These steps use a model folder `mymodel`, which holds `input.txt` and the output files of ARTIS:

1. `artistools describe mymodel` gives a summary of the model:
   - the cells;
   - the timesteps;
   - the output files;
   - the ions;
   - the direction bins.

   `artistools describe modelA modelB` gives the settings that differ between two models.
2. `artistools check mymodel` tests the output files, e.g. for a run that stopped early.
3. `artistools plotspectra -t 300 mymodel` writes the spectrum at 300 days to the file `plotspectra_<timemin>d-<timemax>d.pdf` in the working folder. The command replaces an existing file of that name with no prompt. `-o` gives a different file name.
4. Give `--show` to show the figure in a window.
5. Give `--interactive` to change the options of the plot in a window. In that window, **Save Figure with Command…** in the File menu also writes a text file beside the figure, e.g. `spectrum.command.txt` for `spectrum.pdf`. The file gives the artistools version, the working folder, and the command that saved the figure. The folder and the command each have a line of their own, thus you can copy each one.
6. Give `--print-data` to print the plotted data as a table, or `--write-data` to write it to a file.
7. Give `--explain` to see what the arguments select, e.g. the timesteps of a time range. The command then stops and reads no data.

<!-- end of the first steps -->

## Usage
Run `artistools` to get the list of the subcommands. Run `artistools --version` to get the installed version. The command `at` is a short name for `artistools`. Some common commands are:

- `artistools plotspectra` (short name: `at spec`);
- `artistools plotlightcurves` (short name: `at lc`);
- `artistools plotestimators` (short name: `at estimators`);
- `artistools plotnltepops`;
- `artistools describe`, which gives a summary of a model or the settings that differ between two models;
- `artistools inputmodel describe`, which gives a summary of an input model.

Give `-h` to a command for a summary of its arguments, or `--help` for the full help and the examples. Set `ARTISTOOLS_TRACEBACK=1` to get the full traceback of an error. Run a command in a model folder, or give the path of the model folder. A command that reads a model takes the model path with `--modelpath`, e.g. `artistools timesteps --modelpath mymodel`. Most of these commands also take the model path as the last positional argument, e.g. `artistools plotspectra -t 300 mymodel`.

The documentation gives more information on these subjects:

- [The plotted data as text](https://artistools.readthedocs.io/en/latest/plotted-data.html) gives the formats and the tables of `--print-data` and `--write-data`.
- [A model on a different host](https://artistools.readthedocs.io/en/latest/remote.html) gives the commands that accept a model path of the form `host:path`, e.g. `artistools plotspectra -t 300 vae26:~/scratch/mymodel`. artistools then reads the model on that host through ssh.
- [Environment variables](https://artistools.readthedocs.io/en/latest/environment.html) gives each variable that artistools reads.
- [Changes](https://artistools.readthedocs.io/en/latest/changes.html) gives the release notes and the names that a release replaced.

## Use from Python

artistools is mainly a set of commands, but a script or a notebook can call the same functions. `import artistools as at` gives a small set of names at the top level, e.g. `at.scan_modeldata` and `at.scan_estimators`. Each package holds the other names, e.g. `at.spectra.scan_spectra`.

`uv tool install artistools` puts artistools in an environment of its own, thus the Python of a different environment cannot import it. `artistools python` prints the path of the Python of that environment. Run a script with that Python, e.g. `"$(artistools python)" myscript.py`. As an alternative, install artistools with pip into the environment of the script.

[Use from Python](https://artistools.readthedocs.io/en/latest/python.html) gives an example script and the main functions. The [Python reference](https://artistools.readthedocs.io/en/latest/api.html) gives the arguments of each function, and the [data reference](https://artistools.readthedocs.io/en/latest/data.html) gives the columns and the units of the data.

## Use with an LLM agent

<!-- The page "Use with an LLM agent" of the documentation site shows the text from this line to the comment "end of the agent section". -->

artistools contains a skill for a large language model (LLM) agent, e.g. Claude Code. The skill tells the agent how to use artistools to answer a question about a model. An example is "What is the range of Te at 10 days?". This command installs the skill for Claude Code:

```sh
artistools installskill
```

The command makes a link in `~/.claude/skills` to the skill in the installed package. Thus an update of artistools also updates the skill. If the environment variable `CLAUDE_CONFIG_DIR` has a value, the command uses `$CLAUDE_CONFIG_DIR/skills`. If artistools runs from the uv cache, e.g. with `uvx`, the command stops and makes no link, because uv can delete its cache. In that case, install artistools with `uv tool install artistools`, or give `--copy`.

For Codex, Cursor, or OpenCode, give `--layout agents`. The command then makes the link in `~/.agents/skills`. For a different agent, give its skills folder with `--skillsdir`.

Start a new session of the agent after the installation. Then ask a question about a model. In Claude Code, you can also type `/artis-data`. In Codex, you can also type `$artis-data`.

<!-- end of the agent section -->

## Example output

These figures show three types of plot. The [examples page](https://artistools.readthedocs.io/en/latest/examples.html) gives the output of each plot command that can run on the test models, with the command of each figure.

The emission of each ion in a spectrum, from `artistools plotspectra --showemission`:

![Emission plot](https://github.com/artis-mcrt/artistools/raw/main/images/fig-emission.png)

The departure coefficients of the levels of Ni II, from `artistools plotnltepops --departuremode`. The triangles show an NLTE calculation with the atomic data of CHIANTI, which artistools does not contain:

![NLTE plot](https://github.com/artis-mcrt/artistools/raw/main/images/fig-nlte-Ni.png)

The initial composition, the temperatures, and the ion fractions against the velocity, from `artistools plotestimators`:

![Estimator plot](https://github.com/artis-mcrt/artistools/raw/main/images/fig-estimators.png)

<!-- The home page of the documentation site shows the text from this line to the comment "end of the citation". -->

## Citing artistools

If you use artistools for a paper or a presentation, please cite it with the DOI [10.5281/zenodo.6418832](https://doi.org/10.5281/zenodo.6418832). This DOI names all the versions of artistools, and it always resolves to the latest version. `CITATION.cff` gives the authors.

To get the BibTeX entry, use one of these ways:

- On the [GitHub page of artistools](https://github.com/artis-mcrt/artistools), click "Cite this repository" in the "About" section. GitHub makes the BibTeX entry from `CITATION.cff`.
- Run this command. doi.org then gives the BibTeX entry of the DOI.

```sh
curl -LH "Accept: application/x-bibtex" https://doi.org/10.5281/zenodo.6418832
```

<!-- end of the citation -->

## Development

[CONTRIBUTING.md](https://github.com/artis-mcrt/artistools/blob/main/CONTRIBUTING.md) gives these instructions:

- how to make an editable installation in a clone of the repository;
- the checks to run before a commit;
- how to build the documentation.

## License
artistools has the MIT license. [LICENSE.txt](https://github.com/artis-mcrt/artistools/blob/main/LICENSE.txt) gives the full text.

[https://github.com/artis-mcrt/artistools](https://github.com/artis-mcrt/artistools)
