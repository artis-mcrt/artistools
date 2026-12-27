```{include} ../README.md
:end-before: "<!-- The home page of the documentation site shows the text above this line. -->"
```

```{include} ../README.md
:start-after: '<!-- The home page of the documentation site shows the text from this line to the comment "end of the first steps". -->'
:end-before: "<!-- end of the first steps -->"
```

## The pages of this site

The guides give the options of the main commands for each task:

- [Plot spectra](guide-spectra.md);
- [Plot light curves](guide-lightcurves.md);
- [Plot estimators](guide-estimators.md);
- [The windows of `--interactive`](viewers.md);
- [The plotted data as text](plotted-data.md);
- [Reference data](reference-data.md), for a plot with observed spectra and light curves;
- [A model on a different host](remote.md);
- [Use from Python](python.md);
- [Use with an LLM agent](agent.md);
- [Caches and common problems](troubleshooting.md).

The reference pages give the full lists:

- [Commands](commands.md), with the examples and the arguments of each command;
- [Example outputs](examples.md);
- [Python reference](api.md);
- [Data reference](data.md), with the columns and the units of the main readers;
- [The files of a model](quantities.md), with the reader of each file;
- [The format of `model.txt`](model-format.md);
- [Recipes](recipes.md), with Python examples for questions about the behaviour of a model;
- [The physics of ARTIS](physics.md);
- [Terms](glossary.md), e.g. the model path and the direction bins;
- [Environment variables](environment.md);
- [Changes](changes.md), with the release notes and the deprecated names.

[Development](contributing.md) gives the steps to change artistools.

```{include} ../README.md
:start-after: '<!-- The home page of the documentation site shows the text from this line to the comment "end of the citation". -->'
:end-before: "<!-- end of the citation -->"
```

```{toctree}
:hidden:
:caption: Guides

guide-spectra
guide-lightcurves
guide-estimators
viewers
plotted-data
reference-data
remote
python
agent
troubleshooting
```

```{toctree}
:hidden:
:caption: Reference

commands
examples
api
data
quantities
model-format
recipes
physics
glossary
environment
changes
```

```{toctree}
:hidden:
:caption: Project

contributing
```
