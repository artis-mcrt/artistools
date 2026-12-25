# Example outputs

This page shows the output of some common commands. Each command runs in the folder `tests/data` of the repository,
which holds the test models. The script `tests/data/setuptestdata.sh` gets these models:

- `testmodel` is a 1D model with one cell. It covers 250 to 350 days.
- `test-classicmode_3d` is a 3D model. It covers 3 to 8 days.

The [Python examples](data.md) use the 3D model.

Each build of this site runs the script `docs/make_examples.py`. The script runs each command that has an output
directly below it, and it writes that output. Thus each output is the output of the command above it. The [commands page](commands.md) gives the
arguments of each command.

## Plots

This section shows each example of a plot command that can run on the test models. The examples are the examples of
the help text, in which a path of `.` reads the model in the working folder. The examples of some commands need data
that the test models do not have, thus this section does not show these commands. It also does not show
`plotlogfiles`, which writes a PDF file with one page for each timestep.

```{include} generated/gallery.md
```

## Text

### Summary of a model

```sh
artistools describe testmodel
```

```{literalinclude} examples/describe.txt
:language: text
```

### Differences between two models

```sh
artistools describe modelA modelB
```

The table has one row for each setting that differs, and one column for each model. The settings are:

- the dimensions, the cells, the start time, and the maximum velocity of `model.txt`;
- the number of timesteps, their time range, and the start of each timestep;
- the parameters of `input.txt` that change the result;
- the ion stages of each element;
- the ARTIS version and the git branch of the runs;
- each option of `artisoptions.h`.

A value is `unknown` if the files of the model do not give it. `--output-format json` or `--output-format csv` gives the
table to a script.

### Timesteps

This output shows only the first lines of the table.

```sh
artistools timesteps testmodel
```

```{literalinclude} examples/timesteps.txt
:language: text
:lines: 1-12
```

### Search for a variable

This command searches the names and the descriptions of the estimator variables of the model. The field for a new series
in the viewer of `artistools plotestimators --interactive` uses the same search.

```sh
artistools plotestimators 'electron temperature' --listvariables testmodel
```

```{literalinclude} examples/search_variables.txt
:language: text
```

The search finds `Te`. `artistools values` prints the value of each cell at 300 days, with no average:

```sh
artistools values Te testmodel -t 300
```

```{literalinclude} examples/values.txt
:language: text
```

`artistools plotestimators` plots a profile of the variable against the velocity:

```sh
artistools plotestimators Te testmodel -t 300
```

![The electron temperature of the test model against the velocity at 300 days](examples/plotestimators_te.png)

### Plotted data as text

The option `--print-data` of a plot command prints the plotted data as tables. In this example, the last table gives
the statistics of each series.

```sh
artistools plotestimators Te testmodel -t 300 --print-data
```

```{literalinclude} examples/plotestimators_print_data.txt
:language: text
```
