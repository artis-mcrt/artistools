# Example outputs

This page shows the output of some common commands. Each command runs in the folder `tests/data` of the repository,
which holds the test models. The script `tests/data/setuptestdata.sh` gets these models:

- `testmodel` is a 1D model with one cell. It covers 250 to 350 days.
- `test-classicmode_3d` is a 3D model. It covers 3 to 8 days.

The [commands page](commands.md) gives the arguments of each command.

## Plots

These examples come from the help text. A path of `.` reads the model in the working folder.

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
