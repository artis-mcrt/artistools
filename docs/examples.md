# Example outputs

This page shows the output of some common commands. Each command runs in the model folder `tests/data/testmodel`. This
folder holds a 1D model with one cell. The model covers 250 to 350 days. The [Python examples](data.md) use a different
test model.

Each build of this site runs the script `docs/make_examples.py`, which makes these outputs. The
[commands page](commands.md) gives the arguments of each command.

## Plots

### Spectrum

The spectrum at 300 days:

```sh
artistools plotspectra . -t 300
```

![The spectrum of the test model at 300 days](examples/plotspectra.png)

### Light curve

The bolometric light curve:

```sh
artistools plotlightcurves .
```

![The light curve of the test model](examples/plotlightcurves.png)

### Estimators

The electron temperature and the radiation temperature at 300 days. The lines are flat because the test model has one
cell.

```sh
artistools plotestimators Te TR . -t 300
```

![The temperatures of the test model at 300 days](examples/plotestimators.png)

### Non-LTE populations

Non-LTE means not in local thermodynamic equilibrium (LTE). The populations of the levels in one cell at 300 days:

```sh
artistools plotnltepops --modelpath . -t 300 --modelgridindex 0
```

![The level populations of the test model at 300 days](examples/plotnltepops.png)

## Text

### Summary of a model

```sh
artistools describe .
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
artistools timesteps .
```

```{literalinclude} examples/timesteps.txt
:language: text
:lines: 1-12
```

### Search for a variable

This command searches the names and the descriptions of the estimator variables of the model. The field for a new series
in the viewer of `artistools plotestimators --interactive` uses the same search.

```sh
artistools plotestimators 'electron temperature' --listvariables .
```

```{literalinclude} examples/search_variables.txt
:language: text
```

The search finds `Te`. `artistools values` prints the value of each cell at 300 days, with no average:

```sh
artistools values Te . -t 300
```

```{literalinclude} examples/values.txt
:language: text
```

`artistools plotestimators` plots a profile of the variable against the velocity:

```sh
artistools plotestimators Te . -t 300
```

### Plotted data as text

The option `--print-data` of a plot command prints the plotted data as tables. In this example, the last table gives
the statistics of each series.

```sh
artistools plotestimators Te . -t 300 --print-data
```

```{literalinclude} examples/plotestimators_print_data.txt
:language: text
```
