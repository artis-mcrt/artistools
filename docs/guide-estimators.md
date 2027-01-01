# Plot estimators

`artistools plotestimators` plots the quantities of the cells of a model, e.g. the temperatures, the densities, and
the ion populations. The short name is `at estimators`. This guide gives the options for each task. The
[page of the command](commands/plotestimators.md) gives all the arguments.

The examples with a figure use the 3D test model `test-classicmode_3d` of the repository, which covers 3 to 8 days
(see [Example outputs](examples.md)). The other examples use the model folder `mymodel`.

## Find a variable

The variables of a model depend on the version and the options of ARTIS.

- `artistools plotestimators --listvariables mymodel` gives each estimator variable of the model with its unit.
- `artistools plotestimators 'electron temperature' --listvariables mymodel` searches the names and the descriptions.
- [The files of a model](quantities.md) gives the families of the columns, e.g. `heating_` and `cooling_`.

## A profile against the velocity

Give the variables first and the model path last. The positional variables share one subplot:

```sh
artistools plotestimators Te TR -t 6 test-classicmode_3d
```

![The electron temperature and the radiation temperature of the 3D test model against the velocity](examples/guide_estimators_profile.png)

The horizontal axis is the radial velocity of the cells. A 3D model has many cells at each velocity. The command puts
the cells into velocity bins. The line is the mean of each bin, and the shaded area goes from the minimum to the
maximum of the bin.

The weight of a cell in the mean is its volume times the duration of the timestep. For a quantity for each unit of
mass, e.g. a mass fraction, the weight also has a factor of the density. For an ion fraction, the weight also has a
factor of the number density of the element. For a rate for each ion, this factor is the number density of the ion.
The command prints the weight of each series.

- `-t 6` gives the time in days, and `--timestep 21` gives the timestep. A range, e.g. `-t 5-6`, gives the mean over
  the timesteps.
- `--xbins 10` sets the number of bins, and `--xbins 0` plots the cells alone with no mean line.
- `--markers` plots a marker for each cell in place of the shaded area.
- `--xmin`, `--xmax`, and `--logscalex` set the horizontal axis.
- `-x` selects the variable of the horizontal axis, e.g. `velocity`, `time`, or `timestep`.

## More than one subplot

Each `--plot` adds a subplot below the first one. An ion gives its population:

```sh
artistools plotestimators Te TR --plot nne --plot 'Fe II' 'Fe III' -t 6 test-classicmode_3d
```

![Three subplots: the temperatures, the electron density, and the populations of Fe II and Fe III](examples/guide_estimators_subplots.png)

- Put an ion in quotes, because its name holds a space.
- A directive of the form `key=value` sets the vertical axis of a subplot, e.g. `--plot rho yscale=log ymin=1e-17`.
- `ionpoptype=elpop` gives each ion population as a fraction of its element, e.g.
  `--plot 'Fe II' 'Fe III' ionpoptype=elpop`. The other values are:
  - `absolute`;
  - `totalpop`;
  - `radialdensity`;
  - `cylradialdensity`;
  - `cumulative`.
- A type of series comes before the names that it covers, e.g. `--plot averageionisation Fe Co`. The types are:
  - `averageexcitation`;
  - `averageionisation`;
  - `initabundances`;
  - `initmasses`;
  - `levelpopulation`;
  - `populations`.
- An estimator of an ion takes the ions after it, e.g. `--plot cooling_coll 'Fe II'` or `--plot gamma_NT 'Fe II'`.
- The style of a series comes after `@`, e.g. `'Fe II@color=C3,linestyle=dashed'`.

## An expression

An item that starts with `=` is an expression of the columns in polars SQL. Put the full item in quotes:

```sh
artistools plotestimators '=heating_coll - cooling_coll' -t 6 mymodel
```

The command calculates the expression for each cell and timestep, before the mean of a bin. Python text with `pl` as
the polars module also gives a series, e.g. `'pl.col("heating_coll") - pl.col("cooling_coll")'`.

## The time evolution of a cell

`--modelgridindex` selects one cell, and `-x time` puts the time on the horizontal axis:

```sh
artistools plotestimators Te TR -x time --modelgridindex 500 test-classicmode_3d
```

![The temperatures of cell 500 of the 3D test model against time](examples/guide_estimators_time.png)

`artistools values Te nne -t 6 --modelgridindex 500 mymodel` prints the values of a cell with no plot and no average.

## An image of a 2D or 3D model

These options show each variable as a colour image and not as a line:

- `--dim 2` gives an image at each cylindrical radius and each z. A 3D model gives the average around the z axis.
- `--slice xy` gives a plane of a 3D model through the origin. `--slice z=-0.2c` gives the plane at a velocity.
- `--projection z` gives the mean along one axis of a 3D model.

```sh
artistools plotestimators Te -t 6 --slice xy test-classicmode_3d
```

![The electron temperature of the 3D test model in the plane z = 0](examples/guide_estimators_slice.png)

## The cells of one direction

A profile of a 3D model can take only the cells in one range of directions:

- `--dirbin 90 --average-over-phi-angle` selects the cells whose centre is in the cos θ range of direction bin 90,
  which is the pole at +z (see [Terms](glossary.md#direction-bins)).
- `--costhetamin 0.8` and `--costhetamax` give a range of cos θ directly.
- `--readonlymgi cone --axis +z --coneangle 30` reads only the cells in a cone around an axis, and
  `--readonlymgi alongaxis` reads only the cells along an axis.

```sh
artistools plotestimators Te -t 6 --dirbin 90 --average-over-phi-angle mymodel
```

## The data and the figure file

- `--print-data` prints the plotted data as tables, and the last table gives the statistics of each series.
  `--write-data` writes the tables to files beside the figure (see [The plotted data as text](plotted-data.md)).
- `-o te.png` sets the name of the figure file, and `--format png` sets the format for the default name.
- `--multiplot` makes one snapshot for each timestep of the time range, and `--makegif` makes an animation.
- `--show` shows the figure in a window, and `--open` opens the saved file.
- `--interactive` opens the viewer, which is a window with controls for the options (see
  [The windows of `--interactive`](viewers.md)).

In Python, `at.scan_estimators(modelpath)` gives the same data as a polars LazyFrame, with one row for each timestep
and cell. The [data reference](data.md) gives its columns.
