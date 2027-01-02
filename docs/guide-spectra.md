# Plot spectra

`artistools plotspectra` plots the spectrum of one or more models. The spectrum is for one time or for a range of
times. The short name is `at spec`. This guide gives the options for each task. The [page of the command](commands/plotspectra.md) gives all
the arguments.

The examples with a figure use the test models of the repository (see [Example outputs](examples.md)). `testmodel`
covers 250 to 350 days, and `test-classicmode_3d` covers 3 to 8 days. The test models have few packets, thus their
spectra have much Monte Carlo noise. The other examples use the model folder `mymodel`.

## The time of the spectrum

Give the time in days with `-t`. The command takes the timestep that holds this time:

```sh
artistools plotspectra -t 300 testmodel
```

![The spectrum of the test model at 300 days](examples/guide_spectra_time.png)

The legend gives the middle of the time range and its half width. The flux is at a distance of 1 Mpc, and the
wavelength is in the rest frame.

- `-t 280-320` gives the mean spectrum of the timesteps in a range of days.
- `--timestep 54` gives one timestep, and `--timestep 45-65` gives a range of timesteps.
- A time can have a unit, e.g. `-t 12h`.
- `artistools timesteps mymodel` gives the days of each timestep.
- `--explain` prints the timesteps that the arguments select. Then the command stops and reads no data.

The command stops with an error for a time outside the valid range of the arrival times (see
[Terms](glossary.md#cells-and-times)). `--plotinvalidpart` plots such a time also.

## The axes

- `--xmin 3000 --xmax 10000` sets the range of the horizontal axis. The names `--lambdamin` and `--lambdamax` do the
  same.
- `--xunit` sets the unit of the horizontal axis, e.g. `nm`, `micron`, or `keV`. The values of `--xmin` and `--xmax`
  are then in this unit.
- `--logscalex` gives a logarithmic horizontal axis.
- `--ymin`, `--ymax`, and `--yscale log` set the vertical axis.
- `--yvariable` selects the quantity of the vertical axis:
  - `flux`;
  - `eflux`;
  - `luminosity`;
  - `photonflux`;
  - `photoncount`;
  - `packetcount`.
- `--normalised` divides each spectrum by its peak value.
- `--distmpc 10` gives the flux at a distance of 10 Mpc.
- `--filtermovingavg 5` makes the spectrum smooth with a moving average of 5 bins.

```sh
artistools plotspectra -t 300 --xmin 0.3 --xmax 1.0 --xunit micron mymodel
```

## More than one model

Give more than one model path. Each model is one line of the plot:

```sh
artistools plotspectra -t 300 modelA modelB
```

- `--label`, `--color`, `--linestyle`, and `--linewidth` each take one value for each line, in the order of the plot.
  The value `default` keeps the default of a line.
- `--residual` adds a panel with the ratio of each line to the first line. `--residualbaselineseries 1` takes the
  second line as the baseline.

## Observed spectra

Give the file name of a reference spectrum beside the model paths. [Reference data](reference-data.md) gives the
format of such a file, the folder of the spectra that artistools holds, and the keys of the metadata file.

```sh
artistools plotspectra -t 242 mymodel 2003du_20031213_3219_8822_00.txt
```

The plot is then at the distance of the first reference spectrum. `--scaletoreftime` scales the flux of a reference
spectrum to a different time.

## Spectra at more than one time

`--timedayslist` gives one subplot for each time. This option takes each word after it as a time. Write the model path
in front of it:

```sh
artistools plotspectra testmodel --timedayslist 280 300 320
```

![Three subplots with the spectra of the test model at 280, 300, and 320 days](examples/guide_spectra_times.png)

The window of `--interactive` has a slider for the time, and **Play** shows the spectrum of each timestep in sequence
(see [The windows of `--interactive`](viewers.md)).

## The viewing direction

A 3D model has a different spectrum in each viewing direction. `--plotviewingangle` selects one or more direction
bins, and `-1` is the average over all directions. [Terms](glossary.md#direction-bins) gives the angles of each
direction bin.

This command plots the spectra for the observers near the two poles. `--average-over-phi-angle` takes the average over
the azimuth ϕ, which decreases the noise:

```sh
artistools plotspectra -t 6 --plotviewingangle 0 90 --average-over-phi-angle \
    test-classicmode_3d
```

![The spectra of the 3D test model in the cos θ bins of the two poles](examples/guide_spectra_directions.png)

- `--usedegrees` gives the angles of the legend in degrees.
- `--plotvspecpol 0 1` plots the virtual packet spectra with these numbers, for a model with virtual packets.
- `artistools describe mymodel` gives the number of direction bins and of virtual packet spectra of a model.

Compare two direction bins only where the difference is larger than the Monte Carlo noise. `--shownoise` shows the
noise.

## Spectra from the packets

By default, the command reads the spectrum files of the model, e.g. `spec.out`. `--frompackets` makes the spectrum
from the escaped packets. This is slower, but it permits these options:

- `--deltalambda 20` sets the width of the wavelength bins in Å. `--deltalogx 0.01` gives each bin a width of 1 % of
  its x value, and `--deltax` gives a width in the unit of `--xunit`.
- `--notimeclamp` takes the exact time range of `-t`. Without it, the range starts and ends at the edges of timesteps.
- `--shownoise` draws the band of the Monte Carlo noise around each spectrum.
- `--use-escapetime` and `--use-emissiontime` bin the packets by a different time from the arrival time at the
  observer.
- `--maxpacketfiles 100` reads only the first 100 packets files, for a fast first look.

```sh
artistools plotspectra -t 300 --frompackets --deltalambda 20 --shownoise mymodel
```

The first read of the packets writes a cache, thus a later read is much faster (see
[Caches and common problems](troubleshooting.md)).

## The emission and the absorption of each ion

`--showemission` shows which ion or process emitted the light at each wavelength, as coloured areas below the
spectrum. `--showabsorption` shows the absorption below the zero line, and `--emissionabsorption` gives both.

```sh
artistools plotspectra -t 4-6.5 --emissionabsorption --xmax 8000 test-classicmode_3d
```

![The emission above the zero line and the absorption below it, with one colour for each ion or process](examples/guide_spectra_emission.png)

The plot takes the last emission of each packet before the packet escaped. Without `--frompackets`, the command reads the
files `emission.out` and `absorption.out` of the model. With `--frompackets`, it reads the last interaction of each
packet, and it needs the file `linestat.out` or `linelist.out` in the model folder.

- `--maxseriescount 8` sets the number of ions and processes with a colour of their own. The others go into one
  series, which `--hideother` hides.
- `--fixedionlist 'Fe II' 'Co II' 'Co III'` gives the ions of the plot and their order.
- `--nostack` draws one line for each ion and not a stack of areas.
- `--groupby` sets the type of the groups, and each group has one colour. Each type except `ion` reads the packets.
  The types are:
  - `element`;
  - `ion`;
  - `line`;
  - `nuc`;
  - `nucmass`;
  - `radialvelocity`;
  - `lineofsightvelocity`;
  - `ye`.
- `--emissionradialvelocityrange 5000 10000` keeps only the emission and the absorption from a range of the radial
  velocity in km/s. This option reads the packets.
- `--use-thermalemissiontype` gives each packet the type of its last thermal emission, and not of its last emission
  process.

Two other commands show where a spectral line forms: `artistools plotlinecontributions` and
`artistools plotlastpacketinteraction` (see [Commands](commands.md)).

## Gamma rays

`--gamma` plots the gamma-ray spectrum in place of the ultraviolet, optical, and infrared (UVOIR) spectrum. The
horizontal axis is then the photon energy in keV, unless `--xunit` gives a different unit:

```sh
artistools plotspectra -t 6 --gamma mymodel
```

## The data and the figure file

- `--print-data` prints the plotted spectrum as a table, and `--write-data` writes it to a file beside the figure
  (see [The plotted data as text](plotted-data.md)). The command also prints the luminosity of each spectrum and the
  integration rule.
- `artistools writespectra mymodel` writes the spectrum of each timestep in the
  [valid range of the arrival times](glossary.md) to a text file.
- `-o spectrum.png` sets the name of the figure file, and the extension sets its format. Without `-o`, the command
  writes `plotspectra_<timemin>d-<timemax>d.pdf` in the working folder, and it replaces a file of that name.
- `--show` shows the figure in a window, and `--open` opens the saved file.
- `--interactive` opens the viewer, which is a window with controls for the options (see
  [The windows of `--interactive`](viewers.md)).
