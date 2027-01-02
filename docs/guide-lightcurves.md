# Plot light curves

`artistools plotlightcurves` plots the luminosity or the magnitude of one or more models against time. The short name
is `at lc`. This guide gives the options for each task. The [page of the command](commands/plotlightcurves.md) gives
all the arguments.

The examples with a figure use the test models of the repository (see [Example outputs](examples.md)). `testmodel`
covers 250 to 350 days, and `test-classicmode_3d` covers 3 to 8 days. The test models have few packets, thus their
light curves have much Monte Carlo noise. The other examples use the model folder `mymodel`.

## The bolometric light curve

With no options, the command plots the ultraviolet, optical, and infrared (UVOIR) luminosity from `light_curve.out`:

```sh
artistools plotlightcurves testmodel
```

![The bolometric light curve of the test model](examples/guide_lightcurves_bolometric.png)

- `--Lsun` gives the luminosity in units of the solar luminosity.
- `--timemin 4 --timemax 7` sets the time range of the plot in days.
- `--plotcmf` also plots the light curve in the comoving frame.
- `--gamma` plots the light curve of the gamma rays.
- More than one model path gives one line for each model, e.g. `artistools plotlightcurves modelA modelB`.

The plot shows only the valid range of the arrival times (see [Terms](glossary.md#cells-and-times)).
`--plotinvalidpart` shows the other times also.

## Bands and colours

`--band` plots the light curves of photometric bands, and `--magnitude` gives magnitudes:

```sh
artistools plotlightcurves --band B V R --magnitude testmodel
```

![The absolute magnitudes of the test model in the bands B, V, and R](examples/guide_lightcurves_bands.png)

- The names of the bands are case sensitive, e.g. `rs` is the Sloan r band, and `bol` is the bolometric light curve.
  `ls "$(artistools getpath)/data/filters"` gives the files of the bands. The name of a file without `.txt` is the
  name of the band, e.g. `rs` for `rs.txt`.
- `--colour-evolution B-V` plots the colour B-V against time.
- The command calculates a band from the spectrum of each timestep, thus it needs the spectrum files of the model.

## Observed light curves

`--reflightcurves` adds the light curves of one or more files. [Reference data](reference-data.md) gives the formats
for a bolometric luminosity and for band magnitudes.

```sh
artistools plotlightcurves mymodel --reflightcurves bol.txt
```

## The viewing direction

`--plotviewingangle` selects one or more direction bins, as for the spectra. [Terms](glossary.md#direction-bins) gives
the angles of each direction bin.

```sh
artistools plotlightcurves --plotviewingangle 0 90 --average-over-phi-angle \
    test-classicmode_3d
```

![The light curves of the 3D test model in the cos θ bins of the two poles](examples/guide_lightcurves_directions.png)

- `--plotviewingangle -2` plots all the direction bins. `--colorbarcostheta` or `--colorbarphi` then gives each line
  the colour of its angle.
- `--plotviewingangle -1` is the average over all directions.
- The options of the group "Viewing-angle analysis" make scatter plots of the peak magnitude, the rise time, and the
  decline rate of each direction bin. The [page of the command](commands/plotlightcurves.md) gives these options.

## The energy rates

The command can plot the rates of the energy that the radioactive decays release and that the ejecta absorb:

```sh
artistools plotlightcurves test-classicmode_3d --deposition total gamma
```

![The light curve of the 3D test model with the deposition rates](examples/guide_lightcurves_deposition.png)

- `--deposition` plots the deposition rate of each particle from `deposition.out`. The values are:
  - `gamma`;
  - `betaminus`;
  - `betaplus`;
  - `alpha`;
  - `fission`;
  - `total`, which is the sum.
- `--emission` plots the Monte Carlo emission rate of each particle.
- `--analyticemission` plots the emission rate that ARTIS calculates from the decay rates.
- `--thermalisation gamma` adds a panel with the deposition rate over the emission rate of a particle.
- `--topnucs 5` shows the light curves of the 5 nuclides with the largest energy contributions. It reads the packets.

`artistools deposition` gives the deposition rates from the estimators of the cells, and the
[data reference](data.md) gives the columns of `deposition.out`.

## Light curves from the packets

`--frompackets` makes the light curve from the escaped packets in place of `light_curve.out`. This is slower. Use it
when the model has no light curve files, or for an option that needs the packets:

```sh
artistools plotlightcurves --frompackets mymodel
```

- `--use-pellet-decay-time` takes the time of the decay that made each packet, and not the arrival time at the
  observer. The curve holds only the packets that escaped before the end of the simulation, thus its late end is too
  low.
- `--maxpacketfiles 100` reads only the first 100 packets files.

## The data and the figure file

- `--print-data` prints the plotted light curves as a table, and `--write-data` writes them to a file beside the
  figure (see [The plotted data as text](plotted-data.md)).
- `artistools writebollightcurvedata mymodel` writes the bolometric light curve to a text file.
- `-o lightcurve.png` sets the name of the figure file, and the extension sets its format.
- `--show` shows the figure in a window, and `--open` opens the saved file.
- `--interactive` opens the viewer, which is a window with controls for the options (see
  [The windows of `--interactive`](viewers.md)).
