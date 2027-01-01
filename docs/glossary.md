# Terms

This page gives the terms that the commands, the help text, and the other pages use.

## Models and folders

Model
: One ARTIS simulation: its input and all of its output.

Run
: One job of ARTIS. A model can have more than one run, e.g. after a restart.

Model folder
: The folder that holds the input of one model, e.g. `input.txt`, and its output, e.g. `light_curve.out`. artistools
  takes a folder with the file `input.txt` as a model folder.

Model path
: The path that a user gives to a command or to a function. It names a model folder, a file in a model folder, e.g.
  `light_curve.out`, or a model on a different host as `host:path` (see [A model on a different host](remote.md)).
  A command with no model path reads the model in the working folder. Give the model path with `--modelpath`, e.g.
  `artistools timesteps --modelpath mymodel`. Most commands also take it as the last positional argument, e.g.
  `artistools plotspectra -t 300 mymodel`. Write it in front of an option that takes more than one value, e.g.
  `artistools plotlightcurves mymodel --band B V`.

Job folder
: A folder where one run writes its rank files. A run on a cluster writes into a subfolder of the model folder, e.g.
  `job_from_ts0010/estimators_0000.out`. A local run writes its rank files into the model folder. artistools finds and
  joins the job folders, thus give the model path and not a job folder.

Rank file
: One output file for each MPI rank of a run, e.g. `estimators_0012.out` for rank 12. ARTIS gives each rank a set of
  cells to update. With the option `WRITE_COMBINED_ALLRANK_OUT_FILES`, ARTIS writes one file for all the ranks of a job
  folder, e.g. `estimators_allranks.out`.

Cache
: A parquet file that artistools writes beside a large text file at the first read. A later read of the cache is much
  faster (see [Caches and common problems](troubleshooting.md)).

## Cells and times

Cell
: One element of the model grid. A 1D model has spherical shells. A 2D model has a cylindrical or a spherical grid,
  and a 3D model has a Cartesian or a spherical grid. Each cell has an index, which the arguments and the columns name
  `modelgridindex`. The first cell has the index 0.

Timestep
: One interval of the simulation time. Each timestep has an index, and the first timestep has the index 0.
  `artistools timesteps mymodel` gives the start, the middle, and the end of each timestep in days. Most commands take
  a time in days with `-t`, or a timestep with `--timestep`.

Time
: The time since the explosion, in days unless a value gives a unit, e.g. `-t 12h`.

Valid range of the arrival times
: The times at which the model gives the light from all of the ejecta. Light from the far side of the ejecta needs more
  time to reach the observer than light from the near side. Thus the light that arrives at one time left the two sides
  at different times. Outside the valid range, a part of this light left the ejecta before the first timestep or after
  the last timestep. A light curve plot leaves out these times, and `plotspectra` stops with an error for such a time.
  `--plotinvalidpart` also plots these times.

## Packets and estimators

Packet
: A Monte Carlo quantum of energy in ARTIS. The packets that escape give the spectra and the light curves. The
  [physics page](physics.md#energy-packets) gives the types of packet.

Estimator
: A quantity of a cell at a timestep that ARTIS calculates or measures with the packets, e.g. the electron temperature
  `Te`. `artistools plotestimators --listvariables mymodel` gives the estimator variables of a model.

Monte Carlo noise
: The statistical error of a value that comes from a finite number of packets. A value has more noise if the model has
  few packets, if the cell is small, or if the value is for one direction bin.

LTE and NLTE
: Local thermodynamic equilibrium (LTE), and its absence (NLTE). In NLTE, ARTIS solves the level populations of an ion
  from the rates of the transitions.

UVOIR
: Ultraviolet, optical, and infrared. The UVOIR light curve and the UVOIR spectrum come from the r-packets, and they
  do not include the gamma rays.

Virtual packet
: A packet that gives the spectrum for one viewing direction with less noise. ARTIS makes the virtual packets only
  with the option `VPKT_ON`, and `vpkt.txt` gives the observers. `--plotvspecpol` selects these spectra.

## Direction bins

A direction bin is a range of viewing directions. ARTIS sorts each escaped packet into one of 100 direction bins by
its direction of flight: 10 bins of cos θ, and 10 bins of the azimuth ϕ in each cos θ bin. The files with `_res` in
the name hold the spectra and the light curves of each direction bin, e.g. `spec_res.out` and `light_curve_res.out`.

The angles use spherical polar coordinates around the z axis of the model:

- θ is the angle from the +z axis. Thus cos θ = 1 is an observer on the +z axis, and cos θ = -1 is an observer on
  the -z axis.
- ϕ is the azimuth in the x-y plane. ϕ = 0 is the direction of the +x axis, and ϕ = π/2 is the direction of the +y
  axis.

The number of a direction bin is 10 × (cos θ index) + (ϕ index). For example, direction bin 93 has the cos θ index 9
and the ϕ index 3. The number -1 is the average over all directions.

```{include} generated/directionbins.md
```

The ϕ index does not increase with ϕ. The indices 0 to 4 hold ϕ above π in decreasing order. The indices 5 to 9
hold ϕ from 0 to π in increasing order.

One direction bin holds approximately 1 % of the escaped packets. Thus its spectrum has approximately 10 times the
Monte Carlo noise of the average over all directions. Two options decrease the noise:

- `--average-over-phi-angle` gives the average over ϕ of each cos θ bin. Its direction bins are 0, 10, 20, and so on to
  90, the first bin of each cos θ bin. Use it for a model that is symmetric around the z axis.
- `--average-over-theta-angle` gives the average over cos θ of each ϕ bin. Its direction bins are 0 to 9.

These commands and options use the direction bins:

- `artistools plotspectra --plotviewingangle 0 90 --average-over-phi-angle mymodel` plots the spectra of the two poles.
- `artistools plotlightcurves --plotviewingangle 0 90 --average-over-phi-angle mymodel` plots their light curves.
- `artistools plotestimators Te --dirbin 90 --average-over-phi-angle mymodel` selects the cells whose centre is in the
  cos θ range of a direction bin.
- `artistools describe mymodel` gives the number of direction bins of a model.
- `--usedegrees` gives the angles in the labels in degrees.

## Units

artistools uses cgs units (centimetre, gram, and second). A different unit is at the end of the name of a column or an
argument, e.g. `time_days`, `lambda_angstroms`, and `--distmpc`. A flux of a spectrum is at a distance of 1 Mpc unless
a command or a reference spectrum gives a different distance.
