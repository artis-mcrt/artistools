# The internal quantities of an ARTIS model and their readers

This file lists the main files of an ARTIS model, what they hold, and the artistools functions that read them. Read it
to explain the behaviour of a model, e.g. which process heats, ionises, or cools the ejecta. SKILL.md gives the rules
for all the data, and the examples.

A rank file is one file for each MPI rank, e.g. `radfield_0012.out`, or one `<name>_allranks.out` for each job folder.
`at.misc.read_rank_outputfiles(modelpath, "<name>_{mpirank:04d}.out", timestep=..., modelgridindex=...)` reads a rank
file into a DataFrame, if the file is a table and each row starts with the timestep and the cell. It finds the job
folders, and it drops the timestep that a restarted run writes again. It cannot read the estimators or the packets,
which have a different format. Use `at.scan_estimators` and `at.packets.scan_packets` for these files.

The estimators, the NLTE populations, and the radiation field of row n are the state that ARTIS uses in timestep n.
ARTIS calculates this state at the start of timestep n from the Monte Carlo estimators of timestep n - 1. The first
timestep of a model has no earlier estimators (see `physics.md`).

## Thermodynamics, ionisation, heating, and cooling: `estimators_*.out`

`at.scan_estimators(modelpath, timestep=..., modelgridindex=..., join_modeldata=True)` gives a LazyFrame with one row
for each timestep and cell. SKILL.md gives the main columns. The other column families are:

- `heating_<process>` of each cell (erg/s/cm^3): `ff` (free-free), `bf` (bound-free), `coll` (collisional), and `dep`
  (deposition);
- `cooling_<process>` of each cell (erg/s/cm^3): `ff`, `fb` (free-bound), `coll`, and `adiabatic`;
- `heating_<process>_<ion>` and `cooling_<process>_<ion>` (erg/s/cm^3): the part of each ion. ARTIS writes them only
  with the option `WRITE_ION_HEATING_COOLING_RATES`. A bound-free or free-bound column has no value for the top ion;
- `emission_ana_<particle>` and `deposition_<particle>` (erg/s/cm^3): the analytic energy release and the deposition of
  each type of particle. See SKILL.md for the timestep of a Monte Carlo deposition;
- `gamma_R_<ion>`, `gamma_NT_<ion>`, and `gamma_R_integral_<ion>` (s^-1): the ionisation rates of each ion. ARTIS
  writes `gamma_R_integral_` only if `DETAILED_BF_ESTIMATORS_FIRST_TIMESTEP` has a value;
- `corrphotoionrenorm_<ion>`: the Monte Carlo photoionisation rate of the ground level, divided by the tabulated rate.
  ARTIS multiplies the tabulated rate of each level by the factor of the closest ground-level edge, which can belong to
  a different ion. ARTIS writes this column only with `USE_LUT_PHOTOION`;
- `gammaestimator_<ion>` (s^-1): the ionisation rate per ground-level population, also only with `USE_LUT_PHOTOION`:
  - If the model has `gamma_R_<ion>`, use that photoionisation rate of the ion.
  - In a cell out of LTE, `gammaestimator_` is the analytic rate of the photoionisation and the collisional ionisation.
  - In a cell in LTE (see `physics.md`), it is the Monte Carlo photoionisation rate of the ground level. An ARTIS before
    2026-09-24 wrote a raw sum there, which is not in s^-1.

To find the process that heats or cools the ejecta most, multiply each rate by `volume`, then add the values of all the
cells. Do this for each process at the same timestep.

## Radiation field: `radfield_*.out` (rank files)

`at.radfield.read_radfield(modelpath, modelgridindex=...)` gives a DataFrame with these columns:

- `timestep`, `modelgridindex`, and `bin_num`;
- `nu_lower` and `nu_upper` (Hz), the limits of the frequency bin;
- `J` (erg/s/cm^2/sr), `J_nu_avg` (erg/s/cm^2/sr/Hz), and `nuJ`;
- `T_R` (K) and `W`, the temperature and the dilution factor of the fit of the bin.

A row with `bin_num` = -1 holds the fit of the full spectrum. A row with `bin_num` below -1 holds a line estimator.
`nu_lower` and `nu_upper` both hold the frequency of the line, `J_nu_avg` holds the estimator, and the other values are
-1. ARTIS writes this file only if `MULTIBIN_RADFIELD_FIRST_TIMESTEP` has a value (for an older ARTIS, see "Logs and
options"). It writes no row for a cell in LTE or for the first timestep of a run. The command `artistools plotradfield` plots the field of a cell.

## Non-thermal electrons

- The estimators give the non-thermal ionisation rates (`gamma_NT_`) and the deposition (`deposition_`).
- `artistools spencerfano` solves the Spencer-Fano equation again for one cell. It gives the fractions of the
  deposited energy that go into heating, ionisation, and excitation. It needs the package `pynonthermal`. By default, it
  uses the energy grid of ARTIS and these values of the cell:
  - the ions and their level populations;
  - `nne` and `Te`;
  - the deposition rate.

## Populations

- `at.nltepops.read_nltepops(modelpath, timestep=..., modelgridindex=...)` reads `nlte_*.out`. SKILL.md gives the
  columns. `artistools plotnltepops` plots the populations of the levels of an ion.
- The estimators give the ion densities (`nnion_`), the element densities (`nnelement_`), and the nuclide densities
  (`nniso_`).

## Atomic data

- `at.atomic.get_levels(modelpath, get_transitions=True)` reads `adata.txt` and `transitiondata.txt`. It gives one row
  for each ion, with a DataFrame of the levels (`energy_ev`, `g`) and a LazyFrame of the transitions (`A` in s^-1).
- `at.get_composition_data(modelpath)` reads `compositiondata.txt`: the ions of each element.
- `at.atomic.scan_linelist(modelpath)` reads `linelist.out`, the list of the lines. The row number of a line is the
  code of that line in the packets.
- `at.atomic.scan_bflist(modelpath)` reads `bflist.out`, the list of the bound-free continua.
- `at.atomic.scan_nuclides(modelpath)` reads `nuclides.out`, the radioactive and the stable nuclides of the model. The
  column `pellet_nucindex` of the packets is the index of a nuclide in this list.

## Packets: the last interaction of each packet

`at.packets.scan_packets(modelpath, escape_type="TYPE_RPKT")` gives `(number of ranks that it read, LazyFrame)`. The
main columns of an escaped packet are:

- `e_rf` (erg), `nu_rf` (Hz), and `t_arrive_d` (days), the energy, the frequency, and the arrival time at the observer;
- `emissiontype`, the process of the last emission:
  - a value of 0 or more is the row of the line in `linelist.out`;
  - -9999999 is free-free;
  - -9999000 (`EMTYPE_NOTSET`) shows that ARTIS recorded no process. An example is a packet that a line thermalised
    (`RPKT_BOUNDBOUND_THERMALISATION_PROBABILITY`);
  - a different negative value v is the bound-free continuum -1 - v of `bflist.out`;
- `trueemissiontype`, the last emission from the thermal pool, with the same codes;
- `absorption_type`, the process of the last absorption: a value of 0 or more is a line, -1 is free-free, and -2 is
  bound-free. -11 is a line in a binned opacity. A different negative value shows that the packet had no r-packet
  absorption, e.g. -10 for a pellet decay;
- `absorption_freq` (Hz), the frequency of the packet at its last absorption;
- `em_posx`, `em_posy`, `em_posz` (cm), and `em_time` (s), the place and the time of the last emission or scattering.

`artistools plotspectra --frompackets --groupby ion` and `artistools plotlastpacketinteraction` use these columns.
`at.packets.scan_virtual_packets(modelpath)` reads the virtual packets of `vpackets/` and gives the same type of tuple.
ARTIS writes these files only with the option `VPKT_WRITE_CONTRIBS`.

## Spectra by the ion that emits or absorbs

- `artistools plotspectra --showemission --print-data --quiet -t <days> <modelpath>` prints the spectrum of the
  emission of each ion and process, e.g. `emission_flambda.Fe II bound-free`. `--showabsorption` gives the absorption.
- `at.spectra.get_flux_contributions(modelpath, timestepmin, timestepmax)` reads `emission.out` and `absorption.out`.
  `use_lastemissiontype=False` reads `emissiontrue.out`, the thermal emission.
- `at.spectra.get_flux_contributions_from_packets(modelpath, ...)` makes the same from the packets. `groupby` selects
  the groups, e.g. `"ion"`, `"element"`, or `"line"`. A group by velocity also needs `shelledges`.
- `artistools plotlinefluxes --print-data` gives the ratio of the luminosities of two emission features against time.
  The default features are Fe II 7155 Å and 12570 Å. `--emfeaturesearch` selects different features.
- `artistools linecontributions -t <days> --lambdamin <Å> --lambdamax <Å> <modelpath>` gives the 20 lines
  in the range with the most emission. `--maxlines` changes this number. Each row gives the maximum Sobolev optical
  depth of the line in the cells, and its emission n_u A h nu beta, summed over the cells. `--percell` gives one row for
  each cell and each line in the range, with the level populations and the method of each one.
  `at.lines.linecontributions.get_line_contributions(modelpath, timestep, lambdamin, lambdamax)` gives the columns of
  the default table for each line in the range.
- `artistools plotlinecontributions` plots the emission and the tau_sobolev of each line against velocity. `--dirbin`
  selects the cells of one direction bin, and `--costhetamin` and `--costhetamax` select the cells of a range of cos θ.
  `--troughdirbin` adds a Sobolev estimate of the absorption trough for one viewing direction.
- `artistools plotlastinteractionvelocity <modelpath> --lambdamin <Å> --lambdamax <Å>` plots the median and the
  quartiles of the velocity of the last interaction of the escaped packets against time. In a range with no strong
  line, the median is an estimate of the velocity of the photosphere.

## Light curves and energy

SKILL.md gives the light curves and `deposition.out`. Other readers:

- `at.misc.scan_timesteps(modelpath)` gives the start, the mid time, the end, and the width of each timestep.
- `at.lightcurve.scan_lightcurve_from_packets(modelpath, pellet_nucname=...)` gives the light curve of the energy of one nuclide.

## Model input

- `at.scan_modeldata(modelpath)` reads `model.txt`. Give `get_elemabundances=True` to get the mass fraction of each
  element, e.g. `X_Fe`, from `abundances.txt` or from a `model.txt` of format version 2.
  `at.add_derived_cols_to_modeldata(...)` adds derived columns, e.g. the mass of each cell.
- `at.get_inputparams(modelpath)` reads `input.txt`: e.g. `tmin`, `tmax` (days), and `ntstep`.
- `at.misc.get_vpkt_config(modelpath)` reads `vpkt.txt`, the observers of the virtual packets.
- `at.misc.get_grid_mapping(modelpath)` reads `grid.out`, the cells of the propagation grid and of the model.

## Logs and options

These functions and commands describe a model and its runs:

- `artistools describe <modelpath>` gives the ARTIS version of each job folder and the physics options by topic.
  `--alloptions` gives each option of `artisoptions.h`. `at.misc.get_artis_options(modelpath)` gives them as a dict.
  With two model paths, `describe` gives each option that differs, under its newest name.
- `at.misc.get_artis_option(modelpath, name)` gives one option. ARTIS renamed some options on 2026-10-18, e.g.
  `FIRST_NLTE_RADFIELD_TIMESTEP` became `MULTIBIN_RADFIELD_FIRST_TIMESTEP`. For an older model, also try the older name.
  That name gives a timestep even if the method is off. In such a model, `MULTIBIN_RADFIELD_MODEL_ON` and
  `DETAILED_BF_ESTIMATORS_ON` show if the methods are on.
- `at.logs.read_time_taken(at.logs.get_logfiles(Path(modelpath), None))` gives the time of each part of
  each timestep, from the logs `output_*.txt`.
- `artistools logsummary <modelpath>` counts the warnings and the errors in the logs of all the ranks, by kind of
  message. For each kind, it gives the timesteps, the number of ranks, and the number of cells. It also reads the logs
  in `logfiles.tar.zst`. Each rank logs the cells that it updates, thus `--modelgridindex <cell>` reads only the logs of
  the ranks of that cell. Use it to explain an odd value, e.g. a cell at `MAXTEMP`.
- `artistools corehours <modelpath> --output-format json` gives the core hours of each run and their sum, from the rank-0 logs. A run
  that stopped early gets an estimate from the timestamps of its log.
