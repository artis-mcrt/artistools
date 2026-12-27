# Use from Python

artistools is mainly a set of commands, but a script or a notebook can call the same functions. `import artistools as at` gives a small set of names at the top level. Each package holds the other names, e.g. `at.spectra` and `at.inputmodel`.

`uv tool install artistools` puts artistools in an environment of its own, thus the Python of a different environment cannot import it. `artistools python` prints the path of the Python of that environment. Run a script with that Python, e.g. `"$(artistools python)" myscript.py`. As an alternative, install artistools with pip into the environment of the script.

```python
from pathlib import Path

import artistools as at
import polars as pl

modelpath = Path("mymodel")
dfmodel, modelmeta = at.scan_modeldata(modelpath)
times_days = at.get_timestep_times(modelpath, loc="mid")
dftemperature = at.scan_estimators(modelpath).filter(pl.col("timestep") == 40).select("modelgridindex", "Te").collect()

# get_time_range converts days to timesteps, and a range outside the model raises an error. Direction bin -1 is the
# average over all directions, thus scan_spectra reads no spec_res.out
timestepmin, timestepmax, _, _ = at.misc.get_time_range(modelpath, timedays_range_str="300-320")
dfspectrum = at.spectra.scan_spectra(modelpath, timestepmin, timestepmax, directionbins=[-1])[-1].collect()

# scan_lightcurve takes a file and not a model folder, thus find_lightcurve_file finds the file, e.g. a
# compressed light_curve.out.zst
dflightcurve = at.lightcurve.scan_lightcurve(at.lightcurve.find_lightcurve_file(modelpath))[-1].collect()
```

The [Python reference](api.md) gives the arguments of each function that the tables below name. The [data reference](data.md)
gives the columns and the units of the main readers. A model path of the form `host:path` reads
[a model on a different host](remote.md).

A function with the prefix `scan_` returns a polars LazyFrame, or a result that holds LazyFrames and sometimes other values. For example, `scan_modeldata` returns a LazyFrame and a dictionary of the model parameters, and `at.packets.scan_packets` returns the number of ranks and a LazyFrame. `at.spectra.scan_spectra` returns a dictionary with one LazyFrame for each direction bin. Call `.collect()` on a LazyFrame to get the data.

A function with the prefix `read_` returns the data at once, e.g. a DataFrame or a dictionary. Each function with the prefix `get_` in the tables below returns its value at once, e.g. a number, a dictionary, or a DataFrame. The direction bin -1 is the average over all directions.

Some of these functions had an older name, e.g. `get_modeldata` in place of `scan_modeldata`, and `read_spec` in place of `scan_spec`. A script can still call the old name, but each call gives a `DeprecationWarning` that names the new function. A later release will delete the old names. The page [Changes](changes.md) gives each old name and the name that replaces it.

## Names at the top level

| Name | Purpose |
| --- | --- |
| `at.scan_modeldata` | Read `model.txt`. Return the cells as a LazyFrame, and the model parameters as a dictionary. |
| `at.add_derived_cols_to_modeldata` | Add columns that follow from the model file, e.g. the volume and the mass of each cell. |
| `at.get_inputparams` | Return the parameters of `input.txt`. |
| `at.get_model_name` | Return the name of the model that holds a path. |
| `at.get_nprocs` | Return the number of MPI processes of the model. |
| `at.get_timestep_times` | Return the time in days of each timestep (`loc` is `"start"`, `"mid"`, `"end"`, or `"delta"`). |
| `at.get_timestep_of_timedays` | Return the timestep that holds a time in days. |
| `at.scan_estimators` | Read the estimators of all the job folders of a model as a LazyFrame, with a row for each timestep and cell. |
| `at.scan_deposition` | Return `deposition.out` as a LazyFrame. |
| `at.get_composition_data` | Return the elements and the ion stages of `compositiondata.txt` as a DataFrame. |
| `at.get_ionstring` | Return a text such as `Fe II` for an atomic number and an ion stage. |
| `at.get_ion_tuple` | Return `(26, 2)` for a text such as `FeII`, `Fe II`, or `26_2`. |
| `at.get_elsymbol` | Return the element symbol of an atomic number. |
| `at.get_atomic_number` | Return the atomic number of an element symbol. |
| `at.get_z_a_nucname` | Return the atomic number and the mass number of a text such as `Pb208`. |
| `at.decode_roman_numeral` | Return the integer of a Roman numeral. |
| `at.get_path` | Return a known path by name, e.g. the package folder. |
| `at.firstexisting` | Return the first file of a list that exists, with a compressed copy as an alternative. |
| `at.zopen` | Open a file, or its `.zst`, `.gz`, or `.xz` copy. |

## Main functions in the packages

| Name | Purpose |
| --- | --- |
| `at.estimators.read_estimators` | Read the estimators of a few cells into a dictionary. This is slow for many cells, thus prefer `at.scan_estimators`. |
| `at.spectra.scan_spectra` | Return a dictionary with a LazyFrame of the spectrum of each direction bin, as an average over a range of timesteps. |
| `at.spectra.scan_spectra_from_packets` | Return a dictionary with a LazyFrame of the spectrum of each direction bin from the packets files, for a range of arrival times. |
| `at.lightcurve.scan_lightcurve` | Read a light curve file. Return one LazyFrame for each direction bin. |
| `at.lightcurve.scan_lightcurve_from_packets` | Return a dictionary with a LazyFrame of the luminosity against time of each direction bin, from the packets files. |
| `at.packets.scan_packets` | Return the number of ranks and a LazyFrame of the packets of a model. |
| `at.nltepops.read_nltepops` | Read the NLTE populations of a timestep and of one or more cells. |
| `at.atomic.get_levels` | Return the energy levels of each ion, with the transitions as an option. |
| `at.inputmodel.save_modeldata` | Write `model.txt.zst` from a dataframe of the cells (see [the format](model-format.md)). |
| `at.plottools.set_mpl_style` | Apply the matplotlib style of artistools. |

## The command of a package

Some packages give their plot command as the function `plot`. This function is the command itself. These packages have a `plot` function:

- `at.spectra`;
- `at.lightcurve`;
- `at.estimators`;
- `at.nltepops`;
- `at.packets`;
- `at.nonthermal`;
- `at.gsinetwork`;
- `at.radfield`;
- `at.logs`.

Each keyword is one command-line argument, and `argsraw` gives more arguments as text, e.g. `argsraw=["-t", "300"]`:

```python
at.spectra.plot(argsraw=[], specpath=[modelpath], timedays="300", outputfile="spectrum.pdf")
```
