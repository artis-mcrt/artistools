# A model on a different host

artistools can read a model on a different host through ssh, e.g. a model on a cluster. The files of the model
stay on that host, and only the data of the plot or of the query comes back.

## The commands and the readers

These commands accept a model path of the form `host:path`, where `host` is a name that ssh knows:

- the plot commands with an `--interactive` viewer, also with that viewer:
  - `plotestimators`;
  - `plotlightcurves`;
  - `plotspectra`;
- the other plot commands:
  - `plotdensity`;
  - `plotinitialcomposition`;
  - `plotviewingangles`;
  - `inputmodel plotinitialabundances`;
- the commands that describe a model:
  - `describe`;
  - `inputmodel describe`;
  - `check`;
  - `report`;
  - `timesteps`;
- the commands that read the logs, `corehours` and `logsummary`;
- the commands that print or write data:
  - `values`;
  - `exportmassfractions`;
  - `writebollightcurvedata`;
  - `writespectra`.

In a Python script, give such a path as `Path("host:path")`. Many readers then read the model on its host, e.g.:

- the estimators and the times:
  - `at.scan_estimators`;
  - `at.get_timestep_times`;
  - `at.get_timestep_of_timedays`;
  - `at.misc.get_time_range`;
- the input model and the parameters:
  - `at.scan_modeldata`;
  - `at.get_inputparams`;
  - `at.get_composition_data`;
  - `at.scan_deposition`;
- `at.nltepops.read_nltepops`, which needs a `timestep` or a `modelgridindex` for a remote model;
- `at.spectra.scan_spectra` and `at.spectra.scan_spectra_from_packets`;
- `at.lightcurve.find_lightcurve_file`, `at.lightcurve.scan_lightcurve`, and `at.lightcurve.scan_lightcurve_from_packets`;
- `at.packets.get_packets_column_names`, `at.misc.get_artis_options`, and `at.misc.get_artis_option`.

A command or a reader with no support for a remote model stops with an error. An option that reads its files on the local host also stops with an error.

```sh
artistools plotspectra -t 300 vae26:~/scratch/mymodel
```

## The form of a remote path

The rule of rsync decides whether a path is remote: a colon before the first slash makes a remote path. A local folder with such a colon in its name needs "./" at the start, e.g. `./model:2`.

## The server on the host

artistools starts the server on that host through ssh, and it prints the command and the reason for it. A release of artistools starts `uvx artistools@<version> server`, with the versions of the local artistools and polars. Thus the host needs only [uv](https://docs.astral.sh/uv/).

The server and the client must have the same server protocol, which is a number. It changes when a reader changes its arguments or its results, or when the format of a message changes. A clone with the server protocol of the release also starts the release. A clone with a different server protocol starts its git commit with uvx. The host then also needs git and Rust. The host cannot get a commit that is only in the clone, thus such a commit must have the server protocol of the release.

The server protocol does not change when the code of a reader changes. Thus a release on the host can give a different result from the clone. If the package files of the clone differ from the release, artistools prints a warning with the number of these files and the name of one file. The warning also gives the command that starts the git commit on the host.

The command sets `POLARS_MAX_THREADS=16`, because a login node can have hundreds of cores, and other users share them. The server reads the files and makes the data of each plot, e.g. it puts the packets into bins. Only the data to draw comes back, and the parquet caches stay beside the data on the host. A script sends the filter and the columns of each query to the host, and only the rows of the query come back.

## A different command for the server

To start the server with a different command on the host, e.g. an artistools in a clone, set `ARTISTOOLS_REMOTE_COMMAND`:

```sh
export ARTISTOOLS_REMOTE_COMMAND='POLARS_MAX_THREADS=16 ~/artistools/.venv/bin/artistools server'
```

The environment of such a command must have the same version of polars as the client. The filter of a query goes to the host as a polars expression, and the format of an expression changes between two versions. If the versions differ, the client stops with an error that gives the uvx option.
