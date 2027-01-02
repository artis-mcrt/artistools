# A model on a different host

artistools can read a model on a different host through ssh, e.g. a model on a cluster. The files of the model
stay on that host, and only the data of the plot or of the query comes back.

## The commands and the readers

Give a model path of the form `host:path`, where `host` is a name that ssh knows:

```sh
artistools plotspectra -t 300 vae26:~/scratch/mymodel
```

These commands accept such a path:

| Task | Commands |
| --- | --- |
| Plot, also with `--interactive` | `plotestimators`, `plotlightcurves`, `plotspectra` |
| Plot | `plotdensity`, `plotinitialcomposition`, `plotviewingangles`, `inputmodel plotinitialabundances` |
| Describe a model | `describe`, `inputmodel describe`, `check`, `report`, `timesteps` |
| Read the logs | `corehours`, `logsummary` |
| Print or write data | `values`, `exportmassfractions`, `writebollightcurvedata`, `writespectra` |

In a Python script, give such a path as `Path("host:path")`. The readers of these data then read the model on its host:

- the estimators and the times;
- the input model and `input.txt`;
- `compositiondata.txt` and `deposition.out`;
- the spectra and the light curves, also from the packets;
- the NLTE populations. `at.nltepops.read_nltepops` needs a `timestep` or a `modelgridindex` for a remote model.

A command, an option, or a reader with no support for a remote model stops with an error.

## The form of a remote path

The rule of rsync decides whether a path is remote: a colon before the first slash makes a remote path. A local folder with such a colon in its name needs "./" at the start, e.g. `./model:2`.

## The server on the host

artistools starts the server on that host through ssh, and it prints the command and the reason for it. A release of artistools starts `uvx artistools@<version> server`, thus the host needs only [uv](https://docs.astral.sh/uv/). An artistools in a clone can start its git commit on the host. The host then also needs git and Rust, and the commit must be on GitHub.

A clone can also start the release. If the code of the clone differs from the release, the results can differ, and artistools prints a warning.

The server makes the data of each plot, and the parquet caches stay beside the data on the host. The command sets `POLARS_MAX_THREADS=16`, because other users share a login node.

## A different command for the server

To start the server with a different command on the host, e.g. an artistools in a clone, set `ARTISTOOLS_REMOTE_COMMAND`:

```sh
export ARTISTOOLS_REMOTE_COMMAND='POLARS_MAX_THREADS=16 ~/artistools/.venv/bin/artistools server'
```

The environment of such a command must have the same version of polars as the client. The filter of a query goes to the host as a polars expression, and the format of an expression changes between two versions. If the versions differ, the client stops with an error that gives the uvx option.
