# Caches and common problems

## The caches

A reader converts a large text file to a parquet cache at the first read, because a later read of the cache is much
faster. The cache is beside the text file, e.g. `model.txt.parquet` in the model folder. A cache of the packets is
`packetsbatch<n>_<first>_<last>.out.parquet` in the folder `packets/` of the model. A cache of the estimators is in
each job folder.

- `artistools cache make mymodel` writes these caches at one time, e.g. in the job script after a run of ARTIS:
  - the input model;
  - the line list;
  - the estimators;
  - the packets;
  - the virtual packets.
- `artistools cache list mymodel` gives the caches and their sizes.
- `artistools cache delete mymodel` deletes them. The readers of the packets, the estimators, and the NLTE populations
  can read a cache whose text files are absent. Such a cache is then the only copy of its data, e.g. in an archived
  model folder. Thus `cache delete` keeps it, and a warning names the ranks of the absent text files and their folder.
  Give `--include-only-copies` to delete such a cache too.

  `cache delete` also keeps the cache of `model.txt`, `abundances.txt`, or `linelist.out` if its text file is absent,
  empty, or older than the text of the cache.

  A user can move the packets text files with `mv`, e.g. into `packets/` for exspec. The cache then stays in use. When
  a model holds no packets text files, the readers take the caches of the run with the newest text files. A warning
  names the folders of the other caches. `cache delete` also keeps a cache that the user cannot read, because artistools
  cannot examine it.

`cache make` does not convert the NLTE populations. A read of all the cells converts the text of each job folder that
holds a timestep of the read to `nltepops_allranks.out.parquet` in that folder. A restarted model has more than one job
folder, thus the read takes the first timestep of each job folder. This includes a job folder that holds only the last
timestep of the run before it, which a restart repeats:

```sh
"$(artistools python)" -P - <<'EOF'
import artistools as at

modelpath = "mymodel"
foldertimesteps = [at.misc.get_runfolder_timesteps(folder) for folder in at.misc.get_run_subfolders(modelpath)]
timesteps = [held[0] for held in foldertimesteps if held]
at.nltepops.read_nltepops(modelpath, timestep=timesteps)
EOF
```

The conversion takes all the timesteps of the text of a job folder. Thus a timestep with no NLTE populations, e.g. an
LTE timestep, also writes the cache. A read of some cells, e.g. by `artistools plotnltepops`, reads only the ranks of
these cells. Thus it writes no cache.

artistools makes a new NLTE cache only when the NLTE files hold 1 GiB of text or more. A reader takes a smaller text
directly. A cache that exists is different: when the text changes, a reader replaces the cache for each size of
text. Thus a model folder that holds a cache needs a current cache.

A reader writes a new cache when the text file is newer than the text of the cache. Older text does not replace a
cache, because the cache can be the only copy of newer data. The reader then reads the cache, and a warning names the
cache and the text file. The reader compares the modification times of the files. Some tools keep the old time of a
file, e.g. `cp -p`, `mv`, `rsync -a`, and `tar`. If you put a different `model.txt` in a model folder with such a tool,
do one of these steps:

- Delete the cache that the warning names.
- Run `touch model.txt`.

If a text file changes and keeps its time, a reader of the input model or of the packets compares the size of the file.

A model folder where the user cannot write a file needs current caches. Do these steps as a user who can write to the model folder:

1. Run `artistools cache make mymodel`.
2. If the model has NLTE populations, run the command above.

Other users can then read the model.

## Common problems

### "This command needs ..., which is not installed"

The feature needs a package of `artistools[extras]`. Install artistools with the extras, e.g.
`uv tool install 'artistools[extras]'`.

### `--interactive` does not open a window

The window needs PySide6, which has no wheels for a free-threaded Python. Thus `artistools[extras]` does not install
on such a Python. Use a Python that is not free-threaded.

### The error message is not enough

Set `ARTISTOOLS_TRACEBACK=1` to get the full traceback of an error, e.g. `ARTISTOOLS_TRACEBACK=1 artistools plotspectra -t 300 mymodel`.

### The command reads the incorrect model or the incorrect time

Give `--explain`. The command then prints the model folder, the timesteps, and the file of `-o`, and it stops before
it reads the data.

### `at` runs a different command

Some systems have a command `at` that runs a job at a later time. Use `artistools` in place of `at`. As an
alternative, put the folder of artistools first in `PATH`. For the tab completion of zsh, `artistools completions` gives
the steps. These steps put the completion of artistools before the completion of `at`.

### The command does not know the name of a variable or a column

`artistools plotestimators --listvariables mymodel` gives each estimator variable with its units.
`artistools plotestimators 'electron temperature' --listvariables mymodel` searches the names and the descriptions of
the variables. See [Search for a variable](examples.md#search-for-a-variable).
`artistools describe mymodel` gives the output files, the ions, and the direction bins.
