# Caches and common problems

## The caches

A reader converts a large text file to a parquet cache at the first read, because a later read of the cache is much
faster. The cache is beside the text file, e.g. `model.txt.parquet` in the model folder. A reader writes a new cache
when the text file changes.

- `artistools cache make mymodel` writes the caches at one time, e.g. in the job script after a run of ARTIS. It does
  not convert the NLTE populations.
- `artistools cache list mymodel` gives the caches and their sizes.
- `artistools cache delete mymodel` deletes them. It keeps a cache whose text files are absent, because this cache can
  be the only copy of the data. Give `--include-only-copies` to delete such a cache too.

A cache of the packets, the estimators, or the NLTE populations can be newer than its text files. The reader then keeps
the cache and gives a warning. To use the older text, delete the cache that the warning names.

A model folder where you cannot write a file needs current caches. A user who can write to the folder must run
`artistools cache make mymodel`. If the model has 1 GiB of NLTE text or more, this user must also run
`at.nltepops.read_nltepops("mymodel")` in Python.

## Common problems

### "This command needs ..., which is not installed"

The feature needs a package of `artistools[extras]`. Install artistools with the extras, e.g.
`uv tool install 'artistools[extras]'`.

### `--interactive` does not open a window

The window needs these two things:

- the package PySide6, which `artistools[extras]` installs. PySide6 does not install on a free-threaded Python (see
  [Installation](index.md#installation));
- a display. A cluster usually has no display. Run artistools on your own computer. Give the model path in the form
  `host:path` (see [A model on a different host](remote.md)).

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

See [Find a variable](guide-estimators.md#find-a-variable).
