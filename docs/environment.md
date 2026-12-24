# Environment variables

artistools reads these environment variables.

| Variable | Effect |
| --- | --- |
| `ARTISTOOLS_TRACEBACK` | A value that is not empty, e.g. `1`, gives the full Python traceback of an error. Without it, a command prints a short error message. |
| `ARTISTOOLS_REMOTE_COMMAND` | The command that starts the server of artistools on the host of a remote model, e.g. an artistools in a clone. See [A model on a different host](remote.md#a-different-command-for-the-server). |
| `CLAUDE_CONFIG_DIR` | `artistools installskill` makes the link to the skill in `$CLAUDE_CONFIG_DIR/skills`. Without this variable, it uses `~/.claude/skills`. |
| `SHELL` | `artistools completions` gives the steps of tab completion for the shell that this variable names. |
| `COLUMNS` | The width of the help text. A terminal gives this value, and a different value changes the width, e.g. `COLUMNS=120 artistools plotspectra --help`. |
| `NO_COLOR` | A value that is not empty removes the colours from the help text on Python 3.14 or later. |
| `POLARS_MAX_THREADS` | The number of threads of polars, which reads the data. Set a small number on a computer that other users share, e.g. the login node of a cluster. The server for a remote model starts with `POLARS_MAX_THREADS=16`. |

For example, this command gives the traceback of an error of `plotspectra`:

```sh
ARTISTOOLS_TRACEBACK=1 artistools plotspectra -t 300 mymodel
```

The viewers of `--interactive` set the variable `ARTISTOOLS_VIEWER_IN_BUNDLE` for a new process on macOS. Do not set
this variable for usual work.
