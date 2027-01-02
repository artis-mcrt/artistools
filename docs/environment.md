# Environment variables

artistools reads these environment variables.

| Variable | Effect |
| --- | --- |
| `ARTISTOOLS_TRACEBACK` | A value that is not empty, e.g. `1`, gives the full Python traceback of an error. Without it, a command prints a short error message. |
| `ARTISTOOLS_REMOTE_COMMAND` | The command that starts the server of artistools on the host of a remote model, e.g. an artistools in a clone. See [A model on a different host](remote.md#a-different-command-for-the-server). |
| `CLAUDE_CONFIG_DIR` | `artistools installskill` makes the link to the skill in `$CLAUDE_CONFIG_DIR/skills`. Without this variable, it uses `~/.claude/skills`. |
| `SHELL` | `artistools completions` gives the steps of tab completion for the shell that this variable names. |
| `NO_COLOR` | A value that is not empty removes the colours from the warnings and the errors. On Python 3.14 or later, it also removes the colours from the help text. |
| `POLARS_MAX_THREADS` | The number of threads of polars and of the Rust extension, which read the data. Without this variable, artistools uses one thread for each CPU, with a maximum of 16. Set a smaller number on a computer that other users share, e.g. the login node of a cluster. |
| `DISPLAY`, `WAYLAND_DISPLAY` | On Linux, a window of `--interactive` needs a display, and one of these variables names it. With no display, the command stops with an error. |
| `QT_QPA_PLATFORM` | The Qt platform of a window of `--interactive`. A platform such as `vnc` or `offscreen` needs no display. |
