# Changes

## Release notes

The version of a release is its date, e.g. 2026.12.16. `artistools --version` gives the installed version.

- The [releases page on GitHub](https://github.com/artis-mcrt/artistools/releases) gives the changes of each release,
  with a link to the pull request of each change.
- The [history on PyPI](https://pypi.org/project/artistools/#history) gives the date of each release.

To update artistools, run `uv tool upgrade artistools` or `pip install --upgrade artistools`.

## What a release keeps

A script or a note of a user holds the names of commands, arguments, and functions. Thus a release keeps the old names
in these ways:

- A command-line argument keeps its old spelling. The help gives the new spelling alone, e.g. `--print-data`, and a
  script with the old spelling, e.g. `--print_data`, still runs.
- A Python function with a new name keeps its old name for some releases. A call of the old name gives a
  `DeprecationWarning` that names the new function. A later release deletes the old name.
- The functions of the [Python reference](api.md) are the supported names. A different function of artistools can
  change or go away in a later release with no warning.

## Deprecated Python names

This table gives each deprecated name of this version and the name that replaces it. The build of this page reads the
table from the code.

```{include} generated/deprecated.md
```

To find the deprecated calls of a script, run it with the warnings as errors:

```sh
"$(artistools python)" -W error::DeprecationWarning myscript.py
```
