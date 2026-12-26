# Development of artistools

This file gives the steps to change artistools: the installation, the checks, and the build of the documentation.

## The rules of the code

[AGENTS.md](https://github.com/artis-mcrt/artistools/blob/main/AGENTS.md) holds the rules of the repository. Its title names the agents of a large language model (LLM). The rules also apply to a change that a person makes. AGENTS.md gives:

- the writing style, which is ASD-STE100 (Simplified Technical English);
- the rules for Python, the type annotations, the imports, and polars;
- the structure of a command and its arguments;
- the rules for the tests and for the performance.

## Editable installation

Install [a Rust compiler](https://www.rust-lang.org/tools/install) and [uv](https://docs.astral.sh/uv/getting-started/installation/). The value `required-version` in `pyproject.toml` gives the minimum version of uv. Then make a clone of the repository:

```sh
git clone https://github.com/artis-mcrt/artistools.git
cd artistools
```

To make a virtual environment in the clone, with the development tools, run:

```sh
uv sync --all-extras
uv run -- prek install
```

`uv run -- artistools` then runs the command of the clone. To make the artistools command available outside the clone, also run `uv tool install --editable '.[extras]'`.

As an alternative, use pip in place of uv. These commands install artistools and the development tools into the active Python environment:

```sh
pip install --group dev --editable '.[extras]'
prek install
```

## Tests and checks

Most tests read simulation data that the repository does not contain. The setup script replaces `tests/data/testmodel`, thus keep no files of your own there. This command gets the data:

```sh
(cd tests/data && bash setuptestdata.sh)
```

Run these checks from the root of the clone before a commit. Give pytest the folder of the code that you changed, e.g. `artistools/spectra`.

```sh
uv run -- ruff format
uv run -- ruff check --no-fix
uv run -- pyrefly check
uv run -- ty check
uv run -- python -m pytest artistools/spectra
```

The two type checkers, pyrefly and ty, must both give no errors. The file `.github/workflows/pytest.yml` defines the checks of the continuous integration (CI). `prek install` adds the hooks of `.pre-commit-config.yaml` to git, and CI also runs these hooks.

## Build the documentation

Run these commands in the root of the clone, after the command that gets the test data:

```sh
uv run --all-extras --group docs -- python docs/make_examples.py
uv run --all-extras --group docs -- sphinx-build -W docs docs/_build
```

Then open `docs/_build/index.html`. After you change the text of a page, run only the last command again. After you add or change a command that has an output below it, run the two commands again.

Use Python 3.14 or a later version for the build, as Read the Docs does. On Python 3.13, the Python reference gives the full module name of each type, e.g. `pathlib._local.Path`.

The documentation has three sources:

- A page in `docs` that is a Markdown file, e.g. `docs/glossary.md`.
- A page that `docs/generatepages.py` writes from the code at each build, e.g. the page of each command and the Python reference. Change the help text or the docstring in the code, and not the page.
- An output in `docs/examples` that `docs/make_examples.py` writes. A page gives a command in a `sh` block, then the figure or the text file of `docs/examples` directly below it. The script runs that command in `tests/data` and writes that file. Thus a new figure needs only the command and the image line in the page. A long command can have a backslash at the end of each line except the last one.

The images of the windows of `--interactive` need PySide6, which `--all-extras` installs. On Linux, Qt also needs the system library `libEGL`. If a window does not open, the script writes an image with the reason, and the build continues.

The test `test_documentation_commands_parse` parses each `artistools` command of a `sh` block in the pages and in `README.md`. Thus a page cannot name an argument that a later commit takes away.
