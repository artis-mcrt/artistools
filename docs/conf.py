"""Sphinx configuration for the artistools documentation."""

import os
import sys
from importlib.metadata import version as get_version
from pathlib import Path

project = "artistools"
author = "Luke J. Shingles and the ARTIS Collaboration"
project_copyright = "2017-%Y, the ARTIS Collaboration"
release = get_version("artistools")
version = release

# generatepages.py is beside this file. It writes the pages that come from the code, e.g. the page of each command.
# argparse wraps the help text of these pages to the terminal width, and it colours the help text for a terminal.
sys.path.insert(0, str(Path(__file__).parent))
os.environ["COLUMNS"] = "80"
os.environ["NO_COLOR"] = "1"

extensions = ["myst_parser", "sphinx_copybutton", "generatepages"]

# All pages are MyST Markdown. Sphinx reads no docstring, thus the documentation contains no reStructuredText.
source_suffix = {".md": "markdown"}
# a file in the folder "generated" is a part of a page, which the page includes
exclude_patterns = ["_build", "generated"]

myst_heading_anchors = 3
# smartquotes changed the two hyphens of a flag in a description to an en dash, e.g. --timedays, and such a flag is
# not an argument. It also gave curly quotes to the values in the docstrings of the Python reference
smartquotes = False
# a definition list gives the terms of glossary.md
myst_enable_extensions = ["deflist"]

# The canonical link of a page names the version that a search engine must show.
# A search engine then shows that version alone.
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")

# The "Edit this page" link of each page points at the branch or the tag that Read the Docs builds.
# A build of a pull request gives the number of the request, which is not a branch.
# The link then points at the main branch.
source_branch = os.environ.get("READTHEDOCS_GIT_IDENTIFIER", "main")
if os.environ.get("READTHEDOCS_VERSION_TYPE") == "external":
    source_branch = "main"

html_theme = "furo"
html_title = f"artistools {release}"
html_theme_options = {
    "source_repository": "https://github.com/artis-mcrt/artistools/",
    "source_branch": source_branch,
    "source_directory": "docs/",
}

# The version "latest" describes the main branch, which can have a command or an option that the release does not have.
if os.environ.get("READTHEDOCS_VERSION") == "latest":
    html_theme_options["announcement"] = (
        "These pages describe the main branch of artistools. For the latest release, read"
        ' <a href="https://artistools.readthedocs.io/en/stable/">the stable version</a>.'
    )
