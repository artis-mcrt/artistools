"""Write the pages of the documentation that come from the code of artistools.

Sphinx loads this file as an extension, and setup writes the pages before Sphinx reads the folder. The pages are:

- commands.md and one page in commands/ for each command of subcommandtree;
- api.md, with the signature and the docstring of each name in the tables of python.md;
- generated/gallery.md, with the figures that make_examples.py made from the examples of the plot commands;
- generated/directionbins.md, with the angles of each direction bin;
- generated/deprecated.md, with each deprecated name and the name that replaces it.
"""

import ast
import inspect
import json
import re
import shlex
import sys
import typing as t
from pathlib import Path

import artistools as at
from artistools.commands import COMMANDGROUPS
from artistools.commands import CommandSpec
from artistools.commands import EXAMPLES_HEADING
from artistools.commands import GROUPHELPTEXT
from artistools.commands import subcommandtree
from artistools.help import get_command_parser
from artistools.misc import get_costheta_bins
from artistools.misc import get_phi_bins
from artistools.misc import get_viewingdirection_phibincount

if t.TYPE_CHECKING:
    from collections.abc import Generator

    from artistools.commands import CommandTree

DOCS_FOLDER = Path(__file__).resolve().parent

# the page of a command links to the guide of that command
GUIDES: t.Final = {
    "plotspectra": "guide-spectra",
    "plotlightcurves": "guide-lightcurves",
    "plotestimators": "guide-estimators",
}

# the characters that Markdown reads as markup in the text of a docstring
MARKDOWN_SPECIAL_PATTERN = re.compile(r"([\\`*_<>\[\]#|~$])")

# A line of a docstring with a line of dashes below it. Markdown reads the two lines as a heading of the page
UNDERLINED_TITLE_PATTERN = re.compile(r"^(\S.*)\n[ \t]*[-=]{2,}[ \t]*$", re.MULTILINE)


def write_if_changed(page: Path, text: str) -> None:
    """Write a page only if the text is different, because Sphinx reads a file again after each write."""
    page.parent.mkdir(exist_ok=True)
    if not page.is_file() or page.read_text(encoding="utf-8") != text:
        page.write_text(text, encoding="utf-8")


def iter_visible_commands(name: str, node: "CommandSpec | CommandTree") -> "Generator[tuple[str, CommandSpec]]":
    """Yield (full name, spec) for each command that the help lists at or below one node of the tree."""
    if isinstance(node, CommandSpec):
        if not node.hidden:
            yield name, node
    else:
        for subname, subnode in node.items():
            yield from iter_visible_commands(f"{name} {subname}", subnode)


def get_gallery() -> dict[tuple[str, str], str]:
    """Return the figure of each example that make_examples.py ran, keyed by (command, arguments).

    A build with no run of make_examples.py has no figures, and the pages then show the commands alone.
    """
    galleryfile = DOCS_FOLDER / "examples" / "gallery.json"
    if not galleryfile.is_file():
        return {}

    return {
        (entry["command"], entry["arguments"]): entry["figure"]
        for entry in json.loads(galleryfile.read_text(encoding="utf-8"))
        if entry["figure"] is not None
    }


# a code block of the site shows this number of characters with no horizontal scroll
CODE_WIDTH = 88


def wrap_at_commas(line: str) -> list[str]:
    """Return a long line of the help text as lines of CODE_WIDTH characters, with each break after a comma.

    argparse does not wrap the list of the choices of an argument, e.g. {none,min-1.5-cellwidths,...}, which has
    no space.
    """
    if len(line) <= CODE_WIDTH or "," not in line:
        return [line]

    indent = " " * (len(line) - len(line.lstrip()) + 8)
    lines = [""]
    for part in line.split(","):
        # the 2 characters are the comma before the part and the comma that ends the line at a break
        if lines[-1] and len(lines[-1]) + len(part) + 2 > CODE_WIDTH:
            lines[-1] += ","
            lines.append(indent + part.lstrip())
        else:
            lines[-1] += f",{part}" if lines[-1] else part

    return lines


def get_help_text(name: str) -> str:
    """Return the text of --help of one command, without its examples, because the page shows them above the help."""
    # a default can hold the home folder of the computer that builds the site
    helptext = get_command_parser(name.split()).format_help().replace(str(Path.home()), "~")
    helptext = helptext.split(f"\n{EXAMPLES_HEADING}", maxsplit=1)[0].rstrip()
    return "\n".join(wrapped for line in helptext.splitlines() for wrapped in wrap_at_commas(line))


def get_example_command(name: str, arguments: str) -> str:
    """Return the command of one example, with a backslash at each line break of a long command."""
    words = ["artistools", *name.split(), *(shlex.quote(word) for word in shlex.split(arguments))]
    lines = [""]
    for word in words:
        if lines[-1] and len(lines[-1]) + len(word) + 3 > CODE_WIDTH:
            lines[-1] += " \\"
            lines.append(f"    {word}")
        else:
            lines[-1] += f" {word}" if lines[-1] else word

    return "\n".join(lines)


def get_example_lines(
    name: str, spec: CommandSpec, gallery: dict[tuple[str, str], str], figureprefix: str
) -> list[str]:
    """Return the Markdown lines of the examples of one command, each with its figure if the gallery has one."""
    lines: list[str] = []
    for arguments, description in spec.examples:
        lines += ["```sh", f"# {description}", get_example_command(name, arguments), "```", ""]
        if (figure := gallery.get((name, arguments))) is not None:
            lines += [f"![The figure of the example: {description}]({figureprefix}{figure})", ""]

    return lines


def get_command_page(name: str, spec: CommandSpec, gallery: dict[tuple[str, str], str]) -> str:
    """Return the Markdown text of the page of one command."""
    lines = [f"# {name}", "", spec.get_description(), ""]
    othernames = [f"`artistools {' '.join([*name.split()[:-1], alias])}`" for alias in spec.aliases]
    if spec.script:
        othernames.append(f"`{spec.script}`")
    if othernames:
        lines += [f"Other names of this command: {', '.join(othernames)}.", ""]
    if name in GUIDES:
        lines += [f"The [guide of {name}](../{GUIDES[name]}.md) gives the options for each task.", ""]

    if spec.examples:
        lines += ["## Examples", ""]
        if any("." in shlex.split(arguments) for arguments, _ in spec.examples):
            lines += ["A path of `.` reads the model in the working folder.", ""]
        if any((name, arguments) in gallery for arguments, _ in spec.examples):
            folder = spec.exampletestfolder
            lines += [f"Each figure shows the output of the example for the test model `{folder}`.", ""]
        lines += get_example_lines(name, spec, gallery, "../examples/")

    return "\n".join([*lines, "## Arguments", "", "```text", get_help_text(name), "```", ""])


def get_grouped_commands() -> list[tuple[str, list[str], list[tuple[str, CommandSpec]]]]:
    """Return (heading, top-level names, visible commands) for each heading of COMMANDGROUPS that has commands.

    --help lists a command under the last heading if no tuple of COMMANDGROUPS names that command. The pages use the
    same rule, thus each command of subcommandtree is on the commands page and in the gallery.
    """
    lastheading = list(COMMANDGROUPS)[-1]
    groupofcommand = {name: heading for heading, names in COMMANDGROUPS.items() for name in names}
    groups: list[tuple[str, list[str], list[tuple[str, CommandSpec]]]] = []
    for heading in COMMANDGROUPS:
        members = [name for name in subcommandtree if groupofcommand.get(name, lastheading) == heading]
        commands = [command for name in members for command in iter_visible_commands(name, subcommandtree[name])]
        if commands:
            groups.append((heading, members, commands))

    return groups


def write_command_pages() -> None:
    """Write commands.md, which lists the commands, and one page in commands/ for each command."""
    gallery = get_gallery()
    lines = [
        "# Commands",
        "",
        "Each command is a subcommand of `artistools`, and `at` is a short name for `artistools`.",
        "Run `artistools` with no arguments to get the list of the commands.",
        "Give `-h` to a command for a summary of its arguments, or `--help` for the full help and the examples.",
        "",
        "Each command has a page that gives its examples and its arguments.",
        "",
    ]
    pagenames: list[str] = []
    for heading, members, commands in get_grouped_commands():
        lines += [f"## {heading}", ""]
        lines += [GROUPHELPTEXT[name] + "\n" for name in members if name in GROUPHELPTEXT]
        lines += ["| Command | Other names | Description |", "| --- | --- | --- |"]
        for name, spec in commands:
            pagename = name.replace(" ", "-")
            pagenames.append(pagename)
            lines.append(f"| [{name}](commands/{pagename}.md) | {', '.join(spec.aliases)} | {spec.helptext} |")
            write_if_changed(DOCS_FOLDER / "commands" / f"{pagename}.md", get_command_page(name, spec, gallery))

        lines.append("")

    lines += ["```{toctree}", ":hidden:", "", *(f"commands/{pagename}" for pagename in pagenames), "```", ""]
    write_if_changed(DOCS_FOLDER / "commands.md", "\n".join(lines))

    # Sphinx gives a warning for a page that no table of contents names, e.g. the page of a deleted command
    for page in (DOCS_FOLDER / "commands").glob("*.md"):
        if page.stem not in pagenames:
            page.unlink()


def write_gallery_page() -> None:
    """Write generated/gallery.md, which shows each example of a plot command that has a figure."""
    gallery = get_gallery()
    lines: list[str] = []
    for _, _, commands in get_grouped_commands():
        for name, spec in commands:
            if not any((name, arguments) in gallery for arguments, _ in spec.examples):
                continue

            pagename = name.replace(" ", "-")
            intro = (
                f"{spec.get_description()} The test model is `{spec.exampletestfolder}`."
                f" The [page of {name}](commands/{pagename}.md) gives the arguments."
            )
            lines += [f"### {name}", "", intro, ""]
            figurespec = CommandSpec(
                spec.module, examples=tuple(example for example in spec.examples if (name, example[0]) in gallery)
            )
            lines += get_example_lines(name, figurespec, gallery, "examples/")

    write_if_changed(DOCS_FOLDER / "generated" / "gallery.md", "\n".join(lines))


def get_documented_names() -> list[str]:
    """Return the names in the tables of python.md, e.g. at.spectra.scan_spectra."""
    return re.findall(r"^\| `(at\.[\w.]+)` \|", (DOCS_FOLDER / "python.md").read_text(encoding="utf-8"), re.MULTILINE)


def get_signature(obj: object) -> inspect.Signature:
    """Return the signature of a function, with each annotation as the text of the source if Python can give it."""
    assert callable(obj)
    if sys.version_info >= (3, 14):
        import annotationlib

        return inspect.signature(obj, annotation_format=annotationlib.Format.STRING)

    return inspect.signature(obj)


def format_annotation(annotation: object) -> str:
    """Return an annotation as the text of the source. Python 3.13 gives the object of an annotation."""
    return annotation if isinstance(annotation, str) else inspect.formatannotation(annotation)


def format_parameter(parameter: inspect.Parameter) -> str:
    """Return one parameter as Python code, e.g. modelpath: Path | str = '.'."""
    text = parameter.name
    if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
        text = f"*{text}"
    elif parameter.kind is inspect.Parameter.VAR_KEYWORD:
        text = f"**{text}"
    if parameter.annotation is not inspect.Parameter.empty:
        text += f": {format_annotation(parameter.annotation)}"
    if parameter.default is not inspect.Parameter.empty:
        text += f" = {parameter.default!r}"

    return text


def format_signature(name: str, obj: object) -> str:
    """Return the call of a function as Python code, with one parameter on each line if the call is long."""
    signature = get_signature(obj)
    returntext = (
        ""
        if signature.return_annotation is inspect.Signature.empty
        else f" -> {format_annotation(signature.return_annotation)}"
    )
    parameters: list[str] = []
    lastkind = None
    for parameter in signature.parameters.values():
        # the bare star shows that each later parameter takes a keyword
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY and lastkind not in {
            inspect.Parameter.KEYWORD_ONLY,
            inspect.Parameter.VAR_POSITIONAL,
        }:
            parameters.append("*")
        parameters.append(format_parameter(parameter))
        lastkind = parameter.kind

    oneline = f"{name}({', '.join(parameters)}){returntext}"
    if len(oneline) <= 88:
        return oneline

    return "\n".join([f"{name}(", *(f"    {parameter}," for parameter in parameters), f"){returntext}"])


def write_api_page() -> None:
    """Write api.md, which gives the signature and the docstring of each name in the tables of python.md."""
    lines = [
        "# Python reference",
        "",
        "This page gives the signature and the description of each function in the tables of",
        "[Use from Python](python.md).",
        "`at` is the name of the package after `import artistools as at`, `pl` is polars, and `np` is numpy.",
        "",
        "artistools has no stable Python interface, thus a later release can change a function.",
        "The page [Changes](changes.md) gives each deprecated name and the name that replaces it.",
        "",
    ]
    for name in get_documented_names():
        obj: object = at
        for part in name.split(".")[1:]:
            obj = getattr(obj, part)

        docstring = inspect.getdoc(obj)
        assert docstring, f"{name} has no docstring"
        lines += [
            f"## `{name}`",
            "",
            "```python",
            format_signature(name, obj),
            "```",
            "",
            UNDERLINED_TITLE_PATTERN.sub(r"**\1**\n", MARKDOWN_SPECIAL_PATTERN.sub(r"\\\1", docstring)),
            "",
        ]

    write_if_changed(DOCS_FOLDER / "api.md", "\n".join(lines))


def write_direction_bin_tables() -> None:
    """Write generated/directionbins.md, with the cos θ range and the ϕ range of each index of a direction bin."""
    _, _, costhetalabels = get_costheta_bins(usedegrees=False)
    _, _, thetalabels = get_costheta_bins(usedegrees=True)
    _, _, philabels = get_phi_bins(usedegrees=False)
    _, _, phidegreelabels = get_phi_bins(usedegrees=True)
    nphibins = get_viewingdirection_phibincount()
    lines = [
        "| cos θ index | Direction bins | cos θ | θ |",
        "| --- | --- | --- | --- |",
        *(
            f"| {index} | {index * nphibins} to {(index + 1) * nphibins - 1} | {costhetalabel} | {thetalabel} |"
            for index, (costhetalabel, thetalabel) in enumerate(zip(costhetalabels, thetalabels, strict=True))
        ),
        "",
        "| ϕ index | ϕ | ϕ in degrees |",
        "| --- | --- | --- |",
        *(
            f"| {index} | {philabel} | {phidegreelabel} |"
            for index, (philabel, phidegreelabel) in enumerate(zip(philabels, phidegreelabels, strict=True))
        ),
        "",
    ]
    write_if_changed(DOCS_FOLDER / "generated" / "directionbins.md", "\n".join(lines))


def get_deprecated_names() -> list[tuple[str, str, str]]:
    """Return (module, deprecated name, message) for each function with the decorator warnings.deprecated.

    The function reads the source and imports no module, because a module can need an optional package.
    """
    packagefolder = Path(at.__file__).parent
    names: list[tuple[str, str, str]] = []
    for sourcefile in sorted(packagefolder.rglob("*.py")):
        if sourcefile.name.startswith("test_"):
            continue

        module = ".".join(("artistools", *sourcefile.relative_to(packagefolder).with_suffix("").parts))
        functions = [
            node
            for node in ast.walk(ast.parse(sourcefile.read_text(encoding="utf-8")))
            if isinstance(node, ast.FunctionDef)
        ]
        names += [
            (module.removesuffix(".__init__"), function.name, str(decorator.args[0].value))
            for function in functions
            for decorator in function.decorator_list
            if isinstance(decorator, ast.Call)
            and ast.unparse(decorator.func) == "warnings.deprecated"
            and isinstance(decorator.args[0], ast.Constant)
        ]

    return names


def write_deprecated_names() -> None:
    """Write generated/deprecated.md, a table of each deprecated name and the name that replaces it."""
    lines = ["| Module | Deprecated name | Name to use |", "| --- | --- | --- |"]
    for module, name, message in get_deprecated_names():
        # each message has the form "<old> is deprecated. Use <new>.", and more text can come after the new name
        replacement = re.search(r" Use ([\w.]*\w)", message)
        assert replacement is not None, f"The message of {module}.{name} does not name the replacement: {message}"
        lines.append(f"| `{module}` | `{name}` | `{replacement[1]}` |")

    write_if_changed(DOCS_FOLDER / "generated" / "deprecated.md", "\n".join([*lines, ""]))


def setup(app: object) -> dict[str, bool]:  # ruff:ignore[unused-function-parameter]
    """Write each page before Sphinx reads the folder of the pages."""
    # argparse takes the name of the program for the usage line from sys.argv, which names sphinx-build here
    programname = sys.argv[0]
    sys.argv[0] = "artistools"
    try:
        write_command_pages()
    finally:
        sys.argv[0] = programname

    write_gallery_page()
    write_api_page()
    write_direction_bin_tables()
    write_deprecated_names()

    return {"parallel_read_safe": True, "parallel_write_safe": True}
