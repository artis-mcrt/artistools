"""ARTIS model folder information: input parameters, job folders, and MPI rank mappings."""

import contextlib
import dataclasses as dc
import itertools
import math
import os
import re
import sys
import typing as t
import warnings
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import polars as pl

from artistools.constants import km_to_cm
from artistools.misc.console import add_help_note
from artistools.misc.console import print_detail
from artistools.misc.console import print_warning
from artistools.misc.fileio import COMPRESSED_EXTENSIONS
from artistools.misc.fileio import firstexisting
from artistools.misc.fileio import firstexisting_or_none
from artistools.misc.fileio import get_decompress_errors
from artistools.misc.fileio import get_decompress_open
from artistools.misc.fileio import get_text_compression
from artistools.misc.fileio import natural_sort_key
from artistools.misc.fileio import normalised_lines
from artistools.misc.fileio import polars_error_note
from artistools.misc.fileio import polars_source_open
from artistools.misc.fileio import read_wsv
from artistools.misc.fileio import readnoncommentline
from artistools.misc.fileio import without_compressed_extension
from artistools.misc.fileio import zopen
from artistools.misc.modelpaths import clear_at_reload
from artistools.misc.modelpaths import folder_is_artis_model
from artistools.misc.modelpaths import modelpath_cache
from artistools.misc.modelpaths import path_is_codecomparison
from artistools.misc.modelpaths import resolve_modelpath
from artistools.misc.modelpaths import subfolder_belongs_to_model
from artistools.misc.parquetcache import get_file_identity
from artistools.misc.parquetcache import get_file_state
from artistools.misc.parquetcache import MTIME_TOLERANCE_S
from artistools.misc.parquetcache import rankbatch_parquet_staleness
from artistools.misc.parquetcache import read_parquet_cache_metadata
from artistools.misc.parquetcache import temporary_parts_folder
from artistools.misc.parquetcache import write_parquet_atomic
from artistools.misc.remote import check_local_path
from artistools.misc.remote import is_remote_path
from artistools.misc.remote import on_model_host

if t.TYPE_CHECKING:
    import io
    from collections.abc import Mapping


@on_model_host
def get_vpkt_config(modelpath: Path) -> dict[str, t.Any]:
    """Return the virtual packet settings from a model's vpkt.txt."""
    config = parse_vpkt_input(Path(modelpath, "vpkt.txt").read_text(encoding="utf-8"))

    # ARTIS runs one full-opacity spectrum per observer when the file gives no exclusion list
    z_excludelist = config.opacityexclusions or [0]

    return {
        "nobsdirections": len(config.directions_costheta_phi),
        "cos_theta": [costheta for costheta, _ in config.directions_costheta_phi],
        "phi": [phi for _, phi in config.directions_costheta_phi],
        "nspectraperobs": len(z_excludelist),
        "z_excludelist": z_excludelist,
        "time_limits_enabled": int(config.override_tminmax),
        "initial_time": config.vspec_tmin_in_days,
        "final_time": config.vspec_tmax_in_days,
        # an empty list means the single range of the constants of the ARTIS build, which the file does not give
        "custom_lambda_ranges": config.custom_lambda_ranges,
    }


def get_grid_mapping(modelpath: Path | str) -> tuple[dict[int, list[int]], dict[int, int], bool]:
    """Return the maps from the model cells to the propagation grid cells, and back.

    The two grids can be different, e.g. a 1D input model with a 3D grid.

    Returns a tuple with:
    - dict[modelgridindex] = list of associated propagation cellindices,
    - dict[cellindex] = modelgridindex,
    - bool indicating if the mapping is direct (one-to-one).

    read_grid_mapping takes a Path, and on_model_host keeps a local str model path as a str. Thus a str model path
    becomes a Path first.
    """
    return read_grid_mapping(resolve_modelpath(modelpath))


def read_grid_out(modelpath: Path) -> pl.DataFrame:
    """Return the propagation cells of grid.out in a local model folder, each with the index of its model cell.

    sn3d writes only the propagation cells that have a model cell with matter. sn3d writes grid.out in the model
    folder alone, and a grid.out in a subfolder is of a different model.
    """
    filename = firstexisting("grid.out", tryzipped=True, folder=modelpath, search_subfolders=False)
    with polars_source_open(filename) as source:
        return pl.read_csv(
            source,
            separator=" ",
            has_header=False,
            comment_prefix="#",
            schema={"cellindex": pl.Int32, "modelgridindex": pl.Int32},
            glob=False,
        )


@on_model_host
def read_grid_mapping(modelpath: Path) -> tuple[dict[int, list[int]], dict[int, int], bool]:
    """Return the result of get_grid_mapping for a model path. The read runs on the host of a remote model."""
    dfgrid = read_grid_out(modelpath)
    assoc_cells: dict[int, list[int]] = dict(
        dfgrid
        .group_by("modelgridindex")
        .agg(pl.col("cellindex"))
        .select([pl.col("modelgridindex"), pl.col("cellindex")])
        .iter_rows()
    )

    mgi_of_propcells: dict[int, int] = dict(dfgrid.select([pl.col("cellindex"), pl.col("modelgridindex")]).iter_rows())
    direct_model_propgrid_map = all(
        len(propcells) == 1 and mgi == propcells[0] for mgi, propcells in assoc_cells.items()
    )
    if not direct_model_propgrid_map and dfgrid.height > 0:
        # sn3d gives each cell of a mirrored model two propagation cells, and it applies no mass correction to them
        from artistools.inputmodel import get_modelmeta

        modelmeta = get_modelmeta(modelpath)
        direct_model_propgrid_map = has_mirror_plane(modelmeta) and grid_map_is_direct(dfgrid, modelmeta)

    return assoc_cells, mgi_of_propcells, direct_model_propgrid_map


@clear_at_reload("output")
@modelpath_cache(maxsize=16)
@on_model_host
def get_nu_grid(modelpath: Path) -> npt.NDArray[np.floating]:
    """Return an array of frequencies at which the ARTIS spectra are binned by exspec."""
    specfile = firstexisting(["spec.out", "specpol.out"], folder=modelpath, tryzipped=True)
    with polars_source_open(specfile) as source:
        specdata = pl.read_csv(
            source,
            separator=" ",
            has_header=False,
            skip_rows=1,
            columns=[0],
            new_columns=["nu"],
            extra_columns="ignore",
            glob=False,
        )
    return specdata["nu"].to_numpy()


def shorten_middle(text: str, maxlen: int | None) -> str:
    """Return text of no more than maxlen characters, with the middle replaced by an ellipsis.

    The name of a model folder often carries the name of the model at the start, and the date, the packet count, and the
    machine at the end. Thus a cut of either end alone loses what the reader needs most.
    """
    if maxlen is None or len(text) <= maxlen:
        return text

    if maxlen <= 3:
        return text[:maxlen]

    keep = maxlen - 3
    head = (keep + 1) // 2
    return f"{text[:head]}...{text[len(text) - (keep - head) :]}"


def get_model_name(path: Path | str) -> str:
    """Get the name of an ARTIS model from the path to any file inside it.

    Name will be either from a special plotlabel.txt file if it exists or the enclosing directory name
    """
    path = Path(path)
    if path_is_codecomparison(path):
        return str(path)

    # the cache key holds the absolute path, see ModelpathCache
    return get_model_name_cached(resolve_modelpath(path))


@lru_cache(maxsize=8)
@on_model_host
def get_model_name_cached(abspath: Path) -> str:
    """Return the name of the ARTIS model at an absolute path."""
    modelpath = abspath if abspath.is_dir() else abspath.parent

    try:
        plotlabelfile = Path(modelpath, "plotlabel.txt")
        with plotlabelfile.open(encoding="utf-8") as f:
            return f.readline().strip()
    except FileNotFoundError:
        foldername = Path(modelpath).name
        return shorten_middle(foldername, maxlen=50)


def print_modelpath(modelpath: Path | str) -> None:
    """Print the folder of the model below a heading, as the other plot commands do.

    The name of a model says nothing about the folder that holds it, and a user runs a command over
    many folders. The full path answers that, because "." says nothing when the command runs in the model folder.
    """
    print_detail(f"modelpath: {resolve_modelpath(modelpath)}")


def get_artis_source_text(modelpath: Path | str, filename: str) -> str | None:
    """Return the text of a file in the copy of the ARTIS source in the artis folder of the model, or None."""
    sourcepath = Path(modelpath) / "artis" / filename
    return sourcepath.read_text(encoding="utf-8") if sourcepath.is_file() else None


# a value option, e.g. "constexpr double MINTEMP = 3500.;" or a value on the next line, an option with no value, e.g.
# "constexpr std::optional<double> GAMMA_USE_KAPPA_GREY;", and the start of a function option, e.g.
# "constexpr bool LEVEL_IS_NLTE(int element_z, int ionstage, int level) {"
# C++ also permits a direct initialisation of a value, e.g. "constexpr int MAXITER{4};" or "constexpr int MAXITER(4);".
# The type is the text up to the name, e.g. "std::array<int, 2>" or "const char*". A string literal in a value
# can hold ";", e.g. "a;b", thus the value is a sequence of literals and other characters. A lone "'" is a digit
# separator, e.g. 1'000. The pattern tries the function option before the parenthesis form, because both start with
# "(". The parenthesis form holds no "{", thus a function with a trailing return type is not a value
CPP_LITERAL_PATTERN = r"\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'"
ARTIS_OPTION_PATTERN = re.compile(
    rf"^[ \t]*constexpr\s+(?:enum\s+)?([^=;(\n{{]+?)[\s*&]+(\w+)\s*"
    rf"(\([^)]*\)\s*\{{|\((?:{CPP_LITERAL_PATTERN}|[^;\"{{])*\)\s*;|\{{|=(?:{CPP_LITERAL_PATTERN}|[^;\"])*;|;)",
    re.MULTILINE,
)
# an optional value in a constructor form, e.g. "std::optional<int>{12}" or "std::make_optional(12)"
OPTIONAL_CONSTRUCTOR_PATTERN = re.compile(r"(?:std::optional\s*<.*>|std::make_optional)\s*(\{.*\}|\(.*\))", re.DOTALL)


def get_value_without_outer_brackets(value: str) -> str:
    """Return the value inside one outer pair of braces or parentheses, e.g. "12" for "{12}", or the value itself.

    A list of more than one element, e.g. "{26, 2}" of a std::array, keeps its braces, because the braces are part of
    the value. A comma inside a string literal or inside an inner bracket does not separate two elements. The first
    and the last bracket must be one pair, thus "(a) * (b)" stays as it is.
    """
    if len(value) < 2 or (value[0], value[-1]) not in {("{", "}"), ("(", ")")}:
        return value
    inner = value[1:-1]
    depth = 0
    for char in re.sub(CPP_LITERAL_PATTERN, "", inner):
        if char in "{([":
            depth += 1
        elif char in "})]":
            depth -= 1
        if depth < 0 or (char == "," and depth == 0):
            return value
    return inner.strip()


def get_artis_option_value(typename: str, initialiser: str) -> str:
    """Return the text of the value of an option from its initialiser, in one form for each meaning.

    The initialiser is the text after the name, e.g. "= 12", "{12}", "(12)", "= {12}", or "" for no initialiser. All
    of these forms give "12". A std::optional with no value gives "std::nullopt", e.g. for "", "{}", or "= {}". Any
    other type with no initialiser or with empty brackets gives "{}", its value-initialised state.
    """
    value = get_value_without_outer_brackets(" ".join(initialiser.removeprefix("=").split()))
    is_optional = typename.startswith("std::optional")
    if match := OPTIONAL_CONSTRUCTOR_PATTERN.fullmatch(value):
        is_optional = True
        value = get_value_without_outer_brackets(match.group(1))
    if value in {"", "{}", "()"}:
        return "std::nullopt" if is_optional else "{}"
    return value


def remove_cpp_comments(text: str) -> str:
    """Return the text of C++ source code with no comments, and with each string literal and character literal."""
    # a disabled alternative can be in a comment, and it must not replace the value that ARTIS compiles. A string
    # literal can hold "//", e.g. a URL, thus the pattern finds the literals first and keeps them
    return re.sub(
        rf"{CPP_LITERAL_PATTERN}|/\*.*?\*/|//[^\n]*",
        lambda match: match.group(0) if match.group(0)[0] in "\"'" else "",
        text,
        flags=re.DOTALL,
    )


def parse_artis_options(text: str) -> dict[str, str]:
    """Return each constexpr option of the text of an artisoptions.h and the text of its value.

    A function option gives its parameters and its body. The body of ION_NLEVELS_EXCITED_NLTE can hold an if block,
    thus the body ends at the brace that closes its first brace.
    """
    text = remove_cpp_comments(text)
    options: dict[str, str] = {}
    for match in ARTIS_OPTION_PATTERN.finditer(text):
        typename, name, valuetext = match.groups()
        if valuetext.endswith("{"):
            # a function body or a brace initialiser ends at the brace that closes its first brace
            depth, end = 1, match.end()
            while depth > 0 and end < len(text):
                depth += {"{": 1, "}": -1}.get(text[end], 0)
                end += 1
            if valuetext == "{":
                options[name] = get_artis_option_value(typename.strip(), text[match.start(3) : end])
            else:
                options[name] = " ".join(text[match.start(3) : end].split())
        else:
            options[name] = get_artis_option_value(typename.strip(), valuetext.removesuffix(";"))
    return options


def get_artis_options(modelpath: Path | str) -> dict[str, str]:
    """Return each constexpr option of the artisoptions.h of a model and the text of its value, or an empty dict.

    read_artis_options takes a Path, and on_model_host keeps a local str model path as a str. Thus a str model path
    becomes a Path first.
    """
    return read_artis_options(resolve_modelpath(modelpath))


@on_model_host
def read_artis_options(modelpath: Path) -> dict[str, str]:
    """Return each constexpr option of the artisoptions.h in a model folder and the text of its value.

    The model folder of an ARTIS test holds artisoptions.h. The model folder of a production model holds the ARTIS
    source in the folder artis. For a local test, artis can be a link to the ARTIS repository, which holds a different
    preset. Thus the copy in the model folder comes first. A commented line gives no option. A function option, e.g.
    LEVEL_IS_NLTE, gives its parameters and its body.
    """
    optionspath = next(
        (path for path in (modelpath / "artisoptions.h", modelpath / "artis" / "artisoptions.h") if path.is_file()),
        None,
    )
    if optionspath is None:
        return {}
    return parse_artis_options(optionspath.read_text(encoding="utf-8"))


def get_artis_option(modelpath: Path | str, name: str) -> str | None:
    """Return the value text of one constexpr option of the artisoptions.h of a model, or None."""
    return get_artis_options(modelpath).get(name)


@lru_cache(maxsize=16)
@on_model_host
def get_remote_model_logname(path: Path, label: str | None) -> str:
    """Return the log name of a remote model. The host gives it, and the cache keeps it for each plot of a viewer."""
    return get_model_logname(path, label)


def get_model_logname(path: Path | str, label: str | None = None) -> str:
    """Return the label of an ARTIS model and the name of its folder, for a log message.

    The label comes from the caller (e.g. the --label argument) or from get_model_name.
    """
    path = Path(path)
    if is_remote_path(path):
        return get_remote_model_logname(path, label)
    modelname = get_model_name(path)
    label = label or modelname
    if path_is_codecomparison(path):
        return label

    abspath = path.resolve()
    foldername = (abspath if abspath.is_dir() else abspath.parent).name
    # a label that is the folder name needs no second copy
    return label if label == modelname == foldername else f"{label} (folder {foldername})"


def get_model_format_version(firstline: str, modelfilepath: Path | str) -> int:
    """Return the format version of a model.txt from its first line.

    A version 2 file has the line "format_version 2" as its first line. A version 1 file has no such line.
    """
    tokens = firstline.split("#", 1)[0].split()
    if tokens[:1] != ["format_version"]:
        return 1
    if tokens[1:] != ["2"]:
        msg = (
            f"{modelfilepath}: the format version {' '.join(tokens[1:])!r} is not known. This version of artistools"
            " reads format version 2, and format version 1, which has no format_version line"
        )
        raise ValueError(msg)
    return 2


def parse_npts_line(line: str, modelfilepath: Path | str) -> list[int]:
    """Return the one or two cell counts from the first line of a version 1 model.txt after the comments.

    One number is the cell count. Two numbers are the 2D counts along the cylindrical radius and along
    the z axis. The line can end with an inline comment, as the lines of input.txt do.
    """
    firsttoken = line.split()[:1]
    if firsttoken == ["format_version"]:
        msg = f"{modelfilepath}: the line {line.strip()!r} must be the first line of the file"
        raise ValueError(msg)
    if firsttoken == ["coordinates"]:
        msg = (
            f"{modelfilepath}: the key coordinates needs the line 'format_version 2' as the first line of the file."
            " Write the model again with a current version of artistools"
        )
        raise ValueError(msg)
    cellcounts: list[int] = []
    # a token that is not an integer leaves the list empty, and the error below then names the file
    with contextlib.suppress(ValueError):
        cellcounts = [int(token) for token in line.split("#", 1)[0].split()]
    if len(cellcounts) not in {1, 2}:
        msg = f"The first line of {modelfilepath} after the comments must hold one or two integers, not {line!r}"
        raise ValueError(msg)
    return cellcounts


# The edge lists in the header of a version 2 model.txt, in the sequence of the file. The index of the first axis
# changes fastest in the sequence of the cells. The coordinates spherical2d and spherical3d have format version 2 only
MODEL_EDGE_KEYS: t.Final["Mapping[str, tuple[str, ...]]"] = MappingProxyType({
    "spherical1d": ("vel_r_edges_kmps",),
    "cylindrical2d": ("vel_rcyl_edges_kmps", "vel_z_edges_kmps"),
    "cartesian3d": ("vel_x_edges_kmps", "vel_y_edges_kmps", "vel_z_edges_kmps"),
    "spherical2d": ("vel_r_edges_kmps", "costheta_edges"),
    "spherical3d": ("vel_r_edges_kmps", "costheta_edges", "phi_edges_radians"),
})
MODEL_COORDINATES = tuple(MODEL_EDGE_KEYS)
ALL_MODEL_EDGE_KEYS = tuple(dict.fromkeys(key for edgekeys in MODEL_EDGE_KEYS.values() for key in edgekeys))
SPHERICAL_EDGE_COORDINATES = ("spherical2d", "spherical3d")
# the coordinates that permit the key mirror_plane z=0 of a version 2 model.txt
MIRROR_COORDINATES = ("cylindrical2d", "spherical2d", "spherical3d")
# sn3d and artistools hold these grids with cells of equal width, from -vmax (0 for the cylindrical radius) to vmax
UNIFORM_EDGE_COORDINATES = ("cylindrical2d", "cartesian3d")
# the largest difference of an edge from its place on a grid with cells of equal width, as a fraction of vmax. sn3d
# has the same limit
UNIFORM_EDGE_RTOL = 1e-9
# sn3d accepts the same difference between the last azimuthal edge and 2 pi. A cell in cos(theta) or in phi must be
# wider than this value, because sn3d has a position tolerance at a cell boundary
ANGLE_EDGE_ATOL = 1e-8


def get_model_coordinates(modelmeta: "Mapping[str, t.Any]") -> str:
    """Return the coordinates of a model, which are one of MODEL_COORDINATES.

    The readers of model.txt set the key coordinates. A caller that makes the metadata can give the dimensions
    only, thus 1, 2, and 3 give spherical1d, cylindrical2d, and cartesian3d.
    """
    dimensions = modelmeta.get("dimensions")
    coordinates = modelmeta.get("coordinates")
    if coordinates is None:
        coordinates_of_dimensions = {1: "spherical1d", 2: "cylindrical2d", 3: "cartesian3d"}
        if dimensions not in coordinates_of_dimensions:
            msg = f"dimensions must be 1, 2, or 3, not {dimensions}"
            raise ValueError(msg)
        return coordinates_of_dimensions[dimensions]

    if coordinates not in MODEL_COORDINATES:
        msg = f"The coordinates {coordinates!r} are not known. The choices are {', '.join(MODEL_COORDINATES)}"
        raise ValueError(msg)
    if dimensions is not None and dimensions != int(coordinates[-2]):
        msg = f"The coordinates {coordinates} do not agree with dimensions = {dimensions}"
        raise ValueError(msg)
    return coordinates


def has_mirror_plane(modelmeta: "Mapping[str, t.Any]") -> bool:
    """Return whether a model has mirror symmetry in the plane z = 0 (the key mirror_plane z=0 of model.txt).

    The model then holds the cells with z >= 0, and each cell also fills its mirror cell with z <= 0. Thus the volume
    and the mass of a cell are two times the values of the half cell. The z axis of a cylindrical2d model starts at 0,
    and the polar axis of a spherical model ends at pi / 2.
    """
    return modelmeta.get("mirror_plane") == "z=0"


def get_mirrored_modelgridindex_of_propcell(cellindex: pl.Expr, modelmeta: "Mapping[str, t.Any]") -> pl.Expr:
    """Return the model grid index of a propagation cell of sn3d for a mirrored model on its own grid type.

    The propagation grid has the cells of both halves, thus two times the cells of the model on the mirror axis: z of
    a cylindrical model and cos(theta) of a spherical model. The index of the first axis changes fastest in both
    indices. The model counts the cells of the mirror axis from the plane z = 0, and the propagation grid counts them
    from the -z side.
    """
    axisnames = ("rcyl", "z") if get_model_coordinates(modelmeta) == "cylindrical2d" else ("r", "costheta")
    count0, halfcount = (int(modelmeta[f"ncoordgrid{axisname}"]) for axisname in axisnames)
    index0 = cellindex % count0
    propindex1 = (cellindex // count0) % (2 * halfcount)
    index2 = cellindex // (count0 * 2 * halfcount)
    halfindex1 = pl.when(propindex1 >= halfcount).then(propindex1 - halfcount).otherwise(halfcount - 1 - propindex1)
    return index0 + count0 * (halfindex1 + halfcount * index2)


def get_grid_max_radial_velocity_cmps(modelmeta: "Mapping[str, t.Any]") -> float:
    """Return the largest radial velocity of the model grid [cm/s].

    A spherical grid ends at vmax. A corner of a cylindrical grid is at sqrt(2) vmax, and a corner of a
    Cartesian grid is at sqrt(3) vmax.
    """
    cornerfactor = {"cylindrical2d": math.sqrt(2.0), "cartesian3d": math.sqrt(3.0)}
    return float(modelmeta["vmax_cmps"]) * cornerfactor.get(get_model_coordinates(modelmeta), 1.0)


def grid_out_gives_direct_map(modelpath: Path, modelmeta: "Mapping[str, t.Any]") -> bool:
    """Return True if grid.out of a local model folder gives each propagation cell its own model cell.

    sn3d opens grid.out in each job before it writes the cells, thus a job that stops early can leave an empty file.
    Such a file, and a file that the reader cannot read, give False, which is the safe value. A mirrored model has
    two propagation cells for each model cell, one in each half.
    """
    try:
        dfgrid = read_grid_out(modelpath)
    except FileNotFoundError:
        return False
    except (OSError, pl.exceptions.PolarsError, *get_decompress_errors()) as exc:
        print_warning(f"The command cannot read the grid.out of {modelpath}, thus it takes a Cartesian grid: {exc}")
        return False
    return grid_map_is_direct(dfgrid, modelmeta)


def grid_map_is_direct(dfgrid: pl.DataFrame, modelmeta: "Mapping[str, t.Any]") -> bool:
    """Return True if the rows of grid.out give each propagation cell its own model cell.

    A mirrored model has two propagation cells for each model cell, one in each half. A table with no row gives False.
    """
    modelgridindexofpropcell = (
        get_mirrored_modelgridindex_of_propcell(pl.col("cellindex"), modelmeta)
        if has_mirror_plane(modelmeta)
        else pl.col("cellindex")
    )
    isdirectmap = dfgrid.select((pl.col("modelgridindex") == modelgridindexofpropcell).all(ignore_nulls=False)).item()
    return dfgrid.height > 0 and isdirectmap is True


def propagation_grid_is_model_grid(modelpath: Path, modelmeta: "Mapping[str, t.Any]") -> bool:
    """Return True if sn3d propagates the packets of a local model folder on the grid of the model cells.

    A cartesian3d model always has its own grid. GRID_TYPE_OVERRIDE in artisoptions.h gives the grid of the run, and
    sn3d permits only a Cartesian grid in place of the grid of the model. grid.out lists only the cells with matter,
    thus the option applies first. For a value of the option that is not std::nullopt and not a Cartesian grid, and
    without the option, grid.out gives the grid.
    """
    if get_model_coordinates(modelmeta) == "cartesian3d":
        return True
    gridoverride = get_artis_option(modelpath, "GRID_TYPE_OVERRIDE")
    if gridoverride == "std::nullopt":
        return True
    # a different spelling of the option, e.g. std::optional{GridType::CARTESIAN3D}, can also give a Cartesian grid
    if gridoverride is not None and "CARTESIAN3D" in gridoverride:
        return False
    return grid_out_gives_direct_map(modelpath, modelmeta)


def get_escape_surface_radial_velocity_cmps(modelpath: Path, modelmeta: "Mapping[str, t.Any]") -> float:
    """Return the largest radial velocity of the escape surface of a run [cm/s], which sets the valid range.

    modelpath is a local model folder. The packets escape at the outer edge of the propagation grid. sn3d propagates
    the packets on the grid of the model cells or on a Cartesian grid (GRID_TYPE_OVERRIDE), and
    propagation_grid_is_model_grid gives which. A spherical grid ends at vmax, a corner of a cylindrical grid is at
    sqrt(2) vmax, and a corner of a Cartesian grid is at sqrt(3) vmax.

    With FORCE_SPHERICAL_ESCAPE_SURFACE, sn3d removes the matter of each cell whose centre is outside vmax. A packet
    then escapes when it enters a cell whose nearest point to the centre is outside vmax. The cell that it leaves has
    its nearest point inside vmax, thus the packet is at vmax plus one cell diagonal or less.
    """
    vmax_cmps = float(modelmeta["vmax_cmps"])
    hasmodelgrid = propagation_grid_is_model_grid(modelpath, modelmeta)
    gridcornervmax_cmps = get_grid_max_radial_velocity_cmps(
        modelmeta if hasmodelgrid else {"coordinates": "cartesian3d", "vmax_cmps": vmax_cmps}
    )
    # a spherical propagation grid already ends at vmax, thus FORCE_SPHERICAL_ESCAPE_SURFACE changes nothing there
    isspherical = hasmodelgrid and get_model_coordinates(modelmeta).startswith("spherical")
    if isspherical or get_artis_option(modelpath, "FORCE_SPHERICAL_ESCAPE_SURFACE") != "true":
        return gridcornervmax_cmps
    celldiagonal_cmps = get_propagation_cell_diagonal_cmps(modelpath, modelmeta, hasmodelgrid=hasmodelgrid)
    if celldiagonal_cmps is None:
        print_warning(
            f"artisoptions.h of {modelpath} gives FORCE_SPHERICAL_ESCAPE_SURFACE but no positive integer count of the"
            " propagation cells on each axis. Thus the escape surface is the corner of the propagation grid"
        )
        return gridcornervmax_cmps
    return min(gridcornervmax_cmps, vmax_cmps + celldiagonal_cmps)


def get_propagation_cell_diagonal_cmps(
    modelpath: Path, modelmeta: "Mapping[str, t.Any]", *, hasmodelgrid: bool
) -> float | None:
    """Return the diagonal of a cell of a Cartesian or a cylindrical propagation grid [cm/s], or None.

    The model grid gives the counts of its cells. For a model on a different grid, a Cartesian propagation grid takes
    them from CUBOID_NCOORDGRID_X, _Y, and _Z of artisoptions.h. A spherical grid, an absent count, and a
    count that is not a positive integer give None.
    """
    gridcoordinates = get_model_coordinates(modelmeta) if hasmodelgrid else "cartesian3d"
    # the width of the propagation grid on each axis in units of vmax, and the count of its cells on that axis
    cellcounts: list[tuple[float, t.Any]]
    if gridcoordinates == "cylindrical2d":
        # the z axis of a mirrored model is the half from 0 to vmax
        zwidth = 1.0 if has_mirror_plane(modelmeta) else 2.0
        cellcounts = [(1.0, modelmeta.get("ncoordgridrcyl")), (zwidth, modelmeta.get("ncoordgridz"))]
    elif gridcoordinates == "cartesian3d" and hasmodelgrid:
        cellcounts = [(2.0, modelmeta.get(f"ncoordgrid{axisname}")) for axisname in "xyz"]
    elif gridcoordinates == "cartesian3d":
        cellcounts = [(2.0, get_artis_option(modelpath, f"CUBOID_NCOORDGRID_{axisname}")) for axisname in "XYZ"]
    else:
        return None
    if any(count is None for _, count in cellcounts):
        return None
    try:
        counts = [int(count) for _, count in cellcounts]
    except ValueError:
        # e.g. "2 * N" or the name of a different constant in artisoptions.h
        return None
    if min(counts) <= 0:
        return None
    return float(modelmeta["vmax_cmps"]) * math.sqrt(
        sum((gridwidth / count) ** 2 for (gridwidth, _), count in zip(cellcounts, counts, strict=True))
    )


def require_cartesian3d_model(modelmeta: "Mapping[str, t.Any]", requirement: str, helptext: str) -> None:
    """Raise a ValueError with the help text if the model grid is not 3D Cartesian.

    requirement starts the message and names the option or the command, e.g. "--slice needs". Such a feature reads
    the cell positions on the x, y, and z axes, or the equal width of the cells.
    """
    coordinates = get_model_coordinates(modelmeta)
    if coordinates != "cartesian3d":
        msg = f"{requirement} a model with 3D Cartesian coordinates, and this model has {coordinates} coordinates"
        raise add_help_note(ValueError(msg), helptext)


def validate_model_edges(
    coordinates: str, edgelists: "Mapping[str, Sequence[float] | None]", source: Path | str, mirrored: bool = False
) -> dict[str, list[float]]:
    """Return the cell edges of a version 2 file, with the last azimuthal angle exactly 2 pi.

    edgelists must hold each key of MODEL_EDGE_KEYS for the coordinates, and no other edge key. These are the rules:

    - Each list increases. A list of r, rcyl, or phi starts at exactly 0.
    - costheta_edges holds the cosine of the polar angle from the +z axis, from exactly -1 to exactly 1. The cosine
      is the value that sn3d uses for a polar edge, thus the poles and the plane z = 0 need no tolerance.
    - The last azimuthal angle is 2 pi, to ANGLE_EDGE_ATOL. Each cell in cos(theta) and in phi must be wider than
      ANGLE_EDGE_ATOL.
    - A cylindrical2d or cartesian3d grid has cells of equal width. The lists of x, y, and z are from -vmax to
      vmax, and all the axes have the same vmax. A cartesian3d grid has the same count of cells on each axis.
    - A mirrored model (mirrored = True) holds the cells with z >= 0. Its list of z and its list of cos(theta)
      start at 0.

    source is the file or the caller that the error names.
    """
    if mirrored and coordinates not in MIRROR_COORDINATES:
        msg = (
            f"{source}: a {coordinates} model takes no key mirror_plane. The key applies to"
            f" {', '.join(MIRROR_COORDINATES)} models"
        )
        raise ValueError(msg)
    edgekeys = MODEL_EDGE_KEYS[coordinates]
    missingkeys = [key for key in edgekeys if edgelists.get(key) is None]
    if missingkeys:
        msg = f"{source}: a {coordinates} model needs the cell edges {', '.join(missingkeys)}"
        raise ValueError(msg)
    otherkeys = [key for key in ALL_MODEL_EDGE_KEYS if key not in edgekeys and edgelists.get(key) is not None]
    if otherkeys:
        msg = f"{source}: a {coordinates} model takes no {', '.join(otherkeys)}"
        raise ValueError(msg)

    edges: dict[str, list[float]] = {}
    for key in edgekeys:
        values = edgelists[key]
        assert values is not None
        edges[key] = [float(edge) for edge in values]
    keys_from_minus_vmax = {"vel_x_edges_kmps", "vel_y_edges_kmps", "vel_z_edges_kmps"}
    for key, values in edges.items():
        if len(values) < 2 or not all(math.isfinite(edge) for edge in values):
            msg = f"{source}: {key} must hold two or more finite values"
            raise ValueError(msg)
        if key == "costheta_edges":
            firstcostheta = 0.0 if mirrored else -1.0
            if values[0] != firstcostheta or values[-1] != 1.0:
                msg = (
                    f"{source}: the values of {key} must go from {firstcostheta:g} to 1, not from {values[0]!r} to"
                    f" {values[-1]!r}"
                )
                raise ValueError(msg)
        elif key not in keys_from_minus_vmax and values[0] != 0.0:
            msg = f"{source}: the first value of {key} must be 0, not {values[0]!r}"
            raise ValueError(msg)
        if key == "phi_edges_radians":
            if abs(values[-1] - 2.0 * math.pi) > ANGLE_EDGE_ATOL:
                msg = f"{source}: the last value of {key} must be {2.0 * math.pi!r} (2 pi), not {values[-1]!r}"
                raise ValueError(msg)
            values[-1] = 2.0 * math.pi
        if not all(lower < upper for lower, upper in itertools.pairwise(values)):
            msg = f"{source}: the values of {key} must increase from each value to the next"
            raise ValueError(msg)
        # sn3d has a position tolerance at a cell boundary, and a thinner angular cell gets no packet path
        if key in {"costheta_edges", "phi_edges_radians"} and any(
            upper - lower <= ANGLE_EDGE_ATOL for lower, upper in itertools.pairwise(values)
        ):
            msg = f"{source}: each cell of {key} must be wider than {ANGLE_EDGE_ATOL:g}"
            raise ValueError(msg)

    if coordinates in UNIFORM_EDGE_COORDINATES:
        vmax_kmps = edges[edgekeys[0]][-1]
        for key, values in edges.items():
            firstedge = (
                -vmax_kmps if key in keys_from_minus_vmax and not (mirrored and key == "vel_z_edges_kmps") else 0.0
            )
            uniformedges = np.linspace(firstedge, vmax_kmps, len(values))
            if not np.allclose(values, uniformedges, rtol=0.0, atol=UNIFORM_EDGE_RTOL * vmax_kmps):
                msg = (
                    f"{source}: the values of {key} must have equal steps from {firstedge!r} to {vmax_kmps!r}, which"
                    f" is the last value of {edgekeys[0]}. sn3d and artistools read a {coordinates} grid only with"
                    " cells of equal width and the same vmax on each axis"
                )
                raise ValueError(msg)
        if coordinates == "cartesian3d" and len({len(values) for values in edges.values()}) != 1:
            msg = f"{source}: the lists {', '.join(edgekeys)} must have the same count of values"
            raise ValueError(msg)

    return edges


def get_cell_counts_of_edges(coordinates: str, edges: "Mapping[str, Sequence[float]]") -> dict[str, int]:
    """Return the metadata keys of the cell counts, e.g. ncoordgridrcyl, for the cell edges of a version 2 file."""
    counts = {
        f"ncoordgrid{key.removeprefix('vel_').split('_edges')[0]}": len(edges[key]) - 1
        for key in MODEL_EDGE_KEYS[coordinates]
    }
    # a 1D model has npts_model only, and the reader of a 3D Cartesian model also gives the count of one axis
    if coordinates == "spherical1d":
        return {}
    if coordinates == "cartesian3d":
        counts["ncoordgrid"] = counts["ncoordgridx"]
    return counts


def read_keyword_model_header(
    modelfile: t.IO[str], modelfilepath: Path | str
) -> tuple[dict[str, t.Any], list[str], int, int | None]:
    """Return the metadata, the column names, and two counts for the header of a version 2 model.

    modelfile is at the line after the line "format_version 2". Each header line is a key and its values, and the
    keys can come in any sequence. The key columns gives the column names and ends the header. The function gives a
    warning for a key that it does not know, and it ignores that key. Thus a later version of ARTIS can add a
    key to format version 2. The key headercommentlines of the metadata holds each comment line of the header.

    The first count is the count of the lines read. The second count is the value of the optional key
    cell_line_count, which gives the count of the cell lines. It is None for a header with no such key.
    """
    commentlines: list[str] = []
    keyvalues: dict[str, list[str]] = {}
    linecount = 0
    while "columns" not in keyvalues:
        line = modelfile.readline()
        linecount += 1
        if not line:
            msg = f"{modelfilepath}: the header must end with the key columns, which gives the column names"
            raise ValueError(msg)
        stripped = line.strip()
        if stripped.startswith("#"):
            commentlines.append(stripped.removeprefix("#").removeprefix(" "))
        elif stripped:
            key, *values = line.split("#", 1)[0].split()
            if key in keyvalues:
                msg = f"{modelfilepath}: the header has the key {key} two times"
                raise ValueError(msg)
            keyvalues[key] = values

    def get_floats(key: str) -> list[float]:
        try:
            return [float(token) for token in keyvalues[key]]
        except ValueError:
            msg = f"{modelfilepath}: each value of the key {key} must be a number, not {keyvalues[key]!r}"
            raise ValueError(msg) from None

    knownkeys = (
        "coordinates",
        "cells_per_axis",
        "mirror_plane",
        "t_model_init_days",
        *ALL_MODEL_EDGE_KEYS,
        "cell_line_count",
        "columns",
    )
    for key in keyvalues:
        if key not in knownkeys:
            print_warning(
                f"{modelfilepath}: this version of artistools does not know the key {key} of model.txt, and it"
                " ignores the key"
            )
    for key in ("coordinates", "t_model_init_days"):
        if key not in keyvalues:
            msg = f"{modelfilepath}: the header has no key {key}"
            raise ValueError(msg)

    coordinatetokens = keyvalues["coordinates"]
    if len(coordinatetokens) != 1 or coordinatetokens[0] not in MODEL_COORDINATES:
        msg = (
            f"{modelfilepath}: the key coordinates must have one value. The choices are"
            f" {', '.join(MODEL_COORDINATES)}, not {' '.join(coordinatetokens)!r}"
        )
        raise ValueError(msg)
    coordinates = coordinatetokens[0]
    mirrortokens = keyvalues.get("mirror_plane")
    if mirrortokens is not None and mirrortokens != ["z=0"]:
        msg = f"{modelfilepath}: the key mirror_plane must have the value z=0, not {' '.join(mirrortokens)!r}"
        raise ValueError(msg)

    timevalues = get_floats("t_model_init_days")
    if len(timevalues) != 1 or not timevalues[0] > 0.0 or not math.isfinite(timevalues[0]):
        msg = f"{modelfilepath}: the key t_model_init_days must have one finite value above 0, not {timevalues!r}"
        raise ValueError(msg)

    edges = validate_model_edges(
        coordinates,
        {key: get_floats(key) for key in ALL_MODEL_EDGE_KEYS if key in keyvalues},
        modelfilepath,
        mirrored=mirrortokens is not None,
    )

    columns = keyvalues["columns"]
    positioncolumns = [
        col for col in columns if col.startswith(("pos_", "vel_")) or col in {"logrho", "velocity_outer"}
    ]
    if columns[:2] != ["inputcellid", "rho"] or len(set(columns)) != len(columns) or positioncolumns:
        msg = (
            f"{modelfilepath}: the first two columns of a version 2 file must be inputcellid and rho. Each column"
            " name must be different, and the cell edges of the header replace each position column. The columns"
            f" are {' '.join(columns)!r}"
        )
        raise ValueError(msg)

    cellcounts = [len(edges[key]) - 1 for key in MODEL_EDGE_KEYS[coordinates]]
    npts_model = math.prod(cellcounts)
    # an edge list that lost a value or got one more value gives a different count of cells on its axis
    cellsperaxis = keyvalues.get("cells_per_axis")
    if cellsperaxis is not None and [int(token) if token.isdecimal() else None for token in cellsperaxis] != cellcounts:
        msg = (
            f"{modelfilepath}: the key cells_per_axis gives the cell counts {' '.join(cellsperaxis)!r}, but the cell"
            f" edges give {' '.join(str(count) for count in cellcounts)!r}"
        )
        raise ValueError(msg)
    celllinecount = None
    if "cell_line_count" in keyvalues:
        # a file that lost lines at its end has fewer cell lines than this count, and a cell with no line is empty
        counttokens = keyvalues["cell_line_count"]
        if len(counttokens) != 1 or not counttokens[0].isdecimal() or not 1 <= int(counttokens[0]) <= npts_model:
            msg = (
                f"{modelfilepath}: the key cell_line_count must have one integer from 1 to {npts_model}, which is the"
                f" count of the cells that the cell edges give, not {' '.join(counttokens)!r}"
            )
            raise ValueError(msg)
        celllinecount = int(counttokens[0])

    modelmeta: dict[str, t.Any] = {
        "headercommentlines": commentlines,
        "formatversion": 2,
        "coordinates": coordinates,
        "dimensions": int(coordinates[-2]),
        "t_model_init_days": timevalues[0],
        **edges,
        **get_cell_counts_of_edges(coordinates, edges),
        "vmax_cmps": edges[MODEL_EDGE_KEYS[coordinates][0]][-1] * km_to_cm,
        "npts_model": npts_model,
    }
    if mirrortokens is not None:
        modelmeta["mirror_plane"] = "z=0"
    return modelmeta, columns, linecount, celllinecount


@modelpath_cache(maxsize=8)
@on_model_host
def get_npts_model(modelpath: Path) -> int:
    """Return the number of cells in the model.txt."""
    modelfilepath = (
        Path(modelpath) if Path(modelpath).is_file() else firstexisting("model.txt", folder=modelpath, tryzipped=True)
    )
    with zopen(modelfilepath) as modelfile:
        firstline = modelfile.readline()
        if get_model_format_version(firstline, modelfilepath) == 2:
            return int(read_keyword_model_header(modelfile, modelfilepath)[0]["npts_model"])
        line = firstline if firstline.strip() and not firstline.lstrip().startswith("#") else ""
        return math.prod(parse_npts_line(line or readnoncommentline(modelfile), modelfilepath))


def get_inputfilepath(modelpath: Path | str) -> Path:
    """Return the path to input.txt, raising a helpful error if it does not exist."""
    check_local_path(modelpath)
    inputfilepath = Path(modelpath, "input.txt")
    if not inputfilepath.is_file():
        msg = f"{inputfilepath} does not exist. Is {Path(modelpath).resolve()} an ARTIS model folder?"
        raise FileNotFoundError(msg)
    return inputfilepath


@modelpath_cache(maxsize=8)
@on_model_host
def get_nprocs(modelpath: Path) -> int:
    """Return the number of MPI processes specified in input.txt.

    ARTIS counts only the lines that hold a value, and it keeps comment lines when it rewrites input.txt.
    """
    lines = get_inputfilepath(modelpath).read_text(encoding="utf-8").splitlines()
    valuelines = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
    return int(valuelines[21].split("#")[0].split()[0])


@modelpath_cache(maxsize=8)
@on_model_host
def get_inputparams(modelpath: Path) -> dict[str, t.Any]:
    """Return the parameters that input.txt gives, as a dict.

    The keys are:

    - pre_zseed, the seed of the random numbers if it is above 0. ARTIS makes a random seed for a different value;
    - ntstep, the number of timesteps;
    - itstep and ftstep, the first timestep of the run and the timestep after its last timestep;
    - tmin and tmax (days), the start time and the end time of the timesteps.

    The function does not read the later lines. sn3d ignores the twelve value lines after tmax.

    artistools keeps the dict of the last eight models in memory, and the call writes no cache to the disk. Do not
    change the dict that this function returns. The next caller gets the same object. docs/data.md gives the readers.
    """
    params: dict[str, t.Any] = {}
    with get_inputfilepath(modelpath).open("r", encoding="utf-8") as inputfile:

        def read_values(count: int) -> list[str]:
            # sn3d reads only the values that it needs, thus text can follow them with no "#"
            return readnoncommentline(inputfile).split("#")[0].split()[:count]

        params["pre_zseed"] = int(read_values(1)[0])

        params["ntstep"] = int(read_values(1)[0])

        params["itstep"], params["ftstep"] = (int(x) for x in read_values(2))

        params["tmin"], params["tmax"] = (float(x) for x in read_values(2))

    return params


# a window checks every job folder for each plot, and a model with many restarts has more than 16 of them
@clear_at_reload("estimators")
@modelpath_cache(maxsize=1024)
def get_runfolder_timesteps(folderpath: Path, modelfolder: Path | None = None) -> tuple[int, ...]:
    """Return the sorted timesteps of the estimator files in an ARTIS job folder.

    A restarted run repeats the last timestep of the folder before it, and the result holds that timestep. The cache
    of this function resolves a link in folderpath. Thus a caller that knows the model folder gives it. The default is
    the parent of a job folder, or the folder itself if it is a model folder.
    """
    if modelfolder is None:
        modelfolder = folderpath if folder_is_artis_model(folderpath) else folderpath.parent
    return tuple(read_runfolder_timesteps(folderpath, modelfolder))


def get_current_runfolder_timesteps(folderpath: Path, modelfolder: Path) -> tuple[int, ...]:
    """Return the timesteps of a job folder. Read a folder with no timesteps again after its estimators change.

    get_runfolder_timesteps keeps each result until a reload. ARTIS makes the estimator files at the start of a job,
    and it writes the first timestep later. Thus that cache alone keeps the empty result of a new job folder. A folder
    with no timesteps costs one stat for each call, and one more stat if it holds an estimator file.
    """
    if timesteps := get_runfolder_timesteps(folderpath, modelfolder):
        return timesteps
    try:
        foldermtime_ns = folderpath.stat().st_mtime_ns
        estimatorfile = get_first_estimator_file(folderpath, foldermtime_ns)
        if estimatorfile is None:
            return ()
        timesteps = get_runfolder_timesteps_in_state(
            folderpath, modelfolder, foldermtime_ns, get_file_state(estimatorfile)
        )
    except FileNotFoundError:
        # e.g. the temporary folder of a conversion that is now complete
        return ()
    if timesteps:
        # the first timestep appeared after get_runfolder_timesteps read the folder
        get_runfolder_timesteps.cache_clear()
    return timesteps


@clear_at_reload("estimators")
@lru_cache(maxsize=1024)
def get_first_estimator_file(folderpath: Path, foldermtime_ns: int) -> Path | None:
    """Return the first estimator file or cache of a job folder, or None if the folder holds neither.

    ARTIS writes each timestep to the files of all ranks, thus a change of one file shows a new timestep. A new file
    changes the modification time of the folder, which is a key of the cache. A glob of a folder that the user cannot
    read gives no file and no error, thus the function gives a warning.
    """
    del foldermtime_ns
    try:
        with os.scandir(folderpath) as entries:
            # A backup can have a compression extension. Only a file that the reader uses shows a new timestep.
            names = {entry.name for entry in entries if entry.name.startswith("estim")}
    except PermissionError:
        print_warning(f"The user cannot read the folder {folderpath}, thus artistools reads no estimator file in it")
        return None
    stems = {without_compressed_extension(Path(name)).name for name in names}
    for stem in sorted(stems):
        if re.fullmatch(r"estimators_(?:\d+|allranks)\.out", stem):
            return firstexisting_or_none(stem, folder=folderpath, search_subfolders=False)
    return next(
        (
            folderpath / name
            for name in sorted(names)
            if re.fullmatch(r"(?:estimbatch\d+_\d+_\d+|estimators_allranks)\.out\.parquet", name)
        ),
        None,
    )


@clear_at_reload("estimators")
@lru_cache(maxsize=1024)
def get_runfolder_timesteps_in_state(
    folderpath: Path, modelfolder: Path, foldermtime_ns: int, estimatorfilestate: tuple[int, int, int, int]
) -> tuple[int, ...]:
    """Return the timesteps of a job folder for one state of the folder and its first estimator file."""
    del foldermtime_ns, estimatorfilestate
    return tuple(read_runfolder_timesteps(folderpath, modelfolder))


def read_runfolder_timesteps(folderpath: Path, modelfolder: Path) -> Sequence[int]:
    """Return the sorted timesteps of the estimators of a job folder, with the repeated timestep of a restart."""
    # this import runs at call time, because artistools.estimators imports artistools.misc
    from artistools.estimators import get_allranks_timesteps
    from artistools.estimators import get_batch_caches
    from artistools.estimators import get_current_batch_caches
    from artistools.estimators import get_parquet_timesteps
    from artistools.rustext import estimtimesteps

    if (allranks_timesteps := get_allranks_timesteps(folderpath, modelfolder)) is not None:
        return allranks_timesteps

    # a stale cache can hold fewer timesteps than the text files, e.g. while ARTIS still runs.
    # Thus the function reads only the current caches. If one of the caches is stale, it also reads one file of a rank.
    # One batch can hold fewer timesteps than the others, and a batch of empty cells holds none
    currentcaches = get_current_batch_caches(folderpath)
    cachetimesteps = {timestep for batchcache in currentcaches for timestep in get_parquet_timesteps(batchcache)}
    if currentcaches and len(currentcaches) == len(get_batch_caches(folderpath)):
        return sorted(cachetimesteps)
    # a leftover sibling such as estimators_0000.out.bak sorts before estimators_0000.out.zst, thus
    # the glob alone cannot pick the file. firstexisting_or_none applies the precedence that zopen reads
    # the estimator file of all ranks, estimators_allranks.out, has no rank number and is not a file of a rank
    estimstems = sorted({
        name[: name.index(".out") + len(".out")]
        for name in (path.name for path in Path(folderpath).glob("estimators_*.out*"))
        if ".out" in name and name[len("estimators_") : name.index(".out")].isdigit()
    })
    estimfilepath = next(
        (
            found
            for stem in estimstems
            if (found := firstexisting_or_none(stem, folder=folderpath, tryzipped=True, search_subfolders=False))
            is not None
        ),
        None,
    )
    if estimfilepath is not None:
        # estimtimesteps reads a compressed file that a stopped job cut, as the parser does. Thus such a file stops no
        # command that looks for the job folders
        return sorted(cachetimesteps.union(estimtimesteps(estimfilepath)))

    return sorted(cachetimesteps)


def get_run_subfolders(modelpath: Path | str) -> tuple[Path, ...]:
    """Return the subfolders of a model folder in the order of the runs, and then the model folder.

    A job folder carries the number of the job, thus a lexical order puts a run of 10000001 in front
    of a run of 9876543. The natural order gives the folders in the order of the runs. The result leaves out a
    subfolder that holds a different model or a check of the input files (see subfolder_belongs_to_model).
    """
    return (
        *sorted(
            (child for child in Path(modelpath).iterdir() if child.is_dir() and subfolder_belongs_to_model(child)),
            key=natural_sort_key,
        ),
        Path(modelpath),
    )


def get_runfolders(
    modelpath: Path | str, timesteps: Sequence[int] | npt.NDArray[np.integer] | None = None
) -> Sequence[Path]:
    """Get a list of folders containing ARTIS output files from a modelpath, optionally with a timestep restriction.

    The list holds each folder whose estimator files give at least one timestep, or at least one of the selected
    timesteps. A restarted run repeats the last timestep of the folder before it. The earlier folder can hold that
    timestep with some cells only, because the job stopped during the write. Thus the list holds both folders, and
    scan_estimators keeps one row for each timestep and cell.
    """
    modelfolder = Path(modelpath)
    return [
        folderpath
        for folderpath in get_run_subfolders(modelpath)
        if (heldtimesteps := get_current_runfolder_timesteps(folderpath, modelfolder))
        and (timesteps is None or len(timesteps) == 0 or not set(heldtimesteps).isdisjoint(timesteps))
    ]


def get_mpiranklist(
    modelpath: Path | str, modelgridindex: Iterable[int] | int | None = None, only_ranks_withgridcells: bool = False
) -> Sequence[int]:
    """Get a list of rank ids.

    - modelpath:
        pathlib.Path() to ARTIS model folder
    - modelgridindex:
        give a cell number to only return the rank number that updates this cell (and outputs its estimators)
    - only_ranks_withgridcells:
        set True to skip ranks that only update packets (i.e. that don't update any grid cells/output estimators).
    """

    def all_ranks() -> range:
        if only_ranks_withgridcells:
            return range(
                min(
                    get_nprocs(modelpath),
                    get_mpirankofcell(modelpath=modelpath, modelgridindex=get_npts_model(modelpath) - 1) + 1,
                )
            )
        return range(get_nprocs(modelpath))

    if modelgridindex is None:
        return all_ranks()

    # a comparison of a numpy array with an empty list raises, thus the size of the array decides
    cells = np.fromiter(modelgridindex if isinstance(modelgridindex, Iterable) else [modelgridindex], dtype=np.int64)
    if cells.size == 0 or (cells < 0).any():
        return all_ranks()

    return sorted(set(get_mpiranks_of_cells(modelpath, cells).tolist()))


def get_rank_outputfiles(folderpath: Path, filenameformat: str) -> dict[int, Path]:
    """Return the output file of each MPI rank in a job folder, keyed by rank, e.g. nlte_0001.out.zst for rank 1.

    filenameformat names the file of a rank, e.g. "nlte_{mpirank:04d}.out". One glob gives the names, and the
    precedence of firstexisting then selects one file for each rank: the plain file before a compressed file. A test
    of each name with stat took 3.4 s on Lustre for the 15368 rank files of a run. Each stat there is a request to a
    server.
    """
    prefix, suffix = re.split(r"\{mpirank[^}]*\}", filenameformat)
    files_by_name = {path.name: path for path in folderpath.glob(f"{prefix}*{suffix}*")}
    # ARTIS pads the rank to a minimum width of four, thus a rank of 10000 or more has more digits
    ranks = {
        int(rankstr)
        for rankstr in (name.removeprefix(prefix).split(".")[0] for name in files_by_name)
        if rankstr.isdigit()
    }
    rankfiles: dict[int, Path] = {}
    for rank in sorted(ranks):
        stem = filenameformat.format(mpirank=rank)
        candidates = (stem, *(stem + ext for ext in COMPRESSED_EXTENSIONS))
        if (name := next((name for name in candidates if name in files_by_name), None)) is not None:
            rankfiles[rank] = files_by_name[name]
    return rankfiles


# the number of lines of a rank file that give the types of its columns when a filter keeps no row
FIRST_LINES_FOR_TYPES = 100

# ARTIS writes a row of these files for an event of a packet. Each rank moves packets through all cells, thus each rank
# writes a file, and the file holds rows of any cell
RANK_FILE_PREFIXES_OF_PACKET_EVENTS = ("macroatom_",)

# A read of less text than this size takes the text, thus only a large model gets a cache. At 1e7 lines/s, 1 GiB of
# text takes about 3 s to read
MIN_TEXT_BYTES_FOR_RANK_CACHE = 1024**3

RANK_CACHE_VERSION = 1

# The conversion holds this count of rows of the text in memory, which is about 1.7 GB for seven columns
TEXT_BATCH_ROWS = 30_000_000

# For the NLTE populations of 7 GB of text, level 9 took 6.5 s and level 13 took 32 s, and each cache was 1.33 GB
RANK_CACHE_ZSTD_LEVEL = 9


class RankTextSource(t.NamedTuple):
    """The ranks and the text files of one job folder."""

    ranks: list[int]
    selectedranks: list[int]
    rankfiles: dict[int, Path]
    allranksfile: Path | None

    def get_folder_text_files(self, *, selectscells: bool = False) -> tuple[list[Path], list[int]]:
        """Return the text files for the read and the ranks with no file.

        A read of some cells takes the files of their ranks. A full read takes the file of all ranks
        unless a rank has a newer file. An absent rank file also selects the file of all ranks.
        """
        ranks = self.selectedranks if selectscells else self.ranks
        missingranks = [rank for rank in ranks if rank not in self.rankfiles]
        if self.allranksfile is not None and (
            missingranks
            or (
                not selectscells
                and max((self.rankfiles[rank].stat().st_mtime for rank in ranks), default=0.0)
                <= self.allranksfile.stat().st_mtime
            )
        ):
            return [self.allranksfile], []
        if missingranks:
            return [], missingranks
        return [self.rankfiles[rank] for rank in ranks], []


def get_rank_text_source(
    modelpath: Path, folderpath: Path, filenameformat: str, cachefilename: str | None, selectedcells: Sequence[int] = ()
) -> RankTextSource:
    """Find the ranks of one job and the ranks that write the selected cells.

    A restart can change the rank count in input.txt and the assignments in the model folder.
    The log of rank 0 and the assignments of the job folder give the layout of that job.
    Without these files, the output files and the cache can show ranks above the current count.
    """
    from artistools.logs import get_logged_rank_count

    prefix, suffix = re.split(r"\{mpirank[^}]*\}", filenameformat)
    rankfiles = get_rank_outputfiles(folderpath, filenameformat)
    allranksfile = firstexisting_or_none(
        f"{prefix}allranks{suffix}", folder=folderpath, tryzipped=True, search_subfolders=False
    )
    cachedranks: set[int] = set()
    if cachefilename is not None:
        metadata = read_parquet_cache_metadata(folderpath / cachefilename, RANK_CACHE_VERSION, None)[0]
        if metadata is not None and (rankstamp := metadata.get("textsource_ranks")):
            cachedranks = {int(rank) for rank in rankstamp.split(",")}

    loggedcount = get_logged_rank_count(folderpath)
    assignments = get_rankassignments(folderpath)
    if loggedcount is not None:
        nprocs = loggedcount
    elif assignments is not None:
        nprocs = assignments.height
    else:
        nprocs = max(get_nprocs(modelpath), max(rankfiles, default=-1) + 1, max(cachedranks, default=-1) + 1)
    if assignments is None:
        assignments = get_rankassignments(modelpath)
    hasotherlayout = assignments is not None and assignments.height != nprocs
    if hasotherlayout:
        assignments = None

    packetevents = Path(prefix).name in RANK_FILE_PREFIXES_OF_PACKET_EVENTS
    if packetevents:
        ranks = list(range(nprocs))
    elif assignments is not None:
        countcolumn = "ndo_nonempty" if "ndo_nonempty" in assignments.columns else "ndo"
        ranks = assignments.filter(pl.col(countcolumn) > 0)["rank"].to_list()
    else:
        ranks = list(range(min(nprocs, get_npts_model(modelpath))))
    # Each absent source rank can make the cache the only copy, also after a change of the layout.
    ranks = sorted(cachedranks.union(ranks))
    selectedranks = ranks
    if selectedcells:
        cellranks = get_ranks_of_cells_in_layout(
            np.asarray(selectedcells, dtype=np.int64), get_npts_model(modelpath), assignments, lambda: nprocs
        )
        # With no matching layout, each rank can hold the cell. The filter of the rows selects the cell.
        if not packetevents and not hasotherlayout:
            selectedranks = sorted(set(cellranks.tolist()).intersection(ranks))
    return RankTextSource(ranks, selectedranks, rankfiles, allranksfile)


def read_rank_file_rows(filepath: Path, line_filter: pl.Expr | None = None) -> pl.DataFrame | None:
    """Return the rows of a rank file with the standard names and key types, or None for an empty file."""
    dffile = read_rank_file(filepath, line_filter=line_filter)
    if dffile is None:
        return None
    return dffile.rename({"ionstage": "ion_stage"}, strict=False).with_columns(
        pl.col("modelgridindex").cast(pl.Int64), pl.col("timestep").cast(pl.Int64)
    )


def iter_complete_line_batches(textfile: Path, tempfolder: Path) -> Iterator[pl.DataFrame]:
    """Yield the normalised lines of a text file in batches, without a cut last line, see read_rank_file.

    A cut compressed file stops the read with an error after some batches. The read then continues in a copy of the
    complete lines, at the first line that it did not read.
    """
    completelinecount: int | None = None
    readrows = 0
    try:
        if rank_file_has_cut_line(textfile):
            print_warning(get_cut_line_warning(textfile))
            completelinecount = normalised_lines(textfile).select(pl.len()).collect().item() - 1
        for dflines in (
            normalised_lines(textfile).slice(0, completelinecount).collect_batches(chunk_size=TEXT_BATCH_ROWS)
        ):
            readrows += dflines.height
            yield dflines
    except (OSError, pl.exceptions.ComputeError, pl.exceptions.PanicException, *get_decompress_errors()):
        completepath = tempfolder / "complete_lines.txt"
        if not write_complete_lines_of_cut_file(textfile, completepath):
            raise
        print_warning(get_cut_line_warning(textfile))
        yield from normalised_lines(completepath).slice(readrows).collect_batches(chunk_size=TEXT_BATCH_ROWS)


def iter_allranks_text_batches(textfile: Path, partsfolder: Path) -> Iterator[pl.DataFrame]:
    """Yield the rows of a file of all ranks in batches. The file can be larger than the memory."""
    batchpath = partsfolder / "text_batch.txt"
    dfheader: pl.DataFrame | None = None
    for dflines in iter_complete_line_batches(textfile, partsfolder):
        dfrowlines = dflines if dfheader is not None else dflines.slice(1)
        dfheader = dflines.head(1) if dfheader is None else dfheader
        # a batch of the header alone gives a String column for each value
        if dfrowlines.is_empty():
            continue
        pl.concat([dfheader, dfrowlines]).write_csv(batchpath, include_header=False, quote_style="never")
        if (dfbatch := read_rank_file_rows(batchpath)) is not None:
            yield dfbatch
    batchpath.unlink(missing_ok=True)


def iter_text_batches(textfiles: Sequence[Path], partsfolder: Path) -> Iterator[pl.DataFrame]:
    """Yield the rows of the text files of a job folder in batches of about TEXT_BATCH_ROWS rows."""
    if len(textfiles) == 1 and "allranks" in textfiles[0].name:
        # a text with no complete line gives no batch. The caller then reads the text, and that read gives the warning
        with contextlib.suppress(pl.exceptions.NoDataError):
            yield from iter_allranks_text_batches(textfiles[0], partsfolder)
        return

    pending: list[pl.DataFrame] = []
    pendingrows = 0
    for textfile in textfiles:
        dffile = read_rank_file_rows(textfile)
        if dffile is None or dffile.is_empty():
            continue
        pending.append(dffile)
        pendingrows += dffile.height
        if pendingrows >= TEXT_BATCH_ROWS:
            yield pl.concat(pending, how="vertical_relaxed")
            pending.clear()
            pendingrows = 0
    if pending:
        yield pl.concat(pending, how="vertical_relaxed")


def convert_rank_text_to_parquet(
    textfiles: Sequence[Path],
    parquetfilepath: Path,
    metadata: dict[str, str],
    textstate: tuple[float, int],
    replaces: tuple[int, int] | None,
) -> bool:
    """Write the rows of the text files to a parquet cache in the order of the timesteps and the cells.

    The memory holds one batch of the text or one timestep. The sort is stable, thus the rows of one cell keep the
    order of the text. The function returns False if the text holds no row or changed, and it then writes no cache.
    """
    with temporary_parts_folder(parquetfilepath) as partsfolder:
        partsoftimestep: dict[int, list[Path]] = {}
        dfnorows: pl.DataFrame | None = None
        for dfbatch in iter_text_batches(textfiles, partsfolder):
            dfnorows = pl.concat(
                [dfbatch.clear()] if dfnorows is None else [dfnorows, dfbatch.clear()], how="vertical_relaxed"
            )
            for (timestep,), dftimestep in dfbatch.partition_by("timestep", maintain_order=True, as_dict=True).items():
                assert isinstance(timestep, int)
                parts = partsoftimestep.setdefault(timestep, [])
                parts.append(partsfolder / f"ts{timestep:08d}_part{len(parts):06d}.parquet")
                dftimestep.write_parquet(parts[-1], compression="lz4")

        if dfnorows is None:
            return False

        sortedparts: list[Path] = []
        for timestep in sorted(partsoftimestep):
            sortedparts.append(partsfolder / f"ts{timestep:08d}.parquet")
            pl.concat([pl.read_parquet(part).cast(dfnorows.schema) for part in partsoftimestep[timestep]]).sort(
                "modelgridindex", maintain_order=True
            ).write_parquet(sortedparts[-1], compression="lz4")
            for part in partsoftimestep[timestep]:
                part.unlink()

        if get_rank_text_state(textfiles) != textstate:
            # a job that still runs changed the text, thus the batches can come from different states of the text
            print_warning(
                f"The text of {parquetfilepath.parent} changed during the conversion. This read takes the text"
            )
            return False

        write_parquet_atomic(
            pl.scan_parquet(sortedparts, glob=False),
            parquetfilepath,
            metadata=metadata,
            replaces=replaces,
            compression_level=RANK_CACHE_ZSTD_LEVEL,
        )
    return True


def get_rank_text_state(textfiles: Sequence[Path]) -> tuple[float, int]:
    """Return the newest modification time and the total size of the text files."""
    filestats = [textfile.stat() for textfile in textfiles]
    return max(filestat.st_mtime for filestat in filestats), sum(filestat.st_size for filestat in filestats)


def rank_text_is_older(
    metadata: "Mapping[str, str] | None", textfiles: Sequence[Path], textstate: tuple[float, int]
) -> bool:
    """Check whether the text is older than the cache. Reject shorter text if it can omit data."""
    if metadata is None:
        return False
    mtime, size = textstate
    try:
        stampedmtime = float(metadata["textsource_mtime"])
    except (KeyError, ValueError):
        stampedmtime = math.nan
    if math.isfinite(stampedmtime) and mtime < stampedmtime - MTIME_TOLERANCE_S:
        return True
    stampedsize = metadata.get("textsource_size", "")
    if not stampedsize.isdecimal() or size >= int(stampedsize):
        return False
    if metadata.get("textsource_compression") != get_text_compression(textfiles):
        return False
    # Earlier caches give only the first rank. After a restart, input.txt can give fewer ranks.
    if "textsource_ranks" not in metadata and "allranks" not in textfiles[0].name:
        msg = "The cache gives no list of ranks. The rank files hold less text than the source of the cache"
        raise ValueError(msg)
    return False


def require_complete_rank_text(textfiles: Sequence[Path]) -> None:
    """Protect the cache if a rank file has only a header or ends with a cut line."""
    # One rank can gain more bytes than a different rank lost.
    for path in textfiles:
        with zopen(path, encoding="utf-8") as stream:
            lines = (line for line in stream if line.strip())
            next(lines, None)
            if not next(lines, None) or rank_file_has_cut_line(path):
                msg = f"{path} has no data or ends with a cut line"
                raise ValueError(msg)


def get_rank_text_cache_only_copy_state(
    modelpath: Path, folderpath: Path, filenameformat: str, cachefilename: str
) -> tuple[list[int], bool]:
    """Return each rank with no text file, and whether the text is older than the text of the cache.

    No conversion can make the cache again in each of the two cases. scan_rank_text_cache converts the text of each
    rank with matter, or the file of all ranks. A rank whose cells all hold no matter writes no file. The search of
    the files takes their names, thus a link to an absent file needs a separate test. The reader keeps a cache when
    the text is older than the text of the cache, because older text cannot hold newer data.
    """
    source = get_rank_text_source(modelpath, folderpath, filenameformat, cachefilename)
    textfiles, missingranks = source.get_folder_text_files()
    if not missingranks and len(textfiles) == len(source.ranks):
        missingranks = [rank for rank, textfile in zip(source.ranks, textfiles, strict=True) if not textfile.is_file()]
    if missingranks or not textfiles:
        return missingranks, False
    pqmetadata = read_parquet_cache_metadata(folderpath / cachefilename, RANK_CACHE_VERSION, None)[0]
    if rank_text_is_older(pqmetadata, textfiles, get_rank_text_state(textfiles)):
        return [], True
    require_complete_rank_text(textfiles)
    return [], False


def rank_text_cache_is_readable(folderpath: Path, cachefilename: str | None) -> bool:
    """Return True if a job folder holds a parquet cache of the current format, without a check against the text."""
    if cachefilename is None:
        return False
    return read_parquet_cache_metadata(folderpath / cachefilename, RANK_CACHE_VERSION, None)[1] is None


def scan_rank_text_cache(
    folderpath: Path, cachefilename: str, source: RankTextSource, selectedfiles: Sequence[Path]
) -> pl.LazyFrame | None:
    """Return a scan of the parquet cache of a job folder, or None if the read must take the text.

    A read of some ranks takes the text unless a file is incomplete. A read of less text than
    MIN_TEXT_BYTES_FOR_RANK_CACHE also takes the text if the folder has no cache. A read with no text file takes
    the cache. Text that is older than the text of the cache cannot replace the cache.
    """
    parquetfilepath = folderpath / cachefilename
    if not selectedfiles:
        if remainingfiles := list(source.rankfiles.values()):
            stalereason = rankbatch_parquet_staleness(
                parquetfilepath, RANK_CACHE_VERSION, get_rank_text_state(remainingfiles)[0], textsource_complete=False
            )
            if stalereason is not None:
                print_warning(
                    f"{parquetfilepath} is not a current cache of the text, because {stalereason}. The files of some"
                    " ranks are absent, thus artistools cannot convert the text again and it uses the cache as it is"
                )
        return pl.scan_parquet(parquetfilepath, glob=False)

    textfiles, missingranks = source.get_folder_text_files()
    readstext_of_all_ranks = list(selectedfiles) == textfiles or len(selectedfiles) == len(source.ranks)
    if missingranks or not textfiles:
        return None

    # A concurrent write must not change the cache between the checks and the replacement.
    identity_of_stale_file = get_file_identity(parquetfilepath)
    pqmetadata = read_parquet_cache_metadata(parquetfilepath, RANK_CACHE_VERSION, None)[0]
    checkedfiles = textfiles if readstext_of_all_ranks else selectedfiles
    textsource_mtime, textsize = get_rank_text_state(checkedfiles)
    textsource = without_compressed_extension(checkedfiles[0]).name
    textcompression = get_text_compression(checkedfiles)
    # Compression can change the size without a change of the time.
    comparesize = pqmetadata is not None and pqmetadata.get("textsource_compression") == textcompression
    _, stalereason = read_parquet_cache_metadata(
        parquetfilepath,
        RANK_CACHE_VERSION,
        textsource_mtime,
        textsource=textsource,
        textsource_size=textsize if comparesize else None,
    )
    if pqmetadata is not None:
        try:
            textisolder = readstext_of_all_ranks and rank_text_is_older(
                pqmetadata, textfiles, (textsource_mtime, textsize)
            )
            sametext = pqmetadata.get("textsource") == textsource
            if not readstext_of_all_ranks or (not textisolder and stalereason is not None and sametext):
                require_complete_rank_text(checkedfiles)
        except (ValueError, OSError, EOFError, *get_decompress_errors()) as exc:
            print_warning(f"{parquetfilepath}. {exc}. The read uses the cache")
            return pl.scan_parquet(parquetfilepath, glob=False)
        if textisolder:
            print_warning(
                f"The text in {folderpath} is older than the text of {cachefilename}. The read uses the cache"
            )
            return pl.scan_parquet(parquetfilepath, glob=False)
    if not readstext_of_all_ranks:
        return None

    if stalereason is not None:
        # a stale cache must not stay at its path, because a read serves it after the text is archived
        if identity_of_stale_file is None and textsize < MIN_TEXT_BYTES_FOR_RANK_CACHE:
            return None
        if identity_of_stale_file is not None:
            print(f"  {parquetfilepath} is not a current cache of the text, because {stalereason}")
        print(f"  Write {parquetfilepath} from {len(textfiles)} text files...")
        metadata = {
            "cacheversion": str(RANK_CACHE_VERSION),
            "textsource": textsource,
            "textsource_mtime": str(textsource_mtime),
            "textsource_size": str(textsize),
            "textsource_compression": textcompression,
            "textsource_ranks": ",".join(map(str, source.ranks)),
        }
        if not convert_rank_text_to_parquet(
            textfiles, parquetfilepath, metadata, (textsource_mtime, textsize), identity_of_stale_file
        ):
            return None

    return pl.scan_parquet(parquetfilepath, glob=False)


def read_rank_outputfiles(
    modelpath: Path | str,
    filenameformat: str,
    timestep: int | Sequence[int] | None = None,
    modelgridindex: int | Sequence[int] | None = None,
    cachefilename: str | None = None,
    reducerows: Callable[[pl.LazyFrame], pl.LazyFrame] | None = None,
) -> pl.DataFrame:
    """Read the output files of each MPI rank, e.g. radfield_{mpirank:04d}.out, in the job folders into one DataFrame.

    Each row of the files starts with the timestep and the cell. One or more timesteps and one or more cells select the
    rows, and a negative value selects all of them.

    cachefilename names a parquet cache in each job folder. A read of the text of all ranks in a job folder converts the
    text one time. A later read selects the rows from the cache. The rows of the cache have the order of the timesteps
    and the cells. Thus the rows of a large read can have a different order from the text.

    reducerows makes a smaller frame from the rows of each file or cache, e.g. one row for each element of a cell. The
    memory then never holds all the rows of a large model. The smaller frame must keep the timestep and the cell.
    For a restart, the column sourcerowcount gives the number of original rows that each row represents.

    With the option WRITE_COMBINED_ALLRANK_OUT_FILES, ARTIS writes the rows of all ranks into one file of a job
    folder, e.g. radfield_allranks.out. The script scripts/combine_allrank_out_files.py of ARTIS makes the same file
    from the files of the ranks, and it keeps them by default. A read of some cells takes the files of their ranks,
    because a file of all ranks holds every cell. A read of all cells takes the file of all ranks, unless a file of a
    rank is newer. When the file of a rank is missing, the read also takes the file of all ranks. Each rank writes the
    rows of packet events, e.g. macroatom_{mpirank:04d}.out, for any cell. Thus each read of such a family takes all
    ranks.
    """
    prefix, suffix = re.split(r"\{mpirank[^}]*\}", filenameformat)
    # the format holds a field for the rank, thus a message names the family rather than one file
    filefamily = f"{prefix}*{suffix}"
    cells: list[int] = [modelgridindex] if isinstance(modelgridindex, int) else list(modelgridindex or [])
    # a negative cell number selects all cells
    selectedcells: list[int] = cells if all(mgi >= 0 for mgi in cells) else []
    timesteps: list[int] = [timestep] if isinstance(timestep, int) else list(timestep or [])
    # a negative timestep selects all timesteps
    selectedtimesteps: list[int] = timesteps if all(ts >= 0 for ts in timesteps) else []
    holdspacketevents = Path(prefix).name in RANK_FILE_PREFIXES_OF_PACKET_EVENTS

    # a restart that repeats a timestep can hold a cell that the earlier folder never wrote. Thus each folder that holds
    # a selected timestep counts, and the rows decide below
    heldtimesteps_of_folder = {
        folder: heldtimesteps
        for folder in get_run_subfolders(modelpath)
        if (heldtimesteps := set(get_current_runfolder_timesteps(folder, Path(modelpath))))
    }
    runfolders = [
        folder
        for folder, heldtimesteps in heldtimesteps_of_folder.items()
        if not selectedtimesteps or not heldtimesteps.isdisjoint(selectedtimesteps)
    ]
    if not runfolders and isinstance(timestep, int) and heldtimesteps_of_folder:
        alltimesteps = set().union(*heldtimesteps_of_folder.values())
        msg = (
            f"No job folder of {modelpath} holds timestep {timestep}. The estimators of the job folders give "
            f"timesteps {min(alltimesteps)} to {max(alltimesteps)}"
        )
        raise ValueError(msg)
    # the conversion of the estimators drops an incomplete last timestep, and the rank files can still hold its rows
    folders_with_dropped_timestep = [
        folder
        for folder, heldtimesteps in heldtimesteps_of_folder.items()
        if folder not in runfolders and max(heldtimesteps) + 1 in selectedtimesteps
    ]
    # a timestep of a list that no job folder holds gives no row, and the empty result still has the types of the
    # columns
    runfolders = [
        folder
        for folder in heldtimesteps_of_folder
        if not runfolders or folder in runfolders or folder in folders_with_dropped_timestep
    ]
    if not heldtimesteps_of_folder:
        # with no estimator file, no folder gives its timesteps, e.g. after a user deletes the estimator files. Each
        # folder with a file or a cache of the family then counts, and the rows give the timesteps
        runfolders = [
            folder
            for folder in get_run_subfolders(modelpath)
            if any(folder.glob(f"{prefix}*{suffix}*")) or rank_text_cache_is_readable(folder, cachefilename)
        ]

    # A file of all ranks holds every cell. Thus a filter of the raw lines on the timestep and the cell keeps the
    # memory of a read small. The filter keeps the header line, which starts with "timestep modelgridindex"
    leadingfields = pl.col("line").str.extract_groups(r"^[ \t]*(?<timestep>[^ \t]+)[ \t]+(?<cell>[^ \t]+)")
    rowconditions: list[pl.Expr] = []
    # with no estimator file, only the rows of all the cells show which job folder repeats a timestep. Thus the filter
    # of the cells comes after the selection of the folder of the packet events
    readscells = selectedcells if heldtimesteps_of_folder or not holdspacketevents else []
    if selectedtimesteps:
        rowconditions.append(leadingfields.struct.field("timestep").is_in([str(ts) for ts in selectedtimesteps]))
    if readscells:
        rowconditions.append(leadingfields.struct.field("cell").is_in([str(mgi) for mgi in readscells]))
    line_filter = (
        (leadingfields.struct.field("timestep") == "timestep") | pl.all_horizontal(rowconditions)
        if rowconditions
        else None
    )

    def read_file(filepath: Path, folderindex: int, line_filter: pl.Expr | None) -> pl.DataFrame | None:
        dffile = read_rank_file_rows(filepath, line_filter=line_filter)
        # a file with no row has a String column for each value, thus a reduction can fail on it
        if dffile is not None and reducerows is not None and not dffile.is_empty():
            dffile = reducerows(dffile.lazy()).collect()
        return None if dffile is None else dffile.with_columns(pl.lit(folderindex, dtype=pl.Int32).alias("folderindex"))

    cacheconditions: list[pl.Expr] = [
        *([pl.col("timestep").is_in(selectedtimesteps)] if selectedtimesteps else []),
        *([pl.col("modelgridindex").is_in(readscells)] if readscells else []),
    ]

    dfsoffiles: list[pl.DataFrame] = []
    filepathsofeachfolder: list[list[Path]] = []
    folders_with_text: list[Path] = []
    for folderpath in runfolders:
        source = get_rank_text_source(Path(modelpath), folderpath, filenameformat, cachefilename, selectedcells)
        if not source.selectedranks:
            continue
        folderfilepaths, missingranks = source.get_folder_text_files(
            selectscells=bool(selectedcells) and not holdspacketevents
        )
        if missingranks and not rank_text_cache_is_readable(folderpath, cachefilename):
            if folderpath in folders_with_dropped_timestep:
                continue
            # firstexisting names every compressed form of the absent file.
            firstexisting(
                filenameformat.format(mpirank=missingranks[0]),
                folder=folderpath,
                tryzipped=True,
                search_subfolders=False,
            )
        folderindex = len(folders_with_text)
        folders_with_text.append(folderpath)
        filepathsofeachfolder.append(folderfilepaths)
        cachescan = (
            None if cachefilename is None else scan_rank_text_cache(folderpath, cachefilename, source, folderfilepaths)
        )
        if cachescan is not None:
            selectedrows = cachescan.filter(cacheconditions) if cacheconditions else cachescan
            dfsoffiles.append(
                (reducerows(selectedrows) if reducerows is not None else selectedrows)
                .with_columns(pl.lit(folderindex, dtype=pl.Int32).alias("folderindex"))
                .collect()
            )
            continue
        dfsoffiles.extend(
            dffile
            for filepath in folderfilepaths
            if (dffile := read_file(filepath, folderindex, line_filter)) is not None
        )
    if not folders_with_text:
        if selectedcells and runfolders:
            cellstext = (
                f"Cell {selectedcells[0]} holds" if len(selectedcells) == 1 else f"The cells {selectedcells} hold"
            )
            msg = f"{cellstext} no matter. ARTIS writes no {filefamily} data for a cell with no matter"
            raise ValueError(msg)
        msg = f"No {filefamily} files found in {modelpath}"
        raise FileNotFoundError(msg)
    if not dfsoffiles:
        msg = f"Each {filefamily} file of {modelpath} is empty"
        raise ValueError(msg)

    # A file with the header line and no row gives a String column for each value. A relaxed concat with such a
    # frame would make each value column of the result a String
    nonemptyframes = [dffile for dffile in dfsoffiles if not dffile.is_empty()]
    if not nonemptyframes:
        # no row holds the timestep or the cells. The first lines of a file give the types, thus the empty result has
        # the types of a full read, and a filter such as pl.col("Z") == 26 does not compare a String with a number
        firstlines = pl.int_range(pl.len()) <= FIRST_LINES_FOR_TYPES
        nonemptyframes = [
            dfsample.clear()
            for folderindex, folderfilepaths in enumerate(filepathsofeachfolder)
            for filepath in folderfilepaths
            if (dfsample := read_file(filepath, folderindex, firstlines)) is not None and not dfsample.is_empty()
        ][:1] or dfsoffiles[:1]
    dfout = pl.concat(nonemptyframes, how="vertical_relaxed")

    # the first timestep of a restarted run repeats the last timestep of the folder before it
    if len(filepathsofeachfolder) > 1:
        completetimesteps = get_complete_timesteps_of_folders(heldtimesteps_of_folder, holdspacketevents)
        completepairs = [
            (folderindex, timestep)
            for folderindex, folderpath in enumerate(folders_with_text)
            for timestep in completetimesteps.get(folderpath, ())
        ]
        if holdspacketevents:
            # one folder gives all the packet events of a timestep, because a cell with no row there had no event. The
            # first folder with the complete timestep gives them. If no folder shows a complete timestep, e.g. with no
            # estimator file, the last folder gives them, because a restart repeats the propagation
            folderindex_of_timestep = {timestep: folderindex for folderindex, timestep in reversed(completepairs)}
            givingfolder = pl.col("timestep").replace_strict(
                list(folderindex_of_timestep),
                list(folderindex_of_timestep.values()),
                default=pl.col("folderindex").max().over("timestep"),
                return_dtype=pl.Int32,
            )
            dfout = dfout.filter(pl.col("folderindex") == givingfolder)
        else:
            # scan_estimators keeps the first row of each cell and timestep, thus this keeps it as well. A later folder
            # can hold a cell that the earlier folder never wrote. Thus the pair of the timestep and the cell decides,
            # and not the timestep alone. A folder with complete rows comes before a folder whose rows can be partial.
            # If the rows of both folders can be partial, the folder with more rows of the cell comes first, because a
            # partial cell has fewer rows
            dftimesteps = dfout.select("folderindex", "timestep").unique()
            repeatedtimesteps = dftimesteps.filter(pl.col("timestep").is_duplicated())["timestep"].unique()
            dfcells = (
                dfout
                .filter(pl.col("timestep").is_in(repeatedtimesteps.implode()))
                .group_by("folderindex", "timestep", "modelgridindex")
                .agg(rowcount=pl.col("sourcerowcount").sum() if "sourcerowcount" in dfout.columns else pl.len())
                .join(
                    pl.DataFrame(
                        completepairs, schema={"folderindex": pl.Int32, "timestep": pl.Int64}, orient="row"
                    ).with_columns(iscomplete=pl.lit(value=True)),
                    on=["folderindex", "timestep"],
                    how="left",
                )
                .with_columns(pl.col("iscomplete").fill_null(value=False))
                # the folder order alone decides between two complete folders, as in scan_estimators
                .with_columns(rowcount=pl.when("iscomplete").then(0).otherwise("rowcount"))
                .sort(["iscomplete", "rowcount", "folderindex"], descending=[True, True, False])
            )
            # cellkey is one integer for each folder, timestep, and cell, because a join copies all the rows
            cellkey = (pl.col("folderindex").cast(pl.Int64) * 2**16 + pl.col("timestep")) * 2**32 + pl.col(
                "modelgridindex"
            )
            repeatedcells = dfcells.filter(~pl.struct("timestep", "modelgridindex").is_first_distinct()).select(cellkey)
            dfout = dfout.filter(~cellkey.is_in(repeatedcells.to_series().implode()))

    if readscells != selectedcells:
        dfout = dfout.filter(pl.col("modelgridindex").is_in(selectedcells))

    return dfout.drop("folderindex")


def get_complete_timesteps_of_folders(
    heldtimesteps_of_folder: "Mapping[Path, set[int]]", holdspacketevents: bool
) -> dict[Path, set[int]]:
    """Return the timesteps of each job folder whose rows in the rank files are certainly complete.

    The estimator files of a folder give its timesteps. A job that stops in the update of the grid at timestep n
    restarts from the saved state of timestep n - 1. Thus the next folder starts before n, and the rows of n can be
    partial. The conversion of the estimators drops such an incomplete timestep, thus the rows of a timestep with no
    estimators can also be partial. The job of the last folder can still run, thus its last timestep can be partial.

    ARTIS writes the packet events of a timestep after its estimators. Thus only the estimators of a later timestep
    show that the packet events are complete, and a restart repeats the last timestep. No restart repeats the last
    timestep of the last folder, thus that folder gives the packet events of that timestep.
    """
    folders = list(heldtimesteps_of_folder)
    completetimesteps: dict[Path, set[int]] = {}
    for folderpath, nextfolder in itertools.zip_longest(folders, folders[1:]):
        heldtimesteps = heldtimesteps_of_folder[folderpath]
        if holdspacketevents:
            lastcanbepartial = nextfolder is not None
        else:
            lastcanbepartial = nextfolder is None or min(heldtimesteps_of_folder[nextfolder]) < max(heldtimesteps)
        completetimesteps[folderpath] = heldtimesteps - {max(heldtimesteps)} if lastcanbepartial else heldtimesteps
    return completetimesteps


def read_rank_file(filepath: Path, line_filter: pl.Expr | None = None) -> pl.DataFrame | None:
    """Return the rows of an output file of one rank or of all ranks, or None when the file is empty.

    A job that stopped before its first write leaves an empty file. line_filter keeps only the lines for which it is
    true, see read_wsv.
    """
    try:
        return read_complete_lines_of_rank_file(filepath, line_filter)
    except pl.exceptions.NoDataError:
        print_warning(f"{filepath} is empty, thus it gives no rows. The job stopped before its first write")
        return None


def read_complete_lines_of_rank_file(filepath: Path, line_filter: pl.Expr | None) -> pl.DataFrame:
    """Read a rank file without a cut last line, which a job that stops during a write leaves.

    A cut inside the last value can give a valid number. Only the absent line end shows the cut.
    A user can compress the file after the job stops. Thus a complete stream can also have a cut line.
    """
    try:
        if rank_file_has_cut_line(filepath):
            print_warning(get_cut_line_warning(filepath))
            droplastline = pl.int_range(pl.len()) < pl.len() - 1
            line_filter = droplastline if line_filter is None else line_filter & droplastline
        return read_wsv(filepath, line_filter=line_filter)
    except (OSError, pl.exceptions.PanicException, *get_decompress_errors()):
        if filepath.suffix not in COMPRESSED_EXTENSIONS:
            raise
        # the text of a file of all ranks can be larger than the temporary folder of a compute node
        with temporary_parts_folder(filepath) as tempfolder:
            completepath = tempfolder / without_compressed_extension(filepath).name
            if not write_complete_lines_of_cut_file(filepath, completepath):
                raise
            print_warning(get_cut_line_warning(filepath))
            return read_wsv(completepath, line_filter=line_filter)


def get_cut_line_warning(filepath: Path) -> str:
    """Return the warning for a rank file that ends with a cut line."""
    return (
        f"{filepath} ends with a cut line, thus artistools reads the file without that line. A job that stops during"
        " a write leaves such a file"
    )


def rank_file_has_cut_line(filepath: Path) -> bool:
    """Return True if a rank file holds text after its last line end.

    The readers drop a blank line. Thus a last line of spaces is no cut line, and the line before it is complete.
    """
    if filepath.suffix in COMPRESSED_EXTENSIONS:
        return compressed_rank_file_has_cut_line(filepath, get_file_state(filepath))
    with filepath.open("rb") as fin:
        fin.seek(max(0, fin.seek(0, os.SEEK_END) - 4096))
        return bool(fin.read().rpartition(b"\n")[2].strip())


@clear_at_reload("estimators")
@lru_cache(maxsize=16384)
def compressed_rank_file_has_cut_line(filepath: Path, filestate: tuple[int, int, int, int]) -> bool:
    """Check the line end once for each state of the file. Each check must decompress the full file."""
    del filestate
    hastext = False
    with polars_error_note(filepath):
        for chunk in iter_decompressed_chunks(filepath):
            if (lineend := chunk.rfind(b"\n")) >= 0:
                hastext = bool(chunk[lineend + 1 :].strip())
            elif chunk.strip():
                hastext = True
    return hastext


def write_complete_lines_of_cut_file(filepath: Path, destpath: Path) -> bool:
    """Write the complete lines of a compressed file to a text file. Return True if the data is cut.

    Only an EOFError shows a cut. The error of damaged data goes to the caller, because the rows before it can be
    incorrect. polars can read damaged data as text and then give a ComputeError, thus this function gives the error of
    the decompression. A file that is not compressed gives False.
    """
    if filepath.suffix not in COMPRESSED_EXTENSIONS:
        return False
    iscut = False
    lastlineend = -1
    writtenbytes = 0
    with polars_error_note(filepath), destpath.open("wb") as fout:
        try:
            for chunk in iter_decompressed_chunks(filepath):
                fout.write(chunk)
                if (chunklineend := chunk.rfind(b"\n")) >= 0:
                    lastlineend = writtenbytes + chunklineend
                writtenbytes += len(chunk)
        except EOFError:
            iscut = True
    os.truncate(destpath, lastlineend + 1)
    return iscut


def iter_decompressed_chunks(filepath: Path) -> Iterator[bytes]:
    """Yield the data of a .gz, .xz, or .zst file in chunks, and raise EOFError if the compressed data is cut.

    read1 gives the data of one read of the file, thus the error loses no line of an earlier frame. The zstandard
    module of Python 3.13 gives no error at a cut. Thus each frame has its own decompressor, which shows its end.
    """
    if sys.version_info >= (3, 14) or filepath.suffix != ".zst":
        with get_decompress_open(filepath.suffix)(filepath, mode="rb") as fin:
            reader = t.cast("io.BufferedIOBase", fin)
            while chunk := reader.read1(1 << 20):
                yield chunk
        return

    import zstandard

    decompressioncontext = zstandard.ZstdDecompressor()
    framedecompressor = decompressioncontext.decompressobj()
    isframeopen = False
    with filepath.open("rb") as fin:
        while compressed := fin.read(1 << 20):
            while compressed:
                yield framedecompressor.decompress(compressed)
                isframeopen = not framedecompressor.eof
                if isframeopen:
                    break
                compressed = framedecompressor.unused_data
                framedecompressor = decompressioncontext.decompressobj()
    if isframeopen:
        msg = f"{filepath} ends inside a zstd frame"
        raise EOFError(msg)


@modelpath_cache(maxsize=16)
def scan_rankassignments(modelpath: Path) -> pl.LazyFrame | None:
    """Return the cell-to-MPI-rank assignments, or None when modelgridrankassignments.out is absent."""
    filerankassignments = firstexisting_or_none(
        "modelgridrankassignments.out", folder=modelpath, tryzipped=True, search_subfolders=False
    )
    if filerankassignments is not None:
        with polars_source_open(filerankassignments) as source:
            return pl.scan_csv(source, has_header=True, separator=" ", glob=False).rename(
                lambda column_name: column_name.removeprefix("#")
            )
    return None


def get_rankassignments(modelpath: Path | str) -> pl.DataFrame | None:
    """Return the cell-to-MPI-rank assignments, or None when the file is absent.

    The clone is cheap, because polars shares the data of a frame, and it keeps a caller that changes
    the columns in place from changing what the next caller reads.
    """
    dfrankassignments = get_rankassignments_cached(resolve_modelpath(modelpath))

    return dfrankassignments.clone() if dfrankassignments is not None else None


@lru_cache(maxsize=16)
def get_rankassignments_cached(modelpath: Path) -> pl.DataFrame | None:
    """Return the rank assignments of the model, and keep the frame for the next caller.

    get_mpirankofcell asks for one cell at a time, thus a scan that each call collects reads the file
    again for each cell. Do not change the frame that this function returns.
    """
    lzrankassignments = scan_rankassignments(modelpath)

    return lzrankassignments.collect() if lzrankassignments is not None else None


@modelpath_cache(maxsize=16)
def get_nonempty_cellcounts(modelpath: Path) -> "Mapping[int, int] | None":
    """Return the count of cells that hold matter for each rank, or None without the assignments file.

    ARTIS assigns no 3D cell to a shell that holds no matter. A rank whose count is zero handles such
    cells alone, thus it writes no output file, and the absence of that file is not a fault.
    """
    dfranks = get_rankassignments(modelpath)
    if dfranks is None or "ndo_nonempty" not in dfranks.columns:
        return None

    return MappingProxyType(dict(zip(dfranks["rank"], dfranks["ndo_nonempty"], strict=True)))


def get_mpiranks_of_cells(modelpath: Path | str, cells: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Return the rank of each cell with one search for all the cells.

    A lookup for each cell took 18 to 81 us, thus 2 to 10 s for the 125 000 cells of a 3D snapshot.
    """
    return get_ranks_of_cells_in_layout(
        cells, get_npts_model(modelpath), get_rankassignments(modelpath), lambda: get_nprocs(Path(modelpath))
    )


def get_ranks_of_cells_in_layout(
    cells: npt.NDArray[np.int64],
    npts_model: int,
    dfrankassignments: pl.DataFrame | None,
    get_nprocs_of_layout: "Callable[[], int]",
) -> npt.NDArray[np.int64]:
    """Return the rank of each cell from modelgridrankassignments.out, or from the blocks of ARTIS for nprocs ranks.

    A restart can use a different number of ranks, thus a job folder can give its own assignments and rank count.
    """
    if outsidecells := [int(cell) for cell in cells if not 0 <= cell < npts_model]:
        # a model of one cell makes "1 cells" and "0 to 0" read badly, thus name the range alone
        msg = f"Cell {outsidecells[0]} is not in this model. Its cells are 0 to {npts_model - 1}"
        raise ValueError(msg)

    if dfrankassignments is not None:
        dfranks = dfrankassignments.filter(pl.col("ndo") > 0).sort("nstart")
        nstart = dfranks["nstart"].to_numpy()
        blockindex = np.searchsorted(nstart, cells, side="right") - 1
        if (blockindex < 0).any() or (cells >= nstart[blockindex] + dfranks["ndo"].to_numpy()[blockindex]).any():
            msg = "modelgridrankassignments.out gives no rank to some of the cells"
            raise ValueError(msg)
        return dfranks["rank"].to_numpy().astype(np.int64)[blockindex]

    nprocs = get_nprocs_of_layout()
    if nprocs > npts_model:
        return cells

    nblock, n_leftover = divmod(npts_model, nprocs)
    return np.where(
        cells <= n_leftover * (nblock + 1),
        cells // (nblock + 1),
        n_leftover + (cells - n_leftover * (nblock + 1)) // nblock,
    )


def get_mpirankofcell(modelgridindex: int, modelpath: Path | str) -> int:
    """Return the rank number of the MPI process responsible for handling a specified cell's updating and output."""
    return int(get_mpiranks_of_cells(modelpath, np.array([modelgridindex], dtype=np.int64))[0])


@dc.dataclass
class VpktConfig:
    """The settings held in a vpkt.txt file, in the order they appear."""

    directions_costheta_phi: list[tuple[float, float]] = dc.field(
        default_factory=lambda: [(1.0, 0.0), (0.0, 0.0), (-1.0, 0.0)]
    )
    opacityexclusions: list[int] = dc.field(default_factory=list)
    override_tminmax: bool = False
    vspec_tmin_in_days: float = 0.2
    vspec_tmax_in_days: float = 1.5
    custom_lambda_ranges: list[tuple[float, float]] = dc.field(default_factory=list)
    override_thickcell_tau: bool = True
    cell_is_optically_thick_vpkt: float = 100.0
    tau_max_vpkt: float = 10.0
    vgrid_on: bool = False
    tmin_vgrid_in_days: float = 0.2
    tmax_vgrid_in_days: float = 1.5
    vgrid_lambda_ranges: list[tuple[float, float]] = dc.field(default_factory=lambda: [(3500.0, 6000.0)])


class VpktTokenReader:
    """Hand out whitespace-separated tokens, so that any file ARTIS reads with fscanf is accepted."""

    def __init__(self, contents: str) -> None:
        """Split the file contents into tokens, ready to be consumed in order."""
        self.tokens = contents.split()
        self.pos = 0

    def next_value[T](self, converter: Callable[[str], T], typename: str, description: str) -> T:
        """Return the next token converted by converter, naming what was expected on failure."""
        if self.pos >= len(self.tokens):
            msg = f"vpkt.txt ended while reading {description}"
            raise ValueError(msg)

        token = self.tokens[self.pos]
        self.pos += 1
        try:
            return converter(token)
        except ValueError as exc:
            msg = f"vpkt.txt has {token!r} where {description} should be a {typename}"
            raise ValueError(msg) from exc

    def next_int(self, description: str) -> int:
        """Return the next token as an integer."""
        return self.next_value(int, "integer", description)

    def next_float(self, description: str) -> float:
        """Return the next token as a float."""
        return self.next_value(float, "number", description)

    def next_lambda_ranges(self, count: int, description: str) -> list[tuple[float, float]]:
        """Return count consecutive lambdamin/lambdamax pairs."""
        return [
            (self.next_float(f"{description} lambdamin"), self.next_float(f"{description} lambdamax"))
            for _ in range(count)
        ]

    @property
    def exhausted(self) -> bool:
        """Whether every token has been consumed."""
        return self.pos >= len(self.tokens)


def parse_vpkt_input(contents: str) -> VpktConfig:
    """Parse the contents of a vpkt.txt file, following the same order as the ARTIS reader."""
    reader = VpktTokenReader(contents)

    ndirections = reader.next_int("the number of observer directions")
    if ndirections < 1:
        msg = f"vpkt.txt must have at least one observer direction, but declares {ndirections}"
        raise ValueError(msg)
    costhetas = [reader.next_float(f"costheta of direction {i}") for i in range(ndirections)]
    phis = [reader.next_float(f"phi of direction {i}") for i in range(ndirections)]

    # any flag other than 1 means one full-opacity spectrum, which an empty list stands for here
    opacityexclusions: list[int] = []
    if reader.next_int("the custom opacity list flag") == 1:
        nspectraperobsdir = reader.next_int("the number of opacity choices")
        opacityexclusions = [reader.next_int(f"opacity choice {i}") for i in range(nspectraperobsdir)]

    override_tminmax = reader.next_int("the time window override flag")
    vspec_tmin_in_days = reader.next_float("the time window start")
    vspec_tmax_in_days = reader.next_float("the time window end")

    custom_lambda_ranges: list[tuple[float, float]] = []
    if reader.next_int("the custom wavelength range flag") == 1:
        nwavelengthranges = reader.next_int("the number of wavelength ranges")
        custom_lambda_ranges = reader.next_lambda_ranges(nwavelengthranges, "wavelength range")

    override_thickcell_tau = reader.next_int("the thick cell override flag")
    cell_is_optically_thick_vpkt = reader.next_float("the thick cell optical depth")
    tau_max_vpkt = reader.next_float("tau_max_vpkt")
    vgrid_on = bool(reader.next_int("the velocity grid map flag"))

    config = VpktConfig(
        directions_costheta_phi=list(zip(costhetas, phis, strict=True)),
        opacityexclusions=opacityexclusions,
        override_tminmax=bool(override_tminmax),
        vspec_tmin_in_days=vspec_tmin_in_days,
        vspec_tmax_in_days=vspec_tmax_in_days,
        custom_lambda_ranges=custom_lambda_ranges,
        override_thickcell_tau=bool(override_thickcell_tau),
        cell_is_optically_thick_vpkt=cell_is_optically_thick_vpkt,
        tau_max_vpkt=tau_max_vpkt,
        vgrid_on=vgrid_on,
    )

    # ARTIS stops reading here when the map is off, so the block may legitimately be absent
    if vgrid_on or not reader.exhausted:
        config.tmin_vgrid_in_days = reader.next_float("the velocity grid map start time")
        config.tmax_vgrid_in_days = reader.next_float("the velocity grid map end time")
        ngridranges = reader.next_int("the number of velocity grid wavelength ranges")
        config.vgrid_lambda_ranges = reader.next_lambda_ranges(ngridranges, "velocity grid wavelength range")

    return config


# the names before the readers took the prefix scan_ or read_. Each alias keeps the old signature, thus a script
# of a user still runs, and it gives a DeprecationWarning that names the new function
@warnings.deprecated("get_dfrankassignments is deprecated. Use scan_rankassignments.")
def get_dfrankassignments(modelpath: Path) -> pl.LazyFrame | None:
    """Return the result of scan_rankassignments, the new name of this function."""
    return scan_rankassignments(modelpath)
