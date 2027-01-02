"""Read ARTIS packets and virtual packets files, caching them as parquet, and bin them by viewing direction."""

import argparse
import contextlib
import datetime as dt
import json
import math
import os
import re
import time
import typing as t
import warnings
from collections.abc import Callable
from collections.abc import Collection
from collections.abc import Mapping
from collections.abc import Sequence
from functools import lru_cache
from itertools import batched
from pathlib import Path
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import polars as pl
import polars.selectors as cs

from artistools.constants import c_ang_per_s
from artistools.constants import C_cm_per_s as CLIGHT
from artistools.constants import day_to_s
from artistools.constants import km_to_cm
from artistools.inputmodel import scan_modeldata
from artistools.misc import arggroup
from artistools.misc import check_local_path
from artistools.misc import clear_at_reload
from artistools.misc import COMPRESSED_EXTENSION_PATTERN
from artistools.misc import COMPRESSED_EXTENSIONS
from artistools.misc import drop_trailing_null_column
from artistools.misc import firstexisting
from artistools.misc import firstexisting_or_none
from artistools.misc import folder_is_artis_model
from artistools.misc import format_mtime
from artistools.misc import get_artis_option
from artistools.misc import get_bin_index_expr
from artistools.misc import get_costhetabin_expr
from artistools.misc import get_file_identity
from artistools.misc import get_file_state
from artistools.misc import get_model_coordinates
from artistools.misc import get_nprocs
from artistools.misc import get_parquet_cache_name
from artistools.misc import get_phi_expr
from artistools.misc import get_phibin_expr
from artistools.misc import get_progress_class
from artistools.misc import get_text_compression
from artistools.misc import get_timestep_times
from artistools.misc import get_viewingdirection_costhetabincount
from artistools.misc import get_viewingdirection_phibincount
from artistools.misc import get_viewingdirectionbincount
from artistools.misc import get_weighted_quantile_expr
from artistools.misc import has_mirror_plane
from artistools.misc import make_cache_folder
from artistools.misc import modelpath_cache
from artistools.misc import mtime_matches_stamp
from artistools.misc import MTIME_TOLERANCE_S
from artistools.misc import natural_sort_key
from artistools.misc import on_model_host
from artistools.misc import parquet_is_readable
from artistools.misc import polars_error_note
from artistools.misc import polars_source
from artistools.misc import print_detail
from artistools.misc import print_warning
from artistools.misc import raise_if_cut_line
from artistools.misc import raise_if_no_final_line_end
from artistools.misc import rankbatch_parquet_staleness
from artistools.misc import read_parquet_cache_metadata
from artistools.misc import SPHERICAL_EDGE_COORDINATES
from artistools.misc import without_compressed_extension
from artistools.misc import write_parquet_atomic
from artistools.misc import zopen

type_ids: t.Final[Mapping[str, int]] = MappingProxyType({
    "TYPE_GAMMA": 10,
    "TYPE_RPKT": 11,
    "TYPE_NTLEPTON": 20,
    "TYPE_ESCAPE": 32,
})

# new artis added extra columns to the end of this list, but they may be absent in older versions
# the packets file may have a truncated set of columns, but we assume that they
# are only truncated, i.e. the columns with the same index have the same meaning
columns_full: t.Final = (
    "number",
    "where",
    "type_id",
    "posx",
    "posy",
    "posz",
    "dirx",
    "diry",
    "dirz",
    "last_cross",
    "tdecay",
    "e_cmf",
    "e_rf",
    "nu_cmf",
    "nu_rf",
    "escape_type_id",
    "escape_time",
    "scat_count",
    "next_trans",
    "interactions",
    "last_event",
    "emissiontype",
    "trueemissiontype",
    "em_posx",
    "em_posy",
    "em_posz",
    "absorption_type",
    "absorption_freq",
    "nscatterings",
    "em_time",
    "absorptiondirx",
    "absorptiondiry",
    "absorptiondirz",
    "stokes_i",
    "stokes_q",
    "stokes_u",
    "pol_dirx",
    "pol_diry",
    "pol_dirz",
    "originated_from_positron",
    "true_emission_velocity",
    "trueem_time",
    "pellet_nucindex",
)


@modelpath_cache(maxsize=16)
def get_column_names_artiscode(modelpath: Path) -> list[str] | None:
    """Return the packet column names parsed from the ARTIS source in the model folder, or None if it is absent."""
    if not Path(modelpath, "artis").is_dir():
        return None

    print("Detected artis code directory")
    inputfilename = firstexisting(["packet_init.cc", "packet_init.c"], folder=modelpath / "artis")
    print(f"Found {inputfilename}: getting packet column names from artis code:")
    with inputfilename.open(encoding="utf-8") as inputfile:
        printedelements = [
            element
            for line in inputfile
            if "fprintf(packets_file," in line
            for element in line.split(",")
            if "pkt[i]." in element
        ]

    replacements_dict = {
        "type": "type_id",
        "pos[0]": "posx",
        "pos[1]": "posy",
        "pos[2]": "posz",
        "dir[0]": "dirx",
        "dir[1]": "diry",
        "dir[2]": "dirz",
        "escape_type": "escape_type_id",
        "em_pos[0]": "em_posx",
        "em_pos[1]": "em_posy",
        "em_pos[2]": "em_posz",
        "absorptiontype": "absorption_type",
        "absorptionfreq": "absorption_freq",
        "absorptiondir[0]": "absorptiondirx",
        "absorptiondir[1]": "absorptiondiry",
        "absorptiondir[2]": "absorptiondirz",
        "stokes[0]": "stokes_i",
        "stokes[1]": "stokes_q",
        "stokes[2]": "stokes_u",
        "pol_dir[0]": "pol_dirx",
        "pol_dir[1]": "pol_diry",
        "pol_dir[2]": "pol_dirz",
        "trueemissionvelocity": "true_emission_velocity",
    }
    column_names = (element.split(".")[1].split(")")[0] for element in printedelements)
    return [replacements_dict.get(column_name, column_name) for column_name in column_names]


def has_emission_record_expr(position: t.Literal["em", "trueem"]) -> pl.Expr:
    """Return true for a packet that has a record of the last interaction (em) or of the last thermal emission (trueem).

    ARTIS gives a time of 0 or -1 to a packet with no such record. An older ARTIS gives that packet a position of
    zero, and the current ARTIS gives it a position of NaN.
    """
    return pl.col(f"{position}_time") > 0


def get_emission_time_expr(position: t.Literal["em", "trueem"]) -> pl.Expr:
    """Return the time [s] of the last interaction (em) or of the last thermal emission (trueem), or NaN for no record.

    A velocity from the position of zero and the time of -1 is 0. With a time of NaN, the velocity is NaN
    and the cell index is null, thus no shell, no range, and no cell holds the packet.
    """
    return pl.when(has_emission_record_expr(position)).then(pl.col(f"{position}_time")).otherwise(math.nan)


def get_escape_time_cmf_days_expr() -> pl.Expr:
    """Return the comoving-frame escape time of each escaped packet [d], as ARTIS bins its comoving light curve.

    ARTIS takes sqrt(t_esc^2 - |r|^2 / c^2), with the rest-frame escape time t_esc and the escape position r of each
    packet (spectrum_lightcurve.cc, since a15329b6). A packet on a Cartesian or a cylindrical grid escapes at the
    surface of the grid. That surface is up to sqrt(3) or sqrt(2) vmax t from the centre, thus one factor of vmax is
    wrong for such a packet.
    """
    escapetime_s = pl.col("escape_time").cast(pl.Float64)
    radiussquared_cm2 = (
        pl.col("posx").cast(pl.Float64) ** 2
        + pl.col("posy").cast(pl.Float64) ** 2
        + pl.col("posz").cast(pl.Float64) ** 2
    )
    return (escapetime_s**2 - radiussquared_cm2 / CLIGHT**2).clip(lower_bound=0.0).sqrt() / day_to_s


def get_emission_velocity_expr(position: t.Literal["em", "trueem"]) -> pl.Expr:
    """Return the radial velocity [cm/s] of the last interaction (em) or of the last thermal emission (trueem)."""
    return (
        pl.col(f"{position}_posx") ** 2 + pl.col(f"{position}_posy") ** 2 + pl.col(f"{position}_posz") ** 2
    ).sqrt() / get_emission_time_expr(position)


def print_last_interaction_convention(modelpath: Path | str) -> None:
    """Print which events of ARTIS set the emission type, the position of the last interaction, and the absorption.

    rpkt.cc and macroatom.cc of ARTIS give these rules, and the code of 2012 already had them.
    """
    print_detail(
        "In ARTIS, an emission sets emissiontype, em_pos, and em_time. An electron scattering keeps emissiontype, but"
        " it sets em_pos and em_time. Thus em_pos is the place of the last interaction, and emissiontype can come"
        " from an earlier event. Each absorption sets absorption_type"
    )
    thermalisationoption = get_artis_option(modelpath, "RPKT_BOUNDBOUND_THERMALISATION_PROBABILITY")
    # ARTIS from 2024-05 to 2025-08 gave the option as a float, and a negative value kept the macro atom
    with contextlib.suppress(ValueError):
        if thermalisationoption is not None and float(thermalisationoption.rstrip("fF")) < 0:
            thermalisationoption = None
    if thermalisationoption in {None, "std::nullopt"}:
        print_detail(
            "A line absorption activates a macro atom, and its radiative de-excitation is an emission. Thus a"
            " resonance scattering (an absorption and an emission by the same line) and a fluorescence each set"
            " emissiontype and em_pos. A thermal emission (trueemissiontype) is the emission of a k-packet, or of a"
            " macro atom that a collision or a non-thermal electron activated. A later line scattering keeps it"
        )
    else:
        print_detail(
            "artisoptions.h sets RPKT_BOUNDBOUND_THERMALISATION_PROBABILITY, thus a line event is a scattering or a"
            " thermalisation, and not a macro atom. A line scattering keeps emissiontype, but it sets em_pos, as an"
            " electron scattering does. A thermalisation emits the packet again with the emissiontype NOT SET"
        )


def print_arrival_time_method(modelpath: Path | str, timesteps: Sequence[int], selectiontext: str) -> None:
    """Print the definition of the arrival time of a packet, and the timesteps that are the time bins.

    selectiontext says how the command selected the timesteps, e.g. "the timestep that holds --timedays".
    """
    tstarts = get_timestep_times(modelpath, loc="start")
    tends = get_timestep_times(modelpath, loc="end")
    print_detail(
        "The arrival time of a packet is t_arrive = t_escape - (r . n) / c, with the escape time t_escape, the escape"
        " position r, and the direction n. A distant observer sees the packet at t_arrive. The light that leaves the"
        " centre of the ejecta at a time t arrives at t"
    )
    if len(timesteps) == 1:
        timesteptext = f"timestep {timesteps[0]}, from {tstarts[timesteps[0]]:.3g} to {tends[timesteps[0]]:.3g} d"
    else:
        widths_days = [tends[timestep] - tstarts[timestep] for timestep in timesteps]
        timesteptext = (
            f"{len(timesteps)} timesteps from {tstarts[timesteps[0]]:.3g} to {tends[timesteps[-1]]:.3g} d, with a width"
            f" from {min(widths_days):.3g} to {max(widths_days):.3g} d"
        )
    print_detail(
        "The time bins are the ARTIS timesteps of the model, and a packet goes in the timestep that holds its arrival"
        f" time. The command takes {selectiontext}: {timesteptext}"
    )


def get_emission_velocity_lineofsight_expr(position: t.Literal["em", "trueem"]) -> pl.Expr:
    """Return the line-of-sight velocity [cm/s] of the last interaction (em) or the last thermal emission (trueem).

    The packet direction at the escape is the line of sight of the observer of that packet. The
    velocity is the homologous velocity of the position, thus a positive value means motion toward
    the observer.
    """
    return (
        pl.col(f"{position}_posx") * pl.col("dirx")
        + pl.col(f"{position}_posy") * pl.col("diry")
        + pl.col(f"{position}_posz") * pl.col("dirz")
    ) / get_emission_time_expr(position)


# a sum of packet energies with a relative error above this fraction gets a warning. 100 packets of one energy give 0.1
NOISY_RELATIVE_ERROR: t.Final = 0.1


def get_relative_error_expr(energy: pl.Expr) -> pl.Expr:
    """Return the relative Monte Carlo error sqrt(sum(e^2)) / sum(e) of a sum of packet energies.

    For n packets of one energy, the error is 1 / sqrt(n).
    """
    return (energy.cast(pl.Float64) ** 2).sum().sqrt() / energy.cast(pl.Float64).sum()


def addarg_velocitykind(parser: argparse.ArgumentParser) -> None:
    """Add --velocitykind, which selects the radial or the line-of-sight velocity of the last interaction.

    The other commands take --velocity for the velocity of a cell, thus this option has a different name. --velocity
    stays as a hidden alias of it, because the first release of the option had that name.
    """
    parser.add_argument(
        "-velocitykind",
        dest="velocitykind",
        choices=["radial", "lineofsight"],
        default="radial",
        help=(
            "The velocity of the last interaction or of the last thermal emission: the radial velocity, or the"
            " line-of-sight velocity, positive towards the observer. The line-of-sight velocity gives the Doppler"
            " shift of a P Cygni profile"
        ),
    )
    # the default of velocitykind comes from the option before, because argparse takes the first default
    parser.add_argument("-velocity", dest="velocitykind", choices=["radial", "lineofsight"], help=argparse.SUPPRESS)


def get_last_interaction_velocity_expr(
    position: t.Literal["em", "trueem"], velocitykind: t.Literal["radial", "lineofsight"], packetcolumns: Sequence[str]
) -> pl.Expr:
    """Return the radial or the line-of-sight velocity [cm/s] of the last interaction or the last thermal emission.

    An old packets file holds true_emission_velocity and no position of the thermal emission. For a packet with no
    record, scan_packets gives that velocity a value of NaN, as get_emission_velocity_expr() does.
    """
    if velocitykind == "lineofsight":
        if f"{position}_posx" not in packetcolumns:
            msg = (
                f"The packets hold no {position}_pos, thus they give no line-of-sight velocity."
                " Give --velocitykind radial"
            )
            raise ValueError(msg)
        return get_emission_velocity_lineofsight_expr(position)
    if position == "trueem" and "trueem_posx" not in packetcolumns:
        if "true_emission_velocity" not in packetcolumns:
            msg = (
                "The packets hold no position and no velocity of the thermal emission. Remove --use-thermalemissiontype"
            )
            raise ValueError(msg)
        return pl.col("true_emission_velocity")
    return get_emission_velocity_expr(position)


def get_velocity_axis_label(
    position: t.Literal["em", "trueem"], velocitykind: t.Literal["radial", "lineofsight"]
) -> str:
    """Return the axis label of the velocity of the last interaction or of the last thermal emission, with no unit."""
    velocityname = "Radial velocity" if velocitykind == "radial" else "Line-of-sight velocity (towards the observer)"
    return f"{velocityname} of the last {'thermal emission' if position == 'trueem' else 'interaction'}"


def get_velocity_quartile_exprs() -> dict[str, pl.Expr]:
    """Return the quartiles of the column velocity_kmps, with the energy e_rf of each packet as the weight."""
    return {
        f"velocity_luminosity_q{round(quantile * 100)}_kmps": get_weighted_quantile_expr(
            "velocity_kmps", "e_rf", quantile
        )
        for quantile in (0.25, 0.5, 0.75)
    }


def print_velocity_method(
    position: t.Literal["em", "trueem"], velocitykind: t.Literal["radial", "lineofsight"]
) -> None:
    """Print the definition of the velocity of the last interaction or of the last thermal emission."""
    event = "last interaction" if position == "em" else "last thermal emission"
    if velocitykind == "radial":
        print_detail(f"The velocity is |{position}_pos| / {position}_time, the radial velocity of the {event}")
        if position == "trueem":
            print_detail("An old packets file has no trueem_pos, and its column true_emission_velocity is the velocity")
    else:
        print_detail(
            f"The velocity is ({position}_pos . n) / {position}_time, the line-of-sight velocity of the {event}, with"
            " the direction n of the packet at the escape. A positive velocity is towards the observer. A line that"
            " emits or absorbs at a positive velocity gives a wavelength below its rest wavelength"
        )


def get_modelgridindex_from_velocity_expr(velocity: pl.Expr, dfmodel: pl.LazyFrame) -> pl.Expr:
    """Return the index of the cell of a 1D model that holds a radial velocity [cm/s], or null outside the grid.

    A cell holds the velocities from its inner edge up to its outer edge, and the outer edge belongs to the next
    cell. A velocity of NaN gives null.
    """
    velbins = [0.0, *(dfmodel.select(pl.col("vel_r_max_kmps") * km_to_cm).collect().to_series().to_list())]
    index = get_bin_index_expr(velocity, velbins)
    return pl.when(index.is_between(0, len(velbins) - 2)).then(index)


def get_spherical_modelgridindex_expr(
    vel_r: pl.Expr, vel_x: pl.Expr, vel_y: pl.Expr, vel_z: pl.Expr, modelmeta: dict[str, t.Any]
) -> pl.Expr:
    """Return the index of the cell of a spherical2d or spherical3d model that holds a velocity vector [cm/s].

    A velocity at or above the outer edge of the grid, and a velocity of NaN, give null. A cell holds its lower
    edge on each axis. The last polar cell also holds cos(theta) = 1. An azimuthal angle that rounds to 2 pi is the
    angle 0. A velocity of zero has no direction, and it gets the first polar cell and the first azimuthal cell.
    sn3d uses the same rules.
    """
    ncoordgridr = len(modelmeta["vel_r_edges_kmps"]) - 1
    ncoordgridcostheta = len(modelmeta["costheta_edges"]) - 1
    # a velocity with z < 0 of a mirrored model is in the mirror cell of its mirror velocity
    if has_mirror_plane(modelmeta):
        vel_z = vel_z.abs()

    index_r = get_bin_index_expr(vel_r, [edge * km_to_cm for edge in modelmeta["vel_r_edges_kmps"]])
    index_r = pl.when(index_r.is_between(0, ncoordgridr - 1)).then(index_r)

    costheta = pl.when(vel_r > 0.0).then((vel_z / vel_r).clip(-1.0, 1.0)).otherwise(modelmeta["costheta_edges"][0])
    index_costheta = get_bin_index_expr(costheta, modelmeta["costheta_edges"])
    index_costheta = (
        pl.when(index_costheta >= ncoordgridcostheta).then(ncoordgridcostheta - 1).otherwise(index_costheta)
    )

    cellindex = index_costheta * ncoordgridr + index_r
    if "phi_edges_radians" in modelmeta:
        phi = pl.arctan2(vel_y, vel_x)
        phi = pl.when(phi < 0.0).then(phi + 2.0 * math.pi).otherwise(phi)
        phi = pl.when(phi >= 2.0 * math.pi).then(0.0).otherwise(phi)
        cellindex += get_bin_index_expr(phi, modelmeta["phi_edges_radians"]) * (ncoordgridr * ncoordgridcostheta)
    return cellindex


def get_modelgridindex_expr(
    position: t.Literal["em", "trueem"], modelmeta: dict[str, t.Any], dfmodel: pl.LazyFrame
) -> pl.Expr:
    """Return the index of the model cell that holds the last interaction (em) or the last thermal emission (trueem).

    A position outside the grid and a position of NaN give null. A cast alone rounds toward zero, thus the index of an
    axis takes the floor first.
    """
    coordinates = get_model_coordinates(modelmeta)
    if coordinates == "spherical1d":
        return get_modelgridindex_from_velocity_expr(get_emission_velocity_expr(position), dfmodel)

    t_model_s = float(modelmeta["t_model_init_days"]) * day_to_s
    vmax = float(modelmeta["vmax_cmps"])

    def velocity(axis: str) -> pl.Expr:
        return pl.col(f"{position}_pos{axis}") / get_emission_time_expr(position)

    def axisindex(coordinate: pl.Expr, count: int) -> pl.Expr:
        index = coordinate.floor().cast(pl.Int32, strict=False)
        return pl.when(index.is_between(0, count - 1)).then(index)

    if coordinates in SPHERICAL_EDGE_COORDINATES:
        return get_spherical_modelgridindex_expr(
            get_emission_velocity_expr(position), velocity("x"), velocity("y"), velocity("z"), modelmeta
        )

    if coordinates == "cylindrical2d":
        vwidthrcyl = float(modelmeta["wid_init_rcyl"]) / t_model_s
        vwidthz = float(modelmeta["wid_init_z"]) / t_model_s
        ncoordgridrcyl = int(modelmeta["ncoordgridrcyl"])
        coordrcyl = axisindex((velocity("x").pow(2) + velocity("y").pow(2)).sqrt() / vwidthrcyl, ncoordgridrcyl)
        # the z axis of a mirrored model starts at the plane z = 0, and a position with z < 0 takes its mirror cell
        zfromlowestedge = velocity("z").abs() if has_mirror_plane(modelmeta) else velocity("z") + vmax
        coordz = axisindex(zfromlowestedge / vwidthz, int(modelmeta["ncoordgridz"]))
        return coordz * ncoordgridrcyl + coordrcyl

    vwidth = float(modelmeta["wid_init"]) / t_model_s
    ncoordgrid = {axis: int(modelmeta[f"ncoordgrid{axis}"]) for axis in ("x", "y", "z")}
    coord = {axis: axisindex((velocity(axis) + vmax) / vwidth, ncoordgrid[axis]) for axis in ("x", "y", "z")}
    return coord["z"] * ncoordgrid["y"] * ncoordgrid["x"] + coord["y"] * ncoordgrid["x"] + coord["x"]


def add_derived_columns_lazy(dfpackets: pl.LazyFrame | pl.DataFrame, modelpath: Path | str) -> pl.LazyFrame:
    """Add columns to a packets DataFrame that are derived from the values that are stored in the packets files.

    The function adds all the columns, because a LazyFrame calculates a column only when a query uses it.
    """
    dfmodel, modelmeta = scan_modeldata(modelpath=modelpath)
    # an ARTIS timestep holds its start time and not its end time. A time before the first timestep gives the timestep
    # -1, and a time after the last timestep gives the timestep count
    timebins = [tstart * day_to_s for tstart in get_timestep_times(modelpath, loc="start")] + [
        get_timestep_times(modelpath, loc="end")[-1] * day_to_s
    ]
    dfpackets = dfpackets.lazy().with_columns(
        em_timestep=get_bin_index_expr(pl.col("em_time"), timebins),
        emission_velocity=get_emission_velocity_expr("em"),
        emission_velocity_lineofsight=get_emission_velocity_lineofsight_expr("em"),
        em_modelgridindex=get_modelgridindex_expr("em", modelmeta, dfmodel),
    )

    packetcolumns = dfpackets.collect_schema().names()
    if "trueem_posx" in packetcolumns:
        dfpackets = dfpackets.with_columns(
            true_emission_velocity=get_emission_velocity_expr("trueem"),
            true_emission_velocity_lineofsight=get_emission_velocity_lineofsight_expr("trueem"),
            emtrue_modelgridindex=get_modelgridindex_expr("trueem", modelmeta, dfmodel),
        )
    elif "true_emission_velocity" in packetcolumns and get_model_coordinates(modelmeta) == "spherical1d":
        # an old packets file holds the thermal emission velocity and no position, which gives the cell of a 1D model
        dfpackets = dfpackets.with_columns(
            emtrue_modelgridindex=get_modelgridindex_from_velocity_expr(pl.col("true_emission_velocity"), dfmodel)
        )

    # the timestep and the cell of the thermal emission select the estimators of that emission together. Thus a file
    # with no cell gets no timestep, e.g. a 2D or 3D model with no position of the thermal emission
    if "trueem_time" in packetcolumns and "emtrue_modelgridindex" in dfpackets.collect_schema().names():
        dfpackets = dfpackets.with_columns(emtrue_timestep=get_bin_index_expr(pl.col("trueem_time"), timebins))

    return dfpackets


def get_packets_text_columns(packetsfile: Path | str, modelpath: Path | str = ".") -> list[str]:
    """Return the column names of a packets file, from its header, the ARTIS source, or the historical defaults."""
    with zopen(packetsfile, mode="rt", encoding="utf-8") as fpackets:
        firstline = fpackets.readline()

        if firstline.lstrip().startswith("#"):
            column_names = firstline.lstrip("#").split()
            inputcolumncount = len(fpackets.readline().split())
        else:
            inputcolumncount = len(firstline.split())
            column_names_artis = get_column_names_artiscode(modelpath)
            if column_names_artis is not None:  # found them in the artis code files
                column_names = column_names_artis
            else:  # infer from column positions
                column_names = list(columns_full[:inputcolumncount])

    if len(column_names) != inputcolumncount:
        msg = (
            f"The first packet of {packetsfile} has {inputcolumncount} values, but the packets have"
            f" {len(column_names)} columns. Possibly a part of the file is missing"
        )
        raise ValueError(msg)

    return column_names


def readfile_text(packetsfiletext: Path | str, column_names: list[str]) -> pl.DataFrame:
    """Read a packets*.out(.xz/.zst) space-separated text file into a polars DataFrame."""
    packetsfiletext = Path(packetsfiletext)
    dtype_overrides = {
        "absorption_freq": pl.Float32,
        "absorption_type": pl.Int32,
        "absorptiondirx": pl.Float32,
        "absorptiondiry": pl.Float32,
        "absorptiondirz": pl.Float32,
        "e_cmf": pl.Float64,
        "e_rf": pl.Float64,
        "em_posx": pl.Float32,
        "em_posy": pl.Float32,
        "em_posz": pl.Float32,
        "em_time": pl.Float32,
        "emissiontype": pl.Int32,
        "escape_time": pl.Float32,
        "escape_type_id": pl.Int32,
        "interactions": pl.Int32,
        "last_event": pl.Int32,
        "nemissiontype_updates": pl.Int32,
        "nscatterings": pl.Int32,
        "nu_cmf": pl.Float32,
        "nu_rf": pl.Float32,
        "number": pl.Int32,
        "originated_from_positron": pl.Int32,
        "pellet_nucindex": pl.Int32,
        "pol_dirx": pl.Float32,
        "pol_diry": pl.Float32,
        "pol_dirz": pl.Float32,
        "sampled_absorption_freq": pl.Float32,
        "sampled_absorption_type": pl.Int32,
        "sampled_em_posx": pl.Float32,
        "sampled_em_posy": pl.Float32,
        "sampled_em_posz": pl.Float32,
        "sampled_em_time": pl.Float32,
        "sampled_emissiontype": pl.Int32,
        "scat_count": pl.Int32,
        "stokes1": pl.Float32,
        "stokes2": pl.Float32,
        "stokes3": pl.Float32,
        "stokes_i": pl.Float32,
        "stokes_q": pl.Float32,
        "stokes_u": pl.Float32,
        "tdecay": pl.Float32,
        "true_emission_velocity": pl.Float32,
        "trueem_posx": pl.Float32,
        "trueem_posy": pl.Float32,
        "trueem_posz": pl.Float32,
        "trueem_time": pl.Float32,
        "trueemissiontype": pl.Int32,
        "type_id": pl.Int32,
    }

    with polars_error_note(packetsfiletext):
        dfpackets = pl.read_csv(
            polars_source(packetsfiletext),
            separator=" ",
            has_header=False,
            comment_prefix="#",
            new_columns=column_names,
            extra_columns="ignore",
            infer_schema_length=20000,
            schema_overrides=dtype_overrides,
            glob=False,
        )

    dfpackets = drop_trailing_null_column(dfpackets)
    raise_if_cut_line(dfpackets, packetsfiletext)

    mpirank = int(packetsfiletext.name.split("_")[-1].split(".")[0])
    dfpackets = dfpackets.drop(
        [
            "next_trans",
            "last_event",
            "last_cross",
            "absorptiondirx",
            "absorptiondiry",
            "absorptiondirz",
            "interactions",
            "pol_dirx",
            "pol_diry",
            "pol_dirz",
            "stokes0",
            "stokes_i",
        ],
        strict=False,
    ).with_columns(mpirank=pl.lit(mpirank, dtype=pl.Int32))

    if "originated_from_positron" in dfpackets.columns:
        dfpackets = dfpackets.with_columns([pl.col("originated_from_positron").cast(pl.Boolean)])

    # Luke: packet energies in ergs can be huge (>1e39) which is too large for Float32
    return dfpackets.with_columns([
        pl.col(pl.Int64).cast(pl.Int32, strict=True),
        pl.col(pl.Float64).exclude(["e_rf", "e_cmf"]).cast(pl.Float32, strict=True),
    ])


def read_virtual_packets_text_file(vpacketsfiletext: Path | str, column_names: list[str]) -> pl.DataFrame:
    """Read one rank's virtual packets text file, adding the MPI rank taken from the filename.

    ARTIS writes the header line at the start of the run, and a line only for a virtual packet that escapes in one
    direction or more. Thus the file of a rank can hold no data lines, and the frame of that rank has no rows.
    """
    vpacketsfiletext = Path(vpacketsfiletext)
    mpirank = int(vpacketsfiletext.name.split("_")[-1].split(".")[0])

    integercolumns = {"emissiontype", "trueemissiontype", "absorption_type"}
    # a file with no data lines gives no values to infer a data type from, thus the schema gives each column a type
    schema = {
        col: pl.Int32 if col in integercolumns else pl.Float32 if col.endswith("_t_arrive_d") else pl.Float64
        for col in column_names
    }
    with polars_error_note(vpacketsfiletext):
        dfvpackets = pl.read_csv(
            polars_source(vpacketsfiletext),
            separator=" ",
            has_header=False,
            comment_prefix="#",
            schema=schema,
            extra_columns="ignore",
            raise_if_empty=False,
            glob=False,
        )

    dfvpackets = drop_trailing_null_column(dfvpackets)
    raise_if_cut_line(dfvpackets, vpacketsfiletext)
    return dfvpackets.with_columns(mpirank=pl.lit(mpirank, dtype=pl.Int32))


def get_vpackets_text_columns(vpacketsfiletext: Path) -> list[str]:
    """Return the column names from the header line of a virtual packets file."""
    with zopen(vpacketsfiletext, mode="rt", encoding="utf-8") as f:
        firstline: str = f.readline()
    assert firstline.lstrip().startswith("#")
    return firstline.lstrip("#").split()


# The version of the packets parquet cache format. Increase it for a change that makes an older
# cache file incorrect, or a newer file that an older reader cannot read, e.g. a new column, a removed column, or a
# different data type. A cache keeps the names of the Stokes columns of its text file, e.g. stokes1/2/3 of an older
# ARTIS, and scan_packets renames them
CACHEVERSION = 2

# scan_packets also reads these versions. Version 1 stores dirbin, costhetabin, phibin, costheta, phi, cosphi, and
# testphi, and version 2 stores only dirbin_costheta10_phi10 and phi. An older artistools reads only version 1, thus
# it converts a batch of version 2 again and does not stop with a missing column
CACHE_OLDVERSIONS: t.Final = (1,)

# the version of the virtual packets parquet cache format. The packets of version 2 changed no column of the virtual
# packets, thus an older artistools keeps each cache of the virtual packets
VIRTUAL_CACHEVERSION: t.Final = 1

RANKS_PER_BATCH: t.Final = 100

# the number of rank files that a conversion reads at one time. 100 files of 5 MB (.zst) took 12.6 s with one thread,
# 4.5 s with 4 threads, 3.6 s with 8 threads, and 3.7 s with 14 threads
PACKET_READ_THREADS: t.Final = 8


def entry_is_file(entry: os.DirEntry[str]) -> bool:
    """Return True for a file or a link to a file. Return False for an entry that the user cannot examine.

    DirEntry.is_file follows a link, and it raises PermissionError for a link into a folder that the user cannot
    search. One such link must not stop the read of the packets in a different folder.
    """
    try:
        return entry.is_file()
    except OSError:
        return False


def entry_is_dir(entry: os.DirEntry[str]) -> bool:
    """Return True for a folder or a link to a folder. Return False for an entry that the user cannot examine."""
    try:
        return entry.is_dir()
    except OSError:
        return False


def get_folder_listing(
    folder: Path, folderlistings: dict[Path, dict[str, os.DirEntry[str]]]
) -> dict[str, os.DirEntry[str]]:
    """Return the entries of a folder by name, with a scan only for a folder that folderlistings does not hold.

    A folder that the user cannot read gives no entry. The search scans each subfolder of a model, and one such
    subfolder must not stop the read of the packets in a different folder.
    """
    if folder not in folderlistings:
        try:
            with os.scandir(folder) as entries:
                folderlistings[folder] = {entry.name: entry for entry in entries}
        except PermissionError:
            folderlistings[folder] = {}
    return folderlistings[folder]


def get_packets_run_subfolders(modelpath: Path, folderlistings: dict[Path, dict[str, os.DirEntry[str]]]) -> list[Path]:
    """Return the subfolders of a model folder that can hold the packet files of a run of this model.

    A subfolder with an input.txt holds a different model, e.g. a copy in lowres_test/, thus the result does not
    include it. get_run_subfolders applies the same rule to the other output files.
    """
    return [
        Path(entry.path)
        for entry in get_folder_listing(modelpath, folderlistings).values()
        if entry_is_dir(entry) and not folder_is_artis_model(entry.path)
    ]


def select_packets_textfolder(
    modelpath: Path, nranks: int, virtual: bool, folderlistings: dict[Path, dict[str, os.DirEntry[str]]]
) -> tuple[Path | None, dict[Path, int]]:
    """Return the folder of the packets text files that the reader reads, and the count of the ranks in each folder.

    Each run writes the files of all its ranks, thus the reader reads the files of one folder and never mixes two
    runs. The folder is the first folder that holds the most of the ranks 0 to nranks - 1. The order is the model
    folder, then its subfolders in their natural order, e.g. by job number. The counts have a key for each folder that
    holds a file of one of the ranks, in that order. A model with no text file gives None.

    The selection takes the entries of the folder listings. An entry makes a stat call only for a link, because the
    reader does not read a link to an absent file. A caller that reads several batches gives one folderlistings for
    all of them, thus each folder has one scan. For the 20 batches of a 3D kilonova model, the scans took 0.2 s each
    time the code read packets.
    """
    filenames = [get_packets_textfilename(rank, virtual) for rank in range(nranks)]
    subfolders = sorted(get_packets_run_subfolders(modelpath, folderlistings), key=natural_sort_key)
    rankcounts: dict[Path, int] = {}
    for folder in (modelpath, *subfolders):
        entries = get_folder_listing(folder, folderlistings)
        rankcount = sum(
            any(
                (entry := entries.get(f"{filename}{suffix}")) is not None and entry_is_file(entry)
                for suffix in ("", *COMPRESSED_EXTENSIONS)
            )
            for filename in filenames
        )
        if rankcount > 0:
            rankcounts[folder] = rankcount
    return max(rankcounts, key=rankcounts.__getitem__, default=None), rankcounts


def get_foldername(modelpath: Path, folder: Path) -> str:
    """Return the name of a folder of a model for a message, relative to the model folder when possible."""
    if folder == modelpath:
        return "the model folder"
    return str(folder.relative_to(modelpath)) if folder.is_relative_to(modelpath) else str(folder)


def warn_of_other_packets_textfolders(
    modelpath: Path, textfolder: Path | None, rankcounts: Mapping[Path, int], nranks: int, virtual: bool
) -> None:
    """Print a warning that names each folder of packets text files that the reader does not read.

    rankcounts and textfolder come from select_packets_textfolder for the ranks 0 to nranks - 1.
    """
    if textfolder is None or len(rankcounts) < 2:
        return

    strpackets = "virtual packets" if virtual else "packets"
    print_warning(
        f"More than one folder of {modelpath} holds {strpackets} text files: "
        + ", ".join(
            f"{get_foldername(modelpath, folder)} ({rankcount} of {nranks} ranks)"
            for folder, rankcount in rankcounts.items()
        )
        + ". Each run writes the files of all its ranks. Thus artistools reads only the files in"
        f" {get_foldername(modelpath, textfolder)}, which is the first folder with the most ranks."
    )


def find_packets_textsources(
    textfolder: Path | None, filenames: Sequence[str], folderlistings: dict[Path, dict[str, os.DirEntry[str]]]
) -> dict[str, os.DirEntry[str]]:
    """Return the text file of each file name in the folder that select_packets_textfolder gives.

    The function gives no file for None or for a file name that the folder does not hold. A caller that reads several
    batches gives one folderlistings for all of them, thus the folder has one scan.
    """
    if textfolder is None:
        return {}

    entries = get_folder_listing(textfolder, folderlistings)
    found: dict[str, os.DirEntry[str]] = {}
    for filename in filenames:
        # the compression order of the source reader
        for suffix in ("", *COMPRESSED_EXTENSIONS):
            if (entry := entries.get(f"{filename}{suffix}")) is None or not entry_is_file(entry):
                continue
            # A folder can permit a scan but prevent access to the files.
            with contextlib.suppress(OSError):
                entry.stat()
                found[filename] = entry
                break
    return found


class PacketsTextState(t.NamedTuple):
    """The state of the packets text file of one rank, which the cache of its batch keeps in its metadata."""

    # the path is relative to the model folder and has no compression extension
    path: str
    compression: str
    mtime: float
    size: int
    # A move of the file in one file system, e.g. by mv, keeps the device and the inode. A record of a development
    # version has neither. The record must stay readable, because its cache can be the only copy of the packets
    device: int | None = None
    inode: int | None = None


def get_packets_text_state(modelpath: Path, textfile: Path, filestat: os.stat_result) -> PacketsTextState:
    """Return the state of the text file of a rank from a stat result of the file."""
    return PacketsTextState(
        path=without_compressed_extension(textfile).relative_to(modelpath).as_posix(),
        compression=get_text_compression([textfile]),
        mtime=filestat.st_mtime,
        size=filestat.st_size,
        device=filestat.st_dev,
        inode=filestat.st_ino,
    )


def is_moved_text_file(stamped: PacketsTextState, current: PacketsTextState) -> bool:
    """Return True if a user moved the file of the record to a different path with no change.

    The text files of a different run have the same names, and their times and sizes can agree within the tolerance
    of the time check. A file system can give the inode of a deleted file to a new file. Thus the check needs the
    same device, the same inode, the same time, and the same size.
    """
    return (
        bool(stamped.inode)
        and stamped.device is not None
        and (stamped.device, stamped.inode, stamped.mtime, stamped.size)
        == (current.device, current.inode, current.mtime, current.size)
    )


def read_packets_text_record(parquetfilepath: Path) -> list[PacketsTextState] | None:
    """Return the state of the text file of each rank that a packets cache keeps as its record, or None.

    A cache of an earlier artistools version has no record. A record that is not readable gives a ValueError.
    """
    record = pl.read_parquet_metadata(parquetfilepath).get("textsource_states")
    if record is None:
        return None
    try:
        return [
            PacketsTextState(
                str(state["path"]),
                str(state["compression"]),
                float(state["mtime"]),
                int(state["size"]),
                device=None if state.get("device") is None else int(state["device"]),
                inode=None if state.get("inode") is None else int(state["inode"]),
            )
            for state in json.loads(record)
        ]
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        msg = "the record of the text files in the cache is not readable"
        raise ValueError(msg) from exc


def get_packets_record_source(modelpath: Path, parquetfilepath: Path) -> tuple[Path, float] | None:
    """Return the folder of the text files in the record of a packets cache and their newest time, or None.

    A cache with no record, or a cache that artistools cannot read, gives None.
    """
    try:
        recordstates = read_packets_text_record(parquetfilepath)
    except (pl.exceptions.PolarsError, OSError, ValueError):
        return None
    if not recordstates:
        return None
    return (modelpath / recordstates[0].path).parent, max(state.mtime for state in recordstates)


def get_packets_record_folder(modelpath: Path, parquetfilepath: Path) -> Path | None:
    """Return the folder of the text files in the record of a packets cache, or None with no record."""
    source = get_packets_record_source(modelpath, parquetfilepath)
    return None if source is None else source[0]


def get_packets_text_change(parquetfilepath: Path, textstates: Sequence[PacketsTextState]) -> str | None:
    """Return the reason why the text files of a complete batch are not the text files of its cache, or None.

    The newest time of the batch does not show a change of an older file, e.g. by a copy that keeps the times. Thus
    the cache keeps the state of the file of each rank. A tool that compresses a file, e.g. zstd, keeps its time and
    changes its size. Thus the check compares the sizes only when the file has the compression of its record. A cache
    of an earlier artistools version has no record, and the check then compares only the newest time.
    """
    try:
        stampedstates = read_packets_text_record(parquetfilepath)
    except (pl.exceptions.PolarsError, OSError) as exc:
        return f"the file is not a readable parquet file ({type(exc).__name__}: {exc})"
    except ValueError as exc:
        return str(exc)
    if stampedstates is None:
        return None

    if len(stampedstates) != len(textstates):
        return f"the cache has a record of {len(stampedstates)} text files, but the batch has {len(textstates)}"

    for stamped, current in zip(stampedstates, textstates, strict=True):
        if current.path != stamped.path and not is_moved_text_file(stamped, current):
            return f"the cache is from the text file {stamped.path}, but the text file is now {current.path}"
        if not mtime_matches_stamp(str(stamped.mtime), current.mtime):
            return (
                f"the text file {current.path} changed at {format_mtime(current.mtime)}, but the cache has the time"
                f" {format_mtime(stamped.mtime)} for it"
            )
        if current.compression == stamped.compression and current.size != stamped.size:
            return (
                f"the text file {current.path} had {stamped.size} bytes when artistools wrote the cache, but it now"
                f" has {current.size} bytes"
            )
    return None


def get_packets_cache_missing_ranks(
    modelpath: Path,
    parquetfilepath: Path,
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]],
    textfolder: Path | None = None,
) -> tuple[list[int], Path | None]:
    """Return the ranks of a batch cache with an absent text file, and the folder of its text files.

    No conversion can make a cache with such a rank again. The record of the cache gives the text file of each rank. A
    different job folder can hold the files of the same ranks. These files do not hold the packets of the cache.

    With a record, the check examines only whether each file exists. packets_text_is_older_than_record compares the
    times, because a cache with older text files is also an only copy. A file that a user moved with no change counts
    as present.

    A cache of an earlier artistools version has no record. The check then uses the folder that
    select_packets_textfolder gives for the ranks of input.txt, which is None for a model with no text file. The text
    files of the same ranks there can be from a different run. Thus the newest time of these files must agree with
    the stamp of the cache, as the reader requires for such a cache. Otherwise the function gives a ValueError.

    A different run writes its files at a later time. Only a copy that keeps the times, e.g. by cp -p, gives the time
    of the stamp, and such a copy holds the same packets. A stricter rule makes each cache of an earlier version an
    only copy. The reader does not convert the text files again for such a cache.
    """
    virtual = parquetfilepath.name.startswith("vpackets")
    firstrank, lastrank = (int(part) for part in parquetfilepath.name.split(".")[0].split("_")[1:3])
    ranks = range(firstrank, lastrank + 1)
    recordstates = read_packets_text_record(parquetfilepath)
    if recordstates is not None:
        missingranks, recordfolder = get_packets_record_missing_ranks(modelpath, ranks, recordstates, folderlistings)
        if not missingranks or recordfolder == textfolder:
            return missingranks, recordfolder
        # a user can move the text files, e.g. into packets/ for exspec. The reader then still reads the cache
        if textfolder is None:
            textfolder, _ = select_packets_textfolder(modelpath, get_nprocs(modelpath), virtual, folderlistings)
        if textfolder is not None and is_moved_record(modelpath, recordstates, textfolder, folderlistings):
            return [], textfolder
        return missingranks, recordfolder

    filenames = {get_packets_textfilename(rank, virtual): rank for rank in ranks}
    if textfolder is None:
        textfolder, _ = select_packets_textfolder(modelpath, get_nprocs(modelpath), virtual, folderlistings)
    textsources = find_packets_textsources(textfolder, list(filenames), folderlistings)
    missingranks = [rank for filename, rank in filenames.items() if filename not in textsources]
    if textfolder is None or missingranks:
        return missingranks, textfolder
    newestmtime = max(entry.stat().st_mtime for entry in textsources.values())
    if not mtime_matches_stamp(pl.read_parquet_metadata(parquetfilepath).get("textsource_mtime"), newestmtime):
        msg = (
            "the cache has no record of its text files. The text files in"
            f" {get_foldername(modelpath, textfolder)} do not have the time of the stamp of the cache"
        )
        raise ValueError(msg)
    return [], textfolder


def is_moved_record(
    modelpath: Path,
    recordstates: Sequence[PacketsTextState],
    textfolder: Path,
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]],
) -> bool:
    """Return True if textfolder holds each text file of the record, which a user moved with no change."""
    filenames = [Path(state.path).name for state in recordstates]
    textsources = find_packets_textsources(textfolder, filenames, folderlistings)
    return len(textsources) == len(filenames) and all(
        is_moved_text_file(state, get_packets_text_state(modelpath, Path(entry.path), entry.stat()))
        for state, entry in zip(recordstates, (textsources[filename] for filename in filenames), strict=True)
    )


def get_packets_record_missing_ranks(
    modelpath: Path,
    ranks: Sequence[int],
    recordstates: Sequence[PacketsTextState],
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]],
) -> tuple[list[int], Path]:
    """Return each rank whose text file in the record is absent, and the folder of these text files.

    A record that does not agree with the ranks of the cache gives a ValueError.
    """
    # the conversion reads all the files of a cache from one folder
    recordpaths = [modelpath / state.path for state in recordstates]
    recordfolders = {path.parent for path in recordpaths}
    if len(recordpaths) != len(ranks) or len(recordfolders) != 1:
        msg = "the record of the text files in the cache does not agree with the ranks of the cache"
        raise ValueError(msg)
    (recordfolder,) = recordfolders
    textsources = find_packets_textsources(
        recordfolder if recordfolder.is_dir() else None, [path.name for path in recordpaths], folderlistings
    )
    return [rank for rank, path in zip(ranks, recordpaths, strict=True) if path.name not in textsources], recordfolder


def find_older_packets_text(
    modelpath: Path, parquetfilepath: Path, folderlistings: dict[Path, dict[str, os.DirEntry[str]]]
) -> tuple[PacketsTextState, float] | None:
    """Return the record and the time of the first text file that is older than its record in a packets cache, or None.

    Older text cannot hold newer packets, thus the cache can be the only copy of its packets. One text file that is
    newer than its record shows a new run, thus the function then gives None. It also gives None if a text file is
    absent, or if the reader cannot read the cache, e.g. a cache of a different format version.
    """
    virtual = parquetfilepath.name.startswith("vpackets")
    pqmetadata, _ = read_parquet_cache_metadata(
        parquetfilepath,
        VIRTUAL_CACHEVERSION if virtual else CACHEVERSION,
        None,
        accept_unstamped=True,
        oldversions=() if virtual else CACHE_OLDVERSIONS,
    )
    if pqmetadata is None:
        return None
    try:
        recordstates = read_packets_text_record(parquetfilepath)
    except ValueError:
        return None
    if not recordstates:
        return None
    recordfolder = (modelpath / recordstates[0].path).parent
    textsources = find_packets_textsources(
        recordfolder if recordfolder.is_dir() else None,
        [Path(state.path).name for state in recordstates],
        folderlistings,
    )
    if len(textsources) < len(recordstates):
        return None
    mtimes = [textsources[Path(state.path).name].stat().st_mtime for state in recordstates]
    if any(mtime > state.mtime + MTIME_TOLERANCE_S for state, mtime in zip(recordstates, mtimes, strict=True)):
        return None
    return next(
        (
            (state, mtime)
            for state, mtime in zip(recordstates, mtimes, strict=True)
            if mtime < state.mtime - MTIME_TOLERANCE_S
        ),
        None,
    )


def packets_text_is_older_than_record(
    modelpath: Path, parquetfilepath: Path, folderlistings: dict[Path, dict[str, os.DirEntry[str]]]
) -> bool:
    """Return True if the text files of a packets cache are older than its record, see find_older_packets_text."""
    return find_older_packets_text(modelpath, parquetfilepath, folderlistings) is not None


def get_packets_rankbatch_parquetname(batch_mpiranks: Sequence[int], batchindex: int, virtual: bool) -> str:
    """Return the name of the parquet cache of a batch of ranks."""
    strpacket = "vpackets" if virtual else "packets"
    return f"{strpacket}batch{batchindex:02d}_{batch_mpiranks[0]:04d}_{batch_mpiranks[-1]:04d}.out.parquet"


def get_packets_rankbatch_parquetpath(
    modelpath: Path, batch_mpiranks: Sequence[int], batchindex: int, virtual: bool
) -> Path:
    """Return the path of the parquet cache of a batch of ranks in the cache folder of the model.

    select_packets_rankbatch_parquetpath gives the path of the cache that the reader reads.
    """
    return get_parquet_cache_name(
        modelpath
        / ("vpackets" if virtual else "packets")
        / get_packets_rankbatch_parquetname(batch_mpiranks, batchindex, virtual)
    )


def find_packets_runfolder_caches(
    modelpath: Path, cachename: str, folderlistings: dict[Path, dict[str, os.DirEntry[str]]]
) -> list[Path]:
    """Return the caches of one batch that are beside text files, in the natural order of their folders.

    The cache folder of the kind of the cache, e.g. vpackets/ for a cache of the virtual packets, is not in the
    result. The other cache folder can hold text files, e.g. the virtual packets text files in packets/.
    """
    cachefoldername = "vpackets" if cachename.startswith("vpackets") else "packets"
    subfolders = sorted(
        (folder for folder in get_packets_run_subfolders(modelpath, folderlistings) if folder.name != cachefoldername),
        key=natural_sort_key,
    )
    return [
        folder / cachename
        for folder in (modelpath, *subfolders)
        if (entry := get_folder_listing(folder, folderlistings).get(cachename)) is not None and entry_is_file(entry)
    ]


def select_packets_caches_without_text(
    modelpath: Path,
    mpirank_groups: Sequence[tuple[int, Sequence[int]]],
    virtual: bool,
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]],
) -> tuple[list[Path], Path, list[Path]] | None:
    """Return the cache of each batch for a model with no text files, their record folder, and the other folders.

    A model with no text files can hold caches in the cache folder, e.g. packets/, and beside the text files that it
    had. The record of each cache gives the folder of its text files. The function takes the caches of one such folder
    for all the batches, thus a read never mixes two runs. The caches of one run can be in two places, e.g. after the
    reader kept the only copy of one batch of an earlier run.

    The folder with the newest text files comes first, and the natural order of the folders decides a tie. The
    selection uses all the batches of input.txt, thus a read with maxpacketfiles takes the folder of a full read. If
    no folder has a cache of each batch, e.g. in a partial archive, the selection uses the batches of the read. A
    cache with no record gives no folder. If no folder has a cache of each batch of the read, the function gives None.
    """
    allgroups = get_packets_mpirank_groups(modelpath, maxpacketfiles=None)
    caches_of_folder: dict[Path, dict[int, Path]] = {}
    newest_mtimes: dict[Path, float] = {}
    for batchindex, batch_mpiranks in allgroups:
        cachefolderpath = get_packets_rankbatch_parquetpath(modelpath, batch_mpiranks, batchindex, virtual)
        runfoldercaches = find_packets_runfolder_caches(
            modelpath, get_packets_rankbatch_parquetname(batch_mpiranks, batchindex, virtual), folderlistings
        )
        for cachepath in (*([cachefolderpath] if cachefolderpath.is_file() else []), *runfoldercaches):
            if (source := get_packets_record_source(modelpath, cachepath)) is None:
                continue
            recordfolder, newest_mtime = source
            # the cache in the cache folder comes first. A second cache of one folder and one batch is an older
            # duplicate from an earlier commit of artistools
            caches_of_folder.setdefault(recordfolder, {}).setdefault(batchindex, cachepath)
            newest_mtimes[recordfolder] = max(newest_mtimes.get(recordfolder, newest_mtime), newest_mtime)

    def get_folder_order(folder: Path) -> tuple[float, tuple[tuple[int, int, str], ...]]:
        return newest_mtimes[folder], natural_sort_key(folder)

    readbatches = [batchindex for batchindex, _ in mpirank_groups]
    for neededbatches in ([batchindex for batchindex, _ in allgroups], readbatches):
        completefolders = [
            folder for folder, caches in caches_of_folder.items() if all(index in caches for index in neededbatches)
        ]
        if completefolders:
            selectedfolder = max(completefolders, key=get_folder_order)
            return (
                [caches_of_folder[selectedfolder][batchindex] for batchindex in readbatches],
                selectedfolder,
                [folder for folder in caches_of_folder if folder != selectedfolder],
            )
    return None


def packets_text_is_older(cachepath: Path, textsources: Mapping[str, os.DirEntry[str]]) -> bool:
    """Return True if the text files are older than the time stamp of a cache with no usable record.

    A cache with no valid stamp gives False.
    """
    try:
        stampedmtime = float(pl.read_parquet_metadata(cachepath)["textsource_mtime"])
    except (KeyError, ValueError):
        return False
    newestmtime = max((entry.stat().st_mtime for entry in textsources.values()), default=math.inf)
    return math.isfinite(stampedmtime) and newestmtime < stampedmtime - MTIME_TOLERANCE_S


def get_packets_cache_protection_reason(
    modelpath: Path,
    cachepath: Path,
    textfolder: Path,
    textsources: Mapping[str, os.DirEntry[str]],
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]],
) -> str | None:
    """Return the reason to keep a cache of a different run, or None if the reader can use the path.

    A cache in textfolder with no usable record is from an earlier state of the text files there. A conversion can
    replace it, unless these text files are older than the cache. A cache in use for the text files in textfolder gives
    None, and the reader then compares the times.
    """
    if not cachepath.is_file() or cachepath.stat().st_size == 0:
        return None
    try:
        missingranks, recordfolder = get_packets_cache_missing_ranks(modelpath, cachepath, folderlistings, textfolder)
    except pl.exceptions.PolarsError:
        # no reader can use a damaged file
        return None
    except OSError as exc:
        return f"artistools cannot read it. {exc}"
    except ValueError as exc:
        if cachepath.parent == textfolder and not packets_text_is_older(cachepath, textsources):
            return None
        return f"artistools cannot identify its text files. {exc}"
    if missingranks and recordfolder != textfolder:
        return f"one or more text files in {recordfolder} are absent"
    if recordfolder != textfolder and packets_text_is_older_than_record(modelpath, cachepath, folderlistings):
        return f"the text files in {recordfolder} are older than the cache"
    return None


def select_packets_rankbatch_parquetpath(
    modelpath: Path,
    batch_mpiranks: Sequence[int],
    batchindex: int,
    virtual: bool,
    textfolder: Path | None,
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]],
    cachepath_without_text: Path | None = None,
) -> Path:
    """Return the path of the parquet cache of a batch of ranks for the text files in textfolder.

    The path is in the cache folder of the model, e.g. packets/. The cache there can be the only copy of the packets
    of a different folder. Its record then names text files in that folder, and one of them is absent or they are
    older than the cache. A cache that the user cannot read is also an only copy, because artistools cannot examine it.

    A conversion of the text files in textfolder must not replace such a cache. The cache of textfolder is then beside
    its text files, e.g. 200.slurm/packetsbatch00_0000_0099.out.parquet. The reader takes that cache also when the
    cache folder holds none.

    The reader and filterpackets use the same path. A cache with no record is from the text files of a complete batch
    if its stamp agrees with their newest time. If the times differ, newer text files replace such a cache only in
    their own folder. An incomplete batch cannot replace a cache.

    A cache whose text files a user moved into textfolder with no change, e.g. by mv, stays in use.

    For a model with no text files, the caller gives the cache of the batch that select_packets_caches_without_text
    gives for all the batches of the read.
    """
    cachefolderpath = get_packets_rankbatch_parquetpath(modelpath, batch_mpiranks, batchindex, virtual)
    if textfolder is None:
        return cachefolderpath if cachepath_without_text is None else cachepath_without_text
    cachename = get_packets_rankbatch_parquetname(batch_mpiranks, batchindex, virtual)
    if textfolder != cachefolderpath.parent:
        runfolderentry = get_folder_listing(textfolder, folderlistings).get(cachename)
        if (
            runfolderentry is not None
            and entry_is_file(runfolderentry)
            and get_packets_record_folder(modelpath, textfolder / cachename) == textfolder
            and get_packets_record_folder(modelpath, cachefolderpath) != textfolder
        ):
            return textfolder / cachename
    filenames = [get_packets_textfilename(rank, virtual) for rank in batch_mpiranks]
    textsources = find_packets_textsources(textfolder, filenames, folderlistings)
    reason = get_packets_cache_protection_reason(modelpath, cachefolderpath, textfolder, textsources, folderlistings)
    if reason is None:
        return cachefolderpath

    cachepath = cachefolderpath
    if textfolder != cachefolderpath.parent:
        cachepath = textfolder / cachename
        reason = get_packets_cache_protection_reason(modelpath, cachepath, textfolder, textsources, folderlistings)
        if reason is None:
            return cachepath

    if len(textsources) < len(filenames):
        # No conversion can write a cache. The reader gives the error for the absent text files.
        return cachepath
    msg = f"artistools keeps {cachepath} because {reason}. Move the cache to a different folder."
    raise FileExistsError(msg)


def get_packets_textfilename(rank: int, virtual: bool) -> str:
    """Return the name of the text file of the packets of a rank."""
    return f"vpackets_{rank:04d}.out" if virtual else f"packets00_{rank:04d}.out"


def count_packets_textfiles(modelpath: Path) -> tuple[int, int]:
    """Return the number of packets text files that the reader reads, and the number of the other rank files.

    A run on a cluster writes its packets into a job folder, e.g. 12411848.slurm, and the reader also searches there.
    The reader reads the ranks of input.txt. A restart can use fewer ranks, and the files of the higher ranks of an
    earlier run then stay. The second number counts these files, thus a summary can name them.
    """
    nprocs = get_nprocs(modelpath)
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]] = {}
    filenames = [get_packets_textfilename(rank, virtual=False) for rank in range(nprocs)]
    textfolder, _ = select_packets_textfolder(modelpath, nprocs, virtual=False, folderlistings=folderlistings)
    readcount = len(find_packets_textsources(textfolder, filenames, folderlistings))
    subfolders = get_packets_run_subfolders(modelpath, folderlistings)
    # two earlier runs can each leave a file of one rank, thus the count takes each pair of folder and rank
    otherrankfiles = {
        (folder, int(namematch.group(1)))
        for folder in (modelpath, *subfolders)
        for name in get_folder_listing(folder, folderlistings)
        if (namematch := re.fullmatch(rf"packets00_(\d+)\.out{COMPRESSED_EXTENSION_PATTERN}?", name)) is not None
        and int(namematch.group(1)) >= nprocs
    }
    return readcount, len(otherrankfiles)


def get_first_packets_file(modelpath: Path) -> Path | None:
    """Return the packets text file of the first rank, or the parquet cache of the first batch, or None.

    The name of a cache holds the ranks of its batch. A cache of an earlier run with a different number of ranks is
    not the cache that scan_packets reads. If only such a cache exists, the function returns None. For a model with
    no text files, the cache is the cache that select_packets_caches_without_text gives.
    """
    textfile = firstexisting_or_none(get_packets_textfilename(0, virtual=False), folder=modelpath)
    if textfile is not None:
        return textfile
    # the name of the cache needs the number of ranks in input.txt, thus the function reads that file only if a
    # cache exists. The cache is in packets/, or beside text files that are now absent
    if not any(
        any(modelpath.glob(pattern))
        for pattern in (
            "packets/packetsbatch00_*.parquet.tmp",
            "packetsbatch00_*.parquet",
            "*/packetsbatch00_*.parquet",
        )
    ):
        return None
    mpirank_groups = get_packets_mpirank_groups(modelpath, maxpacketfiles=None)
    batchindex, batch_mpiranks = mpirank_groups[0]
    selection = select_packets_caches_without_text(modelpath, mpirank_groups[:1], virtual=False, folderlistings={})
    parquetfile = (
        get_packets_rankbatch_parquetpath(modelpath, batch_mpiranks, batchindex, virtual=False)
        if selection is None
        else selection[0][0]
    )
    return parquetfile if parquetfile.is_file() else None


@on_model_host
def has_packets_files(modelpath: Path) -> bool:
    """Return True if the model holds the packets text files, or the parquet cache of their first batch.

    A model can keep only the parquet cache of its packets. The host of a remote path gives the answer.
    """
    return get_first_packets_file(modelpath) is not None


@on_model_host
def get_packets_column_names(modelpath: Path) -> list[str] | None:
    """Return the names of the stored columns of the packets of a model, or None if the model holds no packets.

    The text file of the first rank gives the names, or else the parquet cache of the first batch. scan_packets gives
    more columns, e.g. dirbin, costhetabin, and costheta. The host of a remote path gives the answer.
    """
    packetsfile = get_first_packets_file(modelpath)
    if packetsfile is None:
        return None
    if packetsfile.name.endswith((".parquet", ".parquet.tmp")):
        return list(pl.read_parquet_schema(packetsfile))
    return get_packets_text_columns(packetsfile, modelpath)


def get_packets_rankbatch_parquetfile(
    modelpath: Path | str,
    batch_mpiranks: Sequence[int],
    batchindex: int,
    virtual: bool,
    textfolder: Path | None,
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]],
    cachepath_without_text: Path | None = None,
) -> Path:
    """Return the path of the parquet file of the packets of a batch of MPI ranks.

    If the file does not exist or is stale, the function first makes it from the text files in textfolder. The caller
    gives the folder that select_packets_textfolder returns for all the ranks of the read. Thus all the batches of one
    read take the files of one run. select_packets_rankbatch_parquetpath gives the path, thus a conversion does not
    replace the only copy of the packets of a different folder.
    """
    modelpath = Path(modelpath)
    text_filenames = [get_packets_textfilename(rank, virtual) for rank in batch_mpiranks]

    parquetfilepath = select_packets_rankbatch_parquetpath(
        modelpath, batch_mpiranks, batchindex, virtual, textfolder, folderlistings, cachepath_without_text
    )

    # the check of the cache and the conversion use one scan of the folder
    textsources = find_packets_textsources(textfolder, text_filenames, folderlistings)
    conversion_needed = True
    outdatedparquet: tuple[int, int] | None = None
    if parquetfilepath.is_file():
        parquetstat = parquetfilepath.stat()
        # the file of one rank can change alone, e.g. while a copy of the job folder is not complete. Thus the check
        # uses each file of the batch. The folder listings give each state with one stat call and no new scan
        textstates = [
            get_packets_text_state(modelpath, Path(entry.path), entry.stat())
            for filename in text_filenames
            if (entry := textsources.get(filename)) is not None
        ]
        allranksfound = len(textstates) == len(batch_mpiranks)
        stalereason = rankbatch_parquet_staleness(
            parquetfilepath,
            VIRTUAL_CACHEVERSION if virtual else CACHEVERSION,
            max((state.mtime for state in textstates), default=None),
            textsource_complete=allranksfound,
            oldversions=() if virtual else CACHE_OLDVERSIONS,
        )
        if stalereason is None and allranksfound:
            stalereason = get_packets_text_change(parquetfilepath, textstates)

        recordfolder = (
            None if allranksfound or textfolder is None else get_packets_record_folder(modelpath, parquetfilepath)
        )
        if recordfolder is not None and recordfolder != textfolder:
            # the read takes the packets of one folder. The conversion below gives the error of the absent text files
            print_warning(
                f"{parquetfilepath.relative_to(modelpath)} holds the packets of the text files in {recordfolder}, but"
                f" artistools reads the text files in {textfolder}. Thus artistools does not read this cache for"
                f" ranks {batch_mpiranks[0]} to {batch_mpiranks[-1]}."
            )
        elif stalereason is None:
            conversion_needed = False
        elif allranksfound and (oldertext := find_older_packets_text(modelpath, parquetfilepath, folderlistings)):
            conversion_needed = False
            olderstate, oldermtime = oldertext
            print_warning(
                f"The text file {olderstate.path} has the time {format_mtime(oldermtime)}, which is older than the text"
                f" of the cache {parquetfilepath}, {format_mtime(olderstate.mtime)}. artistools keeps the cache and"
                " reads it. To read the text file, delete the cache."
            )
        elif allranksfound:
            # the identity comes from the stat that showed the file is outdated, so only that exact
            # file can be replaced by this rank's rewrite
            outdatedparquet = get_file_identity(parquetstat)
            # leave the outdated file in place: write_parquet_atomic() puts the new one at the path in
            # one step, so the path always resolves to a complete parquet. Deleting it first opens a
            # window in which a concurrent reader (another rank, or another pytest-xdist worker) finds
            # it missing or half-swapped
            print(
                f"  {parquetfilepath.relative_to(modelpath)} is not a current cache of the text files of"
                f" ranks {batch_mpiranks[0]} to {batch_mpiranks[-1]}, because {stalereason}."
                " File will be regenerated..."
            )
        elif parquet_is_readable(parquetfilepath):
            # the text files are incomplete, thus no conversion can replace this cache. The data can
            # be older than the text files that remain, thus the user needs a warning
            conversion_needed = False
            print_warning(
                f"{parquetfilepath.relative_to(modelpath)} is not a current cache of the text files of"
                f" ranks {batch_mpiranks[0]} to {batch_mpiranks[-1]}, because {stalereason}."
                " The text files of the batch are incomplete, thus artistools uses the cache as it is."
            )

    if conversion_needed:
        from concurrent.futures import ThreadPoolExecutor

        time_start_load = time.perf_counter()
        print(f"  Generating {parquetfilepath.relative_to(modelpath)}...")

        # firstexisting gives the error of an absent file, which names each form of the file. It searches only
        # textfolder, because the reader must not take the file of a rank from a different run
        text_file_paths = [
            Path(textsources[filename].path)
            if filename in textsources
            else firstexisting(
                filename, folder=textfolder or modelpath, tryzipped=True, search_subfolders=textfolder is None
            )
            for filename in text_filenames
        ]
        # a model with no text files must not get an empty cache folder, because a check for packets then finds it
        make_cache_folder(parquetfilepath.parent, modelpath)

        # the states come before the read, thus a change of a file during the read makes the new cache stale
        textstates = [get_packets_text_state(modelpath, path, path.stat()) for path in text_file_paths]

        column_names = (
            get_vpackets_text_columns(text_file_paths[0])
            if virtual
            else get_packets_text_columns(text_file_paths[0], modelpath=modelpath)
        )

        ftextreader = read_virtual_packets_text_file if virtual else readfile_text

        def read_lazyframe(text_file_path: Path) -> pl.LazyFrame:
            if outdatedparquet is not None:
                # a cut inside the last number gives a valid number, thus only the absent line end shows the cut
                raise_if_no_final_line_end(text_file_path)
            return ftextreader(text_file_path, column_names=column_names).lazy()

        # each reader releases the GIL and a process would copy each frame back, thus the code uses threads.
        # map gives the results in the order of the ranks, thus the order of the rows does not change
        with ThreadPoolExecutor(max_workers=PACKET_READ_THREADS) as executor:
            pldf_batch = pl.concat(
                list(
                    get_progress_class()(
                        executor.map(read_lazyframe, text_file_paths),
                        total=len(text_file_paths),
                        desc="Reading packet files",
                        unit="file",
                    )
                ),
                how="vertical",
            )

        if virtual:
            pldf_batch = pldf_batch.sort(by=["dir0_t_arrive_d"])
        else:
            pldf_batch = pldf_batch.with_columns(
                t_arrive_d=(
                    (
                        pl.col("escape_time")
                        - (
                            pl.col("posx") * pl.col("dirx")
                            + pl.col("posy") * pl.col("diry")
                            + pl.col("posz") * pl.col("dirz")
                        )
                        / CLIGHT
                    )
                    / day_to_s
                ).cast(pl.Float32)
            ).sort(by=["type_id", "escape_type_id", "t_arrive_d"])

            pldf_batch = add_cache_direction_columns(pldf_batch.lazy()).collect()

        print(
            f"   Took {time.perf_counter() - time_start_load:.1f} seconds. Writing parquet file...", end="", flush=True
        )
        time_start_write = time.perf_counter()
        write_parquet_atomic(
            pldf_batch,
            parquetfilepath,
            metadata={
                "creationtimeutc": str(dt.datetime.now(dt.UTC)),
                "cacheversion": str(VIRTUAL_CACHEVERSION if virtual else CACHEVERSION),
                # the newest time of the batch. An earlier artistools version and the check of a batch with absent
                # text files use it
                "textsource_mtime": str(max(state.mtime for state in textstates)),
                "textsource_states": json.dumps([state._asdict() for state in textstates]),
            },
            replaces=outdatedparquet,
        )
        print(f"Took {time.perf_counter() - time_start_write:.1f} seconds")

    return parquetfilepath


def get_packets_mpirank_groups(modelpath: Path, maxpacketfiles: int | None) -> list[tuple[int, tuple[int, ...]]]:
    """Return the index and the ranks of each batch that the reader reads."""
    mpirank_groups_all = list(enumerate(batched(range(get_nprocs(modelpath)), RANKS_PER_BATCH, strict=False)))
    mpirank_groups = [
        (batchindex, batch_mpiranks)
        for batchindex, batch_mpiranks in mpirank_groups_all
        if maxpacketfiles is None or batch_mpiranks[-1] < maxpacketfiles
    ]

    if not mpirank_groups:
        msg = f"No packets batches selected. Set maxpacketfiles to at least {mpirank_groups_all[0][1][-1] + 1}"
        raise ValueError(msg)

    return mpirank_groups


@clear_at_reload("output")
@lru_cache(maxsize=8)
def find_first_rank_textfiles(
    modelpath: Path, firstranks: tuple[int, ...], virtual: bool
) -> tuple[tuple[Path, ...], tuple[tuple[Path, int], ...]]:
    """Return the text file of the first rank in each batch, and the time of each scanned folder.

    The scan of the folders is slow on a network drive, thus the result stays in memory between two reads. A new
    text file changes the time of its folder, and a new subfolder changes the time of the model folder. Thus the
    times of the folders show when the result is old. The function reads the times before the scan, thus the times
    also show a change during the scan.
    """
    with os.scandir(modelpath) as entries:
        subfolders = [Path(entry.path) for entry in entries if entry_is_dir(entry)]
    foldermtimes = tuple((folder, folder.stat().st_mtime_ns) for folder in (modelpath, *subfolders))
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]] = {}
    textfolder, _ = select_packets_textfolder(modelpath, get_nprocs(modelpath), virtual, folderlistings)
    filenames = [get_packets_textfilename(rank, virtual) for rank in firstranks]
    textsources = find_packets_textsources(textfolder, filenames, folderlistings)
    textfiles = tuple(Path(entry.path) for entry in textsources.values())
    return textfiles, foldermtimes


def get_packets_cache_fingerprint(
    modelpath: Path, mpirank_groups: Sequence[tuple[int, tuple[int, ...]]], virtual: bool
) -> tuple[tuple[tuple[Path, int], ...], tuple[tuple[int, int, int, int] | None, ...]] | None:
    """Return the path and the modification time of the first text file of each batch, and the state of each cache.

    The check of a batch reads every text file of the batch and the cache. This value holds only the first text
    file of each batch. A stat of each file at each plot is slow on a network drive. Thus a change of only
    a later rank shows in a new process, or after Reload Data clears the result. The function returns None if a
    folder of the last scan changed, or if a text file of the last scan does not exist now. The fingerprint holds the
    path, because the files of a different run can have the same times.

    The cache of a batch can be in the cache folder or beside the text files. Thus the fingerprint holds the state of
    each path. A model with no text files can read a cache in each scanned folder. A new, deleted, or replaced cache
    there changes the time of its folder. Thus the fingerprint of such a model holds the times of the folders. A stat
    of each cache name in each folder fails in a folder that the user cannot read.
    """
    firsttextfiles, foldermtimes = find_first_rank_textfiles(
        modelpath, tuple(batch_mpiranks[0] for _, batch_mpiranks in mpirank_groups), virtual
    )
    try:
        if any(folder.stat().st_mtime_ns != mtime for folder, mtime in foldermtimes):
            return None
        textmtimes = tuple((path, path.stat().st_mtime_ns) for path in firsttextfiles)
    except FileNotFoundError:
        return None
    if not firsttextfiles:
        textmtimes = foldermtimes
    textfolder = firsttextfiles[0].parent if firsttextfiles else None
    cachestates: list[tuple[int, int, int, int] | None] = []
    for batchindex, batch_mpiranks in mpirank_groups:
        cachepaths = [get_packets_rankbatch_parquetpath(modelpath, batch_mpiranks, batchindex, virtual)]
        if textfolder is not None and textfolder != cachepaths[0].parent:
            cachepaths.append(textfolder / get_packets_rankbatch_parquetname(batch_mpiranks, batchindex, virtual))
        for cachepath in cachepaths:
            try:
                cachestates.append(get_file_state(cachepath))
            except FileNotFoundError:
                cachestates.append(None)
    return textmtimes, tuple(cachestates)


def get_packets_batch_parquet_paths(
    modelpath: str | Path, maxpacketfiles: int | None = None, virtual: bool = False
) -> tuple[int, list[Path]]:
    """Return the number of ranks that the reader reads and the paths of the parquet caches.

    The function makes each outdated cache from the text files. The result of the check of the caches stays in
    memory. For a model of 20 batches, the check took 9 ms at each plot of the spectrum viewer. A new check runs only
    when the text file of the first rank of a batch changes, when a cache changes, or when a folder of the scan
    changes.
    """
    check_local_path(modelpath)
    modelpath = Path(modelpath).absolute()
    mpirank_groups = get_packets_mpirank_groups(modelpath, maxpacketfiles)
    fingerprint = get_packets_cache_fingerprint(modelpath, mpirank_groups, virtual)
    if fingerprint is None:
        # the result of the last scan is old, thus a new scan finds the text files that the reader reads now
        find_first_rank_textfiles.cache_clear()
        fingerprint = get_packets_cache_fingerprint(modelpath, mpirank_groups, virtual)

    if fingerprint is None:
        # a folder changed during the new scan, thus the check runs now and its result does not stay in memory
        nprocs_read, parquetpacketsfiles = check_packets_batch_parquet_paths.__wrapped__(
            modelpath, maxpacketfiles, virtual, ((), ())
        )
    else:
        misses = check_packets_batch_parquet_paths.cache_info().misses
        nprocs_read, parquetpacketsfiles = check_packets_batch_parquet_paths(
            modelpath, maxpacketfiles, virtual, fingerprint
        )
        # a check that converts the text files writes a cache, thus the key holds the state before the write. A later
        # deletion of that cache gives the same key again. Then the result of that key names the deleted cache
        if (
            check_packets_batch_parquet_paths.cache_info().misses > misses
            and get_packets_cache_fingerprint(modelpath, mpirank_groups, virtual) != fingerprint
        ):
            check_packets_batch_parquet_paths.cache_clear()
    return nprocs_read, list(parquetpacketsfiles)


@clear_at_reload("output")
@lru_cache(maxsize=8)
def check_packets_batch_parquet_paths(
    modelpath: Path,
    maxpacketfiles: int | None,
    virtual: bool,
    fingerprint: tuple[tuple[tuple[Path, int], ...], tuple[tuple[int, int, int, int] | None, ...]],  # ruff:ignore[unused-function-parameter]
) -> tuple[int, tuple[Path, ...]]:
    """Return the number of ranks and the parquet caches of the batches, and make each outdated cache.

    The fingerprint is part of the lru_cache key, thus a change of a file gives a new check.
    """
    nprocs = get_nprocs(modelpath)
    mpirank_groups = get_packets_mpirank_groups(modelpath, maxpacketfiles)

    if maxpacketfiles is not None and nprocs > maxpacketfiles:
        nprocs_read = mpirank_groups[-1][1][-1] + 1
        print(f"Reading packets from the first {nprocs_read} of {nprocs} ranks")
    else:
        print(f"Reading packets from {nprocs} ranks")

    # the selection takes all the ranks of input.txt, thus the batches of a read with maxpacketfiles take the folder of
    # a full read. All the batches use one scan of each folder
    folderlistings: dict[Path, dict[str, os.DirEntry[str]]] = {}
    textfolder, rankcounts = select_packets_textfolder(modelpath, nprocs, virtual, folderlistings)
    warn_of_other_packets_textfolders(modelpath, textfolder, rankcounts, nprocs, virtual)
    selection = (
        select_packets_caches_without_text(modelpath, mpirank_groups, virtual, folderlistings)
        if textfolder is None
        else None
    )
    caches_without_text = None if selection is None else selection[0]
    parquetpacketsfiles = tuple(
        get_packets_rankbatch_parquetfile(
            modelpath,
            batch_mpiranks=batch_mpiranks,
            batchindex=batchindex,
            virtual=virtual,
            textfolder=textfolder,
            folderlistings=folderlistings,
            cachepath_without_text=caches_without_text[batchnumber] if caches_without_text is not None else None,
        )
        for batchnumber, (batchindex, batch_mpiranks) in enumerate(mpirank_groups)
    )
    keptcaches = [
        cachefolderpath
        for (batchindex, batch_mpiranks), parquetfile in zip(mpirank_groups, parquetpacketsfiles, strict=True)
        if (cachefolderpath := get_packets_rankbatch_parquetpath(modelpath, batch_mpiranks, batchindex, virtual))
        != parquetfile
        and cachefolderpath.is_file()
    ]
    if keptcaches and textfolder is not None:
        recordfolder = get_packets_record_folder(modelpath, keptcaches[0])
        if recordfolder is None:
            reason = "artistools cannot identify its text files"
        elif packets_text_is_older_than_record(modelpath, keptcaches[0], folderlistings):
            reason = f"the text files in {get_foldername(modelpath, recordfolder)} are older than the cache"
        else:
            reason = f"one or more text files in {get_foldername(modelpath, recordfolder)} are absent"
        print_warning(
            f"{keptcaches[0].relative_to(modelpath)} can be the only copy of its packets because {reason}."
            f" This applies to {len(keptcaches)} of {len(parquetpacketsfiles)} batches. artistools keeps each of"
            " these caches and does not read it. The caches of the text files in"
            f" {get_foldername(modelpath, textfolder)} are in that folder."
        )
    if selection is not None and (otherfolders := selection[2]):
        print_warning(
            f"{modelpath} holds no {'virtual packets' if virtual else 'packets'} text files, and it holds caches of the"
            " text files of more than one folder. artistools reads the caches of the text files in"
            f" {get_foldername(modelpath, selection[1])}, because these text files are the newest."
            " It does not read the caches of the text files in"
            f" {', '.join(get_foldername(modelpath, folder) for folder in otherfolders)}."
        )
    if textfolder is None:
        # with text files, the check of each batch compares the folder of the record with the folder of the text files
        recordfolders = sorted(
            {
                get_foldername(modelpath, recordfolder)
                for parquetfile in parquetpacketsfiles
                if (recordfolder := get_packets_record_folder(modelpath, parquetfile)) is not None
            },
            key=natural_sort_key,
        )
        if len(recordfolders) > 1:
            print_warning(
                f"{modelpath} holds no {'virtual packets' if virtual else 'packets'} text files, and the caches of"
                f" this read are from the text files of more than one folder: {', '.join(recordfolders)}. The read"
                " can thus hold the packets of two runs."
            )
    nprocs_read = sum(len(batch_mpiranks) for _, batch_mpiranks in mpirank_groups)
    return nprocs_read, parquetpacketsfiles


def print_parquet_size(parquetfiles: Sequence[Path]) -> None:
    """Print the total size and the count of the packet batch caches that a scan reads."""
    packetsdatasize_gib = sum(f.stat().st_size for f in parquetfiles) / 1024 / 1024 / 1024
    print(f"  Total parquet size is {packetsdatasize_gib:.1f} GiB (from {len(parquetfiles)} batches)")


def scan_virtual_packets(modelpath: str | Path, maxpacketfiles: int | None = None) -> tuple[int, pl.LazyFrame]:
    """Return the number of MPI ranks read and a lazy frame of all of the model's virtual packets."""
    nprocs_read, vpacketparquetfiles = get_packets_batch_parquet_paths(
        modelpath, maxpacketfiles=maxpacketfiles, virtual=True
    )

    print_parquet_size(vpacketparquetfiles)

    # add some extra columns to imitate the real packets
    dfpackets = pl.scan_parquet(vpacketparquetfiles, glob=False).with_columns(
        type_id=type_ids["TYPE_ESCAPE"], escape_type_id=type_ids["TYPE_RPKT"]
    )

    npkts_total = dfpackets.select(pl.len()).collect().item()
    print(f"  Files contain {npkts_total:.2e} virtual packet events (shared among directions and opacity choices)")

    return nprocs_read, dfpackets


def scan_packets_batch_parquet(packetsparquetfile: Path) -> pl.LazyFrame:
    """Return a LazyFrame of one batch cache of the packets, with the columns of the current cache version.

    The batches of one model can have different cache versions, and a scan of all the files together needs one
    schema. A cache of version 1 holds a dirbin of 10 cos θ bins and 10 ϕ bins, and its other bins and angles come
    again from dirbin and the directions. A cache with no column for the current bin counts gets the bins from the
    directions.
    """
    # an older ARTIS names the Stokes columns stokes1/2/3, where stokes1 holds the redundant I=1.0. Thus stokes2 is
    # the stokes_q and stokes3 is the stokes_u of the current ARTIS. An older ARTIS names the flag
    # originated_from_particlenotgamma as originated_from_positron. A cache keeps the names and the types of its text
    # file. A different cache needs a new cache version, and each older cache then needs a new conversion. The flag is
    # Boolean in a cache of the older name and an integer in a cache of the current name
    return add_cache_direction_columns(
        pl
        .scan_parquet(packetsparquetfile, glob=False)
        .rename(
            {
                "stokes2": "stokes_q",
                "stokes3": "stokes_u",
                "originated_from_positron": "originated_from_particlenotgamma",
                "dirbin": get_dirbin_column_name(ncosthetabins=10, nphibins=10),
            },
            strict=False,
        )
        .drop(["costhetabin", "phibin", "costheta", "cosphi", "testphi"], strict=False)
        .with_columns(cs.by_name("originated_from_particlenotgamma", require_all=False).cast(pl.Boolean))
    )


def scan_packets(
    modelpath: str | Path,
    maxpacketfiles: int | None = None,
    packet_type: str | None = None,
    escape_type: str | None = None,
) -> tuple[int, pl.LazyFrame]:
    """Return the number of MPI ranks that the reader reads, and a LazyFrame of the packets of the model.

    Divide a sum of the packet energies by the number of ranks, e.g. for a luminosity. The main columns are:

    - type_id and escape_type_id, the type of the packet and its escape type (see type_ids);
    - posx, posy, and posz (cm), the position, which is the escape position for an escaped packet;
    - dirx, diry, and dirz, the direction;
    - e_rf and e_cmf (erg), the energy in the rest frame and in the comoving frame;
    - nu_rf and nu_cmf (Hz), the frequency in the rest frame and in the comoving frame;
    - tdecay, escape_time, and em_time (s), the time of the decay, of the escape, and of the last emission;
    - t_arrive_d (days), the arrival time at an observer at a large distance;
    - costheta, phi, and dirbin, the direction and its direction bin.

    maxpacketfiles reads only the whole batches of 100 ranks below it, e.g. 150 reads 100 files. A value below the
    number of ranks of the first batch raises ValueError. packet_type keeps one type, e.g. "TYPE_ESCAPE".
    escape_type keeps the escaped packets of one type, "TYPE_RPKT" or "TYPE_GAMMA".

    Before it returns, the reader writes a parquet cache for each batch of 100 packets files that has no current cache.
    On a large model, this takes many minutes. get_packets_column_names gives the columns of the packets files and
    writes no cache. For an older ARTIS, the LazyFrame does not have some of these columns, e.g. interactions. The
    reader stops with an error for a remote model.
    """
    if escape_type not in {None, "TYPE_RPKT", "TYPE_GAMMA"}:
        msg = f"Unknown escape type {escape_type}"
        raise ValueError(msg)
    if escape_type is not None:
        assert packet_type in {None, "TYPE_ESCAPE"}

    nprocs_read, packetsparquetfiles = get_packets_batch_parquet_paths(modelpath, maxpacketfiles)

    print_parquet_size(packetsparquetfiles)

    pldfpackets = pl.concat(
        [scan_packets_batch_parquet(packetsparquetfile) for packetsparquetfile in packetsparquetfiles], how="diagonal"
    )
    # bin_packet_directions_polars gives the stored bins the name dirbin, thus the cache column is a copy
    pldfpackets = add_packet_directions_lazypolars(bin_packet_directions_polars(pldfpackets)).drop(
        get_dirbin_column_name()
    )

    if {"true_emission_velocity", "trueem_time"} <= set(pldfpackets.collect_schema().names()):
        # an old packets file holds a thermal emission velocity of 0 for a packet with no thermal emission record
        pldfpackets = pldfpackets.with_columns(
            pl.when(has_emission_record_expr("trueem")).then(pl.col("true_emission_velocity")).otherwise(math.nan)
        )

    npkts_total = pldfpackets.select(pl.len()).collect().item()
    print(f"  Files contain {npkts_total:.2e} packets from {nprocs_read} ranks")

    if escape_type is not None:
        pldfpackets = pldfpackets.filter(
            (pl.col("type_id") == type_ids["TYPE_ESCAPE"]) & (pl.col("escape_type_id") == type_ids[escape_type])
        )
        # ARTIS removes the escaped gamma packets before it writes the packets files, unless
        # KEEP_ESCAPED_GAMMAS is true. Thus an empty frame gives a luminosity of zero that is not correct
        if escape_type == "TYPE_GAMMA" and pldfpackets.select("type_id").head(1).collect().is_empty():
            msg = (
                f"The packets files of {modelpath} hold no escaped gamma packets. ARTIS writes them only with"
                " KEEP_ESCAPED_GAMMAS = true in artisoptions.h, thus the packets give no gamma-ray light curve and"
                " no gamma-ray spectrum"
            )
            raise ValueError(msg)
    elif packet_type:
        pldfpackets = pldfpackets.filter(pl.col("type_id") == type_ids[packet_type])

    return nprocs_read, pldfpackets


def get_dirbin_column_name(ncosthetabins: int | None = None, nphibins: int | None = None) -> str:
    """Return the name of the cache column of the direction bin for a count of cos θ bins and ϕ bins."""
    if ncosthetabins is None:
        ncosthetabins = get_viewingdirection_costhetabincount()
    if nphibins is None:
        nphibins = get_viewingdirection_phibincount()
    return f"dirbin_costheta{ncosthetabins}_phi{nphibins}"


def get_packet_phi_expr(columns: Collection[str]) -> pl.Expr:
    """Return the Float32 ϕ of the direction of each packet: the column phi if columns holds it, else an atan2."""
    # the phi bins of plotspherical took 0.67 s with an atan2 for each packet and 0.47 s with a stored phi, for 7e7
    # packets. Thus the cache stores phi, which takes about 4 % of the file
    if "phi" in columns:
        return pl.col("phi")
    return get_phi_expr(pl.col("dirx"), pl.col("diry"), pl.col("dirz")).cast(pl.Float32)


def get_packet_costheta_expr() -> pl.Expr:
    """Return the Float32 cos θ of the direction of each packet.

    ARTIS writes each direction as a unit vector with 6 significant digits, thus cos θ is dirz.
    """
    # |dir| differs from 1 by at most 8.9e-7 for 9.6e7 packets of the 3D SFHo model. A division by |dir| reads dirx
    # and diry, and the phi bins of plotspherical then took 0.93 s and not 0.75 s for 3.5e8 packets
    return pl.col("dirz").cast(pl.Float32)


def get_dirbin_expr(costheta: pl.Expr, phi: pl.Expr, ncosthetabins: int, nphibins: int) -> pl.Expr:
    """Return the direction bin of ARTIS of each packet, from cos θ, ϕ, and the sign of diry."""
    return (
        get_costhetabin_expr(costheta, ncosthetabins) * nphibins + get_phibin_expr(phi, pl.col("diry"), nphibins)
    ).cast(pl.Int32)


def add_cache_direction_columns(dfpackets: pl.LazyFrame) -> pl.LazyFrame:
    """Add the direction columns of the cache, phi and the dirbin of the current bin counts, if the frame has none."""
    columns = dfpackets.collect_schema().names()
    if "phi" not in columns:
        dfpackets = dfpackets.with_columns(phi=get_packet_phi_expr(columns))
    dirbincolumn = get_dirbin_column_name()
    if dirbincolumn not in columns:
        ncosthetabins, nphibins = get_viewingdirection_costhetabincount(), get_viewingdirection_phibincount()
        dirbin = get_dirbin_expr(get_packet_costheta_expr(), pl.col("phi"), ncosthetabins, nphibins)
        dfpackets = dfpackets.with_columns(dirbin.alias(dirbincolumn))
    return dfpackets


def add_packet_directions_lazypolars(dfpackets: pl.LazyFrame | pl.DataFrame) -> pl.LazyFrame:
    """Add the Float32 costheta and phi angles of each packet. A frame that holds phi keeps it."""
    dfpackets = dfpackets.lazy()
    phi = get_packet_phi_expr(dfpackets.collect_schema().names())
    return dfpackets.with_columns(costheta=get_packet_costheta_expr(), phi=phi)


def bin_packet_directions_polars(
    dfpackets: pl.LazyFrame | pl.DataFrame,
    nphibins: int | None = None,
    ncosthetabins: int | None = None,
    phibintype: t.Literal[
        "phibinhistoricaldescendingdiscont", "phibinmonotonicasc"
    ] = "phibinhistoricaldescendingdiscont",
) -> pl.LazyFrame:
    """Add the costheta bin and the phi bin of each packet.

    phibintype selects between the historical descending-and-discontinuous phi bins and monotonically ascending ones.
    The historical phi bins are the bins of ARTIS, and they also give the combined viewing direction bin (dirbin). A
    cache column of the same bin counts gives the dirbin, and the directions give the bins of the other packets. The
    ascending phi bins give only the columns costhetabin and phibinmonotonicasc, and no phibin or dirbin.
    """
    dfpackets = dfpackets.lazy()
    if nphibins is None:
        nphibins = get_viewingdirection_phibincount()

    if ncosthetabins is None:
        ncosthetabins = get_viewingdirection_costhetabincount()

    columns = dfpackets.collect_schema().names()
    costheta, phi = get_packet_costheta_expr(), get_packet_phi_expr(columns)
    if phibintype == "phibinmonotonicasc":
        # phi can reach exactly 2 pi when diry < 0, so clamp to the last bin
        return dfpackets.with_columns(
            costhetabin=get_costhetabin_expr(costheta, ncosthetabins),
            phibinmonotonicasc=pl.min_horizontal(
                (phi / 2.0 / math.pi * nphibins).fill_nan(0.0).cast(pl.Int32), nphibins - 1
            ),
        )

    dirbincolumn = get_dirbin_column_name(ncosthetabins, nphibins)
    dirbin = (
        pl.col(dirbincolumn) if dirbincolumn in columns else get_dirbin_expr(costheta, phi, ncosthetabins, nphibins)
    )
    return dfpackets.with_columns(dirbin=dirbin).with_columns(
        costhetabin=pl.col("dirbin") // nphibins, phibin=pl.col("dirbin") % nphibins
    )


def filter_packets_dirbin(
    dfpackets: pl.LazyFrame, dirbin: int, average_over_phi: bool = False, average_over_theta: bool = False
) -> tuple[pl.LazyFrame, float]:
    """Return the packets of a viewing direction bin, and the solid angle factor (4 pi / solidangle).

    dirbin -1 selects all directions. For an average over the phi angle or the theta angle, dirbin must be the first
    bin of its group of the average.
    """
    if dirbin == -1:
        return dfpackets, 1.0

    if average_over_phi:
        assert not average_over_theta
        nphibins = get_viewingdirection_phibincount()
        return (
            dfpackets.filter(pl.col("costhetabin") * nphibins == dirbin),
            float(get_viewingdirection_costhetabincount()),
        )

    if average_over_theta:
        return dfpackets.filter(pl.col("phibin") == dirbin), float(get_viewingdirection_phibincount())

    return dfpackets.filter(pl.col("dirbin") == dirbin), float(get_viewingdirectionbincount())


class DirbinSums(t.NamedTuple):
    """The weight sums, the squared-weight sums, and the packet counts of each value bin, and the solid-angle factor."""

    weightsums: npt.NDArray[np.float64]
    # sum(w^2) is the estimate of the variance of a weight sum, thus these sums give the Monte Carlo noise. The value
    # is None if the caller gives sumsquares=False
    weightsquaresums: npt.NDArray[np.float64] | None
    packetcounts: npt.NDArray[np.uint64]
    solidanglefactor: float


def sum_packets_by_dirbin(
    dfpackets: pl.LazyFrame,
    dirbins: Sequence[int],
    valuecolumn: str,
    bin_edges: Sequence[float] | npt.NDArray[np.floating],
    weightcolumn: str,
    *,
    average_over_phi: bool = False,
    average_over_theta: bool = False,
    sumsquares: bool = False,
) -> dict[int, DirbinSums]:
    """Return the weight sums, the squared-weight sums, and the packet counts of each value bin of each direction bin.

    The squared-weight sums need more time and memory. Thus only sumsquares=True calculates them, and the value is None
    for sumsquares=False.

    bin_edges gives the lower edges and the final upper edge. Each bin is [lower, upper), except the last bin, which
    also holds its upper edge. dirbin -1 selects all directions, as in filter_packets_dirbin. The Rust kernel bins the
    packets of all the requested direction bins in one pass. For 65 million packets of a 3D kilonova model, the polars
    group_by took 0.40 s, and the read and the kernel took 0.13 s.
    """
    from artistools.rustext import sum_weights_in_bins

    edges = [float(edge) for edge in bin_edges]
    nbins = len(edges) - 1
    # the kernel ignores a value outside the edges, but a filter here keeps such a packet out of memory
    dfpackets = dfpackets.filter(pl.col(valuecolumn).is_between(edges[0], edges[-1]))
    directional = [dirbin for dirbin in dirbins if dirbin != -1]
    if not directional:
        dfsums = sum_weights_in_bins(
            dfpackets.select(pl.col(valuecolumn), pl.col(weightcolumn).cast(pl.Float64)).collect(),
            valuecolumn,
            weightcolumn,
            edges,
            sumsquares=sumsquares,
        )
        squaresums = dfsums["sumsquares"].to_numpy() if sumsquares else None
        return {-1: DirbinSums(dfsums["sum"].to_numpy(), squaresums, dfsums["count"].to_numpy(), 1.0)}

    # each packet has one group, thus a group holds the packets of a direction bin or of an averaged set of them
    groupofdirbin = {dirbin: dirbin for dirbin in directional}
    if average_over_phi:
        assert not average_over_theta
        groupcolumn, ngroups = "costhetabin", get_viewingdirection_costhetabincount()
        groupofdirbin = {dirbin: dirbin // get_viewingdirection_phibincount() for dirbin in directional}
    elif average_over_theta:
        groupcolumn, ngroups = "phibin", get_viewingdirection_phibincount()
    else:
        groupcolumn, ngroups = "dirbin", get_viewingdirectionbincount()

    # all directions need every packet, and a few direction bins need only their own packets. The filter comes
    # before the cast of the group column, thus polars applies it while it reads the files
    if -1 not in dirbins:
        dfpackets = dfpackets.filter(pl.col(groupcolumn).is_in(list(groupofdirbin.values())))
    dfselected = dfpackets.select(
        pl.col(valuecolumn), pl.col(weightcolumn).cast(pl.Float64), pl.col(groupcolumn).cast(pl.Int32)
    )
    dfsums = sum_weights_in_bins(
        dfselected.collect(), valuecolumn, weightcolumn, edges, groupcolumn, ngroups, sumsquares=sumsquares
    )
    groupsums = dfsums["sum"].to_numpy().reshape(ngroups, nbins)
    groupsquaresums = dfsums["sumsquares"].to_numpy().reshape(ngroups, nbins) if sumsquares else None
    groupcounts = dfsums["count"].to_numpy().reshape(ngroups, nbins)

    result: dict[int, DirbinSums] = {}
    for dirbin in dirbins:
        if dirbin == -1:
            result[dirbin] = DirbinSums(
                groupsums.sum(axis=0),
                None if groupsquaresums is None else groupsquaresums.sum(axis=0),
                groupcounts.sum(axis=0),
                1.0,
            )
        else:
            group = groupofdirbin[dirbin]
            result[dirbin] = DirbinSums(
                groupsums[group],
                None if groupsquaresums is None else groupsquaresums[group],
                groupcounts[group],
                float(ngroups),
            )
    return result


def get_vpkt_in_spectrum_range_expr(obsdirindex: int, lambda_ranges: Sequence[tuple[float, float]]) -> pl.Expr:
    """Return true for a virtual packet whose rest frame frequency is inside a wavelength range [Å] of vpkt.txt.

    ARTIS also writes a row when only the absorption frequency of the real packet is inside a range. Such rows are
    a correlated subset of the packets, thus ARTIS keeps their flux out of vspecpol. A vpkt.txt with no custom ranges
    takes the range of the constants of the ARTIS build. The file does not give that range, thus each row stays.
    """
    if not lambda_ranges:
        return pl.lit(value=True)

    # ARTIS uses open intervals in nu_rf_is_in_spectrum_range()
    nu_rf = pl.col(f"dir{obsdirindex}_nu_rf")
    return pl.any_horizontal([
        (nu_rf > c_ang_per_s / lambdamax) & (nu_rf < c_ang_per_s / lambdamin) for lambdamin, lambdamax in lambda_ranges
    ])


def sum_virtual_packets_by_observer(
    dfvpackets: pl.LazyFrame,
    vspecindices: Sequence[int],
    vpkt_config: Mapping[str, t.Any],
    valueexpr: Callable[[int], pl.Expr],
    bin_edges: Sequence[float] | npt.NDArray[np.floating],
    arrivaltimerange_days: tuple[float, float] | None = None,
    sumsquares: bool = False,
) -> dict[int, DirbinSums]:
    """Return the sums of the virtual packets in each bin of each observer, and the solid-angle factors.

    A vspecindex gives an observer direction and an opacity choice. valueexpr gives the binned value of the virtual
    packets of an observer direction, e.g. the arrival time. Each observer direction has its own columns, thus each
    vspecindex needs its own pass over the packets. The sums leave out the rows that ARTIS keeps out of vspecpol.
    """
    result: dict[int, DirbinSums] = {}
    for vspecindex in vspecindices:
        obsdirindex, opacchoiceindex = divmod(vspecindex, vpkt_config["nspectraperobs"])
        dfobserver = dfvpackets.filter(
            get_vpkt_in_spectrum_range_expr(obsdirindex, vpkt_config["custom_lambda_ranges"])
        )
        if arrivaltimerange_days is not None:
            dfobserver = dfobserver.filter(pl.col(f"dir{obsdirindex}_t_arrive_d").is_between(*arrivaltimerange_days))
        observersums = sum_packets_by_dirbin(
            dfobserver.with_columns(binvalue=valueexpr(obsdirindex)),
            [-1],
            "binvalue",
            bin_edges,
            f"dir{obsdirindex}_e_rf_{opacchoiceindex}",
            sumsquares=sumsquares,
        )[-1]
        # the flux of a virtual observer has no division by 4 pi. Thus this factor takes the place of the
        # solid-angle factor of the real packets
        result[vspecindex] = observersums._replace(solidanglefactor=4 * math.pi)
    return result


def addarg_maxpacketfiles(parser: argparse.ArgumentParser) -> None:
    """Add the --maxpacketfiles argument limiting how many packet files are read."""
    arggroup(parser, "Packets").add_argument(
        "-maxpacketfiles",
        "-maxpacketsfiles",
        type=int,
        default=None,
        help=(
            f"Set the maximum number of packet files to read. The reader reads whole batches of {RANKS_PER_BATCH}"
            f" files, thus give a value of at least {RANKS_PER_BATCH}. The reader rounds the value down to a multiple"
            f" of {RANKS_PER_BATCH}"
        ),
    )


@warnings.deprecated("get_packets is deprecated. Use scan_packets.")
def get_packets(
    modelpath: str | Path,
    maxpacketfiles: int | None = None,
    packet_type: str | None = None,
    escape_type: str | None = None,
) -> tuple[int, pl.LazyFrame]:
    """Return the result of scan_packets, the new name of this function."""
    return scan_packets(modelpath, maxpacketfiles=maxpacketfiles, packet_type=packet_type, escape_type=escape_type)


@warnings.deprecated("get_virtual_packets is deprecated. Use scan_virtual_packets.")
def get_virtual_packets(modelpath: str | Path, maxpacketfiles: int | None = None) -> tuple[int, pl.LazyFrame]:
    """Return the result of scan_virtual_packets, the new name of this function."""
    return scan_virtual_packets(modelpath, maxpacketfiles=maxpacketfiles)
