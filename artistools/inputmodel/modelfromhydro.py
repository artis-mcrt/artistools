"""Build an ARTIS input model from the gridded output of a neutron star merger hydrodynamics simulation."""

import argparse
import math
import typing as t
from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import polars.selectors as cs

from artistools.constants import C_cm_per_s as CLIGHT
from artistools.constants import day_to_s
from artistools.constants import geometric_density_to_g_per_cm3
from artistools.constants import geometric_length_to_km
from artistools.constants import geometric_time_to_s
from artistools.constants import km_to_cm
from artistools.constants import Msun_to_g as MSUN
from artistools.inputmodel.core import add_derived_cols_to_modeldata
from artistools.inputmodel.core import addarg_subcells_per_axis
from artistools.inputmodel.core import dimension_reduce_model
from artistools.inputmodel.core import get_written_format_version
from artistools.inputmodel.core import IS_VALID_YE
from artistools.inputmodel.core import MODEL_FILE_NAMES
from artistools.inputmodel.core import require_valid_cell_densities
from artistools.inputmodel.core import save_empty_abundance_file
from artistools.inputmodel.core import save_initelemabundances
from artistools.inputmodel.core import save_modeldata
from artistools.inputmodel.core import scale_model_to_time
from artistools.inputmodel.opacityinputfile import opacity_by_ye
from artistools.inputmodel.opacityinputfile import write_ye_file
from artistools.inputmodel.rprocess_from_trajectory import add_abundancecontributions
from artistools.inputmodel.rprocess_from_trajectory import delete_gridparticlecontributions
from artistools.inputmodel.rprocess_from_trajectory import get_gridparticlecontributions_or_none
from artistools.inputmodel.rprocess_from_trajectory import save_gridparticlecontributions
from artistools.misc import addarg_force
from artistools.misc import addarg_output
from artistools.misc import addarg_timedays
from artistools.misc import addarg_unsupported
from artistools.misc import confirm_overwrite
from artistools.misc import exit_with_error
from artistools.misc import get_file_copies
from artistools.misc import get_model_coordinates
from artistools.misc import parse_cli_args
from artistools.misc import print_warning
from artistools.misc import raise_if_no_final_line_end
from artistools.misc import read_wsv
from artistools.misc import SPHERICAL_EDGE_COORDINATES
from artistools.misc import time_days_arg
from artistools.misc import validate_model_edges
from artistools.misc import with_compressed_sibling
from artistools.misc import zopen


def read_ejectasnapshot(
    pathtosnapshot: str | Path,
    usecols: list[str] | None,
    downsamplefactor: int | None,
    logprint: Callable[..., None] = print,
) -> pl.DataFrame:
    """Read an SPH ejecta snapshot.

    A downsamplefactor N keeps a random sample of 1/N of the particles. The command scales the masses of the particles
    of the sample to the total mass of the snapshot.
    """
    column_names = [
        "id",
        "h",
        "x",
        "y",
        "z",
        "vx",
        "vy",
        "vz",
        "vstx",
        "vsty",
        "vstz",
        "u",
        "psi",
        "alpha",
        "pmass",
        "rho",
        "p",
        "rho_rst",
        "tau",
        "av",
        "ye",
        "temp",
        "prev_rho(i)",
        "ynue(i)",
        "yanue(i)",
        "enuetrap(i)",
        "eanuetrap(i)",
        "enuxtrap(i)",
        "iwasequil(i, 1)",
        "iwasequil(i, 2)",
        "iwasequil(i, 3)",
    ]
    dfsnapshot = read_wsv(
        Path(pathtosnapshot) / "ejectasnapshot.dat" if Path(pathtosnapshot).is_dir() else pathtosnapshot,
        has_header=False,
        new_columns=column_names,
        columns=usecols,
        schema_overrides={col: pl.Int64 if col == "id" else pl.Float64 for col in (usecols or column_names)},
    )

    if downsamplefactor is not None and downsamplefactor > 1:
        if downsamplefactor > dfsnapshot.height:
            exit_with_error(
                f"--downsamplefactor {downsamplefactor} keeps no particle of the {dfsnapshot.height} particles of the"
                " snapshot",
                f"Give a factor from 1 to {dfsnapshot.height}",
            )
        dfsample = dfsnapshot.sample(len(dfsnapshot) // downsamplefactor)
        if "pmass" in dfsnapshot.columns:
            # the particles have different masses, thus a factor of N does not give the total mass exactly
            massfactor = float(dfsnapshot["pmass"].sum()) / float(dfsample["pmass"].sum())
            logprint(
                f"The random sample keeps {dfsample.height} of {dfsnapshot.height} particles. The command multiplies"
                f" the mass of each kept particle by {massfactor:.4g}, thus the sample has the total mass of the"
                " snapshot"
            )
            dfsample = dfsample.with_columns(pl.col("pmass") * massfactor)
        dfsnapshot = dfsample

    return dfsnapshot


def get_merger_time_geomunits(pathtogriddata: Path) -> float:
    """Return the merger time in geometric units read from tmerger.txt."""
    mergertimefile = pathtogriddata / "tmerger.txt"
    if mergertimefile.exists():
        with mergertimefile.open("rt", encoding="utf-8") as fmergertimefile:
            comments = fmergertimefile.readline()
            if not comments.startswith("#"):
                msg = f"The first line of {mergertimefile} must be a comment that starts with #, not {comments!r}"
                raise ValueError(msg)
            mergertime_geomunits = float(fmergertimefile.readline())
            print(
                f"Found simulation merger time to be {mergertime_geomunits}"
                f" ({mergertime_geomunits * geometric_time_to_s} s)"
            )
        return mergertime_geomunits

    msg = 'Make file "tmerger.txt" with time of merger in geom units'
    raise FileNotFoundError(msg)


def get_snapshot_time_geomunits(pathtogriddata: Path | str) -> tuple[float, float]:
    """Return the simulation end time and the merger time, both in geometric units."""
    pathtogriddata = Path(pathtogriddata)
    snapshotinfofiles = list(pathtogriddata.glob("*_info.dat*"))
    if not snapshotinfofiles:
        exit_with_error(f"{pathtogriddata} holds no *_info.dat file of the snapshot")

    if len(snapshotinfofiles) > 1:
        exit_with_error(f"{pathtogriddata} holds more than one *_info.dat file of the snapshot")

    # the glob above accepts a compressed info file, thus the read has to accept one too
    with zopen(snapshotinfofiles[0], encoding="utf-8") as fsnapshotinfo:
        simulation_end_time_geomunits = float(fsnapshotinfo.readline().split()[2])
    print(
        "The snapshot has geometric units (G = c = Msun = 1). The length unit is G Msun / c^2 ="
        f" {geometric_length_to_km:.6g} km, with the nominal solar mass parameter G Msun of IAU 2015 Resolution B3"
    )
    print(
        f"Found simulation snapshot time to be {simulation_end_time_geomunits} "
        f"({simulation_end_time_geomunits * geometric_time_to_s} s)"
    )

    mergertime_geomunits = get_merger_time_geomunits(pathtogriddata)
    print(f"  Time since merger {(simulation_end_time_geomunits - mergertime_geomunits) * geometric_time_to_s} s")

    return simulation_end_time_geomunits, mergertime_geomunits


# The file of a spherical map. Its format is different from the grid.dat of a Cartesian map, thus it has a different
# name. Both maps write gridcontributions.txt, thus one folder holds the files of one map
SPHERICAL_GRID_FILE_NAME = "grid_spherical.dat"
GRID_FILE_NAMES = ("grid.dat", SPHERICAL_GRID_FILE_NAME)


def has_grid_file(gridfolderpath: Path | str, filename: str) -> bool:
    """Return True if the folder holds the grid file of a map, or a compressed copy of it."""
    return any(path.is_file() for path in get_file_copies(Path(gridfolderpath, filename)))


# the keys of the edge lists in the grid_spherical.dat of a spherical map. The radial edges are in geometric units
SPHERICAL_GRIDDAT_EDGE_KEYS = ("r_edges_geomunits", "costheta_edges", "phi_edges_radians")


def read_spherical_griddat_file(
    pathtogriddata: str | Path, targetmodeltime_days: float | None = None
) -> tuple[pl.DataFrame, float, float, float, dict[str, t.Any]]:
    """Read the grid_spherical.dat of a spherical map, and return the same values as read_griddat_file.

    The header gives the key coordinates, the extra time, and the cell edges in r, cos(theta), and phi. The cells have
    no position column, and gridindex starts at 0, as the cell ids of format version 2 of model.txt do. A radial edge is
    a velocity in the model, thus a different model time changes only the density.
    """
    griddatfilepath = Path(pathtogriddata) / SPHERICAL_GRID_FILE_NAME
    simulation_end_time_geomunits, mergertime_geomunits = get_snapshot_time_geomunits(pathtogriddata)

    headerkeys = ("coordinates", "dtextra_geomunits", *SPHERICAL_GRIDDAT_EDGE_KEYS)
    headervalues: dict[str, list[str]] = {}
    with zopen(griddatfilepath) as gridfile:
        for key in headerkeys:
            line = gridfile.readline()
            tokens = line.split("#", 1)[0].split()
            if tokens[:1] != [key]:
                exit_with_error(
                    f"{griddatfilepath}: expected the key {key}, not the line {line!r}",
                    f"The header of {SPHERICAL_GRID_FILE_NAME} gives the keys {', '.join(headerkeys)}, in this order",
                )
            headervalues[key] = tokens[1:]
    if headervalues["coordinates"] != ["spherical3d"]:
        exit_with_error(
            f"{griddatfilepath}: the coordinates {' '.join(headervalues['coordinates'])!r} are not known",
            f"The key coordinates of {SPHERICAL_GRID_FILE_NAME} has the value spherical3d",
        )

    t_model_sec = (
        (simulation_end_time_geomunits - mergertime_geomunits) + float(headervalues["dtextra_geomunits"][0])
    ) * geometric_time_to_s
    t_mergertime_s = mergertime_geomunits * geometric_time_to_s
    edges = validate_model_edges(
        "spherical3d",
        {
            "vel_r_edges_kmps": [
                float(edge) * geometric_length_to_km / t_model_sec for edge in headervalues["r_edges_geomunits"]
            ],
            "costheta_edges": [float(edge) for edge in headervalues["costheta_edges"]],
            "phi_edges_radians": [float(edge) for edge in headervalues["phi_edges_radians"]],
        },
        griddatfilepath,
    )
    vel_r_edges_kmps, costheta_edges, phi_edges_radians = edges.values()
    vmax = vel_r_edges_kmps[-1] * km_to_cm

    # a cut inside the last value gives a valid number, and the checks of the cells below do not find it
    raise_if_no_final_line_end(with_compressed_sibling(griddatfilepath))
    griddata = read_wsv(griddatfilepath, comment_prefix="#", skip_rows=len(headerkeys)).rename({
        "gridindex": "inputcellid"
    })
    # maptogrid writes a number for each cell, also Ye = 0 for an empty cell. Thus a null or a NaN is damaged input
    tracercount = pl.col("tracercount").cast(pl.Float64)
    isvalidtracercount = tracercount.is_finite() & (tracercount >= 0.0) & (tracercount == tracercount.round())
    isvalidcell = (pl.col("rho").is_finite() & (pl.col("rho") >= 0.0) & IS_VALID_YE & isvalidtracercount).fill_null(
        value=False
    )
    dfinvalidcells = griddata.filter(~isvalidcell)
    if dfinvalidcells.height:
        exit_with_error(
            f"{griddatfilepath}: {dfinvalidcells.height} cells have no valid rho, Ye, or tracercount, e.g. the cell"
            f" {dfinvalidcells['inputcellid'].item(0)} with rho = {dfinvalidcells['rho'].item(0)!r}, Ye ="
            f" {dfinvalidcells['Ye'].item(0)!r}, and tracercount = {dfinvalidcells['tracercount'].item(0)!r}",
            "Each cell needs a finite density of 0 or more, an electron fraction from 0 to 1, and a whole tracer"
            " count of 0 or more. Run maptogrid again",
        )
    griddata = griddata.with_columns(pl.col("rho") * geometric_density_to_g_per_cm3)
    gridshape = (len(vel_r_edges_kmps) - 1, len(costheta_edges) - 1, len(phi_edges_radians) - 1)
    # a grid index that occurs two times and one that is absent give the same count of rows
    if (
        not griddata["inputcellid"]
        .sort()
        .equals(pl.Series(range(griddata.height)), check_dtypes=False, check_names=False)
    ):
        exit_with_error(
            f"{SPHERICAL_GRID_FILE_NAME}: the grid indices must be 0 to {griddata.height - 1}, each one time",
            "Run maptogrid again",
        )
    if math.prod(gridshape) != griddata.height:
        exit_with_error(
            f"{SPHERICAL_GRID_FILE_NAME} holds {griddata.height} cells, but its cell edges give"
            f" {' x '.join(str(count) for count in gridshape)} = {math.prod(gridshape)} cells"
        )

    t_model_days = t_model_sec / day_to_s
    print(f"t_model in days {t_model_days} ({t_model_sec} s)")
    print(f"vmax {vmax:.2e} cm/s ({vmax / CLIGHT:.2f} * c) is the outer radial velocity of the spherical grid")
    if targetmodeltime_days is not None:
        griddata = scale_model_to_time(
            targetmodeltime_days=targetmodeltime_days, t_model_days=t_model_days, dfmodel=griddata
        )
        t_model_days = targetmodeltime_days

    print(
        f"Grid model is n_r x n_costheta x n_phi = {' x '.join(str(count) for count in gridshape)}"
        f" = {griddata.height} cells"
    )
    modelmeta = {
        "coordinates": "spherical3d",
        "dimensions": 3,
        "t_model_init_days": t_model_days,
        "vmax_cmps": vmax,
        "vel_r_edges_kmps": vel_r_edges_kmps,
        "costheta_edges": costheta_edges,
        "phi_edges_radians": phi_edges_radians,
        "firstinputcellid": 0,
        "headercommentlines": [f"gridfolder: {Path(pathtogriddata).resolve().parts[-1]}"],
    }
    griddata = griddata.with_columns(
        add_derived_cols_to_modeldata(griddata, modelmeta).select("mass_g").collect().to_series()
    )
    print(f"Max tracers in a cell {griddata['tracercount'].max()}")

    return griddata, t_model_days, t_mergertime_s, vmax, modelmeta


def read_griddat_file(
    pathtogriddata: str | Path, targetmodeltime_days: float | None = None
) -> tuple[pl.DataFrame, float, float, float, dict[str, t.Any]]:
    """Read the grid file of a map, and return the cell data, the model and merger times, vmax, and the metadata.

    When targetmodeltime_days is given, the grid is expanded homologously to that time. A Cartesian map has the file
    grid.dat. A spherical map has the file grid_spherical.dat, and read_spherical_griddat_file reads it.
    """
    griddatfilepath = Path(pathtogriddata) / "grid.dat"
    hassphericalmap = has_grid_file(pathtogriddata, SPHERICAL_GRID_FILE_NAME)
    if hassphericalmap and has_grid_file(pathtogriddata, "grid.dat"):
        exit_with_error(
            f"{pathtogriddata} holds grid.dat and {SPHERICAL_GRID_FILE_NAME}",
            "gridcontributions.txt holds the cells of one map. Delete the grid file of the other map",
        )
    if hassphericalmap:
        return read_spherical_griddat_file(pathtogriddata, targetmodeltime_days)

    # Get simulation time for ejecta snapshot
    simulation_end_time_geomunits, mergertime_geomunits = get_snapshot_time_geomunits(pathtogriddata)

    with zopen(griddatfilepath) as gridfile:
        ngrid = int(gridfile.readline().split()[0])
        extratime_geomunits = float(gridfile.readline().split()[0])
        xmax = abs(float(gridfile.readline().split()[0]))
        xmax = (xmax * geometric_length_to_km) * km_to_cm

    griddata = read_wsv(griddatfilepath, comment_prefix="#", skip_rows=3).rename(
        {
            "gridindex": "inputcellid",
            "pos_x": "pos_x_min",
            "pos_y": "pos_y_min",
            "pos_z": "pos_z_min",
            "posx": "pos_x_min",  # for compatibility with fortran maptogrid script
            "posy": "pos_y_min",
            "posz": "pos_z_min",
            # an old grid.dat names the electron fraction cellYe, and Ye is the name everywhere after this point
            "cellYe": "Ye",
        },
        strict=False,
    )

    if "Q" in griddata.columns:
        print_warning(
            f"{griddatfilepath} has a Q column. No source gives its time or its unit, thus model.txt omits it"
        )
        griddata = griddata.drop("Q")

    griddata = griddata.with_columns(
        # griddata in geom units
        cs.by_name("rho", "Ye", require_all=False).fill_null(0.0)
    ).with_columns(
        cs.starts_with("pos_") * geometric_length_to_km * km_to_cm, pl.col("rho") * geometric_density_to_g_per_cm3
    )

    if ngrid != len(griddata["inputcellid"]):
        exit_with_error(f"grid.dat holds {len(griddata['inputcellid'])} cells, but its header gives {ngrid}")

    t_model_sec = ((simulation_end_time_geomunits - mergertime_geomunits) + extratime_geomunits) * geometric_time_to_s
    # t_model of zero is the merger, but this was not time zero in the NSM simulation time
    t_mergertime_s = mergertime_geomunits * geometric_time_to_s
    vmax = xmax / t_model_sec  # cm/s

    t_model_days = t_model_sec / day_to_s
    print(f"t_model in days {t_model_days} ({t_model_sec} s)")
    corner_vmax = vmax * math.sqrt(3)
    print(
        f"vmax {vmax:.2e} cm/s ({vmax / CLIGHT:.2f} * c) per component "
        f"real corner vmax {corner_vmax:.2e} cm/s ({corner_vmax / CLIGHT:.2f} * c)"
    )

    if targetmodeltime_days is not None:
        griddata = scale_model_to_time(
            targetmodeltime_days=targetmodeltime_days, t_model_days=t_model_days, dfmodel=griddata
        )
        t_model_days = targetmodeltime_days
        min_pos_x = griddata["pos_x_min"].min()
        assert isinstance(min_pos_x, int | float)
        xmax = -min_pos_x

    ncoordgridx = round(len(griddata) ** (1.0 / 3.0))
    if ncoordgridx**3 != len(griddata):
        exit_with_error(f"grid.dat holds {len(griddata)} cells, but a Cartesian grid needs n x n x n cells")
    wid_init = 2 * xmax / ncoordgridx
    print(f"Grid model is {ncoordgridx} x {ncoordgridx} x {ncoordgridx} = {len(griddata)} cells")
    griddata = griddata.with_columns(mass_g=pl.col("rho") * wid_init**3)

    max_tracercount = griddata["tracercount"].max()
    assert isinstance(max_tracercount, int | float)
    print(f"Max tracers in a cell {max_tracercount}")

    modelmeta = {
        "coordinates": "cartesian3d",
        "dimensions": 3,
        "t_model_init_days": t_model_days,
        "vmax_cmps": vmax,
        "ncoordgridx": ncoordgridx,
        "ncoordgridy": ncoordgridx,
        "ncoordgridz": ncoordgridx,
        "wid_init_x": wid_init,
        "wid_init_y": wid_init,
        "wid_init_z": wid_init,
        "headercommentlines": [f"gridfolder: {Path(pathtogriddata).resolve().parts[-1]}"],
    }

    return griddata, t_model_days, t_mergertime_s, vmax, modelmeta


def add_mass_to_center(griddata: pl.DataFrame, modelmeta: dict[str, t.Any]) -> pl.DataFrame:
    """Fill the low-velocity hole at the grid centre with the ejecta mass of a black-hole torus model.

    The mass comes from m(v) of model m001M3A8 in Just, Goriely, Janka, Nagataki & Bauswein 2022, MNRAS, 509,
    1377-1412, doi:10.1093/mnras/stab2861 (arXiv:2102.08387, Fig. 17 top left panel of version 2).
    """
    print(griddata)

    # m(v) is the ejecta mass with a velocity above v, thus the mass below 0.1 c is m(0) - m(0.1 c). The integral of
    # m(v) over v/c is not a mass, and it gave 1.8e-5 Msun in place of 3e-4 Msun
    mass_above_zero_msun = 3e-4
    mass_above_0p1c_msun = 1e-9
    mass_hole_msun = mass_above_zero_msun - mass_above_0p1c_msun

    # cells with a mid-point velocity below 0.1 c get the hole density added and a Ye floor of 0.4. The mid-point
    # and not the lower edge sets the velocity, because the lower edge makes the hole asymmetric about the origin
    dfcells = (
        add_derived_cols_to_modeldata(griddata, modelmeta)
        .select(inhole=pl.col("vel_r_mid_on_c") < 0.1, volume=pl.col("volume"))
        .collect()
    )
    griddata = griddata.with_columns(dfcells["inhole"])
    inhole = pl.col("inhole")

    # the selected cubes do not fill the sphere of 0.1 c exactly, thus their own volume gives the density
    vol_hole = dfcells.filter(inhole).select(pl.col("volume").sum()).item()  # cm^3
    if not vol_hole > 0.0:
        msg = "No cell of the grid has a mid-point velocity below 0.1 c, thus no cell can hold the mass of the hole"
        raise ValueError(msg)
    density_hole = (mass_hole_msun * MSUN) / vol_hole  # g / cm^3
    print(
        f"The cells with v_r_mid < 0.1 c get {mass_hole_msun:.2e} Msun at a uniform density of"
        f" {density_hole:.3e} g/cm³. This mass is m(0) - m(0.1 c) of model m001M3A8 of Just, Goriely, Janka,"
        " Nagataki & Bauswein 2022, MNRAS, 509, 1377-1412, doi:10.1093/mnras/stab2861"
    )

    # a spherical map has no position column
    showcols = [col for col in ("inputcellid", "pos_x_min", "pos_y_min", "pos_z_min", "rho") if col in griddata.columns]
    print("Inner empty cells")
    print(griddata.filter(inhole).select(showcols))

    griddata = griddata.with_columns(
        rho=pl.when(inhole).then(pl.col("rho") + density_hole).otherwise(pl.col("rho")),
        Ye=pl.when(inhole).then(pl.max_horizontal(pl.col("Ye"), pl.lit(0.4))).otherwise(pl.col("Ye")),
    )

    print(griddata.filter(inhole).select(showcols))

    return griddata.drop("inhole")


def get_griddata_output_file_names(
    getcellopacityfromYe: bool, gridfolderpath: Path | str, dimensions: int = 3
) -> tuple[str, ...]:
    """Return the names of the files that makemodelfromgriddata writes or deletes.

    A spherical map with 2 or 3 dimensions gives a model of format version 2, which has no abundances.txt, no Ye.txt,
    and no opacity.txt. The command deletes such a file. A model of format version 1 gets Ye.txt, and the command
    does not change its opacity.txt without --getcellopacityfromYe.
    """
    writesversion2 = dimensions >= 2 and has_grid_file(gridfolderpath, SPHERICAL_GRID_FILE_NAME)
    return (*MODEL_FILE_NAMES, "Ye.txt", *(("opacity.txt",) if getcellopacityfromYe or writesversion2 else ()))


def makemodelfromgriddata(
    gridfolderpath: Path | str,
    outputpath: Path | str,
    targetmodeltime_days: float | None = None,
    traj_root: Path | str | None = None,
    dimensions: int = 3,
    scalemass: float = 1.0,
    scalevelocity: float = 1.0,
    fillcentralhole: bool = False,
    getcellopacityfromYe: bool = False,
    subcells_per_axis: int = 1,
) -> None:
    """Write an ARTIS model from the grid file of a map, with abundances from the trajectories under traj_root.

    The grid file is grid.dat (Cartesian) or grid_spherical.dat. Without traj_root, the model has no abundances.
    subcells_per_axis is that of dimension_reduce_model, for a Cartesian map and dimensions = 2.
    """
    dfmodel, t_model_days, t_mergertime_s, _vmax, modelmeta = read_griddat_file(
        pathtogriddata=gridfolderpath, targetmodeltime_days=targetmodeltime_days
    )
    if subcells_per_axis > 1 and (dimensions != 2 or get_model_coordinates(modelmeta) != "cartesian3d"):
        # the test comes before the abundances, which can take minutes to read
        exit_with_error(
            "--subcells-per-axis applies only to --dimensions 2 and the grid.dat of a 3D Cartesian map, but the map"
            f" has {get_model_coordinates(modelmeta)} coordinates and --dimensions is {dimensions}"
        )

    if getcellopacityfromYe and dimensions >= 2 and get_model_coordinates(modelmeta) in SPHERICAL_EDGE_COORDINATES:
        exit_with_error(
            "--getcellopacityfromYe writes opacity.txt, and a model of format version 2 has no such file",
            "Remove --getcellopacityfromYe. sn3d does not read opacity.txt",
        )

    if fillcentralhole:
        dfmodel = add_mass_to_center(dfmodel, modelmeta)

    dfgridcontributions = get_gridparticlecontributions_or_none(gridfolderpath)

    dfmodel = dfmodel.sort("inputcellid")
    assert dfmodel.schema["inputcellid"].is_integer()
    dfmodel = dfmodel.with_columns(pl.col("inputcellid").cast(pl.Int32))
    if scalemass != 1.0:
        origmass_msun = float(dfmodel["mass_g"].sum()) / MSUN
        dfmodel = dfmodel.with_columns(cs.by_name("rho", "mass_g", require_all=False) * scalemass)
        newmass_msun = float(dfmodel["mass_g"].sum()) / MSUN
        operationmsg = (
            f"densities are scaled by factor of {scalemass} to increase total mass"
            f" from {origmass_msun:.2e} to {newmass_msun:.2e} Msun"
        )
        print(operationmsg)
        modelmeta["headercommentlines"].append(operationmsg)

    if scalevelocity != 1.0:
        # the width of a cell grows by the same factor, thus the mass of a cell does not change.
        # Only the density takes the factor
        dfmodel = dfmodel.with_columns(
            cs.starts_with("pos_", "vel_") * scalevelocity, cs.by_name("rho", require_all=False) * (scalevelocity**-3)
        )
        vmax_cmps_old = modelmeta["vmax_cmps"]
        for key in modelmeta:
            if key == "vmax_cmps" or key.startswith("wid_init_"):
                modelmeta[key] *= scalevelocity
        if "vel_r_edges_kmps" in modelmeta:
            modelmeta["vel_r_edges_kmps"] = [edge * scalevelocity for edge in modelmeta["vel_r_edges_kmps"]]
        operationmsg = (
            f"velocities are scaled by a factor of {scalevelocity} (with density scaled by 1/f^3 to conserve mass)."
            f" vmax/c changed from {vmax_cmps_old / CLIGHT:.2f} to {modelmeta['vmax_cmps'] / CLIGHT:.2f}"
        )
        print(operationmsg)
        modelmeta["headercommentlines"].append(operationmsg)

    # the function writes files before model.txt, thus an invalid density must stop it before the first write
    require_valid_cell_densities(dfmodel.lazy(), str(gridfolderpath))

    if traj_root is not None:
        print(f"Nuclear network abundances from {traj_root} will be used")
        modelmeta["headercommentlines"].append(f"trajfolder: {Path(traj_root).resolve().parts[-1]}")
        t_model_days_incpremerger = t_model_days + (t_mergertime_s / day_to_s)
        assert dfgridcontributions is not None, (
            "gridcontributions.txt is required to set abundances from trajectories."
            " Run `artistools inputmodel maptogrid`"
        )
        (dfmodel, dfelabundances, dfgridcontributions) = add_abundancecontributions(
            dfgridcontributions=dfgridcontributions,
            dfmodel=dfmodel,
            t_model_days_incpremerger=t_model_days_incpremerger,
            traj_root=traj_root,
        )
    else:
        print_warning("No abundances will be set because no nuclear network trajectories folder was specified")
        dfelabundances = None

    if dimensions < 3:
        dfmodel, dfelabundances, dfgridcontributions, modelmeta = dimension_reduce_model(
            dfmodel=dfmodel,
            outputdimensions=dimensions,
            dfelabundances=dfelabundances,
            dfgridcontributions=dfgridcontributions,
            modelmeta=modelmeta,
            subcells_per_axis=subcells_per_axis,
        )

    if getcellopacityfromYe:
        # the reduction changes the cells, thus opacity.txt must name the cells of the output model
        opacity_by_ye(outputpath, dfmodel)

    # a version 2 model has no Ye.txt, because the column Ye of its model.txt gives the electron fraction
    if "Ye" in dfmodel and get_written_format_version(get_model_coordinates(modelmeta), modelmeta) == 1:
        write_ye_file(outputpath, dfmodel)

    if dfgridcontributions is not None:
        save_gridparticlecontributions(dfgridcontributions, Path(outputpath, "gridcontributions.txt"))

    # a spherical model has format version 2, which has no abundances.txt. Its model.txt gives the elements
    hasabundancefile = get_model_coordinates(modelmeta) not in SPHERICAL_EDGE_COORDINATES
    if dfelabundances is None and hasabundancefile:
        save_empty_abundance_file(outputfilepath=outputpath, npts_model=len(dfmodel))
    elif dfelabundances is not None and hasabundancefile:
        save_initelemabundances(
            dfelabundances=dfelabundances, outpath=outputpath, headercommentlines=modelmeta["headercommentlines"]
        )

    if "tracercount" in dfmodel:
        dfmodel = dfmodel.with_columns(pl.col("tracercount").cast(pl.Int32))

    if dfelabundances is None and not hasabundancefile:
        # A model with no trajectories has no element mass fractions, thus the nuclide columns alone give each element.
        # save_modeldata then deletes an abundances.txt of an earlier model in this folder after the write
        dfelabundances = dfmodel.select("inputcellid")

    # a version 2 model gets the element mass fractions as otherstable columns of model.txt
    save_modeldata(
        outpath=outputpath,
        dfmodel=dfmodel,
        modelmeta=modelmeta,
        dfelabundances=None if hasabundancefile else dfelabundances,
        # the overwrite prompt names the Ye.txt and the opacity.txt of an earlier model in the output folder
        deletecellidfiles=True,
    )

    if dfgridcontributions is None:
        # the overwrite prompt names this file. It gives the particles of the cells of an earlier model
        delete_gridparticlecontributions(Path(outputpath))


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    parser.add_argument(
        "-gridfolderpath",
        "-i",
        default=".",
        help="The folder that holds grid.dat or grid_spherical.dat, and gridcontributions.txt",
    )
    parser.add_argument(
        "-trajectoryroot",
        "-trajroot",
        default=None,
        help="The path to the nuclear network trajectory folder, if abundances are required",
    )
    parser.add_argument(
        "-dimensions",
        "-d",
        default=3,
        type=int,
        choices=[0, 1, 2, 3],
        help=(
            "The number of dimensions: 0 for one-zone spherical, 1 for spherically symmetric 1D, 2 for 2D, and 3 for"
            " 3D. The grid.dat of a cartesian3d map of N^3 cells gives a cylindrical2d model of N // 2 x N cells"
            " (n_rcyl n_z) or a cartesian3d model. The grid_spherical.dat of maptogrid --coordinates spherical3d gives"
            " a spherical2d model with the same edges in r and cos(theta), or a spherical3d model"
        ),
    )
    addarg_subcells_per_axis(parser, "--dimensions 2")
    # -t means -timedays on every command, thus the time of the snapshot takes that name
    addarg_timedays(parser, kind="float", helptext="Time in days for the output model snapshot")
    parser.set_defaults(timedays=0.1)
    # the name of this argument before it took the name -timedays
    parser.add_argument("-targetmodeltime_days", dest="timedays", type=time_days_arg, help=argparse.SUPPRESS)
    addarg_unsupported(parser, "-timestep", "-ts", instead="-timedays")
    parser.add_argument(
        "-scalemass",
        type=float,
        default=1.0,
        help="Multiply the total mass by scaling densities by some factor before writing the model file",
    )
    parser.add_argument(
        "-scalevelocity",
        type=float,
        default=1.0,
        help=(
            "Multiply ejecta velocities by some factor (adjusting density to conserve mass)"
            " before writing the model file"
        ),
    )
    addarg_output(parser, kind="folder", default=None, helptext="Path for output model files")
    addarg_force(parser)


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Create ARTIS format model from grid.dat."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    gridfolderpath = args.gridfolderpath
    if not any(has_grid_file(gridfolderpath, filename) for filename in GRID_FILE_NAMES):
        msg = f"The folder needs grid.dat or {SPHERICAL_GRID_FILE_NAME}. Run `artistools inputmodel maptogrid`"
        raise FileNotFoundError(msg)

    if args.subcells_per_axis > 1 and args.dimensions != 2:
        exit_with_error("--subcells-per-axis applies only to --dimensions 2")

    outputpath = Path(f"artismodel_{args.dimensions}d") if args.outputfile is None else Path(args.outputfile)
    confirm_overwrite(
        [outputpath],
        get_griddata_output_file_names(
            getcellopacityfromYe=False, gridfolderpath=gridfolderpath, dimensions=args.dimensions
        ),
        force=args.force,
    )

    outputpath.mkdir(parents=True, exist_ok=True)

    makemodelfromgriddata(
        gridfolderpath=gridfolderpath,
        outputpath=outputpath,
        targetmodeltime_days=args.timedays,
        traj_root=args.trajectoryroot,
        dimensions=args.dimensions,
        scalemass=args.scalemass,
        scalevelocity=args.scalevelocity,
        subcells_per_axis=args.subcells_per_axis,
    )
