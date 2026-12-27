# adapted from Fortran maptogrid.f90 and kernelmodule.f90
# original Fortran code by Andreas Bauswein
"""Map SPH ejecta particles to a Cartesian grid or a spherical grid with a cubic spline kernel."""

import argparse
import math
import shlex
import typing as t
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import polars as pl

from artistools.constants import geometric_length_to_km
from artistools.constants import geometric_time_to_s
from artistools.inputmodel.core import savetologfile
from artistools.inputmodel.modelfromhydro import GRID_FILE_NAMES
from artistools.inputmodel.modelfromhydro import read_ejectasnapshot
from artistools.inputmodel.modelfromhydro import SPHERICAL_GRID_FILE_NAME
from artistools.inputmodel.modelfromhydro import SPHERICAL_GRIDDAT_EDGE_KEYS
from artistools.inputmodel.rprocess_from_trajectory import save_gridparticlecontributions
from artistools.misc import addarg_force
from artistools.misc import addarg_output
from artistools.misc import confirm_overwrite
from artistools.misc import exit_with_error
from artistools.misc import get_file_copies
from artistools.misc import parse_cli_args
from artistools.misc import write_text_file_atomic

itable = 40000  # wie fein Kernelfkt interpoliert wird
itab = itable + 5

# --maximum interaction length and step size
v2max = 4.0
dvtable = v2max / itable
i1 = int(1.0 // dvtable)


def get_wij() -> npt.NDArray[np.float64]:
    """Return a lookup table of the normalised cubic spline kernel sampled on a grid of v^2."""
    # --normalisation constant
    cnormk = 1.0 / math.pi
    # build the tables. The entries above itable stay zero
    wij = np.zeros(itab + 1)
    i = np.arange(1, itable + 1)
    v2 = i * dvtable
    v = np.sqrt(v2)
    dif2 = 2.0 - v
    # v less than 1 for the entries up to i1, and v greater than 1 above
    vsum = np.where(i <= i1, 1.0 - 1.5 * v2 + 0.75 * (v * v2), 0.25 * dif2 * dif2 * dif2)
    wij[1 : itable + 1] = cnormk * vsum
    # the kernel at v = 0 takes the v < 1 branch, which gives 1 before the normalisation. Entry 0 held
    # zero, thus kernelvals2 gave too small a weight to each pair inside one step of the table
    wij[0] = cnormk

    return wij


def kernelvals2(
    rij2: npt.NDArray[np.float64], hmean: float, wij: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:  # the calculation is fast, but it gives no gradients
    """Return the kernel values for the pair separations rij2 and a mean smoothing length, interpolated from wij."""
    hmean21 = 1.0 / hmean**2
    hmean31 = hmean21 / hmean
    v2 = rij2 * hmean21
    indexfloat = np.floor(v2 / dvtable)
    dxx = v2 - indexfloat * dvtable
    index = indexfloat.astype(np.int64)
    wijlow = np.take(wij, index)
    dwdx = (np.take(wij, index + 1) - wijlow) / dvtable
    return (wijlow + dwdx * dxx) * hmean31


# the default cell counts of each coordinate system, in the order of the axes of model.txt. A spherical grid has the
# spatial scale of the 50^3 Cartesian grid of half width R, dx = 2R/50: dr = dx, and r dtheta and r dphi are
# approximately dx at the equator at r = 0.8R, which divides the volume of the sphere into halves. 40 and 120 are
# multiples of the 10 cos(theta) bins and the 10 phi bins of the viewing directions, thus each bin holds whole cells.
# 120 is also a multiple of 4, which puts cell edges on the planes x = 0 and y = 0, as in the Cartesian grid
NCOORDGRID_DEFAULTS: t.Final[Mapping[str, tuple[int, ...]]] = MappingProxyType({
    "cartesian3d": (50, 50, 50),
    "cylindrical2d": (25, 50),
    "spherical2d": (25, 40),
    "spherical3d": (25, 40, 120),
})
NCOORDGRID_AXES: t.Final[Mapping[str, tuple[str, ...]]] = MappingProxyType({
    "cartesian3d": ("x", "y", "z"),
    "cylindrical2d": ("rcyl", "z"),
    "spherical2d": ("r", "costheta"),
    "spherical3d": ("r", "costheta", "phi"),
})


def get_map_coordinates(coordinates: str) -> str:
    """Return the value of --coordinates for a map, and stop for the coordinates of a 2D model.

    maptogrid maps the particles in 3D, and makeartismodelfromparticlegridmap --dimensions 2 makes the 2D model.
    """
    if coordinates in {"cylindrical2d", "spherical2d"}:
        mapcoordinates = "cartesian3d" if coordinates == "cylindrical2d" else "spherical3d"
        msg = (
            f"maptogrid makes a 3D grid only. For a {coordinates} model, give --coordinates {mapcoordinates}. Then"
            " give --dimensions 2 to makeartismodelfromparticlegridmap"
        )
        raise argparse.ArgumentTypeError(msg)
    return coordinates


def get_axis_counts_text(coordinates: str) -> str:
    """Return the names of the cell counts of the coordinates in the order of --ncoordgrid, e.g. 'n_rcyl n_z'."""
    return " ".join(f"n_{axis}" for axis in NCOORDGRID_AXES[coordinates])


def addarg_ncoordgrid(parser: argparse.ArgumentParser, coordinateschoices: Sequence[str]) -> None:
    """Add --ncoordgrid, which gives the number of cells on each axis of the grid of --coordinates."""
    orders = "; ".join(
        f"{coordinates}: {get_axis_counts_text(coordinates)}"
        f" (default: {' '.join(str(count) for count in NCOORDGRID_DEFAULTS[coordinates])})"
        for coordinates in coordinateschoices
    )
    parser.add_argument(
        "--ncoordgrid",
        "-ncoordgrid",
        type=int,
        nargs="+",
        default=None,
        metavar="COUNT",
        help="The number of cells on each axis of the grid, in the order of the axes of model.txt."
        + (" One value N gives N^3 cells for cartesian3d." if "cartesian3d" in coordinateschoices else "")
        + f" The orders are {orders}. The default spherical cells have the width of a default Cartesian cell in r,"
        " and approximately in theta and phi at the equator at 0.8 times the outer radius. Each viewing-direction bin"
        " of the spectra then holds a whole number of default spherical cells",
    )


def get_ncoordgrid(coordinates: str, counts: Sequence[int] | None) -> tuple[int, ...]:
    """Return the number of cells on each axis of the coordinates for the values of --ncoordgrid.

    With no values, the function returns the default counts. One value N gives N cells on each axis of a Cartesian
    grid.
    """
    if coordinates not in NCOORDGRID_DEFAULTS:
        *othernames, lastname = NCOORDGRID_DEFAULTS
        exit_with_error(
            f"Unknown coordinates {coordinates!r}", f"Give --coordinates {', '.join(othernames)}, or {lastname}"
        )
    if counts is None:
        return NCOORDGRID_DEFAULTS[coordinates]
    naxes = len(NCOORDGRID_AXES[coordinates])
    if coordinates == "cartesian3d" and len(counts) == 1:
        counts = [counts[0]] * naxes
    if len(counts) != naxes:
        exit_with_error(
            f"--ncoordgrid has {len(counts)} {'value' if len(counts) == 1 else 'values'}, but --coordinates"
            f" {coordinates} has {naxes} axes",
            f"Give --ncoordgrid {get_axis_counts_text(coordinates)}",
        )
    if min(counts) < 1:
        exit_with_error("Each value of --ncoordgrid must be 1 or more")
    return tuple(counts)


# the rules of --modifysmoothinglength, with the older name of each rule as the key
SMOOTHING_LENGTH_RULE_ALIASES: t.Final[Mapping[str, str]] = MappingProxyType({
    "False": "none",
    "option1": "min-1.5-cellwidths",
    "option2": "min-0.25-radius",
    "option3": "min-0.4-radius-beyond-1.5-rmean",
    "option4": "min-1.5-hmean-beyond-rmean",
    "option5": "0.75-cellwidths-to-2500-beyond-rmean",
    "option6": "min-0.75-cellwidths-beyond-rmean",
})
# a spherical map has no cell width, thus it cannot apply these rules
CELL_WIDTH_RULES: t.Final = frozenset({
    "min-1.5-cellwidths",
    "0.75-cellwidths-to-2500-beyond-rmean",
    "min-0.75-cellwidths-beyond-rmean",
})


def get_smoothing_length_rule(value: str) -> str:
    """Return the rule of --modifysmoothinglength for a value, e.g. min-1.5-hmean-beyond-rmean for option4."""
    return SMOOTHING_LENGTH_RULE_ALIASES.get(value, value)


def get_modified_smoothing_lengths(
    h: npt.NDArray[np.float64],
    dis: npt.NDArray[np.float64],
    rmean: float,
    hmean: float,
    modifysmoothinglength: str,
    cellwidth: float | None = None,
) -> npt.NDArray[np.float64]:
    """Return the smoothing length of each particle after the rule of --modifysmoothinglength.

    The rules are:

    - none: no change;
    - min-1.5-cellwidths: a minimum of 1.5 cell widths, thus no particle is lost;
    - min-0.25-radius: a minimum of 0.25 times the radius of the particle;
    - min-0.4-radius-beyond-1.5-rmean: a minimum of 0.4 times the radius, beyond 1.5 times the mean radius;
    - min-1.5-hmean-beyond-rmean (default): a minimum of 1.5 times the mean length, beyond the mean radius;
    - 0.75-cellwidths-to-2500-beyond-rmean: a minimum of 0.75 cell widths and a maximum of 2500, beyond the mean
      radius;
    - min-0.75-cellwidths-beyond-rmean: a minimum of 0.75 cell widths, beyond the mean radius.

    cellwidth is the width of a Cartesian cell. A spherical map gives no cell width, thus it stops for each rule
    in CELL_WIDTH_RULES. The function also accepts the older names of the rules, e.g. option4.
    """
    rule = get_smoothing_length_rule(modifysmoothinglength)
    if rule not in SMOOTHING_LENGTH_RULE_ALIASES.values():
        msg = (
            f"Unknown --modifysmoothinglength {modifysmoothinglength!r}. The rules are"
            f" {', '.join(SMOOTHING_LENGTH_RULE_ALIASES.values())}"
        )
        raise ValueError(msg)
    if rule == "none":
        return h
    if rule == "min-0.25-radius":
        return np.maximum(h, 0.25 * dis)
    if rule == "min-0.4-radius-beyond-1.5-rmean":
        return np.where(dis > 1.5 * rmean, np.maximum(h, 0.4 * dis), h)
    if rule == "min-1.5-hmean-beyond-rmean":
        return np.where(dis > rmean, np.maximum(h, 1.5 * hmean), h)
    if cellwidth is not None and rule == "min-1.5-cellwidths":
        return np.maximum(h, 1.5 * cellwidth)
    if cellwidth is not None and rule == "0.75-cellwidths-to-2500-beyond-rmean":
        return np.where(dis > rmean, np.minimum(np.maximum(h, 0.75 * cellwidth), 2500), h)
    if cellwidth is not None and rule == "min-0.75-cellwidths-beyond-rmean":
        return np.where(dis > rmean, np.maximum(h, 0.75 * cellwidth), h)
    msg = (
        f"--modifysmoothinglength {rule} sets the smoothing length from the width of a Cartesian cell. For"
        f" --coordinates spherical3d, give {get_spherical_smoothing_rules_text()}"
    )
    raise ValueError(msg)


def get_spherical_smoothing_rules_text() -> str:
    """Return the rules of --modifysmoothinglength that a spherical map can apply, as a list for a message."""
    rules = [rule for rule in SMOOTHING_LENGTH_RULE_ALIASES.values() if rule not in CELL_WIDTH_RULES]
    return f"{', '.join(rules[:-1])}, or {rules[-1]}"


def get_cell_width_lines(coordinates: str, ncoordgrid: Sequence[int], outersize: float, unit: str) -> list[str]:
    """Return the lines of the log that give the cell widths of a grid, and a Cartesian grid for comparison.

    outersize is the half width of a Cartesian grid and the outer radius of a spherical grid. A cylindrical grid
    goes from 0 to outersize in rcyl and from -outersize to outersize in z. An angular width is the arc at the
    outer radius.
    """

    def get_width_text(width: float) -> str:
        return f"{width:.3g} {unit}"

    ncartesian = NCOORDGRID_DEFAULTS["cartesian3d"][0]
    comparisonline = (
        f"For comparison, a cartesian3d grid of {ncartesian}^3 cells with the same outer size has the cell width"
        f" {get_width_text(2.0 * outersize / ncartesian)}"
    )
    if coordinates == "cartesian3d":
        widths = ", ".join(
            f"{get_width_text(2.0 * outersize / count)} in {axis}"
            for axis, count in zip("xyz", ncoordgrid, strict=True)
        )
        return [f"Cell widths: {widths}. Each axis goes from -{outersize:.4g} to {outersize:.4g} {unit}"]
    if coordinates == "cylindrical2d":
        ngrid_rcyl, ngrid_z = ncoordgrid
        widthline = (
            f"Cell widths: {get_width_text(outersize / ngrid_rcyl)} in rcyl from 0 to {outersize:.4g} {unit}, and"
            f" {get_width_text(2.0 * outersize / ngrid_z)} in z from -{outersize:.4g} to {outersize:.4g} {unit}"
        )
        return [widthline, comparisonline]
    ngrid_r, ngrid_costheta, ngrid_phi = (*ncoordgrid, 1)[:3]
    _, costheta_edges, _ = get_spherical_grid_edges(outersize, ngrid_r, ngrid_costheta, ngrid_phi)
    thetawidths = np.abs(np.diff(np.arccos(costheta_edges)))
    thetaline = (
        f"Width in theta at the outer radius: {get_width_text(outersize * thetawidths.min())}"
        f" ({math.degrees(thetawidths.min()):.3g} degrees) at the equator, and"
        f" {get_width_text(outersize * thetawidths.max())} ({math.degrees(thetawidths.max()):.3g} degrees) at a pole"
    )
    lines = [f"Cell widths: {get_width_text(outersize / ngrid_r)} in r from 0 to {outersize:.4g} {unit}", thetaline]
    if coordinates == "spherical3d":
        phiwidth = 2.0 * math.pi / ngrid_phi
        # the mid-point of a cell is the mean of its edges in cos(theta)
        sintheta_polarcell = math.sqrt(1.0 - ((costheta_edges[-1] + costheta_edges[-2]) / 2.0) ** 2)
        lines.append(
            f"Width in phi at the outer radius: {get_width_text(outersize * phiwidth)}"
            f" ({math.degrees(phiwidth):.3g} degrees) at the equator, and"
            f" {get_width_text(outersize * sintheta_polarcell * phiwidth)} at the mid-point of a polar cell"
        )
    lines.append(comparisonline)
    return lines


def get_spherical_grid_edges(
    r_outer: float, ngridr: int, ngridcostheta: int, ngridphi: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the edges of the cells of a spherical grid in the radius, cos(theta), and the azimuthal angle.

    theta is the polar angle from the +z axis. Each list of edges is uniform. The polar edges are uniform in
    cos(theta) from -1 to 1, thus the cells of one shell have equal volumes.
    """
    if not (math.isfinite(r_outer) and r_outer > 0.0):
        msg = (
            f"The outer radius of the spherical grid is {r_outer!r}, but it must be a finite number above 0. The radius"
            " is --setgrid-fractionrmax times the largest radius of the particles"
        )
        raise ValueError(msg)
    phi_edges = np.linspace(0.0, 2.0 * math.pi, ngridphi + 1)
    return np.linspace(0.0, r_outer, ngridr + 1), np.linspace(-1.0, 1.0, ngridcostheta + 1), phi_edges


def get_spherical_cell_volumes(
    r_edges: npt.NDArray[np.float64], costheta_edges: npt.NDArray[np.float64], phi_edges: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the volume of each cell of a spherical grid, with the shape (n_r, n_costheta, n_phi)."""
    radialpart = (r_edges[1:] ** 3 - r_edges[:-1] ** 3) / 3.0
    polarpart = np.diff(costheta_edges)
    return radialpart[:, np.newaxis, np.newaxis] * polarpart[np.newaxis, :, np.newaxis] * np.diff(phi_edges)


def get_spherical_deposit(
    position: npt.NDArray[np.float64],
    h: npt.NDArray[np.float64],
    mass: npt.NDArray[np.float64],
    edges: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]],
    wij: npt.NDArray[np.float64],
    normalisekernelweights: bool = False,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the mass that each particle gives to each cell of a spherical grid.

    position has one row of x, y, and z for each particle, and edges holds the cell edges in r, cos(theta), and phi. The
    result holds the particle index, the cell index, and the mass of each pair, and the sum of the weights of each
    particle. The cell index is i_r + n_r * (i_costheta + n_costheta * i_phi).

    A particle gives mass to the cells whose mid-points are in its kernel, which has the radius 2h. The weight of a
    cell is the kernel value at its mid-point times its volume.

    The default method is the method of the Cartesian map. The mass of a pair is the mass of the particle times the
    weight, thus the density of a cell is the sum of mass times kernel value over the particles. The sum of the
    weights of a particle is 1 only if the cells resolve its kernel, thus the grid does not hold exactly the mass of
    the particles. A particle outside the grid gives mass to each cell mid-point in its kernel.

    With normalisekernelweights, the function normalises the weights of a particle to a sum of 1. A particle with no
    cell mid-point in its kernel gives all its mass to the cell that holds it, and its sum of weights is zero. A
    particle outside the outer radius gives no mass, and its sum of weights is NaN. Thus the grid holds exactly the
    mass of each particle inside the outer radius. The particle with the largest radius is at the outer radius for a
    grid to that radius, and it is inside the grid.
    """
    r_edges, costheta_edges, phi_edges = edges
    ngridr, ngridcostheta, ngridphi = (len(axisedges) - 1 for axisedges in edges)
    r_mid, costheta_mid, phi_mid = ((axisedges[:-1] + axisedges[1:]) / 2.0 for axisedges in edges)
    sintheta_mid = np.sqrt(1.0 - costheta_mid**2)
    # a search of three copies of the azimuthal mid-points finds a range that goes through phi = 0
    phi_mid_periodic = np.concatenate((phi_mid - 2.0 * math.pi, phi_mid, phi_mid + 2.0 * math.pi))
    volumes = get_spherical_cell_volumes(r_edges, costheta_edges, phi_edges)
    alltheta, allphi = np.arange(ngridcostheta), np.arange(ngridphi)

    r_particle = np.sqrt(np.sum(position**2, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        # a particle at the centre has no direction, and it gets the first polar cell, as in the other cell searches
        costheta_particle = np.where(r_particle > 0.0, position[:, 2] / r_particle, costheta_edges[0])
    theta_particle = np.arccos(np.clip(costheta_particle, -1.0, 1.0))
    phi_particle = np.arctan2(position[:, 1], position[:, 0]) % (2.0 * math.pi)
    # the remainder of a small negative angle rounds to 2 pi, which is the angle 0
    phi_particle[phi_particle >= 2.0 * math.pi] = 0.0

    weightsums = np.full(len(h), math.nan)
    pairparticles: list[npt.NDArray[np.int64]] = [np.empty(0, dtype=np.int64)]
    paircells: list[npt.NDArray[np.int64]] = [np.empty(0, dtype=np.int64)]
    pairmasses: list[npt.NDArray[np.float64]] = [np.empty(0)]

    particleindices = np.flatnonzero(r_particle <= r_edges[-1]) if normalisekernelweights else np.arange(len(h))
    for n in particleindices.tolist():
        kernelradius = 2.0 * float(h[n])
        r_p, theta_p, phi_p = float(r_particle[n]), float(theta_particle[n]), float(phi_particle[n])

        # the kernel is inside a cone around the direction of the particle with the half angle asin(2h / r). A kernel
        # that holds the centre of the grid reaches each direction, and a kernel that holds the z axis reaches each phi
        thetaindices, phiindices = alltheta, allphi
        if kernelradius < r_p:
            halfangle = math.asin(kernelradius / r_p)
            # cos(theta) decreases with theta, thus the largest angle of the cone gives the first index
            thetaindices = np.arange(
                np.searchsorted(costheta_mid, math.cos(min(theta_p + halfangle, math.pi)), side="left"),
                np.searchsorted(costheta_mid, math.cos(max(theta_p - halfangle, 0.0)), side="right"),
            )
            if theta_p - halfangle > 0.0 and theta_p + halfangle < math.pi:
                phihalfrange = math.asin(min(1.0, math.sin(halfangle) / math.sin(theta_p)))
                phistart = int(np.searchsorted(phi_mid_periodic, phi_p - phihalfrange, side="left"))
                phiend = int(np.searchsorted(phi_mid_periodic, phi_p + phihalfrange, side="right"))
                if phiend - phistart < ngridphi:
                    phiindices = np.arange(phistart, phiend) % ngridphi
        rstart = int(np.searchsorted(r_mid, r_p - kernelradius, side="left"))
        rend = int(np.searchsorted(r_mid, r_p + kernelradius, side="right"))

        # the distance to a cell mid-point is a Cartesian distance, from the law of cosines
        cosangle = sintheta_mid[thetaindices, np.newaxis] * math.sin(theta_p) * np.cos(
            phi_mid[phiindices] - phi_p
        ) + costheta_mid[thetaindices, np.newaxis] * math.cos(theta_p)
        r_cells = r_mid[rstart:rend, np.newaxis, np.newaxis]
        dis2 = np.maximum(r_cells**2 + r_p**2 - 2.0 * r_cells * r_p * cosangle, 0.0)
        box_r, box_theta, box_phi = np.nonzero(dis2 <= kernelradius**2)
        cell_r, cell_theta, cell_phi = box_r + rstart, thetaindices[box_theta], phiindices[box_phi]
        weights = kernelvals2(dis2[box_r, box_theta, box_phi], float(h[n]), wij) * volumes[cell_r, cell_theta, cell_phi]
        weightsum = float(weights.sum())
        weightsums[n] = weightsum

        # A cell mid-point at the edge of the kernel has a weight of zero. Such a pair gives no mass, thus it is not a
        # tracer of the cell, and a cell with only such pairs would get 0 / 0 as the fraction of its mass
        hasweight = weights > 0.0
        cellsofparticle = (cell_r + ngridr * (cell_theta + ngridcostheta * cell_phi))[hasweight]
        if not normalisekernelweights:
            paircells.append(cellsofparticle)
            pairmasses.append(mass[n] * weights[hasweight])
        elif weightsum > 0.0:
            paircells.append(cellsofparticle)
            pairmasses.append(mass[n] * weights[hasweight] / weightsum)
        else:
            # a cell holds its lower edge, and the last cell of an axis also holds the upper edge of the grid
            index_r, index_costheta, index_phi = (
                min(int(np.searchsorted(axisedges, value, side="right")) - 1, len(axisedges) - 2)
                for axisedges, value in zip(edges, (r_p, math.cos(theta_p), phi_p), strict=True)
            )
            paircells.append(
                np.array([index_r + ngridr * (index_costheta + ngridcostheta * index_phi)], dtype=np.int64)
            )
            pairmasses.append(np.array([mass[n]]))
        pairparticles.append(np.full(paircells[-1].size, n, dtype=np.int64))

        # one small array for each particle costs much memory for millions of particles
        if len(paircells) > 65536:
            pairparticles = [np.concatenate(pairparticles)]
            paircells = [np.concatenate(paircells)]
            pairmasses = [np.concatenate(pairmasses)]

    return np.concatenate(pairparticles), np.concatenate(paircells), np.concatenate(pairmasses), weightsums


def delete_grid_files_of_earlier_maps(
    outputfolderpath: Path, writtenfilename: str, logprint: Callable[..., None]
) -> None:
    """Delete each grid file of an earlier map from the folder of a new map, and keep the file writtenfilename.

    Both maps write gridcontributions.txt, which now holds the cells of the new map. Thus the grid file of the other
    coordinates has no particle contributions, and makeartismodelfromparticlegridmap stops for a folder with both
    grid files. A compressed copy of the new grid file is also the file of an earlier map. A reader finds it if the
    new file goes.
    """
    writtenfile = outputfolderpath / writtenfilename
    earlierfiles = [
        path
        for filename in GRID_FILE_NAMES
        for path in get_file_copies(outputfolderpath / filename)
        if path != writtenfile and path.is_file()
    ]
    for earlierfile in earlierfiles:
        earlierfile.unlink()
        logprint(f"Deleted {earlierfile}, because gridcontributions.txt now holds the cells of {writtenfilename}")


def map_particles_to_spherical_grid(
    outputfolderpath: Path,
    dfparticles: pl.DataFrame,
    gridshape: tuple[int, int, int],
    r_outer_geomunits: float,
    dtextra_geomunits: float,
    logprint: Callable[..., None],
    normalisekernelweights: bool = False,
) -> None:
    """Map SPH particles to a grid of r, theta, and phi, and write grid_spherical.dat and gridcontributions.txt.zst.

    dfparticles holds the columns id, x, y, z, h, pmass, mass, and ye of the particles, with the smoothing length
    after the option of --modifysmoothinglength. mass is pmass * rho / rho_rst, which is the mass that the particle
    gives to the density field. gridshape gives the cell counts n_r, n_costheta, and n_phi. get_spherical_deposit
    describes the default method and the method of normalisekernelweights. r_outer_geomunits and dtextra_geomunits are
    in the geometric units of the SPH code (G = c = Msun = 1). The cell ids of both files start at 0, as
    format version 2 of model.txt needs. The files of a Cartesian map have cell ids from 1.
    """
    edges = get_spherical_grid_edges(r_outer_geomunits, *gridshape)
    volumes = get_spherical_cell_volumes(*edges)
    ncells = volumes.size
    logprint(
        "Coordinates: spherical. theta is the polar angle from the +z axis, and phi = atan2(y, x) is the azimuthal"
        " angle. The polar edges are values of cos(theta) from -1 to 1. The index of a cell is"
        " i_r + n_r * (i_costheta + n_costheta * i_phi)"
    )
    logprint(
        f"Grid: n_r x n_costheta x n_phi = {' x '.join(str(count) for count in gridshape)} = {ncells} cells. The radial"
        f" edges are uniform from 0 to {r_outer_geomunits} (geometric units). The polar edges are uniform in"
        " cos(theta), thus the cells of one"
        " shell have equal volumes. The azimuthal edges are uniform"
    )
    if normalisekernelweights:
        logprint(
            "Deposit method: normalised kernel weights (--normalise-kernel-weights). A particle gives its mass to the"
            " cells whose mid-points are in its kernel of radius 2h. The weight of a cell is the cubic spline kernel at"
            " its mid-point times its volume. The deposit normalises the weights of a particle to a sum of 1. A"
            " particle with no cell mid-point in its kernel gives all its mass to the cell that holds it. A particle"
            " outside the outer radius gives no mass. The Cartesian map does not have this method"
        )
    else:
        logprint(
            "Deposit method: kernel sample at the cell mid-point, which is the method of the Cartesian map. The density"
            " of a cell is the sum over the particles of pmass * rho / rho_rst * W(d, h). W is the cubic spline"
            " kernel, d is the distance from the cell mid-point to the particle, and h is the smoothing length. The"
            " mass on the grid is the mass of the particles only if the cells resolve each kernel"
        )
    logprint("The mid-point of a cell is the mean of its edges in r, cos(theta), and phi")
    logprint(
        "Assumption: the mass of a particle on the grid is pmass * rho / rho_rst, the same factor as the Cartesian"
        " map (source: maptogrid.f90 of A. Bauswein)"
    )

    particlemass = dfparticles["mass"].to_numpy()
    particleye = dfparticles["ye"].to_numpy()
    position = dfparticles.select("x", "y", "z").to_numpy()
    pairparticle, paircell, pairmass, weightsums = get_spherical_deposit(
        position, dfparticles["h"].to_numpy(), particlemass, edges, get_wij(), normalisekernelweights
    )

    isinside = np.sqrt(np.sum(position**2, axis=1)) <= r_outer_geomunits
    hasnocellinkernel = isinside & ~(weightsums > 0.0)
    logprint(
        f"Particles inside the outer radius: {np.count_nonzero(isinside)} of {len(weightsums)}, with the mass"
        f" pmass * rho / rho_rst = {particlemass[isinside].sum()} of {particlemass.sum()}"
    )
    logprint(
        "Particles inside the outer radius with no cell mid-point in the kernel:"
        f" {np.count_nonzero(hasnocellinkernel)}, with the mass {particlemass[hasnocellinkernel].sum()}. "
        + ("Each one gives its mass to the cell that holds it" if normalisekernelweights else "They give no mass")
    )
    hascellinkernel = isinside & (weightsums > 0.0)
    if np.any(hascellinkernel):
        quantiles = np.quantile(weightsums[hascellinkernel], [0.05, 0.5, 0.95])
        logprint(
            "Sum of the weights of a particle inside the outer radius"
            f"{' before the normalisation' if normalisekernelweights else ''}:"
            f" 5% quantile {quantiles[0]:.3g}, median {quantiles[1]:.3g}, 95% quantile {quantiles[2]:.3g}."
            " The sum is 1 for a kernel that the cells resolve"
        )
    insidepaircount = np.count_nonzero(isinside[pairparticle])
    logprint(
        f"Pairs of a particle and a cell: {pairmass.size}. The particles inside the outer radius have"
        f" {insidepaircount} of them, which is {insidepaircount / max(1, np.count_nonzero(isinside)):.1f} for each one"
    )

    cellmass = np.bincount(paircell, weights=pairmass, minlength=ncells)
    cellyemass = np.bincount(paircell, weights=pairmass * particleye[pairparticle], minlength=ncells)
    celltracercount = np.bincount(paircell, minlength=ncells)
    # the order of the flat arrays has the radial index fastest, which is the Fortran order of [i_r, i_costheta, i_phi]
    cellrho = cellmass / volumes.ravel(order="F")
    with np.errstate(divide="ignore", invalid="ignore"):
        cellye = np.where(cellmass > 0.0, cellyemass / cellmass, 0.0)

    gridmass = float(np.sum(cellrho * volumes.ravel(order="F")))
    totmass = float(dfparticles["pmass"].sum())
    logprint(f"Fraction of total mass on grid {gridmass / totmass}")
    logprint(
        f"{'WARNING!' if gridmass / totmass < 0.9 else ''} mass on grid from rho*V: {gridmass} mass of particles:"
        f" {totmass}. Mass pmass * rho / rho_rst of the particles inside the outer radius:"
        f" {particlemass[isinside].sum()}"
    )
    nempty = int(np.count_nonzero(cellmass == 0.0))
    logprint(f"Number of cells with rho=0 {nempty}, total num of cells {ncells}, fraction {nempty / ncells}")

    def write_grid(fgrid: t.TextIO) -> None:
        fgrid.write("coordinates spherical3d\n")
        fgrid.write(
            f"dtextra_geomunits {dtextra_geomunits} # extra time after explosion simulation ended (in geom units)\n"
        )
        fgrid.writelines(
            f"{key} {' '.join(f'{edge:.17g}' for edge in axisedges.tolist())}\n"
            for key, axisedges in zip(SPHERICAL_GRIDDAT_EDGE_KEYS, edges, strict=True)
        )
        fgrid.write(" gridindex    rho    Ye    tracercount\n")
        fgrid.writelines(
            f"{gridindex:8d} {rho} {ye} {tracercount}\n"
            for gridindex, rho, ye, tracercount in zip(
                range(ncells), cellrho.tolist(), cellye.tolist(), celltracercount.tolist(), strict=True
            )
        )

    # the grid file and gridcontributions.txt name the same cells. Thus the old grid files go before the write of the
    # contributions, and the new grid file takes its place only after both writes are complete
    gridpath = Path(outputfolderpath, SPHERICAL_GRID_FILE_NAME)
    stagedgridpath = gridpath.with_name(f".{SPHERICAL_GRID_FILE_NAME}.staged")
    try:
        write_text_file_atomic(stagedgridpath, write_grid)
        if gridpath.is_file():
            gridpath.unlink()
            logprint(f"Deleted {gridpath}, because gridcontributions.txt gets the cells of the new map")
        delete_grid_files_of_earlier_maps(Path(outputfolderpath), SPHERICAL_GRID_FILE_NAME, logprint)
        gridcontribpath = save_gridparticlecontributions(
            pl.DataFrame({
                "particleid": dfparticles["id"].to_numpy()[pairparticle],
                # the cell ids of a spherical model start at 0, as format version 2 of model.txt needs
                "cellindex": paircell,
                "frac_of_cellmass": pairmass / cellmass[paircell],
            }),
            Path(outputfolderpath, "gridcontributions.txt"),
            float_precision=None,
        )
        logprint(f"Saved {gridcontribpath}")
        stagedgridpath.replace(gridpath)
    finally:
        stagedgridpath.unlink(missing_ok=True)
    logprint(f"Saved {gridpath}")


def maptogrid(
    ejectasnapshotpath: Path,
    outputfolderpath: Path | str,
    ncoordgrid: tuple[int, ...] | None = None,
    downsamplefactor: int = 1,
    dtextra_seconds: float = 0.5,
    setgrid_fractionrmax: float = 0.5,
    modifysmoothinglength: str = "min-1.5-hmean-beyond-rmean",
    samplelowercorner: bool = False,
    coordinates: str = "cartesian3d",
    normalisekernelweights: bool = False,
) -> None:
    """Map an SPH ejecta snapshot to a grid, and write the grid file and gridcontributions.txt.zst.

    The grid file is grid.dat for a Cartesian grid and grid_spherical.dat for a spherical grid.

    ncoordgrid gives the number of cells on each axis of the coordinates, and None gives the default counts of the
    coordinates. The coordinates cartesian3d need the same even count on each axis. The coordinates spherical3d give
    a grid of r, cos(theta), and phi, and map_particles_to_spherical_grid makes it. Both maps use the same deposit
    method, unless normalisekernelweights selects the normalised weights for a spherical map.

    samplelowercorner evaluates the kernel at the lower corner of each cell, as artistools did before. Use it only
    to make a grid.dat again that an older version of artistools wrote.
    """
    if not ejectasnapshotpath.is_file():
        msg = f"{ejectasnapshotpath} does not exist"
        raise FileNotFoundError(msg)

    outputfolderpath = Path(outputfolderpath)
    if not outputfolderpath.exists():
        outputfolderpath.mkdir(parents=True)

    logprint = savetologfile(outputfolderpath=outputfolderpath, logfilename="maptogridlog.txt")

    wij = get_wij()

    if coordinates not in {"cartesian3d", "spherical3d"}:
        msg = f"maptogrid makes a cartesian3d or a spherical3d grid, but the coordinates are {coordinates!r}"
        raise ValueError(msg)
    if ncoordgrid is None:
        ncoordgrid = NCOORDGRID_DEFAULTS[coordinates]
    if len(ncoordgrid) != 3 or (coordinates == "cartesian3d" and (len(set(ncoordgrid)) > 1 or ncoordgrid[0] % 2)):
        msg = (
            f"The cell counts {ncoordgrid} do not suit {coordinates}. A grid needs three counts, and a cartesian3d grid"
            " needs the same even count on each axis"
        )
        raise ValueError(msg)

    snapshot_columns_used = ["id", "h", "x", "y", "z", "vx", "vy", "vz", "pmass", "rho", "p", "rho_rst", "ye"]

    dfsnapshot = read_ejectasnapshot(
        ejectasnapshotpath, usecols=snapshot_columns_used, downsamplefactor=downsamplefactor, logprint=logprint
    )

    logprint(dfsnapshot)
    if coordinates == "cartesian3d":
        logprint(f"Ncoordgrid: {ncoordgrid[0]}")

    assert len(dfsnapshot.columns) == len(snapshot_columns_used)

    npart = len(dfsnapshot)

    logprint(f"Propagating particles for dtextra_seconds={dtextra_seconds}")
    dtextra = dtextra_seconds / geometric_time_to_s
    dfsnapshot = (
        dfsnapshot
        .with_columns(
            dis_orig=(pl.col("x") ** 2 + pl.col("y") ** 2 + pl.col("z") ** 2).sqrt(),
            x_orig=pl.col("x"),
            y_orig=pl.col("y"),
            z_orig=pl.col("z"),
            x=pl.col("x") + pl.col("vx") * dtextra,
            y=pl.col("y") + pl.col("vy") * dtextra,
            z=pl.col("z") + pl.col("vz") * dtextra,
        )
        .with_columns(dis=(pl.col("x") ** 2 + pl.col("y") ** 2 + pl.col("z") ** 2).sqrt())
        .with_columns(
            h=pl
            .when(pl.col("dis_orig") == 0)
            .then(pl.col("h"))
            .otherwise(pl.col("h") / pl.col("dis_orig") * pl.col("dis")),
            vrad=(pl.col("vx") * pl.col("x") + pl.col("vy") * pl.col("y") + pl.col("vz") * pl.col("z")) / pl.col("dis"),
            vtot=(pl.col("vx") ** 2 + pl.col("vy") ** 2 + pl.col("vz") ** 2).sqrt(),
        )
        .with_columns(
            vperp=pl
            .when(pl.col("vtot") > pl.col("vrad"))
            .then((pl.col("vtot") ** 2 - pl.col("vrad") ** 2).sqrt())
            .otherwise(0.0)
        )
    )

    # A particle that stays at the origin keeps its kernel. A move to or from the origin gives no valid scale.
    if dfsnapshot.select(((pl.col("dis_orig") == 0) != (pl.col("dis") == 0)).any()).item():
        msg = "The map cannot scale the kernel of a particle that moves to or from the origin"
        raise ValueError(msg)

    particleid = dfsnapshot["id"].to_numpy()
    x = dfsnapshot["x"].to_numpy()
    y = dfsnapshot["y"].to_numpy()
    z = dfsnapshot["z"].to_numpy()
    h = dfsnapshot["h"].to_numpy()
    pmass = dfsnapshot["pmass"].to_numpy()
    rho_rst = dfsnapshot["rho_rst"].to_numpy()
    rho = dfsnapshot["rho"].to_numpy()
    Ye = dfsnapshot["ye"].to_numpy()

    totmass = float(dfsnapshot["pmass"].sum())
    rmean = dfsnapshot["dis"].mean()
    assert isinstance(rmean, float)
    hmean = dfsnapshot["h"].mean()
    assert isinstance(hmean, float)
    hmin = dfsnapshot["h"].min()
    assert isinstance(hmin, float)
    rmax = dfsnapshot["dis"].max()
    assert isinstance(rmax, float)
    if rmax == 0.0:
        msg = "All particles are at the origin. The grid needs an outer radius above zero"
        raise ValueError(msg)
    with Path(outputfolderpath, "ejectapartanalysis.dat").open(mode="w", encoding="utf-8") as fpartanalysis:
        fpartanalysis.writelines(
            f"{dis} {hpart} {h_on_dis} {vrad} {vperp} {vtot}\n"
            for dis, hpart, h_on_dis, vrad, vperp, vtot in dfsnapshot.select(
                "dis", "h", (pl.col("h") / pl.col("dis")).alias("h_on_dis"), "vrad", "vperp", "vtot"
            ).iter_rows()
        )

    logprint(f"Saved {outputfolderpath / 'ejectapartanalysis.dat'}")

    logprint(f"Total mass of sph particle {totmass} max dist {rmax} mean dist {rmean}")
    logprint(f"Smoothing length min {hmin} mean {hmean}")
    logprint("Mean ratio of vperp to vrad", dfsnapshot.select(pl.col("vperp") / pl.col("vrad")).mean().item(0, 0))

    logprint(
        f"setgrid_fractionrmax={setgrid_fractionrmax}: gridmax is set to {setgrid_fractionrmax}*rmax"
        " of the SPH particles"
    )
    outersize_km = setgrid_fractionrmax * rmax * geometric_length_to_km
    for line in get_cell_width_lines(coordinates, ncoordgrid, outersize_km, "km"):
        logprint(line)
    modifysmoothinglength = get_smoothing_length_rule(modifysmoothinglength)
    if coordinates == "spherical3d":
        ngrid_r, ngrid_costheta, ngrid_phi = ncoordgrid
        logprint(f"Modifysmoothinglength: {modifysmoothinglength}")
        map_particles_to_spherical_grid(
            outputfolderpath,
            dfsnapshot.select(
                "id",
                "x",
                "y",
                "z",
                h=pl.Series(
                    get_modified_smoothing_lengths(h, dfsnapshot["dis"].to_numpy(), rmean, hmean, modifysmoothinglength)
                ),
                pmass="pmass",
                mass=pl.col("pmass") * pl.col("rho") / pl.col("rho_rst"),
                ye="ye",
            ),
            (ngrid_r, ngrid_costheta, ngrid_phi),
            r_outer_geomunits=setgrid_fractionrmax * rmax,
            dtextra_geomunits=dtextra,
            logprint=logprint,
            normalisekernelweights=normalisekernelweights,
        )
        return

    ncellsperaxis = ncoordgrid[0]
    # x0 is a fraction of the largest radius of the SPH particles
    x0 = -setgrid_fractionrmax * rmax

    dx = 2.0 * abs(x0) / (ncellsperaxis)  # -1 to be symmetric, right?

    y0 = x0
    z0 = x0
    dy = dx
    dz = dx

    grho = np.zeros((ncellsperaxis, ncellsperaxis, ncellsperaxis))
    gye = np.zeros((ncellsperaxis, ncellsperaxis, ncellsperaxis))
    gparticlecounter = np.zeros((ncellsperaxis, ncellsperaxis, ncellsperaxis), dtype=int)
    # the particle index, the cell indices, and the density contribution of each particle-cell pair,
    # with one array for each particle. The empty first array lets np.concatenate operate on a grid with no pair.
    contrib_particle: list[npt.NDArray[np.int64]] = [np.empty(0, dtype=np.int64)]
    contrib_celli: list[npt.NDArray[np.int64]] = [np.empty(0, dtype=np.int64)]
    contrib_cellj: list[npt.NDArray[np.int64]] = [np.empty(0, dtype=np.int64)]
    contrib_cellk: list[npt.NDArray[np.int64]] = [np.empty(0, dtype=np.int64)]
    contrib_rho: list[npt.NDArray[np.float64]] = [np.empty(0)]

    logprint(f"Grid properties {x0=}, {dx=}, {x0 + dx * (ncellsperaxis - 1)=}")

    # grid.dat gives the lower edge x0 + i * dx of each cell, thus the kernel samples each cell at its centre.
    # A sample at the lower corner moves the mapped ejecta by half a cell towards +x, +y, and +z
    logprint(f"Kernel sample point of each cell: {'lower corner' if samplelowercorner else 'centre'}")
    arrgx = x0 + dx * (np.arange(ncellsperaxis) + (0.0 if samplelowercorner else 0.5))
    arrgy = arrgx
    arrgz = arrgx

    particlesused = set()
    particlesreachinggrid = set()

    logprint(f"Modifysmoothinglength: {modifysmoothinglength}")
    # the search box below and the kernel must use the same smoothing length
    h = get_modified_smoothing_lengths(h, np.sqrt(x * x + y * y + z * z), rmean, hmean, modifysmoothinglength, dx)

    for n in range(npart):
        maxdist = 2.0 * h[n]
        maxdist2 = maxdist**2

        ilow = max(math.floor((x[n] - maxdist - x0) / dx), 0)
        ihigh = min(math.ceil((x[n] + maxdist - x0) / dx), ncellsperaxis - 1)
        jlow = max(math.floor((y[n] - maxdist - y0) / dy), 0)
        jhigh = min(math.ceil((y[n] + maxdist - y0) / dy), ncellsperaxis - 1)
        klow = max(math.floor((z[n] - maxdist - z0) / dz), 0)
        khigh = min(math.ceil((z[n] + maxdist - z0) / dz), ncellsperaxis - 1)

        if min(ihigh, jhigh, khigh) >= 0 and max(ilow, jlow, klow) <= ncellsperaxis - 1:
            particlesreachinggrid.add(n)

        # a kernel that ends two cells or more before the grid gives a negative slice end. A slice reads that
        # as an offset from the end of the axis, thus skip the particle, because its box is empty
        if ilow > ihigh or jlow > jhigh or klow > khigh:
            continue

        distx2 = (arrgx[ilow : ihigh + 1] - x[n]) ** 2
        disty2 = (arrgy[jlow : jhigh + 1] - y[n]) ** 2
        distz2 = (arrgz[klow : khigh + 1] - z[n]) ** 2
        dis2box = distx2[:, np.newaxis, np.newaxis] + disty2[np.newaxis, :, np.newaxis] + distz2
        boxi, boxj, boxk = np.nonzero(dis2box <= maxdist2)
        if boxi.size == 0:
            continue

        wtij = kernelvals2(dis2box[boxi, boxj, boxk], float(h[n]), wij)

        # A pair at the edge of the kernel gives no mass and cannot count as a tracer.
        hasweight = wtij > 0
        if not hasweight.all():
            if not hasweight.any():
                continue
            boxi, boxj, boxk = boxi[hasweight], boxj[hasweight], boxk[hasweight]
            wtij = wtij[hasweight]
        grho_contrib = pmass[n] * rho[n] / rho_rst[n] * wtij

        # the cells of one particle are all different, thus an add with an index array is correct without np.add.at
        cells = (boxi + ilow, boxj + jlow, boxk + klow)
        grho[cells] += grho_contrib

        # mass-weighted electron fraction (needs to be normalised by cell density afterwards)
        gye[cells] += grho_contrib * Ye[n]

        gparticlecounter[cells] += 1
        particlesused.add(n)

        contrib_particle.append(np.full(boxi.size, n, dtype=np.int64))
        contrib_celli.append(cells[0])
        contrib_cellj.append(cells[1])
        contrib_cellk.append(cells[2])
        contrib_rho.append(grho_contrib)

    logprint(
        f"Particles with any cell contribution: {len(particlesused)} of the {len(particlesreachinggrid)} with a kernel"
        f" box that reaches the grid, out of {npart} total"
    )
    unusedparticles = [n for n in range(npart) if n not in particlesused]
    for n in unusedparticles:
        loc_i = math.floor((x[n] - x0) / dx)
        loc_j = math.floor((y[n] - y0) / dy)
        loc_k = math.floor((z[n] - z0) / dz)
        if min(loc_i, loc_j, loc_k) < 0 or max(loc_i, loc_j, loc_k) > ncellsperaxis - 1:
            continue
        logprint(f"Particle {n} is totally unused but located in cell {loc_i} {loc_j} {loc_k}")

    # the grid file and gridcontributions.txt name the same cells. Thus the old grid files go before the write of the
    # contributions, and a stop before the new grid.dat leaves no grid file
    for oldgridfile in [
        path
        for filename in GRID_FILE_NAMES
        for path in get_file_copies(Path(outputfolderpath, filename))
        if path.is_file()
    ]:
        oldgridfile.unlink()
        logprint(f"Deleted {oldgridfile}, because gridcontributions.txt gets the cells of the new map")

    with np.errstate(divide="ignore", invalid="ignore"):
        gye = np.divide(gye, grho)

        contrib_i = np.concatenate(contrib_celli)
        contrib_j = np.concatenate(contrib_cellj)
        contrib_k = np.concatenate(contrib_cellk)
        contrib_gridindex = (contrib_k * ncellsperaxis + contrib_j) * ncellsperaxis + contrib_i + 1
        contrib_frac_of_cellmass = np.concatenate(contrib_rho) / grho[contrib_i, contrib_j, contrib_k]
        # full precision, because the reader keeps frac_of_cellmass as Float64
        gridcontribpath = save_gridparticlecontributions(
            pl.DataFrame({
                "particleid": particleid[np.concatenate(contrib_particle)],
                "cellindex": contrib_gridindex,
                "frac_of_cellmass": contrib_frac_of_cellmass,
            }),
            Path(outputfolderpath, "gridcontributions.txt"),
            float_precision=None,
        )
        logprint(f"Saved {gridcontribpath}")

    gmass = np.sum(grho) * dx * dy * dz

    isempty = grho == 0.0
    # compare squared distances to avoid a sqrt over every cell
    dis2 = (
        arrgx[:, np.newaxis, np.newaxis] ** 2
        + arrgy[np.newaxis, :, np.newaxis] ** 2
        + arrgz[np.newaxis, np.newaxis, :] ** 2
    )

    nzero = int(np.count_nonzero(isempty))
    nzerocentral = int(np.count_nonzero(isempty & (dis2 < rmean**2)))

    logprint(f"Fraction of total mass on grid {gmass / totmass}")

    logprint(
        f"{'WARNING!' if gmass / totmass < 0.9 else ''} mass on grid from rho*V: {gmass} mass of particles: {totmass} "
    )

    logprint(
        f"Number of cells with rho=0 {nzero}, total num of cells {ncellsperaxis**3}, fraction of cells with rho=0:"
        f" {(nzero) / (ncellsperaxis**3)}"
    )

    logprint(
        f"Number of central cells (dis<rmean) with rho=0 {nzerocentral}, ratio"
        f" {(nzerocentral) / (4.0 * math.pi / 3.0 * rmean**3 / (dx * dy * dz))}"
    )

    logprint("Probably we want to choose grid size, i.e. x0, as compromise between mapped mass and rho=0 cells")

    with Path(outputfolderpath, "grid.dat").open("w", encoding="utf-8") as fgrid:
        fgrid.write(f"{ncellsperaxis**3} # ncoordgrid\n")
        fgrid.write(f"{dtextra} # extra time after explosion simulation ended (in geom units)\n")
        fgrid.write(f"{x0} # xmax\n")
        fgrid.write(" gridindex    pos_x_min    pos_y_min    pos_z_min    rho    Ye    tracercount\n")
        # the cell order varies x fastest, which is the Fortran order of the [i, j, k] arrays
        ncells = ncellsperaxis**3
        fgrid.writelines(
            f"{gridindex:8d} {gx} {gy} {gz} {cellrho} {cellye} {tracercount}\n"
            for gridindex, gx, gy, gz, cellrho, cellye, tracercount in zip(
                range(1, ncells + 1),
                np.tile(x0 + dx * np.arange(ncellsperaxis), ncellsperaxis**2).tolist(),
                np.tile(np.repeat(y0 + dy * np.arange(ncellsperaxis), ncellsperaxis), ncellsperaxis).tolist(),
                np.repeat(z0 + dz * np.arange(ncellsperaxis), ncellsperaxis**2).tolist(),
                grho.ravel(order="F").tolist(),
                gye.ravel(order="F").tolist(),
                gparticlecounter.ravel(order="F").tolist(),
                strict=True,
            )
        )

    logprint(f"Saved {outputfolderpath / 'grid.dat'}")


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    parser.add_argument("-inputpath", "-i", default=".", help="The path to the ejectasnapshot")
    parser.add_argument(
        "--coordinates",
        type=get_map_coordinates,
        default="cartesian3d",
        choices=["cartesian3d", "spherical3d"],
        help="The coordinates of the grid, with the names of model.txt. spherical3d gives cells in the radius r, in"
        " cos(theta) of the polar angle theta from the +z axis, and in the azimuthal angle phi. The spherical grid is"
        " uniform in r, in cos(theta), and in phi. cartesian3d writes grid.dat, and spherical3d writes"
        " grid_spherical.dat. For a 2D model, give --dimensions 2 to makeartismodelfromparticlegridmap after the map."
        " A cartesian3d map of N^3 cells then gives N // 2 x N cylindrical2d cells (n_rcyl n_z), and a spherical3d map"
        " gives spherical2d cells with the same edges in r and cos(theta)",
    )
    parser.add_argument(
        "--normalise-kernel-weights",
        action="store_true",
        help="For --coordinates spherical3d: use a different deposit method. Each particle inside the outer radius"
        " gives all its mass to the grid. The weight of a cell is the kernel value at its mid-point times its volume,"
        " and the weights of a particle have a sum of 1. A particle with no cell mid-point in its"
        " kernel gives its mass to the cell that holds it. A particle outside the outer radius gives no mass. The"
        " default method is the method of the Cartesian map, which does not keep the mass exactly",
    )
    addarg_ncoordgrid(parser, ("cartesian3d", "spherical3d"))
    parser.add_argument(
        "-dtextra_seconds",
        type=float,
        default=0.5,
        help="Time in seconds to propagate SPH particles ballistically after end of SPH simulation."
        " 0 for no extrapolation",
    )
    parser.add_argument(
        "-setgrid_fractionrmax",
        type=float,
        default=0.5,
        help="The size of the grid as a fraction of rmax, which is the largest radius of the particles. The size is the"
        " half width of a Cartesian grid, and the outer radius of a spherical grid",
    )
    parser.add_argument(
        "-downsamplefactor",
        type=int,
        default=1,
        help="Randomly sample particles, reducing the number by this factor (e.g. 2 will ignore half of the particles)."
        " The command multiplies the mass of each kept particle, thus the sample has the total mass of the snapshot",
    )
    parser.add_argument(
        "-modifysmoothinglength",
        type=get_smoothing_length_rule,
        default="min-1.5-hmean-beyond-rmean",
        choices=list(SMOOTHING_LENGTH_RULE_ALIASES.values()),
        help="The rule that changes the smoothing length h of each particle before the map. min-X gives a minimum of"
        " X, and X-to-Y gives a range. beyond-rmean applies the rule only to a particle beyond the mean radius rmean."
        " hmean is the mean smoothing length, and cellwidths are widths of a Cartesian cell. The limit 2500 is in the"
        f" geometric length unit of the SPH code ({geometric_length_to_km:.6g} km). A rule with cellwidths needs"
        " --coordinates cartesian3d. none keeps each h",
    )

    parser.add_argument(
        "--sample_cell_lower_corner",
        action="store_true",
        help="Evaluate the kernel at the lower corner of each cell, as artistools did before. This recreates an older"
        " grid.dat. The default samples the centre of each cell, because the lower corner moves the ejecta by half a"
        " cell towards +x, +y, and +z",
    )

    addarg_output(parser, kind="folder", default=Path())
    addarg_force(parser)


def get_map_ncoordgrid(args: argparse.Namespace) -> tuple[int, ...]:
    """Return the number of cells on each axis of the map, and stop for arguments that do not agree.

    A Cartesian map needs the same even count on each axis. The function also stops for an argument that does not
    apply to the coordinates of the map.
    """
    ncoordgrid = get_ncoordgrid(args.coordinates, args.ncoordgrid)
    if args.coordinates == "spherical3d":
        if args.sample_cell_lower_corner:
            exit_with_error(
                "--sample-cell-lower-corner applies to a Cartesian grid only",
                "Remove --sample-cell-lower-corner, or give --coordinates cartesian3d",
            )
        if get_smoothing_length_rule(args.modifysmoothinglength) in CELL_WIDTH_RULES:
            exit_with_error(
                f"--modifysmoothinglength {args.modifysmoothinglength} sets the smoothing length from the width of a"
                " Cartesian cell",
                f"For --coordinates spherical3d, give {get_spherical_smoothing_rules_text()}",
            )
        return ncoordgrid
    if args.normalise_kernel_weights:
        exit_with_error("--normalise-kernel-weights applies to a spherical grid only", "Give --coordinates spherical3d")
    if len(set(ncoordgrid)) > 1 or ncoordgrid[0] % 2:
        exit_with_error(
            "A cartesian3d map needs the same even number of cells on each axis, but --ncoordgrid gives"
            f" {' '.join(str(count) for count in ncoordgrid)}",
            "Give --ncoordgrid N with an even N",
        )
    return ncoordgrid


def print_next_step(snapshotfolder: Path, gridfolder: Path) -> None:
    """Print the commands that make an ARTIS model from the grid files.

    makeartismodelfromparticlegridmap reads the snapshot time and the merger time from the grid folder. Thus a grid
    folder that is not the snapshot folder needs a copy of the files that give these times.
    """
    commands = []
    if gridfolder.resolve() != snapshotfolder.resolve():
        timefiles = [
            path for pattern in ("*_info.dat*", "tmerger.txt") for path in sorted(snapshotfolder.glob(pattern))
        ]
        if timefiles:
            commands.append(f"cp {' '.join(shlex.quote(str(path)) for path in [*timefiles, gridfolder])}")
    commands.append(
        "artistools inputmodel makeartismodelfromparticlegridmap"
        f" -i {shlex.quote(str(gridfolder))} --dimensions 3 --trajroot TRAJECTORYFOLDER"
    )
    print("Next step:" if len(commands) == 1 else "Next steps:", *commands, sep="\n  ")


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Map tracer particle trajectories to a Cartesian grid or a spherical grid."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    ncoordgrid = get_map_ncoordgrid(args)

    ejectasnapshotpath = Path(args.inputpath, "ejectasnapshot.dat")
    # a new map also deletes the grid file of the other coordinates, because gridcontributions.txt gets new cells
    confirm_overwrite([args.outputfile], (*GRID_FILE_NAMES, "gridcontributions.txt"), force=args.force)

    maptogrid(
        ejectasnapshotpath=ejectasnapshotpath,
        ncoordgrid=ncoordgrid,
        outputfolderpath=args.outputfile,
        downsamplefactor=args.downsamplefactor,
        dtextra_seconds=args.dtextra_seconds,
        setgrid_fractionrmax=args.setgrid_fractionrmax,
        modifysmoothinglength=args.modifysmoothinglength,
        samplelowercorner=args.sample_cell_lower_corner,
        coordinates=args.coordinates,
        normalisekernelweights=args.normalise_kernel_weights,
    )
    print_next_step(Path(args.inputpath), Path(args.outputfile))
    print(
        f"For a {'cylindrical2d' if args.coordinates == 'cartesian3d' else 'spherical2d'} model, give --dimensions 2."
        " --trajroot names the folder of the particle trajectories, which give the abundances"
    )
