"""Prepare the data for an ARTIS kilonova (KN) calculation from the end-to-end hydrodynamical models.

Oliver Just wrote the original script, and Gerrit Leck changed it for the map of the abundances.
"""

import argparse
import itertools
import math
import shlex
import typing as t
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
import polars.selectors as cs

from artistools.atomic import get_atomic_number
from artistools.atomic import get_elsymbol
from artistools.constants import C_cm_per_s as CLIGHT
from artistools.constants import day_to_s
from artistools.constants import km_to_cm
from artistools.constants import Msun_to_g as msol
from artistools.inputmodel.core import add_derived_cols_to_modeldata
from artistools.inputmodel.core import CELL_ID_FILE_NAMES
from artistools.inputmodel.core import dimension_reduce_model
from artistools.inputmodel.core import get_gridcontributions_folder
from artistools.inputmodel.core import MODEL_FILE_NAMES
from artistools.inputmodel.core import OTHERSTABLE_SUFFIX
from artistools.inputmodel.core import remap_gridcontributions
from artistools.inputmodel.core import require_no_ye_file_of_earlier_model
from artistools.inputmodel.core import save_initelemabundances
from artistools.inputmodel.core import save_modeldata
from artistools.inputmodel.core import scan_initelemabundances
from artistools.inputmodel.core import scan_modeldata
from artistools.inputmodel.core import with_cell_ids_from_zero
from artistools.inputmodel.maptogrid import addarg_ncoordgrid
from artistools.inputmodel.maptogrid import get_cell_width_lines
from artistools.inputmodel.maptogrid import get_ncoordgrid
from artistools.inputmodel.maptogrid import get_spherical_cell_volumes
from artistools.inputmodel.maptogrid import get_spherical_grid_edges
from artistools.inputmodel.maptogrid import NCOORDGRID_DEFAULTS
from artistools.inputmodel.rprocess_from_trajectory import delete_gridparticlecontributions
from artistools.inputmodel.rprocess_from_trajectory import get_gridparticlecontributions_or_none
from artistools.inputmodel.rprocess_from_trajectory import save_gridparticlecontributions
from artistools.misc import add_help_note
from artistools.misc import addarg_force
from artistools.misc import addarg_output
from artistools.misc import confirm_overwrite
from artistools.misc import exit_with_error
from artistools.misc import parse_cli_args
from artistools.misc import print_warning

t_model_init_s = 0.1 * day_to_s  # snapshot time is fixed by the npz files

REPLACETHR_DEFAULT = 0.5  # the bin state above which the model of --replacedyn replaces a cell


def sphkernel(
    dist: npt.NDArray[np.floating], hsph: float | npt.NDArray[np.float64], nu: int
) -> npt.NDArray[np.floating]:
    """Return the cubic spline smoothing kernel for SPH-like interpolation of particle data in nu dimensions."""
    q = dist / hsph
    w = np.where(q < 1.0, 1.0 - 1.5 * q**2 + 0.75 * q**3, np.where(q < 2.0, 0.25 * (2.0 - q) ** 3, 0.0))

    if nu == 3:
        sigma = 1.0 / np.pi
    elif nu == 2:
        sigma = 10.0 / (7.0 * np.pi)
    else:
        msg = f"The SPH kernel needs 2 or 3 dimensions, got {nu}"
        raise ValueError(msg)

    return w * sigma / hsph**nu


# *******************************************************************


def f1corr(rcyl: npt.NDArray[np.floating], hsph: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """Return the kernel correction factor that improves behaviour near the symmetry axis.

    See Garcia-Senz et al., Mon. Not. R. Astron. Soc. 392, 346-360 (2009).
    """
    xi = abs(rcyl) / hsph
    return np.where(
        xi < 1.0,
        1.0 / (7.0 / 15.0 / xi + 2.0 / 3.0 * xi - 1.0 / 6.0 * xi**3 + 1.0 / 20.0 * xi**4),
        np.where(
            xi < 2.0,
            1.0
            / (
                8.0 / 15.0 / xi
                - 1.0 / 3.0
                + 4.0 / 3.0 * xi
                - 2.0 / 3.0 * xi**2
                + 1.0 / 6.0 * xi**3
                - 1.0 / 60.0 * xi**4
            ),
            1.0,
        ),
    )


def check_tracer_ids(idx: npt.NDArray[np.integer], dyncond: npt.NDArray[np.bool_], dat_path: Path) -> None:
    """Raise ValueError if the tracer ids do not follow the convention of the end-to-end model files.

    Each non-dynamical tracer has a unique id below 10000. The model splits a dynamical tracer into pieces with
    the ids id + n * 10000, thus id % 10000 merges the pieces again. A different id would merge two tracers.
    """
    nondyn_ids = idx[~dyncond]
    dyn_original_ids = set((idx[dyncond] % 10000).tolist())
    if (
        np.any(nondyn_ids >= 10000)
        or len(set(nondyn_ids.tolist())) < len(nondyn_ids)
        or not dyn_original_ids.isdisjoint(nondyn_ids.tolist())
    ):
        msg = (
            f"{dat_path}: each non-dynamical tracer must have a unique id below 10000. No dynamical tracer can have"
            " the same id modulo 10000. The code merges the tracers that have the same id modulo 10000"
        )
        raise ValueError(msg)


def integrate_heating_to_model_time(
    time_s: npt.NDArray[np.floating], qdot: npt.NDArray[np.floating], t_model_s: float
) -> npt.NDArray[np.float64]:
    """Return the integral of qdot(t) t / t_model_s over t from the first network time to t_model_s [erg/g].

    The last axis of qdot holds a specific heating rate [erg/g/s] at each network time. The factor t / t_model_s gives
    the adiabatic loss of a radiation-dominated gas in a homologous flow, thus the energy is proportional to 1 / t.
    sn3d applies the same factor to q. The trapezoid rule takes the integrand as linear between two network times.
    Thus the integrand at t_model_s is the linear interpolation between the network times on the two sides of
    t_model_s.
    """
    if not time_s[0] <= t_model_s <= time_s[-1]:
        msg = (
            f"The first network time is {time_s[0]:g} s and the last network time is {time_s[-1]:g} s. Thus the"
            f" integral of the heating to the model time {t_model_s:g} s has an interval with no data"
        )
        raise ValueError(msg)
    if t_model_s == time_s[0]:
        # the interpolation below needs a network time before t_model_s, and an interval of zero width gives zero
        return np.zeros(qdot.shape[:-1])
    integrand = qdot * (time_s / t_model_s)
    nbefore = int(np.searchsorted(time_s, t_model_s, side="left"))
    fracofinterval = (t_model_s - time_s[nbefore - 1]) / (time_s[nbefore] - time_s[nbefore - 1])
    integrand_at_tmodel = integrand[..., nbefore - 1] + fracofinterval * (
        integrand[..., nbefore] - integrand[..., nbefore - 1]
    )
    print(
        "The q of each tracer is the integral of the specific heating rate times t / T. The integral starts at the"
        f" network time {time_s[0]:g} s and stops at the model time T = {t_model_s:g} s. The trapezoid rule gives the"
        f" integral. The integrand at T is the linear interpolation between the network times {time_s[nbefore - 1]:g}"
        f" s and {time_s[nbefore]:g} s. The factor t / T gives the adiabatic loss of a radiation-dominated gas in a"
        " homologous flow. sn3d applies the same factor to q"
    )
    return np.asarray(
        np.trapezoid(
            np.concatenate([integrand[..., :nbefore], integrand_at_tmodel[..., np.newaxis]], axis=-1),
            np.append(time_s[:nbefore], t_model_s),
            axis=-1,
        ),
        dtype=np.float64,
    )


def get_tracer_fraction_outside_grid(
    rcyl_cm: npt.NDArray[np.floating], z_cm: npt.NDArray[np.floating], outer_cm: float, gridtype: str
) -> tuple[npt.NDArray[np.float64], str]:
    """Return the fraction of each tracer that is outside the grid, and the rule for the log.

    outer_cm is vmax t, which is the outer radius of a spherical grid and the half width of the other grids. A tracer
    of the 3D grid is a ring around the z axis. If outer_cm < rcyl < sqrt(2) outer_cm, the ring crosses the four sides
    of the square |x|, |y| <= outer_cm. Each side then cuts the arc 2 arccos(outer_cm / rcyl) from the ring.
    """
    if gridtype == "spherical":
        return (np.hypot(rcyl_cm, z_cm) > outer_cm).astype(np.float64), "A tracer with r > vmax t is outside"
    isoutside_z = np.abs(z_cm) > outer_cm
    if gridtype == "cylindrical2d":
        return (isoutside_z | (rcyl_cm > outer_cm)).astype(np.float64), "A tracer with rcyl or |z| > vmax t is outside"
    with np.errstate(divide="ignore"):
        ringfraction = np.clip(4.0 / np.pi * np.arccos(np.minimum(1.0, outer_cm / rcyl_cm)), 0.0, 1.0)
    return (
        np.where(isoutside_z, 1.0, ringfraction),
        "A tracer is a ring around the z axis, and the part of the ring with |x|, |y|, or |z| > vmax t is outside",
    )


def get_grid(
    dat_path: Path,
    iso_path: Path,
    vmax_on_c: float,
    model_dim: int,
    grid_dims: npt.NDArray[np.integer],
    nodynej: bool,
    nohmns: bool,
    notorus: bool,
    no_nu_trapping: bool,
    sphericaledges_cm: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None,
    ncellsperblock: int | None = None,
) -> tuple[t.Any, ...]:
    """Interpolate the end-to-end tracer particles onto a grid, returning the density, composition, Ye, and heating.

    The ejecta components (dynamical, NS-torus, BH-torus, neutrino-trapped) can each be excluded with the
    corresponding no* flag.

    sphericaledges_cm selects a spherical grid. It holds the cell edges of the radius [cm] at the time of the
    model, of the cosine of the polar angle, and of the azimuthal angle [rad]. A model_dim of 2 then gives a grid of r
    and theta with the method of the cylindrical grid. A model_dim of 3 gives a grid of r, theta, and phi with the
    method of the Cartesian grid. The grid holds both halves of a model with equatorial symmetry, and the result
    has no cell positions.

    The interpolation takes ncellsperblock cells at a time, because an array of all the pairs of a cell and a tracer
    can need many GB. The default gives each array of a block approximately 4e6 values.
    """
    dat = np.load(dat_path)
    iso = np.load(iso_path)

    # Step 1) Determine symmetry factor from nucleosynthesis data

    # assume equatorial symmetry? (1=no, 2=yes)
    # determine whether the model assumes equatorial symmetry. Criterion: if the input npz files contains
    # tracer particles only in the upper half space (z > 0 or angle < pi/2), equatorial symmetry is assumed
    # and the reflection w.r.t. the z-axis for the final model.txt has to be done
    eqsymfac = 2 if np.amax(dat.f.pos[:, 1]) < np.pi / 2.0 else 1

    # Step 2) Collect the tracer particle data and account for the particles that the
    # end-to-end (e2e) model splits

    # first, merge the split trajectories of the dynamical ejecta to make the original post-merger
    # trajectories again
    idx = np.array([round(i) for i in dat.f.idx])  # unique particle ID of all trajectories
    state = np.array([round(i) for i in dat.f.state])  # == -1,0,1 for dynamical, NS-torus, BH-torus
    dyncond = state == -1
    check_tracer_ids(idx, dyncond, dat_path)
    dynidall = np.array([i % 10000 for i in idx])
    firstindex_of_id: dict[int, int] = {}
    for i2, i1 in enumerate(dynidall.tolist()):
        firstindex_of_id.setdefault(i1, i2)
    dynid = {i % 10000 for i in idx[dyncond]}  # original IDs of dynamical ejecta
    ndyn = len(dynid)
    nodid = {i % 10000 for i in idx[~dyncond]}  # IDs of other ejecta trajs.
    nnod = len(nodid)
    ntraj = ndyn + nnod
    trajids = np.array([*nodid, *dynid], dtype=idx.dtype)
    mtraj = np.zeros(ntraj)  # final trajectory mass
    isoA0 = iso[:, 0] + iso[:, 1]  # mass number = neutron number + proton number
    xiso0 = dat.f.nz[:, :] * isoA0[:]  # number fraction -> mass fraction
    ncomp = len(xiso0[0, :])  # number of isotopes
    xtraj = np.zeros((ntraj, ncomp))  # final mass fractions for each isotope at t = t_model_init_days
    vtraj = np.zeros(ntraj)  # final radial velocity
    atraj = np.zeros(ntraj)  # final polar angle
    qtraj = np.zeros(ntraj)  # integrated energy release up to snapshot
    yetraj = np.zeros(ntraj)  # initial electron fraction
    bstraj = np.zeros(ntraj)  # binary state (bs) variable (1: dynamical, 0: secular)

    time_s = dat.f.time
    tot_Q_rel = 0

    exclusions = [
        (flag, ejectastate)
        for flag, ejectastate, isexcluded in (
            ("--nohmns", 0, nohmns),
            ("--notorus", 1, notorus),
            ("--nodyn", -1, nodynej),
        )
        if isexcluded
    ]
    isexcludedrow = np.isin(state, [ejectastate for _, ejectastate in exclusions])
    # the interpolation gives an excluded tracer no weight. Its mass is 1e-30 Msun and not 0, because the smoothing
    # length of each tracer needs a density above 0
    mass_arr = dat.f.mass.copy()
    mass_arr[isexcludedrow] = 1e-30
    # True for each excluded tracer, in the sequence of trajids
    isexcludedtraj = np.isin(trajids, idx[isexcludedrow] % 10000)
    if exclusions:
        print(
            f"With {' and '.join(flag for flag, _ in exclusions)}, the interpolation gives no weight to"
            f" {np.count_nonzero(isexcludedtraj)} of {ntraj} tracers"
        )

    print(
        "The specific heating rate is qdot + hnuloss of the tracer files, because --nonutrapping is on"
        if no_nu_trapping
        else "The specific heating rate is qdot of the tracer files without hnuloss, because --nonutrapping is off"
    )
    # the specific energy release [erg/g] of each row of the tracer files
    q_of_row = integrate_heating_to_model_time(
        time_s, dat.f.qdot + dat.f.hnuloss if no_nu_trapping else dat.f.qdot, t_model_init_s
    )

    # nodid comes first in trajids, then dynid
    for i, i1 in enumerate(nodid):  # i1 is the id of Oli's original list
        i2 = firstindex_of_id[i1]  # index in Zeweis extended list of trajs.
        mtraj[i] = mass_arr[i2] * msol
        qtraj[i] = q_of_row[i2]
        tot_Q_rel += mtraj[i] * qtraj[i]
        xtraj[i, :] = xiso0[i2, :]
        yetraj[i] = dat.f.t5out[i2, 4]
        vtraj[i] = dat.f.pos[i2, 0]
        atraj[i] = dat.f.pos[i2, 1]
        bstraj[i] = 0

    for i, i1 in enumerate(dynid, start=nnod):
        i3 = np.where(dynidall == i1)[0]  # indices in Zeweis extended list of trajs.
        mtraj[i] = np.sum(mass_arr[i3]) * msol
        # q is a specific energy [erg/g], thus the merged pieces take the mass-weighted mean and not the sum
        qtraj[i] = np.average(q_of_row[i3], weights=mass_arr[i3])
        tot_Q_rel += mtraj[i] * qtraj[i]
        # the composition and the position take the weights of the masses before the exclusion of an ejecta type
        weights = dat.f.mass[i3] * msol / (np.sum(dat.f.mass[i3]) * msol)
        xtraj[i, :] = np.sum(weights * xiso0[i3, :].T, axis=1)
        yetraj[i] = np.sum(weights * dat.f.t5out[i3, 4])
        vtraj[i] = np.sum(weights * dat.f.pos[i3, 0])
        atraj[i] = np.sum(weights * dat.f.pos[i3, 1])
        bstraj[i] = 1

    print(f"tot_Q_rel: {tot_Q_rel}")

    # now do the mapping using an SPH like interpolation
    # (see e.g. Price 2007, http://adsabs.harvard.edu/abs/2007PASA...24..159P,
    #  Price & Monaghan 2007, https://ui.adsabs.harvard.edu/abs/2007MNRAS.374.1347P,
    #  and Garcia-Senz 2009, https://ui.adsabs.harvard.edu/abs/2009MNRAS.392..346G)

    # ... smoothing length prefactor and number of dimensions (see Eq. 10 of P2007)
    hsmeta = 1.01
    nu = 2
    oa = np.add.outer
    op = np.multiply.outer

    # Step 3) Define the final grid

    # ... cylindrical coordinates of the particle positions
    vmax_cmps = vmax_on_c * CLIGHT  # maximum velocity in coordinate direction (!)
    rcyltraj = vtraj * np.sin(atraj) * CLIGHT * t_model_init_s
    zcyltraj = vtraj * np.cos(atraj) * CLIGHT * t_model_init_s
    returnedgridpositions: tuple[npt.NDArray[np.floating], ...]
    if sphericaledges_cm is not None:
        # ... cylindrical coordinates of the mid-point of each cell of the spherical grid. The mid-point of a cell is
        # the mean of its edges in r and in cos(theta). The grids have the index [n_r, n_costheta] or
        # [n_r, n_costheta, n_phi]
        r_edges, costheta_edges, phi_edges = sphericaledges_cm
        r_mid = (r_edges[:-1] + r_edges[1:]) / 2.0
        costheta_mid = (costheta_edges[:-1] + costheta_edges[1:]) / 2.0
        cellvolumes = get_spherical_cell_volumes(r_edges, costheta_edges, phi_edges)
        gridrcyl, gridz = op(r_mid, np.sqrt(1.0 - costheta_mid**2)), op(r_mid, costheta_mid)
        if model_dim == 2:
            # a cell of a 2D grid is a ring around the z axis, thus it takes the sum over phi
            volgrid = cellvolumes.sum(axis=2)
        else:
            volgrid = cellvolumes
            gridrcyl = np.broadcast_to(gridrcyl[:, :, np.newaxis], cellvolumes.shape)
            gridz = np.broadcast_to(gridz[:, :, np.newaxis], cellvolumes.shape)
        if eqsymfac == 2:
            # the tracers of a model with equatorial symmetry are above the plane z = 0, and the grid holds both halves
            gridz = abs(gridz)
        returnedgridpositions = ()
    elif model_dim == 2:
        # ... cylindrical coordinates of the grid onto which we want to map
        nvr = grid_dims[0]
        if grid_dims[1] % eqsymfac:
            msg = (
                f"The tracers have equatorial symmetry, thus n_z of --ncoordgrid must be even, but it is {grid_dims[1]}"
            )
            raise ValueError(msg)
        # equatorial symmetry maps the particles onto the upper half of the z range only
        nvz = grid_dims[1] // eqsymfac

        wid_init_rcyl = vmax_cmps * t_model_init_s / nvr
        pos_rcyl_min = vmax_cmps * t_model_init_s / nvr * np.arange(nvr)
        pos_rcyl_mid = pos_rcyl_min + 0.5 * wid_init_rcyl
        pos_rcyl_max = pos_rcyl_min + wid_init_rcyl

        wid_init_z = (2.0 / eqsymfac) * vmax_cmps * t_model_init_s / nvz
        if eqsymfac == 1:
            pos_z_min = -vmax_cmps * t_model_init_s + 2.0 * vmax_cmps * t_model_init_s / nvz * np.arange(nvz)
        else:
            pos_z_min = vmax_cmps * t_model_init_s / nvz * np.arange(nvz)
        pos_z_mid = pos_z_min + 0.5 * wid_init_z

        # grids indexed [n_r, n_z]
        rgridc2d = np.broadcast_to(pos_rcyl_mid[:, np.newaxis], (nvr, nvz))
        # the z-grid has to be shifted to starting from zero to keep consistency with Oli's script
        zgridc2d = np.broadcast_to(pos_z_mid[np.newaxis, :], (nvr, nvz))

        volgrid = np.broadcast_to((wid_init_z * np.pi * (pos_rcyl_max**2 - pos_rcyl_min**2))[:, np.newaxis], (nvr, nvz))
        gridrcyl, gridz = rgridc2d, zgridc2d
        # the callers read the cell centres of a 2D grid and the lower cell corners of a 3D grid
        returnedgridpositions = (rgridc2d, zgridc2d)
    else:
        numb_cells_ARTIS_x, numb_cells_ARTIS_y, numb_cells_ARTIS_z = grid_dims
        # an odd count in x or y puts a cell centre on the symmetry axis, where the mapping divides
        # by the cylindrical radius
        if numb_cells_ARTIS_x % 2 or numb_cells_ARTIS_y % 2:
            msg = (
                "The counts n_x and n_y of --ncoordgrid must be even, but they are"
                f" {numb_cells_ARTIS_x} and {numb_cells_ARTIS_y}"
            )
            raise ValueError(msg)

        vminr, vmaxr = -vmax_on_c, vmax_on_c

        def axis_grid(ncells: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            """Return the left edges, the centres, and the right edges of one axis of the velocity grid."""
            gridl = vminr + np.arange(ncells) * (vmaxr - vminr) / ncells
            gridr = gridl + (vmaxr - vminr) / ncells
            return gridl, 0.5 * (gridl + gridr), gridr

        vxgridl, vxgridc, vxgridr = axis_grid(numb_cells_ARTIS_x)
        vygridl, vygridc, vygridr = axis_grid(numb_cells_ARTIS_y)
        vzgridl, vzgridc, vzgridr = axis_grid(numb_cells_ARTIS_z)

        x3d = op(op(vxgridc, np.ones(numb_cells_ARTIS_y)), np.ones(numb_cells_ARTIS_z)) * (CLIGHT * t_model_init_s)
        y3d = op(op(np.ones(numb_cells_ARTIS_x), vygridc), np.ones(numb_cells_ARTIS_z)) * (CLIGHT * t_model_init_s)
        z3d = op(op(np.ones(numb_cells_ARTIS_x), np.ones(numb_cells_ARTIS_y)), vzgridc) * (CLIGHT * t_model_init_s)

        x3d_min = op(op(vxgridl, np.ones(numb_cells_ARTIS_y)), np.ones(numb_cells_ARTIS_z)) * (CLIGHT * t_model_init_s)
        y3d_min = op(op(np.ones(numb_cells_ARTIS_x), vygridl), np.ones(numb_cells_ARTIS_z)) * (CLIGHT * t_model_init_s)
        z3d_min = op(op(np.ones(numb_cells_ARTIS_x), np.ones(numb_cells_ARTIS_y)), vzgridl) * (CLIGHT * t_model_init_s)
        if eqsymfac == 2:
            z3d = abs(z3d)
        volgrid = op(op(vxgridr - vxgridl, vygridr - vygridl), vzgridr - vzgridl) * (CLIGHT * t_model_init_s) ** 3
        gridrcyl, gridz = np.sqrt(x3d**2 + y3d**2), z3d
        returnedgridpositions = (x3d_min, y3d_min, z3d_min)

    # Step 4) Prepare the mapping procedure by calculating the tracer particle smoothing lengths

    # compute mass density and smoothing length of each particle
    # by solving Eq. 10 of P2007 where rho is replaced by the
    # 2D density rho_2D = rho_3D/(2 \pi R) = \sum_i m_i W_2D
    # with particle masses m_i and 2D interpolation kernel W_2D
    print("Computing particle densities...")
    if eqsymfac == 2:
        print(
            "The tracers are above the plane z = 0, thus the model has equatorial symmetry. Each kernel sum also takes"
            " the mirror image (rcyl, -z) of each tracer"
        )
    # the neighbours of a tracer are the tracers, and the mirror images of the tracers for equatorial symmetry
    neighbourrcyl = np.tile(rcyltraj, eqsymfac)
    neighbourz = np.concatenate([zcyltraj, -zcyltraj]) if eqsymfac == 2 else zcyltraj
    neighbourmass = np.tile(mtraj, eqsymfac)
    rho2dtraj = np.zeros(ntraj)  # this is the 2D density!!!
    hsmooth = np.zeros(ntraj)
    for i in range(ntraj):
        cont = True
        hl, hr = 0.00001 * CLIGHT * t_model_init_s, 1.0 * CLIGHT * t_model_init_s
        dist = np.sqrt((rcyltraj[i] - neighbourrcyl) ** 2 + (zcyltraj[i] - neighbourz) ** 2)
        ic = 0
        while cont:
            ic += 1
            h1 = 0.5 * (hl + hr)
            wsph = sphkernel(dist, h1, nu)
            rhos = np.sum(wsph * neighbourmass)
            fun = (mtraj[i] / ((h1 / hsmeta) ** nu) - rhos) / rhos
            if fun > 0.0:
                hl = h1
            else:
                hr = h1
            if abs(hr - hl) / hl < 1e-5:
                cont = False
                hsmooth[i] = 0.5 * (hl + hr)
                wsph = sphkernel(dist, 0.5 * (hl + hr), nu)
                rho2dtraj[i] = np.sum(wsph * neighbourmass)
            if ic > 50:
                print("Not good:", ic, hl, hr, fun)
                if ic > 60:
                    msg = "ic > 60"
                    raise AssertionError(msg)

    # f1 correction a la Garcia-Senz? (does not seem to make a significant difference)
    rho2dhat = rho2dtraj * f1corr(rcyltraj, hsmooth)

    # cross check: count the number of neighbours within the smoothing length
    neighbourhsmooth = np.tile(hsmooth, eqsymfac)
    neighbouriskept = np.tile(~isexcludedtraj, eqsymfac)
    neinum = np.zeros(ntraj)
    for i in range(ntraj):
        dist = np.sqrt((rcyltraj[i] - neighbourrcyl) ** 2 + (zcyltraj[i] - neighbourz) ** 2)
        neinum[i] = np.count_nonzero((dist / neighbourhsmooth < 2.0) & neighbouriskept)
    neinumavg = np.sum(neinum * mtraj) / np.sum(mtraj)
    print("Average number of neighbours:", neinumavg)

    # Step 5) Final mapping by interpolating all quantities onto the grid

    print("Interpolating...")
    gridshape = gridrcyl.shape
    ncells = math.prod(gridshape)
    if ncellsperblock is None:
        # each array of the pairs of a cell and a tracer holds 4e6 values (32 MB), and not ncells times ntraj values
        ncellsperblock = max(1, 4_000_000 // ntraj)
    # the rows of a block are cells in the C order of the grid. Each value of a cell comes from its own row, thus the
    # blocks give the values of one array for the full grid
    gridrcyl_flat, gridz_flat = np.ravel(gridrcyl), np.ravel(gridz)
    bsinterpol, hint, rho2d, qinterpol, yeinterpol, sumwallmass = (np.empty(ncells) for _ in range(6))
    xint = np.empty((ncomp, ncells))
    # the flat index of the cell, the index of the tracer, and wloc of each pair with wloc > 1e-20
    contribcells: list[npt.NDArray[np.intp]] = []
    contribtrajs: list[npt.NDArray[np.intp]] = []
    contribfracs: list[npt.NDArray[np.float64]] = []
    for firstcell in range(0, ncells, ncellsperblock):
        cells = slice(firstcell, min(firstcell + ncellsperblock, ncells))
        hall = np.multiply.outer(np.ones(gridrcyl_flat[cells].shape), hsmooth)
        wall = sphkernel(
            np.sqrt(oa(gridrcyl_flat[cells], -rcyltraj) ** 2 + oa(gridz_flat[cells], -zcyltraj) ** 2), hall, nu
        )
        if eqsymfac == 2:
            # the kernel of the mirror image (rcyl, -z) of each tracer
            wall += sphkernel(
                np.sqrt(oa(gridrcyl_flat[cells], -rcyltraj) ** 2 + oa(gridz_flat[cells], zcyltraj) ** 2), hall, nu
            )
        weight = wall * (mtraj / rho2dhat)
        # --replacedyn reads bin_state to find the cells of the dynamical ejecta, also for --nodyn. Thus bin_state
        # takes the weights of the excluded tracers
        bsinterpol[cells] = np.sum(weight * bstraj, axis=1) / (np.sum(weight, axis=1) + 1.0e-100)
        wall[:, isexcludedtraj] = 0.0
        weight[:, isexcludedtraj] = 0.0
        weinor = weight / (np.sum(weight, axis=1, keepdims=True) + 1.0e-100)
        hint[cells] = np.sum(weinor * hsmooth, axis=1)
        qinterpol[cells] = np.sum(weinor * qtraj, axis=1)
        yeinterpol[cells] = np.sum(weinor * yetraj, axis=1)

        # wloc is the weight of each particle in each cell, normalised over the particles of the cell. The mass of the
        # particle is a factor of the cell density, thus wloc must also hold it
        wloc = wall * mtraj * rho2dtraj / rho2dhat
        rho2d[cells] = np.sum(wloc, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            wloc /= rho2d[cells, np.newaxis]
        blockcells, blocktrajs = np.nonzero(wloc > 1.0e-20)
        contribcells.append(blockcells + firstcell)
        contribtrajs.append(blocktrajs)
        contribfracs.append(wloc[blockcells, blocktrajs])

        wallmass = wall * mtraj
        xint[:, cells] = np.tensordot(xtraj.T, wallmass, axes=(1, 1))
        sumwallmass[cells] = np.sum(wallmass, axis=1)

    bsinterpol, hint, rho2d, qinterpol, yeinterpol, sumwallmass = (
        values.reshape(gridshape) for values in (bsinterpol, hint, rho2d, qinterpol, yeinterpol, sumwallmass)
    )
    xint = xint.reshape((ncomp, *gridshape))

    # ... density
    if model_dim == 2:
        rhoint = rho2d / (
            2.0 * np.pi * np.clip(gridrcyl, 0.5 * hint, None)
        )  # limiting to 0.5*h seems to prevent artefacts near the axis
        xint /= sumwallmass + 1e-100
    else:
        rhoint = rho2d / (2.0 * np.pi * gridrcyl)
        xint /= 2.0 * np.pi * gridrcyl
    assert np.amax(rhoint) > 0, "Model is empty after interpolating!"

    # the 2D cylindrical grid holds one half of an equatorially symmetric model. The 3D grid and each spherical grid
    # hold both halves
    gridsymfac = eqsymfac if model_dim == 2 and sphericaledges_cm is None else 1

    # renormalise so that the interpolated mass equals the sum of the particle masses
    dmgrid = rhoint * volgrid  # either 2D or 3D
    print("Total mass after interpolation (but BEFORE renormalisation):", np.sum(dmgrid) / msol * gridsymfac)
    fractionoutside, outsiderule = get_tracer_fraction_outside_grid(
        rcyltraj,
        zcyltraj,
        vmax_cmps * t_model_init_s,
        "spherical" if sphericaledges_cm is not None else "cylindrical2d" if model_dim == 2 else "cartesian3d",
    )
    # the lines of the total mass below give the mass of both halves of a model with equatorial symmetry
    keptmass_msun = eqsymfac * np.where(isexcludedtraj, 0.0, mtraj) / msol
    print(
        f"{np.sum(fractionoutside * keptmass_msun):.4g} Msun of the {np.sum(keptmass_msun):.4g} Msun of the tracers is"
        f" outside the grid. {outsiderule}. The renormalisation to the tracer mass gives this mass to the cells inside"
        " the grid"
    )
    # a grid that holds both halves of a model with equatorial symmetry holds two times the mass of the tracers
    rescfac = (eqsymfac // gridsymfac) * np.sum(mtraj) / np.sum(dmgrid)
    if model_dim == 2:
        rhoint *= rescfac
    else:
        # renormalise each partial density, so that the isotopic masses on the mapped grid equal the
        # isotopic masses of the tracers
        rescfacx = np.zeros(ncomp)
        for n in np.arange(ncomp):
            # mass_arr holds the masses after --nodyn, --nohmns and --notorus, thus an excluded tracer gives no mass.
            # The 3D grid holds both halves of an equatorially symmetric model, thus it holds eqsymfac times the mass
            rescfacx[n] = eqsymfac * np.sum(xiso0[:, n] * mass_arr * msol) / (np.sum(xint[n, :, :] * volgrid) + 1e-100)
            xint[n, :, :] *= rescfacx[n]
        # ... recompute total density from partial densities?
        rhoint = np.sum(xint, axis=0)
        # ... renormalise the total density
        rescfac = eqsymfac * np.sum(mtraj) / np.sum(rhoint * volgrid)
        rhoint *= rescfac
        print("rescfac 1:", rescfac)
        # ... and finally renormalise every partial density by the same factor
        for k in np.arange(ncomp):
            xint[k, :, :] *= rescfac
        # ... obtain mass fractions
        for m in np.arange(ncomp):
            xint[m, :, :] /= rhoint + 1e-100

    dmgrid = rhoint * volgrid
    mtot = np.sum(dmgrid)

    # test outputs
    testelements = [("He", 2), ("Zr", 40), ("Sn", 50), ("Te", 52), ("Xe", 54), ("W", 74), ("Pt", 78)]
    print("===> mapped data")
    print("Total mass                :", mtot / msol * gridsymfac)
    for elsymbol, atomic_number in testelements:
        print(
            f"Total element mass {elsymbol:<2} Z={atomic_number:<2}:",
            np.sum(np.sum(xint[iso[:, 1] == atomic_number, :, :], axis=0) * dmgrid) * gridsymfac / msol,
        )

    # mass_arr leaves out the tracers that --nodyn, --nohmns and --notorus exclude, as the mapped data does
    print("===> tracer data")
    print("Total mass                :", np.sum(mass_arr) * eqsymfac)
    for elsymbol, atomic_number in testelements:
        print(
            f"Total element mass {elsymbol:<2} Z={atomic_number:<2}:",
            np.sum(np.sum(xiso0[:, iso[:, 1] == atomic_number], axis=1) * mass_arr) * eqsymfac,
        )

    test = np.sum(xint, axis=0) - 1.0
    test = np.where(test > -1, test, 0.0)
    print("(X-1)_max over 2D grid    :", np.amax(np.where(test > -1, abs(test), 0.0)))

    # the contribution of each tracer to each cell that holds mass
    contribcell = np.concatenate(contribcells)
    cellhasmass = np.ravel(dmgrid > (1e-100 * mtot))[contribcell]
    contribcell = contribcell[cellhasmass]
    contribtraj = np.concatenate(contribtrajs)[cellhasmass]
    contribfrac = np.concatenate(contribfracs)[cellhasmass]
    if sphericaledges_cm is not None or model_dim == 3:
        # the first index of the grid changes fastest in the cell ids, e.g. x of a Cartesian grid, and r of a
        # spherical grid
        cellids = np.arange(ncells).reshape(gridshape, order="F") + 1
    else:
        nvr, nvz = gridshape
        # map_to_artis reflects a grid with equatorial symmetry in z, thus row iz of the half grid is row nvz + iz
        # of the full grid
        zrowoffset = nvz if eqsymfac == 2 else 0
        cellids = (zrowoffset + np.arange(nvz))[np.newaxis, :] * nvr + np.arange(nvr)[:, np.newaxis] + 1
    contribcellid = np.ravel(cellids)[contribcell]
    if sphericaledges_cm is None and model_dim == 2:
        # the rows run over nz, then nr, then the particle id. The stable sort keeps the particle order in each cell
        roworder = np.argsort(contribcellid, kind="stable")
        contribcellid, contribtraj, contribfrac = contribcellid[roworder], contribtraj[roworder], contribfrac[roworder]

    dfparticlecontribs = pl.DataFrame({
        "particleid": trajids[contribtraj],
        "cellindex": contribcellid,
        "frac_of_cellmass": contribfrac,
    }).with_columns(frac_of_cellmass_includemissing=pl.col("frac_of_cellmass"))

    if model_dim == 2:
        if eqsymfac == 2 and sphericaledges_cm is None:
            # the lower half of the full grid reflects the upper half, thus each particle also gives its fraction to
            # the mirror cell. For row iz of the half grid, the mirror is row nvz - 1 - iz of the full grid
            ncolsfull, nrowsfull = gridrcyl.shape[0], 2 * gridrcyl.shape[1]
            fullrow = (pl.col("cellindex") - 1) // ncolsfull
            dfparticlecontribs = pl.concat([
                dfparticlecontribs,
                dfparticlecontribs.with_columns(
                    cellindex=(nrowsfull - 1 - fullrow) * ncolsfull + (pl.col("cellindex") - 1) % ncolsfull + 1
                ),
            ]).sort("cellindex", "particleid")

        return *returnedgridpositions, rhoint, xint, iso, qinterpol, yeinterpol, eqsymfac, dfparticlecontribs
    return *returnedgridpositions, rhoint, xint, iso, qinterpol, yeinterpol, bsinterpol, eqsymfac, dfparticlecontribs


def get_model_interpolation_weights(dens_3D: pl.Series, dens_2D: pl.Series) -> pl.DataFrame:
    """Return the weight beta_3D of the 3D model, the weight beta_2D of the 2D model, and the density rho.

    Each weight is the share of the combined density that one model gives. A cell that both models leave
    empty holds no mass, thus both weights are zero there. A plain quotient gives 0/0, which is NaN, and
    such a NaN passes into each isotope column and into the files that the writer makes.
    """
    return (
        pl
        .DataFrame({"beta_3D": dens_3D, "beta_2D": dens_2D})
        .with_columns((pl.col("beta_3D") + pl.col("beta_2D")).alias("rho"))
        .with_columns([
            pl.when(pl.col("rho") > 0.0).then(pl.col(col) / pl.col("rho")).otherwise(0.0).fill_null(0.0).alias(col)
            for col in ("beta_3D", "beta_2D")
        ])
    )


def align_composition_columns(dfmain: pl.DataFrame, dfother: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the two dataframes with the same columns in the same order, ready for a concatenation.

    A column that both dataframes hold stays. A mass fraction column that only one dataframe holds also
    stays, and the other dataframe gets zeros for it. An intersection of the two column sets took away
    an isotope or an element that only one model holds. A zero electron fraction and a zero energy
    release are real values and not an absence, thus such a column goes if only one model holds it.
    """
    maincols = set(dfmain.columns)
    othercols = set(dfother.columns)
    for col in ("q", "Ye"):
        if (col in maincols) != (col in othercols):
            print_warning(f"{col} is missing from one model, thus the output holds no {col}")

    cols = [
        col
        for col in dict.fromkeys([*dfmain.columns, *dfother.columns])
        if (col in maincols and col in othercols) or col.startswith("X_")
    ]
    aligned = [
        df.with_columns(**{col: pl.lit(0.0) for col in cols if col not in dfcols}).select(cols)
        for df, dfcols in ((dfmain, maincols), (dfother, othercols))
    ]
    return aligned[0], aligned[1]


def mix_composition(
    dfmodel: pl.DataFrame, dfelabundances: pl.DataFrame, dyn_model: pl.DataFrame, dyn_abunds: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the cells and the element abundances with the mass fractions of the two models mixed by the weights.

    dfmodel holds the cells of this model and the weights beta_2D and beta_3D of get_model_interpolation_weights. The
    mixed mass fraction of a nuclide or an element is beta_3D X_dyn + beta_2D X. X_dyn is the value of the dynamical
    ejecta, and X is the value of this model.

    dyn_abunds gives the full element mass fractions of the dynamical ejecta, which include the stable isotopes that
    have no nuclide column. Thus the mixture keeps that mass. The function does not normalise the nuclide columns to
    the sum 1, because such a normalisation gives that mass to the other nuclides.
    """
    print(
        "  A nuclide or an element gets the mass fraction beta_3D X_dyn + beta_2D X. X_dyn is the value of the"
        " dynamical ejecta, and X is the value of this model. beta_3D and beta_2D are the shares of the cell density"
        " of the two models. The element mass fractions of the dynamical ejecta come from its element abundances, thus"
        " they include the stable isotopes that have no nuclide column"
    )
    # the element abundances of a version 2 model hold the mass of its otherstable columns
    dyn_model = dyn_model.drop(cs.ends_with(OTHERSTABLE_SUFFIX))
    # each model can hold a mass fraction column that the other does not. Both frames take the
    # union of those columns, thus the interpolation below finds each one in both frames
    X_union = {col for col in (*dfmodel.columns, *dyn_model.columns) if col.startswith("X_")}
    dfmodel = dfmodel.with_columns(**{col: pl.lit(0.0) for col in X_union - set(dfmodel.columns)})
    dyn_model = dyn_model.with_columns(**{col: pl.lit(0.0) for col in X_union - set(dyn_model.columns)})
    # X_Fegroup is a sum of the other columns, thus the interpolation leaves it out
    X_list = [col for col in dfmodel.columns if col.startswith("X_") and col != "X_Fegroup"]
    # an empty cell holds no material, thus a value in its mass fraction columns has no meaning
    dfmodel = dfmodel.with_columns([
        pl.when(pl.col("rho") == 0.0).then(0.0).otherwise(pl.col(col)).alias(col) for col in X_list
    ])
    dyn_model = dyn_model.with_columns([
        pl.when(pl.col("rho") == 0.0).then(0.0).otherwise(pl.col(col)).alias(col) for col in X_list
    ])

    dyn_model = dyn_model.rename({col: f"{col}_dyn" for col in X_list})

    dfmodel = dfmodel.join(
        dyn_model.select(["inputcellid"] + [f"{col}_dyn" for col in X_list]),
        on="inputcellid",
        how="left",
        maintain_order="left",
    )

    dfmodel = dfmodel.with_columns([
        (pl.col(f"{col}_dyn") * pl.col("beta_3D") + pl.col(col) * pl.col("beta_2D")).alias(col) for col in X_list
    ]).drop(f"{col}_dyn" for col in X_list)

    dfmodel = dfmodel.with_columns([
        pl.when(pl.col(col) < 1e-10).then(0.0).otherwise(pl.col(col)).alias(col) for col in X_list
    ])

    # each table has one row for each cell, thus each join keeps the number of cells
    dfelabundances_aligned, dyn_abunds_aligned = (
        df.with_columns(pl.col("inputcellid").cast(pl.Int32))
        for df in align_composition_columns(dfelabundances, dyn_abunds)
    )
    elementcols = [col for col in dfelabundances_aligned.columns if col != "inputcellid"]
    dfabundances = (
        dfelabundances_aligned
        .join(dyn_abunds_aligned, on="inputcellid", how="left", suffix="_dyn", validate="1:1", maintain_order="left")
        .join(
            dfmodel.select(pl.col("inputcellid").cast(pl.Int32), "beta_3D", "beta_2D"),
            on="inputcellid",
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        # an empty cell of the dynamical ejecta can have a null value, and a null times a weight of 0 is a null
        .select(
            "inputcellid",
            *[
                (
                    pl.when(pl.col("beta_3D") > 0.0).then(pl.col(f"{col}_dyn") * pl.col("beta_3D")).otherwise(0.0)
                    + pl.col(col) * pl.col("beta_2D")
                ).alias(col)
                for col in elementcols
            ],
        )
    )
    return dfmodel, dfabundances


def mix_gridcontributions(
    dfgridcontributions: pl.DataFrame, dyn_gridcontributions: pl.DataFrame, dfcellmasses: pl.DataFrame
) -> pl.DataFrame:
    """Return the particle contributions of the cells that hold the material of this model and of the dynamical ejecta.

    dfcellmasses gives the mass_g of this model and the dyn_mass_g of the dynamical ejecta in each cell. The
    fraction of a particle in a cell is the mean of its fractions in the particle contributions of the two models. The
    weights are these masses, thus the weight of each model is its share of the material in the cell. A replaced cell
    has a mass_g of 0.

    The composition of a cell from its particles is the sum of the particle mass fractions times frac_of_cellmass.
    Thus the mean of frac_of_cellmass gives the mixed composition of mix_composition. If no particle of one model in a
    cell has abundance data, the sum of frac_of_cellmass in the cell is less than 1. The sum of the mixed mass
    fractions in that cell is then also less than 1.
    """
    nsharedids = (
        dfgridcontributions
        .select(pl.col("particleid").cast(pl.Int32))
        .unique()
        .join(dyn_gridcontributions.select(pl.col("particleid").cast(pl.Int32)).unique(), on="particleid", how="semi")
        .height
    )
    print(
        "  gridcontributions.txt: the fraction of a particle in a cell is the mean of its fractions in the particle"
        " contributions of the two models. The weight of each model is its mass in the cell. The composition of a cell"
        " from its particles uses frac_of_cellmass as the weights, thus the mean agrees with the mixed composition."
        f" The two models name the particles by id, thus an id in both models is one particle. {nsharedids} ids are in"
        " both models"
    )
    # remap_gridcontributions takes each pair of a model and a cell as one source cell. The source cells of the
    # dynamical ejecta get ids after the ids of this model, thus each source cell has a different id
    firstcellid = dfcellmasses["inputcellid"].min()
    lastcellid = dfcellmasses["inputcellid"].max()
    assert isinstance(firstcellid, int)
    assert isinstance(lastcellid, int)
    dynidoffset = lastcellid - firstcellid + 1
    dfsourcecontributions = pl.concat([
        dfcontribs.lazy().select(
            pl.col("particleid").cast(pl.Int32),
            (pl.col("cellindex") + idoffset).cast(pl.Int32),
            pl.col("frac_of_cellmass").cast(pl.Float64),
            # particle contributions with no frac_of_cellmass_includemissing column have no missing particles
            pl
            .col(
                "frac_of_cellmass_includemissing"
                if "frac_of_cellmass_includemissing" in dfcontribs.columns
                else "frac_of_cellmass"
            )
            .cast(pl.Float64)
            .alias("frac_of_cellmass_includemissing"),
        )
        for dfcontribs, idoffset in ((dfgridcontributions, 0), (dyn_gridcontributions, dynidoffset))
    ])
    # a source cell with no mass gives no contribution, thus the remap drops each particle of a replaced cell
    dfsourcecells = (
        pl
        .concat([
            dfcellmasses.select(
                inputcellid=(pl.col("inputcellid") + idoffset).cast(pl.Int32),
                out_inputcellid=pl.col("inputcellid").cast(pl.Int32),
                mass_g=pl.col(masscol).cast(pl.Float64),
            )
            for masscol, idoffset in (("mass_g", 0), ("dyn_mass_g", dynidoffset))
        ])
        .with_columns(out_mass_g=pl.col("mass_g").sum().over("out_inputcellid"))
        .filter(pl.col("mass_g") > 0.0)
    )
    return remap_gridcontributions(dfsourcecontributions, dfsourcecells).collect()


def z_reflect(arr: npt.NDArray[np.floating], sign: int = 1) -> npt.NDArray[np.floating]:
    """Flatten an array and add a reflection in z."""
    reflected = np.concatenate([sign * np.flip(arr[:, :], axis=1), arr[:, :]], axis=1)
    assert isinstance(reflected, np.ndarray)
    return reflected


# the files that map_to_artis writes for a consistency check of the interpolation with the dynamical ejecta
DYN_CHECK_FILE_NAMES = ("dyn_abunds.txt", "dyn_model_notrescaled.txt", "dyn_model_rescaled.txt")


def get_nuclide_and_element_massfracs(
    X_cells: npt.NDArray[np.floating], isot_table: npt.NDArray[t.Any], numb_cells: int, reflect_in_z: bool
) -> tuple[dict[str, npt.NDArray[t.Any]], dict[str, npt.NDArray[t.Any]]]:
    """Return the mass fraction columns of the nuclides for model.txt and of the elements for abundances.txt.

    X_cells holds the mass fractions of each nuclide on the grid, and the first index of the grid changes fastest in
    a column. reflect_in_z adds the lower half of a grid that holds one half of a model with equatorial symmetry.
    The element columns start with the cell ids 1 to numb_cells.
    """
    dictabunds: dict[str, npt.NDArray[t.Any]] = {}
    dictelabunds: dict[str, npt.NDArray[t.Any]] = {"inputcellid": np.array(range(1, numb_cells + 1))}
    for tuple_idx, isot_tuple in enumerate(isot_table):
        if reflect_in_z:
            flat_isoabund = np.nan_to_num(z_reflect(X_cells[tuple_idx]).flatten(order="F"), nan=0.0)
        else:
            flat_isoabund = np.nan_to_num((X_cells[tuple_idx]).flatten(order="F"), nan=0.0)
        if np.any(flat_isoabund):
            elem_str = f"X_{get_elsymbol(isot_tuple[1])}"
            isotope_str = f"{elem_str}{isot_tuple[0] + isot_tuple[1]}"
            dictabunds[isotope_str] = flat_isoabund
            dictelabunds[elem_str] = (
                dictelabunds[elem_str] + flat_isoabund if elem_str in dictelabunds else flat_isoabund
            )

    print(f"Number of non-zero nuclides {len(dictabunds)}")
    return dictabunds, dictelabunds


def map_to_spherical_artis_model(
    args: argparse.Namespace,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, t.Any], pl.DataFrame]:
    """Map the tracers to a 2D spherical or a 3D spherical grid.

    The function returns the model, the abundances, the metadata, and the contributions of the particles. The grid
    is uniform in r to vmax, in cos(theta), and in phi. spherical3d gives a grid of r, cos(theta), and phi. The
    tracers have rotational symmetry around the z axis, thus all the cells of one r and one cos(theta) have equal
    values.
    """
    for flag, value in (("--replacedyn", args.replacedyn), ("--perturb3Dmodel", args.perturb3Dmodel)):
        if value:
            exit_with_error(
                f"{flag} reads the cells of a cylindrical grid or a Cartesian grid, and --coordinates is"
                f" {args.coordinates}",
                f"Remove {flag}, or give --coordinates cylindrical2d or cartesian3d",
            )
    gridshape = tuple(args.ncoordgrid)
    model_dim = len(gridshape)
    ngrid_r, ngrid_costheta, ngrid_phi = (*gridshape, 1)[:3]

    vmax_cmps = float(args.vmax_on_c) * CLIGHT
    r_edges_cm, costheta_edges, phi_edges = get_spherical_grid_edges(
        vmax_cmps * t_model_init_s, ngrid_r, ngrid_costheta, ngrid_phi
    )
    print(
        f"Coordinates: spherical{model_dim}d, with n_r x n_costheta{' x n_phi' if model_dim == 3 else ''} ="
        f" {' x '.join(str(count) for count in gridshape)} cells. The radial edges are uniform from 0 to vmax ="
        f" {args.vmax_on_c}c. The polar edges are uniform in cos(theta). theta is the polar angle from the +z axis"
    )
    print(
        "Map method: the kernel sum at the mid-point of each cell, with the same steps and the same normalisation to"
        f" the tracer masses as the {'Cartesian' if model_dim == 3 else 'cylindrical'} grid. The mid-point of a cell"
        " is the mean of its edges in r and in cos(theta)"
    )

    *griddata, eqsymfac, dfgridcontributions = get_grid(
        args.npz,
        args.iso,
        float(args.vmax_on_c),
        model_dim,
        np.array(gridshape),
        args.nodyn,
        args.nohmns,
        args.notorus,
        no_nu_trapping=args.nonutrapping,
        sphericaledges_cm=(r_edges_cm, costheta_edges, phi_edges),
    )
    # the 3D result also holds the binary state, which only --replacedyn reads
    rho_interpol, X_cells, isot_table, q_ergperg, ye_interpol = griddata[:5]
    if eqsymfac == 2:
        print(
            "The tracers are above the plane z = 0, thus the model has equatorial symmetry. The grid holds both halves"
        )

    numb_cells = int(np.prod(gridshape))
    dictabunds, dictelabunds = get_nuclide_and_element_massfracs(X_cells, isot_table, numb_cells, reflect_in_z=False)
    dfmodel = pl.DataFrame({
        "inputcellid": range(1, numb_cells + 1),
        "rho": rho_interpol.flatten(order="F"),
        "q": q_ergperg.flatten(order="F"),
        "Ye": ye_interpol.flatten(order="F"),
        "X_Fegroup": 1.0,
    }).with_columns(list(itertools.starmap(pl.Series, dictabunds.items())))

    modelmeta: dict[str, t.Any] = {
        "coordinates": f"spherical{model_dim}d",
        "dimensions": model_dim,
        "t_model_init_days": t_model_init_s / day_to_s,
        "vmax_cmps": vmax_cmps,
        "vel_r_edges_kmps": (r_edges_cm / t_model_init_s / km_to_cm).tolist(),
        "costheta_edges": costheta_edges.tolist(),
        "firstinputcellid": 0,
    }
    if model_dim == 3:
        modelmeta["phi_edges_radians"] = phi_edges.tolist()
    # format version 2 of model.txt has cell ids from 0, and the other files of the model need the same ids
    dfmodel, dfelabundances, dfgridcontributions = with_cell_ids_from_zero(
        dfmodel, pl.DataFrame(dictelabunds), dfgridcontributions
    )
    assert dfelabundances is not None
    assert dfgridcontributions is not None
    return dfmodel, dfelabundances, modelmeta, dfgridcontributions


def get_dyn_mass_scaling(
    mass_before_msun: float, mass_after_msun: float, mass_scaled_msun: float, scaledcells: str, helptext: str
) -> float:
    """Return the density factor of the scaled cells that gives the model the total mass before the replacement.

    The other cells keep their density. The command stops if the scaled cells hold no mass. It also stops if the other
    cells hold the total mass before the replacement or more, because the factor is then not above 0.
    """
    if not mass_scaled_msun > 0.0:
        exit_with_error(
            f"The {scaledcells} hold no mass. Thus no factor of their density gives the model its mass of"
            f" {mass_before_msun:.4g} Msun before the replacement",
            helptext,
        )
    mass_other_msun = mass_after_msun - mass_scaled_msun
    mass_target_msun = mass_before_msun - mass_other_msun
    # the densities after the replacement are Float32, thus the mass sums of equal densities differ by the rounding
    if not mass_target_msun > 1e-6 * mass_before_msun:
        exit_with_error(
            f"The cells other than the {scaledcells} hold {mass_other_msun:.4g} Msun. The model held"
            f" {mass_before_msun:.4g} Msun before the replacement. Thus no density above 0 of the {scaledcells} gives"
            " that mass",
            f"{helptext}. --nodyn takes the dynamical ejecta out of the mass before the replacement",
        )
    return mass_target_msun / mass_scaled_msun


# function added by Luke and Gerrit
def map_to_artis(
    model_dim: int,
    grid_dims: npt.NDArray[np.integer],
    vmax_on_c: float,
    rho_interpol: npt.NDArray[np.floating],
    X_cells: npt.NDArray[np.floating],
    isot_table: npt.NDArray[t.Any],
    q_ergperg: npt.NDArray[np.floating],
    ye_interpol: npt.NDArray[np.floating],
    eqsymfac: int,
    pos_t_s_grid_rad: npt.NDArray[np.floating] | None = None,
    pos_t_s_grid_z: npt.NDArray[np.floating] | None = None,
    x3d: npt.NDArray[np.floating] | None = None,
    y3d: npt.NDArray[np.floating] | None = None,
    z3d: npt.NDArray[np.floating] | None = None,
    bin_state: npt.NDArray[np.floating] | None = None,
    replacedyn: str | None = None,
    bs_thr: float = REPLACETHR_DEFAULT,
    global_dyn_scale: bool = False,
    local_dyn_scale: npt.NDArray[np.floating] | None = None,
    interpolate: bool = False,
    M_2Ddyn: float | None = None,
    outputfolder: Path = Path(),
    dfgridcontributions: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, t.Any], pl.DataFrame | None]:
    """Assemble the interpolated grid into an ARTIS model.

    The function returns:
    - the model;
    - the abundances;
    - the metadata;
    - the particle contributions.

    If the tracers have equatorial symmetry, the function reflects the upper half space to fill the lower half. The
    interpolation with the dynamical ejecta writes its files for a consistency check to outputfolder. The material of
    the dynamical ejecta also gives the particles of its gridcontributions.txt to a cell. If the dynamical ejecta have
    no gridcontributions.txt and a cell gets their material, the result has no particle contributions.
    """
    dfmodel: pl.DataFrame
    if model_dim == 2:
        ngridrcyl = grid_dims[0]
        ngridz = grid_dims[1]
        numb_cells = ngridrcyl * ngridz

        assert pos_t_s_grid_rad is not None, "Error, pos_t_s_grid_rad is None!"
        assert pos_t_s_grid_z is not None, "Error, pos_t_s_grid_z is None!"

        # reflect the arrays if equatorial symmetry is assumed
        if eqsymfac != 1:
            pos_t_s_grid_rad = z_reflect(pos_t_s_grid_rad)
            pos_t_s_grid_z = z_reflect(pos_t_s_grid_z, sign=-1)
            rho_interpol = z_reflect(rho_interpol)
            q_ergperg = z_reflect(q_ergperg)
            ye_interpol = z_reflect(ye_interpol)

        dfmodel = pl.DataFrame({
            "inputcellid": range(1, numb_cells + 1),
            "pos_rcyl_mid": (pos_t_s_grid_rad).flatten(order="F").tolist(),
            "pos_z_mid": (pos_t_s_grid_z).flatten(order="F").tolist(),
            "rho": (rho_interpol).flatten(order="F").tolist(),
            "q": (q_ergperg).flatten(order="F").tolist(),
            "Ye": (ye_interpol).flatten(order="F").tolist(),
        })

        assert pos_t_s_grid_rad.shape == (ngridrcyl, ngridz)
        assert pos_t_s_grid_z.shape == (ngridrcyl, ngridz)
        assert rho_interpol.shape == (ngridrcyl, ngridz)
        assert q_ergperg.shape == (ngridrcyl, ngridz)
    else:
        assert x3d is not None, "Error, x3d is None!"
        assert y3d is not None, "Error, y3d is None!"
        assert z3d is not None, "Error, z3d is None!"
        numb_cells = grid_dims[0] * grid_dims[1] * grid_dims[2]
        dfmodel = pl.DataFrame({
            "inputcellid": range(1, numb_cells + 1),
            "pos_x_min": (x3d).flatten(order="F").tolist(),
            "pos_y_min": (y3d).flatten(order="F").tolist(),
            "pos_z_min": (z3d).flatten(order="F").tolist(),
            "rho": (rho_interpol).flatten(order="F").tolist(),
            "q": (q_ergperg).flatten(order="F").tolist(),
            "Ye": (ye_interpol).flatten(order="F").tolist(),
        })

        assert x3d.shape == (grid_dims[0], grid_dims[1], grid_dims[2])
        assert y3d.shape == (grid_dims[0], grid_dims[1], grid_dims[2])
        assert z3d.shape == (grid_dims[0], grid_dims[1], grid_dims[2])
        assert rho_interpol.shape == (grid_dims[0], grid_dims[1], grid_dims[2])
        assert q_ergperg.shape == (grid_dims[0], grid_dims[1], grid_dims[2])

    # add mass fraction columns
    dfmodel = dfmodel.with_columns(pl.lit(1.0).alias("X_Fegroup"))

    # only the 2D grid holds one half of an equatorially symmetric model. The 3D grid holds both halves
    dictabunds, dictelabunds = get_nuclide_and_element_massfracs(
        X_cells, isot_table, numb_cells, reflect_in_z=not (eqsymfac == 1 or model_dim == 3)
    )
    dfmodel = dfmodel.with_columns(list(itertools.starmap(pl.Series, dictabunds.items())))

    dfelabundances = pl.DataFrame(dictelabunds)

    if replacedyn:
        # Either replace dynamical ejecta or interpolate between the models

        # Step 1) preparations
        # 1) prepare bin_state variable
        assert bin_state is not None, "Error, bin_state is None!"
        assert x3d is not None, "Error, x3d is None!"
        assert y3d is not None, "Error, y3d is None!"
        assert z3d is not None, "Error, z3d is None!"

        dfmodel = dfmodel.with_columns([pl.Series("bin_state", bin_state.flatten(order="F"))])

        cell_width = max(abs((x3d).flatten(order="F"))) / (grid_dims[0] / 2)
        x_mid = (x3d).flatten(order="F") + cell_width / 2
        y_mid = (y3d).flatten(order="F") + cell_width / 2
        z_mid = (z3d).flatten(order="F") + cell_width / 2

        vel_r_mid_on_c = np.sqrt(x_mid**2 + y_mid**2 + z_mid**2) / (t_model_init_s * CLIGHT)
        dfmodel = dfmodel.with_columns([
            pl.Series("vel_r_mid_on_c", vel_r_mid_on_c),
            pl.lit(cell_width**3).alias("volume"),
        ])
        M_tot_before_replacing = dfmodel.select(pl.col("rho").dot(pl.col("volume"))).item() / msol

        # 2) load dynamical ejecta model
        # load second model as Pandas DF
        lzdyn_model, dyn_modelmeta_in = scan_modeldata(modelpath=Path(replacedyn))
        # the merge below reads the volume and the mid-point velocity. The other derived columns stay out of memory
        dyn_model: pl.DataFrame = (
            add_derived_cols_to_modeldata(lzdyn_model, modelmeta=dyn_modelmeta_in)
            .select(cs.by_name(lzdyn_model.collect_schema().names()) | cs.by_name("volume", "vel_r_mid_on_c"))
            .collect()
        )
        # the merge takes the cell of each id, thus the two grids must have the same cells
        dyngrid = (dyn_modelmeta_in.get("coordinates"), *(dyn_modelmeta_in.get(f"ncoordgrid{axis}") for axis in "xyz"))
        thisgrid = ("cartesian3d", *(int(count) for count in grid_dims))
        dynvmax_cmps = float(dyn_modelmeta_in["vmax_cmps"])
        # the merge takes rho of each cell as it is, and a homologous density changes as t^-3
        dyntmodel_days = float(dyn_modelmeta_in["t_model_init_days"])
        if (
            dyn_model.height != numb_cells
            or dyngrid != thisgrid
            or not math.isclose(dynvmax_cmps, vmax_on_c * CLIGHT, rel_tol=1e-4)
            or not math.isclose(dyntmodel_days, t_model_init_s / day_to_s, rel_tol=1e-4)
        ):
            exit_with_error(
                f"The model of --replacedyn has the grid {dyngrid} with vmax {dynvmax_cmps:.6e} cm/s at"
                f" {dyntmodel_days:g} d, but this model has the grid {thisgrid} with vmax {vmax_on_c * CLIGHT:.6e} cm/s"
                f" at {t_model_init_s / day_to_s:g} d",
                "Give a model of the dynamical ejecta at this time, on the grid of --ncoordgrid",
            )
        # the grid of this model has the cell ids 1 to N, and a model of format version 2 has 0 to N - 1. The joins
        # and the filters below take the cell of an id, thus the ids of the dynamical ejecta must also start at 1
        firstdynid = dyn_model["inputcellid"].min()
        assert isinstance(firstdynid, int)
        dyn_model = dyn_model.with_columns(
            (pl.col("modelgridindex") + 1).cast(dyn_model.schema["inputcellid"]).alias("inputcellid"),
            dfmodel["bin_state"].alias("bin_state"),
        )
        dyn_abunds = scan_initelemabundances(modelpath=Path(replacedyn)).with_columns(
            pl.col("inputcellid") - firstdynid + 1
        )
        # the cell ids of gridcontributions.txt are the ids of model.txt
        dyn_gridcontributions = (
            None
            if dfgridcontributions is None
            else get_gridparticlecontributions_or_none(get_gridcontributions_folder(Path(replacedyn)))
        )
        if dyn_gridcontributions is not None:
            dyn_gridcontributions = dyn_gridcontributions.with_columns(pl.col("cellindex") - firstdynid + 1)
        # scan_modeldata adds tracercount only for a model.txt that holds it
        dyn_model = dyn_model.drop(["tracercount", "modelgridindex"], strict=False)

        # Step 2) Model modification
        if interpolate:
            # interpolate between the models
            print(f"Interpolate with dynamical ejecta using model {replacedyn}...")
            # define resc_factor if required
            resc_factor = 1.0
            if M_2Ddyn is not None:
                mass_dyn = dyn_model.select((pl.col("rho") * pl.col("volume") * pl.col("bin_state")).sum()).item()
                if not mass_dyn > 0.0:
                    exit_with_error(
                        "The model of --replacedyn gives no mass to the cells. Thus no factor of its density gives the"
                        f" {M_2Ddyn:.4g} Msun of --interpolrescale",
                        "Remove --interpolrescale, or give a model of --replacedyn with mass in the cells of the"
                        " dynamical ejecta",
                    )

                resc_factor = M_2Ddyn * msol / mass_dyn
                print(f"Scaling factor to obtain 2D dynamical ejecta mass: {resc_factor}")

            # now interpolate all model quantities
            dfweights = get_model_interpolation_weights(
                dens_3D=dyn_model["rho"] * dfmodel["bin_state"] * resc_factor,
                dens_2D=dfmodel["rho"] * (1 - dfmodel["bin_state"]),
            )
            dfmodel = dfmodel.with_columns([dfweights.get_column(col) for col in dfweights.columns])

            # interpolate q and Ye and threshold small values. A zero is a real value, thus the output keeps q or Ye
            # only if the model of --replacedyn holds it, as in align_composition_columns
            mixedcols = [col for col in ("q", "Ye") if col in dyn_model.columns]
            for col in ("q", "Ye"):
                if col not in mixedcols:
                    print_warning(f"{col} is missing from one model, thus the output holds no {col}")
            dfmodel = dfmodel.drop(col for col in ("q", "Ye") if col not in mixedcols).with_columns(
                dyn_model.get_column(col).alias(f"dyn_{col}") for col in mixedcols
            )
            dfmodel = dfmodel.with_columns(
                (pl.col("beta_3D") * pl.col(f"dyn_{col}") + pl.col("beta_2D") * pl.col(col)).alias(col)
                for col in mixedcols
            ).drop(f"dyn_{col}" for col in mixedcols)
            dfmodel = dfmodel.with_columns(
                pl.when(pl.col(col) < 1e-10).then(0).otherwise(pl.col(col)).alias(col) for col in mixedcols
            )

            # properly empty cells
            dfmodel = dfmodel.with_columns(
                pl.when(pl.col("rho") == 0.0).then(0).otherwise(pl.col(col)).alias(col)
                for col in (*mixedcols, "X_Fegroup")
            )
            # write the "replaced" ejecta to separate model files for a plot and a consistency check
            # 1) 3D dynamical ejecta weighted but not scaled
            dyn_model = dyn_model.join(
                dfmodel.select(["inputcellid", "bin_state"]), on="inputcellid", how="left", maintain_order="left"
            ).with_columns((pl.col("rho") * pl.col("bin_state")).alias("rho"))
            save_initelemabundances(dfelabundances=dyn_abunds, outpath=outputfolder / "dyn_abunds.txt")
            dyn_modelmeta = {
                "dimensions": 3,
                "ncoordgridx": grid_dims[0],
                "ncoordgridy": grid_dims[1],
                "ncoordgridz": grid_dims[2],
                "t_model_init_days": t_model_init_s / day_to_s,
                "vmax_cmps": vmax_on_c * CLIGHT,
            }
            # the files for the consistency check also hold bin_state, which selects the cells of the dynamical ejecta
            dyn_extracols = ("bin_state",)
            save_modeldata(
                dfmodel=dyn_model,
                modelmeta=dyn_modelmeta,
                outpath=outputfolder / "dyn_model_notrescaled.txt",
                extracols=dyn_extracols,
            )
            # 2) 3D dynamical ejecta weighted and scaled
            dyn_model = dyn_model.with_columns([pl.col("rho") * resc_factor])
            save_modeldata(
                dfmodel=dyn_model,
                modelmeta=dyn_modelmeta,
                outpath=outputfolder / "dyn_model_rescaled.txt",
                extracols=dyn_extracols,
            )

            dfmodel, dfabundances = mix_composition(dfmodel, dfelabundances, dyn_model, dyn_abunds.collect())
            dyn_share_of_cellmass = pl.col("beta_3D")
        else:
            # replace above threshold
            print(f"Replace dynamical ejecta above dynamical ejecta fraction threshold using model {replacedyn}...")
            # get cell list from original model which shall be replaced
            id_list = dfmodel.filter(pl.col("bin_state") > bs_thr).select("inputcellid").to_series().to_list()
            dyn_share_of_cellmass = pl.col("inputcellid").is_in(id_list).cast(pl.Float64)

            # do replacement in dfelabundances...
            # obtain dfelabundances from the dyn model first again
            dyn_abunds = dyn_abunds.collect()
            dfelabundances_aligned, dyn_abunds_aligned = align_composition_columns(dfelabundances, dyn_abunds)
            dfelabundances_cast = dfelabundances_aligned.with_columns(
                cs.float().cast(pl.Float64), pl.col("inputcellid").cast(pl.Int32)
            ).filter(~pl.col("inputcellid").is_in(id_list))

            dyn_abunds_cast = dyn_abunds_aligned.with_columns([cs.float().cast(pl.Float64)]).filter(
                pl.col("inputcellid").is_in(id_list)
            )

            dfabundances = pl.concat([dfelabundances_cast, dyn_abunds_cast]).sort("inputcellid")

            # ... and in the model dataframe
            dfmodel_aligned, dyn_model_aligned = align_composition_columns(dfmodel, dyn_model)
            # a cell volume can be more than the largest Float32 value, and the mass sums below read it
            floats_without_volume = cs.float() - cs.by_name("volume")
            dfmodel_cast = dfmodel_aligned.with_columns(
                floats_without_volume.cast(pl.Float32),
                pl.col("volume").cast(pl.Float64),
                pl.col("inputcellid").cast(pl.Int32),
            ).filter(~pl.col("inputcellid").is_in(id_list))
            dyn_model_cast = dyn_model_aligned.with_columns(
                floats_without_volume.cast(pl.Float32), pl.col("volume").cast(pl.Float64)
            ).filter(pl.col("inputcellid").is_in(id_list))
            dfmodel = pl.concat([dfmodel_cast, dyn_model_cast]).sort("inputcellid")

            M_tot_after_replacing = dfmodel.select(pl.col("rho").dot(pl.col("volume"))).item() / msol

            # perform mass scalings
            if global_dyn_scale:
                dyn_DF = dfmodel.filter(pl.col("inputcellid").is_in(id_list))
                M_dyn_prev = (dyn_DF.select((pl.col("rho") * pl.col("volume")).sum()).item()) / msol
                print(f"  Dynamical ejecta mass after replacing: {M_dyn_prev} Msun")

                global_mass_scaling = get_dyn_mass_scaling(
                    M_tot_before_replacing,
                    M_tot_after_replacing,
                    M_dyn_prev,
                    "replaced cells",
                    "Give a lower --replacethr, or a model of --replacedyn with mass in the replaced cells",
                )
                print(f"  Rescale replaced dynamical ejecta globally by {global_mass_scaling}..")

                dfmodel = dfmodel.with_columns([
                    pl
                    .when(pl.col("inputcellid").is_in(id_list))
                    .then(pl.col("rho") * global_mass_scaling)
                    .otherwise(pl.col("rho"))
                    .alias("rho")
                ])

                M_rescaled = (dfmodel.select((pl.col("rho") * cell_width**3).sum()).item()) / msol
                print(f"  New ejecta mass after replacing and rescaling: {M_rescaled} Msun")

            elif local_dyn_scale is not None:
                v_min, v_max = local_dyn_scale

                mask = (pl.col("bin_state") > bs_thr) & (pl.col("vel_r_mid_on_c").is_between(v_min, v_max))
                v_range_id_list = dfmodel.filter(mask).select("inputcellid").to_series().to_list()

                dyn_DF_vrange = dfmodel.filter(pl.col("inputcellid").is_in(v_range_id_list))
                M_dyn_vrange_prev = (dyn_DF_vrange.select((pl.col("rho") * pl.col("volume")).sum()).item()) / msol
                print(f"  Dynamical ejecta mass after replacing: {M_dyn_vrange_prev} Msun")

                local_mass_scaling = get_dyn_mass_scaling(
                    M_tot_before_replacing,
                    M_tot_after_replacing,
                    M_dyn_vrange_prev,
                    f"replaced cells from v = {v_min}c to {v_max}c",
                    "Give --localdynscale a range of velocities that holds more replaced cells",
                )
                print(
                    f"  Rescale replaced dynamical ejecta locally by {local_mass_scaling} from v={v_min} to {v_max}.."
                )

                dfmodel = dfmodel.with_columns([
                    pl
                    .when(pl.col("inputcellid").is_in(v_range_id_list))
                    .then(pl.col("rho") * local_mass_scaling)
                    .otherwise(pl.col("rho"))
                    .alias("rho")
                ])

                M_rescaled = (dfmodel.select((pl.col("rho") * cell_width**3).sum()).item()) / msol
                print(f"  New ejecta mass after replacing and rescaling: {M_rescaled} Msun")
                dfmodel = dfmodel.drop("vel_r_mid_on_c")

        if dfgridcontributions is not None:
            cellmass_g = pl.col("rho").cast(pl.Float64) * pl.col("volume")
            dfcellmasses = dfmodel.select(
                "inputcellid",
                mass_g=(1.0 - dyn_share_of_cellmass) * cellmass_g,
                dyn_mass_g=dyn_share_of_cellmass * cellmass_g,
            )
            ncellswithdynmass = dfcellmasses.select((pl.col("dyn_mass_g") > 0.0).sum()).item()
            if dyn_gridcontributions is not None:
                dfgridcontributions = mix_gridcontributions(dfgridcontributions, dyn_gridcontributions, dfcellmasses)
            elif ncellswithdynmass > 0:
                print_warning(
                    f"{ncellswithdynmass} cells get material of the model of --replacedyn in {replacedyn}. That model"
                    " has no gridcontributions.txt, thus no file gives the particles of its material. The output has"
                    " no gridcontributions.txt"
                )
                dfgridcontributions = None
            else:
                print(
                    "  No cell gets material of the model of --replacedyn, thus gridcontributions.txt keeps the"
                    " particles of this model in each cell that holds its material"
                )
                # a replaced cell where the model of --replacedyn is empty holds no material
                dfgridcontributions = dfgridcontributions.join(
                    dfcellmasses.filter(pl.col("mass_g") > 0.0).select(
                        pl.col("inputcellid").cast(dfgridcontributions.schema["cellindex"]).alias("cellindex")
                    ),
                    on="cellindex",
                    how="semi",
                    maintain_order="left",
                )

        superfluous_cols = ["bin_state", "vel_r_mid_on_c", "volume", "beta_3D", "beta_2D", "modelgridindex"]
        dfmodel = dfmodel.drop(superfluous_cols, strict=False).drop(cs.contains("_dyn"))
        print("Done!")

        dfelabundances = dfabundances

    if model_dim == 2:
        # create modelmeta dictionary
        modelmeta = {
            "dimensions": 2,
            "ncoordgridrcyl": grid_dims[0],
            "ncoordgridz": grid_dims[1],
            "wid_init_rcyl": vmax_on_c * CLIGHT * t_model_init_s / grid_dims[0],
            "wid_init_z": 2 * vmax_on_c * CLIGHT * t_model_init_s / grid_dims[1],
            "t_model_init_days": t_model_init_s / day_to_s,
            "vmax_cmps": vmax_on_c * CLIGHT,
        }
    else:
        # add_derived_cols_to_modeldata reads the cell widths, thus --dimensions 1 after a 3D map needs them
        wid_init_x, wid_init_y, wid_init_z = (2 * vmax_on_c * CLIGHT * t_model_init_s / ncells for ncells in grid_dims)
        modelmeta = {
            "dimensions": 3,
            "ncoordgridx": grid_dims[0],
            "ncoordgridy": grid_dims[1],
            "ncoordgridz": grid_dims[2],
            "wid_init": wid_init_x,
            "wid_init_x": wid_init_x,
            "wid_init_y": wid_init_y,
            "wid_init_z": wid_init_z,
            "t_model_init_days": t_model_init_s / day_to_s,
            "vmax_cmps": vmax_on_c * CLIGHT,
        }

    return dfmodel, dfelabundances, modelmeta, dfgridcontributions


def coarse_grid_blocks(
    values: npt.NDArray[np.float64], red_fact: int, N_cell_r_new: int, N_cell_z_new: int, N_cell_r_old: int
) -> npt.NDArray[np.float64]:
    """Return the flat fine-grid values as an array [new_z, fine_z, new_r, fine_r] of the coarse cells.

    The fine grid varies r fastest. A fine cell outside the first red_fact * N_cell_new cells of an axis
    belongs to no coarse cell.
    """
    grid = values.reshape((-1, N_cell_r_old))[: red_fact * N_cell_z_new, : red_fact * N_cell_r_new]
    return grid.reshape((N_cell_z_new, red_fact, N_cell_r_new, red_fact))


def remap_mass_weighted_quantity(
    dfmodel_in: pl.DataFrame,
    fieldname: str,
    red_fact: int,
    N_cell_r_new: int,
    N_cell_z_new: int,
    N_cell_r_old: int,
    Delta_r: float,
    Delta_z: float,
    masses: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Return fieldname remapped onto the coarser grid, weighting each fine cell by its mass.

    For the mass_g field, the result is the density of the coarse cell. A caller that remaps many
    fields gives the mass blocks, because one call of coarse_grid_blocks copies the full fine grid.
    """
    if masses is None:
        masses = coarse_grid_blocks(dfmodel_in["mass_g"].to_numpy(), red_fact, N_cell_r_new, N_cell_z_new, N_cell_r_old)
    coarse_mass = masses.sum(axis=(1, 3))

    if fieldname == "mass_g":
        r_i = np.arange(N_cell_r_new) * Delta_r
        r_o = r_i + Delta_r
        V_new = np.pi * (r_o**2 - r_i**2) * Delta_z
        return np.asarray((coarse_mass / V_new[np.newaxis, :]).ravel(), dtype=np.float64)

    # a coarse cell of the empty outer corners holds no mass, thus its average is zero, as in downscale3dgrid
    values = coarse_grid_blocks(dfmodel_in[fieldname].to_numpy(), red_fact, N_cell_r_new, N_cell_z_new, N_cell_r_old)
    weightedsum = (values * masses).sum(axis=(1, 3))
    average = np.divide(weightedsum, coarse_mass, out=np.zeros_like(weightedsum), where=coarse_mass > 0.0)
    return np.asarray(average.ravel(), dtype=np.float64)


def merge_neighbour_cells(
    dfmodel: pl.DataFrame,
    modelmeta: dict[str, t.Any],
    red_fact: int,
    ngrid_rcyl: int,
    ngrid_z: int,
    vmax: float,
    dfgridcontributions: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, t.Any], pl.DataFrame | None]:
    """Merge each block of red_fact cells into one cell of a coarser grid.

    red_fact gives the number of cells that one merged cell holds. The particle contributions follow
    the same mapping, thus gridcontributions.txt names the cells of the new grid.
    """
    red_fact_1D = int(np.sqrt(red_fact))
    N_cell_r_old, N_cell_z_old = ngrid_rcyl, ngrid_z
    N_cell_r_new, N_cell_z_new = N_cell_r_old // red_fact_1D, N_cell_z_old // red_fact_1D
    new_numb_cells = N_cell_r_new * N_cell_z_new
    r_max_snap = vmax * CLIGHT * t_model_init_s

    # the merge reads mass_g and the columns of the model file
    dfmodel = (
        add_derived_cols_to_modeldata(dfmodel, modelmeta=modelmeta)
        .select(cs.by_name(dfmodel.columns) | cs.by_name("mass_g"))
        .collect()
    )

    # create new grid
    Delta_r = r_max_snap / N_cell_r_new
    Delta_z = 2 * r_max_snap / N_cell_z_new  # account for positive and negative z-values
    r_mid_grid = np.array([(i + 0.5) * Delta_r for i in range(N_cell_r_new)])
    z_mid_grid = np.array([-r_max_snap + (i + 0.5) * Delta_z for i in range(N_cell_z_new)])

    # one copy of the mass blocks serves each field
    massblocks = coarse_grid_blocks(dfmodel["mass_g"].to_numpy(), red_fact_1D, N_cell_r_new, N_cell_z_new, N_cell_r_old)

    def remap_field(fieldname: str) -> npt.NDArray[np.float64]:
        return remap_mass_weighted_quantity(
            dfmodel, fieldname, red_fact_1D, N_cell_r_new, N_cell_z_new, N_cell_r_old, Delta_r, Delta_z, massblocks
        )

    print("Now remap masses, q and Ye")
    # remap density, integrated energy release and Y_e
    new_rho_arr, new_q_arr, new_ye_arr = (remap_field(fieldname) for fieldname in ("mass_g", "q", "Ye"))
    print("  Done.")

    # new model data frame
    dfmodel_out = pl.DataFrame({
        "inputcellid": range(1, new_numb_cells + 1),
        "pos_rcyl_mid": np.tile(r_mid_grid, N_cell_z_new),
        "pos_z_mid": np.repeat(z_mid_grid, N_cell_r_new),
        "rho": new_rho_arr.tolist(),
        "q": new_q_arr.tolist(),
        "Ye": new_ye_arr.tolist(),
    })

    # now map the abundances
    dictabunds = {}
    dictelabunds = {"inputcellid": np.array(range(1, new_numb_cells + 1))}

    nuclide_columns = [col for col in dfmodel.columns if col.startswith("X_")][1:]

    for nuclide in nuclide_columns:
        new_X_arr = remap_field(nuclide)
        dictabunds[nuclide] = new_X_arr
        # the element columns have the names of get_nuclide_and_element_massfracs, also for an element above Z = 100
        elcol = f"X_{get_elsymbol(get_atomic_number(nuclide))}"
        dictelabunds[elcol] = dictelabunds[elcol] + new_X_arr if elcol in dictelabunds else new_X_arr

    if "X_Fegroup" not in dfmodel_out.columns:
        dfmodel_out = dfmodel_out.with_columns(pl.lit(1.0).alias("X_Fegroup"))

    dfmodel_out = dfmodel_out.with_columns(**dictabunds)
    dfelabundances = pl.DataFrame(dictelabunds).fill_null(0.0)

    modelmeta_out = modelmeta | {
        "dimensions": 2,
        "ncoordgridrcyl": N_cell_r_new,
        "ncoordgridz": N_cell_z_new,
        "wid_init_rcyl": vmax * CLIGHT * t_model_init_s / N_cell_r_new,
        "wid_init_z": 2 * vmax * CLIGHT * t_model_init_s / N_cell_z_new,
        "t_model_init_days": t_model_init_s / day_to_s,
        "vmax_cmps": vmax * CLIGHT,
    }
    # the contributions name the cells of the fine grid, thus they follow the same mapping. A fine
    # cell outside the first red_fact * N_cell_new cells of an axis belongs to no coarse cell
    dfgridcontributions_out = None
    if dfgridcontributions is not None:
        index_old = np.arange(N_cell_r_old * N_cell_z_old)
        ir_old = index_old % N_cell_r_old
        iz_old = index_old // N_cell_r_old
        in_coarse_grid = (ir_old < red_fact_1D * N_cell_r_new) & (iz_old < red_fact_1D * N_cell_z_new)
        dfcellmap = (
            pl
            .DataFrame({
                "inputcellid": (index_old + 1).astype(np.int32),
                "out_inputcellid": np.where(
                    in_coarse_grid, (iz_old // red_fact_1D) * N_cell_r_new + (ir_old // red_fact_1D) + 1, 0
                ).astype(np.int32),
                "mass_g": dfmodel["mass_g"].to_numpy(),
            })
            .filter(pl.col("out_inputcellid") > 0)
            .with_columns(out_mass_g=pl.col("mass_g").sum().over("out_inputcellid"))
        )
        dfgridcontributions_out = remap_gridcontributions(dfgridcontributions, dfcellmap).collect()

    print(f"Remapped model to {N_cell_r_new}x{N_cell_z_new} grid.")
    return dfmodel_out, dfelabundances, modelmeta_out, dfgridcontributions_out


def get_perturbation_parameters(pert_model: Sequence[float | str]) -> tuple[float, float | None]:
    """Return the amplitude and the half period [c] of a density perturbation, or stop with an error.

    The random mode has no period, thus its half period is None.
    """
    mode, *parameters = pert_model
    values = [float_or_str(str(parameter)) for parameter in parameters]
    numbers = [value for value in values if isinstance(value, float)]
    parametercount = {"sinusoidal": 2, "random": 1}.get(str(mode))
    if not len(parameters) == len(numbers) == parametercount:
        # the quotes show a value that holds a space, e.g. the mode and its numbers in one command-line argument
        msg = f"--perturb3Dmodel cannot read {shlex.join(map(str, pert_model))}"
        raise add_help_note(
            ValueError(msg), "Give sinusoidal A d, or random A, e.g. --perturb3Dmodel sinusoidal 0.3 0.1"
        )
    amplitude, halfperiod_on_c = numbers[0], (numbers[1] if mode == "sinusoidal" else None)
    if not abs(amplitude) <= 1.0:
        msg = (
            f"The amplitude A of --perturb3Dmodel is {amplitude:g}, and an amplitude outside -1 to 1 can give negative"
            " densities"
        )
        raise add_help_note(ValueError(msg), "Give an amplitude from -1 to 1")
    if halfperiod_on_c is not None and (halfperiod_on_c == 0.0 or not math.isfinite(halfperiod_on_c)):
        msg = f"The half period d of --perturb3Dmodel is {halfperiod_on_c:g} c. It must be a finite number other than 0"
        raise add_help_note(ValueError(msg), "Give the half period in units of c, e.g. 0.1")
    return amplitude, halfperiod_on_c


def apply_density_perturbations(
    df_model: pl.DataFrame, vmax: float, pert_model: tuple[float | str, ...]
) -> pl.DataFrame:
    """Return the model with its densities multiplied by the perturbation pattern named in pert_model."""
    n_cells = len(df_model)
    # infer cubic grid size from number of cells; this function assumes an N_x x N_x x N_x grid
    N_x = round(n_cells ** (1 / 3))
    assert N_x > 0, "Empty grid, fatal!"
    assert N_x**3 == n_cells, f"got {n_cells} cells, which is not a perfect cube"
    # current perturbation pattern assumes an even number of cells per dimension
    assert N_x % 2 == 0, "apply_density_perturbations requires an even N_x for the current perturbation pattern"
    amplitude, halfperiod_on_c = get_perturbation_parameters(pert_model)
    Delta_v = 2 * vmax / N_x
    if halfperiod_on_c is not None:
        # apply sinusoidal density perturbations
        x = np.linspace(-vmax + Delta_v / 2, vmax - Delta_v / 2, N_x)
        y = np.linspace(-vmax + Delta_v / 2, vmax - Delta_v / 2, N_x)
        z = np.linspace(-vmax + Delta_v / 2, vmax - Delta_v / 2, N_x)
        # the flattened meshgrid varies the last axis fastest, as the cell index of ARTIS varies x fastest
        x_mesh, y_mesh, z_mesh = np.meshgrid(x, y, z)
        X = z_mesh.flatten()
        Y = x_mesh.flatten()
        Zcoord = y_mesh.flatten()
        Z = np.tile(np.concatenate([np.ones(N_x**2, dtype=int), np.zeros(N_x**2, dtype=int)]), int(N_x / 2))

        # Radius
        r = np.sqrt(X**2 + Y**2 + Zcoord**2)

        # Perturbation function, with a phase factor for z-coordinate (to avoid "sausages")
        pert_array = 1 + amplitude * np.sin(np.pi * X / halfperiod_on_c) * np.sin(np.pi * Y / halfperiod_on_c) * (
            -1
        ) ** (Z)

        # a cell outside the sphere of radius vmax keeps its density. The coordinates are in units of c
        pert_array[r > vmax] = 1

    else:
        # apply a random perturbation to every 2D x-y slice. The default applies it to each cell,
        # thus this mode takes no d parameter, which the sinusoidal mode does take
        rng = np.random.default_rng()
        epsilon = rng.uniform(-abs(amplitude), abs(amplitude), size=n_cells)
        pert_array = 1 + epsilon

        # Equal cell volumes make the density sum proportional to the mass of each slice.
        rho_slices = df_model["rho"].to_numpy().reshape((N_x, N_x**2))
        pert_slices = pert_array.reshape((N_x, N_x**2))
        initial_mass = rho_slices.sum(axis=1)
        perturbed_mass = (rho_slices * pert_slices).sum(axis=1)
        scale_factors = np.divide(initial_mass, perturbed_mass, out=np.ones(N_x), where=perturbed_mass != 0.0)
        pert_slices *= scale_factors[:, np.newaxis]

    return df_model.with_columns((pl.col("rho") * pl.Series(pert_array)).alias("rho"))


def float_or_str(x: str) -> float | str:
    """Return the argument parsed as a float, or unchanged if it is not numeric."""
    try:
        return float(x)
    except ValueError:
        return x


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_output(parser, kind="folder", default=None, helptext="The folder for the output ARTIS model files")
    addarg_force(parser)

    parser.add_argument("-npz", required=True, type=Path, help="The path to the model npz file")

    parser.add_argument(
        "-iso",
        default=None,
        type=Path,
        help=("The path to the nuclide information npy file. The default is [npz_path]/iso_table.npy"),
    )

    parser.add_argument(
        "-vmax_on_c",
        type=float,
        default=0.5,
        help="Maximum one-direction velocity in units of c the ARTIS model shall have",
    )

    parser.add_argument(
        "--coordinates",
        default="cylindrical2d",
        choices=list(NCOORDGRID_DEFAULTS),
        help="The coordinates of the grid, with the names of model.txt. spherical2d gives cells in the radius r and in"
        " cos(theta) of the polar angle theta from the +z axis. spherical3d also gives cells in the azimuthal angle"
        " phi. A spherical grid is uniform in r to vmax, in cos(theta), and in phi. The map of a spherical grid uses"
        " the deposit method of the cylindrical grid (2D) or of the Cartesian grid (3D)",
    )
    addarg_ncoordgrid(parser, list(NCOORDGRID_DEFAULTS))

    parser.add_argument("--nonutrapping", action="store_true", help="Exclude neutrino energy from the snapshot energy")

    parser.add_argument("--nodyn", action="store_true", help="Exclude dynamical ejecta from the model")

    parser.add_argument("--nohmns", action="store_true", help="Exclude neutrino wind ejecta from the model")

    parser.add_argument("--notorus", action="store_true", help="Exclude torus ejecta from the model")

    parser.add_argument(
        "--interpolate",
        action="store_true",
        help="Interpolate between ejecta types instead of replacing full ejecta by dynamical",
    )

    parser.add_argument(
        "-interpolrescale",
        type=float,
        default=None,
        help=(
            "Scale so that dynamical ejecta mass matches 2D dynamical ejecta again."
            " Float is the 2D dynamical ejecta mass"
        ),
    )

    parser.add_argument(
        "-replacethr",
        type=float,
        default=None,
        help="Threshold in the binary state variable for replacing dynamical ejecta with the 3D model"
        f" (default: {REPLACETHR_DEFAULT})",
    )

    parser.add_argument(
        "--globaldynscale",
        action="store_true",
        help=(
            "Scale the mass of all (!) dynamical ejecta such that the resulting total ejecta mass"
            " matches the value specified"
        ),
    )

    parser.add_argument(
        "-localdynscale",
        type=float,
        nargs=2,
        default=None,
        help=(
            "Scale the mass of those dynamical ejecta within velocities (in units of c) v_min and v_max"
            " which replaced previous 2D data such that the resulting total ejecta mass matches the value specified"
        ),
    )

    parser.add_argument(
        "-mergecells",
        type=int,
        default=None,
        help="Merge specified number of cells in postprocessing to keep precision in the mass fractions",
    )

    parser.add_argument(
        "-dimensions", "-d", default=None, type=int, choices=[0, 1], help="Reduce 2D model to 1D or 0D (one-zone)"
    )

    parser.add_argument(
        "-replacedyn",
        default=None,
        type=str,
        help="The path to the dynamical ejecta model which shall be used for replacing",
    )

    parser.add_argument(
        "-perturb3Dmodel",
        type=float_or_str,
        nargs="+",
        help=(
            "Apply density perturbations to the 3D model. Give the mode and its parameters as separate values:"
            " sinusoidal A d, or random A. For sinusoidal, A is the relative amplitude, and the period is 2d, with d"
            " in units of c. For random, the command multiplies the density of each cell by a random factor from 1 - A"
            " to 1 + A. It then scales each x-y slice to keep the mass of the slice, thus a density can change by more"
            " than A. A must be from -1 to 1"
        ),
    )


def writes_format_version_2(args: argparse.Namespace) -> bool:
    """Return True if the command writes a model.txt of format version 2, as for a spherical model with 2 or 3 axes."""
    return args.coordinates.startswith("spherical") and (args.dimensions is None or args.dimensions >= 2)


def get_output_file_names(args: argparse.Namespace) -> tuple[str, ...]:
    """Return the names of the files that the command writes to the -o folder.

    With --replacedyn and --interpolate, map_to_artis of a 3D model also writes the files of a consistency check.
    A spherical model with 2 or 3 dimensions has format version 2, and save_modeldata deletes a Ye.txt and an
    opacity.txt beside such a model. -dimensions 0 or 1 gives a model of format version 1, and the command does not
    change these two files beside such a model.
    """
    if args.coordinates.startswith("spherical"):
        return (*MODEL_FILE_NAMES, *CELL_ID_FILE_NAMES) if writes_format_version_2(args) else MODEL_FILE_NAMES
    writesdynfiles = args.coordinates == "cartesian3d" and args.replacedyn and args.interpolate
    return (*MODEL_FILE_NAMES, *DYN_CHECK_FILE_NAMES) if writesdynfiles else MODEL_FILE_NAMES


def resolve_grid_arguments(args: argparse.Namespace) -> None:
    """Set args.ncoordgrid to the cell counts of --coordinates, and stop at counts that do not agree.

    A Cartesian model that stays 3D needs equal counts, because the model writer needs a cubic grid.
    """
    args.ncoordgrid = get_ncoordgrid(args.coordinates, args.ncoordgrid)
    if args.coordinates == "cartesian3d" and args.dimensions is None and len(set(args.ncoordgrid)) > 1:
        msg = (
            "A 3D model needs the same number of cells on each axis, but --ncoordgrid gives"
            f" {' '.join(str(count) for count in args.ncoordgrid)}"
        )
        raise ValueError(msg)


def stop_at_unusable_options(args: argparse.Namespace) -> None:
    """Stop for an option that the other options make inactive, and for a value that gives no useful model.

    Such an option gives a model that is different from the requested model. map_to_artis applies the options of
    --replacedyn to a cartesian3d grid only. It reads --replacethr, --globaldynscale, and --localdynscale only if it
    replaces the cells, and it reads --interpolrescale only with --interpolate. merge_neighbour_cells merges the cells
    of a cylindrical2d grid only.
    """
    replacesdynamicalejecta = args.coordinates == "cartesian3d" and bool(args.replacedyn)
    replacesnotinterpolates = "--replacedyn and --coordinates cartesian3d, without --interpolate"
    for flag, isgiven, hasaneffect, requirement in (
        ("--interpolate", args.interpolate, replacesdynamicalejecta, "--replacedyn and --coordinates cartesian3d"),
        (
            "--interpolrescale",
            args.interpolrescale is not None,
            replacesdynamicalejecta and args.interpolate,
            "--replacedyn, --interpolate, and --coordinates cartesian3d",
        ),
        (
            "--replacethr",
            args.replacethr is not None,
            replacesdynamicalejecta and not args.interpolate,
            replacesnotinterpolates,
        ),
        (
            "--globaldynscale",
            args.globaldynscale,
            replacesdynamicalejecta and not args.interpolate,
            replacesnotinterpolates,
        ),
        (
            "--localdynscale",
            args.localdynscale is not None,
            replacesdynamicalejecta and not args.interpolate and not args.globaldynscale,
            f"{replacesnotinterpolates} and without --globaldynscale",
        ),
        (
            "--mergecells",
            args.mergecells is not None,
            args.coordinates == "cylindrical2d",
            "--coordinates cylindrical2d",
        ),
    ):
        if isgiven and not hasaneffect:
            exit_with_error(f"{flag} has an effect only with {requirement}", f"Remove {flag}, or change the options")
    # the map of the tracers takes a long time, thus the checks come before it. Only a cartesian3d grid gets the
    # perturbation, and the pattern needs a cubic grid. -dimensions turns off the check of the counts above
    if args.perturb3Dmodel and args.coordinates == "cartesian3d":
        get_perturbation_parameters(args.perturb3Dmodel)
        if len(set(args.ncoordgrid)) > 1:
            exit_with_error(
                "--perturb3Dmodel needs the same number of cells on each axis, but --ncoordgrid gives"
                f" {' '.join(str(count) for count in args.ncoordgrid)}",
                "Give one value to --ncoordgrid, or remove --perturb3Dmodel",
            )
    # an argparse type does not examine the number of a Python keyword, and a mass of 0 removes the dynamical ejecta
    if args.interpolrescale is not None and not 0.0 < args.interpolrescale < math.inf:
        exit_with_error(
            f"--interpolrescale needs a finite mass above 0 Msun, and not {args.interpolrescale}",
            "Give the mass of the 2D dynamical ejecta in Msun",
        )


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Prepare data for an ARTIS kilonova calculation from end-to-end hydro models."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)
    resolve_grid_arguments(args)
    stop_at_unusable_options(args)
    for line in get_cell_width_lines(args.coordinates, args.ncoordgrid, float(args.vmax_on_c), "c"):
        print(line)

    if args.iso is None:
        args.iso = Path(args.npz).parent / "iso_table.npy"

    if args.outputfile is None:
        modelname = Path(args.npz).name.replace(".npz", "")
        if args.dimensions is not None and args.dimensions < 2:
            modelname += f"_{args.dimensions}d"
        elif args.coordinates.endswith("3d"):
            modelname += "_3d"
        else:
            modelname += "_2d"
        if args.coordinates.startswith("spherical"):
            modelname += "_spherical"
        args.outputfile = Path(args.npz).parent / "artis_inputmodels" / modelname
        print(args.outputfile)
    confirm_overwrite([args.outputfile], get_output_file_names(args), force=args.force)
    if not writes_format_version_2(args):
        # the model.txt of version 1 holds the electron fractions, and sn3d would take a Ye.txt of an earlier model
        require_no_ye_file_of_earlier_model(Path(args.outputfile), args.npz)
    Path(args.outputfile).mkdir(parents=True, exist_ok=True)

    # model_dim = 1 not covered in this script
    model_dim = 3 if args.coordinates.endswith("3d") else 2

    if args.coordinates.startswith("spherical"):
        dfmodel, dfelabundances, modelmeta, dfgridcontributions = map_to_spherical_artis_model(args)
    elif model_dim == 2:
        if args.perturb3Dmodel:
            print_warning("Density perturbations only work on 3D models. Skip.")
        if args.replacedyn:
            print_warning(
                "--replacedyn only works on 3D models, thus the dynamical ejecta stay. Give --coordinates cartesian3d."
            )
        ngrid_rcyl, ngrid_z = args.ncoordgrid
        (
            pos_t_s_grid_rad,
            pos_t_s_grid_z,
            rho_interpol,
            X_cells,
            isot_table,
            q_ergperg,
            ye,
            eqsymfac,
            dfgridcontributions,
        ) = get_grid(
            args.npz,
            args.iso,
            float(args.vmax_on_c),
            model_dim,
            np.array([ngrid_rcyl, ngrid_z]),
            args.nodyn,
            args.nohmns,
            args.notorus,
            no_nu_trapping=args.nonutrapping,
        )

        dfmodel, dfelabundances, modelmeta, dfgridcontributions = map_to_artis(
            model_dim,
            np.array([ngrid_rcyl, ngrid_z]),
            float(args.vmax_on_c),
            rho_interpol,
            X_cells,
            isot_table,
            q_ergperg,
            ye,
            eqsymfac,
            pos_t_s_grid_rad=pos_t_s_grid_rad,
            pos_t_s_grid_z=pos_t_s_grid_z,
            dfgridcontributions=dfgridcontributions,
        )

        if args.mergecells is not None:
            # bunch of checks to assure proper cell merging
            assert isinstance(args.mergecells, int), "Number of cells to merge is not an integer!"
            # check if the number is a square number
            assert np.sqrt(args.mergecells).is_integer(), "Number of cells to merge is not a square number!"
            # check if the current number of cells is a multiple of the cells to merge
            assert (ngrid_z / np.sqrt(args.mergecells)).is_integer(), (
                "Number of merged cells in z direction is no integer!"
            )
            assert (ngrid_rcyl / np.sqrt(args.mergecells)).is_integer(), (
                "Number of merged cells in r direction is no integer!"
            )
            dfmodel, dfelabundances, modelmeta, dfgridcontributions = merge_neighbour_cells(
                dfmodel=dfmodel,
                modelmeta=modelmeta,
                red_fact=args.mergecells,
                ngrid_rcyl=ngrid_rcyl,
                ngrid_z=ngrid_z,
                vmax=args.vmax_on_c,
                dfgridcontributions=dfgridcontributions,
            )
    elif model_dim == 3:
        x3d, y3d, z3d, rhoint, xint, iso, q_ergperg, yeinterpol, bsinterpol, eqsymfac, dfgridcontributions = get_grid(
            args.npz,
            args.iso,
            float(args.vmax_on_c),
            model_dim,
            np.array(args.ncoordgrid),
            args.nodyn,
            args.nohmns,
            args.notorus,
            no_nu_trapping=args.nonutrapping,
        )

        dfmodel, dfelabundances, modelmeta, dfgridcontributions = map_to_artis(
            model_dim,
            np.array(args.ncoordgrid),
            float(args.vmax_on_c),
            rhoint,
            xint,
            iso,
            q_ergperg,
            yeinterpol,
            eqsymfac,
            x3d=x3d,
            y3d=y3d,
            z3d=z3d,
            bin_state=bsinterpol,
            bs_thr=REPLACETHR_DEFAULT if args.replacethr is None else float(args.replacethr),
            replacedyn=args.replacedyn,
            global_dyn_scale=args.globaldynscale,
            local_dyn_scale=args.localdynscale,
            interpolate=args.interpolate,
            M_2Ddyn=args.interpolrescale,
            outputfolder=Path(args.outputfile),
            dfgridcontributions=dfgridcontributions,
        )

        if args.perturb3Dmodel:
            if args.replacedyn:
                print_warning(
                    "Apply a perturbation only to an axisymmetric 3D model,"
                    " or the global isotopic mass fractions change."
                )
            dfmodel = apply_density_perturbations(dfmodel, float(args.vmax_on_c), tuple(args.perturb3Dmodel))

    # add dimension reduce if 1D or 1-zone model wanted
    if args.dimensions is not None and args.dimensions < 2:
        dfmodel, dfelabundances, dfgridcontributions, modelmeta = dimension_reduce_model(
            dfmodel=dfmodel,
            outputdimensions=args.dimensions,
            dfelabundances=dfelabundances,
            modelmeta=modelmeta,
            dfgridcontributions=dfgridcontributions,
        )

    # a version 1 model also gets abundances.txt, and a version 2 model gets otherstable columns in model.txt
    # the overwrite prompt names the Ye.txt and the opacity.txt of an earlier model in the output folder
    save_modeldata(
        dfmodel=dfmodel,
        modelmeta=modelmeta,
        outpath=args.outputfile,
        dfelabundances=dfelabundances,
        deletecellidfiles=True,
    )
    if dfgridcontributions is not None:
        save_gridparticlecontributions(dfgridcontributions, args.outputfile)
    else:
        delete_gridparticlecontributions(Path(args.outputfile))
