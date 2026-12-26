"""Summarise the mass, velocity structure, and abundances of an ARTIS input model."""

import argparse
import math
import os
import string
import typing as t
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import polars.selectors as cs

from artistools.atomic import get_atomic_number
from artistools.atomic import get_z_a_nucname
from artistools.constants import amu_g
from artistools.constants import C_cm_per_s
from artistools.constants import day_to_s
from artistools.constants import km_to_cm
from artistools.constants import Msun_to_g
from artistools.inputmodel.core import add_derived_cols_to_modeldata
from artistools.inputmodel.core import scan_modeldata
from artistools.misc import addarg_modelgridindex
from artistools.misc import addarg_modelpath
from artistools.misc import get_artis_option
from artistools.misc import get_grid_mapping
from artistools.misc import get_model_coordinates
from artistools.misc import get_single_modelgridindex
from artistools.misc import normalize_path_list
from artistools.misc import parse_cli_args
from artistools.misc import print_heading
from artistools.misc import print_product
from artistools.misc import print_warning
from artistools.misc import SPHERICAL_EDGE_COORDINATES


def calculate_model_electron_frac(dfmodel: pl.LazyFrame) -> float | None:
    """Calculate the electron fraction of the model from the isotopic composition, or None with no nuclide mass.

    The sum leaves out the free neutrons (X_n1), because ARTIS does not decay them and keeps no abundance of them.
    """
    exprs_protons = []
    exprs_nucleons = []
    for column in dfmodel.select(cs.matches("X_[A-z]+[0-9]")).collect_schema().names():
        atomic_number, mass_number = get_z_a_nucname(column)
        if atomic_number == 0:
            continue
        exprs_protons.append(atomic_number / (mass_number * amu_g) * pl.col(column) * pl.col("mass_g"))
        exprs_nucleons.append(1 / amu_g * pl.col(column) * pl.col("mass_g"))

    if not exprs_nucleons:
        return None

    globalelectronfrac = (
        dfmodel
        .with_columns(protons=pl.sum_horizontal(exprs_protons), nucleons=pl.sum_horizontal(exprs_nucleons))
        .select((pl.col("protons").sum() / pl.col("nucleons").sum()).fill_nan(None))
        .collect()
        .item()
    )

    if globalelectronfrac is None:
        return None
    assert 0.0 <= globalelectronfrac <= 1.0
    assert isinstance(globalelectronfrac, float)
    return globalelectronfrac


def describe_model(modelpath: Path | str, args: argparse.Namespace) -> None:
    """Describe the ARTIS input model, such as the mass, velocity structure, and abundances."""
    print_heading(str(modelpath))
    dfmodel, modelmeta = scan_modeldata(modelpath, get_elemabundances=not args.noabund, printwarningsonly=False)

    # the collect below puts the dataframe in memory. Thus the select keeps only the derived columns that the steps read
    dfmodel = add_derived_cols_to_modeldata(dfmodel, modelmeta=modelmeta).select(
        cs.by_name(dfmodel.collect_schema().names()) | cs.by_name("rho", "mass_g", "vel_r_mid", "kinetic_en_erg")
    )
    # the element columns of a version 2 model already hold the mass of the otherstable columns
    dfmodel = dfmodel.filter(pl.col("rho") > 0.0).drop(cs.ends_with("_otherstable"))

    if args.noabund:
        dfmodel = dfmodel.drop(cs.starts_with("X_"), strict=False)

    elif not args.isotopes:
        dfmodel = dfmodel.drop(cs.matches("X_[A-z]+[0-9]"), strict=False)

    dfmodel = dfmodel.collect().lazy()

    t_model_init_days, vmax = modelmeta["t_model_init_days"], modelmeta["vmax_cmps"]

    t_model_init_seconds = t_model_init_days * day_to_s
    print_product(args, f"Model is defined at {t_model_init_days} days ({t_model_init_seconds:.4f} seconds)")

    coordinates = get_model_coordinates(modelmeta)
    # only a cylindrical grid and a Cartesian grid have cells outside the radial velocity vmax
    hascorners = coordinates in {"cylindrical2d", "cartesian3d"}
    if coordinates == "spherical1d":
        print_product(
            args,
            f"Model contains {modelmeta['npts_model']} 1D spherical shells with vmax = {vmax / km_to_cm} km/s"
            f" ({vmax / C_cm_per_s:.2f} * c)",
        )
    elif coordinates in SPHERICAL_EDGE_COORDINATES:
        nonemptycells = dfmodel.select(pl.len()).collect().item()
        gridshape = " x ".join(
            f"{modelmeta[f'ncoordgrid{axis}']} ({axis})"
            for axis in ("r", "costheta", "phi")
            if f"ncoordgrid{axis}" in modelmeta
        )
        print_product(
            args,
            f"Model contains {modelmeta['npts_model']} cells ({nonemptycells} nonempty) on a {coordinates} grid of"
            f" {gridshape} cells, with vmax = {vmax} cm/s ({vmax / C_cm_per_s:.2f} * c) as the outer radial velocity",
        )
    else:
        nonemptycells = dfmodel.select(pl.len()).collect().item()
        print_product(
            args,
            f"Model contains {modelmeta['npts_model']} grid cells ({nonemptycells} nonempty) with "
            f"vmax = {vmax} cm/s ({vmax / C_cm_per_s:.2f} * c)",
        )
        vmax_corner_3d = vmax * math.sqrt(3)
        print_product(args, f"  3D corner vmax: {vmax_corner_3d:.2e} cm/s ({vmax_corner_3d / C_cm_per_s:.2f} * c)")
        if modelmeta["dimensions"] == 2:
            vmax_corner_2d = vmax * math.sqrt(2)
            print_product(args, f"  2D corner vmax: {vmax_corner_2d:.2e} cm/s ({vmax_corner_2d / C_cm_per_s:.2f} * c)")

    minrho, maxrho = dfmodel.select(minrho=pl.col("rho").min(), maxrho=pl.col("rho").max()).collect().row(0)
    if minrho is None:
        print_product(args, "  The model has no cell with density")
        return
    for minmaxlabel, rho in (("min", minrho), ("max", maxrho)):
        cellcount = dfmodel.filter(pl.col("rho") == rho).select(pl.len()).collect().item()
        print_product(args, f"  {minmaxlabel} density: {rho:.2e} g/cm³. Cells with this density: {cellcount}")

    mgi = get_single_modelgridindex(args.modelgridindex)
    # a negative cell number selects no cell, as -cell -1 did before
    if mgi is not None and mgi >= 0:
        npts_model = modelmeta["npts_model"]
        if mgi >= npts_model:
            msg = f"The model has the cells 0 to {npts_model - 1}, thus --modelgridindex {mgi} names no cell"
            raise ValueError(msg)
        print_product(args, f"Selected single cell mgi {mgi}:")
        # the ids of model.txt can start at 0 or 1, and modelgridindex starts at 0 for both
        dfmodel = dfmodel.filter(pl.col("modelgridindex") == mgi)
        if dfmodel.select(pl.len()).collect().item() == 0:
            # the masses below divide by the mass of the selected cells
            print_product(args, f"  cell {mgi} is empty (rho = 0), thus it has no mass to describe")
            return

        print_product(args, dfmodel.collect())

    try:
        assoc_cells, _, direct_model_propgrid_map = get_grid_mapping(modelpath)
        print_product(args, f"  {len(assoc_cells)} model cells have associated prop cells")
    except FileNotFoundError:
        # ARTIS maps a 3D model directly to the propagation grid. ARTIS can map a 1D or 2D model to a 3D grid,
        # and only grid.out gives the type of the grid
        assoc_cells, direct_model_propgrid_map = None, coordinates == "cartesian3d"
        if not direct_model_propgrid_map:
            print_warning(
                f"{Path(modelpath, 'grid.out')} does not exist. Thus artistools cannot get the map of the model cells"
                " to the propagation grid or the mapped mass. Copy grid.out of the run into the model folder"
            )

    if "Ye" in dfmodel.collect_schema().names():
        electronfrac = dfmodel.select(pl.col("Ye").dot(pl.col("mass_g")) / pl.col("mass_g").sum()).collect().item()
        assert electronfrac is not None
        print_product(args, f"  {'electron frac Ye':19s} {electronfrac:.3f}")
        # the snapshot Ye is correct only for a model that gives all the nuclides, i.e. not for a Type Ia model
        if args.isotopes and (calcelectronfrac := calculate_model_electron_frac(dfmodel)) is not None:
            print_product(
                args,
                f"  {'snapshot Ye':19s} {calcelectronfrac:.3f} (protons / nucleons of the nuclides, without the"
                " free neutrons)",
            )

    if "q" in dfmodel.collect_schema().names():
        initial_energy = dfmodel.select(pl.col("q").dot(pl.col("mass_g"))).collect().item()
        assert initial_energy is not None
        print_product(args, f"  {'initial energy':19s} {initial_energy:.3e} erg")
    else:
        initial_energy = 0.0

    ejecta_ke_erg: float | int = dfmodel.select("kinetic_en_erg").sum().collect().item()

    print_product(args, f"  {'kinetic energy':19s} {ejecta_ke_erg:.2e} erg")

    mass_g_rho = dfmodel.select(pl.col("mass_g").sum()).collect().item()

    # velocity derived from ejecta kinetic energy to match Barnes et al. (2016) Section 2.1
    ejecta_v = np.sqrt(2 * ejecta_ke_erg / mass_g_rho)
    print_product(args, f"  {'v_ej=√(2KE/m)':19s} {ejecta_v / C_cm_per_s:.2f}c")

    mass_msun_rho = mass_g_rho / Msun_to_g

    if direct_model_propgrid_map:
        print_product(args, "  The map of the model cells to the propagation grid is direct")
    elif assoc_cells is not None:
        print_mapped_masses(args, modelpath, dfmodel, assoc_cells, modelmeta, vmax, initial_energy, mass_msun_rho)

    print_product(args, f"  {'M_tot_rho':19s} {mass_msun_rho:7.5f} MSun (density * volume)")

    if hascorners:
        corner_mass = (
            dfmodel
            .select(["vel_r_mid", "mass_g"])
            .filter(pl.col("vel_r_mid") > vmax)
            .select(pl.col("mass_g").sum())
            .collect()
            .item()
        ) / Msun_to_g
        print_product(
            args,
            f"  {'M_corners':19s} {corner_mass:7.5f} MSun ("
            f" {100 * corner_mass / mass_msun_rho:.2f}% of M_tot in cells with v_r_mid > vmax)",
        )

    if not args.noabund:
        print_species_masses(dfmodel, args, mass_msun_rho)


def print_mapped_masses(
    args: argparse.Namespace,
    modelpath: Path | str,
    dfmodel: pl.LazyFrame,
    assoc_cells: dict[int, list[int]],
    modelmeta: dict[str, t.Any],
    vmax: float,
    initial_energy: float,
    mass_msun_rho: float,
) -> None:
    """Print the mass and the initial energy of the model after ARTIS maps it to the cubic propagation grid.

    ARTIS writes only the non-empty cells to grid.out, thus the size of the grid comes from artisoptions.h.
    """
    ncoordgridx_text = get_artis_option(modelpath, "CUBOID_NCOORDGRID_X")
    if ncoordgridx_text is None:
        print_warning(
            f"No artisoptions.h in {modelpath} gives CUBOID_NCOORDGRID_X. Thus artistools cannot get the size of the"
            " propagation grid or the mapped mass"
        )
        return
    ncoordgridx = int(ncoordgridx_text)
    t_model_init_seconds = modelmeta["t_model_init_days"] * day_to_s
    wid_init = 2 * vmax * t_model_init_seconds / ncoordgridx

    dfpropcellcounts = pl.LazyFrame(
        {"modelgridindex": list(assoc_cells.keys()), "n_assoc_cells": [len(cells) for cells in assoc_cells.values()]},
        schema={"modelgridindex": pl.Int32, "n_assoc_cells": pl.Int64},
    )
    dfmapped = (
        dfmodel
        .with_columns(pl.col("modelgridindex").cast(pl.Int32))
        .join(dfpropcellcounts, on="modelgridindex", how="left", maintain_order="left")
        .with_columns(mass_g_mapped=pl.col("n_assoc_cells").fill_null(0) * wid_init**3 * pl.col("rho"))
    )

    if "q" in dfmodel.collect_schema().names():
        initial_energy_mapped = dfmapped.select(pl.col("q").dot(pl.col("mass_g_mapped"))).collect().item()
        errortext = f", error {100 * (initial_energy_mapped / initial_energy - 1):.2f}%" if initial_energy > 0.0 else ""
        print_product(
            args,
            f"  {'initial energy':19s} {initial_energy_mapped:.3e} erg (when mapped to"
            f" {ncoordgridx}^3 cubic grid{errortext})",
        )

    mtot_mapped_msun = dfmapped.select(pl.col("mass_g_mapped").sum()).collect().item() / Msun_to_g
    print_product(
        args,
        f"  {'M_tot_rho_map':19s} {mtot_mapped_msun:7.5f} MSun (density * volume when mapped to {ncoordgridx}^3"
        f" cubic grid, error {100 * (mtot_mapped_msun / mass_msun_rho - 1):.2f}%)",
    )


def print_species_masses(dfmodel: pl.LazyFrame, args: argparse.Namespace, mass_msun_rho: float) -> None:
    """Print the total mass of each element and isotope, and the lanthanide, actinide, and iron-group totals."""
    mass_msun_isotopes = 0.0
    mass_msun_elem = 0.0
    mass_msun_lanthanides = 0.0
    mass_msun_actinides = 0.0
    speciesmasses: dict[str, float] = {}

    # ARTIS does not decay the free neutrons and keeps no abundance of them, thus this table leaves them out
    abundcolumns = [
        column
        for column in dfmodel
        .select(cs.starts_with("X_") - cs.by_name("X_Fegroup", require_all=False))
        .collect_schema()
        .names()
        if get_atomic_number(column) != 0
    ]

    # one collect for every species, rather than re-running the whole scan once per column
    speciesabund_g_of_column: dict[str, t.Any] = (
        dfmodel
        .select(pl.col(col).dot(pl.col("mass_g")).alias(col) for col in abundcolumns)
        .collect()
        .row(0, named=True)
        if abundcolumns
        else {}
    )

    for column in abundcolumns:
        species = column.removeprefix("X_")

        speciesabund_g = speciesabund_g_of_column[column]

        assert isinstance(speciesabund_g, float)

        species_mass_msun = speciesabund_g / Msun_to_g

        atomic_number = get_atomic_number(column)

        if species[-1].isdigit():
            # isotopic species

            strtotiso = f"{species.rstrip(string.digits)}_isosum"
            speciesmasses[strtotiso] = speciesmasses.get(strtotiso, 0.0) + speciesabund_g
            mass_msun_isotopes += species_mass_msun

            if args.isotopes and speciesabund_g > 0.0:
                speciesmasses[species] = speciesabund_g

        else:
            # elemental species
            mass_msun_elem += species_mass_msun

            if speciesabund_g > 0.0:
                speciesmasses[species] = speciesabund_g

            if 57 <= atomic_number <= 71:
                mass_msun_lanthanides += species_mass_msun
            elif 89 <= atomic_number <= 103:
                mass_msun_actinides += species_mass_msun

    print_product(
        args,
        f"  {'M_tot_elem':19s} {mass_msun_elem:7.5f} MSun ({mass_msun_elem / mass_msun_rho * 100:6.2f}% of M_tot_rho)",
    )

    if args.isotopes:
        print_product(
            args,
            f"  {'M_tot_iso':19s} {mass_msun_isotopes:7.5f} MSun ({mass_msun_isotopes / mass_msun_rho * 100:6.2f}% "
            "of M_tot_rho, but can be < 100% if stable isotopes not tracked)",
        )

    # sn3d reads a model.txt with no column X_Fegroup, and it then gives 0 to the Fe-group mass fraction of each cell
    mass_msun_fegroup = (
        dfmodel.select(pl.col("X_Fegroup").dot(pl.col("mass_g"))).collect().item() / Msun_to_g
        if "X_Fegroup" in dfmodel.collect_schema().names()
        else 0.0
    )
    print_product(
        args,
        f"  {'M_Fegroup':19s} {mass_msun_fegroup:7.5f} MSun"
        f" ({mass_msun_fegroup / mass_msun_rho * 100:6.2f}% of M_tot_rho)",
    )

    print_product(
        args,
        f"  {'M_lanthanides':19s} {mass_msun_lanthanides:7.5f} MSun"
        f" ({mass_msun_lanthanides / mass_msun_rho * 100:6.2f}% of M_tot_rho, sum of the elements La to Lu)",
    )

    print_product(
        args,
        f"  {'M_actinides':19s} {mass_msun_actinides:7.5f} MSun"
        f" ({mass_msun_actinides / mass_msun_rho * 100:6.2f}% of M_tot_rho, sum of the elements Ac to Lr)",
    )

    def sortkey(tup_species_mass_g: tuple[str, float]) -> tuple[int, int, str] | tuple[float, str]:
        species, mass_g = tup_species_mass_g
        if args.sort in {"z", "a"}:
            # for a species like C_isosum, strmassnumber is "", so use -1 to sort it first
            strmassnumber = species.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz").rstrip(
                "_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
            )
            massnumber = int(strmassnumber) if strmassnumber else -1
            if args.sort == "z":
                return (get_atomic_number(species), massnumber, species)

            if args.sort == "a":
                return (massnumber, get_atomic_number(species), species)

        return (-mass_g, species)

    if not speciesmasses:
        print_product(args, "  no species has a mass above zero")
        return

    mass_g_min = min(speciesmasses.values())
    mass_g_max = max(speciesmasses.values())
    mass_g_min_lim = max(mass_g_min, mass_g_max * 1e-4)
    # one species alone gives a range of zero, and the bar of each species then divided by zero
    logmassrange = math.log(mass_g_max / mass_g_min_lim) if mass_g_max > mass_g_min_lim > 0.0 else 0.0
    try:
        maxbarchars = os.get_terminal_size()[0] - 57
    except OSError:
        maxbarchars = 20
    for species, mass_g in sorted(speciesmasses.items(), key=sortkey):
        species_mass_msun = mass_g / Msun_to_g
        massfrac = species_mass_msun / mass_msun_rho
        strcomment = ""
        atomic_number = get_atomic_number(species)
        if species.endswith("_isosum"):
            elsymb = species.removesuffix("_isosum")
            elem_mass = speciesmasses.get(elsymb, 0.0)
            if mass_g == 0.0 or np.isclose(mass_g, elem_mass, rtol=1e-4):
                # iso sum is zero or matches the element mass, so don't show it
                continue
            percentofelement = mass_g / elem_mass * 100 if elem_mass > 0 else math.nan
            strcomment += f"({percentofelement:6.2f}% of {elsymb} element mass)"

            if mass_g > elem_mass * (1.0 + 1e-5):
                strcomment += " ERROR! isotope sum is greater than element abundance"

        zstr = str(atomic_number)
        barsize = (
            int(maxbarchars * math.log(mass_g / mass_g_min_lim) / logmassrange) if logmassrange > 0.0 else maxbarchars
        )
        barstr = "-" * barsize
        print_product(args, f"{zstr:>5} {species:7s} massfrac {massfrac:.3e}   {species_mass_msun:.3e} Msun  {barstr}")
        if strcomment:
            print_product(args, f"    {strcomment}")


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_modelpath(
        parser,
        positional=True,
        multiplepaths=True,
        default=[],
        helptext="Path of input file or folder containing model.txt",
    )

    addarg_modelgridindex(parser, helptext="Focus on particular cell number (0-indexed)")

    parser.add_argument(
        "--noabund", action="store_true", help="Give total masses only, no nuclear or elemental abundances"
    )

    parser.add_argument("--isotopes", action="store_true", help="Show full set of isotopic abundances")

    parser.add_argument(
        "-sort",
        default="z",
        choices=["z", "a", "mass"],
        help="Sort order for abundances (z = atomic number, a = mass number, mass = total global mass)",
    )


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Describe an ARTIS input model, such as the mass, velocity structure, and abundances."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    assert args is not None
    args.modelpath = normalize_path_list(args.modelpath)

    for modelpath in args.modelpath:
        describe_model(modelpath, args)
        print_product(args)
