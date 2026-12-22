"""Compare ARTIS heating rates and abundances against GSI nuclear network trajectory calculations."""

import argparse
import contextlib
import math
import re
import string
import typing as t
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from artistools.atomic import get_atomic_number
from artistools.atomic import get_composition_data
from artistools.atomic import get_elsymbol
from artistools.constants import amu_g
from artistools.constants import day_to_s
from artistools.constants import geometric_time_to_s
from artistools.constants import Msun_to_g
from artistools.estimators import scan_estimators
from artistools.inputmodel import add_derived_cols_to_modeldata
from artistools.inputmodel import get_gridcontributions_folder
from artistools.inputmodel import scan_modeldata
from artistools.inputmodel.modelfromhydro import get_merger_time_geomunits
from artistools.inputmodel.rprocess_from_trajectory import check_traj_time_matches
from artistools.inputmodel.rprocess_from_trajectory import get_closest_network_timesteps
from artistools.inputmodel.rprocess_from_trajectory import get_gridparticlecontributions
from artistools.inputmodel.rprocess_from_trajectory import get_network_timesteps_table
from artistools.inputmodel.rprocess_from_trajectory import get_traj_network_timesteps
from artistools.inputmodel.rprocess_from_trajectory import get_trajectory_timestepfiles_nuc_abund
from artistools.misc import addarg_darkmode
from artistools.misc import addarg_data_output
from artistools.misc import addarg_legend
from artistools.misc import addarg_modelgridindex
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_output
from artistools.misc import addarg_show
from artistools.misc import df_filter_minmax_bracketed
from artistools.misc import exit_with_error
from artistools.misc import get_artis_option
from artistools.misc import get_grid_mapping
from artistools.misc import get_model_coordinates
from artistools.misc import get_model_name
from artistools.misc import is_in_range
from artistools.misc import output_data
from artistools.misc import parallel_map
from artistools.misc import parse_cli_args
from artistools.misc import print_warning
from artistools.misc import scan_deposition
from artistools.misc import scan_timesteps
from artistools.misc import time_days_arg
from artistools.misc import TIME_UNIT_HELP
from artistools.plottools import make_frame_figure
from artistools.plottools import save_figure
from artistools.plottools import set_legend


def get_abundance_correction_factors(
    lzdfmodel: pl.LazyFrame,
    mgiplotlist: Sequence[int],
    arr_strnuc: Sequence[str],
    modelpath: str | Path,
    modelmeta: dict[str, t.Any],
) -> dict[str, float]:
    """Return the ratio of the mapped mass to the input mass of each nuclide.

    The mapped mass includes the mass that the skipped shells lose, and the volume error of the map to a Cartesian
    grid. ARTIS (grid.cc) multiplies the initial mass fraction of each nuclide by the inverse of this ratio.
    """
    correction_factors: dict[str, float] = {}
    assoc_cells: dict[int, list[int]] = {}
    mgi_of_propcells: dict[int, int] = {}
    try:
        assoc_cells, mgi_of_propcells, direct_model_propgrid_map = get_grid_mapping(modelpath)
        for mgi in mgiplotlist:
            if mgi >= 0 and not assoc_cells.get(mgi, []):
                exit_with_error(
                    f"No propagation grid cell belongs to the model cell {mgi}, thus the command cannot plot its"
                    " abundances",
                    "Give a different cell",
                )

        if direct_model_propgrid_map:
            print("  The map of the model cells to the propagation grid is direct")
    except FileNotFoundError:
        # ARTIS maps a 1D or 2D model to a spherical, cylindrical, or Cartesian grid, and grid.out alone tells which
        # ARTIS can also map a model with spherical2d or spherical3d coordinates to a Cartesian grid
        if get_model_coordinates(modelmeta) != "cartesian3d":
            exit_with_error(
                f"{Path(modelpath, 'grid.out')} does not exist. Thus artistools cannot get the map of the"
                f" {get_model_coordinates(modelmeta)} model cells to the propagation grid or the abundance correction"
                " factors",
                "Copy grid.out of the run into the model folder",
            )
        print("  No grid.out. A 3D model grid is also the propagation grid, thus the map is direct")
        direct_model_propgrid_map = True

    if direct_model_propgrid_map:
        lzdfmodel = lzdfmodel.with_columns(n_assoc_cells=pl.lit(1.0))
    else:
        # ARTIS writes only the non-empty cells to grid.out, thus the largest cell index can be below the grid size
        ncoordgridx_text = get_artis_option(modelpath, "CUBOID_NCOORDGRID_X")
        if ncoordgridx_text is None:
            ncoordgridx = math.ceil(np.cbrt(max(mgi_of_propcells.keys()) + 1))
            print_warning(
                f"No artisoptions.h in {modelpath} gives CUBOID_NCOORDGRID_X. Thus artistools takes a {ncoordgridx}^3"
                " propagation grid from the largest cell index in grid.out, which is too small if the outer cells are"
                " empty"
            )
        else:
            ncoordgridx = int(ncoordgridx_text)
            print(f" The propagation grid has {ncoordgridx}^3 cells, from CUBOID_NCOORDGRID_X in artisoptions.h")
        xmax_tmodel = modelmeta["vmax_cmps"] * modelmeta["t_model_init_days"] * day_to_s
        wid_init = 2.0 * xmax_tmodel / ncoordgridx

        dfpropcellcounts = pl.LazyFrame(
            {
                "modelgridindex": list(assoc_cells.keys()),
                "n_assoc_cells": [len(cells) for cells in assoc_cells.values()],
            },
            schema={"modelgridindex": pl.Int32, "n_assoc_cells": pl.Int64},
        )
        lzdfmodel = (
            lzdfmodel
            .with_columns(pl.col("modelgridindex").cast(pl.Int32))
            .join(dfpropcellcounts, on="modelgridindex", how="left", maintain_order="left")
            .with_columns(pl.col("n_assoc_cells").fill_null(0))
        )

        # for spherical models, ARTIS mapping to a cubic grid introduces some errors in the cell volumes
        # logrho is Float32, and the product can be more than the largest Float32 value before the density decreases it
        lzdfmodel = lzdfmodel.with_columns(
            mass_g_mapped=10 ** pl.col("logrho").cast(pl.Float64) * wid_init**3 * pl.col("n_assoc_cells")
        )
        modelcolumns = lzdfmodel.collect_schema().names()
        # an arr_strnuc entry is either a nuclide like "Sr89", naming one column, or an element like "Sr",
        # covering every isotope column of that element. Selecting out of modelcolumns keeps the list free of
        # duplicates when arr_strnuc holds both forms, and drops names the model does not carry
        nucisocols = [
            col
            for col in modelcolumns
            if any(
                col == f"X_{strnuc}" if strnuc[-1].isdigit() else col.startswith(f"X_{strnuc}") for strnuc in arr_strnuc
            )
        ]

        # one collect for every nuclide, rather than re-running the whole model scan once per isotope column
        if nucisocols:
            factors = (
                lzdfmodel
                .select(**{
                    # ARTIS applies no correction to a nuclide with no mass in the model, and 0/0 gives NaN
                    nucisocol: (
                        pl.col(nucisocol).dot(pl.col("mass_g_mapped")) / pl.col(nucisocol).dot(pl.col("mass_g"))
                    ).fill_nan(1.0)
                    for nucisocol in nucisocols
                })
                .collect()
                .row(0, named=True)
            )
            correction_factors |= {col.removeprefix("X_"): value for col, value in factors.items()}

    return correction_factors


def strnuc_to_latex(strnuc: str) -> str:
    """Convert a string like sr89 to $^{89}$Sr."""
    elsym = strnuc.rstrip(string.digits)
    massnum = strnuc.removeprefix(elsym)

    return rf"$^{{{massnum}}}${elsym.title()}" if massnum else elsym.title()


def get_mean_stable_masses_amu(modelpath: str | Path) -> dict[int, float] | None:
    """Return the mean stable nucleus mass of each element, or None if the model has no compositiondata.txt.

    Only compositiondata.txt gives the masses. The composition in output_0-0.txt gives no masses.
    """
    try:
        compositiondata = get_composition_data(modelpath)
    except (FileNotFoundError, ValueError):
        return None
    return dict(zip(compositiondata["Z"].to_list(), compositiondata["mass"].to_list(), strict=True))


def get_isotope_massfrac_expr(
    striso: str, estimatorcolumns: Sequence[str], correction_factors: dict[str, float]
) -> pl.Expr:
    """Return the mass fraction of an isotope in a cell, without the effect of the map to the propagation grid.

    ARTIS multiplies the initial mass fraction by 1 / factor (grid.cc), then decays that mass (decay.cc). The mass
    from the decay of a parent nuclide has no such factor. Thus a multiplication of the full value is incorrect
    for a stable isotope. The scaled initial mass that remains is at most the smaller of init_X / factor and the value.
    The result is exact for a stable isotope, and for a radioactive nuclide with no parent in the network.
    """
    artismassfrac = pl.col(f"nniso_{striso}") * int(striso.lstrip(string.ascii_letters)) * amu_g / pl.col("rho")
    # ARTIS applies no scale to a nuclide with no mapped mass, and the factor is then zero
    factor = correction_factors.get(striso) or 1.0
    # ARTIS adds a decay daughter that model.txt does not hold, and such an isotope has no init_X column
    if f"init_X_{striso}" not in estimatorcolumns:
        return artismassfrac
    scaledinitialmass = pl.min_horizontal(pl.col(f"init_X_{striso}") / factor, artismassfrac)
    return artismassfrac + scaledinitialmass * (factor - 1.0)


def get_artis_abund_sequences(
    modelpath: str | Path,
    dftimesteps: pl.DataFrame,
    mgiplotlist: Sequence[int],
    arr_species: Sequence[str],
    correction_factors: dict[str, float],
) -> dict[int, pl.DataFrame]:
    """Return the ARTIS abundance of each species against time, for each model cell in mgiplotlist."""
    arr_abund_artis: dict[int, pl.DataFrame] = {}

    with contextlib.suppress(FileNotFoundError):
        estimators_lazy = scan_estimators(
            modelpath=modelpath,
            modelgridindex=None if any(mgi < 0 for mgi in mgiplotlist) else mgiplotlist,
            timestep=dftimesteps["timestep"].to_list(),
            join_modeldata=True,
            verbose=False,
        ).filter(pl.col("mass_g") > 0)

        estimatorcolumns = estimators_lazy.collect_schema().names()
        # ARTIS gives the number density of the stable isotopes that it does not follow as <El>_otherstable. Such a
        # nucleus has the mean stable mass of the element in compositiondata.txt (decay.cc). Only such a column
        # needs the file, thus a model with no compositiondata.txt still gives every other curve
        meannucmass_amu_of_z = (
            get_mean_stable_masses_amu(modelpath)
            if any(col.endswith("_otherstable") for col in estimatorcolumns)
            else None
        )
        cellmassfrac_exprs = []
        for strspecies in arr_species:
            isnuclide = strspecies[-1].isdigit() and f"nniso_{strspecies}" in estimatorcolumns
            # an element sums every isotope column of its symbol, e.g. "nniso_Y89" but not "nniso_Yb170"
            speciesisotopes = (
                [strspecies]
                if isnuclide
                else [
                    col.removeprefix("nniso_")
                    for col in estimatorcolumns
                    if col.startswith(f"nniso_{strspecies}") and col.removeprefix(f"nniso_{strspecies}").isdigit()
                ]
            )
            isotopemassfrac_exprs = [
                get_isotope_massfrac_expr(striso, estimatorcolumns, correction_factors) for striso in speciesisotopes
            ]
            otherstablecol = f"nniso_{strspecies}_otherstable"
            if not isnuclide and otherstablecol in estimatorcolumns:
                if meannucmass_amu_of_z is None:
                    print_warning(
                        f"{modelpath} gives no compositiondata.txt, thus the {strspecies}"
                        " abundance leaves out the stable isotopes that ARTIS does not follow"
                    )
                else:
                    meannucmass_amu = meannucmass_amu_of_z[get_atomic_number(strspecies)]
                    isotopemassfrac_exprs.append(pl.col(otherstablecol) * meannucmass_amu * amu_g / pl.col("rho"))
            if isnuclide:
                cellmassfrac_exprs.append(isotopemassfrac_exprs[0])
            elif isotopemassfrac_exprs:
                cellmassfrac_exprs.append(pl.sum_horizontal(isotopemassfrac_exprs))
            else:
                cellmassfrac_exprs.append(pl.lit(float("-inf")))

        lzcellmassfracs = estimators_lazy.select(
            "modelgridindex",
            "timestep",
            "tmid_days",
            "mass_g",
            *[
                cellmassfrac_expr.alias(f"X_{strspecies}")
                for strspecies, cellmassfrac_expr in zip(arr_species, cellmassfrac_exprs, strict=True)
            ],
        )
        # the in-memory engine held every column that the query reads for all the rows: 10.6 GB for a 3D model
        # of 125 000 cells. The default streaming engine held approximately 4 GB
        dfs_of_mgi = pl.collect_all([
            lzcellmassfracs
            .filter((pl.col("modelgridindex") == mgi).or_(mgi < 0))
            .group_by("timestep")
            .agg(
                [
                    ((pl.col(f"X_{strspecies}") * pl.col("mass_g")).sum() / pl.col("mass_g").sum())
                    for strspecies in arr_species
                ]
                + [pl.col("tmid_days").mean()]
            )
            .sort("timestep")
            for mgi in mgiplotlist
        ])
        arr_abund_artis = dict(zip(mgiplotlist, dfs_of_mgi, strict=True))

    return arr_abund_artis


def sum_weighted_particle_arrays(
    dfpairs: pl.DataFrame, dfparticledata: pl.DataFrame, pairweight: pl.Expr, columns: Sequence[str], ntimes: int
) -> pl.DataFrame:
    """Return the sum over the pairs of particle and cell of each array column, multiplied by the weight of the pair.

    The query adds the weights of each particle first, thus it joins one row for each particle. A join of the pairs
    repeats the arrays of a particle for each cell that the particle reaches.
    """
    return (
        dfpairs
        .lazy()
        .group_by("particleid")
        .agg(weight=pairweight.sum())
        .join(dfparticledata.lazy().select("particleid", *columns), on="particleid", how="inner")
        .select(
            pl
            .concat_arr((pl.col(col).arr.get(n) * pl.col("weight")).sum() for n in range(ntimes))
            .explode(empty_as_null=False)
            .alias(col)
            for col in columns
        )
        .collect()
    )


def get_series_table(
    source: str, seriesname: str, time_days: pl.Series, values: pl.Series, valuecolumn: str
) -> pl.DataFrame:
    """Return the drawn points of one series, with its source, e.g. ARTIS or GSINET, and its name."""
    return pl.DataFrame({
        "source": source,
        "series": seriesname,
        "time_days": time_days.cast(pl.Float64),
        valuecolumn: values.cast(pl.Float64),
    })


def output_drawn_series(args: argparse.Namespace, drawnseries: Sequence[pl.DataFrame], figurepath: Path | str) -> None:
    """Print or write the drawn series of a figure, with the points up to the time of --timemax.

    The series of ARTIS and of GSINET have different times, thus the table has one row for each drawn point.
    """
    if not (getattr(args, "print_data", False) or getattr(args, "write_data", False)) or not drawnseries:
        return
    output_data(args, {"": pl.concat(drawnseries).filter(is_in_range("time_days", None, args.timemax))}, figurepath)


def plot_qdot(
    modelpath: Path,
    dfpairs: pl.DataFrame | None,
    dfparticledata: pl.DataFrame | None,
    arr_time_gsi_days: Sequence[float] | None,
    pdfoutpath: Path | str,
    args: argparse.Namespace,
    xmax: float | None = None,
) -> None:
    """Plot the ARTIS radioactive heating rate against the rate from the nuclear network trajectories."""
    try:
        depdata = df_filter_minmax_bracketed(scan_deposition(modelpath=modelpath), "tmid_days", None, xmax).collect()

    except (FileNotFoundError, ValueError) as exc:
        # a mismatched deposition.out belongs to a different model, thus the heating rate gives no plot, as with no file
        print(f"Can't do qdot plot: {exc}")
        return

    if dfpairs is not None and dfparticledata is not None:
        heatcols = ["hbeta", "halpha", "hspof"]

        print("Calculating global heating rates from the individual particle heating rates")
        assert arr_time_gsi_days is not None
        # the semi join removes the pairs of a particle that has no network data, thus the weights of the pairs
        # that remain do not sum to one. Divide by that sum. The rate then stays a rate for each gram
        expr_weight = pl.col("frac_of_cellmass") * pl.col("cellmass_on_mtot")
        weightsum = dfpairs.select(expr_weight.sum()).item()
        dfgsiglobalheating = (
            sum_weighted_particle_arrays(dfpairs, dfparticledata, expr_weight, heatcols, len(arr_time_gsi_days))
            .select(pl.col(heatcols) / weightsum)
            .with_columns(time_days=pl.Series(arr_time_gsi_days))
        )
    else:
        dfgsiglobalheating = None

    fig, axesgrid = make_frame_figure()
    axis = axesgrid[0][0]

    axis.set_xlabel("Time [days]")
    axis.set_yscale("log")
    axis.set_ylabel(r"$\dot{Q}$ [erg/s/g]")

    # ARTIS writes the fission column only when the model has spontaneous fission
    qdotseries = (
        ("hbeta", "Qdot_betaminus_ana_erg/s/g", "solid", r"$\dot{Q}_\beta$", "betaminus"),
        ("halpha", "Qdotalpha_ana_erg/s/g", "dashed", r"$\dot{Q}_\alpha$", "alpha"),
        ("hspof", "Qdotspfission_ana_erg/s/g", "dotted", r"$\dot{Q}_{sponfis}$", "spontaneous fission"),
    )

    drawnseries: list[pl.DataFrame] = []
    for gsicol, artiscol, linestyle, label, channel in qdotseries:
        if dfgsiglobalheating is not None:
            axis.plot(
                dfgsiglobalheating["time_days"],
                dfgsiglobalheating[gsicol],
                linewidth=2,
                color="black",
                linestyle=linestyle,
                label=f"{label} GSINET",
            )
            drawnseries.append(
                get_series_table(
                    "GSINET",
                    channel,
                    dfgsiglobalheating["time_days"],
                    dfgsiglobalheating[gsicol],
                    "qdot_erg_per_s_per_g",
                )
            )

        if artiscol in depdata.columns:
            axis.plot(
                depdata["tmid_days"],
                depdata[artiscol],
                linewidth=2,
                color="red",
                linestyle=linestyle,
                label=f"{label} ARTIS",
            )
            drawnseries.append(
                get_series_table("ARTIS", channel, depdata["tmid_days"], depdata[artiscol], "qdot_erg_per_s_per_g")
            )

    set_legend(axis, args, ncol=3)

    axis.autoscale(enable=True, axis="both")
    axis.set_xmargin(0.02)
    axis.set_ymargin(0.02)
    output_drawn_series(args, drawnseries, pdfoutpath)
    save_figure(fig, pdfoutpath, format="pdf", args=args)


def plot_cell_abund_evolution(
    modelpath: Path,
    dfpairs: pl.DataFrame | None,
    dfparticledata: pl.DataFrame | None,
    arr_time_gsi_days: Sequence[float] | None,
    arr_species: Sequence[str],
    arr_abund_artis: pl.DataFrame | None,
    pdfoutpath: Path,
    mgi: int,
    args: argparse.Namespace,
) -> None:
    """Plot the abundance evolution of one model cell, comparing ARTIS to the nuclear network trajectories."""
    df_gsi_abunds = None
    if dfpairs is not None and dfparticledata is not None:
        cellstext = f"model cell {mgi}" if mgi >= 0 else "all the model cells"
        print(f"Calculating abundances in {cellstext} from the individual particle abundances")
        dfpartcontrib_thiscell = dfpairs.filter(pl.col("modelgridindex") == mgi) if mgi >= 0 else dfpairs
        # normfactor is the mass of the cells of this plot, which can be a part of the model. The mass of a cell repeats
        # in each of its pairs, thus the sum takes its first pair
        particlemass_on_mtot, normfactor = dfpartcontrib_thiscell.select(
            (pl.col("frac_of_cellmass") * pl.col("cellmass_on_mtot")).sum(),
            pl.col("cellmass_on_mtot").filter(pl.col("modelgridindex").is_first_distinct()).sum(),
        ).row(0)
        if normfactor > 0.0:
            print(
                f"The particles give {particlemass_on_mtot / normfactor:.4f} of the mass of the cells. A missing"
                " particle gives a value below 1"
            )
            assert arr_time_gsi_days is not None
            df_gsi_abunds = sum_weighted_particle_arrays(
                dfpartcontrib_thiscell,
                dfparticledata,
                pl.col("frac_of_cellmass") * pl.col("cellmass_on_mtot") / normfactor,
                arr_species,
                len(arr_time_gsi_days),
            )
        else:
            print_warning(f"No particle with network data is in {cellstext}, thus the plot shows ARTIS alone")

    fig, axesgrid = make_frame_figure(rows=len(arr_species), aspect=0.383, sharex=False)
    axes = axesgrid[:, 0]
    axes[-1].set_xlabel("Time [days]")
    print(f"{'':7s}  gsi_abund artis_abund")

    drawnseries: list[pl.DataFrame] = []
    for axis, strspecies in zip(axes, arr_species, strict=False):
        axis.set_ylabel("Mass fraction")

        strnuc_latex = strnuc_to_latex(strspecies)

        print(f"{strspecies:7s}  ", end="")
        if df_gsi_abunds is not None:
            print(f"{df_gsi_abunds[strspecies][1]:.2e}", end="")
            axis.plot(
                arr_time_gsi_days,
                df_gsi_abunds[strspecies],
                linewidth=2,
                marker="x",
                markersize=8,
                label=f"{strnuc_latex} GSINET",
                color="black",
            )
            drawnseries.append(
                get_series_table(
                    "GSINET", strspecies, pl.Series(arr_time_gsi_days), df_gsi_abunds[strspecies], "massfraction"
                )
            )
        else:
            print(" [no GSINET]", end="")

        if arr_abund_artis is not None and arr_abund_artis.select(pl.col(f"X_{strspecies}").is_finite().any()).item():
            print(f" {arr_abund_artis[f'X_{strspecies}'][0]:.2e}")
            axis.plot(
                arr_abund_artis["tmid_days"],
                arr_abund_artis[f"X_{strspecies}"],
                linewidth=2,
                label=f"{strnuc_latex} ARTIS",
                color="red",
            )
            drawnseries.append(
                get_series_table(
                    "ARTIS",
                    strspecies,
                    arr_abund_artis["tmid_days"],
                    arr_abund_artis[f"X_{strspecies}"],
                    "massfraction",
                )
            )
        else:
            print(" [no ARTIS data]")

        set_legend(axis, args, handlelength=1)

        axis.autoscale(enable=True, axis="both")
        axis.set_xmargin(0.02)
        axis.set_ymargin(0.05)

    strcell = f"cell {mgi}" if mgi >= 0 else "global"
    axes[0].set_title(f"{get_model_name(modelpath)} {strcell}")
    output_drawn_series(args, drawnseries, pdfoutpath)
    save_figure(fig, pdfoutpath, format="pdf", args=args)


def get_particledata(
    arr_time_s_incpremerger: Sequence[float] | npt.NDArray[np.floating],
    arr_strnuc_z_n: list[tuple[str, int, int | None]],
    traj_root: Path,
    particleid: int,
    verbose: bool = False,
) -> pl.DataFrame:
    """Interpolate the heating rates of the decay channels to an array of times.

    The times are neutron star merger (NSM) times, which include the time before the merger. If arr_strnuc_z_n
    is not empty, the function also interpolates the nuclear mass fractions.
    """
    try:  # ruff:ignore[too-many-statements-in-try-clause]
        if verbose:
            print(
                "Reading network calculation heating.dat,"
                f" energy_thermo.dat{', and nz-plane abundances' if arr_strnuc_z_n else ''}"
                f" for particle {particleid}..."
            )

        particledata = pl.DataFrame({"particleid": [particleid]}, schema={"particleid": pl.Int32})
        heatcols = ["hbeta", "halpha", "hspof"]
        dfheating = get_network_timesteps_table(Path(traj_root), particleid, tuple(heatcols))

        particledata = particledata.with_columns(
            pl.Series(
                # np.interp holds the end value outside the range. These curves are summed over the
                # trajectories, thus a NaN here would make the whole population sum NaN.
                [np.interp(arr_time_s_incpremerger, dfheating["time_s"], dfheating[col])],
                dtype=pl.Array(pl.Float32, len(arr_time_s_incpremerger)),
            ).alias(col)
            for col in heatcols
        )

        if arr_strnuc_z_n:
            # the closest timesteps come from the timesteps with an abundance file, which a heating row can lack
            dftimesteps = get_traj_network_timesteps(traj_root, particleid)
            nstep_timesec: dict[int, float] = dict(zip(dftimesteps["nstep"], dftimesteps["timesec"], strict=True))
            # the bracket includes a step at the exact time. Then a time at the first or the last step reads
            # that step, and a time at an inner step reads no neighbour step
            ntslowers = get_closest_network_timesteps(
                traj_root, particleid, arr_time_s_incpremerger, cond="lessorequal"
            )
            ntsuppers = get_closest_network_timesteps(
                traj_root, particleid, arr_time_s_incpremerger, cond="greaterorequal"
            )
            # a time outside the range of the network steps has no step on one side, which gives None.
            # np.interp then holds the end value, as it does for the heating rates above
            nts_list = sorted({nts for nts in ntslowers + ntsuppers if nts is not None})
            dftrajnucabund, traj_times_s = get_trajectory_timestepfiles_nuc_abund(
                traj_root, particleid, [f"nz-plane{nts:05d}" for nts in nts_list]
            )
            for nts, traj_time_s in zip(nts_list, traj_times_s, strict=True):
                # nts is the exact network step, thus these two times come from the same step and
                # agree to the precision of the file
                check_traj_time_matches(particleid, traj_time_s, nstep_timesec[nts], rel_tol=1e-6, abs_tol=0.0)

            # one row for each network step, with the mass fraction of each species
            dfmassfracs = (
                dftrajnucabund
                .group_by("fileindex")
                .agg(
                    pl
                    .col("massfrac")
                    .filter((pl.col("Z") == Z) if N is None else ((pl.col("Z") == Z) & (pl.col("N") == N)))
                    .sum()
                    .cast(pl.Float32)
                    .alias(strnuc)
                    for strnuc, Z, N in arr_strnuc_z_n
                )
                .sort("fileindex")
            )
            assert dfmassfracs.height == len(nts_list)

            particledata = particledata.with_columns(
                pl.Series(
                    [
                        np.interp(
                            arr_time_s_incpremerger,
                            [nstep_timesec[nts] for nts in nts_list],
                            dfmassfracs[strnuc].to_numpy(),
                        )
                    ],
                    dtype=pl.Array(pl.Float32, len(arr_time_s_incpremerger)),
                ).alias(strnuc)
                for strnuc, _, _ in arr_strnuc_z_n
            )

    except FileNotFoundError:
        print(f"No network calculation for particle {particleid}")
        if arr_strnuc_z_n:
            exit_with_error(
                f"Particle {particleid} has no network calculation, thus it gives no abundance of"
                f" {', '.join(strnuc for strnuc, _, _ in arr_strnuc_z_n)}"
            )
        return pl.DataFrame()

    return particledata


def get_dfcontribsparticledata(
    modelpath: Path | str,
    mgiplotlist: Sequence[int],
    arr_strnuc_z_n: list[tuple[str, int, int | None]],
    traj_root: Path,
    griddata_root: Path,
    lzdfmodel: pl.LazyFrame,
    arr_time_gsi_days: list[float],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the pairs of particle and cell for the network particles, and the frame of the particle data."""
    # times in artis are relative to merger, but NSM simulation time started earlier
    mergertime_geomunits = get_merger_time_geomunits(griddata_root)
    t_mergertime_s = mergertime_geomunits * geometric_time_to_s
    arr_time_gsi_s_incpremerger = np.array(arr_time_gsi_days) * day_to_s + t_mergertime_s

    # the cell ids of gridcontributions.txt are those of model.txt, which start at 1, or at 0 in format version 2
    dfgridcontributions = get_gridparticlecontributions(get_gridcontributions_folder(modelpath))
    dfpartcontrib = (dfgridcontributions.lazy().filter(pl.col("frac_of_cellmass") > 0)).join(
        lzdfmodel.select(["inputcellid", "modelgridindex", "cellmass_on_mtot"]),
        left_on="cellindex",
        right_on="inputcellid",
        how="inner",
        maintain_order="left",
    )

    allcontribparticleids = dfpartcontrib.select(pl.col("particleid").unique()).collect().to_series().to_list()
    list_particleids_getabund = (
        dfpartcontrib
        .filter(pl.col("modelgridindex").is_in(mgiplotlist).or_(any(mgi < 0 for mgi in mgiplotlist)))
        .select(pl.col("particleid").unique())
        .collect()
        .to_series()
        .to_list()
    )
    fworkerwithabund = partial(get_particledata, arr_time_gsi_s_incpremerger, arr_strnuc_z_n, traj_root, verbose=False)

    print(f"Reading trajectories from {traj_root}")
    print(f"Reading Qdot/thermo and abundance data for {len(list_particleids_getabund)} particles")

    list_particledata_withabund = parallel_map(fworkerwithabund, list_particleids_getabund)
    print("  Done")
    particleids_getabund = set(list_particleids_getabund)
    list_particleids_noabund = [pid for pid in allcontribparticleids if pid not in particleids_getabund]
    fworkernoabund = partial(get_particledata, arr_time_gsi_s_incpremerger, [], traj_root)
    print(f"Reading for Qdot/thermo data (no abundances needed) for {len(list_particleids_noabund)} particles")

    list_particledata_noabund = parallel_map(fworkernoabund, list_particleids_noabund, chunksize=16)
    print("  Done")

    # each particle gives an eager frame of one row. A lazy concat of 1957 such frames took most of 198.5 s on
    # the streaming engine. The time of that engine increases with the square of the number of inputs. A particle
    # with no network data gives a frame of no columns, thus the concat can hold no particleid column
    allparticledata = pl.concat(
        [pl.DataFrame(schema={"particleid": pl.Int32}), *list_particledata_withabund, *list_particledata_noabund],
        how="diagonal",
    )

    # a semi join removes the pairs of a particle without network data, and it copies no arrays. The result
    # holds one row for each pair, thus one collect serves the queries of every cell
    dfpairs = dfpartcontrib.join(
        allparticledata.lazy().select("particleid"), on="particleid", how="semi", maintain_order="left"
    ).collect()
    return dfpairs, allparticledata


def get_species_names(species: Sequence[str]) -> list[str]:
    """Return each name of an element or a nuclide with the symbol that ARTIS uses, e.g. Sr89 for sr89.

    The estimators name a nuclide with this symbol, e.g. nniso_Sr89. Thus a name in lower case, e.g. sr89, gives no
    ARTIS data. Two spellings of one species, e.g. sr89 and Sr89, give one name.
    """
    names: list[str] = []
    for name in species:
        namematch = re.fullmatch(r"([A-Za-z]+)(\d*)", name)
        atomic_number = get_atomic_number(name) if namematch is not None else -1
        if namematch is None or atomic_number < 0:
            exit_with_error(f"'{name}' is not an element or a nuclide", "Give an element or a nuclide, e.g. Sr or Sr89")
        names.append(f"{get_elsymbol(atomic_number)}{namematch.group(2)}")
    return list(dict.fromkeys(names))


def plot_qdot_abund_modelcells(
    modelpath: Path,
    merger_root: Path,
    mgiplotlist: Sequence[int],
    arr_species: list[str],
    args: argparse.Namespace,
    timedaysmax: float | None = None,
    nogsinet: bool = False,
    outputfolder: Path | None = None,
) -> None:
    """Plot the heating rate and the abundance evolution of each cell in mgiplotlist.

    The plots go to outputfolder, or to the model folder if outputfolder is None.
    """
    outputfolder = modelpath if outputfolder is None else outputfolder
    lzdfmodel, modelmeta = scan_modeldata(modelpath, get_elemabundances=True)
    lzdfmodel = add_derived_cols_to_modeldata(lzdfmodel, modelmeta=modelmeta)

    # default values, because early model.txt didn't specify this
    griddatafolder: Path = Path("SFHo_snapshot")
    mergermodelfolder: Path = Path("SFHo_short")
    trajfolder: Path = Path("SFHo")
    for line in modelmeta["headercommentlines"]:
        if line.startswith("gridfolder:"):
            griddatafolder = Path(line.strip().removeprefix("gridfolder: "))
            mergermodelfolder = Path(line.strip().removeprefix("gridfolder: ").removesuffix("_snapshot"))
        elif line.startswith("trajfolder:"):
            trajfolder = Path(line.strip().removeprefix("trajfolder: ").replace("SFHO", "SFHo"))

    griddata_root = Path(merger_root, mergermodelfolder, griddatafolder)
    traj_root = Path(merger_root, mergermodelfolder, trajfolder)
    gsinet_available = griddata_root.is_dir() and traj_root.is_dir() and not nogsinet
    if gsinet_available:
        print(f"model.txt traj_root: {traj_root}")
        print(f"model.txt griddata_root: {griddata_root}")
    else:
        if not griddata_root.is_dir():
            print(f"model.txt griddata_root {griddata_root} is not a directory!")
        if not traj_root.is_dir():
            print(f"model.txt traj_root {traj_root} is not a directory!")

    # an element has no mass number, thus its N is None and its abundance sums all its isotopes
    arr_strnuc_z_n: list[tuple[str, int, int | None]] = []
    for species in arr_species:
        z = get_atomic_number(species)
        massnumber = species.lstrip(string.ascii_letters)
        arr_strnuc_z_n.append((species, z, int(massnumber) - z if massnumber else None))

    lzdfmodel = lzdfmodel.with_columns(cellmass_on_mtot=pl.col("mass_g") / pl.col("mass_g").sum())

    model_mass_grams = lzdfmodel.select(pl.col("mass_g").sum()).collect().item()
    print(f"Model mass: {model_mass_grams / Msun_to_g:.3f} Msun")

    dftimesteps = df_filter_minmax_bracketed(
        scan_timesteps(modelpath).select("timestep", "tmid_days"), "tmid_days", None, timedaysmax
    ).collect()

    arr_time_artis_days_alltimesteps = dftimesteps.select(pl.col("tmid_days")).to_series().to_numpy()

    dfpairs = dfparticledata = arr_time_gsi_days = None
    if gsinet_available:
        arr_time_gsi_days = [modelmeta["t_model_init_days"], *arr_time_artis_days_alltimesteps]
        dfpairs, dfparticledata = get_dfcontribsparticledata(
            modelpath=modelpath,
            mgiplotlist=mgiplotlist,
            arr_strnuc_z_n=arr_strnuc_z_n,
            traj_root=traj_root,
            arr_time_gsi_days=arr_time_gsi_days,
            griddata_root=griddata_root,
            lzdfmodel=lzdfmodel,
        )
        if dfpairs.is_empty():
            print("No particle of the model has network data, thus the plots show the ARTIS data alone")
            dfpairs = dfparticledata = arr_time_gsi_days = None

    plot_qdot(
        modelpath,
        dfpairs,
        dfparticledata,
        arr_time_gsi_days,
        pdfoutpath=outputfolder / "gsinetwork_global-qdot.pdf",
        args=args,
        xmax=timedaysmax,
    )

    if mgiplotlist:
        correction_factors = get_abundance_correction_factors(lzdfmodel, mgiplotlist, arr_species, modelpath, modelmeta)
        arr_abund_artis = get_artis_abund_sequences(
            modelpath=modelpath,
            dftimesteps=dftimesteps,
            mgiplotlist=mgiplotlist,
            arr_species=arr_species,
            correction_factors=correction_factors,
        )

        for mgi in mgiplotlist:
            print()
            strmgi = f"mgi{mgi}" if mgi >= 0 else "global"
            plot_cell_abund_evolution(
                modelpath,
                dfpairs,
                dfparticledata,
                arr_time_gsi_days,
                arr_species,
                arr_abund_artis.get(mgi),
                mgi=mgi,
                pdfoutpath=outputfolder / f"gsinetwork_{strmgi}-abundance.pdf",
                args=args,
            )


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_legend(parser)
    addarg_darkmode(parser)
    addarg_show(parser)
    addarg_data_output(parser)
    addarg_modelpath(parser, positional=True, default=Path(), helptext="Path of the ARTIS model")

    parser.add_argument(
        "-mergerroot",
        type=Path,
        default=Path(Path.home() / "Google Drive/Shared Drives/GSI NSM/Mergers"),
        help="Base path for merger snapshot and trajectory data specified in model.txt",
    )

    # the plots went to the model folder before the command read -o, thus that folder stays the default
    addarg_output(parser, kind="folder", helptext="The folder for the plots (default: the model folder)")

    parser.add_argument("-timemax", type=time_days_arg, help=f"Maximum time to plot. {TIME_UNIT_HELP}")
    # the earlier name of -timemax
    parser.add_argument("-xmax", dest="timemax", type=time_days_arg, help=argparse.SUPPRESS)
    # --explain reads this value, because the command selects the exact days of the user
    parser.set_defaults(clamptimerange=False)

    # the help named a list such as 4,5,6, and nargs="*" with the type int took "4 5 6" and refused
    # that list. One builder gives every command the same text: a number, a range 3-7, or a list 4,5,6
    addarg_modelgridindex(parser, helptext="Model grid cell to plot, or a list such as 4,5,6")

    parser.add_argument(
        "--nogsinet", action="store_true", help="Do not attempt to read GSI Network data even if available"
    )

    parser.add_argument(
        "-species",
        type=str,
        default=[
            "He4",
            "Sr",
            "Y",
            "Zr",
            "Ga72",
            "Cu77",
            "Sr89",
            "Sr91",
            "I129",
            "I132",
            "Rb88",
            "Y92",
            "Sb128",
            "Cu66",
            "Cf254",
        ],
        nargs="*",
        help=("Element symbols or isotope names to plot abundances for, e.g., Sr Sr89 Y Zr"),
    )


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Compare the energy release and abundances from ARTIS to the GSI Network calculation."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)
    args.species = get_species_names(args.species)

    print(f"Selected species: {' '.join(args.species)}")
    plot_qdot_abund_modelcells(
        modelpath=Path(args.modelpath),
        merger_root=Path(args.mergerroot),
        mgiplotlist=args.modelgridindex or [],
        arr_species=args.species,
        args=args,
        timedaysmax=args.timemax,
        nogsinet=args.nogsinet,
        outputfolder=Path(args.outputfile) if args.outputfile else None,
    )
