"""Resample a 2D ARTIS model onto a coarser grid."""

import argparse
import functools
from pathlib import Path

import numpy as np
import polars as pl

from artistools.constants import day_to_s
from artistools.inputmodel.core import add_derived_cols_to_modeldata
from artistools.inputmodel.core import clamped_nuclide_massfrac
from artistools.inputmodel.core import get_gridcontributions_folder
from artistools.inputmodel.core import get_written_format_version
from artistools.inputmodel.core import remap_gridcontributions
from artistools.inputmodel.core import renormalise_composition
from artistools.inputmodel.core import require_no_ye_file_of_earlier_model
from artistools.inputmodel.core import save_modeldata
from artistools.inputmodel.core import scan_modeldata
from artistools.inputmodel.core import with_ye_of_column_or_yefile
from artistools.inputmodel.downscale3dgrid import downscale_cell_sums
from artistools.inputmodel.downscale3dgrid import downscale_weighted_mean
from artistools.inputmodel.downscale3dgrid import downscaled_columns
from artistools.inputmodel.downscale3dgrid import get_downscale_outputfolder
from artistools.inputmodel.downscale3dgrid import get_elemabundances_in_cell_order
from artistools.inputmodel.downscale3dgrid import plot_downscaled_density
from artistools.inputmodel.downscale3dgrid import require_contribution_cells_in_model
from artistools.inputmodel.rprocess_from_trajectory import get_gridparticlecontributions_or_none
from artistools.inputmodel.rprocess_from_trajectory import save_or_delete_gridparticlecontributions
from artistools.misc import get_model_coordinates
from artistools.misc import MODEL_EDGE_KEYS


def make_downscaled_2d_grid(
    modelpath: str | Path,
    outputgridsize: int = 50,
    plot: bool = False,
    outputfolder: Path | str | None = None,
    args: argparse.Namespace | None = None,
    formatversion: int | None = None,
) -> Path:
    """Merge 2D cells into a grid with outputgridsize cells on its larger axis."""
    modelpath = Path(modelpath)
    lzmodel, modelmeta = scan_modeldata(modelpath)
    coordinates = get_model_coordinates(modelmeta)
    if coordinates not in {"cylindrical2d", "spherical2d"}:
        msg = f"This function needs a 2D model. The model uses {coordinates} coordinates."
        raise ValueError(msg)

    edgekeys = MODEL_EDGE_KEYS[coordinates]
    if coordinates == "cylindrical2d":
        nfirst, nsecond = int(modelmeta["ncoordgridrcyl"]), int(modelmeta["ncoordgridz"])
    else:
        nfirst, nsecond = (len(modelmeta[key]) - 1 for key in edgekeys)
    largest = max(nfirst, nsecond)
    if outputgridsize <= 0 or largest % outputgridsize != 0:
        msg = f"The output grid size {outputgridsize} must divide {largest}, the number of cells on the larger axis"
        raise ValueError(msg)
    merge = largest // outputgridsize
    if nfirst % merge or nsecond % merge:
        msg = f"The merge factor {merge} must divide both axis sizes of the {nfirst} x {nsecond} grid"
        raise ValueError(msg)

    sourceformatversion = int(modelmeta.get("formatversion", 1))
    formatversion = get_written_format_version(
        coordinates, modelmeta if formatversion is None else modelmeta | {"formatversion": formatversion}
    )
    outputfolder = get_downscale_outputfolder(modelpath, outputgridsize, outputfolder, "_2d")
    if formatversion == 1:
        require_no_ye_file_of_earlier_model(outputfolder, modelpath)

    lzmodel = with_ye_of_column_or_yefile(lzmodel, modelpath, modelmeta)
    colnames = lzmodel.collect_schema().names()
    weightedcols = [col for col in colnames if col.startswith("X_") or col in {"Ye", "q"}]
    sumcols = [col for col in ("tracercount",) if col in colnames]
    if sourceformatversion == 2:
        lzmodel = lzmodel.with_columns(
            clamped_nuclide_massfrac(col).alias(col) for col in weightedcols if col.startswith("X_")
        )
    dfmodel = (
        add_derived_cols_to_modeldata(lzmodel, modelmeta)
        .select("inputcellid", "rho", "mass_g", *weightedcols, *sumcols)
        .collect()
    )
    dfelem = get_elemabundances_in_cell_order(modelpath, dfmodel)
    dfcontributions = get_gridparticlecontributions_or_none(get_gridcontributions_folder(modelpath))
    if dfcontributions is not None:
        require_contribution_cells_in_model(dfcontributions, dfmodel, modelpath)

    nfirstsmall, nsecondsmall = nfirst // merge, nsecond // merge

    # the first axis varies fastest in the rows of the cells, thus the arrays have the indices [second axis, first axis]
    gridshape = (nsecond, nfirst)
    masses = dfmodel["mass_g"].to_numpy().astype(np.float64).reshape(gridshape)
    masssmall = downscale_cell_sums(masses, merge)
    massweightedmean = functools.partial(downscale_weighted_mean, weights=masses, merge=merge)

    firstid = 0 if formatversion == 2 else 1
    ids = pl.Series("inputcellid", range(firstid, firstid + nfirstsmall * nsecondsmall), dtype=pl.Int32)
    dfsmall = pl.DataFrame({"inputcellid": ids}).with_columns(
        *downscaled_columns(dfmodel, weightedcols, gridshape, massweightedmean),
        *downscaled_columns(dfmodel, sumcols, gridshape, functools.partial(downscale_cell_sums, merge=merge)),
    )
    metasmall = modelmeta | {"formatversion": formatversion, "npts_model": nfirstsmall * nsecondsmall}
    if coordinates == "cylindrical2d":
        xmax = float(modelmeta["vmax_cmps"]) * float(modelmeta["t_model_init_days"]) * day_to_s
        zmin = 0.0 if modelmeta.get("mirror_plane") == "z=0" else -xmax
        rcylwidth = xmax / nfirstsmall
        zwidth = (xmax - zmin) / nsecondsmall
        dfsmall = dfsmall.with_columns(
            pos_rcyl_mid=pl.Series(np.tile((np.arange(nfirstsmall) + 0.5) * rcylwidth, nsecondsmall)),
            pos_z_mid=pl.Series(np.repeat(zmin + (np.arange(nsecondsmall) + 0.5) * zwidth, nfirstsmall)),
        )
        metasmall |= {
            "ncoordgridrcyl": nfirstsmall,
            "ncoordgridz": nsecondsmall,
            "wid_init_rcyl": rcylwidth,
            "wid_init_z": zwidth,
        }
    else:
        metasmall |= {key: modelmeta[key][::merge] for key in edgekeys}

    volumesmall = (
        add_derived_cols_to_modeldata(dfsmall.with_columns(rho=pl.lit(0.0)), metasmall)
        .select("volume")
        .collect()
        .to_series()
        .to_numpy()
    )
    rhosmall = masssmall.ravel() / volumesmall
    dfsmall = dfsmall.with_columns(pl.Series("rho", rhosmall))

    elemcols = [col for col in dfelem.columns if col.startswith("X_")]
    dfelemsmall = pl.DataFrame({"inputcellid": ids}).with_columns(
        downscaled_columns(dfelem, elemcols, gridshape, massweightedmean)
    )
    dfsmall, dfelemsmall, divisioncomment = renormalise_composition(dfsmall, dfelemsmall, formatversion, outputfolder)
    if divisioncomment is not None:
        metasmall["headercommentlines"] = [*modelmeta.get("headercommentlines", []), divisioncomment]

    dfcontributionssmall = None
    if dfcontributions is not None:
        print(
            "  gridcontributions.txt: the mass fraction of a particle in a coarse cell is the mass-weighted mean"
            " of its fractions in the fine cells. The mass of each fine cell is its weight."
        )
        index = pl.int_range(pl.len(), dtype=pl.Int64)
        dfcellmap = dfmodel.select(
            pl.col("inputcellid").cast(pl.Int32),
            "mass_g",
            out_inputcellid=((index % nfirst // merge) + nfirstsmall * (index // nfirst // merge) + firstid).cast(
                pl.Int32
            ),
        ).with_columns(out_mass_g=pl.col("mass_g").sum().over("out_inputcellid"))
        dfcontributionssmall = remap_gridcontributions(dfcontributions, dfcellmap).collect()

    print(
        "  The density of a coarse cell is the sum of its fine cell masses divided by its volume."
        " Composition, Ye, and q use cell mass weights."
    )
    outputfolder.mkdir(exist_ok=True)
    save_modeldata(
        dfsmall, outpath=outputfolder, modelmeta=metasmall, dfelabundances=dfelemsmall, deletecellidfiles=True
    )
    save_or_delete_gridparticlecontributions(dfcontributionssmall, outputfolder)

    if plot:
        firstaxisname, secondaxisname = ("rcyl", "z") if coordinates == "cylindrical2d" else ("r", "cos(theta)")
        rho = dfmodel["rho"].to_numpy().reshape(gridshape)
        plot_downscaled_density(
            (rho, rhosmall.reshape(masssmall.shape)), firstaxisname, secondaxisname, outputfolder, args
        )
    return outputfolder
