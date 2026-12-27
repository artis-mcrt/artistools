"""Resample a 3D ARTIS model onto a coarser Cartesian grid."""

import argparse
import functools
import typing as t
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
import polars.selectors as cs

from artistools.constants import day_to_s
from artistools.inputmodel.core import get_abundances_of_model_cells
from artistools.inputmodel.core import get_gridcontributions_folder
from artistools.inputmodel.core import get_model_file_path
from artistools.inputmodel.core import remap_gridcontributions
from artistools.inputmodel.core import renormalise_composition
from artistools.inputmodel.core import require_no_ye_file_of_earlier_model
from artistools.inputmodel.core import require_valid_cell_densities
from artistools.inputmodel.core import save_modeldata
from artistools.inputmodel.core import scan_initelemabundances
from artistools.inputmodel.core import scan_modeldata
from artistools.inputmodel.core import with_ye_of_column_or_yefile
from artistools.inputmodel.core import with_zero_for_negative_massfracs
from artistools.inputmodel.rprocess_from_trajectory import get_gridparticlecontributions_or_none
from artistools.inputmodel.rprocess_from_trajectory import save_or_delete_gridparticlecontributions
from artistools.misc import get_model_folder
from artistools.misc import require_cartesian3d_model
from artistools.plottools import save_figure
from artistools.plottools import set_mpl_style


def downscale_cell_sums(values: npt.NDArray[np.float64], merge: int) -> npt.NDArray[np.float64]:
    """Sum the values of the cells of a grid over each block, which has merge cells on each axis."""
    # one axis for each sum is 2.5 times faster than one sum over all the axes for 100^3 cells
    for axis, axislength in enumerate(values.shape):
        blockshape = (*values.shape[:axis], axislength // merge, merge, *values.shape[axis + 1 :])
        values = values.reshape(blockshape).sum(axis=axis + 1)
    return values


def downscale_weighted_mean(
    values: npt.NDArray[np.float64], weights: npt.NDArray[np.float64], merge: int
) -> npt.NDArray[np.float64]:
    """Return the weighted mean of the values of the cells of a grid over each block. A block with no weight gives 0.

    A cell with no weight can have the value NaN, e.g. a mass fraction of an empty cell.
    """
    weightedvalues = np.multiply(values, weights, out=np.zeros_like(weights), where=weights > 0.0)
    weightedsums = downscale_cell_sums(weightedvalues, merge)
    weightsums = downscale_cell_sums(weights, merge)
    return np.divide(weightedsums, weightsums, out=np.zeros_like(weightedsums), where=weightsums > 0.0)


def downscaled_columns(
    dfsource: pl.DataFrame,
    cols: Sequence[str],
    gridshape: tuple[int, ...],
    reduce: t.Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
) -> list[pl.Series]:
    """Return one downscaled Series for each named column, with the dtype of the source column.

    gridshape gives the count of the cells on each axis, with the axis that varies fastest in the rows as the last one.
    """
    return [
        pl.Series(col, reduce(dfsource[col].to_numpy().astype(np.float64).reshape(gridshape)).ravel()).cast(
            dfsource.schema[col]
        )
        for col in cols
    ]


def get_downscale_cell_map(
    dfmodel: pl.DataFrame, grid: int, merge: int, finecellvolume: float, firstinputcellid: int
) -> pl.DataFrame:
    """Return the inputcellid and mass_g of each fine cell, and the out_inputcellid and out_mass_g of its coarse cell.

    remap_gridcontributions reads this table. The rows of dfmodel are the fine cells, and x varies fastest. Each fine
    cell has one row, thus a join on inputcellid keeps the row count of the particle contributions.
    """
    smallgrid = grid // merge
    finecellindex = pl.int_range(pl.len(), dtype=pl.Int64)
    coarsecellindex = (
        (finecellindex % grid) // merge
        + smallgrid * ((finecellindex // grid) % grid // merge)
        + smallgrid**2 * (finecellindex // grid**2 // merge)
    )
    return dfmodel.select(
        pl.col("inputcellid").cast(pl.Int32),
        mass_g=pl.col("rho").cast(pl.Float64) * finecellvolume,
        out_inputcellid=(coarsecellindex + firstinputcellid).cast(pl.Int32),
    ).with_columns(out_mass_g=pl.col("mass_g").sum().over("out_inputcellid"))


def require_contribution_cells_in_model(
    dfgridcontributions: pl.DataFrame, dfmodel: pl.DataFrame, modelpath: Path
) -> None:
    """Stop for a gridcontributions.txt with a cellindex that is not a cell id of the model.

    Such a file is of a different model, or its cell ids start at a different number. The remap gives no coarse cell
    to such a row, thus the small model does not get the row.
    """
    dfunknowncells = dfgridcontributions.select(pl.col("cellindex").cast(pl.Int32)).join(
        dfmodel.select(cellindex=pl.col("inputcellid").cast(pl.Int32)), on="cellindex", how="anti"
    )
    if not dfunknowncells.is_empty():
        msg = (
            f"The gridcontributions.txt of {modelpath}: the cellindex of {dfunknowncells.height} of its rows is not a"
            f" cell id of model.txt, e.g. {dfunknowncells['cellindex'].min()}. The cellindex values must be the cell"
            " ids of model.txt"
        )
        raise ValueError(msg)


def get_elemabundances_in_cell_order(modelpath: Path | str, dfmodel: pl.DataFrame) -> pl.DataFrame:
    """Return the element abundances in the cell order of dfmodel, and stop if they do not give each cell one row."""
    dfelemabund = scan_initelemabundances(modelpath=modelpath)
    return get_abundances_of_model_cells(dfelemabund, dfmodel.lazy(), modelpath).sort("inputcellid").collect()


def get_downscale_parent_folder(modelpath: Path | str) -> Path:
    """Return the folder that holds the default output folder of a downscale.

    If the model path names a folder, the function returns that folder. If the model path names a file, e.g. model.txt
    or model_alt.txt.zst, it returns the model folder of the file that the reader of model.txt opens.
    """
    path = Path(modelpath)
    return path if path.is_dir() else get_model_folder(get_model_file_path(path) or path)


def get_downscale_outputfolder(
    modelpath: Path | str, outputgridsize: int, outputfolder: Path | str | None, suffix: t.Literal["^3", "_2d"]
) -> Path:
    """Return the output folder of a downscaled model, which by default is a subfolder of the model folder."""
    if outputfolder is not None:
        return Path(outputfolder)
    return get_downscale_parent_folder(modelpath) / f"downscale_{outputgridsize}{suffix}"


def plot_downscaled_density(
    densities: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    xaxisname: str,
    yaxisname: str,
    outputfolder: Path,
    args: argparse.Namespace | None,
) -> None:
    """Plot the density on a plane of the original grid and of the downscaled grid, with the cell index on each axis.

    densities holds one array [y, x] for each of the two grids.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    set_mpl_style()
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(10.2, 4.8))
    for ax, density, title in zip(axes, densities, ("Original resolution", "Downscaled resolution"), strict=True):
        image = ax.imshow(density, origin="lower")
        cbar = fig.colorbar(image, cax=make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05))
        ax.set_xlabel(f"Cell index of {xaxisname}")
        ax.set_ylabel(f"Cell index of {yaxisname}")
        ax.set_title(title)
        cbar.set_label(r"$\rho$ (g/cm$^3$)")
    fig.tight_layout()
    save_figure(fig, outputfolder / "downscaled_density_diagnostic.png", dpi=300, args=args)


def make_downscaled_3d_grid(
    modelpath: str | Path,
    outputgridsize: int = 50,
    plot: bool = False,
    outputfolder: Path | str | None = None,
    args: argparse.Namespace | None = None,
    formatversion: int | None = None,
) -> Path:
    """Get a 3D model with smallgrid^3 cells from a 3D model with grid^3 cells.

    args gives the options of the diagnostic plot, e.g. --darkmode. formatversion is the format version of the small
    model.txt, and None keeps the version of the model.

    The small model keeps the column Ye of the model. A model with no column Ye gives the electron fractions of its
    Ye.txt to the column Ye of the small model, because Ye.txt has the cells of the model. For a small model of
    version 1, the function stops for a Ye.txt in the output folder, because that file is of a different model.

    The small model gets the gridcontributions.txt of the model with the coarse cells. A model with no
    gridcontributions.txt gives a small model with no such file. Thus the function deletes the file of an earlier
    model in the output folder.
    """
    modelpath = Path(modelpath)

    pldfmodel, modelmeta = scan_modeldata(modelpath)
    require_cartesian3d_model(modelmeta, "The merge of cells to a smaller grid needs", "Give a 3D Cartesian model")
    grid = int(modelmeta["ncoordgridx"])
    if outputgridsize <= 0 or grid % outputgridsize != 0:
        msg = (
            f"The output grid has {outputgridsize} cells on each axis, but this count must divide the {grid} cells on"
            f" each axis of the model in {modelpath}"
        )
        raise ValueError(msg)
    if formatversion is None:
        formatversion = int(modelmeta.get("formatversion", 1))
    outputfolder = get_downscale_outputfolder(modelpath, outputgridsize, outputfolder, "^3")
    if formatversion == 1:
        require_no_ye_file_of_earlier_model(outputfolder, modelpath)
    pldfmodel = with_ye_of_column_or_yefile(pldfmodel, modelpath, modelmeta)
    require_valid_cell_densities(pldfmodel, str(modelpath))
    # save_modeldata also writes Ye, q, and tracercount, thus the downscaled model must keep them
    modelcolnames = pldfmodel.collect_schema().names()
    pldfmodel = with_zero_for_negative_massfracs(pldfmodel, "The downscaled model")
    massweightedcols = [col for col in ("Ye", "q") if col in modelcolnames]
    summedcols = [col for col in ("tracercount",) if col in modelcolnames]
    dfmodel = pldfmodel.select("inputcellid", "rho", cs.starts_with("X_"), *massweightedcols, *summedcols).collect()
    dfelemabund = get_elemabundances_in_cell_order(modelpath, dfmodel)
    dfgridcontributions = get_gridparticlecontributions_or_none(get_gridcontributions_folder(modelpath))
    if dfgridcontributions is not None:
        require_contribution_cells_in_model(dfgridcontributions, dfmodel, modelpath)

    smallgrid = outputgridsize
    merge = grid // smallgrid

    outputfolder.mkdir(exist_ok=True)
    smallmodelfile = outputfolder / "model.txt"

    abundcols = [x for x in dfmodel.columns if x.startswith("X_")]
    elemcolnames = [col for col in dfelemabund.columns if col.startswith("X_")]

    t_model_days = modelmeta["t_model_init_days"]
    vmax = modelmeta["vmax_cmps"]

    # x varies fastest in the rows of the cells, thus the arrays have the indices [z, y, x]
    gridshape = (grid, grid, grid)
    rho = dfmodel["rho"].to_numpy().astype(np.float64).reshape(gridshape)
    rho_small = downscale_cell_sums(rho, merge) / merge**3

    massweightedmean = functools.partial(downscale_weighted_mean, weights=rho, merge=merge)
    blocksum = functools.partial(downscale_cell_sums, merge=merge)

    # Ye and q are per unit mass, thus each block takes the mean over its mass. tracercount counts the
    # trajectories of a cell, thus each block takes the sum
    modelcols_small = [
        *downscaled_columns(dfmodel, [*abundcols, *massweightedcols], gridshape, massweightedmean),
        *downscaled_columns(dfmodel, summedcols, gridshape, blocksum),
    ]

    xmax = vmax * t_model_days * day_to_s
    axispos = -xmax + 2 * xmax * np.arange(smallgrid) / smallgrid
    # the cell ids of format version 2 start at 0
    firstinputcellid = 0 if formatversion == 2 else 1
    inputcellid = pl.Series("inputcellid", range(firstinputcellid, smallgrid**3 + firstinputcellid), dtype=pl.Int32)

    dfmodel_small = pl.DataFrame({
        "inputcellid": inputcellid,
        "pos_x_min": np.tile(axispos, smallgrid**2),
        "pos_y_min": np.tile(np.repeat(axispos, smallgrid), smallgrid),
        "pos_z_min": np.repeat(axispos, smallgrid**2),
        "rho": rho_small.ravel(),
    }).with_columns(modelcols_small)

    dfelemabund_small = pl.DataFrame({"inputcellid": inputcellid}).with_columns(
        downscaled_columns(dfelemabund, elemcolnames, gridshape, massweightedmean)
    )
    dfmodel_small, dfelemabund_small, divisioncomment = renormalise_composition(
        dfmodel_small, dfelemabund_small, formatversion, outputfolder
    )

    dfgridcontributions_small = None
    if dfgridcontributions is not None:
        print(
            "  gridcontributions.txt: the mass fraction of a particle in a coarse cell is the mean of its mass"
            " fractions in the fine cells. The weight of each fine cell is its mass."
        )
        dfcellmap = get_downscale_cell_map(dfmodel, grid, merge, (2 * xmax / grid) ** 3, firstinputcellid)
        dfgridcontributions_small = remap_gridcontributions(dfgridcontributions, dfcellmap).collect()

    modelmeta_small = modelmeta | {
        "formatversion": formatversion,
        "npts_model": smallgrid**3,
        "ncoordgridx": smallgrid,
        "ncoordgridy": smallgrid,
        "ncoordgridz": smallgrid,
    }
    if divisioncomment is not None:
        modelmeta_small["headercommentlines"] = [*modelmeta.get("headercommentlines", []), divisioncomment]

    # a version 1 model also gets abundances.txt, and a version 2 model gets otherstable columns in model.txt
    print("Writing model file")
    # the values of the Ye.txt of the source are in the Ye column, and the prompt names the files of an earlier model
    save_modeldata(
        dfmodel_small,
        outpath=smallmodelfile,
        modelmeta=modelmeta_small,
        dfelabundances=dfelemabund_small,
        deletecellidfiles=True,
    )
    save_or_delete_gridparticlecontributions(dfgridcontributions_small, outputfolder)

    if plot:
        print("Making diagnostic plot")
        # the plane at the middle of the x axis, with z on the horizontal axis
        plot_downscaled_density(
            (rho[:, :, grid // 2].T, rho_small[:, :, smallgrid // 2].T), "z", "y", outputfolder, args
        )

    return outputfolder
