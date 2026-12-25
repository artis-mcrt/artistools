"""Resample a 2D ARTIS model onto a coarser grid."""

import argparse
import typing as t
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from artistools.constants import day_to_s
from artistools.inputmodel.core import add_derived_cols_to_modeldata
from artistools.inputmodel.core import clamped_nuclide_massfrac
from artistools.inputmodel.core import get_gridcontributions_folder
from artistools.inputmodel.core import remap_gridcontributions
from artistools.inputmodel.core import renormalise_composition
from artistools.inputmodel.core import require_no_ye_file_of_earlier_model
from artistools.inputmodel.core import save_modeldata
from artistools.inputmodel.core import scan_initelemabundances
from artistools.inputmodel.core import scan_modeldata
from artistools.inputmodel.core import with_ye_of_column_or_yefile
from artistools.inputmodel.downscale3dgrid import get_downscale_parent_folder
from artistools.inputmodel.downscale3dgrid import require_contribution_cells_in_model
from artistools.inputmodel.rprocess_from_trajectory import delete_gridparticlecontributions
from artistools.inputmodel.rprocess_from_trajectory import get_gridparticlecontributions_or_none
from artistools.inputmodel.rprocess_from_trajectory import save_gridparticlecontributions
from artistools.misc import get_model_coordinates
from artistools.misc import MODEL_EDGE_KEYS
from artistools.plottools import save_figure
from artistools.plottools import set_mpl_style


def get_downscale_2d_outputfolder(modelpath: Path | str, outputgridsize: int, outputfolder: Path | str | None) -> Path:
    """Return the output folder of a downscaled 2D model."""
    if outputfolder is not None:
        return Path(outputfolder)
    return get_downscale_parent_folder(modelpath) / f"downscale_{outputgridsize}_2d"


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
    if formatversion is None:
        formatversion = sourceformatversion
    if coordinates == "spherical2d" and formatversion != 2:
        msg = "A 2D spherical model needs format version 2"
        raise ValueError(msg)
    if modelmeta.get("mirror_plane") == "z=0" and formatversion != 2:
        msg = "A model with a mirror plane needs format version 2"
        raise ValueError(msg)
    outputfolder = get_downscale_2d_outputfolder(modelpath, outputgridsize, outputfolder)
    if formatversion == 1:
        require_no_ye_file_of_earlier_model(outputfolder, modelpath)

    lzmodel = with_ye_of_column_or_yefile(lzmodel, modelpath, modelmeta)
    colnames = lzmodel.collect_schema().names()
    weightedcols = [col for col in colnames if col.startswith("X_") or col in {"Ye", "q"}]
    sumcols = [col for col in ("tracercount",) if col in colnames]
    if sourceformatversion == 2:
        lzmodel = lzmodel.with_columns(
            clamped_nuclide_massfrac(pl.col(col).cast(pl.Float64)) for col in weightedcols if col.startswith("X_")
        )
    dfmodel = (
        add_derived_cols_to_modeldata(lzmodel, modelmeta)
        .select("inputcellid", "rho", "mass_g", *weightedcols, *sumcols)
        .collect()
    )
    dfelem = scan_initelemabundances(modelpath=modelpath).sort("inputcellid").collect()
    if not dfelem["inputcellid"].equals(dfmodel["inputcellid"]):
        msg = f"The element abundances of {modelpath} must give one row for each cell of the model"
        raise ValueError(msg)
    dfcontributions = get_gridparticlecontributions_or_none(get_gridcontributions_folder(modelpath))
    if dfcontributions is not None:
        require_contribution_cells_in_model(dfcontributions, dfmodel, modelpath)

    nfirstsmall, nsecondsmall = nfirst // merge, nsecond // merge

    def blocks(values: npt.NDArray[t.Any]) -> npt.NDArray[t.Any]:
        return values.reshape(nsecondsmall, merge, nfirstsmall, merge)

    masses = blocks(dfmodel["mass_g"].to_numpy())
    masssmall = masses.sum(axis=(1, 3))
    hasmass = masses > 0.0

    def weighted_columns(df: pl.DataFrame, columns: list[str]) -> list[pl.Series]:
        result = []
        for col in columns:
            weighted = np.multiply(blocks(df[col].to_numpy()), masses, out=np.zeros_like(masses), where=hasmass).sum(
                axis=(1, 3)
            )
            values = np.divide(weighted, masssmall, out=np.zeros_like(weighted), where=masssmall > 0)
            result.append(pl.Series(col, values.ravel()).cast(df.schema[col]))
        return result

    firstid = 0 if formatversion == 2 else 1
    ids = pl.Series("inputcellid", range(firstid, firstid + nfirstsmall * nsecondsmall), dtype=pl.Int32)
    dfsmall = pl.DataFrame({"inputcellid": ids}).with_columns(
        *weighted_columns(dfmodel, weightedcols),
        *(pl.Series(col, blocks(dfmodel[col].to_numpy()).sum(axis=(1, 3)).ravel()) for col in sumcols),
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
    dfelemsmall = pl.DataFrame({"inputcellid": ids}).with_columns(weighted_columns(dfelem, elemcols))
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
    if dfcontributionssmall is None:
        delete_gridparticlecontributions(outputfolder)
    else:
        save_gridparticlecontributions(dfcontributionssmall, outputfolder / "gridcontributions.txt")

    if plot:
        import matplotlib.pyplot as plt
        from mpl_toolkits.axes_grid1 import make_axes_locatable

        set_mpl_style()
        firstaxisname, secondaxisname = ("rcyl", "z") if coordinates == "cylindrical2d" else ("r", "cos(theta)")
        fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(10.2, 4.8))
        for ax, density, title in zip(
            axes,
            (dfmodel["rho"].to_numpy().reshape(nsecond, nfirst), rhosmall.reshape(nsecondsmall, nfirstsmall)),
            ("Original resolution", "Downscaled resolution"),
            strict=True,
        ):
            image = ax.imshow(density, origin="lower")
            cbar = fig.colorbar(image, cax=make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05))
            ax.set_xlabel(f"Cell index of {firstaxisname}")
            ax.set_ylabel(f"Cell index of {secondaxisname}")
            ax.set_title(title)
            cbar.set_label(r"$\rho$ (g/cm$^3$)")
        fig.tight_layout()
        save_figure(fig, outputfolder / "downscaled_density_diagnostic.png", dpi=300, args=args)
    return outputfolder
