"""Convert ARTIS output to the file formats used by the HESMA model archive."""

import argparse
import typing as t
from collections.abc import Sequence
from pathlib import Path

import matplotlib.axes as mplax
import polars as pl
import polars.selectors as cs

from artistools.constants import c_ang_per_s
from artistools.lightcurve.viewingangleanalysis import get_viewing_angle_data_filename
from artistools.lightcurve.writebollightcurvedata import get_bol_lc_from_lightcurveout
from artistools.misc import addarg_action
from artistools.misc import addarg_darkmode
from artistools.misc import addarg_data_output
from artistools.misc import addarg_force
from artistools.misc import addarg_legend
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_output
from artistools.misc import addarg_show
from artistools.misc import addarg_timedays
from artistools.misc import addarg_timeminmax
from artistools.misc import addarg_unsupported
from artistools.misc import confirm_overwrite
from artistools.misc import exit_with_error
from artistools.misc import get_filename_part
from artistools.misc import get_model_name
from artistools.misc import get_standard_flag
from artistools.misc import get_viewingdirectionbincount
from artistools.misc import get_vpkt_config
from artistools.misc import match_closest_time
from artistools.misc import output_data
from artistools.misc import parse_cli_args
from artistools.misc import print_warning
from artistools.misc import read_wsv
from artistools.misc import require_action
from artistools.misc import resolve_outputfile
from artistools.misc import split_multitable_dataframe
from artistools.plottools import make_frame_figure
from artistools.plottools import save_figure
from artistools.plottools import set_legend
from artistools.spectra import get_vspecpol_bins_inside_vpkt_window
from artistools.spectra import scan_vspecpol_data


def plot_hesma_spectrum(timeavg: float, axis: mplax.Axes, hesmafile: Path | str) -> pl.DataFrame:
    """Plot a HESMA reference spectrum at the time closest to timeavg, and return the plotted data."""
    hesma_spec = read_wsv(hesmafile, comment_prefix="#").cast(pl.Float64)

    # the header names each column with its time, in a format that the file sets. Thus the lookup takes the
    # name of the column and not a new format of the time
    lambdacolumn, *timecolumns = hesma_spec.columns
    searchtimes = [float(x) for x in timecolumns]
    closest_time = match_closest_time(timeavg, searchtimes)
    timecolumn = timecolumns[searchtimes.index(closest_time)]
    print(timecolumn)

    # Scale distance to 1 Mpc
    dist_mpc = 1e-5  # HESMA specta at 10 pc
    hesma_spec = hesma_spec.with_columns(pl.col(timecolumn) * dist_mpc**2)  # refspecditance Mpc / 1 Mpc ** 2

    label = f"HESMA {Path(hesmafile).stem}"
    axis.plot(hesma_spec[lambdacolumn], hesma_spec[timecolumn], label=label)

    return hesma_spec.select(
        pl.lit(label).alias("label"),
        pl.col(lambdacolumn).alias("lambda_angstroms"),
        pl.col(timecolumn).alias("f_lambda"),
    )


def plothesmaresspec(ax: mplax.Axes, specfiles: Sequence[Path | str], timedays: float) -> pl.DataFrame:
    """Plot each direction bin of each HESMA direction-resolved spectrum file at the time closest to timedays.

    A file holds one table for each direction bin. The first row of each table gives the time of each spectrum
    column, thus the file sets the times and the number of tables. The function returns the plotted data.
    """
    plottedtables = []
    for specfilename in specfiles:
        specdata = read_wsv(specfilename, has_header=False, comment_prefix="#").cast(pl.Float64)

        res_specdata = {dirbin: pldf.collect() for dirbin, pldf in split_multitable_dataframe(specdata).items()}

        searchtimes = list(res_specdata[0].row(0)[1:])
        closest_time = match_closest_time(timedays, searchtimes)
        timecolumnindex = searchtimes.index(closest_time) + 1
        print(f"{specfilename}: the spectrum at {closest_time} d is closest to {timedays} d")

        # 1e-5 rescales 10 pc to 1 Mpc
        for dirbin, dftable in res_specdata.items():
            wavelengths = dftable[:, 0].slice(1)
            fluxes = dftable[:, timecolumnindex].slice(1) * (1e-5) ** 2
            label = f"{Path(specfilename).stem} {dirbin}"
            ax.plot(wavelengths, fluxes, label=label)
            plottedtables.append(
                pl.DataFrame({"lambda_angstroms": wavelengths, "f_lambda": fluxes}).with_columns(label=pl.lit(label))
            )

    return pl.concat(plottedtables)


def make_hesma_vspecfiles(modelpath: Path, outputfile: Path) -> None:
    """Write each virtual packet spectrum of a model in HESMA format.

    vpkt.txt names one observer direction for each group of nspectraperobs spectra. The spectra of one
    observer differ in the opacity that ARTIS excluded, thus the label names the direction and the opacity choice.
    """
    modelname = get_model_name(modelpath)
    vpkt_config = get_vpkt_config(modelpath)
    nspectraperobs = vpkt_config["nspectraperobs"]
    vspecindexes = list(range(vpkt_config["nobsdirections"] * nspectraperobs))
    angle_names = []
    for vspecindex in vspecindexes:
        obsdirindex, opacchoiceindex = divmod(vspecindex, nspectraperobs)
        # two observers can have the same cos(theta)
        angle_name = (
            f"cos(theta) = {vpkt_config['cos_theta'][obsdirindex]}, phi = {vpkt_config['phi'][obsdirindex]} deg"
        )
        if nspectraperobs > 1:
            angle_name += f", opacity choice {opacchoiceindex}"
        angle_names.append(angle_name)

    # a bin outside the window of vpkt.txt has no flux, and a bin across an edge has too low a flux. The test comes
    # before the file opens, thus a stop leaves an existing file as it was
    insidebintimes = []
    for vspecindex, angle_name in zip(vspecindexes, angle_names, strict=True):
        allbintimes = scan_vspecpol_data(vspecindex=vspecindex, modelpath=modelpath)["I"].collect_schema().names()[1:]
        insidebins = get_vspecpol_bins_inside_vpkt_window([float(time) for time in allbintimes], vpkt_config)
        if not insidebins:
            exit_with_error(
                f"No time bin of the virtual packets of {angle_name} lies fully inside the time window"
                f" {vpkt_config['initial_time']} to {vpkt_config['final_time']} days of vpkt.txt",
                "Make the time window of vpkt.txt wider than one time bin",
            )
        if len(insidebins) < len(allbintimes):
            print_warning(
                f"The file leaves out {len(allbintimes) - len(insidebins)} time bins of {angle_name}, because they"
                " are not fully inside the time window of vpkt.txt"
            )
        insidebintimes.append([allbintimes[index] for index in insidebins])

    with outputfile.open("w", encoding="utf-8") as fout:
        fout.write(
            f"# File contains spectra at observer angles {angle_names} for Model {modelname}.\n# A header line"
            " containing spectra time is repeated at the beginning of each observer angle. Column 0 gives wavelength."
            " \n# Spectra are at a distance of 10 pc."
            "\n"
        )

        for vspecindex, angle_name, timearray in zip(vspecindexes, angle_names, insidebintimes, strict=True):
            print(angle_name)
            vspecdata = scan_vspecpol_data(vspecindex=vspecindex, modelpath=modelpath)["I"].collect()
            vspecdata = (
                vspecdata
                .sort("nu", descending=True)
                .with_columns(lambda_angstroms=c_ang_per_s / pl.col("nu"))
                .with_columns(
                    # scale to 10 pc with the factor (1 Mpc / 10 pc) ** 2
                    pl.col(time) * pl.col("nu") / pl.col("lambda_angstroms") * 100000.0**2
                    for time in timearray
                )
                .select(pl.col("lambda_angstroms").alias("0"), *timearray)
            )

            vspecdata.write_csv(fout, separator=" ")


def make_hesma_bol_lightcurve(modelpath: Path, outputfile: Path, timemin: float, timemax: float) -> None:
    """UVOIR bolometric light curve (angle-averaged)."""
    lightcurvedataframe = get_bol_lc_from_lightcurveout(modelpath)
    print(lightcurvedataframe)
    lightcurvedataframe = lightcurvedataframe.filter((pl.col("time") > timemin) & (pl.col("time") < timemax))

    lightcurvedataframe.write_csv(outputfile, separator=" ", include_header=False)


def get_width_luminosity_filename(modelname: str) -> str:
    """Return the name of the width-luminosity file of a model, with a _ in place of each / of the model name."""
    return f"{get_filename_part(modelname)}_width-luminosity.dat"


def make_hesma_peakmag_dm15_dm40(
    band: str, pathtofiles: Path, modelname: str, outpath: Path, dm40: bool = False
) -> None:
    """Write a HESMA-format file of peak magnitude and decline rate per direction bin.

    plotlightcurves writes one row for each selected direction bin, in the columns dirbin,
    peak_mag_polyfit, risetime_polyfit, and deltam15_polyfit. --include-delta-m40 adds the column
    deltam40_polyfit to that same file.
    """
    # plotlightcurves writes the file under this name, with a _ in place of each / of the band and of the model name
    viewinganglefilename = get_viewing_angle_data_filename(band, modelname)
    # plotlightcurves --plotvspecpol writes the fits of the virtual observers to a separate file
    observermodelname = f"{modelname}_vpkt"
    observerfilename = get_viewing_angle_data_filename(band, observermodelname)
    if (pathtofiles / observerfilename).is_file():
        if (pathtofiles / viewinganglefilename).is_file():
            print_warning(
                f"{pathtofiles} also holds the fits of the virtual observers in {observerfilename}."
                f" To read them, give {get_standard_flag('-modelname')} {observermodelname}"
            )
        else:
            viewinganglefilename = observerfilename
    print(f"Reading {pathtofiles / viewinganglefilename}")
    dfviewingangle = read_wsv(pathtofiles / viewinganglefilename, comment_prefix="#")
    columns = dfviewingangle.columns

    if "peak_mag_polyfit" not in columns:
        exit_with_error(
            f"{viewinganglefilename} holds no peak_mag_polyfit column",
            "Write the file again with plotlightcurves --save-viewing-angle-peakmag-risetime-delta-m15-to-file",
        )

    # a file of the current version names the bin of each row. An older file holds no dirbin column, and
    # the row number is the bin only in a file of every bin
    if "dirbin" not in columns and dfviewingangle.height != get_viewingdirectionbincount():
        exit_with_error(
            f"{viewinganglefilename} holds no dirbin column, and its {dfviewingangle.height} rows are not every bin",
            "Write the file again with plotlightcurves --save-viewing-angle-peakmag-risetime-delta-m15-to-file",
        )
    outdata = {
        "peakmag": dfviewingangle["peak_mag_polyfit"],
        "dm15": dfviewingangle["deltam15_polyfit"],
        "angle_bin": dfviewingangle["dirbin"] if "dirbin" in columns else pl.Series(range(dfviewingangle.height)),
    }
    if dm40:
        if "deltam40_polyfit" not in columns:
            exit_with_error(
                f"{viewinganglefilename} holds no deltam40 column",
                "Run plotlightcurves with --include-delta-m40, then run this action again",
            )
        outdata["dm40"] = dfviewingangle["deltam40_polyfit"]

    outdataframe = pl.DataFrame(outdata).with_columns(cs.float().round(4))
    outdataframe.write_csv(outpath / get_width_luminosity_filename(modelname), separator=" ", null_value="nan")


def plot_hesma_peakmag_dm15_dm40(pathtofiles: Path | str, args: argparse.Namespace, outputfile: Path | str) -> None:
    """Plot peak magnitude against dm15 for every width-luminosity file in a folder."""
    # the folder can also hold the viewing angle files that widthluminosity reads, and a figure of an earlier command
    filepaths = sorted(Path(pathtofiles).glob("*_width-luminosity.dat"))
    if not filepaths:
        exit_with_error(
            f"{pathtofiles} holds no *_width-luminosity.dat file", "Make the files with the widthluminosity action"
        )
    fig, axesgrid = make_frame_figure()
    axis = axesgrid[0][0]
    plottedtables = []
    for filepath in filepaths:
        print(f"Reading {filepath}")
        dfwidthlum = read_wsv(filepath).cast(pl.Float64)
        axis.scatter(dfwidthlum["dm15"], dfwidthlum["peakmag"], label=filepath.stem)
        plottedtables.append(dfwidthlum.select("dm15", "peakmag").with_columns(label=pl.lit(filepath.stem)))

    axis.invert_yaxis()
    axis.set_xlabel(r"$\Delta m_{15}$")
    axis.set_ylabel("Peak magnitude")
    set_legend(axis, args)

    output_data(args, {"": pl.concat(plottedtables)}, outputfile)
    save_figure(fig, outputfile, args=args)


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_legend(parser)
    addarg_darkmode(parser)
    addarg_action(
        parser,
        choices=[
            "vspecfiles",
            "bollightcurve",
            "widthluminosity",
            "plotwidthluminosity",
            "plotspectrum",
            "plotresspec",
        ],
        helptext=(
            "vspecfiles: write virtual packet spectra in HESMA format."
            " bollightcurve: write the angle-averaged bolometric light curve."
            " widthluminosity: build a peak magnitude/dm15 file from viewing angle data."
            " plotwidthluminosity: plot peak magnitude against dm15 for a folder of those files."
            " plotspectrum/plotresspec: plot a HESMA reference spectrum file"
        ),
    )
    addarg_modelpath(parser, positional=True, helptext="Path of the ARTIS model (vspecfiles, bollightcurve)")
    addarg_output(parser, kind="folder", helptext="The folder for the output files", default=Path())
    addarg_force(parser)
    # not -outputfile/-o, because addarg_outputpath above already claims -o for the folder
    parser.add_argument(
        "-plotfile", type=Path, help="Path for the plot. Default: hesma_<action>.pdf in the folder of --outputfile"
    )
    addarg_show(parser)
    addarg_data_output(parser)
    addarg_timeminmax(parser)
    # --explain reads this value, because the command selects the exact days of the user
    parser.set_defaults(clamptimerange=False)
    parser.add_argument(
        "-hesmafile", type=Path, nargs="+", help="HESMA spectrum file(s) to plot (plotspectrum, plotresspec)"
    )
    addarg_timedays(
        parser,
        kind="float",
        helptext="Time in days to plot. Each file gives its closest time (plotspectrum, plotresspec)",
    )
    # this command selects a time in days alone, thus -timestep must give a message and not "-t imestep"
    addarg_unsupported(parser, "-timestep", "-ts", instead="-timedays")
    parser.add_argument("-band", default="B", help="Filter band of the viewing angle data (widthluminosity)")
    parser.add_argument("-modelname", help="Model name in the viewing angle filenames (widthluminosity)")
    parser.add_argument(
        "-pathtofiles", type=Path, help="The folder of viewing angle data (widthluminosity, plotwidthluminosity)"
    )
    parser.add_argument(
        "--dm40",
        action="store_true",
        help="Also write the deltam40_polyfit values of the viewing angle file as the dm40 column (widthluminosity)",
    )


def require(value: t.Any, argname: str, action: str) -> t.Any:
    """Return value, or exit with a message naming the argument the action needs."""
    if value is None:
        exit_with_error(f"{action} requires {get_standard_flag(argname)}")

    return value


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Convert ARTIS output to the file formats used by the HESMA model archive."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    require_action(args)

    outputpath = Path(args.outputfile)
    # each plot action saves a file, and --show opens it in a window first
    plotfile = resolve_outputfile(args.plotfile or outputpath, f"hesma_{args.action}.pdf")

    if args.action == "vspecfiles":
        modelpath = require(args.modelpath, "-modelpath", args.action)
        outputfile = outputpath / f"{get_filename_part(get_model_name(modelpath))}_vspec_res.dat"
        confirm_overwrite([outputpath], (outputfile.name,), force=args.force)
        make_hesma_vspecfiles(modelpath, outputfile)

    elif args.action == "bollightcurve":
        modelpath = require(args.modelpath, "-modelpath", args.action)
        outputfile = outputpath / f"doubledet_2021_{get_filename_part(get_model_name(modelpath))}.dat"
        confirm_overwrite([outputpath], (outputfile.name,), force=args.force)
        make_hesma_bol_lightcurve(
            modelpath,
            outputfile,
            require(args.timemin, "-timemin", args.action),
            require(args.timemax, "-timemax", args.action),
        )

    elif args.action == "widthluminosity":
        modelname = require(args.modelname, "-modelname", args.action)
        confirm_overwrite([outputpath], (get_width_luminosity_filename(modelname),), force=args.force)
        make_hesma_peakmag_dm15_dm40(
            args.band, require(args.pathtofiles, "-pathtofiles", args.action), modelname, outputpath, dm40=args.dm40
        )

    elif args.action == "plotwidthluminosity":
        plot_hesma_peakmag_dm15_dm40(require(args.pathtofiles, "-pathtofiles", args.action), args, plotfile)

    else:
        hesmafiles = require(args.hesmafile, "-hesmafile", args.action)
        timedays = require(args.timedays, "-timedays", args.action)
        fig, axesgrid = make_frame_figure()
        axis = axesgrid[0][0]
        plotteddata = (
            pl.concat([plot_hesma_spectrum(timedays, axis, hesmafile) for hesmafile in hesmafiles])
            if args.action == "plotspectrum"
            else plothesmaresspec(axis, hesmafiles, timedays)
        )
        axis.set_xlabel(r"Wavelength ($\mathrm{{\AA}}$)")
        axis.set_ylabel(r"F$_\lambda$ at 1 Mpc [erg/s/cm$^2$/$\mathrm{{\AA}}$]")
        set_legend(axis, args)
        output_data(args, {"": plotteddata}, plotfile)
        save_figure(fig, plotfile, args=args)
