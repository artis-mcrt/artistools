"""Measure and plot how peak magnitude, rise time, and decline rate vary with viewing angle."""

import argparse
import itertools
import math
import typing as t
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path

import matplotlib.axes as mplax
import numpy as np
import numpy.typing as npt
import polars as pl
from matplotlib.legend_handler import HandlerTuple

from artistools.lightcurve.core import FILTERNAME_ALIASES
from artistools.lightcurve.core import find_lightcurve_file
from artistools.lightcurve.core import generate_band_lightcurve_data
from artistools.lightcurve.core import get_band_lightcurve
from artistools.lightcurve.core import get_filename_part
from artistools.lightcurve.core import get_phillips_relation_data
from artistools.lightcurve.core import get_valid_range_days
from artistools.lightcurve.core import print_band_integration_method
from artistools.lightcurve.core import scan_lightcurve
from artistools.misc import add_help_note
from artistools.misc import exit_with_error
from artistools.misc import folder_holds_match
from artistools.misc import get_costhetabin_phibin_labels
from artistools.misc import get_dirbin_definitions
from artistools.misc import get_dirbins
from artistools.misc import get_model_logname
from artistools.misc import get_model_name
from artistools.misc import get_series_label
from artistools.misc import get_viewingdirection_phibincount
from artistools.misc import is_in_range
from artistools.misc import match_closest_time
from artistools.misc import output_data
from artistools.misc import path_is_file
from artistools.misc import print_detail
from artistools.misc import print_warning
from artistools.misc import read_wsv
from artistools.misc import resolve_modelpath
from artistools.misc import resolve_outputfile
from artistools.plottools import get_viewinganglecolor_for_colorbar
from artistools.plottools import invert_magnitude_yaxis
from artistools.plottools import make_colorbar_viewingangles
from artistools.plottools import make_colorbar_viewingangles_colormap
from artistools.plottools import make_frame_figure
from artistools.plottools import save_figure
from artistools.plottools import set_axis_properties
from artistools.plottools import set_legend
from artistools.plottools import set_plot_title


def get_band_time_range_days(
    validrange_days: tuple[float | None, float | None], args: argparse.Namespace
) -> tuple[float | None, float | None] | None:
    """Return the time range of the band light curves of a model with the valid range validrange_days.

    get_valid_range_days gives the valid range of the arrival times. The time range is the part of --timemin to
    --timemax inside the valid range, as on the plot of the luminosity. Outside the valid range, the light from a part
    of the ejecta does not reach the observer. --plotinvalidpart gives the range of --timemin and --timemax. None shows
    that the range holds no time.
    """
    validstart_days, validend_days = validrange_days
    if args.plotinvalidpart:
        return args.timemin, args.timemax

    if validstart_days is not None and validend_days is not None:
        timemin = validstart_days if args.timemin is None else max(args.timemin, validstart_days)
        timemax = validend_days if args.timemax is None else min(args.timemax, validend_days)
        if timemin <= timemax:
            return timemin, timemax

    return None


def generate_band_lightcurve_data_for_args(
    modelpath: Path | str,
    filternames: Sequence[str],
    dirbin: int,
    args: argparse.Namespace,
    timerange_days: tuple[float | None, float | None] | None,
) -> dict[str, list[tuple[float, float]]]:
    """Return the band magnitudes of generate_band_lightcurve_data in a time range, with the options of the command.

    get_band_time_range_days gives the time range. A range of None holds no time. Without --plotinvalidpart, a range
    with no time of the model gives a warning and no point, as on the plot of the luminosity.
    """
    bandpoints: dict[str, list[tuple[float, float]]] = (
        generate_band_lightcurve_data(
            Path(modelpath),
            filternames,
            dirbin=dirbin,
            vpkt_observers=bool(args.plotvspecpol),
            timemin=timerange_days[0],
            timemax=timerange_days[1],
            average_over_phi=args.average_over_phi_angle,
            average_over_theta=args.average_over_theta_angle,
        )
        if timerange_days is not None
        else {filtername: [] for filtername in filternames}
    )
    if not args.plotinvalidpart and not any(bandpoints.values()):
        print_warning(
            f"The bands of {get_model_logname(modelpath)} have no time in the valid range of the arrival times that is"
            " also in the time range of the command. --plotinvalidpart also takes the times outside the valid range"
        )
    return bandpoints


def get_fit_time_range_days(modelpath: Path | str, args: argparse.Namespace) -> tuple[float | None, float | None]:
    """Return the time range of get_band_time_range_days for a fit.

    A fit needs points, thus a range that holds no time raises ValueError, and the fit does not start.
    """
    timerange_days = get_band_time_range_days(get_valid_range_days(Path(modelpath)), args)
    if timerange_days is None:
        msg = f"The fit of {get_model_logname(modelpath)} has no point in the valid range of the arrival times"
        raise add_help_note(
            ValueError(msg),
            "Give a time range inside the valid range. --plotinvalidpart also fits the times outside the valid range",
        )
    return timerange_days


def parse_directionbin_args(modelpath: Path | str, args: argparse.Namespace) -> tuple[Sequence[int], dict[int, str]]:
    """Return the direction bins selected by args, and a label for each of them."""
    modelpath = Path(modelpath)
    viewing_angle_data_exists = args.frompackets or folder_holds_match(modelpath, "*_res.out*")
    dirbins: list[int] = []
    if args.plotvspecpol and path_is_file(modelpath / "vpkt.txt"):
        dirbins = args.plotvspecpol
    elif args.plotviewingangle and args.plotviewingangle[0] == -2 and viewing_angle_data_exists:
        dirbins = get_dirbins(
            average_over_phi=args.average_over_phi_angle, average_over_theta=args.average_over_theta_angle
        )
    elif args.plotviewingangle and viewing_angle_data_exists:
        dirbins = args.plotviewingangle
    else:
        if args.plotviewingangle and args.plotviewingangle != [-1]:
            print_warning(
                f"{get_model_logname(modelpath)} holds no direction-resolved file (*_res.out), thus the plot shows the"
                " angle average in place of the direction bins of --plotviewingangle"
            )
        dirbins = [-1]

    dirbin_definition = get_dirbin_definitions(
        modelpath,
        dirbins,
        vpkt_observers=bool(args.plotvspecpol),
        average_over_phi=args.average_over_phi_angle,
        average_over_theta=args.average_over_theta_angle,
        usedegrees=args.usedegrees,
    )

    return dirbins, dirbin_definition


def wants_angle_averaged_data(args: argparse.Namespace) -> bool:
    """Return whether the command-line arguments ask for the angle-averaged peak magnitude data."""
    return bool(
        args.save_angle_averaged_peakmag_risetime_delta_m15_to_file
        or args.make_viewing_angle_peakmag_risetime_scatter_plot
        or args.make_viewing_angle_peakmag_delta_m15_scatter_plot
    )


def get_viewing_angle_data_folder(args: argparse.Namespace) -> Path:
    """Return the folder that holds the files of the viewing angle data, which -o names."""
    return resolve_outputfile(args.outputfile, "viewingangledata.txt").parent


def get_viewing_angle_data_names(modelpaths: Sequence[Path | str]) -> list[str]:
    """Return the name of each model in the names of its viewing angle data files.

    A model takes its model name. Two folders with one model name also take the last parts of their paths that differ,
    e.g. "model (run1)", thus each model writes its own files. A later run with the same models then finds the same
    files. Folders of one folder name leave that name out, and a plotlabel.txt can give one name to sibling folders.
    """
    modelnames = [get_model_name(modelpath) for modelpath in modelpaths]
    datanames = list(modelnames)
    for modelname in set(modelnames):
        indices = [index for index, name in enumerate(modelnames) if name == modelname]
        folders = [resolve_modelpath(modelpaths[index]) for index in indices]
        # one folder given two times gives the same data two times, thus it needs no other name
        if len(set(folders)) < 2:
            continue
        # the folder name is the model name when the folders have no plotlabel.txt, thus it says nothing then
        hasonefoldername = len({folder.name for folder in folders}) == 1
        reversedparents = [(folder.parent if hasonefoldername else folder).parts[::-1] for folder in folders]
        depth = next(
            (
                depth
                for depth in range(1, max(len(parts) for parts in reversedparents) + 1)
                if len({parts[:depth] for parts in reversedparents}) == len(set(folders))
            ),
            max(len(parts) for parts in reversedparents),
        )
        for index, parts in zip(indices, reversedparents, strict=True):
            datanames[index] = f"{modelname} ({'/'.join(parts[:depth][::-1])})"
    return datanames


def get_viewing_angle_data_filename(band_name: str, modelname: str, args: argparse.Namespace | None = None) -> str:
    """Return the name of the file that holds the peak magnitudes of each direction bin of one band and one model.

    The fits of an average over an angle get their own file. Thus they do not replace the fits of the direction bins,
    which take a long time.
    """
    average = ""
    if args is not None and args.average_over_phi_angle:
        average = "_phiaverage"
    elif args is not None and args.average_over_theta_angle:
        average = "_thetaaverage"
    return f"{get_filename_part(band_name)}band_{get_filename_part(modelname)}{average}_viewing_angle_data.txt"


def write_fit_table(args: argparse.Namespace, dftable: pl.DataFrame, datafile: Path, outputformat: str | None) -> None:
    """Write a table of the light curve fits, which a flag of its own asks for and not --write-data."""
    output_data(
        argparse.Namespace(**(vars(args) | {"write_data": True, "print_data": False, "output_format": outputformat})),
        {"": dftable},
        datafile,
    )


def save_viewing_angle_data_for_plotting(
    band_name: str,
    modelname: str,
    dirbins: Sequence[int],
    fits: Sequence[Mapping[str, float]],
    args: argparse.Namespace,
) -> None:
    """Write one model's per-direction-bin peak magnitude, rise time, and decline rate to a text file."""
    # the first column names the direction bin of each row, thus a later plot needs no -plotviewingangle
    columns: dict[str, Sequence[float]] = {"dirbin": list(dirbins)} | {
        key: [fit[key] for fit in fits] for key in fits[0]
    }
    datafile = get_viewing_angle_data_folder(args) / get_viewing_angle_data_filename(band_name, modelname, args)
    # the scatter plots and hesma_scripts read this file as text, thus it stays text for each --output-format
    write_fit_table(args, pl.DataFrame(columns), datafile, outputformat=None)


def write_viewing_angle_data(
    band_name: str, modelnames: list[str], angleaveragedfits: Sequence[Mapping[str, float]], args: argparse.Namespace
) -> None:
    """Write the angle-averaged peak magnitude, rise time, and decline rate of every model to a text file."""
    if wants_angle_averaged_data(args):
        write_fit_table(
            args,
            pl.DataFrame({
                "object": modelnames,
                f"{band_name}_band_risetime": [fit["risetime_polyfit"] for fit in angleaveragedfits],
                f"{band_name}_band_peakmag": [fit["peak_mag_polyfit"] for fit in angleaveragedfits],
                f"{band_name}_band_deltam15": [fit["deltam15_polyfit"] for fit in angleaveragedfits],
            }),
            get_viewing_angle_data_folder(args)
            / (
                f"{get_filename_part(band_name)}band_{get_filename_part(modelnames[0])}"
                "_angle_averaged_all_models_data.txt"
            ),
            outputformat=args.output_format,
        )


def has_fit(magnitudes: npt.NDArray[np.floating]) -> bool:
    """Return True if the Gaussian process can fit the light curve.

    The variance of the magnitudes sets the amplitude of the kernel. A variance of zero gives the mean of the
    Gaussian process, which is 0 mag, at each time.
    """
    return len(magnitudes) > 0 and bool(np.ptp(magnitudes) > 0.0)


def get_std_of_fits(values: npt.NDArray[np.floating]) -> float:
    """Return the standard deviation of the fits of the direction bins, or NaN if no direction bin has a fit.

    A direction bin with no flux in the band has a NaN fit, which the standard deviation leaves out.
    """
    finitevalues = values[np.isfinite(values)]
    return float(np.std(finitevalues)) if finitevalues.size else math.nan


def calculate_peak_time_mag_deltam15(
    time: Sequence[float],
    magnitude: npt.NDArray[np.floating],
    modelname: str,
    angle: int,
    key: str,
    args: argparse.Namespace,
) -> dict[str, float]:
    """Return the fitted peak magnitude, rise time, and delta m15 of a band, and delta m40 with --include-delta-m40.

    A light curve with no point, e.g. of a direction bin with no flux in the band, has no fit. A light curve with no
    change of magnitude, e.g. with one point, also has no fit. Each value is then NaN.
    """
    if args.timemin is None or args.timemax is None:
        exit_with_error(
            "The peak time, the rise time and delta m15 need a time range for the fit", "Give --timemin and --timemax"
        )
    if not has_fit(magnitude):
        pointstext = {0: "no point", 1: "one point"}.get(len(time), f"{len(time)} points with the same magnitude")
        print_warning(
            f"The {key} light curve of {modelname} (direction bin {angle}) has {pointstext}, thus it has no fit"
        )
        fitkeys = ["peak_mag_polyfit", "risetime_polyfit", "deltam15_polyfit"]
        return dict.fromkeys([*fitkeys, "deltam40_polyfit"] if args.include_delta_m40 else fitkeys, math.nan)

    print_warning(
        "Both methods that can be used to fit model light curves to get "
        "light curve parameters (rise, decline, peak) can be impacted by how much "
        "of the light curve is being fitted. It is safest to experiment with the  "
        "timemin and timemax args which set the region of the light curve fitted. "
        "The --test-viewing-angle-fit flag will allow you to check the fitting is "
        "behaving as expected. In general fitting over a smaller region of the    "
        "light curve tends to produce better fits."
    )
    fxfit, xfit = lightcurve_polyfit(time, magnitude, fitwhitenoise=args.fit_white_noise)

    arr_xfit = np.asarray(xfit, dtype=float)
    tmax_polyfit = float(arr_xfit[np.argmin(fxfit)])
    peakmag_polyfit = float(np.min(fxfit))

    def index_of_days_after_peak(days: float) -> int:
        """Return the index of the fitted point closest to days after peak, warning if the fit stops short.

        Searching for an exact float match instead would leave the index unset whenever the requested time did
        not land precisely on a fitted point.
        """
        index = int(np.abs(arr_xfit - (tmax_polyfit + days)).argmin())
        if arr_xfit[-1] < tmax_polyfit + days:
            print_warning(
                f"The fitted range ends at {arr_xfit[-1]:.1f} d, which is before {days:.0f} d after the"
                f" peak at {tmax_polyfit:.1f} d. deltam{days:.0f} is really the decline to"
                f" {arr_xfit[-1] - tmax_polyfit:.1f} d after peak. Widen --timemax to cover the full range."
            )
        return index

    index_after_15_days = index_of_days_after_peak(15)
    time_after15days_polyfit = float(arr_xfit[index_after_15_days])
    mag_after15days_polyfit = fxfit[index_after_15_days]

    print(f"{key}_max polyfit = {peakmag_polyfit} at time = {tmax_polyfit}")
    # a decline rate is the magnitude after the peak minus the peak magnitude, thus it is positive for a fainter source
    deltam15_polyfit = mag_after15days_polyfit - peakmag_polyfit
    print(f"deltam15 polyfit = {deltam15_polyfit}")

    # the keys are the columns of the viewing angle data file, in the order of the file
    fit = {"peak_mag_polyfit": peakmag_polyfit, "risetime_polyfit": tmax_polyfit, "deltam15_polyfit": deltam15_polyfit}
    if args.include_delta_m40:
        fit["deltam40_polyfit"] = fxfit[index_of_days_after_peak(40)] - peakmag_polyfit
        print(f"deltam40 polyfit = {fit['deltam40_polyfit']}")

    # Plotting the lightcurves for all viewing angles specified in the command line along with the
    # polynomial fit and peak mag, risetime to peak and delta m15 marked on the plots to check the
    # fit is working correctly
    if args.test_viewing_angle_fit:
        make_plot_test_viewing_angle_fit(
            time,
            magnitude,
            xfit,
            fxfit,
            key,
            mag_after15days_polyfit,
            tmax_polyfit,
            time_after15days_polyfit,
            modelname,
            angle,
            args,
        )

    return fit


def print_lightcurve_fit_method(fitwhitenoise: bool) -> None:
    """Print the method of the fit that gives the peak, the rise time, and delta m15 of each light curve.

    With fitwhitenoise, stop if george is not available. The callers call this function before they read the light
    curves, thus the error comes before the slow reads.
    """
    import importlib.util

    if fitwhitenoise and importlib.util.find_spec("george") is None:
        exit_with_error(
            "--fit-white-noise fits the white noise of a Gaussian process, and the polynomial fit has no noise",
            "Install george or remove --fit-white-noise. Some versions of Python have no package of george",
        )
    methodtext = (
        "The variance of a white noise is a free parameter of the fit (--fit-white-noise)"
        if fitwhitenoise
        else "The error of each point is 1 % of its magnitude. --fit-white-noise fits the noise in its place."
        " Without george, a polynomial of degree 10 is the fit"
    )
    print_detail(
        "The fit of each light curve is a Gaussian process (george) with a Matern-3/2 kernel, with the maximum"
        f" likelihood. {methodtext}"
    )


def lightcurve_polyfit(
    time: Sequence[float], magnitude: npt.NDArray[np.floating], *, fitwhitenoise: bool
) -> tuple[t.Any, t.Any]:
    """Return a smooth fit to a band light curve, as (fitted magnitudes, times) in that order.

    Note the fitted values come first, not the times. The fit uses a george Gaussian process with a Matern-3/2
    kernel. Without george, the fit is a polynomial. The error of each point is 1 % of its
    magnitude. With fitwhitenoise, the fit takes no such error. It fits the variance of a white noise together with
    the parameters of the kernel.
    """
    try:
        import george

        # scipy is not a direct dependency of artistools, but george depends on it. Import it here
        # so a george install without scipy also falls back to the polynomial fit.
        import scipy.optimize as op

    except ModuleNotFoundError:
        if fitwhitenoise:
            exit_with_error(
                "--fit-white-noise fits the white noise of a Gaussian process, and the polynomial fit has no noise",
                "Install george or remove --fit-white-noise. Some versions of Python have no package of george",
            )
        print_warning(
            "Could not find 'george' module, falling back to polynomial fit."
            " WARNING: polynomial fit method is sensitive to the degrees of freedom used in the polynomial fit. "
            "Therefore, it is important to check which degree of freedom used in the polynomial provides the best fit"
            " using the --test-viewing-angle-fit flag"
        )
        zfit = np.polyfit(x=time, y=magnitude, deg=10)
        # the fit has no meaning outside the data, thus this range is the range of the data, as in the george branch
        xfit = np.linspace(min(time), max(time), num=1000)

        # Taking line_min and line_max from the limits set for the lightcurve being plotted
        # polynomial with 10 degrees of freedom used here but change as required if it improves the fit
        fxfit = np.poly1d(zfit)
        pred = fxfit(xfit)
    else:
        from george import kernels

        kernel = np.var(magnitude) * kernels.Matern32Kernel(10)
        pointerrors = np.abs(magnitude) * 0.01
        if fitwhitenoise:
            # george takes the logarithm of the variance. The start is the variance of the error without the option
            gp = george.GP(kernel, white_noise=float(np.log(np.mean(pointerrors**2))), fit_white_noise=True)
        else:
            gp = george.GP(kernel)

        # Define the objective function (negative log-likelihood in this case).
        def nll(p: npt.NDArray[np.floating]) -> float:
            gp.set_parameter_vector(p)
            ll = gp.log_likelihood(magnitude, quiet=True)
            return -ll if np.isfinite(ll) else 1e25

        # And the gradient of the objective function.
        def grad_nll(p: npt.NDArray[np.floating]) -> t.Any:
            gp.set_parameter_vector(p)
            return -gp.grad_log_likelihood(magnitude, quiet=True)

        # You need to compute the GP once before starting the optimization.
        if fitwhitenoise:
            gp.compute(time)
        else:
            gp.compute(time, yerr=pointerrors)  # pyright: ignore[reportArgumentType]

        # Run the optimization routine.
        p0 = gp.get_parameter_vector()
        results = op.minimize(nll, p0, jac=grad_nll, method="L-BFGS-B")

        # Update the kernel and print the final log-likelihood.
        gp.set_parameter_vector(results.x)

        xfit = np.linspace(min(time), max(time), 1000)
        pred, _ = gp.predict(magnitude, xfit, return_var=True)

    return pred, xfit


def make_plot_test_viewing_angle_fit(
    time: Sequence[float],
    magnitude: npt.NDArray[np.floating],
    xfit: Sequence[float],
    fxfit: Sequence[float],
    key: str,
    mag_after15days_polyfit: float,
    tmax_polyfit: float,
    time_after15days_polyfit: float | str,
    modelname: str,
    angle: int,
    args: argparse.Namespace,
) -> None:
    """Plot a band light curve against its fit, so the quality of the fit can be checked by eye."""
    fig, axesgrid = make_frame_figure(args)
    axis = axesgrid[0][0]
    axis.plot(time, magnitude)
    axis.plot(xfit, fxfit)

    axis.set_ylabel(f"{FILTERNAME_ALIASES.get(key, key)} Magnitude")

    axis.set_xlabel("Time Since Explosion [d]")
    # -ymin and -ymax can already give the limits in the order of a magnitude axis, and invert_yaxis() toggles them back
    set_axis_properties(axis, args, xlimits=(args.timemin / 1.05, args.timemax * 1.05, "-timemin"))
    invert_magnitude_yaxis(axis)
    axis.axhline(y=min(fxfit), color="black", linestyle="--")
    axis.axhline(y=mag_after15days_polyfit, color="black", linestyle="--")
    axis.axvline(x=tmax_polyfit, color="black", linestyle="--")
    axis.axvline(x=float(time_after15days_polyfit), color="black", linestyle="--")
    print("Time after 15 days polyfit = ", time_after15days_polyfit)
    plotname = (
        get_viewing_angle_data_folder(args)
        / f"{get_filename_part(key)}_band_{get_filename_part(modelname)}_viewing_angle{angle!s}.png"
    )
    save_figure(fig, plotname, args=args)


def set_scatterplot_plotkwargs(
    modelnumber: int, dfdata: pl.DataFrame, datafilename: Path, args: argparse.Namespace
) -> tuple[dict[str, t.Any], dict[str, t.Any]]:
    """Return the plot kwargs for one model's per-direction-bin points and for its angle-averaged point."""
    plotkwargsviewingangles = {"marker": "x", "zorder": 0, "alpha": 0.8}
    if args.colorbarcostheta or args.colorbarphi:
        dirbins = get_datafile_dirbins(dfdata, datafilename, args)
        update_plotkwargs_for_viewingangle_colorbar(plotkwargsviewingangles, dirbins, args)
    else:
        plotkwargsviewingangles["color"] = args.color[modelnumber]

    plotkwargsangleaveraged = {
        "marker": "o",
        "zorder": 10,
        "edgecolor": "k",
        "s": 120,
        "color": args.color[modelnumber],
    }

    return plotkwargsviewingangles, plotkwargsangleaveraged


def get_table_dirbins(dfdata: pl.DataFrame, datafilename: Path, args: argparse.Namespace) -> list[int | None]:
    """Return the direction bin of each row of a viewing angle data file for the table of --print-data.

    A file of the current version holds a dirbin column. For an older file, get_datafile_dirbins gives the bins of the
    plot from the selection. If the selection does not give a bin for each row, the bins are not known. The row number
    is not a bin, e.g. the rows of the bins 5 and 10 are rows 0 and 1, thus the table then gives no value.
    """
    if "dirbin" in dfdata.columns:
        return dfdata["dirbin"].cast(pl.Int64).to_list()
    try:
        return list(get_datafile_dirbins(dfdata, datafilename, args))
    except ValueError:
        print_warning(
            f"{datafilename} has no dirbin column, and the selection gives no bin for each of its rows, thus the"
            " column dirbin of the table has no values. Give the selection that wrote the file to get them"
        )
        return [None] * dfdata.height


def get_datafile_dirbins(dfdata: pl.DataFrame, datafilename: Path, args: argparse.Namespace) -> list[int]:
    """Return the direction bin of each row of a viewing angle data file.

    A file of the current version holds a dirbin column, which names the bin of each row. An older file
    holds no such column. The rows of such a file follow the selection of the run that wrote it, thus the
    same selection gives the direction bins.
    """
    if "dirbin" in dfdata.columns:
        dirbins = dfdata["dirbin"].cast(pl.Int64).to_list()
    else:
        selection = args.plotvspecpol or args.plotviewingangle
        selection = [selection] if isinstance(selection, int) else selection
        if selection and selection[0] != -2:
            dirbins = list(selection)
        else:
            dirbins = get_dirbins(
                average_over_phi=args.average_over_phi_angle, average_over_theta=args.average_over_theta_angle
            )

    if len(dirbins) != dfdata.height or -1 in dirbins:
        selectionflag = "--plotvspecpol" if args.plotvspecpol else "--plotviewingangle"
        msg = (
            f"The plot needs a direction bin of 0 or more for each row of {datafilename}."
            f" The file has {dfdata.height} rows, and the plot finds {len(dirbins)} direction bins for them."
            f" Write the file again with a {selectionflag} selection. Then give the same selection here."
        )
        raise ValueError(msg)

    return dirbins


def update_plotkwargs_for_viewingangle_colorbar(
    plotkwargsviewingangles: dict[str, t.Any], dirbins: Sequence[int], args: argparse.Namespace
) -> dict[str, t.Any]:
    """Set the colour of each direction bin in the plot kwargs, matching the colour bar of the viewing angles."""
    scaledmap = make_colorbar_viewingangles_colormap()

    colors = []
    for dirbin in dirbins:
        colorindex: t.Any
        _, colorindex = get_viewinganglecolor_for_colorbar(dirbin, scaledmap, plotkwargsviewingangles, args)
        colors.append(scaledmap.to_rgba(colorindex))
    plotkwargsviewingangles["color"] = colors
    return plotkwargsviewingangles


def set_scatterplot_plot_params(axis: mplax.Axes, args: argparse.Namespace) -> None:
    """Set the axis limits, labels, and legend shared by the viewing angle scatter plots."""
    # the x axis here is a rise time or a decline rate, not a time since explosion, so it takes no limit
    # from the command line: this parser spells -xmin/-xmax as aliases of the -timemin/-timemax time range
    set_axis_properties(axis, args, xlimits=(None, None, "-xmin"))
    if not args.colouratpeak:
        # after the limits: set_ylim re-sorts the pair it is given, so an inversion applied first is lost
        invert_magnitude_yaxis(axis)

    if args.colorbarcostheta or args.colorbarphi:
        scaledmap = make_colorbar_viewingangles_colormap()
        make_colorbar_viewingangles(scaledmap, args, ax=axis)


def make_viewing_angle_risetime_peakmag_delta_m15_scatter_plot(
    modelpaths: Sequence[Path | str],
    key: str,
    angleaveragedfits: Sequence[Mapping[str, float]],
    args: argparse.Namespace,
    *,
    xquantity: t.Literal["risetime", "deltam15"],
) -> None:
    """Scatter plot peak magnitude against rise time or decline rate, one point per direction bin per model.

    angleaveragedfits gives the fit of the angle-averaged light curve of each model.
    """
    if xquantity == "risetime":
        fitkey, xcolumn, xlabel, filesuffix = "risetime_polyfit", "risetime_days", "Rise Time [days]", "risetime"
    else:
        fitkey, xcolumn, xlabel, filesuffix = "deltam15_polyfit", "deltam15", rf"$\Delta$m$_{{15}}$({key})", "dm15"
    fig, axesgrid = make_frame_figure(args)
    ax = axesgrid[0][0]

    datafolder = get_viewing_angle_data_folder(args)
    dfplotted: list[pl.DataFrame] = []
    # each model gives a tuple of its direction bin points and its angle-averaged point for the legend
    legendhandles: list[tuple[t.Any, t.Any]] = []
    modelnames = [get_model_name(modelpath) for modelpath in modelpaths]
    datanames = get_viewing_angle_data_names(modelpaths)
    for ii, modelname in enumerate(modelnames):
        datafilename = datafolder / get_viewing_angle_data_filename(key, datanames[ii], args)
        viewing_angle_plot_data = read_wsv(datafilename, comment_prefix="#")

        band_peak_mag_viewing_angles = viewing_angle_plot_data["peak_mag_polyfit"].cast(pl.Float64).to_numpy()
        xvalues_viewingangles = viewing_angle_plot_data[fitkey].cast(pl.Float64).to_numpy()
        # the error bars below use the angle-averaged x value whether or not its point is drawn
        xaverage, peakmagaverage = angleaveragedfits[ii][fitkey], angleaveragedfits[ii]["peak_mag_polyfit"]

        plotkwargsviewingangles, plotkwargsangleaveraged = set_scatterplot_plotkwargs(
            ii, viewing_angle_plot_data, datafilename, args
        )

        a0 = ax.scatter(xvalues_viewingangles, band_peak_mag_viewing_angles, **plotkwargsviewingangles)
        # the angle average has the direction bin -1, as in the readers of the light curves. The error bars have the
        # angle average as their centre, thus the table keeps that row while the plot draws its point or its error bars
        # the error bars give the standard deviation over the direction bins, thus the row of the average holds them
        xerr = None if args.noerrorbars else get_std_of_fits(xvalues_viewingangles)
        yerr = None if args.noerrorbars else get_std_of_fits(band_peak_mag_viewing_angles)
        averagepoint = (
            []
            if args.noangleaveraged and args.noerrorbars
            else [(-1, float(xaverage), float(peakmagaverage), xerr, yerr)]
        )
        dfplotted.append(
            pl.DataFrame(
                [
                    *zip(
                        get_table_dirbins(viewing_angle_plot_data, datafilename, args),
                        xvalues_viewingangles,
                        band_peak_mag_viewing_angles,
                        itertools.repeat(None),
                        itertools.repeat(None),
                        strict=False,
                    ),
                    *averagepoint,
                ],
                schema={
                    "dirbin": pl.Int64,
                    xcolumn: pl.Float64,
                    "peakmag": pl.Float64,
                    f"{xcolumn}_err": pl.Float64,
                    "peakmag_err": pl.Float64,
                },
                orient="row",
            ).select(
                # two models can have one name, thus the path names the model of each row
                pl.lit(modelname).alias("model"),
                pl.lit(str(modelpaths[ii])).alias("modelpath"),
                pl.lit(get_series_label(args.label, ii, modelname)).alias("label"),
                pl.all(),
            )
        )

        if not args.noangleaveraged:
            p0 = ax.scatter(xaverage, peakmagaverage, **plotkwargsangleaveraged)
            legendhandles.append((a0, p0))
        else:
            legendhandles.append((a0, a0))
        if xerr is not None:
            ax.errorbar(xaverage, peakmagaverage, xerr=xerr, yerr=yerr, ecolor=args.color[ii], capsize=2)

    linelabels = [get_series_label(args.label, ii, modelname) for ii, modelname in enumerate(modelnames)]

    set_legend(
        ax,
        args,
        handles=legendhandles,
        labels=linelabels,
        numpoints=1,
        handler_map={tuple: HandlerTuple(ndivide=None)},
        loc="upper right",
        fontsize="x-small",
        columnspacing=1,
        frameon=False,
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(rf"M$_{{\mathrm{{{key}}}}}$, max")
    set_scatterplot_plot_params(ax, args)

    filename = f"{get_filename_part(key)}_band_{get_filename_part(datanames[0])}_{filesuffix}_peakmag.pdf"
    dftable = pl.concat(dfplotted) if dfplotted else pl.DataFrame()
    output_data(args, {"": dftable}, datafolder / filename)
    save_figure(fig, datafolder / filename, format="pdf", args=args)


def make_peak_colour_viewing_angle_plot(args: argparse.Namespace) -> None:
    """Scatter plot the colour at peak against the peak magnitude, one point per direction bin per model."""
    if not args.filter or len(args.filter) != 2:
        exit_with_error(
            "--colouratpeak plots the colour of two bands, and --filter must name two bands",
            "Give two bands, e.g. --filter B V",
        )
    bands = [args.filter[0], args.filter[1]]
    print_band_integration_method(bands)
    print_lightcurve_fit_method(args.fit_white_noise)
    print_detail(
        f"The peak and its time in {bands[0]} come from the data file of an earlier fit. That fit can have a different"
        f" method. The method above gives the {bands[1]} magnitude at that time"
    )
    # the observed data give B-V at B maximum and the peak B magnitude, thus only the axes of these values show them.
    # The package holds no copy of the observed data, thus look for the file before the slow fits
    observations = get_phillips_relation_data() if bands == ["B", "V"] else None
    if observations is None:
        print(
            "The observed data give B-V at B maximum in the standard bands B and V."
            f" Thus the plot of {bands[0]}-{bands[1]} shows no observed data"
        )
    fig, axesgrid = make_frame_figure(args)
    ax = axesgrid[0][0]
    dfplotted: list[pl.DataFrame] = []

    datanames = get_viewing_angle_data_names(args.modelpath)
    for modelnumber, modelpath in enumerate(args.modelpath):
        modelname = get_model_name(modelpath)

        datafilename = get_viewing_angle_data_folder(args) / get_viewing_angle_data_filename(
            bands[0], datanames[modelnumber]
        )
        viewing_angle_plot_data = read_wsv(datafilename, comment_prefix="#")
        data = {f"{bands[0]}max": viewing_angle_plot_data["peak_mag_polyfit"].cast(pl.Float64).to_numpy()}
        data[f"time_{bands[0]}max"] = viewing_angle_plot_data["risetime_polyfit"].cast(pl.Float64).to_numpy()

        # Get brightness in second band at time of peak in first band
        if len(data[f"time_{bands[0]}max"]) != 100:
            exit_with_error(f"{datafilename} does not hold all 100 direction bins")

        # the rows of the file can have a different order from the direction bins
        dirbins = get_datafile_dirbins(viewing_angle_plot_data, datafilename, args)
        data[f"{bands[1]}at{bands[0]}max"] = np.asarray(
            second_band_brightness_at_peak_first_band(dirbins, data[f"time_{bands[0]}max"], bands, modelpath, args),
            dtype=np.float64,
        )

        dfdata = pl.DataFrame(data).with_columns(
            (pl.col(f"{bands[0]}max") - pl.col(f"{bands[1]}at{bands[0]}max")).alias("peakcolour")
        )
        print(dfdata["peakcolour"], dfdata[f"{bands[0]}max"], dfdata[f"{bands[1]}at{bands[0]}max"])

        plotkwargsviewingangles, _ = set_scatterplot_plotkwargs(
            modelnumber, viewing_angle_plot_data, datafilename, args
        )
        linelabel = get_series_label(args.label, modelnumber, modelname)
        plotkwargsviewingangles["label"] = linelabel
        ax.scatter(dfdata["peakcolour"], y=dfdata[f"{bands[0]}max"], **plotkwargsviewingangles)
        dfplotted.append(
            dfdata.select(
                pl.lit(modelname).alias("model"),
                pl.lit(str(modelpath)).alias("modelpath"),
                pl.lit(linelabel).alias("label"),
                pl.Series("dirbin", dirbins, dtype=pl.Int64),
                pl.all(),
            )
        )

    if observations is not None:
        sn_data, label = observations
        ax.errorbar(
            x=sn_data["(B-V)Bmax"],
            y=sn_data["MB"],
            xerr=sn_data["err_(B-V)Bmax"],
            yerr=sn_data["err_MB"],
            color="k",
            alpha=0.9,
            marker=".",
            capsize=2,
            label=label,
            ls="None",
            zorder=-1,
        )

    set_legend(ax, args, loc="upper right")
    ax.set_xlabel(f"{bands[0]}-{bands[1]} at {bands[0]}max")
    ax.set_ylabel(f"{bands[0]}max")
    set_scatterplot_plot_params(ax, args)
    plotname = (
        get_viewing_angle_data_folder(args)
        / f"plotviewinganglecolour{get_filename_part(bands[0])}-{get_filename_part(bands[1])}.pdf"
    )
    # the observed data have their own columns, thus they go in a second table. An empty table replaces the file of an
    # earlier command, which can hold the observed data for a different pair of bands
    tables = {
        "": pl.concat(dfplotted) if dfplotted else pl.DataFrame(),
        "_observations": observations[0] if observations is not None else pl.DataFrame(),
    }
    output_data(args, tables, plotname)
    save_figure(fig, plotname, format="pdf", args=args)


def second_band_brightness_at_peak_first_band(
    dirbins: Sequence[int],
    first_band_peak_times_days: npt.NDArray[np.float64],
    bands: Sequence[str],
    modelpath: Path,
    args: argparse.Namespace,
) -> list[float]:
    """Return the second band's magnitude at the time the first band peaks, for each direction bin.

    The peak times come from the data file of an earlier command, which can have a different time range. A peak time
    outside the fit of the second band gives the magnitude at the nearest end of the fit, and a warning. A direction
    bin with no flux in one of the two bands gives NaN.
    """
    second_band_brightness: list[float] = []
    dirbins_with_peak_outside_fit: list[int] = []
    timerange_days = get_fit_time_range_days(modelpath, args)
    for dirbin, first_band_peak_time_days in zip(dirbins, first_band_peak_times_days, strict=True):
        if math.isnan(first_band_peak_time_days):
            second_band_brightness.append(math.nan)
            continue

        lightcurve_data = generate_band_lightcurve_data_for_args(modelpath, args.filter, dirbin, args, timerange_days)
        time, brightness_in_mag = get_band_lightcurve(
            lightcurve_data, bands[1], timemin=args.timemin, timemax=args.timemax
        )
        if not has_fit(brightness_in_mag):
            second_band_brightness.append(math.nan)
            continue

        fxfit, xfit = lightcurve_polyfit(time, brightness_in_mag, fitwhitenoise=args.fit_white_noise)
        fittimes_days = np.asarray(xfit, dtype=float)
        if not fittimes_days[0] <= first_band_peak_time_days <= fittimes_days[-1]:
            dirbins_with_peak_outside_fit.append(dirbin)

        index_at_max = int(np.abs(fittimes_days - first_band_peak_time_days).argmin())

        brightness_in_second_band_at_first_band_peak = fxfit[index_at_max]
        print(brightness_in_second_band_at_first_band_peak)
        second_band_brightness.append(brightness_in_second_band_at_first_band_peak)

    if dirbins_with_peak_outside_fit:
        print_warning(
            f"The peak time of {bands[0]} is outside the fit of {bands[1]} for the direction bins"
            f" {dirbins_with_peak_outside_fit}. The plot then uses {bands[1]} at the nearest end of the fit."
            f" Give a time range that holds the peak times of {bands[0]}."
            " The time range of the command that wrote the file holds them"
        )

    return second_band_brightness


def peakmag_risetime_declinerate_init(
    modelpaths: list[str | Path] | list[Path] | list[str], args: argparse.Namespace
) -> None:
    """Fit every model's band light curves and store the peak magnitudes, rise times, and decline rates on args."""
    if args.save_viewing_angle_peakmag_risetime_delta_m15_to_file and wants_angle_averaged_data(args):
        # writing the per-direction-bin files takes the branch that never measures the angle-averaged
        # values, so the two steps of the workflow cannot run at once. Say so before reading any spectra
        msg = (
            "The angle-averaged peak magnitudes are not measured while"
            " --save-viewing-angle-peakmag-risetime-delta-m15-to-file writes the per-direction-bin data."
            " Write the data in one run, then plot it in another."
        )
        raise ValueError(msg)

    if not args.filter and args.plotvspecpol is not None:
        # without a filter the fit reads light_curve_res.out, whose direction bins are not virtual packet observers
        exit_with_error(
            "--plotvspecpol names virtual packet observers, which light_curve_res.out does not hold",
            "Give --filter to make the light curve of each virtual packet observer from its spectra.",
        )

    # two models of one name need two data files, thus each file takes the data name of its model
    datanames = get_viewing_angle_data_names(modelpaths)

    # a band light curve comes from the spectra, and the bolometric light curve from light_curve.out
    # a band that the user gives two times gets one fit, one file, and one plot
    plottinglist: list[str] = list(dict.fromkeys(args.filter)) if args.filter else ["lightcurve"]
    if args.make_viewing_angle_peakmag_risetime_scatter_plot or args.make_viewing_angle_peakmag_delta_m15_scatter_plot:
        # the fits below take a long time, thus a missing data file of a scatter plot stops the command before them
        datafolder = get_viewing_angle_data_folder(args)
        for band_name, dataname in itertools.product(plottinglist, datanames):
            datafile = datafolder / get_viewing_angle_data_filename(band_name, dataname, args)
            if not datafile.is_file():
                exit_with_error(
                    f"The scatter plot needs the fits of the direction bins in {datafile}, and no such file exists",
                    "First run the command with --save-viewing-angle-peakmag-risetime-delta-m15-to-file and the same"
                    " models, bands, and average options",
                )
    if args.filter:
        print_band_integration_method(args.filter)
    print_lightcurve_fit_method(args.fit_white_noise)

    # the fit of the angle-averaged light curve of each model
    # the fit of the angle-averaged light curve of each model, for each band
    angleaveragedfits_of_band: dict[str, list[dict[str, float]]] = {band_name: [] for band_name in plottinglist}
    for modelpath, dataname in zip(modelpaths, datanames, strict=True):
        # check if doing viewing angle stuff, and if so define which data to use
        dirbins, _ = parse_directionbin_args(modelpath, args)
        if (args.plotviewingangle or args.plotvspecpol) and wants_angle_averaged_data(args):
            # the angle-averaged modes fit the light curve of dirbin -1 alone. Thus a list of the bins
            # would give the scatter plot one angle-averaged point for each bin. The per-direction-bin
            # export keeps the parsed direction bins
            dirbins = [-1]

        timerange_days = get_fit_time_range_days(modelpath, args)
        dfbolo_of_dirbin: dict[int, pl.DataFrame] = {}
        if not args.filter:
            # dirbin -1 is the angle-averaged light curve, which only light_curve.out holds. The
            # direction-resolved bins come from light_curve_res.out
            directionresolved = list(dirbins) != [-1]
            lcpath = find_lightcurve_file(modelpath, directionresolved=directionresolved)
            # a mode that averages over the angles groups several direction bins, and dirbins then
            # names the first bin of each group. Thus the reader must average in the same way
            lcdataframes = scan_lightcurve(
                lcpath,
                directionresolved=directionresolved,
                average_over_phi=args.average_over_phi_angle,
                average_over_theta=args.average_over_theta_angle,
            )
            # light_curve_res.out holds the bins 0 to 99, thus the angle average of bin -1 comes from light_curve.out
            if directionresolved and -1 in dirbins:
                lcdataframes[-1] = scan_lightcurve(find_lightcurve_file(modelpath))[-1]
            # scan_lightcurve slices one scan of the file. Thus one collect_all parses it one time for
            # every direction bin, in place of one parse for each bin
            lazyplans = [
                lcdataframes[dirbin]
                .filter(is_in_range("time_days", *timerange_days))
                .fill_nan(0.0)
                .select("time_days", "mag")
                for dirbin in dirbins
            ]
            dfbolo_of_dirbin = dict(zip(dirbins, pl.collect_all(lazyplans), strict=True))

        if args.verbose:
            print(f"Reading spectra: {get_model_logname(modelpath)}")
        # the spectra of a direction bin hold every band, thus read each direction bin one time before the band loop
        lightcurve_data_filters_of_dirbin = (
            {
                dirbin: generate_band_lightcurve_data_for_args(modelpath, args.filter, dirbin, args, timerange_days)
                for dirbin in dirbins
            }
            if args.filter
            else {}
        )

        for band_name in plottinglist:
            fits: list[dict[str, float]] = []
            for dirbin in dirbins:
                if args.filter:
                    time, brightness = get_band_lightcurve(
                        lightcurve_data_filters_of_dirbin[dirbin], band_name, timemin=args.timemin, timemax=args.timemax
                    )
                else:
                    if dfbolo_of_dirbin[dirbin].is_empty():
                        msg = f"The light curve has no points between timemin {args.timemin} and timemax {args.timemax}"
                        raise ValueError(msg)
                    # a time with no luminosity has no magnitude, thus drop the zero and the non-finite values
                    lightcurve_data = dfbolo_of_dirbin[dirbin].filter(
                        pl.col("mag").is_finite() & (pl.col("mag") != 0.0)
                    )
                    brightness = lightcurve_data["mag"].to_numpy()
                    time = lightcurve_data["time_days"].to_list()

                fits.append(calculate_peak_time_mag_deltam15(time, brightness, dataname, dirbin, band_name, args))

            if args.save_viewing_angle_peakmag_risetime_delta_m15_to_file:
                # a later plot then reads the file in place of the slow fit
                save_viewing_angle_data_for_plotting(band_name, dataname, dirbins, fits, args)
            else:
                # the angle-averaged modes fit dirbin -1 alone
                angleaveragedfits_of_band[band_name].append(fits[0])

    # the fits of all the viewing angles take a long time, thus a file keeps them for a later plot
    for band_name, angleaveragedfits in angleaveragedfits_of_band.items():
        write_viewing_angle_data(band_name, datanames, angleaveragedfits, args)

    scatterplots: dict[t.Literal["risetime", "deltam15"], bool] = {
        "risetime": args.make_viewing_angle_peakmag_risetime_scatter_plot,
        "deltam15": args.make_viewing_angle_peakmag_delta_m15_scatter_plot,
    }
    if any(scatterplots.values()):
        print_detail(
            "The points of the direction bins come from the data files of an earlier fit. That fit can have a different"
            " method. The method above gives the angle-averaged point"
        )
    for xquantity, isrequested in scatterplots.items():
        if isrequested:
            for band_name, angleaveragedfits in angleaveragedfits_of_band.items():
                make_viewing_angle_risetime_peakmag_delta_m15_scatter_plot(
                    modelpaths, band_name, angleaveragedfits, args, xquantity=xquantity
                )


def plot_viewanglebrightness_at_fixed_time(modelpath: Path, args: argparse.Namespace) -> None:
    """Plot the luminosity of each direction bin at one time, to show the angular brightness variation."""
    fig, axesgrid = make_frame_figure(args)
    axis = axesgrid[0][0]

    costheta_viewing_angle_bins, phi_viewing_angle_bins = get_costhetabin_phibin_labels(usedegrees=args.usedegrees)
    nphibins = get_viewingdirection_phibincount()
    scaledmap = make_colorbar_viewingangles_colormap()

    plotkwargs: dict[str, t.Any] = {}

    lcdataframes_lazy = scan_lightcurve(find_lightcurve_file(modelpath, directionresolved=True), directionresolved=True)

    # one collect_all call parses light_curve_res.out one time for all the direction bins
    lcdataframes = dict(zip(lcdataframes_lazy.keys(), pl.collect_all(list(lcdataframes_lazy.values())), strict=True))

    times_days = lcdataframes[0]["time_days"].to_list()
    timetoplot = match_closest_time(reftime=args.timedays, searchtimes=times_days)
    print_detail(f"The light curve time nearest to --timedays {args.timedays:g} is {timetoplot:.4g} days")
    if not min(times_days) <= args.timedays <= max(times_days):
        print_warning(
            f"--timedays {args.timedays:g} is outside the light curve, which holds the times from"
            f" {min(times_days):.4g} to {max(times_days):.4g} days"
        )

    # the colour bar shows one angle, thus the x axis shows the other one
    xlabels = phi_viewing_angle_bins if args.colorbarcostheta else costheta_viewing_angle_bins
    plottedrows: list[tuple[int, int, int, float]] = []
    for angleindex, lcdata in lcdataframes.items():
        plotkwargs, _ = get_viewinganglecolor_for_colorbar(angleindex, scaledmap, plotkwargs, args)

        # scan_lightcurve derives the erg/s column, so it does not have to be converted here again
        brightness = lcdata.sort((pl.col("time_days") - timetoplot).abs()).item(0, "luminosity_erg/s")
        costhetaindex, phiindex = divmod(angleindex, nphibins)
        xvalues = phiindex if args.colorbarcostheta else costhetaindex

        axis.scatter(xvalues, brightness, **plotkwargs)
        plottedrows.append((angleindex, costhetaindex, phiindex, brightness))

    axis.set_xticks(ticks=np.arange(len(xlabels)), labels=xlabels, rotation=30, ha="right")

    make_colorbar_viewingangles(scaledmap, args, ax=axis, fig=fig)

    axis.set_xlabel("Angle bin")
    axis.set_ylabel("erg/s")
    axis.set_yscale("log")

    set_plot_title(axis, f"time = {timetoplot:.4g} days", args)
    # -o names the folder, as for the other plots of the viewing angles
    plotname = get_viewing_angle_data_folder(args) / f"plotviewinganglebrightnessat{args.timedays}days.pdf"
    dfplotted = pl.DataFrame(
        plottedrows,
        schema={"dirbin": pl.Int64, "costhetabin": pl.Int64, "phibin": pl.Int64, "luminosity_erg/s": pl.Float64},
        orient="row",
    ).with_columns(time_days=pl.lit(timetoplot))
    output_data(args, {"": dfplotted}, plotname)
    save_figure(fig, plotname, format="pdf", args=args)
