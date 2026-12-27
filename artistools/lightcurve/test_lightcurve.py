import argparse
import dataclasses as dc
import gzip
import lzma
import re
import shlex
import typing as t
import warnings
from collections.abc import Callable
from collections.abc import Sequence
from operator import itemgetter
from pathlib import Path
from unittest import mock

import matplotlib.axes as mplax
import matplotlib.colors as mplcolors
import matplotlib.figure as mplfig
import matplotlib.markers as mplmarkers
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import polars as pl
import polars.testing as pltest
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.container import ErrorbarContainer
from pytest_codspeed.plugin import BenchmarkFixture

import artistools as at
from artistools.constants import day_to_s
from artistools.constants import Lsun_to_erg_per_s
from artistools.constants import Mbol_sun
from artistools.lightcurve import core as lightcurvecore
from artistools.lightcurve import interactive
from artistools.lightcurve import viewingangleanalysis
from artistools.lightcurve import writebollightcurvedata
from artistools.lightcurve.core import bracket_spectrum_to_band
from artistools.viewertools.window import apply_values

pytestmark = pytest.mark.usefixtures("close_figures")

modelpath = at.get_path("testdata") / "testmodel"
modelpath_classic_3d = at.get_path("testdata") / "test-classicmode_3d"
outputpath = at.get_path("testoutput")


@pytest.mark.parametrize(
    ("frompackets", "modelpathargument", "expected"),
    [
        pytest.param(
            False,
            [modelpath],
            {
                "time_max": 333.334,
                "time_std": 20.9791151,
                "integral": 2.2376076167e42,
                "lum_mean": 3.1692273e40,
                "lum_std": 7.0337518e39,
            },
            id="lightcurve_out",
        ),
        pytest.param(
            True,
            modelpath,
            {
                "time_max": 333.33389,
                "time_std": 20.9790926,
                "integral": 8.4411944e40,
                "lum_mean": 1.1954232309048462e39,
                "lum_std": 3.634900712467767e38,
            },
            id="packets",
        ),
    ],
)
@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_lightcurve_plot(
    mockplot: mock.MagicMock,
    benchmark: BenchmarkFixture,
    tmp_path: Path,
    frompackets: bool,
    modelpathargument: Path | list[Path],
    expected: dict[str, float],
) -> None:
    benchmark(
        lambda: at.lightcurve.plot(
            argsraw=[], modelpath=modelpathargument, outputfile=tmp_path, frompackets=frompackets
        )
    )

    arr_time_d = np.array(mockplot.call_args[0][1])
    arr_lum = np.array(mockplot.call_args[0][2])

    # the valid range starts when light from the origin reaches the corner of the Cartesian propagation grid
    assert np.isclose(arr_time_d.min(), 261.618, rtol=1e-4)
    assert np.isclose(arr_time_d.max(), expected["time_max"], rtol=1e-4)

    assert np.isclose(arr_time_d.mean(), 296.04955, rtol=1e-4)
    assert np.isclose(arr_time_d.std(), expected["time_std"], rtol=1e-4)

    integral = np.trapezoid(arr_lum, arr_time_d)
    assert np.isclose(integral, expected["integral"], rtol=1e-2)

    assert np.isclose(arr_lum.mean(), expected["lum_mean"], rtol=1e-4)
    assert np.isclose(arr_lum.std(), expected["lum_std"], rtol=1e-4)


def check_virtual_packet_lightcurve(
    dflightcurve: pl.DataFrame, dftimesteps: pl.DataFrame, dfinrange: pl.DataFrame, nprocs_read: int
) -> None:
    edges = [*dftimesteps["tstart_days"], dftimesteps["tend_days"][-1]]
    counts, _ = np.histogram(dfinrange["dir1_t_arrive_d"].to_numpy(), bins=edges)
    np.testing.assert_array_equal(dflightcurve["packetcount"], counts)
    assert dflightcurve["packetcount"].sum() == dfinrange.height > 0
    energy = (
        np.sum(dflightcurve["luminosity_Lsun"].to_numpy() * dftimesteps["twidth_days"].to_numpy())
        * day_to_s
        * Lsun_to_erg_per_s
        * nprocs_read
        / (4 * np.pi)
    )
    assert np.isclose(energy, dfinrange["dir1_e_rf_1"].to_numpy().sum(dtype=np.float64), rtol=1e-10, atol=0.0)


def test_lightcurve_of_a_virtual_observer_holds_the_energy_of_its_packets() -> None:
    """The light curve of a virtual observer bins the arrival time and the energy of that observer, times 4 pi.

    Each observer and each opacity choice has its own columns. The columns of a different observer, or no factor of
    4 pi, give a different energy.
    """
    modelpath = at.get_path("testdata") / "vpktcontrib"
    nprocs_read, dfvpackets = at.packets.scan_virtual_packets(modelpath)
    # observer 1 with opacity choice 1
    dirbin = at.misc.get_vpkt_config(modelpath)["nspectraperobs"] + 1

    dflightcurve = at.lightcurve.scan_lightcurve_from_packets(
        modelpath, directionbins=[dirbin], directionbins_are_vpkt_observers=True
    )[dirbin].collect()

    dftimesteps = at.misc.scan_timesteps(modelpath).collect()
    assert dflightcurve["timestep"].to_list() == dftimesteps["timestep"].to_list()
    dfinrange = dfvpackets.filter(
        pl.col("dir1_t_arrive_d").is_between(dftimesteps["tstart_days"].min(), dftimesteps["tend_days"].max())
    ).collect()
    check_virtual_packet_lightcurve(dflightcurve, dftimesteps, dfinrange, nprocs_read)


def test_lightcurve_of_a_virtual_observer_keeps_the_vpkt_window_and_ranges(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], copy_vpktcontrib_model: Callable[[Path, str, str], Path]
) -> None:
    """The light curve of a virtual observer holds only the timesteps inside the time window of vpkt.txt.

    The energy comes only from the rows with nu_rf inside a wavelength range of vpkt.txt, as for the spectrum. A
    timestep outside the window gave zero luminosity, and a timestep across an edge gave a low luminosity.
    """
    vpktmodel = copy_vpktcontrib_model(tmp_path / "model", "1 130 140", "1 2 3500 6000 6400 7200")
    nprocs_read, dfvpackets = at.packets.scan_virtual_packets(vpktmodel)
    dirbin = 4

    dflightcurve = at.lightcurve.scan_lightcurve_from_packets(
        vpktmodel, directionbins=[dirbin], directionbins_are_vpkt_observers=True
    )[dirbin].collect()

    assert "leaves out" in capsys.readouterr().err
    dftimesteps = (
        at.misc.scan_timesteps(vpktmodel).filter(pl.col("timestep").is_in(dflightcurve["timestep"].implode())).collect()
    )
    windowstart, windowend = (
        float(dftimesteps["tstart_days"].to_numpy().min()),
        float(dftimesteps["tend_days"].to_numpy().max()),
    )
    assert windowstart >= 130.0
    assert windowend <= 140.0
    assert 0 < dftimesteps.height < at.misc.scan_timesteps(vpktmodel).collect().height

    c = at.constants.c_ang_per_s
    lambda_rf = c / pl.col("dir1_nu_rf")
    dfinrange = dfvpackets.filter(
        pl.col("dir1_t_arrive_d").is_between(windowstart, windowend)
        & (lambda_rf.is_between(3500.0, 6000.0, closed="none") | lambda_rf.is_between(6400.0, 7200.0, closed="none"))
    ).collect()
    check_virtual_packet_lightcurve(dflightcurve, dftimesteps, dfinrange, nprocs_read)

    vpktlines = (vpktmodel / "vpkt.txt").read_text(encoding="utf-8").splitlines()
    vpktlines[4] = "1 100 110"
    (vpktmodel / "vpkt.txt").write_text("\n".join(vpktlines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No selected timestep lies fully inside the time window"):
        at.lightcurve.scan_lightcurve_from_packets(
            vpktmodel, directionbins=[dirbin], directionbins_are_vpkt_observers=True
        )


@mock.patch.object(mplax.Axes, "errorbar", side_effect=mplax.Axes.errorbar, autospec=True)
def test_lightcurve_plot_reflightcurves_keep_their_errorbars(
    mockerrorbar: mock.MagicMock, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """Reference light curves keep their error bars by either route, the model path list or -reflightcurves.

    --write_data gave no table, because the table held only the ARTIS light curves.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=["AT2017gfo_waxmanetal2018.txt"],
        reflightcurves=["AT2017gfo_smarttetal2017.txt"],
        outputfile=Path(outputpath, "lightcurve_reflightcurves.pdf"),
        write_data=True,
    )
    dftable = read_data_file(Path(outputpath, "lightcurve_reflightcurves.txt"))
    assert dftable["model"].unique(maintain_order=True).to_list() == [
        "AT2017gfo (Waxman+2018)",
        "AT2017gfo (Smartt+2017)",
    ]
    assert dftable["escape_type"].unique().to_list() == ["reference"]

    labels = [callitem[1]["label"] for callitem in mockerrorbar.call_args_list]
    assert labels == ["AT2017gfo (Waxman+2018)", "AT2017gfo (Smartt+2017)"]

    # the -reflightcurves file continues the grey sequence rather than starting it again
    assert [callitem[1]["color"] for callitem in mockerrorbar.call_args_list] == ["0.0", "0.4"]

    for callitem, expected_time_d_min in zip(mockerrorbar.call_args_list, (0.5, 0.638), strict=True):
        arr_time_d = np.array(callitem[0][1])
        arr_lum = np.array(callitem[0][2])
        arr_errminus, arr_errplus = (np.array(err) for err in callitem[1]["yerr"])

        assert np.isclose(arr_time_d.min(), expected_time_d_min, rtol=1e-4)
        assert arr_errminus.shape == arr_lum.shape
        assert arr_errplus.shape == arr_lum.shape
        assert (arr_errminus > 0.0).all()
        assert (arr_errplus > 0.0).all()


def test_filter_data_is_sorted_by_wavelength() -> None:
    """Filter curves must come back in ascending wavelength order with transmissions still paired.

    The files under data/filters/NOT are stored out of order. Callers interpolate on this grid and
    integrate over it with np.trapezoid, which silently cancels flux across negative-width segments,
    so the sort must happen here rather than at each use.
    """
    filterdir = Path(at.get_path("artistools_dir"), "data/filters/")

    rawlines = (filterdir / "NOT" / "B.txt").read_text(encoding="utf-8").splitlines()[4:]
    rawpairs = {float(row.split()[0]): float(row.split()[1]) for row in rawlines if row.split()}
    assert sorted(rawpairs) != list(rawpairs), "this fixture is only meaningful while the file is unsorted"

    _, _, wavefilter, transmission, wavefilter_min, wavefilter_max = at.lightcurve.get_filter_data("NOT/B")

    assert np.all(np.diff(wavefilter) > 0), "wavelengths must be strictly ascending after sorting"
    assert wavefilter_min == wavefilter[0]
    assert wavefilter_max == wavefilter[-1]

    # the sort must move transmissions with their wavelengths, not just reorder one of the two
    assert len(wavefilter) == len(rawpairs)
    for wavelength, transmit in zip(wavefilter, transmission, strict=True):
        assert transmit == rawpairs[wavelength]


def test_spectrum_filter_range_includes_bracketing_points() -> None:
    """Band integration must retain the spectrum point on each side of the filter range."""
    spectrum = pl.DataFrame({"lambda_angstroms": [1000.0, 2000.0, 3000.0, 4000.0], "f_lambda": [1.0, 2.0, 4.0, 8.0]})

    wavelength, flux = bracket_spectrum_to_band(spectrum, wavefilter_min=2200.0, wavefilter_max=2800.0)

    assert np.allclose(wavelength, np.array([2000.0, 3000.0]))
    assert np.allclose(flux, np.array([2.0, 4.0]))


def test_band_magnitude_calculations() -> None:
    band_magnitude_data = at.lightcurve.generate_band_lightcurve_data(
        modelpath, ["bol", "U", "B", "V", "I"], timemin=290.0, timemax=300.0
    )

    expected_summary = {
        "bol": ((290.381, -12.522955565351443), (299.309, -12.290504747994545), -12.486325221679541),
        "U": ((290.381, -11.72896586020558), (299.309, -10.941013362857888), -11.552727409884362),
        "B": ((290.381, -12.80308613609224), (299.309, -12.468604724632193), -12.729455643303927),
        "V": ((290.381, -13.134638407762827), (299.309, -12.922523481619084), -13.018642926053653),
        "I": ((290.381, -12.353754333407041), (299.309, -12.099768868222764), -12.443186838102893),
    }
    expected_brightest = {
        "bol": (291.359, -12.572391488690043),
        "U": (298.303, -11.928148553394205),
        "B": (298.303, -12.885258879702821),
        "V": (293.327, -13.166547853634125),
        "I": (295.307, -12.701327170468943),
    }

    assert band_magnitude_data.keys() == expected_summary.keys()
    for band_name, (expected_first, expected_last, expected_mean) in expected_summary.items():
        magnitudes = band_magnitude_data[band_name]
        assert len(magnitudes) == 10
        assert magnitudes[0] == pytest.approx(expected_first)
        assert magnitudes[-1] == pytest.approx(expected_last)
        assert np.mean([magnitude for _, magnitude in magnitudes]) == pytest.approx(expected_mean)
        assert min(magnitudes, key=itemgetter(1)) == pytest.approx(expected_brightest[band_name])


@pytest.mark.parametrize("bandname", ["J", "K"])
def test_band_magnitude_of_a_filter_with_uneven_steps_takes_each_spectrum_bin(bandname: str) -> None:
    """The band integral must hold each bin of the spectrum, and not only the bins at the samples of the filter.

    The K filter has steps of 10 to 160 Å. The integral on its samples gave errors of up to 0.75 mag.
    """
    zeropointenergyflux, _, wavefilter, transmission, _, _ = at.lightcurve.get_filter_data(bandname)
    finegrid = np.linspace(wavefilter[0], wavefilter[-1], 200_000)
    expected: list[float] = []
    for timestep in range(40, 50):
        dfspectrum = at.spectra.scan_spectra(modelpath, timestepmin=timestep, timestepmax=timestep)[-1].collect()
        flux = np.interp(finegrid, dfspectrum["lambda_angstroms"], dfspectrum["f_lambda"])
        bandflux = np.trapezoid(flux * np.interp(finegrid, wavefilter, transmission), finegrid)
        expected.append(float(-2.5 * np.log10(bandflux / zeropointenergyflux) - 25))

    times = at.get_timestep_times(modelpath, loc="mid")
    bandpoints = at.lightcurve.generate_band_lightcurve_data(
        modelpath, [bandname], timemin=times[40] - 0.01, timemax=times[49] + 0.01
    )[bandname]
    # the trapezoid rule on the union grid has an error of up to 0.011 mag at these times. At all the times of the
    # model, the error is up to 0.018 mag
    assert np.allclose([magnitude for _, magnitude in bandpoints], expected, rtol=0.0, atol=0.02)


@pytest.mark.parametrize("spectrumpoints", [31, 301])
def test_band_magnitude_of_a_spectrum_that_ends_inside_the_filter_takes_no_flux_outside_it(spectrumpoints: int) -> None:
    """The band integral must end where the spectrum ends, and not at the next sample of the filter.

    The 520 filter has 41 samples, which are far apart. The integral of a spectrum with fewer points than the filter
    used the grid of the filter. The zero at the next sample of the filter then gave 1.44 times the flux of the
    spectrum with 31 points.
    """
    zeropointenergyflux, _, wavefilter, transmission, _, _ = at.lightcurve.get_filter_data("520")
    wavelengths = np.linspace(5050.0, 5350.0, spectrumpoints)
    dfspectrum = pl.DataFrame({"lambda_angstroms": wavelengths, "f_lambda": np.full_like(wavelengths, 1e-10)})
    finegrid = np.linspace(5050.0, 5350.0, 100_001)
    bandflux = np.trapezoid(1e-10 * np.interp(finegrid, wavefilter, transmission), finegrid)
    expected = float(-2.5 * np.log10(bandflux / zeropointenergyflux) - 25)

    with mock.patch.object(at.lightcurve.core, "scan_spectrum_at_time", return_value=dfspectrum.lazy()):
        bandpoints = at.lightcurve.generate_band_lightcurve_data(modelpath, ["520"], timemin=293.0, timemax=294.0)

    assert [magnitude for _, magnitude in bandpoints["520"]] == pytest.approx([expected], abs=1e-3)


def test_band_magnitude_selection_and_colour() -> None:
    band_magnitude_data = at.lightcurve.generate_band_lightcurve_data(
        modelpath, ["B", "V"], timemin=290.0, timemax=300.0
    )

    times, b_magnitudes = at.lightcurve.get_band_lightcurve(band_magnitude_data, "B", timemin=293.0, timemax=296.0)

    assert times == pytest.approx([293.327, 294.315, 295.307])
    assert b_magnitudes == pytest.approx([-12.708750240735345, -12.656977372464535, -12.794122717907506])

    colour_times, b_minus_v = at.lightcurve.get_colour_delta_mag(band_magnitude_data, ["B", "V"])
    assert colour_times == pytest.approx([time for time, _ in band_magnitude_data["B"]])
    assert b_minus_v == pytest.approx([
        0.33155227167058676,
        0.27422784742769934,
        0.2331807515291633,
        0.45779761289877996,
        0.34486788979899075,
        0.09844083009630644,
        0.2854640568572595,
        0.38998803504902746,
        0.022434775182532007,
        0.45391875698689077,
    ])


@pytest.mark.parametrize("plotinvalidpart", [False, True])
def test_band_and_colour_light_curves_take_the_valid_range(
    tmp_path: Path, plotinvalidpart: bool, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """The band light curves and the colour evolution take the valid range of the arrival times, as the luminosity does.

    The bands and the colours took each time of spec.out. Thus they showed a false rise and a false fall of several
    magnitudes at the ends of the simulation. The peak summary and the table also held these times.

    With --plotinvalidpart, the bands and the colours still take each time of spec.out. The peak summary of a band then
    takes the valid points alone, as the summary of the luminosity does. A column of the table names these points.
    Before this correction, the peak summary of a band took each point. Thus a false rise at an end of the simulation
    gave the peak of a band.
    """
    midtimes = at.get_timestep_times(modelpath, loc="mid")
    _, validstart_days, validend_days = at.misc.get_escaped_arrivalrange(modelpath)
    assert validstart_days is not None
    assert validend_days is not None
    validtimes = [time for time in midtimes if validstart_days <= time <= validend_days]
    # the times outside the valid range must exist, or the test shows nothing
    assert midtimes[0] < validtimes[0]
    assert validtimes[-1] < midtimes[-1]

    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath],
        filter=["bol", "V"],
        plotinvalidpart=plotinvalidpart,
        write_data=True,
        outputfile=tmp_path / "band.pdf",
    )
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath],
        colour_evolution=["B-V"],
        plotinvalidpart=plotinvalidpart,
        write_data=True,
        outputfile=tmp_path / "colour.pdf",
    )

    dfband = read_data_file(tmp_path / "band.txt")
    dfsummary = read_data_file(tmp_path / "band_summary.txt")
    dfcolour = read_data_file(tmp_path / "colour.txt")
    # spec.out gives the times with three decimals, thus the comparisons take rtol=1e-5
    assert (dfsummary["point_count"] == len(validtimes)).all()
    assert np.allclose(dfsummary["time_min_days"].to_numpy(), validtimes[0], rtol=1e-5)
    assert np.allclose(dfsummary["time_max_days"].to_numpy(), validtimes[-1], rtol=1e-5)
    for band in ("bol", "V"):
        dfbandrows = dfband.filter(pl.col("band") == band)
        bandtimes = dfbandrows["time_days"].to_list()
        if plotinvalidpart:
            assert np.isclose(bandtimes[0], midtimes[0], rtol=1e-5)
        else:
            assert np.allclose(bandtimes, validtimes, rtol=1e-5)
        assert np.allclose(dfbandrows.filter(pl.col("in_valid_range"))["time_days"].to_list(), validtimes, rtol=1e-5)
    if plotinvalidpart:
        assert np.isclose(dfcolour["time_days"].to_numpy().min(), midtimes[0], rtol=1e-5)
    else:
        assert np.allclose(dfcolour["time_days"].to_list(), validtimes, rtol=1e-5)


def test_band_light_curves_of_a_valid_range_with_no_time_give_no_point(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """A valid range that holds no time gives no point and a warning, as on the plot of the luminosity.

    The filter of -filtermovingavg takes no empty curve, thus the plot leaves out the filter. The fit of the peak needs
    a point, thus it stops with a message that names --plotinvalidpart.
    """
    commonoptions: dict[str, t.Any] = {"argsraw": [], "modelpath": [modelpath], "write_data": True}
    with mock.patch.object(at.lightcurve.core, "get_escaped_arrivalrange", return_value=(99, None, None)):
        at.lightcurve.plot(filter=["B"], filtermovingavg=3, outputfile=tmp_path / "band.pdf", **commonoptions)
        at.lightcurve.plot(
            colour_evolution=["B-V"], filtermovingavg=3, outputfile=tmp_path / "colour.pdf", **commonoptions
        )
        assert "have no time in the valid range" in capsys.readouterr().err
        with pytest.raises(ValueError, match="no point in the valid range") as excinfo:
            at.lightcurve.plot(
                filter=["B"],
                timemin=250.0,
                timemax=300.0,
                save_viewing_angle_peakmag_risetime_delta_m15_to_file=True,
                outputfile=tmp_path,
                **commonoptions,
            )

    assert "--plotinvalidpart" in "".join(at.misc.get_help_notes(excinfo.value))
    assert read_data_file(tmp_path / "band_summary.txt")["point_count"].to_list() == [0]

    # the valid range ends at 333.82 d, and no time of spec.out is between 333.5 d and that end
    at.lightcurve.plot(
        filter=["V"], filtermovingavg=3, timemin=333.5, outputfile=tmp_path / "clip.pdf", **commonoptions
    )
    assert "have no time in the valid range" in capsys.readouterr().err
    assert read_data_file(tmp_path / "clip_summary.txt")["point_count"].to_list() == [0]
    for tablename in ("band", "colour"):
        assert not (tmp_path / f"{tablename}.txt").is_file() or read_data_file(tmp_path / f"{tablename}.txt").is_empty()


def test_band_with_no_flux_keeps_the_other_bands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """A band with no flux at each time gives a warning and no curve, and the fit of such a band gives NaN.

    The band stopped the figure of all the bands, and it stopped the export of the fits.
    """
    # the spectra of the model hold no flux in the FUV band at these times
    commonoptions: dict[str, t.Any] = {
        "argsraw": [],
        "modelpath": [modelpath],
        "filter": ["FUV", "B"],
        "timemin": 279.5,
        "timemax": 294.5,
    }
    at.lightcurve.plot(**commonoptions, write_data=True, outputfile=tmp_path / "bands.pdf")
    assert "The FUV band has no flux at each selected time" in capsys.readouterr().err
    assert set(read_data_file(tmp_path / "bands.txt")["band"]) == {"B"}

    at.lightcurve.plot(**commonoptions, save_viewing_angle_peakmag_risetime_delta_m15_to_file=True, outputfile=tmp_path)
    datafile = viewingangleanalysis.get_viewing_angle_data_filename("{}", at.get_model_name(modelpath))
    peakmags = {
        band: read_data_file(tmp_path / datafile.format(band))["peak_mag_polyfit"].cast(pl.Float64).to_list()
        for band in ("FUV", "B")
    }
    assert np.isnan(peakmags["FUV"]).all()
    assert np.isfinite(peakmags["B"]).all()


def test_viewing_angle_fit_of_one_point_gives_no_fit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """One point has a variance of zero, thus the Gaussian process gave its mean: a peak of 0 mag with no warning."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath],
        filter=["B"],
        timemin=290.0,
        timemax=290.6,
        save_viewing_angle_peakmag_risetime_delta_m15_to_file=True,
        outputfile=tmp_path,
    )
    assert "has one point, thus it has no fit" in capsys.readouterr().err
    datafile = viewingangleanalysis.get_viewing_angle_data_filename("B", at.get_model_name(modelpath))
    peakmags = read_data_file(tmp_path / datafile)["peak_mag_polyfit"].cast(pl.Float64).to_list()
    assert np.isnan(peakmags).all()


@pytest.mark.parametrize("bands", [["bol"], []])
def test_viewing_angle_fit_of_a_range_with_no_time_gives_an_error(tmp_path: Path, bands: list[str]) -> None:
    """A range between two times of the model is an error of the user, and not a light curve with no flux."""
    with pytest.raises(ValueError, match="points between timemin"):
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath],
            filter=bands,
            timemin=290.5,
            timemax=291.0,
            save_viewing_angle_peakmag_risetime_delta_m15_to_file=True,
            outputfile=tmp_path,
        )


def fit_that_keeps_the_magnitudes(
    time: Sequence[float], magnitude: npt.NDArray[np.floating], *, fitwhitenoise: bool
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.float64]]:
    assert not fitwhitenoise
    return magnitude, np.asarray(time, dtype=np.float64)


@pytest.mark.parametrize("bands", [["B"], []])
def test_viewing_angle_fit_takes_the_valid_range(tmp_path: Path, bands: list[str]) -> None:
    """The fit of the peak takes the times from --timemin to --timemax inside the valid range of the arrival times.

    The fit of a band and the fit of light_curve.out took each time from --timemin to --timemax. Thus they fitted the
    false rise before the valid range.
    """
    _, validstart_days, _ = at.misc.get_escaped_arrivalrange(modelpath)
    assert validstart_days is not None
    timemin = 250.0
    # the times before the valid range must be in the range of the fit, or the test shows nothing
    assert at.get_timestep_times(modelpath, loc="mid")[0] < validstart_days
    assert timemin < validstart_days

    with mock.patch.object(
        viewingangleanalysis, "lightcurve_polyfit", side_effect=fit_that_keeps_the_magnitudes
    ) as mockfit:
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath],
            filter=bands,
            timemin=timemin,
            timemax=300.0,
            save_viewing_angle_peakmag_risetime_delta_m15_to_file=True,
            outputfile=tmp_path,
        )

    assert mockfit.called
    for times, _magnitudes in (call.args for call in mockfit.call_args_list):
        assert min(times) >= validstart_days
        assert max(times) <= 300.0


@pytest.mark.parametrize("lastday", [15.0, 30.0, 55.0])
def test_decline_needs_the_full_interval(lastday: float) -> None:
    args = argparse.Namespace(
        timemin=10.0, timemax=lastday, include_delta_m40=True, test_viewing_angle_fit=False, fit_white_noise=False
    )
    times = np.array([10.0, lastday])
    magnitudes = -19.0 + (times - 10.0) * 0.15
    with mock.patch.object(viewingangleanalysis, "lightcurve_polyfit", return_value=(magnitudes, times)):
        fit = viewingangleanalysis.calculate_peak_time_mag_deltam15(times.tolist(), magnitudes, "model", 0, "B", args)
    for days in (15, 40):
        decline = fit[f"deltam{days}_polyfit"]
        if lastday >= 10.0 + days:
            assert np.isclose(decline, days * 0.15)
        else:
            assert np.isnan(decline)


def test_band_times_come_from_the_file_of_the_intensity(tmp_path: Path) -> None:
    (tmp_path / "spec_res.out").write_text("0 5.0\n", encoding="utf-8")
    (tmp_path / "specpol_res.out").write_text("0 8.0 8.0 8.0\n", encoding="utf-8")
    bands = at.lightcurve.generate_band_lightcurve_data(tmp_path, ["bol"], dirbin=0, timemin=7.0)
    assert bands == {"bol": []}


def test_viewing_angle_export_writes_the_fit_of_each_band(tmp_path: Path) -> None:
    """The export writes one file for each band, with the fit values of the angle average and a column of delta m40."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=modelpath,
        filter=["bol", "B"],
        include_delta_m40=True,
        plotviewingangle=-1,
        timemin=250,
        timemax=300,
        save_viewing_angle_peakmag_risetime_delta_m15_to_file=True,
        outputfile=tmp_path,
    )

    bandpoints = at.lightcurve.generate_band_lightcurve_data(modelpath, ["bol", "B"], timemin=250, timemax=300)
    for band_name in ("bol", "B"):
        dfdata = at.misc.read_wsv(tmp_path / f"{band_name}band_TEST MODEL_viewing_angle_data.txt", comment_prefix="#")
        assert dfdata.columns == [
            "dirbin",
            "peak_mag_polyfit",
            "risetime_polyfit",
            "deltam15_polyfit",
            "deltam40_polyfit",
        ]
        assert dfdata["dirbin"].to_list() == [-1]
        assert 250.0 <= dfdata["risetime_polyfit"].item() <= 300.0
        brightestmagnitude = min(magnitude for _, magnitude in bandpoints[band_name])
        assert np.isclose(dfdata["peak_mag_polyfit"].item(), brightestmagnitude, rtol=0.0, atol=0.2)
        assert dfdata["deltam15_polyfit"].item() > 0.0


def test_decline_rates_are_the_magnitudes_at_15_and_40_days_after_the_peak() -> None:
    """Delta m15 and delta m40 are the magnitude at 15 and at 40 days after the peak, minus the peak magnitude."""
    args = argparse.Namespace(
        timemin=0.0, timemax=80.0, fit_white_noise=False, include_delta_m40=True, test_viewing_angle_fit=False
    )
    times_days = np.linspace(0.0, 80.0, 81)
    with mock.patch.object(viewingangleanalysis, "lightcurve_polyfit", side_effect=fit_that_keeps_the_magnitudes):
        fit = viewingangleanalysis.calculate_peak_time_mag_deltam15(
            times_days.tolist(), -19.0 + 0.002 * (times_days - 20.0) ** 2, "model", -1, "B", args
        )
    assert fit == pytest.approx({
        "peak_mag_polyfit": -19.0,
        "risetime_polyfit": 20.0,
        "deltam15_polyfit": 0.002 * 15.0**2,
        "deltam40_polyfit": 0.002 * 40.0**2,
    })


def test_viewing_angle_peakmag_risetime_scatter_plot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """The viewing angle scatter plot must not read -xmin/-xmax, which this parser does not define.

    Its time range is named -timemin/-timemax, so args has no xmin and reading it raised AttributeError
    before any scatter plot could be saved. The plot reads the data file that the first call writes.
    """
    monkeypatch.chdir(tmp_path)
    commonargs: dict[str, t.Any] = {
        "modelpath": [modelpath],
        "filter": ["B"],
        "timemin": 250,
        "timemax": 300,
        "outputfile": tmp_path,
    }
    at.lightcurve.plot(argsraw=[], save_viewing_angle_peakmag_risetime_delta_m15_to_file=True, **commonargs)
    at.lightcurve.plot(argsraw=[], make_viewing_angle_peakmag_risetime_scatter_plot=True, write_data=True, **commonargs)

    assert list(tmp_path.glob("*risetime_peakmag.pdf"))
    # the scatter plot wrote no table, because main returned before output_data
    (tablepath,) = tmp_path.glob("*risetime_peakmag.txt")
    dftable = read_data_file(tablepath)
    # the row of the angle average holds the half widths of its error bars, which a direction bin does not have
    assert dftable.columns == [
        "model",
        "modelpath",
        "label",
        "dirbin",
        "risetime_days",
        "peakmag",
        "risetime_days_err",
        "peakmag_err",
    ]
    # the data file of a run with no -plotviewingangle holds the angle average, which is the direction bin -1
    assert dftable["dirbin"].to_list() == [-1, -1]

    # the two scatter plots of one command each give a figure, and the command dropped the decline rate before
    for filepath in tmp_path.glob("*_peakmag.*"):
        filepath.unlink()
    at.lightcurve.plot(
        argsraw=[],
        make_viewing_angle_peakmag_risetime_scatter_plot=True,
        make_viewing_angle_peakmag_delta_m15_scatter_plot=True,
        write_data=True,
        **commonargs,
    )
    assert len(list(tmp_path.glob("*_risetime_peakmag.pdf"))) == 1
    (dm15tablepath,) = tmp_path.glob("*_dm15_peakmag.txt")
    assert "deltam15" in read_data_file(dm15tablepath).columns

    # each band gets its scatter plots, and the command drew the first band alone before
    bandargs: dict[str, t.Any] = {**commonargs, "filter": ["B", "V"]}
    # V has no data file at this time. The command must stop before the fits and before the plot of B
    for filepath in tmp_path.glob("*_peakmag.*"):
        filepath.unlink()
    with pytest.raises(SystemExit):
        at.lightcurve.plot(argsraw=[], make_viewing_angle_peakmag_risetime_scatter_plot=True, **bandargs)
    assert not list(tmp_path.glob("*_peakmag.pdf"))
    at.lightcurve.plot(argsraw=[], save_viewing_angle_peakmag_risetime_delta_m15_to_file=True, **bandargs)
    at.lightcurve.plot(
        argsraw=[],
        make_viewing_angle_peakmag_risetime_scatter_plot=True,
        make_viewing_angle_peakmag_delta_m15_scatter_plot=True,
        **bandargs,
    )
    for band in ("B", "V"):
        assert len(list(tmp_path.glob(f"{band}_band_*_risetime_peakmag.pdf"))) == 1
        assert len(list(tmp_path.glob(f"{band}_band_*_dm15_peakmag.pdf"))) == 1
        assert len(list(tmp_path.glob(f"{band}band_*_angle_averaged_all_models_data.txt"))) == 1

    # --noangleaveraged hides the point of the angle average, and its error bars keep it as their centre
    at.lightcurve.plot(
        argsraw=[],
        make_viewing_angle_peakmag_risetime_scatter_plot=True,
        noangleaveraged=True,
        write_data=True,
        **commonargs,
    )
    dftable = read_data_file(tablepath)
    assert dftable["dirbin"].to_list() == [-1, -1]


@mock.patch.object(mplax.Axes, "scatter", side_effect=mplax.Axes.scatter, autospec=True)
def test_viewing_angle_scatter_plot_colours_each_direction_bin_of_the_data_file(
    mockscatter: mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    read_data_file: Callable[[Path], pl.DataFrame],
) -> None:
    """The colour bar mode gives one colour to each direction bin of the data file, and not to all the direction bins.

    The scatter plot raised ValueError, because 100 colours went to the rows of the selected direction bins.
    """
    monkeypatch.chdir(tmp_path)
    commonargs: dict[str, t.Any] = {
        "modelpath": [modelpath_classic_3d],
        "timemin": 3.2,
        "timemax": 7.5,
        "outputfile": tmp_path,
    }
    at.lightcurve.plot(
        argsraw=[], plotviewingangle=[0, 10], save_viewing_angle_peakmag_risetime_delta_m15_to_file=True, **commonargs
    )
    scatterplotargs: dict[str, t.Any] = {
        "make_viewing_angle_peakmag_risetime_scatter_plot": True,
        "colorbarcostheta": True,
    }
    at.lightcurve.plot(argsraw=[], plotviewingangle=[0, 10], write_data=True, **scatterplotargs, **commonargs)

    assert list(tmp_path.glob("*risetime_peakmag.pdf"))
    # the table gave the direction bins 0 and 1 for the rows of the bins 0 and 10
    (tablepath,) = tmp_path.glob("*risetime_peakmag.txt")
    assert read_data_file(tablepath)["dirbin"].to_list()[:2] == [0, 10]
    dirbincolors = mockscatter.call_args_list[0].kwargs["color"]
    assert len(dirbincolors) == 2
    assert not np.allclose(dirbincolors[0], dirbincolors[1]), "the two cos(theta) bins share a colour"

    # the data file names the direction bin of each row, thus a different selection gives the same colours
    mockscatter.reset_mock()
    at.lightcurve.plot(argsraw=[], plotviewingangle=[0, 10, 20], **scatterplotargs, **commonargs)
    assert np.allclose(mockscatter.call_args_list[0].kwargs["color"], dirbincolors)


def test_plotlightcurves_refuses_two_colour_bars(capsys: pytest.CaptureFixture[str]) -> None:
    """The colour bar shows one angle, and --colorbarphi replaced --colorbarcostheta with no message."""
    with pytest.raises(SystemExit):
        at.lightcurve.plot(argsraw=[str(modelpath_classic_3d), "--colorbarcostheta", "--colorbarphi"])
    assert "not allowed with argument" in capsys.readouterr().err


def test_viewing_angle_plots_refuse_the_options_that_they_dropped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command stops for a second plot or a second model that it cannot draw.

    --colouratpeak with a scatter plot flag gave no colour plot and turned the magnitude axis of the scatter plot.
    --brightnessattime drew the first model alone and ignored an average over an angle.
    """
    commonargs: dict[str, t.Any] = {"outputfile": tmp_path}
    with pytest.raises(SystemExit):
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath],
            filter=["B", "V"],
            colouratpeak=True,
            make_viewing_angle_peakmag_risetime_scatter_plot=True,
            **commonargs,
        )
    assert "Remove --colouratpeak or --make-viewing-angle-peakmag-risetime-scatter-plot" in capsys.readouterr().err

    refusedcases: list[tuple[dict[str, t.Any], str]] = [
        ({"modelpath": [modelpath_classic_3d, modelpath]}, "the command gives 2 models"),
        (
            {"modelpath": [modelpath_classic_3d], "plotviewingangle": [-2], "average_over_phi_angle": True},
            "it does not read --average-over-phi-angle",
        ),
    ]
    for refusedargs, message in refusedcases:
        with pytest.raises(SystemExit):
            at.lightcurve.plot(argsraw=[], brightnessattime=True, timedays="5", **refusedargs, **commonargs)
        assert message in capsys.readouterr().err
    assert not list(tmp_path.glob("*.pdf"))

    # the fits of an average get their own data file, because the fits of the direction bins take a long time
    averageargs = argparse.Namespace(average_over_phi_angle=True, average_over_theta_angle=False)
    assert viewingangleanalysis.get_viewing_angle_data_filename("B", "m", averageargs) == (
        "Bband_m_phiaverage_viewing_angle_data.txt"
    )
    assert viewingangleanalysis.get_viewing_angle_data_filename("B", "m") == "Bband_m_viewing_angle_data.txt"
    # the command fits the observers also with an average flag, thus their fits must not replace those of the average
    for averageoverphi in (False, True):
        virtualargs = argparse.Namespace(
            average_over_phi_angle=averageoverphi, average_over_theta_angle=False, plotvspecpol=[0]
        )
        assert viewingangleanalysis.get_viewing_angle_data_filename("B", "m", virtualargs) == (
            "Bband_m_vpkt_viewing_angle_data.txt"
        )


@mock.patch.object(mplax.Axes, "set_ylabel", side_effect=mplax.Axes.set_ylabel, autospec=True)
def test_colour_evolution_plot_ylabel(mockylabel: mock.MagicMock, tmp_path: Path) -> None:
    """Check that the label of the colour axis gives the difference in magnitudes."""
    at.lightcurve.plot(argsraw=[], modelpath=modelpath, colour_evolution=["B-V"], outputfile=tmp_path)

    ylabels = [callargs[0][1] for callargs in mockylabel.call_args_list]
    assert r"$\Delta$m" in ylabels, ylabels


@mock.patch.object(mplax.Axes, "legend", side_effect=mplax.Axes.legend, autospec=True)
def test_legendsubplotnumber_counts_from_zero(
    mocklegend: mock.MagicMock, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The numbers 2 and -1 of three subplots name the last subplot, and 3 and -4 name no subplot.

    The number 3 gave an IndexError after the command read the data.
    """
    commonoptions: dict[str, t.Any] = {"argsraw": [], "modelpath": [modelpath], "filter": ["U", "B", "V"]}
    at.lightcurve.plot(**commonoptions, outputfile=tmp_path / "lc.pdf")
    axis = mocklegend.call_args.args[0]
    assert axis is axis.figure.axes[1]

    for number in (2, -1):
        at.lightcurve.plot(**commonoptions, legendsubplotnumber=number, outputfile=tmp_path / "lc.pdf")
        axis = mocklegend.call_args.args[0]
        assert axis is axis.figure.axes[2]

    for number in (3, -4):
        with pytest.raises(SystemExit):
            at.lightcurve.plot(**commonoptions, legendsubplotnumber=number, outputfile=tmp_path / "lc.pdf")
        assert "Give a number from -3 to 2" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--legendframe", "--legendframeon"])
@mock.patch.object(mplax.Axes, "legend", side_effect=mplax.Axes.legend, autospec=True)
def test_legend_frame_takes_both_spellings(mocklegend: mock.MagicMock, flag: str, tmp_path: Path) -> None:
    """The command plotlightcurves had its own --legendframeon, and each command now takes --legendframe.

    A script can hold the old spelling, thus it gives the same white frame.
    """
    at.lightcurve.plot(argsraw=[str(modelpath), flag, "-o", str(tmp_path / "lightcurve.pdf")])

    legendkwargs = mocklegend.call_args.kwargs
    assert legendkwargs["frameon"]
    assert legendkwargs["facecolor"] == "white"


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_linelabel_direction_bin_keeps_the_label_arg(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """A direction bin is named after the -label value of its model, with the bin appended."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        filter=["B"],
        plotviewingangle=[0],
        label=["My model"],
        timemin=5,
        timemax=8,
        outputfile=tmp_path,
    )

    labels = [callargs.kwargs["label"] for callargs in mockplot.call_args_list]
    assert len(labels) == 1
    assert labels[0].startswith("My model "), labels


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_colour_evolution_plot_viewingangle_colours(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """Direction bins get one colour each from the tab20 colour map, whatever -color says.

    The -color list has one entry per model, so it cannot colour the direction bins. This used to warn about
    a -color argument that the user never gave, and then leave the colour unset. More direction bins than the
    colour map has colours must wrap around rather than run off the end of the list.
    """
    palette = ["#111111", "#222222"]
    ndirbins = len(palette) + 1  # one more than the palette holds, so the last bin wraps to the first colour

    # a short palette exercises the wrap with three direction bins rather than the twenty-one the tab20 map
    # would need, and the palette itself is covered by test_colour_evolution_plot_dirbin_colours_*
    with mock.patch.object(at.lightcurve.plotlightcurve, "get_dirbin_palette", return_value=palette):
        at.lightcurve.plot(
            argsraw=[],
            modelpath=modelpath_classic_3d,
            colour_evolution=["B-V"],
            plotviewingangle=list(range(ndirbins)),
            timemin=5,
            timemax=8,
            color=["magenta"],
            outputfile=tmp_path,
        )

    colors = [callargs.kwargs["color"] for callargs in mockplot.call_args_list]
    assert colors == [*palette, palette[0]]


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_colour_evolution_plot_dirbin_colour_is_stable_across_subplots(
    mockplot: mock.MagicMock, tmp_path: Path
) -> None:
    """A direction bin keeps one colour across the subplots of the filter pairs.

    The legend is drawn on one subplot only, so a bin drawn in a different colour in each subplot
    contradicts the legend everywhere else.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        colour_evolution=["U-B", "B-V"],
        plotviewingangle=[0, 1],
        timemin=5,
        timemax=8,
        outputfile=tmp_path,
    )

    # one call per (direction bin, filter pair), the filter pairs of a bin together
    colors = [callargs.kwargs["color"] for callargs in mockplot.call_args_list]
    assert len(colors) == 4
    assert np.allclose(colors[0], colors[1]), "bin 0 changed colour between the subplots"
    assert np.allclose(colors[2], colors[3]), "bin 1 changed colour between the subplots"
    assert not np.allclose(colors[0], colors[2]), "the two direction bins share a colour"


@mock.patch.object(mplax.Axes, "legend", side_effect=mplax.Axes.legend, autospec=True)
@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_colour_evolution_plot_dirbin_labels_take_the_line_colours(
    mockplot: mock.MagicMock, mocklegend: mock.MagicMock, tmp_path: Path
) -> None:
    """The legend label of a direction bin has the colour of its line."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        colour_evolution=["B-V"],
        plotviewingangle=[0, 1],
        timemin=5,
        timemax=8,
        outputfile=tmp_path,
    )

    linecolours = [mplcolors.to_hex(callargs.kwargs["color"]) for callargs in mockplot.call_args_list]
    assert len(set(linecolours)) == 2

    mocklegend.assert_called_once()
    legend = mocklegend.call_args.args[0].get_legend()
    assert [mplcolors.to_hex(text.get_color()) for text in legend.get_texts()] == linecolours


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_colour_evolution_plot_single_dirbin_colour(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """Use the -color value when a model contributes a single line, even if that line is one direction bin."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        colour_evolution=["B-V"],
        plotviewingangle=[5],
        color=["magenta"],
        timemin=5,
        timemax=8,
        outputfile=tmp_path,
    )

    assert [callargs.kwargs["color"] for callargs in mockplot.call_args_list] == ["magenta"]


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_colour_evolution_subplots(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """Two colours give two panels, and each panel takes the colour of its pair of bands in the valid range."""
    at.lightcurve.plot(argsraw=[], modelpath=modelpath, colour_evolution=["U-B", "B-V"], outputfile=tmp_path)

    assert (tmp_path / "plotcolorevolutionU-B_B-V.pdf").is_file()
    assert len(mockplot.call_args_list) == 2
    assert mockplot.call_args_list[0].args[0] is not mockplot.call_args_list[1].args[0]
    _, validstart_days, validend_days = at.misc.get_escaped_arrivalrange(modelpath)
    bandmags = at.lightcurve.generate_band_lightcurve_data(
        modelpath, ["U", "B", "V"], timemin=validstart_days, timemax=validend_days
    )
    for callargs, bands in zip(mockplot.call_args_list, (["U", "B"], ["B", "V"]), strict=True):
        _, expectedcolours = at.lightcurve.get_colour_delta_mag(bandmags, bands)
        assert np.allclose(callargs.args[2], expectedcolours)


def test_get_colour_delta_mag_unequal_sampling() -> None:
    """A band with no flux at some time has no point there, so the two bands can be sampled differently."""
    band_lightcurve_data: dict[str, list[tuple[float, float]]] = {
        "B": [(10.0, -18.0), (20.0, -17.0), (30.0, -16.0)],
        "V": [(10.0, -18.5), (30.0, -16.5), (40.0, -15.0)],
    }

    times, colours = at.lightcurve.get_colour_delta_mag(band_lightcurve_data, ["B", "V"])

    assert times == [10.0, 30.0]
    assert colours == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize(
    ("z", "dist_mpc"),
    [
        (0.0, 0.0),
        (0.005791, 24.912483443375777),  # SN 1991T
        (0.0133, 57.54493109140769),  # iPTF13ebh
        (0.01433, 62.04993050233093),  # SN 1999dq
        (0.1, 460.2999363904721),
        (0.5, 2832.9380939001253),
        (1.0, 6607.6576117749355),
        (3.0, 25422.741745189862),
    ],
)
def test_luminosity_distance(z: float, dist_mpc: float) -> None:
    """Compare with astropy FlatLambdaCDM(H0=70, Om0=0.3).luminosity_distance(z)."""
    assert at.lightcurve.luminosity_distance(H0=70.0, Om0=0.3, z=z) == pytest.approx(dist_mpc, rel=1e-11, abs=1e-12)


def test_luminosity_distance_planck18_parameters() -> None:
    """The cosmology parameters must be used, not baked in (reference values from astropy)."""
    for z, dist_mpc in ((0.01433, 64.43316428422708), (0.5, 2927.080479237606), (2.0, 15936.22617736705)):
        assert at.lightcurve.luminosity_distance(H0=67.4, Om0=0.315, z=z) == pytest.approx(dist_mpc, rel=1e-11)


def test_read_hesma_lightcurve_no_header(tmp_path: Path) -> None:
    """A file with no comment header uses its first line as the header."""
    hesmafile = tmp_path / "hesma_model_noheader.dat"
    hesmafile.write_text("time bol\n1.0 2.0\n3.0 4.0\n", encoding="utf-8")

    dfhesma = at.lightcurve.read_hesma_lightcurve(hesmafile)

    assert list(dfhesma.columns) == ["time", "bol"]
    assert dfhesma["bol"].to_list() == [2.0, 4.0]


def test_hesma_lightcurve_on_a_grid_with_more_panels_than_bands(tmp_path: Path) -> None:
    """Four bands take a grid of six panels. The strict zip of the panels and the bands then stopped the plot."""
    hesmafile = tmp_path / "hesma_model.dat"
    hesmafile.write_text("# t U B V R\n1.0 1.0 2.0 3.0 4.0\n5.0 5.0 6.0 7.0 8.0\n", encoding="utf-8")
    _fig, axesgrid = plt.subplots(2, 3)
    axes = list(axesgrid.flatten())
    at.lightcurve.plotlightcurve.plot_hesma_lightcurve(
        axes,
        ["U", "B", "V", "R"],
        argparse.Namespace(plot_hesma_model=str(hesmafile), timemin=None, timemax=None),
        None,
    )

    assert [len(axis.get_lines()) for axis in axes] == [1, 1, 1, 1, 0, 0]
    assert np.allclose(np.asarray(axes[3].get_lines()[0].get_ydata(), dtype=float), [4.0, 8.0])


@mock.patch.object(mplax.Axes, "errorbar", side_effect=mplax.Axes.errorbar, autospec=True)
@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_lightcurve_plot_reference_colors(
    mockplot: mock.MagicMock, mockerrorbar: mock.MagicMock, tmp_path: Path
) -> None:
    """The reference light curves get black and then grey, and the model keeps the first colour of the cycle."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=["AT2017gfo_smarttetal2017.txt", modelpath, "AT2017gfo_waxmanetal2018.txt"],
        outputfile=tmp_path,
    )

    assert [callargs.kwargs["color"] for callargs in mockerrorbar.call_args_list] == ["0.0", "0.4"]

    modelcolors = [callargs.kwargs["color"] for callargs in mockplot.call_args_list if "color" in callargs.kwargs]
    assert modelcolors == ["C0"]


@pytest.mark.parametrize("plotkwargs", [{}, {"filter": ["B"]}, {"colour_evolution": ["B-V"]}])
@mock.patch.object(mplax.Axes, "errorbar", side_effect=mplax.Axes.errorbar, autospec=True)
@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_lightcurve_plot_linewidth_arg(
    mockplot: mock.MagicMock, mockerrorbar: mock.MagicMock, plotkwargs: dict[str, t.Any], tmp_path: Path
) -> None:
    """The -linewidth list sets the line width of each series on the bolometric, band, and colour plots."""
    bolometric = not plotkwargs
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath, modelpath, *(["AT2017gfo_waxmanetal2018.txt"] if bolometric else [])],
        linewidth=[0.5, 7.0, 2.5],
        outputfile=tmp_path,
        **plotkwargs,
    )

    linewidths = [
        callargs.kwargs.get("linewidth") for callargs in mockplot.call_args_list if "label" in callargs.kwargs
    ]
    assert linewidths == [0.5, 7.0]

    if bolometric:
        assert mockerrorbar.call_args.kwargs["elinewidth"] == pytest.approx(2.5)
        assert mockerrorbar.call_args.kwargs["capthick"] == pytest.approx(2.5)


@mock.patch.object(mplax.Axes, "legend", side_effect=mplax.Axes.legend, autospec=True)
def test_lightcurve_plot_keeps_the_series_order(mocklegend: mock.MagicMock, tmp_path: Path) -> None:
    """The legend and the draw order follow the model path list, whatever the position of a reference light curve."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=["AT2017gfo_smarttetal2017.txt", modelpath, "AT2017gfo_waxmanetal2018.txt"],
        label=["first", "second", "third"],
        outputfile=tmp_path,
    )

    assert mocklegend.call_args.kwargs["labels"] == ["first", "second", "third"]

    # matplotlib draws artists of equal zorder in the order that the axes received them
    seriesartists = [
        artist
        for handle in mocklegend.call_args.kwargs["handles"]
        for artist in (handle.get_children() if isinstance(handle, ErrorbarContainer) else [handle])
    ]
    assert len({artist.get_zorder() for artist in seriesartists}) == 1


@mock.patch.object(mplax.Axes, "legend", side_effect=mplax.Axes.legend, autospec=True)
def test_lightcurve_plot_legend_labels_take_the_series_colours(mocklegend: mock.MagicMock, tmp_path: Path) -> None:
    """Each legend label has the colour of its series, for a model line and for a series with error bars."""
    seriescolours = ["tab:green", "tab:red", "0.4"]
    at.lightcurve.plot(
        argsraw=[],
        modelpath=["AT2017gfo_smarttetal2017.txt", modelpath, "AT2017gfo_waxmanetal2018.txt"],
        color=seriescolours,
        outputfile=tmp_path,
    )

    mocklegend.assert_called_once()
    legend = mocklegend.call_args.args[0].get_legend()
    labelcolours = [mplcolors.to_hex(text.get_color(), keep_alpha=True) for text in legend.get_texts()]
    assert labelcolours == [mplcolors.to_hex(color, keep_alpha=True) for color in seriescolours]


@mock.patch.object(mplax.Axes, "errorbar", side_effect=mplax.Axes.errorbar, autospec=True)
@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_lightcurve_plot_colors_survive_a_skipped_model(
    mockplot: mock.MagicMock, mockerrorbar: mock.MagicMock, tmp_path: Path
) -> None:
    """A model path that plots nothing must not shift the colour of every later series."""
    at.lightcurve.plot(
        argsraw=[], modelpath=["nonexistentmodelfolder", "AT2017gfo_smarttetal2017.txt", modelpath], outputfile=tmp_path
    )

    assert [callargs.kwargs["color"] for callargs in mockerrorbar.call_args_list] == ["0.0"]

    modelcolors = [callargs.kwargs["color"] for callargs in mockplot.call_args_list if "color" in callargs.kwargs]
    assert modelcolors == ["C1"]


@pytest.mark.parametrize(
    "datatext",
    [
        "time,magnitude,band\n270,13,B\n",
        "#MJD mag band\n270 13 B\n",
        "#time magnitude band\n270 13 400\n",
        "270, 4.5e40\n280, 4.0e40\n",
    ],
)
def test_bolometric_reader_refuses_a_table_in_a_different_format(tmp_path: Path, datatext: str) -> None:
    """The reader gave a traceback for these tables, or it read the magnitudes as luminosities."""
    datafile = tmp_path / "obs.csv"
    datafile.write_text(datatext, encoding="utf-8")
    with pytest.raises(ValueError, match="is not a bolometric light curve"):
        at.lightcurve.read_bol_reflightcurve_data(datafile)


def test_bolometric_reader_accepts_a_comment_with_the_word_band(tmp_path: Path) -> None:
    """The words of a comment become the column names, thus the name "band" alone does not show a band table."""
    datafile = tmp_path / "bol.txt"
    datafile.write_text("# optical band\n270 4.5e40\n", encoding="utf-8")
    dflightcurve, _ = at.lightcurve.read_bol_reflightcurve_data(datafile)
    assert dflightcurve.columns == ["time_days", "luminosity_erg/s"]


def test_find_bol_reflightcurve_file_reads_a_compressed_file(tmp_path: Path) -> None:
    """A reference light curve that is compressed must be found under the name of the plain file."""
    with lzma.open(tmp_path / "myref.txt.xz", "wt", encoding="utf-8") as compressedfile:
        compressedfile.write("#time_days lum\n1.0 2.0\n")

    assert at.lightcurve.find_bol_reflightcurve_file(tmp_path / "myref.txt") == tmp_path / "myref.txt.xz"
    assert at.lightcurve.path_is_reference_lightcurve(tmp_path / "myref.txt")
    assert at.lightcurve.find_bol_reflightcurve_file(tmp_path / "notafile.txt") is None


REFLIGHTCURVE = "AT2017gfo_smarttetal2017.txt"


def get_reflightcurve_errorbar_call(
    mockerrorbar: mock.MagicMock,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the times and luminosities that the reference light curve was drawn with."""
    assert mockerrorbar.call_count == 1
    callargs = mockerrorbar.call_args_list[0]

    return np.array(callargs[0][1]), np.array(callargs[0][2])


@mock.patch.object(mplax.Axes, "errorbar", side_effect=mplax.Axes.errorbar, autospec=True)
def test_bol_reflightcurve_erg_per_s(mockerrorbar: mock.MagicMock) -> None:
    """A bolometric reference light curve is plotted in erg/s by default.

    The values of the file reach the axis unchanged, with no round trip through Lsun.
    """
    at.lightcurve.plot(
        argsraw=[], modelpath=[REFLIGHTCURVE, modelpath], outputfile=outputpath / "lightcurve_reflightcurve_ergpers.pdf"
    )

    arr_time_d, arr_lum = get_reflightcurve_errorbar_call(mockerrorbar)

    assert np.isclose(arr_time_d[0], 0.638, rtol=1e-4)
    assert np.isclose(arr_lum[0], 1.1246049739669314e42, rtol=1e-4)
    dflightcurve, _metadata = at.lightcurve.read_bol_reflightcurve_data(REFLIGHTCURVE)
    assert np.array_equal(arr_lum, dflightcurve["luminosity_erg/s"].to_numpy())

    yerr = mockerrorbar.call_args_list[0][1]["yerr"]
    assert np.isclose(yerr[0][0], 2.7737755982632654e41, rtol=1e-4)
    assert np.isclose(yerr[1][0], 3.681894356120629e41, rtol=1e-4)


@mock.patch.object(mplax.Axes, "errorbar", side_effect=mplax.Axes.errorbar, autospec=True)
def test_bol_reflightcurve_lsun(mockerrorbar: mock.MagicMock) -> None:
    """A bolometric reference light curve must be converted to Lsun when the axis is in Lsun.

    Before the conversion was applied, the reference data stayed in erg/s and was drawn a factor of
    Lsun_to_erg_per_s above the ARTIS light curves on the same axis.
    """
    at.lightcurve.plot(
        argsraw=[], modelpath=[REFLIGHTCURVE, modelpath], Lsun=True, outputfile=outputpath / "lc_reflc_Lsun.pdf"
    )

    _arr_time_d, arr_lum = get_reflightcurve_errorbar_call(mockerrorbar)

    assert np.isclose(arr_lum[0], 1.1246049739669314e42 / Lsun_to_erg_per_s, rtol=1e-4)
    assert np.isclose(arr_lum[0], 2.9393752586e8, rtol=1e-4)

    yerr = mockerrorbar.call_args_list[0][1]["yerr"]
    assert np.isclose(yerr[0][0], 2.7737755982632654e41 / Lsun_to_erg_per_s, rtol=1e-4)
    assert np.isclose(yerr[1][0], 3.681894356120629e41 / Lsun_to_erg_per_s, rtol=1e-4)


def test_get_reflightcurve_yerr_nonpositive_luminosity_draws_no_bar() -> None:
    """A luminosity at or below zero has no magnitude, so it must not reach matplotlib as an infinite bar.

    matplotlib adds the error to the value, and inf + -inf warns and yields NaN.
    """
    lum = np.array([0.0, -1e42, 1e42])
    errminus = np.array([1e41, 1e41, 1e41])
    errplus = np.array([1e41, 1e41, 1e41])

    yerr, unbounded = at.lightcurve.plotlightcurve.get_reflightcurve_yerr(lum, errminus, errplus, "mag")

    assert np.all(np.isfinite(yerr[0])), yerr[0]
    assert np.all(np.isfinite(yerr[1])), yerr[1]
    assert np.allclose(yerr[0][:2], 0.0)
    assert np.allclose(yerr[1][:2], 0.0)
    # a point with no magnitude is not an open faint side, it is not drawn at all
    assert not unbounded[:2].any()
    assert yerr[0][2] > 0.0


@mock.patch.object(mplax.Axes, "errorbar", side_effect=mplax.Axes.errorbar, autospec=True)
def test_bol_reflightcurve_unbounded_bar_keeps_the_bright_half_and_gets_an_arrow(
    mockerrorbar: mock.MagicMock, tmp_path: Path
) -> None:
    """An error bar reaching zero luminosity keeps its bright half, plus an arrow pointing at the faint side.

    Putting NaN in the faint row instead makes matplotlib collapse the segment to a single vertex, so the
    finite bright half disappears with it. The arrow direction is fixed at the errorbar call, and a
    magnitude axis is inverted only after every series is drawn, so the default direction is the wrong one.
    """
    reffile = tmp_path / "unbounded_reflightcurve.txt"
    reffile.write_text(
        "#time_days luminosity_erg/s luminosity_errminus_erg/s luminosity_errplus_erg/s\n"
        "2.0 1e42 5e41 5e41\n"
        "3.0 1e42 2e42 5e41\n",
        encoding="utf-8",
    )

    _fig, axis = plt.subplots()
    at.lightcurve.plotlightcurve.plot_bol_reflightcurve(axis, reffile, "mag", color="0.0")
    at.plottools.invert_magnitude_yaxis(axis)

    barcall, arrowcall = mockerrorbar.call_args_list
    yerr = barcall[1]["yerr"]
    assert np.all(np.isfinite(yerr[0]))
    assert np.all(np.isfinite(yerr[1]))
    assert yerr[0][1] > 0.0, "the bright half of the unbounded bar must still be drawn"
    assert np.isclose(yerr[1][1], 0.0), "the faint half has no length, so matplotlib keeps the bright one"

    assert arrowcall[1]["lolims"] is True
    assert np.allclose(arrowcall[0][1], [3.0]), "only the unbounded point gets an arrow"

    ymin, ymax = axis.get_ylim()
    assert ymin > ymax, "this test only means anything on an inverted magnitude axis"
    arrowcontainer = axis.containers[-1]
    assert isinstance(arrowcontainer, ErrorbarContainer)
    carets = [line.get_marker() for line in arrowcontainer.lines[1]]
    assert carets == [mplmarkers.CARETDOWNBASE], carets


def test_bol_reflightcurve_empty_label_stays_out_of_the_legend() -> None:
    """An explicit -label "" keeps a positional reference curve out of the legend, and the series keeps its name.

    Only a missing label takes the file metadata for the legend. A series with the label "" has no legend entry in
    matplotlib. The log and the tables gave such a series an empty name.
    """
    _fig, axis = plt.subplots()
    plottedpoints: list[pl.DataFrame] = []
    seriesname = at.lightcurve.plotlightcurve.plot_bol_reflightcurve(
        axis, "AT2017gfo_smarttetal2017.txt", "erg/s", color="0.0", label="", plottedpoints=plottedpoints
    )
    assert axis.get_legend_handles_labels()[1] == []
    assert seriesname
    assert seriesname != "None"
    assert plottedpoints[0]["model"].unique().to_list() == [seriesname]

    at.lightcurve.plotlightcurve.plot_bol_reflightcurve(
        axis, "AT2017gfo_smarttetal2017.txt", "erg/s", color="0.0", label=None
    )
    assert axis.get_legend_handles_labels()[1] == [seriesname]


@mock.patch.object(mplax.Axes, "errorbar", side_effect=mplax.Axes.errorbar, autospec=True)
def test_bol_reflightcurve_magnitude_asymmetric(mockerrorbar: mock.MagicMock) -> None:
    """A reference curve with asymmetric luminosity errors gets asymmetric magnitude error bars.

    AT2017gfo_smarttetal2017.txt has errors that are symmetric in log10(luminosity), so its two magnitude
    error bar rows are equal and cannot catch a swapped or symmetric-only implementation.
    """
    reflightcurve = "AT2017gfo_waxmanetal2018.txt"
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[reflightcurve, modelpath],
        magnitude=True,
        outputfile=outputpath / "lc_reflc_mag_asym.pdf",
    )

    dflightcurve, _metadata = at.lightcurve.read_bol_reflightcurve_data(reflightcurve)
    lum_erg_per_s = dflightcurve["luminosity_erg/s"].to_numpy()
    errminus = dflightcurve["luminosity_errminus_erg/s"].to_numpy()
    errplus = dflightcurve["luminosity_errplus_erg/s"].to_numpy()

    # computed from the luminosity ratios rather than from the function under test, so that swapping the two
    # rows of get_reflightcurve_yerr fails here instead of swapping the expectation with it
    expected = [
        2.5 * np.log10((lum_erg_per_s + errplus) / lum_erg_per_s),
        2.5 * np.log10(lum_erg_per_s / (lum_erg_per_s - errminus)),
    ]

    yerr = mockerrorbar.call_args_list[0][1]["yerr"]
    assert np.allclose(yerr[0], expected[0])
    assert np.allclose(yerr[1], expected[1])
    assert not np.allclose(yerr[0], yerr[1], rtol=1e-2), "this file must exercise the asymmetric branch"


@pytest.mark.parametrize("lumunit", ["erg/s", "Lsun", "magnitude"])
@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_plotdeposition(mockplot: mock.MagicMock, lumunit: str) -> None:
    """Deposition curves are drawn in the y axis units, in every unit mode.

    plot_energy_rates() appends a suffix to the caller's label and selects its own linestyle and
    colour, so those keys must not also arrive in the **plotkwargs splat, which used to raise
    "got multiple values for keyword argument".
    """
    plotkwargs: dict[str, t.Any] = {} if lumunit == "erg/s" else {lumunit: True}

    with warnings.catch_warnings():
        # a zero deposition rate has no magnitude, but it must not warn
        warnings.simplefilter("error", RuntimeWarning)

        # a free-threading build warns when it takes the GIL back to import fontTools, which matplotlib
        # needs for a pdf. That belongs to the library, thus it must not fail this test
        warnings.filterwarnings("ignore", message=".*global interpreter lock.*", category=RuntimeWarning)

        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath_classic_3d],
            plotdeposition=True,
            outputfile=outputpath / f"lc_deposition_{lumunit.replace('/', '')}.pdf",
            **plotkwargs,
        )

    gammadep_lsun = at.scan_deposition(modelpath_classic_3d).collect()["gammadep_Lsun"].to_numpy()
    with np.errstate(divide="ignore"):
        expected = {
            "erg/s": gammadep_lsun * Lsun_to_erg_per_s,
            "Lsun": gammadep_lsun,
            "magnitude": Mbol_sun - 2.5 * np.log10(gammadep_lsun),
        }[lumunit]

    gammacurves = [
        callargs
        for callargs in mockplot.call_args_list
        if str(callargs.kwargs.get("label", "")).endswith(r"$\dot{E}_{dep,\gamma}$")
    ]
    assert len(gammacurves) == 1
    assert np.allclose(np.asarray(gammacurves[0][0][2], dtype=float), expected, equal_nan=True)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_energy_rates_keep_the_time_range_of_the_light_curve(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """The points outside the time range set the y range, except for the nearest one beyond each end."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        deposition=["gamma"],
        timemin=5.8,
        timemax=6.5,
        outputfile=tmp_path / "lc.pdf",
    )
    times = np.asarray(mockplot.call_args.args[1])
    assert times.min() <= 5.8 < times[1]
    assert times[-2] < 6.5 <= times.max()


@pytest.mark.parametrize(
    ("options", "expectedtitle"),
    [
        ([str(modelpath), "--title", "--rpkt", "--gamma"], "TEST MODEL"),
        ([str(REFLIGHTCURVE), "--title", "My title"], "My title"),
    ],
)
def test_title_names_the_model_or_takes_the_text(options: list[str], expectedtitle: str, tmp_path: Path) -> None:
    """The gamma-ray curve that the model does not have changed the title, and a reference file gave no title."""
    with mock.patch.object(mplax.Axes, "set_title", autospec=True) as mocktitle:
        at.lightcurve.plot(argsraw=[*options, "-o", str(tmp_path / "lc.pdf")])
    assert [callargs.args[1] for callargs in mocktitle.call_args_list] == [expectedtitle]


@mock.patch.object(mplax.Axes, "legend", side_effect=mplax.Axes.legend, autospec=True)
def test_nomodelname_applies_to_the_direction_bins(mocklegend: mock.MagicMock, tmp_path: Path) -> None:
    """The legend of the bolometric plot kept the model name."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        plotviewingangle=[0, 1],
        nomodelname=True,
        outputfile=tmp_path / "lc.pdf",
    )
    labels = mocklegend.call_args.kwargs["labels"]
    assert len(labels) == 2
    assert all(label.startswith("-1.0 ≤ cos θ") for label in labels), labels


@pytest.mark.parametrize("plotkwargs", [{}, {"filter": ["B", "V"]}, {"colour_evolution": ["B-V"]}])
def test_reference_series_take_their_label_and_alpha(plotkwargs: dict[str, t.Any], tmp_path: Path) -> None:
    """The --label entry of a --reflightcurves file had no effect, and each panel had one band name for each model."""
    reffile = tmp_path / "ref.txt"
    reffile.write_text(
        "time band magnitude\n" + "".join(f"{time} {band} -13\n" for time in (260, 280) for band in "BV")
        if plotkwargs
        else "260 1e40\n280 9e39\n",
        encoding="utf-8",
    )
    (tmp_path / "ref.txt.meta.yml").write_text("label: ref\ntimecorrection: 0\ndist_mpc: 1\n", encoding="utf-8")
    with mock.patch.object(at.lightcurve.plotlightcurve, "save_figure") as mocksave:
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath, modelpath],
            reflightcurves=[str(reffile)],
            label=["first", "second", "My reference"],
            linealpha=[1.0, 1.0, 0.3],
            outputfile=tmp_path / "lc.pdf",
            **plotkwargs,
        )
    axes = mocksave.call_args.args[0].axes
    for axis in axes:
        assert [line.get_alpha() for line in axis.lines if line.get_label() == "My reference"] == [0.3]
    if len(axes) > 1:
        assert [[text.get_text() for text in axis.texts] for axis in axes] == [["B"], ["V"]]


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_plotthermalisation(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """--plotthermalisation draws the deposition rate over the emission rate of each particle, and the Barnes curves.

    The ratios and the Barnes curves go in the panel below the light curves, and each ratio takes the -linewidth value.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        plotthermalisation=True,
        linewidth=[2.5],
        outputfile=tmp_path / "lc_thermalisation.pdf",
    )

    depdata = at.scan_deposition(modelpath_classic_3d).collect()
    ratiocalls = {
        callargs.kwargs["label"]: callargs
        for callargs in mockplot.call_args_list
        if r"\middle/" in str(callargs.kwargs.get("label", ""))
    }
    assert len(ratiocalls) == 3
    gammacall = next(callargs for label, callargs in ratiocalls.items() if r"dep,\gamma" in label)
    assert np.allclose(
        np.asarray(gammacall.args[2], dtype=float),
        (depdata["gammadep_Lsun"] / depdata["eps_gamma_Lsun"]).to_numpy(),
        equal_nan=True,
    )
    assert {callargs.kwargs["linewidth"] for callargs in ratiocalls.values()} == {2.5}
    barnescalls = [callargs for callargs in mockplot.call_args_list if "Barnes" in str(callargs.kwargs.get("label"))]
    assert len(barnescalls) == 3
    thermaxes = {id(callargs.args[0]) for callargs in [*ratiocalls.values(), *barnescalls]}
    assert len(thermaxes) == 1
    lightcurveaxis = mockplot.call_args_list[0].args[0]
    assert id(lightcurveaxis) not in thermaxes


@mock.patch.object(mplax.Axes, "errorbar", side_effect=mplax.Axes.errorbar, autospec=True)
def test_reflightcurves_arg_draws_error_bars(mockerrorbar: mock.MagicMock) -> None:
    """--reflightcurves must draw the same curve as a positional reference file, error bars included."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath],
        reflightcurves=[REFLIGHTCURVE],
        magnitude=True,
        outputfile=outputpath / "lc_reflightcurves_arg.pdf",
        write_data=True,
    )

    dflightcurve, _metadata = at.lightcurve.read_bol_reflightcurve_data(REFLIGHTCURVE)
    lum_erg_per_s = dflightcurve["luminosity_erg/s"].to_numpy()

    _arr_time_d, arr_mag = get_reflightcurve_errorbar_call(mockerrorbar)
    assert np.allclose(arr_mag, Mbol_sun - 2.5 * np.log10(lum_erg_per_s / Lsun_to_erg_per_s))

    yerr = mockerrorbar.call_args_list[0][1]["yerr"]
    expected, _unbounded = at.lightcurve.plotlightcurve.get_reflightcurve_yerr(
        lum_erg_per_s,
        dflightcurve["luminosity_errminus_erg/s"].to_numpy(),
        dflightcurve["luminosity_errplus_erg/s"].to_numpy(),
        "mag",
    )
    assert np.allclose(yerr[0], expected[0])
    assert np.allclose(yerr[1], expected[1])

    # the table gave the error sizes in erg/s, and the figure draws them in magnitudes with the sides swapped
    dftable = pl.read_csv(
        outputpath / "lc_reflightcurves_arg.txt",
        separator=" ",
        null_values="nan",
        comment_prefix="#",
        infer_schema_length=None,
    ).filter(pl.col("escape_type") == "reference")
    assert np.allclose(dftable["mag_errlower"], yerr[0], rtol=1e-6, atol=0)
    assert np.allclose(dftable["mag_errupper"], yerr[1], rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    ("dirbins", "colour_evolution"),
    [([0], ["B-V"]), ([0, 1], ["B-V"]), ([0], ["U-B", "B-V"]), ([0, 1], ["U-B", "B-V"])],
)
@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_colour_evolution_plot_yaxis_is_inverted(
    mockplot: mock.MagicMock, dirbins: list[int], colour_evolution: list[str]
) -> None:
    """The colour axis points downwards however many direction bins and filter pairs are drawn.

    invert_yaxis() toggles rather than sets, and the subplots share one y axis, so inverting once per plotted
    line left the axis the right way up whenever an even number of lines was drawn.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        colour_evolution=colour_evolution,
        plotviewingangle=dirbins,
        timemin=5,
        timemax=8,
        outputfile=outputpath / "lc_colourevolution_inverted.pdf",
    )

    axes = {id(callargs[0][0]): callargs[0][0] for callargs in mockplot.call_args_list}
    assert axes
    for axis in axes.values():
        ymin, ymax = axis.get_ylim()
        assert ymin > ymax, f"the colour axis is not inverted for {len(dirbins)} bins and {colour_evolution}"


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_colour_evolution_plot_dirbin_colours_avoid_the_model_colours(mockplot: mock.MagicMock) -> None:
    """A direction bin must not be given the colour that a whole model was assigned.

    The direction bin palette and the per-model colours are two independent sources drawn on one set of axes,
    and both used to start at the first colour of the matplotlib cycle.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath, modelpath_classic_3d],
        colour_evolution=["B-V"],
        plotviewingangle=[0, 1],
        timemin=5,
        timemax=8,
        outputfile=outputpath / "lc_colourevolution_colours.pdf",
    )

    colors = [mplcolors.to_hex(callargs.kwargs["color"]) for callargs in mockplot.call_args_list]
    assert len(colors) == 3
    assert len(set(colors)) == len(colors), colors


@pytest.mark.parametrize("plotalpha", [False, True])
@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_plotalphadeposition_draws_the_alpha_curves(mockplot: mock.MagicMock, plotalpha: bool) -> None:
    """The alpha decay curves are drawn only when -plotalphadeposition asks for them."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        plotdeposition=not plotalpha,
        plotalphadeposition=plotalpha,
        outputfile=outputpath / "lc_alphadep.pdf",
    )

    labels = [str(callargs.kwargs.get("label")) for callargs in mockplot.call_args_list]
    assert any(r"\alpha" in label for label in labels) == plotalpha, labels
    # the gamma and beta curves are drawn either way, so the alpha rates can be compared against them
    assert any(r"\gamma" in label for label in labels), labels


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_deposition_curves_do_not_reuse_a_model_colour(mockplot: mock.MagicMock) -> None:
    """The deposition curves take their colours from the axis cycle, which the model colours were removed from.

    A hardcoded colour would collide with whichever model get_series_colors happened to give that colour to.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d, modelpath_classic_3d],
        plotalphadeposition=True,
        timemin=3,
        timemax=8,
        outputfile=outputpath / "lc_deposition_colours.pdf",
    )

    lines = [
        (str(callargs.kwargs.get("label")), color)
        for callargs in mockplot.call_args_list
        if (color := callargs.kwargs.get("color")) is not None
    ]
    modelcolors = {mplcolors.to_hex(color) for label, color in lines if "dot" not in label}
    depositioncolors = {mplcolors.to_hex(color) for label, color in lines if "dot" in label}

    assert modelcolors
    assert depositioncolors
    assert not modelcolors & depositioncolors, f"{modelcolors} and {depositioncolors} share a colour"


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_plotdeposition_does_not_inherit_the_light_curve_style(mockplot: mock.MagicMock) -> None:
    """The deposition curves take their style from the command line, not from the last direction bin drawn.

    plot_artis_lightcurve mutates its plot kwargs per direction bin, and those used to ride into the
    deposition curves, drawing them semi-transparent and above the light curves for no stated reason.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        plotdeposition=True,
        plotviewingangle=[0, 1],
        colorbarphi=True,
        outputfile=outputpath / "lc_deposition_style.pdf",
    )

    depositionkwargs = [
        callargs.kwargs for callargs in mockplot.call_args_list if r"\dot{E}" in str(callargs.kwargs.get("label"))
    ]
    assert depositionkwargs
    for kwargs in depositionkwargs:
        assert "alpha" not in kwargs
        assert "zorder" not in kwargs


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_plotdeposition_is_drawn_once_per_model(mockplot: mock.MagicMock) -> None:
    """A model draws its deposition rates once, however many light curve series it contributes.

    plot_artis_lightcurve runs once per escape type and once per top nuclide, and the deposition rates were
    drawn on every run: the gamma-ray series repeated all three curves in new colours, labelled with the
    gamma-ray series name even though the deposition rates have nothing to do with the escape type.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        gamma=True,
        rpkt=True,
        plotdeposition=True,
        outputfile=outputpath / "lc_deposition_gamma_and_rpkt.pdf",
    )

    depositionlabels = [
        str(callargs.kwargs.get("label"))
        for callargs in mockplot.call_args_list
        if r"\dot{E}" in str(callargs.kwargs.get("label"))
    ]
    assert depositionlabels
    assert len(depositionlabels) == len(set(depositionlabels)), depositionlabels
    # the deposition rates are a model property, so they keep the model name rather than the gamma series name
    assert not any(r"$\gamma$ $\dot{E}" in label for label in depositionlabels), depositionlabels


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_lightcurve_plot_one_sided_time_limit_keeps_the_data_in_view(mockplot: mock.MagicMock) -> None:
    """A -timemin with no -timemax leaves the right hand side fitted to the light curve.

    Setting a one-sided limit before anything is drawn turns autoscaling off, freezing the other side at the
    default 0-1 view instead of the range of the data.
    """
    at.lightcurve.plot(argsraw=[], modelpath=modelpath, timemin=250.0, outputfile=outputpath / "lc_timemin_only.pdf")

    axis = mockplot.call_args_list[0][0][0]
    xmin, xmax = axis.get_xlim()
    assert np.isclose(xmin, 250.0)
    assert xmax > 300.0, xmax


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_averaged_direction_bin_magnitude_is_rebuilt(mockplot: mock.MagicMock) -> None:
    """Averaging direction bins averages the luminosity, so the magnitude must be rebuilt from the result.

    average_direction_bins takes the mean of every column, and a magnitude is logarithmic: the mean of the
    magnitudes is not the magnitude of the mean luminosity, and one dark bin sends the mean to inf.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=modelpath_classic_3d,
        magnitude=True,
        plotviewingangle=[0],
        average_over_phi_angle=True,
        outputfile=outputpath / "lc_averagedphi_mag.pdf",
    )

    lcpath = at.firstexisting("light_curve_res.out", folder=modelpath_classic_3d, tryzipped=True)
    averaged = at.misc.average_direction_bins(
        at.lightcurve.scan_lightcurve(lcpath, directionresolved=True), overangle="phi"
    )[0].collect()
    lum_lsun_by_time = dict(zip(averaged["time_days"], averaged["luminosity_Lsun"], strict=True))
    meanofmags_by_time = dict(zip(averaged["time_days"], averaged["mag"], strict=True))

    arr_time_d = np.array(mockplot.call_args_list[0][0][1])
    arr_mag = np.array(mockplot.call_args_list[0][0][2])
    assert arr_time_d.size > 0

    with np.errstate(divide="ignore"):
        expected = Mbol_sun - 2.5 * np.log10(np.array([lum_lsun_by_time[t_d] for t_d in arr_time_d]))
    assert np.allclose(arr_mag, expected, equal_nan=True)

    meanofmags = np.array([meanofmags_by_time[t_d] for t_d in arr_time_d])
    assert not np.allclose(arr_mag, meanofmags, equal_nan=True), "the stale mean of the magnitudes was plotted"
    assert np.isfinite(arr_mag).sum() > np.isfinite(meanofmags).sum(), "a dark bin still poisons the average"


def test_colour_evolution_plot_leaves_the_filter_arg_alone(tmp_path: Path) -> None:
    """The band selection must not be written back onto args.filter, which main() dispatches on.

    A caller that reuses one Namespace would otherwise take the band light curve branch on the second call
    and silently draw a different plot.
    """
    parser = argparse.ArgumentParser()
    at.lightcurve.addargs(parser)
    args = parser.parse_args([])
    args.modelpath = [modelpath]
    args.colour_evolution = ["U-B", "B-V"]
    args.outputfile = tmp_path

    at.lightcurve.plot(args=args)

    assert not args.filter


@mock.patch.object(mplax.Axes, "set_ylabel", side_effect=mplax.Axes.set_ylabel, autospec=True)
@pytest.mark.parametrize("magnitude", [False, True])
def test_lightcurve_ylabel_names_deposition_only_when_it_is_drawn(
    mockylabel: mock.MagicMock, magnitude: bool, tmp_path: Path
) -> None:
    """Asking for deposition rates is not drawing them, so a run with no ARTIS model must not claim them."""
    at.lightcurve.plot(
        argsraw=[], modelpath=[REFLIGHTCURVE], plotdeposition=True, magnitude=magnitude, outputfile=tmp_path / "lc.pdf"
    )

    ylabels = [callargs[0][1] for callargs in mockylabel.call_args_list]
    assert ylabels
    assert all(r"\dot" not in ylabel for ylabel in ylabels), ylabels


def run_set_scatterplot_plot_params(
    magnitudes: Sequence[float], ymin: float | None, ymax: float | None
) -> tuple[float, float, float]:
    """Plot the magnitudes, apply the shared scatter plot setup, and return xmax, ymin, ymax."""
    _fig, axis = plt.subplots()
    axis.plot([1.0, 10.0], list(magnitudes))
    args = argparse.Namespace(colouratpeak=False, ymin=ymin, ymax=ymax, colorbarcostheta=False, colorbarphi=False)

    viewingangleanalysis.set_scatterplot_plot_params(axis, args)

    ymin, ymax = axis.get_ylim()
    return axis.get_xlim()[1], ymin, ymax


@pytest.mark.parametrize("plottype", ["bolometric", "band", "colour_evolution"])
@mock.patch.object(mplax.Axes, "set_xlim", side_effect=mplax.Axes.set_xlim, autospec=True)
def test_time_limits_reach_every_figure(mockxlim: mock.MagicMock, plottype: str, tmp_path: Path) -> None:
    """-timemin/-timemax are this command's x limits, so every figure it draws must honour them."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath],
        timemin=260,
        timemax=300,
        outputfile=tmp_path,
        filter=["B"] if plottype == "band" else [],
        colour_evolution=["B-V"] if plottype == "colour_evolution" else [],
    )

    limits = [callargs[0][1:3] for callargs in mockxlim.call_args_list if len(callargs[0]) > 2]
    assert (260, 300) in limits, limits


def test_nonpositive_limit_on_a_log_axis_is_dropped(capsys: pytest.CaptureFixture[str]) -> None:
    """A log axis cannot show a limit at or below zero, so it is dropped with a message naming the argument."""
    _fig, axis = plt.subplots()
    axis.plot([1.0, 10.0], [1e40, 1e44])
    args = argparse.Namespace(logscaley=True, ymin=0.0, ymax=1e45, xmin=None, xmax=None)

    at.plottools.set_axis_properties(axis, args)

    # a warning goes to the standard error, thus --quiet keeps it
    assert "-ymin" in capsys.readouterr().err
    ymin, ymax = axis.get_ylim()
    assert ymin > 0.0, "the data must stay in view rather than the axis freezing at a rejected limit"
    assert np.isclose(ymax, 1e45)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_band_reflightcurve_is_drawn_once_per_panel(mockplot: mock.MagicMock) -> None:
    """A band reference file is read and drawn once for the whole figure, not once per band.

    plot_lightcurve_from_refdata already draws every band of the file onto its own panel, so calling it
    from inside the band loop drew each reference curve once per band. It also asserted a single axes,
    which a figure with more than one band never has, so -filter B V -reflightcurves raised AssertionError.
    """
    refdata = pl.DataFrame({
        "band": ["B", "B", "V", "V"],
        "time": [260.0, 280.0, 260.0, 280.0],
        "magnitude": [-13.0, -12.5, -13.2, -12.7],
    })

    with mock.patch.object(
        at.lightcurve.plotlightcurve, "read_reflightcurve_band_data", return_value=(refdata, {"label": "refband"})
    ) as mockread:
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath],
            filter=["B", "V"],
            reflightcurves=["fakeref.dat"],
            outputfile=outputpath / "lc_band_ref_once.pdf",
        )

    assert mockread.call_count == 1, "the reference file must be read once, not once per band"

    reflines = [callargs for callargs in mockplot.call_args_list if callargs[1].get("label") == "refband"]
    assert len(reflines) == 2, "one reference curve per band panel"
    assert {tuple(np.asarray(callargs[0][1])) for callargs in reflines} == {(260.0, 280.0)}


def test_alpha_deposition_colour_is_taken_only_when_it_is_drawn() -> None:
    """A colour taken but not drawn steps every later series along the cycle for nothing."""
    # the light curve, gamma, and beta take a colour each, and alpha takes one only when its curves are drawn
    for plotalphadeposition, nextcolorindex in ((False, 3), (True, 4)):
        _fig, axis = plt.subplots()
        args = at.misc.parse_cli_args(
            at.lightcurve.plotlightcurve.addargs,
            None,
            None,
            [],
            {"plotdeposition": True, "plotalphadeposition": plotalphadeposition},
        )
        at.lightcurve.plotlightcurve.resolve_energy_rate_args(args)
        at.lightcurve.plotlightcurve.plot_energy_rates(axis, None, modelpath_classic_3d, "modelname", args)

        cyclecolors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        assert at.plottools.get_next_color(axis) == cyclecolors[nextcolorindex]


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_band_plot_colorbar_keeps_the_labels_it_does_not_name(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """The colour bar names a direction bin, thus it takes the legend entry of a direction bin alone.

    The band plot gave no label to any series of a model with a colour bar. Thus the angle-averaged curve
    and a -label that the user gave both left the legend.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        filter=["B"],
        plotviewingangle=[-1, 0],
        colorbarcostheta=True,
        label=["My model"],
        timemin=5,
        timemax=8,
        outputfile=tmp_path,
    )

    labels = [callargs.kwargs["label"] for callargs in mockplot.call_args_list]
    assert len(labels) == 2
    assert labels[0] == "My model", "the angle-averaged curve is not a direction bin of the colour bar"
    assert labels[1] is None, labels


def test_colorbar_direction_bin_warns_of_hidden_values(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A direction bin of a colour bar has no legend entry, and the check of the hidden values skipped its line."""
    at.lightcurve.plot(
        argsraw=["-ymax", "1e30"],
        modelpath=[modelpath_classic_3d],
        plotviewingangle=[0],
        colorbarcostheta=True,
        outputfile=tmp_path,
    )
    assert re.search(
        r"does not show these values of '[^']*direction bin 0': values above the top", capsys.readouterr().err
    )


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_plotcmf_leaves_the_next_direction_bin_alone(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """The comoving frame curve is thin and dashed, and the next direction bin keeps the rest-frame style.

    The two styles went into the plot kwargs that every direction bin shares. Thus every curve after
    the first comoving frame curve was dashed. Such a curve also lost the width that -linewidth gave.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        plotcmf=True,
        plotviewingangle=[0, 1],
        linewidth=[3.0],
        timemin=5,
        timemax=8,
        outputfile=tmp_path,
    )

    styles = [
        (callargs.kwargs.get("linewidth"), callargs.kwargs.get("linestyle")) for callargs in mockplot.call_args_list
    ]
    assert len(styles) == 4
    # one rest-frame curve and one comoving frame curve for each of the two direction bins
    assert styles[0] == styles[2] == (3.0, None)
    assert styles[1] == styles[3] == (1, "dashed")


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_plotcmf_draws_the_unlabelled_series_of_a_colorbar(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """A colour bar leaves a series with no label, thus the comoving frame curve has no label to mark.

    The command asserted that the label was there, thus --plotcmf with a colour bar stopped with an
    AssertionError before it drew anything.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        plotcmf=True,
        plotviewingangle=[0, 1],
        colorbarphi=True,
        timemin=5,
        timemax=8,
        outputfile=tmp_path,
    )

    labels = [callargs.kwargs["label"] for callargs in mockplot.call_args_list]
    assert labels == [None] * 4


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_band_plot_first_dirbin_takes_the_color_arg(mockplot: mock.MagicMock) -> None:
    """A -color value is removed from the cycle for the model, so one of its lines has to use it.

    The band figure gave every line of a multi-bin model a cycle colour, so the requested colour was
    reserved and then drawn nowhere. The bolometric figure has always given it to the first bin.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        filter=["B"],
        plotviewingangle=[0, 1],
        color=["magenta"],
        timemin=5,
        timemax=8,
        outputfile=outputpath / "lc_band_dirbin_color.pdf",
    )

    colors = [
        mplcolors.to_hex(callargs[1]["color"]) for callargs in mockplot.call_args_list if callargs[1].get("color")
    ]
    assert mplcolors.to_hex("magenta") in colors, colors


def test_scatterplot_magnitude_axis_stays_inverted_with_limits() -> None:
    """The magnitude axis points downwards with -ymin and -ymax, and with no limits.

    set_ylim sorts the pair again, thus it lost an inversion that came before it. The scatter setup read args.xmin,
    which the light curve parser does not make, thus each --make_viewing_angle_peakmag_* run stopped.
    """
    _xmax, ymin, ymax = run_set_scatterplot_plot_params([-19.0, -15.0], ymin=-20.0, ymax=-14.0)

    assert ymin > ymax, "the magnitude axis must point downwards even when -ymin/-ymax are given"
    assert np.isclose(ymin, -14.0)
    assert np.isclose(ymax, -20.0)

    xmax, ymin, ymax = run_set_scatterplot_plot_params([15.0, 19.0], ymin=None, ymax=None)

    assert ymin > ymax, "the magnitude axis must point downwards"
    # neither side falls back to the default 0-1 view when no limit was given
    assert xmax >= 10.0
    assert ymin >= 19.0


def test_lightcurve_print_data_survives_quiet(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """--print_data prints the plotted data, thus --quiet must keep it.

    addarg_quiet names the arguments whose product is the standard output, and run_command reads them.
    Only the dispatcher applies the redirection, thus the test gives a command line and not a keyword.
    """
    import artistools.__main__

    common = ["plotlightcurves", str(modelpath), "-o", str(tmp_path)]
    artistools.__main__.main(argsraw=[*common, "--print_data", "--quiet"])
    withdata = capsys.readouterr().out

    artistools.__main__.main(argsraw=[*common, "--quiet"])
    withoutdata = capsys.readouterr().out

    assert not withoutdata, "--quiet alone must hide the progress messages"
    assert withdata, "print_product writes the product, thus --quiet must keep it"

    # a script reads the product, thus no progress message may stand around it
    assert "====>" not in withdata
    assert "Reading " not in withdata
    # the polars display of a table shows only ten rows, thus the product is the table as text with every row
    # an empty line separates the table of the light curve from the table _summary of the summary lines
    curvetext, summarytext = withdata.split("\n\n")
    datalines = curvetext.splitlines()
    assert datalines[0].startswith("model modelpath escape_type dirbin time_days ")
    # the figure draws only the valid range of the light curve, thus the table gives only these timesteps
    assert 10 < len(datalines) - 1 < len(at.get_timestep_times(modelpath))
    assert all(line.endswith(" true") for line in datalines[1:])
    assert summarytext.splitlines()[0].startswith("series point_count ")
    assert len(summarytext.splitlines()) == 2


def test_lightcurve_reference_data_takes_a_day_range(tmp_path: Path) -> None:
    """A range in days needs no timestep data, thus reference data alone still takes -timedays.

    apply_time_range_args gave the first path to get_time_range, which searches for the files of an
    ARTIS model. A reference light curve holds none, thus the command stopped before it drew anything.
    """
    at.lightcurve.plot(argsraw=["AT2017gfo_smarttetal2017.txt", "-timedays", "2-5", "-o", str(tmp_path / "ref.pdf")])

    assert (tmp_path / "ref.pdf").is_file()


def test_lightcurve_day_range_of_a_model_clamps_to_its_timesteps() -> None:
    """A model in the list gives the timestep times, thus the range still clamps to a timestep edge."""
    withmodel = argparse.Namespace(timestep=None, timedays="260-300", timemin=None, timemax=None)
    at.misc.apply_time_range_args(withmodel, [modelpath])

    reference = argparse.Namespace(timestep=None, timedays="260-300", timemin=None, timemax=None)
    at.misc.apply_time_range_args(reference, ["AT2017gfo_smarttetal2017.txt"])

    # the model clamps to the start and the end of a timestep, and the reference data take the range
    assert withmodel.timemin > 260.0
    assert withmodel.timemax < 300.0
    assert np.isclose(reference.timemin, 260.0)
    assert np.isclose(reference.timemax, 300.0)


def test_lightcurve_timestep_takes_a_path_that_names_a_file(tmp_path: Path) -> None:
    """A path can name the light curve file of a model, and -timestep must read the model folder of that file.

    get_time_range reads timesteps.out or input.txt of a model folder. The file went to it as it came, thus
    "light_curve.out -timestep 20" asked for light_curve.out/input.txt and stopped.
    """
    outputfile = tmp_path / "lc.pdf"
    at.lightcurve.plot(argsraw=[str(modelpath / "light_curve.out"), "-timestep", "20", "-o", str(outputfile)])

    assert outputfile.is_file(), "the command must draw the light curve of the file"


def test_angle_averaged_peakmag_without_filter_reads_the_averaged_file(tmp_path: Path) -> None:
    """--save_angle_averaged_peakmag_risetime_delta_m15_to_file without -filter fits dirbin -1.

    The branch forced dirbins to [-1] after it read the direction-resolved file, whose keys are
    0 to 99. Thus the command stopped with KeyError before this test existed.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        plotviewingangle=-2,
        save_angle_averaged_peakmag_risetime_delta_m15_to_file=True,
        timemin=3.2,
        timemax=7.5,
        outputfile=tmp_path,
    )

    assert list(tmp_path.glob("*angle_averaged_all_models_data.txt"))


@mock.patch.object(viewingangleanalysis, "save_figure")
def test_viewing_angle_fit_plot_keeps_magnitude_limits_inverted(
    mocksave: mock.MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """-ymin and -ymax in the order of a magnitude axis must stay inverted. invert_yaxis() toggled them back."""
    parser = argparse.ArgumentParser()
    at.lightcurve.plotlightcurve.addargs(parser)
    args = parser.parse_args(["-ymin", "-14", "-ymax", "-20"])
    args.timemin, args.timemax = 1.0, 20.0

    monkeypatch.chdir(tmp_path)
    at.lightcurve.viewingangleanalysis.make_plot_test_viewing_angle_fit(
        time=[1.0, 5.0, 20.0],
        magnitude=np.array([-16.0, -18.0, -15.0]),
        xfit=[1.0, 5.0, 20.0],
        fxfit=[-16.0, -18.0, -15.0],
        key="B",
        mag_after15days_polyfit=-15.5,
        tmax_polyfit=5.0,
        time_after15days_polyfit=20.0,
        modelname="model",
        angle=0,
        args=args,
    )

    mocksave.assert_called_once()
    ymin, ymax = mocksave.call_args.args[0].axes[0].get_ylim()
    assert ymin > ymax, "the plot must draw a brighter magnitude higher"


def test_viewing_angle_peakmag_export_without_filter_fits_each_direction_bin(tmp_path: Path) -> None:
    """--save_viewing_angle_peakmag_risetime_delta_m15_to_file without -filter fits each selected bin.

    Only the angle-averaged modes force dirbin -1. This export must keep the parsed direction bins
    and read the direction-resolved light curve file. The first column names the bin of each row, thus
    a reader needs no direction bin selection of its own.
    """

    def export_dirbins(dirbins: list[int], folder: Path) -> npt.NDArray[np.float64]:
        folder.mkdir()
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath_classic_3d],
            plotviewingangle=dirbins,
            save_viewing_angle_peakmag_risetime_delta_m15_to_file=True,
            timemin=3.2,
            timemax=7.5,
            outputfile=folder,
        )
        (datafile,) = folder.glob("*_viewing_angle_data.txt")
        return at.misc.read_wsv(datafile, comment_prefix="#").cast(pl.Float64).to_numpy()

    twobins = export_dirbins([0, 1], tmp_path / "twobins")
    assert twobins.shape == (2, 4), "the export holds one row per selected direction bin"
    assert twobins[:, 0].tolist() == [0.0, 1.0], "the first column names the direction bin of each row"

    # the values of a direction bin must not depend on the other bins of the selection
    onebin = export_dirbins([1], tmp_path / "onebin")
    assert onebin.shape == (1, 4)
    assert np.allclose(onebin[0, :3], twobins[1, :3])
    assert np.isnan(twobins[:, 3]).all()
    assert np.isnan(onebin[0, 3])


def test_viewing_angle_peakmag_without_filter_refuses_virtual_observers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], link_model_files: Callable[[Path, Path, tuple[str, ...]], None]
) -> None:
    """Without -filter the fit reads light_curve_res.out, which holds no virtual packet observer.

    The command read the direction bins of the real packets that had the numbers of the observers, and wrote that data
    as observer data.
    """
    modelcopy = tmp_path / "model"
    link_model_files(modelpath_classic_3d, modelcopy, ())
    (modelcopy / "vpkt.txt").symlink_to(at.get_path("testdata") / "vspecpolmodel" / "vpkt.txt")

    with pytest.raises(SystemExit):
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelcopy],
            plotvspecpol=[0],
            save_viewing_angle_peakmag_risetime_delta_m15_to_file=True,
            timemin=3.2,
            timemax=7.5,
            outputfile=tmp_path,
        )

    assert "light_curve_res.out does not hold" in capsys.readouterr().err
    assert not list(tmp_path.glob("*_viewing_angle_data.txt"))


def test_angle_averaged_export_with_two_bands_gives_one_row_for_each_model(tmp_path: Path) -> None:
    """Each band gets its own file with one row for each model.

    The writers index their lists by model, thus two bands must not give two rows for one model. The command wrote
    the file of the first band alone.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath],
        filter=["bol", "B"],
        timemin=250,
        timemax=300,
        save_angle_averaged_peakmag_risetime_delta_m15_to_file=True,
        outputfile=tmp_path,
    )

    datafiles = sorted(tmp_path.glob("*angle_averaged_all_models_data.txt"))
    assert [datafile.name.split("band_")[0] for datafile in datafiles] == ["B", "bol"]
    for datafile in datafiles:
        filelines = datafile.read_text(encoding="utf-8").splitlines()
        assert filelines[0].startswith("# artistools ")
        # a header line and one line for the one model
        assert len([line for line in filelines if not line.startswith("#")]) == 2


@pytest.mark.parametrize(
    ("escape_type", "ylabel"),
    [("TYPE_GAMMA", r"Absolute $\gamma$-ray Magnitude"), ("TYPE_RPKT", "Absolute Bolometric Magnitude")],
)
@mock.patch.object(mplax.Axes, "set_ylabel", side_effect=mplax.Axes.set_ylabel, autospec=True)
def test_escape_type_selects_the_packet_type(mockylabel: mock.MagicMock, escape_type: str, ylabel: str) -> None:
    """-escape_type is the old spelling of --rpkt and --gamma, and it must select the packet type.

    The argument reached no reader, thus -escape_type TYPE_GAMMA gave an R-packet light curve. A
    script that holds the old spelling must still run, thus the argument stays as a hidden alias.
    """
    at.lightcurve.plot(
        argsraw=[
            "-modelpath",
            str(modelpath_classic_3d),
            "-escape_type",
            escape_type,
            "--magnitude",
            "-o",
            str(outputpath / f"lc_escapetype_{escape_type.removeprefix('TYPE_').lower()}.pdf"),
        ]
    )
    assert [callargs.args[1] for callargs in mockylabel.call_args_list] == [ylabel]


@pytest.mark.parametrize("ratio", [False, True])
def test_bolometric_residual_accepts_a_baseline_with_one_observation(
    tmp_path: Path, ratio: bool, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """A baseline file with one observation keeps the comparison point at the same time."""
    baselinefile = tmp_path / "baseline.txt"
    baselinefile.write_text("#time_days luminosity_erg/s\n2 4\n", encoding="utf-8")
    comparisonfile = tmp_path / "comparison.txt"
    comparisonfile.write_text("#time_days luminosity_erg/s\n1 3\n2 6\n3 8\n", encoding="utf-8")
    with mock.patch.object(
        at.lightcurve.plotlightcurve, "draw_residual_panel", wraps=at.lightcurve.plotlightcurve.draw_residual_panel
    ) as mockdraw:
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[baselinefile, comparisonfile],
            residualbaselineseries=0,
            logscaley=ratio,
            residualtype="relative" if ratio else "absolute",
            write_data=True,
            outputfile=tmp_path / "residual.pdf",
        )
    stats = read_data_file(tmp_path / "residual_residuals.txt")
    assert stats["npoints"].item() == 1
    assert np.isclose(stats["rms"].item(), 2.0)
    line = mockdraw.call_args.args[0].lines[0]
    assert np.allclose(line.get_xdata(), [2.0])
    assert np.allclose(line.get_ydata(), [1.5 if ratio else 2.0])


@pytest.mark.parametrize("refispositional", [False, True])
def test_bolometric_residual_panel_gives_the_rms_residual(
    tmp_path: Path, refispositional: bool, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """Calculate the residual statistics from every model point against the interpolated reference."""
    dfmodel = (
        at.lightcurve
        .scan_lightcurve(at.lightcurve.find_lightcurve_file(modelpath))[-1]
        .filter(pl.col("time_days").is_between(262.0, 330.0))
        .gather_every(5)
        .collect()
    )
    obsfile = tmp_path / "fakebolobs.txt"
    lum = pl.col("luminosity_erg/s")
    obstext = "#time_days luminosity_erg/s luminosity_errminus_erg/s luminosity_errplus_erg/s\n" + dfmodel.select(
        "time_days", lum * 1.2, (lum * 0.2).alias("errminus"), (lum * 0.4).alias("errplus")
    ).write_csv(separator=" ", include_header=False)
    obsfile.write_text(obstext, encoding="utf-8")
    obsfile.with_name(f"{obsfile.name}.meta.yml").write_text("dist_mpc: 1\nlabel: fake bolometric\n", encoding="utf-8")

    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath, obsfile] if refispositional else [modelpath],
        reflightcurves=[] if refispositional else [str(obsfile)],
        residualbaselineseries=1,
        write_data=True,
        outputfile=tmp_path / "bolresiduals.pdf",
    )
    dfstats = read_data_file(tmp_path / "bolresiduals_residuals.txt")
    assert dfstats["reference"].item() == "fake bolometric"
    fullmodel = (
        at.lightcurve
        .scan_lightcurve(at.lightcurve.find_lightcurve_file(modelpath))[-1]
        .filter(pl.col("time_days").is_between(dfmodel["time_days"].min(), dfmodel["time_days"].max()))
        .collect()
    )
    yreference = np.interp(fullmodel["time_days"], dfmodel["time_days"], 1.2 * dfmodel["luminosity_erg/s"].to_numpy())
    assert dfstats["npoints"].item() == fullmodel.height
    expected_rms = np.sqrt(np.mean((fullmodel["luminosity_erg/s"].to_numpy() - yreference) ** 2))
    assert np.isclose(dfstats["rms"].item(), expected_rms)
    assert np.isclose(dfstats["rms_relative"].item(), dfstats["rms"].item() / yreference.mean())


@pytest.mark.parametrize(
    ("lumunit", "ratio"), [("erg/s", False), ("erg/s", True), ("Lsun", False), ("Lsun", True), ("mag", False)]
)
@pytest.mark.parametrize("with_errors", [False, True])
def test_bolometric_residual_keeps_the_points_and_error_bars(
    tmp_path: Path, lumunit: at.lightcurve.plotlightcurve.LumUnit, with_errors: bool, ratio: bool
) -> None:
    """Observed points keep their markers, asymmetric errors, and magnitude limit arrows in the residual panel."""
    reffile = tmp_path / "observed.txt"
    if with_errors:
        reffile.write_text(
            "#time_days luminosity_erg/s luminosity_errminus_erg/s luminosity_errplus_erg/s\n"
            "1 1e42 1e41 2e41\n2 2e42 3e41 4e41\n3 3e42 4e42 6e41\n",
            encoding="utf-8",
        )
    else:
        reffile.write_text("#time_days luminosity_erg/s\n1 1e42\n2 2e42\n3 3e42\n", encoding="utf-8")
    fig, (mainaxis, residualaxis) = plt.subplots(2)
    series: list[at.plottools.ResidualSeries] = []
    at.lightcurve.plotlightcurve.plot_bol_reflightcurve(
        mainaxis, reffile, lumunit, color="purple", linewidth=2.5, alpha=0.4, residualseries=series
    )
    baseline_y = at.lightcurve.plotlightcurve.convert_lum_ergs_to_plotunits(np.array([0.5e42, 4e42]), lumunit)
    baseline = at.plottools.ResidualSeries(
        "baseline", np.array([0.0, 4.0]), np.asarray(baseline_y, dtype=np.float64), "k"
    )
    stats = at.plottools.plot_residual_panel(
        residualaxis,
        [baseline, *series],
        1.5,
        3.5,
        residualtype="relative" if ratio else "absolute",
        ismagnitude=lumunit == "mag",
    )
    observed = series[0]
    yreference = np.interp(observed.x[1:], baseline.x, baseline.y)
    expected = observed.y[1:] / yreference if ratio else observed.y[1:] - yreference
    line = residualaxis.lines[0]
    assert stats["npoints"].item() == 2
    assert np.allclose(line.get_xdata(), [2.0, 3.0])
    assert np.allclose(line.get_ydata(), expected)
    assert observed.line is not None
    assert line.get_marker() == observed.line.get_marker()
    assert line.get_linestyle() == observed.line.get_linestyle() == "None"
    assert np.isclose(line.get_markersize(), observed.line.get_markersize())
    assert line.get_color() == observed.line.get_color()
    assert np.isclose(line.get_alpha() or 0.0, observed.line.get_alpha() or 0.0)
    if with_errors:
        assert observed.yerr is not None
        expected_yerr = observed.yerr[:, 1:].copy()
        if ratio:
            expected_yerr /= yreference
        bars = residualaxis.containers[0]
        assert isinstance(bars, ErrorbarContainer)
        segments = bars.lines[2][0].get_segments()
        assert np.allclose(
            segments,
            [
                [[x, y - lower], [x, y + upper]]
                for x, y, lower, upper in zip(observed.x[1:], expected, expected_yerr[0], expected_yerr[1], strict=True)
            ],
        )
        assert np.allclose(bars.lines[2][0].get_linewidth(), [2.5])
        assert np.isclose(bars.lines[2][0].get_alpha() or 0.0, 0.4)
        original_bars = mainaxis.containers[0]
        assert isinstance(original_bars, ErrorbarContainer)
        assert np.isclose(bars.lines[1][0].get_markersize(), original_bars.lines[1][0].get_markersize())
        if lumunit == "mag":
            arrows = residualaxis.containers[1]
            assert isinstance(arrows, ErrorbarContainer)
            assert arrows.lines[1][0].get_marker() == mplmarkers.CARETDOWNBASE
            assert np.allclose(arrows.lines[1][0].get_xdata(), [3.0])
            assert np.allclose(arrows.lines[1][0].get_ydata(), expected[-1:])
    else:
        assert len(residualaxis.containers) == 0
    if lumunit == "mag":
        at.plottools.invert_magnitude_yaxis(residualaxis)
    fig.canvas.draw()


def test_band_residual_keeps_the_observed_marker() -> None:
    """Observed band points keep their selected marker and size with no line between the points."""
    refdata = pl.DataFrame({"band": ["B"] * 3, "time": [1.0, 2.0, 3.0], "magnitude": [-13.0, -12.5, -12.0]})
    _fig, (mainaxis, residualaxis) = plt.subplots(2)
    series: list[at.plottools.ResidualSeries] = []
    with mock.patch.object(
        at.lightcurve.plotlightcurve, "read_reflightcurve_band_data", return_value=(refdata, {"label": "observed"})
    ):
        at.lightcurve.plotlightcurve.plot_lightcurve_from_refdata(
            ["B"], "observed.txt", "red", "D", mainaxis, linewidth=9, residualseries=series
        )
    baseline = at.plottools.ResidualSeries("baseline", np.array([0.0, 4.0]), np.array([-14.0, -12.0]), "k")
    stats = at.plottools.plot_residual_panel(residualaxis, [baseline, *series], 0.0, 4.0, ismagnitude=True)
    line = residualaxis.lines[0]
    assert stats["npoints"].item() == 3
    assert np.allclose(line.get_xdata(), [1.0, 2.0, 3.0])
    assert np.allclose(line.get_ydata(), [0.5, 0.5, 0.5])
    assert line.get_marker() == "D"
    assert line.get_linestyle() == "None"
    assert np.isclose(line.get_markersize(), 9.0)
    assert line.get_color() == "red"


@pytest.mark.parametrize("filtername", [None, "B"])
def test_lightcurve_residual_panel_compares_two_models(
    tmp_path: Path, filtername: str | None, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """The default baseline is the first model in a bolometric plot or a band plot."""
    at.lightcurve.plot(
        argsraw=["-residuals"],
        modelpath=[modelpath, modelpath],
        filter=[filtername] if filtername is not None else None,
        label=["baseline", "comparison"],
        write_data=True,
        outputfile=tmp_path / "models.pdf",
    )
    dfstats = read_data_file(tmp_path / "models_residuals.txt")
    assert dfstats["model"].item() == "comparison"
    assert dfstats["reference"].item() == "baseline"
    assert np.isclose(dfstats["rms"].item(), 0.0)


@pytest.mark.parametrize("filtername", [None, "B"])
def test_residual_keywords_select_the_baseline_and_comparisons(
    tmp_path: Path, filtername: str | None, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """Keep the baseline keyword separate from the selected series in bolometric and band plots."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath] * 3,
        filter=[filtername] if filtername is not None else None,
        label=["excluded", "baseline", "comparison"],
        residualbaselineseries=1,
        residuals=[2],
        write_data=True,
        outputfile=tmp_path / "selected.pdf",
    )
    stats = read_data_file(tmp_path / "selected_residuals.txt")
    assert stats["model"].to_list() == ["comparison"]
    assert stats["reference"].to_list() == ["baseline"]
    assert np.isclose(stats["rms"].item(), 0.0)


@pytest.mark.parametrize(
    ("rpkt", "baselineindex"), [(False, 0), (False, 1), (True, 0), (True, 1), (True, 2), (True, 3)]
)
def test_residual_baseline_counts_gamma_lightcurves(
    tmp_path: Path, rpkt: bool, baselineindex: int, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """Gamma light curves count in plot order in gamma-only plots and mixed plots."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d, modelpath_classic_3d],
        label=["model1", "model2"],
        gamma=True,
        rpkt=rpkt,
        residualbaselineseries=baselineindex,
        write_data=True,
        outputfile=tmp_path / "gamma.pdf",
    )
    labels = [r"model1 $\gamma$", r"model2 $\gamma$"]
    if rpkt:
        labels = ["model1", labels[0], "model2", labels[1]]
    dfstats = read_data_file(tmp_path / "gamma_residuals.txt")
    assert dfstats["reference"].to_list() == [labels[baselineindex]] * (len(labels) - 1)
    assert dfstats["model"].to_list() == [label for index, label in enumerate(labels) if index != baselineindex]
    assert (dfstats["npoints"] > 0).all()


@pytest.mark.parametrize(("modelcount", "baselineindex"), [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (2, 3)])
def test_residual_baseline_counts_comoving_frame_curves(
    tmp_path: Path, modelcount: int, baselineindex: int, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """Comoving frame curves count in plot order, with their plotted points and colours."""
    with mock.patch.object(
        at.lightcurve.plotlightcurve, "draw_residual_panel", wraps=at.lightcurve.plotlightcurve.draw_residual_panel
    ) as mockdraw:
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath_classic_3d] * modelcount,
            label=["first", "second"][:modelcount],
            plotcmf=True,
            residualbaselineseries=baselineindex,
            write_data=True,
            outputfile=tmp_path / "cmf.pdf",
        )
    series = mockdraw.call_args.args[2]
    mainaxis = mockdraw.call_args.args[1]
    assert len(series) == len(mainaxis.lines) == 2 * modelcount
    for residualseries, line in zip(series, mainaxis.lines, strict=True):
        assert np.allclose(residualseries.x, line.get_xdata())
        assert np.allclose(residualseries.y, line.get_ydata())
        assert residualseries.color == line.get_color()
    dfstats = read_data_file(tmp_path / "cmf_residuals.txt")
    assert dfstats.height == len(series) - 1
    assert dfstats["reference"].to_list() == [series[baselineindex].label] * dfstats.height
    baseline = series[baselineindex]
    expectedrms = []
    xmin, xmax = mainaxis.get_xlim()
    for index, comparison in enumerate(series):
        if index != baselineindex:
            inrange = (comparison.x >= max(xmin, baseline.x.min())) & (comparison.x <= min(xmax, baseline.x.max()))
            residual = comparison.y[inrange] - np.interp(comparison.x[inrange], baseline.x, baseline.y)
            expectedrms.append(np.sqrt(np.mean(residual**2)))
    assert np.allclose(dfstats["rms"].to_numpy(), expectedrms)


@pytest.mark.parametrize(
    ("rateflag", "ratecolumn", "baselineindex", "lumunit"),
    [
        ("deposition", "elecdep_Lsun", 0, "erg/s"),
        ("deposition", "elecdep_Lsun", 1, "mag"),
        ("emission", "eps_elec_Lsun", 1, "Lsun"),
        ("analyticemission", "eps_elec_ana_Lsun", 2, "mag"),
    ],
)
def test_residual_baseline_counts_energy_rate_curves(
    tmp_path: Path,
    rateflag: str,
    ratecolumn: str,
    baselineindex: int,
    lumunit: str,
    read_data_file: Callable[[Path], pl.DataFrame],
) -> None:
    """Energy-rate curves count before the reference curve and keep the units of the main axis."""
    times = np.array([5.0, 6.0, 7.0])
    rate_lsun = np.array([1e6, 2e6, 3e6])
    depdata = pl.DataFrame({
        "tmid_days": times,
        "elecdep_Lsun": rate_lsun,
        "eps_elec_Lsun": 2 * rate_lsun,
        "eps_elec_ana_Lsun": 3 * rate_lsun,
    })
    reffile = tmp_path / "reference.txt"
    reffile.write_text("#time_days luminosity_erg/s\n5 1e40\n6 2e40\n7 3e40\n", encoding="utf-8")
    with (
        mock.patch.object(at.lightcurve.plotlightcurve, "scan_deposition", return_value=depdata.lazy()),
        mock.patch.object(
            at.lightcurve.plotlightcurve, "draw_residual_panel", wraps=at.lightcurve.plotlightcurve.draw_residual_panel
        ) as mockdraw,
    ):
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath_classic_3d, reffile],
            label=["model", "reference"],
            residualbaselineseries=baselineindex,
            write_data=True,
            outputfile=tmp_path / "rates.pdf",
            deposition=["betaminus"] if rateflag == "deposition" else [],
            emission=["betaminus"] if rateflag == "emission" else [],
            analyticemission=["betaminus"] if rateflag == "analyticemission" else [],
            Lsun=lumunit == "Lsun",
            magnitude=lumunit == "mag",
        )
    series = mockdraw.call_args.args[2]
    assert len(series) == 3
    assert series[0].label == "model"
    assert series[2].label == "reference"
    assert np.allclose(series[1].x, times)
    expectedrate = depdata[ratecolumn].to_numpy()
    if lumunit == "erg/s":
        expectedrate = depdata[ratecolumn].to_numpy() * Lsun_to_erg_per_s
    elif lumunit == "mag":
        expectedrate = Mbol_sun - 2.5 * np.log10(depdata[ratecolumn].to_numpy())
    assert np.allclose(series[1].y, expectedrate)
    rateline = mockdraw.call_args.args[1].lines[1]
    assert series[1].label == rateline.get_label()
    assert series[1].color == rateline.get_color()
    dfstats = read_data_file(tmp_path / "rates_residuals.txt")
    assert dfstats["reference"].to_list() == [series[baselineindex].label] * 2
    assert dfstats["model"].to_list() == [item.label for index, item in enumerate(series) if index != baselineindex]
    assert (dfstats["npoints"] > 0).all()


@pytest.mark.parametrize("baselineindex", [0, 1, 2])
def test_residual_baseline_counts_hesma_curve(
    tmp_path: Path, baselineindex: int, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """Check each baseline index with a HESMA curve after the model and the reference curve."""
    hesmafile = tmp_path / "hesma.dat"
    hesmafile.write_text("# time B\n265 -13.5\n280 -13\n300 -12.5\n", encoding="utf-8")
    refdata = pl.DataFrame({"band": ["B"] * 3, "time": [265.0, 280.0, 300.0], "magnitude": [-13.0, -12.5, -12.0]})
    with (
        mock.patch.object(
            at.lightcurve.plotlightcurve, "read_reflightcurve_band_data", return_value=(refdata, {"label": "reference"})
        ),
        mock.patch.object(
            at.lightcurve.plotlightcurve, "draw_residual_panel", wraps=at.lightcurve.plotlightcurve.draw_residual_panel
        ) as mockdraw,
    ):
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath],
            filter=["B"],
            reflightcurves=["reference.dat"],
            plot_hesma_model=hesmafile,
            residualbaselineseries=baselineindex,
            write_data=True,
            outputfile=tmp_path,
        )
    series = mockdraw.call_args.args[2]
    axis = mockdraw.call_args.args[1]
    assert len(series) == 3
    assert series[2].label == "hesma"
    assert np.allclose(series[2].x, [265.0, 280.0, 300.0])
    assert np.allclose(series[2].y, [-13.5, -13.0, -12.5])
    assert series[2].color == axis.lines[-1].get_color()
    stats = read_data_file(tmp_path / "plotBlightcurves_residuals.txt")
    assert stats["reference"].to_list() == [series[baselineindex].label] * 2
    assert stats["model"].to_list() == [item.label for index, item in enumerate(series) if index != baselineindex]
    assert (stats["npoints"] > 0).all()
    assert stats["rms_relative"].null_count() == 2
    dfbands = read_data_file(tmp_path / "plotBlightcurves.txt")
    assert dfbands["model"].unique(maintain_order=True).to_list() == ["TEST MODEL", "reference", "hesma"]
    assert np.allclose(dfbands.filter(pl.col("model") == "hesma")["magnitude"], [-13.5, -13.0, -12.5])


def test_band_reference_table_has_only_the_time_range(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """The band table of a reference curve and of a HESMA curve holds only the points that the axis shows.

    The band of a reference curve also gave no summary line, and a model band did.
    """
    hesmafile = tmp_path / "hesma.dat"
    hesmafile.write_text("# time B\n265 -13.5\n280 -13\n300 -12.5\n", encoding="utf-8")
    refdata = pl.DataFrame({"band": ["B"] * 3, "time": [265.0, 280.0, 300.0], "magnitude": [-13.0, -12.5, -12.0]})
    with mock.patch.object(
        at.lightcurve.plotlightcurve, "read_reflightcurve_band_data", return_value=(refdata, {"label": "reference"})
    ):
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath],
            filter=["B"],
            reflightcurves=["reference.dat"],
            plot_hesma_model=hesmafile,
            timemin=270.0,
            timemax=290.0,
            write_data=True,
            outputfile=tmp_path,
        )
    dfbands = read_data_file(tmp_path / "plotBlightcurves.txt")
    assert dfbands.filter(pl.col("model") == "reference")["time_days"].to_list() == [280.0]
    assert dfbands.filter(pl.col("model") == "hesma")["time_days"].to_list() == [280.0]
    output = capsys.readouterr().out
    assert (
        "B reference: 1 points from 280 to 280 d, peak -12.5 mag at 280 d (brightest point in the time range)" in output
    )
    assert "B hesma: 1 points from 280 to 280 d, peak -13 mag at 280 d (brightest point in the time range)" in output


@pytest.mark.parametrize("residualtype", [None, "absolute", "relative", "relativelog"])
def test_band_residual_panel_takes_one_filter(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    residualtype: str | None,
    read_data_file: Callable[[Path], pl.DataFrame],
) -> None:
    """A band plot with one filter gives the RMS residual in magnitudes, and more than one filter stops the command."""
    refdata = pl.DataFrame({"band": ["B", "B", "B"], "time": [265.0, 280.0, 300.0], "magnitude": [-13.0, -12.5, -12.0]})

    with (
        mock.patch.object(
            at.lightcurve.plotlightcurve, "read_reflightcurve_band_data", return_value=(refdata, {"label": "refband"})
        ),
        mock.patch.object(
            at.lightcurve.plotlightcurve, "save_figure", wraps=at.lightcurve.plotlightcurve.save_figure
        ) as mocksave,
    ):
        at.lightcurve.plot(
            argsraw=["-residualtype", residualtype] if residualtype else [],
            modelpath=[modelpath],
            filter=["B"],
            reflightcurves=["fakeref.dat"],
            residualbaselineseries=1,
            write_data=True,
            outputfile=tmp_path,
        )
        # a fainter model lies below the reference in the main frame, thus it must also lie below zero in the panel
        assert all(axis.yaxis_inverted() for axis in mocksave.call_args.args[0].axes)
        dfstats = read_data_file(tmp_path / "plotBlightcurves_residuals.txt")
        assert dfstats["npoints"].item() > 3
        assert dfstats["rms"].item() > 0.0
        # a ratio to a mean magnitude has no meaning
        assert dfstats["rms_relative"].null_count() == 1

        with pytest.raises(SystemExit):
            at.lightcurve.plot(
                argsraw=[],
                modelpath=[modelpath],
                filter=["B", "V"],
                reflightcurves=["fakeref.dat"],
                residualbaselineseries=1,
                outputfile=tmp_path,
            )
        assert "-residual applies to a plot of one frame" in capsys.readouterr().err


def test_reference_band_data_uses_the_given_distance_modulus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A distance modulus in the metadata is a measured value, thus it beats a distance from the redshift.

    iPTF13ebh gives dist_modulus 33.63 and z 0.0133. The reader took 57.54 Mpc from z (a modulus of 33.80),
    thus the points were 0.17 mag too bright.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "iPTF13ebh.dat").write_text("time,magnitude,band\n56610.0,15.0,B\n", encoding="utf-8")

    dfband, _ = at.lightcurve.core.read_reflightcurve_band_data("iPTF13ebh.dat")

    assert dfband["magnitude"].item() == pytest.approx(15.0 - 33.63, rel=1e-9)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_lightcurve_of_the_angle_average_and_a_bin(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """The angle average (-1) and a direction bin in one plot must both come from the ARTIS output files.

    light_curve_res.out holds the bins 0 to 99 alone, thus -plotviewingangle -1 0 stopped with KeyError: -1.
    """
    at.lightcurve.plot(
        argsraw=[], modelpath=[modelpath_classic_3d], plotviewingangle=[-1, 0], outputfile=tmp_path / "lc.pdf"
    )

    lcfiles = [modelpath_classic_3d / name for name in ("light_curve.out", "light_curve_res.out")]
    dfaverage = at.lightcurve.scan_lightcurve(lcfiles[0])[-1].collect()
    dfdirbin = at.lightcurve.scan_lightcurve(lcfiles[1], directionresolved=True)[0].collect()
    for call, dflc in zip(mockplot.call_args_list, (dfaverage, dfdirbin), strict=True):
        _, times_days, luminosities = call.args
        # the plot shows only the times of the valid range
        expected = np.interp(times_days, dflc["time_days"], dflc["luminosity_erg/s"])
        assert np.allclose(luminosities, expected, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("directionresolved", [False, True])
def test_scan_lightcurve_reads_tables_with_different_time_roundoff(tmp_path: Path, directionresolved: bool) -> None:
    """Read both tables when their time values have small differences from roundoff."""
    lcfile = tmp_path / "light_curve.out"
    lcfile.write_text(
        "2.03723 1700510 0\n3.17155 60345800 30774900\n72.9323 251910000 250877000\n"
        "2.03723 0 0\n3.17156 0 0\n72.9322 0 0\n",
        encoding="utf-8",
    )

    lcdata = at.lightcurve.scan_lightcurve(lcfile, directionresolved=directionresolved)
    assert sorted(lcdata) == ([0, 1] if directionresolved else [-1])
    pltest.assert_frame_equal(
        lcdata[0 if directionresolved else -1].select("time_days", "luminosity_Lsun", "luminosity_cmf_Lsun").collect(),
        pl.DataFrame({
            "time_days": [2.03723, 3.17155, 72.9323],
            "luminosity_Lsun": [1700510.0, 60345800.0, 251910000.0],
            "luminosity_cmf_Lsun": [0.0, 30774900.0, 250877000.0],
        }),
    )
    if directionresolved:
        pltest.assert_frame_equal(
            lcdata[1].select("time_days", "luminosity_Lsun", "luminosity_cmf_Lsun").collect(),
            pl.DataFrame({
                "time_days": [2.03723, 3.17156, 72.9322],
                "luminosity_Lsun": [0.0, 0.0, 0.0],
                "luminosity_cmf_Lsun": [0.0, 0.0, 0.0],
            }),
        )


def test_scan_lightcurve_reads_many_leading_zeros(tmp_path: Path) -> None:
    """ARTIS writes 0.0 as 0, thus a gamma-ray light curve can start with more than 100 rows of 0.

    polars inferred an integer column from the first 100 rows, and the first real value stopped the read.
    """
    rows = [f"{0.1 * (index + 1):.2f} 0 0" for index in range(120)] + ["12.10 1.5e+07 1.4e+07"]
    lcfile = tmp_path / "gamma_light_curve.out"
    lcfile.write_text("\n".join(rows) + "\n", encoding="utf-8")

    dflc = at.lightcurve.core.scan_lightcurve(lcfile)[-1].collect()

    assert dflc.height == 121
    assert dflc["luminosity_Lsun"][-1] == pytest.approx(1.5e7, rel=1e-9)


def test_band_lightcurve_of_the_angle_average_with_virtual_packets() -> None:
    """With -plotvspecpol, bin -1 is the angle average of spec.out.

    A model with virtual packets can have no specpol.out. The reader took the times of bin -1 from specpol.out, thus
    it stopped with FileNotFoundError.
    """
    vpktmodelpath = at.get_path("testdata") / "vpktcontrib"
    bandmags = at.lightcurve.generate_band_lightcurve_data(vpktmodelpath, ["B"], vpkt_observers=True)
    expected = at.lightcurve.generate_band_lightcurve_data(vpktmodelpath, ["B"])
    assert np.allclose(bandmags["B"], expected["B"], rtol=1e-12, atol=0.0, equal_nan=True)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_interactive_command_reproduces_plot(
    mockplot: mock.MagicMock, tmp_path: Path, make_viewer: Callable[[str, list[str]], interactive.LightCurveViewer]
) -> None:
    """The command of the viewer must draw the same curves as the viewer, and the old flags give the particle lists.

    --plotalphadeposition gives the deposition rates, the emission rates, and the analytical alpha rate. The command
    gives these as lists of particles, and a list takes each word after it. Thus a path after a list would be a
    particle, and the command must give the paths first.
    """
    viewer = make_viewer("lightcurve", [str(modelpath_classic_3d), "--plotalphadeposition", "--interactive"])
    assert (viewer.values.deposition, viewer.values.emission, viewer.values.analyticemission) == (
        ("gamma", "betaminus", "alpha"),
        ("betaminus", "alpha"),
        ("alpha",),
    )
    # the deposition.out of this model is older than the fission columns, and ARTIS writes no emission rate of positrons
    assert viewer.get_energy_rate_reason("deposition", "fission") is not None
    assert viewer.get_energy_rate_reason("emission", "betaplus") is not None
    assert viewer.get_energy_rate_reason("thermalisation", "betaplus") is None

    newvalues = dc.replace(
        viewer.values,
        lumunit="Lsun",
        timemin="3.5",
        timemax="7",
        deposition=("gamma", "total"),
        thermalisation=("gamma", "betaplus"),
    )
    assert apply_values(viewer, newvalues) is None
    command = viewer.get_command()
    assert command.endswith(" --timemin 3.5 --timemax 7 --Lsun --deposition gamma total --emission betaminus alpha"
                            " --analyticemission alpha --thermalisation gamma betaplus")  # fmt: skip
    # the thermalisation ratios go in a panel below the light curves, and not in a second figure
    frames = viewer.get_frames()
    assert len(frames) == 2
    viewercurves = {
        str(line.get_label()): np.asarray(line.get_ydata(), dtype=float)
        for frame in frames
        for line in frame.get_lines()
    }
    assert any(r"\beta^+" in label for label in viewercurves), viewercurves

    mockplot.reset_mock()
    at.lightcurve.plot(argsraw=[*shlex.split(command)[2:], "-o", str(tmp_path / "lc.pdf")])
    commandcurves = {
        str(callargs.kwargs.get("label")): np.asarray(callargs.args[2], dtype=float)
        for callargs in mockplot.call_args_list
        if callargs.kwargs.get("label")
    }
    assert commandcurves.keys() == viewercurves.keys()
    for label, ydata in viewercurves.items():
        assert np.allclose(commandcurves[label], ydata, rtol=1e-12, atol=0.0, equal_nan=True), label
    assert sorted(path.name for path in tmp_path.iterdir()) == ["lc.pdf"]


@pytest.mark.parametrize("plotoptions", [[], ["-filter", "B"], ["-colour_evolution", "B-V"]])
def test_plotlightcurves_writes_png_data_to_a_png_file(tmp_path: Path, plotoptions: list[str]) -> None:
    """A light curve with -o lc.png must hold PNG data. The saves once gave format="pdf" for each file name."""
    outputfile = tmp_path / "lc.png"
    at.lightcurve.plot(argsraw=[str(modelpath), *plotoptions, "-o", str(outputfile)])
    assert outputfile.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_band_lightcurve_alpha_stays_on_its_model(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """The -linealpha of one model must not go to the next model of a band plot, which reuses its plot arguments."""
    secondmodel = tmp_path / "secondmodel"
    secondmodel.symlink_to(modelpath, target_is_directory=True)
    at.lightcurve.plot(
        argsraw=[str(modelpath), str(secondmodel), "-filter", "B", "-linealpha", "0.3", "-o", str(tmp_path / "lc.pdf")]
    )
    alphas = [callargs.kwargs.get("alpha") for callargs in mockplot.call_args_list if callargs.kwargs.get("label")]
    assert alphas[:2] == [0.3, None]


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_band_and_colour_plots_take_the_dashes_arg(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """-dashes gives the dash pattern of a model on the band plot and on the colour plot, as on the bolometric plot.

    The band plot and the colour plot read -color, -linestyle, -linewidth, and -linealpha, but not -dashes.
    """
    for options in (["-filter", "B"], ["-colour_evolution", "B-V"]):
        mockplot.reset_mock()
        at.lightcurve.plot(argsraw=[str(modelpath), *options, "-dashes", "5,2", "-o", str(tmp_path / "lc.pdf")])
        modelcalls = [callargs for callargs in mockplot.call_args_list if callargs.kwargs.get("label")]
        assert modelcalls
        assert all(callargs.kwargs.get("dashes") == (5.0, 2.0) for callargs in modelcalls)


def test_thermalisation_panel_follows_the_time_range_of_the_light_curves() -> None:
    """The panel of the thermalisation ratios must not widen the shared time axis, and -ymax must not fix its legend.

    The panel had the default x margin of 5 %, and the -ymax of the luminosity axis stopped the legend room of the
    panel.
    """

    def draw(extraoptions: list[str]) -> tuple[tuple[float, float], tuple[float, float] | None]:
        args = at.misc.parse_cli_args(
            at.lightcurve.plotlightcurve.addargs, None, None, [str(modelpath_classic_3d), *extraoptions], {}
        )
        at.lightcurve.plotlightcurve.resolve_plot_args(args)
        fig, axis, thermaxis, residualaxis = at.lightcurve.plotlightcurve.make_plot_figure(args)
        FigureCanvasAgg(fig)
        at.lightcurve.plotlightcurve.draw_plot(args, axis, thermaxis, residualaxis)
        fig.canvas.draw()
        return axis.get_xlim(), None if thermaxis is None else thermaxis.get_ylim()

    depositionxlim, _ = draw(["-deposition", "gamma"])
    thermalisationxlim, thermalisationylim = draw(["-thermalisation", "gamma"])
    _, ylimwithymax = draw(["-thermalisation", "gamma", "-ymax", "2e43"])
    assert np.allclose(thermalisationxlim, depositionxlim, rtol=1e-9, atol=0.0)
    assert thermalisationylim is not None
    assert ylimwithymax is not None
    assert np.allclose(ylimwithymax, thermalisationylim, rtol=1e-9, atol=0.0)


def test_viewer_gives_a_magnitude_plot_no_log_scale() -> None:
    """A magnitude plot of the window must not keep a log scale of the command.

    The window has no scale control for a magnitude, and a log axis of magnitudes showed no curve.
    """
    viewer = interactive.LightCurveViewer(
        [str(modelpath), "--magnitude", "-yscale", "log", "--interactive"], mplfig.Figure()
    )
    assert viewer.values.yscale == viewer.defaultyscale
    assert "-yscale" not in viewer.get_command()


def test_plotcmf_refuses_a_magnitude_and_skips_the_virtual_packet_observers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A magnitude has no comoving frame luminosity, and the virtual packets hold no comoving frame energy.

    --plotcmf --magnitude reached an assert after the first light curve. --plotcmf -plotvspecpol stopped with
    ColumnNotFoundError, because the light curve of an observer has no luminosity_cmf_Lsun column.
    """
    with pytest.raises(SystemExit):
        at.lightcurve.plot(argsraw=[], modelpath=[modelpath], plotcmf=True, magnitude=True, outputfile=tmp_path)
    assert "has no magnitude" in capsys.readouterr().err

    outputfile = tmp_path / "observer.pdf"
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[at.get_path("testdata") / "vpktcontrib"],
        frompackets=True,
        plotvspecpol=[0],
        plotcmf=True,
        outputfile=outputfile,
    )
    assert "draws no curve of an observer" in capsys.readouterr().err
    assert outputfile.is_file()


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_average_over_phi_without_a_direction_bin_plots_the_angle_average(
    mockplot: mock.MagicMock, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--average_over_phi_angle with no -plotviewingangle, or with bin -1 alone, reads light_curve.out.

    The command averaged the one bin of light_curve.out and stopped with ValueError. The angle average of bin -1 is
    the mean over every direction already, thus the flag changes nothing.
    """
    at.lightcurve.plot(
        argsraw=[], modelpath=[modelpath_classic_3d], average_over_phi_angle=True, outputfile=tmp_path / "lc.pdf"
    )
    assert "gives none" in capsys.readouterr().err
    curves = len(mockplot.call_args_list)
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        plotviewingangle=[-1],
        average_over_phi_angle=True,
        outputfile=tmp_path / "lc2.pdf",
    )
    assert len(mockplot.call_args_list) == 2 * curves


def test_scan_lightcurve_takes_the_layout_from_the_caller(tmp_path: Path) -> None:
    """The caller says whether a file holds one table for each direction bin. The name of the file decides nothing.

    scan_lightcurve read a file as direction resolved when its name held "_res". A copy with a different name then
    gave one table. An average over the one bin of light_curve.out gave a ValueError about 100 missing bins.
    """
    lcpath = at.firstexisting("light_curve_res.out", folder=modelpath_classic_3d, tryzipped=True)
    copypath = tmp_path / "lightcurve_copy.out"
    copypath.write_bytes(lcpath.read_bytes())
    lcdataframes = at.lightcurve.scan_lightcurve(copypath, directionresolved=True)
    assert sorted(lcdataframes) == list(range(100))
    # the angle average of bin -1 is the mean over every direction already, thus it takes no average
    pltest.assert_frame_equal(
        at.lightcurve.scan_lightcurve(modelpath_classic_3d / "light_curve.out", average_over_phi=True)[-1].collect(),
        at.lightcurve.scan_lightcurve(modelpath_classic_3d / "light_curve.out")[-1].collect(),
    )
    with pytest.raises(ValueError, match="holds 100 tables"):
        at.lightcurve.scan_lightcurve(copypath)


def test_scan_lightcurve_of_a_build_with_a_different_count_of_direction_bins(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """ARTIS sets MABINS when it compiles. A file of a different count of direction bins gives a warning.

    scan_lightcurve stopped for each count other than 100, thus the light curves of such a model were not readable.
    """
    lcpath = tmp_path / "light_curve_res.out"
    table = "1.0 2.0 3.0\n2.0 4.0 6.0\n"
    lcpath.write_text(table * 4, encoding="utf-8")
    lcdataframes = at.lightcurve.scan_lightcurve(lcpath, directionresolved=True)

    assert sorted(lcdataframes) == [0, 1, 2, 3]
    assert np.allclose(lcdataframes[3].collect()["luminosity_Lsun"].to_numpy(), [2.0, 4.0])
    assert "holds 4 tables" in capsys.readouterr().err

    # a build with one or two direction bins writes as many tables as an angle-averaged light curve
    for nbins in (1, 2):
        lcpath.write_text(table * nbins, encoding="utf-8")
        assert sorted(at.lightcurve.scan_lightcurve(lcpath, directionresolved=True)) == list(range(nbins))
        assert f"holds {nbins} tables" in capsys.readouterr().err


def test_average_of_a_light_curve_with_more_direction_bins_stops(tmp_path: Path) -> None:
    """The average takes the geometry of 100 direction bins. It ignored each table above bin 99 with no message."""
    lcpath = tmp_path / "light_curve_res.out"
    lcpath.write_text("1.0 2.0 3.0\n2.0 4.0 6.0\n" * 101, encoding="utf-8")

    with pytest.raises(ValueError, match="1 more bins"):
        at.lightcurve.scan_lightcurve(lcpath, directionresolved=True, average_over_phi=True)


@pytest.mark.parametrize(
    ("filename", "options", "selectedfilename", "helptext"),
    [
        ("light_curve_res.out", {}, "light_curve.out", "Give --plotviewingangle with light_curve_res.out"),
        ("light_curve.out", {"gamma": True}, "gamma_light_curve.out", "Give no --gamma with light_curve.out"),
        ("gamma_light_curve.out", {}, "light_curve.out", "Give --gamma with gamma_light_curve.out"),
        (
            "light_curve.out",
            {"plotviewingangle": [0]},
            "light_curve_res.out",
            "Give no --plotviewingangle with light_curve.out",
        ),
    ],
)
def test_named_light_curve_file_must_agree_with_the_options(
    tmp_path: Path, filename: str, options: dict[str, t.Any], selectedfilename: str, helptext: str
) -> None:
    """A model path can name a light curve file. If the options select a different file, the command stops.

    The reader opened the named file, and the options gave the type of the light curve. Thus light_curve.out --gamma
    drew the UVOIR light curve with the gamma-ray label, and light_curve.out --plotviewingangle 0 drew the angle
    average as direction bin 0. read_artis_lightcurve raises ValueError and not SystemExit, because a script can
    call it.
    """
    with pytest.raises(
        ValueError, match=re.escape(f"names {filename}, and the options select {selectedfilename}")
    ) as excinfo:
        at.lightcurve.plot(
            argsraw=[], modelpath=[modelpath_classic_3d / filename], outputfile=tmp_path / "lc.pdf", **options
        )
    assert helptext in "".join(at.misc.get_help_notes(excinfo.value))


@pytest.mark.parametrize(
    ("options", "packetsflag"), [({"frompackets": True}, "--frompackets"), ({"topnucs": 2}, "--topnucs")]
)
def test_named_light_curve_file_with_the_packets_stops(
    tmp_path: Path, options: dict[str, t.Any], packetsflag: str
) -> None:
    """A model path that names a light curve file stops a command that reads the packets files.

    --frompackets and --topnucs read the packets files of the model folder. The reader ignored the named file, thus
    light_curve.out --frompackets drew the light curve of the packets with no message.
    """
    with pytest.raises(
        ValueError, match=re.escape(f"names light_curve.out, and {packetsflag} reads the packets files")
    ) as excinfo:
        at.lightcurve.plot(
            argsraw=[], modelpath=[modelpath / "light_curve.out"], outputfile=tmp_path / "lc.pdf", **options
        )
    assert "remove --frompackets and --topnucs" in "".join(at.misc.get_help_notes(excinfo.value))


def test_named_compressed_light_curve_file_takes_the_name_without_the_extension(
    tmp_path: Path,
    copy_model_inputs: Callable[[Path, Path, Sequence[str]], None],
    read_data_file: Callable[[Path], pl.DataFrame],
) -> None:
    """The check of a named light curve file compares the names without the compression extension.

    light_curve.out.xz --gamma must stop, and gamma_light_curve.out.xz --gamma must give the gamma-ray light curve of
    the model folder. The reader gave the UVOIR light curve with the gamma-ray label for light_curve.out.xz --gamma.
    """
    modelfolder = tmp_path / "model"
    modelfolder.mkdir()
    copy_model_inputs(modelpath_classic_3d, modelfolder, ["deposition.out"])
    for filename in ("light_curve.out", "gamma_light_curve.out"):
        (modelfolder / f"{filename}.xz").write_bytes(lzma.compress((modelpath_classic_3d / filename).read_bytes()))

    with pytest.raises(
        ValueError, match=re.escape("names light_curve.out.xz, and the options select gamma_light_curve.out")
    ):
        at.lightcurve.plot(
            argsraw=[], modelpath=[modelfolder / "light_curve.out.xz"], gamma=True, outputfile=tmp_path / "rpkt.pdf"
        )

    for name, path in (("named", modelfolder / "gamma_light_curve.out.xz"), ("folder", modelpath_classic_3d)):
        at.lightcurve.plot(
            argsraw=[], modelpath=[path], gamma=True, write_data=True, outputfile=tmp_path / f"{name}.pdf"
        )
    namedcurve, foldercurve = (read_data_file(tmp_path / f"{name}.txt") for name in ("named", "folder"))
    assert namedcurve.height > 10
    assert np.allclose(namedcurve["luminosity_erg/s"], foldercurve["luminosity_erg/s"], rtol=1e-12, atol=0.0)


def test_colour_at_peak_stops_before_the_fits_without_the_phillips_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The package holds no CfA3_Phillips.dat, thus --colouratpeak must stop with its name before the slow fits.

    The command fitted the light curve of each direction bin first, then stopped with FileNotFoundError.
    """
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"CfA3_Phillips\.dat") as excinfo:
        at.lightcurve.plot(argsraw=[], modelpath=[modelpath], filter=["B", "V"], colouratpeak=True)
    assert at.misc.get_help_notes(excinfo.value)
    assert not list(tmp_path.iterdir())


def test_topnucs_with_virtual_packet_observers_stops_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The virtual packets hold no pellet. Thus -topnucs or --use_pellet_decay_time with -plotvspecpol gives a message.

    scan_lightcurve_from_packets stopped with a bare AssertionError, which the viewer showed as its reason.
    """
    vpktmodelpath = at.get_path("testdata") / "vpktcontrib"
    with pytest.raises(SystemExit):
        at.lightcurve.plot(argsraw=[], modelpath=[vpktmodelpath], plotvspecpol=[0], topnucs=2, outputfile=tmp_path)
    assert "hold no pellet" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[vpktmodelpath],
            frompackets=True,
            plotvspecpol=[0],
            use_pellet_decay_time=True,
            outputfile=tmp_path,
        )
    assert "hold no pellet" in capsys.readouterr().err
    with pytest.raises(ValueError, match="hold no pellet"):
        at.lightcurve.scan_lightcurve_from_packets(
            vpktmodelpath, directionbins=[0], directionbins_are_vpkt_observers=True, pellet_nucname="Ni56"
        )


def test_virtual_observers_reject_gamma_packets() -> None:
    with pytest.raises(ValueError, match="gamma-ray"):
        at.lightcurve.scan_lightcurve_from_packets(
            at.get_path("testdata") / "vpktcontrib",
            escape_type="TYPE_GAMMA",
            directionbins=[0],
            directionbins_are_vpkt_observers=True,
        )


def test_pellet_decay_peak_can_precede_the_first_valid_arrival(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame], capsys: pytest.CaptureFixture[str]
) -> None:
    """Check an early decay that the limits on the arrival time would remove, and the warning about the late decays."""
    firstday = at.get_timestep_times(modelpath, loc="mid")[0]
    nprocs, packets = lightcurvecore.scan_packets(modelpath, packet_type="TYPE_ESCAPE", escape_type="TYPE_RPKT")
    decays = packets.with_columns(tdecay=pl.lit(firstday * day_to_s))
    with mock.patch.object(lightcurvecore, "scan_packets", return_value=(nprocs, decays)):
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath],
            frompackets=True,
            use_pellet_decay_time=True,
            write_data=True,
            outputfile=tmp_path / "decays.pdf",
        )
    assert "the luminosity near the end is too low" in capsys.readouterr().err
    curve = read_data_file(tmp_path / "decays.txt")
    assert curve["time_days"][0] == pytest.approx(firstday)
    assert curve["packetcount"][0] == packets.select(pl.len()).collect().item() > 0
    assert read_data_file(tmp_path / "decays_summary.txt")["peak_time_days"].item() == pytest.approx(firstday)


def test_light_curve_of_the_initial_energy_reads_its_packets() -> None:
    """The name "initial energy" has no element, thus get_atomic_number gives -1 for it.

    get_elsymbol(-1) gave "Uuo" and then raised a ValueError, thus `--topnucs` stopped for a model with initial energy.
    The test model has no pellet_nucindex, thus each of its packets gets the index -1 of the initial energy here.
    """
    nuclides = pl.LazyFrame({
        "pellet_nucindex": [-1, 0],
        "nucname": ["initial energy", "Ni56"],
        "atomic_number": [-1, 28],
    })
    scan_packets = at.lightcurve.core.scan_packets

    def scan_packets_of_the_initial_energy(*args: t.Any, **kwargs: t.Any) -> tuple[int, pl.LazyFrame]:
        nprocs_read, dfpackets = scan_packets(*args, **kwargs)
        return nprocs_read, dfpackets.with_columns(pellet_nucindex=pl.lit(-1, dtype=pl.Int32))

    with (
        mock.patch.object(at.lightcurve.core, "scan_nuclides", return_value=nuclides),
        mock.patch.object(at.lightcurve.core, "scan_packets", side_effect=scan_packets_of_the_initial_energy),
    ):
        dfinitialenergy = at.lightcurve.scan_lightcurve_from_packets(modelpath, pellet_nucname="initial energy")
        dfall = at.lightcurve.scan_lightcurve_from_packets(modelpath)

    pltest.assert_frame_equal(dfinitialenergy[-1].collect(), dfall[-1].collect())


@pytest.mark.parametrize("use_pellet_decay_time", [False, True])
def test_top_nuclides_count_only_the_packets_in_the_time_range(use_pellet_decay_time: bool) -> None:
    """--topnucs sums the energy of the packets from --timemin to --timemax, and of no other packet.

    The sum also included the packet nearest to each limit outside the range. Thus Ni56 with a packet at 1 d was the
    first nuclide from 4 d to 6 d, where it has no packet.
    """
    nuclides = pl.LazyFrame({"pellet_nucindex": [0, 1], "nucname": ["Ni56", "Co56"]})
    selectedtimes_days = [1.0, 5.0, 9.0]
    # the time that the test does not select puts each packet in the range, thus a sum with that time gives Ni56
    othertimes_days = [5.0, 5.0, 5.0]
    arrivaltimes_days, decaytimes_days = (
        (othertimes_days, selectedtimes_days) if use_pellet_decay_time else (selectedtimes_days, othertimes_days)
    )
    packets = pl.LazyFrame({
        "pellet_nucindex": [0, 1, 1],
        "e_rf": [100.0, 1.0, 3.0],
        "t_arrive_d": arrivaltimes_days,
        "tdecay": [time_days * day_to_s for time_days in decaytimes_days],
    })
    with (
        mock.patch.object(at.lightcurve.core, "scan_nuclides", return_value=nuclides),
        mock.patch.object(at.lightcurve.core, "scan_packets", return_value=(1, packets)),
    ):
        dftopnuclides = at.lightcurve.core.get_top_nuclides(
            modelpath, "TYPE_RPKT", 1, None, 4.0, 6.0, use_pellet_decay_time=use_pellet_decay_time
        )

    assert dftopnuclides["nucname"].to_list() == ["Co56"]
    assert np.isclose(dftopnuclides["e_rf_sum"].item(), 1.0, rtol=1e-12, atol=0.0)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_nuclide_light_curve_label_keeps_the_model_name(mockplot: mock.MagicMock) -> None:
    """The label of the light curve of one nuclide holds the model name and the gamma marker.

    The label held the nuclide alone, thus a second model or --gamma gave the legend the same label again.
    """
    args = at.misc.parse_cli_args(
        at.lightcurve.plotlightcurve.addargs, None, None, [str(modelpath), "--frompackets", "--gamma"]
    )
    at.lightcurve.plotlightcurve.resolve_plot_args(args)
    fig = mplfig.Figure()
    axis = fig.add_subplot()
    lcdataframes = at.lightcurve.scan_lightcurve(modelpath / "light_curve.out")
    with mock.patch.object(at.lightcurve.core, "scan_lightcurve_from_packets", return_value=lcdataframes):
        at.lightcurve.plotlightcurve.plot_artis_lightcurve(
            modelpath, axis, escape_type="TYPE_GAMMA", args=args, pellet_nucname="Ni56"
        )
    assert mockplot.call_args.kwargs["label"] == rf"{at.misc.get_model_name(modelpath)} $\gamma$ Ni56"


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_hesma_model_is_drawn_on_the_panel_of_each_band(mockplot: mock.MagicMock, tmp_path: Path) -> None:
    """-plot_hesma_model draws each band of the HESMA file on the panel of that band, with the file name as its label.

    The command asserted one axes, which a figure with two bands never has, and the package holds no data/hesma folder.
    """
    hesmafile = tmp_path / "hesma_model.dat"
    hesmafile.write_text("# t B V\n10.0 -18.0 -18.5\n20.0 -17.0 -17.8\n", encoding="utf-8")
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath],
        filter=["B", "V"],
        plot_hesma_model=hesmafile,
        outputfile=tmp_path / "bands.pdf",
    )
    hesmacalls = [callargs for callargs in mockplot.call_args_list if callargs.kwargs.get("color") == "black"]
    assert len(hesmacalls) == 2
    assert {callargs.kwargs["label"] for callargs in hesmacalls} == {"hesma_model"}
    assert len({id(callargs.args[0]) for callargs in hesmacalls}) == 2
    assert [list(callargs.args[2]) for callargs in hesmacalls] == [[-18.0, -17.0], [-18.5, -17.8]]
    assert (tmp_path / "bands.pdf").is_file()


def test_viewer_drops_the_options_that_the_command_refuses_together(
    make_viewer: Callable[[str, list[str]], interactive.LightCurveViewer],
) -> None:
    """The window starts from a command with --magnitude --plotcmf, or with --topnucs and an observer, and draws a plot.

    The command stops for these pairs, and the viewer stopped with it at the start. The controls of the window drop
    the same options, thus the start does the same.
    """
    viewer = make_viewer("lightcurve", [str(modelpath), "--magnitude", "--plotcmf", "--interactive"])
    assert (viewer.values.lumunit, viewer.values.plotcmf) == ("mag", False)

    vpktmodelpath = at.get_path("testdata") / "vpktcontrib"
    viewer = make_viewer(
        "lightcurve",
        [str(vpktmodelpath), "--plotvspecpol", "0", "--topnucs", "2", "--use-pellet-decay-time", "--interactive"],
    )
    assert viewer.values.direction.kind == "vpkt"
    assert (viewer.values.frompackets, viewer.values.topnucs, viewer.values.usepelletdecaytime) == (True, 0, False)
    assert "--frompackets --plotvspecpol 0" in viewer.get_command()

    viewer = make_viewer("lightcurve", [str(modelpath), "--plot-hesma-model", "model.dat", "--interactive"])
    assert "--plot-hesma-model" not in viewer.get_command()


def test_viewer_stops_for_a_different_action_before_it_drops_options(capsys: pytest.CaptureFixture[str]) -> None:
    """The window set --legendposition to False when it dropped the option. The error then named the option."""
    tokens = [str(modelpath), "--brightnessattime", "--timedays", "300", "--legendposition", "upper left"]
    with pytest.raises(SystemExit):
        interactive.LightCurveViewer([*tokens, "--interactive"], mplfig.Figure())
    stderr = capsys.readouterr().err
    assert "A different action comes from: --brightnessattime" in stderr
    assert "--legendposition" not in stderr


def test_viewer_controls_read_the_refused_options_of_the_command() -> None:
    """A change of a control drops the options that plotlightcurves refuses, and the control shows the reason.

    The viewer held its own copy of each rule of the command, thus a new rule of the command did not reach the window.
    """
    vpktmodelpath = at.get_path("testdata") / "vpktcontrib"
    viewer = interactive.LightCurveViewer(
        [str(vpktmodelpath), "--frompackets", "--topnucs", "2", "--interactive"], mplfig.Figure()
    )
    observervalues = dc.replace(
        viewer.values,
        direction=viewer.values.direction._replace(kind="vpkt", bins=(0,)),
        topnucs=2,
        usepelletdecaytime=True,
        plotcmf=True,
    )
    assert {option.flag for option in viewer.get_refused_options(observervalues)} == {
        "--plotcmf",
        "--topnucs",
        "--use-pellet-decay-time",
    }
    droppedvalues = viewer.drop_refused_options(observervalues)
    assert (droppedvalues.topnucs, droppedvalues.usepelletdecaytime, droppedvalues.plotcmf) == (0, False, False)
    assert not viewer.get_refused_options(droppedvalues)

    magnitudevalues = dc.replace(viewer.values, lumunit="mag")
    reasons = interactive.get_refused_reasons(viewer, magnitudevalues)
    assert set(reasons) == {"--plotcmf"}
    assert "has no magnitude" in reasons["--plotcmf"]


def test_ab_filter_zero_point_is_the_flux_of_an_ab_flat_spectrum() -> None:
    """The first line of an AB filter file is the energy flux of a flat 3631 Jy spectrum through the filter.

    PS1/ws.txt held the zero point of gs.txt, thus each PS1/ws magnitude was 1.62 mag too bright. The zero points of
    the Swift UVOT files uvw1_ab and uvw2_ab are 35 % below this integral. The repository cannot confirm their source.
    """
    filterdir = Path(at.get_path("artistools_dir"), "data/filters/")
    unconfirmed = {"uvw1_ab", "uvw2_ab"}
    ratios: dict[str, float] = {}
    for filterpath in sorted(filterdir.rglob("*.txt")):
        filtername = filterpath.relative_to(filterdir).with_suffix("").as_posix()
        if filtername in unconfirmed or filterpath.read_text(encoding="utf-8").splitlines()[3].strip() != "ab":
            continue
        zeropoint, _, wavelengths, transmission, _, _ = at.lightcurve.get_filter_data(filtername)
        f_lambda_ab = 3631e-23 * at.constants.C_cm_per_s * 1e8 / wavelengths**2
        ratios[filtername] = float(np.trapezoid(f_lambda_ab * transmission, wavelengths)) / zeropoint

    assert len(ratios) > 30
    assert all(0.85 < ratio < 1.25 for ratio in ratios.values()), ratios
    assert np.isclose(ratios["PS1/ws"], 1.0, rtol=1e-3)


def test_pellet_decay_time_without_packets_stops_with_a_message(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    make_viewer: Callable[[str, list[str]], interactive.LightCurveViewer],
) -> None:
    """Only the packets give the decay time of a pellet. The command and the viewer read one rule.

    The command reached a bare assert, and the viewer kept its own copy of the rule in a tooltip.
    """
    with pytest.raises(SystemExit):
        at.lightcurve.plot(
            argsraw=[], modelpath=[modelpath_classic_3d], use_pellet_decay_time=True, outputfile=tmp_path / "lc.pdf"
        )
    assert "decay time of a pellet" in capsys.readouterr().err

    viewer = make_viewer("lightcurve", [str(modelpath), "--use-pellet-decay-time", "--interactive"])
    assert not viewer.values.usepelletdecaytime
    reasons = interactive.get_refused_reasons(viewer, viewer.values)
    assert "decay time of a pellet" in reasons["--use-pellet-decay-time"]
    assert "--use-pellet-decay-time" not in interactive.get_refused_reasons(
        viewer, dc.replace(viewer.values, frompackets=True)
    )


def test_gamma_light_curve_of_a_virtual_packet_observer_stops_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """ARTIS makes the virtual packets from the r-packets, thus an observer has no gamma-ray light curve.

    --gamma with -plotvspecpol drew the UVOIR light curve of the observer with a gamma-ray label.
    """
    vpktmodelpath = at.get_path("testdata") / "vpktcontrib"
    with pytest.raises(SystemExit):
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[vpktmodelpath],
            frompackets=True,
            plotvspecpol=[1],
            gamma=True,
            outputfile=tmp_path / "lc.pdf",
        )
    assert "no gamma-ray light curve" in capsys.readouterr().err

    viewer = interactive.LightCurveViewer(
        [str(vpktmodelpath), "-plotvspecpol", "1", "--gamma", "--interactive"], mplfig.Figure()
    )
    assert not viewer.values.gamma
    assert "no gamma-ray light curve" in interactive.get_refused_reasons(viewer, viewer.values)["--gamma"]
    assert not viewer.drop_refused_options(dc.replace(viewer.values, gamma=True)).gamma


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_direction_bins_of_a_model_with_no_direction_file_give_a_warning(
    mockplot: mock.MagicMock, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A model with no direction-resolved file shows the angle average for -plotviewingangle, and the command says so.

    The command gave the angle average with no message.
    """
    at.lightcurve.plot(argsraw=[], modelpath=[modelpath], plotviewingangle=[0], outputfile=tmp_path / "lc.pdf")
    assert "holds no direction-resolved file" in capsys.readouterr().err
    assert mockplot.call_args.kwargs["label"] == "TEST MODEL"


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_lightcurve_data_gives_the_filtered_curve_and_the_energy_rates(
    mockplot: mock.MagicMock, tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """The table took the light curve before -filtersavgol, and it held no curve of -deposition."""
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        filtersavgol=["5", "3"],
        deposition=["gamma"],
        write_data=True,
        outputfile=tmp_path / "lc.pdf",
    )
    dflc = read_data_file(tmp_path / "lc.txt")
    modelname = at.get_model_name(modelpath_classic_3d)
    modelcall = next(call for call in mockplot.call_args_list if call.kwargs.get("label") == modelname)
    assert dflc["time_days"].n_unique() == dflc.height
    # the line shows only the range of validity, and the table held the hidden rows outside it
    assert dflc["in_valid_range"].all()
    np.testing.assert_array_equal(dflc["time_days"], modelcall.args[1])
    assert np.allclose(dflc["luminosity_erg/s"], modelcall.args[2], rtol=1e-6, atol=0)

    dfrates = read_data_file(tmp_path / "lc_energyrates.txt")
    assert dfrates["quantity"].unique().to_list() == ["gammadep_Lsun"]
    assert dfrates["unit"].unique().to_list() == ["erg/s"]
    assert dfrates["model"].unique().to_list() == [modelname]

    # the table must hold no rate after -timemax
    ratetimes = dfrates["time_days"].to_list()
    timemax = (ratetimes[2] + ratetimes[3]) / 2
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d],
        deposition=["gamma"],
        timemax=timemax,
        write_data=True,
        outputfile=tmp_path / "lcclipped.pdf",
    )
    dfclipped = read_data_file(tmp_path / "lcclipped_energyrates.txt")
    # the line goes to the first time after -timemax, and the table takes the times up to -timemax
    assert dfclipped["time_days"].to_list() == ratetimes[:3]


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_band_and_colour_data_give_the_filtered_magnitudes(
    mockplot: mock.MagicMock, tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """The band table took the magnitudes before -filtermovingavg, and the colour plot wrote no table."""

    def table_is_drawn(tablename: str, valuecolumn: str) -> bool:
        dftable = read_data_file(tmp_path / tablename)
        drawnvalues = [np.asarray(call.args[2], dtype=np.float64) for call in mockplot.call_args_list]
        mockplot.reset_mock()
        return any(
            len(values) == dftable.height and np.allclose(values, dftable[valuecolumn], rtol=1e-6, atol=0)
            for values in drawnvalues
        )

    commonoptions: dict[str, t.Any] = {
        "modelpath": [modelpath],
        "timemin": 250,
        "timemax": 300,
        "filtermovingavg": 3,
        "write_data": True,
        "outputfile": tmp_path,
    }
    at.lightcurve.plot(argsraw=[], filter=["B"], **commonoptions)
    assert table_is_drawn("plotBlightcurves.txt", "magnitude")
    at.lightcurve.plot(argsraw=[], colour_evolution=["B-V"], **commonoptions)
    assert table_is_drawn("plotcolorevolutionB-V.txt", "colour_mag")


def test_band_data_of_several_models_names_the_model_of_each_row(
    tmp_path: Path,
    read_data_file: Callable[[Path], pl.DataFrame],
    link_model_files: Callable[[Path, Path, tuple[str, ...]], None],
) -> None:
    """--write_data writes one table for all the models.

    The old code wrote one file for each model, and the second model replaced the file of the first model. Two models
    can also have one name, thus the table gives the model path and the -label of each row.
    """
    modelcopy = tmp_path / "secondmodel"
    link_model_files(modelpath, modelcopy, ("plotlabel.txt",))
    outputfolder = tmp_path / "out"
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath, modelcopy],
        filter=["B"],
        label=["first", "second"],
        timemin=290,
        timemax=300,
        write_data=True,
        outputfile=outputfolder,
    )
    dfbands = read_data_file(outputfolder / "plotBlightcurves.txt")
    assert sorted(dfbands["model"].unique()) == ["TEST MODEL", "secondmodel"]
    assert dict(dfbands.select("modelpath", "label").unique().iter_rows()) == {
        str(modelpath): "first",
        str(modelcopy): "second",
    }
    assert dfbands["band"].unique().to_list() == ["B"]


def test_viewing_angle_data_names_keep_two_models_of_one_name_apart(
    tmp_path: Path, link_model_files: Callable[[Path, Path, tuple[str, ...]], None]
) -> None:
    """Two models of one name wrote one data file, thus the scatter plot showed the second model two times."""
    folders = [tmp_path / "a" / "run1" / "model", tmp_path / "b" / "run1" / "model", tmp_path / "c" / "other"]
    for folder in folders:
        folder.mkdir(parents=True)
    assert viewingangleanalysis.get_viewing_angle_data_names(folders) == ["model (a/run1)", "model (b/run1)", "other"]
    # one folder given two times gives the same data two times
    assert viewingangleanalysis.get_viewing_angle_data_names([folders[0], folders[0]]) == ["model", "model"]
    # a plotlabel.txt can give one name to two sibling folders, thus their own folder names tell them apart
    siblings = [tmp_path / "runs" / "a", tmp_path / "runs" / "b"]
    for sibling in siblings:
        sibling.mkdir(parents=True)
        (sibling / "plotlabel.txt").write_text("same label\n", encoding="utf-8")
    assert viewingangleanalysis.get_viewing_angle_data_names(siblings) == ["same label (a)", "same label (b)"]
    # two different names can give one file name
    with mock.patch.object(viewingangleanalysis, "get_model_name", side_effect=["Ni/Fe", "ni:Fe"]):
        assert viewingangleanalysis.get_viewing_angle_data_names(siblings) == ["Ni/Fe (a)", "ni:Fe (b)"]
    # two folder names can differ in the letter case alone, and some file systems then use one file
    casefolders = [tmp_path / "a" / "Run", tmp_path / "b" / "run"]
    for casefolder in casefolders:
        casefolder.mkdir()
    assert viewingangleanalysis.get_viewing_angle_data_names(casefolders) == ["Run (a)", "run (b)"]

    modelcopies = [tmp_path / name / modelpath_classic_3d.name for name in ("first", "second")]
    for modelcopy in modelcopies:
        modelcopy.parent.mkdir()
        link_model_files(modelpath_classic_3d, modelcopy, ())
    outputfolder = tmp_path / "out"
    at.lightcurve.plot(
        argsraw=[],
        modelpath=modelcopies,
        plotviewingangle=[0],
        save_viewing_angle_peakmag_risetime_delta_m15_to_file=True,
        timemin=3.2,
        timemax=7.5,
        outputfile=outputfolder,
    )
    assert sorted(path.name for path in outputfolder.glob("*_viewing_angle_data.txt")) == [
        f"lightcurveband_{modelpath_classic_3d.name} (first)_viewing_angle_data.txt",
        f"lightcurveband_{modelpath_classic_3d.name} (second)_viewing_angle_data.txt",
    ]


def test_band_name_with_an_instrument_folder_gives_valid_file_names(tmp_path: Path) -> None:
    """A filter of an instrument has a name with a folder, e.g. NOT/B. Its slash must not reach a file name.

    The default name of the plot named the folder plotNOT, and the save stopped with FileNotFoundError.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath],
        filter=["NOT/B"],
        timemin=290,
        timemax=300,
        write_data=True,
        outputfile=tmp_path,
    )
    assert (tmp_path / "plotNOT_Blightcurves.pdf").is_file()
    assert (tmp_path / "plotNOT_Blightcurves.txt").is_file()

    args = at.misc.parse_cli_args(
        at.lightcurve.plotlightcurve.addargs, None, None, [str(modelpath), "-colour_evolution", "NOT/B-NOT/V"]
    )
    at.lightcurve.plotlightcurve.resolve_plot_args(args)
    assert args.outputfile.name == "plotcolorevolutionNOT_B-NOT_V.pdf"

    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath],
        filter=["NOT/B"],
        timemin=250,
        timemax=300,
        save_viewing_angle_peakmag_risetime_delta_m15_to_file=True,
        outputfile=tmp_path,
    )
    assert (tmp_path / "NOT_Bband_TEST MODEL_viewing_angle_data.txt").is_file()


def test_average_over_an_angle_needs_the_first_bin_of_each_group(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    make_viewer: Callable[[str, list[str]], interactive.LightCurveViewer],
) -> None:
    """An average over phi gives one curve for each cos(theta) bin, which its first direction bin names.

    A direction bin that starts no group reached a bare assert of get_dirbin_labels.
    """
    for averageflag, dirbin in (("average_over_phi_angle", 5), ("average_over_theta_angle", 15)):
        plotkwargs: dict[str, t.Any] = {averageflag: True}
        with pytest.raises(SystemExit):
            at.lightcurve.plot(
                argsraw=[],
                modelpath=[modelpath_classic_3d],
                plotviewingangle=[dirbin],
                outputfile=tmp_path / "lc.pdf",
                **plotkwargs,
            )
        assert f"bins {dirbin} start no group" in capsys.readouterr().err

    viewer = make_viewer(
        "lightcurve", [str(modelpath_classic_3d), "-plotviewingangle", "5", "--average_over_phi_angle", "--interactive"]
    )
    assert viewer.values.direction.kind == "bin"


def test_brightness_at_time_takes_the_output_folder_and_one_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--brightnessattime saves in the folder of -o, and a range of -timedays gives a message.

    The plot went to the working folder, and a range stopped with a ValueError of float.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    at.lightcurve.plot(
        argsraw=[], modelpath=[modelpath_classic_3d], brightnessattime=True, timedays="5", outputfile="sub/x.pdf"
    )
    assert [path.name for path in (tmp_path / "sub").iterdir()] == ["plotviewinganglebrightnessat5.0days.pdf"]
    assert not list(tmp_path.glob("*.pdf"))

    # the title gave the time of --timedays, and not the time of the plotted points
    capsys.readouterr()
    with mock.patch.object(viewingangleanalysis, "set_plot_title") as mocktitle:
        at.lightcurve.plot(argsraw=[], modelpath=[modelpath_classic_3d], brightnessattime=True, timedays="300")
    assert mocktitle.call_args.args[1] == "time = 7.87 days"
    assert "--timedays 300 is outside the light curve" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        at.lightcurve.plot(argsraw=[], modelpath=[modelpath_classic_3d], brightnessattime=True, timedays="4-5")
    assert "takes one time" in capsys.readouterr().err


@pytest.mark.parametrize(
    "datatext",
    [
        "#time magnitude band\n55800.0 12.0 B\n55801.0 12.5 B\n",
        "#time,magnitude,band\n55800.0,12.0,B\n55801.0,12.5,B\n",
        "# A citation, with 2 commas, 2018\n#a note\n#time magnitude band\n55800.0 12.0 B\n55801.0 12.5 B\n",
        "# A citation, 2018\n# time, magnitude, band\n#d, mag, -\n55800.0,12.0,B\n55801.0,12.5,B\n",
    ],
)
def test_reference_band_data_takes_a_header_line_that_starts_with_a_hash(tmp_path: Path, datatext: str) -> None:
    """A header line can start with "#", as in a bolometric reference light curve. A citation can come before it.

    The reader cut each line at the "#", thus it lost the header and stopped with ColumnNotFoundError.
    """
    datafile = tmp_path / "refband.dat"
    datafile.write_text(datatext, encoding="utf-8")
    (tmp_path / "refband.dat.meta.yml").write_text(
        "label: ref\ntimecorrection: 55790.0\ndist_mpc: 10.0\n", encoding="utf-8"
    )

    dfband, metadata = at.lightcurve.core.read_reflightcurve_band_data(datafile)

    assert metadata["label"] == "ref"
    assert dfband["band"].to_list() == ["B", "B"]
    assert np.allclose(dfband["time"].to_numpy(), [10.0, 11.0])
    assert np.allclose(dfband["magnitude"].to_numpy(), [12.0 - 5 * np.log10(10e6) + 5, 12.5 - 5 * np.log10(10e6) + 5])


@pytest.mark.parametrize("separator", [" ", ","])
def test_reference_band_data_reads_a_numeric_band_name_as_text(tmp_path: Path, separator: str) -> None:
    """The bands 400 and 520 became integers, and the filter of --band 400 stopped with a ComputeError.

    A band B after many rows of a numeric band stopped the read of a file with commas.
    """
    datafile = tmp_path / "refband.dat"
    rows = [("time", "magnitude", "band"), *[("55800.0", "12.0", "400")] * 150, ("55801.0", "12.5", "B")]
    datafile.write_text("".join(f"{separator.join(row)}\n" for row in rows), encoding="utf-8")
    (tmp_path / "refband.dat.meta.yml").write_text("label: ref\ntimecorrection: 55790.0\n", encoding="utf-8")

    dfband, _ = at.lightcurve.core.read_reflightcurve_band_data(datafile)

    assert dfband["band"].to_list() == [*["400"] * 150, "B"]


@pytest.mark.parametrize(("zvalue", "distance_mpc"), [("1e-3", 4.28), ("0", None), ("-0.01", None)])
def test_reference_band_data_takes_its_distance_from_a_redshift(
    tmp_path: Path, zvalue: str, distance_mpc: float | None
) -> None:
    """YAML 1.1 read 1e-3 as a string, and 1 + z raised a TypeError.

    A z of 0 gave an infinite magnitude. Now z: 0 marks the rest frame and gives no distance, and a negative z stops.
    """
    datafile = tmp_path / "refband.dat"
    datafile.write_text("time magnitude band\n55800.0 12.0 B\n", encoding="utf-8")
    (tmp_path / "refband.dat.meta.yml").write_text(
        f"label: ref\ntimecorrection: 55790.0\nz: {zvalue}\n", encoding="utf-8"
    )

    if zvalue.startswith("-"):
        with pytest.raises(ValueError, match=r"refband\.dat\.meta\.yml must be a number of 0 or above"):
            at.lightcurve.core.read_reflightcurve_band_data(datafile)
    elif distance_mpc is None:
        dfband, metadata = at.lightcurve.core.read_reflightcurve_band_data(datafile)
        assert "dist_mpc" not in metadata
        assert dfband["magnitude"].to_list() == pytest.approx([12.0])
    else:
        # at a small z, the luminosity distance is close to c z / H0 with H0 = 70 km/s/Mpc
        _, metadata = at.lightcurve.core.read_reflightcurve_band_data(datafile)
        assert metadata["dist_mpc"] == pytest.approx(distance_mpc, rel=0.01)


@pytest.mark.parametrize(("extrametadata", "expectedtime"), [("", 10.0 / 1.05), ("time_is_rest_frame: true\n", 10.0)])
def test_band_reference_time_is_in_the_rest_frame(tmp_path: Path, extrametadata: str, expectedtime: float) -> None:
    """The interval between two dates of a file is in the observer frame, and the time axis of a model is not."""
    datafile = tmp_path / "refband.dat"
    datafile.write_text("time magnitude band\n55800.0 12.0 B\n", encoding="utf-8")
    (tmp_path / "refband.dat.meta.yml").write_text(
        f"label: ref\ntimecorrection: 55790.0\ndist_mpc: 10.0\nz: 0.05\n{extrametadata}", encoding="utf-8"
    )

    dfband, _ = at.lightcurve.core.read_reflightcurve_band_data(datafile)

    assert dfband["time"].to_list() == pytest.approx([expectedtime], rel=1e-12)


def test_band_outside_a_virtual_packet_spectrum_gives_a_warning(capsys: pytest.CaptureFixture[str]) -> None:
    """The spectrum of a virtual packet observer covers the range of vpkt.txt. A band outside it has a too faint value.

    The bol band and a filter that reaches outside the spectrum gave a magnitude with no message.
    """
    vspecpolmodel = at.get_path("testdata") / "vspecpolmodel"
    bandmags = at.lightcurve.generate_band_lightcurve_data(
        vspecpolmodel, ["bol", "uvw1"], dirbin=0, vpkt_observers=True
    )
    assert bandmags["bol"]
    stderr = capsys.readouterr().err
    assert "The bol band of a virtual packet observer integrates only the range of its spectrum" in stderr
    assert "the uvw1 filter" in stderr


def test_virtual_packet_bands_of_a_range_with_no_bin_centre_are_empty() -> None:
    """A time range between two bin centres gives empty bands, as for the other spectra.

    The valid range of the arrival times can give such a range. The virtual packet observers raised ValueError, thus
    one model stopped the plot of all the models.
    """
    vspecpolmodel = at.get_path("testdata") / "vspecpolmodel"
    # the bin centres near this range are 10.102 and 11.373 days, and both are inside the window of vpkt.txt
    bandmags = at.lightcurve.generate_band_lightcurve_data(
        vspecpolmodel, ["bol", "B"], dirbin=0, vpkt_observers=True, timemin=10.5, timemax=11.0
    )
    assert bandmags == {"bol": [], "B": []}


def test_band_light_curve_of_a_model_with_only_specpol_out() -> None:
    """A model with POL_ON can hold specpol.out and no spec.out. Its Stokes I spectrum gives the angle average.

    The band light curve of bin -1 stopped with FileNotFoundError, because scan_spectra read spec.out only.
    """
    vspecpolmodel = at.get_path("testdata") / "vspecpolmodel"
    times_days, magnitudes = np.array(at.lightcurve.generate_band_lightcurve_data(vspecpolmodel, ["B"])["B"]).T

    # the first row gives the times three times, for the columns of I, Q, and U
    specpol = np.loadtxt(vspecpolmodel / "specpol.out")
    timecount = (specpol.shape[1] - 1) // 3
    assert np.allclose(times_days, specpol[0, 1 : timecount + 1], rtol=1e-6, atol=0.0)

    zeropointenergyflux, _, wavefilter, transmission, _, _ = at.lightcurve.get_filter_data("B")
    timeindex = 100
    nu = specpol[1:, 0]
    lambda_angstroms = at.constants.c_ang_per_s / nu
    f_lambda = specpol[1:, 1 + timeindex] * nu / lambda_angstroms
    finegrid = np.linspace(wavefilter[0], wavefilter[-1], 200_000)
    flux = np.interp(finegrid, lambda_angstroms[::-1], f_lambda[::-1])
    bandflux = np.trapezoid(flux * np.interp(finegrid, wavefilter, transmission), finegrid)
    expected = -2.5 * np.log10(bandflux / zeropointenergyflux) - 25
    assert np.isclose(magnitudes[timeindex], expected, rtol=0.0, atol=0.02)


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_packets_of_a_band_plot_give_a_warning(
    mockplot: mock.MagicMock, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A band light curve comes from the spectra. --frompackets has no effect there, and the command says so.

    --frompackets marked the direction bins as present, thus a model with no spec_res.out stopped with KeyError.
    """
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath],
        filter=["B"],
        plotviewingangle=[0],
        frompackets=True,
        timemin=290,
        timemax=300,
        outputfile=tmp_path / "lc.pdf",
    )
    assert "-filter reads no packets files, thus --frompackets has no effect" in capsys.readouterr().err
    assert mockplot.call_args.kwargs["label"] == "TEST MODEL"


def test_plot_with_no_light_curve_stops_with_a_message(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The command skips each model that has no light curve file, and a plot with no curve then stops with a message.

    The command stopped with a bare AssertionError, and python -O saved an empty figure.
    """
    with pytest.raises(SystemExit):
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath_classic_3d],
            gamma=True,
            plotviewingangle=[0],
            outputfile=tmp_path / "x.pdf",
        )
    assert "The plot holds no light curve" in capsys.readouterr().err
    assert not (tmp_path / "x.pdf").exists()


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_packets_light_curve_of_a_model_with_no_model_file(
    mockplot: mock.MagicMock,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    link_model_files: Callable[[Path, Path, tuple[str, ...]], None],
) -> None:
    """The light curves of the packets need no model.txt, in the rest frame and in the comoving frame.

    A copy of a model folder with no model.txt stopped with FileNotFoundError, also with no --plotcmf. The comoving
    frame then took the velocity of the model surface from model.txt, and it now takes the position of each packet.
    """
    modelcopy = tmp_path / "nomodel"
    link_model_files(modelpath, modelcopy, ("model.txt",))

    at.lightcurve.plot(
        argsraw=[], modelpath=[modelcopy], frompackets=True, plotcmf=True, outputfile=tmp_path / "lc.pdf"
    )
    stderr = capsys.readouterr().err
    assert "--plotcmf draws no curve" not in stderr
    assert len(mockplot.call_args_list) == 2
    assert (tmp_path / "lc.pdf").is_file()


def test_options_that_change_nothing_give_a_warning(capsys: pytest.CaptureFixture[str]) -> None:
    """--test_viewing_angle_fit needs a fit, and --plotcmf has no time axis of the decay time. Each one gives a warning.

    --test_viewing_angle_fit with no save flag or scatter flag drew no fit, and --plotcmf with --use_pellet_decay_time
    drew the comoving frame curve on the axis of the arrival time.
    """
    args = at.misc.parse_cli_args(
        at.lightcurve.plotlightcurve.addargs,
        None,
        None,
        [str(modelpath), "--test_viewing_angle_fit", "--frompackets", "--use_pellet_decay_time", "--plotcmf"],
    )
    at.lightcurve.plotlightcurve.resolve_plot_args(args)
    stderr = capsys.readouterr().err
    assert "only a save flag or a scatter flag makes these fits" in stderr
    assert "different time axes" in stderr
    assert (args.test_viewing_angle_fit, args.plotcmf, args.use_pellet_decay_time) == (False, False, True)


@pytest.mark.parametrize(
    ("options", "refusedflag"),
    [
        (["--filter", "bol", "--gamma"], "--gamma"),
        (["--filter", "B", "-escape_type", "TYPE_GAMMA"], "--escape-type TYPE_GAMMA"),
        (["--filter", "B", "--plotcmf"], "--plotcmf"),
        (["--colour-evolution", "B-V", "--title", "My title"], "--title"),
        (["--plot-hesma-model", "model.dat"], "--plot-hesma-model"),
        (["--colour-evolution", "B-V", "--plot-hesma-model", "model.dat"], "--plot-hesma-model"),
        (["--brightnessattime", "--timedays", "300", "--legendposition", "upper left"], "--legendposition"),
        # the message must name the rule of --filter and not a rule of the bolometric plot
        (["--filter", "B", "--plotcmf", "--magnitude"], "--filter does not read --plotcmf"),
        (["--filter", "B", "--plotcmf", "--plotvspecpol", "0"], "--filter does not read --plotcmf"),
        (["--filter", "B", "--gamma", "--plotvspecpol", "0"], "--filter does not read --gamma"),
        (["--filter", "B", "V", "--colouratpeak", "--plot-hesma-model", "x.dat"], "Remove --colouratpeak or"),
        (["--filter", "B", "--colour-evolution", "B-V"], "Remove --colour-evolution or --filter"),
        (["--colouratpeak", "--brightnessattime", "--timedays", "5"], "Remove --brightnessattime or --colouratpeak"),
        (["--colour-evolution", "B-V", "--plotviewingangle", "0", "--colorbarphi"], "Remove --colorbarphi"),
        # the colour bar took the number of the observer as a direction bin
        (["--filter", "B", "--plotvspecpol", "0", "--colorbarcostheta"], "Remove --plotvspecpol or --colorbarcostheta"),
    ],
)
def test_option_with_no_effect_on_the_selected_plot_stops_the_command(
    options: list[str], refusedflag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """An option that the selected plot does not read stops the command, e.g. --filter bol --gamma gave UVOIR."""
    args = at.misc.parse_cli_args(at.lightcurve.plotlightcurve.addargs, None, None, [str(modelpath), *options])
    with pytest.raises(SystemExit):
        at.lightcurve.plotlightcurve.resolve_plot_args(args)
    assert refusedflag in capsys.readouterr().err


def test_colour_arguments_must_name_two_bands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """-colour_evolution and --colouratpeak each need two bands, and a different count gives a message.

    One band stopped with IndexError, and U-B-V used the first two bands with no message.
    """
    for colour in ("B", "U-B-V"):
        with pytest.raises(SystemExit):
            at.lightcurve.plot(argsraw=[], modelpath=[modelpath], colour_evolution=[colour], outputfile=tmp_path)
        assert "--colour-evolution takes two bands for each colour" in capsys.readouterr().err

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        at.lightcurve.plot(argsraw=[], modelpath=[modelpath], filter=["B"], colouratpeak=True)
    assert "-filter must name two bands" in capsys.readouterr().err


def test_scan_lightcurve_of_a_cut_or_empty_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """sn3d writes light_curve.out again at each timestep. A run that stops during that write leaves a bad file.

    An empty file gave a polars NoDataError with no file name. A cut last line gave its cut number as the value, and
    tables of different lengths reached a bare assert.
    """
    lcpath = tmp_path / "light_curve.out"
    lcpath.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="holds no light curve"):
        at.lightcurve.scan_lightcurve(lcpath)

    lcpath.write_text("1.0 2.0 3.0\n2.0 4.0 6.0\n3.0 2.37598e+09 1.59", encoding="utf-8")
    dflc = at.lightcurve.scan_lightcurve(lcpath)[-1].collect()
    assert dflc["time_days"].to_list() == [1.0, 2.0]
    assert "ends with a cut line" in capsys.readouterr().err

    lcpath.write_text("1.0 2.0 3.0\n2.0 4.0 6.0\n1.0 2.5 3.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tables have different lengths"):
        at.lightcurve.scan_lightcurve(lcpath)


def test_scan_lightcurve_of_a_cut_compressed_file(tmp_path: Path) -> None:
    """A cut .gz file gave an EOFError, and a cut .xz file gave a polars panic. Neither error named the file."""
    fulltext = (modelpath / "light_curve.out").read_bytes()
    for compressedname, compress in (("light_curve.out.gz", gzip.compress), ("light_curve.out.xz", lzma.compress)):
        compressedpath = tmp_path / compressedname
        compressedpath.write_bytes(compress(fulltext)[:1000])
        with pytest.raises((OSError, pl.exceptions.PanicException)) as excinfo:
            at.lightcurve.scan_lightcurve(tmp_path / "light_curve.out")
        assert any("light_curve.out" in note for note in [str(excinfo.value), *getattr(excinfo.value, "__notes__", [])])
        compressedpath.unlink()


def test_writebollightcurvedata_writes_the_light_curve_of_each_model(tmp_path: Path) -> None:
    """The command writes the time and the luminosity of light_curve.out, or of the spectra of each direction bin."""
    writebollightcurvedata.main(argsraw=[str(modelpath), "-o", str(tmp_path)])
    lines = (tmp_path / "bol_lightcurvedata_TEST MODEL.txt").read_text(encoding="utf-8").splitlines()
    dflc = at.lightcurve.scan_lightcurve(modelpath / "light_curve.out")[-1].collect()
    assert lines[0].startswith("# 1st col is time in days")
    values = np.array([[float(value) for value in line.split()] for line in lines[1:]])
    assert np.allclose(values[:, 0], dflc["time_days"].to_numpy())
    assert np.allclose(values[:, 1], dflc["luminosity_erg/s"].to_numpy())

    writebollightcurvedata.main(argsraw=[str(modelpath_classic_3d), "--fromspectra", "-o", str(tmp_path)])
    header, *rows = (
        (tmp_path / "bol_lightcurvedata_test-classicmode_3d_fromspectra.txt").read_text(encoding="utf-8").splitlines()
    )
    assert header.startswith("# 1st col is time in days")
    assert {len(row.split()) for row in rows} == {101}


def test_viewer_direction_removes_the_packets_that_it_gave_to_the_observers() -> None:
    """A direction after the observers of the virtual packets removes the --frompackets that the window gave.

    The window gave --frompackets to the observers, and the flag stayed for all the directions.
    """
    vpktmodelpath = at.get_path("testdata") / "vpktcontrib"
    observers = interactive.DirectionChoice(kind="vpkt", bins=(0,), usedegrees=False)
    alldirections = interactive.DirectionChoice(kind="", bins=(), usedegrees=False)
    viewer = interactive.LightCurveViewer([str(vpktmodelpath), "--interactive"], mplfig.Figure())
    assert not viewer.values.frompackets
    observervalues = viewer.set_direction(viewer.values, observers)
    assert observervalues.frompackets
    assert not viewer.set_direction(observervalues, alldirections).frompackets

    viewer = interactive.LightCurveViewer([str(vpktmodelpath), "--frompackets", "--interactive"], mplfig.Figure())
    observervalues = viewer.set_direction(viewer.values, observers)
    assert viewer.set_direction(observervalues, alldirections).frompackets

    # a command with an observer and no --frompackets gets the flag from the window
    viewer = interactive.LightCurveViewer([str(vpktmodelpath), "-plotvspecpol", "0", "--interactive"], mplfig.Figure())
    assert viewer.values.frompackets
    assert not viewer.set_direction(viewer.values, alldirections).frompackets


def test_viewing_angle_table_gives_no_bin_that_the_file_does_not_name(capsys: pytest.CaptureFixture[str]) -> None:
    """An old data file of the bins 5 and 10 has no dirbin column, and the table named its rows the bins 0 and 1."""
    args = argparse.Namespace(
        plotvspecpol=None, plotviewingangle=None, average_over_phi_angle=False, average_over_theta_angle=False
    )
    dfdata = pl.DataFrame({"peakmag": [-15.0, -15.5]})
    assert viewingangleanalysis.get_table_dirbins(dfdata, Path("old_viewing_angle_data.txt"), args) == [None, None]
    assert "has no dirbin column" in capsys.readouterr().err
    args.plotviewingangle = [5, 10]
    assert viewingangleanalysis.get_table_dirbins(dfdata, Path("old_viewing_angle_data.txt"), args) == [5, 10]


PHILLIPS_RELATION_TEXT = (
    "SN dm15(B) MB (B-V)Bmax err_(B-V)Bmax err_MB\nsn1 1.1 -19.2 0.05 0.02 0.10\nsn2 1.4 -18.9 0.12 0.03 0.15\n"
)


def run_colour_at_peak_plot(
    folder: Path, bands: list[str], dirbins: Sequence[int], *, average_over_phi: bool = False
) -> tuple[mplfig.Figure, Path]:
    """Return the figure and the path of the plot that --colouratpeak makes from a data file of the first band.

    The file holds the direction bins in the order of dirbins. Direction bin n has its peak of -19 + 0.001 n at
    5 + 0.1 n d. Each band of direction bin n has the magnitude -18 - 0.01 n + 0.001 t at the time t in days. The mock
    fit returns the magnitudes that it receives, thus the second band has that magnitude at the peak time.
    """
    dataname = viewingangleanalysis.get_viewing_angle_data_names([modelpath])[0]
    rows = "".join(f"{dirbin} {-19.0 + 0.001 * dirbin} {5.0 + 0.1 * dirbin} 1.0\n" for dirbin in dirbins)
    average = "_phiaverage" if average_over_phi else ""
    (folder / f"{bands[0]}band_{dataname}{average}_viewing_angle_data.txt").write_text(
        f"dirbin peak_mag_polyfit risetime_polyfit deltam15_polyfit\n{rows}", encoding="utf-8"
    )
    times_days = [5.0 + 0.1 * timeindex for timeindex in range(101)]

    def get_band_magnitudes_of_dirbin(
        _modelpath: Path,
        filternames: Sequence[str],
        dirbin: int,
        _args: argparse.Namespace,
        _timerange_days: tuple[float | None, float | None],
    ) -> dict[str, list[tuple[float, float]]]:
        return {
            band: [(time_days, -18.0 - 0.01 * dirbin + 0.001 * time_days) for time_days in times_days]
            for band in filternames
        }

    with (
        mock.patch.object(
            viewingangleanalysis, "generate_band_lightcurve_data_for_args", side_effect=get_band_magnitudes_of_dirbin
        ),
        mock.patch.object(viewingangleanalysis, "lightcurve_polyfit", side_effect=fit_that_keeps_the_magnitudes),
        mock.patch.object(viewingangleanalysis, "save_figure") as mocksave,
    ):
        at.lightcurve.plot(
            argsraw=[],
            modelpath=[modelpath],
            filter=bands,
            colouratpeak=True,
            write_data=True,
            outputfile=folder,
            average_over_phi_angle=average_over_phi,
            plotviewingangle=-2 if average_over_phi else None,
        )

    mocksave.assert_called_once()
    return mocksave.call_args.args[0], folder / f"plotviewinganglecolour{bands[0]}-{bands[1]}.pdf"


def test_colour_at_peak_uses_the_bins_of_the_average(
    tmp_path: Path, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    bins = range(0, 100, 10)
    _, plotpath = run_colour_at_peak_plot(tmp_path, ["U", "R"], bins, average_over_phi=True)
    assert read_data_file(plotpath.with_suffix(".txt"))["dirbin"].to_list() == list(bins)


def test_colour_at_peak_reads_the_second_band_of_the_bin_of_each_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """The second band of a row of the data file must come from the direction bin and the peak time of that row.

    The command read the second band of the direction bin with the number of the row. Thus a file in reverse order
    gave the row of direction bin 99 the V magnitude of direction bin 0.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "CfA3_Phillips.dat").write_text(PHILLIPS_RELATION_TEXT, encoding="utf-8")
    colourtables: list[pl.DataFrame] = []
    for foldername, dirbins in (("ascending", range(100)), ("reverse", range(99, -1, -1))):
        folder = tmp_path / foldername
        folder.mkdir()
        _, plotpath = run_colour_at_peak_plot(folder, ["B", "V"], dirbins)
        colourtables.append(read_data_file(plotpath.with_suffix(".txt")).select("dirbin", "peakcolour").sort("dirbin"))

    pltest.assert_frame_equal(colourtables[0], colourtables[1])
    assert colourtables[0]["dirbin"].to_list() == list(range(100))
    # the colour of direction bin n is (-19 + 0.001 n) - (-18 - 0.01 n + 0.001 (5 + 0.1 n))
    assert np.allclose(colourtables[0]["peakcolour"], -1.005 + 0.0109 * np.arange(100), rtol=0.0, atol=1e-9)


@mock.patch.object(mplax.Axes, "errorbar", side_effect=mplax.Axes.errorbar, autospec=True)
def test_colour_at_peak_shows_the_observations_only_for_b_minus_v_at_b_maximum(
    mockerrorbar: mock.MagicMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read_data_file: Callable[[Path], pl.DataFrame],
) -> None:
    """The observed data give B-V at B maximum and the peak B magnitude. Thus only the axes of these values show them.

    The command drew and wrote the observed data for each pair of bands, and it needed the observation file for each
    pair. The file of the observed data from such a command must not stay beside the new table.
    """
    monkeypatch.chdir(tmp_path)
    # the working folder holds no observation file, thus a command that reads it stops
    for bands in (["U", "R"], ["V", "B"]):
        folder = tmp_path / "-".join(bands)
        folder.mkdir()
        observationsfile = folder / f"plotviewinganglecolour{bands[0]}-{bands[1]}_observations.txt"
        if bands == ["V", "B"]:
            observationsfile.write_text(PHILLIPS_RELATION_TEXT, encoding="utf-8")
        figure, plotpath = run_colour_at_peak_plot(folder, bands, range(100))
        assert figure.axes[0].get_xlabel() == f"{bands[0]}-{bands[1]} at {bands[0]}max"
        assert figure.axes[0].get_ylabel() == f"{bands[0]}max"
        assert {f"{bands[0]}max", f"{bands[1]}at{bands[0]}max"} <= set(
            read_data_file(plotpath.with_suffix(".txt")).columns
        )
        assert not mockerrorbar.called
        if bands == ["V", "B"]:
            assert "sn1" not in observationsfile.read_text(encoding="utf-8")
        else:
            assert not observationsfile.exists()

    (tmp_path / "CfA3_Phillips.dat").write_text(PHILLIPS_RELATION_TEXT, encoding="utf-8")
    folder = tmp_path / "B-V"
    folder.mkdir()
    _, plotpath = run_colour_at_peak_plot(folder, ["B", "V"], range(100))
    mockerrorbar.assert_called_once()
    drawnvalues = [list(mockerrorbar.call_args.kwargs[key]) for key in ("x", "y", "xerr", "yerr")]
    assert np.allclose(drawnvalues, [[0.05, 0.12], [-19.2, -18.9], [0.02, 0.03], [0.10, 0.15]], rtol=1e-12, atol=0.0)
    dfobservations = read_data_file(plotpath.with_name(f"{plotpath.stem}_observations.txt"))
    assert np.allclose(dfobservations["(B-V)Bmax"], [0.05, 0.12], rtol=1e-12, atol=0.0)
    assert np.allclose(dfobservations["err_MB"], [0.10, 0.15], rtol=1e-12, atol=0.0)


def test_lightcurve_tables_keep_two_models_of_one_name_apart(
    tmp_path: Path,
    read_data_file: Callable[[Path], pl.DataFrame],
    link_model_files: Callable[[Path, Path, tuple[str, ...]], None],
) -> None:
    """Two models of one name gave one value of the column model, and the filter took their rates for one line.

    The table of the light curves also gave the name alone, thus its rows had no model path and no -label.
    """
    modelcopy = tmp_path / "copy" / modelpath_classic_3d.name
    modelcopy.parent.mkdir()
    link_model_files(modelpath_classic_3d, modelcopy, ())
    at.lightcurve.plot(
        argsraw=[],
        modelpath=[modelpath_classic_3d, modelcopy],
        label=["first", "second"],
        deposition=["gamma"],
        write_data=True,
        outputfile=tmp_path / "lc.pdf",
    )
    dflightcurves = read_data_file(tmp_path / "lc.txt")
    assert dflightcurves["model"].n_unique() == 1
    assert dict(dflightcurves.select("modelpath", "label").unique().iter_rows()) == {
        str(modelpath_classic_3d): "first",
        str(modelcopy): "second",
    }
    dfrates = read_data_file(tmp_path / "lc_energyrates.txt")
    assert dfrates["model"].n_unique() == 1
    assert sorted(dfrates["modelpath"].unique().to_list()) == sorted([str(modelpath_classic_3d), str(modelcopy)])
    assert len(set(dfrates.group_by("modelpath").len()["len"].to_list())) == 1


def test_peak_summary_sorts_the_times_of_a_reference_file() -> None:
    """A reference file can list its points in any order, and np.interp of Δm15 needs increasing times."""
    times = np.array([30.0, 10.0, 0.0, 20.0, 40.0, 5.0])
    magnitudes = -15.0 + 0.1 * np.abs(times - 10.0)
    sortedfields, sortedparts, _ = at.lightcurve.plotlightcurve.get_peak_summary(
        np.sort(times), magnitudes[np.argsort(times)], "mag", isband=True
    )
    fields, parts, warnings = at.lightcurve.plotlightcurve.get_peak_summary(times, magnitudes, "mag", isband=True)
    assert parts == sortedparts
    assert fields == sortedfields
    assert "Δm15 1.5 mag" in parts[2]
    assert np.isclose(fields["deltam15_mag"], 1.5)
    # the peak at 10 d is the third point in time, thus it is not at an end
    assert not warnings


def test_peak_summary_warns_about_the_peak_of_a_short_curve() -> None:
    """Each point of a curve of four points is in the first two or the last two, and no warning of an end came."""
    _, _, warnings = at.lightcurve.plotlightcurve.get_peak_summary([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 1.0], "erg/s")
    assert any("the true peak can be outside the time range" in warning for warning in warnings)


def test_peak_summary_gives_no_deltam15_across_a_missing_magnitude() -> None:
    """A NaN magnitude near 15 days after the peak left the finite points, and np.interp then bridged the gap."""
    times = np.array([0.0, 10.0, 20.0, 25.0, 30.0, 40.0])
    magnitudes = np.array([-14.0, -15.0, -14.5, np.nan, -14.0, -13.5])
    fields, parts, _ = at.lightcurve.plotlightcurve.get_peak_summary(times, magnitudes, "mag", isband=True)

    assert fields["deltam15_mag"] is None
    assert "no Δm15, because the magnitude has no value between 20 and 30 d" in parts[2]

    # a band with no flux at a time leaves out that time, and the caller gives it as a gap
    hasvalue = np.isfinite(magnitudes)
    fields, parts, _ = at.lightcurve.plotlightcurve.get_peak_summary(
        times[hasvalue], magnitudes[hasvalue], "mag", isband=True, gaptimes=[25.0]
    )
    assert fields["deltam15_mag"] is None
    assert "no Δm15, because the magnitude has no value between 20 and 30 d" in parts[2]


def test_katz_integral_leaves_out_a_missing_luminosity() -> None:
    """A null or NaN luminosity counted as zero, and the trapezoids on both sides of it added an invented energy."""
    integral, omitted_days = at.lightcurve.get_katz_integral(
        pl.Series([1.0, 2.0, 3.0, 4.0]), pl.Series([1.0, float("nan"), 1.0, None])
    )
    # each trapezoid has a missing end, thus none of them counts
    assert integral == 0
    assert np.isclose(omitted_days, 3.0)

    integral, omitted_days = at.lightcurve.get_katz_integral(
        pl.Series([1.0, 2.0, 3.0, 4.0]), pl.Series([1.0, float("nan"), 1.0, 1.0])
    )
    # the trapezoid from 3 to 4 days is the only complete one: 0.5 (3 d + 4 d) L times 1 d, in seconds
    assert np.isclose(integral, 0.5 * (3.0 + 4.0) * at.constants.day_to_s**2, rtol=1e-12, atol=0.0)
    assert np.isclose(omitted_days, 2.0)


def test_summary_table_agrees_with_the_summary_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], read_data_file: Callable[[Path], pl.DataFrame]
) -> None:
    """The table _summary of --write_data gives the numbers of each summary line, thus an agent need not parse the line.

    The peak must also be the largest luminosity of the valid range in the table of the plotted light curve.
    """
    outputfile = tmp_path / "lc.pdf"
    at.lightcurve.plot(argsraw=[], modelpath=[modelpath], frompackets=True, outputfile=outputfile, write_data=True)
    output = capsys.readouterr().out
    dfsummary = read_data_file(tmp_path / "lc_summary.txt")
    row = dfsummary.row(0, named=True)
    assert dfsummary.height == 1
    match = re.search(
        r"TEST MODEL: (\d+) points from (\S+) to (\S+) d, peak (\S+) erg/s at (\S+) d \((.+?)\),"
        r" noise of the peak point (\S+)% = (.+) of its (\d+) packets",
        output,
    )
    assert match is not None, output
    assert int(match[1]) == row["point_count"]
    assert np.allclose(
        [float(value) for value in match.group(2, 3, 4, 5)],
        [row["time_min_days"], row["time_max_days"], row["peak_luminosity_erg_per_s"], row["peak_time_days"]],
        rtol=1e-3,
        atol=0.0,
    )
    assert match[6] == row["method"]
    assert np.isclose(float(match[7]) / 100.0, row["peak_relnoise"], rtol=1e-3)
    assert match[8] == row["noise_method"]
    assert int(match[9]) == row["peak_packet_count"]

    dfvalid = read_data_file(tmp_path / "lc.txt").filter(pl.col("in_valid_range"))
    dfpeak = dfvalid.filter(pl.col("luminosity_erg/s") == pl.col("luminosity_erg/s").max())
    assert np.isclose(dfpeak["luminosity_erg/s"].item(), row["peak_luminosity_erg_per_s"], rtol=1e-12)
    assert np.isclose(dfpeak["time_days"].item(), row["peak_time_days"], rtol=1e-12)
    assert np.isclose(dfpeak["relnoise"].item(), row["peak_relnoise"], rtol=1e-12)


def test_bolometric_export_keeps_a_label_in_the_filename(tmp_path: Path) -> None:
    """Check that the file stays in the output folder when the model name contains a slash."""
    with mock.patch.object(writebollightcurvedata, "get_model_name", return_value="Ni/Fe"):
        writebollightcurvedata.main(argsraw=[], modelpath=[modelpath], outputfile=tmp_path)
    assert (tmp_path / "bol_lightcurvedata_Ni_Fe.txt").is_file()


def test_bolometric_export_stops_when_two_models_have_the_same_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    modelpaths = [tmp_path / name for name in ("first", "second", "third")]
    for folder, label in zip(modelpaths, ("nested/same", "Nested//same", "different"), strict=True):
        folder.mkdir()
        (folder / "plotlabel.txt").write_text(f"{label}\n", encoding="utf-8")
    outputfolder = tmp_path / "output"
    with pytest.raises(SystemExit):
        writebollightcurvedata.main(argsraw=[], modelpath=modelpaths, outputfile=outputfolder)
    errortext = "".join(capsys.readouterr().err.split())
    assert "outputfilenameofadifferentmodelpath" in errortext
    assert "first" in errortext
    assert "second" in errortext
    assert "third" not in errortext
    assert not list(outputfolder.iterdir())


def test_fit_white_noise_gives_the_peak_of_a_noisy_light_curve() -> None:
    """--fit-white-noise gives the peak of a light curve with a noise of 1 mag, and the default fit does not.

    The default error of each point is 1 % of its magnitude, i.e. 0.19 mag here. The fit then follows the noise, and
    its minimum is a false peak below the true peak.
    """
    pytest.importorskip("george")
    times_days = np.linspace(5.0, 60.0, 50)
    truemagnitudes = -19.0 + 0.004 * (times_days - 20.0) ** 2
    rng = np.random.default_rng(seed=1)
    peakerrors: dict[bool, list[float]] = {False: [], True: []}
    for _ in range(10):
        noisymagnitudes = truemagnitudes + rng.normal(0.0, 1.0, times_days.size)
        for fitwhitenoise, errors in peakerrors.items():
            fittedmagnitudes, _ = viewingangleanalysis.lightcurve_polyfit(
                list(times_days), noisymagnitudes, fitwhitenoise=fitwhitenoise
            )
            errors.append(float(np.min(fittedmagnitudes)) + 19.0)

    assert np.mean(peakerrors[False]) < -1.0
    assert abs(np.mean(peakerrors[True])) < 0.2
