"""Read ARTIS light curves and reference observational light curves, and derive band magnitudes from spectra."""

import io
import math
import typing as t
import warnings
from collections.abc import Collection
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import polars as pl
import polars.selectors as cs

from artistools.atomic import get_atomic_number
from artistools.atomic import get_elsymbol
from artistools.atomic import scan_nuclides
from artistools.constants import C_cm_per_s
from artistools.constants import day_to_s
from artistools.constants import H0_km_per_s_per_mpc
from artistools.constants import km_to_cm
from artistools.constants import Lsun_to_erg_per_s
from artistools.constants import Mbol_sun
from artistools.constants import megaparsec_to_cm
from artistools.constants import omega_matter
from artistools.misc import add_help_note
from artistools.misc import average_direction_bins
from artistools.misc import check_averaging_angles
from artistools.misc import df_filter_minmax_bracketed
from artistools.misc import find_reference_data_file
from artistools.misc import firstexisting
from artistools.misc import firstexisting_or_none
from artistools.misc import get_comment_column_names
from artistools.misc import get_escaped_arrivalrange
from artistools.misc import get_file_metadata
from artistools.misc import get_metadata_label
from artistools.misc import get_metadata_path
from artistools.misc import get_viewingdirectionbincount
from artistools.misc import get_vpkt_config
from artistools.misc import is_in_range
from artistools.misc import on_model_host
from artistools.misc import parse_metadata_redshift
from artistools.misc import path_is_reference_data
from artistools.misc import polars_error_note
from artistools.misc import print_detail
from artistools.misc import print_warning
from artistools.misc import read_complete_lines
from artistools.misc import read_wsv
from artistools.misc import require_reference_data_file
from artistools.misc import scan_timesteps
from artistools.misc import split_multitable_dataframe
from artistools.misc import warn_direction_bin_noise
from artistools.misc import without_compressed_extension
from artistools.misc import zopen
from artistools.packets import get_escape_time_cmf_days_expr
from artistools.packets import scan_packets
from artistools.packets import scan_virtual_packets
from artistools.packets import sum_packets_by_dirbin
from artistools.packets import sum_virtual_packets_by_observer
from artistools.paths import get_path
from artistools.spectra import get_vspecpol_bins_inside_vpkt_window
from artistools.spectra import scan_spectra
from artistools.spectra import scan_spectrum_at_time
from artistools.spectra import scan_vspecpol_data

# ARTIS writes the Sloan filters with a trailing "s"; map them back to the conventional single-letter names
FILTERNAME_ALIASES: t.Final[Mapping[str, str]] = MappingProxyType({"rs": "r", "gs": "g", "is": "i", "zs": "z"})


def get_filename_part(name: str) -> str:
    """Return a band name or a model name in a form that an output file name can hold.

    A filter of an instrument has a name with a folder, e.g. NOT/B. A slash in a file name names a folder that does not
    exist, thus the slash becomes an underscore.
    """
    return name.replace("/", "_")


def derived_lum_unit_cols() -> list[pl.Expr]:
    """Return the expressions adding the bolometric magnitude and erg/s columns to a luminosity in Lsun.

    Every loader must produce the same set of unit columns, since the plotting code selects one of them by name.
    """
    return [
        (Mbol_sun - (2.5 * pl.col("luminosity_Lsun").log10())).alias("mag"),
        (cs.ends_with("_Lsun") * Lsun_to_erg_per_s).name.replace("_Lsun", "_erg/s"),
    ]


def lum_lsun_to_mag(lum_lsun: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """Return the bolometric magnitude of a luminosity in solar luminosities.

    A zero or negative luminosity has no magnitude, so it becomes inf or nan rather than warning.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return Mbol_sun - (2.5 * np.log10(lum_lsun))


def get_katz_integral(time_days: pl.Series, luminosity_erg_per_s: pl.Series) -> tuple[float, float]:
    """Return the integral of t L(t) dt in erg s with the trapezoid rule, and the days that it leaves out.

    A null or NaN luminosity is not a zero, thus the integral leaves out each trapezoid with such an end. Katz B.,
    Kushnir D., Dong S. (2013), arXiv:1301.6766, compare this integral with the same integral of the deposition rate.
    """
    time = time_days.cast(pl.Float64).to_numpy()
    integrand = luminosity_erg_per_s.cast(pl.Float64).fill_null(np.nan).to_numpy() * time * day_to_s
    segments = 0.5 * (integrand[:-1] + integrand[1:]) * np.diff(time) * day_to_s
    isfinitesegment = np.isfinite(segments)
    return float(segments[isfinitesegment].sum()), float(np.abs(np.diff(time))[~isfinitesegment].sum())


@on_model_host
def scan_lightcurve(
    filepath: Path, *, directionresolved: bool = False, average_over_phi: bool = False, average_over_theta: bool = False
) -> dict[int, pl.LazyFrame]:
    """Return a LazyFrame of a light curve file for each direction bin, with an optional average over phi or theta.

    Each LazyFrame has one row for each timestep, with these columns:

    - time_days, the mid time of the timestep;
    - luminosity_Lsun and luminosity_erg/s, the bolometric luminosity in the observer frame;
    - luminosity_cmf_Lsun and luminosity_cmf_erg/s, the luminosity in the comoving frame;
    - mag, the absolute bolometric magnitude. A luminosity of 0 gives inf.

    A direction-resolved file, e.g. light_curve_res.out, holds one table for each direction bin. A different file
    holds the angle average as bin -1. The caller knows which file it reads, thus the name of the file decides nothing.
    Give directionresolved=True for a direction-resolved file. find_lightcurve_file gives the path of each file.
    The angle average of bin -1 is the mean over every direction already, thus it takes no average over phi or theta.

    The averaging belongs here rather than to the caller because the magnitude column is not linear in the
    bin contributions. The magnitude comes after the averaging, thus no plot shows the mean of the magnitudes.
    In that mean, a single dark bin sends the whole averaged bin to inf.

    The call reads the text file at each call, and it writes no cache. docs/data.md gives each column.
    """
    check_averaging_angles(average_over_phi, average_over_theta)
    print(f"Reading {filepath}")
    # sn3d writes the whole file again at each timestep, thus the file can be empty or end with a cut line
    lcbytes = read_complete_lines(filepath, content="light curve")
    with polars_error_note(Path(filepath)):
        dflc = pl.read_csv(
            io.BytesIO(lcbytes),
            separator=" ",
            has_header=False,
            new_columns=["time_days", "luminosity_Lsun", "luminosity_cmf_Lsun"],
            # ARTIS writes 0.0 as 0, thus 100 rows of zero at the start inferred an integer column, and a later
            # value such as 1.5e+07 then stopped the read
            schema_overrides={
                "time_days": pl.Float64,
                "luminosity_Lsun": pl.Float64,
                "luminosity_cmf_Lsun": pl.Float64,
            },
        )
    lcdata = split_multitable_dataframe(dflc, source=filepath)

    # a user can name the file, thus an angle-averaged light curve must not hold the tables of the direction bins.
    # An old light_curve.out holds a second table, which repeats the times. A build of ARTIS with one or two
    # direction bins writes as few tables, thus the count check below gives a warning and no error for that case
    if not directionresolved:
        if len(lcdata) > 2:
            msg = f"{filepath} holds {len(lcdata)} tables, thus it is a direction-resolved light curve"
            raise ValueError(msg)

        return {-1: lcdata[0].with_columns(derived_lum_unit_cols())}

    # ARTIS sets MABINS when it compiles, thus a different build can write a different count of direction bins
    if len(lcdata) != get_viewingdirectionbincount():
        print_warning(
            f"{filepath} holds {len(lcdata)} tables, and artistools gives the angles of"
            f" {get_viewingdirectionbincount()} direction bins. Thus the angle of a direction bin can be incorrect"
        )

    if average_over_phi:
        lcdata = average_direction_bins(lcdata, overangle="phi")

    if average_over_theta:
        lcdata = average_direction_bins(lcdata, overangle="theta")

    # after the averaging, never before it: a magnitude is not linear in the bin contributions, so the mean
    # of the magnitudes of the bins is not the magnitude of their mean luminosity
    unitcols = derived_lum_unit_cols()

    return {dirbin: lzdf.with_columns(unitcols) for dirbin, lzdf in lcdata.items()}


def select_timesteps_inside_vpkt_window(dftimesteps: pl.DataFrame, vpkt_config: Mapping[str, t.Any]) -> pl.DataFrame:
    """Return the timesteps that lie fully inside the time window of the virtual packets in vpkt.txt.

    ARTIS writes a virtual packet only for an arrival time inside the window. A timestep outside the window thus
    gave zero luminosity, and a timestep across an edge gave a low luminosity. With no time override, vpkt.txt takes
    the window of the constants of the ARTIS build. The file does not give that window, thus each timestep stays.
    """
    if not vpkt_config["time_limits_enabled"]:
        return dftimesteps

    windowstart, windowend = vpkt_config["initial_time"], vpkt_config["final_time"]
    # a window can start or stop at the edge of a timestep, thus a rounded edge must not drop that timestep
    tolerance = 1e-6 * windowend
    dfinside = dftimesteps.filter(
        (pl.col("tstart_days") >= windowstart - tolerance)
        & (pl.col("tstart_days") + pl.col("twidth_days") <= windowend + tolerance)
    )
    if dfinside.is_empty():
        msg = (
            f"No selected timestep lies fully inside the time window of the virtual packets, {windowstart} to"
            f" {windowend} days. ARTIS writes a virtual packet only inside this window of vpkt.txt"
        )
        raise ValueError(msg)
    if dfinside.height < dftimesteps.height:
        print_warning(
            f"The light curve of the virtual packets leaves out {dftimesteps.height - dfinside.height} timesteps,"
            f" because they are not fully inside the time window {windowstart} to {windowend} days of vpkt.txt"
        )

    return dfinside


@on_model_host
def scan_lightcurve_from_packets(
    modelpath: str | Path,
    escape_type: str = "TYPE_RPKT",
    maxpacketfiles: int | None = None,
    directionbins: Collection[int] | None = None,
    average_over_phi: bool = False,
    average_over_theta: bool = False,
    directionbins_are_vpkt_observers: bool = False,
    pellet_nucname: str | None = None,
    use_pellet_decay_time: bool = False,
    timedaysmin: float | None = None,
    timedaysmax: float | None = None,
) -> dict[int, pl.LazyFrame]:
    """Return a dict with a LazyFrame of the luminosity against time of each direction bin, from the packets files.

    Each LazyFrame has one row for each timestep, with these columns:

    - timestep, and time_days (the mid time of the timestep);
    - packetcount, the number of packets in the timestep;
    - luminosity_Lsun, luminosity_erg/s, and mag, the observer-frame luminosity and the absolute magnitude;
    - luminosity_cmf_Lsun and luminosity_cmf_erg/s, the comoving-frame luminosity. Only the real packets give these
      columns, and only if the model folder holds model.txt;
    - relnoise = sqrt(sum(e^2)) / sum(e), the relative Monte Carlo noise, where e is the energy of each packet.

    The arguments are:

    - escape_type is "TYPE_RPKT" for the ultraviolet, optical, and infrared (UVOIR) light curve, or "TYPE_GAMMA" for
      the gamma-ray light curve;
    - maxpacketfiles reads only the whole batches of 100 ranks below it, e.g. 150 reads 100 files. A value below the
      number of ranks of the first batch raises ValueError;
    - directionbins selects the bins. None gives the bin -1, which is the average over all directions;
    - average_over_phi gives each bin the mean of the bins with the same theta. average_over_theta gives each bin the
      mean of the bins with the same phi;
    - directionbins_are_vpkt_observers reads the virtual packets, and each bin is then an observer of vpkt.txt;
    - pellet_nucname keeps only the packets of the pellets of one nuclide, e.g. "Ni56", or of one element, e.g. "Ni";
    - use_pellet_decay_time puts each packet at the decay time of its pellet, and not at its arrival time;
    - timedaysmin and timedaysmax select the timesteps with a mid time in the range, and the nearest timestep beyond
      each end.

    Before it returns, the call writes a parquet cache for each batch of packets files that has no current cache. On a
    large model, this takes many minutes. docs/data.md gives each column.
    """
    if escape_type not in {"TYPE_RPKT", "TYPE_GAMMA"}:
        msg = f"Unknown escape type {escape_type}"
        raise ValueError(msg)
    if directionbins is None:
        directionbins = [-1]
    if directionbins_are_vpkt_observers and (pellet_nucname is not None or use_pellet_decay_time):
        msg = "The virtual packets hold no pellet, thus an observer has no light curve of a nuclide or of a decay time"
        raise ValueError(msg)

    dftimesteps_selected = df_filter_minmax_bracketed(
        scan_timesteps(Path(modelpath)), "tmid_days", timedaysmin, timedaysmax
    ).collect()

    vpkt_config = get_vpkt_config(Path(modelpath)) if directionbins_are_vpkt_observers else None
    if vpkt_config is not None:
        dftimesteps_selected = select_timesteps_inside_vpkt_window(dftimesteps_selected, vpkt_config)

    timebinstarts_plusend = [
        *dftimesteps_selected["tstart_days"],
        dftimesteps_selected.select(pl.col("tstart_days").last() + pl.col("twidth_days").last()).item(),
    ]

    if directionbins_are_vpkt_observers:
        nprocs_read, dfpackets = scan_virtual_packets(modelpath, maxpacketfiles=maxpacketfiles)
    else:
        nprocs_read, dfpackets = scan_packets(
            modelpath, maxpacketfiles, packet_type="TYPE_ESCAPE", escape_type=escape_type
        )
        print(
            "  The comoving-frame time of each packet is sqrt(t_esc^2 - r^2 / c^2) at its escape position r, as"
            " ARTIS bins its comoving light curve (spectrum_lightcurve.cc)"
        )
        dfpackets = dfpackets.with_columns(t_arrive_cmf_d=get_escape_time_cmf_days_expr())

    if pellet_nucname is not None:
        atomic_number = get_atomic_number(pellet_nucname)
        # a name such as "initial energy" has no element, and get_atomic_number gives -1 for it
        if atomic_number >= 0 and get_elsymbol(atomic_number) == pellet_nucname:
            expr = pl.col("atomic_number") == atomic_number
        else:
            expr = pl.col("nucname") == pellet_nucname
        dfpackets = dfpackets.filter(
            pl.col("pellet_nucindex").is_in(
                scan_nuclides(modelpath=Path(modelpath))
                .filter(expr)
                .select("pellet_nucindex")
                .collect()
                .to_series()
                .implode()
            )
        )

    if use_pellet_decay_time:
        dfpackets = dfpackets.with_columns([(pl.col("tdecay") / day_to_s).alias("tdecay_d")])

    timecol = "tdecay_d" if use_pellet_decay_time else "t_arrive_d"

    if directionbins_are_vpkt_observers:
        assert vpkt_config is not None
        rfsums = sum_virtual_packets_by_observer(
            dfpackets,
            list(directionbins),
            vpkt_config,
            lambda obsdirindex: pl.col(f"dir{obsdirindex}_t_arrive_d"),
            timebinstarts_plusend,
            sumsquares=True,
        )
        cmfsums = None
    else:
        rfsums = sum_packets_by_dirbin(
            dfpackets,
            list(directionbins),
            timecol,
            timebinstarts_plusend,
            "e_rf",
            average_over_phi=average_over_phi,
            average_over_theta=average_over_theta,
            sumsquares=True,
        )
        cmfsums = (
            sum_packets_by_dirbin(
                dfpackets,
                list(directionbins),
                "t_arrive_cmf_d",
                timebinstarts_plusend,
                "e_cmf",
                average_over_phi=average_over_phi,
                average_over_theta=average_over_theta,
            )
            if "t_arrive_cmf_d" in dfpackets.collect_schema().names()
            else None
        )

    # the luminosity in Lsun of each timestep is the packet energy times this factor and the solid-angle factor
    lumfactors = 1.0 / (nprocs_read * dftimesteps_selected["twidth_days"].to_numpy() * day_to_s * Lsun_to_erg_per_s)
    dftimes = dftimesteps_selected.select(pl.col("timestep").cast(pl.Int32), time_days=pl.col("tmid_days"))
    lcdata: dict[int, pl.LazyFrame] = {}
    for dirbin, sums in rfsums.items():
        assert sums.weightsquaresums is not None
        # relnoise = sqrt(sum(e^2)) / sum(e) is the relative Monte Carlo noise of a timestep with packets
        relnoise = np.sqrt(sums.weightsquaresums) / np.where(sums.weightsums > 0.0, sums.weightsums, np.nan)
        dflc = dftimes.select(
            pl.Series("packetcount", sums.packetcounts),
            pl.all(),
            pl.Series("luminosity_Lsun", sums.weightsums * sums.solidanglefactor * lumfactors),
            pl.Series("relnoise", relnoise).fill_nan(None),
        )
        if cmfsums is not None:
            dflc = dflc.with_columns(
                pl.Series("luminosity_cmf_Lsun", cmfsums[dirbin].weightsums * sums.solidanglefactor * lumfactors)
            )
        lcdata[dirbin] = dflc.lazy().with_columns(derived_lum_unit_cols())

    return lcdata


@on_model_host
def get_top_nuclides(
    modelpath: Path,
    escape_type: str,
    count: int,
    maxpacketfiles: int | None = None,
    timemindays: float | None = None,
    timemaxdays: float | None = None,
    *,
    use_pellet_decay_time: bool = False,
) -> pl.DataFrame:
    """Return the nuclides whose decays give the most energy to the escaped packets, with the energy of each one.

    The sum includes each packet with a time from timemindays to timemaxdays, and no other packet. The time is the
    pellet decay time with use_pellet_decay_time, and the arrival time otherwise. The host of a remote model reads the
    packets, and only the table of the nuclides comes back.
    """
    dfnuclides = scan_nuclides(modelpath=modelpath)
    _, dfpackets = scan_packets(modelpath, maxpacketfiles, packet_type="TYPE_ESCAPE", escape_type=escape_type)
    return (
        dfpackets
        .with_columns(tdecay_d=pl.col("tdecay") / day_to_s)
        .filter(is_in_range("tdecay_d" if use_pellet_decay_time else "t_arrive_d", timemindays, timemaxdays))
        .group_by("pellet_nucindex")
        .agg(pl.sum("e_rf").alias("e_rf_sum"))
        .top_k(by="e_rf_sum", k=count)
        .sort("e_rf_sum", descending=True)
        .join(dfnuclides, on="pellet_nucindex", how="left", maintain_order="left")
        .select(["e_rf_sum", "nucname", "pellet_nucindex"])
        .collect()
    )


@on_model_host
def generate_band_lightcurve_data(
    modelpath: Path,
    filternames: Sequence[str],
    *,
    dirbin: int = -1,
    vpkt_observers: bool = False,
    timemin: float | None = None,
    timemax: float | None = None,
    average_over_phi: bool = False,
    average_over_theta: bool = False,
) -> dict[str, list[tuple[float, float]]]:
    """Integrate the spectra to get the band magnitudes against time.

    The method comes from https://github.com/cinserra/S3/blob/master/src/s3/SMS.py. With vpkt_observers, a direction
    bin names a virtual packet observer of vpkt.txt. The name "bol" gives the bolometric magnitude.
    """
    # scan_spectrum_at_time reads the angle average of bin -1 from spec.out, thus its times come from there too.
    # A model with virtual packets can have no specpol.out
    isvpktobserver = vpkt_observers and dirbin >= 0 and Path(modelpath, "vpkt.txt").is_file()
    if isvpktobserver:
        print("Found vpkt.txt, using virtual packets")
        vspecdata = scan_vspecpol_data(vspecindex=dirbin, modelpath=modelpath)["I"]
        timearray = vspecdata.collect_schema().names()[1:]
    else:
        specfilename = (
            firstexisting_or_none(["specpol_res.out", "spec_res.out"], folder=modelpath, tryzipped=True)
            if dirbin >= 0
            else None
        )
        if specfilename is None:
            if dirbin >= 0:
                print_warning("No direction-resolved spectra available. Using angle-averaged spectra.")
                dirbin = -1
            specfilename = firstexisting(["spec.out", "specpol.out"], folder=modelpath, tryzipped=True)

        with zopen(specfilename) as fspec:
            # pol and res files repeat the time columns for the Stokes Q and U blocks, so keep the first of each
            timearray = list(dict.fromkeys(fspec.readline().split()[1:]))

    selectedtimes = [
        (timestep, time)
        for timestep, time in enumerate(float(time) for time in timearray)
        if (timemin is None or timemin <= time) and (timemax is None or timemax >= time)
    ]
    if isvpktobserver:
        # a bin of the virtual packets outside the window of vpkt.txt has no flux. A bin across an edge has too low a
        # flux. select_timesteps_inside_vpkt_window applies the same test to the timesteps of the packet files.
        vpkt_config = get_vpkt_config(Path(modelpath))
        insidebins = set(get_vspecpol_bins_inside_vpkt_window([float(time) for time in timearray], vpkt_config))
        insidetimes = [(timestep, time) for timestep, time in selectedtimes if timestep in insidebins]
        # a time range with no bin centre gives empty bands, as for the other spectra, thus the caller gives a warning
        if selectedtimes and not insidetimes:
            msg = (
                f"No selected time bin of the virtual packets lies fully inside the time window"
                f" {vpkt_config['initial_time']} to {vpkt_config['final_time']} days of vpkt.txt"
            )
            raise ValueError(msg)
        if len(insidetimes) < len(selectedtimes):
            print_warning(
                f"The light curve of the virtual packets leaves out {len(selectedtimes) - len(insidetimes)} time bins."
                f" These bins are not fully inside the time window {vpkt_config['initial_time']} to"
                f" {vpkt_config['final_time']} days of vpkt.txt"
            )
        selectedtimes = insidetimes

    # one collect_all call evaluates the spectra of all the times together, and every band reads them
    spectra = pl.collect_all([
        scan_spectrum_at_time(
            Path(modelpath),
            timestep=timestep,
            time=time,
            dirbin=dirbin,
            vpkt_observers=vpkt_observers,
            average_over_phi=average_over_phi,
            average_over_theta=average_over_theta,
        )
        for timestep, time in selectedtimes
    ])
    times_spectra = list(zip((time for _, time in selectedtimes), spectra, strict=True))

    filterdir = Path(get_path("artistools_dir"), "data/filters/")
    filters_dict: dict[str, list[tuple[float, float]]] = {}

    # the virtual packet spectra cover the wavelength range of vpkt.txt, which can be much less than the range of
    # spec.out. A band outside that range has no flux, thus the magnitude is too faint
    spectrumwavelengths = times_spectra[0][1]["lambda_angstroms"].to_numpy() if times_spectra else None
    spectrumrange = (
        (float(spectrumwavelengths.min()), float(spectrumwavelengths.max()))
        if spectrumwavelengths is not None and spectrumwavelengths.size
        else None
    )
    for filter_name in filternames:
        if filter_name == "bol":
            if isvpktobserver and spectrumrange is not None:
                print_warning(
                    f"The bol band of a virtual packet observer integrates only the range of its spectrum,"
                    f" {spectrumrange[0]:.0f} to {spectrumrange[1]:.0f} Å"
                )
            bol_magnitudes = (
                (time, float(lum_lsun_to_mag(np.asarray(spectrum_to_bolometric_lum(spectrum) / Lsun_to_erg_per_s))))
                for time, spectrum in times_spectra
            )
            # a time with no flux keeps a NaN magnitude, thus a reader knows that the band has no value there
            filters_dict["bol"] = [
                (time, magnitude if math.isfinite(magnitude) else math.nan) for time, magnitude in bol_magnitudes
            ]
            continue

        bandpoints = filters_dict.setdefault(filter_name, [])
        zeropointenergyflux, _, wavefilter, transmission, wavefilter_min, wavefilter_max = get_filter_data(
            filterdir, filter_name
        )
        transmittedwavelengths = wavefilter[transmission > 0.0]
        if spectrumrange is not None and (
            transmittedwavelengths.min() < spectrumrange[0] or transmittedwavelengths.max() > spectrumrange[1]
        ):
            print_warning(
                f"The spectrum covers {spectrumrange[0]:.0f} to {spectrumrange[1]:.0f} Å, and the {filter_name} filter"
                f" transmits from {transmittedwavelengths.min():.0f} to {transmittedwavelengths.max():.0f} Å. The"
                " magnitude has no flux from the part of the filter outside the spectrum"
            )

        for time, spectrum in times_spectra:
            wavelength_from_spectrum, flux = bracket_spectrum_to_band(spectrum, wavefilter_min, wavefilter_max)

            # the samples of a filter can have uneven steps, thus no one grid is the finer one at each wavelength. The
            # union of the two grids holds each spectrum bin and each filter sample. The grid ends where the spectrum or
            # the filter ends. After that end, the zero at the next filter sample adds a false triangle of flux
            integration_grid = np.union1d(wavefilter, wavelength_from_spectrum)
            integration_grid = integration_grid[
                (integration_grid >= max(wavefilter_min, wavelength_from_spectrum.min()))
                & (integration_grid <= min(wavefilter_max, wavelength_from_spectrum.max()))
            ]
            integrand = np.interp(integration_grid, wavelength_from_spectrum, flux) * np.interp(
                integration_grid, wavefilter, transmission
            )

            weighted_flux_obs = float(abs(np.trapezoid(integrand, integration_grid)))
            if weighted_flux_obs <= 0.0:
                # no flux in the band gives no magnitude. A zero magnitude would show an extremely bright source
                print(f"  No {filter_name} band flux at {time:.2f} d. The band has no magnitude at this time.")
                bandpoints.append((time, math.nan))
                continue

            # the spectrum is at 1 Mpc, and 25 = 5 log10(1 Mpc / 10 pc) gives the absolute magnitude at 10 pc
            phot_filtobs_mag = -2.5 * math.log10(weighted_flux_obs / zeropointenergyflux) - 25
            bandpoints.append((time, phot_filtobs_mag))

    return filters_dict


def print_band_integration_method(filternames: Iterable[str]) -> None:
    """Print the method of the magnitude of each band.

    A command calls this function one time. generate_band_lightcurve_data runs one time for each direction bin.
    """
    filterdir = Path(get_path("artistools_dir"), "data/filters/")
    for filter_name in filternames:
        if filter_name == "bol":
            continue
        _, _, _, _, wavefilter_min, wavefilter_max = get_filter_data(filterdir, filter_name)
        print_detail(
            f"{filter_name} band: the trapezoid rule integrates f_lambda times the transmission from"
            f" {wavefilter_min:.0f} to {wavefilter_max:.0f} Å, inside the range of the spectrum. The integration grid"
            " holds each spectrum bin and each filter sample. The zero point comes from"
            f" data/filters/{filter_name}.txt. The absolute magnitude is M = m(1 Mpc) - 25"
        )


def spectrum_to_bolometric_lum(dfspectrum: pl.DataFrame) -> float:
    """Return the bolometric luminosity in erg/s of a spectrum, given as f_lambda at a distance of 1 Mpc."""
    return float(
        np.trapezoid(dfspectrum["f_lambda"], dfspectrum["lambda_angstroms"]) * 4 * np.pi * np.power(megaparsec_to_cm, 2)
    )


def get_bolometric_luminosities(
    modelpath: Path, timesteps: Sequence[int], dirbins: Sequence[int] = (-1,)
) -> dict[int, list[float]]:
    """Return the bolometric luminosity in erg/s of each direction bin at each given timestep.

    The luminosity comes from an integral of the emergent spectrum at a distance of 1 Mpc. One
    scan_spectra call builds the queries of every timestep, and one collect_all call then evaluates
    the timesteps of one direction bin. Thus the frames of every bin do not stay in memory together.
    """
    lazyspectra = [
        scan_spectra(modelpath=modelpath, timestepmin=timestep, timestepmax=timestep, directionbins=dirbins)
        for timestep in timesteps
    ]

    return {
        dirbin: [
            spectrum_to_bolometric_lum(spectrum)
            for spectrum in pl.collect_all([spectra_timestep[dirbin] for spectra_timestep in lazyspectra])
        ]
        for dirbin in dirbins
    }


@lru_cache(maxsize=32)
def get_filter_data(
    filterdir: Path | str, filter_name: str
) -> tuple[float, float, npt.NDArray[np.floating], npt.NDArray[np.floating], float, float]:
    """Return the zero point, the reference wavelength, the transmission curve, and its wavelength range of a filter.

    The files in data/filters come from https://github.com/cinserra/S3/tree/master/src/s3/metadata. The first line
    holds the zero point in energy flux (erg/cm^2/s). The third line holds the reference wavelength in Angstroms.
    The lines after the fourth hold the wavelength and the transmission.
    """
    with Path(filterdir, f"{filter_name}.txt").open("r", encoding="utf-8") as filter_metadata:
        line_in_filter_metadata = filter_metadata.readlines()

    zeropointenergyflux = float(line_in_filter_metadata[0])
    lambda0 = float(line_in_filter_metadata[2])
    wavefilter, transmission = np.array([row.split()[:2] for row in line_in_filter_metadata[4:]], dtype=float).T

    # the files under data/filters/NOT are not in ascending wavelength order, and callers both
    # interpolate on this grid and integrate over it with np.trapezoid, so sort it here
    sortidx = np.argsort(wavefilter)
    arr_wavefilter = wavefilter[sortidx]
    arr_transmission = transmission[sortidx]

    # the cache shares one instance with every caller, thus a write must not reach it
    arr_wavefilter.setflags(write=False)
    arr_transmission.setflags(write=False)

    return (
        zeropointenergyflux,
        lambda0,
        arr_wavefilter,
        arr_transmission,
        float(arr_wavefilter[0]),
        float(arr_wavefilter[-1]),
    )


def bracket_spectrum_to_band(
    spectrum: pl.DataFrame, wavefilter_min: float, wavefilter_max: float
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Return the wavelengths and the fluxes of the spectrum rows that bracket a filter wavelength range."""
    spectrum_bracketed = (
        df_filter_minmax_bracketed(spectrum, "lambda_angstroms", wavefilter_min, wavefilter_max)
        .select("lambda_angstroms", "f_lambda")
        .collect()
    )
    return spectrum_bracketed["lambda_angstroms"].to_numpy(), spectrum_bracketed["f_lambda"].to_numpy()


def get_band_lightcurve(
    band_lightcurve_data: Mapping[str, Sequence[tuple[float, float]]],
    band_name: str,
    *,
    timemin: float | None = None,
    timemax: float | None = None,
) -> tuple[Sequence[float], npt.NDArray[np.floating]]:
    """Return the times and magnitudes of one band's light curve, restricted to the range timemin to timemax.

    A time with no flux in the band has no magnitude, thus it gives no point. get_band_gap_times gives these times. A
    band with no flux at each time of the range gives no point and a warning.
    """
    inrange = [
        (time, brightness)
        for time, brightness in band_lightcurve_data[band_name]
        if (timemin is None or timemin <= time) and (timemax is None or timemax >= time)
    ]
    if not inrange:
        msg = f"The {band_name} band has no light curve points between timemin {timemin} and timemax {timemax}"
        raise ValueError(msg)

    selected = [(time, brightness) for time, brightness in inrange if math.isfinite(brightness)]
    if not selected:
        print_warning(f"The {band_name} band has no flux at each selected time, thus it has no light curve")
        return [], np.array([])

    times, brightness_in_mag = zip(*selected, strict=True)

    return times, np.array(brightness_in_mag)


def get_band_gap_times(
    band_lightcurve_data: Mapping[str, Sequence[tuple[float, float]]], band_name: str
) -> list[float]:
    """Return the times at which a band has no flux and no magnitude, e.g. for a test of an interpolation."""
    return [time for time, brightness in band_lightcurve_data[band_name] if not math.isfinite(brightness)]


def get_colour_delta_mag(
    band_lightcurve_data: Mapping[str, Iterable[tuple[float, float]]], filter_names: Sequence[str]
) -> tuple[list[float], list[float]]:
    """Return the times and magnitude differences of two bands, using only the times sampled by both bands."""
    # make magnitude dictionaries where time is the key
    time_dict_1 = {time: mag for time, mag in band_lightcurve_data[filter_names[0]] if math.isfinite(mag)}
    time_dict_2 = {time: mag for time, mag in band_lightcurve_data[filter_names[1]] if math.isfinite(mag)}

    # a band with no flux at some time contributes no point there, so the two bands can be sampled at different
    # times. Only times present in both bands have a colour
    plot_times = sorted(time_dict_1.keys() & time_dict_2.keys())
    colour_delta_mag = [time_dict_1[time] - time_dict_2[time] for time in plot_times]

    return plot_times, colour_delta_mag


def read_hesma_lightcurve_file(hesma_modelpath: Path | str) -> pl.DataFrame:
    """Read a HESMA model light curve, taking the column names from a leading comment line if there is one."""
    return read_wsv(hesma_modelpath, comment_prefix="#", header_from_comment=True)


def read_hesma_lightcurve(hesmamodel: str) -> pl.DataFrame:
    """Return the HESMA model light curve of a path or of a file name in the data/hesma folder."""
    return read_hesma_lightcurve_file(require_reference_data_file(hesmamodel, "data/hesma", "HESMA model light curve"))


def luminosity_distance(H0: float, Om0: float, z: float) -> float:
    """Return the luminosity distance in Mpc to redshift z > 0 for a flat LambdaCDM cosmology with no radiation.

    H0 is the Hubble constant in km/s/Mpc, and 0 < Om0 < 1 is the matter density parameter at the present time. The
    function calculates this integral with a 32-point Gauss-Legendre rule:

        D_L = (1 + z) (c / H0) int_0^z dz' / sqrt(Om0 (1 + z')^3 + 1 - Om0).
    """
    nodes, weights = np.polynomial.legendre.leggauss(32)
    halfwidth = 0.5 * z
    zvals = halfwidth * (nodes + 1.0)
    comovingintegral = halfwidth * float(weights @ (1.0 / np.sqrt(Om0 * (1.0 + zvals) ** 3 + (1.0 - Om0))))
    dist_hubble_mpc = (C_cm_per_s / km_to_cm) / H0  # c in km/s over H0 in km/s/Mpc
    return (1.0 + z) * dist_hubble_mpc * comovingintegral


def read_reflightcurve_band_table(data_path: Path, lines: list[str], *, header_from_comment: bool) -> pl.DataFrame:
    """Return the table of a band reference light curve file, which separates its columns with commas or with spaces.

    With header_from_comment, a comment line at the start gives the names of the columns, see get_comment_column_names.
    """
    # a reference light curve file can put a comment after a value, thus cut each line at the first "#". An empty line
    # after the header gives a row of nulls, thus leave it out
    csvlines = [text for line in lines if (text := line.split("#", 1)[0].rstrip())]
    if header_from_comment and (names := get_comment_column_names(data_path, "#", separator=",")) is not None:
        csvlines.insert(0, ",".join(names))
    # the name of a band can be a number, e.g. 400, and the filter of a band compares text
    bandschema = {"band": pl.String}
    lightcurve_data = pl.read_csv("\n".join(csvlines).encode(), schema_overrides=bandschema)
    if lightcurve_data.width == 1:
        lightcurve_data = read_wsv(
            data_path, comment_prefix="#", header_from_comment=header_from_comment, schema_overrides=bandschema
        )
    return lightcurve_data


def read_reflightcurve_band_data(lightcurvefilename: Path | str) -> tuple[pl.DataFrame, dict[str, t.Any]]:
    """Return an observed band light curve from a reference data file, along with its metadata.

    The package holds the metadata of each known reference light curve, but not the data of it. Thus the
    working folder gives the data file, and the package folder gives the metadata that has no file beside
    the data. The column "time" of the result is in rest-frame days. The time of the file minus timecorrection is
    in the observer frame, thus the function divides it by 1 + z. A file with times in the rest frame gives
    time_is_rest_frame: true in the metadata.
    """
    data_path = find_reference_data_file(lightcurvefilename, "data/lightcurves")
    if data_path is None:
        msg = f"Could not find the reference light curve {lightcurvefilename}"
        raise FileNotFoundError(msg)

    # a copy, because get_file_metadata is cached and this function adds a derived distance below. The metadata
    # comes from the folder of the data, or else from the bundled folder
    metadatasource = data_path
    metadata = dict(get_file_metadata(metadatasource))
    if not metadata:
        metadatasource = Path(get_path("artistools_dir"), "data/lightcurves", data_path.name)
        metadata = dict(get_file_metadata(metadatasource))

    # the time column below needs the timecorrection value
    if "timecorrection" not in metadata:
        msg = f"The reference light curve {data_path} has no timecorrection value"
        raise add_help_note(
            ValueError(msg),
            f"Write {get_metadata_path(data_path).name} in the folder of the data, with a timecorrection value and a"
            " label",
        )
    # a file with no label takes the name that the command gives, as the bolometric curves and the spectra do
    metadata["label"] = get_metadata_label(metadata, lightcurvefilename)

    with zopen(data_path, encoding="utf-8") as datafile:
        lines = datafile.read().splitlines()
    lightcurve_data = read_reflightcurve_band_table(data_path, lines, header_from_comment=False)
    if "magnitude" not in lightcurve_data.columns:
        # the header line can start with "#", as in a bolometric reference light curve
        lightcurve_data = read_reflightcurve_band_table(data_path, lines, header_from_comment=True)
    if not {"time", "magnitude", "band"}.issubset(lightcurve_data.columns):
        msg = (
            f"{data_path} gives the columns {lightcurve_data.columns}, and a band light curve needs time, magnitude,"
            " and band"
        )
        raise ValueError(msg)

    # m - M = 5log(d) - 5  Get absolute magnitude. A distance modulus from the metadata is a measured value,
    # thus the distance from the redshift applies only when the metadata gives neither
    if "dist_mpc" not in metadata and "dist_modulus" not in metadata and "z" in metadata:
        # the command reports the ValueError of an incorrect z as an error message, with no traceback
        metafile = get_metadata_path(metadatasource)
        # a negative z gives a negative luminosity distance
        z = parse_metadata_redshift(metadata["z"], metafile, minimum=0.0, allowminimum=True)
        if z == 0.0:
            # z: 0 marks the rest frame, as for a reference spectrum, thus there is no distance
            print_warning(
                f"{metafile} gives z = 0 and no dist_mpc or dist_modulus, thus the magnitudes of {metadata['label']}"
                " have no distance correction"
            )
        else:
            metadata["dist_mpc"] = luminosity_distance(H0=H0_km_per_s_per_mpc, Om0=omega_matter, z=z)
            print(
                f"Luminosity distance from redshift z = {z}: {metadata['dist_mpc']:.4g} Mpc for {metadata['label']},"
                f" with a flat cosmology of H0 = {H0_km_per_s_per_mpc} km/s/Mpc and Om0 = {omega_matter} (round"
                " values that many papers use, from no single measurement)"
            )

    magnitude = pl.col("magnitude").cast(pl.Float64)
    if "dist_mpc" in metadata:
        magnitude = magnitude - 5 * np.log10(metadata["dist_mpc"] * 10**6) + 5
    elif "dist_modulus" in metadata:
        magnitude -= metadata["dist_modulus"]

    restframetime = pl.col("time") - metadata["timecorrection"]
    if "z" in metadata and not metadata.get("time_is_rest_frame", False):
        # the distance above accepts only z >= 0, and a time dilation accepts a blueshift
        z = parse_metadata_redshift(metadata["z"], get_metadata_path(metadatasource), minimum=-1.0, allowminimum=False)
        restframetime /= 1.0 + z
        print(
            f"Rest-frame time of {metadata['label']}: (time - {metadata['timecorrection']}) / (1 + z), with z = {z}"
            " from the metadata. Give time_is_rest_frame: true in the metadata of a file with times in the rest frame"
        )

    lightcurve_data = lightcurve_data.with_columns(magnitude, restframetime)

    return lightcurve_data, metadata


def find_bol_reflightcurve_file(lightcurvefilename: str | Path) -> Path | None:
    """Return the path of a file with a reference light curve, or None if no such file exists.

    The file is either at the given path, or in the bundled data/lightcurves/bollightcurves folder.
    A compressed file with the same name is also accepted.
    """
    return find_reference_data_file(lightcurvefilename, "data/lightcurves/bollightcurves")


def get_lightcurve_filename(*, directionresolved: bool, gamma: bool) -> str:
    """Return the name of the ARTIS light curve file of the direction bins and the escape type.

    One owner of the file name, so that every command reads the same file for the same request and
    reports the same message when it is absent.
    """
    if directionresolved and gamma:
        msg = (
            "ARTIS writes no direction-resolved gamma-ray light curve file."
            " Give --frompackets to make one from the packets"
        )
        raise FileNotFoundError(msg)

    if directionresolved:
        return "light_curve_res.out"

    return "gamma_light_curve.out" if gamma else "light_curve.out"


def find_lightcurve_file(modelpath: Path | str, *, directionresolved: bool = False, gamma: bool = False) -> Path:
    """Return the path of the ARTIS light curve output file, accepting a compressed file."""
    return firstexisting(
        get_lightcurve_filename(directionresolved=directionresolved, gamma=gamma), folder=modelpath, tryzipped=True
    )


def check_named_lightcurve_file(lcfilename: str, *, directionresolved: bool, gamma: bool) -> None:
    """Raise ValueError if the direction bins and the escape type select a different file from the named file.

    The reader opens the named file, and the options give the type of the light curve. Thus a different file gives a
    curve with an incorrect label, e.g. the UVOIR light curve with the gamma-ray label. The check ignores a compression
    extension, e.g. .zst.
    """
    selectedfilename = get_lightcurve_filename(directionresolved=directionresolved, gamma=gamma)
    namedfilename = without_compressed_extension(Path(lcfilename)).name
    if namedfilename == selectedfilename:
        return

    # the direction bins and the escape type of each light curve file of ARTIS
    filekinds = {
        get_lightcurve_filename(directionresolved=isresolved, gamma=isgamma): (isresolved, isgamma)
        for isresolved, isgamma in ((False, False), (False, True), (True, False))
    }
    if namedfilename in filekinds:
        namedisresolved, namedisgamma = filekinds[namedfilename]
        flagchanges = [
            f"{'' if isneeded else 'no '}{flag}"
            for flag, isneeded, isgiven in (
                ("--gamma", namedisgamma, gamma),
                ("--plotviewingangle", namedisresolved, directionresolved),
            )
            if isneeded != isgiven
        ]
        helptext = f"Give {' and give '.join(flagchanges)} with {namedfilename}, or give the model folder"
    else:
        helptext = f"Give the model folder, or name one of these files: {', '.join(filekinds)}"

    msg = f"The model path names {lcfilename}, and the options select {selectedfilename}"
    raise add_help_note(ValueError(msg), helptext)


def get_named_file_with_packets_error(lcfilename: str, packetsflag: str = "--frompackets") -> ValueError:
    """Return the error for a model path that names a light curve file when packetsflag reads the packets files.

    The packets files of the model folder give the light curve, thus the command reads no named file. --topnucs also
    reads the packets files, and it sets --frompackets. Thus the help text names the two flags.
    """
    msg = f"The model path names {lcfilename}, and {packetsflag} reads the packets files"
    return add_help_note(ValueError(msg), "Give the model folder, or remove --frompackets and --topnucs")


def path_is_reference_lightcurve(filepath: str | Path) -> bool:
    """Return whether the path is a bolometric reference light curve file and not an ARTIS model."""
    return path_is_reference_data(filepath, "data/lightcurves/bollightcurves")


def read_bol_reflightcurve_data(lightcurvefilename: str | Path) -> tuple[pl.DataFrame, dict[str, t.Any]]:
    """Return an observed bolometric light curve and its metadata, from a given path or the bundled reference data."""
    data_path = find_bol_reflightcurve_file(lightcurvefilename)
    if data_path is None:
        msg = f"Reference light curve file not found: {lightcurvefilename}"
        raise FileNotFoundError(msg)

    metadata = get_file_metadata(data_path)

    # the column names come from a leading comment line if there is one
    dflightcurve = read_wsv(data_path, has_header=False, comment_prefix="#", header_from_comment=True)
    # a band table with a "#" header has numbers in the first two columns. A comment can also give the name "band", and
    # the name of a band can be a number, e.g. 400
    isbandtable = {"magnitude", "band"}.issubset(dflightcurve.columns) or dflightcurve.schema.get("band") == pl.String
    if isbandtable or [dtype.is_numeric() for dtype in dflightcurve.dtypes[:2]] != [True, True]:
        msg = (
            f"{data_path} is not a bolometric light curve. The first two columns must be the time in days and the"
            " luminosity in erg/s, with a space between them. A header line must start with #"
        )
        raise add_help_note(ValueError(msg), "For a table of band magnitudes, give --band and --reflightcurves")

    if colrenames := {
        k: v
        for k, v in {dflightcurve.columns[0]: "time_days", dflightcurve.columns[1]: "luminosity_erg/s"}.items()
        if k != v
    }:
        print(f"{data_path}: renaming columns {colrenames}")
        dflightcurve = dflightcurve.rename(colrenames)

    return dflightcurve, metadata


def get_phillips_relation_data() -> tuple[pl.DataFrame, str]:
    """Return the observed dm15(B) against peak MB data of Hicken et al. (2009), and its plot label.

    The package holds no copy of the data, thus the working folder or the data folder gives the file.
    """
    datafilepath = require_reference_data_file(
        "CfA3_Phillips.dat", "data/lightcurves/SNsample", "Phillips relation data of Hicken et al. (2009)"
    )
    sn_data = read_wsv(datafilepath, comment_prefix="#").with_columns(
        pl.col("dm15(B)").cast(pl.Float64), pl.col("MB").cast(pl.Float64)
    )
    print(sn_data)

    return sn_data, "Observed (Hicken et al. 2009)"


def read_artis_lightcurve(
    modelpath: Path,
    dirbins: Sequence[int],
    *,
    lcfilename: str | None,
    escape_type: str,
    frompackets: bool,
    maxpacketfiles: int | None,
    average_over_phi: bool,
    average_over_theta: bool,
    vpkt_observers: bool,
    pellet_nucname: str | None,
    use_pellet_decay_time: bool,
    timemin: float | None,
    timemax: float | None,
) -> dict[int, pl.DataFrame] | None:
    """Return the light curve of each direction bin between timemin and timemax, or None if the file does not exist.

    Each frame keeps the nearest timestep beyond each end of the time range. With frompackets, the function reads the
    packets files, and an lcfilename that is not None raises ValueError. Otherwise it reads lcfilename, or
    light_curve.out for bin -1 and light_curve_res.out for the other bins. lcfilename must be the file of the direction
    bins and the escape type. Only the packets give the nuclide and the decay time of a pellet.
    """
    # bin -1 is the angle average, which only light_curve.out holds
    directionresolved = list(dirbins) != [-1]

    if frompackets:
        if lcfilename is not None:
            raise get_named_file_with_packets_error(lcfilename)
        lcdataframes = scan_lightcurve_from_packets(
            modelpath,
            escape_type=escape_type,
            maxpacketfiles=maxpacketfiles,
            directionbins=dirbins,
            average_over_phi=average_over_phi,
            average_over_theta=average_over_theta,
            directionbins_are_vpkt_observers=vpkt_observers,
            pellet_nucname=pellet_nucname,
            use_pellet_decay_time=use_pellet_decay_time,
            timedaysmin=timemin,
            timedaysmax=timemax,
        )
    else:
        if pellet_nucname is not None or use_pellet_decay_time:
            msg = "Only the packets give the nuclide and the decay time of a pellet, thus give frompackets=True"
            raise ValueError(msg)
        if vpkt_observers:
            msg = "--plotvspecpol names virtual packet observers, which light_curve_res.out does not hold"
            raise add_help_note(
                ValueError(msg), "Give --frompackets to make the light curve of each virtual observer from the packets."
            )
        isgamma = escape_type == "TYPE_GAMMA"
        try:
            if lcfilename is None:
                lcpath = find_lightcurve_file(modelpath, directionresolved=directionresolved, gamma=isgamma)
            else:
                check_named_lightcurve_file(lcfilename, directionresolved=directionresolved, gamma=isgamma)
                lcpath = firstexisting(lcfilename, folder=modelpath, tryzipped=True)
        except FileNotFoundError as exc:
            print_warning(f"Skipping {modelpath}: {exc}")
            return None

        try:
            lcdataframes = scan_lightcurve(
                lcpath,
                directionresolved=directionresolved,
                average_over_phi=average_over_phi,
                average_over_theta=average_over_theta,
            )
        except ValueError as exc:
            # the name of the file agrees with the options here, thus the error comes from the content of the file
            add_help_note(exc, "Give a light curve file that ARTIS wrote in full")
            raise
        if directionresolved:
            warn_direction_bin_noise(
                lcpath.name, average_over_phi=average_over_phi, average_over_theta=average_over_theta
            )
        # light_curve_res.out holds the bins 0 to 99, thus the angle average of bin -1 comes from light_curve.out
        if -1 in dirbins and -1 not in lcdataframes:
            angleaveragepath = find_lightcurve_file(modelpath, directionresolved=False, gamma=isgamma)
            lcdataframes[-1] = scan_lightcurve(angleaveragepath)[-1]

    return dict(
        zip(
            dirbins,
            pl.collect_all(
                df_filter_minmax_bracketed(lcdataframes[dirbin], colname="time_days", minval=timemin, maxval=timemax)
                for dirbin in dirbins
            ),
            strict=True,
        )
    )


def get_valid_range_days(modelpath: Path) -> tuple[float | None, float | None]:
    """Print the valid range of the arrival times of a model, and return it in days.

    A start and an end of None show that no time is valid, see get_escaped_arrivalrange. If input.txt or model.txt
    is missing, the function returns -inf and inf, thus the range holds each time.
    """
    try:
        nts_last, validrange_start_days, validrange_end_days = get_escaped_arrivalrange(modelpath)
    except FileNotFoundError:
        print(" Range of validity: not available, because input.txt or model.txt is missing")
        return -math.inf, math.inf

    if validrange_start_days is not None and validrange_end_days is not None:
        str_valid_range = f"{validrange_start_days:.2f} to {validrange_end_days:.2f} days"
    else:
        str_valid_range = f"{validrange_start_days} to {validrange_end_days} days"
    print_detail(f"Range of validity (last timestep {nts_last}): {str_valid_range}")
    return validrange_start_days, validrange_end_days


def is_in_valid_range(validrange_start_days: float | None, validrange_end_days: float | None) -> pl.Expr:
    """Return the expression that is true for a time_days value in the valid range of the arrival times.

    The range includes its two ends. A range of None holds no time.
    """
    if validrange_start_days is None or validrange_end_days is None:
        return pl.lit(value=False)
    return pl.col("time_days").is_between(validrange_start_days, validrange_end_days)


def split_at_valid_range(
    lcdata: pl.DataFrame, validrange_start_days: float | None, validrange_end_days: float | None
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Return the rows of a light curve before, inside, and after the valid range of the arrival times.

    The part before and the part after each also hold the nearest row of the valid range, thus their lines join the
    line of the valid range. A range of None, or a range that holds no row, gives all the rows to the part before.
    """
    emptylcdata = pl.DataFrame(schema=lcdata.schema)
    lcdata_valid = lcdata.filter(is_in_valid_range(validrange_start_days, validrange_end_days))
    if lcdata_valid.is_empty():
        return lcdata, emptylcdata, emptylcdata

    return (
        lcdata.filter(pl.col("time_days") <= lcdata_valid["time_days"].min()),
        lcdata_valid,
        lcdata.filter(pl.col("time_days") >= lcdata_valid["time_days"].max()),
    )


# the names before the readers took the prefix scan_ or read_. Each alias keeps the old signature, thus a script
# of a user still runs, and it gives a DeprecationWarning that names the new function
@warnings.deprecated("get_from_packets is deprecated. Use scan_lightcurve_from_packets.")
def get_from_packets(
    modelpath: str | Path,
    escape_type: str = "TYPE_RPKT",
    maxpacketfiles: int | None = None,
    directionbins: Collection[int] | None = None,
    average_over_phi: bool = False,
    average_over_theta: bool = False,
    directionbins_are_vpkt_observers: bool = False,
    pellet_nucname: str | None = None,
    use_pellet_decay_time: bool = False,
    timedaysmin: float | None = None,
    timedaysmax: float | None = None,
) -> dict[int, pl.LazyFrame]:
    """Return the result of scan_lightcurve_from_packets, the new name of this function."""
    return scan_lightcurve_from_packets(
        modelpath,
        escape_type=escape_type,
        maxpacketfiles=maxpacketfiles,
        directionbins=directionbins,
        average_over_phi=average_over_phi,
        average_over_theta=average_over_theta,
        directionbins_are_vpkt_observers=directionbins_are_vpkt_observers,
        pellet_nucname=pellet_nucname,
        use_pellet_decay_time=use_pellet_decay_time,
        timedaysmin=timedaysmin,
        timedaysmax=timedaysmax,
    )
