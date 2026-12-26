"""Plot synthetic emission spectra of individual ions from Kurucz, NIST, or ARTIS transition data."""

import argparse
import dataclasses as dc
import itertools
import re
import typing as t
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
import polars.selectors as cs

from artistools.atomic import add_transition_columns
from artistools.atomic import get_boltzmann_factor_expr
from artistools.atomic import get_elsymbol
from artistools.atomic import get_ionstring
from artistools.atomic import get_levels
from artistools.atomic import get_lte_partfunc
from artistools.atomic import vacuum_to_air_angstroms
from artistools.constants import angstroms_per_micron
from artistools.constants import angstroms_per_nm
from artistools.constants import C_cm_per_s
from artistools.constants import hc_in_ev_angstrom
from artistools.constants import hc_in_ev_cm
from artistools.constants import km_to_cm
from artistools.constants import me_c_over_8pi2_e2_s_per_angstrom2
from artistools.estimators import read_estimators
from artistools.inputmodel import add_derived_cols_to_modeldata
from artistools.inputmodel import scan_modeldata
from artistools.lines import addarg_excitationtemperature
from artistools.lines import get_excitation_temperature_column
from artistools.lines import get_opacity_atomic_data
from artistools.lines.linecontributions import get_ion_populations
from artistools.lines.linecontributions import get_num_lte_timesteps
from artistools.lines.linecontributions import NLTEPOPS_SCHEMA
from artistools.lines.linecontributions import warn_about_autoionising_levels
from artistools.misc import addarg_axislimits
from artistools.misc import addarg_darkmode
from artistools.misc import addarg_data_output
from artistools.misc import addarg_figscale
from artistools.misc import addarg_legend
from artistools.misc import addarg_modelgridindex
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_notitle
from artistools.misc import addarg_output
from artistools.misc import addarg_show
from artistools.misc import addarg_timedays
from artistools.misc import addarg_timestep
from artistools.misc import exit_with_error
from artistools.misc import format_frame_path
from artistools.misc import get_model_name
from artistools.misc import get_selected_timestep
from artistools.misc import get_single_modelgridindex
from artistools.misc import get_timestep_time
from artistools.misc import output_data
from artistools.misc import parse_cli_args
from artistools.misc import print_detail
from artistools.misc import print_heading
from artistools.misc import print_warning
from artistools.misc import require_reference_data_file
from artistools.misc import resolve_outputfile
from artistools.misc import zopen
from artistools.nltepops import read_nltepops
from artistools.plottools import make_frame_figure
from artistools.plottools import save_figure
from artistools.plottools import set_legend
from artistools.plottools import set_plot_title

if t.TYPE_CHECKING:
    from collections.abc import Iterable

defaultoutputfile = "plottransitions_cell{cell:05d}_ts{timestep:03d}_{timedays:.2f}d.pdf"


ASSUMED_A_PER_S_OF_NIST_LINE = 1e8

# this limits the size of a vector file. A line that is narrower than the spacing can then be absent
MAX_PLOT_POINTS: t.Final = 100_000


def get_kurucz_transitions(
    ionlist: Sequence[tuple[int, int]] | None = None,
) -> tuple[pl.DataFrame, list[tuple[int, int]]]:
    """Return the transitions of the named ions, and the ions of the request that the file holds.

    The Kurucz line list gfall.dat gives the transitions. An ionlist of None keeps every ion of the
    file. The file is either in the working folder or in the data folder of the package.
    """

    class KuruczTransitionTuple(t.NamedTuple):
        Z: int
        ion_stage: int
        lambda_angstroms: float
        A: float
        lower_energy_ev: float
        upper_energy_ev: float
        lower_statweight: float
        upper_statweight: float

    translist = []
    skippedcount = 0
    ionsfound: list[tuple[int, int]] = []
    wantedions = None if ionlist is None else set(ionlist)
    with zopen(require_reference_data_file("gfall.dat", "data", "Kurucz line list"), encoding="utf-8") as fgfall:
        for line in fgfall:
            if not line.strip():
                continue
            # gfall.dat is fixed-width, and a field can be blank or join the next one. Thus the columns give each value
            try:
                # the element code is F6.2 (columns 18-23), e.g. 26.01 for Fe II
                Z, charge = divmod(round(float(line[18:24]) * 100), 100)
                if wantedions is not None and (Z, charge + 1) not in wantedions:
                    continue
                loggf, energy1_per_cm, j1, energy2_per_cm, j2 = (
                    float(line[start:end]) for start, end in ((11, 18), (24, 36), (36, 42), (52, 64), (64, 70))
                )
            except ValueError:
                skippedcount += 1
                continue
            ion_stage = charge + 1
            if (Z, ion_stage) not in ionsfound:
                ionsfound.append((Z, ion_stage))
            # gfall.dat does not order the two levels by energy, thus the sort finds the lower level.
            # A negative energy marks a predicted level, and its absolute value is the energy
            (lower_energy_ev, lower_statweight), (upper_energy_ev, upper_statweight) = sorted([
                (hc_in_ev_cm * abs(energy1_per_cm), 2 * j1 + 1),
                (hc_in_ev_cm * abs(energy2_per_cm), 2 * j2 + 1),
            ])
            lambda_angstroms = hc_in_ev_angstrom / (upper_energy_ev - lower_energy_ev)
            fij = (10**loggf) / lower_statweight
            A = fij / (me_c_over_8pi2_e2_s_per_angstrom2 * upper_statweight / lower_statweight * lambda_angstroms**2)
            translist.append(
                KuruczTransitionTuple(
                    Z,
                    ion_stage,
                    lambda_angstroms,
                    A,
                    lower_energy_ev,
                    upper_energy_ev,
                    lower_statweight,
                    upper_statweight,
                )
            )

    print_detail(
        "gfall.dat gives air wavelengths above 2000 Å (kurucz.harvard.edu). The command takes the vacuum wavelength"
        " hc / (E_upper - E_lower) from the level energies of each line, as ARTIS does"
    )
    if skippedcount > 0:
        print_warning(
            f"gfall.dat: the command skipped {skippedcount} lines, because the element code, the log(gf), a level"
            " energy, or a J is not a number"
        )

    dftransitions = pl.DataFrame(translist, orient="row", schema=list(KuruczTransitionTuple._fields))
    ionsfound.sort()

    return dftransitions, ionsfound


def get_nist_transitions(filename: Path | str) -> pl.DataFrame:
    """Return the transitions read from a NIST Atomic Spectra Database line list export.

    The file is either in the working folder or in the data folder of the package.
    """

    class NISTTransitionTuple(t.NamedTuple):
        lambda_angstroms: float
        A: float
        lower_energy_ev: float
        upper_energy_ev: float
        lower_statweight: float
        upper_statweight: float

    translist = []
    assumedcount = 0
    wavelengthkinds: set[str] = set()
    wavelengthkind = ""
    angstroms_per_unit = 1.0
    # NIST writes the units Å and micrometre of the heading in Latin-1
    with zopen(
        require_reference_data_file(filename, "data", "NIST line list"), encoding="utf-8", errors="replace"
    ) as fnist:
        for line in fnist:
            row = line.split("|")
            # a list that crosses 2000 Å or 20000 Å has one heading for each part, e.g. "Vac (nm)" and then "Air (nm)"
            if len(row) == 17 and (heading := re.fullmatch(r"(Air|Vac) \((.+)\)", row[0].strip())):
                wavelengthkind, unit = heading.groups()
                if unit == "nm":
                    angstroms_per_unit = angstroms_per_nm
                else:
                    angstroms_per_unit = angstroms_per_micron if unit.endswith("m") else 1.0
            elif len(row) == 17 and "-" in row[5]:
                if row[0].strip():
                    lambda_angstroms = float(row[0]) * angstroms_per_unit
                elif row[1].strip():
                    lambda_angstroms = float(row[1]) * angstroms_per_unit
                else:
                    continue
                wavelengthkinds.add(wavelengthkind)
                if row[3].strip():
                    A = float(row[3])
                else:
                    A = ASSUMED_A_PER_S_OF_NIST_LINE
                    assumedcount += 1
                # NIST marks an interpolated energy with [], a theoretical energy with (), and an uncertain level with ?
                lower_energy_ev, upper_energy_ev = (float(x.strip(" []()?")) for x in row[5].split("-"))
                if wavelengthkind == "Air":
                    lambda_angstroms = hc_in_ev_angstrom / (upper_energy_ev - lower_energy_ev)
                lower_statweight, upper_statweight = (float(x.strip()) for x in row[12].split("-"))
                translist.append(
                    NISTTransitionTuple(
                        lambda_angstroms, A, lower_energy_ev, upper_energy_ev, lower_statweight, upper_statweight
                    )
                )

    if "Air" in wavelengthkinds:
        print_detail(
            f"{filename} gives air wavelengths. The command takes the vacuum wavelength hc / (E_upper - E_lower) from"
            " the level energies of each of these lines, as ARTIS does"
        )
    if "" in wavelengthkinds:
        print_warning(
            f"{filename} has no heading that gives the wavelengths as air or vacuum, e.g. 'Air (nm)'. The command"
            " assumes vacuum wavelengths in Å"
        )
    if assumedcount > 0:
        print_warning(
            f"{filename}: {assumedcount} of {len(translist)} lines have no A value in the NIST list. The command"
            f" assumes A = {ASSUMED_A_PER_S_OF_NIST_LINE:g} per second for these lines"
        )

    return pl.DataFrame(translist, orient="row", schema=list(NISTTransitionTuple._fields))


def get_plot_wavelengths(args: argparse.Namespace) -> npt.NDArray[np.floating]:
    """Return the wavelengths [Å] of the plot, with a spacing that resolves the narrowest line where possible.

    The spacing is at most sigma of a line at xmin, which is the narrowest line. The exception is a plot that needs
    more than MAX_PLOT_POINTS points. The spacing is then larger, and a narrow line can be absent.
    """
    wavelengthrange = args.xmax - args.xmin
    narrowest_sigma = max(args.xmin, 0.0) * args.sigma_v * km_to_cm / C_cm_per_s
    # the window has a full width of 2 * gaussian_window * sigma, and this width must hold a point
    needed_spacing = narrowest_sigma * min(1.0, 2 * args.gaussian_window)
    smallest_spacing = wavelengthrange / MAX_PLOT_POINTS
    if needed_spacing < smallest_spacing:
        print_warning(
            f"The spacing of the plot is {smallest_spacing:.3g} Å, because the plot has a maximum of"
            f" {MAX_PLOT_POINTS} points. A line with a profile that is narrower than this spacing can be absent"
        )

    spacing = min(max(1, int(wavelengthrange / 1000)), max(needed_spacing, smallest_spacing))
    print(f"The spacing of the plot is {spacing:.3g} Å. Sigma of a line at xmin is {narrowest_sigma:.3g} Å")
    return np.arange(args.xmin, args.xmax, step=spacing, dtype=np.float64)


def generate_ion_spectrum(
    transitions: pl.DataFrame,
    xvalues: npt.NDArray[np.floating] | npt.NDArray[np.integer],
    popcolumn: str,
    args: argparse.Namespace,
) -> npt.NDArray[np.floating]:
    """Return the emission spectrum of one ion, summing a Gaussian profile for each line.

    Each line is accumulated over its own window of grid points, so the work stays proportional to the total
    window width rather than to the number of lines times the whole grid.
    """
    npoints = len(xvalues)
    yvalues = np.zeros(npoints)

    lambda_angstroms = transitions["lambda_angstroms"].cast(pl.Float64).to_numpy()
    flux = (transitions["flux_factor"] * transitions[popcolumn]).cast(pl.Float64).to_numpy()

    sigma_angstroms = lambda_angstroms * args.sigma_v * km_to_cm / C_cm_per_s
    halfwidth = args.gaussian_window * sigma_angstroms
    window_left = np.searchsorted(xvalues, lambda_angstroms - halfwidth)
    window_right = np.searchsorted(xvalues, lambda_angstroms + halfwidth, side="right")

    for lineindex in np.flatnonzero(window_right > window_left):
        left = int(window_left[lineindex])
        right = int(window_right[lineindex])
        offsets = xvalues[left:right] - lambda_angstroms[lineindex]
        yvalues[left:right] += (
            flux[lineindex] * np.exp(-0.5 * (offsets / sigma_angstroms[lineindex]) ** 2) / sigma_angstroms[lineindex]
        )

    return yvalues


def make_plot(
    xvalues: npt.NDArray[np.floating] | npt.NDArray[np.integer],
    yvalues: npt.NDArray[np.floating],
    conditions: "PlotConditions",
    ionlist: Sequence[tuple[int, int]],
    outputfilename: str,
    args: argparse.Namespace,
) -> None:
    """Plot one panel for each ion, and save the figure."""
    fig, axesgrid = make_frame_figure(args, rows=len(ionlist), aspect=0.383)
    axes = axesgrid[:, 0]

    if conditions.figure_title:
        print(conditions.figure_title)
    set_plot_title(axes[0], conditions.figure_title, args)

    serieslabels = [
        "NLTE" if temperature == "NOTEMPNLTE" else f"LTE {temperature} = {conditions.vardict[temperature]:.0f} K"
        for temperature in conditions.temperature_list
    ]
    for seriesindex, serieslabel in enumerate(serieslabels):
        for ion_index, axis in enumerate(axes):
            axis.plot(xvalues, yvalues[seriesindex][ion_index], linewidth=1.5, label=serieslabel)

            set_legend(axis, args, loc="upper left", handlelength=1)

    axislabels = [
        f"{get_ionstring(Z, ion_stage, style='spectral')}\n(pop={conditions.ionpopdict[Z, ion_stage]:.1e}/cm³)"
        for (Z, ion_stage) in ionlist
    ]

    for axis, axislabel in zip(axes, axislabels, strict=False):
        axis.annotate(
            axislabel,
            xy=(0.99, 0.96),
            xycoords="axes fraction",
            horizontalalignment="right",
            verticalalignment="top",
            fontsize="small",
        )

    axes[-1].set_xlabel(r"Wavelength ($\AA$)")

    for axis in axes:
        axis.set_xlim(args.xmin, args.xmax)
        axis.set_ylabel(r"$\propto$ F$_\lambda$")

    if getattr(args, "print_data", False) or getattr(args, "write_data", False):
        ionlabels = [get_ionstring(Z, ion_stage, style="spectral") for Z, ion_stage in ionlist]
        output_data(
            args,
            {"": get_ion_spectra_table(xvalues, yvalues, serieslabels, ionlabels, normalised=args.normalised)},
            outputfilename,
        )
    save_figure(fig, outputfilename, args=args)


def get_ion_spectra_table(
    xvalues: npt.NDArray[np.floating] | npt.NDArray[np.integer],
    yvalues: npt.NDArray[np.floating],
    serieslabels: Sequence[str],
    ionlabels: Sequence[str],
    *,
    normalised: bool,
) -> pl.DataFrame:
    """Return the plotted spectra, with one row for each ion, each series, and each wavelength.

    The ion names the panel. yvalues has one spectrum for each series and each ion, in that order. The flux has an
    arbitrary unit, and --normalised divides each spectrum by its peak.
    """
    seriescount, ioncount, pointcount = yvalues.shape
    fluxcolumn = "f_lambda_normalised" if normalised else "f_lambda_arbitrary"
    return pl.DataFrame({
        "ion": np.repeat(ionlabels, seriescount * pointcount),
        "series": np.tile(np.repeat(serieslabels, pointcount), ioncount),
        "lambda_angstroms": np.tile(np.asarray(xvalues, dtype=np.float64), ioncount * seriescount),
        fluxcolumn: yvalues.transpose(1, 0, 2).ravel(),
    })


def add_upper_lte_pop(
    dftransitions: pl.DataFrame, T_exc: float, ionpop: float, ltepartfunc: float, columnname: str
) -> pl.DataFrame:
    """Add a column of upper level populations in LTE at T_exc."""
    scalefactor = ionpop / ltepartfunc

    return dftransitions.with_columns(
        (scalefactor * get_boltzmann_factor_expr(pl.col("upper_statweight"), pl.col("upper_energy_ev"), T_exc)).alias(
            columnname
        )
    )


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_legend(parser)
    addarg_modelpath(parser, positional=True, default=None)

    addarg_figscale(parser)

    addarg_notitle(parser)

    addarg_axislimits(
        parser,
        xmindefault=3500,
        xmaxdefault=8000,
        xminhelp="Plot range: minimum wavelength in Angstroms",
        xmaxhelp="Plot range: maximum wavelength in Angstroms",
        include_y=False,
        wavelength_aliases=True,
    )

    parser.add_argument(
        "-T",
        type=float,
        default=[],
        nargs="*",
        help=(
            "Temperatures in Kelvin of the LTE series. With a model path, each LTE series takes the ion populations"
            " of the cell, beside the NLTE series"
        ),
    )

    parser.add_argument("-sigma_v", type=float, default=5500.0, help="Gaussian width in km/s")

    parser.add_argument(
        "-gaussian_window", type=float, default=3, help="Truncate Gaussian line profiles n sigmas from the centre"
    )

    parser.add_argument("--include-permitted", action="store_true", help="Also consider permitted lines")

    addarg_excitationtemperature(parser)

    addarg_timedays(parser, kind="str")

    addarg_timestep(parser, helptext="Timestep to plot, e.g. 40, or last. Default: last")

    addarg_modelgridindex(parser, default=[0], helptext="Model grid cell to plot, e.g. 12")

    parser.add_argument("--normalised", action="store_true", help="Normalise all spectra to their peak values")

    parser.add_argument("--print-lines", action="store_true", help="Output details of matching lines to standard out")

    parser.add_argument(
        "-atomicdatabase",
        default="artis",
        choices=["artis", "kurucz", "nist"],
        help="Source of atomic data for excitation transitions",
    )

    addarg_output(
        parser,
        kind="file",
        defaultname=defaultoutputfile,
        helptext="Path/filename for the plot file. The suffix sets the format, e.g. .pdf or .png",
    )
    addarg_data_output(parser)
    addarg_show(parser)
    addarg_darkmode(parser)


@dc.dataclass(frozen=True, slots=True)
class CellConditions:
    """The state of one cell of a model at one timestep."""

    modelgridindex: int
    timestep: int
    time_days: float
    velocity: float
    estimators: Mapping[str, t.Any]


@dc.dataclass(frozen=True, slots=True)
class PlotConditions:
    """The populations, the temperatures, and the title that one plot of transitions needs.

    A temperature name of "NOTEMPNLTE" selects the level populations of ARTIS in place of an LTE calculation. An ion
    with no NLTE row then takes the LTE populations of its nnion_ estimator at T_exc. dfnltepops holds the NLTE rows
    of the cell modelgridindex, and it can be empty.
    """

    ionpopdict: Mapping[tuple[int, int], float]
    temperature_list: Sequence[str]
    vardict: Mapping[str, float]
    figure_title: str
    dfnltepops: pl.DataFrame | None = None
    modelgridindex: int | None = None


# the ions that the plot shows, in order. The commented lines are other ions that a user can select in place of these
IONLIST: t.Final = (
    (26, 1),
    (26, 2),
    (26, 3),
    (27, 2),
    (27, 3),
    (28, 2),
    (28, 3),
    # (45, 1),
    # (54, 1),
    # (54, 2),
    # (55, 1),
    # (55, 2),
    # (58, 1),
    # (79, 1),
    # (83, 1),
)


def get_cell_conditions(modelpath: Path, args: argparse.Namespace) -> CellConditions:
    """Read the time, the velocity, and the estimators of the selected cell and timestep."""
    timestep = get_selected_timestep(modelpath, args.timestep, args.timedays, defaulttimestep="last")

    dfmodel, modelmeta = scan_modeldata(modelpath)
    # vel_r_mid is the mid-point radial velocity of a cell in a model of any dimension, in cm/s
    modeldata = add_derived_cols_to_modeldata(dfmodel, modelmeta).select("vel_r_mid").collect()
    modelgridindex = get_single_modelgridindex(args.modelgridindex)
    estimators_all = read_estimators(modelpath, timestep=timestep, modelgridindex=modelgridindex)
    if not estimators_all:
        exit_with_error("No estimators")

    assert modelgridindex is not None, "--modelgridindex holds a default, thus it names a cell"

    return CellConditions(
        modelgridindex=modelgridindex,
        timestep=timestep,
        time_days=get_timestep_time(modelpath, timestep),
        velocity=modeldata["vel_r_mid"][modelgridindex] / km_to_cm,
        estimators=estimators_all[timestep, modelgridindex],
    )


def get_model_conditions(
    modelpath: Path,
    cell: CellConditions,
    ionlist: Sequence[tuple[int, int]],
    ltetemperatures: Sequence[float],
    exctemperature: str = "auto",
) -> PlotConditions:
    """Return the NLTE populations and the temperatures of one cell of a model.

    The population of an ion is the sum of its NLTE rows, or its nnion_ estimator for an ion with no NLTE row. Each
    temperature of ltetemperatures gives an LTE series with the ion populations of the cell.
    """
    dfnltepops = read_nltepops(modelpath, modelgridindex=cell.modelgridindex, timestep=cell.timestep)
    if not dfnltepops.is_empty():
        # get_ion_populations needs one row for each level, as get_cell_line_inputs of linecontributions gives it
        dfnltepops = dfnltepops.unique(
            subset=["modelgridindex", "Z", "ion_stage", "level"], keep="first", maintain_order=True
        )
    elif cell.timestep < (numltetimesteps := get_num_lte_timesteps(modelpath)):
        print_detail(
            f"Timestep {cell.timestep} is an LTE timestep (input.txt gives {numltetimesteps} LTE timesteps). ARTIS"
            " writes no NLTE populations for such a timestep (nltepop.cc), thus each ion takes its LTE populations"
        )
        # a file with only a header line gives a column of text for each column, thus the frame takes the schema
        dfnltepops = pl.DataFrame(schema=NLTEPOPS_SCHEMA)
    else:
        exit_with_error(f"No NLTE populations for cell {cell.modelgridindex} at timestep {cell.timestep}")

    T_e = float(cell.estimators["Te"])
    T_R = float(cell.estimators["TR"])
    temperaturecolumn = get_excitation_temperature_column(
        modelpath, exctemperature, usetext="The superlevel populations take Boltzmann weights at"
    )
    print_detail(
        "The NLTE series takes the level populations of calculate_levelpop() of ARTIS (ltepop.cc). A level in the"
        " superlevel takes the superlevel population (the row with level -1 in the NLTE file), multiplied by its weight"
        " g exp(-E / k T_exc) and divided by the sum of the weights of the superlevel. For an ion with NLTE rows and"
        " no superlevel, a level above the NLTE levels takes the ground-level population n_0 times"
        " (g / g_0) exp(-(E - E_0) / k T_exc)"
    )
    print_detail(
        "ARTIS writes no NLTE row of an element with no NLTE solution in the cell, e.g. an element with no NLTE"
        " levels. An ion of such an element takes the LTE populations of its nnion_ estimator: n_ion g exp(-E / k"
        " T_exc) / Z. Z is the partition function at T_exc of the levels that ARTIS keeps. An ion with no NLTE row and"
        " no nnion_ estimator has a population of zero"
    )
    warn_about_autoionising_levels(modelpath)
    figure_title = (
        f"{get_model_name(modelpath)}\n"
        f"Cell {cell.modelgridindex} ({cell.velocity:.0f} km/s) with Te = {T_e:.1f} K, "
        f"TR = {T_R:.1f} K at timestep {cell.timestep} ({cell.time_days:.1f}d)"
    )

    ltenames = [f"T{index + 1}" for index in range(len(ltetemperatures))]
    nltepopsumofion = {
        (Z, ion_stage): float(n_NLTE)
        for Z, ion_stage, n_NLTE in dfnltepops.group_by("Z", "ion_stage").agg(pl.col("n_NLTE").sum()).iter_rows()
    }
    if ionswithoutnlterows := [ion for ion in ionlist if ion not in nltepopsumofion]:
        strions = ", ".join(itertools.starmap(get_ionstring, ionswithoutnlterows))
        print_detail(
            "In the NLTE series, each ion with no NLTE row in the cell takes the LTE populations of its nnion_"
            f" estimator: {strions}"
        )
    return PlotConditions(
        ionpopdict={
            (Z, ion_stage): nltepopsumofion.get(
                (Z, ion_stage), float(cell.estimators.get(f"nnion_{get_ionstring(Z, ion_stage, sep='_')}", 0.0))
            )
            for Z, ion_stage in ionlist
        },
        temperature_list=["NOTEMPNLTE", *ltenames],
        vardict={
            "Te": T_e,
            "T_exc": float(cell.estimators[temperaturecolumn]),
            **dict(zip(ltenames, ltetemperatures, strict=True)),
        },
        figure_title=figure_title,
        dfnltepops=dfnltepops,
        modelgridindex=cell.modelgridindex,
    )


def get_fixed_temperature_conditions(args: argparse.Namespace, ionlist: Sequence[tuple[int, int]]) -> PlotConditions:
    """Return one series for each temperature that -T names, with the same population for every ion."""
    if not args.T:
        args.T = [2000]

    vardict = {
        "Te" if index == 0 else f"Te_{index + 1}": float(temperature) for index, temperature in enumerate(args.T)
    }

    return PlotConditions(
        ionpopdict=dict.fromkeys(ionlist, 1.0),
        temperature_list=list(vardict),
        vardict=vardict,
        figure_title=f"Te = {args.T[0]:.1f}" if len(args.T) == 1 else "",
    )


def get_ion_transitions(
    ion: Mapping[str, t.Any], dftransgfall: pl.DataFrame | None, args: argparse.Namespace
) -> pl.DataFrame:
    """Return the transitions of one ion from the selected atomic database."""
    if args.atomicdatabase == "kurucz":
        assert dftransgfall is not None
        return dftransgfall.filter((pl.col("Z") == ion["Z"]) & (pl.col("ion_stage") == ion["ion_stage"]))

    if args.atomicdatabase == "nist":
        return get_nist_transitions(f"nist/nist-{ion['Z']:02d}-{ion['ion_stage']:02d}.txt")

    pldftransitions = ion["transitions"]
    assert isinstance(pldftransitions, pl.DataFrame | pl.LazyFrame)

    # ARTIS has no line to a level that it does not keep
    keptlevelcount = ion["levels"].height
    return pldftransitions.lazy().filter(pl.max_horizontal("lower", "upper") < keptlevelcount).collect()


def add_artis_transition_columns(pldftransitions: pl.DataFrame, pldflevels: pl.DataFrame) -> pl.DataFrame:
    """Add the level energies, the wavelengths, and the statistical weights of an ARTIS transition list."""
    return (
        add_transition_columns(
            pldftransitions,
            pldflevels,
            [
                "lower_energy_ev",
                "upper_energy_ev",
                "lambda_angstroms",
                "lower_level",
                "upper_level",
                "lower_g",
                "upper_g",
            ],
        )
        .rename({"lower_g": "lower_statweight", "upper_g": "upper_statweight"})
        .collect()
    )


def get_levels_of_lines(dftransitions: pl.DataFrame) -> pl.DataFrame:
    """Return each level that is the lower or the upper level of a line, with its energy and its statistical weight.

    A line list gives no index of a level, thus one pair of an energy and a statistical weight identifies one level.
    Each level then counts one time in the partition function, also when many lines share it.
    """
    return pl.concat([
        dftransitions.select(energy_ev=pl.col("lower_energy_ev"), g=pl.col("lower_statweight")),
        dftransitions.select(energy_ev=pl.col("upper_energy_ev"), g=pl.col("upper_statweight")),
    ]).unique()


def get_ion_spectra(
    xvalues: npt.NDArray[np.floating],
    ionlist: Sequence[tuple[int, int]],
    conditions: PlotConditions,
    adata: pl.DataFrame | None,
    dftransgfall: pl.DataFrame | None,
    args: argparse.Namespace,
) -> tuple[npt.NDArray[np.floating], dict[tuple[int, int], float]]:
    """Return the spectrum of each ion at each temperature and the departure coefficients of two lines."""
    yvalues = np.zeros((len(conditions.temperature_list), len(ionlist), len(xvalues)))
    depcoeffs: dict[tuple[int, int], float] = {}
    if args.atomicdatabase != "artis":
        assumption = (
            f"The {args.atomicdatabase} line list holds only the levels of its lines. Each LTE series takes the"
            " partition function Z as the sum over these levels. This Z is a lower limit, thus the line fluxes are"
            " upper limits"
        )
        if len(conditions.temperature_list) > 1 and not args.normalised:
            print_warning(
                f"{assumption}. The error of Z changes with the temperature, thus the ratio of two series also has an"
                " error. Give --normalised to compare the shapes alone"
            )
        else:
            print_detail(assumption)
    levelsource = "levels of the ARTIS atomic data" if args.atomicdatabase == "artis" else "levels of the lines"

    iterdict: Iterable[Mapping[str, t.Any]] = (
        adata.iter_rows(named=True)
        if adata is not None
        else ({"Z": Z, "ion_stage": ion_stage, "levels": None} for Z, ion_stage in ionlist)
    )
    for ion in iterdict:
        assert isinstance(ion["Z"], int)
        assert isinstance(ion["ion_stage"], int)
        ionid = (ion["Z"], ion["ion_stage"])

        ionindex = ionlist.index(ionid)
        pldftransitions = get_ion_transitions(ion, dftransgfall, args)

        print()
        print_heading(
            f"{get_ionstring(ionid[0], ionid[1], style='spectral'):8s} "
            f"(pop={conditions.ionpopdict[ionid]:.2e} / cm3, {pldftransitions.height:6d} transitions)"
        )

        if not args.include_permitted and not pldftransitions.is_empty():
            if "forbidden" in pldftransitions.columns:
                pldftransitions = pldftransitions.filter(pl.col("forbidden") != 0)
                print(f"  ({pldftransitions.height:6d} forbidden)")
            else:
                # only the ARTIS line list marks a forbidden line
                print_warning(
                    f"The {args.atomicdatabase} line list has no forbidden flag, thus every line stays in the plot"
                )

        if pldftransitions.is_empty():
            continue

        if args.atomicdatabase == "artis":
            pldflevels = ion["levels"]
            assert isinstance(pldflevels, pl.DataFrame)
            pldftransitions = add_artis_transition_columns(pldftransitions, pldflevels)
        else:
            pldflevels = get_levels_of_lines(pldftransitions)
            lowestenergy_ev = float(pldflevels.select(pl.col("energy_ev").min()).item())
            if lowestenergy_ev > 0.0:
                print_warning(
                    f"The {args.atomicdatabase} line list has no line of the ground level of"
                    f" {get_ionstring(ionid[0], ionid[1], style='spectral')}. The lowest level of its lines has an"
                    f" energy of {lowestenergy_ev:.3g} eV. Thus Z can be too small by many orders of magnitude, and"
                    " the line fluxes too large by the same factor"
                )

        pldftransitions = pldftransitions.sort(by="lambda_angstroms")
        print(f"  {pldftransitions.height} plottable transitions")

        pldftransitions = pldftransitions.with_columns(
            flux_factor=(pl.col("upper_energy_ev") - pl.col("lower_energy_ev")) * pl.col("A")
        )
        if conditions.dfnltepops is not None or args.print_lines:
            T_e = conditions.vardict["Te"]
            pldftransitions = add_upper_lte_pop(
                pldftransitions, T_e, conditions.ionpopdict[ionid], get_lte_partfunc(pldflevels, T_e), "upper_pop_Te"
            )

        for seriesindex, temperature in enumerate(conditions.temperature_list):
            if temperature == "NOTEMPNLTE":
                popcolumnname = "upper_pop_nlte"
                dftransitions = add_nlte_pop(pldftransitions, pldflevels, conditions, ionid)
                depcoeffs |= get_line_departure_coeffs(dftransitions, ionid)

                with pl.Config(tbl_cols=-1):
                    print(dftransitions.top_k(1, by="flux_factor_nlte"))
            else:
                T_exc = conditions.vardict[temperature]
                popcolumnname = f"upper_pop_lte_{T_exc:.0f}K"
                partfunc = get_lte_partfunc(pldflevels, T_exc)
                print(f"  LTE at {T_exc:.0f} K: Z = {partfunc:.4g}, the sum over {pldflevels.height} {levelsource}")
                dftransitions = add_upper_lte_pop(
                    pldftransitions, T_exc, conditions.ionpopdict[ionid], partfunc, columnname=popcolumnname
                )

            if args.print_lines and seriesindex == len(conditions.temperature_list) - 1:
                print([*dftransitions.columns, f"flux_factor_{popcolumnname}"])

            yvalues[seriesindex][ionindex] = generate_ion_spectrum(dftransitions, xvalues, popcolumnname, args)
            # an ion with no line in the x range has a spectrum of zeros, which stays as it is
            if args.normalised and (peak := yvalues[seriesindex][ionindex].max()) > 0:
                yvalues[seriesindex][ionindex] /= peak

        if args.print_lines:
            # only the ARTIS line list has level indices and a forbidden flag
            print(
                pldftransitions.select(
                    cs.by_name("lower", "upper", "forbidden", "A", "lambda_angstroms", require_all=False)
                )
            )

    print()

    return yvalues, depcoeffs


def add_nlte_pop(
    pldftransitions: pl.DataFrame, pldflevels: pl.DataFrame, conditions: PlotConditions, ionid: tuple[int, int]
) -> pl.DataFrame:
    """Add the NLTE population of the upper level, its flux factor, and its departure coefficient."""
    assert conditions.dfnltepops is not None
    assert conditions.modelgridindex is not None
    dfnltepops_thision = conditions.dfnltepops.filter((pl.col("Z") == ionid[0]) & (pl.col("ion_stage") == ionid[1]))
    levels = pldflevels.select(level=pl.col("levelindex").cast(pl.Int64), g="g", energy_ev="energy_ev")
    neededlevels = levels.filter(pl.col("level").is_in(pldftransitions["upper"].implode()))
    dfcells = pl.DataFrame({
        "modelgridindex": [conditions.modelgridindex],
        "T_exc": [conditions.vardict["T_exc"]],
        "nnion": [conditions.ionpopdict[ionid]],
    })
    populations = get_ion_populations(dfcells, levels, neededlevels, dfnltepops_thision, "nnion")
    nltepopdict = dict(zip(populations["level"], populations["population"], strict=True))

    return pldftransitions.with_columns(
        upper_pop_nlte=pl.col("upper").replace_strict(nltepopdict, default=0.0, return_dtype=pl.Float64)
    ).with_columns(
        flux_factor_nlte=pl.col("flux_factor") * pl.col("upper_pop_nlte"),
        upper_departure=pl.col("upper_pop_nlte") / pl.col("upper_pop_Te"),
    )


def get_line_departure_coeffs(dftransitions: pl.DataFrame, ionid: tuple[int, int]) -> dict[tuple[int, int], float]:
    """Return the departure coefficient of the Fe II 7155 line or of the Ni II 7378 line."""
    line = {(26, 2): (16, 5, 7155), (28, 2): (6, 0, 7378)}.get(ionid)
    if line is None:
        return {}

    upper, lower, wavelength_air = line
    departure = dftransitions.filter(
        pl.col("upper") == upper,
        pl.col("lower") == lower,
        vacuum_to_air_angstroms(pl.col("lambda_angstroms")).round() == wavelength_air,
    )["upper_departure"]
    # an atomic data set that stops below the upper level holds no such line
    if departure.is_empty():
        return {}

    return {ionid: float(departure.item(0))}


def print_ionisation_table(cell: CellConditions, depcoeffs: Mapping[tuple[int, int], float]) -> None:
    """Print the ionisation fractions of iron and of nickel, beside two departure coefficients."""
    estimators = cell.estimators

    def get_ratio(numeratorkey: str, denominatorkey: str) -> float:
        """Return the ratio of two estimators, or NaN for a cell or a model with no such ion or element."""
        denominator = estimators.get(denominatorkey, 0.0)
        return estimators.get(numeratorkey, 0.0) / denominator if denominator > 0.0 else np.nan

    def get_strionfracs(atomic_number: int, ion_stages: Sequence[int]) -> tuple[str, str]:
        elsym = get_elsymbol(atomic_number)
        est_ionfracs = [
            get_ratio(
                f"nnion_{get_ionstring(atomic_number, ion_stage, sep='_', style='spectral')}", f"nnelement_{elsym}"
            )
            for ion_stage in ion_stages
        ]
        ionfracs_str = " ".join([f"{pop:6.0e}" if pop < 0.01 else f"{pop:6.2f}" for pop in est_ionfracs])
        strions = " ".join([get_ionstring(atomic_number, ion_stage, sep="").rjust(6) for ion_stage in ion_stages])

        return strions, ionfracs_str

    def departure(ionid: tuple[int, int], width: int) -> str:
        """Give the departure coefficient of one line, or a mark when the model gives no coefficient for it."""
        value = depcoeffs.get(ionid)

        return f"{value:{width}.2f}" if value is not None else "-".rjust(width)

    strfeions, est_fe_ionfracs_str = get_strionfracs(26, [2, 3])
    strniions, est_ni_ionfracs_str = get_strionfracs(28, [2, 3])

    print(
        f"                     Fe II 7155             Ni II 7378  {strfeions}   /  {strniions}"
        "      T_e    Fe III/II       Ni III/II"
    )
    print(
        f"{cell.velocity:5.0f} km/s({cell.modelgridindex})      {departure((26, 2), 5)}                   "
        f"{departure((28, 2), 0)}        "
        f"{est_fe_ionfracs_str}   /  {est_ni_ionfracs_str}      {estimators['Te']:.0f}    "
        f"{get_ratio('nnion_Fe_III', 'nnion_Fe_II'):.2f}          "
        f"{get_ratio('nnion_Ni_III', 'nnion_Ni_II'):5.2f}"
    )


def get_transition_atomic_data(modelpath: Path, ionlist: Sequence[tuple[int, int]], from_model: bool) -> pl.DataFrame:
    """Return the atomic data, with only the levels that ARTIS keeps for a plot of a model."""
    if from_model:
        return get_opacity_atomic_data(modelpath, tuple(ionlist))
    return get_levels(modelpath, tuple(ionlist), get_transitions=True)


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Plot estimated spectra from bound-bound transitions."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)
    if not (0 < args.sigma_v < np.inf and 0 < args.gaussian_window < np.inf):
        msg = "Give positive finite values for --sigma-v and --gaussian-window."
        raise ValueError(msg)

    # Without a model path, the plot uses fixed temperatures and the atomic data in the current folder.
    from_model = bool(args.modelpath)
    modelpath = Path(args.modelpath) if from_model else Path()
    args.modelpath = modelpath

    if from_model and args.atomicdatabase != "artis":
        exit_with_error(
            f"--atomicdatabase {args.atomicdatabase} does not work with a model path,"
            " because the NLTE populations name a level of the ARTIS atomic data",
            "Leave out --modelpath, or give --atomicdatabase artis",
        )

    cell = get_cell_conditions(modelpath, args) if from_model else None

    ionlist = IONLIST

    dftransgfall = None
    if args.atomicdatabase == "kurucz":
        dftransgfall, ionsfound = get_kurucz_transitions(ionlist)
        for ion in ionlist:
            if ion not in ionsfound:
                print_warning(f"gfall.dat holds no {get_ionstring(ion[0], ion[1], style='spectral')} transition")

    adata = get_transition_atomic_data(modelpath, ionlist, from_model) if args.atomicdatabase == "artis" else None

    conditions = (
        get_model_conditions(modelpath, cell, ionlist, args.T, args.exctemperature)
        if cell is not None
        else get_fixed_temperature_conditions(args, ionlist)
    )

    xvalues = get_plot_wavelengths(args)
    yvalues, depcoeffs = get_ion_spectra(xvalues, ionlist, conditions, adata, dftransgfall, args)

    if cell is not None:
        print_ionisation_table(cell, depcoeffs)
        outputfilename = format_frame_path(
            args.outputfile, cell=cell.modelgridindex, timestep=cell.timestep, timedays=cell.time_days
        )
    else:
        # the default name holds a cell field and a timestep field. A run without a model path has no
        # value for those fields. A name that the user gave holds no such field, thus the command keeps it
        outputpath = Path(args.outputfile)
        if "{" in outputpath.name:
            outputpath = outputpath.with_name("plottransitions.pdf")
        outputfilename = str(resolve_outputfile(outputpath, "plottransitions.pdf"))

    make_plot(xvalues, yvalues, conditions, ionlist, outputfilename, args)
