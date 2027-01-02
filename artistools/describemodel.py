"""Summarise an ARTIS model: its folders, cells, timesteps, output files, ions, ARTIS version, and physics options.

The summary reads the model file, the names of the output files, the start of the first log of each run, and
artisoptions.h. It reads no other large file. Run it first to choose the readers and the timesteps for a question about
a model, and to know which physics the run had on.

With two models, the command compares their settings, and it gives one row for each difference.
"""

import argparse
import math
import operator
import re
import shutil
import typing as t
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

import polars as pl

from artistools.atomic import get_composition_data
from artistools.atomic import get_elsymbol
from artistools.atomic import get_ionstring
from artistools.estimators.estimators_classic import get_classic_job_folders
from artistools.inputmodel import add_derived_cols_to_modeldata
from artistools.inputmodel import scan_modeldata
from artistools.lightcurve import scan_lightcurve
from artistools.logs import get_logfiles
from artistools.logs import RE_TIMESTEP
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_output_format
from artistools.misc import exit_with_error
from artistools.misc import firstexisting_or_none
from artistools.misc import folder_is_artis_model
from artistools.misc import get_artis_options
from artistools.misc import get_decompress_errors
from artistools.misc import get_inputfilepath
from artistools.misc import get_model_folder
from artistools.misc import get_model_name
from artistools.misc import get_rank_outputfiles
from artistools.misc import get_runfolders
from artistools.misc import get_timestep_times
from artistools.misc import get_viewingdirection_costhetabincount
from artistools.misc import get_viewingdirection_phibincount
from artistools.misc import get_viewingdirectionbincount
from artistools.misc import get_vpkt_config
from artistools.misc import normalize_path_list
from artistools.misc import on_model_host
from artistools.misc import parse_cli_args
from artistools.misc import print_detail
from artistools.misc import print_or_write_table
from artistools.misc import print_product
from artistools.misc import resolve_modelpath
from artistools.misc import zopen
from artistools.packets import count_packets_textfiles
from artistools.packets import has_packets_files

# the output files that are not rank files, in the order of the summary. A reader also accepts each one with a
# compressed extension
SINGLEOUTPUTFILES = (
    "light_curve.out",
    "light_curve_res.out",
    "gamma_light_curve.out",
    "spec.out",
    "spec_res.out",
    "gamma_spec.out",
    "deposition.out",
)

# the artistools command that reads each output, as a hint for a person or an agent. <days> is a time in days, N is a
# direction bin, and <cell> is a cell
READERCOMMANDS: Mapping[str, str] = MappingProxyType({
    "estimators": "plotestimators <variable> -t <days>; deposition; check",
    "classic estimators": "plotestimators <variable> -t <days>",
    "nlte": "plotnltepops -t <days> --modelgridindex <cell>",
    "packets": "plotspectra --frompackets; plotlightcurves --frompackets; plotlastpacketinteraction; plotspherical",
    "light_curve.out": "plotlightcurves",
    "light_curve_res.out": "plotlightcurves --plotviewingangle N",
    "gamma_light_curve.out": "plotlightcurves --gamma",
    "spec.out": "plotspectra -t <days>",
    "spec_res.out": "plotspectra -t <days> --plotviewingangle N",
    "gamma_spec.out": "plotspectra --gamma -t <days>",
    "deposition.out": "plotlightcurves --deposition gamma betaplus",
})


CLASSICFORMATTEXT = " in the format of the classic ARTIS code"


def get_reader_text(outputname: str) -> str:
    """Return the text that names the artistools command that reads an output."""
    return f" (read with: artistools {READERCOMMANDS[outputname]})"


# the options of artisoptions.h that change the physics of a run or the meaning of an output, by topic. ARTIS renamed
# some options, thus each entry gives the names of one option, the newest name first. An option of an older ARTIS alone,
# e.g. MULTIBIN_RADFIELD_MODEL_ON before 2026-10-18, has its own entry
PHYSICSOPTIONS: tuple[tuple[str, tuple[tuple[str, ...], ...]], ...] = (
    (
        "NLTE",
        (
            ("NLTE_POPS_ON",),
            ("ION_NLEVELS_EXCITED_NLTE", "LEVEL_IS_NLTE"),
            ("FORCE_SAHA_ION_BALANCE",),
            ("NLTE_TIME_DEPENDENT_FIRST_TIMESTEP",),
            ("NLTE_TE_NNE_MAXITER", "NLTEITER"),
        ),
    ),
    ("non-thermal", (("NT_SCHEME", "NT_ON"), ("NT_SOLVE_SPENCERFANO",), ("NT_EXCITATION_ON",))),
    (
        "thermalisation",
        (("PARTICLE_THERMALISATION_SCHEME", "INSTANT_PARTICLE_DEPOSITION"), ("GAMMA_THERMALISATION_SCHEME",)),
    ),
    (
        "radiation field",
        (
            ("MULTIBIN_RADFIELD_MODEL_ON",),
            ("MULTIBIN_RADFIELD_FIRST_TIMESTEP", "FIRST_BINNED_RADFIELD_TIMESTEP", "FIRST_NLTE_RADFIELD_TIMESTEP"),
            ("LTEPOP_EXCITATION_USE_TJ",),
        ),
    ),
    (
        "estimators",
        (
            ("DETAILED_BF_ESTIMATORS_ON",),
            ("DETAILED_BF_ESTIMATORS_FIRST_TIMESTEP", "DETAILED_BF_ESTIMATORS_USEFROMTIMESTEP"),
            ("DETAILED_LINE_ESTIMATORS_ON",),
            ("USE_LUT_PHOTOION",),
            ("WRITE_ION_HEATING_COOLING_RATES",),
        ),
    ),
    ("temperature limits", (("MINTEMP",), ("MAXTEMP",))),
    (
        "packets",
        (("NUM_PACKETS", "MPKTS"), ("POL_ON",), ("VPKT_ON",), ("KEEP_ESCAPED_GAMMAS",), ("SAMPLE_RPKT_EMISSION",)),
    ),
)


def get_model_lines(modelpath: Path) -> list[str]:
    """Return the lines that describe the cells of model.txt."""
    dfmodel, modelmeta = scan_modeldata(modelpath, printwarningsonly=True)
    cellswithmatter = (
        add_derived_cols_to_modeldata(dfmodel, modelmeta=modelmeta).select((pl.col("rho") > 0).sum()).collect().item()
    )
    return [
        f"model.txt: {modelmeta['dimensions']}D, {modelmeta['npts_model']} cells, {cellswithmatter} cells with matter",
        f"  t_model_init_days {modelmeta['t_model_init_days']:g}, vmax {modelmeta['vmax_cmps']:.4g} cm/s",
    ]


def get_timestep_lines(modelpath: Path) -> list[str]:
    """Return the line that gives the number of timesteps and the days that they cover."""
    tstarts = get_timestep_times(modelpath, loc="start")
    tends = get_timestep_times(modelpath, loc="end")
    return [
        f"timesteps: {len(tstarts)}, from {tstarts[0]:.3f} to {tends[-1]:.3f} days (`artistools timesteps` lists them)"
    ]


def get_estimator_folders(modelpath: Path) -> tuple[Sequence[Path], str]:
    """Return the job folders with estimators, and a text about the classic format or about a damaged file.

    A job that stopped in its first timestep can leave an empty or cut file, which must not stop the summary.
    """
    if runfolders := get_runfolders(modelpath):
        return runfolders, ""
    try:
        classicfolders = get_classic_job_folders(modelpath)
    except (OSError, *get_decompress_errors()) as exc:
        return (
            [],
            f". artistools cannot read an estimator file: {'; '.join([str(exc), *getattr(exc, '__notes__', [])])}",
        )
    return classicfolders, CLASSICFORMATTEXT if classicfolders else ""


def get_output_lines(modelpath: Path) -> list[str]:
    """Return the lines that name the output files of the model and of its job folders."""
    runfolders, estimatortext = get_estimator_folders(modelpath)
    runfoldernames = [str(folder.relative_to(modelpath)) if folder != modelpath else "." for folder in runfolders]
    lines = [f"job folders with estimators: {', '.join(runfoldernames) or 'none'}"]
    for kind, filenameformat in (("estimators", "estimators_{mpirank:04d}.out"), ("nlte", "nlte_{mpirank:04d}.out")):
        rankcount = sum(len(get_rank_outputfiles(folder, filenameformat)) for folder in runfolders)
        # a run can join the files of its ranks into one file, which the readers of the rank files also read
        allrankscount = sum(
            firstexisting_or_none(f"{kind}_allranks.out", folder=folder, search_subfolders=False) is not None
            for folder in runfolders
        )
        alltext = f", {allrankscount} files of all ranks ({kind}_allranks.out)" if allrankscount else ""
        formattext = estimatortext if kind == "estimators" else ""
        # the other readers of the estimators need a column that the classic format does not have
        readername = "classic estimators" if formattext == CLASSICFORMATTEXT else kind
        readertext = get_reader_text(readername) if rankcount or alltext else ""
        lines.append(f"{kind}: {rankcount} rank files{formattext}{alltext}{readertext}")

    packetcount, otherrankcount = count_packets_textfiles(modelpath)
    if packetcount == 0 and has_packets_files(modelpath):
        lines.append("packets: no text files, and the parquet cache of the packets")
    else:
        lines.append(f"packets: {packetcount} rank files{get_reader_text('packets') if packetcount else ''}")
    if otherrankcount:
        # a restart with fewer ranks leaves the files of the higher ranks of an earlier run
        lines.append(
            f"  {otherrankcount} more packets files have a rank above the ranks of input.txt, thus the readers do not"
            " read them. They can come from an earlier run with more ranks"
        )

    for filename in SINGLEOUTPUTFILES:
        # the readers of the light curves and the spectra also search the job folders, and scan_deposition does not
        filepath = firstexisting_or_none(filename, folder=modelpath, search_subfolders=filename != "deposition.out")
        lines.append(
            f"{filename}: {filepath.relative_to(modelpath)}{get_reader_text(filename)}"
            if filepath is not None
            else f"{filename}: none"
        )
    return lines


def get_selection_lines(modelpath: Path) -> list[str]:
    """Return the lines that name what a plot can select: the direction bins, the virtual packet observers, and more.

    An agent then gives a valid selection with no trial of the arguments.
    """
    lines = ["plot selections:"]
    lcresfile = firstexisting_or_none("light_curve_res.out", folder=modelpath)
    if lcresfile is not None:
        # ARTIS sets MABINS when it compiles, thus the file and not artistools gives the count of the bins
        bincount = len(scan_lightcurve(lcresfile, directionresolved=True))
        geometrytext = (
            f" = {get_viewingdirection_costhetabincount()} cos θ bins times {get_viewingdirection_phibincount()} φ bins"
            if bincount == get_viewingdirectionbincount()
            else f", and artistools gives the angles of {get_viewingdirectionbincount()} bins"
        )
        lines.append(
            f"  direction bins: {bincount} tables in {lcresfile.relative_to(modelpath)}{geometrytext}."
            f" --plotviewingangle N selects bin N of 0 to {bincount - 1}, and -1 is all the directions"
        )
    elif firstexisting_or_none("spec_res.out", folder=modelpath) is not None:
        lines.append(
            f"  direction bins: spec_res.out, with {get_viewingdirectionbincount()} bins if ARTIS has the default"
            " MABINS. --plotviewingangle N selects bin N, and -1 is all the directions"
        )
    if Path(modelpath, "vpkt.txt").is_file():
        vpktconfig = get_vpkt_config(modelpath)
        timetext = (
            f", from {vpktconfig['initial_time']} to {vpktconfig['final_time']} d"
            if vpktconfig["time_limits_enabled"]
            else ""
        )
        spectrumcount = vpktconfig["nobsdirections"] * vpktconfig["nspectraperobs"]
        lines.append(
            f"  virtual packet spectra: {spectrumcount} = {vpktconfig['nobsdirections']} directions times"
            f" {vpktconfig['nspectraperobs']} opacity choices{timetext}. --plotvspecpol N selects spectrum N of 0 to"
            f" {spectrumcount - 1}"
        )
    if get_estimator_folders(modelpath)[0]:
        lines.append(
            "  estimator variables: plotestimators --listvariables lists them, and --listnuclides lists the nuclides"
        )
    return lines if len(lines) > 1 else []


def get_ion_lines(modelpath: Path) -> list[str]:
    """Return one line for each element of compositiondata.txt, with its lowest and its top ion, or no ions."""
    dfcomposition = get_composition_data(modelpath)
    lines = ["ions (ARTIS cannot ionise an element above its top ion):"]
    # ARTIS accepts an element with nions 0, e.g. helium in a kilonova model, and its ion stages are then 0
    lines.extend(
        f"  {get_elsymbol(z)}: no ions" if nions <= 0 else f"  {get_ionstring(z, lowest)} to {get_ionstring(z, top)}"
        for z, nions, lowest, top in dfcomposition.select(
            "Z", "nions", "lowermost_ion_stage", "uppermost_ion_stage"
        ).iter_rows()
    )
    return lines


def get_option_lines(modelpath: Path, alloptions: bool = False) -> list[str]:
    """Return the physics options of artisoptions.h by topic, or each option of the file with alloptions."""
    options = get_artis_options(modelpath)
    if not options:
        return ["artisoptions.h: none in the model folder or in its folder artis"]
    if alloptions:
        return ["artisoptions.h:", *(f"  {name} = {value}" for name, value in options.items())]

    lines = ["artisoptions.h (--alloptions gives each option):"]
    for topic, optionnames in PHYSICSOPTIONS:
        found = [
            f"{name} = {options[name]}"
            for names in optionnames
            if (name := next((name for name in names if name in options), None)) is not None
        ]
        if found:
            lines.append(f"  {topic}: {'; '.join(found)}")
            lines.extend(f"    effect: {effect}" for effect in get_option_effects(topic, options))
    return lines


# the method of each time-dependent scheme, from the comments of update_packets.cc of ARTIS
THERMALISATIONMETHODS: Mapping[str, str] = MappingProxyType({
    "BARNES": (
        "a particle packet deposits with the efficiency of Barnes et al. (2016), ApJ, 829, 110,"
        " doi:10.3847/0004-637X/829/2/110, and otherwise escapes"
    ),
    "WOLLAEGER": (
        "a particle packet deposits with the efficiency of Wollaeger et al. (2018), MNRAS, 478, 3298-3334,"
        " doi:10.1093/mnras/sty1018, and otherwise escapes"
    ),
    "TIMEDEPENDENT": (
        "the particles lose energy along their paths, as Shingles et al. (2023), ApJL, 954, L41,"
        " doi:10.3847/2041-8213/acf29a, describe"
    ),
    "TIMEDEPENDENT_WITH_ADIABATIC_LOSS": (
        "the particles lose energy along their paths and by the adiabatic expansion, as Shingles et al. (2023),"
        " ApJL, 954, L41, doi:10.3847/2041-8213/acf29a, describe"
    ),
})


def returns_only(value: str | None, result: str) -> bool:
    """Return True if the text of a function option has only return statements of one result, e.g. "false"."""
    if value is None:
        return False
    results = re.findall(r"\breturn\s+([^;]+);", value)
    return bool(results) and all(found.strip() == result for found in results)


def has_nlte_level(options: Mapping[str, str]) -> bool | None:
    """Return whether the options can give an NLTE level to an ion, or None if they do not tell.

    An ARTIS of 2023 ignores LEVEL_IS_NLTE if NLTE_POPS_ON is false.
    """
    if options.get("NLTE_POPS_ON") == "false":
        return False
    leveloption = options.get("ION_NLEVELS_EXCITED_NLTE", options.get("LEVEL_IS_NLTE"))
    if leveloption is None:
        return None
    return not (returns_only(leveloption, "false") or returns_only(leveloption, "0"))


def is_turned_on(options: Mapping[str, str], switchname: str, firsttimestepname: str) -> bool:
    """Return True if the options turn on a method that starts at a first timestep.

    ARTIS removed the switches on 2026-10-18 (artis-mcrt/artis#705). A value of the first timestep then turns the
    method on. An older model has a value of the first timestep even when the switch is false.
    """
    if switchname in options:
        return options[switchname] == "true"
    return options.get(firsttimestepname, "std::nullopt") != "std::nullopt"


def get_option_effects(topic: str, options: Mapping[str, str]) -> list[str]:
    """Return what the options of a topic mean for the outputs, from the physics notes of the artis-data skill.

    A value that the code cannot read, e.g. a function with a condition, gives no effect line. The option line above
    it still gives the value.
    """
    effects: list[str] = []
    match topic:
        case "NLTE":
            hasnltelevel = has_nlte_level(options)
            sahaoption = options.get("FORCE_SAHA_ION_BALANCE")
            # phi_saha of ltepop.cc of ARTIS evaluates the Saha equation at Te
            if returns_only(sahaoption, "true"):
                effects.append("the ion balance of each element is the Saha equation at Te")
            elif hasnltelevel is False:
                effects.append("the ratio of two ions comes from the balance of the ionisation and the recombination")
            if (
                sahaoption is not None
                and not returns_only(sahaoption, "true")
                and not returns_only(sahaoption, "false")
            ):
                effects.append(
                    "FORCE_SAHA_ION_BALANCE gives the Saha equation at Te to the ion balance of some elements"
                )
            if hasnltelevel is False:
                effects.append("no level is NLTE, thus the levels of an ion follow the Boltzmann distribution")
            elif hasnltelevel:
                effects.append(
                    "ARTIS solves the rate equations of the NLTE levels and of a superlevel of each ion, as section 2.3"
                    " of Shingles et al. (2020), MNRAS, 492, 2029-2043, doi:10.1093/mnras/stz3412, describes"
                )
        case "non-thermal":
            ntscheme = options.get("NT_SCHEME", "")
            if options.get("NT_ON") == "false" or "NT_OFF" in ntscheme:
                effects.append("ARTIS gives no non-thermal ionisation and no non-thermal excitation")
            elif "NT_AXELRODAPPROX" in ntscheme:
                effects.append("the non-thermal rates come from the approximation NT_AXELRODAPPROX, not Spencer-Fano")
            elif "NT_SPENCERFANO" in ntscheme or options.get("NT_SOLVE_SPENCERFANO") == "true":
                effects.append(
                    "the Spencer-Fano solution gives the fractions of the deposition that go into heating, ionisation,"
                    " and excitation, and the rates gamma_NT_<ion>"
                )
        case "thermalisation":
            scheme = options.get("PARTICLE_THERMALISATION_SCHEME")
            # an ARTIS from June 2024 to March 2026 names the value INSTANT, and a later ARTIS names the value
            # INSTANTFULLDEPOSITION
            instant = "INSTANT" in scheme if scheme is not None else None
            if scheme is None and "INSTANT_PARTICLE_DEPOSITION" in options:
                instant = options["INSTANT_PARTICLE_DEPOSITION"] == "true"
            if instant is True:
                effects.append(
                    "the positrons, the electrons, and the alpha particles give their energy at once to their cell,"
                    " thus their deposition_ rates are analytic and belong to the timestep of their row"
                )
            elif instant is False:
                effects.append(
                    "the particles are Monte Carlo packets, thus their deposition_ rates belong to the timestep"
                    " before their row"
                )
                for schemename, method in THERMALISATIONMETHODS.items():
                    if scheme is not None and scheme.endswith(f"::{schemename}"):
                        effects.append(method)
        case "radiation field":
            if is_turned_on(options, "MULTIBIN_RADFIELD_MODEL_ON", "MULTIBIN_RADFIELD_FIRST_TIMESTEP"):
                effects.append(
                    "from the first timestep of the binned radiation field (the option above), the photoionisation"
                    " rates use a fit of TR and W to each frequency bin of J"
                )
            if options.get("LTEPOP_EXCITATION_USE_TJ") == "true":
                effects.append("the Boltzmann distribution of the levels uses TJ in place of Te")
        case "temperature limits":
            effects.append("a cell with Te at MINTEMP or MAXTEMP has no thermal balance, thus that Te is not physical")
        case "packets":
            if options.get("VPKT_ON") == "true":
                effects.append("the virtual packets give a spectrum for each direction of vpkt.txt, with less noise")
            if options.get("POL_ON") == "true":
                effects.append("specpol.out and specpol_res.out give the Stokes parameters of the spectra")
        case "estimators":
            if is_turned_on(options, "DETAILED_BF_ESTIMATORS_ON", "DETAILED_BF_ESTIMATORS_FIRST_TIMESTEP"):
                effects.append(
                    "from the first timestep above, the detailed bound-free estimators give the photoionisation rates"
                    " of the selected levels, in place of the radiation field"
                )
        case _:
            # each topic of PHYSICSOPTIONS has a case above
            pass
    return effects


def get_run_versions(modelpath: Path) -> dict[str, dict[str, str]]:
    """Return the git version and the git branch of ARTIS of each job folder with a log, in the order of the runs.

    A restarted run can use a different build of ARTIS, thus each job folder gives its own version. The key is the
    name of the job folder, or "." for the model folder. A log can give one of the two fields, or none. A copy of a log,
    e.g. output_0-0.txt of the last run in the model folder, is not a run, thus it gives no version. A restart starts
    at a later timestep, thus the first timestep of each log gives the order. A log with no timestep keeps its place
    after the log before it in the order of the folders.
    """
    runs: list[tuple[float, str, dict[str, str]]] = []
    for logpath in get_logfiles(modelpath, [0]):
        fields: dict[str, str] = {}
        firsttimestep: int | None = None
        with zopen(logpath) as flog:
            for linenumber, line in enumerate(flog):
                # ARTIS writes the git lines near the start of the log, thus the search for them reads the first lines
                if linenumber < 500:
                    for key in ("git version", "git branch"):
                        if key in line and key not in fields:
                            fields[key] = line.split(key, 1)[1].lstrip(": ").strip()
                if (timestepmatch := RE_TIMESTEP.search(line)) is not None:
                    firsttimestep = int(timestepmatch.group(1))
                    break
        orderkey = float(firsttimestep) if firsttimestep is not None else (runs[-1][0] if runs else -math.inf)
        # a log with no git line is still a run, thus the last run is not the run before it, and its fields are empty
        runs.append((orderkey, "." if logpath.parent == modelpath else logpath.parent.name, fields))
    return {foldername: fields for _, foldername, fields in sorted(runs, key=operator.itemgetter(0))}


def get_version_lines(modelpath: Path) -> list[str]:
    """Return the ARTIS version and the git branch of each run, from the start of its first log."""
    return [
        f"ARTIS of job folder {foldername}: {fields.get('git version', 'unknown version')}"
        f" (branch {fields.get('git branch', 'unknown')})"
        for foldername, fields in get_run_versions(modelpath).items()
    ]


@on_model_host
def get_model_summary(modelpath: Path, alloptions: bool = False) -> list[str]:
    """Return the lines of the summary. A part whose input file is missing gives one line that says so.

    The host of a remote model makes the summary, because each part reads a file of the model folder.
    """
    lines = [f"model folder: {modelpath.resolve()}"]
    parts = (
        get_model_lines,
        get_timestep_lines,
        get_output_lines,
        get_selection_lines,
        get_ion_lines,
        get_version_lines,
    )
    for part in parts:
        try:
            lines.extend(part(modelpath))
        except FileNotFoundError as exc:
            lines.append(f"{part.__name__.removeprefix('get_').removesuffix('_lines')}: {exc}")
    lines.extend(get_option_lines(modelpath, alloptions=alloptions))
    return lines


# the newest name of each option that ARTIS renamed. PHYSICSOPTIONS gives the names of the physics options, and this
# mapping adds the names of the other options
NEWESTOPTIONNAMES: Mapping[str, str] = MappingProxyType(
    {oldername: names[0] for _, optionnames in PHYSICSOPTIONS for names in optionnames for oldername in names[1:]}
    | {
        "COL_HEAT_FROM_LEVELPOPS": "COLLISIONAL_HEATING_FROM_LEVELPOPS",
        "DIRECT_COL_HEAT": "COLLISIONAL_HEATING_FROM_LEVELPOPS",
        "EXPANSIONOPACITIES_ON": "RPKT_USE_BINNED_OPACITIES",
        "EXPANSION_OPACITY_METHOD": "BINNED_OPACITY_LINE_WEIGHT",
        "FIXED_TIMESTEP_WIDTH": "TIMESTEP_SIZE_CONSTANT_MAX_WIDTH_DAYS",
        "GRID_TYPE": "GRID_TYPE_OVERRIDE",
        "LEVEL_HAS_BFEST": "DETAILED_BF_ESTIMATORS_LEVEL_SELECTED",
        "NLEVELS_REQUIRETRANSITIONS": "NLEVELS_ADD_MISSING_COLLISIONAL_TRANSITIONS",
        "NLTE_OUTER_RELTOL": "NLTE_TE_NNE_RELTOL",
        "NT_MAX_FRACDIFF_NNEPERION_BETWEEN_SOLUTIONS": "SF_RE_SOLVE_WITHIN_TIMESTEP_MIN_NNEPERION_FRACDIFF",
        "RPKT_USE_EXPANSION_OPACITIES": "RPKT_USE_BINNED_OPACITIES",
        "TABLESIZE": "RATECOEFF_TABLESIZE",
        "TIMESTEP_TRANSITION_TIME": "TIMESTEP_SIZE_TRANSITION_TIME_DAYS",
        "USE_XCOM_GAMMAPHOTOION": "GAMMA_USE_XCOM_PHOTOION",
        "VPKT_USE_EXPANSION_OPACITIES": "VPKT_USE_BINNED_OPACITIES",
        "WRITE_ESTIMATORS_COMBINE_ALLRANKS": "WRITE_COMBINED_ALLRANK_OUT_FILES",
        "clumping_factor": "MICROCLUMPING_FACTOR",
        "nu_lower_first_initial": "RADFIELDBINS_NU_MIN",
        "nu_upper_last_initial": "RADFIELDBINS_NU_MAX",
        "nu_upper_superbin": "RADFIELDBINS_T_E_SUPERBIN_NU_MAX",
        "single_ground_level": "SINGLE_GROUND_LEVEL",
        "single_level_top_ion": "SINGLE_LEVEL_TOP_ION",
    }
)

# the older options whose value has a different meaning from the value of the newest option. For example, MPKTS counts
# the packets of one rank and NUM_PACKETS counts all the packets, and a first timestep had a separate on/off option
OLDEROPTIONSWITHOTHERMEANING: t.Final = frozenset({
    "DETAILED_BF_ESTIMATORS_USEFROMTIMESTEP",
    "EXPANSION_OPACITY_METHOD",
    "FIRST_BINNED_RADFIELD_TIMESTEP",
    "FIRST_NLTE_RADFIELD_TIMESTEP",
    "FIXED_TIMESTEP_WIDTH",
    "INSTANT_PARTICLE_DEPOSITION",
    "LEVEL_IS_NLTE",
    "MPKTS",
    "NT_ON",
    "TIMESTEP_TRANSITION_TIME",
    "WRITE_ESTIMATORS_COMBINE_ALLRANKS",
})

# the parameters of input.txt that change the result: the index of the value line, and the names of its values. The
# start timestep has no name here, because each restart changes it
INPUTPARAMETERS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (0, ("pre_zseed",)),
    (2, ("", "timestep_finish")),
    (11, ("gamma_kappagrey",)),
    (13, ("opacity_case",)),
    (14, ("rho_crit_para",)),
    (18, ("num_lte_timesteps",)),
    (19, ("optical_depth_is_thick", "num_grey_timesteps")),
    (21, ("nprocs",)),
    (23, ("kpktdiffusion_timescale", "n_kpktdiffusion_timesteps")),
)


def get_inputmodel_settings(modelpath: Path) -> dict[str, str]:
    """Return the dimensions, the cell count, the start time, and the maximum velocity of model.txt."""
    _, modelmeta = scan_modeldata(modelpath, printwarningsonly=True)
    return {
        "dimensions": str(modelmeta["dimensions"]),
        "cells": str(modelmeta["npts_model"]),
        "t_model_init_days": f"{modelmeta['t_model_init_days']:.6g}",
        "vmax_cmps": f"{modelmeta['vmax_cmps']:.6g}",
    }


STARTTIMESSETTING: t.Final = "start of each timestep"


def get_timestep_settings(modelpath: Path) -> dict[str, str]:
    """Return the number of timesteps, the days that they cover, and the start time of each timestep.

    The sum of the start and the width in timesteps.out is correct to 5 digits, because each has 6 significant digits.
    """
    starttimes = get_timestep_times(modelpath, loc="start")
    return {
        "timesteps": str(len(starttimes)),
        "tstart_days": f"{starttimes[0]:.5g}",
        "tend_days": f"{get_timestep_times(modelpath, loc='end')[-1]:.5g}",
        STARTTIMESSETTING: " ".join(f"{starttime:.6g}" for starttime in starttimes),
    }


def get_inputparameter_settings(modelpath: Path) -> dict[str, str]:
    """Return the text of each parameter of INPUTPARAMETERS that input.txt gives."""
    lines = get_inputfilepath(modelpath).read_text(encoding="utf-8").splitlines()
    valuelines = [values for line in lines if (values := line.partition("#")[0].split())]
    return {
        name: value
        for lineindex, names in INPUTPARAMETERS
        if lineindex < len(valuelines)
        for name, value in zip(names, valuelines[lineindex], strict=False)
        if name
    }


def get_ion_settings(modelpath: Path) -> dict[str, str]:
    """Return the ion stages of each element, and the limit of the levels of each ion if compositiondata.txt has one."""
    return {
        f"ions of {get_elsymbol(z)}": "no ions"
        if nions <= 0
        else f"{get_ionstring(z, lowest)} to {get_ionstring(z, top)}"
        + (f", at most {nlevelsmax} levels of each ion" if nlevelsmax >= 0 else "")
        for z, nions, lowest, top, nlevelsmax in get_composition_data(modelpath)
        .select("Z", "nions", "lowermost_ion_stage", "uppermost_ion_stage", "nlevelsmax_readin")
        .iter_rows()
    }


def get_version_settings(modelpath: Path) -> dict[str, str]:
    """Return the ARTIS versions and the git branches of the runs, in the order of the runs."""
    runs = get_run_versions(modelpath).values()
    return {
        key: ", ".join(dict.fromkeys(fields.get(key, "unknown") for fields in runs))
        for key in ("git version", "git branch")
        if any(key in fields for fields in runs)
    }


def get_option_settings(modelpath: Path) -> dict[str, str]:
    """Return each option of artisoptions.h under its newest name.

    The value of an older option gets the older name in front if its meaning is different, e.g. "MPKTS = 100000". Thus
    it never agrees with a value of the newest option. The type of an enumerator stays out, because ARTIS renamed some
    types, e.g. ThermalisationScheme::BARNES to ParticleThermalisationScheme::BARNES.
    """
    options = get_artis_options(modelpath)
    settings: dict[str, str] = {}
    for name, value in options.items():
        newestname = NEWESTOPTIONNAMES.get(name, name)
        if newestname != name and newestname in options:
            newestname = name
        text = re.sub(r"^(?!std::)\w+::(\w+)$", r"\1", value)
        settings[newestname] = (
            f"{name} = {text}" if newestname != name and name in OLDEROPTIONSWITHOTHERMEANING else text
        )
    return settings


SETTINGSREADERS: Mapping[str, Callable[[Path], dict[str, str]]] = MappingProxyType({
    "model.txt": get_inputmodel_settings,
    "timesteps": get_timestep_settings,
    "input.txt": get_inputparameter_settings,
    "compositiondata.txt": get_ion_settings,
    "ARTIS version": get_version_settings,
    "artisoptions.h": get_option_settings,
})


# the notes that a reader of a difference needs, for each source of SETTINGSREADERS
SETTINGNOTES: Mapping[str, str] = MappingProxyType({
    "timesteps": "from timesteps.out, or the logarithmic timesteps of input.txt if that file does not exist",
    "input.txt": (
        "ARTIS does not use gamma_kappagrey, opacity_case, rho_crit_para, and the kpktdiffusion parameters since"
        " March 2026"
    ),
    "artisoptions.h": (
        "an option that ARTIS renamed has its newest name. If a value has an older name in front, ARTIS also changed"
        " the meaning of the value"
    ),
})


@on_model_host
def get_model_settings(modelpath: Path) -> dict[str, dict[str, str]]:
    """Return the settings of a model for each source of SETTINGSREADERS. A missing source gives an empty dict."""
    settings: dict[str, dict[str, str]] = {}
    for source, getsettings in SETTINGSREADERS.items():
        try:
            settings[source] = getsettings(modelpath)
        except FileNotFoundError:
            settings[source] = {}
    return settings


def get_comparable_value(value: str) -> str | tuple[str, float]:
    """Return a form of a setting that is the same for two texts with one meaning, e.g. 200'000'000 and 2e8.

    In C++ code, a space has a meaning only between two words, and the brackets around one number have no meaning.
    """
    # the value of an older option can have its name in front, e.g. "MPKTS = 100000"
    oldername, _, text = value.rpartition(" = ")
    try:
        return oldername, float(text.replace("'", "").rstrip("fFlLuU"))
    except ValueError:
        code = re.sub(r"(?<!\w)\s+|\s+(?!\w)", "", value)
        return re.sub(r"(?<!\w)\((\d[\w.]*(?:(?<=[eE])[+-]\d+)?)\)", r"\1", code)


def get_first_different_start(settings: Mapping[str, str], othersettings: Mapping[str, str]) -> tuple[str, str] | None:
    """Return the first start time that differs between two models with the same count and range of timesteps.

    A different count or range has its own row. The start times have 6 significant digits, thus the text of one time can
    differ in its last digit between timesteps.out and the logarithmic timesteps of input.txt.
    """
    if any(settings.get(name) != othersettings.get(name) for name in ("timesteps", "tstart_days", "tend_days")):
        return None
    starttimes, otherstarttimes = (values.get(STARTTIMESSETTING, "").split() for values in (settings, othersettings))
    return next(
        (
            (f"timestep {timestep} at {starttime} d", f"timestep {timestep} at {otherstarttime} d")
            for timestep, (starttime, otherstarttime) in enumerate(zip(starttimes, otherstarttimes, strict=True))
            if not math.isclose(float(starttime), float(otherstarttime), rel_tol=2e-5)
        ),
        None,
    )


def get_model_headings(modelfolders: Sequence[Path]) -> list[str]:
    """Return the name of each model, or its path if a name is not unique among the columns of the table."""
    paths = [str(modelfolder) for modelfolder in modelfolders]
    for headings in ([get_model_name(modelfolder) for modelfolder in modelfolders], paths):
        if len({"source", "setting", *headings}) == 2 + len(headings):
            return headings
    # a relative path can also be "source" or "setting"
    return [str(resolve_modelpath(modelfolder)) for modelfolder in modelfolders]


def get_model_comparison(modelfolders: tuple[Path, Path]) -> tuple[pl.DataFrame, list[str]]:
    """Return a table with one row for each setting that differs between two models, and the lines that explain it."""
    headings = get_model_headings(modelfolders)
    settings, othersettings = (get_model_settings(modelfolder) for modelfolder in modelfolders)
    rows: list[tuple[str, str, str, str]] = []
    comparedsources: list[str] = []
    missinglines: list[str] = []
    for source, values in settings.items():
        othervalues = othersettings[source]
        missingheadings = [name for name, given in zip(headings, (values, othervalues), strict=True) if not given]
        if len(missingheadings) == 2:
            missinglines.append(f"not compared: {source}, because the two models give none")
            continue
        if missingheadings:
            missinglines.append(
                f"not compared: {source}, because {missingheadings[0]} gives none. The table has the values of the"
                " other model"
            )
        else:
            comparedsources.append(source)
        # compositiondata.txt names each element of the model, thus an element that it lacks is known
        missingtext = "not in the model" if source == "compositiondata.txt" and not missingheadings else "unknown"
        for setting in dict.fromkeys((*values, *othervalues)):
            if setting == STARTTIMESSETTING:
                if (starttexts := get_first_different_start(values, othervalues)) is not None:
                    rows.append((source, "first different timestep start", *starttexts))
                continue
            value, othervalue = values.get(setting, missingtext), othervalues.get(setting, missingtext)
            if get_comparable_value(value) != get_comparable_value(othervalue):
                rows.append((source, setting, value, othervalue))

    lines = [
        *(f"{name}: {resolve_modelpath(folder)}" for name, folder in zip(headings, modelfolders, strict=True)),
        f"compared: {', '.join(comparedsources) or 'nothing'}",
        *missinglines,
        *(f"{source}: {note}" for source, note in SETTINGNOTES.items() if source in {row[0] for row in rows}),
    ]
    dfdifferences = pl.DataFrame(rows, schema=dict.fromkeys(("source", "setting", *headings), pl.String), orient="row")
    return dfdifferences, lines


def print_differences(args: argparse.Namespace, dfdifferences: pl.DataFrame) -> None:
    """Print the table of get_model_comparison for a terminal, with each long value on several lines of its cell.

    A line above the settings of each source names the source. Thus the values get the room of the first column.
    """
    from rich.box import SIMPLE_HEAD
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    width = shutil.get_terminal_size(fallback=(120, 24)).columns
    table = Table(box=SIMPLE_HEAD, pad_edge=False)
    settingheading, *headings = dfdifferences.columns[1:]
    # rich folds a long name to give more room to the values, and a user searches artisoptions.h for the full name
    settingwidth = min(2 + max(len(setting) for setting in dfdifferences[settingheading]), width * 45 // 100)
    table.add_column(settingheading, overflow="fold", width=settingwidth)
    for heading in headings:
        table.add_column(Text(heading), overflow="fold")
    lastsource = ""
    for source, setting, *values in dfdifferences.iter_rows():
        if source != lastsource:
            table.add_row(Text(source, style="bold"))
            lastsource = source
        # Text takes a value as it is, and rich reads "[[maybe_unused]]" in a str as markup
        table.add_row(Text(f"  {setting}"), *(Text(value) for value in values))
    Console(file=getattr(args, "productstream", None), width=width).print(table)


def print_model_comparison(args: argparse.Namespace, modelfolders: tuple[Path, Path]) -> None:
    """Print the settings that differ between two models, for a terminal or in the format of --output-format."""
    dfdifferences, lines = get_model_comparison(modelfolders)
    if args.output_format is None:
        print_product(args, "\n".join(lines))
        if dfdifferences.is_empty():
            print_product(args, "no differences")
        else:
            print_differences(args, dfdifferences)
        return
    # a JSON table holds the lines, and a script that reads another format needs a table with no other text
    if args.output_format != "json":
        for line in lines:
            print_detail(line)
    print_or_write_table(args, dfdifferences, None, lines)


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_modelpath(
        parser,
        positional=True,
        multiplepaths=True,
        default=[],
        helptext=(
            "The model folder, and an optional second model folder to compare the settings of two models. The default"
            " is the working folder"
        ),
    )
    parser.add_argument(
        "--alloptions",
        action="store_true",
        help=(
            "Give each option of artisoptions.h, and not only the physics options. A comparison of two models always"
            " compares each option"
        ),
    )
    addarg_output_format(
        parser,
        helptext=(
            "The format of the table of the differences between two models. Without this option, the command prints a"
            " table for a terminal"
        ),
    )


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Summarise an ARTIS model, or compare the settings of two models."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)
    modelfolders = [get_model_folder(modelpath) for modelpath in normalize_path_list(args.modelpath)]
    if len(modelfolders) > 2:
        exit_with_error(
            f"The command got {len(modelfolders)} model folders, and it takes one or two",
            "Give two model folders to compare them, e.g. `artistools describe modelA modelB`",
        )
    # get_model_summary turns a FileNotFoundError of each part into a line, thus a wrong folder must stop here
    for modelfolder in modelfolders:
        if not folder_is_artis_model(modelfolder):
            exit_with_error(
                f"'{modelfolder}' is not an ARTIS model folder",
                "An ARTIS model folder holds input.txt. Give a model folder, e.g. `artistools describe mymodel`",
            )
    if len(modelfolders) == 2:
        if modelfolders[0] == modelfolders[1]:
            exit_with_error(f"The two paths name the same model folder '{modelfolders[0]}'", "Give two models")
        print_model_comparison(args, (modelfolders[0], modelfolders[1]))
        return
    if args.output_format is not None:
        exit_with_error("--output-format applies to the table of two models", "Give a second model folder")
    print_product(args, "\n".join(get_model_summary(modelfolders[0], alloptions=args.alloptions)))
