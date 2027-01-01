"""Read the energy release of the beta decays (beta- and beta+) from the nucleosynthesis trajectories.

The script can also write the data to parquet files.
"""

import argparse
import math
import typing as t
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from artistools.atomic import get_elsymbol
from artistools.constants import amu_g
from artistools.constants import day_to_s
from artistools.constants import MEV_to_erg
from artistools.constants import Msun_to_g
from artistools.inputmodel.rprocess_from_trajectory import get_closest_network_timesteps
from artistools.inputmodel.rprocess_from_trajectory import get_network_timesteps_table
from artistools.inputmodel.rprocess_from_trajectory import get_trajectory_timestepfiles_nuc_abund
from artistools.inputmodel.rprocess_from_trajectory import get_trajectory_timesteps
from artistools.inputmodel.rprocess_from_trajectory import require_trajectory_columns
from artistools.misc import addarg_darkmode
from artistools.misc import addarg_data_output
from artistools.misc import addarg_figscale
from artistools.misc import addarg_legend
from artistools.misc import addarg_output
from artistools.misc import addarg_show
from artistools.misc import exit_with_error
from artistools.misc import get_file_identity
from artistools.misc import output_data
from artistools.misc import parallel_map
from artistools.misc import parse_cli_args
from artistools.misc import print_warning
from artistools.misc import read_wsv
from artistools.misc import time_days_arg
from artistools.misc import TIME_UNIT_HELP
from artistools.misc import write_parquet_atomic
from artistools.paths import get_path
from artistools.plottools import make_frame_figure
from artistools.plottools import save_figure
from artistools.plottools import set_legend

ARTIS_colors: t.Final = ("r", "g", "b", "m", "c", "orange")


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_legend(parser)
    addarg_darkmode(parser)
    addarg_show(parser)
    addarg_data_output(parser)
    parser.add_argument(
        "-trajectoryroot",
        "-trajroot",
        required=True,
        type=Path,
        help="The path to the nuclear network trajectory folder",
    )

    parser.add_argument(
        "-npz",
        default=None,
        type=Path,
        help="The path to the npz file which specifies the ejecta type of each trajectory",
    )

    parser.add_argument("-timemin", "-tmin", type=time_days_arg, default=0.1, help=f"Minimum time. {TIME_UNIT_HELP}")

    parser.add_argument("-timemax", "-tmax", type=time_days_arg, default=80.0, help=f"Maximum time. {TIME_UNIT_HELP}")

    parser.add_argument("-nsteps", type=int, default=64, help="The number of plot times from --timemin to --timemax")

    parser.add_argument(
        "-nucdata",
        default="hotokezaka",
        choices=["hotokezaka", "ensdf"],
        help="The nuclear data. The first use of ensdf downloads the data from nds.iaea.org",
    )

    parser.add_argument(
        "-yemax",
        type=float,
        default=0.52,
        help=(
            "The maximum electron fraction (Ye) of the highest bin. Without --npz, three bins divide the range from 0"
            " to this value equally. Only the plot of all the trajectories includes a larger Ye. The default is for the"
            " model sym-n1a6 of Just O., et al., 2023, ApJL, 951, L12, doi:10.3847/2041-8213/acdad2"
        ),
    )

    parser.add_argument(
        "--parquet",
        action="store_true",
        help="Prints output dictionaries of full Ye bins or ejecta components to parquet files",
    )

    parser.add_argument(
        "--nuclides",
        action="store_true",
        help="Add the contribution of each nuclide to the files of --parquet and --trajparquet",
    )

    parser.add_argument(
        "--trajparquet", action="store_true", help="Writes individual parquet files for all trajectories"
    )

    addarg_output(parser, kind="folder", default=Path(), helptext="Path for output PDF and parquet files")

    addarg_figscale(parser)


def append_electroncapture_betaplus_nuclei(df: pl.DataFrame, nuc_dataset: str) -> pl.DataFrame:
    """Append the electron capture and beta-plus decays, which the beta-minus data files do not cover."""
    data = {
        "A": [48, 48, 52, 56, 56, 57, 57],
        "Z": [23, 24, 25, 27, 28, 27, 28],
        "Q[MeV]": [4.015, 1.657, 4.711, 4.566, 2.136, 0.836, 3.264],
        # Egamma is Q - Eelec - Eneutrino
        "Egamma[MeV]": [2.919, 0.416, 3.600, 3.566, 1.728, 0.120, 1.928],
        "Eelec[MeV]": [0.147, 0.001365, 0.071, 0.122, 0.0, 0.0, 0.154],
        "Eneutrino[MeV]": [0.949, 1.240, 1.040, 0.878, 0.408, 0.716, 1.182],
        "tau[s]": [
            1991140.7543850502,
            111976.2182936378,
            696911.7289199209,
            9627378.69698784,
            757989.666170996,
            33872078.915524825,
            185103.5445262176,
        ],
    }

    new_rows = pl.DataFrame(data) if nuc_dataset == "Hotokezaka" else pl.DataFrame(data | {"source": ["ENSDF"] * 7})

    return pl.concat([df, new_rows], how="vertical_relaxed")


def set_zero_neutrino_energy_of_alpha_emitters(dfnuc: pl.DataFrame) -> pl.DataFrame:
    """Set the neutrino energy to zero for each nuclide with no beta-minus branch in alphadecays.txt.

    betaminusdecays.txt gives the neutrino energy as the remainder of the Q value. An alpha decay gives no neutrino,
    thus the remainder of such a nuclide is only the imbalance of the evaluated energies.
    """
    alpha_emitters = (
        pl
        .read_csv(
            get_path("datadir") / "alphadecays.txt",
            separator=" ",
            comment_prefix="#",
            has_header=False,
            new_columns=[
                "A",
                "Z",
                "branch_alpha",
                "branch_beta",
                "halflife[s]",
                "Q_alpha[MeV]",
                "Q_beta[MeV]",
                "E_alpha[MeV]",
                "Egamma[MeV]",
                "E_beta[MeV]",
            ],
            glob=False,
        )
        .filter(pl.col("branch_alpha") > 0.0, pl.col("branch_beta") == 0.0)
        .select(pl.col("A", "Z").cast(pl.Int64), only_alpha=pl.lit(value=True))
    )
    print("The neutrino energy is zero for each nuclide of alphadecays.txt that has no beta-minus branch")
    return (
        dfnuc
        .join(alpha_emitters, on=["A", "Z"], how="left", maintain_order="left")
        .with_columns(
            pl.when(pl.col("only_alpha")).then(0.0).otherwise(pl.col("Eneutrino[MeV]")).alias("Eneutrino[MeV]")
        )
        .drop("only_alpha")
    )


def get_nuc_data(nuc_dataset: t.Literal["Hotokezaka", "ENSDF"]) -> pl.DataFrame:
    """Return the decay energy per channel for every nuclide, from either the Hotokezaka or ENSDF dataset."""
    hotokezaka_betaminus = (
        pl
        .read_csv(
            get_path("datadir") / "betaminusdecays.txt",
            separator=" ",
            comment_prefix="#",
            has_header=False,
            new_columns=["A", "Z", "Q[MeV]", "Egamma[MeV]", "Eelec[MeV]", "Eneutrino[MeV]", "tau[s]"],
            glob=False,
        )
        .filter(pl.col("Q[MeV]") > 0.0)
        .with_columns(pl.col(pl.Int32).cast(pl.Int64))
        .pipe(set_zero_neutrino_energy_of_alpha_emitters)
    )
    if nuc_dataset == "Hotokezaka":
        return append_electroncapture_betaplus_nuclei(hotokezaka_betaminus, nuc_dataset)
    csvpath = Path(get_path("datadir"), "betaminusdecays_ensdf.txt")
    if not csvpath.exists():
        print("Collecting ENSDF data...")
        import urllib.request

        rows = []
        for hrow in hotokezaka_betaminus.iter_rows(named=True):
            atomic_number = hrow["Z"]
            A = hrow["A"]
            elsymb = get_elsymbol(atomic_number)
            print(f"Element: Z={atomic_number} {elsymb} A={A}")
            isot_str = f"{A}{elsymb.lower()}"
            request = urllib.request.Request(
                f"https://nds.iaea.org/relnsd/v1/data?fields=decay_rads&nuclides={isot_str}&rad_types=bm",
                headers={"User-Agent": "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:77.0) Gecko/20100101 Firefox/77.0"},
            )
            with urllib.request.urlopen(request) as response:  # ruff:ignore[suspicious-url-open-usage]
                dfnuc = pl.read_csv(response.read(), infer_schema_length=None)
            if "mean_energy" in dfnuc.columns:
                dfnuc = dfnuc.drop_nulls(subset="mean_energy")
            if dfnuc.height > 0:
                dfnuc = dfnuc.filter(pl.col("p_energy") == 0)
                if dfnuc.is_empty():
                    # a nuclide with no row must stay in the table, because the inner join in
                    # process_trajectory gives no decay power to a nuclide that the table does not hold
                    print(f"ENSDF gives no ground-state beta decay for Z={atomic_number} A={A}")
                    rows.append(hrow | {"source": "Hotokezaka"})
                    continue
                # a missing value poisons the derived quantities to NaN (visible in the written file)
                # instead of crashing on None or being silently skipped by the sums
                dfnuc = dfnuc.with_columns(
                    pl
                    .col("half_life_sec", "q", "intensity_beta", "mean_energy", "anti_nu_mean_energy")
                    .cast(pl.Float64)
                    .fill_null(math.nan)
                )
                tau_s = dfnuc["half_life_sec"].item(0) / math.log(2)
                Q_MeV = dfnuc["q"].item(0) / 1000
                E_elec = (dfnuc["intensity_beta"] * dfnuc["mean_energy"]).sum() / 100 / 1000
                E_nu = (dfnuc["intensity_beta"] * dfnuc["anti_nu_mean_energy"]).sum() / 100 / 1000
                E_gamma = Q_MeV - E_elec - E_nu
                rows.append({
                    "A": A,
                    "Z": atomic_number,
                    "Q[MeV]": Q_MeV,
                    "Egamma[MeV]": E_gamma,
                    "Eelec[MeV]": E_elec,
                    "Eneutrino[MeV]": E_nu,
                    "tau[s]": tau_s,
                    "source": "ENSDF",
                })
            else:
                print(f"No ENSDF data found for Z={atomic_number} A={A}")
                rows.append(hrow | {"source": "Hotokezaka"})

        with csvpath.open("w", encoding="utf-8") as f:
            f.writelines(("# Data from ENSDF database\n", "#\n# "))
            pl.DataFrame(rows).write_csv(f, separator=" ", include_header=True)
        print("Done!")

    ensdf_betaminus = pl.read_csv(
        csvpath,
        separator=" ",
        comment_prefix="#",
        has_header=False,
        new_columns=["A", "Z", "Q[MeV]", "Egamma[MeV]", "Eelec[MeV]", "Eneutrino[MeV]", "tau[s]", "source"],
        glob=False,
    )
    return append_electroncapture_betaplus_nuclei(ensdf_betaminus, nuc_dataset)


def get_plot_times_days(timemin_days: float, timemax_days: float, nsteps: int) -> npt.NDArray[np.float64]:
    """Return the plot times with equal logarithmic steps, and with the exact values of the two end times.

    np.logspace gives 10 ** log10(timemax), which can be larger than timemax in the last bit. Such a plot time is
    after a final network time that is equal to timemax, and it then has no network timestep.
    """
    return np.geomspace(timemin_days, timemax_days, nsteps, dtype=np.float64)


def get_nearest_network_timesteps(
    traj_root: Path, traj_ID: int, arr_t_day: npt.NDArray[np.floating]
) -> tuple[pl.DataFrame, npt.NDArray[np.bool_], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return the heating rows of a trajectory, and the mask, the row, and the abundance timestep of each plot time.

    The rows are those of heating.dat, with the Qdot of energy_thermo.dat where that file has the timestep. A
    plot time after the last network time has no network timestep, and its row is 0, thus an index with the
    rows is safe before the mask applies. The abundances come from the nearest timestep that has an abundance
    file, because the cache leaves out a corrupt file, and a test archive holds the file of one timestep
    alone. A trajectory with no heating row, or with no Qdot at a timestep that a plot time uses, raises
    FileNotFoundError, as a trajectory with no network data does.
    """
    dftimesteps = get_trajectory_timesteps(traj_root, traj_ID)
    require_trajectory_columns(dftimesteps, ("Qdot",), traj_root, traj_ID)
    # the Qdot of a heating row can be null, thus it comes from a join and not from the table of the rows
    dfheatingthermo = get_network_timesteps_table(traj_root, traj_ID, ("hbeta", "htot")).join(
        dftimesteps.select("nstep", "Qdot", "abundancefile"), on="nstep", how="left", maintain_order="left"
    )

    arr_networktime_s = dfheatingthermo["time_s"].to_numpy()
    arr_networktimedays = arr_networktime_s / day_to_s
    arr_heatingrow = np.array(
        [
            int(np.abs(arr_networktimedays - plottimedays).argmin()) if plottimedays <= arr_networktimedays[-1] else -1
            for plottimedays in arr_t_day
        ],
        dtype=np.int64,
    )
    hasnetworkstep = arr_heatingrow >= 0
    # Python evaluates both arguments of np.where before the mask, thus a plot time with no network step reads row 0
    arr_safeheatingrow = np.where(hasnetworkstep, arr_heatingrow, 0)
    arr_nstep = np.where(hasnetworkstep, dfheatingthermo["nstep"].to_numpy()[arr_safeheatingrow], -1)
    # a heating row that has an abundance file gives its own timestep. The search for the nearest timestep compares
    # the times in Float32, thus two early timesteps can be the same time there
    arr_abundancestep = arr_nstep.copy()
    hasfile = dfheatingthermo["abundancefile"].is_not_null().to_numpy()[arr_safeheatingrow]
    needsearch = hasnetworkstep & ~hasfile
    if needsearch.any():
        arr_abundancestep[needsearch] = get_closest_network_timesteps(
            traj_root, traj_ID, arr_networktime_s[arr_heatingrow[needsearch]]
        )

    # a null Qdot would make the sum over the trajectories NaN with no sign of the cause, thus the trajectory has no
    # network data at that plot time, e.g. its energy_thermo.dat ends before its heating.dat
    badsteps = (
        dfheatingthermo[arr_heatingrow[hasnetworkstep].tolist()].filter(pl.col("Qdot").is_null())["nstep"].to_list()
    )
    if badsteps:
        msg = (
            f"The trajectory of particle {traj_ID} has no Qdot value at timestep {badsteps[0]}, which a plot time uses"
        )
        raise FileNotFoundError(msg)

    substitutions = sorted({
        (int(nstep), int(abundancestep))
        for nstep, abundancestep in zip(arr_nstep, arr_abundancestep, strict=True)
        if nstep != abundancestep
    })
    if substitutions:
        # the user must see a change of the data source, because the substitute can be far from the timestep
        substitutiontext = ", ".join(f"{nstep} come from timestep {sub}" for nstep, sub in substitutions[:5])
        print_warning(
            f"Trajectory {traj_ID}: the abundances of timestep {substitutiontext}"
            f"{', ...' if len(substitutions) > 5 else ''}, because the timestep has no abundance file"
        )

    return dfheatingthermo, hasnetworkstep, arr_safeheatingrow, arr_abundancestep


def process_trajectory(
    nuc_data: pl.DataFrame,
    traj_root: Path | str,
    traj_masses_g: dict[int, float],
    arr_t_day: npt.NDArray[np.floating],
    nuclide_contrib: bool,
    traj_parquet_dir: Path | None,
    traj_ID: int,
) -> dict[str, npt.NDArray[np.floating]] | None:
    """Process a single trajectory to extract decay powers.

    Return None for a trajectory with no network data, which the sums then leave out, as comparetogsinetwork does.
    """
    traj_mass_grams = traj_masses_g[traj_ID]
    traj_root = Path(traj_root)
    try:
        dfheatingthermo, hasnetworkstep, arr_safeheatingrow, arr_abundancestep = get_nearest_network_timesteps(
            traj_root, traj_ID, arr_t_day
        )
    except FileNotFoundError as exc:
        print_warning(f"Trajectory {traj_ID} has no network data, thus the sums leave it out ({exc})")
        return None

    decay_powers: dict[str, npt.NDArray[np.floating]] = {
        key: np.zeros(len(arr_t_day))
        for key in ("abundweighted_nu", "abundweighted_elec", "abundweighted_gamma", "abundweighted_Qdot")
    }
    decay_powers |= {
        col: np.where(hasnetworkstep, dfheatingthermo[col].to_numpy()[arr_safeheatingrow], 0.0) * traj_mass_grams
        for col in ("hbeta", "htot", "Qdot")
    }
    decay_powers["timedays"] = np.array(arr_t_day)

    if nuclide_contrib:
        for A, Z in nuc_data.select("A", "Z").iter_rows():
            decay_powers[f"({A},{Z})_elec"] = np.zeros(len(arr_t_day))
            decay_powers[f"({A},{Z})_gam"] = np.zeros(len(arr_t_day))
            decay_powers[f"({A},{Z})_nu"] = np.zeros(len(arr_t_day))

    # two plot times can use the same network step, thus the code reads each file one time
    networksteps = sorted({int(nts) for nts in arr_abundancestep[hasnetworkstep]})
    if networksteps:
        dftrajnucabund, _networktimes = get_trajectory_timestepfiles_nuc_abund(
            traj_root=traj_root, particleid=traj_ID, abundancefiles=[f"nz-plane{nts:05d}" for nts in networksteps]
        )

        assert np.bincount(dftrajnucabund["fileindex"].to_numpy(), minlength=len(networksteps)).min() > 100

        pldf_all = (
            dftrajnucabund
            .lazy()
            .filter(pl.col("massfrac") > 0.0)
            .with_columns([
                pl.col("fileindex").replace_strict(range(len(networksteps)), networksteps).alias("nstep"),
                pl.col(pl.Int32).cast(pl.Int64),
                (pl.col("Z") + pl.col("N")).alias("A"),
                (pl.col("massfrac") * traj_mass_grams / ((pl.col("Z") + pl.col("N")) * amu_g)).alias("num_nuc"),
            ])
            .join(nuc_data.lazy(), on=("Z", "A"), how="inner", maintain_order="left")
            .with_columns([(pl.col("num_nuc") / pl.col("tau[s]")).alias("N_dot")])
            .with_columns([
                (pl.col("N_dot") * pl.col("Eneutrino[MeV]") * MEV_to_erg).alias("eps_nu"),
                (pl.col("N_dot") * pl.col("Eelec[MeV]") * MEV_to_erg).alias("eps_elec"),
                (pl.col("N_dot") * pl.col("Egamma[MeV]") * MEV_to_erg).alias("eps_gamma"),
                (pl.col("N_dot") * pl.col("Q[MeV]") * MEV_to_erg).alias("eps_tot"),
            ])
            .collect()
        )

        # global_sums has one row for each plot time that has a network step, in the order of plottimesteps_with_network
        plottimesteps_with_network = np.flatnonzero(hasnetworkstep)
        global_sums = (
            pldf_all
            .group_by("nstep")
            .agg(
                abundweighted_nu=pl.sum("eps_nu"),
                abundweighted_elec=pl.sum("eps_elec"),
                abundweighted_gamma=pl.sum("eps_gamma"),
                abundweighted_Qdot=pl.sum("eps_tot"),
            )
            .join(
                pl.DataFrame({"nstep": arr_abundancestep[hasnetworkstep]}, schema={"nstep": pl.Int64}),
                on="nstep",
                how="right",
                maintain_order="right",
            )
            .fill_null(0.0)
        )
        for col in ("abundweighted_nu", "abundweighted_elec", "abundweighted_gamma", "abundweighted_Qdot"):
            decay_powers[col][plottimesteps_with_network] = global_sums[col].to_numpy()

        if nuclide_contrib:
            plottimesteps_of_nstep: dict[int, list[int]] = {}
            for plottimestep in plottimesteps_with_network.tolist():
                plottimesteps_of_nstep.setdefault(int(arr_abundancestep[plottimestep]), []).append(plottimestep)
            grouped = pldf_all.group_by("nstep", "A", "Z").agg(
                pl.sum("eps_elec").alias("eps_elec"),
                pl.sum("eps_gamma").alias("eps_gamma"),
                pl.sum("eps_nu").alias("eps_nu"),
            )
            for nstep, A, Z, Qe, Qg, Qn in grouped.select(
                "nstep", "A", "Z", "eps_elec", "eps_gamma", "eps_nu"
            ).iter_rows():
                plottimesteps = plottimesteps_of_nstep[nstep]
                decay_powers[f"({A},{Z})_elec"][plottimesteps] = Qe
                decay_powers[f"({A},{Z})_gam"][plottimesteps] = Qg
                decay_powers[f"({A},{Z})_nu"][plottimesteps] = Qn

    if traj_parquet_dir is not None:
        traj_df = pl.DataFrame(decay_powers)

        # perform time interpolation to prevent effects from low trajectory time grid resolution
        value_cols = [c for c in traj_df.columns if c != "timedays"]
        last_row = traj_df.tail(1)
        main = traj_df.slice(0, traj_df.height - 1).with_columns([
            pl
            .when(pl.col(c) == pl.col(c).shift())
            .then(None)
            .otherwise(pl.col(c))
            .interpolate_by("timedays")
            .forward_fill()
            .backward_fill()
            .alias(c)
            for c in value_cols
        ])
        traj_df = pl.concat([main, last_row])
        traj_df = traj_df.fill_null(0.0).fill_nan(0.0)

        # an output file overwrites whatever a previous run left at the path
        trajparquetpath = traj_parquet_dir / f"decay_powers_{traj_ID}.parquet"
        write_parquet_atomic(traj_df, trajparquetpath, replaces=get_file_identity(trajparquetpath))
    return decay_powers


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Comparison to constant beta decay splitup factors."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    nuc_dataset = "Hotokezaka" if args.nucdata == "hotokezaka" else "ENSDF"

    Ye_bins = [
        ("all", 0.0, float("inf")),
        ("low", 0.0, args.yemax / 3),
        ("mid", args.yemax / 3, args.yemax * 2 / 3),
        ("high", args.yemax * 2 / 3, args.yemax),
    ]
    # a Ye on the boundary of two bins goes to the upper bin alone. Both ends closed summed it in the two bins
    closed_of_bin: dict[str, t.Literal["left", "both"]] = {"all": "both", "low": "left", "mid": "left", "high": "both"}

    trajids_of_ejectastate: dict[str | int, set[int]] = {}
    if args.npz:
        npz_dict = np.load(args.npz)
        npz_idcs = np.asarray(npz_dict["idx"])
        npz_types = np.asarray(npz_dict["state"])
        trajids_of_ejectastate = {state: set(npz_idcs[npz_types == state].tolist()) for state in (-1, 0, 1)}

    nuc_data = get_nuc_data(nuc_dataset)
    print("The total decay power sums the tabulated Q values times the decay rates of the nuclides.")
    if nuc_dataset == "Hotokezaka":
        print("Q in betaminusdecays.txt includes all branches. The particle fractions exclude alpha particles.")
    parquet_dir: Path | None = None
    if args.parquet or args.trajparquet:
        parquet_dir = Path(args.outputfile) / "parquet"
        parquet_dir.mkdir(parents=True, exist_ok=True)
        print(f"Writing parquet files to '{parquet_dir}'.")
    assert nuc_data.height == nuc_data.unique(("Z", "A")).height

    arr_t_day = get_plot_times_days(args.timemin, args.timemax, args.nsteps)

    summarypath = Path(args.trajectoryroot, "summary-all.dat")
    traj_summ_data = read_wsv(summarypath, comment_prefix="#", header_from_comment=True)
    if "Ye" not in traj_summ_data.collect_schema().names():
        msg = f"{summarypath} has no Ye column. The first line must be a header line that starts with #."
        raise ValueError(msg)

    # the sums with --npz take every trajectory that stays, thus a null, NaN, or negative Ye must go here
    traj_summ_data = traj_summ_data.filter(pl.col("Ye").is_between(0.0, math.inf))

    print(traj_summ_data)

    traj_ids = traj_summ_data["Id"].to_list()

    traj_masses_g = {int(trajid): mass * Msun_to_g for trajid, mass in traj_summ_data[["Id", "Mass"]].to_numpy()}

    alltraj_decay_powers: list[dict[str, npt.NDArray[np.floating]] | None] = parallel_map(
        partial(
            process_trajectory,
            nuc_data,
            args.trajectoryroot,
            traj_masses_g,
            arr_t_day,
            args.nuclides,
            parquet_dir if args.trajparquet else None,
        ),
        traj_ids,
        chunksize=2,
        desc="Processing trajectories",
        unit="traj",
        smoothing=0.0,
    )

    print()

    decay_powers_of_traj = {
        traj_id: trajdata
        for traj_id, trajdata in zip(traj_ids, alltraj_decay_powers, strict=True)
        if trajdata is not None
    }
    if not decay_powers_of_traj:
        exit_with_error(f"No trajectory of {summarypath} has network data")
    decay_power_keys = [key for key in next(iter(decay_powers_of_traj.values())) if key != "timedays"]

    ejectatypes = (("all", "any"), ("dyn", -1), ("hmns", 0), ("torus", 1))
    for (Ye_label, Ye_lower, Ye_upper), (ejectaname, ejectastate) in zip(Ye_bins, ejectatypes, strict=True):
        if args.npz:
            filelabel = labelfull = ejectaname
            selected_traj_ids = set(traj_ids)
            if ejectastate != "any":
                selected_traj_ids &= trajids_of_ejectastate[ejectastate]
        else:
            filelabel = Ye_label
            labelfull = f"Ye [{Ye_lower}, {Ye_upper}]" if math.isfinite(Ye_upper) else "all Ye"
            print(f"Processing Ye bin {Ye_label}... Ye: [{Ye_lower}, {Ye_upper}]")
            isinbin = pl.col("Ye").is_between(Ye_lower, Ye_upper, closed=closed_of_bin[Ye_label])
            selected_traj_ids = set(traj_summ_data.filter(isinbin)["Id"].to_list())
        print(f" {len(selected_traj_ids)} trajectories selected")

        selectedtrajdata = [
            trajdata for traj_id, trajdata in decay_powers_of_traj.items() if traj_id in selected_traj_ids
        ]
        # a sum of no trajectory gives zero rates, and the ratios of the plot then divide zero by zero
        if not selectedtrajdata:
            print_warning(f"No trajectory of {labelfull} has network data")
            continue
        decay_powers: dict[str, npt.NDArray[np.floating]] = {
            k: sum((trajdata[k] for trajdata in selectedtrajdata), start=np.zeros_like(arr_t_day))
            for k in decay_power_keys
        }
        decay_powers["timedays"] = np.array(arr_t_day)

        decay_powers["abundweighted_gammanuelec"] = (
            decay_powers["abundweighted_gamma"] + decay_powers["abundweighted_nu"] + decay_powers["abundweighted_elec"]
        )

        if args.parquet:
            assert parquet_dir is not None
            traj_set_df = pl.DataFrame(decay_powers)
            # an output file overwrites whatever a previous run left at the path
            setparquetpath = parquet_dir / f"decay_powers_{labelfull}.parquet"
            write_parquet_atomic(traj_set_df, setparquetpath, replaces=get_file_identity(setparquetpath))

        plot_decay_powers(
            args,
            decay_powers,
            labelfull,
            outfilepath=args.outputfile / f"beta_release_ratios_tot_{nuc_dataset}_Ye{filelabel}.pdf",
        )


def plot_decay_powers(
    args: argparse.Namespace, decay_powers: dict[str, npt.NDArray[np.floating]], labelfull: str, outfilepath: Path
) -> None:
    """Plot the split of the decay power into gamma rays, electrons, and neutrinos, and the total rate."""
    arr_t_day = decay_powers["timedays"]
    fig, axesgrid = make_frame_figure(args, rows=2, aspect=0.913)
    axes = axesgrid[:, 0]
    ax0 = axes[0]
    # the column, the energy fraction of the reference lines, the colour, and the label of each particle
    particles = (
        ("gamma", 0.45, ARTIS_colors[2], r"$\gamma$"),
        ("elec", 0.20, ARTIS_colors[0], r"$e^{-}$"),
        ("nu", 0.35, ARTIS_colors[1], r"$\nu$"),
    )
    fractions = {
        particle: decay_powers[f"abundweighted_{particle}"] / decay_powers["abundweighted_gammanuelec"]
        for particle, *_ in particles
    }
    for _, barnesfraction, colour, label in particles:
        ax0.axhline(y=barnesfraction, color=colour, linestyle="dotted", label=f"Barnes+16 {label}")
    for particle, _, colour, label in particles:
        ax0.plot(arr_t_day, fractions[particle], color=colour, linestyle="-", label=f"{labelfull}, {label}")
    ax0.set_ylabel(r"Fraction of the power in $\gamma$, $e^{-}$ and $\nu$")
    ax1 = axes[1]
    ax1.plot(arr_t_day, decay_powers["Qdot"], linestyle="-", linewidth=3, label=f"{labelfull}, network power")
    ax1.plot(
        arr_t_day,
        decay_powers["abundweighted_gammanuelec"],
        linestyle="-",
        linewidth=2,
        label=f"{labelfull}, power from electrons, gamma rays and neutrinos",
    )
    ax1.plot(
        arr_t_day,
        decay_powers["abundweighted_Qdot"],
        linestyle="-",
        label=f"{labelfull}, total decay power from abundances",
    )
    ax1.set_ylabel("Energy release rate [erg/s]")
    ax1.set_yscale("log")
    for ax in axes:
        set_legend(ax, args)
        ax.set_xscale("log")
    axes[-1].set_xlabel("Time [days]")

    output_data(
        args,
        {
            "": pl.DataFrame({
                "time_days": arr_t_day,
                "gamma_fraction": fractions["gamma"],
                "electron_fraction": fractions["elec"],
                "neutrino_fraction": fractions["nu"],
                "Qdot": decay_powers["Qdot"],
                "abundweighted_gammanuelec": decay_powers["abundweighted_gammanuelec"],
                "abundweighted_Qdot": decay_powers["abundweighted_Qdot"],
            })
        },
        outfilepath,
    )
    save_figure(fig, outfilepath, args=args)
