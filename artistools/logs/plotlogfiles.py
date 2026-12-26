"""Plot per-rank stage durations from ARTIS log files."""

import argparse
import typing as t
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from artistools.logs.core import get_archived_log_folder
from artistools.logs.core import get_logs_with_archive
from artistools.logs.core import LOG_ARCHIVE_NAME
from artistools.logs.core import read_archived_logs
from artistools.logs.core import read_time_taken
from artistools.misc import add_help_note
from artistools.misc import addarg_darkmode
from artistools.misc import addarg_data_output
from artistools.misc import addarg_legend
from artistools.misc import addarg_modelpath
from artistools.misc import addarg_output
from artistools.misc import addarg_show
from artistools.misc import exit_with_error
from artistools.misc import format_frame_path
from artistools.misc import format_range_list
from artistools.misc import get_filename_part
from artistools.misc import get_model_folder
from artistools.misc import get_model_logname
from artistools.misc import get_model_name
from artistools.misc import make_output_folder
from artistools.misc import natural_sort_key
from artistools.misc import normalize_path_list
from artistools.misc import open_file
from artistools.misc import output_data
from artistools.misc import parse_cli_args
from artistools.misc import print_saved
from artistools.misc import raise_if_frame_paths_repeat
from artistools.plottools import apply_darkmode
from artistools.plottools import make_frame_figure
from artistools.plottools import set_legend

defaultoutputfile = "plotlogfiles_{modelname}.pdf"


def get_time_taken_table(dfdrawnlines: Sequence[pl.DataFrame]) -> pl.DataFrame:
    """Return one row for each timestep and mpi rank, with one column of seconds for each stage.

    A stage that has no time for a rank or a timestep gives a null value.
    """
    if not dfdrawnlines:
        return pl.DataFrame()
    return (
        pl
        .concat(dfdrawnlines)
        .with_columns(stage=pl.col("stage") + "_s")
        .pivot(on="stage", index=["timestep", "mpirank"], values="time_s")
        .sort(["timestep", "mpirank"])
    )


def select_job_of_each_timestep(
    timesofjobs: Sequence[dict[str, dict[int, dict[int, float]]]],
) -> dict[str, dict[int, dict[int, float]]]:
    """Return the times of one job for each timestep, from the result of read_time_taken for each job.

    A restart repeats a timestep of the job before it, and it can have a different number of ranks. The times of two
    jobs in one figure would show a difference between the ranks that no job had. A job that stopped early gives the
    timestep only for a part of its ranks. Thus the function selects the job with the most times, or the first of them.
    """
    timecounts: dict[int, dict[int, int]] = {}
    for jobindex, timesofstage in enumerate(timesofjobs):
        for timesofrank_of_timestep in timesofstage.values():
            for timestep, timesofrank in timesofrank_of_timestep.items():
                countofjob = timecounts.setdefault(timestep, {})
                countofjob[jobindex] = countofjob.get(jobindex, 0) + len(timesofrank)
    if repeatedtimesteps := sorted(timestep for timestep, countofjob in timecounts.items() if len(countofjob) > 1):
        print(
            f"More than one job has the timesteps {format_range_list(repeatedtimesteps)}. Each plot shows the job with"
            " the most times, or the first of them"
        )

    timetaken: dict[str, dict[int, dict[int, float]]] = {}
    for timestep, countofjob in timecounts.items():
        # max gives the first job of those with the same count
        selectedjob = max(countofjob, key=countofjob.__getitem__)
        for stage, timesofrank_of_timestep in timesofjobs[selectedjob].items():
            if timestep in timesofrank_of_timestep:
                timetaken.setdefault(stage, {})[timestep] = timesofrank_of_timestep[timestep]
    return timetaken


def read_model_time_taken(modelfolder: Path) -> dict[str, dict[int, dict[int, float]]]:
    """Return the times of the stages of each rank, as read_time_taken does, from the logs and the log archive.

    After the last timestep, tar_rm_logs.sh of ARTIS puts the logs into logfiles.tar.zst and keeps only the log of
    rank 0 in each job folder.
    """
    logfiles, archivedlogs = get_logs_with_archive(modelfolder, None)
    logsoffolder: dict[Path, list[Path | tuple[str, bytes]]] = {}
    for logfile in logfiles:
        logsoffolder.setdefault(logfile.parent, []).append(logfile)
    if archivedlogs:
        for logname, logbytes in read_archived_logs(modelfolder / LOG_ARCHIVE_NAME, archivedlogs):
            logsoffolder.setdefault(get_archived_log_folder(modelfolder, logname), []).append((logname, logbytes))
    # the model folder comes last, as in find_logs
    folders = sorted(logsoffolder, key=lambda folder: (folder == modelfolder, natural_sort_key(folder)))
    return select_job_of_each_timestep([read_time_taken(logsoffolder[folder]) for folder in folders])


def make_plot(
    logfiledict: dict[str, dict[int, dict[int, float]]],
    outputfile: Path | str,
    modelname: str = "",
    modellogname: str = "",
    *,
    args: argparse.Namespace,
) -> None:
    """Write one page per timestep of stage duration versus mpi rank to a multi-page PDF."""
    makestable = getattr(args, "print_data", False) or getattr(args, "write_data", False)
    dfdrawnlines: list[pl.DataFrame] = []

    # plot every timestep that has data for at least one stage, so a log format
    # missing one stage entirely still yields plots of the others
    timesteps = sorted(set().union(*(set(bytimestep) for bytimestep in logfiledict.values())))
    if not timesteps:
        print(f"No timing data found in the log files of {modellogname or modelname}")
        # the empty table replaces the file of an earlier run, thus that file cannot seem to hold the data of this run
        output_data(args, {"": get_time_taken_table([])}, outputfile)
        return

    # the PDF backend loads fontTools, which only this part of the command needs
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(outputfile) as pdf:
        for timestep in timesteps:
            fig, axesgrid = make_frame_figure()
            axis = axesgrid[0][0]
            for stage, bytimestep in logfiledict.items():
                if timestep not in bytimestep:
                    continue
                mpirank, timetaken = zip(*sorted(bytimestep[timestep].items()), strict=True)
                # matplotlib draws nothing for a line of one point, e.g. for a run of one rank
                axis.plot(mpirank, timetaken, label=stage, marker="o" if len(mpirank) == 1 else None)
                if makestable:
                    dfdrawnlines.append(
                        pl.DataFrame(
                            {"mpirank": mpirank, "time_s": timetaken},
                            schema={"mpirank": pl.Int64, "time_s": pl.Float64},
                        ).select(
                            pl.lit(timestep, dtype=pl.Int64).alias("timestep"), pl.lit(stage).alias("stage"), pl.all()
                        )
                    )
            axis.set_xlabel("mpi rank")
            axis.set_ylabel("Time [s]")
            axis.set_title(f"{modelname} timestep {timestep}" if modelname else f"timestep {timestep}")
            set_legend(axis, args)
            # save_figure holds these rules for a figure of its own, and this pdf writes its own pages
            # without --darkmode, the transparency of the matplotlib configuration applies
            darkkwargs = {"transparent": apply_darkmode(fig, "pdf")} if getattr(args, "darkmode", False) else {}
            if getattr(args, "show", False):
                plt.show()
            pdf.savefig(fig, bbox_inches="tight", pad_inches=0.02, **darkkwargs)
            plt.close(fig)

    print_saved(outputfile)
    if getattr(args, "open", False):
        open_file(outputfile)
    output_data(args, {"": get_time_taken_table(dfdrawnlines)}, outputfile)


def get_model_output_files(outputfile: Path | str, modelnames: Sequence[str]) -> list[str]:
    """Return the path of the file of each model.

    The function stops with an error if two models get the same path, or if a path does not end with .pdf.
    """
    if len(modelnames) > 1 and "{" not in str(outputfile):
        exit_with_error(
            f"The output file {outputfile} has no field, thus each model would replace the file of the model before it",
            "Give a name with the field {modelname}, e.g. -o plotlogfiles_{modelname}.pdf",
        )
    # {0} is the field of the earlier default name
    names = [get_filename_part(name) for name in modelnames]
    modeloutputfiles = [format_frame_path(outputfile, name, modelname=name) for name in names]
    raise_if_frame_paths_repeat(
        modeloutputfiles,
        "Two models have the same name. Plot each model with its own command, or give each model a different name in"
        " the plotlabel.txt of its model folder",
    )
    # make_plot writes PDF data to each name, thus a different suffix would name the format incorrectly
    if otherformats := [path for path in modeloutputfiles if Path(path).suffix.lower() != ".pdf"]:
        msg = (
            f"'{Path(otherformats[0]).name}' does not name a PDF file, and plotlogfiles writes one PDF file with a page"
            " for each timestep"
        )
        # the output argument reads a new name with a dot as a file, e.g. -o results.v2/
        helptext = "Give a name that ends with .pdf, or a folder. The name of a new folder must have no dot"
        raise add_help_note(ValueError(msg), helptext)

    return modeloutputfiles


def addargs(parser: argparse.ArgumentParser) -> None:
    """Add arguments to an argparse parser object."""
    addarg_legend(parser)
    addarg_darkmode(parser)
    addarg_modelpath(
        parser, positional=True, multiplepaths=True, default=[], helptext="Paths of the ARTIS models with log files"
    )
    addarg_output(
        parser,
        kind="file",
        defaultname=defaultoutputfile,
        helptext="Filename for the PDF file. The field {modelname} gives the name of each model",
    )
    addarg_show(parser)
    addarg_data_output(parser)


def main(args: argparse.Namespace | None = None, argsraw: Sequence[str] | None = None, **kwargs: t.Any) -> None:
    """Plot durations from log files."""
    args = parse_cli_args(addargs, __doc__, args, argsraw, kwargs)

    modelpaths = normalize_path_list(args.modelpath)
    modelnames = [get_model_name(modelpath) for modelpath in modelpaths]
    modeloutputfiles = get_model_output_files(args.outputfile, modelnames)
    for modelpath, modelname, modeloutputfile in zip(modelpaths, modelnames, modeloutputfiles, strict=True):
        make_output_folder(Path(modeloutputfile).parent, "needs")
        make_plot(
            read_model_time_taken(get_model_folder(modelpath)),
            outputfile=modeloutputfile,
            modelname=modelname,
            modellogname=get_model_logname(modelpath),
            args=args,
        )
