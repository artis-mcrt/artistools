"""Read the log files of an ARTIS model, and summarise the messages, the ranks, and the time of each stage."""

__all__ = ("plot",)

from artistools.logs.core import get_archived_log_folder as get_archived_log_folder
from artistools.logs.core import get_folder_log_ranks as get_folder_log_ranks
from artistools.logs.core import get_log_summary as get_log_summary
from artistools.logs.core import get_log_summary_and_errors as get_log_summary_and_errors
from artistools.logs.core import get_logfiles as get_logfiles
from artistools.logs.core import get_logged_rank_count as get_logged_rank_count
from artistools.logs.core import get_logs_and_archive_error as get_logs_and_archive_error
from artistools.logs.core import get_logs_with_archive as get_logs_with_archive
from artistools.logs.core import LOG_ARCHIVE_NAME as LOG_ARCHIVE_NAME
from artistools.logs.core import RE_TIMESTEP as RE_TIMESTEP
from artistools.logs.core import read_time_taken as read_time_taken

# isort: split
from artistools.logs import corehours as corehours
from artistools.logs import logsummary as logsummary
from artistools.logs import plotlogfiles as plotlogfiles
from artistools.logs.plotlogfiles import main as plot
