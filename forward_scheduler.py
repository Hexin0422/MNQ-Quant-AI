
import sys
import time
import fcntl
import logging
import traceback

import pandas as pd
import pandas_market_calendars as mcal

from pathlib import Path
from contextlib import closing
from logging.handlers import RotatingFileHandler

from forward_data import (
    update_forward_data,
    load_latest_snapshot
)

from forward_v2 import (
    EXPERIMENT_ID,
    ENTRY_OFFSET,
    EXIT_OFFSET,
    MIN_LEAD_SECONDS,
    register
)

from forward_rollover import run as run_execution
from forward_contracts import plan_contract


from forward_evaluation import connect_readonly


# ==================================================
# 1. Scheduler configuration
# ==================================================

ROOT = Path(__file__).resolve().parent

SCHEDULER_DIR = (
    ROOT / "data/forward/scheduler"
)

SCHEDULER_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LOCK_PATH = (
    SCHEDULER_DIR / "scheduler.lock"
)

ATTEMPT_PATH = (
    SCHEDULER_DIR / "last_data_attempt"
)

LOG_PATH = (
    SCHEDULER_DIR / "scheduler.log"
)

DATA_RETRY_SECONDS = 1800

TIMEZONE = "America/Chicago"


# ==================================================
# 2. Logging
# ==================================================

logger = logging.getLogger(
    "MNQ_Forward_Scheduler"
)

logger.setLevel(logging.INFO)

formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s"
)

formatter.converter = time.gmtime

file_handler = RotatingFileHandler(
    LOG_PATH,
    maxBytes=2_000_000,
    backupCount=5,
    encoding="utf-8"
)

file_handler.setFormatter(formatter)

stream_handler = logging.StreamHandler(
    sys.stdout
)

stream_handler.setFormatter(formatter)

logger.addHandler(file_handler)

logger.addHandler(stream_handler)


# ==================================================
# 3. Determine latest eligible feature date
# ==================================================

def expected_feature_date():

    today = pd.Timestamp.now(
        tz=TIMEZONE
    ).normalize().tz_localize(None)

    calendar = mcal.get_calendar(
        "CME_Equity"
    )

    schedule = calendar.schedule(

        start_date=(
            today - pd.Timedelta(days=14)
        ).date(),

        end_date=(
            today + pd.Timedelta(days=21)
        ).date()

    )

    schedule.index = pd.DatetimeIndex(
        schedule.index
    ).normalize()

    # Match the conservative data pipeline:
    # exclude today's calendar date.

    completed = schedule.loc[
        schedule.index < today
    ]

    if completed.empty:

        raise RuntimeError(
            "No completed calendar session."
        )

    date = completed.index[-1]

    future = schedule.loc[
        schedule.index > date
    ]

    if len(future) < EXIT_OFFSET:

        raise RuntimeError(
            "Insufficient future sessions."
        )

    entry = future.iloc[
        ENTRY_OFFSET - 1
    ]["market_open"]

    exit_date = future.index[
        EXIT_OFFSET - 1
    ].date().isoformat()

    entry_date = future.index[
        ENTRY_OFFSET - 1
    ].date().isoformat()

    return date, entry, exit_date, entry_date


# ==================================================
# 4. Check existing prediction
# ==================================================

def already_registered(feature_date):

    with closing(connect_readonly()) as conn:

        row = conn.execute(
            """
            SELECT prediction_id
            FROM predictions
            WHERE experiment_id = ?
            AND feature_date = ?
            """,
            (
                EXPERIMENT_ID,
                feature_date
            )
        ).fetchone()

    return row is not None


# ==================================================
# 5. Data download frequency control
# ==================================================

def download_allowed():

    if not ATTEMPT_PATH.exists():

        return True

    elapsed = (
        time.time()
        - ATTEMPT_PATH.stat().st_mtime
    )

    return elapsed >= DATA_RETRY_SECONDS


# ==================================================
# 6. Update and register new prediction
# ==================================================

def update_predictions():

    date, entry, exit_date, entry_date = (
    expected_feature_date()
    )

    feature_date = (
        date.date().isoformat()
    )

    logger.info(
        "Expected feature date: %s",
        feature_date
    )

    # Prevent registration beyond
    # the locked contract expiry.

    try:

        contract = plan_contract(
            entry_date,
            exit_date
        )

    except (ValueError, RuntimeError) as exc:

        logger.warning(
            "Contract planning blocked: %s",
            exc
        )

        return

    logger.info(
        "Planned execution contract: %s",
        contract["entry_contract"]
    )
    if already_registered(feature_date):

        logger.info(
            "Prediction already registered. "
            "No new data download required."
        )

        return

    deadline = (
        entry
        - pd.Timedelta(
            seconds=MIN_LEAD_SECONDS
        )
    )

    if pd.Timestamp.now(tz="UTC") >= deadline:

        logger.warning(
            "Prediction deadline missed."
        )

        return

    if not download_allowed():

        logger.info(
            "Waiting for next data retry window."
        )

        return

    # Mark the attempt before network requests.
    ATTEMPT_PATH.touch()

    logger.info(
        "Updating forward market snapshot."
    )

    snapshot_path = update_forward_data()

    logger.info(
        "Snapshot saved: %s",
        snapshot_path
    )

    market, macro, metadata = (
        load_latest_snapshot()
    )

    actual_date = market.index.max()

    if actual_date != date:

        logger.warning(
            "Expected %s but received %s. "
            "Prediction deferred.",
            feature_date,
            actual_date.date()
        )

        return

    logger.info(
        "Registering prospective prediction."
    )

    registered = register()

    if registered:

        logger.info(
            "New forward prediction registered."
        )

    else:

        logger.warning(
            "Prediction registration skipped."
        )


# ==================================================
# 7. Run one scheduler cycle
# ==================================================

def run_cycle():

    logger.info("=" * 50)

    logger.info(
        "FORWARD SCHEDULER CYCLE START"
    )

    logger.info(
        "Experiment: %s",
        EXPERIMENT_ID
    )

    logger.info(
        "Chicago time: %s",
        pd.Timestamp.now(tz=TIMEZONE)
    )

    # Execution has priority over data updates.
    execution_ok = True

    try:

        run_execution()

        logger.info(
            "Execution cycle completed."
        )

    except Exception:

        execution_ok = False

        logger.error(
            "Execution cycle failed:\n%s",
            traceback.format_exc()
        )

    # Fail closed if execution or integrity
    # validation has failed.

    if not execution_ok:

        logger.warning(
            "Data registration suspended "
            "because execution failed."
        )

        return False

    try:

        update_predictions()

        logger.info(
            "Prediction update cycle completed."
        )

    except Exception:

        logger.error(
            "Prediction update failed:\n%s",
            traceback.format_exc()
        )

        return False

    logger.info(
        "FORWARD SCHEDULER CYCLE END"
    )

    return True


# ==================================================
# 8. Prevent concurrent scheduler instances
# ==================================================

def main():

    with open(LOCK_PATH, "a+") as lock:

        try:

            fcntl.flock(
                lock,
                fcntl.LOCK_EX | fcntl.LOCK_NB
            )

        except BlockingIOError:

            logger.info(
                "Another scheduler instance is active."
            )

            return True

        try:

            return run_cycle()

        finally:

            fcntl.flock(
                lock,
                fcntl.LOCK_UN
            )


# ==================================================
# 9. Main entry
# ==================================================

if __name__ == "__main__":

    success = main()

    sys.exit(
        0 if success else 1
    )
