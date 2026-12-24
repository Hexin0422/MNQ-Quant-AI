
import json
import hashlib
import tempfile
import numpy as np
import pandas as pd
import yfinance as yf

from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from uuid import uuid4


# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path(__file__).resolve().parent

RAW_DIR = ROOT / "data" / "raw"

FORWARD_DIR = ROOT / "data" / "forward"

SNAPSHOT_DIR = FORWARD_DIR / "snapshots"

MARKET_TICKER = "MNQ=F"

MACRO_TICKERS = {
    "VIX": "^VIX",
    "TNX": "^TNX",
    "DXY": "DX-Y.NYB"
}

EXCHANGE_TZ = ZoneInfo("America/Chicago")

OVERLAP_DAYS = 14

MARKET_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]


# ==================================================
# 2. Utility functions
# ==================================================

def utc_now():

    return datetime.now(timezone.utc).isoformat()


def fingerprint(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def normalize_dates(df):

    df = df.copy()

    df.index = pd.DatetimeIndex(
        pd.to_datetime(df.index)
    )

    if df.index.tz is not None:

        df.index = df.index.tz_localize(None)

    df.index = df.index.normalize()

    df.index.name = "Date"

    df = df.sort_index()

    if df.index.has_duplicates:

        raise ValueError(
            "Duplicate dates detected."
        )

    return df


def read_history(path):

    df = pd.read_csv(
        path,
        parse_dates=["Date"],
        index_col="Date"
    )

    return normalize_dates(df)


# ==================================================
# 3. Download market data
# ==================================================

def download_daily(ticker, start, end):

    print(
        f"Downloading {ticker}...",
        flush=True
    )

    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=False,
        multi_level_index=False,
        progress=False,
        threads=False,
        timeout=30
    )

    if df is None or df.empty:

        raise RuntimeError(
            f"No data returned for {ticker}."
        )

    df = normalize_dates(df)

    df = df.loc[
        (df.index >= pd.Timestamp(start))
        & (df.index < pd.Timestamp(end))
    ]

    if df.empty:

        raise RuntimeError(
            f"No eligible observations for {ticker}."
        )

    return df


# ==================================================
# 4. Market data validation
# ==================================================

def validate_market(df):

    missing = [
        c for c in MARKET_COLUMNS
        if c not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing market columns: {missing}"
        )

    if df.empty:

        raise ValueError(
            "Market dataset is empty."
        )

    values = df[MARKET_COLUMNS].apply(
        pd.to_numeric,
        errors="raise"
    )

    if not np.isfinite(
        values.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Invalid or missing market values."
        )

    prices = [
        "Open",
        "High",
        "Low",
        "Close"
    ]

    if (values[prices] <= 0).any().any():

        raise ValueError(
            "Non-positive market prices."
        )

    if (values["Volume"] < 0).any():

        raise ValueError(
            "Negative trading volume."
        )

    if (
        values["High"]
        < values[["Open", "Close", "Low"]].max(axis=1)
    ).any():

        raise ValueError(
            "Invalid daily high prices."
        )

    if (
        values["Low"]
        > values[["Open", "Close", "High"]].min(axis=1)
    ).any():

        raise ValueError(
            "Invalid daily low prices."
        )

    if df.index.has_duplicates:

        raise ValueError(
            "Duplicate market dates."
        )

    if not df.index.is_monotonic_increasing:

        raise ValueError(
            "Market dates are not sorted."
        )

    return True


# ==================================================
# 5. Detect historical data revisions
# ==================================================

def detect_revisions(history, downloaded, columns):

    overlap = history.index.intersection(
        downloaded.index
    )

    records = []

    for date in overlap:

        for column in columns:

            if (
                column not in history.columns
                or column not in downloaded.columns
            ):

                continue

            old = history.loc[date, column]
            new = downloaded.loc[date, column]

            if pd.isna(old) or pd.isna(new):

                continue

            if not np.isclose(
                float(old),
                float(new),
                rtol=1e-8,
                atol=1e-8
            ):

                records.append({
                    "Date": date.date().isoformat(),
                    "Column": column,
                    "Original": float(old),
                    "Downloaded": float(new)
                })

    return records


# ==================================================
# 6. Preserve frozen historical observations
# ==================================================

def merge_forward(history, downloaded):

    historical_end = history.index.max()

    new_rows = downloaded.loc[
        downloaded.index > historical_end
    ].copy()

    combined = pd.concat(
        [history, new_rows]
    ).sort_index()

    if combined.index.has_duplicates:

        raise ValueError(
            "Duplicate dates after merging."
        )

    return combined, new_rows


# ==================================================
# 7. Forward data update
# ==================================================

def update_forward_data():

    print("=" * 60)
    print("MNQ FORWARD DATA PIPELINE")
    print("=" * 60)

    started_at = utc_now()

    historical_market_path = (
        RAW_DIR / "MNQ_daily.csv"
    )

    historical_macro_path = (
        RAW_DIR / "macro_daily.csv"
    )

    original_hashes = {
        "market": fingerprint(
            historical_market_path
        ),
        "macro": fingerprint(
            historical_macro_path
        )
    }

    historical_market = read_history(
        historical_market_path
    )

    historical_macro = read_history(
        historical_macro_path
    )

    validate_market(historical_market)

    market_end = historical_market.index.max()

    macro_end = historical_macro.index.max()

    # Conservative date exclusion.
    # Today's Chicago calendar date is excluded.
    cutoff = pd.Timestamp(
        datetime.now(EXCHANGE_TZ).date()
    )

    start = (
        min(market_end, macro_end)
        - pd.Timedelta(days=OVERLAP_DAYS)
    ).date().isoformat()

    end = cutoff.date().isoformat()

    if market_end >= cutoff or macro_end >= cutoff:

        raise ValueError(
            "Historical data reaches the excluded date."
        )

    print("\nOriginal market end:", market_end.date())
    print("Original macro end:", macro_end.date())
    print("Download start:", start)
    print("Exclusive date cutoff:", end)

    # Download daily MNQ observations
    new_market = download_daily(
        MARKET_TICKER,
        start,
        end
    )

    validate_market(new_market)

    market_revisions = detect_revisions(
        historical_market,
        new_market,
        MARKET_COLUMNS
    )

    market, market_added = merge_forward(
        historical_market,
        new_market
    )

    validate_market(market)

    # Download macroeconomic observations
    macro_series = []

    for name, ticker in MACRO_TICKERS.items():

        downloaded = download_daily(
            ticker,
            start,
            end
        )

        series = pd.to_numeric(
            downloaded["Close"],
            errors="raise"
        ).replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna().rename(name)

        if series.empty:

            raise RuntimeError(
                f"No valid macro values for {name}."
            )

        macro_series.append(series)

    new_macro = pd.concat(
        macro_series,
        axis=1
    ).sort_index()

    new_macro.index.name = "Date"

    macro_revisions = detect_revisions(
        historical_macro,
        new_macro,
        list(MACRO_TICKERS)
    )

    macro, macro_added = merge_forward(
        historical_macro,
        new_macro
    )

    if market.index.max() >= cutoff:

        raise ValueError(
            "Market data exceeds allowed cutoff."
        )

    if macro.index.max() >= cutoff:

        raise ValueError(
            "Macro data exceeds allowed cutoff."
        )

    # Verify that historical source files are unchanged
    assert fingerprint(
        historical_market_path
    ) == original_hashes["market"]

    assert fingerprint(
        historical_macro_path
    ) == original_hashes["macro"]

    # ==================================================
    # 8. Save independent data snapshot
    # ==================================================

    snapshot_id = (
        datetime.now(timezone.utc)
        .strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid4().hex[:8]
    )

    SNAPSHOT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    destination = SNAPSHOT_DIR / snapshot_id

    with tempfile.TemporaryDirectory(
        dir=SNAPSHOT_DIR
    ) as temporary:

        staging = Path(temporary)

        market_path = staging / "MNQ_daily.csv"

        macro_path = staging / "macro_daily.csv"

        market.to_csv(market_path)

        macro.to_csv(macro_path)

        revision_columns = [
            "Date",
            "Column",
            "Original",
            "Downloaded"
        ]

        pd.DataFrame(
            market_revisions,
            columns=revision_columns
        ).to_csv(
            staging / "market_revisions.csv",
            index=False
        )

        pd.DataFrame(
            macro_revisions,
            columns=revision_columns
        ).to_csv(
            staging / "macro_revisions.csv",
            index=False
        )

        metadata = {

            "snapshot_id": snapshot_id,

            "download_started_utc": started_at,

            "download_completed_utc": utc_now(),

            "source": "Yahoo Finance via yfinance",

            "instrument": MARKET_TICKER,

            "macro_tickers": MACRO_TICKERS,

            "frequency": "Daily",

            "exclusive_date_cutoff": end,

            "cutoff_timezone": "America/Chicago",

            "historical_market_end":
                market_end.date().isoformat(),

            "historical_macro_end":
                macro_end.date().isoformat(),

            "latest_market_date":
                market.index.max().date().isoformat(),

            "latest_macro_date":
                macro.index.max().date().isoformat(),

            "market_observations": len(market),

            "macro_observations": len(macro),

            "new_market_rows": len(market_added),

            "new_macro_rows": len(macro_added),

            "historical_market_revisions":
                len(market_revisions),

            "historical_macro_revisions":
                len(macro_revisions),

            "original_data_hashes": original_hashes,

            "snapshot_hashes": {

                "market": fingerprint(market_path),

                "macro": fingerprint(macro_path)

            },

            "registered_predictions": 0,

            "status": "DATA_SNAPSHOT_ONLY"

        }

        with open(
            staging / "metadata.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4,
                allow_nan=False
            )

        # Publish the completed snapshot together
        staging.rename(destination)

    # ==================================================
    # 9. Print update report
    # ==================================================

    print("\n===== FORWARD DATA UPDATE =====")

    print("Snapshot ID:", snapshot_id)

    print(
        "New market observations:",
        len(market_added)
    )

    print(
        "New macro observations:",
        len(macro_added)
    )

    print(
        "Latest market date:",
        market.index.max().date()
    )

    print(
        "Latest macro date:",
        macro.index.max().date()
    )

    print(
        "Historical market revisions:",
        len(market_revisions)
    )

    print(
        "Historical macro revisions:",
        len(macro_revisions)
    )

    print(
        "Historical data preserved: PASS"
    )

    print(
        "Market data validation: PASS"
    )

    print(
        "Current calendar date excluded: PASS"
    )

    print("\nSnapshot saved to:")

    print(destination)

    if market_added.empty:

        print(
            "\nWARNING: No new market rows "
            "relative to the original dataset."
        )

    print(
        "\nDATA SNAPSHOT ONLY: "
        "No forward predictions registered."
    )

    print(
        "Forward data pipeline completed."
    )

    return destination


# ==================================================
# 10. Load latest snapshot
# ==================================================

def load_latest_snapshot():

    snapshots = [
        p for p in SNAPSHOT_DIR.glob("*")
        if p.is_dir()
        and (p / "metadata.json").is_file()
    ]

    if not snapshots:

        raise FileNotFoundError(
            "No forward data snapshots found."
        )

    latest = sorted(snapshots)[-1]

    with open(
        latest / "metadata.json",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    market_path = latest / "MNQ_daily.csv"

    macro_path = latest / "macro_daily.csv"

    if fingerprint(market_path) != (
        metadata["snapshot_hashes"]["market"]
    ):

        raise ValueError(
            "Market snapshot fingerprint mismatch."
        )

    if fingerprint(macro_path) != (
        metadata["snapshot_hashes"]["macro"]
    ):

        raise ValueError(
            "Macro snapshot fingerprint mismatch."
        )

    market = read_history(market_path)

    macro = read_history(macro_path)

    return market, macro, metadata


# ==================================================
# 11. Main entry
# ==================================================

if __name__ == "__main__":

    update_forward_data()
