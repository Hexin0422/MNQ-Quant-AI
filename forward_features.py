
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FEATURES = [
    "Return_1D",
    "Return_5D",
    "Return_20D",
    "Z_Score",
    "Volatility_20D",
    "MA_Ratio",
    "Volume_Ratio",
    "VIX_Level",
    "VIX_Change",
    "TNX_Level",
    "TNX_Change",
    "DXY_Return"
]


# 1. Load existing research data
def load_inputs():

    def read(filename):

        return pd.read_csv(
            ROOT / filename,
            parse_dates=["Date"],
            index_col="Date"
        ).sort_index()

    market = read("data/raw/MNQ_daily.csv")
    macro = read("data/raw/macro_daily.csv")

    return market, macro


# 2. Build features using an explicit information cutoff
def build_forward_features(market, macro, as_of):

    date = pd.Timestamp(as_of).normalize()

    df = market.loc[
        market.index <= date
    ].copy().sort_index()

    macro = macro.loc[
        macro.index < date
    ].copy().sort_index()

    if df.empty or df.index[-1] != date:

        raise ValueError(
            "No market observation for the requested date."
        )

    if (
        df.index.has_duplicates
        or macro.index.has_duplicates
    ):

        raise ValueError("Duplicate observation dates.")

    close = df["Close"]
    volume = df["Volume"]

    # 3. Historical return features
    for period in (1, 5, 20):

        df[f"Return_{period}D"] = (
            close.pct_change(
                period,
                fill_method=None
            )
        )

    # 4. Price deviation
    df["Z_Score"] = (
        (close - close.rolling(20).mean())
        / close.rolling(20).std().replace(0, np.nan)
    )

    # 5. Annualized volatility
    df["Volatility_20D"] = (
        df["Return_1D"].rolling(20).std()
        * np.sqrt(252)
    )

    # 6. Moving average ratio
    df["MA_Ratio"] = (
        close.rolling(20).mean()
        / close.rolling(50).mean()
        - 1
    )

    # 7. Relative volume
    df["Volume_Ratio"] = (
        volume
        / volume.rolling(20).mean().replace(0, np.nan)
    )

    # 8. External market data
    vix = macro["VIX"].dropna()
    tnx = macro["TNX"].dropna()
    dxy = macro["DXY"].dropna()

    external_features = [

        pd.DataFrame({
            "VIX_Level": vix,
            "VIX_Change": vix.pct_change(
                fill_method=None
            )
        }),

        pd.DataFrame({
            "TNX_Level": tnx,
            "TNX_Change": tnx.diff()
        }),

        pd.DataFrame({
            "DXY_Return": dxy.pct_change(
                fill_method=None
            )
        })

    ]

    # 9. Conservative external data alignment
    for external in external_features:

        df = pd.merge_asof(
            df,
            external.dropna(),
            left_index=True,
            right_index=True,
            direction="backward",
            allow_exact_matches=False,
            tolerance=pd.Timedelta(days=7)
        )

    # 10. Historical targets
    df["Target"] = (
        df["Open"].shift(-2)
        / df["Open"].shift(-1)
        - 1
    )

    dates = df.index.to_series()

    df["Entry_Date"] = dates.shift(-1)
    df["Exit_Date"] = dates.shift(-2)

    # 11. Preserve observations with unknown targets
    dataset = df[
        FEATURES + [
            "Target",
            "Entry_Date",
            "Exit_Date"
        ]
    ].copy()

    dataset = dataset.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Only remove incomplete predictor rows
    dataset = dataset.dropna(
        subset=FEATURES
    )

    return dataset


# 12. Feature diagnostics
if __name__ == "__main__":

    market, macro = load_inputs()

    latest_date = market.index.max()

    dataset = build_forward_features(
        market,
        macro,
        latest_date
    )

    print("=" * 60)
    print("FORWARD FEATURE ENGINEERING")
    print("=" * 60)

    print("Market observations:", len(market))
    print("Valid feature rows:", len(dataset))

    print(
        "Completed targets:",
        dataset["Target"].notna().sum()
    )

    print(
        "Pending targets:",
        dataset["Target"].isna().sum()
    )

    print("\nLatest market date:", latest_date)

    if latest_date not in dataset.index:

        raise ValueError(
            "Latest observation has incomplete features."
        )

    print("\n===== LATEST FEATURES =====")

    print(
        dataset.loc[
            latest_date,
            FEATURES
        ].round(6)
    )

    print("\n===== LATEST TARGET STATUS =====")

    print(
        dataset[
            [
                "Return_1D",
                "Target",
                "Entry_Date",
                "Exit_Date"
            ]
        ].tail(5)
    )

    assert pd.isna(
        dataset.loc[latest_date, "Target"]
    )

    print("\nPASS: Latest unlabeled observation preserved.")

    print("Forward feature engineering completed.")
