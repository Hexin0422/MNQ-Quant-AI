
import pandas as pd
import numpy as np
from pathlib import Path
import hashlib

# 1. Load research data
raw_path = Path("data/raw/MNQ_daily.csv")

market = pd.read_csv(
    raw_path,
    parse_dates=["Date"],
    index_col="Date"
)

features = pd.read_csv(
    "data/processed/MNQ_features.csv",
    parse_dates=["Date", "Entry_Date", "Exit_Date"],
    index_col="Date"
).sort_index()

pred = pd.read_csv(
    "reports/walk_forward_predictions.csv",
    parse_dates=["Date", "Entry_Date", "Exit_Date"],
    index_col="Date"
).sort_index()

positions = pd.read_csv(
    "reports/backtest_positions.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

checks = []

def check(name, condition):

    checks.append({
        "Check": name,
        "Status": "PASS" if condition else "FAIL"
    })

# 2. Market data integrity
ohlc = ["Open", "High", "Low", "Close"]

check(
    "Unique market dates",
    market.index.is_unique
)

check(
    "Chronological market dates",
    market.index.is_monotonic_increasing
)

check(
    "Finite OHLC prices",
    np.isfinite(market[ohlc].values).all()
)

check(
    "Positive prices",
    (market[ohlc] > 0).all().all()
)

check(
    "Valid high prices",
    (
        market["High"]
        >= market[["Open", "Close", "Low"]].max(axis=1)
    ).all()
)

check(
    "Valid low prices",
    (
        market["Low"]
        <= market[["Open", "Close", "High"]].min(axis=1)
    ).all()
)

check(
    "Nonnegative volume",
    (market["Volume"] >= 0).all()
)

assert market.index.is_unique

market = market.sort_index()

# 3. Reconstruct execution dates and targets
market["Expected_Entry"] = (
    market.index.to_series().shift(-1)
)

market["Expected_Exit"] = (
    market.index.to_series().shift(-2)
)

market["Expected_Target"] = (
    market["Open"].shift(-2)
    / market["Open"].shift(-1) - 1
)

aligned = market.reindex(features.index)

check(
    "Unique feature dates",
    features.index.is_unique
)

check(
    "Feature entry date alignment",
    (
        features["Entry_Date"]
        == aligned["Expected_Entry"]
    ).all()
)

check(
    "Feature exit date alignment",
    (
        features["Exit_Date"]
        == aligned["Expected_Exit"]
    ).all()
)

check(
    "Feature target reconstruction",
    np.allclose(
        features["Target"],
        aligned["Expected_Target"],
        atol=1e-10,
        rtol=0
    )
)

# 4. Verify prediction records
feature_match = features.reindex(pred.index)

check(
    "Unique prediction dates",
    pred.index.is_unique
)

check(
    "Prediction entry dates",
    (
        pred["Entry_Date"]
        == feature_match["Entry_Date"]
    ).all()
)

check(
    "Prediction exit dates",
    (
        pred["Exit_Date"]
        == feature_match["Exit_Date"]
    ).all()
)

check(
    "Prediction target consistency",
    np.allclose(
        pred["Target"],
        feature_match["Target"],
        atol=1e-10,
        rtol=0
    )
)

# 5. Verify position generation
check(
    "Unique position dates",
    positions.index.is_unique
)

check(
    "Valid integer positions",
    positions.isin([-1, 0, 1]).all().all()
)

check(
    "Buy and hold consistency",
    (positions["Buy_and_Hold"] == 1).all()
)

entry_pred = pred.set_index("Entry_Date")

for strategy in positions.columns:

    if strategy == "Buy_and_Hold":
        continue

    expected = np.sign(
        entry_pred[strategy]
        .reindex(positions.index)
        .fillna(0)
    )

    check(
        f"Signal consistency: {strategy}",
        np.array_equal(
            expected.values,
            positions[strategy].values
        )
    )

# 6. Detect potentially unusual market observations
market["Close_Return"] = (
    market["Close"].pct_change(fill_method=None)
)

market["Open_Return"] = (
    market["Open"].pct_change(fill_method=None)
)

market["Opening_Gap"] = (
    market["Open"]
    / market["Close"].shift(1) - 1
)

market["Calendar_Gap_Days"] = (
    market.index.to_series().diff().dt.days
)

# Heuristic quarterly roll observation window
market["Roll_Window"] = (
    market.index.month.isin([3, 6, 9, 12])
    & (market.index.day >= 7)
    & (market.index.day <= 21)
)

market["Large_Open_Move"] = (
    market["Open_Return"].abs() >= 0.05
)

market["Large_Opening_Gap"] = (
    market["Opening_Gap"].abs() >= 0.03
)

market["Long_Calendar_Gap"] = (
    market["Calendar_Gap_Days"] > 4
)

market["Review_Flag"] = (
    market["Large_Open_Move"]
    | market["Large_Opening_Gap"]
    | market["Long_Calendar_Gap"]
)

flagged = market.loc[
    market["Review_Flag"],
    [
        "Open",
        "Close",
        "Open_Return",
        "Opening_Gap",
        "Calendar_Gap_Days",
        "Roll_Window"
    ]
]

# 7. Compare roll and non-roll periods
roll_stats = market.groupby("Roll_Window").agg(
    Observations=("Open_Return", "count"),
    Mean_Return=("Open_Return", "mean"),
    Return_Std=("Open_Return", "std"),
    Large_Open_Moves=("Large_Open_Move", "sum"),
    Large_Opening_Gaps=("Large_Opening_Gap", "sum")
)

roll_stats["Large_Move_Rate"] = (
    roll_stats["Large_Open_Moves"]
    / roll_stats["Observations"]
)

# 8. Construct audit report
audit = pd.DataFrame(checks)

fingerprint = hashlib.sha256(
    raw_path.read_bytes()
).hexdigest()

print("===== DATA INTEGRITY AUDIT =====")

print(audit.to_string(index=False))

print("\n===== AUDIT SUMMARY =====")
print("Market observations:", len(market))
print("Feature observations:", len(features))
print("Prediction observations:", len(pred))
print("Trading observations:", len(positions))

print(
    "Checks passed:",
    (audit["Status"] == "PASS").sum(),
    "/",
    len(audit)
)

print("Flagged observations:", len(flagged))

print("\n===== ROLL WINDOW ANALYSIS =====")
print(roll_stats.round(6).to_string())

print("\n===== LARGEST OPENING GAPS =====")

largest = market["Opening_Gap"].abs().nlargest(10).index

print(
    market.loc[
        largest,
        ["Open", "Close", "Opening_Gap", "Roll_Window"]
    ].round(6).to_string()
)

print("\n===== DATA FINGERPRINT =====")
print("SHA256:", fingerprint)

print("\n===== DATA LIMITATIONS =====")
print("Individual contract identifiers: unavailable")
print("Actual roll transactions: unverified")
print("Intraday execution timestamps: unverified")
print("Independent untouched holdout: unavailable")

# 9. Save research reports
Path("reports").mkdir(
    parents=True, exist_ok=True
)

audit.to_csv(
    "reports/data_integrity_checks.csv",
    index=False
)

flagged.to_csv(
    "reports/market_anomalies.csv"
)

roll_stats.to_csv(
    "reports/roll_window_analysis.csv"
)

Path("reports/data_fingerprint.txt").write_text(
    fingerprint + "\n"
)

print("\nData integrity audit completed.")

if (audit["Status"] == "FAIL").any():
    raise RuntimeError("Data integrity checks failed.")
