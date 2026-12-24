
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load feature dataset
df = pd.read_csv(
    "data/processed/MNQ_features.csv",
    parse_dates=["Date", "Entry_Date", "Exit_Date"],
    index_col="Date"
).sort_index()

# 2. Calculate historical volatility threshold
df["Vol_Threshold"] = (
    df["Volatility_20D"]
    .shift(1)
    .rolling(252, min_periods=126)
    .median()
)

df = df.dropna(
    subset=["Vol_Threshold"]
).copy()

# 3. Identify market regimes
df["High_Vol"] = (
    df["Volatility_20D"] > df["Vol_Threshold"]
).astype(int)

df["Regime"] = np.where(
    df["High_Vol"] == 1,
    "High_Volatility",
    "Normal_Volatility"
)

# 4. Chronological split
cutoff = pd.Timestamp("2023-01-01")

train = df.loc[
    (df.index < cutoff) &
    (df["Exit_Date"] < cutoff)
].copy()

test = df.loc[df.index >= cutoff].copy()

# 5. Conditional market statistics
def regime_statistics(data):

    records = []

    for regime, group in data.groupby("Regime"):

        records.append({
            "Regime": regime,
            "Observations": len(group),

            "Mean_Return (%)":
                group["Target"].mean() * 100,

            "Daily_Volatility (%)":
                group["Target"].std() * 100,

            "Up_Probability (%)":
                (group["Target"] > 0).mean() * 100,

            "Return_1D_Correlation":
                group["Return_1D"].corr(
                    group["Target"]
                )
        })

    return pd.DataFrame(records).set_index("Regime")

train_stats = regime_statistics(train)
test_stats = regime_statistics(test)

print("===== TRAINING REGIME STATISTICS =====")
print(train_stats.round(6).to_string())

print("\n===== EVALUATION REGIME STATISTICS =====")
print(test_stats.round(6).to_string())

# 6. Construct regression design matrices
def design_matrix(data, model_type):

    r = data["Return_1D"].values
    high = data["High_Vol"].values
    intercept = np.ones(len(data))

    if model_type == "Single_Factor":
        return np.column_stack([
            intercept, r
        ])

    if model_type == "Regime_Only":
        return np.column_stack([
            intercept, high
        ])

    if model_type == "Regime_Interaction":
        return np.column_stack([
            intercept, r, high, r * high
        ])

# 7. Fit regression models
predictions = {}

predictions["Historical_Mean"] = np.full(
    len(test), train["Target"].mean()
)

for name in [
    "Single_Factor",
    "Regime_Only",
    "Regime_Interaction"
]:

    X_train = design_matrix(train, name)
    X_test = design_matrix(test, name)

    beta = np.linalg.lstsq(
        X_train,
        train["Target"].values,
        rcond=None
    )[0]

    predictions[name] = X_test @ beta

    if name == "Regime_Interaction":

        print("\n===== REGIME MODEL COEFFICIENTS =====")

        print("Intercept:", beta[0])
        print("Normal volatility slope:", beta[1])
        print("High volatility slope:", beta[1] + beta[3])
        print("Interaction coefficient:", beta[3])

# 8. Evaluate forecast performance
actual = test["Target"].values

benchmark = predictions["Historical_Mean"]

def evaluate(prediction):

    error = actual - prediction

    return {
        "RMSE (%)":
            np.sqrt(np.mean(error ** 2)) * 100,

        "MAE (%)":
            np.mean(np.abs(error)) * 100,

        "OOS R-squared":
            1 - np.sum(error ** 2) /
            np.sum((actual - benchmark) ** 2),

        "Direction Accuracy (%)":
            np.mean(
                (actual > 0) == (prediction > 0)
            ) * 100
    }

results = pd.DataFrame({
    name: evaluate(prediction)
    for name, prediction in predictions.items()
})

print("\n===== REGIME MODEL PERFORMANCE =====")
print(results.round(6).to_string())

# 9. Save reports
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

train_stats.to_csv(
    "reports/regime_train_statistics.csv"
)

test_stats.to_csv(
    "reports/regime_test_statistics.csv"
)

results.to_csv(
    "reports/regime_metrics.csv"
)

output = test[
    ["Entry_Date", "Exit_Date", "Target", "Regime"]
].copy()

for name, prediction in predictions.items():
    output[name] = prediction

output.to_csv("reports/regime_predictions.csv")

# 10. Plot market regime detection
plt.figure(figsize=(15, 6))

plt.plot(
    df.index,
    df["Volatility_20D"] * 100,
    label="20-Day Annualized Volatility",
    linewidth=1
)

plt.plot(
    df.index,
    df["Vol_Threshold"] * 100,
    label="Historical Volatility Threshold",
    color="orange"
)

plt.fill_between(
    df.index,
    0,
    df["Volatility_20D"] * 100,
    where=df["High_Vol"] == 1,
    color="red",
    alpha=0.15,
    label="High Volatility Regime"
)

plt.axvline(
    cutoff,
    color="black",
    linestyle="--",
    label="Evaluation Start"
)

plt.title("MNQ Market Regime Detection")
plt.xlabel("Date")
plt.ylabel("Annualized Volatility (%)")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Market_Regime.png",
    dpi=300
)

plt.close()

print("\nMarket regime analysis completed.")
