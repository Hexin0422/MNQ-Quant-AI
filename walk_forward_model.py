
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

# 2. Identify market regimes
df["Vol_Threshold"] = (
    df["Volatility_20D"]
    .shift(1)
    .rolling(252, min_periods=126)
    .median()
)

df = df.dropna(
    subset=["Vol_Threshold"]
).copy()

df["High_Vol"] = (
    df["Volatility_20D"] > df["Vol_Threshold"]
).astype(int)

# 3. Chronological split
cutoff = pd.Timestamp("2023-01-01")

train = df.loc[
    (df.index < cutoff) &
    (df["Exit_Date"] < cutoff)
].copy()

test = df.loc[df.index >= cutoff].copy()

rolling_window = 252

# 4. Model design matrix
def design_matrix(data, interaction=False):

    r = data["Return_1D"].values
    high = data["High_Vol"].values
    intercept = np.ones(len(data))

    if interaction:
        return np.column_stack([
            intercept,
            r,
            high,
            r * high
        ])

    return np.column_stack([
        intercept, r
    ])

# 5. Fit linear regression
def fit_predict(training, evaluation,
                interaction=False):

    X = design_matrix(training, interaction)
    X_eval = design_matrix(evaluation, interaction)

    y = training["Target"].values

    beta, _, rank, _ = np.linalg.lstsq(
        X, y, rcond=None
    )

    if rank < X.shape[1]:
        return np.full(
            len(evaluation), y.mean()
        ), np.full(X.shape[1], np.nan)

    return X_eval @ beta, beta

# 6. Fixed model benchmarks
output = test[
    ["Entry_Date", "Exit_Date", "Target", "High_Vol"]
].copy()

output["Fixed_Mean"] = train["Target"].mean()

fixed_pred, fixed_beta = fit_predict(
    train, test
)

output["Fixed_Single"] = fixed_pred

fixed_regime, _ = fit_predict(
    train, test, interaction=True
)

output["Fixed_Regime"] = fixed_regime

# 7. Walk-forward training
records = []

for date in test.index:

    current = test.loc[[date]]

    # Only completed historical targets
    history = df.loc[
        (df.index < date) &
        (df["Exit_Date"] < date)
    ].copy()

    rolling = history.tail(rolling_window)

    assert history["Exit_Date"].max() < date

    # Expanding-window models
    exp_pred, exp_beta = fit_predict(
        history, current
    )

    exp_regime, _ = fit_predict(
        history, current,
        interaction=True
    )

    # Rolling-window models
    roll_pred, roll_beta = fit_predict(
        rolling, current
    )

    roll_regime, roll_regime_beta = fit_predict(
        rolling, current,
        interaction=True
    )

    records.append({
        "Date": date,

        "Expanding_Mean":
            history["Target"].mean(),

        "Rolling_Mean":
            rolling["Target"].mean(),

        "Expanding_Single":
            exp_pred[0],

        "Rolling_Single":
            roll_pred[0],

        "Expanding_Regime":
            exp_regime[0],

        "Rolling_Regime":
            roll_regime[0],

        "Expanding_Beta":
            exp_beta[1],

        "Rolling_Beta":
            roll_beta[1],

        "Normal_Regime_Beta":
            roll_regime_beta[1],

        "High_Regime_Beta":
            roll_regime_beta[1]
            + roll_regime_beta[3],

        "Training_Observations":
            len(history)
    })

dynamic = pd.DataFrame(records).set_index("Date")

output = output.join(dynamic)

# 8. Performance evaluation
actual = output["Target"].values

benchmark = output["Fixed_Mean"].values

def evaluate(prediction):

    prediction = np.asarray(prediction)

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

models = [
    "Fixed_Mean",
    "Fixed_Single",
    "Fixed_Regime",
    "Expanding_Mean",
    "Rolling_Mean",
    "Expanding_Single",
    "Rolling_Single",
    "Expanding_Regime",
    "Rolling_Regime"
]

results = pd.DataFrame({
    name: evaluate(output[name])
    for name in models
}).T

print("===== WALK-FORWARD MODEL =====")
print("Initial training observations:", len(train))
print("Evaluation observations:", len(test))
print("Rolling window:", rolling_window)

print("\n===== WALK-FORWARD PERFORMANCE =====")
print(results.round(6).to_string())

# 9. Compare with matching adaptive benchmarks
print("\n===== MATCHED BENCHMARK COMPARISON =====")

pairs = [
    ("Expanding_Single", "Expanding_Mean"),
    ("Expanding_Regime", "Expanding_Mean"),
    ("Rolling_Single", "Rolling_Mean"),
    ("Rolling_Regime", "Rolling_Mean")
]

for model, base in pairs:

    model_error = np.sum(
        (actual - output[model].values) ** 2
    )

    base_error = np.sum(
        (actual - output[base].values) ** 2
    )

    skill = 1 - model_error / base_error

    print(f"{model} vs {base}: {skill:.6f}")

# 10. Coefficient stability
beta_columns = [
    "Expanding_Beta",
    "Rolling_Beta",
    "Normal_Regime_Beta",
    "High_Regime_Beta"
]

print("\n===== COEFFICIENT STABILITY =====")
print(output[beta_columns].describe().round(6))

print("\n===== NEGATIVE COEFFICIENT FREQUENCY =====")

for col in beta_columns:

    valid = output[col].dropna()

    frequency = (valid < 0).mean()

    print(f"{col}: {frequency:.2%}")

# 11. Save results
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

results.to_csv(
    "reports/walk_forward_metrics.csv"
)

output.to_csv(
    "reports/walk_forward_predictions.csv"
)

# 12. Plot time-varying coefficients
plt.figure(figsize=(14, 6))

plt.axhline(
    fixed_beta[1],
    color="black",
    linestyle="--",
    label="Fixed Beta"
)

plt.plot(
    output.index,
    output["Expanding_Beta"],
    label="Expanding Beta"
)

plt.plot(
    output.index,
    output["Rolling_Beta"],
    label="Rolling Beta"
)

plt.axhline(
    0, color="gray", linewidth=1
)

plt.title("MNQ Time-Varying Return Coefficients")
plt.xlabel("Date")
plt.ylabel("Regression Coefficient")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Dynamic_Beta.png",
    dpi=300
)

plt.close()

# 13. Plot regime-specific coefficients
plt.figure(figsize=(14, 6))

plt.plot(
    output.index,
    output["Normal_Regime_Beta"],
    label="Normal Volatility"
)

plt.plot(
    output.index,
    output["High_Regime_Beta"],
    label="High Volatility"
)

plt.axhline(
    0, color="black", linestyle="--"
)

plt.title("MNQ Regime-Specific Rolling Coefficients")
plt.xlabel("Date")
plt.ylabel("Regression Coefficient")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Regime_Dynamic_Beta.png",
    dpi=300
)

plt.close()

print("\nWalk-forward analysis completed.")
