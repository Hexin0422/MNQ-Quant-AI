
import pandas as pd
import numpy as np
from pathlib import Path

# 1. Load processed features
df = pd.read_csv(
    "data/processed/MNQ_features.csv",
    parse_dates=["Date", "Entry_Date", "Exit_Date"],
    index_col="Date"
).sort_index()

features = [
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

# 2. Chronological split
cutoff = pd.Timestamp("2023-01-01")

train = df.loc[
    (df.index < cutoff) &
    (df["Exit_Date"] < cutoff)
].copy()

test = df.loc[df.index >= cutoff].copy()

y_train = train["Target"]
y_test = test["Target"]

# 3. OLS estimation function
def fit_ols(columns):

    # Standardize using training data only
    mean = train[columns].mean()
    std = train[columns].std().replace(0, 1)

    X_train = (train[columns] - mean) / std
    X_test = (test[columns] - mean) / std

    # Add intercept
    X_train = np.column_stack([
        np.ones(len(train)),
        X_train.values
    ])

    X_test = np.column_stack([
        np.ones(len(test)),
        X_test.values
    ])

    # Estimate regression coefficients
    beta, _, rank, _ = np.linalg.lstsq(
        X_train,
        y_train.values,
        rcond=None
    )

    predictions = X_test @ beta
    fitted = X_train @ beta

    return beta, predictions, fitted, rank

# 4. Single-factor regression
beta_single, pred_single, _, _ = fit_ols(
    ["Return_1D"]
)

# 5. Multi-factor regression
beta, pred_multi, fitted, rank = fit_ols(
    features
)

# 6. Training R-squared
ss_res = np.sum(
    (y_train.values - fitted) ** 2
)

ss_tot = np.sum(
    (y_train.values - y_train.mean()) ** 2
)

train_r2 = 1 - ss_res / ss_tot

# 7. Regression coefficients
coefficients = pd.Series(
    beta,
    index=["Intercept"] + features
)

print("===== OLS MULTI-FACTOR MODEL =====")
print("Training observations:", len(train))
print("Evaluation observations:", len(test))
print("Matrix rank:", rank)
print(f"Training R-squared: {train_r2:.6f}")

print("\n===== STANDARDIZED COEFFICIENTS =====")
print(coefficients.round(6))

# 8. Historical mean benchmark
pred_mean = np.full(
    len(test), y_train.mean()
)

# 9. Forecast evaluation function
def evaluate(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    error = actual - predicted

    benchmark_error = actual - y_train.mean()

    return {
        "RMSE (%)":
            np.sqrt(np.mean(error ** 2)) * 100,

        "MAE (%)":
            np.mean(np.abs(error)) * 100,

        "OOS R-squared":
            1 - np.sum(error ** 2) /
            np.sum(benchmark_error ** 2),

        "Direction Accuracy (%)":
            np.mean(
                np.sign(actual) == np.sign(predicted)
            ) * 100
    }

# 10. Compare forecasting models
results = pd.DataFrame({
    "Historical_Mean":
        evaluate(y_test, pred_mean),

    "Single_Factor":
        evaluate(y_test, pred_single),

    "Multi_Factor":
        evaluate(y_test, pred_multi)
})

print("\n===== FORECAST PERFORMANCE =====")
print(results.round(6).to_string())

print(
    "\nAlways-up accuracy:",
    f"{(y_test > 0).mean():.2%}"
)

# 11. Save forecasts and results
output = test[
    ["Entry_Date", "Exit_Date", "Target"]
].copy()

output["Pred_Mean"] = pred_mean
output["Pred_Single"] = pred_single
output["Pred_Multi"] = pred_multi

Path("reports").mkdir(
    parents=True, exist_ok=True
)

output.to_csv("reports/ols_predictions.csv")

results.to_csv("reports/ols_metrics.csv")

coefficients.to_csv(
    "reports/ols_coefficients.csv"
)

print("\nOLS analysis completed.")
