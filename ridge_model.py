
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

# 3. Ridge estimation
def fit_predict(training, evaluation, lam):

    mean = training[features].mean()
    std = training[features].std().replace(0, 1)

    X = ((training[features] - mean) / std).values
    X_eval = ((evaluation[features] - mean) / std).values

    y = training["Target"].values
    y_mean = y.mean()

    n, p = X.shape

    if lam == 0:
        beta = np.linalg.lstsq(
            X, y - y_mean, rcond=None
        )[0]
    else:
        beta = np.linalg.solve(
            X.T @ X + n * lam * np.eye(p),
            X.T @ (y - y_mean)
        )

    prediction = y_mean + X_eval @ beta

    return prediction, beta

# 4. Expanding-window cross-validation
lambdas = [
    0, 0.001, 0.01, 0.1,
    0.5, 1, 5, 10, 100
]

start = int(len(train) * 0.4)

folds = np.array_split(
    np.arange(start, len(train)), 3
)

cv_results = []

for lam in lambdas:

    errors = []

    for fold in folds:

        validation = train.iloc[fold]

        validation_start = validation.index.min()

        subtrain = train.loc[
            (train.index < validation_start) &
            (train["Exit_Date"] < validation_start)
        ]

        prediction, _ = fit_predict(
            subtrain, validation, lam
        )

        errors.extend(
            (validation["Target"].values
             - prediction) ** 2
        )

    rmse = np.sqrt(np.mean(errors))

    cv_results.append({
        "Lambda": lam,
        "CV_RMSE": rmse * 100
    })

cv = pd.DataFrame(cv_results)

best_lambda = cv.loc[
    cv["CV_RMSE"].idxmin(), "Lambda"
]

print("===== CROSS VALIDATION =====")
print(cv.to_string(index=False))
print("\nBest lambda:", best_lambda)

# 5. Fit final models
pred_ridge, beta_ridge = fit_predict(
    train, test, best_lambda
)

pred_ols, beta_ols = fit_predict(
    train, test, 0
)

pred_mean = np.full(
    len(test), train["Target"].mean()
)

# 6. Evaluate predictions
actual = test["Target"].values

def evaluate(prediction):

    error = actual - prediction
    benchmark_error = actual - pred_mean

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
                np.sign(actual) ==
                np.sign(prediction)
            ) * 100
    }

results = pd.DataFrame({
    "Historical_Mean": evaluate(pred_mean),
    "OLS": evaluate(pred_ols),
    "Ridge": evaluate(pred_ridge)
})

print("\n===== FORECAST COMPARISON =====")
print(results.round(6).to_string())

# 7. Compare coefficients
coefficients = pd.DataFrame({
    "OLS": beta_ols,
    "Ridge": beta_ridge
}, index=features)

print("\n===== COEFFICIENT COMPARISON =====")
print(coefficients.round(6).to_string())

# 8. Save results
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

cv.to_csv(
    "reports/ridge_cv_results.csv",
    index=False
)

results.to_csv("reports/ridge_metrics.csv")

coefficients.to_csv(
    "reports/ridge_coefficients.csv"
)

output = test[
    ["Entry_Date", "Exit_Date", "Target"]
].copy()

output["OLS_Prediction"] = pred_ols
output["Ridge_Prediction"] = pred_ridge

output.to_csv("reports/ridge_predictions.csv")

# 9. Plot coefficient comparison
coefficients.plot(
    kind="barh",
    figsize=(12, 8)
)

plt.title("OLS vs Ridge Regression Coefficients")
plt.xlabel("Coefficient")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Ridge_Coefficients.png",
    dpi=300
)

plt.close()

# 10. Plot cross-validation results
plt.figure(figsize=(10, 5))

plt.plot(
    cv["Lambda"].astype(str),
    cv["CV_RMSE"],
    marker="o"
)

plt.title("Ridge Cross-Validation Performance")
plt.xlabel("Regularization Strength")
plt.ylabel("Validation RMSE (%)")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Ridge_CV.png",
    dpi=300
)

plt.close()

print("\nRidge analysis completed.")
