
import pandas as pd
import numpy as np
from pathlib import Path

# 1. Load dataset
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

# 3. Soft thresholding
def soft_threshold(value, penalty):
    return np.sign(value) * max(
        abs(value) - penalty, 0
    )

# 4. Lasso coordinate descent
def fit_lasso(training, evaluation, ratio):

    mean = training[features].mean()
    std = training[features].std().replace(0, 1)

    X = ((training[features] - mean) / std).values
    X_eval = ((evaluation[features] - mean) / std).values

    y = training["Target"].values
    y_mean = y.mean()
    y_centered = y - y_mean

    n, p = X.shape

    lambda_max = np.max(
        np.abs(X.T @ y_centered)
    ) / n

    lam = ratio * lambda_max

    beta = np.zeros(p)

    # Coordinate descent optimization
    for iteration in range(10000):

        old_beta = beta.copy()

        for j in range(p):

            residual = (
                y_centered - X @ beta
                + X[:, j] * beta[j]
            )

            rho = np.mean(X[:, j] * residual)
            denominator = np.mean(X[:, j] ** 2)

            if denominator > 0:
                beta[j] = (
                    soft_threshold(rho, lam)
                    / denominator
                )

        if np.max(
            np.abs(beta - old_beta)
        ) < 1e-10:
            break

    else:
        raise RuntimeError("Lasso did not converge.")

    prediction = y_mean + X_eval @ beta

    return prediction, beta, lam

# 5. Expanding-window cross-validation
ratios = [
    0.001, 0.01, 0.05,
    0.1, 0.25, 0.5, 0.75, 1.0
]

start = int(len(train) * 0.4)

folds = np.array_split(
    np.arange(start, len(train)), 3
)

cv_results = []

for ratio in ratios:

    errors = []
    active_features = []

    for fold in folds:

        validation = train.iloc[fold]
        boundary = validation.index.min()

        subtrain = train.loc[
            (train.index < boundary) &
            (train["Exit_Date"] < boundary)
        ]

        prediction, beta, _ = fit_lasso(
            subtrain, validation, ratio
        )

        errors.extend(
            (validation["Target"].values
             - prediction) ** 2
        )

        active_features.append(
            np.count_nonzero(np.abs(beta) > 1e-8)
        )

    cv_results.append({
        "Lambda_Ratio": ratio,
        "CV_RMSE": np.sqrt(np.mean(errors)) * 100,
        "Average_Active_Features":
            np.mean(active_features)
    })

cv = pd.DataFrame(cv_results)

best_ratio = cv.loc[
    cv["CV_RMSE"].idxmin(), "Lambda_Ratio"
]

print("===== LASSO CROSS VALIDATION =====")
print(cv.round(6).to_string(index=False))
print("\nBest lambda ratio:", best_ratio)

# 6. Estimate final model
prediction, beta, lam = fit_lasso(
    train, test, best_ratio
)

coefficients = pd.Series(
    beta, index=features
)

selected = coefficients[
    coefficients.abs() > 1e-8
]

print("\n===== SELECTED FEATURES =====")
print("Actual lambda:", lam)
print("Selected feature count:", len(selected))

if selected.empty:
    print("No features selected.")
else:
    print(selected.round(8))

# 7. Forecast evaluation
actual = test["Target"].values

benchmark = np.full(
    len(test), train["Target"].mean()
)

def evaluate(pred):

    error = actual - pred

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
                np.sign(actual) == np.sign(pred)
            ) * 100
    }

results = pd.DataFrame({
    "Historical_Mean": evaluate(benchmark),
    "Lasso": evaluate(prediction)
})

print("\n===== LASSO PERFORMANCE =====")
print(results.round(6).to_string())

# 8. Save results
Path("reports").mkdir(
    parents=True, exist_ok=True
)

cv.to_csv(
    "reports/lasso_cv_results.csv",
    index=False
)

results.to_csv("reports/lasso_metrics.csv")

coefficients.to_csv(
    "reports/lasso_coefficients.csv"
)

output = test[
    ["Entry_Date", "Exit_Date", "Target"]
].copy()

output["Lasso_Prediction"] = prediction

output.to_csv("reports/lasso_predictions.csv")

print("\nLasso analysis completed.")
