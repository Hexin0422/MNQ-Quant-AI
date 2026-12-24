
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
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

# 2. Define binary classification target
df["Direction"] = (df["Target"] > 0).astype(int)

# 3. Chronological split
cutoff = pd.Timestamp("2023-01-01")

train = df.loc[
    (df.index < cutoff) &
    (df["Exit_Date"] < cutoff)
].copy()

test = df.loc[df.index >= cutoff].copy()

# 4. Logistic regression estimation
def fit_predict(training, evaluation, lam):

    mean = training[features].mean()
    std = training[features].std().replace(0, 1)

    X = ((training[features] - mean) / std).values

    X_eval = (
        (evaluation[features] - mean) / std
    ).values

    X = np.column_stack([np.ones(len(X)), X])

    X_eval = np.column_stack([
        np.ones(len(X_eval)), X_eval
    ])

    y = training["Direction"].values

    # Intercept-only benchmark
    p = np.clip(y.mean(), 1e-8, 1 - 1e-8)

    initial = np.zeros(X.shape[1])
    initial[0] = np.log(p / (1 - p))

    if np.isinf(lam):
        return np.full(len(evaluation), p), initial

    # Penalized negative log-likelihood
    def objective(beta):

        z = X @ beta

        loss = np.mean(
            np.logaddexp(0, z) - y * z
        )

        penalty = (
            0.5 * lam * np.sum(beta[1:] ** 2)
        )

        gradient = X.T @ (expit(z) - y) / len(y)
        gradient[1:] += lam * beta[1:]

        return loss + penalty, gradient

    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000}
    )

    if not result.success:
        raise RuntimeError(result.message)

    probability = expit(X_eval @ result.x)

    return probability, result.x

# 5. Log loss
def log_loss(y, p):

    p = np.clip(p, 1e-12, 1 - 1e-12)

    return -np.mean(
        y * np.log(p)
        + (1 - y) * np.log(1 - p)
    )

# 6. Expanding-window cross-validation
lambdas = [
    0, 0.001, 0.01, 0.1,
    1, 10, 100, np.inf
]

start = int(len(train) * 0.4)

folds = np.array_split(
    np.arange(start, len(train)), 3
)

cv_results = []

for lam in lambdas:

    actual = []
    predicted = []

    for fold in folds:

        validation = train.iloc[fold]
        boundary = validation.index.min()

        subtrain = train.loc[
            (train.index < boundary) &
            (train["Exit_Date"] < boundary)
        ]

        p, _ = fit_predict(
            subtrain, validation, lam
        )

        actual.extend(validation["Direction"])
        predicted.extend(p)

    loss = log_loss(
        np.array(actual),
        np.array(predicted)
    )

    cv_results.append({
        "Lambda": lam,
        "CV_Log_Loss": loss
    })

cv = pd.DataFrame(cv_results)

best_lambda = cv.loc[
    cv["CV_Log_Loss"].idxmin(), "Lambda"
]

print("===== LOGISTIC CROSS VALIDATION =====")
print(cv.round(6).to_string(index=False))
print("\nBest lambda:", best_lambda)

# 7. Train final model
probability, beta = fit_predict(
    train, test, best_lambda
)

benchmark = np.full(
    len(test), train["Direction"].mean()
)

actual = test["Direction"].values

# 8. ROC-AUC calculation
def auc_score(y, p):

    n_pos = np.sum(y == 1)
    n_neg = np.sum(y == 0)

    if n_pos == 0 or n_neg == 0:
        return np.nan

    ranks = rankdata(p)

    return (
        ranks[y == 1].sum()
        - n_pos * (n_pos + 1) / 2
    ) / (n_pos * n_neg)

# 9. Classification evaluation
def evaluate(y, p):

    pred = (p >= 0.5).astype(int)

    return {
        "Accuracy (%)":
            np.mean(pred == y) * 100,

        "Log Loss":
            log_loss(y, p),

        "Brier Score":
            np.mean((y - p) ** 2),

        "ROC AUC":
            auc_score(y, p)
    }

results = pd.DataFrame({
    "Historical_Probability":
        evaluate(actual, benchmark),

    "Logistic_Regression":
        evaluate(actual, probability)
})

print("\n===== CLASSIFICATION PERFORMANCE =====")
print(results.round(6).to_string())

# 10. Coefficient report
coefficients = pd.Series(
    beta, index=["Intercept"] + features
)

print("\n===== LOGISTIC COEFFICIENTS =====")
print(coefficients.round(8))

print("\n===== PROBABILITY STATISTICS =====")
print(pd.Series(probability).describe())

print(
    "\nAlways-up accuracy:",
    f"{actual.mean():.2%}"
)

# 11. Save outputs
Path("reports").mkdir(
    parents=True, exist_ok=True
)

cv.to_csv(
    "reports/logistic_cv_results.csv",
    index=False
)

results.to_csv("reports/logistic_metrics.csv")

coefficients.to_csv(
    "reports/logistic_coefficients.csv"
)

output = test[
    ["Entry_Date", "Exit_Date", "Target", "Direction"]
].copy()

output["Probability_Up"] = probability
output["Benchmark_Probability"] = benchmark

output.to_csv("reports/logistic_predictions.csv")

print("\nLogistic analysis completed.")
