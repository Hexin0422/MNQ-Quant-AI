
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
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

df["Direction"] = (df["Target"] > 0).astype(int)

# 2. Chronological split
cutoff = pd.Timestamp("2023-01-01")

train = df.loc[
    (df.index < cutoff) &
    (df["Exit_Date"] < cutoff)
].copy()

test = df.loc[df.index >= cutoff].copy()

# 3. Define evaluation functions
def log_loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)

    return -np.mean(
        y * np.log(p)
        + (1 - y) * np.log(1 - p)
    )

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

def evaluate(y, p):

    p = np.asarray(p, dtype=float)
    prediction = (p >= 0.5).astype(int)

    return {
        "Accuracy (%)":
            np.mean(prediction == y) * 100,

        "Log Loss":
            log_loss(y, p),

        "Brier Score":
            np.mean((y - p) ** 2),

        "ROC AUC":
            auc_score(y, p)
    }

# 4. XGBoost training function
def fit_predict(training, evaluation, depth, rounds):

    dtrain = xgb.DMatrix(
        training[features],
        label=training["Direction"]
    )

    deval = xgb.DMatrix(
        evaluation[features]
    )

    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "max_depth": depth,
        "eta": 0.03,
        "min_child_weight": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 5,
        "reg_alpha": 0.1,
        "tree_method": "hist",
        "seed": 42,
        "nthread": 2
    }

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=rounds,
        verbose_eval=False
    )

    return model.predict(deval), model

# 5. Expanding-window cross-validation
start = int(len(train) * 0.4)

folds = np.array_split(
    np.arange(start, len(train)), 3
)

cv_results = []
baseline_actual = []
baseline_pred = []

for fold in folds:

    validation = train.iloc[fold]
    boundary = validation.index.min()

    subtrain = train.loc[
        (train.index < boundary) &
        (train["Exit_Date"] < boundary)
    ]

    baseline_actual.extend(validation["Direction"])
    baseline_pred.extend(
        np.full(len(validation), subtrain["Direction"].mean())
    )

baseline_loss = log_loss(
    np.array(baseline_actual),
    np.array(baseline_pred)
)

for depth in [1, 2, 3]:

    for rounds in [25, 50, 100]:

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
                subtrain, validation,
                depth, rounds
            )

            actual.extend(validation["Direction"])
            predicted.extend(p)

        loss = log_loss(
            np.array(actual),
            np.array(predicted)
        )

        cv_results.append({
            "Max_Depth": depth,
            "Boosting_Rounds": rounds,
            "CV_Log_Loss": loss
        })

cv = pd.DataFrame(cv_results)

best = cv.loc[cv["CV_Log_Loss"].idxmin()]

best_depth = int(best["Max_Depth"])
best_rounds = int(best["Boosting_Rounds"])

print("===== XGBOOST CROSS VALIDATION =====")
print(cv.round(6).to_string(index=False))

print("\nHistorical probability CV loss:", baseline_loss)
print("Best depth:", best_depth)
print("Best rounds:", best_rounds)
print("Best XGBoost CV loss:", best["CV_Log_Loss"])

# 6. Train final XGBoost model
probability, model = fit_predict(
    train, test,
    best_depth, best_rounds
)

actual = test["Direction"].values

benchmark = np.full(
    len(test), train["Direction"].mean()
)

# Allow the validation benchmark to win
use_xgb = best["CV_Log_Loss"] < baseline_loss

selected_probability = (
    probability if use_xgb else benchmark
)

print("\nCV selected model:",
      "XGBoost" if use_xgb else "Historical Probability")

# 7. Evaluate models
results = pd.DataFrame({
    "Historical_Probability":
        evaluate(actual, benchmark),

    "XGBoost":
        evaluate(actual, probability),

    "CV_Selected_Model":
        evaluate(actual, selected_probability)
})

print("\n===== XGBOOST PERFORMANCE =====")
print(results.round(6).to_string())

# 8. Feature importance
importance = pd.Series(
    model.get_score(importance_type="gain"),
    dtype=float
).reindex(features, fill_value=0)

importance = importance.sort_values(
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(importance.round(6))

print("\n===== PROBABILITY STATISTICS =====")
print(pd.Series(probability).describe())

# 9. Save outputs
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

Path("models").mkdir(
    parents=True, exist_ok=True
)

results.to_csv("reports/xgboost_metrics.csv")

cv.to_csv(
    "reports/xgboost_cv_results.csv",
    index=False
)

importance.to_csv(
    "reports/xgboost_importance.csv"
)

model.save_model("models/xgboost_model.json")

output = test[
    ["Entry_Date", "Exit_Date", "Target", "Direction"]
].copy()

output["Probability_Up"] = probability
output["Benchmark_Probability"] = benchmark
output["Selected_Probability"] = selected_probability

output.to_csv("reports/xgboost_predictions.csv")

# 10. Plot feature importance
importance.sort_values().plot(
    kind="barh",
    figsize=(12, 7),
    color="royalblue"
)

plt.title("MNQ XGBoost Feature Importance")
plt.xlabel("Gain Importance")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_XGBoost_Importance.png",
    dpi=300
)

plt.close()

print("\nXGBoost analysis completed.")
