
import pandas as pd
import numpy as np
from scipy import stats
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

# 2. Use training data only
cutoff = pd.Timestamp("2023-01-01")

train = df.loc[
    (df.index < cutoff) &
    (df["Exit_Date"] < cutoff)
].copy()

# 3. Standardize features
Z = (
    (train[features] - train[features].mean())
    / train[features].std().replace(0, 1)
)

X = np.column_stack([
    np.ones(len(train)),
    Z.values
])

y = train["Target"].values

n, k = X.shape

# 4. OLS estimation
beta, _, rank, _ = np.linalg.lstsq(
    X, y, rcond=None
)

if rank < k:
    raise RuntimeError("Design matrix is rank deficient.")

residuals = y - X @ beta

# 5. Newey-West HAC covariance
max_lag = 5

scores = X * residuals[:, None]

S = scores.T @ scores

for lag in range(1, max_lag + 1):

    weight = 1 - lag / (max_lag + 1)

    gamma = scores[lag:].T @ scores[:-lag]

    S += weight * (gamma + gamma.T)

bread = np.linalg.inv(X.T @ X)

cov_hac = bread @ S @ bread

cov_hac *= n / (n - k)

se = np.sqrt(np.diag(cov_hac))

t_stat = beta / se

p_values = 2 * stats.norm.sf(
    np.abs(t_stat)
)

# 6. Regression diagnostics table
results = pd.DataFrame({
    "Coefficient": beta,
    "HAC_SE": se,
    "Test_Statistic": t_stat,
    "P_Value": p_values
}, index=["Intercept"] + features)

# 7. Variance inflation factors
vif = {}

for feature in features:

    target = Z[feature].values

    others = Z.drop(columns=feature).values

    A = np.column_stack([
        np.ones(n),
        others
    ])

    b = np.linalg.lstsq(
        A, target, rcond=None
    )[0]

    fitted = A @ b

    rss = np.sum((target - fitted) ** 2)
    tss = np.sum((target - target.mean()) ** 2)

    vif[feature] = (
        tss / rss if rss > 1e-12 else np.inf
    )

results["VIF"] = pd.Series(vif)

# 8. Residual diagnostics
durbin_watson = (
    np.sum(np.diff(residuals) ** 2)
    / np.sum(residuals ** 2)
)

jb_stat, jb_p = stats.jarque_bera(residuals)

# 9. Print results
print("===== REGRESSION DIAGNOSTICS =====")
print("Training observations:", n)

print(results.round(6).to_string())

print("\n===== RESIDUAL DIAGNOSTICS =====")
print(f"Durbin-Watson: {durbin_watson:.4f}")
print(f"Jarque-Bera: {jb_stat:.4f}")
print(f"JB P-value: {jb_p:.6e}")

print("\n===== SIGNIFICANT FEATURES =====")

print(
    results.loc[results["P_Value"] < 0.05]
    .round(6)
    .to_string()
)

# 10. Save report
Path("reports").mkdir(
    parents=True, exist_ok=True
)

results.to_csv(
    "reports/regression_diagnostics.csv"
)

print("\nRegression diagnostics completed.")
