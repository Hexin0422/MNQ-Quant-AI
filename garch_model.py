
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from pathlib import Path

# 1. Load historical data
df = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

# 2. Calculate returns in percentage units
returns = df["Close"].pct_change(
    fill_method=None
).dropna() * 100

# 3. Chronological training period
train = returns.loc[returns.index < "2023-01-01"]
initial_var = np.mean(train.values ** 2)

# 4. GARCH conditional variance
def garch_variance(params, r, initial_var):
    omega, alpha, beta = params

    h = np.zeros(len(r))
    h[0] = initial_var

    for t in range(1, len(r)):
        h[t] = (
            omega
            + alpha * r[t-1] ** 2
            + beta * h[t-1]
        )

    return np.maximum(h, 1e-10)

# 5. Negative log-likelihood
def negative_log_likelihood(params):
    r = train.values
    h = garch_variance(params, r, initial_var)

    return 0.5 * np.sum(
        np.log(2 * np.pi)
        + np.log(h)
        + r ** 2 / h
    )

# 6. Maximum likelihood estimation
result = minimize(
    negative_log_likelihood,
    x0=[initial_var * 0.05, 0.10, 0.85],
    method="SLSQP",
    bounds=[
        (1e-8, None),
        (0, 0.999),
        (0, 0.999)
    ],
    constraints=[
        {
            "type": "ineq",
            "fun": lambda p: 0.999 - p[1] - p[2]
        }
    ],
    options={"maxiter": 1000}
)

if not result.success:
    raise RuntimeError(result.message)

omega, alpha, beta = result.x

print("===== GARCH(1,1) MODEL =====")
print(f"Omega: {omega:.6f}")
print(f"Alpha: {alpha:.6f}")
print(f"Beta: {beta:.6f}")
print(f"Persistence: {alpha + beta:.6f}")
print(f"Optimization success: {result.success}")

# 7. Generate one-day-ahead variance forecasts
forecast = pd.DataFrame(index=returns.index)

forecast["Return"] = returns

forecast["GARCH_Var"] = garch_variance(
    result.x,
    returns.values,
    initial_var
)

forecast["Rolling_Var"] = (
    returns.pow(2).rolling(20).mean().shift(1)
)

# 8. Evaluate later historical period
test = forecast.loc["2023-01-01":].dropna().copy()

# 9. Compare forecast accuracy using QLIKE
def qlike(actual, predicted):
    predicted = predicted.clip(lower=1e-10)

    return np.mean(
        np.log(predicted) + actual / predicted
    )

actual_var = test["Return"] ** 2

garch_loss = qlike(actual_var, test["GARCH_Var"])
rolling_loss = qlike(actual_var, test["Rolling_Var"])

print("\n===== FORECAST EVALUATION =====")
print("Evaluation observations:", len(test))
print(f"GARCH QLIKE: {garch_loss:.6f}")
print(f"Rolling QLIKE: {rolling_loss:.6f}")

# 10. Convert to annualized volatility
test["GARCH_Vol"] = (
    np.sqrt(test["GARCH_Var"]) * np.sqrt(252)
)

test["Rolling_Vol"] = (
    np.sqrt(test["Rolling_Var"]) * np.sqrt(252)
)

# 11. Save results
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

test.to_csv("reports/garch_forecasts.csv")

# 12. Plot forecasts
plt.figure(figsize=(14, 6))

plt.plot(
    test.index,
    test["GARCH_Vol"],
    label="GARCH Forecast"
)

plt.plot(
    test.index,
    test["Rolling_Vol"],
    label="20-Day Rolling Forecast",
    alpha=0.7
)

plt.title("MNQ GARCH vs Rolling Volatility")
plt.xlabel("Date")
plt.ylabel("Annualized Volatility (%)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_GARCH.png",
    dpi=300
)

plt.close()

print("\nGARCH analysis completed.")
