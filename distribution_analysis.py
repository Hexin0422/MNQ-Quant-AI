
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

# 1. Load data
df = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
)

# 2. Calculate daily returns
returns = df["Close"].pct_change(fill_method=None).dropna()

mu = returns.mean()
sigma = returns.std()

# 3. Jarque-Bera normality test
jb_stat, p_value = stats.jarque_bera(returns)

print("===== NORMALITY TEST =====")
print(f"Mean: {mu:.6%}")
print(f"Standard deviation: {sigma:.4%}")
print(f"Skewness: {returns.skew():.4f}")
print(f"Excess kurtosis: {returns.kurt():.4f}")
print(f"Jarque-Bera statistic: {jb_stat:.4f}")
print(f"P-value: {p_value:.6e}")

if p_value < 0.05:
    print("Reject H0: Returns are not normally distributed.")
else:
    print("Fail to reject H0: Normality is not rejected.")

# 4. Return distribution
x = np.linspace(returns.min(), returns.max(), 500)

plt.figure(figsize=(12, 6))

plt.hist(
    returns,
    bins=60,
    density=True,
    alpha=0.65,
    color="royalblue",
    label="Actual Returns"
)

plt.plot(
    x,
    stats.norm.pdf(x, mu, sigma),
    color="red",
    linewidth=2,
    label="Normal Distribution"
)

plt.title("MNQ Return Distribution vs Normal Distribution")
plt.xlabel("Daily Return")
plt.ylabel("Probability Density")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

# 5. Save distribution chart
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

plt.savefig(
    "reports/figures/MNQ_distribution.png",
    dpi=300
)

# 6. Q-Q plot
plt.figure(figsize=(7, 7))
stats.probplot(returns, dist="norm", plot=plt)
plt.title("MNQ Returns: Normal Q-Q Plot")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_QQ_plot.png",
    dpi=300
)

plt.show()
