
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import monte_carlo as mc

# 1. Configuration
capital_levels = [10000, 20000, 30000, 50000]

strategies = [
    "Buy_and_Hold",
    "Expanding_Single"
]

modes = {
    "Full_Risk_Control": False,
    "Auto_Recovery": True
}

start_price = float(mc.next_prices[-1])

original_capital = mc.INITIAL_CAPITAL
original_returns = mc.market_returns
original_volatility = mc.historical_vol

capital_records = []
stress_records = []

try:

    # 2. Capital adequacy experiments
    for capital in capital_levels:

        mc.INITIAL_CAPITAL = capital

        for strategy in strategies:

            signal = mc.positions[strategy].to_numpy()

            for mode, enabled in modes.items():

                result = mc.simulate(
                    mc.sample_indices,
                    signal,
                    start_price,
                    recovery=enabled
                )

                final = result["Final_Equity"]

                returns = (
                    final / capital - 1
                ) * 100

                capital_records.append({
                    "Initial_Capital": capital,
                    "Strategy": strategy,
                    "Mode": mode,

                    "Initial_Leverage":
                        start_price * mc.MULTIPLIER
                        / (capital - mc.COST_PER_SIDE),

                    "Median Return (%)":
                        np.median(returns),

                    "Loss Probability (%)":
                        (returns < 0).mean() * 100,

                    "No Trade Probability (%)":
                        (result["Active_Days"] == 0)
                        .mean() * 100,

                    "Floor Hit Probability (%)":
                        result["Floor_Hit"].mean() * 100,

                    "Median Max Drawdown (%)":
                        np.median(
                            result["Max_Drawdown"]
                        ) * 100,

                    "Median Exposure (%)":
                        np.median(
                            result["Active_Days"]
                        ) / mc.HORIZON * 100,

                    "Median Final Equity ($)":
                        np.median(final)
                })

    # 3. Construct extreme market scenarios
    horizon = 60

    scenarios = {
        "Sudden_Crash_10": ([-0.10], 1),
        "Sudden_Crash_20": ([-0.20], 1),
        "Short_Squeeze_20": ([0.20], -1),
        "Persistent_Bear_Market": ([-0.02] * 10, 1)
    }

    indices = np.arange(horizon).reshape(1, -1)

    # 4. Run deterministic stress tests
    for scenario, settings in scenarios.items():

        shocks, direction = settings

        synthetic_returns = np.zeros(horizon)

        # Shock starts after five trading periods
        synthetic_returns[5:5 + len(shocks)] = shocks

        # Initial assumed volatility near 1%
        prehistory = np.tile([-0.01, 0.01], 10)

        combined = np.concatenate([
            prehistory,
            synthetic_returns
        ])

        # Only observations before the current period
        volatility = np.array([
            combined[t:t + 20].std(ddof=1)
            for t in range(horizon)
        ])

        mc.market_returns = synthetic_returns
        mc.historical_vol = volatility

        signal = np.full(
            horizon, direction, dtype=int
        )

        for capital in capital_levels:

            mc.INITIAL_CAPITAL = capital

            for mode, enabled in modes.items():

                result = mc.simulate(
                    indices,
                    signal,
                    start_price,
                    recovery=enabled
                )

                final = result["Final_Equity"][0]

                stress_records.append({
                    "Scenario": scenario,
                    "Initial_Capital": capital,
                    "Mode": mode,

                    "Market Return (%)":
                        (
                            np.prod(
                                1 + synthetic_returns
                            ) - 1
                        ) * 100,

                    "Net Return (%)":
                        (final / capital - 1) * 100,

                    "Max Drawdown (%)":
                        result["Max_Drawdown"][0] * 100,

                    "Minimum Equity ($)":
                        result["Equity_Paths"].min(),

                    "Floor Hit":
                        bool(result["Floor_Hit"][0]),

                    "Active Days":
                        result["Active_Days"][0],

                    "Circuit Breakers":
                        result["Breakers"][0],

                    "Auto Resumes":
                        result["Resumes"][0],

                    "Final Equity ($)": final
                })

finally:

    # Restore original engine configuration
    mc.INITIAL_CAPITAL = original_capital
    mc.market_returns = original_returns
    mc.historical_vol = original_volatility

# 5. Construct results
capital_df = pd.DataFrame(capital_records)

stress_df = pd.DataFrame(stress_records)

print("\n===== CAPITAL ADEQUACY TEST =====")

print("Starting market price:", start_price)

print("Monte Carlo paths:",
      len(capital_df) * mc.N_SIMULATIONS)

print(capital_df.set_index([
    "Initial_Capital", "Strategy", "Mode"
]).round(4).to_string())

print("\n===== EXTREME MARKET STRESS TEST =====")

print("Stress experiments:", len(stress_df))

print(stress_df.set_index([
    "Scenario", "Initial_Capital", "Mode"
]).round(4).to_string())

# 6. Save reports
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

capital_df.to_csv(
    "reports/capital_adequacy.csv",
    index=False
)

stress_df.to_csv(
    "reports/extreme_stress_test.csv",
    index=False
)

# 7. Plot capital adequacy
plt.figure(figsize=(12, 7))

for strategy in strategies:

    for mode in modes:

        subset = capital_df.loc[
            (capital_df["Strategy"] == strategy)
            & (capital_df["Mode"] == mode)
        ]

        plt.plot(
            subset["Initial_Capital"],
            subset["No Trade Probability (%)"],
            marker="o",
            label=f"{strategy} - {mode}"
        )

plt.title("MNQ Capital Adequacy Analysis")
plt.xlabel("Initial Capital ($)")
plt.ylabel("No Trade Probability (%)")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Capital_Adequacy.png",
    dpi=300
)

plt.close()

# 8. Plot extreme stress results
subset = stress_df.loc[
    stress_df["Initial_Capital"] == 30000
]

grid = subset.pivot(
    index="Scenario",
    columns="Mode",
    values="Max Drawdown (%)"
)

grid.plot(
    kind="bar",
    figsize=(12, 7)
)

plt.title("MNQ Extreme Market Stress Test")
plt.ylabel("Maximum Drawdown (%)")
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Extreme_Stress.png",
    dpi=300
)

plt.close()

print("\nCapital and stress testing completed.")
