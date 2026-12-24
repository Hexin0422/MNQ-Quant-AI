
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import auto_recovery as engine

# 1. Stress testing configuration
cost_scenarios = {
    "Baseline": 1.25,
    "Moderate": 2.50,
    "High": 5.00,
    "Extreme": 10.00
}

modes = {
    "Full_Risk_Control": False,
    "Auto_Recovery": True
}

original_cost = engine.COST_PER_SIDE

records = []
baseline_ledgers = {}

# 2. Run stress testing experiments
try:

    for scenario, cost in cost_scenarios.items():

        engine.COST_PER_SIDE = cost

        for strategy in engine.strategies:

            for mode, enabled in modes.items():

                result = engine.run_backtest(
                    engine.positions[strategy],
                    enable_recovery=enabled
                )

                metrics = engine.calculate_metrics(
                    result
                )

                metrics["Scenario"] = scenario
                metrics["Strategy"] = strategy
                metrics["Mode"] = mode
                metrics["Cost_Per_Side"] = cost

                records.append(metrics)

                if scenario == "Baseline":

                    baseline_ledgers[
                        (strategy, mode)
                    ] = result

finally:

    engine.COST_PER_SIDE = original_cost

# 3. Construct stress testing report
summary = pd.DataFrame(records)

# 4. Verify original results
baseline = summary.loc[
    summary["Scenario"] == "Baseline"
].set_index(["Strategy", "Mode"])

assert np.allclose(
    baseline["Final Equity ($)"]
    .reindex(engine.summary.index),

    engine.summary["Final Equity ($)"]
)

print("\nBaseline reproduction: PASS")

# 5. Audit identical strategy results
buy = baseline_ledgers[
    ("Buy_and_Hold", "Auto_Recovery")
]

rolling = baseline_ledgers[
    ("Rolling_Regime", "Auto_Recovery")
]

same_positions = np.array_equal(
    buy["Contracts"].values,
    rolling["Contracts"].values
)

print("\n===== RECOVERY AUDIT =====")

print(
    "Buy and Hold vs Rolling Regime"
    " identical positions:",
    same_positions
)

regime = baseline_ledgers[
    ("Expanding_Regime", "Auto_Recovery")
]

waiting = regime.loc[
    regime["Risk_Decision"]
    .str.startswith("Waiting_")
]

print("\nExpanding Regime waiting reasons:")

print(
    waiting["Risk_Decision"].value_counts()
)

# 6. Compare performance across cost scenarios
returns = summary.pivot(
    index=["Strategy", "Mode"],
    columns="Scenario",
    values="Net Return (%)"
)

scenario_order = list(cost_scenarios.keys())

returns = returns[scenario_order]

drawdowns = summary.pivot(
    index=["Strategy", "Mode"],
    columns="Scenario",
    values="Max Drawdown (%)"
)[scenario_order]

sharpe = summary.pivot(
    index=["Strategy", "Mode"],
    columns="Scenario",
    values="Sharpe Ratio"
)[scenario_order]

print("\n===== COST SENSITIVITY TEST =====")

print("Experiments:", len(summary))

print("\n===== NET RETURN (%) =====")
print(returns.round(4).to_string())

print("\n===== MAX DRAWDOWN (%) =====")
print(drawdowns.round(4).to_string())

print("\n===== SHARPE RATIO =====")
print(sharpe.round(4).to_string())

# 7. Calculate deterioration under extreme costs
impact = pd.DataFrame({
    "Baseline_Return": returns["Baseline"],
    "Extreme_Return": returns["Extreme"]
})

impact["Return_Change_PP"] = (
    impact["Extreme_Return"]
    - impact["Baseline_Return"]
)

print("\n===== EXTREME COST IMPACT =====")
print(impact.round(4).to_string())

# 8. Save stress testing results
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

summary.to_csv(
    "reports/cost_sensitivity_metrics.csv",
    index=False
)

returns.to_csv(
    "reports/cost_sensitivity_returns.csv"
)

drawdowns.to_csv(
    "reports/cost_sensitivity_drawdowns.csv"
)

impact.to_csv(
    "reports/cost_sensitivity_impact.csv"
)

# 9. Plot transaction cost sensitivity
fig, axes = plt.subplots(
    3, 2, figsize=(16, 13)
)

for ax, strategy in zip(
    axes.flatten(),
    engine.strategies
):

    for mode in modes:

        subset = summary.loc[
            (summary["Strategy"] == strategy)
            & (summary["Mode"] == mode)
        ].sort_values("Cost_Per_Side")

        ax.plot(
            subset["Cost_Per_Side"],
            subset["Net Return (%)"],
            marker="o",
            label=mode
        )

    ax.axhline(
        0, color="gray", linestyle="--"
    )

    ax.set_title(strategy)
    ax.set_xlabel("Cost Per Side ($)")
    ax.set_ylabel("Net Return (%)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

plt.suptitle(
    "MNQ Transaction Cost Stress Testing",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Cost_Sensitivity.png",
    dpi=300
)

plt.close()

print("\nCost sensitivity analysis completed.")
