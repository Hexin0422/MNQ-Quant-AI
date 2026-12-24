
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import product

import auto_recovery as engine

# 1. Preserve original configuration
original = {
    "MAX_LEVERAGE": engine.MAX_LEVERAGE,
    "DAILY_RISK_BUDGET": engine.DAILY_RISK_BUDGET,
    "DRAWDOWN_LIMIT": engine.DRAWDOWN_LIMIT,
    "COOLDOWN_DAYS": engine.COOLDOWN_DAYS
}

records = []

# 2. Define experiment function
def run_experiment(group, leverage, risk_budget,
                   drawdown, cooldown, recovery):

    engine.MAX_LEVERAGE = leverage
    engine.DAILY_RISK_BUDGET = risk_budget
    engine.DRAWDOWN_LIMIT = drawdown
    engine.COOLDOWN_DAYS = cooldown

    for strategy in engine.strategies:

        result = engine.run_backtest(
            engine.positions[strategy],
            enable_recovery=recovery
        )

        metrics = engine.calculate_metrics(result)

        metrics.update({
            "Experiment": group,
            "Strategy": strategy,
            "Max_Leverage_Limit": leverage,
            "Daily_Risk_Budget": risk_budget,
            "Drawdown_Limit": drawdown,
            "Cooldown_Length": cooldown,
            "Recovery_Enabled": recovery
        })

        records.append(metrics)

# 3. Run parameter experiments
try:

    # Group A: Leverage and volatility budget
    for leverage, budget in product(
        [2.0, 3.0, 4.0],
        [0.02, 0.03, 0.04]
    ):

        run_experiment(
            group="Position_Risk",
            leverage=leverage,
            risk_budget=budget,
            drawdown=0.15,
            cooldown=10,
            recovery=False
        )

    # Group B: Circuit breaker and recovery
    for drawdown, cooldown in product(
        [0.10, 0.15, 0.25],
        [5, 10, 20]
    ):

        run_experiment(
            group="Auto_Recovery",
            leverage=3.0,
            risk_budget=0.03,
            drawdown=drawdown,
            cooldown=cooldown,
            recovery=True
        )

finally:

    for key, value in original.items():
        setattr(engine, key, value)

# 4. Construct results
summary = pd.DataFrame(records)

assert len(summary) == 108

# 5. Verify baseline reproduction
position_base = summary.loc[
    (summary["Experiment"] == "Position_Risk")
    & (summary["Max_Leverage_Limit"] == 3.0)
    & (summary["Daily_Risk_Budget"] == 0.03)
].set_index("Strategy")

recovery_base = summary.loc[
    (summary["Experiment"] == "Auto_Recovery")
    & (summary["Drawdown_Limit"] == 0.15)
    & (summary["Cooldown_Length"] == 10)
].set_index("Strategy")

for strategy in engine.strategies:

    assert np.isclose(
        position_base.loc[strategy, "Final Equity ($)"],
        engine.summary.loc[
            (strategy, "Full_Risk_Control"),
            "Final Equity ($)"
        ]
    )

    assert np.isclose(
        recovery_base.loc[strategy, "Final Equity ($)"],
        engine.summary.loc[
            (strategy, "Auto_Recovery"),
            "Final Equity ($)"
        ]
    )

print("\nBaseline reproduction: PASS")
print("Total experiments:", len(summary))

# 6. Robustness statistics
robustness = summary.groupby(
    ["Strategy", "Experiment"]
).agg(
    Median_Return=("Net Return (%)", "median"),
    Worst_Return=("Net Return (%)", "min"),
    Best_Return=("Net Return (%)", "max"),
    Return_Std=("Net Return (%)", "std"),
    Median_Sharpe=("Sharpe Ratio", "median"),
    Worst_Drawdown=("Max Drawdown (%)", "min"),
    Median_Exposure=("Exposure (%)", "median"),
    Positive_Return_Rate=(
        "Net Return (%)",
        lambda x: (x > 0).mean() * 100
    )
)

print("\n===== PARAMETER ROBUSTNESS =====")
print(robustness.round(4).to_string())

# 7. Detailed analysis of Expanding Single
position_data = summary.loc[
    (summary["Strategy"] == "Expanding_Single")
    & (summary["Experiment"] == "Position_Risk")
]

recovery_data = summary.loc[
    (summary["Strategy"] == "Expanding_Single")
    & (summary["Experiment"] == "Auto_Recovery")
]

position_grid = position_data.pivot(
    index="Max_Leverage_Limit",
    columns="Daily_Risk_Budget",
    values="Net Return (%)"
)

recovery_grid = recovery_data.pivot(
    index="Drawdown_Limit",
    columns="Cooldown_Length",
    values="Net Return (%)"
)

print("\n===== EXPANDING SINGLE: POSITION RISK =====")
print(position_grid.round(4).to_string())

print("\n===== EXPANDING SINGLE: AUTO RECOVERY =====")
print(recovery_grid.round(4).to_string())

# 8. Heatmap plotting
def plot_heatmap(grid, title, xlabel,
                 ylabel, filename):

    fig, ax = plt.subplots(figsize=(8, 6))

    values = grid.values

    limit = max(
        np.abs(values).max(),
        1
    )

    im = ax.imshow(
        values,
        cmap="RdYlGn",
        vmin=-limit,
        vmax=limit,
        aspect="auto"
    )

    ax.set_xticks(
        np.arange(len(grid.columns))
    )

    ax.set_xticklabels(grid.columns)

    ax.set_yticks(
        np.arange(len(grid.index))
    )

    ax.set_yticklabels(grid.index)

    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            ax.text(
                j, i,
                f"{values[i, j]:.1f}%",
                ha="center",
                va="center",
                color="black"
            )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    fig.colorbar(
        im, ax=ax,
        label="Net Return (%)"
    )

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

# 9. Save research reports
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

summary.to_csv(
    "reports/parameter_sensitivity.csv",
    index=False
)

robustness.to_csv(
    "reports/parameter_robustness.csv"
)

position_grid.to_csv(
    "reports/position_risk_grid.csv"
)

recovery_grid.to_csv(
    "reports/recovery_parameter_grid.csv"
)

# 10. Generate heatmaps
plot_heatmap(
    position_grid,
    "Expanding Single: Position Risk",
    "Daily Risk Budget",
    "Maximum Leverage",
    "reports/figures/MNQ_Position_Risk_Heatmap.png"
)

plot_heatmap(
    recovery_grid,
    "Expanding Single: Auto Recovery",
    "Cooldown Days",
    "Drawdown Limit",
    "reports/figures/MNQ_Recovery_Heatmap.png"
)

print("\nParameter sensitivity completed.")
