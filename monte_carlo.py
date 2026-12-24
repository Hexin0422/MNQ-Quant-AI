
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Configuration
INITIAL_CAPITAL = 10000
MULTIPLIER = 2
COST_PER_SIDE = 1.25

MIN_EQUITY = 5000
MAX_LEVERAGE = 3.0
RISK_BUDGET = 0.03
DRAWDOWN_LIMIT = 0.15
COOLDOWN_DAYS = 10

N_SIMULATIONS = 1000
HORIZON = 252
BLOCK_SIZE = 20
SEED = 42

# 2. Load historical market data
market = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

market["Next_Open"] = market["Open"].shift(-1)

market["Daily_Vol"] = (
    market["Close"]
    .pct_change(fill_method=None)
    .rolling(20)
    .std()
    .shift(1)
)

positions = pd.read_csv(
    "reports/backtest_positions.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

data = market.reindex(positions.index)

assert data[[
    "Open", "Next_Open", "Daily_Vol"
]].notna().all().all()

assert positions.isin([-1, 0, 1]).all().all()

open_prices = data["Open"].to_numpy()
next_prices = data["Next_Open"].to_numpy()

market_returns = next_prices / open_prices - 1

historical_vol = data["Daily_Vol"].to_numpy()

strategies = [
    "Buy_and_Hold",
    "Fixed_Single",
    "Expanding_Single",
    "Expanding_Regime",
    "Rolling_Single",
    "Rolling_Regime"
]

modes = {
    "Full_Risk_Control": False,
    "Auto_Recovery": True
}

# 3. Generate block bootstrap indices
rng = np.random.default_rng(SEED)

n_blocks = int(np.ceil(HORIZON / BLOCK_SIZE))

starts = rng.integers(
    0,
    len(data) - BLOCK_SIZE + 1,
    size=(N_SIMULATIONS, n_blocks)
)

sample_indices = (
    starts[:, :, None]
    + np.arange(BLOCK_SIZE)
).reshape(N_SIMULATIONS, -1)

sample_indices = sample_indices[:, :HORIZON]

# 4. Vectorized Monte Carlo engine
def simulate(indices, signal, start_price,
             recovery=False, replay=False,
             initial_capital=None):

    if initial_capital is None:
        initial_capital = INITIAL_CAPITAL

    n_paths, horizon = indices.shape

    equity = np.full(n_paths, initial_capital,
                 dtype=float)

    price = np.full(n_paths, start_price,
                    dtype=float)

    global_peak = equity.copy()
    cycle_peak = equity.copy()

    max_drawdown = np.zeros(n_paths)
    previous = np.zeros(n_paths, dtype=int)

    paused = np.zeros(n_paths, dtype=bool)
    cooldown = np.zeros(n_paths, dtype=int)

    floor_hit = np.zeros(n_paths, dtype=bool)
    active_days = np.zeros(n_paths, dtype=int)
    breakers = np.zeros(n_paths, dtype=int)
    resumes = np.zeros(n_paths, dtype=int)

    equity_paths = np.zeros((n_paths, horizon + 1))
    equity_paths[:, 0] = initial_capital

    for t in range(horizon):

        idx = indices[:, t]

        desired = signal[idx].astype(int)
        volatility = historical_vol[idx]

        # Historical replay or synthetic market
        if replay:
            price = open_prices[idx]
            next_price = next_prices[idx]
        else:
            next_price = price * (
                1 + market_returns[idx]
            )

        # Risk eligibility
        estimated_cost = (
            np.abs(desired - previous)
            * COST_PER_SIDE
        )

        available = equity - estimated_cost

        notional = price * MULTIPLIER

        allowed = (
            (desired != 0)
            & (available >= MIN_EQUITY)
            & (notional <= MAX_LEVERAGE * available)
            & (
                notional * volatility
                <= RISK_BUDGET * available
            )
        )

        contracts = np.where(
            allowed, desired, 0
        )

        # Automatic recovery state machine
        if recovery:

            cooling = paused & (cooldown > 0)

            ready = paused & (cooldown == 0)

            resumed = ready & allowed

            contracts[paused & ~resumed] = 0

            cycle_peak[resumed] = equity[resumed]

            paused[resumed] = False

            resumes += resumed.astype(int)

            cooldown[cooling] -= 1

        # Trading costs and contract PnL
        turnover = np.abs(contracts - previous)

        cost = turnover * COST_PER_SIDE

        if t == horizon - 1:

            cost += (
                np.abs(contracts) * COST_PER_SIDE
            )

        gross_pnl = (
            contracts
            * (next_price - price)
            * MULTIPLIER
        )

        equity += gross_pnl - cost

        active_days += (contracts != 0)

        floor_hit |= equity < MIN_EQUITY

        # Update drawdown statistics
        global_peak = np.maximum(global_peak, equity)

        cycle_peak = np.maximum(cycle_peak, equity)

        drawdown = equity / global_peak - 1

        cycle_drawdown = equity / cycle_peak - 1

        max_drawdown = np.minimum(
            max_drawdown, drawdown
        )

        # Circuit breaker for next period
        if recovery and t < horizon - 1:

            triggered = (
                ~paused
                & (cycle_drawdown <= -DRAWDOWN_LIMIT)
            )

            paused[triggered] = True

            cooldown[triggered] = COOLDOWN_DAYS

            breakers += triggered.astype(int)

        previous = contracts.copy()
        price = next_price.copy()

        equity_paths[:, t + 1] = equity

    return {
        "Final_Equity": equity,
        "Max_Drawdown": max_drawdown,
        "Floor_Hit": floor_hit,
        "Active_Days": active_days,
        "Breakers": breakers,
        "Resumes": resumes,
        "Equity_Paths": equity_paths
    }
if __name__ == "__main__":
    # 5. Verify historical replay
    old = pd.read_csv(
        "reports/auto_recovery_metrics.csv",
        index_col=[0, 1]
    )

    historical_indices = np.arange(
        len(data)
    ).reshape(1, -1)

    for strategy in strategies:

        signal = positions[strategy].to_numpy()

        for mode, enabled in modes.items():

            result = simulate(
                historical_indices,
                signal,
                open_prices[0],
                recovery=enabled,
                replay=True
            )

            expected = old.loc[
                (strategy, mode),
                "Final Equity ($)"
            ]

            assert np.isclose(
                result["Final_Equity"][0],
                expected,
                rtol=0,
                atol=0.01
            ), f"Historical replay mismatch: {strategy}, {mode}"

            expected_dd = old.loc[
                (strategy, mode),
                "Max Drawdown (%)"
            ]

            assert np.isclose(
                result["Max_Drawdown"][0] * 100,
                expected_dd,
                atol=1e-6
            )

    print("Historical replay audit: PASS")

    # 6. Starting price scenarios
    price_scenarios = {
        "Historical_Start": open_prices[0],
        "Latest_Data_Price": next_prices[-1]
    }

    records = []
    path_records = []
    saved_paths = {}

    # 7. Run Monte Carlo experiments
    for scenario, start_price in price_scenarios.items():

        for strategy in strategies:

            signal = positions[strategy].to_numpy()

            for mode, enabled in modes.items():

                result = simulate(
                    sample_indices,
                    signal,
                    start_price,
                    recovery=enabled
                )

                final = result["Final_Equity"]

                returns = (
                    final / INITIAL_CAPITAL - 1
                ) * 100

                dd = result["Max_Drawdown"] * 100

                q05, q50, q95 = np.quantile(
                    final, [0.05, 0.50, 0.95]
                )

                tail_count = int(
                    np.ceil(N_SIMULATIONS * 0.05)
                )

                tail_returns = np.sort(
                    returns
                )[:tail_count]

                records.append({
                    "Scenario": scenario,
                    "Strategy": strategy,
                    "Mode": mode,
                    "Start_Price": start_price,

                    "Mean Return (%)":
                        returns.mean(),

                    "Median Return (%)":
                        np.median(returns),

                    "Loss Probability (%)":
                        (returns < 0).mean() * 100,

                    "Floor Hit Probability (%)":
                        result["Floor_Hit"].mean() * 100,

                    "No Trade Probability (%)":
                        (result["Active_Days"] == 0).mean()
                        * 100,

                    "Median Max Drawdown (%)":
                        np.median(dd),

                    "Drawdown Above 30% Probability (%)":
                        (dd <= -30).mean() * 100,

                    "Tail Mean Return 5 (%)":
                        tail_returns.mean(),

                    "Median Exposure (%)":
                        np.median(result["Active_Days"])
                        / HORIZON * 100,

                    "Mean Circuit Breakers":
                        result["Breakers"].mean(),

                    "Mean Auto Resumes":
                        result["Resumes"].mean(),

                    "Equity P05 ($)": q05,
                    "Equity P50 ($)": q50,
                    "Equity P95 ($)": q95
                })

                path_records.append(pd.DataFrame({
                    "Scenario": scenario,
                    "Strategy": strategy,
                    "Mode": mode,
                    "Simulation": np.arange(N_SIMULATIONS),
                    "Final_Equity": final,
                    "Return_Pct": returns,
                    "Max_Drawdown_Pct": dd,
                    "Floor_Hit": result["Floor_Hit"],
                    "Active_Days": result["Active_Days"]
                }))

                if strategy == "Expanding_Single":

                    saved_paths[(scenario, mode)] = (
                        result["Equity_Paths"]
                    )

    # 8. Construct research reports
    summary = pd.DataFrame(records).set_index([
        "Scenario", "Strategy", "Mode"
    ])

    path_df = pd.concat(
        path_records,
        ignore_index=True
    )

    Path("reports/figures").mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(
        "reports/monte_carlo_metrics.csv"
    )

    path_df.to_csv(
        "reports/monte_carlo_paths.csv",
        index=False
    )

    # 9. Print simulation results
    print("\n===== MONTE CARLO SIMULATION =====")

    print("Simulations per experiment:", N_SIMULATIONS)
    print("Trading horizon:", HORIZON)
    print("Block size:", BLOCK_SIZE)
    print("Total paths:", len(path_df))

    print("\n===== STARTING PRICE SCENARIOS =====")
    print(price_scenarios)

    print("\n===== RETURN AND RISK STATISTICS =====")

    print(summary[[
        "Median Return (%)",
        "Loss Probability (%)",
        "Floor Hit Probability (%)",
        "No Trade Probability (%)",
        "Median Max Drawdown (%)",
        "Median Exposure (%)"
    ]].round(4).to_string())

    print("\n===== FINAL EQUITY DISTRIBUTION =====")

    print(summary[[
        "Equity P05 ($)",
        "Equity P50 ($)",
        "Equity P95 ($)",
        "Tail Mean Return 5 (%)"
    ]].round(2).to_string())

    # 10. Plot Monte Carlo equity fan charts
    for scenario in price_scenarios:

        plt.figure(figsize=(12, 7))

        days = np.arange(HORIZON + 1)

        for mode in modes:

            paths = saved_paths[(scenario, mode)]

            low, median, high = np.quantile(
                paths,
                [0.05, 0.50, 0.95],
                axis=0
            )

            plt.plot(days, median, label=mode)

            plt.fill_between(
                days, low, high, alpha=0.15
            )

        plt.axhline(
            INITIAL_CAPITAL,
            color="gray",
            linestyle="--"
        )

        plt.axhline(
            MIN_EQUITY,
            color="red",
            linestyle=":"
        )

        plt.title(
            f"Expanding Single Monte Carlo: {scenario}"
        )

        plt.xlabel("Trading Days")
        plt.ylabel("Simulated Equity ($)")
        plt.legend()
        plt.grid(alpha=0.2)
        plt.tight_layout()

        plt.savefig(
            f"reports/figures/MNQ_MC_{scenario}.png",
            dpi=300
        )

        plt.close()

    print("\nMonte Carlo simulation completed.")
