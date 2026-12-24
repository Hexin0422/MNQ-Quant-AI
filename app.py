
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st


# ==================================================
# 1. Page configuration
# ==================================================

st.set_page_config(
    page_title="MNQ Quant AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent


# ==================================================
# 2. Custom CSS
# ==================================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 10px;
    padding: 18px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. Shared configuration
# ==================================================

ROOT = BASE_DIR

REPORTS = ROOT / "reports"

STRATEGIES = [
    "Buy_and_Hold",
    "Fixed_Single",
    "Expanding_Single",
    "Expanding_Regime",
    "Rolling_Single",
    "Rolling_Regime",
]


# ==================================================
# 4. Shared utility functions
# ==================================================

def read_csv(rel):

    path = ROOT / rel

    if not path.is_file():

        st.warning(
            f"Missing research output: {rel}. "
            "Generate it with the corresponding research script."
        )

        return None

    try:

        df = pd.read_csv(path).rename(
            columns=lambda c: str(c).strip()
        )

        if df.empty:

            st.warning(f"No rows in {rel}.")

            return None

        return df

    except (OSError, ValueError, pd.errors.ParserError) as exc:

        st.error(f"Cannot read {rel}: {exc}")

        return None


def report(name):

    return read_csv("reports/" + name + ".csv")


def table(df):

    if df is not None:

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
        )


def show_report(name, title=None):

    st.subheader(
        title or name.replace("_", " ").title()
    )

    df = report(name)

    table(df)

    return df


def figure(name, caption=None):

    path = REPORTS / "figures" / (name + ".png")

    if path.is_file():

        st.image(
            str(path),
            caption=caption or name.replace("_", " "),
            use_container_width=True,
        )

    else:

        st.caption(
            f"Figure not found: {path.name}"
        )


def series_chart(df, date_col, columns):

    if df is None:
        return

    columns = [
        c for c in columns
        if c in df.columns
    ]

    if not columns or date_col not in df.columns:

        st.caption(
            "Chart requires a date column and "
            "numeric series; see the original table instead."
        )

        return

    frame = df[
        [date_col] + columns
    ].copy()

    frame[date_col] = pd.to_datetime(
        frame[date_col],
        errors="coerce",
    )

    for c in columns:

        frame[c] = pd.to_numeric(
            frame[c],
            errors="coerce",
        )

    frame = (
        frame
        .dropna(subset=[date_col])
        .sort_values(date_col)
        .set_index(date_col)
        .dropna(how="all")
    )

    if not frame.empty:

        st.line_chart(frame)

    else:

        st.caption(
            "No valid observations for this chart."
        )


def result_view(result):

    if not isinstance(result, dict):

        st.write(result)

        return

    if (
        result.get("error")
        or result.get("status") == "error"
    ):

        st.error(
            str(result.get("error") or result)
        )

        return

    scalars = {
        k: v
        for k, v in result.items()
        if isinstance(
            v,
            (str, int, float, bool, type(None))
        )
    }

    if scalars:

        st.dataframe(
            pd.DataFrame({
                "Metric": list(scalars),
                "Value": [
                    str(v)
                    for v in scalars.values()
                ],
            }),
            hide_index=True,
            use_container_width=True,
        )

    for key, value in result.items():

        if isinstance(value, dict):

            st.markdown(
                "**"
                + key.replace("_", " ").title()
                + "**"
            )

            if all(
                isinstance(
                    x,
                    (str, int, float, bool, type(None))
                )
                for x in value.values()
            ):

                st.dataframe(
                    pd.DataFrame({
                        "Metric": list(value),
                        "Value": [
                            str(x)
                            for x in value.values()
                        ],
                    }),
                    hide_index=True,
                    use_container_width=True,
                )

            else:

                st.write(value)

        elif (
            isinstance(value, list)
            and len(value) <= 50
        ):

            if value and all(
                isinstance(x, dict)
                for x in value
            ):

                table(pd.DataFrame(value))

            else:

                st.write(key, value)

    with st.expander(
        "Original structured tool output"
    ):

        import json

        st.json(
            json.loads(
                json.dumps(
                    result,
                    default=lambda x: (
                        x.tolist()
                        if hasattr(x, "tolist")
                        else str(x)
                    ),
                )
            ),
            expanded=False,
        )


def run_tool(
    form_key,
    label,
    fn,
    arguments,
    submitted,
):

    state_key = (
        "dashboard_result_" + form_key
    )

    if submitted:

        st.session_state.pop(
            state_key,
            None,
        )

        try:

            with st.spinner(label):

                result = fn(**arguments)

            st.session_state[state_key] = (
                dict(arguments),
                result,
            )

        except Exception as exc:

            st.error(
                "Research calculation failed: "
                f"{type(exc).__name__}: {exc}"
            )

    if state_key in st.session_state:

        params, result = (
            st.session_state[state_key]
        )

        st.caption(
            "Parameters of the displayed experiment: "
            + ", ".join(
                f"{k}={v}"
                for k, v in params.items()
            )
        )

        result_view(result)


def call_backend(module, function):

    def run(**kwargs):

        from importlib import import_module

        return getattr(
            import_module(module),
            function,
        )(**kwargs)

    return run


# ==================================================
# 5. Overview
# ==================================================

def overview():

    st.title("MNQ Quant AI")

    st.subheader(
        "Quantitative Futures Research "
        "& Risk Intelligence Platform"
    )

    st.caption(
        "An integrated framework for financial "
        "econometrics, machine learning, "
        "strategy backtesting and risk analysis."
    )

    st.divider()

    market = read_csv(
        "data/raw/MNQ_daily.csv"
    )

    audit = report(
        "data_integrity_checks"
    )

    futures = report(
        "futures_metrics"
    )

    paths_file = (
        REPORTS / "monte_carlo_paths.csv"
    )

    saved_paths = None

    if paths_file.is_file():

        try:

            saved_paths = len(
                pd.read_csv(
                    paths_file,
                    usecols=["Simulation"],
                )
            )

        except (OSError, ValueError):

            pass

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Market Observations",
        f"{len(market):,}"
        if market is not None
        else "N/A",
    )

    model_count = sum(
        (
            REPORTS / f"{name}_metrics.csv"
        ).is_file()
        for name in (
            "ols",
            "ridge",
            "lasso",
            "logistic",
            "xgboost",
            "regime",
            "walk_forward",
        )
    )

    col2.metric(
        "Saved Model Evaluations",
        model_count,
    )

    col3.metric(
        "Saved Simulation Rows",
        f"{saved_paths:,}"
        if saved_paths is not None
        else "N/A",
    )

    passed = (
        int(
            audit["Status"]
            .astype(str)
            .str.upper()
            .eq("PASS")
            .sum()
        )
        if audit is not None
        and "Status" in audit
        else None
    )

    col4.metric(
        "Saved Data Audit",
        f"{passed}/{len(audit)}"
        if passed is not None
        else "N/A",
    )

    st.divider()

    st.subheader(
        "Historical MNQ Market Price"
    )

    series_chart(
        market,
        "Date",
        ["Close"],
    )

    st.caption(
        "Historical continuous futures prices. "
        "Not a live market feed."
    )

    st.divider()

    left, right = st.columns(2)

    if futures is not None:

        performance = (
            futures.rename(
                columns={
                    futures.columns[0]: "Strategy"
                }
            )
            .set_index("Strategy")
        )

        with left:

            st.subheader(
                "Strategy Performance"
            )

            if "Net Return (%)" in performance:

                st.bar_chart(
                    performance["Net Return (%)"]
                )

            else:

                table(futures)

        with right:

            st.subheader(
                "Maximum Drawdown"
            )

            if "Max Drawdown (%)" in performance:

                st.bar_chart(
                    performance[
                        "Max Drawdown (%)"
                    ]
                )

    st.divider()

    st.subheader(
        "Research Architecture"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            "### Statistical Research"
        )

        st.markdown("""
- Return distribution
- Volatility analysis
- Autocorrelation
- GARCH modeling
- Regression diagnostics
        """)

    with col2:

        st.markdown(
            "### Predictive Modeling"
        )

        st.markdown("""
- OLS regression
- Ridge and Lasso
- Logistic regression
- XGBoost
- Walk-forward learning
        """)

    with col3:

        st.markdown(
            "### Risk Intelligence"
        )

        st.markdown("""
- Futures backtesting
- Dynamic risk control
- Automatic recovery
- Monte Carlo simulation
- Extreme stress testing
        """)

    st.divider()

    st.warning(
        "Research limitations: continuous futures "
        "data, unverified contract rolls, "
        "hypothetical execution costs, "
        "and no independent untouched holdout."
    )


# ==================================================
# 6. Market Analysis
# ==================================================

def market_analysis():

    st.caption(
        "Historical daily MNQ data • no live prices"
    )

    df = read_csv(
        "data/raw/MNQ_daily.csv"
    )

    if (
        df is not None
        and {"Date", "Close"}.issubset(df.columns)
    ):

        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce",
        )

        df["Close"] = pd.to_numeric(
            df["Close"],
            errors="coerce",
        )

        df = (
            df.dropna(
                subset=["Date", "Close"]
            )
            .sort_values("Date")
        )

        if len(df) >= 2:

            df["Daily return (%)"] = (
                df["Close"]
                .pct_change(fill_method=None)
                * 100
            )

            df[
                "20-day annualized volatility (%)"
            ] = (
                df["Daily return (%)"]
                .rolling(20)
                .std()
                * np.sqrt(252)
            )

            lo = df["Date"].min().date()

            hi = df["Date"].max().date()

            dates = st.date_input(
                "Observation period",
                value=(lo, hi),
                min_value=lo,
                max_value=hi,
                key="market_dates",
            )

            if (
                isinstance(dates, (tuple, list))
                and len(dates) == 2
            ):

                view = df[
                    df["Date"].dt.date.between(
                        dates[0],
                        dates[1],
                    )
                ].copy()

            else:

                view = df.iloc[:0]

            if not view.empty:

                col1, col2, col3 = (
                    st.columns(3)
                )

                col1.metric(
                    "Last close in selection",
                    f"{view['Close'].iloc[-1]:,.2f}",
                )

                col2.metric(
                    "Observations",
                    f"{len(view):,}",
                )

                vol = (
                    view["Daily return (%)"].std()
                    * np.sqrt(252)
                )

                col3.metric(
                    "Annualized daily volatility",
                    f"{vol:.2f}%"
                    if pd.notna(vol)
                    else "N/A",
                )

                series_chart(
                    view,
                    "Date",
                    ["Close"],
                )

                if "Volume" in view:

                    st.subheader("Daily volume")

                    series_chart(
                        view,
                        "Date",
                        ["Volume"],
                    )

                st.subheader(
                    "Daily returns and rolling volatility"
                )

                series_chart(
                    view,
                    "Date",
                    ["Daily return (%)"],
                )

                series_chart(
                    view,
                    "Date",
                    [
                        "20-day annualized volatility (%)"
                    ],
                )

                returns = (
                    view["Daily return (%)"]
                    .replace(
                        [np.inf, -np.inf],
                        np.nan,
                    )
                    .dropna()
                )

                if len(returns):

                    counts, edges = np.histogram(
                        returns,
                        bins=40,
                    )

                    st.subheader(
                        "Return distribution"
                    )

                    st.bar_chart(
                        pd.DataFrame({
                            "Return bin midpoint (%)": (
                                edges[:-1]
                                + edges[1:]
                            ) / 2,
                            "Count": counts,
                        }).set_index(
                            "Return bin midpoint (%)"
                        )
                    )

                with st.expander(
                    "Selected historical observations"
                ):

                    table(view)

            else:

                st.info(
                    "Select a complete date range "
                    "with observations."
                )

    elif df is not None:

        st.warning(
            "Market CSV lacks Date or Close. "
            "Showing original data."
        )

        table(df)

    st.divider()

    st.subheader(
        "Distribution and dependence "
        "(saved full-sample figures)"
    )

    left, right = st.columns(2)

    with left:

        figure("MNQ_QQ_plot")

    with right:

        figure("MNQ_autocorrelation")

    st.subheader(
        "Volatility forecasting and market regimes"
    )

    figure("MNQ_GARCH")

    figure("MNQ_Market_Regime")

    with st.expander(
        "Additional full-sample market figures"
    ):

        figure("MNQ_distribution")

        figure("MNQ_volatility")

    with st.expander(
        "GARCH forecasts and regime statistics"
    ):

        table(report("garch_forecasts"))

        table(report("regime_test_statistics"))


# ==================================================
# 7. Model Performance
# ==================================================

def model_performance():

    st.caption(
        "Saved model evaluations. Regression and "
        "classification metrics are not directly comparable."
    )

    options = {
        "OLS": "ols",
        "Ridge": "ridge",
        "Lasso": "lasso",
        "Logistic Regression": "logistic",
        "XGBoost": "xgboost",
        "Market Regime": "regime",
        "Walk-forward": "walk_forward",
    }

    model = st.selectbox(
        "Model",
        list(options),
        key="model_choice",
    )

    prefix = options[model]

    show_report(
        prefix + "_metrics",
        "Evaluation metrics",
    )

    pred = report(
        prefix + "_predictions"
    )

    if pred is not None:

        st.subheader(
            "Saved out-of-sample predictions"
        )

        table(pred)

        date_col = next(
            (
                x for x in [
                    "Date",
                    "Entry_Date",
                    "Exit_Date",
                ]
                if x in pred.columns
            ),
            None,
        )

        if date_col:

            numeric_columns = [
                c for c in pred.columns
                if c != date_col
                and pd.api.types.is_numeric_dtype(
                    pred[c]
                )
                and c != "High_Vol"
            ]

            if numeric_columns:

                chosen = st.multiselect(
                    "Prediction columns to plot "
                    "(check units before combining)",
                    numeric_columns,
                    default=[],
                    key="model_plot_" + prefix,
                )

                if chosen:

                    series_chart(
                        pred,
                        date_col,
                        chosen,
                    )

    extra = {
        "ols": [
            "ols_coefficients",
            "regression_diagnostics",
        ],
        "ridge": [
            "ridge_coefficients",
            "ridge_cv_results",
        ],
        "lasso": [
            "lasso_coefficients",
            "lasso_cv_results",
        ],
        "logistic": [
            "logistic_coefficients",
            "logistic_cv_results",
        ],
        "xgboost": [
            "xgboost_importance",
            "xgboost_cv_results",
        ],
        "regime": [
            "regime_train_statistics",
            "regime_test_statistics",
        ],
        "walk_forward": [],
    }

    for name in extra[prefix]:

        with st.expander(
            name.replace("_", " ").title()
        ):

            table(report(name))

    model_figures = {
        "ridge": [
            "MNQ_Ridge_CV",
            "MNQ_Ridge_Coefficients",
        ],
        "xgboost": [
            "MNQ_XGBoost_Importance",
        ],
        "walk_forward": [
            "MNQ_Dynamic_Beta",
            "MNQ_Regime_Dynamic_Beta",
        ],
    }

    for name in model_figures.get(
        prefix,
        [],
    ):

        figure(name)

    with st.expander(
        "Other saved model metrics"
    ):

        for label, p in options.items():

            if p != prefix:

                st.markdown(
                    "**" + label + "**"
                )

                table(
                    report(p + "_metrics")
                )


# ==================================================
# 8. Backtesting
# ==================================================

def backtesting():

    st.caption(
        "Historical simulated trades; hypothetical "
        "transaction costs and margin assumptions."
    )

    tab1, tab2 = st.tabs([
        "Saved backtests",
        "Run historical replay",
    ])

    with tab1:

        choice = st.radio(
            "Backtest engine",
            [
                "Futures (integer contracts)",
                "Exposure-based",
            ],
            horizontal=True,
            key="bt_engine",
        )

        prefix = (
            "futures"
            if choice.startswith("Futures")
            else "backtest"
        )

        show_report(
            prefix + "_metrics",
            "Strategy performance",
        )

        equity = report(
            prefix + "_equity"
        )

        if equity is not None:

            date_col = next(
                (
                    c for c in [
                        "Date",
                        "Entry_Date",
                        "Exit_Date",
                    ]
                    if c in equity.columns
                ),
                None,
            )

            columns = [
                c for c in equity.columns
                if c != date_col
                and pd.api.types.is_numeric_dtype(
                    equity[c]
                )
                and not c.startswith("Unnamed:")
            ]

            if date_col and columns:

                selected = st.multiselect(
                    "Strategies to compare",
                    columns,
                    default=columns[
                        :min(4, len(columns))
                    ],
                    key="bt_curves_" + prefix,
                )

                st.subheader(
                    "Equity curves"
                )

                series_chart(
                    equity,
                    date_col,
                    selected,
                )

                st.subheader(
                    "Drawdowns (original stored units)"
                )

                series_chart(
                    report(
                        prefix + "_drawdown"
                    ),
                    date_col,
                    selected,
                )

            else:

                table(equity)

        if prefix == "futures":

            available = sorted(
                p.stem
                for p in (
                    REPORTS / "futures_trades"
                ).glob("*.csv")
            )

            if available:

                strategy = st.selectbox(
                    "Trading ledger",
                    available,
                    key="bt_ledger",
                )

                table(
                    read_csv(
                        f"reports/futures_trades/{strategy}.csv"
                    )
                )

    with tab2:

        with st.form("bt_replay_form"):

            strategy = st.selectbox(
                "Strategy",
                STRATEGIES,
                index=2,
                key="bt_dynamic_strategy",
            )

            capital = st.number_input(
                "Initial simulated capital ($)",
                min_value=1000,
                max_value=10000000,
                value=35000,
                step=1000,
                key="bt_capital",
            )

            recovery = st.checkbox(
                "Enable automatic recovery",
                value=True,
                key="bt_recovery",
            )

            submitted = st.form_submit_button(
                "Run historical replay"
            )

        run_tool(
            "bt_replay",
            "Running historical replay...",
            call_backend(
                "agent_backtest",
                "run_historical_backtest",
            ),
            dict(
                strategy=strategy,
                capital=capital,
                recovery=recovery,
            ),
            submitted,
        )


# ==================================================
# 9. Risk Management
# ==================================================

def risk_management():

    st.caption(
        "Historical risk metrics and hypothetical "
        "entry constraints; not actual broker margin rules."
    )

    show_report(
        "risk_audit",
        "Historical tail risk and leverage",
    )

    figure("MNQ_Tail_Risk")

    st.divider()

    show_report(
        "risk_control_metrics",
        "Risk control comparison",
    )

    figure("MNQ_Risk_Control")

    st.divider()

    show_report(
        "auto_recovery_metrics",
        "Automatic recovery comparison",
    )

    figure("MNQ_Auto_Recovery")

    available = sorted(
        p.stem
        for p in (
            REPORTS / "recovery_ledgers"
        ).glob("*.csv")
    )

    if available:

        strategy = st.selectbox(
            "Recovery ledger",
            available,
            key="risk_ledger",
        )

        ledger = read_csv(
            f"reports/recovery_ledgers/{strategy}.csv"
        )

        if ledger is not None:

            series_chart(
                ledger,
                "Date",
                [
                    "Global_Drawdown",
                    "Cycle_Drawdown",
                ],
            )

            with st.expander(
                "Full recovery ledger"
            ):

                table(ledger)

    with st.expander(
        "Compare recovery on shared simulated paths"
    ):

        with st.form(
            "risk_compare_form"
        ):

            strategy = st.selectbox(
                "Strategy",
                STRATEGIES,
                index=2,
                key="risk_strategy",
            )

            capital = st.number_input(
                "Initial simulated capital ($)",
                min_value=1000,
                max_value=10000000,
                value=35000,
                step=1000,
                key="risk_capital",
            )

            n = st.number_input(
                "Paired paths",
                min_value=100,
                max_value=2000,
                value=1000,
                step=100,
                key="risk_n",
            )

            submitted = st.form_submit_button(
                "Compare recovery"
            )

        run_tool(
            "risk_compare",
            "Running paired comparison...",
            call_backend(
                "agent_experiments",
                "compare_recovery",
            ),
            dict(
                strategy=strategy,
                capital=capital,
                n_simulations=n,
            ),
            submitted,
        )


# ==================================================
# 10. Monte Carlo
# ==================================================

def monte_carlo():

    st.caption(
        "Historical block bootstrap • "
        "252 trading days • 20-day blocks. "
        "Conditional simulations, not market forecasts."
    )

    tab1, tab2 = st.tabs([
        "New experiment",
        "Saved simulations",
    ])

    with tab1:

        with st.form("mc_form"):

            method = st.radio(
                "Experiment",
                [
                    "Single simulation",
                    "Paired recovery comparison",
                    "Paired bootstrap inference",
                ],
            )

            strategy = st.selectbox(
                "Strategy",
                STRATEGIES,
                index=2,
                key="mc_strategy",
            )

            capital = st.number_input(
                "Initial simulated capital ($)",
                min_value=1000,
                max_value=10000000,
                value=35000,
                step=1000,
                key="mc_capital",
            )

            n = st.number_input(
                "Simulation paths (per condition)",
                min_value=100,
                max_value=2000,
                value=1000,
                step=100,
                key="mc_n",
            )

            recovery = st.checkbox(
                "Automatic recovery "
                "(single simulation only)",
                value=True,
                key="mc_recovery",
            )

            submitted = st.form_submit_button(
                "Run experiment"
            )

        arguments = dict(
            strategy=strategy,
            capital=capital,
            n_simulations=n,
        )

        if method == "Single simulation":

            fn = call_backend(
                "agent_simulation",
                "run_monte_carlo",
            )

            arguments["recovery"] = recovery

        elif method == "Paired recovery comparison":

            fn = call_backend(
                "agent_experiments",
                "compare_recovery",
            )

        else:

            fn = call_backend(
                "agent_inference",
                "infer_recovery_effect",
            )

        st.caption(
            "Paired inference intervals quantify "
            "simulation sampling uncertainty, "
            "not uncertainty about future markets."
        )

        run_tool(
            "mc_" + method,
            "Running simulation...",
            fn,
            arguments,
            submitted,
        )

    with tab2:

        show_report(
            "monte_carlo_metrics",
            "Saved simulation results",
        )

        paths = report(
            "monte_carlo_paths"
        )

        required_columns = {
            "Scenario",
            "Strategy",
            "Mode",
            "Final_Equity",
        }

        if (
            paths is not None
            and required_columns.issubset(
                paths.columns
            )
            and not paths.dropna(
                subset=[
                    "Scenario",
                    "Strategy",
                    "Mode",
                ]
            ).empty
        ):

            paths = paths.dropna(
                subset=[
                    "Scenario",
                    "Strategy",
                    "Mode",
                ]
            )

            scenario = st.selectbox(
                "Starting price scenario",
                paths["Scenario"].dropna().unique(),
                key="mc_saved_scenario",
            )

            selected = paths[
                paths["Scenario"] == scenario
            ]

            strategy = st.selectbox(
                "Saved strategy",
                selected["Strategy"].dropna().unique(),
                key="mc_saved_strategy",
            )

            selected = selected[
                selected["Strategy"] == strategy
            ]

            if not selected.empty:

                mode = st.selectbox(
                    "Saved risk mode",
                    selected["Mode"].dropna().unique(),
                    key="mc_saved_mode",
                )

                values = (
                    pd.to_numeric(
                        selected.loc[
                            selected["Mode"] == mode,
                            "Final_Equity",
                        ],
                        errors="coerce",
                    )
                    .replace(
                        [np.inf, -np.inf],
                        np.nan,
                    )
                    .dropna()
                )

                if len(values):

                    counts, edges = np.histogram(
                        values,
                        bins=30,
                    )

                    st.subheader(
                        "Simulated final equity distribution"
                    )

                    st.bar_chart(
                        pd.DataFrame({
                            "Final equity bin midpoint ($)": (
                                edges[:-1]
                                + edges[1:]
                            ) / 2,
                            "Count": counts,
                        }).set_index(
                            "Final equity bin midpoint ($)"
                        )
                    )

        figure(
            "MNQ_MC_Historical_Start"
        )

        figure(
            "MNQ_MC_Latest_Data_Price"
        )


# ==================================================
# 11. Stress Testing
# ==================================================

def stress_testing():

    st.caption(
        "Hypothetical scenarios and sensitivity "
        "analysis; no actual broker orders."
    )

    tab1, tab2, tab3 = st.tabs([
        "Capital and extreme stress",
        "Cost and risk parameters",
        "New capital experiment",
    ])

    with tab1:

        show_report(
            "capital_adequacy",
            "Saved capital adequacy experiments",
        )

        figure(
            "MNQ_Capital_Adequacy"
        )

        show_report(
            "extreme_stress_test",
            "Saved extreme stress scenarios",
        )

        figure(
            "MNQ_Extreme_Stress"
        )

    with tab2:

        show_report(
            "cost_sensitivity_metrics",
            "Transaction cost sensitivity",
        )

        figure(
            "MNQ_Cost_Sensitivity"
        )

        show_report(
            "parameter_robustness",
            "Risk parameter sensitivity",
        )

        figure(
            "MNQ_Position_Risk_Heatmap"
        )

        figure(
            "MNQ_Recovery_Heatmap"
        )

        with st.expander(
            "Detailed parameter grid"
        ):

            table(
                report(
                    "parameter_sensitivity"
                )
            )

    with tab3:

        with st.form("capital_form"):

            strategy = st.selectbox(
                "Strategy",
                STRATEGIES,
                index=2,
                key="stress_strategy",
            )

            raw = st.text_input(
                "Capital levels ($), comma-separated "
                "(2–8 distinct values)",
                "10000, 20000, 30000, 35000, 50000",
            )

            n = st.number_input(
                "Paths per level and risk mode",
                min_value=100,
                max_value=2000,
                value=1000,
                step=100,
                key="stress_paths",
            )

            submitted = st.form_submit_button(
                "Run capital sensitivity"
            )

        try:

            levels = [
                float(x.strip())
                for x in raw.split(",")
            ]

            valid = (
                2 <= len(levels) <= 8
                and len(set(levels)) == len(levels)
                and all(
                    np.isfinite(x)
                    and 1000 <= x <= 10000000
                    for x in levels
                )
            )

        except ValueError:

            levels = []

            valid = False

        if not valid:

            st.warning(
                "Enter 2–8 distinct numbers "
                "between 1,000 and 10,000,000 "
                "(no thousands separators)."
            )

        if valid:

            run_tool(
                "capital_sensitivity",
                "Running capital sensitivity...",
                call_backend(
                    "agent_sensitivity",
                    "run_capital_sensitivity",
                ),
                dict(
                    strategy=strategy,
                    capital_levels=levels,
                    n_simulations=n,
                ),
                submitted,
            )


# ==================================================
# 12. Data Audit
# ==================================================

def data_audit():

    st.caption(
        "Saved data-quality checks and anomaly "
        "heuristics; a pass does not establish "
        "absence of all look-ahead bias."
    )

    checks = report(
        "data_integrity_checks"
    )

    if checks is not None:

        if "Status" in checks:

            status = (
                checks["Status"]
                .astype(str)
                .str.strip()
                .str.upper()
            )

            col1, col2, col3 = (
                st.columns(3)
            )

            col1.metric(
                "Recorded checks",
                len(checks),
            )

            col2.metric(
                "PASS",
                int(
                    (status == "PASS").sum()
                ),
            )

            col3.metric(
                "Other status",
                int(
                    (status != "PASS").sum()
                ),
            )

        table(checks)

    st.divider()

    show_report(
        "market_anomalies",
        "Flagged market observations",
    )

    show_report(
        "roll_window_analysis",
        "Potential roll-window anomalies",
    )

    st.divider()

    st.subheader(
        "Data fingerprint"
    )

    fingerprint_path = (
        REPORTS / "data_fingerprint.txt"
    )

    if fingerprint_path.is_file():

        st.code(
            fingerprint_path.read_text(
                encoding="utf-8",
                errors="replace",
            ),
            language=None,
        )

        st.caption(
            "Stored fingerprint from the previous audit."
        )

    else:

        st.warning(
            "Saved fingerprint not found."
        )

    import hashlib

    raw = (
        ROOT / "data/raw/MNQ_daily.csv"
    )

    if raw.is_file():

        current_hash = hashlib.sha256(
            raw.read_bytes()
        ).hexdigest()

        st.caption(
            "Current MNQ_daily.csv SHA-256 "
            "(computed now)"
        )

        st.code(
            current_hash,
            language=None,
        )

        if fingerprint_path.is_file():

            import re

            stored = re.findall(
                r"(?i)\b[0-9a-f]{64}\b",
                fingerprint_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                ),
            )

            if len(stored) == 1:

                if stored[0].lower() == current_hash:

                    st.success(
                        "Current MNQ file matches "
                        "the recorded fingerprint."
                    )

                else:

                    st.warning(
                        "Fingerprint differs. "
                        "Saved audit may refer "
                        "to another snapshot."
                    )

    st.caption(
        "Saved audit checks are not automatically rerun. "
        "Potential roll windows are heuristics, "
        "not verified contract-roll dates."
    )


# ==================================================
# 13. AI Assistant
# ==================================================

def ai_assistant():

    st.info(
        "Open the existing Research Agent page "
        "from the sidebar to interact with the AI."
    )

    if (
        hasattr(st, "page_link")
        and (
            ROOT / "pages/1_Research_Agent.py"
        ).is_file()
    ):

        st.page_link(
            "pages/1_Research_Agent.py",
            label="Open Research Agent",
        )


# ==================================================
# Forward Testing Dashboard
# ==================================================

def forward_testing():

    import json

    from contextlib import closing

    from forward_evaluation import (
        get_forward_performance,
        connect_readonly
    )

    from forward_v2 import EXPERIMENT_ID

    st.caption(
        "Prospective quantitative research, "
        "shadow execution and model monitoring."
    )

    st.warning(
        "SHADOW RESEARCH ONLY — "
        "Minute-bar proxy prices are not "
        "verified broker fills. "
        "No real orders are submitted."
    )

    st.button(
        "Refresh forward dashboard",
        key="forward_refresh"
    )

    # 1. Load research results
    try:

        result = get_forward_performance()

    except Exception as exc:

        st.error(
            f"Forward evaluation unavailable: {exc}"
        )

        st.info(
            "Check the forward experiment "
            "and execution protocol."
        )

        return

    registered = result["Registered_Predictions"]

    settled = result["Settled_Predictions"]

    coverage = result["Settlement_Coverage_Pct"]

    lifecycle = result["Lifecycle_Counts"]

    st.success(
        "Experiment and execution protocol integrity: PASS"
    )

    st.caption(
        f"Experiment: {result['Experiment']}"
        f" | Evaluated UTC: {result['Evaluated_At_UTC']}"
    )

    # 2. Experiment overview
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Registered Predictions",
        registered
    )

    col2.metric(
        "Settled Predictions",
        settled
    )

    col3.metric(
        "Unsettled Predictions",
        registered - settled
    )

    col4.metric(
        "Settlement Coverage",
        f"{coverage:.2f}%"
        if coverage is not None
        else "N/A"
    )

    st.caption(
        "Coverage includes predictions "
        "that are not yet due."
    )

    if lifecycle:

        st.dataframe(
            pd.DataFrame([
                {
                    "Status": name,
                    "Predictions": count
                }
                for name, count in lifecycle.items()
            ]),
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    # 3. Dashboard navigation
    tabs = st.tabs([

        "Paper Portfolio",

        "Prediction Ledger",

        "Execution History",

        "Model Performance",

        "Model Drift",

        "Research Protocol"

    ])

    # ==================================================
    # Tab 1 — Paper Portfolio
    # ==================================================

    with tabs[0]:

        st.subheader(
            "Independent Shadow Accounts"
        )

        accounts = pd.DataFrame(
            result["Portfolio_Metrics"]
        )

        if not accounts.empty:

            columns = st.columns(
                len(accounts)
            )

            for col, (_, row) in zip(
                columns,
                accounts.iterrows()
            ):

                with col:

                    name = (
                        row["Strategy"]
                        .replace("_", " ")
                        .replace(
                            "Expanding Single Auto Recovery",
                            "Single + Recovery"
                        )
                    )

                    st.metric(

                        name,

                        f"${row['Final Equity ($)']:,.2f}",

                        f"{row['Net Return (%)']:+.2f}%"
                        if settled > 0
                        else None

                    )

            st.divider()

            st.subheader(
                "Account Performance"
            )

            st.dataframe(
                accounts,
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "Balances reflect settled equity, "
                "not real-time mark-to-market values."
            )

            if settled > 0:

                comparison = accounts.set_index(
                    "Strategy"
                )

                left, right = st.columns(2)

                with left:

                    st.subheader(
                        "Cumulative Net Return (%)"
                    )

                    st.bar_chart(
                        comparison["Net Return (%)"]
                    )

                with right:

                    st.subheader(
                        "Maximum Settled Drawdown (%)"
                    )

                    st.bar_chart(
                        comparison["Max Drawdown (%)"]
                    )

        # Equity curve
        st.divider()

        st.subheader(
            "Forward Equity Curves"
        )

        equity = pd.DataFrame(
            result["Equity_Curve"]
        )

        if not equity.empty:

            equity["Date"] = pd.to_datetime(
                equity["Date"]
            )

            equity = (
                equity.sort_values("Date")
                .set_index("Date")
            )

            selected = st.multiselect(
                "Select accounts",
                list(equity.columns),
                default=list(equity.columns),
                key="forward_equity_accounts"
            )

            if selected:

                st.line_chart(
                    equity[selected]
                )

            st.dataframe(
                equity,
                use_container_width=True
            )

        else:

            st.info(
                "No settled forward observations yet. "
                "Equity curves will appear after settlement."
            )

    # ==================================================
    # Tab 2 — Prediction Ledger
    # ==================================================

    with tabs[1]:

        st.subheader(
            "Registered Prospective Predictions"
        )

        ledger = pd.DataFrame(
            result["Prediction_Ledger"]
        )

        if ledger.empty:

            st.info(
                "No registered predictions."
            )

        else:

            # Convert UTC timestamps to Chicago time
            timestamp_columns = {

                "Registered_UTC":
                    "Registered_Chicago",

                "Entry_Time_UTC":
                    "Entry_Time_Chicago",

                "Exit_Time_UTC":
                    "Exit_Time_Chicago"

            }

            for source, target in (
                timestamp_columns.items()
            ):

                ledger[target] = (
                    pd.to_datetime(
                        ledger[source],
                        utc=True
                    )
                    .dt.tz_convert(
                        "America/Chicago"
                    )
                    .dt.strftime(
                        "%Y-%m-%d %H:%M:%S %Z"
                    )
                )

            ledger["Direction"] = np.select(

                [
                    ledger["Expanding_Single_Pct"] > 0,
                    ledger["Expanding_Single_Pct"] < 0
                ],

                [
                    "LONG",
                    "SHORT"
                ],

                default="FLAT"

            )

            selected_id = st.selectbox(

                "Inspect prediction",

                ledger["Prediction_ID"].tolist(),

                key="forward_prediction_id"

            )

            selected = ledger.loc[
                ledger["Prediction_ID"] == selected_id
            ].iloc[0]

            col1, col2, col3 = st.columns(3)

            col1.metric(

                "Expanding Mean",

                f"{selected['Expanding_Mean_Pct']:.6f}%"

            )

            col2.metric(

                "Expanding Single",

                f"{selected['Expanding_Single_Pct']:.6f}%"

            )

            col3.metric(

                "Model Direction",

                selected["Direction"]

            )

            st.write(
                "**Feature Date:**",
                selected["Feature_Date"]
            )

            st.write(
                "**Registered:**",
                selected["Registered_Chicago"]
            )

            st.write(
                "**Scheduled Entry:**",
                selected["Entry_Time_Chicago"]
            )

            st.write(
                "**Scheduled Exit:**",
                selected["Exit_Time_Chicago"]
            )

            status = selected["Status"]

            if status == "SHADOW_SETTLED":

                st.success(
                    "Shadow settlement completed."
                )

            elif status in (

                "ENTRY_WINDOW_MISSED",

                "SETTLEMENT_OVERDUE",

                "CONTRACT_EXPIRY_BLOCK"

            ):

                st.warning(status)

            else:

                st.info(status)

            st.divider()

            st.dataframe(

                ledger[[
                    "Prediction_ID",
                    "Feature_Date",
                    "Registered_Chicago",
                    "Entry_Time_Chicago",
                    "Exit_Time_Chicago",
                    "Expanding_Mean_Pct",
                    "Expanding_Single_Pct",
                    "Direction",
                    "Status"
                ]],

                hide_index=True,

                use_container_width=True

            )

            st.download_button(

                "Export prediction ledger",

                ledger.to_csv(
                    index=False
                ).encode("utf-8"),

                file_name="forward_predictions.csv",

                mime="text/csv"

            )

    # ==================================================
    # Tab 3 — Execution History
    # ==================================================

    with tabs[2]:

        st.subheader(
            "Shadow Execution and Settlement Events"
        )

        try:

            with closing(
                connect_readonly()
            ) as conn:

                events = conn.execute(

                    """
                    SELECT *
                    FROM paper_events
                    WHERE experiment_id = ?
                    ORDER BY event_id
                    """,

                    (EXPERIMENT_ID,)

                ).fetchall()

        except Exception as exc:

            events = []

            st.error(
                f"Execution history unavailable: {exc}"
            )

        if events:

            event_rows = []

            trade_rows = []

            for event in events:

                payload = json.loads(
                    event["payload_json"]
                )

                event_rows.append({

                    "Event ID":
                        event["event_id"],

                    "Prediction ID":
                        event["prediction_id"],

                    "Event":
                        event["event_type"],

                    "Contract":
                        payload.get("contract"),

                    "Proxy Price":
                        payload.get(
                            "entry_price",
                            payload.get("exit_price")
                        ),

                    "Recorded UTC":
                        event["recorded_at_utc"]

                })

                for name, account in (
                    payload["accounts"].items()
                ):

                    if event["event_type"] == "ENTRY":

                        trade_rows.append({

                            "Prediction ID":
                                event["prediction_id"],

                            "Event":
                                "ENTRY",

                            "Strategy":
                                name,

                            "Contracts":
                                account["contracts"],

                            "Risk Decision":
                                account["reason"],

                            "Entry Price":
                                account["entry_price"]

                        })

                    elif event["event_type"] == "SETTLEMENT":

                        record = account["settlement"]

                        trade_rows.append({

                            "Prediction ID":
                                event["prediction_id"],

                            "Event":
                                "SETTLEMENT",

                            "Strategy":
                                name,

                            "Contracts":
                                record["Contracts"],

                            "Entry Price":
                                record["Entry_Price"],

                            "Exit Price":
                                record["Exit_Price"],

                            "Net PnL ($)":
                                record["Net_PnL"],

                            "Equity ($)":
                                record["Equity"],

                            "Risk Decision":
                                record["Risk_Decision"]

                        })

            st.dataframe(

                pd.DataFrame(event_rows),

                hide_index=True,

                use_container_width=True

            )

            st.subheader(
                "Account-Level Execution Details"
            )

            st.dataframe(

                pd.DataFrame(trade_rows),

                hide_index=True,

                use_container_width=True

            )

            with st.expander(
                "Original execution evidence"
            ):

                event_id = st.selectbox(

                    "Event ID",

                    [
                        row["event_id"]
                        for row in events
                    ],

                    key="forward_event_detail"

                )

                event = next(

                    row for row in events

                    if row["event_id"] == event_id

                )

                st.json(

                    json.loads(
                        event["payload_json"]
                    ),

                    expanded=False

                )

        else:

            st.info(
                "No execution events recorded yet. "
                "Waiting for an eligible entry window."
            )

        st.caption(
            "Execution events use historical minute-bar "
            "proxy prices, not actual broker fills."
        )

    # ==================================================
    # Tab 4 — Model Performance
    # ==================================================

    with tabs[3]:

        st.subheader(
            "Prospective Prediction Performance"
        )

        if settled == 0:

            st.info(
                "Prediction accuracy and forecast "
                "errors are unavailable until "
                "forward observations settle."
            )

        metrics = pd.DataFrame(
            result["Model_Metrics"]
        )

        st.dataframe(

            metrics,

            hide_index=True,

            use_container_width=True

        )

        completed = pd.DataFrame(
            result["Completed_Predictions"]
        )

        if not completed.empty:

            st.subheader(
                "Predicted vs Actual Proxy Returns"
            )

            comparison = completed.copy()

            comparison["Date"] = pd.to_datetime(
                comparison["Exit_Date"]
            )

            fields = [

                "Actual_Proxy_Return",

                "Expanding_Mean",

                "Expanding_Single"

            ]

            comparison[fields] = (
                comparison[fields] * 100
            )

            comparison = comparison.set_index(
                "Date"
            )

            st.line_chart(
                comparison[fields]
            )

            st.caption(
                "All displayed returns are in percent."
            )

            st.dataframe(
                comparison,
                use_container_width=True
            )

        st.caption(
            "Relative OOS R-squared uses "
            "Expanding Mean as the matched benchmark. "
            "Evaluation covers settled intervals only."
        )

    # ==================================================
    # Tab 5 — Model Drift
    # ==================================================

    with tabs[4]:

        st.subheader(
            "Model Drift Monitoring"
        )

        for item in result["Drift_Monitor"]:

            st.markdown(
                "### " + item["Model"]
                .replace("_", " ")
            )

            available = item[
                "Available_Observations"
            ]

            required = item.get(
                "Required_Observations",
                item.get("Window_Size", 30) * 2
            )

            st.progress(
                min(
                    available / required,
                    1.0
                )
            )

            st.caption(
                f"Settled observations: "
                f"{available} / {required} required"
            )

            status = item["Status"]

            if status == "INSUFFICIENT_DATA":

                st.info(
                    "Insufficient forward observations."
                )

            elif status == "ERROR_INCREASE_ALERT":

                st.warning(
                    "Recent prediction error "
                    "exceeds the monitoring threshold."
                )

            elif status == "NO_THRESHOLD_BREACH":

                st.success(
                    "No error-increase threshold breach."
                )

            else:

                st.info(status)

            ratio = item.get(
                "RMSE_Ratio"
            )

            if ratio is not None:

                col1, col2, col3 = st.columns(3)

                col1.metric(

                    "Previous RMSE",

                    f"{item['Previous_RMSE_Pct']:.4f}%"

                )

                col2.metric(

                    "Recent RMSE",

                    f"{item['Recent_RMSE_Pct']:.4f}%"

                )

                col3.metric(

                    "RMSE Ratio",

                    f"{ratio:.3f}x"

                )

            st.divider()

        st.caption(
            "Monitoring compares two consecutive "
            "windows of 30 settled observations. "
            "An RMSE ratio of 1.25 or greater "
            "triggers a descriptive alert, "
            "not a formal statistical test."
        )

    # ==================================================
    # Tab 6 — Research Protocol
    # ==================================================

    with tabs[5]:

        st.subheader(
            "Forward Research Configuration"
        )

        try:

            with closing(
                connect_readonly()
            ) as conn:

                for name, title in [

                    (
                        "experiments",
                        "Prediction Protocol"
                    ),

                    (
                        "paper_protocols",
                        "Accounting Protocol"
                    ),

                    (
                        "execution_protocols",
                        "Execution Protocol"
                    ),
                    (
                        "rollover_protocols",
                        "Rollover Protocol"
                    )

                ]:

                    row = conn.execute(

                        f"""
                        SELECT *
                        FROM {name}
                        WHERE experiment_id = ?
                        """,

                        (EXPERIMENT_ID,)

                    ).fetchone()

                    if row is not None:

                        with st.expander(title):

                            st.caption(
                                "Created UTC: "
                                + row["created_at_utc"]
                            )

                            st.code(
                                row["protocol_hash"],
                                language=None
                            )

                            st.json(

                                json.loads(
                                    row["protocol_json"]
                                ),

                                expanded=False

                            )

        except Exception as exc:

            st.error(
                f"Protocol unavailable: {exc}"
            )

        st.divider()

        st.subheader(
            "Research Limitations"
        )

        for limitation in result["Limitations"]:

            st.markdown(
                "- " + limitation
            )

        st.warning(
            "This experiment does not establish "
            "future profitability and does not "
            "represent verified trading performance."
        )

        st.subheader(
            "Manual Research Commands"
        )

        st.code(
            "python forward_data.py\n"
            "python forward_v2.py register\n"
            "python forward_execution.py run\n"
            "python forward_evaluation.py report",
            language="bash"
        )

        st.caption(
            "Automatic scheduling has not "
            "been enabled yet."
        )

# ==================================================
# 14. Sidebar navigation
# ==================================================

with st.sidebar:

    st.title("📈 MNQ Quant AI")

    st.caption(
        "Quantitative Research & Risk Intelligence"
    )

    st.divider()

    
    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Market Analysis",
            "Model Performance",
            "Backtesting",
            "Risk Management",
            "Monte Carlo",
            "Stress Testing",
            "Forward Testing",
            "Data Audit",
            "AI Assistant",
        ],
    )


    st.divider()

    st.subheader(
        "Research Environment"
    )

    st.success(
        "Historical Research Mode"
    )

    st.caption("Instrument: MNQ")

    st.caption(
        "Data Source: Yahoo Finance"
    )

    st.caption("Frequency: Daily")

    st.caption("Dashboard: 0.4.0")

    if st.button(
        "Clear displayed experiment results",
        key="clear_dashboard_results",
    ):

        for key in list(st.session_state):

            if key.startswith(
                "dashboard_result_"
            ):

                del st.session_state[key]

    st.divider()

    st.caption(
        "Research purposes only. "
        "No live trading execution."
    )


# ==================================================
# 15. Page routing
# ==================================================


PAGES = {
    "Overview": overview,
    "Market Analysis": market_analysis,
    "Model Performance": model_performance,
    "Backtesting": backtesting,
    "Risk Management": risk_management,
    "Monte Carlo": monte_carlo,
    "Stress Testing": stress_testing,
    "Forward Testing": forward_testing,
    "Data Audit": data_audit,
    "AI Assistant": ai_assistant,
}


if page == "Overview":

    overview()

elif page in PAGES:

    st.title(page)

    PAGES[page]()

else:

    st.warning(
        f"Unknown dashboard page: {page}"
    )

