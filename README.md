# MNQ-Quant-AI

**Quantitative futures research, statistical experimentation, and automated paper-trading infrastructure**

Release candidate: `v0.7.0-beta` · Python · Streamlit · Interactive Brokers TWS API

MNQ-Quant-AI is an end-to-end research platform for Micro E-mini Nasdaq-100 futures (MNQ). It combines time-series modeling, chronological backtesting, risk-controlled portfolio simulation, statistical inference, an AI research agent, and an experimental broker-connected execution layer.

The research objective is not simply to maximize backtested returns. It is to evaluate forecasting ability, quantify uncertainty, understand risk–return trade-offs, and distinguish research results from independently reconciled broker-simulated executions.

> **Release scope:** Educational and experimental software. Core research workflows have been developed and tested; a supervised IBKR paper-order round trip has been verified. Model-driven paper execution is implemented but has not yet completed its first externally verified strategy round trip. Continuous unattended execution and live trading are not validated. The new strategy execution path supports PAPER only and is disabled by default.

## Highlights

- **Quantitative research:** return distributions, autocorrelation, volatility, market regimes, statistical and machine-learning forecasting.
- **Chronological evaluation:** expanding- and rolling-window estimation, out-of-sample metrics, integer-contract futures backtests.
- **Risk management:** leverage, volatility-based risk budgets, equity floors, drawdown-triggered circuit breakers, recovery rules, and trading-cost sensitivity.
- **Statistical experiments:** historical block-bootstrap Monte Carlo simulation, paired comparisons, bootstrap confidence intervals, and capital sensitivity.
- **Prospective research:** timestamped prediction registration, contract-aware scheduling, historical minute-bar shadow evaluation, and isolated strategy rehearsal.
- **Broker engineering:** account and contract verification, order-intent journaling, duplicate-submission protection, reconciliation, and commission-aware accounting.
- **AI research interface:** natural-language tool orchestration, experiment logging, provenance, conversation memory, and a local Streamlit dashboard.

The source snapshot used for this release candidate contains **105 Python files and 37,462 physical source lines** (including comments and blank lines; excluding virtual environments and archived duplicate implementations).

## Architecture

```mermaid
flowchart TD
    D["Historical MNQ and macro data"] --> F["Data validation and feature engineering"]
    F --> M["Statistical and machine-learning models"]
    M --> V["Walk-forward evaluation"]
    V --> H["Historical backtest and risk engine"]
    H --> MC["Monte Carlo and statistical inference"]

    F --> P["Prospective prediction registry"]
    M --> P
    P --> S["Frozen signal and contract schedule"]
    S --> SH["IBKR historical-bar shadow"]
    SH --> R["Local strategy rehearsal"]
    S --> E["PAPER execution preflight"]
    E --> G{"Explicit authorization and risk checks"}
    G -->|Blocked| N["No new order"]
    G -->|Eligible| O["Dedicated paper order journal"]
    O --> T["IBKR TWS paper account"]
    T --> A["Fill, position, fee reconciliation"]
    A --> O

    H --> L["Research reports and local records"]
    MC --> L
    SH --> L
    R --> L
    A --> L
    L --> U["AI research agent and Streamlit dashboard"]
```

The research agent is a research and reporting interface, not an autonomous authority to submit broker orders. Execution permissions and position management are handled separately from language-model tool calls.

## Research methodology

| Area | Implementation |
| --- | --- |
| Data | Daily MNQ futures series, returns, technical indicators, and macro-market features such as VIX, Treasury yields, and the US dollar index |
| Forecasting | OLS, Ridge, Lasso, logistic regression, XGBoost, GARCH, and regime-based estimation |
| Validation | Chronological expanding/rolling windows; RMSE, MAE, directional accuracy, and benchmark comparisons |
| Portfolio simulation | Futures contract multiplier, integer position sizing, transaction costs, equity and leverage constraints |
| Risk | Volatility-based risk budgets, VaR/CVaR, drawdown checks, circuit breakers, and recovery experiments |
| Statistical inference | Block-bootstrap Monte Carlo, common random numbers, paired treatment effects, and bootstrap confidence intervals |
| Prospective testing | Frozen prediction and entry/exit schedules; exact contract-minute historical references; no retroactive enrollment for the new shadow experiment |

### Selected historical experiments

Earlier research runs compared an expanding-window single-factor strategy with and without automatic recovery. The following figures are recorded development results, not a fresh rerun of this release or broker performance.

**Paired simulation experiment:** USD 35,000 initial simulated capital, 2,000 paired paths, 252 trading days, 20-day bootstrap blocks, 3,000 inference resamples, random seed 42.

| Metric | Recovery OFF | Recovery ON |
| --- | ---: | ---: |
| Mean simulated return | 21.21% | 19.69% |
| Loss probability | 26.50% | 28.35% |
| Severe drawdown probability | 23.05% | 19.40% |
| Worst 5% mean return | -37.66% | -36.75% |

Here severe drawdown means a maximum drawdown of at least 30%. The paired mean-return difference was -1.52 percentage points (95% bootstrap CI: -1.94 to -1.10), while the severe-drawdown probability difference was -3.65 percentage points (95% CI: -5.20 to -2.05).

This experiment is an example of a risk–return trade-off, rather than evidence that recovery is universally beneficial. Confidence intervals are conditional on the historical sample and resampling assumptions, and are not adjusted for multiple comparisons.

**Chronological historical replay:** January 4, 2023 to December 4, 2026, same named strategy and USD 35,000 starting simulated capital.

| Metric | Recovery OFF | Recovery ON |
| --- | ---: | ---: |
| Cumulative simulated return | 36.27% | 50.04% |
| Maximum drawdown | -25.96% | -18.18% |

The different conclusions of the bootstrap experiment and the chronological replay illustrate why one historical equity curve is not enough to establish a strategy's robustness. Original private data snapshots and experiment records are not distributed here; exact replication of those earlier numbers is not guaranteed.

## Broker integration and validation

This project separates four distinct types of evidence:

| Mode | Source of prices / fills | Interpretation |
| --- | --- | --- |
| Historical backtest | Historical research data | Hypothetical strategy performance |
| Prospective historical shadow | IBKR historical contract minute-bar opens | Forward model evaluation, not executed fills |
| Strategy rehearsal | Historical-open proxies and assumed transaction costs | Local simulated strategy accounting |
| IBKR PAPER execution | Broker-simulated executions with matched order and position evidence | Paper-account execution evidence only |

Development has successfully verified the TWS handshake, account retrieval, contract identification, read-only quote retrieval, state reconciliation, What-If margin preview, and a supervised engineering paper-order round trip with broker-reported commissions. These checks establish integration feasibility; they do not establish strategy profitability or live-market execution quality.

The dedicated experimental strategy executor (`broker/delayed_paper.py`) adds:

- Explicit account enrollment and a separate, time-limited operator authorization.
- One-contract sizing and distinct strategy accounting; no use of the entire demo account balance as strategy capital.
- Pre-entry position and open-order reconciliation, then independent risk and margin checks.
- Durable order intent before submission, unique references, and rejection of blind resubmission after ambiguous acknowledgements.
- Bounded limit-order management, scheduled exits, entry suspension, and evidence-based fill/fee accounting.

The current experiment uses USD 35,000 of hypothetical strategy capital, one MNQ contract, a 3% volatility-based risk budget, a 3x leverage ceiling, and a 15% drawdown threshold. These are experimental settings, not recommendations or guarantees of maximum loss. Actual broker permission, margin, execution, and available market data are separate constraints.

**Safety boundaries:** Delayed quotes may be stale relative to the market. Callback reception time does not establish an exchange timestamp. A limit order may remain unfilled, and a disconnect may leave an order working. A paused process does not necessarily cancel existing orders or flatten positions. Missing or conflicting evidence requires inspection rather than blind resubmission. Do not use this beta with a live account or treat it as an unattended production service. Keep TWS in read-only mode for diagnostics and review the first model-driven trial under supervision.

## Getting started

### 1. Research environment

From a local copy of the repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The frozen source was installed in a newly created Python 3.15.2 virtual environment on macOS. All ten direct research dependencies imported successfully, `pip check` reported no broken requirements, the full 33-step research pipeline completed, and 268 offline automated tests passed. The broker SDK is installed separately. Other Python versions, operating systems, and a fresh broker-account bootstrap have not been independently validated.

### 2. Build research inputs and outputs

```bash
# Preview the pipeline without running it
python setup_research.py

# Download data and regenerate research outputs
python setup_research.py --run
```

The pipeline retrieves market data through yfinance and runs the research scripts in dependency order. Network availability and provider access are required. Existing raw data may be preserved; generated artifacts may be overwritten. Downloaded data, trained artifacts, and private research reports are intentionally excluded from the distributed source.

### 3. Explore the research dashboard

```bash
python -m streamlit run app.py --server.address 127.0.0.1
```

Generate the research outputs first. The dashboard includes research views and a natural-language Research Agent page.

### 4. Optional: configure the AI research agent

Create a local `.env` from the project's example configuration and supply your own OpenAI API credentials and an available model. Never commit real credentials. The numerical research pipeline does not depend on an LLM account.

```bash
cp .env.example .env
# Edit .env locally before running the agent
python agent.py
```

Example questions:

- Compare Expanding Single with alternative historical strategies and explain downside risk.
- Run 2,000 block-bootstrap simulations and report the distribution of returns and drawdowns.
- Estimate paired confidence intervals for automatic recovery enabled versus disabled.
- Distinguish verified paper-sandbox accounting from prospective strategy performance.

LLM calls may incur usage charges. Review generated interpretations against the underlying tool results.

### 5. Optional: broker diagnostics (PAPER and read-only)

Obtain the official IBKR TWS API Python client from IBKR and install it in a dedicated environment following the vendor's instructions. The SDK and TWS are not bundled in this repository. Development used IBKR API 10.50.2 with protobuf 5.29.5. The companion `requirements-broker.txt` pins the protobuf dependency; install the official SDK separately in the dedicated broker environment. A configured local TWS paper session and the appropriate contract/data access are required for broker probes.

```bash
# Installed SDK object check: no connection or order submission
python -m broker.delayed_paper sdk-check

# Inspect available commands
python -m broker.delayed_paper --help

# Read-only connection, account and configured-contract probe
python -m broker.ibkr_adapter --probe
```

Run the last command only with TWS visibly in PAPER mode, API Read-Only enabled and the local socket configured. The bundled contract probe is contract-specific; review the contract calendar as expiration dates change. Strategy execution also depends on the initialized research/forward registries, enrolled account and persistent safety state. The source checkout alone is not a configured paper-trading account. No transport authorization or executable order is needed to explore the research and diagnostics.

## Project layout

Selected files; generated directories are not part of the public source snapshot.

```text
MNQ-Quant-AI/
├── setup_research.py          # Research pipeline
├── feature_engineering.py
├── walk_forward_model.py
├── futures_backtest.py
├── risk_control.py
├── auto_recovery.py
├── monte_carlo.py
├── forward_v2.py             # Prospective research protocol
├── forward_registry.py
├── forward_scheduler.py
├── forward_evaluation.py
├── forward_contracts.py
├── agent.py                  # Research agent
├── agent_tools.py
├── agent_broker.py
├── app.py                    # Streamlit dashboard
├── pages/
├── broker/
│   ├── ibkr_adapter.py
│   ├── ibkr_execution.py
│   ├── broker_ledger.py
│   ├── order_manager.py
│   ├── risk_engine.py
│   ├── forward_ibkr.py
│   ├── strategy_rehearsal.py
│   ├── paper_readiness.py
│   ├── delayed_paper.py
│   ├── delayed_paper_core.py
│   └── test_*.py
├── requirements.txt
├── requirements-broker.txt
├── .env.example
├── .gitignore
├── docs/VALIDATION.md
├── RELEASE_NOTES.md
└── README.md
```

Local data, generated reports, model artifacts, broker databases, credentials and experiment records must remain outside public version control.

## Testing and reproducibility

The dedicated Phase 70B execution test suite contains 27 deterministic offline cases. These cover default-disabled operation, long/short round trips, risk and margin rejection, cancellation evidence, duplicate prevention, lost acknowledgement, restart behavior, fee reconciliation and pause behavior. All 27 passed in development; the installed SDK object check and read-only broker reconciliation also passed on the development Mac.

```bash
# Deterministic Phase 70B tests; no connection or orders
python -m unittest broker.test_delayed_paper -v

# Wider offline broker regression suite
python -m unittest discover -s broker -p 'test*.py' -q
```

The actual frozen release was tested in a new research virtual environment on the development Mac:

| Validation | Result |
| --- | ---: |
| Direct dependency imports | 10/10 |
| Full research pipeline scripts completed | 33/33 |
| Data integrity checks | 24/24 |
| Broker offline regression tests | 250/250 |
| Agent tools and mocked integration tests | 18/18 |
| Total offline automated tests | **268/268** |

These are different validation categories: pipeline stages and data checks are not added to the automated-test count. The data audit also flagged 25 observations for review. Broker test order messages describe simulated fixtures, not additional broker executions. The Agent integration tests use mocked API responses and do not establish real-model reasoning quality.

After the research pipeline has generated local inputs, run the Agent suite without a real API credential:

```bash
OPENAI_API_KEY=offline-test-placeholder \
OPENAI_BASE_URL=http://127.0.0.1:1 \
python -m unittest test_agent_tools test_agent_integration -q
```

See [Validation Report](docs/VALIDATION.md) for the test provenance, commands, and untested conditions, and [Release Notes](RELEASE_NOTES.md) for the release scope.

Research runs record experiment parameters, seeds where applicable, UTC timestamps, structured results and fingerprints of relevant inputs/code. These aid auditability but do not replace complete data snapshots or independent replication.

## Current status and limitations

- Forecasting results may be weak, unstable across regimes, and sensitive to the selected benchmark; favorable backtests do not demonstrate persistent alpha.
- Continuous futures research prices and individual-contract execution references are not interchangeable.
- Historical data availability, data revisions, contract rollover calendars, slippage, market impact, and gap risk limit realism.
- Historical shadow and rehearsal prices are not verified broker fills. Delayed paper quotes and broker simulation are not equivalent to live execution.
- No verified model-driven paper round trip or validated official prospective strategy performance is claimed in this release candidate.
- Long-running unattended operation, broker session recovery, working-order persistence, and exit behavior under outages require further real PAPER testing.
- A clean research rebuild succeeded on the development Mac. Cross-platform installation, exact replication with immutable historical snapshots, and new-account broker setup still require independent validation.

The project is for education and research. It provides neither personalized investment recommendations nor a claim of future profitability. Futures involve leverage and can produce substantial losses. Do not use this software for live trading.

## Roadmap

1. Complete the first supervised model-driven IBKR paper-order round trip.
2. Validate prolonged PAPER operation, disconnection handling, account reconciliation and operator alerts.
3. Expand prospective observations and evaluate prediction error, coverage, costs, risk and drift.
4. Add clean-environment CI, portable dependency documentation and reproducible research fixtures.
5. Maintain separate research, paper-execution and any future production release policies.


## License

This project is licensed under the [MIT License](LICENSE).

Copyright (c) 2026 Hexin Zhang.
