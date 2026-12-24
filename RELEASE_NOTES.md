# Release notes — v0.7.0-beta

**Status:** Beta release candidate  
**Validation date:** 2026-12-23 (local development time)

MNQ-Quant-AI v0.7.0-beta consolidates quantitative research, prospective experiments, an AI research interface, and a separate experimental IBKR paper-execution implementation into a source-only release.

## Included

- Historical market-data processing, feature engineering, statistical and machine-learning estimators, and chronological walk-forward evaluation.
- Integer-contract futures backtesting, portfolio risk controls, automatic recovery experiments, Monte Carlo simulations, paired statistical inference, and capital/cost sensitivity.
- Prospective prediction registration, contract-aware schedules, historical-minute-bar shadow evaluation and local proxy strategy rehearsal.
- IBKR PAPER diagnostics, account/contract checks, isolated order intent journaling, reconciliation, What-If margin checks, and fee-aware accounting.
- Phase 70B delayed-data PAPER strategy executor: default-disabled, explicit per-scope authorization, bounded limit-order attempts, duplicate prevention and owned-position management.
- Read-only broker/research tools for the AI agent, local Streamlit dashboard, and experiment provenance.
- Separate research and broker dependency descriptions, a placeholder environment template, and private-runtime exclusions.

## Validation

The frozen source consists of 105 Python files and 37,462 physical Python lines. A newly created macOS Python 3.15.2 research environment completed dependency installation, all 33 research pipeline scripts, and 24/24 data-integrity checks. The broker offline suite passed 250 tests; the research-agent tool and mocked integration suite passed 18 tests. **Total: 268/268 offline tests.** See [the validation report](docs/VALIDATION.md) for commands and evidence boundaries.

## Known limitations

- Earlier supervised broker-simulated engineering executions are verified, but the first model-driven PAPER strategy round trip is not yet verified.
- Long-running unattended operation, reconnect recovery in a live PAPER session, and new-account bootstrap are unvalidated.
- Delayed book prices and local callback timestamps are not live exchange prices or exchange timestamps. Working orders may remain open during outages; an exit is not guaranteed.
- The historical series does not independently identify each traded contract or validate roll transactions or intraday execution timestamps. There is no independent untouched holdout.
- The latest data-integrity audit flagged 25 observations for review despite passing all integrity assertions.
- Dependency compatibility outside the tested macOS/Python environment remains unverified. Results downloaded from market-data providers may change.
- No raw provider data, API credentials, private broker journals, generated trading records, or third-party IBKR SDK binaries are bundled.

This beta is for research and controlled PAPER experiments, not production or live trading.
