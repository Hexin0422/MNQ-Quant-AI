# Validation report — MNQ-Quant-AI v0.7.0-beta

## Scope and environment

Validation date: 2026-12-23, local development time. Results are taken from command outputs on the development Mac for the frozen source snapshot in a newly created research virtual environment. The numerical pipeline was rebuilt without copying the original generated market data, models, reports, or broker state.

- Operating system: macOS; hardware/OS-version portability not independently evaluated.
- Python: 3.15.2.
- Frozen Python source: 105 files, 37,462 physical lines (including blank lines and comments).
- Research direct dependency pins: see [requirements.txt](../requirements.txt).
- Broker SDK used for earlier development diagnostics: official IBKR Python API 10.50.2, installed separately.
- Initial source snapshot: 107 copied files; SHA-256 manifest checked before editing release documentation and dependency configuration. Initial heuristic secret scan returned zero matches; this is not a guarantee that secrets are absent and is not a final scan of all publication files.

## Results

| Verification | Result | Evidence / qualification |
| --- | --- | --- |
| Research dependencies installed | PASS | Fresh virtual environment; `pip check`: no broken requirements |
| Direct research library imports | 10/10 | NumPy, Pandas, SciPy, Matplotlib, XGBoost, yfinance, pandas-market-calendars, Streamlit, OpenAI SDK, python-dotenv |
| Research pipeline preview | 33/33 listed | Preview did not execute or modify research outputs |
| Complete research rebuild | 33/33 completed | `RESEARCH_PIPELINE_EXIT_CODE=0` |
| Data integrity assertions | 24/24 | 25 flagged observations remain recorded for research review |
| Broker regression suite | 250/250 | `Ran 250 tests`, `OK`, exit code 0; offline fixtures |
| Agent research tools and integration | 18/18 | `Ran 18 tests`, `OK`, exit code 0; numerical data rebuilt locally, LLM responses mocked |
| **Total offline automated tests** | **268/268** | Sum of the two non-overlapping test suites; excludes pipeline stages, import checks, and data assertions |

The Phase 70B lifecycle tests (27 cases) are included in the broker regression suite, not added a second time.

Automated pass counts demonstrate behavior under the supplied test conditions. They are not proof of production reliability, financial performance, or safety across all market conditions.

## Commands to reproduce the clean research validation

Run from the repository root in a new research virtual environment. No IBKR session and no real OpenAI credentials are needed for the offline regression tests. Provider access is needed for the complete research rebuild.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check

python setup_research.py
python setup_research.py --run

python -m unittest discover -s broker -p 'test*.py' -q

OPENAI_API_KEY=offline-test-placeholder \
OPENAI_BASE_URL=http://127.0.0.1:1 \
python -m unittest test_agent_tools test_agent_integration -q
```

The dummy API key and loopback address prevent use of a real API credential; Agent integration tests mock the intended response calls. No trading authorization is needed.

## Research-data audit

The latest rebuild reported:

- Integrity assertions passed: 24 of 24.
- Flagged observations: 25. These are retained diagnostic observations rather than a claim that every data point is correct.
- Roll-window versus non-roll-window analysis: generated.
- Raw daily MNQ CSV SHA-256 fingerprint:

```text
4f2c05c940bebc0ce62f042fcbdebc75b939304370f764d93e1681e919aaf672
```

The source file behind this digest is not redistributed. A new download may legitimately produce a different fingerprint as the provider updates its history. Exact reproduction of historical experiment statistics requires the original immutable inputs, settings and source.

The audit explicitly reported individual-contract identifiers unavailable, actual roll transactions unverified, intraday execution timestamps unverified, and an independent untouched holdout unavailable.

## Broker evidence and scope

Earlier development testing on a configured TWS PAPER account verified the API handshake, account retrieval, contract lookup, paper account snapshot and read-only delayed quote retrieval. A separate supervised engineering order round trip returned broker-simulated fills with verified commission records. The Phase 70B SDK object check, read-only broker probe and armed polling loop also passed on the configured development Mac.

Those observations establish the tested technical integration only. The first model-driven strategy paper round trip remains unverified. The new research environment did not perform a broker order or repeat account enrollment. The regression suite's printed order/fill messages come from synthetic callbacks, not newly submitted broker orders.

| Capability | Evidence status |
| --- | --- |
| TWS connection and PAPER account retrieval | Verified during earlier configured-account development |
| Read-only quote retrieval and account reconciliation | Verified during earlier development |
| Supervised engineering paper round trip | Verified during earlier development |
| Phase 70B default locking, journal, simulated lifecycle and recovery | Covered by offline tests |
| First model-driven broker PAPER round trip | Not yet verified |
| Continuous unattended broker execution | Not yet validated |
| Live trading | Not supported by the Phase 70B experimental path; not validated |

A DU account prefix and local endpoint are not independent proof of a simulated account. Operator verification of PAPER mode, permission boundaries, account state and recent history remains necessary.

## Remaining verification

- Fresh broker SDK installation and account/bootstrap procedure in a second independent environment.
- Real model-driven paper fills, scheduled exits, fee accounting, and state recovery across longer sessions and outages.
- Broader prospective observations and formal comparison with forecasting benchmarks.
- Cross-platform CI, a fully resolved dependency lock, and independently portable reproducibility fixtures.
- Final public-file secret scan and license/third-party redistribution review before publication.

This report documents software validation and research constraints, not a certification of an investment strategy or a production trading system.
