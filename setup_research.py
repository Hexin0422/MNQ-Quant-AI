
import os
import sys
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Research pipeline execution order
PIPELINE = [
    "download_data.py",
    "validate_data.py",
    "explore_data.py",
    "return_analysis.py",
    "distribution_analysis.py",
    "volatility_analysis.py",
    "autocorrelation_analysis.py",
    "moving_average_strategy.py",
    "performance_analysis.py",
    "mean_reversion_strategy.py",
    "volatility_adjusted_strategy.py",
    "garch_model.py",
    "garch_strategy.py",
    "download_macro_data.py",
    "feature_engineering.py",
    "ols_model.py",
    "regression_diagnostics.py",
    "ridge_model.py",
    "lasso_model.py",
    "logistic_model.py",
    "xgboost_model.py",
    "market_regime.py",
    "walk_forward_model.py",
    "backtest_engine.py",
    "futures_backtest.py",
    "risk_audit.py",
    "risk_control.py",
    "auto_recovery.py",
    "cost_sensitivity.py",
    "parameter_sensitivity.py",
    "monte_carlo.py",
    "capital_stress_test.py",
    "data_integrity_audit.py"
]

RAW_DATA = {
    "download_data.py": "data/raw/MNQ_daily.csv",
    "download_macro_data.py": "data/raw/macro_daily.csv"
}


def setup_research():

    print("=" * 55)
    print("MNQ-QUANT-AI RESEARCH PIPELINE")
    print("=" * 55)

    for script in PIPELINE:
        if not (BASE_DIR / script).is_file():
            raise FileNotFoundError(script)

    print("\nResearch pipeline:")

    for index, script in enumerate(PIPELINE, 1):
        print(f"{index:02d}. {script}")

    # Preview by default
    if "--run" not in sys.argv:
        print("\nPipeline check completed.")
        print("No research files were modified.")
        return

    # Create required directories
    for directory in [
        "data/raw",
        "data/processed",
        "models",
        "reports",
        "reports/figures"
    ]:
        (BASE_DIR / directory).mkdir(
            parents=True,
            exist_ok=True
        )

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    for index, script in enumerate(PIPELINE, 1):

        print(
            f"\n[{index}/{len(PIPELINE)}] "
            f"Running {script}",
            flush=True
        )

        raw_file = RAW_DATA.get(script)

        if raw_file and (BASE_DIR / raw_file).exists():
            print("Existing raw data preserved.")
            continue

        subprocess.run(
            [sys.executable, script],
            cwd=BASE_DIR,
            env=env,
            check=True
        )

    print("\nResearch pipeline completed.")


if __name__ == "__main__":
    setup_research()
