
import hashlib
import platform
import subprocess

from pathlib import Path
from importlib.metadata import version, PackageNotFoundError


BASE_DIR = Path(__file__).resolve().parent


# 1. Calculate file fingerprint

def file_hash(path):

    if not path.is_file():
        return None

    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


# 2. Retrieve Git information

def git_command(*arguments):

    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=5,
            check=True
        )

        return result.stdout.strip()

    except (
        OSError,
        subprocess.SubprocessError
    ):
        return None


# 3. Record dependency versions

def get_package_versions():

    packages = [
        "numpy",
        "pandas",
        "scipy",
        "matplotlib",
        "yfinance",
        "xgboost",
        "openai",
        "python-dotenv",
        "streamlit"
    ]

    versions = {}

    for package in packages:

        try:
            versions[package] = version(package)

        except PackageNotFoundError:
            versions[package] = None

    return versions


# 4. Collect reproducibility information

def collect_provenance():

    data_files = [
        "data/raw/MNQ_daily.csv",
        "data/raw/macro_daily.csv",
        "data/processed/MNQ_features.csv",
        "reports/walk_forward_predictions.csv",
        "reports/backtest_positions.csv",
        "reports/auto_recovery_metrics.csv",
        "reports/futures_metrics.csv"
    ]

    data_hashes = {
        name: file_hash(BASE_DIR / name)
        for name in data_files
    }

    source_hashes = {
        path.name: file_hash(path)
        for path in sorted(BASE_DIR.glob("*.py"))
    }

    git_status = git_command(
        "status", "--porcelain"
    )

    return {

        "python_version": platform.python_version(),

        "operating_system": platform.system(),

        "architecture": platform.machine(),

        "git_commit": git_command(
            "rev-parse", "HEAD"
        ),

        "git_working_tree_dirty": (
            bool(git_status)
            if git_status is not None
            else None
        ),

        "package_versions": get_package_versions(),

        "data_fingerprints_sha256": data_hashes,

        "source_fingerprints_sha256": source_hashes
    }


# 5. Independent test

if __name__ == "__main__":

    import json

    result = collect_provenance()

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    ))

    print("\nProvenance collection completed.")
