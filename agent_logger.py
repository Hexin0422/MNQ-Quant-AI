from agent_provenance import collect_provenance
import json
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4


BASE_DIR = Path(__file__).resolve().parent

LOG_DIR = BASE_DIR / "reports" / "agent_runs"


def save_experiment(
    question,
    result,
    model,
    output_dir=LOG_DIR
):

    # 1. Generate unique experiment ID

    timestamp = datetime.now(timezone.utc)

    experiment_id = (
        timestamp.strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid4().hex[:8]
    )

    # 2. Create experiment directory

    run_dir = Path(output_dir) / experiment_id

    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    # 3. Prepare structured experiment record

    record = {
        "experiment_id": experiment_id,

        "timestamp_utc":
            timestamp.isoformat(),

        "model": model,

        "question": question,

        "status": result["status"],

        "tools_called":
            len(result.get("tool_trace", [])),

        "tool_trace":
            result.get("tool_trace", []),

        "answer":
            result.get("answer", ""),

        "error_reason":
            result.get("error_reason")
    }
    record["provenance"] = collect_provenance()
    # 4. Save JSON experiment record

    json_path = run_dir / "experiment.json"

    json_path.write_text(
        json.dumps(
            record,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    # 5. Create Markdown research report

    report = (
        "# MNQ-Quant-AI Research Report\n\n"
        f"**Experiment ID:** {experiment_id}\n\n"
        f"**Timestamp:** {timestamp.isoformat()}\n\n"
        f"**Model:** {model}\n\n"
        f"**Status:** {result['status']}\n\n"
        f"**Tools called:** {record['tools_called']}\n\n"
        "## Research Question\n\n"
        f"{question}\n\n"
        "## Research Results\n\n"
        f"{record['answer']}\n\n"
        "---\n\n"
        "Historical research simulation. "
        "Not live trading or a forecast.\n"
    )

    report_path = run_dir / "report.md"

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    return {
        "experiment_id": experiment_id,
        "directory": str(run_dir),
        "json_path": str(json_path),
        "report_path": str(report_path)
    }


# 6. Independent logger test

if __name__ == "__main__":

    from tempfile import TemporaryDirectory

    test_result = {
        "answer": "Experiment logging test.",
        "status": "completed",
        "tool_trace": [
            {
                "tool": "run_monte_carlo",
                "arguments": {
                    "strategy": "Expanding_Single",
                    "capital": 35000,
                    "n_simulations": 2000,
                    "recovery": True
                },
                "result": {
                    "test_only": True
                }
            }
        ]
    }

    with TemporaryDirectory() as temp_dir:

        saved = save_experiment(
            question="Test experiment logging.",
            result=test_result,
            model="test-model",
            output_dir=temp_dir
        )

        record = json.loads(
            Path(saved["json_path"]).read_text(
                encoding="utf-8"
            )
        )

        assert record["tools_called"] == 1
        assert record["status"] == "completed"

        print("JSON experiment record: PASS")

        assert Path(saved["report_path"]).exists()

        print("Markdown report export: PASS")

    print("Experiment logging test completed.")
