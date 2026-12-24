
import json
import math

from pathlib import Path
from datetime import datetime, timezone

from agent import run_agent, MODEL
from agent_tools import execute_tool


BASE_DIR = Path(__file__).resolve().parent


# 1. Obtain reference market values

market = execute_tool("get_market_summary")

if "error" in market:
    raise RuntimeError(market["error"])


# 2. Define standardized evaluation cases

TEST_CASES = [

    {
        "name": "Market Analysis",
        "question": (
            "Analyze recent MNQ volatility. "
            "Answer within 100 words."
        ),
        "expected": [
            ("get_market_summary", {})
        ]
    },

    {
        "name": "Strategy Comparison",
        "question": (
            "Compare all historical strategies "
            "by return and maximum drawdown. "
            "Answer within 150 words."
        ),
        "expected": [
            ("compare_strategies", {})
        ]
    },

    {
        "name": "Risk Analysis",
        "question": (
            "Report the historical VaR, CVaR "
            "and leverage risk of Expanding Single. "
            "Answer within 100 words."
        ),
        "expected": [
            (
                "get_strategy_risk",
                {"strategy": "Expanding_Single"}
            )
        ]
    },

    {
        "name": "Multi-Step Reasoning",
        "question": (
            "Retrieve the latest historical MNQ "
            "close and recent 20-day volatility. "
            "Use them to calculate whether a "
            "30000 USD simulated account satisfies "
            "the one-contract risk requirements."
        ),
        "expected": [
            ("get_market_summary", {}),
            (
                "check_capital_adequacy",
                {
                    "capital": 30000,
                    "price": market["last_close"],
                    "daily_volatility_pct":
                        market[
                            "recent_20_day_volatility_pct"
                        ]
                }
            )
        ]
    },

    {
        "name": "Dynamic Simulation",
        "question": (
            "Run 100 Monte Carlo simulations "
            "for Expanding Single with 35000 USD "
            "and automatic recovery enabled. "
            "Summarize the results briefly."
        ),
        "expected": [
            (
                "run_monte_carlo",
                {
                    "strategy": "Expanding_Single",
                    "capital": 35000,
                    "n_simulations": 100,
                    "recovery": True
                }
            )
        ]
    },

    {
        "name": "Historical Backtest",
        "question": (
            "Run a chronological historical "
            "backtest for Expanding Single "
            "with 50000 USD initial capital "
            "and automatic recovery disabled."
        ),
        "expected": [
            (
                "run_historical_backtest",
                {
                    "strategy": "Expanding_Single",
                    "capital": 50000,
                    "recovery": False
                }
            )
        ]
    },

    {
        "name": "Controlled Statistical Research",
        "question": (
            "Using Expanding Single, 35000 USD "
            "and 100 paired simulation paths, "
            "perform both a controlled recovery "
            "comparison and paired bootstrap "
            "statistical inference. "
            "Report the results within 200 words."
        ),
        "expected": [
            (
                "compare_recovery",
                {
                    "strategy": "Expanding_Single",
                    "capital": 35000,
                    "n_simulations": 100
                }
            ),
            (
                "infer_recovery_effect",
                {
                    "strategy": "Expanding_Single",
                    "capital": 35000,
                    "n_simulations": 100
                }
            )
        ]
    }
]


# 3. Compare parameter values

def values_match(actual, expected):

    if type(expected) is bool:
        return actual is expected

    if type(expected) is int:
        return (
            type(actual) in (int, float)
            and actual == expected
        )

    if type(expected) is float:
        return (
            type(actual) in (int, float)
            and math.isclose(
                actual,
                expected,
                rel_tol=1e-6,
                abs_tol=1e-6
            )
        )

    return actual == expected


def arguments_match(actual, expected):

    if set(actual.keys()) != set(expected.keys()):
        return False

    return all(
        values_match(actual[key], value)
        for key, value in expected.items()
    )


# 4. Evaluate an individual research task

def evaluate_case(case):

    try:

        result = run_agent(
            case["question"],
            verbose=False
        )

        trace = result["tool_trace"]

        expected_names = sorted(
            name for name, _ in case["expected"]
        )

        actual_names = sorted(
            item["tool"] for item in trace
        )

        tool_selection_correct = (
            actual_names == expected_names
        )

        parameters_correct = all(

            any(
                item["tool"] == name
                and arguments_match(
                    item["arguments"],
                    expected_args
                )
                for item in trace
            )

            for name, expected_args
            in case["expected"]
        )

        task_completed = (
            result["status"] == "completed"
            and bool(result["answer"].strip())
            and all(
                "error" not in item["result"]
                for item in trace
            )
        )

        # Check tool order for dependent tasks

        dependency_correct = True

        if case["name"] == "Multi-Step Reasoning":

            dependency_correct = (
                [item["tool"] for item in trace]
                == [
                    "get_market_summary",
                    "check_capital_adequacy"
                ]
            )

        passed = all([
            tool_selection_correct,
            parameters_correct,
            task_completed,
            dependency_correct
        ])

        return {
            "test": case["name"],
            "question": case["question"],
            "tool_selection_correct":
                tool_selection_correct,
            "parameters_correct":
                parameters_correct,
            "task_completed":
                task_completed,
            "dependency_correct":
                dependency_correct,
            "passed": passed,
            "expected_tools": expected_names,
            "actual_tools": actual_names,
            "tool_trace": trace,
            "answer": result["answer"]
        }

    except Exception as error:

        return {
            "test": case["name"],
            "tool_selection_correct": False,
            "parameters_correct": False,
            "task_completed": False,
            "dependency_correct": False,
            "passed": False,
            "error": str(error)
        }


# 5. Run the evaluation benchmark

def run_evaluation():

    results = []

    print("=" * 55)
    print("MNQ-QUANT-AI AGENT EVALUATION")
    print("=" * 55)
    print("Model:", MODEL)

    for index, case in enumerate(TEST_CASES, 1):

        print(
            f"\n[{index}/{len(TEST_CASES)}] "
            f"{case['name']}",
            flush=True
        )

        result = evaluate_case(case)

        results.append(result)

        print(
            "Result:",
            "PASS" if result["passed"]
            else "FAIL"
        )

    # 6. Calculate benchmark metrics

    total = len(results)

    def accuracy(key):

        return sum(
            item[key] for item in results
        ) / total * 100

    summary = {

        "model": MODEL,

        "total_tests": total,

        "passed_tests": sum(
            item["passed"] for item in results
        ),

        "tool_selection_accuracy_pct":
            accuracy("tool_selection_correct"),

        "parameter_accuracy_pct":
            accuracy("parameters_correct"),

        "task_completion_rate_pct":
            accuracy("task_completed"),

        "overall_pass_rate_pct":
            accuracy("passed")
    }

    # 7. Save evaluation evidence

    output_dir = (
        BASE_DIR / "reports" / "agent_runs"
        / "evaluations"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    output_path = (
        output_dir / f"evaluation_{timestamp}.json"
    )

    output_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "results": results
            },
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n===== EVALUATION SUMMARY =====")

    print(json.dumps(
        summary,
        indent=4
    ))

    print("\nEvaluation saved to:", output_path)


if __name__ == "__main__":

    run_evaluation()
