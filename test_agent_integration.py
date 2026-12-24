
import unittest
import json
import pandas as pd

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from agent_tools import execute_tool
from agent_memory import ConversationMemory
from agent_logger import save_experiment

import agent


BASE_DIR = Path(__file__).resolve().parent


class TestAgentIntegration(unittest.TestCase):

    STRATEGY = "Expanding_Single"
    CAPITAL = 35000
    N_SIMULATIONS = 100

    def call_tool(self, name, arguments=None):

        result = execute_tool(
            name, arguments or {}
        )

        self.assertNotIn(
            "error", result, msg=str(result)
        )

        return result

    # Test 01: Market data -> Capital adequacy

    def test_01_market_to_capital(self):

        market = self.call_tool(
            "get_market_summary"
        )

        price = market["last_close"]

        volatility = market[
            "recent_20_day_volatility_pct"
        ]

        result = self.call_tool(
            "check_capital_adequacy",
            {
                "capital": self.CAPITAL,
                "price": price,
                "daily_volatility_pct": volatility
            }
        )

        expected = max(
            5000,
            price * 2 / 3,
            price * 2 * volatility / 100 / 0.03
        ) + 1.25

        self.assertAlmostEqual(
            result["required_capital"],
            expected,
            places=6
        )

        self.assertEqual(
            result["market_price"], price
        )

        self.assertEqual(
            result["decision"],
            "ALLOW" if self.CAPITAL >= expected
            else "BLOCK"
        )

    # Test 02: Experiment -> Statistical inference

    def test_02_experiment_inference(self):

        arguments = {
            "strategy": self.STRATEGY,
            "capital": self.CAPITAL,
            "n_simulations": self.N_SIMULATIONS
        }

        experiment = self.call_tool(
            "compare_recovery", arguments
        )

        inference = self.call_tool(
            "infer_recovery_effect", arguments
        )

        differences = experiment["differences"]
        effects = inference["estimated_effects"]

        pairs = [
            (
                "mean_return_change_pp",
                "mean_return_effect_pp"
            ),
            (
                "loss_probability_change_pp",
                "loss_probability_effect_pp"
            ),
            (
                "severe_drawdown_probability_change_pp",
                "severe_drawdown_effect_pp"
            )
        ]

        for experiment_key, inference_key in pairs:

            with self.subTest(metric=experiment_key):

                self.assertAlmostEqual(
                    differences[experiment_key],
                    effects[inference_key]["estimate"],
                    places=8
                )

    # Test 03: Historical replay consistency

    def test_03_historical_replay(self):

        reference = pd.read_csv(
            BASE_DIR / "reports"
            / "auto_recovery_metrics.csv",
            index_col=[0, 1]
        )

        for recovery in [False, True]:

            mode = (
                "Auto_Recovery"
                if recovery
                else "Full_Risk_Control"
            )

            result = self.call_tool(
                "run_historical_backtest",
                {
                    "strategy": self.STRATEGY,
                    "capital": 10000,
                    "recovery": recovery
                }
            )

            expected = reference.loc[
                (self.STRATEGY, mode),
                "Final Equity ($)"
            ]

            self.assertAlmostEqual(
                result["performance"]["final_equity"],
                float(expected),
                places=4
            )

    # Test 04: Memory -> Experiment logger

    def test_04_memory_and_logging(self):

        memory = ConversationMemory(
            max_turns=6
        )

        arguments = {
            "strategy": self.STRATEGY,
            "capital": self.CAPITAL,
            "recovery": True
        }

        tool_result = self.call_tool(
            "run_historical_backtest",
            arguments
        )

        result = {
            "answer": "Integration test report.",
            "status": "completed",
            "tool_trace": [
                {
                    "tool": "run_historical_backtest",
                    "arguments": arguments,
                    "result": tool_result
                }
            ]
        }

        memory.add_turn(
            question="Run historical backtest.",
            answer=result["answer"],
            tool_trace=result["tool_trace"]
        )

        with TemporaryDirectory() as temp_dir:

            saved = save_experiment(
                question="Run historical backtest.",
                result=result,
                model="integration-test",
                output_dir=temp_dir
            )

            record = json.loads(
                Path(saved["json_path"]).read_text(
                    encoding="utf-8"
                )
            )

            self.assertEqual(
                record["tool_trace"],
                memory.get_last_experiment()
            )

            self.assertTrue(
                Path(saved["report_path"]).exists()
            )

            self.assertEqual(memory.count(), 1)

            memory.clear()

            self.assertEqual(memory.count(), 0)

            self.assertTrue(
                Path(saved["json_path"]).exists()
            )

    # Test 05: Agent tool execution and feedback

    def test_05_agent_tool_calling(self):

        tool_call = SimpleNamespace(
            type="function_call",
            name="get_market_summary",
            arguments="{}",
            call_id="test_call_001"
        )

        first_response = SimpleNamespace(
            status="completed",
            output=[tool_call],
            output_text=""
        )

        final_response = SimpleNamespace(
            status="completed",
            output=[],
            output_text="Market analysis completed."
        )

        with patch.object(
            agent.client.responses,
            "create",
            side_effect=[
                first_response,
                final_response
            ]
        ) as mocked_api:

            result = agent.run_agent(
                "Analyze market volatility.",
                verbose=False
            )

            self.assertEqual(
                mocked_api.call_count, 2
            )

            self.assertEqual(
                result["status"], "completed"
            )

            self.assertEqual(
                len(result["tool_trace"]), 1
            )

            trace = result["tool_trace"][0]

            self.assertEqual(
                trace["tool"],
                "get_market_summary"
            )

            self.assertNotIn(
                "error", trace["result"]
            )

            second_input = (
                mocked_api.call_args_list[1]
                .kwargs["input"]
            )

            feedback = [
                item for item in second_input
                if isinstance(item, dict)
                and item.get("type")
                == "function_call_output"
            ]

            self.assertEqual(len(feedback), 1)

            self.assertEqual(
                feedback[0]["call_id"],
                "test_call_001"
            )

            self.assertEqual(
                json.loads(feedback[0]["output"]),
                trace["result"]
            )

    # Test 06: Incomplete response handling

    def test_06_incomplete_response(self):

        incomplete_response = SimpleNamespace(
            status="incomplete",
            output=[],
            output_text="Partial report...",
            incomplete_details=SimpleNamespace(
                reason="max_output_tokens"
            )
        )

        with patch.object(
            agent.client.responses,
            "create",
            return_value=incomplete_response
        ) as mocked_api:

            result = agent.run_agent(
                "Generate a research report.",
                verbose=False
            )

            self.assertEqual(
                result["status"], "incomplete"
            )

            self.assertEqual(
                result["error_reason"],
                "max_output_tokens"
            )

            self.assertEqual(
                mocked_api.call_count, 1
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
