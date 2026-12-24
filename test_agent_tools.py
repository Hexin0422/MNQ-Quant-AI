
import unittest
import json
import math

from agent_tools import execute_tool


class TestAgentTools(unittest.TestCase):

    # Shared test parameters
    STRATEGY = "Expanding_Single"
    CAPITAL = 35000
    N_SIMULATIONS = 100

    # Validate tool response
    def call_tool(self, name, arguments=None):

        result = execute_tool(
            name,
            arguments or {}
        )

        self.assertIsInstance(result, dict)

        self.assertNotIn(
            "error", result, msg=str(result)
        )

        # Check JSON serialization
        json.dumps(result, allow_nan=False)

        return result

    # Test 01: Market summary
    def test_01_market_summary(self):

        result = self.call_tool(
            "get_market_summary"
        )

        self.assertEqual(
            result["instrument"], "MNQ"
        )

        self.assertGreater(
            result["observations"], 252
        )

        self.assertGreater(
            result["last_close"], 0
        )

        self.assertAlmostEqual(
            result["annual_volatility_pct"],
            result["daily_volatility_pct"]
            * math.sqrt(252),
            places=6
        )

    # Test 02: Strategy comparison
    def test_02_strategy_comparison(self):

        result = self.call_tool(
            "compare_strategies"
        )

        self.assertEqual(
            len(result["strategies"]), 8
        )

        for strategy in result["strategies"]:

            expected = (
                strategy["Final Equity ($)"]
                / result["initial_capital"] - 1
            ) * 100

            self.assertAlmostEqual(
                strategy["Net Return (%)"],
                expected,
                places=5
            )

    # Test 03: Risk analysis
    def test_03_risk_analysis(self):

        result = self.call_tool(
            "get_strategy_risk",
            {"strategy": self.STRATEGY}
        )

        risk = result["risk_metrics"]

        self.assertEqual(
            risk["Ledger_Audit"], "PASS"
        )

        self.assertGreaterEqual(
            risk["Daily CVaR 95 (%)"],
            risk["Daily VaR 95 (%)"]
        )

        self.assertLessEqual(
            risk["Max Drawdown (%)"], 0
        )

    # Test 04: Capital adequacy
    def test_04_capital_adequacy(self):

        result = self.call_tool(
            "check_capital_adequacy",
            {
                "capital": 30000,
                "price": 27674.75,
                "daily_volatility_pct": 1.5
            }
        )

        self.assertEqual(
            result["decision"], "ALLOW"
        )

        self.assertAlmostEqual(
            result["required_capital"],
            27676.0,
            places=2
        )

        self.assertEqual(
            result["allowed_contracts"], 1
        )

        blocked = self.call_tool(
            "check_capital_adequacy",
            {
                "capital": 10000,
                "price": 27674.75,
                "daily_volatility_pct": 1.5
            }
        )

        self.assertEqual(
            blocked["decision"], "BLOCK"
        )

    # Test 05: Data integrity
    def test_05_data_integrity(self):

        result = self.call_tool(
            "get_data_audit"
        )

        self.assertGreater(
            result["total_checks"], 0
        )

        self.assertEqual(
            result["failed_checks"], 0
        )

        self.assertEqual(
            result["passed_checks"],
            result["total_checks"]
        )

    # Test 06: Dynamic simulation
    def test_06_monte_carlo(self):

        result = self.call_tool(
            "run_monte_carlo",
            {
                "strategy": self.STRATEGY,
                "capital": self.CAPITAL,
                "n_simulations": self.N_SIMULATIONS,
                "recovery": True
            }
        )

        self.assertEqual(
            result["simulations"],
            self.N_SIMULATIONS
        )

        p = result["performance"]

        self.assertTrue(
            0 <= p["loss_probability_pct"] <= 100
        )

        self.assertLessEqual(
            p["equity_p05"], p["equity_p50"]
        )

        self.assertLessEqual(
            p["equity_p50"], p["equity_p95"]
        )

        self.assertAlmostEqual(
            p["median_return_pct"],
            (p["equity_p50"] / self.CAPITAL - 1)
            * 100,
            places=6
        )

    # Test 07: Simulation reproducibility
    def test_07_reproducibility(self):

        arguments = {
            "strategy": self.STRATEGY,
            "capital": self.CAPITAL,
            "n_simulations": self.N_SIMULATIONS,
            "recovery": True
        }

        first = self.call_tool(
            "run_monte_carlo", arguments
        )

        second = self.call_tool(
            "run_monte_carlo", arguments
        )

        self.assertEqual(first, second)

    # Test 08: Controlled experiment
    def test_08_controlled_experiment(self):

        result = self.call_tool(
            "compare_recovery",
            {
                "strategy": self.STRATEGY,
                "capital": self.CAPITAL,
                "n_simulations": self.N_SIMULATIONS
            }
        )

        self.assertEqual(
            result["experiment_consistency"],
            "PASS"
        )

        control = result["control_group"][
            "performance"
        ]

        treatment = result["treatment_group"][
            "performance"
        ]

        self.assertAlmostEqual(
            result["differences"][
                "mean_return_change_pp"
            ],
            treatment["mean_return_pct"]
            - control["mean_return_pct"],
            places=8
        )

    # Test 09: Statistical inference
    def test_09_statistical_inference(self):

        result = self.call_tool(
            "infer_recovery_effect",
            {
                "strategy": self.STRATEGY,
                "capital": self.CAPITAL,
                "n_simulations": self.N_SIMULATIONS
            }
        )

        for effect in result[
            "estimated_effects"
        ].values():

            self.assertLessEqual(
                effect["ci_95_lower"],
                effect["ci_95_upper"]
            )

            expected = (
                effect["ci_95_lower"] > 0
                or effect["ci_95_upper"] < 0
            )

            self.assertEqual(
                effect["ci_excludes_zero"],
                expected
            )

        path = result["path_comparison"]

        self.assertAlmostEqual(
            path["return_improved_pct"]
            + path["return_worsened_pct"]
            + path["return_unchanged_pct"],
            100,
            places=6
        )

    # Test 10: Sensitivity analysis
    def test_10_sensitivity_analysis(self):

        result = self.call_tool(
            "run_capital_sensitivity",
            {
                "strategy": self.STRATEGY,
                "capital_levels": [10000, 35000],
                "n_simulations": self.N_SIMULATIONS
            }
        )

        self.assertEqual(
            result["total_experiments"], 4
        )

        self.assertEqual(
            result["total_path_executions"], 400
        )

        self.assertEqual(
            result["experiment_consistency"],
            "PASS"
        )

    # Test 11: Dynamic historical backtest
    def test_11_historical_backtest(self):

        result = self.call_tool(
            "run_historical_backtest",
            {
                "strategy": self.STRATEGY,
                "capital": self.CAPITAL,
                "recovery": True
            }
        )

        p = result["performance"]

        self.assertAlmostEqual(
            p["net_profit"],
            p["final_equity"] - self.CAPITAL,
            places=6
        )

        self.assertAlmostEqual(
            p["net_return_pct"],
            (p["final_equity"] / self.CAPITAL - 1)
            * 100,
            places=6
        )

        self.assertLessEqual(
            p["max_drawdown_pct"], 0
        )

        self.assertGreater(
            result["historical_periods"], 0
        )

    # Test 12: Invalid input handling
    def test_12_invalid_inputs(self):

        cases = [
            (
                "unknown_tool",
                {}
            ),
            (
                "get_strategy_risk",
                {"strategy": "Invalid_Strategy"}
            ),
            (
                "check_capital_adequacy",
                {
                    "capital": -1000,
                    "price": 27000,
                    "daily_volatility_pct": 1.5
                }
            ),
            (
                "run_monte_carlo",
                {
                    "strategy": self.STRATEGY,
                    "capital": self.CAPITAL,
                    "n_simulations": 999999,
                    "recovery": True
                }
            )
        ]

        for name, arguments in cases:

            with self.subTest(tool=name):

                result = execute_tool(
                    name, arguments
                )

                self.assertIn("error", result)


if __name__ == "__main__":

    unittest.main(verbosity=2)
