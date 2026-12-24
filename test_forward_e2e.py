
import json
import tempfile
import pandas as pd

from pathlib import Path
from contextlib import closing, ExitStack
from unittest.mock import patch

import forward_registry as registry
import forward_v2 as v2
import forward_ledger as ledger
import forward_execution as legacy
import forward_rollover as rollover
import forward_evaluation as evaluation


# ==================================================
# 1. Synthetic market prices
# ==================================================

PRICES = {

    (
        "MNQZ26.CME",
        "2026-12-10T23:00:00+00:00"
    ): 27000.0,

    (
        "MNQZ26.CME",
        "2026-12-13T23:00:00+00:00"
    ): 27100.0,

    (
        "MNQH27.CME",
        "2026-12-13T23:00:00+00:00"
    ): 27400.0,

    (
        "MNQH27.CME",
        "2026-12-14T23:00:00+00:00"
    ): 27300.0

}


# ==================================================
# 2. Synthetic predictions
# ==================================================

def insert_predictions():

    records = [

        (
            1,
            "2026-12-08",
            "2026-12-11",
            "2026-12-14",
            "2026-12-10T23:00:00+00:00",
            "2026-12-13T23:00:00+00:00",
            0.001,
            0.002
        ),

        (
            2,
            "2026-12-09",
            "2026-12-14",
            "2026-12-15",
            "2026-12-13T23:00:00+00:00",
            "2026-12-14T23:00:00+00:00",
            0.001,
            -0.002
        )

    ]

    with closing(registry.connect()) as conn:

        with conn:

            for record in records:

                (
                    prediction_id,
                    feature_date,
                    entry_date,
                    exit_date,
                    entry_time,
                    exit_time,
                    mean,
                    single
                ) = record

                prediction = {

                    "Expanding_Mean": mean,

                    "Expanding_Single": single

                }

                conn.execute(
                    """
                    INSERT INTO predictions (

                        prediction_id,
                        experiment_id,
                        feature_date,
                        registered_at_utc,
                        entry_date,
                        exit_date,
                        entry_time_utc,
                        exit_time_utc,
                        snapshot_id,
                        prediction_json,
                        snapshot_hashes_json,
                        status

                    )

                    VALUES (
                        ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?
                    )
                    """,

                    (
                        prediction_id,
                        v2.EXPERIMENT_ID,
                        feature_date,
                        "2026-12-10T01:00:00+00:00",
                        entry_date,
                        exit_date,
                        entry_time,
                        exit_time,
                        "SYNTHETIC_TEST",
                        json.dumps(prediction),
                        "{}",
                        "SHADOW_PENDING_VALIDATION"
                    )
                )


# ==================================================
# 3. Read test ledger
# ==================================================

def read_events():

    with closing(registry.connect()) as conn:

        return conn.execute(
            """
            SELECT *
            FROM paper_events
            ORDER BY event_id
            """
        ).fetchall()


def read_accounts():

    with closing(registry.connect()) as conn:

        return ledger.load_accounts(
            conn,
            v2.EXPERIMENT_ID
        )


# ==================================================
# 4. End-to-end integration test
# ==================================================

def self_test():

    print("=" * 60)
    print("FORWARD END-TO-END SYSTEM TEST")
    print("=" * 60)

    clock = [
        pd.Timestamp(
            "2026-12-09T00:00:00Z"
        )
    ]

    missing_new_contract = [False]

    requested_prices = []

    def now():

        return clock[0]

    def utc_now():

        return clock[0].isoformat()

    # Generate synthetic OHLCV evidence.
    # Reuse the real price-validation function.

    def synthetic_price(symbol, timestamp):

        timestamp = pd.Timestamp(timestamp)

        key = (
            symbol,
            timestamp.isoformat()
        )

        requested_prices.append(key)

        price = PRICES[key]

        bars = pd.DataFrame(

            {
                "Open": [price],
                "High": [price + 10],
                "Low": [price - 10],
                "Close": [price + 5],
                "Volume": [100]
            },

            index=pd.DatetimeIndex(
                [timestamp]
            )

        )

        if (
            missing_new_contract[0]
            and symbol == "MNQH27.CME"
        ):

            bars = bars.iloc[:0]

        evidence = legacy.extract_price(

            bars,

            timestamp,

            now() - pd.Timedelta(seconds=1),

            now()

        )

        evidence["contract"] = symbol

        return evidence

    # Create disposable test database.

    with tempfile.TemporaryDirectory() as tmp:

        directory = Path(tmp)

        db = directory / "e2e_test.db"

        with ExitStack() as stack:

            # Redirect every database connection
            # to the temporary test database.

            stack.enter_context(
                patch.object(
                    registry,
                    "DB_PATH",
                    db
                )
            )

            stack.enter_context(
                patch.object(
                    registry,
                    "FORWARD_DIR",
                    directory
                )
            )

            stack.enter_context(
                patch.object(
                    ledger,
                    "DB_PATH",
                    db
                )
            )

            stack.enter_context(
                patch.object(
                    evaluation,
                    "DB_PATH",
                    db
                )
            )

            # Replace real clocks with test clocks.

            for module in (
                registry,
                v2,
                ledger,
                legacy,
                rollover
            ):

                stack.enter_context(
                    patch.object(
                        module,
                        "utc_now",
                        utc_now
                    )
                )

            for module in (
                legacy,
                rollover
            ):

                stack.enter_context(
                    patch.object(
                        module,
                        "now_utc",
                        now
                    )
                )

            # No external data requests.

            stack.enter_context(
                patch.object(
                    legacy,
                    "get_price",
                    side_effect=lambda timestamp:
                        synthetic_price(
                            "MNQZ26.CME",
                            timestamp
                        )
                )
            )

            stack.enter_context(
                patch.object(
                    rollover,
                    "get_contract_price",
                    side_effect=synthetic_price
                )
            )

            # Controlled synthetic daily volatility.
            # Snapshot verification is tested separately.

            stack.enter_context(
                patch.object(
                    legacy,
                    "frozen_volatility",
                    return_value=0.01
                )
            )

            # ======================================
            # Test 1: Initialize complete system
            # ======================================

            v2.initialize()

            ledger.initialize()

            legacy.initialize()

            rollover.initialize()

            accounts = read_accounts()

            assert len(accounts) == 5

            assert all(
                account.equity == 35000
                for account in accounts.values()
            )

            print(
                "\nPASS: Full protocol initialization"
            )

            # ======================================
            # Test 2: Register synthetic forecasts
            # ======================================

            insert_predictions()

            assert len(read_events()) == 0

            print(
                "PASS: Synthetic predictions isolated"
            )

            # ======================================
            # Test 3: Reject premature entry
            # ======================================

            clock[0] = pd.Timestamp(
                "2026-12-10T22:30:00Z"
            )

            rollover.run()

            assert len(read_events()) == 0

            assert len(requested_prices) == 0

            print(
                "PASS: Premature entry rejected"
            )

            # ======================================
            # Test 4: Legacy contract entry
            # ======================================

            clock[0] = pd.Timestamp(
                "2026-12-10T23:15:00Z"
            )

            rollover.run()

            events = read_events()

            assert len(events) == 1

            assert events[0]["event_type"] == "ENTRY"

            payload = json.loads(
                events[0]["payload_json"]
            )

            assert payload["contract"] == "MNQZ26.CME"

            print(
                "PASS: Legacy contract entry recorded"
            )

            # ======================================
            # Test 5: Duplicate protection
            # ======================================

            rollover.run()

            assert len(read_events()) == 1

            print(
                "PASS: Duplicate execution prevented"
            )

            # ======================================
            # Test 6: Old settlement succeeds,
            # new entry fails safely
            # ======================================

            clock[0] = pd.Timestamp(
                "2026-12-13T23:15:00Z"
            )

            missing_new_contract[0] = True

            try:

                rollover.run()

            except RuntimeError as exc:

                assert "Exact scheduled minute" in str(exc)

            else:

                raise AssertionError(
                    "Missing market bar was accepted."
                )

            events = read_events()

            assert len(events) == 2

            assert events[1]["event_type"] == "SETTLEMENT"

            accounts = read_accounts()

            assert (
                accounts["Expanding_Single"].equity
                == 35197.5
            )

            print(
                "PASS: Missing new-contract price "
                "rejected safely"
            )

            print(
                "PASS: Legacy settlement preserved"
            )

            # ======================================
            # Test 7: Retry and switch contract
            # ======================================

            missing_new_contract[0] = False

            rollover.run()

            events = read_events()

            assert len(events) == 3

            payload = json.loads(
                events[2]["payload_json"]
            )

            assert payload["contract"] == "MNQH27.CME"

            assert (
                payload["accounts"]["Expanding_Single"]
                ["account"]["equity"]
                == 35197.5
            )

            assert (
                payload["accounts"]["Expanding_Single"]
                ["contracts"]
                == -1
            )

            print(
                "PASS: Automatic contract rollover"
            )

            print(
                "PASS: Account equity carried forward"
            )

            # ======================================
            # Test 8: New contract settlement
            # ======================================

            clock[0] = pd.Timestamp(
                "2026-12-14T23:15:00Z"
            )

            rollover.run()

            events = read_events()

            assert len(events) == 4

            assert [
                row["event_type"]
                for row in events
            ] == [

                "ENTRY",
                "SETTLEMENT",
                "ENTRY",
                "SETTLEMENT"

            ]

            payload = json.loads(
                events[3]["payload_json"]
            )

            assert payload["contract"] == "MNQH27.CME"

            print(
                "PASS: New contract settlement"
            )

            # ======================================
            # Test 9: Account reconciliation
            # ======================================

            expected = {

                "Buy_and_Hold": 34995.0,

                "Expanding_Mean": 34995.0,

                "Expanding_Single": 35395.0,

                "Expanding_Single_Auto_Recovery":
                    35395.0,

                "Cash": 35000.0

            }

            accounts = read_accounts()

            for name, equity in expected.items():

                assert accounts[name].equity == equity

            print(
                "PASS: All five account balances reconciled"
            )

            # ======================================
            # Test 10: Performance evaluation
            # ======================================

            result = evaluation.get_forward_performance()

            assert (
                result["Registered_Predictions"] == 2
            )

            assert (
                result["Settled_Predictions"] == 2
            )

            assert (
                result["Settlement_Coverage_Pct"] == 100
            )

            assert result["Official_Performance"] is False

            metrics = {

                row["Model"]: row

                for row in result["Model_Metrics"]

            }

            assert (
                metrics["Expanding_Single"]
                ["Direction Accuracy (%)"]
                == 100
            )

            assert (
                metrics["Expanding_Mean"]
                ["Direction Accuracy (%)"]
                == 50
            )

            assert all(

                row["Status"] == "INSUFFICIENT_DATA"

                for row in result["Drift_Monitor"]

            )

            print(
                "PASS: Forward performance evaluation"
            )

            print(
                "PASS: Model drift sample-size protection"
            )

            # ======================================
            # Test 11: Idempotency after settlement
            # ======================================

            rollover.run()

            assert len(read_events()) == 4

            print(
                "PASS: Completed intervals not duplicated"
            )

            # ======================================
            # Final synthetic report
            # ======================================

            print("\n===== SYNTHETIC ACCOUNT RESULTS =====")

            print(

                pd.DataFrame(
                    result["Portfolio_Metrics"]
                ).round(4).to_string(index=False)

            )

            print("\n===== SYNTHETIC MODEL RESULTS =====")

            print(

                pd.DataFrame(
                    result["Model_Metrics"]
                ).round(6).to_string(index=False)

            )

    print("\nALL END-TO-END TESTS PASSED")

    print("Temporary test database removed.")

    print("Production database untouched.")

    print("No external market requests submitted.")

    print("No OpenAI API calls submitted.")


if __name__ == "__main__":

    self_test()
