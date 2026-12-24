
import json

from broker.dashboard import (
    get_broker_summary,
    get_sandbox_accounting,
    get_signals,
    get_safety_status,
    get_ledger_status
)


def broker_overview():

    return get_broker_summary()


def broker_portfolio():

    return get_sandbox_accounting()


def broker_model_signals():

    signals = get_signals()

    return {
        "total_signals": len(signals),
        "future_signals": sum(
            row["Schedule Status"] == "FUTURE"
            for row in signals
        ),
        "signals": signals,
        "execution_authorized": False,
        "order_submission_enabled": False
    }


def broker_safety():

    return {
        **get_safety_status(),
        "source": "LOCAL_SAFETY_DATABASE",
        "live_broker_verified": False,
        "order_submission_enabled": False
    }


def broker_execution_audit():

    return {
        "sandbox": get_sandbox_accounting(),
        "production_ledger": get_ledger_status(),
        "source": "LOCAL_BROKER_DATABASES",
        "live_broker_verified": False,
        "official_strategy_performance": False,
        "order_submission_enabled": False
    }


BROKER_FUNCTIONS = {
    "broker_overview": broker_overview,
    "broker_portfolio": broker_portfolio,
    "broker_model_signals": broker_model_signals,
    "broker_safety": broker_safety,
    "broker_execution_audit": broker_execution_audit
}


DESCRIPTIONS = {
    "broker_overview": (
        "Read the local paper trading overview, "
        "including sandbox accounting, model signals "
        "and safety status."
    ),
    "broker_portfolio": (
        "Analyze verified sandbox gross profit, "
        "commission, net profit and test equity. "
        "Not official strategy performance."
    ),
    "broker_model_signals": (
        "Read registered quantitative model signals "
        "and their scheduled entry and exit times. "
        "Signals are not authorized orders."
    ),
    "broker_safety": (
        "Inspect local account enrollment and "
        "kill switch status. Cannot change settings."
    ),
    "broker_execution_audit": (
        "Inspect sandbox execution accounting and "
        "production ledger counts. "
        "Not a live broker reconciliation."
    )
}


BROKER_TOOLS = [
    {
        "type": "function",
        "name": name,
        "description": DESCRIPTIONS[name],
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False
        },
        "strict": True
    }
    for name in BROKER_FUNCTIONS
]


def execute_broker_tool(name, arguments=None):

    if name not in BROKER_FUNCTIONS:
        raise ValueError("Unknown broker tool.")

    if arguments is None:
        arguments = {}

    if arguments != {}:
        raise ValueError("Unexpected tool arguments.")

    result = BROKER_FUNCTIONS[name]()

    return {
        **result,
        "tool": name,
        "access": "READ_ONLY",
        "order_submission_enabled": False
    }


def self_test():

    for name in BROKER_FUNCTIONS:

        result = execute_broker_tool(name)

        assert result["access"] == "READ_ONLY"
        assert result["order_submission_enabled"] is False

        json.dumps(result, allow_nan=False)

        print(f"{name}: PASS")

    portfolio = broker_portfolio()

    assert portfolio["closed_trades"] == 1
    assert portfolio["official_strategy_performance"] is False

    safety = broker_safety()

    assert safety["kill_switch_active"] is True

    try:
        execute_broker_tool("place_order")
    except ValueError:
        print("Unauthorized tool rejection: PASS")
    else:
        raise AssertionError("Unauthorized tool accepted.")

    try:
        execute_broker_tool(
            "broker_overview",
            {"action": "BUY"}
        )
    except ValueError:
        print("Unexpected arguments rejection: PASS")
    else:
        raise AssertionError("Unexpected arguments accepted.")

    print("\nALL BROKER AGENT TOOL TESTS PASSED")
    print("No broker orders submitted.")


if __name__ == "__main__":
    self_test()
