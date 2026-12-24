
import sys
import json
import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf

from dataclasses import dataclass, asdict


# ==================================================
# 1. Contract definition
# ==================================================

@dataclass(frozen=True)
class Contract:

    symbol: str

    active_from: str

    roll_date: str

    expiration: str


# ==================================================
# 2. CME quarterly rollover calendar
# ==================================================

CONTRACTS = (

    Contract(
        "MNQZ26.CME",
        "2026-09-14",
        "2026-12-14",
        "2026-12-18"
    ),

    Contract(
        "MNQH27.CME",
        "2026-12-14",
        "2027-03-15",
        "2027-03-19"
    ),

    Contract(
        "MNQM27.CME",
        "2027-03-15",
        "2027-06-14",
        "2027-06-18"
    ),

    Contract(
        "MNQU27.CME",
        "2027-06-14",
        "2027-09-13",
        "2027-09-17"
    ),

    Contract(
        "MNQZ27.CME",
        "2027-09-13",
        "2027-12-13",
        "2027-12-17"
    ),

    Contract(
        "MNQH28.CME",
        "2027-12-13",
        "2028-03-13",
        "2028-03-17"
    ),

    Contract(
        "MNQM28.CME",
        "2028-03-13",
        "2028-06-12",
        "2028-06-16"
    ),

    Contract(
        "MNQU28.CME",
        "2028-06-12",
        "2028-09-11",
        "2028-09-15"
    ),

    Contract(
        "MNQZ28.CME",
        "2028-09-11",
        "2028-12-11",
        "2028-12-15"
    )

)


# ==================================================
# 3. Normalize trading session dates
# ==================================================

def session_date(value):

    date = pd.Timestamp(value)

    if pd.isna(date):

        raise ValueError(
            "Invalid session date."
        )

    if date.tzinfo is not None:

        raise ValueError(
            "Provide a trading session date, "
            "not a timezone-aware timestamp."
        )

    if date != date.normalize():

        raise ValueError(
            "Provide a date without a time."
        )

    return date.date().isoformat()


# ==================================================
# 4. Validate contract calendar
# ==================================================

def validate_calendar():

    symbols = set()

    previous = None

    for contract in CONTRACTS:

        start = session_date(
            contract.active_from
        )

        roll = session_date(
            contract.roll_date
        )

        expiry = session_date(
            contract.expiration
        )

        if not start < roll < expiry:

            raise RuntimeError(
                "Invalid contract chronology."
            )

        if contract.symbol in symbols:

            raise RuntimeError(
                "Duplicate contract symbol."
            )

        symbols.add(contract.symbol)

        if previous is not None:

            if previous.roll_date != start:

                raise RuntimeError(
                    "Contract calendar gap or overlap."
                )

        previous = contract

    return True


# ==================================================
# 5. Select active contract
# ==================================================

def select_contract(entry_date):

    date = session_date(entry_date)

    validate_calendar()

    for contract in CONTRACTS:

        if (
            contract.active_from
            <= date
            < contract.roll_date
        ):

            return contract

    raise ValueError(
        f"No verified contract schedule for {date}."
    )


# ==================================================
# 6. Validate trading interval
# ==================================================

def plan_contract(entry_date, exit_date):

    entry = session_date(entry_date)

    exit_day = session_date(exit_date)

    if exit_day <= entry:

        raise ValueError(
            "Exit session must follow entry session."
        )

    calendar = mcal.get_calendar(
        "CME_Equity"
    )

    schedule = calendar.schedule(
        start_date=entry,
        end_date=exit_day
    )

    sessions = {

        date.date().isoformat()

        for date in schedule.index

    }

    if (
        entry not in sessions
        or exit_day not in sessions
    ):

        raise ValueError(
            "Entry or exit is not a recognized "
            "trading session."
        )

    contract = select_contract(entry)

    # Never carry an interval through expiry.
    if exit_day >= contract.expiration:

        raise ValueError(
            "Interval reaches contract expiration."
        )

    return {

        "entry_date": entry,

        "exit_date": exit_day,

        "entry_contract":
            contract.symbol,

        "exit_contract":
            contract.symbol,

        "contract_expiration":
            contract.expiration,

        "roll_date":
            contract.roll_date,

        "crosses_roll_date":
            exit_day >= contract.roll_date,

        "contract_locked":
            True,

        "selection_policy":
            "Fixed CME quarterly roll calendar",

        "execution_mode":
            "CONTRACT_PLAN_ONLY"

    }


# ==================================================
# 7. Display registered contract calendar
# ==================================================

def show_calendar():

    validate_calendar()

    frame = pd.DataFrame([

        asdict(contract)

        for contract in CONTRACTS

    ])

    print("=" * 60)

    print("MNQ QUARTERLY CONTRACT CALENDAR")

    print("=" * 60)

    print(
        frame.to_string(index=False)
    )

    print(
        "\nContract calendar validation: PASS"
    )


# ==================================================
# 8. Probe a specific contract
# ==================================================

def probe(symbol):

    known = {
        c.symbol
        for c in CONTRACTS
    }

    if symbol not in known:

        raise ValueError(
            "Unknown contract symbol."
        )

    data = yf.download(

        symbol,

        period="5d",

        interval="1m",

        auto_adjust=False,

        multi_level_index=False,

        ignore_tz=False,

        progress=False,

        threads=False,

        timeout=30

    )

    if data is None or data.empty:

        raise RuntimeError(
            f"No minute data returned for {symbol}."
        )

    if not isinstance(
        data.index,
        pd.DatetimeIndex
    ):

        raise RuntimeError(
            "Invalid timestamp index."
        )

    if data.index.tz is None:

        raise RuntimeError(
            "Missing timezone information."
        )

    data = data.sort_index()

    if data.index.has_duplicates:

        raise RuntimeError(
            "Duplicate minute timestamps."
        )

    data.index = data.index.tz_convert("UTC")

    volume = pd.to_numeric(
        data["Volume"],
        errors="raise"
    )

    positive_volume = int(
        (volume > 0).sum()
    )

    if positive_volume == 0:

        raise RuntimeError(
            "No positive-volume observations."
        )

    print("=" * 60)

    print("CONTRACT CONNECTIVITY PROBE")

    print("=" * 60)

    print("Contract:", symbol)

    print("Observations:", len(data))

    print(
        "Positive-volume bars:",
        positive_volume
    )

    print(
        "First timestamp:",
        data.index.min()
    )

    print(
        "Latest timestamp:",
        data.index.max()
    )

    print(
        "\nLatest observations:"
    )

    print(data.tail().to_string())

    print(
        "\nContract data connection: PASS"
    )

    print(
        "No prediction or ledger records modified."
    )


# ==================================================
# 9. Contract rollover tests
# ==================================================

def self_test():

    assert validate_calendar()

    print(
        "PASS: Contract calendar integrity"
    )

    # Test 1: Before December rollover
    assert (
        select_contract("2026-12-11").symbol
        == "MNQZ26.CME"
    )

    print(
        "PASS: December contract before rollover"
    )

    # Test 2: December rollover
    assert (
        select_contract("2026-12-14").symbol
        == "MNQH27.CME"
    )

    print(
        "PASS: December to March rollover"
    )

    # Test 3: March rollover
    assert (
        select_contract("2027-03-15").symbol
        == "MNQM27.CME"
    )

    print(
        "PASS: March to June rollover"
    )

    # Test 4: First registered interval
    plan = plan_contract(
        "2026-12-11",
        "2026-12-14"
    )

    assert plan["crosses_roll_date"]

    assert (
        plan["entry_contract"]
        == plan["exit_contract"]
        == "MNQZ26.CME"
    )

    print(
        "PASS: Same contract across rollover"
    )

    # Test 5: Reject expiration crossing
    try:

        plan_contract(
            "2026-12-11",
            "2026-12-18"
        )

    except ValueError:

        print(
            "PASS: Expiration crossing rejected"
        )

    else:

        raise AssertionError(
            "Expiration crossing accepted."
        )

    # Test 6: Reject unknown future calendar
    try:

        select_contract("2030-01-01")

    except ValueError:

        print(
            "PASS: Unknown future schedule rejected"
        )

    else:

        raise AssertionError(
            "Unknown schedule accepted."
        )

    # Test 7: Reject reversed intervals
    try:

        plan_contract(
            "2026-12-14",
            "2026-12-11"
        )

    except ValueError:

        print(
            "PASS: Invalid interval rejected"
        )

    else:

        raise AssertionError(
            "Invalid interval accepted."
        )

    # Test 8: Reject weekend session dates
    try:

        plan_contract(
            "2026-12-12",
            "2026-12-14"
        )

    except ValueError:

        print(
            "PASS: Non-trading session rejected"
        )

    else:

        raise AssertionError(
            "Weekend session accepted."
        )

    print(
        "\nAll contract rollover tests passed."
    )

    print(
        "Original experiment database untouched."
    )


# ==================================================
# 10. Command-line interface
# ==================================================

if __name__ == "__main__":

    command = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "calendar"
    )

    if command == "calendar":

        show_calendar()

    elif command == "test":

        self_test()

    elif command == "probe":

        if len(sys.argv) != 3:

            raise SystemExit(
                "Usage: forward_contracts.py "
                "probe SYMBOL"
            )

        probe(sys.argv[2])

    elif command == "plan":

        if len(sys.argv) != 4:

            raise SystemExit(
                "Usage: forward_contracts.py "
                "plan ENTRY_DATE EXIT_DATE"
            )

        print(
            json.dumps(
                plan_contract(
                    sys.argv[2],
                    sys.argv[3]
                ),
                indent=4
            )
        )

    else:

        raise SystemExit(
            "Commands: calendar, test, probe, plan"
        )
