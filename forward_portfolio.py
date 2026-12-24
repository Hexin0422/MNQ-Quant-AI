
from dataclasses import dataclass, asdict
import math


# ==================================================
# 1. Portfolio configuration
# ==================================================

INITIAL_CAPITAL = 35000.0

MULTIPLIER = 2.0

COST_PER_SIDE = 1.25

MIN_EQUITY = 5000.0

MAX_LEVERAGE = 3.0

RISK_BUDGET = 0.03

DRAWDOWN_LIMIT = 0.15

COOLDOWN = 10


# ==================================================
# 2. Account state
# ==================================================

@dataclass(frozen=True)
class Account:

    equity: float = INITIAL_CAPITAL

    peak: float = INITIAL_CAPITAL

    cycle_peak: float = INITIAL_CAPITAL

    paused: bool = False

    cooldown: int = 0


# ==================================================
# 3. Immutable entry plan
# ==================================================

@dataclass(frozen=True)
class EntryPlan:

    account: Account

    entry_price: float

    daily_vol: float

    desired: int

    contracts: int

    recovery: bool

    reason: str

    resumed: bool = False


# ==================================================
# 4. Utility functions
# ==================================================

def direction(value):

    if not math.isfinite(value):

        raise ValueError(
            "Invalid prediction"
        )

    return int(value > 0) - int(value < 0)


def positive(value, name):

    if (
        not math.isfinite(value)
        or value <= 0
    ):

        raise ValueError(
            f"Invalid {name}"
        )


# ==================================================
# 5. Entry decision and risk control
# ==================================================

def plan_entry(
    account,
    desired,
    entry_price,
    daily_vol,
    recovery=False
):

    positive(
        entry_price,
        "entry price"
    )

    if (
        not math.isfinite(daily_vol)
        or daily_vol < 0
    ):

        raise ValueError(
            "Invalid daily volatility"
        )

    if desired not in (-1, 0, 1):

        raise ValueError(
            "Position must be -1, 0 or 1"
        )

    if account.paused and not recovery:

        raise ValueError(
            "Paused account requires recovery mode"
        )

    def plan(
        contracts,
        reason,
        resumed=False
    ):

        return EntryPlan(
            account,
            entry_price,
            daily_vol,
            desired,
            contracts,
            recovery,
            reason,
            resumed
        )

    # 6. Check cooldown status
    if (
        account.paused
        and account.cooldown > 0
    ):

        return plan(
            0,
            "COOLDOWN"
        )

    if desired == 0:

        return plan(
            0,
            "FLAT_SIGNAL"
        )

    # Reserve both entry and exit costs
    equity = (
        account.equity
        - 2 * COST_PER_SIDE
    )

    # 7. Minimum equity requirement
    if equity < MIN_EQUITY:

        return plan(
            0,
            "EQUITY_BLOCK"
        )

    # 8. Notional exposure
    notional = (
        abs(desired)
        * entry_price
        * MULTIPLIER
    )

    # 9. Leverage control
    if notional / equity > MAX_LEVERAGE:

        return plan(
            0,
            "LEVERAGE_BLOCK"
        )

    # 10. Volatility-based risk budget
    if (
        notional * daily_vol / equity
        > RISK_BUDGET
    ):

        return plan(
            0,
            "VOLATILITY_BLOCK"
        )

    # 11. Approve position
    return plan(
        desired,
        "ALLOWED",
        account.paused
    )


# ==================================================
# 12. Settlement engine
# ==================================================

def settle_interval(plan, exit_price):

    positive(
        exit_price,
        "exit price"
    )

    old = plan.account

    # 13. Futures profit and loss
    gross = (
        plan.contracts
        * MULTIPLIER
        * (exit_price - plan.entry_price)
    )

    cost = (
        abs(plan.contracts)
        * 2
        * COST_PER_SIDE
    )

    net = gross - cost

    equity = old.equity + net

    # 14. Global account peak
    peak = max(
        old.peak,
        equity
    )

    paused = old.paused

    cooldown = old.cooldown

    cycle_peak = old.cycle_peak

    # 15. Automatic recovery
    if plan.resumed:

        paused = False

        cooldown = 0

        cycle_peak = old.equity

    breaker = False

    # 16. Cooldown countdown
    if paused:

        cooldown = max(
            0,
            cooldown - 1
        )

    else:

        cycle_peak = max(
            cycle_peak,
            equity
        )

        # 17. Drawdown circuit breaker
        if (
            plan.recovery
            and equity / cycle_peak - 1
            <= -DRAWDOWN_LIMIT
        ):

            breaker = True

            paused = True

            cooldown = COOLDOWN

    # 18. Updated account
    new = Account(
        equity,
        peak,
        cycle_peak,
        paused,
        cooldown
    )

    # 19. Structured settlement record
    record = {

        "Desired_Contracts":
            plan.desired,

        "Contracts":
            plan.contracts,

        "Entry_Price":
            plan.entry_price,

        "Exit_Price":
            exit_price,

        "Daily_Volatility":
            plan.daily_vol,

        "Risk_Decision":
            plan.reason,

        "Gross_PnL":
            gross,

        "Trading_Cost":
            cost,

        "Net_PnL":
            net,

        "Equity_Start":
            old.equity,

        "Equity":
            equity,

        "Global_Drawdown":
            equity / peak - 1,

        "Cycle_Drawdown":
            equity / cycle_peak - 1,

        "Circuit_Breaker":
            breaker,

        "Auto_Resume":
            plan.resumed,

        "Paused":
            paused,

        "Cooldown_Remaining":
            cooldown

    }

    return new, record


# ==================================================
# 20. Automated numerical tests
# ==================================================

def self_test():

    a = Account()

    # Test 1: Long position
    p = plan_entry(
        a, 1, 25000, 0.01
    )

    new, row = settle_interval(
        p, 25100
    )

    assert row["Gross_PnL"] == 200

    assert row["Trading_Cost"] == 2.5

    assert new.equity == 35197.5

    print(
        "PASS: Long PnL and transaction costs"
    )

    # Test 2: Short position
    p = plan_entry(
        a, -1, 25000, 0.01
    )

    new, _ = settle_interval(
        p, 24900
    )

    assert new.equity == 35197.5

    print("PASS: Short PnL")

    # Test 3: Cash benchmark
    p = plan_entry(
        a, 0, 25000, 0.01
    )

    new, row = settle_interval(
        p, 26000
    )

    assert (
        new.equity == INITIAL_CAPITAL
        and row["Trading_Cost"] == 0
    )

    print("PASS: Cash stays unchanged")

    # Test 4: Risk constraints
    assert plan_entry(
        Account(equity=5000),
        1,
        25000,
        0.01
    ).reason == "EQUITY_BLOCK"

    assert plan_entry(
        a,
        1,
        60000,
        0.01
    ).reason == "LEVERAGE_BLOCK"

    assert plan_entry(
        a,
        1,
        25000,
        0.05
    ).reason == "VOLATILITY_BLOCK"

    print(
        "PASS: Equity, leverage and volatility limits"
    )

    # Test 5: Circuit breaker
    p = plan_entry(
        a,
        1,
        25000,
        0.01,
        recovery=True
    )

    a, row = settle_interval(
        p, 22000
    )

    assert row["Circuit_Breaker"]

    assert a.cooldown == 10

    print(
        "PASS: Drawdown circuit breaker"
    )

    # Test 6: Cooldown and recovery
    for _ in range(10):

        p = plan_entry(
            a,
            1,
            25000,
            0.01,
            recovery=True
        )

        assert p.contracts == 0

        assert p.reason == "COOLDOWN"

        a, _ = settle_interval(
            p, 25000
        )

    assert a.paused

    assert a.cooldown == 0

    # Recovery must still pass risk controls
    assert plan_entry(
        a,
        1,
        25000,
        0.1,
        recovery=True
    ).contracts == 0

    p = plan_entry(
        a,
        1,
        25000,
        0.01,
        recovery=True
    )

    assert p.resumed

    assert p.contracts == 1

    new, row = settle_interval(
        p, 25000
    )

    assert not new.paused

    assert new.peak == INITIAL_CAPITAL

    assert new.cycle_peak == a.equity

    print(
        "PASS: Cooldown and risk-gated recovery"
    )

    print(
        "All synthetic portfolio checks passed."
    )


# ==================================================
# 21. Main entry
# ==================================================

if __name__ == "__main__":

    self_test()
