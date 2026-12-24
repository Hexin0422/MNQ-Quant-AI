
import pandas as pd
import numpy as np

from forward_features import (
    ROOT,
    load_inputs,
    build_forward_features
)


# 1. Generate an as-of-date prediction
def predict_as_of(market, macro, as_of):

    date = pd.Timestamp(as_of).normalize()

    dataset = build_forward_features(
        market,
        macro,
        date
    )

    if date not in dataset.index:

        raise ValueError(
            "Latest features are incomplete."
        )

    # 2. Select observations with completed targets
    completed = dataset.dropna(
        subset=[
            "Target",
            "Entry_Date",
            "Exit_Date"
        ]
    ).copy()

    # Preserve historical model eligibility rules
    completed["Vol_Threshold"] = (
        completed["Volatility_20D"]
        .shift(1)
        .rolling(
            252,
            min_periods=126
        )
        .median()
    )

    # 3. Strict chronological training restriction
    history = completed.loc[
        (completed.index < date) &
        (completed["Exit_Date"] < date)
    ].dropna(
        subset=["Vol_Threshold"]
    )

    if len(history) < 2:

        raise ValueError(
            "Insufficient completed training observations."
        )

    assert history["Exit_Date"].max() < date

    # 4. Construct regression design matrix
    y = history["Target"].to_numpy(
        dtype=float
    )

    X = np.column_stack([
        np.ones(len(history)),
        history["Return_1D"].to_numpy(
            dtype=float
        )
    ])

    # 5. Fit expanding-window regression
    beta, _, rank, _ = np.linalg.lstsq(
        X,
        y,
        rcond=None
    )

    # 6. Expanding mean benchmark
    mean_prediction = float(y.mean())

    current_return = float(
        dataset.loc[date, "Return_1D"]
    )

    # 7. Expanding Single prediction
    if rank < 2:

        single_prediction = mean_prediction

        intercept = float("nan")
        slope = float("nan")

    else:

        intercept, slope = map(float, beta)

        single_prediction = float(
            intercept
            + slope * current_return
        )

    # 8. Desired position before risk control
    desired_direction = int(
        np.sign(single_prediction)
    )

    # 9. Structured prediction result
    return {

        "Date":
            date.date().isoformat(),

        "Expanding_Mean":
            mean_prediction,

        "Expanding_Single":
            single_prediction,

        "Expanding_Intercept":
            intercept,

        "Expanding_Beta":
            slope,

        "Training_Observations":
            len(history),

        "Latest_Training_Exit":
            history["Exit_Date"]
            .max()
            .date()
            .isoformat(),

        "Return_1D":
            current_return,

        "Desired_Direction":
            desired_direction

    }


# 10. Verify consistency with historical model
def verify_historical_consistency(market, macro):

    reference = pd.read_csv(
        ROOT / "reports/walk_forward_predictions.csv",
        parse_dates=["Date"],
        index_col="Date"
    ).sort_index()

    indices = sorted(set([
        0,
        len(reference) // 2,
        len(reference) - 1
    ]))

    print("\n===== HISTORICAL MODEL VERIFICATION =====")

    for i in indices:

        date = reference.index[i]

        result = predict_as_of(
            market,
            macro,
            date
        )

        expected = reference.loc[date]

        for field in [
            "Expanding_Mean",
            "Expanding_Single",
            "Expanding_Beta"
        ]:

            actual = result[field]

            original = float(expected[field])

            if not np.isclose(
                actual,
                original,
                atol=1e-10,
                rtol=1e-8,
                equal_nan=True
            ):

                raise AssertionError(
                    f"{date.date()} {field}: "
                    f"expected={original}, "
                    f"actual={actual}"
                )

        assert (
            result["Training_Observations"]
            == int(
                expected["Training_Observations"]
            )
        )

        print(
            f"{date.date()} | "
            "Historical consistency: PASS"
        )

    print("\nAll selected historical checks passed.")


# 11. Prediction preview
def preview_latest_signal(market, macro):

    latest_date = market.index.max()

    result = predict_as_of(
        market,
        macro,
        latest_date
    )

    direction = {
        1: "LONG",
        0: "FLAT",
        -1: "SHORT"
    }

    print("\n===== LATEST PREDICTION PREVIEW =====")

    print("Feature date:", result["Date"])

    print(
        "Training observations:",
        result["Training_Observations"]
    )

    print(
        "Latest completed training exit:",
        result["Latest_Training_Exit"]
    )

    print(
        "Return_1D:",
        f"{result['Return_1D']:.6%}"
    )

    print(
        "Expanding mean prediction:",
        f"{result['Expanding_Mean']:.6%}"
    )

    print(
        "Expanding Single prediction:",
        f"{result['Expanding_Single']:.6%}"
    )

    print(
        "Regression intercept:",
        f"{result['Expanding_Intercept']:.8f}"
    )

    print(
        "Regression coefficient:",
        f"{result['Expanding_Beta']:.8f}"
    )

    print(
        "Desired direction:",
        direction[
            result["Desired_Direction"]
        ]
    )

    print(
        "\nPREVIEW ONLY: "
        "Not a registered forward prediction."
    )

    print(
        "No simulated or live orders submitted."
    )

    return result


# 12. Main entry
if __name__ == "__main__":

    market, macro = load_inputs()

    verify_historical_consistency(
        market,
        macro
    )

    preview_latest_signal(
        market,
        macro
    )

    print("\nForward signal engine completed.")
