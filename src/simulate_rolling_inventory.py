
from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

INPUT_FILE = Path(
    "evaluation/forecasting/rolling_backtest/predictions.csv"
)

OUTPUT_DIR = Path(
    "evaluation/inventory/rolling_simulation"
)

LEAD_TIME_DAYS = 3
REVIEW_PERIOD_DAYS = 7
INITIAL_STOCK_DAYS = 2

SERVICE_Z = 1.645
DEFAULT_ERROR_STD = 0.5

MODELS = {
    "Baseline": "baseline_prediction",
    "LightGBM": "lightgbm_prediction",
}


# ==================================================
# 2. LOAD AND VALIDATE DATA
# ==================================================

def load_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}\n"
            "Run src/rolling_backtest.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "dt",
        "store_id",
        "product_id",
        "sale_amount",
        "baseline_prediction",
        "lightgbm_prediction",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    df["dt"] = pd.to_datetime(df["dt"])

    numeric_columns = [
        "sale_amount",
        "baseline_prediction",
        "lightgbm_prediction",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

        if not np.isfinite(df[column]).all():
            raise ValueError(
                f"Non-finite values found in {column}"
            )

    df["sale_amount"] = df["sale_amount"].clip(lower=0)

    for column in MODELS.values():
        df[column] = df[column].clip(lower=0)

    df = df.sort_values(
        ["store_id", "product_id", "dt"]
    ).reset_index(drop=True)

    keys = ["store_id", "product_id", "dt"]

    if df.duplicated(keys).any():
        raise ValueError(
            "Duplicate store-product-date records found."
        )

    # Verify each pair has consecutive daily observations.
    date_gaps = (
        df.groupby(["store_id", "product_id"])["dt"]
        .diff()
        .dropna()
    )

    if not date_gaps.eq(pd.Timedelta(days=1)).all():
        raise ValueError(
            "Some store-product pairs have missing dates. "
            "Handle missing dates before simulating inventory."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loaded rows:", len(df))
    print(
        "Date range:",
        df["dt"].min().date(),
        "to",
        df["dt"].max().date(),
    )
    print(
        "Store-product pairs:",
        df.groupby(["store_id", "product_id"]).ngroups,
    )

    return df


# ==================================================
# 3. INVENTORY SIMULATION
# ==================================================

def simulate_policy(data, prediction_column, policy_name):
    """
    Simulate a periodic-review inventory policy.

    Assumptions:
    - Initial stock is estimated, not observed.
    - Demand is evaluated daily.
    - Orders are reviewed every REVIEW_PERIOD_DAYS.
    - Orders arrive after LEAD_TIME_DAYS.
    - Unmet demand is treated as lost sales.
    - Demand values are normalized dataset values.
    """

    results = []

    pair_columns = ["store_id", "product_id"]

    for (store_id, product_id), group in data.groupby(
        pair_columns, sort=False
    ):
        group = group.sort_values("dt").reset_index(drop=True)

        actual = group["sale_amount"].to_numpy(dtype=float)
        forecast = group[prediction_column].to_numpy(dtype=float)
        dates = group["dt"].to_numpy()

        n = len(group)

        if n == 0:
            continue

        # ------------------------------------------
        # Initialize inventory
        # ------------------------------------------

        initial_stock = INITIAL_STOCK_DAYS * forecast[0]

        on_hand = 0.0

        arrivals = np.zeros(
            n + LEAD_TIME_DAYS + 2,
            dtype=float,
        )

        # Initial stock arrives on the first simulated day.
        arrivals[0] = max(0.0, initial_stock)

        outstanding_orders = 0.0
        prior_errors = []

        # ------------------------------------------
        # Simulate each day
        # ------------------------------------------

        for i in range(n):

            # Receive scheduled replenishment.
            arriving = arrivals[i]
            on_hand += arriving

            outstanding_orders = max(
                0.0,
                outstanding_orders - arriving,
            )

            stock_before_demand = on_hand

            # Calculate fulfilled and unmet demand.
            fulfilled = min(actual[i], on_hand)

            unmet = max(
                0.0,
                actual[i] - on_hand,
            )

            on_hand = max(
                0.0,
                on_hand - actual[i],
            )

            # --------------------------------------
            # Estimate forecast uncertainty
            # --------------------------------------

            if len(prior_errors) >= 3:
                error_std = float(
                    np.std(prior_errors, ddof=1)
                )
            else:
                error_std = DEFAULT_ERROR_STD

            error_std = max(0.0, error_std)

            horizon = (
                LEAD_TIME_DAYS + REVIEW_PERIOD_DAYS
            )

            safety_stock = (
                SERVICE_Z
                * error_std
                * np.sqrt(horizon)
            )

            daily_forecast = max(
                0.0,
                forecast[i],
            )

            # Simplified order-up-to target.
            target_stock = (
                daily_forecast * horizon
                + safety_stock
            )

            # --------------------------------------
            # Place orders on review days only
            # --------------------------------------

            order_qty = 0.0

            if i % REVIEW_PERIOD_DAYS == 0:

                inventory_position = (
                    on_hand + outstanding_orders
                )

                order_qty = max(
                    0.0,
                    target_stock - inventory_position,
                )

                if order_qty > 0:

                    arrival_index = (
                        i + LEAD_TIME_DAYS
                    )

                    arrivals[arrival_index] += order_qty

                    outstanding_orders += order_qty

            # --------------------------------------
            # Save daily results
            # --------------------------------------

            results.append({
                "policy": policy_name,
                "dt": pd.Timestamp(dates[i]),
                "store_id": store_id,
                "product_id": product_id,
                "actual_demand": actual[i],
                "forecast_demand": daily_forecast,
                "starting_stock_assumption": initial_stock,
                "stock_before_demand": stock_before_demand,
                "fulfilled_demand": fulfilled,
                "unmet_demand": unmet,
                "ending_inventory": on_hand,
                "order_quantity": order_qty,
                "safety_stock": safety_stock,
                "target_stock": target_stock,
            })

            # Use today's error only for future decisions.
            prior_errors.append(
                actual[i] - forecast[i]
            )

    return pd.DataFrame(results)


# ==================================================
# 4. SUMMARIZE POLICY PERFORMANCE
# ==================================================

def summarize_policy(group):
    total_demand = group["actual_demand"].sum()
    total_unmet = group["unmet_demand"].sum()

    stockout_days = int(
        (group["unmet_demand"] > 0).sum()
    )

    return pd.Series({
        "store_product_pairs": group[
            ["store_id", "product_id"]
        ].drop_duplicates().shape[0],

        "store_product_days": len(group),

        "total_demand": total_demand,

        "total_unmet_demand": total_unmet,

        "unmet_demand_rate_pct": (
            100 * total_unmet / total_demand
            if total_demand > 0 else 0
        ),

        "demand_fill_rate_pct": (
            100 * (total_demand - total_unmet)
            / total_demand
            if total_demand > 0 else 0
        ),

        "stockout_days": stockout_days,

        "stockout_day_rate_pct": (
            100 * stockout_days / len(group)
            if len(group) > 0 else 0
        ),

        "total_replenishment": group[
            "order_quantity"
        ].sum(),

        "average_ending_inventory": group[
            "ending_inventory"
        ].mean(),
    })


# ==================================================
# 5. COMPARE THE TWO POLICIES
# ==================================================

def compare_policies(summary):
    metrics = summary.set_index("policy")

    baseline = metrics.loc["Baseline"]
    model = metrics.loc["LightGBM"]

    def percentage_change(old, new):
        if old == 0:
            return np.nan

        return 100 * (new - old) / old

    return pd.DataFrame([{
        "unmet_demand_reduction_pct": (
            percentage_change(
                baseline["total_unmet_demand"],
                model["total_unmet_demand"],
            ) * -1
        ),

        "stockout_day_reduction_pct": (
            percentage_change(
                baseline["stockout_days"],
                model["stockout_days"],
            ) * -1
        ),

        "replenishment_change_pct": percentage_change(
            baseline["total_replenishment"],
            model["total_replenishment"],
        ),

        "average_inventory_change_pct": percentage_change(
            baseline["average_ending_inventory"],
            model["average_ending_inventory"],
        ),
    }])


# ==================================================
# 6. MAIN EXECUTION
# ==================================================

def main():
    df = load_data()

    baseline_results = simulate_policy(
        df,
        MODELS["Baseline"],
        "Baseline",
    )

    lightgbm_results = simulate_policy(
        df,
        MODELS["LightGBM"],
        "LightGBM",
    )

    details = pd.concat(
        [baseline_results, lightgbm_results],
        ignore_index=True,
    )

    summary = (
        details.groupby("policy")
        .apply(summarize_policy, include_groups=False)
        .reset_index()
    )

    comparison = compare_policies(summary)

    # ----------------------------------------------
    # Save results
    # ----------------------------------------------

    details.to_csv(
        OUTPUT_DIR / "inventory_simulation_details.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "inventory_policy_summary.csv",
        index=False,
    )

    comparison.to_csv(
        OUTPUT_DIR / "inventory_policy_comparison.csv",
        index=False,
    )

    # ----------------------------------------------
    # Display results
    # ----------------------------------------------

    print("\nINVENTORY POLICY SUMMARY")
    print(summary.round(4).to_string(index=False))

    print("\nCOMPARISON: LIGHTGBM VS BASELINE")
    print(comparison.round(2).to_string(index=False))

    print("\nFiles saved in:", OUTPUT_DIR)
    print("- inventory_simulation_details.csv")
    print("- inventory_policy_summary.csv")
    print("- inventory_policy_comparison.csv")


if __name__ == "__main__":
    main()
