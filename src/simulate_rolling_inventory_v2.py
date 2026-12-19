
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_FILE = Path(
    "evaluation/forecasting/rolling_backtest/predictions.csv"
)

OUTPUT_DIR = Path(
    "evaluation/inventory/rolling_simulation_v2"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Simulation assumptions, not measured real-world values.
LEAD_TIME_DAYS = 3
REVIEW_PERIOD_DAYS = 7
INITIAL_STOCK_DAYS = 2
SERVICE_Z = 1.645
DEFAULT_ERROR_STD = 0.5

FORECAST_COLUMNS = {
    "Baseline": "baseline_prediction",
    "LightGBM": "lightgbm_prediction",
}


def simulate_pair(group, model_name, forecast_column):
    group = group.sort_values("dt").reset_index(drop=True)

    dates = group["dt"].tolist()
    actual = group["sale_amount"].clip(lower=0).to_numpy()
    forecast = group[forecast_column].clip(lower=0).to_numpy()

    n = len(group)

    if n == 0:
        return []

    # Each pair must have one continuous daily test series.
    if n > 1:
        gaps = pd.Series(dates).diff().dropna()
        if not gaps.eq(pd.Timedelta(days=1)).all():
            raise ValueError(
                "Non-contiguous dates found for "
                f"store={group['store_id'].iloc[0]}, "
                f"product={group['product_id'].iloc[0]}"
            )

    store_id = group["store_id"].iloc[0]
    product_id = group["product_id"].iloc[0]

    initial_stock = INITIAL_STOCK_DAYS * forecast[0]

    on_hand = initial_stock

    # Map arrival day -> order quantity.
    # Orders arriving after the test window remain in the pipeline.
    arrivals = {}
    historical_errors = []
    daily_results = []

    for i in range(n):
        # Receive all orders scheduled for today.
        replenishment_received = arrivals.pop(i, 0.0)
        on_hand += replenishment_received

        # Fulfil today's demand from available stock.
        demand = actual[i]
        served = min(on_hand, demand)
        shortage = max(demand - on_hand, 0.0)
        on_hand = max(on_hand - demand, 0.0)

        # Today's error is known only after actual demand occurs.
        historical_errors.append(actual[i] - forecast[i])

        order_quantity = 0.0
        target_stock = np.nan
        safety_stock = np.nan
        expected_future_demand = np.nan
        inventory_position = np.nan

        # Review inventory at the start of each review cycle,
        # after today's demand has been observed.
        if i % REVIEW_PERIOD_DAYS == 0:
            past_errors = np.asarray(
                historical_errors[:-1], dtype=float
            )

            if len(past_errors) >= 3:
                error_std = float(np.std(past_errors, ddof=1))
            else:
                error_std = DEFAULT_ERROR_STD

            if not np.isfinite(error_std):
                error_std = DEFAULT_ERROR_STD

            # Forecast demand over the remaining lead time plus
            # review period. At the end of the test window,
            # use only dates that have available predictions.
            horizon_end = min(
                i + LEAD_TIME_DAYS + REVIEW_PERIOD_DAYS + 1,
                n,
            )

            future_forecasts = forecast[i + 1:horizon_end]
            horizon_days = len(future_forecasts)

            expected_future_demand = float(
                future_forecasts.sum()
            )

            safety_stock = (
                SERVICE_Z * error_std * np.sqrt(horizon_days)
            )

            target_stock = (
                expected_future_demand + safety_stock
            )

            # Inventory position includes on-hand stock and
            # all orders still scheduled to arrive.
            outstanding_quantity = sum(arrivals.values())

            inventory_position = (
                on_hand + outstanding_quantity
            )

            order_quantity = max(
                target_stock - inventory_position,
                0.0,
            )

            if order_quantity > 0:
                arrival_day = i + LEAD_TIME_DAYS

                # Schedule every order, including orders arriving
                # beyond the final test date.
                arrivals[arrival_day] = (
                    arrivals.get(arrival_day, 0.0)
                    + order_quantity
                )

        outstanding_orders = sum(arrivals.values())

        daily_results.append({
            "dt": dates[i],
            "store_id": store_id,
            "product_id": product_id,
            "model": model_name,
            "actual_demand": demand,
            "forecast_demand": forecast[i],
            "initial_stock": initial_stock if i == 0 else 0.0,
            "replenishment_received": replenishment_received,
            "ending_inventory": on_hand,
            "served_demand": served,
            "unmet_demand": shortage,
            "stockout_day": int(shortage > 0),
            "order_quantity": order_quantity,
            "target_stock": target_stock,
            "expected_future_demand": expected_future_demand,
            "safety_stock": safety_stock,
            "inventory_position_at_review": inventory_position,
            "outstanding_orders_end_of_day": outstanding_orders,
        })

    # Orders scheduled beyond the final simulated day are not
    # counted as received. Record their total separately.
    final_outstanding_orders = sum(arrivals.values())

    if daily_results:
        daily_results[-1]["final_outstanding_orders"] = (
            final_outstanding_orders
        )

    return daily_results


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)
    df["dt"] = pd.to_datetime(df["dt"])

    required = {
        "dt",
        "store_id",
        "product_id",
        "sale_amount",
        *FORECAST_COLUMNS.values(),
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df[list(required)].isna().any().any():
        raise ValueError(
            "Required input columns contain missing values."
        )

    results = []

    for _, group in df.groupby(
        ["store_id", "product_id"],
        sort=False,
    ):
        for model_name, forecast_column in FORECAST_COLUMNS.items():
            results.extend(
                simulate_pair(
                    group,
                    model_name,
                    forecast_column,
                )
            )

    details = pd.DataFrame(results)

    details.to_csv(
        OUTPUT_DIR / "inventory_simulation_details.csv",
        index=False,
    )

    # One summary row per policy.
    summary = (
        details.groupby("model")
        .agg(
            store_product_days=("actual_demand", "size"),
            total_demand=("actual_demand", "sum"),
            total_unmet_demand=("unmet_demand", "sum"),
            stockout_days=("stockout_day", "sum"),
            total_orders_placed=("order_quantity", "sum"),
            total_replenishment_received=(
                "replenishment_received", "sum"
            ),
            average_ending_inventory=("ending_inventory", "mean"),
            final_outstanding_orders=(
                "final_outstanding_orders", "sum"
            ),
        )
        .reset_index()
    )

    pair_counts = (
        details[["model", "store_id", "product_id"]]
        .drop_duplicates()
        .groupby("model")
        .size()
        .to_dict()
    )

    summary["store_product_pairs"] = (
        summary["model"].map(pair_counts)
    )

    summary["unmet_demand_rate_pct"] = np.where(
        summary["total_demand"] > 0,
        100 * summary["total_unmet_demand"]
        / summary["total_demand"],
        0.0,
    )

    summary["stockout_day_rate_pct"] = (
        100 * summary["stockout_days"]
        / summary["store_product_days"]
    )

    summary.to_csv(
        OUTPUT_DIR / "inventory_policy_comparison.csv",
        index=False,
    )

    print("\nINVENTORY POLICY COMPARISON")
    print(summary.round(4).to_string(index=False))

    print("\nSaved outputs:")
    print(OUTPUT_DIR / "inventory_simulation_details.csv")
    print(OUTPUT_DIR / "inventory_policy_comparison.csv")


if __name__ == "__main__":
    main()
