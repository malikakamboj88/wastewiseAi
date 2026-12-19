
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "evaluation" / "forecasting" / "predictions.csv"
OUT = ROOT / "evaluation" / "inventory"
OUT.mkdir(parents=True, exist_ok=True)

# Illustrative simulation assumptions, not observed inventory facts.
INITIAL_STOCK_DAYS = 3
BASELINE_TARGET_DAYS = 5
OPTIMIZED_LEAD_TIME_DAYS = 2
OPTIMIZED_SAFETY_DAYS = 2


def simulate_policy(data, policy):
    """Simulate daily demand, replenishment and end-of-day inventory."""
    inventory = None
    total_demand = 0.0
    total_fulfilled = 0.0
    total_unmet = 0.0
    total_replenished = 0.0
    inventory_sum = 0.0
    stockout_days = 0
    records = []

    data = data.sort_values("dt").reset_index(drop=True)

    for _, row in data.iterrows():
        forecast = max(float(row["lightgbm_prediction"]), 0.0)
        demand = max(float(row["actual_normalized_sales"]), 0.0)

        if inventory is None:
            inventory = forecast * INITIAL_STOCK_DAYS

        # Replenish at the start of the day if below the reorder point.
        if policy == "baseline":
            reorder_point = forecast * 2
            target_stock = forecast * BASELINE_TARGET_DAYS
        else:
            # Approximate uncertainty from historical prediction errors.
            error_std = max(float(row["error_std"]), 0.0)
            safety_stock = 1.645 * error_std * np.sqrt(
                OPTIMIZED_LEAD_TIME_DAYS
            )
            reorder_point = forecast * OPTIMIZED_LEAD_TIME_DAYS + safety_stock
            target_stock = (
                forecast * (OPTIMIZED_LEAD_TIME_DAYS + OPTIMIZED_SAFETY_DAYS)
                + safety_stock
            )

        replenishment = 0.0
        if inventory <= reorder_point:
            replenishment = max(target_stock - inventory, 0.0)
            inventory += replenishment

        # Demand fulfillment, capped at available inventory.
        fulfilled = min(inventory, demand)
        unmet = max(demand - fulfilled, 0.0)
        inventory -= fulfilled

        total_demand += demand
        total_fulfilled += fulfilled
        total_unmet += unmet
        total_replenished += replenishment
        inventory_sum += inventory
        stockout_days += int(unmet > 0)

        records.append({
            "dt": row["dt"],
            "store_id": row["store_id"],
            "product_id": row["product_id"],
            "policy": policy,
            "actual_normalized_demand": demand,
            "predicted_normalized_demand": forecast,
            "replenishment": replenishment,
            "ending_inventory": inventory,
            "fulfilled_demand": fulfilled,
            "unmet_demand": unmet,
        })

    n = len(data)
    return records, {
        "policy": policy,
        "store_product_days": n,
        "total_demand": total_demand,
        "total_fulfilled_demand": total_fulfilled,
        "total_unmet_demand": total_unmet,
        "unmet_demand_rate_pct": (
            100 * total_unmet / total_demand if total_demand else 0
        ),
        "stockout_days": stockout_days,
        "stockout_day_rate_pct": 100 * stockout_days / n if n else 0,
        "total_replenishment": total_replenished,
        "average_ending_inventory": inventory_sum / n if n else 0,
    }


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT}")

    df = pd.read_csv(INPUT, parse_dates=["dt"])
    required = {
        "dt", "store_id", "product_id",
        "actual_normalized_sales", "lightgbm_prediction"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    for col in ["actual_normalized_sales", "lightgbm_prediction"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(
        subset=["dt", "store_id", "product_id",
                "actual_normalized_sales", "lightgbm_prediction"]
    ).copy()

    # Calculate residual uncertainty from the complete evaluation file.
    df["residual"] = df["actual_normalized_sales"] - df["lightgbm_prediction"]
    global_error_std = df["residual"].std()
    if pd.isna(global_error_std):
        global_error_std = 0.0

    # Per-row proxy for uncertainty: store-product residual standard deviation.
    errors = (
        df.groupby(["store_id", "product_id"])["residual"]
        .std()
        .rename("error_std")
        .reset_index()
    )
    df = df.merge(errors, on=["store_id", "product_id"], how="left")
    df["error_std"] = df["error_std"].fillna(global_error_std)

    all_records = []
    summaries = []

    for (store_id, product_id), group in df.groupby(["store_id", "product_id"]):
        for policy in ["baseline", "optimized"]:
            records, summary = simulate_policy(group, policy)
            all_records.extend(records)
            summaries.append(summary)

    details = pd.DataFrame(all_records)
    details.to_csv(OUT / "inventory_simulation_details.csv", index=False)

    summary_df = pd.DataFrame(summaries)
    # Aggregate all pairs by policy.
    metrics = []
    for policy, group in summary_df.groupby("policy"):
        demand = group["total_demand"].sum()
        unmet = group["total_unmet_demand"].sum()
        days = group["store_product_days"].sum()
        metrics.append({
            "policy": policy,
            "store_product_pairs": len(group),
            "store_product_days": days,
            "total_demand": demand,
            "total_unmet_demand": unmet,
            "unmet_demand_rate_pct": 100 * unmet / demand if demand else 0,
            "stockout_days": group["stockout_days"].sum(),
            "stockout_day_rate_pct": (
                100 * group["stockout_days"].sum() / days if days else 0
            ),
            "total_replenishment": group["total_replenishment"].sum(),
            "average_ending_inventory": (
                group["average_ending_inventory"].mean()
            ),
        })

    result = pd.DataFrame(metrics)
    result.to_csv(OUT / "inventory_simulation_summary.csv", index=False)

    print("\nWASTEWISE AI - INVENTORY SIMULATION")
    print("=" * 50)
    print("Evaluation period:", df["dt"].min().date(), "to", df["dt"].max().date())
    print("Rows:", f"{len(df):,}")
    print("Store-product pairs:", df.groupby(["store_id", "product_id"]).ngroups)
    print("\nPolicy comparison:")
    print(result.round(3).to_string(index=False))
    print("\nFiles saved:")
    print(OUT / "inventory_simulation_details.csv")
    print(OUT / "inventory_simulation_summary.csv")
    print("\nNote: this is a simplified illustrative simulation.")
    print("It assumes immediate replenishment and normalized sales units.")
    print("It does not model actual supplier delivery delays or real stock levels.")


if __name__ == "__main__":
    main()
