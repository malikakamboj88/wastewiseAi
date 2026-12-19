
from pathlib import Path
import pandas as pd
import numpy as np

INPUT_FILE = Path(
    "evaluation/inventory/rolling_simulation/"
    "inventory_simulation_details.csv"
)

OUTPUT_DIR = Path("evaluation/inventory/rolling_simulation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)
df["dt"] = pd.to_datetime(df["dt"])

# Compare both policies for each store-product pair.
group_cols = ["policy", "store_id", "product_id"]

risk = (
    df.groupby(group_cols)
    .agg(
        days=("dt", "count"),
        total_demand=("actual_demand", "sum"),
        total_unmet_demand=("unmet_demand", "sum"),
        stockout_days=(
            "unmet_demand",
            lambda x: int((x > 0).sum()),
        ),
        average_forecast=("forecast_demand", "mean"),
        average_actual=("actual_demand", "mean"),
        average_inventory=("ending_inventory", "mean"),
        maximum_daily_demand=("actual_demand", "max"),
        maximum_daily_shortage=("unmet_demand", "max"),
        total_replenishment=("order_quantity", "sum"),
    )
    .reset_index()
)

risk["unmet_demand_rate_pct"] = np.where(
    risk["total_demand"] > 0,
    100 * risk["total_unmet_demand"] / risk["total_demand"],
    0,
)

risk["forecast_to_actual_ratio_pct"] = np.where(
    risk["average_actual"] > 0,
    100 * risk["average_forecast"] / risk["average_actual"],
    np.nan,
)

risk = risk.sort_values(
    ["policy", "total_unmet_demand"],
    ascending=[True, False],
)

risk.to_csv(
    OUTPUT_DIR / "store_product_risk.csv",
    index=False,
)

print("\nTOP 10 RISKY STORE-PRODUCT PAIRS")
for policy in risk["policy"].unique():
    print(f"\n{policy}")
    print(
        risk[risk["policy"] == policy]
        .head(10)[
            [
                "store_id",
                "product_id",
                "total_demand",
                "total_unmet_demand",
                "stockout_days",
                "forecast_to_actual_ratio_pct",
                "maximum_daily_demand",
                "maximum_daily_shortage",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

print("\nSaved:", OUTPUT_DIR / "store_product_risk.csv")
