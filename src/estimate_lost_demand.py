
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "train.parquet"
OUTPUT_DIR = ROOT / "evaluation" / "stockouts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_FRACTION = 0.10
BATCH_SIZE = 100_000
SEED = 42

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

parquet_file = pq.ParquetFile(DATA_PATH)
columns = [
    "dt",
    "store_id",
    "product_id",
    "sale_amount",
    "stock_hour6_22_cnt",
]

# ---------------------------------------------------------
# 1. Find a chronological train/test boundary
# ---------------------------------------------------------

print("Step 1/3: Finding the date range...")

unique_dates = set()

for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["dt"],
):
    dates = pd.to_datetime(
        batch.column("dt").to_pandas(),
        errors="coerce",
    ).dropna()

    unique_dates.update(dates.dt.normalize().unique())

dates = sorted(pd.Timestamp(d) for d in unique_dates)

if len(dates) < 5:
    raise ValueError("Not enough distinct dates for evaluation.")

split_index = int(len(dates) * 0.80)
split_index = min(max(split_index, 1), len(dates) - 1)
split_date = dates[split_index]

print(f"First date: {dates[0].date()}")
print(f"Last date: {dates[-1].date()}")
print(f"Test period starts: {split_date.date()}")

# ---------------------------------------------------------
# 2. Build reference averages using TRAINING dates only
# ---------------------------------------------------------

print("\nStep 2/3: Building historical no-stockout references...")

weekday_parts = []
pair_parts = []

for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=columns,
):
    df = batch.to_pandas()

    df["dt"] = pd.to_datetime(
        df["dt"], errors="coerce"
    ).dt.normalize()

    df["sale_amount"] = pd.to_numeric(
        df["sale_amount"], errors="coerce"
    )

    df["stock_hour6_22_cnt"] = pd.to_numeric(
        df["stock_hour6_22_cnt"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "dt",
            "store_id",
            "product_id",
            "sale_amount",
            "stock_hour6_22_cnt",
        ]
    )

    # Only earlier dates are used to build references.
    df = df[
        (df["dt"] < split_date)
        & (df["stock_hour6_22_cnt"] == 0)
    ].copy()

    if df.empty:
        continue

    df["day_of_week"] = df["dt"].dt.dayofweek

    # Store-product-weekday reference.
    weekday_stats = df.groupby(
        ["store_id", "product_id", "day_of_week"],
        as_index=False,
    ).agg(
        sales_sum=("sale_amount", "sum"),
        sales_count=("sale_amount", "count"),
    )

    weekday_parts.append(weekday_stats)

    # Fallback when a weekday reference is unavailable.
    pair_stats = df.groupby(
        ["store_id", "product_id"],
        as_index=False,
    ).agg(
        sales_sum=("sale_amount", "sum"),
        sales_count=("sale_amount", "count"),
    )

    pair_parts.append(pair_stats)

weekday_reference = (
    pd.concat(weekday_parts)
    .groupby(
        ["store_id", "product_id", "day_of_week"],
        as_index=False,
    )[["sales_sum", "sales_count"]]
    .sum()
)

weekday_reference["reference_sales"] = (
    weekday_reference["sales_sum"]
    / weekday_reference["sales_count"]
)

pair_reference = (
    pd.concat(pair_parts)
    .groupby(
        ["store_id", "product_id"],
        as_index=False,
    )[["sales_sum", "sales_count"]]
    .sum()
)

pair_reference["fallback_sales"] = (
    pair_reference["sales_sum"]
    / pair_reference["sales_count"]
)

weekday_reference = weekday_reference[
    ["store_id", "product_id", "day_of_week", "reference_sales"]
]

pair_reference = pair_reference[
    ["store_id", "product_id", "fallback_sales"]
]

# ---------------------------------------------------------
# 3. Estimate possible lost demand in a test-period sample
# ---------------------------------------------------------

print("\nStep 3/3: Estimating stockout-affected demand...")

test_parts = []

for batch_number, batch in enumerate(
    parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns,
    )
):
    df = batch.to_pandas()

    df["dt"] = pd.to_datetime(
        df["dt"], errors="coerce"
    ).dt.normalize()

    df["sale_amount"] = pd.to_numeric(
        df["sale_amount"], errors="coerce"
    )

    df["stock_hour6_22_cnt"] = pd.to_numeric(
        df["stock_hour6_22_cnt"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "dt",
            "store_id",
            "product_id",
            "sale_amount",
            "stock_hour6_22_cnt",
        ]
    )

    # Evaluate only dates that were held out from reference building.
    df = df[df["dt"] >= split_date].copy()

    if df.empty:
        continue

    # Reproducible sample, retaining representation across batches.
    df = df.sample(
        frac=SAMPLE_FRACTION,
        random_state=SEED + batch_number,
    )

    # Keep stockout-affected records for this analysis.
    df = df[df["stock_hour6_22_cnt"] > 0].copy()

    if df.empty:
        continue

    df["day_of_week"] = df["dt"].dt.dayofweek

    df = df.merge(
        weekday_reference,
        on=["store_id", "product_id", "day_of_week"],
        how="left",
        validate="many_to_one",
    )

    df = df.merge(
        pair_reference,
        on=["store_id", "product_id"],
        how="left",
        validate="many_to_one",
    )

    # Prefer the same weekday; otherwise use the pair average.
    df["reference_method"] = np.where(
        df["reference_sales"].notna(),
        "store-product-weekday",
        "store-product fallback",
    )

    df["estimated_reference_sales"] = (
        df["reference_sales"].fillna(df["fallback_sales"])
    )

    # No reference means we cannot responsibly estimate this record.
    df = df.dropna(subset=["estimated_reference_sales"])

    # Descriptive counterfactual gap, not confirmed lost demand.
    df["estimated_sales_gap"] = (
        df["estimated_reference_sales"] - df["sale_amount"]
    ).clip(lower=0)

    df["stockout_band"] = pd.cut(
        df["stock_hour6_22_cnt"],
        bins=[0, 4, 8, 12, 15, 16],
        labels=["1-4 hours", "5-8 hours", "9-12 hours",
                "13-15 hours", "16 hours"],
        include_lowest=True,
    )

    test_parts.append(
        df[
            [
                "dt",
                "store_id",
                "product_id",
                "sale_amount",
                "stock_hour6_22_cnt",
                "stockout_band",
                "estimated_reference_sales",
                "estimated_sales_gap",
                "reference_method",
            ]
        ]
    )

if not test_parts:
    raise ValueError(
        "No eligible test records with a historical reference were found."
    )

results = pd.concat(test_parts, ignore_index=True)

results.to_csv(
    OUTPUT_DIR / "estimated_lost_demand_sample.csv",
    index=False,
)

summary = results.groupby(
    "stockout_band",
    observed=True,
).agg(
    records=("sale_amount", "size"),
    average_observed_sales=("sale_amount", "mean"),
    average_reference_sales=("estimated_reference_sales", "mean"),
    average_estimated_gap=("estimated_sales_gap", "mean"),
    total_estimated_gap=("estimated_sales_gap", "sum"),
)

summary.to_csv(
    OUTPUT_DIR / "estimated_lost_demand_summary.csv"
)

print("\nESTIMATED DEMAND GAP BY STOCKOUT DURATION")
print(summary.round(5).to_string())

print(f"\nEligible test records: {len(results):,}")
print(
    "Same-weekday references: "
    f"{(results['reference_method'] == 'store-product-weekday').mean() * 100:.2f}%"
)
print(f"Results saved to: {OUTPUT_DIR}")
