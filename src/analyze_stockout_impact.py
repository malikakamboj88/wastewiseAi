
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "train.parquet"
OUTPUT_DIR = ROOT / "evaluation" / "stockouts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

print("WasteWise AI: Stockout Impact Analysis")
print("=" * 55)

parquet_file = pq.ParquetFile(DATA_PATH)

columns = [
    "dt",
    "store_id",
    "product_id",
    "sale_amount",
    "stock_hour6_22_cnt",
    "discount",
    "holiday_flag",
    "activity_flag",
]

parts = []

# Stockout-hour bands for the 16 hours from 06:00 to 22:00.
bins = [-1, 0, 4, 8, 12, 15, 16]
labels = [
    "0 hours",
    "1-4 hours",
    "5-8 hours",
    "9-12 hours",
    "13-15 hours",
    "16 hours",
]

row_count = 0

for batch in parquet_file.iter_batches(
    batch_size=100_000,
    columns=columns,
):
    df = batch.to_pandas()
    row_count += len(df)

    df["sale_amount"] = pd.to_numeric(
        df["sale_amount"], errors="coerce"
    )
    df["stock_hour6_22_cnt"] = pd.to_numeric(
        df["stock_hour6_22_cnt"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "store_id",
            "product_id",
            "sale_amount",
            "stock_hour6_22_cnt",
        ]
    )

    df["stockout_hours"] = df[
        "stock_hour6_22_cnt"
    ].clip(lower=0, upper=16)

    df["stockout_band"] = pd.cut(
        df["stockout_hours"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    # Aggregate each store-product combination within each band.
    grouped = df.groupby(
        ["store_id", "product_id", "stockout_band"],
        observed=True,
    ).agg(
        records=("sale_amount", "size"),
        sales_count=("sale_amount", "count"),
        sales_sum=("sale_amount", "sum"),
        discount_sum=("discount", "sum"),
        discount_count=("discount", "count"),
        holiday_records=("holiday_flag", "sum"),
        activity_records=("activity_flag", "sum"),
    )

    parts.append(grouped)

    if row_count % 500_000 < 100_000:
        print(f"Processed {row_count:,} rows...")

# Combine summaries across batches.
combined = (
    pd.concat(parts)
    .groupby(level=[0, 1, 2], observed=True)
    .sum(numeric_only=True)
)

combined["average_normalized_sales"] = (
    combined["sales_sum"]
    / combined["sales_count"].replace(0, np.nan)
)

combined["average_discount"] = (
    combined["discount_sum"]
    / combined["discount_count"].replace(0, np.nan)
)

combined.to_csv(
    OUTPUT_DIR / "store_product_stockout_bands.csv"
)

# Overall descriptive comparison by stockout duration.
band_summary = combined.groupby(
    level=2,
    observed=True,
).agg(
    records=("records", "sum"),
    sales_count=("sales_count", "sum"),
    total_normalized_sales=("sales_sum", "sum"),
    total_discount=("discount_sum", "sum"),
    discount_count=("discount_count", "sum"),
)

band_summary["average_normalized_sales"] = (
    band_summary["total_normalized_sales"]
    / band_summary["sales_count"].replace(0, np.nan)
)

band_summary["average_discount"] = (
    band_summary["total_discount"]
    / band_summary["discount_count"].replace(0, np.nan)
)

band_summary.to_csv(
    OUTPUT_DIR / "stockout_impact_by_band.csv"
)

# Compare the same store-product pairs with and without stockouts.
pair_band = combined.reset_index()

pivot = pair_band.pivot(
    index=["store_id", "product_id"],
    columns="stockout_band",
    values="average_normalized_sales",
)

if "0 hours" in pivot.columns:
    no_stockout = pivot["0 hours"]

    comparison_rows = []

    for band in labels[1:]:
        if band not in pivot.columns:
            continue

        with_stockout = pivot[band]
        comparable = pd.concat(
            [no_stockout, with_stockout],
            axis=1,
            keys=["no_stockout", "with_stockout"],
        ).dropna()

        if comparable.empty:
            continue

        comparison_rows.append({
            "stockout_band": band,
            "comparable_store_product_pairs": len(comparable),
            "mean_sales_without_stockout": comparable[
                "no_stockout"
            ].mean(),
            "mean_sales_with_stockout": comparable[
                "with_stockout"
            ].mean(),
            "mean_sales_difference": (
                comparable["with_stockout"]
                - comparable["no_stockout"]
            ).mean(),
        })

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(
        OUTPUT_DIR / "paired_stockout_comparison.csv",
        index=False,
    )
else:
    comparison = pd.DataFrame()
    print("No zero-stockout band was available for comparison.")

print("\nOVERALL SALES BY STOCKOUT-HOUR BAND")
print(band_summary.round(5).to_string())

if not comparison.empty:
    print("\nSAME STORE-PRODUCT PAIR COMPARISON")
    print(comparison.round(5).to_string(index=False))

# Plot overall mean normalized sales by stockout duration.
plot_data = band_summary["average_normalized_sales"].dropna()

fig, ax = plt.subplots(figsize=(10, 5))
plot_data.plot(kind="bar", ax=ax)
ax.set_title("Observed Normalized Sales by Stockout Duration")
ax.set_xlabel("Stockout hours (06:00–22:00)")
ax.set_ylabel("Average normalized sales")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()

chart_path = OUTPUT_DIR / "stockout_sales_comparison.png"
fig.savefig(chart_path, dpi=150)
plt.close(fig)

print("\nAnalysis complete.")
print(f"Results saved to: {OUTPUT_DIR}")
