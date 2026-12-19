
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "train.parquet"
OUTPUT_DIR = ROOT / "evaluation" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Please ensure train.parquet is inside the data folder."
    )

print("Starting WasteWise AI data analysis...")

parquet_file = pq.ParquetFile(DATA_PATH)

# Exclude large hourly-list columns for initial EDA.
columns = [
    "city_id",
    "store_id",
    "product_id",
    "dt",
    "sale_amount",
    "stock_hour6_22_cnt",
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
]

# ============================================================
# 2. INITIALIZE ACCUMULATORS
# ============================================================

daily_parts = []
discount_parts = []

missing_counts = {column: 0 for column in columns}
row_count = 0
product_store_pairs = set()

# ============================================================
# 3. PROCESS DATA IN BATCHES
# ============================================================

for batch in parquet_file.iter_batches(
    batch_size=100_000,
    columns=columns,
):
    df = batch.to_pandas()
    row_count += len(df)

    # Count missing values in original columns.
    for column in columns:
        missing_counts[column] += int(df[column].isna().sum())

    # Count unique store-product combinations.
    product_store_pairs.update(
        zip(df["store_id"], df["product_id"])
    )

    # Convert dates safely.
    df["dt"] = pd.to_datetime(
        df["dt"],
        errors="coerce",
    ).dt.normalize()

    # Identify records where the stockout indicator is positive.
    # Verify the dataset documentation before interpreting this
    # as a specific number of stockout hours.
    df["stockout_day"] = (
        df["stock_hour6_22_cnt"].fillna(0) > 0
    )

    # --------------------------------------------------------
    # 3A. DAILY AGGREGATES
    # --------------------------------------------------------

    daily = df.groupby(
        "dt",
        dropna=False,
    ).agg(
        total_normalized_sales=("sale_amount", "sum"),
        sales_sum=("sale_amount", "sum"),
        sales_count=("sale_amount", "count"),
        discount_sum=("discount", "sum"),
        discount_records=("discount", "count"),
        records=("sale_amount", "size"),
        stockout_records=("stockout_day", "sum"),
    )

    daily_parts.append(daily)

    # --------------------------------------------------------
    # 3B. DISCOUNT BUCKETS
    # --------------------------------------------------------

    df["discount_band"] = pd.cut(
        df["discount"],
        bins=[
            -float("inf"),
            0.5,
            0.7,
            0.9,
            1.0,
            float("inf"),
        ],
        labels=[
            "Below 0.5",
            "0.5-0.7",
            "0.7-0.9",
            "0.9-1.0",
            "Above 1.0",
        ],
        include_lowest=True,
    )

    discount_summary = df.groupby(
        "discount_band",
        observed=False,
    ).agg(
        records=("sale_amount", "size"),
        sales_count=("sale_amount", "count"),
        total_normalized_sales=("sale_amount", "sum"),
        stockout_records=("stockout_day", "sum"),
    )

    discount_parts.append(discount_summary)

    print(f"Processed {row_count:,} records...")

# ============================================================
# 4. COMBINE DAILY SUMMARIES CORRECTLY
# ============================================================

daily_summary = (
    pd.concat(daily_parts)
    .groupby(level=0)
    .sum(numeric_only=True)
    .sort_index()
)

# Recalculate weighted averages from sums and counts.
daily_summary["average_normalized_sales"] = (
    daily_summary["sales_sum"]
    / daily_summary["sales_count"].replace(0, float("nan"))
)

daily_summary["average_discount"] = (
    daily_summary["discount_sum"]
    / daily_summary["discount_records"].replace(
        0, float("nan")
    )
)

daily_summary["stockout_rate_pct"] = (
    daily_summary["stockout_records"]
    / daily_summary["records"].replace(0, float("nan"))
    * 100
)

daily_summary.to_csv(
    OUTPUT_DIR / "daily_summary.csv"
)

# ============================================================
# 5. COMBINE DISCOUNT SUMMARIES
# ============================================================

discount_summary = (
    pd.concat(discount_parts)
    .groupby(level=0, observed=False)
    .sum(numeric_only=True)
)

discount_summary["average_sales_per_record"] = (
    discount_summary["total_normalized_sales"]
    / discount_summary["sales_count"].replace(
        0, float("nan")
    )
)

discount_summary["stockout_rate_pct"] = (
    discount_summary["stockout_records"]
    / discount_summary["records"].replace(
        0, float("nan")
    )
    * 100
)

discount_summary.to_csv(
    OUTPUT_DIR / "discount_summary.csv"
)

# ============================================================
# 6. DATA QUALITY REPORT
# ============================================================

quality = pd.DataFrame({
    "column": columns,
    "missing_values": [
        missing_counts[column] for column in columns
    ],
})

quality["missing_percent"] = (
    quality["missing_values"] / row_count * 100
    if row_count > 0
    else 0
)

quality.to_csv(
    OUTPUT_DIR / "data_quality.csv",
    index=False,
)

# ============================================================
# 7. PRINT ANALYSIS RESULTS
# ============================================================

print("\n" + "=" * 60)
print("WASTEWISE AI: DATA ANALYSIS RESULTS")
print("=" * 60)

print(f"Rows processed: {row_count:,}")
print(
    f"Unique store-product pairs: "
    f"{len(product_store_pairs):,}"
)

valid_dates = daily_summary.index.dropna()

if len(valid_dates) > 0:
    print(
        f"Date range: {valid_dates.min().date()} "
        f"to {valid_dates.max().date()}"
    )
else:
    print("Date range: No valid dates found")

print(
    "Total normalized sales: "
    f"{daily_summary['total_normalized_sales'].sum():,.4f}"
)

if row_count > 0:
    overall_stockout_rate = (
        daily_summary["stockout_records"].sum()
        / row_count
        * 100
    )
    print(
        f"Stockout-affected record rate: "
        f"{overall_stockout_rate:.2f}%"
    )

print("\nDATA QUALITY")
print(quality.to_string(index=False))

print("\nDAILY SUMMARY — FIRST 10 DAYS")
print(
    daily_summary[
        [
            "total_normalized_sales",
            "average_normalized_sales",
            "average_discount",
            "records",
            "stockout_records",
            "stockout_rate_pct",
        ]
    ]
    .head(10)
    .round(4)
    .to_string()
)

print("\nDISCOUNT SUMMARY")
print(discount_summary.round(4).to_string())

# ============================================================
# 8. VISUALIZATIONS
# ============================================================

# Plot 1: Daily total normalized sales.
plot_data = daily_summary.loc[
    daily_summary.index.notna()
]

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(
    plot_data.index,
    plot_data["total_normalized_sales"],
)
ax.set_title("Daily Total Normalized Sales")
ax.set_xlabel("Date")
ax.set_ylabel("Normalized sales (not currency)")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "daily_sales_trend.png",
    dpi=150,
)
plt.close(fig)

# Plot 2: Daily stockout-affected record rate.
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(
    plot_data.index,
    plot_data["stockout_rate_pct"],
)
ax.set_title("Daily Rate of Stockout-Affected Records")
ax.set_xlabel("Date")
ax.set_ylabel("Records with stockout indicator (%)")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "daily_stockout_rate.png",
    dpi=150,
)
plt.close(fig)

# Plot 3: Average normalized sales by discount band.
fig, ax = plt.subplots(figsize=(9, 5))
discount_summary["average_sales_per_record"].plot(
    kind="bar",
    ax=ax,
)
ax.set_title("Average Normalized Sales by Discount Band")
ax.set_xlabel("Discount factor")
ax.set_ylabel("Average normalized sales")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "discount_analysis.png",
    dpi=150,
)
plt.close(fig)

print("\nAnalysis complete!")
print(f"Results saved to: {OUTPUT_DIR}")
