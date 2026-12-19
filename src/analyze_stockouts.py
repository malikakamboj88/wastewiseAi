
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "train.parquet"
OUTPUT_DIR = ROOT / "evaluation" / "stockouts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

print("Analyzing stockout patterns...")

parquet_file = pq.ParquetFile(DATA_PATH)

daily_parts = []
row_count = 0
stockout_count = 0
full_stockout_count = 0
hourly_status_ones = 0
hourly_status_total = 0

columns = [
    "dt",
    "store_id",
    "product_id",
    "sale_amount",
    "stock_hour6_22_cnt",
    "hours_stock_status",
]

for batch in parquet_file.iter_batches(
    batch_size=100_000,
    columns=columns,
):
    df = batch.to_pandas()
    row_count += len(df)

    stock_hours = pd.to_numeric(
        df["stock_hour6_22_cnt"], errors="coerce"
    )

    affected = stock_hours > 0
    full_stockout = stock_hours >= 16

    stockout_count += int(affected.sum())
    full_stockout_count += int(full_stockout.sum())

    # Check the hourly status encoding on a sample of rows.
    for status in df["hours_stock_status"].dropna().head(1000):
        values = list(status)
        hourly_status_ones += sum(
            int(value == 1) for value in values
        )
        hourly_status_total += len(values)

    df["dt"] = pd.to_datetime(df["dt"], errors="coerce")
    df["stockout_affected"] = affected
    df["full_stockout"] = full_stockout

    daily = df.groupby("dt", dropna=False).agg(
        records=("sale_amount", "size"),
        total_normalized_sales=("sale_amount", "sum"),
        stockout_records=("stockout_affected", "sum"),
        full_stockout_records=("full_stockout", "sum"),
    )

    daily_parts.append(daily)

    print(f"Processed {row_count:,} rows...")

daily_summary = (
    pd.concat(daily_parts)
    .groupby(level=0)
    .sum(numeric_only=True)
    .sort_index()
)

daily_summary["stockout_rate_pct"] = (
    daily_summary["stockout_records"]
    / daily_summary["records"].replace(0, float("nan"))
    * 100
)

daily_summary["full_stockout_rate_pct"] = (
    daily_summary["full_stockout_records"]
    / daily_summary["records"].replace(0, float("nan"))
    * 100
)

daily_summary.to_csv(
    OUTPUT_DIR / "daily_stockout_summary.csv"
)

summary = pd.DataFrame({
    "metric": [
        "total_records",
        "stockout_affected_records",
        "full_stockout_records",
        "stockout_affected_rate_pct",
        "full_stockout_rate_pct",
        "sampled_hourly_status_values",
        "sampled_hourly_status_ones",
        "sampled_hourly_status_one_rate_pct",
    ],
    "value": [
        row_count,
        stockout_count,
        full_stockout_count,
        stockout_count / row_count * 100 if row_count else 0,
        full_stockout_count / row_count * 100 if row_count else 0,
        hourly_status_total,
        hourly_status_ones,
        hourly_status_ones / hourly_status_total * 100
        if hourly_status_total else 0,
    ],
})

summary.to_csv(
    OUTPUT_DIR / "stockout_summary.csv",
    index=False,
)

print("\nSTOCKOUT ANALYSIS")
print(summary.to_string(index=False))
print(f"\nSaved results to: {OUTPUT_DIR}")
