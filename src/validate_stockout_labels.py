
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "train.parquet"
OUTPUT_DIR = ROOT / "evaluation" / "stockouts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

parquet_file = pq.ParquetFile(DATA_PATH)

total_rows = 0
valid_rows = 0
matching_rows = 0
length_counts = {}
examples = []

print("Validating daily and hourly stockout labels...")

for batch in parquet_file.iter_batches(
    batch_size=50_000,
    columns=[
        "dt",
        "store_id",
        "product_id",
        "stock_hour6_22_cnt",
        "hours_stock_status",
    ],
):
    df = batch.to_pandas()
    total_rows += len(df)

    for _, row in df.iterrows():
        status = row["hours_stock_status"]

        if status is None:
            continue

        try:
            values = np.asarray(status, dtype=float)
        except (TypeError, ValueError):
            continue

        if values.ndim != 1 or not np.isfinite(values).all():
            continue

        length = len(values)
        length_counts[length] = length_counts.get(length, 0) + 1

        if length != 24:
            continue

        # Assumes indices 6 through 21 represent 06:00–21:59.
        # We test this against the documented daily count.
        hourly_count = int(np.sum(values[6:22] == 1))

        daily_count = row["stock_hour6_22_cnt"]

        if pd.isna(daily_count):
            continue

        valid_rows += 1
        matches = hourly_count == int(daily_count)

        if matches:
            matching_rows += 1
        elif len(examples) < 10:
            examples.append({
                "dt": row["dt"],
                "store_id": row["store_id"],
                "product_id": row["product_id"],
                "daily_count": int(daily_count),
                "hourly_count_06_22": hourly_count,
                "hourly_status": values.astype(int).tolist(),
            })

    if total_rows % 500_000 < len(df):
        print(f"Processed {total_rows:,} rows...")

match_rate = (
    matching_rows / valid_rows * 100
    if valid_rows else 0
)

print("\nVALIDATION RESULTS")
print(f"Total rows scanned: {total_rows:,}")
print(f"Valid 24-hour rows: {valid_rows:,}")
print(f"Matching daily/hourly counts: {matching_rows:,}")
print(f"Count agreement: {match_rate:.2f}%")
print("\nHourly vector lengths:", length_counts)

pd.DataFrame(examples).to_json(
    OUTPUT_DIR / "stockout_mismatch_examples.json",
    orient="records",
    indent=2,
)

pd.DataFrame([{
    "total_rows": total_rows,
    "valid_24_hour_rows": valid_rows,
    "matching_rows": matching_rows,
    "count_agreement_pct": match_rate,
}]).to_csv(
    OUTPUT_DIR / "stockout_label_validation.csv",
    index=False,
)

print(f"\nResults saved to: {OUTPUT_DIR}")
