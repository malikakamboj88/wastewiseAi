
from pathlib import Path
import pyarrow.parquet as pq

DATA_PATH = Path("data/train.parquet")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH.resolve()}\n"
        "Download train.parquet into the data folder first."
    )

parquet_file = pq.ParquetFile(DATA_PATH)

print("DATASET INSPECTION")
print("-" * 50)
print(f"File: {DATA_PATH.resolve()}")
print(f"Rows: {parquet_file.metadata.num_rows:,}")
print(f"Columns: {parquet_file.metadata.num_columns}")
print(f"Row groups: {parquet_file.num_row_groups}")

print("\nCOLUMN NAMES AND DATA TYPES")
print(parquet_file.schema)

print("\nFIRST 5 RECORDS")
batch = next(parquet_file.iter_batches(batch_size=5))
df = batch.to_pandas()
print(df.to_string(index=False))

print("\nINSPECTION COMPLETE")
