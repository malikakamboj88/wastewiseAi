
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "train.parquet"
OUTPUT_PATH = BASE_DIR / "data" / "model_feature_lookup.csv"

ID_COLUMNS = [
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
]

CONDITION_COLUMNS = [
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
]

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    print("Reading historical model inputs...")

    columns = ID_COLUMNS + CONDITION_COLUMNS
    df = pd.read_parquet(DATA_PATH, columns=columns)

    print(f"Rows read: {len(df):,}")

    # Metadata is fixed at the store-product level.
    metadata = (
        df[ID_COLUMNS]
        .drop_duplicates(["store_id", "product_id"])
    )

    # Historical median conditions provide editable defaults.
    conditions = (
        df.groupby(["store_id", "product_id"], as_index=False)
        [CONDITION_COLUMNS]
        .median()
    )

    lookup = metadata.merge(
        conditions,
        on=["store_id", "product_id"],
        how="inner",
        validate="one_to_one",
    )

    lookup = lookup.dropna(subset=ID_COLUMNS)
    lookup = lookup.sort_values(
        ["store_id", "product_id"]
    ).reset_index(drop=True)

    lookup.to_csv(OUTPUT_PATH, index=False)

    print(f"Unique store-product pairs: {len(lookup):,}")
    print(f"Saved: {OUTPUT_PATH}")
    print("\nPreview:")
    print(lookup.head(5).to_string(index=False))

if __name__ == "__main__":
    main()
