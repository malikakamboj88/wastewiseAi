
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb

from sklearn.metrics import mean_absolute_error, mean_squared_error

# =========================================================
# 1. PATHS AND SETTINGS
# =========================================================

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "train.parquet"
OUTPUT_DIR = ROOT / "evaluation" / "forecasting"
MODEL_DIR = ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 100_000

# Select approximately 10% of store-product pairs.
# Crucially, retain ALL available dates for selected pairs.
PAIR_HASH_MODULUS = 10
PAIR_HASH_REMAINDER = 0
RANDOM_SEED = 42

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

print("WasteWise AI: Continuous-Pair Demand Forecasting")
print("=" * 60)
print("Selection method: deterministic store-product sampling")
print("Selected pair hash bucket:",
      f"{PAIR_HASH_REMAINDER} modulo {PAIR_HASH_MODULUS}")

# =========================================================
# 2. LOAD ALL DATES FOR A CONSISTENT SUBSET OF PAIRS
# =========================================================

columns = [
    "dt",
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
    "sale_amount",
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
]

parquet_file = pq.ParquetFile(DATA_PATH)
sample_parts = []

total_rows = parquet_file.metadata.num_rows
print(f"Original dataset rows: {total_rows:,}")
print("Reading batches and retaining selected pairs...")

for batch_number, batch in enumerate(
    parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns,
    )
):
    df = batch.to_pandas()

    # Use the same deterministic hash for every occurrence
    # of the same store-product pair.
    pair_hash = pd.util.hash_pandas_object(
        df[["store_id", "product_id"]],
        index=False,
    ).to_numpy(dtype="uint64")

    keep = (pair_hash % PAIR_HASH_MODULUS) == PAIR_HASH_REMAINDER
    selected = df.loc[keep].copy()

    if not selected.empty:
        sample_parts.append(selected)

    if (batch_number + 1) % 10 == 0:
        print(
            f"Scanned {min((batch_number + 1) * BATCH_SIZE, total_rows):,}"
            f" / {total_rows:,} rows"
        )

if not sample_parts:
    raise ValueError("No rows selected. Check the pair sampling settings.")

data = pd.concat(sample_parts, ignore_index=True)
del sample_parts

data["dt"] = pd.to_datetime(data["dt"], errors="coerce")
data["sale_amount"] = pd.to_numeric(
    data["sale_amount"], errors="coerce"
)

data = data.dropna(subset=["dt", "sale_amount"]).copy()
data = data.replace([np.inf, -np.inf], np.nan)

print(f"\nSelected rows: {len(data):,}")
print(
    "Selected store-product pairs:",
    data[["store_id", "product_id"]].drop_duplicates().shape[0],
)
print("Available dates:", data["dt"].nunique())
print("First date:", data["dt"].min().date())
print("Last date:", data["dt"].max().date())

# =========================================================
# 3. CREATE CALENDAR FEATURES
# =========================================================

data["day_of_week"] = data["dt"].dt.dayofweek
data["day_of_month"] = data["dt"].dt.day
data["month"] = data["dt"].dt.month
data["day_of_year"] = data["dt"].dt.dayofyear
data["week_of_year"] = (
    data["dt"].dt.isocalendar().week.astype(int)
)

target = "sale_amount"

categorical_columns = [
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
]

numeric_columns = [
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
    "day_of_week",
    "day_of_month",
    "month",
    "day_of_year",
    "week_of_year",
]

feature_columns = categorical_columns + numeric_columns

for column in categorical_columns:
    data[column] = (
        data[column]
        .astype("string")
        .fillna("UNKNOWN")
        .astype("category")
    )

for column in numeric_columns:
    data[column] = pd.to_numeric(
        data[column], errors="coerce"
    )

# =========================================================
# 4. CHRONOLOGICAL TRAIN / TEST SPLIT
# =========================================================

unique_dates = np.sort(data["dt"].dropna().unique())

if len(unique_dates) < 5:
    raise ValueError(
        "Not enough distinct dates for chronological evaluation."
    )

split_index = int(len(unique_dates) * 0.80)
split_index = min(max(split_index, 1), len(unique_dates) - 1)
split_date = pd.Timestamp(unique_dates[split_index])

train = data[data["dt"] < split_date].copy()
test = data[data["dt"] >= split_date].copy()

if train.empty or test.empty:
    raise ValueError("Training or testing data is empty.")

print(f"\nTraining rows: {len(train):,}")
print(f"Testing rows: {len(test):,}")
print(f"Training dates: {train['dt'].nunique()}")
print(f"Testing dates: {test['dt'].nunique()}")
print(f"Training period ends before: {split_date.date()}")
print(f"Testing period: {test['dt'].min().date()} to {test['dt'].max().date()}")

# Count how many test dates each store-product pair actually has.
pair_coverage = (
    test.groupby(["store_id", "product_id"])
    .agg(
        observed_test_dates=("dt", "nunique"),
        first_test_date=("dt", "min"),
        last_test_date=("dt", "max"),
    )
    .reset_index()
)

pair_coverage.to_csv(
    OUTPUT_DIR / "pair_date_coverage.csv",
    index=False,
)

print("\nTEST DATE COVERAGE")
print("Pairs with 1+ test dates:", len(pair_coverage))
for minimum_days in [3, 5, 7, 10]:
    count = int(
        (pair_coverage["observed_test_dates"] >= minimum_days).sum()
    )
    print(f"Pairs with at least {minimum_days} test dates: {count:,}")

# =========================================================
# 5. BASELINE MODEL
# =========================================================

global_mean = float(train[target].mean())

product_means = train.groupby(
    "product_id",
    observed=True,
)[target].mean()

baseline_predictions = (
    test["product_id"]
    .map(product_means)
    .fillna(global_mean)
    .to_numpy(dtype=float)
)

# =========================================================
# 6. TRAIN LIGHTGBM
# =========================================================

print("\nTraining LightGBM...")

model = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_SEED,
    n_jobs=-1,
    verbosity=-1,
)

model.fit(
    train[feature_columns],
    train[target],
    categorical_feature=categorical_columns,
    callbacks=[lgb.log_evaluation(period=100)],
)

predictions = np.maximum(
    model.predict(test[feature_columns]),
    0,
)
baseline_predictions = np.maximum(baseline_predictions, 0)

# =========================================================
# 7. EVALUATE MODELS
# =========================================================

def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    denominator = np.abs(actual).sum()
    wape = (
        np.abs(actual - predicted).sum() / denominator * 100
        if denominator > 0
        else np.nan
    )

    # Positive bias = overprediction.
    bias = predicted.mean() - actual.mean()

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_pct": wape,
        "Mean_Forecast_Bias": bias,
    }


metrics = pd.DataFrame([
    {
        "Model": "Product Mean Baseline",
        **calculate_metrics(test[target], baseline_predictions),
    },
    {
        "Model": "LightGBM",
        **calculate_metrics(test[target], predictions),
    },
])

print("\nMODEL PERFORMANCE")
print(metrics.round(5).to_string(index=False))

metrics.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

# =========================================================
# 8. SAVE CONTINUOUS-PAIR TEST PREDICTIONS
# =========================================================

prediction_output = test[
    ["dt", "city_id", "store_id", "product_id", target]
].copy()

prediction_output.rename(
    columns={target: "actual_normalized_sales"},
    inplace=True,
)

prediction_output["baseline_prediction"] = baseline_predictions
prediction_output["lightgbm_prediction"] = predictions

prediction_output.to_csv(
    OUTPUT_DIR / "predictions.csv",
    index=False,
)

# =========================================================
# 9. SAVE MODEL AND FEATURE IMPORTANCE
# =========================================================

joblib.dump(
    model,
    MODEL_DIR / "lightgbm_demand_model.joblib",
)

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_,
}).sort_values("importance", ascending=False)

importance.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False,
)

print("\nTOP 10 IMPORTANT FEATURES")
print(importance.head(10).to_string(index=False))

print("\nForecasting complete!")
print(f"Metrics: {OUTPUT_DIR / 'model_metrics.csv'}")
print(f"Predictions: {OUTPUT_DIR / 'predictions.csv'}")
print(f"Pair coverage: {OUTPUT_DIR / 'pair_date_coverage.csv'}")
print(f"Saved model: {MODEL_DIR / 'lightgbm_demand_model.joblib'}")
