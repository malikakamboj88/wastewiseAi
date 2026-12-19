
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import mean_absolute_error, mean_squared_error


# ---------------- CONFIGURATION ----------------

DATA_PATH = Path("data/train.parquet")
OUTPUT_DIR = Path("evaluation/forecasting/rolling_backtest")

PAIR_HASH_MODULUS = 10
PAIR_HASH_REMAINDER = 0

TEST_DAYS = 7
MIN_TRAIN_DAYS = 56
MAX_WINDOWS = 4

TARGET = "sale_amount"

FEATURES = [
    "store_id",
    "product_id",
    "city_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "day_of_week",
    "month",
    "day",
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
]

CATEGORICAL = [
    "store_id",
    "product_id",
    "city_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "day_of_week",
    "month",
    "holiday_flag",
    "activity_flag",
]


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    denominator = np.abs(actual).sum()
    wape = (
        np.abs(actual - predicted).sum() / denominator * 100
        if denominator > 0 else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_pct": wape,
        "Mean_Forecast_Bias": float(
            np.mean(predicted - actual)
        ),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    df = pd.read_parquet(DATA_PATH)

    df["dt"] = pd.to_datetime(df["dt"], errors="coerce")
    df = df.dropna(subset=["dt", TARGET]).copy()

    # Keep the same selected pairs across all dates.
    pair_hash = pd.util.hash_pandas_object(
        df[["store_id", "product_id"]],
        index=False,
    ).to_numpy(dtype="uint64")

    df = df.loc[
        (pair_hash % PAIR_HASH_MODULUS)
        == PAIR_HASH_REMAINDER
    ].copy()

    df = df.sort_values("dt").reset_index(drop=True)

    # Calendar features.
    df["day_of_week"] = df["dt"].dt.dayofweek
    df["month"] = df["dt"].dt.month
    df["day"] = df["dt"].dt.day

    # Numeric features and categorical handling.
    for col in FEATURES:
        if col not in df.columns:
            raise ValueError(f"Missing feature column: {col}")

    for col in CATEGORICAL:
        df[col] = df[col].astype("category")

    for col in FEATURES:
        if col not in CATEGORICAL:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=FEATURES + [TARGET]).copy()

    dates = sorted(df["dt"].dt.normalize().unique())

    if len(dates) <= MIN_TRAIN_DAYS + TEST_DAYS:
        raise ValueError(
            f"Not enough dates ({len(dates)}) for rolling backtesting. "
            "Reduce MIN_TRAIN_DAYS or TEST_DAYS."
        )

    # Test on the latest chronological windows.
    first_test_index = len(dates) - MAX_WINDOWS * TEST_DAYS
    first_test_index = max(first_test_index, MIN_TRAIN_DAYS)

    windows = []
    start = first_test_index

    while start < len(dates):
        end = min(start + TEST_DAYS, len(dates))
        if end - start < TEST_DAYS:
            break
        windows.append((start, end))
        start = end

    if not windows:
        raise ValueError("No valid test windows could be created.")

    summary_rows = []
    prediction_frames = []

    for window_no, (start, end) in enumerate(windows, start=1):
        train_dates = dates[:start]
        test_dates = dates[start:end]

        train_start = pd.Timestamp(train_dates[0])
        train_end = pd.Timestamp(train_dates[-1])
        test_start = pd.Timestamp(test_dates[0])
        test_end = pd.Timestamp(test_dates[-1])

        train_mask = df["dt"].dt.normalize().isin(train_dates)
        test_mask = df["dt"].dt.normalize().isin(test_dates)

        train = df.loc[train_mask].copy()
        test = df.loc[test_mask].copy()

        print(f"\nWindow {window_no}")
        print(f"Training: {train_start.date()} to {train_end.date()}")
        print(f"Testing:  {test_start.date()} to {test_end.date()}")
        print(f"Rows: train={len(train):,}, test={len(test):,}")

        X_train = train[FEATURES]
        y_train = train[TARGET]
        X_test = test[FEATURES]
        y_test = test[TARGET]

        # Product/store mean baseline learned only from training data.
        pair_means = train.groupby(
            ["store_id", "product_id"],
            observed=True,
        )[TARGET].mean()

        baseline = pd.MultiIndex.from_frame(
            test[["store_id", "product_id"]]
        ).map(pair_means)

        # Unseen pairs fall back to training-set overall mean.
        baseline = np.asarray(baseline, dtype=float)
        baseline = np.where(
            np.isnan(baseline),
            y_train.mean(),
            baseline,
        )

        model = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )

        model.fit(
            X_train,
            y_train,
            categorical_feature=CATEGORICAL,
        )

        # Demand cannot be negative.
        predicted = np.maximum(model.predict(X_test), 0)

        for model_name, values in [
            ("Training Mean Baseline", baseline),
            ("LightGBM", predicted),
        ]:
            metrics = calculate_metrics(y_test, values)

            summary_rows.append({
                "window": window_no,
                "model": model_name,
                "train_start": train_start.date(),
                "train_end": train_end.date(),
                "test_start": test_start.date(),
                "test_end": test_end.date(),
                "train_rows": len(train),
                "test_rows": len(test),
                **metrics,
            })

        prediction_frame = test[
            ["dt", "store_id", "product_id", TARGET]
        ].copy()

        prediction_frame["window"] = window_no
        prediction_frame["baseline_prediction"] = baseline
        prediction_frame["lightgbm_prediction"] = predicted

        prediction_frames.append(prediction_frame)

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        OUTPUT_DIR / "window_metrics.csv",
        index=False,
    )

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    predictions.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False,
    )

    # Overall metrics across all held-out predictions.
    overall_rows = []

    for model_name, prediction_col in [
        ("Training Mean Baseline", "baseline_prediction"),
        ("LightGBM", "lightgbm_prediction"),
    ]:
        metrics = calculate_metrics(
            predictions[TARGET],
            predictions[prediction_col],
        )

        overall_rows.append({
            "model": model_name,
            "test_rows": len(predictions),
            **metrics,
        })

    overall = pd.DataFrame(overall_rows)
    overall.to_csv(
        OUTPUT_DIR / "overall_metrics.csv",
        index=False,
    )

    print("\nWINDOW METRICS")
    print(summary.to_string(index=False))

    print("\nOVERALL METRICS")
    print(overall.to_string(index=False))

    print(f"\nResults saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
