
from pathlib import Path
import pandas as pd
import numpy as np

INPUT_FILE = Path(
    "evaluation/forecasting/rolling_backtest/predictions.csv"
)

OUTPUT_DIR = Path("evaluation/forecasting")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)
df["dt"] = pd.to_datetime(df["dt"])

# Analyze LightGBM predictions only.
df["prediction"] = df["lightgbm_prediction"].clip(lower=0)
df["actual"] = df["sale_amount"].clip(lower=0)

# Positive error means demand was underforecast.
df["error"] = df["actual"] - df["prediction"]
df["absolute_error"] = df["error"].abs()
df["underforecast"] = df["error"] > 0

# Overall metrics.
total_actual = df["actual"].sum()
total_error = df["error"].sum()

print("\nOVERALL LIGHTGBM BIAS")
print(f"Rows: {len(df):,}")
print(f"Actual demand total: {total_actual:.4f}")
print(f"Predicted demand total: {df['prediction'].sum():.4f}")
print(f"Mean error (actual - prediction): {df['error'].mean():.4f}")
print(
    "WAPE (%):",
    round(
        100 * df["absolute_error"].sum() / total_actual,
        2,
    ) if total_actual > 0 else np.nan,
)
print(
    "Underforecast days (%):",
    round(100 * df["underforecast"].mean(), 2),
)

# Pair-level diagnosis.
risk = (
    df.groupby(["store_id", "product_id"])
    .agg(
        days=("actual", "size"),
        total_actual=("actual", "sum"),
        total_predicted=("prediction", "sum"),
        mean_actual=("actual", "mean"),
        mean_predicted=("prediction", "mean"),
        mean_error=("error", "mean"),
        total_absolute_error=("absolute_error", "sum"),
        underforecast_days=("underforecast", "sum"),
    )
    .reset_index()
)

risk["wape_pct"] = np.where(
    risk["total_actual"] > 0,
    100 * risk["total_absolute_error"] / risk["total_actual"],
    np.nan,
)

risk["underforecast_days_pct"] = (
    100 * risk["underforecast_days"] / risk["days"]
)

risk["forecast_to_actual_pct"] = np.where(
    risk["total_actual"] > 0,
    100 * risk["total_predicted"] / risk["total_actual"],
    np.nan,
)

risk.to_csv(
    OUTPUT_DIR / "store_product_forecast_bias.csv",
    index=False,
)

# Focus on pairs with the greatest total underforecast.
underforecast_risk = risk[
    risk["mean_error"] > 0
].sort_values(
    "mean_error",
    ascending=False,
)

print("\nTOP 15 PAIRS BY AVERAGE UNDERFORECAST")
print(
    underforecast_risk[
        [
            "store_id",
            "product_id",
            "days",
            "mean_actual",
            "mean_predicted",
            "mean_error",
            "forecast_to_actual_pct",
            "wape_pct",
            "underforecast_days_pct",
        ]
    ].head(15).round(2).to_string(index=False)
)

print(
    "\nSaved:",
    OUTPUT_DIR / "store_product_forecast_bias.csv",
)
