
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parent.parent
FORECAST_DIR = ROOT / "evaluation" / "forecasting"

predictions = pd.read_csv(
    FORECAST_DIR / "predictions.csv",
    parse_dates=["dt"],
)

# Compare overall observed and predicted normalized sales.
actual = predictions["actual_normalized_sales"]
predicted = predictions["lightgbm_prediction"]

print("Forecast evaluation")
print("=" * 40)
print(f"Test records: {len(predictions):,}")
print(f"Actual mean: {actual.mean():.5f}")
print(f"Predicted mean: {predicted.mean():.5f}")
print(f"MAE: {mean_absolute_error(actual, predicted):.5f}")

# Aggregate by date for a clearer trend comparison.
daily = predictions.groupby("dt").agg(
    actual_sales=("actual_normalized_sales", "sum"),
    predicted_sales=("lightgbm_prediction", "sum"),
)

daily.to_csv(FORECAST_DIR / "daily_forecast_comparison.csv")

fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(daily.index, daily["actual_sales"], label="Actual")
ax.plot(daily.index, daily["predicted_sales"], label="LightGBM")
ax.set_title("Actual vs Predicted Daily Normalized Sales")
ax.set_xlabel("Date")
ax.set_ylabel("Normalized sales (not currency)")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()

output_path = FORECAST_DIR / "actual_vs_predicted.png"
fig.savefig(output_path, dpi=150)
plt.close(fig)

print(f"Chart saved to: {output_path}")
