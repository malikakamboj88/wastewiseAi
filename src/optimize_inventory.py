
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------
# WASTEWISE AI: INVENTORY OPTIMIZATION PROTOTYPE
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "evaluation" / "forecasting" / "predictions.csv"
OUTPUT_DIR = ROOT / "evaluation" / "inventory"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "inventory_recommendations.csv"
SUMMARY_FILE = OUTPUT_DIR / "inventory_summary.csv"

# Configurable simulation assumptions
LEAD_TIME_DAYS = 3
REVIEW_PERIOD_DAYS = 7
CURRENT_STOCK_COVERAGE_DAYS = 2
SERVICE_LEVEL_Z = 1.645  # Approx. 95% one-sided service level


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {INPUT_FILE}\n"
            "Run src/forecast_demand.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    required = [
        "dt",
        "city_id",
        "store_id",
        "product_id",
        "actual_normalized_sales",
        "lightgbm_prediction",
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["dt"] = pd.to_datetime(df["dt"], errors="coerce")
    df = df.dropna(subset=["dt"]).copy()

    for col in ["actual_normalized_sales", "lightgbm_prediction"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["actual_normalized_sales", "lightgbm_prediction"]
    ).copy()

    # Predictions should not represent negative demand.
    df["predicted_sales"] = df["lightgbm_prediction"].clip(lower=0)

    # Positive error means actual sales exceeded predicted sales.
    df["forecast_error"] = (
        df["actual_normalized_sales"] - df["predicted_sales"]
    )

    keys = ["city_id", "store_id", "product_id"]

    # Aggregate the available evaluation period for each store-product.
    grouped = (
        df.groupby(keys)
        .agg(
            observation_days=("dt", "nunique"),
            first_date=("dt", "min"),
            last_date=("dt", "max"),
            average_predicted_sales=("predicted_sales", "mean"),
            average_actual_sales=("actual_normalized_sales", "mean"),
            mean_forecast_error=("forecast_error", "mean"),
            forecast_error_std=("forecast_error", "std"),
        )
        .reset_index()
    )

    # Use the overall residual standard deviation when a product-store
    # has too few observations to estimate its own uncertainty.
    overall_error_std = df["forecast_error"].std()
    if pd.isna(overall_error_std):
        overall_error_std = 0.0

    grouped["forecast_error_std"] = (
        grouped["forecast_error_std"].fillna(overall_error_std).clip(lower=0)
    )

    # Correct for persistent underforecasting, but do not subtract
    # positive bias from the predicted demand.
    grouped["bias_adjustment"] = grouped["mean_forecast_error"].clip(lower=0)

    grouped["adjusted_daily_demand"] = (
        grouped["average_predicted_sales"] + grouped["bias_adjustment"]
    ).clip(lower=0)

    # Approximate safety stock from forecast-error uncertainty.
    grouped["safety_stock_estimate"] = (
        SERVICE_LEVEL_Z
        * grouped["forecast_error_std"]
        * np.sqrt(LEAD_TIME_DAYS)
    )

    grouped["lead_time_demand"] = (
        grouped["adjusted_daily_demand"] * LEAD_TIME_DAYS
    )

    grouped["reorder_point_estimate"] = (
        grouped["lead_time_demand"] + grouped["safety_stock_estimate"]
    )

    # Target stock covers supplier lead time plus the review period.
    grouped["target_stock_estimate"] = (
        grouped["adjusted_daily_demand"]
        * (LEAD_TIME_DAYS + REVIEW_PERIOD_DAYS)
        + grouped["safety_stock_estimate"]
    )

    # There is no actual on-hand inventory in this dataset.
    # Assume two days of stock only for an illustrative scenario.
    grouped["assumed_on_hand_stock"] = (
        grouped["adjusted_daily_demand"] * CURRENT_STOCK_COVERAGE_DAYS
    )

    grouped["illustrative_order_quantity"] = np.ceil(
        (
            grouped["target_stock_estimate"]
            - grouped["assumed_on_hand_stock"]
        ).clip(lower=0)
    )

    grouped["illustrative_stock_status"] = np.where(
        grouped["assumed_on_hand_stock"]
        <= grouped["reorder_point_estimate"],
        "Reorder threshold reached",
        "Above reorder threshold",
    )

    # These are normalized sales estimates, not verified physical units.
    grouped["quantity_unit"] = "Normalized sales units - illustrative"
    grouped["inventory_assumption"] = (
        "On-hand stock assumed equal to 2 days of adjusted demand"
    )

    grouped = grouped.sort_values(
        "illustrative_order_quantity", ascending=False
    )

    grouped.to_csv(OUTPUT_FILE, index=False)

    summary = pd.DataFrame(
        [
            {
                "store_product_pairs": len(grouped),
                "records_used": len(df),
                "lead_time_days_assumed": LEAD_TIME_DAYS,
                "review_period_days_assumed": REVIEW_PERIOD_DAYS,
                "assumed_stock_coverage_days": CURRENT_STOCK_COVERAGE_DAYS,
                "service_level_approx_pct": 95,
                "pairs_at_reorder_threshold": int(
                    (
                        grouped["illustrative_stock_status"]
                        == "Reorder threshold reached"
                    ).sum()
                ),
                "total_illustrative_order_quantity": float(
                    grouped["illustrative_order_quantity"].sum()
                ),
                "mean_adjusted_daily_demand": float(
                    grouped["adjusted_daily_demand"].mean()
                ),
            }
        ]
    )

    summary.to_csv(SUMMARY_FILE, index=False)

    print("\nWASTEWISE AI - INVENTORY OPTIMIZATION")
    print("=" * 48)
    print(f"Prediction records used: {len(df):,}")
    print(f"Store-product pairs: {len(grouped):,}")
    print(f"Assumed lead time: {LEAD_TIME_DAYS} days")
    print(f"Assumed review period: {REVIEW_PERIOD_DAYS} days")
    print(f"Assumed current stock coverage: {CURRENT_STOCK_COVERAGE_DAYS} days")
    print(
        "Pairs at reorder threshold:",
        summary.loc[0, "pairs_at_reorder_threshold"],
    )
    print(
        "Total illustrative order quantity:",
        round(summary.loc[0, "total_illustrative_order_quantity"], 2),
    )

    print("\nTop 10 illustrative reorder recommendations:")
    display_cols = [
        "city_id",
        "store_id",
        "product_id",
        "adjusted_daily_demand",
        "safety_stock_estimate",
        "reorder_point_estimate",
        "illustrative_order_quantity",
        "illustrative_stock_status",
    ]
    print(grouped[display_cols].head(10).round(3).to_string(index=False))

    print(f"\nRecommendations saved to: {OUTPUT_FILE}")
    print(f"Summary saved to: {SUMMARY_FILE}")
    print("\nIMPORTANT: Quantities are illustrative normalized values,")
    print("not actual inventory units or purchase orders.")


if __name__ == "__main__":
    main()
