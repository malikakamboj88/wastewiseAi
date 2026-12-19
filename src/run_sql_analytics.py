
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

DB_FILE = PROJECT_DIR / "database" / "wastewise.db"

OUTPUT_DIR = (
    PROJECT_DIR / "evaluation" / "sql_analytics"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


QUERIES = {
    # 1. Overall forecasting performance.
    "forecast_model_performance": """
        SELECT
            f.model,
            COUNT(*) AS total_predictions,
            AVG(ABS(d.actual_demand - f.predicted_demand))
                AS mae,
            AVG(d.actual_demand - f.predicted_demand)
                AS mean_error,
            SUM(ABS(d.actual_demand - f.predicted_demand))
                AS total_absolute_error,
            SUM(d.actual_demand) AS total_actual_demand,
            SUM(f.predicted_demand) AS total_predicted_demand,
            SUM(
                CASE
                    WHEN d.actual_demand > f.predicted_demand
                    THEN 1 ELSE 0
                END
            ) AS underforecast_days
        FROM demand_forecasts f
        JOIN daily_demand d
          ON f.dt = d.dt
         AND f.store_id = d.store_id
         AND f.product_id = d.product_id
        GROUP BY f.model;
    """,

    # 2. Store-level inventory performance.
    "store_inventory_performance": """
        SELECT
            model,
            store_id,
            COUNT(*) AS product_days,
            SUM(actual_demand) AS total_demand,
            SUM(unmet_demand) AS total_unmet_demand,
            SUM(stockout_day) AS stockout_days,
            SUM(order_quantity) AS total_orders_placed,
            SUM(replenishment_received)
                AS total_replenishment_received,
            AVG(ending_inventory) AS average_inventory,
            ROUND(
                100.0 * SUM(unmet_demand)
                / NULLIF(SUM(actual_demand), 0),
                2
            ) AS unmet_demand_rate_pct
        FROM inventory_simulations
        GROUP BY model, store_id;
    """,

    # 3. Product-level inventory risk.
    "product_inventory_risk": """
        SELECT
            model,
            product_id,
            COUNT(*) AS product_days,
            SUM(actual_demand) AS total_demand,
            SUM(unmet_demand) AS total_unmet_demand,
            SUM(stockout_day) AS stockout_days,
            AVG(ending_inventory) AS average_inventory,
            ROUND(
                100.0 * SUM(unmet_demand)
                / NULLIF(SUM(actual_demand), 0),
                2
            ) AS unmet_demand_rate_pct
        FROM inventory_simulations
        GROUP BY model, product_id
        ORDER BY total_unmet_demand DESC;
    """,

    # 4. Daily inventory trends.
    "daily_inventory_trends": """
        SELECT
            dt,
            model,
            SUM(actual_demand) AS actual_demand,
            SUM(forecast_demand) AS forecast_demand,
            SUM(unmet_demand) AS unmet_demand,
            SUM(order_quantity) AS orders_placed,
            SUM(replenishment_received)
                AS replenishment_received,
            SUM(ending_inventory) AS ending_inventory,
            SUM(stockout_day) AS stockout_days
        FROM inventory_simulations
        GROUP BY dt, model
        ORDER BY dt, model;
    """,

    # 5. Store-product pairs with highest shortages.
    "highest_shortage_pairs": """
        SELECT
            model,
            store_id,
            product_id,
            SUM(actual_demand) AS total_demand,
            SUM(unmet_demand) AS total_unmet_demand,
            SUM(stockout_day) AS stockout_days,
            AVG(forecast_demand) AS average_forecast,
            AVG(actual_demand) AS average_actual
        FROM inventory_simulations
        GROUP BY model, store_id, product_id
        ORDER BY total_unmet_demand DESC
        LIMIT 100;
    """,

    # 6. Daily forecasting accuracy by model.
    "daily_forecast_accuracy": """
        SELECT
            f.dt,
            f.model,
            COUNT(*) AS prediction_count,
            SUM(ABS(d.actual_demand - f.predicted_demand))
                AS absolute_error,
            SUM(d.actual_demand) AS actual_demand,
            SUM(d.actual_demand - f.predicted_demand)
                AS forecast_error
        FROM demand_forecasts f
        JOIN daily_demand d
          ON f.dt = d.dt
         AND f.store_id = d.store_id
         AND f.product_id = d.product_id
        GROUP BY f.dt, f.model
        ORDER BY f.dt, f.model;
    """
}


def main():
    if not DB_FILE.exists():
        raise FileNotFoundError(
            f"Database not found: {DB_FILE}"
        )

    print("Connecting to WasteWise SQLite database...")

    with sqlite3.connect(DB_FILE) as connection:
        # Verify database relationships.
        foreign_key_errors = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if foreign_key_errors:
            raise RuntimeError(
                f"Foreign key errors: {foreign_key_errors}"
            )

        for name, query in QUERIES.items():
            print(f"\nRunning: {name}")

            result = pd.read_sql_query(
                query,
                connection,
            )

            # Calculate RMSE from SQL error totals.
            if name == "forecast_model_performance":
                # Retrieve squared errors separately.
                squared_errors = pd.read_sql_query(
                    """
                    SELECT
                        f.model,
                        AVG(
                            (d.actual_demand -
                             f.predicted_demand) *
                            (d.actual_demand -
                             f.predicted_demand)
                        ) AS mse
                    FROM demand_forecasts f
                    JOIN daily_demand d
                      ON f.dt = d.dt
                     AND f.store_id = d.store_id
                     AND f.product_id = d.product_id
                    GROUP BY f.model;
                    """,
                    connection,
                )

                result = result.merge(
                    squared_errors,
                    on="model",
                )

                result["rmse"] = np.sqrt(result["mse"])

                result["wape_pct"] = np.where(
                    result["total_actual_demand"] > 0,
                    100 * result["total_absolute_error"]
                    / result["total_actual_demand"],
                    np.nan,
                )

                result["underforecast_days_pct"] = (
                    100 * result["underforecast_days"]
                    / result["total_predictions"]
                )

                result.drop(columns=["mse"], inplace=True)

            output_file = OUTPUT_DIR / f"{name}.csv"

            result.to_csv(
                output_file,
                index=False,
            )

            print(f"Rows: {len(result):,}")
            print(f"Saved: {output_file}")

            if name == "forecast_model_performance":
                print("\nFORECAST MODEL PERFORMANCE")
                print(result.round(4).to_string(index=False))

    print("\nAll SQL analytics completed successfully!")


if __name__ == "__main__":
    main()
