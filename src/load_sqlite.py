
from pathlib import Path
import sqlite3

import pandas as pd

# ---------------- PATHS ----------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

PREDICTIONS_FILE = (
    PROJECT_DIR
    / "evaluation/forecasting/rolling_backtest/predictions.csv"
)

SIMULATION_FILE = (
    PROJECT_DIR
    / "evaluation/inventory/rolling_simulation_v2/inventory_simulation_details.csv"
)

DATABASE_DIR = PROJECT_DIR / "database"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

DB_FILE = DATABASE_DIR / "wastewise.db"


# ---------------- DATABASE SCHEMA ----------------

SCHEMA = """
CREATE TABLE stores (
    store_id INTEGER PRIMARY KEY
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY
);

CREATE TABLE daily_demand (
    dt TEXT NOT NULL,
    store_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    actual_demand REAL NOT NULL,
    PRIMARY KEY (dt, store_id, product_id),
    FOREIGN KEY (store_id) REFERENCES stores(store_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE TABLE demand_forecasts (
    dt TEXT NOT NULL,
    store_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    model TEXT NOT NULL,
    predicted_demand REAL NOT NULL,
    PRIMARY KEY (dt, store_id, product_id, model),
    FOREIGN KEY (store_id) REFERENCES stores(store_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE TABLE inventory_simulations (
    dt TEXT NOT NULL,
    store_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    model TEXT NOT NULL,
    actual_demand REAL,
    forecast_demand REAL,
    initial_stock REAL,
    replenishment_received REAL,
    ending_inventory REAL,
    served_demand REAL,
    unmet_demand REAL,
    stockout_day INTEGER,
    order_quantity REAL,
    target_stock REAL,
    expected_future_demand REAL,
    safety_stock REAL,
    inventory_position_at_review REAL,
    outstanding_orders_end_of_day REAL,
    final_outstanding_orders REAL,
    PRIMARY KEY (dt, store_id, product_id, model),
    FOREIGN KEY (store_id) REFERENCES stores(store_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);
"""


def main():
    # Check input files.
    for file in [PREDICTIONS_FILE, SIMULATION_FILE]:
        if not file.exists():
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    print("Reading forecasting data...")
    predictions = pd.read_csv(PREDICTIONS_FILE)

    print("Reading inventory simulation data...")
    simulations = pd.read_csv(SIMULATION_FILE)

    predictions["dt"] = pd.to_datetime(
        predictions["dt"]
    ).dt.strftime("%Y-%m-%d")

    simulations["dt"] = pd.to_datetime(
        simulations["dt"]
    ).dt.strftime("%Y-%m-%d")

    # ---------------- PREPARE TABLE DATA ----------------

    stores = (
        predictions[["store_id"]]
        .drop_duplicates()
        .sort_values("store_id")
    )

    products = (
        predictions[["product_id"]]
        .drop_duplicates()
        .sort_values("product_id")
    )

    daily_demand = (
        predictions[
            ["dt", "store_id", "product_id", "sale_amount"]
        ]
        .drop_duplicates(
            subset=["dt", "store_id", "product_id"]
        )
        .rename(columns={"sale_amount": "actual_demand"})
    )

    forecasts = predictions[
        [
            "dt",
            "store_id",
            "product_id",
            "baseline_prediction",
            "lightgbm_prediction",
        ]
    ].melt(
        id_vars=["dt", "store_id", "product_id"],
        var_name="model",
        value_name="predicted_demand",
    )

    forecasts["model"] = forecasts["model"].map({
        "baseline_prediction": "Baseline",
        "lightgbm_prediction": "LightGBM",
    })

    simulation_columns = [
        "dt",
        "store_id",
        "product_id",
        "model",
        "actual_demand",
        "forecast_demand",
        "initial_stock",
        "replenishment_received",
        "ending_inventory",
        "served_demand",
        "unmet_demand",
        "stockout_day",
        "order_quantity",
        "target_stock",
        "expected_future_demand",
        "safety_stock",
        "inventory_position_at_review",
        "outstanding_orders_end_of_day",
        "final_outstanding_orders",
    ]

    missing_columns = (
        set(simulation_columns) - set(simulations.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Simulation file is missing columns: {missing_columns}"
        )

    simulations = simulations[simulation_columns]

    # ---------------- CREATE DATABASE ----------------

    print("\nCreating SQLite database...")

    with sqlite3.connect(DB_FILE) as connection:
        connection.execute("PRAGMA foreign_keys = ON")

        # Rebuild these project tables each time the loader runs.
        connection.executescript("""
            DROP TABLE IF EXISTS inventory_simulations;
            DROP TABLE IF EXISTS demand_forecasts;
            DROP TABLE IF EXISTS daily_demand;
            DROP TABLE IF EXISTS products;
            DROP TABLE IF EXISTS stores;
        """)

        connection.executescript(SCHEMA)

        # ---------------- INSERT DATA ----------------

        stores.to_sql(
            "stores",
            connection,
            if_exists="append",
            index=False,
        )

        products.to_sql(
            "products",
            connection,
            if_exists="append",
            index=False,
        )

        daily_demand.to_sql(
            "daily_demand",
            connection,
            if_exists="append",
            index=False,
        )

        forecasts.to_sql(
            "demand_forecasts",
            connection,
            if_exists="append",
            index=False,
        )

        simulations.to_sql(
            "inventory_simulations",
            connection,
            if_exists="append",
            index=False,
        )

        # ---------------- VALIDATE DATABASE ----------------

        tables = [
            "stores",
            "products",
            "daily_demand",
            "demand_forecasts",
            "inventory_simulations",
        ]

        print("\nDATABASE TABLE COUNTS")

        for table in tables:
            count = pd.read_sql_query(
                f"SELECT COUNT(*) AS total FROM {table}",
                connection,
            )["total"].iloc[0]

            print(f"{table}: {count:,} rows")

        foreign_key_errors = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if foreign_key_errors:
            raise RuntimeError(
                f"Foreign key validation failed: {foreign_key_errors}"
            )

    print("\nDatabase created successfully!")
    print(f"Database location: {DB_FILE}")


if __name__ == "__main__":
    main()
