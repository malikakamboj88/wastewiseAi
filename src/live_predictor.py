
from pathlib import Path
from datetime import date

import joblib
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "lightgbm_demand_model.joblib"
LOOKUP_PATH = BASE_DIR / "data" / "model_feature_lookup.csv"


# Exact feature order expected by the trained model
FEATURE_COLUMNS = [
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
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

ID_COLUMNS = FEATURE_COLUMNS[:7]

CONDITION_COLUMNS = [
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
]


def load_predictor():
    """Load the trained model and store-product lookup."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not LOOKUP_PATH.exists():
        raise FileNotFoundError(f"Lookup not found: {LOOKUP_PATH}")

    model = joblib.load(MODEL_PATH)
    lookup = pd.read_csv(LOOKUP_PATH)

    required_columns = ID_COLUMNS + CONDITION_COLUMNS
    missing = [
        column for column in required_columns
        if column not in lookup.columns
    ]

    if missing:
        raise ValueError(f"Missing lookup columns: {missing}")

    for column in ID_COLUMNS:
        lookup[column] = pd.to_numeric(
            lookup[column], errors="raise"
        ).astype(int)

    return model, lookup


def predict_demand(
    model,
    lookup,
    store_id,
    product_id,
    forecast_date,
    discount=None,
    holiday_flag=None,
    activity_flag=None,
    precpt=None,
    avg_temperature=None,
    avg_humidity=None,
    avg_wind_level=None,
):
    """Predict normalized demand for one store-product pair."""

    store_id = int(store_id)
    product_id = int(product_id)

    matches = lookup[
        (lookup["store_id"] == store_id)
        & (lookup["product_id"] == product_id)
    ]

    if matches.empty:
        raise ValueError(
            f"No lookup entry for store {store_id}, "
            f"product {product_id}."
        )

    row = matches.iloc[0].to_dict()

    # Override historical median conditions when values are provided.
    overrides = {
        "discount": discount,
        "holiday_flag": holiday_flag,
        "activity_flag": activity_flag,
        "precpt": precpt,
        "avg_temperature": avg_temperature,
        "avg_humidity": avg_humidity,
        "avg_wind_level": avg_wind_level,
    }

    for column, value in overrides.items():
        if value is not None:
            row[column] = value

    # Calendar features
    selected_date = date.fromisoformat(str(forecast_date))

    row["day_of_week"] = selected_date.weekday()
    row["day_of_month"] = selected_date.day
    row["month"] = selected_date.month
    row["day_of_year"] = selected_date.timetuple().tm_yday
    row["week_of_year"] = int(selected_date.isocalendar().week)

    # Construct features in the exact training order.
    features = pd.DataFrame(
        [[row[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )

    # Restore categorical metadata saved with the LightGBM model.
    saved_categories = getattr(
        model.booster_, "pandas_categorical", None
    )

    if saved_categories is not None:
        if len(saved_categories) != len(ID_COLUMNS):
            raise ValueError(
                "The model's saved categorical metadata does not "
                "match the seven identifier columns."
            )

        for column, categories in zip(
            ID_COLUMNS, saved_categories
        ):
            category_values = [
                str(category) for category in categories
            ]
            value = str(int(row[column]))

            if value not in category_values:
                raise ValueError(
                    f"{column} value {value} is not in the model's "
                    "saved categories. Select a supported pair."
                )

            features[column] = pd.Categorical(
                [value],
                categories=category_values,
            )

    # Predict normalized demand.
    prediction = float(model.predict(features)[0])
    prediction = max(0.0, prediction)

    return {
        "store_id": store_id,
        "product_id": product_id,
        "forecast_date": selected_date.isoformat(),
        "predicted_normalized_demand": prediction,
        "features_used": features,
    }
