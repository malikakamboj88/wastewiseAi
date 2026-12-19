
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "lightgbm_demand_model.joblib"

print("=" * 55)
print("WASTEWISE AI - MODEL INSPECTION")
print("=" * 55)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("\nModel type:")
print(type(model))

print("\nExpected feature names:")

if hasattr(model, "feature_name_"):
    features = list(model.feature_name_)
elif hasattr(model, "feature_names_in_"):
    features = list(model.feature_names_in_)
elif hasattr(model, "booster_"):
    features = list(model.booster_.feature_name())
else:
    features = []

if features:
    for i, feature in enumerate(features, start=1):
        print(f"{i}. {feature}")
else:
    print("Feature names were not exposed by the model.")

print("\nNumber of expected features:", len(features))

if hasattr(model, "n_features_in_"):
    print("Model input feature count:", model.n_features_in_)

print("\nInspection complete.")
