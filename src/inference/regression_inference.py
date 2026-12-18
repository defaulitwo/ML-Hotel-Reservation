"""Load a saved ADR pipeline and predict ADR for new booking rows."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.features.regression_features import engineer_regression_features

MODEL_ALIASES = {
    "XGB+LightGBM+CatBoost Weighted": "weighted_blend",
    "weighted": "weighted_blend",
    "ensemble": "weighted_blend",
}


def load_adr_model(artifact_path: str | Path, model_name: str = "weighted_blend"):
    """Load either the combined model dictionary or one standalone artifact."""
    artifact_path = Path(artifact_path).expanduser().resolve()
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Saved ADR model not found: {artifact_path}")

    artifact = joblib.load(artifact_path)
    if isinstance(artifact, dict):
        key = MODEL_ALIASES.get(model_name, model_name)
        if key not in artifact:
            available = ", ".join(sorted(artifact.keys()))
            raise KeyError(f"Model '{model_name}' is not in the bundle. Available: {available}")
        return artifact[key]
    return artifact


def predict_adr(bookings: pd.DataFrame, model) -> pd.DataFrame:
    """Return a copy of the input rows with a predicted ADR column."""
    features = engineer_regression_features(bookings)
    predictions = model.predict(features)
    result = bookings.copy()
    result["PredictedADR"] = predictions
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict hotel booking ADR")
    parser.add_argument("--input-csv", required=True, help="CSV containing raw booking fields")
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="Directory containing all_adr_models.joblib (default: ./artifacts)",
    )
    parser.add_argument(
        "--model",
        default="weighted_blend",
        help="Model key: weighted_blend, baseline_xgboost, baseline_lightgbm, "
        "baseline_catboost, tuned_lightgbm, tuned_xgboost, tuned_catboost",
    )
    parser.add_argument("--output-csv", default="outputs/regression/predictions.csv")
    args = parser.parse_args()

    input_path = Path(args.input_csv).expanduser().resolve()
    artifacts_dir = Path(args.artifacts_dir).expanduser().resolve()
    output_path = Path(args.output_csv).expanduser().resolve()

    bookings = pd.read_csv(input_path)
    model = load_adr_model(artifacts_dir / "all_adr_models.joblib", args.model)
    predictions = predict_adr(bookings, model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    print(predictions[["PredictedADR"]].head())
    print(f"Saved predictions to: {output_path}")


if __name__ == "__main__":
    main()
