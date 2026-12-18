"""Weighted ensemble made from the three tuned regression pipelines."""

from __future__ import annotations

from sklearn.ensemble import VotingRegressor

ENSEMBLE_NAME = "XGB+LightGBM+CatBoost Weighted"
ENSEMBLE_WEIGHTS = {
    "XGBoost": 0.30,
    "LightGBM": 0.50,
    "CatBoost": 0.20,
}


def build_weighted_ensemble(tuned_estimators: dict) -> VotingRegressor:
    """Create the requested three-member weighted VotingRegressor.

    The notebook's original four-estimator blend used weights
    [0.3, 0.3, 0.2, 0.2] for [XGBoost, LightGBM-R2, LightGBM-MAE, CatBoost].
    Consolidating the two LightGBM weights gives [0.3, 0.5, 0.2] for the
    requested single LightGBM member. This is a deliberate three-model
    adaptation, not an identical recreation of the original four-model blend.
    """
    required = ("XGBoost", "LightGBM", "CatBoost")
    missing = [name for name in required if name not in tuned_estimators]
    if missing:
        raise KeyError("Missing tuned estimators for: " + ", ".join(missing))

    return VotingRegressor(
        estimators=[
            ("xgboost", tuned_estimators["XGBoost"]),
            ("lightgbm", tuned_estimators["LightGBM"]),
            ("catboost", tuned_estimators["CatBoost"]),
        ],
        weights=[
            ENSEMBLE_WEIGHTS["XGBoost"],
            ENSEMBLE_WEIGHTS["LightGBM"],
            ENSEMBLE_WEIGHTS["CatBoost"],
        ],
        n_jobs=1,
    )
