"""Factories for the three selected gradient-boosting ADR regressors."""

from __future__ import annotations

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

MODEL_ORDER = ("XGBoost", "LightGBM", "CatBoost")


def build_regressor(model_name: str):
    """Return a fresh, reproducible baseline estimator."""
    if model_name == "XGBoost":
        return XGBRegressor(
            verbosity=0,
            random_state=42,
        )
    if model_name == "LightGBM":
        return LGBMRegressor(
            verbosity=-1,
            random_state=42,
        )
    if model_name == "CatBoost":
        return CatBoostRegressor(
            verbose=0,
            random_state=42,
        )
    raise ValueError(
        f"Unknown model '{model_name}'. Expected one of: {', '.join(MODEL_ORDER)}"
    )
