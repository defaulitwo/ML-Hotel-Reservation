"""Consistent cross-validation and held-out evaluation for ADR regressors."""

from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import cross_validate

CV_SCORING = {
    "r2": "r2",
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
}


def cross_validate_regressor(estimator, X_train, y_train, *, cv) -> dict:
    """Evaluate a fixed pipeline with R², MAE and RMSE over the same folds."""
    started = time.perf_counter()
    scores = cross_validate(
        estimator,
        X_train,
        y_train,
        cv=cv,
        scoring=CV_SCORING,
        n_jobs=1,
        return_train_score=False,
    )
    return {
        "CV_R2": float(np.mean(scores["test_r2"])),
        "CV_R2_std": float(np.std(scores["test_r2"], ddof=0)),
        "CV_MAE": float(-np.mean(scores["test_mae"])),
        "CV_RMSE": float(-np.mean(scores["test_rmse"])),
        "CV_Seconds": float(time.perf_counter() - started),
    }


def regression_metrics(y_true, y_pred) -> dict:
    """Calculate the required final regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
    }
