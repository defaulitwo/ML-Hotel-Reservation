"""RandomizedSearchCV configuration copied from the notebook's R² tuning.

Tuning is performed on X_train only. The held-out test set is not accepted by
these functions, helping keep it out of the hyperparameter-selection process.
"""

from __future__ import annotations

import time

from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV

from src.preprocessing.regression_preprocessing import (
    TUNED_MODEL_ORDER,
    build_regression_pipeline,
)

TUNING_ITERATIONS = {
    "LightGBM": 15,
    "XGBoost": 10,
    "CatBoost": 5,
}


def regression_search_space(model_name: str) -> dict:
    """Return the exact R² search distributions used in the notebook."""
    spaces = {
        "LightGBM": {
            "model__n_estimators": randint(300, 1200),
            "model__learning_rate": loguniform(0.02, 0.2),
            "model__num_leaves": randint(31, 255),
            "model__min_child_samples": randint(5, 40),
            "model__subsample": uniform(0.6, 0.4),
            "model__subsample_freq": [1],
            "model__colsample_bytree": uniform(0.5, 0.5),
            "model__reg_lambda": loguniform(0.001, 10),
        },
        "XGBoost": {
            "model__n_estimators": randint(300, 1000),
            "model__learning_rate": loguniform(0.02, 0.2),
            "model__max_depth": randint(5, 12),
            "model__min_child_weight": randint(1, 8),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.5, 0.5),
            "model__reg_lambda": loguniform(0.01, 10),
        },
        "CatBoost": {
            "model__iterations": randint(400, 800),
            "model__learning_rate": loguniform(0.03, 0.2),
            "model__depth": randint(6, 10),
            "model__l2_leaf_reg": loguniform(1, 10),
        },
    }
    try:
        return spaces[model_name]
    except KeyError as exc:
        raise ValueError(f"No tuning search space defined for {model_name}") from exc


def tune_regression_models(
    X_train,
    y_train,
    numeric_columns: list[str],
    categorical_columns: list[str],
    *,
    cv,
) -> tuple[dict, list[dict]]:
    """Tune LightGBM, XGBoost and CatBoost, returning estimators and summaries."""
    best_estimators = {}
    summaries = []

    for model_name in TUNED_MODEL_ORDER:
        print(f"Tuning {model_name} ...")
        pipeline = build_regression_pipeline(
            model_name,
            numeric_columns,
            categorical_columns,
            stage="tuned",
        )
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=regression_search_space(model_name),
            n_iter=TUNING_ITERATIONS[model_name],
            scoring="r2",
            cv=cv,
            random_state=42,
            n_jobs=1,
            refit=True,
            verbose=0,
        )
        search_started = time.perf_counter()
        search.fit(X_train, y_train)
        search_seconds = time.perf_counter() - search_started

        best_estimators[model_name] = search.best_estimator_
        summaries.append(
            {
                "Model": model_name,
                "SearchBestCV_R2": float(search.best_score_),
                "SearchSeconds": float(search_seconds),
                "BestParams": search.best_params_,
                "Search": search,
            }
        )
        print(
            f"  best CV R²={search.best_score_:.5f}; "
            f"best parameters={search.best_params_}"
        )

    return best_estimators, summaries
