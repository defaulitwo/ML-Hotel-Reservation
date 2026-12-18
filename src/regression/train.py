"""End-to-end training entry point for the ADR regression task.

Run from the repository root:
    python -m src.regression.train --data data/H2_cleaned_no_duplicates.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, train_test_split

from src.data.regression_data import load_regression_dataset, resolve_default_dataset
from src.evaluation.regression_evaluation import (
    cross_validate_regressor,
    regression_metrics,
)
from src.features.regression_features import TARGET_COLUMN, get_feature_columns, engineer_regression_features
from src.preprocessing.regression_preprocessing import (
    BASELINE_MODEL_ORDER,
    TUNED_MODEL_ORDER,
    build_regression_pipeline,
)
from src.regression.ensemble import ENSEMBLE_NAME, ENSEMBLE_WEIGHTS, build_weighted_ensemble
from src.tuning.regression_tuning import tune_regression_models

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5


def _json_safe(value):
    """Convert nested NumPy/scipy values into JSON-friendly objects."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _save_csv(rows: list[dict], output_path: Path) -> None:
    pd.DataFrame(rows).to_csv(output_path, index=False)


def run_training(
    data_path: Path,
    artifacts_dir: Path,
    outputs_dir: Path,
    *,
    zero_drop_fraction: float = 0.9,
) -> dict:
    """Run baseline CV, tuning, ensemble CV, test evaluation and artifact export."""
    run_started = time.perf_counter()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    raw_data = load_regression_dataset(
        data_path,
        zero_drop_fraction=zero_drop_fraction,
        random_state=RANDOM_STATE,
    )
    X = engineer_regression_features(raw_data)
    y = raw_data[TARGET_COLUMN].copy()

    numeric_columns, categorical_columns = get_feature_columns(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    cv = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    print("\nADR regression data")
    print(f"  Data file: {data_path}")
    print(f"  Rows after target cleaning: {len(X):,}")
    print(f"  Train rows: {len(X_train):,} | Test rows: {len(X_test):,}")
    print(f"  Predictors: {X.shape[1]} ({len(numeric_columns)} numeric, "
          f"{len(categorical_columns)} categorical)")
    print(f"  ADR==0 drop fraction: {zero_drop_fraction:.0%}")

    # ------------------------ 1. Baseline models ------------------------
    baseline_estimators = {}
    baseline_cv_rows = []
    for model_name in BASELINE_MODEL_ORDER:
        print(f"\nBaseline CV: {model_name}")
        estimator = build_regression_pipeline(
            model_name,
            numeric_columns,
            categorical_columns,
            stage="baseline",
        )
        metrics = cross_validate_regressor(estimator, X_train, y_train, cv=cv)
        metrics.update({"Model": model_name, "Stage": "Baseline"})
        baseline_cv_rows.append(metrics)

        # Fit a fresh estimator on the complete training split for test scoring.
        fitted = clone(estimator)
        fitted.fit(X_train, y_train)
        baseline_estimators[model_name] = fitted
        print(
            f"  CV R²={metrics['CV_R2']:.5f} | "
            f"MAE={metrics['CV_MAE']:.4f} | RMSE={metrics['CV_RMSE']:.4f}"
        )

    # ------------------------- 2. Tuned models --------------------------
    print("\nHyperparameter tuning (5-fold CV, R² objective) ...")
    tuned_estimators, tuning_summaries = tune_regression_models(
        X_train,
        y_train,
        numeric_columns,
        categorical_columns,
        cv=cv,
    )

    tuned_cv_rows = []
    tuning_json = []
    for summary in tuning_summaries:
        model_name = summary["Model"]
        metrics = cross_validate_regressor(
            tuned_estimators[model_name],
            X_train,
            y_train,
            cv=cv,
        )
        metrics.update(
            {
                "Model": model_name,
                "Stage": "Tuned",
                "SearchBestCV_R2": summary["SearchBestCV_R2"],
                "SearchSeconds": summary["SearchSeconds"],
            }
        )
        tuned_cv_rows.append(metrics)
        tuning_json.append(
            {
                "Model": model_name,
                "SearchBestCV_R2": summary["SearchBestCV_R2"],
                "SearchSeconds": summary["SearchSeconds"],
                "BestParams": _json_safe(summary["BestParams"]),
            }
        )

    # ------------------------- 3. Weighted blend ------------------------
    print(f"\nEvaluating weighted ensemble: {ENSEMBLE_NAME}")
    ensemble = build_weighted_ensemble(tuned_estimators)
    ensemble_cv_metrics = cross_validate_regressor(
        ensemble,
        X_train,
        y_train,
        cv=cv,
    )
    ensemble_cv_metrics.update({"Model": ENSEMBLE_NAME, "Stage": "Weighted ensemble"})
    ensemble_cv_rows = [ensemble_cv_metrics]
    print(
        f"  CV R²={ensemble_cv_metrics['CV_R2']:.5f} | "
        f"MAE={ensemble_cv_metrics['CV_MAE']:.4f} | "
        f"RMSE={ensemble_cv_metrics['CV_RMSE']:.4f}"
    )

    # ------------------------- 4. Final test ----------------------------
    # The test split is first used here, after model selection and tuning.
    test_rows = []
    test_estimators = {}

    for model_name, estimator in baseline_estimators.items():
        test_estimators[f"baseline_{model_name.lower()}"] = estimator

    for model_name, estimator in tuned_estimators.items():
        fitted = clone(estimator)
        fitted.fit(X_train, y_train)
        test_estimators[f"tuned_{model_name.lower()}"] = fitted

    fitted_ensemble = clone(ensemble)
    fitted_ensemble.fit(X_train, y_train)
    test_estimators["weighted_blend"] = fitted_ensemble

    print("\nFinal held-out test evaluation")
    for artifact_key, estimator in test_estimators.items():
        predictions = estimator.predict(X_test)
        metrics = regression_metrics(y_test, predictions)
        model_label = (
            ENSEMBLE_NAME if artifact_key == "weighted_blend" else artifact_key
        )
        test_rows.append(
            {
                "Model": model_label,
                "ArtifactKey": artifact_key,
                **metrics,
            }
        )
        print(
            f"  {model_label}: R²={metrics['R2']:.5f}, "
            f"MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}"
        )

    # Persist evaluation tables and the selected hyperparameters.
    _save_csv(baseline_cv_rows, outputs_dir / "baseline_cv_results.csv")
    _save_csv(tuned_cv_rows, outputs_dir / "tuned_cv_results.csv")
    _save_csv(ensemble_cv_rows, outputs_dir / "ensemble_cv_results.csv")
    _save_csv(test_rows, outputs_dir / "test_results.csv")
    _save_csv(
        baseline_cv_rows + tuned_cv_rows + ensemble_cv_rows,
        outputs_dir / "cv_comparison.csv",
    )
    with (outputs_dir / "tuning_results.json").open("w", encoding="utf-8") as file:
        json.dump(tuning_json, file, indent=2)

    # ------------------------- 5. Deploy artifacts ----------------------
    # Once the test evaluation is complete, refit the selected model versions
    # on all available labelled rows for the final inference artifacts.
    deploy_models = {}
    for model_name in BASELINE_MODEL_ORDER:
        estimator = build_regression_pipeline(
            model_name,
            numeric_columns,
            categorical_columns,
            stage="baseline",
        )
        estimator.fit(X, y)
        deploy_models[f"baseline_{model_name.lower()}"] = estimator

    for model_name in TUNED_MODEL_ORDER:
        estimator = clone(tuned_estimators[model_name])
        estimator.fit(X, y)
        deploy_models[f"tuned_{model_name.lower()}"] = estimator

    deployed_tuned = {
        model_name: deploy_models[f"tuned_{model_name.lower()}"]
        for model_name in TUNED_MODEL_ORDER
    }
    deployed_ensemble = build_weighted_ensemble(deployed_tuned)
    deployed_ensemble.fit(X, y)
    deploy_models["weighted_blend"] = deployed_ensemble

    # Store individual artifacts for convenience and one combined bundle for
    # the inference module.
    for artifact_key, estimator in deploy_models.items():
        artifact_file = artifacts_dir / f"{artifact_key}.joblib"
        joblib.dump(estimator, artifact_file)
        print(f"Saved {artifact_file}")

    joblib.dump(deploy_models, artifacts_dir / "all_adr_models.joblib")

    metadata = {
        "target": TARGET_COLUMN,
        "data_file": str(data_path),
        "rows_after_target_cleaning": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "zero_drop_fraction": float(zero_drop_fraction),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_splits": CV_SPLITS,
        "numeric_features": numeric_columns,
        "categorical_features": categorical_columns,
        "baseline_models": list(BASELINE_MODEL_ORDER),
        "tuned_models": list(TUNED_MODEL_ORDER),
        "ensemble_name": ENSEMBLE_NAME,
        "ensemble_weights": ENSEMBLE_WEIGHTS,
        "tuning": tuning_json,
    }
    with (artifacts_dir / "adr_regression_metadata.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(_json_safe(metadata), file, indent=2)

    elapsed = time.perf_counter() - run_started
    print(f"\nCompleted ADR regression workflow in {elapsed / 60:.1f} minutes.")
    print(f"Evaluation outputs: {outputs_dir}")
    print(f"Inference artifacts: {artifacts_dir}")

    return {
        "baseline_cv": baseline_cv_rows,
        "tuned_cv": tuned_cv_rows,
        "ensemble_cv": ensemble_cv_rows,
        "test": test_rows,
        "artifacts": deploy_models,
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the hotel ADR regression models")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="H2 CSV path. Defaults to data/H2_cleaned_no_duplicates.csv when available.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "regression",
    )
    parser.add_argument(
        "--zero-drop-fraction",
        type=float,
        default=0.9,
        help="Fraction of ADR==0 rows to drop; 0.9 reproduces the notebook's executed code.",
    )
    args = parser.parse_args()

    data_path = args.data.expanduser().resolve() if args.data else resolve_default_dataset(PROJECT_ROOT)
    artifacts_dir = args.artifacts_dir.expanduser().resolve()
    outputs_dir = args.outputs_dir.expanduser().resolve()

    run_training(
        data_path,
        artifacts_dir,
        outputs_dir,
        zero_drop_fraction=args.zero_drop_fraction,
    )


if __name__ == "__main__":
    main()
