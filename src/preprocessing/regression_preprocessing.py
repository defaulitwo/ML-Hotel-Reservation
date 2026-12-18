"""Preprocessing constructors for the selected ADR regressors.

Baseline preprocessing follows the best preprocessor selected for each model
in the notebook. The tuned models all use the notebook's compact Ordinal setup.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, TargetEncoder

from src.regression.models import build_regressor

BASELINE_MODEL_ORDER = ("XGBoost", "LightGBM", "CatBoost")
TUNED_MODEL_ORDER = ("LightGBM", "XGBoost", "CatBoost")


def _numeric_pipeline(use_standard_scaler: bool) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if use_standard_scaler:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def _categorical_pipeline(encoder) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encoder", encoder),
        ]
    )


def build_regression_preprocessor(
    model_name: str,
    numeric_columns: list[str],
    categorical_columns: list[str],
    *,
    stage: str,
) -> ColumnTransformer:
    """Build a data-type-aware preprocessing transformer.

    ``stage='baseline'`` reproduces the notebook's selected baseline
    preprocessors:
      - LightGBM: median imputation + StandardScaler + TargetEncoder.
      - XGBoost/CatBoost: median imputation + OrdinalEncoder.

    ``stage='tuned'`` uses median imputation + OrdinalEncoder for all three.
    """
    if model_name not in BASELINE_MODEL_ORDER:
        raise ValueError(f"Unsupported ADR model: {model_name}")
    if stage not in {"baseline", "tuned"}:
        raise ValueError("stage must be either 'baseline' or 'tuned'")

    use_target_encoding = stage == "baseline" and model_name == "LightGBM"
    use_scaling = use_target_encoding

    if use_target_encoding:
        encoder = TargetEncoder(target_type="continuous", random_state=42)
    else:
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )

    transformers = []
    if numeric_columns:
        transformers.append(
            ("numeric", _numeric_pipeline(use_scaling), numeric_columns)
        )
    if categorical_columns:
        transformers.append(
            ("categorical", _categorical_pipeline(encoder), categorical_columns)
        )
    if not transformers:
        raise ValueError("No numeric or categorical features were supplied")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_regression_pipeline(
    model_name: str,
    numeric_columns: list[str],
    categorical_columns: list[str],
    *,
    stage: str,
) -> Pipeline:
    """Create a complete preprocessing + estimator pipeline."""
    preprocessor = build_regression_preprocessor(
        model_name,
        numeric_columns,
        categorical_columns,
        stage=stage,
    )
    return Pipeline(
        [
            ("prep", preprocessor),
            ("model", build_regressor(model_name)),
        ]
    )
