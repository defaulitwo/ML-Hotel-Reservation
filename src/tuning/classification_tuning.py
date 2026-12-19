import json
import time
import warnings
warnings.filterwarnings("ignore")

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.features.classification_features import ART_DIR, N_FOLDS, OUT_DIR, SEED, load_and_split
from src.preprocessing.classification_preprocessing import make_pipeline

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]
REFIT_METRIC = "f1"


def get_models(y_train=None):
    """Return dict of {name: (estimator, search_space, n_iter)}."""
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum()) if y_train is not None else 2.31
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, solver="liblinear", random_state=SEED),
            {"model__C": loguniform(1e-3, 1e2),
             "model__penalty": ["l1", "l2"],
             "model__class_weight": [None, "balanced"]},
            20,
        ),
        "decision_tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"model__max_depth": randint(3, 31),
             "model__min_samples_leaf": randint(1, 51),
             "model__min_samples_split": randint(2, 51),
             "model__criterion": ["gini", "entropy"],
             "model__class_weight": [None, "balanced"]},
            20,
        ),
        "random_forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"model__n_estimators": randint(100, 301),
             "model__max_depth": [None, 12, 20, 28, 36],
             "model__min_samples_leaf": randint(1, 11),
             "model__min_samples_split": randint(2, 21),
             "model__max_features": ["sqrt", "log2", 0.4],
             "model__class_weight": [None, "balanced_subsample"]},
            30,
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(random_state=SEED),
            {"model__learning_rate": loguniform(0.02, 0.25),
             "model__max_iter": randint(150, 501),
             "model__max_leaf_nodes": randint(20, 100),
             "model__max_depth": [None, 6, 8, 10, 12],
             "model__min_samples_leaf": randint(10, 81),
             "model__l2_regularization": loguniform(1e-3, 1e1),
             "model__class_weight": [None, "balanced"]},
            50,
        ),
        "xgboost": (
            XGBClassifier(tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=-1),
            {"model__n_estimators": randint(200, 701),
             "model__learning_rate": loguniform(0.015, 0.2),
             "model__max_depth": randint(4, 13),
             "model__min_child_weight": randint(1, 15),
             "model__subsample": uniform(0.7, 0.3),
             "model__colsample_bytree": uniform(0.6, 0.4),
             "model__reg_lambda": loguniform(1e-2, 10.0),
             "model__scale_pos_weight": [1.0, pos_weight]},
            50,
        ),
        "lightgbm": (
            LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1),
            {"model__n_estimators": randint(200, 701),
             "model__learning_rate": loguniform(0.015, 0.2),
             "model__num_leaves": randint(20, 160),
             "model__max_depth": [-1, 6, 8, 10, 12],
             "model__min_child_samples": randint(10, 81),
             "model__subsample": uniform(0.7, 0.3),
             "model__colsample_bytree": uniform(0.6, 0.4),
             "model__reg_lambda": loguniform(1e-2, 10.0),
             "model__class_weight": [None, "balanced"]},
            50,
        ),
    }


def run_tuning(selected_models=None):
    """Run baseline CV + RandomizedSearchCV tuning and save outputs & artifacts."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split()
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    models = get_models(y_train)
    if selected_models:
        models = {k: v for k, v in models.items() if k in selected_models}

    base_rows, tuned_rows, best_params, best_models = {}, {}, {}, {}

    for name, (model, space, n_iter) in models.items():
        # Baseline CV
        cv_res = cross_validate(make_pipeline(model), X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
        base_rows[name] = {
            **{m: cv_res[f"test_{m}"].mean() for m in SCORING},
            "f1_std": cv_res["test_f1"].std(),
            "time_s": cv_res["fit_time"].sum(),
        }
        print(f"[Baseline] {name}: F1={base_rows[name]['f1']:.4f}")

        # Tuned CV
        t0 = time.time()
        search = RandomizedSearchCV(
            make_pipeline(model), space, n_iter=n_iter, scoring=SCORING,
            refit=REFIT_METRIC, cv=cv, n_jobs=-1, random_state=SEED, verbose=1,
        )
        search.fit(X_train, y_train)
        i = search.best_index_
        tuned_rows[name] = {
            **{m: search.cv_results_[f"mean_test_{m}"][i] for m in SCORING},
            "f1_std": search.cv_results_["std_test_f1"][i],
            "time_s": time.time() - t0,
        }
        best_params[name] = {
            k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
            for k, v in search.best_params_.items()
        }
        best_models[name] = search.best_estimator_
        joblib.dump(search.best_estimator_, ART_DIR / f"{name}_tuned.joblib")
        print(f"[Tuned]    {name}: F1={tuned_rows[name]['f1']:.4f}")

    baseline_df = pd.DataFrame(base_rows).T.round(4).assign(config="baseline")
    tuned_df = pd.DataFrame(tuned_rows).T.round(4).assign(config="tuned")
    summary = pd.concat([baseline_df, tuned_df]).reset_index(names="model").sort_values(["model", "config"])
    summary.to_csv(OUT_DIR / "baseline_vs_tuned.csv", index=False)

    with open(OUT_DIR / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2, default=str)

    return summary, best_models, X_test, y_test

if __name__ == "__main__":
    summary, _, _, _ = run_tuning()
    print(summary)