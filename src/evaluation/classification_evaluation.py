import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from src.features.classification_features import ART_DIR, OUT_DIR, load_and_split


def load_tuned_models() -> dict:
    """Load all saved *_tuned.joblib pipelines from artifacts/classification/."""
    models = {}
    for path in sorted(ART_DIR.glob("*_tuned.joblib")):
        name = path.stem.replace("_tuned", "")
        models[name] = joblib.load(path)
    return models


def evaluate_on_test(models: dict = None, X_test=None, y_test=None) -> pd.DataFrame:
    """Evaluate tuned models on the holdout test set and save metrics + confusion matrices."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if models is None:
        models = load_tuned_models()
    if X_test is None or y_test is None:
        _, X_test, _, y_test = load_and_split()

    rows = {}
    for name, pipe in models.items():
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        rows[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob),
        }

    test_df = pd.DataFrame(rows).T.round(4)
    test_df.to_csv(OUT_DIR / "final_test_results.csv")

    # Save confusion matrix grid
    n = len(models)
    cols = min(3, n)
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(5 * cols, 4 * rows_n))
    axes_list = axes.flat if n > 1 else [axes]
    for ax, (name, pipe) in zip(axes_list, models.items()):
        ConfusionMatrixDisplay.from_estimator(
            pipe, X_test, y_test, ax=ax, display_labels=["Not Canceled", "Canceled"],
            cmap="Blues", colorbar=False,
        )
        ax.set_title(name)
    for ax in list(axes_list)[n:]:
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return test_df


def load_saved_reports() -> dict:
    """Load saved CSV/JSON results for display in CLI/GUI without retraining."""
    reports = {}
    for fname in ["baseline_vs_tuned.csv", "final_test_results.csv", "pca_lda_results.csv"]:
        p = OUT_DIR / fname
        if p.exists():
            reports[fname] = pd.read_csv(p)
    params_path = OUT_DIR / "best_params.json"
    if params_path.exists():
        with open(params_path) as f:
            reports["best_params.json"] = json.load(f)
    return reports

if __name__ == "__main__":
    print(evaluate_on_test())