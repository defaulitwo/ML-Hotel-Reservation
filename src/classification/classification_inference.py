import joblib
import pandas as pd

from src.classification.classification_features import ART_DIR, clean_features

DEFAULT_MODEL = "xgboost_tuned.joblib"


def load_model(model_file: str = DEFAULT_MODEL):
    """Load a saved classification pipeline from artifacts/classification/."""
    path = ART_DIR / model_file
    if not path.exists():
        raise FileNotFoundError(f"Saved model not found: {path}. Run tuning first.")
    return joblib.load(path)


def predict_booking(booking: dict, model_file: str = DEFAULT_MODEL) -> dict:
    """Predict IsCanceled (0/1) and probability for a single booking dict."""
    pipe = load_model(model_file)
    row_df = clean_features(pd.DataFrame([booking]))
    pred = int(pipe.predict(row_df)[0])
    prob = float(pipe.predict_proba(row_df)[0, 1])
    return {
        "model": model_file,
        "prediction": pred,
        "label": "Canceled" if pred == 1 else "Not Canceled",
        "cancel_probability": round(prob, 4),
    }