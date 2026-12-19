import joblib
import pandas as pd

from src.features.classification_features import ART_DIR, clean_features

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

if __name__ == "__main__":
    sample_booking = {
        "LeadTime": 45,
        "ArrivalDateWeekNumber": 28,
        "ArrivalDateDayOfMonth": 15,
        "StaysInWeekendNights": 1,
        "StaysInWeekNights": 2,
        "Adults": 2,
        "Children": 0,
        "Babies": 0,
        "PreviousCancellations": 0,
        "PreviousBookingsNotCanceled": 0,
        "DaysInWaitingList": 0,
        "ADR": 125.0,
        "ArrivalDateMonth": "July",
        "Meal": "BB",
        "Country": "PRT",
        "MarketSegment": "Online TA",
        "DistributionChannel": "TA/TO",
        "ReservedRoomType": "A",
        "DepositType": "No Deposit",
        "CustomerType": "Transient",
        "Agent": "9",
        "IsRepeatedGuest": 0,
        "HasCompany": 0,
    }
    print(predict_booking(sample_booking))