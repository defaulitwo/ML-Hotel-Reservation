import os
import joblib
import pandas as pd

from src.preprocessing.clustering_preprocess import SEASON_MAP

ARTIFACTS_DIR = "artifacts/clustering"
OUTPUTS_DIR = "outputs/clustering"

MODEL_FILES = {
    "kmeans": ("kmeans_tuned_bundle.joblib", "kmeans_cluster_summary.csv"),
    "gmm_k4": ("gmm_k4_tuned_bundle.joblib", "gmm_k4_cluster_summary.csv"),
    "gmm_k5": ("gmm_k5_tuned_bundle.joblib", "gmm_k5_cluster_summary.csv"),
    "agg_k4": ("agg_k4_tuned_bundle.joblib", "agg_k4_cluster_summary.csv"),
    "agg_k5": ("agg_k5_tuned_bundle.joblib", "agg_k5_cluster_summary.csv"),
    "dbscan": ("dbscan_tuned_bundle.joblib", "dbscan_cluster_summary.csv"),
}


def load_clustering_bundle(model_name="kmeans"):
    """Load a saved clustering bundle from disk (never retrains)."""
    if model_name not in MODEL_FILES:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(MODEL_FILES.keys())}")

    bundle_file, summary_file = MODEL_FILES[model_name]
    bundle_path = os.path.join(ARTIFACTS_DIR, bundle_file)
    summary_path = os.path.join(OUTPUTS_DIR, summary_file)

    if not os.path.exists(bundle_path):
        raise FileNotFoundError(
            f"Artifact not found: {bundle_path}. Run `python -m src.clustering.train` first."
        )

    bundle = joblib.load(bundle_path)
    summary = pd.read_csv(summary_path, index_col="cluster") if os.path.exists(summary_path) else None
    return bundle, summary


def prepare_booking_input(booking: dict, top_9_countries: list, feature_columns: list) -> pd.DataFrame:
    """Convert a single raw H2 booking dict into a 1-row DataFrame matching training columns."""
    row = booking.copy()

    # Engineer TotalNights from original H2 columns if not provided
    if "TotalNights" not in row:
        row["TotalNights"] = int(row.get("StaysInWeekendNights", 0)) + int(row.get("StaysInWeekNights", 0))

    # Engineer TotalGuests from original H2 columns if not provided
    if "TotalGuests" not in row:
        row["TotalGuests"] = (
            int(row.get("Adults", 1)) + int(row.get("Children", 0) or 0) + int(row.get("Babies", 0))
        )

    # Engineer HasCompany from original Company column if not provided
    if "HasCompany" not in row:
        comp = str(row.get("Company", "")).strip()
        row["HasCompany"] = 0 if comp in ("", "0", "None", "NULL", "nan") else 1

    # Map ArrivalDateMonth -> Season if Season not provided
    if "Season" not in row and "ArrivalDateMonth" in row:
        row["Season"] = SEASON_MAP.get(str(row["ArrivalDateMonth"]).strip(), "Summer")

    # Map unseen/rare countries to 'Other' using the saved top-9 list
    country = row.get("Country")
    if pd.notna(country) and country not in top_9_countries:
        row["Country"] = "Other"

    df_row = pd.DataFrame([row])
    return df_row[feature_columns]


def predict_cluster(booking: dict, model_name="kmeans") -> dict:
    """Predict cluster ID (and probabilities if supported) for one raw H2 booking."""
    bundle, summary = load_clustering_bundle(model_name)
    pipeline = bundle["pipeline"]

    X_one = prepare_booking_input(
        booking,
        top_9_countries=bundle["top_9_countries"],
        feature_columns=bundle["feature_columns"],
    )

    cluster_id = int(pipeline.predict(X_one)[0])

    # GMM, Agglomerative (KNN), and DBSCAN (KNN) support probabilities; K-Means does not
    probs = None
    if hasattr(pipeline, "predict_proba"):
        probs = [round(float(p), 4) for p in pipeline.predict_proba(X_one)[0]]

    cluster_profile = summary.loc[cluster_id].to_dict() if summary is not None else None

    return {
        "model": model_name,
        "cluster": cluster_id,
        "probabilities": probs,
        "cluster_profile": cluster_profile,
    }


if __name__ == "__main__":
    sample_booking = {
        "LeadTime": 45,
        "ADR": 125.0,
        "StaysInWeekendNights": 1,
        "StaysInWeekNights": 2,
        "Adults": 2,
        "Children": 0,
        "Babies": 0,
        "TotalOfSpecialRequests": 1,
        "Meal": "BB",
        "Country": "PRT",
        "DistributionChannel": "TA/TO",
        "ReservedRoomType": "A",
        "ArrivalDateMonth": "July",
        "IsRepeatedGuest": 0,
        "Company": "",
    }

    for name in MODEL_FILES:
        res = predict_cluster(sample_booking, model_name=name)
        print(f"{name:7s} -> Cluster {res['cluster']} | Probs: {res['probabilities']}")