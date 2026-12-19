import os
import time
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.inference.clustering_inference import load_clustering_bundle

from src.preprocessing.clustering_preprocess import (
    BIN_COLS,
    CAT_COLS,
    NUM_COLS,
    build_clustering_feature_pipeline,
    load_clustering_data,
)

OUTPUTS_DIR = "outputs/clustering"


def build_baseline_preprocess():
    """Untuned baseline preprocessing: StandardScaler + OneHotEncoder (no PCA)."""
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_COLS),
        ("bin", SimpleImputer(strategy="most_frequent"), BIN_COLS),
    ])


def evaluate_clustering(csv_path="data/H2_cleaned.csv"):
    """Compare baseline (untuned) vs tuned clustering models and save CSV."""
    _, X, _ = load_clustering_data(csv_path)

    # Stratified 10,000-row sample for Agglomerative
    X_sample, _ = train_test_split(X, train_size=10000, stratify=X["Season"], random_state=42)

    # Baseline (36D, no PCA) vs Tuned (2D PCA)
    base_pipe = build_baseline_preprocess()
    X_base = base_pipe.fit_transform(X)
    X_base_sample = base_pipe.transform(X_sample)

    tuned_pipe = build_clustering_feature_pipeline(n_components=2)
    X_tuned = tuned_pipe.fit_transform(X)
    X_tuned_sample = tuned_pipe.transform(X_sample)
    X_dbscan_tuned = load_clustering_bundle("dbscan")[0]["pipeline"].named_steps["features"].transform(X)

    runs = [
        # --- Baselines (untuned defaults, no PCA) ---
        ("K-Means", "Baseline", "Standard+OHE (no PCA)", "k=8 (default)", X_base, KMeans(random_state=42), 20000),
        ("GMM", "Baseline", "Standard+OHE (no PCA)", "k=4, cov=diag", X_base, GaussianMixture(n_components=4, covariance_type="diag", random_state=42), 20000),
        ("Agglomerative", "Baseline", "Standard+OHE (no PCA, 10k)", "k=2, ward (default)", X_base_sample, AgglomerativeClustering(), None),
        ("DBSCAN", "Baseline", "Standard+OHE (no PCA)", "eps=0.2, min_samples=10", X_base, DBSCAN(eps=0.2, min_samples=10), 20000),

        # --- Tuned models (Yeo-Johnson + RobustScaler + OHE_Drop1 + PCA=2) ---
        ("K-Means", "Tuned", "Yeo+Robust+OHE_Drop1+PCA(2)", "k=4, k-means++, n_init=20", X_tuned, KMeans(n_clusters=4, init="k-means++", n_init=20, random_state=42), 20000),
        ("GMM", "Tuned", "Yeo+Robust+OHE_Drop1+PCA(2)", "k=4, cov=full", X_tuned, GaussianMixture(n_components=4, covariance_type="full", random_state=42), 20000),
        ("GMM", "Tuned", "Yeo+Robust+OHE_Drop1+PCA(2)", "k=5, cov=full", X_tuned, GaussianMixture(n_components=5, covariance_type="full", random_state=42), 20000),
        ("Agglomerative", "Tuned", "Yeo+Robust+OHE_Drop1+PCA(2), 10k", "k=4, ward", X_tuned_sample, AgglomerativeClustering(n_clusters=4, linkage="ward"), None),
        ("Agglomerative", "Tuned", "Yeo+Robust+OHE_Drop1+PCA(2), 10k", "k=5, ward", X_tuned_sample, AgglomerativeClustering(n_clusters=5, linkage="ward"), None),
        ("DBSCAN", "Tuned", "Yeo+Robust+OHE_Drop1+PCA(2)", "eps=0.15, min_samples=38 (4 clusters)", X_dbscan_tuned, DBSCAN(eps=0.15, min_samples=38), 20000),
    ]

    rows = []
    for algo, stage, prep, params, X_mat, model, sil_sample in runs:
        t0 = time.time()
        labels = model.fit_predict(X_mat)
        elapsed = round(time.time() - t0, 2)

        # Filter out noise (-1) for DBSCAN; does nothing for other algorithms
        mask = labels != -1
        X_eval, labels_eval = X_mat[mask], labels[mask]

        sil = silhouette_score(X_eval, labels_eval, sample_size=sil_sample, random_state=42)
        db = davies_bouldin_score(X_eval, labels_eval)
        min_sz = int(pd.Series(labels_eval).value_counts().min())

        rows.append({
            "Algorithm": algo,
            "Stage": stage,
            "Preprocessing": prep,
            "Hyperparameters": params,
            "MinSize": min_sz,
            "Silhouette": round(sil, 4),
            "Davies_Bouldin": round(db, 4),
            "TrainTime_s": elapsed,
        })

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    df_eval = pd.DataFrame(rows)
    out_path = os.path.join(OUTPUTS_DIR, "clustering_baseline_vs_tuned.csv")
    df_eval.to_csv(out_path, index=False)

    print(f"Saved baseline vs tuned comparison to {out_path}\n")
    print(df_eval.to_string(index=False))
    return df_eval


if __name__ == "__main__":
    evaluate_clustering()