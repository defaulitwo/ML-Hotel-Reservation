import os
import joblib
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, RobustScaler
from src.features.clustering_features import SEASON_MAP
from src.preprocessing.clustering_preprocess import BIN_COLS, CAT_COLS, COLS_TO_DROP

from src.preprocessing.clustering_preprocess import (
    NUM_COLS,
    build_clustering_feature_pipeline,
    load_clustering_data,
)

ARTIFACTS_DIR = "artifacts/clustering"
OUTPUTS_DIR = "outputs/clustering"


def save_summary(df, labels, filename):
    """Save real-unit cluster profile summary CSV."""
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    df_copy = df.copy()
    df_copy["cluster"] = labels
    summary = df_copy.groupby("cluster")[NUM_COLS].mean().round(2)
    summary["Count"] = df_copy["cluster"].value_counts()
    summary.to_csv(os.path.join(OUTPUTS_DIR, filename))
    return summary


def train_kmeans(df, X, top_9, k=4):
    feat_pipe = build_clustering_feature_pipeline(n_components=2)
    pipe = Pipeline([
        ("features", feat_pipe),
        ("kmeans", KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)),
    ])

    labels = pipe.fit_predict(X)
    X_pca = pipe.named_steps["features"].transform(X)

    sil = silhouette_score(X_pca, labels, sample_size=20000, random_state=42)
    db = davies_bouldin_score(X_pca, labels)

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump({
        "pipeline": pipe,
        "top_9_countries": top_9,
        "feature_columns": X.columns.tolist(),
    }, os.path.join(ARTIFACTS_DIR, "kmeans_tuned_bundle.joblib"))

    save_summary(df, labels, "kmeans_cluster_summary.csv")
    print(f"K-Means (k={k})       | Silhouette: {sil:.4f} | DB: {db:.4f} | Saved!")


def train_gmm(df, X, top_9, k=4):
    feat_pipe = build_clustering_feature_pipeline(n_components=2)
    pipe = Pipeline([
        ("features", feat_pipe),
        ("gmm", GaussianMixture(n_components=k, covariance_type="full", random_state=42)),
    ])

    pipe.fit(X)
    labels = pipe.predict(X)
    X_pca = pipe.named_steps["features"].transform(X)

    sil = silhouette_score(X_pca, labels, sample_size=20000, random_state=42)
    db = davies_bouldin_score(X_pca, labels)

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump({
        "pipeline": pipe,
        "top_9_countries": top_9,
        "feature_columns": X.columns.tolist(),
    }, os.path.join(ARTIFACTS_DIR, f"gmm_k{k}_tuned_bundle.joblib"))

    save_summary(df, labels, f"gmm_k{k}_cluster_summary.csv")
    print(f"GMM (k={k}, full)     | Silhouette: {sil:.4f} | DB: {db:.4f} | Saved!")


def train_agglomerative(df, X, top_9, k=4, sample_size=10000):
    # Stratified sample for O(N^2) Agglomerative training
    X_sample, _ = train_test_split(
        X, train_size=sample_size, stratify=X["Season"], random_state=42
    )

    feat_pipe = build_clustering_feature_pipeline(n_components=2)
    feat_pipe.fit(X)
    X_pca_sample = feat_pipe.transform(X_sample)
    X_pca_full = feat_pipe.transform(X)

    agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
    sample_labels = agg.fit_predict(X_pca_sample)

    sil = silhouette_score(X_pca_sample, sample_labels)
    db = davies_bouldin_score(X_pca_sample, sample_labels)

    # KNN enables real-time .predict() for new bookings in the Web App
    knn = KNeighborsClassifier(n_neighbors=10)
    knn.fit(X_pca_sample, sample_labels)

    webapp_pipe = Pipeline([
        ("features", feat_pipe),
        ("cluster_predictor", knn),
    ])

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump({
        "pipeline": webapp_pipe,
        "top_9_countries": top_9,
        "feature_columns": X.columns.tolist(),
    }, os.path.join(ARTIFACTS_DIR, f"agg_k{k}_tuned_bundle.joblib"))

    full_labels = knn.predict(X_pca_full)
    save_summary(df, full_labels, f"agg_k{k}_cluster_summary.csv")
    print(f"Agglomerative (k={k}) | Silhouette: {sil:.4f} | DB: {db:.4f} | Saved!")


def train_dbscan(df, X, top_9, eps=0.15, min_samples=38, csv_path="data/H2_cleaned.csv"):
    # Match clustering_preprocessing.ipynb: fit Yeo-Johnson on no-outlier rows (before dedup)
    df_base = pd.read_csv(csv_path)
    df_base["TotalNights"] = df_base["StaysInWeekendNights"] + df_base["StaysInWeekNights"]
    df_base["TotalGuests"] = (
        df_base["Adults"] + df_base["Children"].fillna(0) + df_base["Babies"]
    ).astype(int)
    df_no_out = df_base[
        (df_base["ADR"] >= 30) & (df_base["ADR"] < 235) &
        (df_base["StaysInWeekNights"] < 9) & (df_base["TotalNights"] < 14) &
        (df_base["TotalGuests"] < 5)
    ].copy()
    df_no_out["Season"] = df_no_out["ArrivalDateMonth"].str.strip().map(SEASON_MAP)
    df_no_out["Country"] = df_no_out["Country"].where(
        df_no_out["Country"].isna() | df_no_out["Country"].isin(top_9), other="Other"
    )
    X_no_out = df_no_out.drop(columns=COLS_TO_DROP)

    # Step 1: Yeo-Johnson fitted on no-outlier data (76,917 rows)
    yeo_step = ColumnTransformer(
        [("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("yeo", PowerTransformer(method="yeo-johnson")),
        ]), NUM_COLS)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    yeo_step.fit(X_no_out)
    X_gauss = yeo_step.transform(X)

    # Step 2: RobustScaler + OneHot_Drop1 + PCA(2) fitted on deduplicated data (51,215 rows)
    pca_step = Pipeline([
        ("prep", ColumnTransformer([
            ("num", RobustScaler(), NUM_COLS),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("enc", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
            ]), CAT_COLS),
            ("bin", SimpleImputer(strategy="most_frequent"), BIN_COLS),
        ])),
        ("pca", PCA(n_components=2, random_state=42)),
    ])
    X_pca = pca_step.fit_transform(X_gauss)

    # Step 3: Fit Tuned DBSCAN (eps=0.15, min_samples=38) -> 4 clean bands + noise (-1)
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X_pca)

    mask = labels != -1
    X_valid, labels_valid = X_pca[mask], labels[mask]
    n_clusters = len(set(labels_valid))
    noise_pct = (~mask).mean() * 100

    sil = silhouette_score(X_valid, labels_valid, sample_size=20000, random_state=42)
    db = davies_bouldin_score(X_valid, labels_valid)

    # Step 4: Fit 10-NN on non-noise points so the Web App can call .predict() in real time
    knn = KNeighborsClassifier(n_neighbors=10)
    knn.fit(X_valid, labels_valid)

    feat_pipe = Pipeline([("yeo", yeo_step), ("pca_step", pca_step)])
    webapp_pipe = Pipeline([("features", feat_pipe), ("cluster_predictor", knn)])

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump({
        "pipeline": webapp_pipe,
        "top_9_countries": top_9,
        "feature_columns": X.columns.tolist(),
    }, os.path.join(ARTIFACTS_DIR, "dbscan_tuned_bundle.joblib"))

    save_summary(df[mask], labels_valid, "dbscan_cluster_summary.csv")
    print(f"DBSCAN (eps={eps}, ms={min_samples}) | Clusters: {n_clusters} | Noise: {noise_pct:.1f}% | Silhouette: {sil:.4f} | DB: {db:.4f} | Saved!")
    
def run_all_clustering(csv_path="data/H2_cleaned.csv"):
    df, X, top_9 = load_clustering_data(csv_path)
    print(f"Loaded clustering data: {X.shape}\n")
    train_kmeans(df, X, top_9, k=4)
    train_gmm(df, X, top_9, k=4)
    train_gmm(df, X, top_9, k=5)
    train_agglomerative(df, X, top_9, k=4)
    train_agglomerative(df, X, top_9, k=5)
    train_dbscan(df, X, top_9, eps=0.15, min_samples=38)


if __name__ == "__main__":
    run_all_clustering()