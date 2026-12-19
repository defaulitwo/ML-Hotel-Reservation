import os
import time
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split

from src.preprocessing.clustering_preprocess import (
    build_clustering_feature_pipeline,
    load_clustering_data,
)

OUTPUTS_DIR = "outputs/clustering"


def run_clustering_tuning(csv_path="data/H2_cleaned.csv"):
    """Run hyperparameter tuning for K-Means, GMM, and Agglomerative and save results CSV."""
    _, X, _ = load_clustering_data(csv_path)

    # Transform full data into 2D PCA space (Yeo-Johnson + RobustScaler + OneHot_Drop1)
    feat_pipe = build_clustering_feature_pipeline(n_components=2)
    X_pca = feat_pipe.fit_transform(X)

    # 10,000-row stratified sample for Agglomerative
    X_sample, _ = train_test_split(X, train_size=10000, stratify=X["Season"], random_state=42)
    X_pca_sample = feat_pipe.transform(X_sample)

    results = []

    # 1. Tune K-Means (k = 3..6)
    for k in [3, 4, 5, 6]:
        t0 = time.time()
        km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
        labels = km.fit_predict(X_pca)
        elapsed = round(time.time() - t0, 2)

        results.append({
            "Algorithm": "K-Means",
            "Params": f"k={k}, init=k-means++, PCA=2",
            "MinSize": int(pd.Series(labels).value_counts().min()),
            "Silhouette": round(silhouette_score(X_pca, labels, sample_size=20000, random_state=42), 4),
            "Davies_Bouldin": round(davies_bouldin_score(X_pca, labels), 4),
            "TrainTime_s": elapsed,
        })

    # 2. Tune GMM (covariance_type x k)
    for cov in ["full", "tied", "diag", "spherical"]:
        for k in [3, 4, 5, 6]:
            t0 = time.time()
            gmm = GaussianMixture(n_components=k, covariance_type=cov, random_state=42)
            labels = gmm.fit_predict(X_pca)
            elapsed = round(time.time() - t0, 2)

            results.append({
                "Algorithm": "GMM",
                "Params": f"k={k}, cov={cov}, PCA=2",
                "MinSize": int(pd.Series(labels).value_counts().min()),
                "Silhouette": round(silhouette_score(X_pca, labels, sample_size=20000, random_state=42), 4),
                "Davies_Bouldin": round(davies_bouldin_score(X_pca, labels), 4),
                "TrainTime_s": elapsed,
            })

    # 3. Tune Agglomerative (linkage x k on 10,000-row sample)
    for link in ["ward", "complete", "average"]:
        for k in [3, 4, 5, 6]:
            t0 = time.time()
            agg = AgglomerativeClustering(n_clusters=k, linkage=link)
            labels = agg.fit_predict(X_pca_sample)
            elapsed = round(time.time() - t0, 2)

            results.append({
                "Algorithm": "Agglomerative",
                "Params": f"k={k}, linkage={link}, PCA=2 (10k sample)",
                "MinSize": int(pd.Series(labels).value_counts().min()),
                "Silhouette": round(silhouette_score(X_pca_sample, labels), 4),
                "Davies_Bouldin": round(davies_bouldin_score(X_pca_sample, labels), 4),
                "TrainTime_s": elapsed,
            })

    # 4. Tune DBSCAN (eps x min_samples on 2D PCA)
    for eps in [0.12, 0.15, 0.18]:
        for ms in [25, 30, 38]:
            t0 = time.time()
            dbscan = DBSCAN(eps=eps, min_samples=ms)
            labels = dbscan.fit_predict(X_pca)
            elapsed = round(time.time() - t0, 2)

            mask = labels != -1
            X_valid = X_pca[mask]
            labels_valid = labels[mask]
            n_clusters = len(set(labels_valid))
            if n_clusters < 2:
                continue

            noise_pct = (~mask).mean() * 100
            try:
                sil = silhouette_score(X_valid, labels_valid, sample_size=20000, random_state=42)
            except ValueError:
                sil = silhouette_score(X_valid, labels_valid)

            results.append({
                "Algorithm": "DBSCAN",
                "Params": f"eps={eps}, min_samples={ms}, clusters={n_clusters}, noise={noise_pct:.1f}%",
                "MinSize": int(pd.Series(labels_valid).value_counts().min()),
                "Silhouette": round(sil, 4),
                "Davies_Bouldin": round(davies_bouldin_score(X_valid, labels_valid), 4),
                "TrainTime_s": elapsed,
            })
    
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    df_results = pd.DataFrame(results)
    out_path = os.path.join(OUTPUTS_DIR, "clustering_tuning_results.csv")
    df_results.to_csv(out_path, index=False)

    print(f"Saved {len(df_results)} tuning runs to {out_path}\n")
    print(df_results.to_string(index=False))
    return df_results


if __name__ == "__main__":
    run_clustering_tuning()