"""
Module 1 — Player Segmentation
Uses K-Means clustering to discover player archetypes from raw stats.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import joblib, os

OUTPUT_DIR = "outputs/segmentation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURES = ["avg_kd", "avg_accuracy", "avg_session", "win_rate",
            "avg_damage", "avg_hs_rate", "avg_loss_streak"]

CLUSTER_NAMES = {
    0: "Casual",
    1: "Aggressive",
    2: "Strategic",
    3: "Competitive",
}


# ─── 1. Load & scale ─────────────────────────────────────────────────────────
def load_and_scale(path="data/player_stats.csv"):
    df = pd.read_csv(path)
    X  = df[FEATURES].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, f"{OUTPUT_DIR}/scaler.pkl")
    return df, X_scaled


# ─── 2. Elbow + silhouette ────────────────────────────────────────────────────
def find_optimal_k(X_scaled, k_range=range(2, 9)):
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(list(k_range), inertias, "bo-", linewidth=2)
    axes[0].set_title("Elbow Method", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].axvline(x=4, color="red", linestyle="--", label="Chosen k=4")
    axes[0].legend()

    axes[1].plot(list(k_range), silhouettes, "go-", linewidth=2)
    axes[1].set_title("Silhouette Scores", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/elbow_silhouette.png", dpi=150)
    plt.close()
    print("   💾 elbow_silhouette.png saved")


# ─── 3. Fit final model ───────────────────────────────────────────────────────
def fit_kmeans(X_scaled, k=4):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    joblib.dump(km, f"{OUTPUT_DIR}/kmeans_model.pkl")
    return labels, km


# ─── 4. Cluster profile heatmap ───────────────────────────────────────────────
def plot_cluster_profiles(df):
    profile = df.groupby("cluster_name")[FEATURES].mean()
    # Normalise 0-1 for heatmap readability
    profile_norm = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(profile_norm, annot=profile.round(2), fmt=".2f",
                cmap="YlOrRd", linewidths=0.5, ax=ax,
                cbar_kws={"label": "Normalised Score"})
    ax.set_title("Player Cluster Profiles", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/cluster_profiles.png", dpi=150)
    plt.close()
    print("   💾 cluster_profiles.png saved")


# ─── 5. PCA scatter ───────────────────────────────────────────────────────────
def plot_pca_scatter(X_scaled, labels_named):
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    var = pca.explained_variance_ratio_

    palette = {"Casual": "#4C72B0", "Competitive": "#DD8452",
               "Aggressive": "#55A868", "Strategic": "#C44E52"}

    fig, ax = plt.subplots(figsize=(9, 6))
    for name, color in palette.items():
        mask = labels_named == name
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   label=name, c=color, alpha=0.55, s=18)

    ax.set_xlabel(f"PC1 ({var[0]:.1%} variance)", fontsize=11)
    ax.set_ylabel(f"PC2 ({var[1]:.1%} variance)", fontsize=11)
    ax.set_title("Player Segmentation — PCA View", fontsize=14, fontweight="bold")
    ax.legend(title="Cluster", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/pca_scatter.png", dpi=150)
    plt.close()
    print("   💾 pca_scatter.png saved")


# ─── 6. Cluster distribution bar ─────────────────────────────────────────────
def plot_distribution(df):
    counts = df["cluster_name"].value_counts()
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values, color=colors[:len(counts)], edgecolor="white")
    ax.bar_label(bars, padding=4, fontsize=11, fontweight="bold")
    ax.set_title("Player Distribution Across Clusters", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Players")
    ax.set_ylim(0, counts.max() * 1.15)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/cluster_distribution.png", dpi=150)
    plt.close()
    print("   💾 cluster_distribution.png saved")


# ─── Main ─────────────────────────────────────────────────────────────────────
def run():
    print("\n🔵 MODULE 1 — Player Segmentation")
    df, X_scaled = load_and_scale()

    print("   Finding optimal k …")
    find_optimal_k(X_scaled)

    print("   Fitting K-Means (k=4) …")
    labels, km = fit_kmeans(X_scaled)

    # Map numeric cluster → readable name based on centroid stats
    centroids = pd.DataFrame(km.cluster_centers_, columns=FEATURES)
    order = centroids["avg_kd"].argsort().values          # low → high KD
    name_map = {int(order[i]): list(CLUSTER_NAMES.values())[i] for i in range(4)}

    df["cluster"]      = labels
    df["cluster_name"] = df["cluster"].map(name_map)
    df.to_csv(f"{OUTPUT_DIR}/player_clusters.csv", index=False)

    sil = silhouette_score(X_scaled, labels)
    print(f"   Silhouette score: {sil:.4f}")

    plot_cluster_profiles(df)
    plot_pca_scatter(X_scaled, df["cluster_name"])
    plot_distribution(df)

    print("   ✅ Segmentation complete — results in outputs/segmentation/")
    return df


if __name__ == "__main__":
    run()