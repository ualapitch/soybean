
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from umap import UMAP

from common import load_project_data, TRAITS, save_table, save_figure


def main():
    dosage, line_id, snps, ph = load_project_data()

    # Стандартизация SNP.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(dosage)

    # PCA на 30 компонентах.
    pca = PCA(n_components=30)
    scores = pca.fit_transform(X_scaled)

    variance = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(30)],
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_variance": np.cumsum(pca.explained_variance_ratio_),
    })
    save_table(variance, "pca_explained_variance.csv", index=False)

    # Вклад хромосом в PC1 и PC2.
    if "chrom" not in snps.columns:
        raise KeyError("В таблице SNP отсутствует столбец chrom.")

    chrom_loadings = []
    for i in range(2):
        load_sq = pd.Series(pca.components_[i] ** 2, index=snps.index)
        by_chrom = load_sq.groupby(snps["chrom"].astype(str)).sum()

        for chrom, value in by_chrom.items():
            chrom_loadings.append({
                "component": f"PC{i+1}",
                "chrom": chrom,
                "sum_squared_loadings": value
            })

    save_table(pd.DataFrame(chrom_loadings),
               "pca_chromosome_loadings.csv", index=False)

    # PCA: окраска по семействам.
    fig, ax = plt.subplots(figsize=(9, 6))

    for family in ph["family"].unique():
        mask = ph["family"].to_numpy() == family
        ax.scatter(scores[mask, 0], scores[mask, 1],
                   s=7, alpha=.65, label=str(family))

    ax.set(
        xlabel=f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}%)",
        ylabel=f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}%)",
        title="PCA: lines colored by family"
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left",
              fontsize=6, ncol=1)
    fig.tight_layout()
    save_figure(fig, "pca_pc1_pc2_by_family.png")
    plt.close(fig)

    # K-means на первых десяти компонентах.
    cluster_rows = []
    for k in (2, 4, 10, 20, 39):
        labels = KMeans(n_clusters=k, n_init=10, random_state=1).fit_predict(
            scores[:, :10]
        )
        cluster_rows.append({
            "k": k,
            "silhouette": silhouette_score(scores[:, :10], labels),
            "ARI_vs_family": adjusted_rand_score(ph["family"], labels),
        })

    cluster_table = pd.DataFrame(cluster_rows)
    save_table(cluster_table, "kmeans_cluster_metrics.csv", index=False)
    print(cluster_table.round(3))

    # UMAP на первых 30 PCA-компонентах.
    embedding = UMAP(n_neighbors=25, min_dist=0.4, random_state=1).fit_transform(
        scores[:, :30]
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        embedding[:, 0], embedding[:, 1],
        c=pd.factorize(ph["family"])[0], s=4, cmap="tab20"
    )
    ax.set(title="UMAP: family", xlabel="UMAP1", ylabel="UMAP2")
    fig.colorbar(scatter, ax=ax, label="Family code")
    fig.tight_layout()
    save_figure(fig, "umap_by_family.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        embedding[:, 0], embedding[:, 1],
        c=ph["protein_pct"], s=4, cmap="viridis"
    )
    ax.set(title="UMAP: protein content",
           xlabel="UMAP1", ylabel="UMAP2")
    fig.colorbar(scatter, ax=ax, label="Protein, %")
    fig.tight_layout()
    save_figure(fig, "umap_by_protein.png")
    plt.close(fig)

    # Дендрограмма фенотипических признаков.
    corr = ph[TRAITS].corr()
    distance = (1 - corr).clip(lower=0)
    distance_matrix = distance.to_numpy(copy=True)
    np.fill_diagonal(distance_matrix, 0)

    condensed = squareform(distance_matrix, checks=False)
    tree = linkage(condensed, method="average")

    fig, ax = plt.subplots(figsize=(10, 5))
    dendrogram(tree, labels=TRAITS, leaf_rotation=35,
               leaf_font_size=8, ax=ax)
    ax.set_ylabel("1 - Pearson r")
    ax.set_title("Clustering of phenotypic traits")
    fig.tight_layout()
    save_figure(fig, "trait_dendrogram.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
