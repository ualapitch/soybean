
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LassoCV
from sklearn.preprocessing import StandardScaler

from common import load_project_data, save_table, save_figure


def main():
    X, line_id, snps, ph = load_project_data()
    if not {"chrom", "pos"}.issubset(snps.columns):
        raise KeyError("Для карты SNP необходимы столбцы chrom и pos.")

    snps = snps.reset_index(drop=True).copy()
    chrom_num = snps["chrom"].astype(str).str.extract(r"Gm(\d+)", expand=False)

    if chrom_num.isna().any():
        raise ValueError("Не удалось извлечь номер хромосомы из snps['chrom'].")

    chrom_num = chrom_num.astype(int)
    combined = snps.copy()

    # Смещения хромосом с учётом их длины.
    lengths = snps.groupby(chrom_num)["pos"].max() / 1e6
    offsets = {}
    centers = []
    current = 0
    gap = 5

    for chrom in sorted(lengths.index):
        offsets[chrom] = current
        centers.append(current + lengths.loc[chrom] / 2)
        current += lengths.loc[chrom] + gap

    x_pos = snps["pos"].to_numpy(dtype=float) / 1e6 + chrom_num.map(offsets).to_numpy()

    for trait in ("protein_pct", "oil_pct"):
        y = ph[trait].to_numpy(dtype=float)

        rf = RandomForestRegressor(
            n_estimators=250, min_samples_leaf=3, max_features="sqrt",
            random_state=1, n_jobs=-1
        ).fit(X, y)

        X_scaled = StandardScaler().fit_transform(X)
        alpha_max = np.abs(X_scaled.T @ (y - y.mean())).max() / len(y)
        alpha_grid = np.logspace(-2, 0, 8) * alpha_max

        lasso_cv = LassoCV(
            alphas=alpha_grid, cv=3, max_iter=10000,
            random_state=1, n_jobs=-1
        ).fit(X_scaled, y)
        lasso = Lasso(alpha=lasso_cv.alpha_, max_iter=10000).fit(X_scaled, y)

        combined[f"{trait}_rf_importance"] = rf.feature_importances_
        combined[f"{trait}_lasso_coef"] = lasso.coef_

        print(f"{trait}: LASSO оставил {np.count_nonzero(lasso.coef_)} SNP из {len(snps)}")

        top = combined.nlargest(10, f"{trait}_rf_importance")[
            ["chrom", "pos", f"{trait}_rf_importance", f"{trait}_lasso_coef"]
        ]
        save_table(top, f"top10_snps_{trait}.csv", index=False)

        fig, ax = plt.subplots(figsize=(13, 5))
        ax.scatter(x_pos, rf.feature_importances_, s=8, c=chrom_num % 2, cmap="tab10")
        ax.set_yscale("log")
        ax.set_xlabel("Хромосома")
        ax.set_ylabel("Random Forest feature importance")
        ax.set_title(f"Распределение важности SNP: {trait}")
        ax.set_xticks(centers)
        ax.set_xticklabels(sorted(lengths.index))
        ax.set_xlim(0, current - gap)
        fig.tight_layout()
        save_figure(fig, f"genome_snp_importance_{trait}.png")
        plt.close(fig)

    save_table(combined, "all_snp_effects.csv", index=False)


if __name__ == "__main__":
    main()