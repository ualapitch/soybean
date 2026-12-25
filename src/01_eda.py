import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from common import load_project_data, TRAITS, RESULTS_DIR, save_table, save_figure

def main():
    dosage, line_id, snps, ph = load_project_data()

    print("Размер матрицы генотипов:", dosage.shape)
    print("Число семей:", ph["family"].nunique())
    imputed_fraction = float((dosage != np.round(dosage)).mean())
    print(f"Доля дробных (восстановленных) значений: {imputed_fraction:.4f}")

    desc = ph[TRAITS].describe().T
    save_table(desc, "phenotype_descriptive_statistics.csv")

    corr = ph[TRAITS].corr()
    save_table(corr, "phenotype_correlations.csv")

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
    ax.set_title("Корреляции между фенотипическими признаками")
    fig.tight_layout()
    save_figure(fig, "phenotype_correlation_heatmap.png")
    plt.close(fig)

    # Доля вариации признака, связанная с различиями средних между семьями.
    family_means = ph.groupby("family")[TRAITS].mean()
    family_share = family_means.std() / ph[TRAITS].std()
    family_share = family_share.rename("between_family_sd_over_total_sd").to_frame()
    save_table(family_share, "between_family_variation.csv")

    print("\nОписательная статистика:\n", desc.round(3))
    print("\nОтношение SD средних по семьям к общей SD:\n", family_share.round(3))

if __name__ == "__main__":
    main()
