from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# В задании указан предоставляемый преподавателем загрузчик.
# Добавляем scripts в путь импорта.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from load_data import load_genotypes
except ImportError as exc:
    raise ImportError(
        "Не найден scripts/load_data.py. Поместите файл загрузчика из задания "
        "в папку scripts/."
    ) from exc

TRAITS = [
    "protein_pct",
    "oil_pct",
    "yield_kg_per_ha",
    "height_cm",
    "maturity_days_r8",
    "seed_weight_g_per_100",
    "lodging_score",
]

def load_project_data():
    """Загружает генотипы и фенотипы, выравнивая строки по line_id."""
    genotype_path = DATA_DIR / "soybean_genotypes.npz"
    phenotype_path = DATA_DIR / "soybean_phenotypes.csv"

    if not genotype_path.exists():
        raise FileNotFoundError(f"Не найден файл: {genotype_path}")
    if not phenotype_path.exists():
        raise FileNotFoundError(f"Не найден файл: {phenotype_path}")

    dosage, line_id, snps = load_genotypes(str(genotype_path))
    dosage = np.asarray(dosage, dtype=np.float32)
    line_id = pd.Index(line_id, name="line_id")
    snps = pd.DataFrame(snps).copy()

    ph = pd.read_csv(phenotype_path).set_index("line_id")
    missing_ids = line_id.difference(ph.index)
    if len(missing_ids):
        raise ValueError(
            f"Для {len(missing_ids)} line_id нет фенотипов. "
            f"Примеры: {missing_ids[:5].tolist()}"
        )
    ph = ph.loc[line_id].copy()

    if dosage.shape[0] != len(ph):
        raise ValueError("Число строк генотипов и фенотипов не совпадает.")
    if dosage.shape[1] != len(snps):
        raise ValueError("Число SNP в матрице и таблице аннотаций не совпадает.")
    if "family" not in ph.columns:
        raise KeyError("В soybean_phenotypes.csv отсутствует столбец family.")

    return dosage, line_id, snps, ph

def save_table(df, filename, index=True):
    path = RESULTS_DIR / filename
    df.to_csv(path, index=index)
    print(f"Таблица сохранена: {path}")

def save_figure(fig, filename, dpi=180):
    path = RESULTS_DIR / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"Рисунок сохранён: {path}")
