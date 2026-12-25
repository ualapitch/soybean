import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from common import load_project_data, save_table
from importlib.util import spec_from_file_location

# Импортируем фабрику моделей и функции из предыдущего скрипта.
spec = spec_from_file_location(
    "prediction_module", __file__.replace("05_validation.py", "03_prediction.py")
)
prediction_module = spec.loader.load_module()
make_models = prediction_module.make_models
select_lasso_alpha = prediction_module.select_lasso_alpha
cross_validated_predictions = prediction_module.cross_validated_predictions

def evaluate_trait(X, y, groups, trait):
    alpha = select_lasso_alpha(X, y)
    models = make_models(alpha)
    rows = []

    random_cv = KFold(n_splits=5, shuffle=True, random_state=1)
    family_cv = GroupKFold(n_splits=5)

    for name, model in models.items():
        for validation_name, splitter, group_values in (
            ("random_5fold", random_cv, None),
            ("leave_family_out", family_cv, groups),
        ):
            pred = cross_validated_predictions(
                model, X, y, splitter, groups=group_values
            )
            rows.append({
                "trait": trait,
                "validation": validation_name,
                "model": name,
                "R2": r2_score(y, pred),
                "MAE": mean_absolute_error(y, pred),
                "RMSE": mean_squared_error(y, pred) ** 0.5,
                "lasso_alpha": alpha,
            })
    return rows

def main():
    X, line_id, snps, ph = load_project_data()
    results = []
    for trait in ("protein_pct", "oil_pct", "yield_kg_per_ha"):
        y = ph[trait].to_numpy(dtype=float)
        results.extend(evaluate_trait(X, y, ph["family"].to_numpy(), trait))

    df = pd.DataFrame(results)
    save_table(df, "all_validation_metrics.csv", index=False)
    pivot = df.pivot_table(
        index=["trait", "model"], columns="validation",
        values=["R2", "MAE", "RMSE"]
    )
    pivot.columns = ["_".join(col) for col in pivot.columns]
    save_table(pivot.reset_index(), "validation_metrics_comparison.csv", index=False)
    print(df.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
