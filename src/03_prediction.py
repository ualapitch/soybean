import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LassoCV, RidgeCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from common import load_project_data, RESULTS_DIR, save_table, save_figure

RANDOM_STATE = 1

def make_models(alpha):
    return {
        "Ridge": make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=np.logspace(0, 5, 12))
        ),
        "LASSO": make_pipeline(
            StandardScaler(),
            Lasso(alpha=alpha, max_iter=10000)
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=250, min_samples_leaf=3, max_features="sqrt",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.5,
            random_state=RANDOM_STATE, n_jobs=-1,
            objective="reg:squarederror"
        ),
    }

def select_lasso_alpha(X, y):
    # Сетка относительно alpha_max, как указано в методичке.
    X_scaled = StandardScaler().fit_transform(X)
    alpha_max = np.abs(X_scaled.T @ (y - y.mean())).max() / len(y)
    cv3 = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = LassoCV(
        alphas=np.logspace(-2, 0, 8) * alpha_max,
        cv=cv3, max_iter=10000, n_jobs=-1
    )
    search.fit(X_scaled, y)
    return float(search.alpha_)

def cross_validated_predictions(model, X, y, splitter, groups=None):
    predictions = np.full(len(y), np.nan, dtype=float)
    splits = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for train_idx, test_idx in splits:
        model.fit(X[train_idx], y[train_idx])
        predictions[test_idx] = model.predict(X[test_idx])
    if np.isnan(predictions).any():
        raise RuntimeError("Не для всех объектов получены CV-предсказания.")
    return predictions

def main():
    X, line_id, snps, ph = load_project_data()
    all_results = []

    for trait in ("protein_pct", "oil_pct"):
        y = ph[trait].to_numpy(dtype=float)
        alpha = select_lasso_alpha(X, y)
        print(f"{trait}: выбран alpha LASSO = {alpha:.6g}")
        models = make_models(alpha)

        cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        trait_predictions = {}
        for name, model in models.items():
            pred = cross_validated_predictions(model, X, y, cv)
            trait_predictions[name] = pred
            all_results.append({
                "trait": trait, "validation": "random_5fold", "model": name,
                "R2": r2_score(y, pred),
                "MAE": mean_absolute_error(y, pred),
                "RMSE": mean_squared_error(y, pred) ** 0.5,
                "lasso_alpha": alpha,
            })

        # Лучшая модель по R2 для графика 80/20.
        best_name = max(
            [r for r in all_results if r["trait"] == trait],
            key=lambda row: row["R2"]
        )["model"]
        best_model = make_models(alpha)[best_name]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE
        )
        best_model.fit(X_train, y_train)
        test_pred = best_model.predict(X_test)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_test, test_pred, s=18, alpha=.65)
        low = min(y_test.min(), test_pred.min())
        high = max(y_test.max(), test_pred.max())
        ax.plot([low, high], [low, high], linestyle="--")
        ax.set(xlabel="Наблюдаемое значение", ylabel="Предсказанное значение",
               title=f"{trait}: {best_name}, тестовая выборка 20%")
        fig.tight_layout()
        save_figure(fig, f"observed_vs_predicted_{trait}.png")
        plt.close(fig)

    result_df = pd.DataFrame(all_results)
    save_table(result_df, "random_cv_prediction_metrics.csv", index=False)
    print(result_df.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
