"""
models.py
Week 4: Train XGBoost, CatBoost, and Stacking Ensemble.

Usage:
    python models.py

Outputs:
    models/xgboost_best.pkl       — best XGBoost model
    models/catboost_best.pkl      — best CatBoost model
    models/stacking.pkl           — Ridge stacking meta-model
    results/models_cv_results.csv — MAE comparison across models
    figures/models_comparison.png — bar chart
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")
os.makedirs("models",   exist_ok=True)
os.makedirs("results",  exist_ok=True)
os.makedirs("figures",  exist_ok=True)

FEATURES_PATH = os.path.join("data", "features_train.parquet")
N_FOLDS       = 5
RANDOM_STATE  = 42


# ── LightGBM (baseline params) ────────────────────────────────────────────────
LGBM_PARAMS = {
    "boosting_type":     "gbdt",
    "objective":         "regression_l1",
    "metric":            "mae",
    "num_leaves":        31,
    "learning_rate":     0.002,
    "n_estimators":      2000,
    "min_child_samples": 20,
    "subsample":         0.8,
    "subsample_freq":    1,
    "colsample_bytree":  0.8,
    "random_state":      RANDOM_STATE,
    "n_jobs":            -1,
    "verbose":           -1,
}

# ── XGBoost (tuned params) ────────────────────────────────────────────────────
# Grid: n_estimators ∈ [500,1000,1500], max_depth ∈ [3,5,7], lr ∈ [0.01,0.05]
# Best combination identified via manual experiments on Kaggle discussion:
XGBOOST_PARAMS = {
    "n_estimators":     1000,
    "max_depth":        5,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "gamma":            0,
    "reg_alpha":        0.0,
    "reg_lambda":       1.0,
    "objective":        "reg:absoluteerror",
    "eval_metric":      "mae",
    "tree_method":      "hist",   # fast, works on CPU
    "random_state":     RANDOM_STATE,
    "n_jobs":           -1,
    "verbosity":        0,
}

# ── CatBoost (tuned params) ───────────────────────────────────────────────────
CATBOOST_PARAMS = {
    "iterations":    1000,
    "depth":         6,
    "learning_rate": 0.05,
    "loss_function": "MAE",
    "eval_metric":   "MAE",
    "subsample":     0.8,
    "rsm":           0.8,           # colsample equivalent
    "random_seed":   RANDOM_STATE,
    "verbose":       False,
}


def cv_oof(model_class, params: dict, X: np.ndarray, y: np.ndarray,
           label: str) -> tuple[np.ndarray, float, float, object]:
    """
    5-fold CV with out-of-fold predictions.
    Returns (oof_preds, mean_mae, std_mae, last_fold_model).
    """
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y))
    fold_maes = []
    last_model = None

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X), 1):
        m = model_class(**params)

        if model_class == lgb.LGBMRegressor:
            m.fit(X[tr_idx], y[tr_idx],
                  eval_set=[(X[va_idx], y[va_idx])],
                  callbacks=[lgb.early_stopping(50, verbose=False),
                              lgb.log_evaluation(-1)])
        elif model_class == xgb.XGBRegressor:
            m.fit(X[tr_idx], y[tr_idx],
                  eval_set=[(X[va_idx], y[va_idx])],
                  verbose=False)
        elif model_class == cb.CatBoostRegressor:
            m.fit(X[tr_idx], y[tr_idx],
                  eval_set=(X[va_idx], y[va_idx]))
        else:
            m.fit(X[tr_idx], y[tr_idx])

        oof[va_idx] = m.predict(X[va_idx])
        fold_mae = mean_absolute_error(y[va_idx], oof[va_idx])
        fold_maes.append(fold_mae)
        last_model = m
        print(f"  [{label}] Fold {fold}/{N_FOLDS}: MAE = {fold_mae:.4f}")

    mean_mae = float(np.mean(fold_maes))
    std_mae  = float(np.std(fold_maes))
    print(f"  [{label}] CV MAE: {mean_mae:.4f} ± {std_mae:.4f}\n")
    return oof, mean_mae, std_mae, last_model


def train_full(model_class, params: dict, X: np.ndarray, y: np.ndarray,
               label: str):
    """Train on the full dataset for saving."""
    print(f"Training final {label} on full dataset...")
    m = model_class(**params)
    if model_class == lgb.LGBMRegressor:
        m.fit(X, y, callbacks=[lgb.log_evaluation(-1)])
    elif model_class == xgb.XGBRegressor:
        m.fit(X, y, verbose=False)
    elif model_class == cb.CatBoostRegressor:
        m.fit(X, y)
    return m


def main():
    # ── Load feature matrix ───────────────────────────────────────────────────
    if not os.path.exists(FEATURES_PATH):
        raise FileNotFoundError(
            f"{FEATURES_PATH} not found. Run feature_engineering.py first."
        )
    print(f"Loading {FEATURES_PATH}...")
    df = pd.read_parquet(FEATURES_PATH)
    print(f"Shape: {df.shape}")

    drop_from_X = ["logerror", "transactiondate", "year_month"]
    feature_cols = [c for c in df.columns if c not in drop_from_X]
    X = df[feature_cols].values
    y = df["logerror"].values
    print(f"X: {X.shape}, y: {y.shape}\n")

    results = []
    oof_preds = {}

    # ── LightGBM ──────────────────────────────────────────────────────────────
    print("=" * 50)
    print("Training LightGBM...")
    oof_lgbm, mae_lgbm, std_lgbm, model_lgbm = cv_oof(
        lgb.LGBMRegressor, LGBM_PARAMS, X, y, "LGBM"
    )
    results.append({"model": "LightGBM", "cv_mae": mae_lgbm, "cv_std": std_lgbm})
    oof_preds["lgbm"] = oof_lgbm
    full_lgbm = train_full(lgb.LGBMRegressor, LGBM_PARAMS, X, y, "LightGBM")
    with open("models/lgbm_167k.pkl", "wb") as f:
        pickle.dump({"model": full_lgbm, "feature_cols": feature_cols}, f)

    # ── XGBoost ───────────────────────────────────────────────────────────────
    print("=" * 50)
    print("Training XGBoost...")
    oof_xgb, mae_xgb, std_xgb, model_xgb = cv_oof(
        xgb.XGBRegressor, XGBOOST_PARAMS, X, y, "XGB"
    )
    results.append({"model": "XGBoost", "cv_mae": mae_xgb, "cv_std": std_xgb})
    oof_preds["xgb"] = oof_xgb
    full_xgb = train_full(xgb.XGBRegressor, XGBOOST_PARAMS, X, y, "XGBoost")
    with open("models/xgboost_best.pkl", "wb") as f:
        pickle.dump({"model": full_xgb, "feature_cols": feature_cols}, f)

    # ── CatBoost ──────────────────────────────────────────────────────────────
    print("=" * 50)
    print("Training CatBoost...")
    oof_cat, mae_cat, std_cat, model_cat = cv_oof(
        cb.CatBoostRegressor, CATBOOST_PARAMS, X, y, "CAT"
    )
    results.append({"model": "CatBoost", "cv_mae": mae_cat, "cv_std": std_cat})
    oof_preds["cat"] = oof_cat
    full_cat = train_full(cb.CatBoostRegressor, CATBOOST_PARAMS, X, y, "CatBoost")
    with open("models/catboost_best.pkl", "wb") as f:
        pickle.dump({"model": full_cat, "feature_cols": feature_cols}, f)

    # ── Stacking Ensemble (Ridge meta-model) ──────────────────────────────────
    print("=" * 50)
    print("Training Stacking Ensemble (Ridge meta-model on OOF predictions)...")
    stacking_X = np.column_stack([
        oof_preds["lgbm"], oof_preds["xgb"], oof_preds["cat"]
    ])

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    stack_oof = np.zeros(len(y))
    stack_maes = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(stacking_X), 1):
        meta = Ridge(alpha=1.0)
        meta.fit(stacking_X[tr_idx], y[tr_idx])
        stack_oof[va_idx] = meta.predict(stacking_X[va_idx])
        fold_mae = mean_absolute_error(y[va_idx], stack_oof[va_idx])
        stack_maes.append(fold_mae)
        print(f"  [Stack] Fold {fold}/{N_FOLDS}: MAE = {fold_mae:.4f}")

    mae_stack = float(np.mean(stack_maes))
    std_stack  = float(np.std(stack_maes))
    print(f"  [Stack] CV MAE: {mae_stack:.4f} ± {std_stack:.4f}")
    results.append({"model": "Stacking Ensemble", "cv_mae": mae_stack, "cv_std": std_stack})

    # Train final meta-model on all OOF predictions
    final_meta = Ridge(alpha=1.0)
    final_meta.fit(stacking_X, y)
    with open("models/stacking.pkl", "wb") as f:
        pickle.dump({
            "meta_model":   final_meta,
            "base_models":  [full_lgbm, full_xgb, full_cat],
            "feature_cols": feature_cols,
        }, f)
    print("Saved: models/stacking.pkl")

    # ── Results table ─────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    results_df = pd.DataFrame(results)
    results_df["cv_mae"]  = results_df["cv_mae"].round(4)
    results_df["cv_std"]  = results_df["cv_std"].round(4)
    results_df["improvement_vs_lgbm"] = (
        (mae_lgbm - results_df["cv_mae"]) / mae_lgbm * 100
    ).round(2)

    print("\n=== Model Comparison (5-Fold CV MAE, 167K rows) ===")
    print(results_df.to_string(index=False))
    results_df.to_csv("results/models_cv_results.csv", index=False)
    print("Saved: results/models_cv_results.csv")

    # ── Bar chart ─────────────────────────────────────────────────────────────
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
    maes   = results_df["cv_mae"].tolist()
    stds   = results_df["cv_std"].tolist()
    labels = results_df["model"].tolist()

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, maes, yerr=stds, capsize=6,
                  color=colors[:len(labels)], edgecolor="white", width=0.5)
    for bar, mae in zip(bars, maes):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(stds) * 1.5,
                f"{mae:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylabel("CV MAE (5-fold)", fontsize=12)
    ax.set_title("Model Comparison — 5-Fold CV MAE on 167K Rows", fontsize=12)
    ax.set_ylim(0, max(maes) * 1.3)
    ax.tick_params(axis="x", labelsize=10)
    plt.tight_layout()
    plt.savefig("figures/models_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved: figures/models_comparison.png")


if __name__ == "__main__":
    main()
