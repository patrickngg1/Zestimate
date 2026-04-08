"""
scaleup_experiment.py
Week 3 MILESTONE: Compare LightGBM MAE trained on 90K rows (2016 only)
vs. 167K rows (2016+2017 combined) using identical 5-fold CV.

Usage:
    python scaleup_experiment.py

Outputs:
    results/scaleup_results.csv    — MAE comparison table
    figures/scaleup_bar.png        — bar chart comparing the two experiments
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)
os.makedirs("models",  exist_ok=True)

FEATURES_PATH = os.path.join("data", "features_train.parquet")

# ── LightGBM hyperparameters (identical for both experiments) ─────────────────
LGBM_PARAMS = {
    "boosting_type":     "gbdt",
    "objective":         "regression_l1",
    "metric":            "mae",
    "num_leaves":        31,
    "max_depth":         -1,
    "learning_rate":     0.002,
    "n_estimators":      2000,
    "min_child_samples": 20,
    "subsample":         0.8,
    "subsample_freq":    1,
    "colsample_bytree":  0.8,
    "reg_alpha":         0.0,
    "reg_lambda":        0.0,
    "random_state":      42,
    "n_jobs":            -1,
    "verbose":           -1,
}

N_FOLDS = 5


def run_cv(X: np.ndarray, y: np.ndarray, label: str) -> tuple[float, float]:
    """Run N_FOLDS cross-validation and return (mean_mae, std_mae)."""
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    fold_maes = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X), 1):
        model = lgb.LGBMRegressor(**LGBM_PARAMS)
        model.fit(
            X[tr_idx], y[tr_idx],
            eval_set=[(X[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False),
                       lgb.log_evaluation(-1)]
        )
        fold_mae = mean_absolute_error(y[va_idx], model.predict(X[va_idx]))
        fold_maes.append(fold_mae)
        print(f"  [{label}] Fold {fold}/{N_FOLDS}: MAE = {fold_mae:.4f}")

    return float(np.mean(fold_maes)), float(np.std(fold_maes))


def train_final_model(X: np.ndarray, y: np.ndarray) -> lgb.LGBMRegressor:
    """Train on the full dataset (for saving)."""
    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(X, y, callbacks=[lgb.log_evaluation(-1)])
    return model


def main():
    # ── Load feature matrix ───────────────────────────────────────────────────
    if not os.path.exists(FEATURES_PATH):
        raise FileNotFoundError(
            f"{FEATURES_PATH} not found.\n"
            "Run: python feature_engineering.py"
        )
    print(f"Loading {FEATURES_PATH}...")
    df = pd.read_parquet(FEATURES_PATH)
    print(f"Full dataset: {df.shape}")

    # ── Prepare feature matrix ────────────────────────────────────────────────
    drop_from_X = ["logerror", "transactiondate", "year_month"]
    feature_cols = [c for c in df.columns if c not in drop_from_X]

    X_all = df[feature_cols].values
    y_all = df["logerror"].values

    # ── Experiment A: 2016 only (~90K rows) ──────────────────────────────────
    if "year" in df.columns:
        mask_2016 = df["year"].values == 2016.0
    else:
        mask_2016 = np.ones(len(df), dtype=bool)
        mask_2016[90276:] = False  # fallback

    X_A = X_all[mask_2016]
    y_A = y_all[mask_2016]
    print(f"\nExperiment A (2016 only): {len(X_A):,} rows")
    mae_A, std_A = run_cv(X_A, y_A, "Exp-A")

    # ── Experiment B: 2016 + 2017 combined (~167K rows) ──────────────────────
    X_B = X_all
    y_B = y_all
    print(f"\nExperiment B (2016+2017): {len(X_B):,} rows")
    mae_B, std_B = run_cv(X_B, y_B, "Exp-B")

    # ── Save results ──────────────────────────────────────────────────────────
    results = pd.DataFrame({
        "experiment":   ["A — 2016 only", "B — 2016+2017 combined"],
        "rows":         [len(X_A),        len(X_B)],
        "cv_mae_mean":  [round(mae_A, 4), round(mae_B, 4)],
        "cv_mae_std":   [round(std_A, 4), round(std_B, 4)],
    })
    results.to_csv("results/scaleup_results.csv", index=False)
    print("\n=== Scale-Up Experiment Results ===")
    print(results.to_string(index=False))

    improvement = (mae_A - mae_B) / mae_A * 100
    print(f"\nMAE improvement (A→B): {improvement:.2f}%")

    # ── Bar chart ─────────────────────────────────────────────────────────────
    labels = ["Exp A\n(90K rows,\n2016 only)", "Exp B\n(167K rows,\n2016+2017)"]
    maes   = [mae_A, mae_B]
    stds   = [std_A, std_B]
    colors = ["#4c72b0", "#55a868"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, maes, yerr=stds, capsize=6,
                  color=colors, edgecolor="white", linewidth=0.8, width=0.4)
    for bar, mae in zip(bars, maes):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(stds) * 1.3,
                f"{mae:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylabel("CV MAE (5-fold)", fontsize=12)
    ax.set_title("Scale-Up Experiment: Effect of More Training Data on MAE", fontsize=12)
    ax.set_ylim(0, max(maes) * 1.3)
    ax.tick_params(axis="x", labelsize=11)
    ax.tick_params(axis="y", labelsize=10)
    plt.tight_layout()
    plt.savefig("figures/scaleup_bar.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved: figures/scaleup_bar.png")

    # ── Save final model trained on all 167K rows ─────────────────────────────
    print("\nTraining final LightGBM on full 167K rows...")
    final_model = train_final_model(X_B, y_B)
    model_data = {"model": final_model, "feature_cols": feature_cols}
    with open("models/lgbm_167k.pkl", "wb") as f:
        pickle.dump(model_data, f)
    print("Saved: models/lgbm_167k.pkl")


if __name__ == "__main__":
    main()
