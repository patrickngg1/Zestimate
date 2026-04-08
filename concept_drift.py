"""
concept_drift.py
Week 4: Simulate concept drift by training LightGBM on an expanding
monthly window and testing on the next month.

Rolling scheme:
  - Train months 1 .. N  →  test on month N+1
  - Covers Jan 2016 through Dec 2017 (24 months of data)
  - Plot MAE vs. calendar month

Usage:
    python concept_drift.py

Outputs:
    figures/concept_drift.png          — MAE over time line chart
    results/concept_drift_maes.csv     — per-month MAE values
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

FEATURES_PATH = os.path.join("data", "features_train.parquet")

LGBM_PARAMS = {
    "boosting_type":     "gbdt",
    "objective":         "regression_l1",
    "metric":            "mae",
    "num_leaves":        31,
    "learning_rate":     0.01,
    "n_estimators":      500,
    "min_child_samples": 10,
    "subsample":         0.8,
    "subsample_freq":    1,
    "colsample_bytree":  0.8,
    "random_state":      42,
    "n_jobs":            -1,
    "verbose":           -1,
}

# Minimum rows needed in a month to use it as a test window
MIN_TEST_ROWS = 30


def make_period_key(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def main():
    # ── Load data ─────────────────────────────────────────────────────────────
    if not os.path.exists(FEATURES_PATH):
        raise FileNotFoundError(
            f"{FEATURES_PATH} not found. Run feature_engineering.py first."
        )
    print(f"Loading {FEATURES_PATH}...")
    df = pd.read_parquet(FEATURES_PATH)
    print(f"Shape: {df.shape}")

    # ── Build month/year period index ─────────────────────────────────────────
    if "month" not in df.columns or "year" not in df.columns:
        raise ValueError(
            "Columns 'month' and 'year' not found. "
            "Ensure feature_engineering.py added temporal features."
        )

    df["period"] = df.apply(
        lambda r: make_period_key(int(r["year"]), int(r["month"])), axis=1
    )

    # Sort chronologically
    sorted_periods = sorted(df["period"].unique())
    print(f"Periods found: {sorted_periods}")

    drop_from_X = ["logerror", "transactiondate", "year_month", "period"]
    feature_cols = [c for c in df.columns if c not in drop_from_X]

    # ── Rolling expanding-window training ────────────────────────────────────
    records = []

    for i in range(1, len(sorted_periods)):
        train_periods = sorted_periods[:i]
        test_period   = sorted_periods[i]

        train_mask = df["period"].isin(train_periods)
        test_mask  = df["period"] == test_period

        X_train = df.loc[train_mask, feature_cols].values
        y_train = df.loc[train_mask, "logerror"].values
        X_test  = df.loc[test_mask, feature_cols].values
        y_test  = df.loc[test_mask, "logerror"].values

        if len(X_test) < MIN_TEST_ROWS:
            print(f"  Skipping {test_period}: only {len(X_test)} test rows")
            continue

        model = lgb.LGBMRegressor(**LGBM_PARAMS)
        model.fit(X_train, y_train, callbacks=[lgb.log_evaluation(-1)])

        y_pred = model.predict(X_test)
        mae    = mean_absolute_error(y_test, y_pred)

        records.append({
            "test_period":   test_period,
            "train_rows":    len(X_train),
            "test_rows":     len(X_test),
            "mae":           round(mae, 4),
        })
        print(f"  Train up to {train_periods[-1]} | Test {test_period} "
              f"({len(X_test)} rows) | MAE = {mae:.4f}")

    drift_df = pd.DataFrame(records)
    drift_df.to_csv("results/concept_drift_maes.csv", index=False)
    print(f"\nSaved: results/concept_drift_maes.csv")
    print(drift_df.to_string(index=False))

    # ── Plot MAE over time ────────────────────────────────────────────────────
    if drift_df.empty:
        print("No drift data to plot.")
        return

    fig, ax = plt.subplots(figsize=(13, 5))

    # Convert period strings to datetime for x-axis
    dates = pd.to_datetime(drift_df["test_period"] + "-01")

    ax.plot(dates, drift_df["mae"], marker="o", linewidth=2,
            color="#4c72b0", markersize=6, label="Test MAE")

    # Rolling 3-month average
    rolling_mae = drift_df["mae"].rolling(3, min_periods=1).mean()
    ax.plot(dates, rolling_mae, linestyle="--", linewidth=1.5,
            color="#dd8452", alpha=0.8, label="3-month rolling avg")

    # Shade 2016 vs 2017
    jan2017 = pd.Timestamp("2017-01-01")
    ax.axvspan(dates.min(), jan2017, alpha=0.05, color="blue", label="2016")
    ax.axvspan(jan2017, dates.max() + pd.DateOffset(months=1),
               alpha=0.05, color="green", label="2017")
    ax.axvline(jan2017, color="gray", linestyle=":", linewidth=1.2)
    ax.text(jan2017, drift_df["mae"].max() * 0.99,
            " ← 2016 | 2017 →", color="gray", fontsize=9, va="top")

    # Overall mean line
    overall_mean = drift_df["mae"].mean()
    ax.axhline(overall_mean, color="red", linestyle="-.", linewidth=1,
               alpha=0.6, label=f"Overall mean ({overall_mean:.4f})")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45, ha="right", fontsize=9)

    ax.set_ylabel("MAE on Next Month", fontsize=12)
    ax.set_xlabel("Test Month", fontsize=12)
    ax.set_title(
        "Concept Drift Simulation — LightGBM MAE over Time\n"
        "(Expanding window: trained on all past months, tested on next month)",
        fontsize=12
    )
    ax.legend(fontsize=9)
    ax.set_ylim(bottom=drift_df["mae"].min() * 0.95)
    plt.tight_layout()
    plt.savefig("figures/concept_drift.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved: figures/concept_drift.png")

    # ── Summary stats ─────────────────────────────────────────────────────────
    print("\n=== Concept Drift Summary ===")
    print(f"Months evaluated  : {len(drift_df)}")
    print(f"Best month MAE    : {drift_df['mae'].min():.4f} ({drift_df.loc[drift_df['mae'].idxmin(), 'test_period']})")
    print(f"Worst month MAE   : {drift_df['mae'].max():.4f} ({drift_df.loc[drift_df['mae'].idxmax(), 'test_period']})")
    print(f"Mean MAE          : {drift_df['mae'].mean():.4f}")
    print(f"Std MAE           : {drift_df['mae'].std():.4f}")

    mae_2016 = drift_df[drift_df["test_period"].str.startswith("2016")]["mae"].mean()
    mae_2017 = drift_df[drift_df["test_period"].str.startswith("2017")]["mae"].mean()
    if not np.isnan(mae_2016) and not np.isnan(mae_2017):
        print(f"Avg MAE 2016 test months: {mae_2016:.4f}")
        print(f"Avg MAE 2017 test months: {mae_2017:.4f}")
        direction = "improved" if mae_2017 < mae_2016 else "degraded"
        print(f"Model {direction} when tested on 2017 data.")


if __name__ == "__main__":
    main()
