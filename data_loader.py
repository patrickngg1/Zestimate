"""
data_loader.py
Week 1: Load 2.98M property records using Dask and save as parquet for fast downstream access.

Usage:
    python data_loader.py

Outputs:
    data/properties_2016_clean.parquet
    data/properties_2017_clean.parquet
"""

import os
import dask.dataframe as dd
import pandas as pd
import numpy as np

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

PROPERTIES_2016 = os.path.join(BASE_DIR, "properties_2016.csv")
PROPERTIES_2017 = os.path.join(BASE_DIR, "properties_2017.csv")
TRAIN_2016      = os.path.join(BASE_DIR, "train_2016_v2.csv")
TRAIN_2017      = os.path.join(BASE_DIR, "train_2017.csv")

# ── Column dtype hints (helps Dask avoid mixed-type warnings) ─────────────────
PROPERTY_DTYPES = {
    "parcelid":                         "int64",
    "airconditioningtypeid":            "float32",
    "architecturalstyletypeid":         "float32",
    "basementsqft":                     "float32",
    "bathroomcnt":                      "float32",
    "bedroomcnt":                       "float32",
    "buildingclasstypeid":              "float32",
    "buildingqualitytypeid":            "float32",
    "calculatedbathnbr":                "float32",
    "decktypeid":                       "float32",
    "finishedfloor1squarefeet":         "float32",
    "calculatedfinishedsquarefeet":     "float32",
    "finishedsquarefeet12":             "float32",
    "finishedsquarefeet13":             "float32",
    "finishedsquarefeet15":             "float32",
    "finishedsquarefeet50":             "float32",
    "finishedsquarefeet6":              "float32",
    "fips":                             "float32",
    "fireplacecnt":                     "float32",
    "fullbathcnt":                      "float32",
    "garagecarcnt":                     "float32",
    "garagetotalsqft":                  "float32",
    "hashottuborspa":                   "float32",
    "heatingorsystemtypeid":            "float32",
    "latitude":                         "float64",
    "longitude":                        "float64",
    "lotsizesquarefeet":                "float32",
    "numberofstories":                  "float32",
    "parcelid2":                        "float32",
    "poolcnt":                          "float32",
    "poolsizesum":                      "float32",
    "pooltypeid10":                     "float32",
    "pooltypeid2":                      "float32",
    "pooltypeid7":                      "float32",
    "propertycountylandusecode":        "object",
    "propertylandusetypeid":            "float32",
    "propertyzoningdesc":               "object",
    "rawcensustractandblock":           "float64",
    "regionidcity":                     "float32",
    "regionidcounty":                   "float32",
    "regionidneighborhood":             "float32",
    "regionidzip":                      "float32",
    "roomcnt":                          "float32",
    "storytypeid":                      "float32",
    "threequarterbathnbr":              "float32",
    "typeconstructiontypeid":           "float32",
    "unitcnt":                          "float32",
    "yardbuildingsqft17":               "float32",
    "yardbuildingsqft26":               "float32",
    "yearbuilt":                        "float32",
    "numberofstories":                  "float32",
    "fireplaceflag":                    "float32",
    "structuretaxvaluedollarcnt":       "float32",
    "taxvaluedollarcnt":                "float32",
    "assessmentyear":                   "float32",
    "landtaxvaluedollarcnt":            "float32",
    "taxamount":                        "float32",
    "taxdelinquencyflag":               "object",
    "taxdelinquencyyear":               "float32",
    "censustractandblock":              "float64",
}


def load_properties_dask(csv_path: str, year: str) -> pd.DataFrame:
    """Load a 600MB+ property CSV via Dask chunked reading, then compute to pandas."""
    out_path = os.path.join(DATA_DIR, f"properties_{year}_clean.parquet")
    if os.path.exists(out_path):
        print(f"[{year}] Parquet already exists at {out_path}, loading...")
        return pd.read_parquet(out_path)

    print(f"[{year}] Loading {csv_path} with Dask (blocksize=64MB)...")
    ddf = dd.read_csv(
        csv_path,
        dtype=PROPERTY_DTYPES,
        assume_missing=True,   # treat all numeric columns as float (allows NaN)
        low_memory=False,
        blocksize="64MB",
    )

    print(f"[{year}] Computing Dask graph to pandas...")
    df = ddf.compute()
    print(f"[{year}] Loaded {len(df):,} rows × {len(df.columns)} columns")

    print(f"[{year}] Saving to parquet: {out_path}")
    df.to_parquet(out_path, index=False, engine="pyarrow")
    print(f"[{year}] Saved.")
    return df


def load_train(csv_path: str, year: str) -> pd.DataFrame:
    """Load small transaction CSV (90K-77K rows) directly with pandas."""
    print(f"[train {year}] Loading {csv_path}...")
    df = pd.read_csv(csv_path, parse_dates=["transactiondate"])
    print(f"[train {year}] {len(df):,} rows")
    return df


def print_missing_summary(df: pd.DataFrame, name: str, top_n: int = 20):
    """Print the top-N columns by missing value percentage."""
    miss = df.isnull().mean().sort_values(ascending=False).head(top_n) * 100
    print(f"\n--- Missing value % for {name} (top {top_n}) ---")
    for col, pct in miss.items():
        if pct > 0:
            print(f"  {col:45s}  {pct:.1f}%")


def main():
    # ── Load property feature tables ─────────────────────────────────────────
    props2016 = load_properties_dask(PROPERTIES_2016, "2016")
    props2017 = load_properties_dask(PROPERTIES_2017, "2017")

    # ── Load transaction labels ───────────────────────────────────────────────
    train2016 = load_train(TRAIN_2016, "2016")
    train2017 = load_train(TRAIN_2017, "2017")

    # ── Quick sanity checks ───────────────────────────────────────────────────
    print("\n=== DATA SHAPE SUMMARY ===")
    print(f"properties_2016 : {props2016.shape}")
    print(f"properties_2017 : {props2017.shape}")
    print(f"train_2016      : {train2016.shape}")
    print(f"train_2017      : {train2017.shape}")

    print_missing_summary(props2016, "properties_2016")

    # ── Verify parcel overlap ─────────────────────────────────────────────────
    overlap_2016 = train2016["parcelid"].isin(props2016["parcelid"]).mean() * 100
    overlap_2017 = train2017["parcelid"].isin(props2017["parcelid"]).mean() * 100
    print(f"\nParcel match rate 2016: {overlap_2016:.1f}%")
    print(f"Parcel match rate 2017: {overlap_2017:.1f}%")

    print("\nData loader complete. Parquet files saved to ./data/")


if __name__ == "__main__":
    main()
