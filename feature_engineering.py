"""
feature_engineering.py
Week 2: Build the full 70+ feature training matrix from raw data.

Steps:
  1. Load properties parquet (from data_loader.py)
  2. Merge with transaction labels (2016 + 2017)
  3. Engineer 7 new features + optional ZHVI join
  4. Impute NaN with -1 (LightGBM / XGBoost handle this natively)
  5. Drop high-missing and ID columns
  6. Save features_train.parquet

Usage:
    python feature_engineering.py

Outputs:
    data/features_train.parquet     — full 167K × 70+ training matrix
    feature_list.txt                — names of all final feature columns
"""

import os
import math
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ── File paths ────────────────────────────────────────────────────────────────
TRAIN_2016_PATH     = os.path.join(BASE_DIR, "train_2016_v2.csv")
TRAIN_2017_PATH     = os.path.join(BASE_DIR, "train_2017.csv")
PROPS_2016_PARQUET  = os.path.join(DATA_DIR,  "properties_2016_clean.parquet")
PROPS_2017_PARQUET  = os.path.join(DATA_DIR,  "properties_2017_clean.parquet")
PROPS_2016_CSV      = os.path.join(BASE_DIR,  "properties_2016.csv")
PROPS_2017_CSV      = os.path.join(BASE_DIR,  "properties_2017.csv")
OUT_FEATURES        = os.path.join(DATA_DIR,  "features_train.parquet")
OUT_FEATURE_LIST    = os.path.join(BASE_DIR,  "feature_list.txt")

# LA downtown coordinates (for Haversine distance feature)
LA_LAT = 34.0522
LA_LON = -118.2437

# Missing-value threshold: drop columns with > this fraction missing
MISSING_THRESH = 0.80

# Columns to drop from the saved parquet (string cols with no ML value).
# NOTE: logerror, parcelid, transactiondate are KEPT in the parquet so
# downstream notebooks can use them for splitting and labelling.
EXCLUDE_COLS = {
    "year_month",
    # string/categorical columns that aren't useful as-is
    "propertycountylandusecode", "propertyzoningdesc",
    "taxdelinquencyflag",
    # raw lat/lon in Zillow's 1e6-scaled format — we'll use the /1e6 versions
    # (kept as engineered features below)
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def haversine_km(lat1: pd.Series, lon1: pd.Series,
                  lat2: float, lon2: float) -> pd.Series:
    """Vectorised Haversine distance (km) from each row to a fixed point."""
    R = 6371.0
    phi1   = np.radians(lat1)
    phi2   = math.radians(lat2)
    dphi   = np.radians(lat1 - lat2)
    dlambda = np.radians(lon1 - lon2)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * math.cos(phi2) * np.sin(dlambda / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def load_properties(year: str) -> pd.DataFrame:
    """Load from parquet (fast) or fall back to raw CSV."""
    parquet = os.path.join(DATA_DIR, f"properties_{year}_clean.parquet")
    csv_path = os.path.join(BASE_DIR, f"properties_{year}.csv")
    if os.path.exists(parquet):
        print(f"[props {year}] Loading from parquet...")
        return pd.read_parquet(parquet)
    print(f"[props {year}] Parquet not found — loading raw CSV (slow)...")
    return pd.read_csv(csv_path, low_memory=False)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all engineered features in-place and return df."""

    # ── Temporal features from transaction date ────────────────────────────
    if "transactiondate" in df.columns:
        df["month"]   = pd.to_datetime(df["transactiondate"]).dt.month.astype("float32")
        df["quarter"] = pd.to_datetime(df["transactiondate"]).dt.quarter.astype("float32")
        df["year"]    = pd.to_datetime(df["transactiondate"]).dt.year.astype("float32")

    # ── Property age ────────────────────────────────────────────────────────
    if "yearbuilt" in df.columns and "assessmentyear" in df.columns:
        df["property_age"] = (df["assessmentyear"] - df["yearbuilt"]).astype("float32")

    # ── Room density (rooms per sqft) ────────────────────────────────────────
    if "roomcnt" in df.columns and "calculatedfinishedsquarefeet" in df.columns:
        sqft = df["calculatedfinishedsquarefeet"].replace(0, np.nan)
        df["room_density"] = (df["roomcnt"] / sqft).astype("float32")

    # ── Tax per sqft ─────────────────────────────────────────────────────────
    if "taxamount" in df.columns and "calculatedfinishedsquarefeet" in df.columns:
        sqft = df["calculatedfinishedsquarefeet"].replace(0, np.nan)
        df["taxpersqft"] = (df["taxamount"] / sqft).astype("float32")

    # ── Bathrooms per sqft ───────────────────────────────────────────────────
    if "bathroomcnt" in df.columns and "calculatedfinishedsquarefeet" in df.columns:
        sqft = df["calculatedfinishedsquarefeet"].replace(0, np.nan)
        df["bathpersqft"] = (df["bathroomcnt"] / sqft).astype("float32")

    # ── Lot ratio (lot size / finished sqft) ────────────────────────────────
    if "lotsizesquarefeet" in df.columns and "calculatedfinishedsquarefeet" in df.columns:
        sqft = df["calculatedfinishedsquarefeet"].replace(0, np.nan)
        df["lot_ratio"] = (df["lotsizesquarefeet"] / sqft).astype("float32")

    # ── Distance to LA downtown (Haversine km) ──────────────────────────────
    if "latitude" in df.columns and "longitude" in df.columns:
        lat = df["latitude"] / 1e6
        lon = df["longitude"] / 1e6
        valid = lat.notna() & lon.notna()
        df["distance_to_downtown"] = np.nan
        df.loc[valid, "distance_to_downtown"] = haversine_km(
            lat[valid], lon[valid], LA_LAT, LA_LON
        ).values
        df["distance_to_downtown"] = df["distance_to_downtown"].astype("float32")
        # Keep decoded lat/lon as features too
        df["latitude_scaled"]  = lat.astype("float32")
        df["longitude_scaled"] = lon.astype("float32")

    # ── Land value ratio (land value / total value) ─────────────────────────
    if "landtaxvaluedollarcnt" in df.columns and "taxvaluedollarcnt" in df.columns:
        total = df["taxvaluedollarcnt"].replace(0, np.nan)
        df["land_value_ratio"] = (df["landtaxvaluedollarcnt"] / total).astype("float32")

    return df


def add_zhvi_feature(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attempt to join Zillow ZHVI median home value by ZIP code.
    If the ZHVI CSV isn't present, skip gracefully.

    ZHVI data can be downloaded from:
    https://www.zillow.com/research/data/
    Save as data/zhvi_zip.csv with columns: RegionName (ZIP), zhvi_median
    """
    zhvi_path = os.path.join(DATA_DIR, "zhvi_zip.csv")
    if not os.path.exists(zhvi_path):
        print("[ZHVI] data/zhvi_zip.csv not found — skipping ZHVI feature.")
        print("       Download from Zillow Research and save as data/zhvi_zip.csv")
        print("       Required columns: RegionName (5-digit ZIP), zhvi_median")
        return df

    zhvi = pd.read_csv(zhvi_path)
    # Normalise column names
    zhvi.columns = [c.lower().strip() for c in zhvi.columns]
    if "regionname" in zhvi.columns:
        zhvi = zhvi.rename(columns={"regionname": "zip"})
    elif "zip" not in zhvi.columns:
        print("[ZHVI] Cannot find ZIP column in zhvi_zip.csv — skipping.")
        return df

    if "zhvi_median" not in zhvi.columns:
        # Try to detect the value column (last numeric column)
        num_cols = zhvi.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 0:
            zhvi = zhvi.rename(columns={num_cols[-1]: "zhvi_median"})

    zhvi["zip"] = zhvi["zip"].astype(str).str.zfill(5)
    zhvi = zhvi[["zip", "zhvi_median"]].drop_duplicates("zip")

    # Align regionidzip to 5-digit ZIP string
    df["_zip_str"] = (
        df["regionidzip"]
        .fillna(0)
        .astype(int)
        .astype(str)
        .str.zfill(5)
    )
    df = df.merge(zhvi, left_on="_zip_str", right_on="zip", how="left")
    df = df.drop(columns=["_zip_str", "zip"], errors="ignore")
    df["zhvi_median"] = df["zhvi_median"].astype("float32")

    pct_filled = df["zhvi_median"].notna().mean() * 100
    print(f"[ZHVI] Joined ZHVI feature — {pct_filled:.1f}% of rows have a value.")
    return df


def build_feature_matrix(year_label: str,
                          train_df: pd.DataFrame,
                          props_df: pd.DataFrame) -> pd.DataFrame:
    """Merge training labels with property features for one year."""
    print(f"[{year_label}] Merging {len(train_df):,} train rows with {len(props_df):,} property rows...")
    merged = train_df.merge(props_df, on="parcelid", how="left")
    print(f"[{year_label}] After merge: {merged.shape}")
    return merged


def main():
    # ── Load property feature tables ─────────────────────────────────────────
    props16 = load_properties("2016")
    props17 = load_properties("2017")

    # ── Load transaction labels ───────────────────────────────────────────────
    train16 = pd.read_csv(TRAIN_2016_PATH, parse_dates=["transactiondate"])
    train17 = pd.read_csv(TRAIN_2017_PATH, parse_dates=["transactiondate"])
    print(f"Train 2016: {len(train16):,} rows | Train 2017: {len(train17):,} rows")

    # ── Merge labels with features ────────────────────────────────────────────
    df16 = build_feature_matrix("2016", train16, props16)
    df17 = build_feature_matrix("2017", train17, props17)

    # ── Stack both years ──────────────────────────────────────────────────────
    df = pd.concat([df16, df17], ignore_index=True)
    print(f"\nCombined: {df.shape}")

    # ── Drop columns with > MISSING_THRESH missing ────────────────────────────
    missing_pct = df.isnull().mean()
    drop_high_miss = missing_pct[missing_pct > MISSING_THRESH].index.tolist()
    drop_high_miss = [c for c in drop_high_miss if c not in ["logerror", "transactiondate"]]
    df = df.drop(columns=drop_high_miss, errors="ignore")
    print(f"Dropped {len(drop_high_miss)} columns with >{MISSING_THRESH*100:.0f}% missing")

    # ── Engineer new features ─────────────────────────────────────────────────
    print("\nEngineering features...")
    df = engineer_features(df)

    # ── Optionally add ZHVI ───────────────────────────────────────────────────
    df = add_zhvi_feature(df)

    # ── Drop string/excluded columns (but keep logerror, parcelid, transactiondate) ──
    # Remove object columns that have no ML value
    ALWAYS_KEEP = {"logerror", "parcelid", "transactiondate"}
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    obj_cols = [c for c in obj_cols if c not in ALWAYS_KEEP and c not in EXCLUDE_COLS]
    df = df.drop(columns=obj_cols + list(EXCLUDE_COLS), errors="ignore")

    # ── Fill remaining NaN with -1 (tree models handle this natively) ─────────
    # Don't fill logerror or transactiondate
    fill_cols = [c for c in df.columns if c not in ALWAYS_KEEP]
    df[fill_cols] = df[fill_cols].fillna(-1)

    # ── Final check ───────────────────────────────────────────────────────────
    remaining_nan = df[fill_cols].isnull().sum().sum()
    print(f"\nRemaining NaN after fill (feature cols only): {remaining_nan}")
    assert remaining_nan == 0, "NaN still present in feature columns!"

    # ── Save ──────────────────────────────────────────────────────────────────
    # feature_cols = everything except target and metadata
    feature_cols = [c for c in df.columns if c not in ALWAYS_KEEP]
    print(f"\nFinal shape: {df.shape}")
    print(f"Feature columns: {len(feature_cols)}")

    df.to_parquet(OUT_FEATURES, index=False, engine="pyarrow")
    print(f"Saved: {OUT_FEATURES}")

    with open(OUT_FEATURE_LIST, "w") as f:
        f.write("\n".join(feature_cols))
    print(f"Saved: {OUT_FEATURE_LIST}")

    print("\nTop 10 features by name:")
    for c in feature_cols[:10]:
        print(f"  {c}")
    print(f"  ... and {len(feature_cols)-10} more")


if __name__ == "__main__":
    main()
