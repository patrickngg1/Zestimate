# Beyond Zestimate
## Project Execution Plan · v2 (Revised) · 2-Person Team · 5–6 Weeks

---

## What Changed From v1

Three critical issues were fixed:

1. **2M+ row claim removed.** The original plan promised 2M+ training rows from Zillow Research data. This was wrong — Zillow Research ZHVI is ZIP/county-level aggregate index data, not individual property transactions. It cannot produce new labeled `logerror` rows. The honest big data framing is corrected below.
2. **Big data framing corrected.** The real big data asset is the **2.98M × 58 property records** (173M data points) used for feature joins and EDA, plus the ~167K labeled training rows from combining 2016 + 2017 transaction data. Zillow Research ZHVI is used as an external feature source (median ZIP-level home value), not as row expansion.
3. **Scope trimmed and prioritized.** PyTorch MLP, MLflow, and Optuna are moved to explicit stretch goals. The core plan is achievable in 5–6 weeks for two people.

---

## What Makes This Project Strong

### The Three Pillars

| Pillar | What the Professor Expects | What You Will Deliver |
|---|---|---|
| Big Data | High-dimensional, large-scale, or streaming data | 2.98M property records × 58 features (173M data points) for feature engineering; ~167K labeled rows from 2016+2017 transactions; monthly batch streaming simulation |
| Machine Learning | Real ML models, not just charts | LightGBM, XGBoost, CatBoost, ensemble stacking, SHAP explainability |
| Novel Contribution | Something beyond reproducing a Kaggle notebook | Scale-up experiment (90K → 167K rows), SHAP analysis, concept drift simulation — none present in baseline repo |

### Five Things That Will Impress the Professor

1. **Scale-up experiment** — same model trained on 90K rows (2016 only) vs. 167K rows (2016+2017 combined). Concrete MAE table proving your big data work.
2. **SHAP explainability plots** — beeswarm summary + dependence plots for top 5 features. Visual, intuitive, shows you understand your model.
3. **Concept drift simulation** — retrain monthly and plot MAE over time. A streaming data angle most student projects never touch.
4. **Geospatial error heatmap** — Folium map of mean absolute logerror by ZIP code across LA County. Memorable visual for the presentation.
5. **Ensemble stacking** — LightGBM + XGBoost + CatBoost meta-model. Standard in winning Kaggle solutions; shows technical depth.

### Common Pitfalls to Avoid

| Pitfall | Why It Hurts | How to Avoid It |
|---|---|---|
| Claiming 2M+ training rows you don't have | Dishonest; professor will ask where they came from | Be precise: 2.98M property records for features, ~167K for training |
| Only using 2016 data (90K rows) | Misses easy scale-up result | Download train_2017.csv and properties_2017.csv from Kaggle |
| Running models with default settings | Looks like copy-paste | Tune key hyperparameters; explain your choices in writing |
| No baseline comparison | Cannot show improvement | Log every model's MAE against the LightGBM 167K baseline |
| Only showing accuracy numbers | No insight | Add SHAP plots, error segmentation, geospatial map |
| Skipping the milestone | Loses easy points | MAE comparison table + SHAP plot + geo heatmap ready at Week 3 |

---

## Honest Big Data Framing

**Do not say:** "We trained on 2M+ rows."

**Do say:** "Our dataset has two components. The property feature dataset contains 2.98 million records across 58 dimensions — 173 million data points — which we process using Dask for chunked out-of-memory loading. The labeled training set contains ~167K transaction records (combining 2016 and 2017 sales). We enrich both with ZIP-level Zillow Research ZHVI features."

This framing is accurate and still satisfies all three big data criteria:
- **High-dimensional:** 58+ features per property
- **Large-scale:** 2.98M rows in the property table
- **Streaming:** Monthly batch simulation in Week 4

---

## Week-by-Week Timeline

### WEEK 1 — Environment Setup & Data Pipeline

**Person 1 (Data & Explainability):**
1. Download all four Kaggle files: `properties_2016.csv`, `properties_2017.csv`, `train_2016_v2.csv`, `train_2017.csv` (~1.3GB total). Note: `properties_2016.csv` and `train_2016_v2.csv` are already available locally.
2. Write `data_loader.py` using Dask to load `properties_2016.csv` and `properties_2017.csv` in chunks. Output merged parquet files to `/data/`.
3. Confirm row/column counts: ~2.98M property rows × 58 cols; ~90K train rows (2016); ~77K train rows (2017).
4. Write `eda.ipynb`: logerror distribution, missing value rates per column, correlation heatmap.

**Person 2 (Models & Training):**
1. Set up shared GitHub repo: `/data`, `/notebooks`, `/models`, `/outputs` folders. Add `.gitignore` for large CSV files.
2. Set up virtual environment. Install: `lightgbm`, `xgboost`, `catboost`, `shap`, `dask`, `folium`, `geopandas`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`. Write `requirements.txt`.
3. Clone open-source baseline: `github.com/junjiedong/Zillow-Kaggle`. Read every cell. Understand each step.

**Week 1 Deliverable:** Working Dask data loader confirmed. EDA notebook with key charts. GitHub repo live.

---

### WEEK 2 — Feature Engineering & Baseline Reproduction

**Person 1:**
1. Write `feature_engineering.py`:
   - Core engineered features: `property_age` (2017 − yearbuilt), `room_density` (calculatedfinishedsquarefeet / bedroomcnt), `distance_to_downtown` (Haversine from lat/long to 34.05°N, 118.24°W), `taxpersqft`, `bathpersqft`, `lot_ratio`.
   - Download Zillow Research ZHVI by ZIP (zillow.com/research/data). Join on `regionidzip` as a new column `zhvi_median`. This is an external feature enrichment, not row expansion.
   - Handle missing values: median imputation for numerics; encode categoricals with LabelEncoder.
2. Target: feature matrix with 70+ columns, zero missing values, ready for modeling.

**Person 2:**
1. Run the open-source LightGBM baseline on 2016 data only (90K rows). Confirm MAE ≈ 0.0645. This is **Experiment A**.
2. Apply your own feature engineering (from Person 1's script) to 2016 data. Retrain LightGBM with same hyperparameters. Record MAE. This confirms your pipeline works and matches the benchmark.
3. Combine 2016 + 2017 training rows (~167K total). Merge with `properties_2016.csv` and `properties_2017.csv`. Confirm the merged dataset shape.

**Week 2 Deliverable:** Feature matrix 70+ columns. Baseline MAE confirmed and logged. 167K combined training set ready.

---

### WEEK 3 — MILESTONE — Scale-Up Experiment + First Results

**Person 2:**
1. Train LightGBM on **90K rows (2016 only)** — same hyperparameters as baseline — record MAE on held-out test. This is **Experiment A**.
2. Train same LightGBM on **167K rows (2016+2017 combined)** — record MAE. This is **Experiment B (scale-up)**.
3. Build the milestone comparison table:

| Experiment | Training Rows | Features | MAE | vs. Baseline |
|---|---|---|---|---|
| A — Baseline (2016 only) | 90,275 | 47 | TBD | — |
| B — Scale-up (2016+2017) | ~167,000 | 70+ | TBD | TBD% improvement |

**Person 1:**
1. Run initial SHAP analysis on the Experiment B LightGBM model. Generate SHAP beeswarm summary plot showing top 15 features. Save as `outputs/shap_summary.png`.
2. Build Folium geo heatmap: compute mean absolute logerror per ZIP code. Plot on LA County map. Save as `outputs/geo_heatmap.html`.

**MILESTONE DELIVERABLE (submit this):** MAE comparison table (A vs. B) + SHAP beeswarm plot + Folium geo heatmap. These three together constitute the experimental results the professor expects at the halfway mark.

---

### WEEK 4 — Multiple Models + Hyperparameter Tuning + Concept Drift

**Person 2:**
1. Train **XGBoost** on 167K rows. Key hyperparameters to tune (manual grid, not Optuna): `n_estimators` (500, 1000, 2000), `max_depth` (4, 6, 8), `learning_rate` (0.01, 0.05). Use 5-fold CV. Record best MAE.
2. Train **CatBoost** on 167K rows. CatBoost handles categoricals natively — pass categorical column names directly. Record best MAE.
3. **Ensemble stacking:** use LightGBM + XGBoost + CatBoost as Level-0 models. Train a Ridge Regression meta-model on their out-of-fold predictions. Record ensemble MAE.
4. Build master model comparison table:

| Model | Training Rows | MAE | Training Time |
|---|---|---|---|
| LightGBM (Baseline A) | 90K | — | — |
| LightGBM (Scale-up B) | 167K | — | — |
| XGBoost | 167K | — | — |
| CatBoost | 167K | — | — |
| Ensemble Stack | 167K | — | — |

**Person 1:**
1. **Concept drift simulation:** split transaction data by `transactiondate` month (Jan 2016 → Dec 2017). Train on months 1–8, test on month 9. Retrain adding one month at a time. Plot MAE vs. month on a line chart. Save as `outputs/concept_drift.png`.

**Week 4 Deliverable:** All models trained and logged. Concept drift plot generated.

---

### WEEK 5 — Deep Explainability & Error Analysis

**Person 1:**
1. Deep SHAP analysis:
   - **Dependence plots** for top 5 features (e.g., how does `calculatedfinishedsquarefeet` relate to logerror?). Write 2–3 sentence interpretation for each.
   - **Force plots** for 3 specific houses: one with high Zestimate error, one with low error, one outlier. Explain why the model flagged each.
2. **Error segmentation:** group properties by `propertylandusetypeid` (single-family, condo, duplex, etc.). Compute mean absolute logerror per group. Which property types does Zestimate systematically misjudge?

**Person 2:**
1. **(Stretch goal — attempt only if ahead of schedule)** Train a simple PyTorch MLP (3 layers, ReLU, dropout=0.3) on the tabular feature matrix. Compare MAE to tree models.
2. Finalize and clean all results. Ensure every experiment result is logged consistently in `results_table.ipynb`.

**Week 5 Deliverable:** Full SHAP plot set. Error segmentation findings written up. All results in one master table.

---

### WEEK 6 — Report, Slides & Final Polish

**Person 1 writes:**
- Abstract, Introduction, Dataset & Features section, SHAP Discussion, Conclusion

**Person 2 writes:**
- Related Work, Models section, Experiments & Results, References

**Both together:**
1. Create 4 key figures for the report: MAE comparison bar chart, SHAP beeswarm, concept drift line chart, geo heatmap screenshot.
2. Prepare 10–12 slide presentation: motivation → data pipeline → models → results → SHAP insight → conclusion.
3. Code cleanup: clear cell outputs, add markdown headers to notebooks, write README with setup instructions and how to reproduce results.

**Final Deliverable:** Report submitted. GitHub repo clean and public. Slides ready.

---

## Complete Module Checklist

| File | What It Does | Owner | Priority | Week |
|---|---|---|---|---|
| `data_loader.py` | Dask loading of 2016+2017 property + train CSVs → parquet | Person 1 | **Must-have** | 1 |
| `eda.ipynb` | Missing values, distributions, correlation heatmap | Person 1 | **Must-have** | 1 |
| `feature_engineering.py` | Property age, room density, distance to downtown, ZHVI join, encodings | Person 1 | **Must-have** | 2 |
| `baseline_lgbm.ipynb` | Reproduce open-source LightGBM baseline, confirm MAE | Person 2 | **Must-have** | 2 |
| `scaleup_experiment.py` | Train on 90K vs. 167K rows, MAE comparison table | Person 2 | **Must-have** | 3 |
| `shap_analysis.ipynb` | SHAP beeswarm, dependence plots, force plots | Person 1 | **Must-have** | 3 & 5 |
| `geo_heatmap.ipynb` | Folium map of logerror by ZIP code | Person 1 | **Must-have** | 3 |
| `models.py` | XGBoost, CatBoost, ensemble stacking training + evaluation | Person 2 | **Must-have** | 4 |
| `concept_drift.py` | Monthly batch simulation, MAE over time plot | Person 1 | **Must-have** | 4 |
| `results_table.ipynb` | Master comparison table of all models | Both | **Must-have** | 5–6 |
| `mlp_model.py` | PyTorch MLP on tabular data | Person 2 | *Stretch goal* | 5 |

---

## Division of Work (2 People)

| Week | Person 1 — Data, Features & Explainability | Person 2 — Models & Training |
|---|---|---|
| 1 | Dask data loader, EDA notebook | GitHub setup, environment, baseline clone |
| 2 | Feature engineering, ZHVI join | Baseline reproduction, confirm MAE, merge 2016+2017 |
| 3 | SHAP initial plots, Folium geo heatmap | Scale-up experiment (90K vs 167K), milestone table |
| 4 | Concept drift simulation | XGBoost, CatBoost, ensemble stacking |
| 5 | Deep SHAP, force plots, error segmentation | Results table, optional MLP |
| 6 | Report: intro, data, SHAP, conclusion | Report: models, experiments, results, abstract |

---

## Key Metrics to Track

| Metric | Definition | Target |
|---|---|---|
| MAE (primary) | Mean Absolute Error on held-out test set | Beat baseline of ~0.0645 |
| Scale-up improvement | MAE reduction: 90K → 167K rows | Show any measurable improvement |
| Training time | Wall-clock time per model | Log for all models; report in results table |
| Top SHAP features | Which 15 features drive logerror most | Identify and visualize clearly |
| Concept drift rate | MAE change per month in simulation | Quantify and discuss in report |

---

## Tech Stack

| Task | Library | Notes |
|---|---|---|
| Large data loading | `dask` | Chunked loading of 2.98M property rows without MemoryError |
| Gradient boosting | `lightgbm`, `xgboost`, `catboost` | All three are industry standard |
| Explainability | `shap` | Tree-native; fast on LightGBM/XGBoost |
| Geo visualization | `folium`, `geopandas` | Folium for interactive HTML maps |
| Hyperparameter tuning | Manual grid search with 5-fold CV | Simpler than Optuna; easier to explain in report |
| Deep learning (stretch) | `pytorch` | Only if ahead of schedule in Week 5 |

---

## What You Have vs. What Still Needs to Be Built

### Already Done (from existing notebook)
- [x] Data loading — `train_2016_v2.csv` + `properties_2016.csv`
- [x] Missing value analysis
- [x] Data cleaning (41 columns, zero missing values)
- [x] Feature engineering — 7 features (`taxpersqft`, `bathpersqft`, `lot_ratio`, `property_age`, etc.)
- [x] LightGBM baseline trained — **MAE: 0.0654**
- [x] Feature importance plot (top 20, gain-based)

### Still To Build
- [ ] Download `train_2017.csv` + `properties_2017.csv` from Kaggle
- [ ] Dask data loader for 2.98M property rows
- [ ] ZHVI feature join by ZIP code
- [ ] Scale-up experiment: 90K vs. 167K rows MAE table
- [ ] SHAP beeswarm + dependence + force plots
- [ ] Folium geo heatmap of logerror by ZIP
- [ ] XGBoost model + tuning
- [ ] CatBoost model
- [ ] Ensemble stacking (LightGBM + XGBoost + CatBoost → Ridge meta-model)
- [ ] Concept drift simulation (monthly MAE plot)
- [ ] Master results table
- [ ] Report + slides

---

*Open-source baseline: github.com/junjiedong/Zillow-Kaggle*
*Dataset: kaggle.com/c/zillow-prize-1*
*Zillow Research ZHVI data: zillow.com/research/data*
