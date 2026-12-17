# Task 02 Technical Report: Build Chronological Baseline

**Organization:** Swynex Technologies — ML Engineer Internship  
**Task:** Task 02 — Build Chronological Baseline (Simulated Demand Forecasting)  
**Primary Input:** `data/raw/practice-data.csv` (160 records; SHA-256: `fb5b2c6c2d19513a49b207f7611e6cfbc0f859ab47ce639ff6cfd12553f608a9`)  

> *This is a simulated demand forecasting practice project completed as part of an internship assignment. It does not represent a real client deployment.*

---

## 1. Executive Summary

This report summarizes the implementation, chronological evaluation, and validation of two leakage-free univariate demand forecasting baselines (**Last-Value Baseline** and **Moving-Average Baseline**, window $k=3$) on the official 160-record `practice-data.csv` dataset.

Across **33 paired chronological holdout observations** (11 per SKU across `SKU-01`, `SKU-02`, and `SKU-03`), the **Moving-Average Baseline ($k=3$)** achieved lower error on every computed metric:
- **MAE:** `3.7374` units vs. `4.6970` units (`Last-Value`)
- **RMSE:** `4.7666` units vs. `5.6702` units (`Last-Value`)
- **MAPE:** `11.2612%` vs. `14.1440%` (`Last-Value`)
- **sMAPE:** `11.3376%` vs. `14.2944%` (`Last-Value`)

---

## 2. Data Quality & Exploratory Data Analysis

### 2.1 Validation & Integrity
- **Shape:** `160` rows × `4` columns (`date`, `sku`, `units`, `promotion`).
- **Missing Values & Duplicates:** `0` nulls in any column; `0` duplicate rows; `0` duplicate `(sku, date)` keys.
- **Calendar Continuity:** `0` internal missing calendar dates across all 3 SKUs inside each SKU's observed window.
- **Record Preservation:** `data/processed/cleaned_data.csv` preserves all 160 original records sorted by `(sku ascending, date ascending)`.

### 2.2 Per-SKU & Promotion Statistics

| SKU | Records | Observed Range | Mean Units | Std Dev | Min | Median | Max | Promo Days | Promo Rate |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SKU-01` | 54 | `2026-01-01` to `2026-02-23` | 28.8333 | 5.4070 | 18 | 29.0 | 41 | 26 | 48.15% |
| `SKU-02` | 53 | `2026-01-01` to `2026-02-22` | 28.5283 | 5.6282 | 15 | 29.0 | 40 | 25 | 47.17% |
| `SKU-03` | 53 | `2026-01-01` to `2026-02-22` | 27.7736 | 5.6284 | 16 | 27.0 | 37 | 23 | 43.40% |

- **Overall `units`:** mean `28.3813`, std `5.5376`, min `15`, median `28.0`, max `41`.
- **Promotion effect:** Non-promotion days (`promotion=0`, $n=86$) average `26.0465` units (median `25.0`), whereas promotion days (`promotion=1`, $n=74$) average `31.0946` units (median `31.0`).

---

## 3. Chronological 80:20 Holdout Split

Each SKU is split independently in chronological order (`floor(0.8 * n)` train, remainder holdout test) without random shuffling:

| SKU | Total | Train Rows | Test Rows | Train Window | Holdout Test Window |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `SKU-01` | 54 | 43 | 11 | `2026-01-01` to `2026-02-12` | `2026-02-13` to `2026-02-23` |
| `SKU-02` | 53 | 42 | 11 | `2026-01-01` to `2026-02-11` | `2026-02-12` to `2026-02-22` |
| `SKU-03` | 53 | 42 | 11 | `2026-01-01` to `2026-02-11` | `2026-02-12` to `2026-02-22` |
| **Total** | **160** | **127** | **33** | — | — |

For every SKU, `max(train_date) < min(test_date)`.

---

## 4. Model Comparison Results (`n = 33` Paired Samples)

Both baselines produce **one-step-ahead ($h=1$) rolling-origin forecasts** using strictly prior per-SKU observations (`<= t-1`):

### 4.1 Overall Performance (`outputs/metrics/model_comparison.csv`)

| Model | MAE | RMSE | MAPE (%) | sMAPE (%) | Evaluated Samples |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Last-Value Baseline** | 4.6970 | 5.6702 | 14.1440 | 14.2944 | 33 |
| **Moving-Average Baseline (k=3)** | **3.7374** | **4.7666** | **11.2612** | **11.3376** | 33 |

### 4.2 Per-SKU Breakdown (`outputs/metrics/per_sku_comparison.csv`)

| SKU | Model | MAE | RMSE | MAPE (%) | sMAPE (%) | Samples |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `SKU-01` | Last-Value Baseline | 4.8182 | 6.3030 | 14.1276 | 14.2196 | 11 |
| `SKU-01` | Moving-Average Baseline | **3.8182** | **5.3992** | **11.0613** | **11.4147** | 11 |
| `SKU-02` | Last-Value Baseline | 4.8182 | 5.2829 | 15.0041 | 15.0030 | 11 |
| `SKU-02` | Moving-Average Baseline | **3.7273** | **4.6374** | **11.5301** | **11.4808** | 11 |
| `SKU-03` | Last-Value Baseline | 4.4545 | 5.3683 | 13.3004 | 13.6606 | 11 |
| `SKU-03` | Moving-Average Baseline | **3.6667** | **4.1839** | **11.1922** | **11.1173** | 11 |

### 4.3 Interpretation
In all three SKUs, Moving-Average ($k=3$) outperforms Last-Value on MAE, RMSE, MAPE, and sMAPE. Because `promotion=1` creates single-day demand spikes that frequently revert the following day, copying $y_{t-1}$ (Last-Value) repeatedly overshoots after promotion days and undershoots on promotion days. Averaging the trailing 3 observations dampens that single-day variance while tracking the underlying upward level shift.

---

## 5. Validation & Automated Testing Summary

- **Validation Suite (`outputs/validation/validation_results.csv`, `outputs/validation/validation_report.md`):** **12 / 12 PASS** covering normal operation (`T01`), empty/missing inputs (`T02`), invalid dates (`T03`), duplicate keys (`T04`), missing values (`T05`), invalid promotions (`T06`), non-numeric units (`T07`), unsorted inputs (`T08`), insufficient moving-average history (`T09`), chronological leakage prevention (`T10`), SKU isolation (`T11`), and zero-demand MAPE safety + deterministic reproducibility (`T12`).
- **Pytest Suite (`tests/`):** **20 / 20 PASS** (`outputs/validation/evidence/pytest_results.log`).

---

## 6. Visualizations & Artifacts

- `outputs/figures/demand_over_time.png` — Aggregate daily demand and promotion activity (`2026-01-01` to `2026-02-23`, noting single-SKU coverage on `2026-02-23`).
- `outputs/figures/sku_demand_trends.png` — Per-SKU trajectories, promotional highlights, and 80:20 holdout cutoffs.
- `outputs/figures/actual_vs_predicted.png` — Chronological holdout actuals vs. Last-Value and Moving-Average ($k=3$).
- `outputs/figures/model_comparison.png` — Paired error comparison across MAE, RMSE, MAPE, and sMAPE.
- `notebooks/01_chronological_baseline.ipynb` — End-to-end executable baseline notebook.
