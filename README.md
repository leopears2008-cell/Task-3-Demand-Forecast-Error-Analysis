<div align="center">

# 📈 Swynex Demand Forecasting
### Chronological Baselines & Forecast Error Analysis

*Leakage-free, SKU-level demand forecasting baselines with rigorous error and promotion analysis.*

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-32%2F32%20passing-brightgreen?logo=pytest&logoColor=white)
![Validation](https://img.shields.io/badge/validation-Task%2002%20%26%2003%20PASS-success)
![License](https://img.shields.io/badge/license-MIT-blue)

**Swynex Technologies · ML Engineer Internship · Task 02 & Task 03**

</div>

> ⚠️ **Disclaimer:** This is a simulated demand forecasting practice project completed as part of an internship assignment. It does not represent a real client deployment.

---

## 📑 Table of Contents
1. [Overview](#-overview)
2. [Key Results](#-key-results)
3. [Dataset](#-dataset)
4. [Methodology](#-methodology)
5. [Task 03: Error & Promotion Analysis](#-task-03-error--promotion-analysis)
6. [Visualizations](#-visualizations)
7. [Project Structure](#-project-structure)
8. [Getting Started](#-getting-started)
9. [Validation & Testing](#-validation--testing)
10. [Assumptions & Limitations](#-assumptions--limitations)
11. [Documentation Index](#-documentation-index)

---

## 🎯 Overview

This project implements, validates, and compares two **leakage-free chronological baselines** on daily SKU-level simulated demand data, then analyses where and why their forecast errors occur.

| Model | Formula |
|---|---|
| **Last-Value (Naive Persistence)** | `Forecast(t) = Actual(t − 1)` |
| **Moving Average (default k = 3)** | `Forecast(t) = Mean(Actual(t−k … t−1))` |

Built on Task 01's strict data-engineering foundation:
text SKU preservation · strict ISO date validation · duplicate-key rejection · zero silent imputation · per-SKU continuity auditing.

**Task 02** evaluates both baselines on a strict **80:20 per-SKU chronological holdout**.
**Task 03** extends this with MAE/RMSE comparison overall, per SKU, and across promotional vs. non-promotional periods.

---

## 🏆 Key Results

Evaluated on **33 paired chronological holdout observations** (11 per SKU):

| Model | MAE | RMSE | MAPE (%) | sMAPE (%) | Samples |
|---|---:|---:|---:|---:|---:|
| Last-Value Baseline | 4.6970 | 5.6702 | 14.1440 | 14.2944 | 33 |
| **Moving Average (k=3)** | **3.7374** | **4.7666** | **11.2612** | **11.3376** | 33 |

**Moving Average wins on every metric:** MAE is lower by 0.9596 units, RMSE by 0.9036 units, and MAPE by 2.8828 percentage points. Smoothing the preceding 3 days reduces sensitivity to single-day promotional spikes (promo days average 31.09 units vs. 26.05 on non-promo days), which otherwise cause Last-Value to overshoot the following day.

---

## 🗂 Dataset

- **Input:** `data/raw/practice-data.csv` (160 records, 4 fields)
- **SHA-256:** `fb5b2c6c2d19513a49b207f7611e6cfbc0f859ab47ce639ff6cfd12553f608a9`
- **Also:** `data-dictionary.csv`, `validation-template.csv`

| Field | Example | Description |
|---|---|---|
| `date` | `2026-01-01` | ISO `YYYY-MM-DD` calendar date |
| `sku` | `SKU-01` | Synthetic product ID, preserved strictly as text |
| `units` | `21` | Fictional daily demand (whole, non-negative integer) |
| `promotion` | `0` | Fictional binary promotion flag (0 or 1) |

**Summary**

| SKU | Records | Date range |
|---|---:|---|
| SKU-01 | 54 | 2026-01-01 → 2026-02-23 |
| SKU-02 | 53 | 2026-01-01 → 2026-02-22 |
| SKU-03 | 53 | 2026-01-01 → 2026-02-22 |

Data quality: **0** missing values · **0** duplicate `(sku, date)` keys · **0** internal calendar gaps. Demand ranges from 15 to 41 units (mean 28.38, median 28.0).

---

## 🔬 Methodology

### Chronological holdout
- **Strict ingestion:** `sku` loaded as text; ISO dates, unique keys, non-negative integer units and binary promotion enforced. Invalid or missing records are never silently dropped or imputed.
- **Stable sorting:** mergesort by `sku` then `date`, verified by 1:1 record-preservation checks, exported to `data/processed/cleaned_data.csv`.
- **Why not a random split?** Demand has autocorrelation, trend and promotional carryover. Shuffling leaks future demand into training and inflates accuracy. A chronological split guarantees `max(train_date) < min(test_date)` per SKU.

| SKU | Train | Test |
|---|---|---|
| SKU-01 | 43 rows (01-01 → 02-12) | 11 rows (02-13 → 02-23) |
| SKU-02 | 42 rows (01-01 → 02-11) | 11 rows (02-12 → 02-22) |
| SKU-03 | 42 rows (01-01 → 02-11) | 11 rows (02-12 → 02-22) |

### One-step-ahead forecasting (h = 1)
- **Last-Value:** `units.shift(1)` per SKU
- **Moving Average:** `units.rolling(window=k, min_periods=k).mean().shift(1)` per SKU
- At test date *t*, only observations at or before *t−1* are used. Insufficient history yields `NaN` (or raises `InsufficientHistoryError` when `strict_history=True`) instead of fabricated partial-window estimates.

### Metrics
| Metric | Notes |
|---|---|
| **MAE** | Average absolute error in units |
| **RMSE** | Penalizes large errors such as promotion spikes |
| **MAPE** | Returns `NaN` safely if any actual is 0 |
| **sMAPE** | Well-defined even at zero demand |

**Paired comparison:** incomplete rows (NaN forecast) are excluded from *both* models, so `evaluated_samples` is identical.

---

## 🔍 Task 03: Error & Promotion Analysis

**Objectives**
- Compute MAE/RMSE overall and per SKU with `sklearn.metrics`, cross-checked against independent NumPy calculations.
- Compare both baselines on identical holdout observations.
- Inspect errors in promotional (`1`) vs. non-promotional (`0`) periods, overall and per SKU.
- Validate normal, empty and constraint-violation scenarios against `validation-template.csv`.

**Error definitions**
- Forecast error = `actual − predicted`
- Absolute error = `|actual − predicted|`
- Squared error = `(actual − predicted)²`
- MAE = `(1/n) Σ |yₜ − ŷₜ|`, RMSE = `√((1/n) Σ (yₜ − ŷₜ)²)`

**Provenance (Case A):** reuses the 33 verified Task 2 predictions after checking exact `(sku, date)` alignment, actual/promotion parity, and numerical agreement with leakage-free reconstructed baselines. If absent, the pipeline reconstructs them chronologically (Case B).

### Overall

| Model | MAE | RMSE | Obs | Bias (mean error) | Max abs error |
|---|---:|---:|---:|---:|---:|
| Last-Value | 4.6970 | 5.6702 | 33 | +0.3333 | 14.0 |
| Moving Average (k=3) | 3.7374 | 4.7666 | 33 | +0.7677 | 14.0 |

### Per SKU

| SKU | LV MAE | MA MAE | LV RMSE | MA RMSE | Obs |
|---|---:|---:|---:|---:|---:|
| SKU-01 | 4.8182 | 3.8182 | 6.3030 | 5.3992 | 11 |
| SKU-02 | 4.8182 | 3.7273 | 5.2829 | 4.6374 | 11 |
| SKU-03 | 4.4545 | 3.6667 | 5.3683 | 4.1839 | 11 |

### Promotion vs. non-promotion (overall)

| Model | Promotion | MAE | RMSE | Obs |
|---|---|---:|---:|---:|
| Last-Value | 0 (non-promo) | 3.7647 | 4.6400 | 17 |
| Moving Average | 0 (non-promo) | 3.2941 | 4.1032 | 17 |
| Last-Value | 1 (promo) | 5.6875 | 6.5907 | 16 |
| Moving Average | 1 (promo) | 4.2083 | 5.3826 | 16 |

<details>
<summary><b>Per-SKU promotion breakdown</b></summary>

| SKU | Promo | n | LV MAE | LV RMSE | MA MAE | MA RMSE |
|---|---|---:|---:|---:|---:|---:|
| SKU-01 | 0 | 6 | 4.0000 | 5.2599 | 2.8333 | 3.6993 |
| SKU-01 | 1 | 5 | 5.8000 | 7.3621 | 5.0000 | 6.9073 |
| SKU-02 | 0 | 5 | 4.8000 | 5.1769 | 3.8000 | 4.5583 |
| SKU-02 | 1 | 6 | 4.8333 | 5.3697 | 3.6667 | 4.7022 |
| SKU-03 | 0 | 6 | 2.6667 | 3.3166 | 3.3333 | 4.0870 |
| SKU-03 | 1 | 5 | 6.6000 | 7.0852 | 4.0667 | 4.2973 |

</details>

**Takeaways**
- Both models show higher errors during promotions, an observed association consistent with univariate baselines that have no promotion features.
- Moving Average is **not** a universal winner: on **SKU-03 non-promo days**, Last-Value achieves lower MAE and RMSE.

---

## 📊 Visualizations

| Demand Over Time | SKU-Wise Demand Trends |
|---|---|
| ![Demand Over Time](outputs/figures/demand_over_time.png) | ![SKU Trends](outputs/figures/sku_demand_trends.png) |

| Actual vs. Predicted (Holdout) | Model Performance |
|---|---|
| ![Actual vs Predicted](outputs/figures/actual_vs_predicted.png) | ![Model Comparison](outputs/figures/model_comparison.png) |

| Overall MAE | Overall RMSE |
|---|---|
| ![MAE](visualizations/mae_comparison.png) | ![RMSE](visualizations/rmse_comparison.png) |

| SKU-Wise Errors | Promotion vs. Non-Promotion |
|---|---|
| ![SKU](visualizations/sku_comparison.png) | ![Promo](visualizations/promotion_comparison.png) |

Additional charts: `promotion_mae_comparison.png`, `promotion_rmse_comparison.png`, `actual_vs_predicted.png` in `visualizations/`.

---

## 🧱 Project Structure

```text
Task-3-Demand-Forecast-Error-Analysis/
├── .github/workflows/ci.yml          # CI: runs pytest
├── data/
│   ├── raw/                          # practice-data, data-dictionary, validation-template (immutable)
│   └── processed/                    # cleaned_data.csv (T2), working_dataset.csv (T3)
├── notebooks/
│   └── 01_chronological_baseline.ipynb
├── src/
│   ├── data_loader.py                # Safe CSV loading & SHA-256 provenance
│   ├── validation.py                 # Schema/domain validation & T01–T12 runner
│   ├── preprocessing.py              # Sorting, parity check, EDA, gap audit
│   ├── baseline_models.py            # Chronological split + Last-Value & Moving Average
│   ├── evaluation.py                 # Paired MAE, RMSE, MAPE, sMAPE
│   ├── visualization.py              # EDA & evaluation charts
│   ├── main.py                       # Task 2 CLI orchestrator
│   ├── forecasting/baselines.py      # Task 3 Case A reuse / Case B reconstruction
│   ├── error_analysis/               # Task 3 metrics, promo analysis & charts
│   ├── task3_validation/validator.py # Task 3 data verification & template validation
│   └── task3_main.py                 # Task 3 CLI orchestrator
├── tests/                            # 32 tests (20 Task 2 + 12 Task 3)
├── outputs/                          # Task 2: forecasts, metrics, figures, validation
├── output/                           # Task 3: forecast_predictions, model/error/promotion comparison CSVs
├── visualizations/                   # Task 3 PNG charts
├── validation/validation-results.csv # Task 3 T01–T07 results
├── evidence/                         # Execution log, pytest log, t01–t07 logs
├── reports/                          # task2_report, analysis_report, assumptions
├── docs/                             # assumptions, methodology, limitations
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🚀 Getting Started

**Install (Windows PowerShell)**
```powershell
git clone https://github.com/leopears2008-cell/Task-3-Demand-Forecast-Error-Analysis.git
cd Task-3-Demand-Forecast-Error-Analysis

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Task 2: chronological baselines**
```bash
python -B src/main.py --with-validation
```
Optional flags: `--train-ratio 0.8 --ma-window 3 --input data/raw/practice-data.csv --output-dir outputs`

**Task 3: forecast error & promotion comparison**
```bash
python -B src/task3_main.py
```
Verifies Task 2 predictions (with reconstruction fallback), writes all CSVs to `output/`, 7 charts to `visualizations/`, runs the T01–T07 suite, and logs to `evidence/`.

**Tests & notebook**
```bash
pytest -v
jupyter nbconvert --to notebook --execute --inplace notebooks/01_chronological_baseline.ipynb
```

---

## ✅ Validation & Testing

| Suite | Result | Coverage |
|---|---|---|
| **Task 2 (T01–T12)** | ✅ Pass | Normal run, empty/missing files, invalid dates, duplicate keys, nulls, invalid promotion, non-numeric units, unsorted input, insufficient MA history, leakage immunity, SKU isolation, zero-demand MAPE safety, byte-identical reproducibility |
| **Task 3 (T01–T07)** | ✅ 7/7 | Normal input, missing/empty input, constraint violations (`promotion=2`, `units=-5`), duplicate keys, missing values without imputation, chronological integrity, empty-subgroup NaN preservation |
| **Pytest** | ✅ 32/32 | 20 Task 2 + 12 Task 3 tests (`evidence/test_results.txt`) |

---

## ⚖️ Assumptions & Limitations

**Assumptions:** raw inputs stay immutable · `sku` is always text · missing/invalid values fail fast with no imputation · empty subgroups return `NaN`, not `0.0`.

**Limitations:**
- Small synthetic dataset (160 rows, 33 holdout rows, only 5–6 rows per SKU × promotion segment)
- Univariate baselines with no promotion predictors
- One-step-ahead (h = 1) horizon only

---

## 📚 Documentation Index

| Document | Purpose |
|---|---|
| [`reports/analysis_report.md`](reports/analysis_report.md) | Task 03 error & promotion analysis |
| [`reports/assumptions.md`](reports/assumptions.md) | Task 03 forecasting, metric and missing-value assumptions |
| [`reports/task2_report.md`](reports/task2_report.md) | Full Task 02 technical report |
| [`docs/assumptions.md`](docs/assumptions.md) | Task 02 input contracts, splitting rules, simulation scope |
| [`docs/methodology.md`](docs/methodology.md) | Workflow, splitting rationale, metric formulas (Tasks 02 & 03) |
| [`docs/limitations.md`](docs/limitations.md) | Univariate scope, sample size, trend lag, schema constraints |
| [`validation/validation-results.csv`](validation/validation-results.csv) | Task 03 T01–T07 matrix |
| [`outputs/validation/validation_report.md`](outputs/validation/validation_report.md) | Detailed Task 02 T01–T12 matrix and evidence |

---

<div align="center">

**Built by [Leo Pears](https://github.com/leopears2008-cell)** · Swynex Technologies ML Engineer Internship

</div>
