# Swynex Demand Forecasting — Chronological Baseline & Error Analysis

**Swynex Technologies · ML Engineer Internship · Task 02 (Build Chronological Baseline) & Task 03 (Compare Forecast Errors)**

> *This is a simulated demand forecasting practice project completed as part of an internship assignment. It does not represent a real client deployment.*

---

## 1. Objective & Problem Statement

This project implements, validates, and compares two leakage-free chronological demand forecasting baselines on daily SKU-level simulated demand data:

1. **Last-Value Baseline (Naive Persistence):** $\text{Forecast}(t) = \text{Actual}(t-1)$
2. **Moving-Average Baseline (Configurable Window, default $k=3$):** $\text{Forecast}(t) = \text{Mean}(\text{Previous } k \text{ observations})$

Building upon Task 01's strict data-engineering foundation (text SKU preservation, strict ISO date validation, duplicate-key rejection, zero silent imputation, and per-SKU continuity auditing), Task 02 evaluates both baselines on a strict **80:20 per-SKU chronological holdout** so that no future observations ever leak into training or forecast generation.

---

## 2. Dataset Description

- **Primary Input:** [`data/raw/practice-data.csv`](data/raw/practice-data.csv) (160 records, 4 fields; SHA-256: `fb5b2c6c2d19513a49b207f7611e6cfbc0f859ab47ce639ff6cfd12553f608a9`)
- **Data Dictionary:** [`data/raw/data-dictionary.csv`](data/raw/data-dictionary.csv)
- **Validation Template:** [`data/raw/validation-template.csv`](data/raw/validation-template.csv)

| Field | Example | Description |
| :--- | :--- | :--- |
| `date` | `2026-01-01` | ISO `YYYY-MM-DD` calendar date |
| `sku` | `SKU-01` | Synthetic product identifier preserved strictly as text |
| `units` | `21` | Fictional daily demand units (whole non-negative integer) |
| `promotion` | `0` | Fictional binary promotion indicator (`0` or `1`) |

**Observed Dataset Summary:**
- **SKUs:** 3 (`SKU-01`: 54 records from `2026-01-01` to `2026-02-23`; `SKU-02`: 53 records from `2026-01-01` to `2026-02-22`; `SKU-03`: 53 records from `2026-01-01` to `2026-02-22`)
- **Data Quality:** 0 missing values, 0 duplicate `(sku, date)` keys, 0 internal calendar gaps
- **Demand Range:** 15 to 41 units (mean `28.38`, median `28.0`)

---

## 3. Project Architecture

```text
swynex-chronological-baseline/
├── .github/workflows/ci.yml              # GitHub Actions workflow running pytest
├── data/
│   ├── raw/
│   │   ├── practice-data.csv             # Official input (immutable)
│   │   ├── data-dictionary.csv           # Official field definitions
│   │   └── validation-template.csv       # Validation matrix template
│   ├── processed/
│   │   ├── cleaned_data.csv              # Task 2 validated, sorted (sku, date) output
│   │   └── working_dataset.csv           # Task 3 verified working dataset
│   └── README.md
├── notebooks/
│   └── 01_chronological_baseline.ipynb   # Executed end-to-end baseline notebook
├── src/
│   ├── __init__.py
│   ├── data_loader.py                    # Safe CSV loading & SHA-256 provenance
│   ├── validation.py                     # Schema/domain validation & T01-T12 runner
│   ├── preprocessing.py                  # Stable sorting, parity check, EDA, gap audit
│   ├── baseline_models.py                # Chronological split + Last-Value & Moving-Average
│   ├── evaluation.py                     # Paired MAE, RMSE, MAPE, sMAPE evaluation
│   ├── visualization.py                  # Matplotlib EDA & forecast evaluation charts
│   ├── main.py                           # Task 2 CLI orchestrator
│   ├── forecasting/baselines.py          # Task 3 Case A reuse / Case B reconstruction
│   ├── error_analysis/                   # Task 3 sklearn+verified metrics, promo analysis & charts
│   ├── task3_validation/validator.py     # Task 3 data verification & template validation suite
│   └── task3_main.py                     # Task 3 end-to-end CLI orchestrator
├── tests/
│   ├── test_data_validation.py           # Task 2 loading, schema, null, duplicate & domain tests
│   ├── test_chronological_split.py       # Task 2 strict train < test precedence & history tests
│   ├── test_baseline_models.py           # Task 2 exactness, window config, isolation & no-leakage
│   ├── test_evaluation.py                # Task 2 paired alignment, zero-demand MAPE, reproducibility
│   ├── test_metrics.py                   # Task 3 MAE/RMSE verification, SKU & promo grouping tests
│   ├── test_forecasting.py               # Task 3 Case A/B parity, split integrity & leakage tests
│   └── test_validation.py                # Task 3 T01-T07 validation & pipeline reproducibility tests
├── outputs/                              # Task 2 outputs preserved intact
│   ├── forecasts/forecasts.csv           # Holdout predictions (33 rows)
│   ├── metrics/                          # model_comparison, per_sku_comparison, split_summary
│   ├── figures/                          # Task 2 charts
│   └── validation/                       # Task 2 T01-T12 validation matrix & logs
├── output/                               # Task 3 deliverables
│   ├── forecast_predictions.csv          # Row-level forecast, error, |error|, error^2 (66 rows)
│   ├── model_comparison.csv              # Overall MAE & RMSE comparison across models
│   ├── error_comparison.csv              # SKU-wise MAE & RMSE comparison (6 rows)
│   ├── promotion_error_comparison.csv    # SKU x promotion MAE & RMSE comparison (12 rows)
│   └── overall_promotion_comparison.csv  # Overall promotion vs non-promotion MAE & RMSE (4 rows)
├── visualizations/                       # Task 3 Matplotlib PNG charts
│   ├── mae_comparison.png
│   ├── rmse_comparison.png
│   ├── sku_comparison.png
│   ├── promotion_mae_comparison.png
│   ├── promotion_rmse_comparison.png
│   ├── promotion_comparison.png
│   └── actual_vs_predicted.png
├── validation/
│   └── validation-results.csv            # Task 3 template-aligned T01-T07 validation results
├── evidence/
│   ├── execution_log.txt                 # Task 3 reproducible execution trace
│   ├── test_results.txt                  # Full pytest execution log (32/32 PASS)
│   └── t01_*.log .. t07_*.log            # Task 3 validation case evidence logs
├── reports/
│   ├── task2_report.md                   # Task 2 technical summary report
│   ├── analysis_report.md                # Task 3 error & promotion comparison report
│   └── assumptions.md                    # Task 3 assumptions, error definitions & limitations
├── docs/
│   ├── assumptions.md                    # Task 2 data contracts & modeling assumptions
│   ├── methodology.md                    # Task 2 & Task 3 workflow, baselines & metrics guide
│   └── limitations.md                    # Known scope & modeling limitations
├── requirements.txt
├── LICENSE
└── README.md
```

**Technologies:** Python 3.12+, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `pytest`, `jupyter` / `nbconvert`.

---

## 4. Methodology

### 4.1 Data Processing & Chronological Holdout
1. **Strict Ingestion & Validation:** Loads `sku` as text, enforces ISO `YYYY-MM-DD` dates, unique `(sku, date)` keys, non-negative integer `units`, and binary `{0, 1}` `promotion`. Never silently drops or imputes invalid/missing records.
2. **Chronological Sorting:** Stable mergesort by `sku` ascending then `date` ascending, verified via 1:1 record preservation parity checks and exported to `data/processed/cleaned_data.csv`.
3. **Why Chronological Splitting Instead of Random Splitting:** Time-series demand carries temporal autocorrelation, trend, and promotional carryover. Randomly shuffling rows leaks future demand levels and post-promotion dynamics into training, inflating apparent accuracy. Splitting chronologically guarantees `max(train_date) < min(test_date)` for every SKU:
   - `SKU-01`: 43 train (`2026-01-01`–`2026-02-12`) / 11 test (`2026-02-13`–`2026-02-23`)
   - `SKU-02`: 42 train (`2026-01-01`–`2026-02-11`) / 11 test (`2026-02-12`–`2026-02-22`)
   - `SKU-03`: 42 train (`2026-01-01`–`2026-02-11`) / 11 test (`2026-02-12`–`2026-02-22`)

### 4.2 Baseline Models & One-Step-Ahead Formulation
- **Last-Value Baseline:** Uses `units.shift(1)` per SKU independently (`Forecast(t) = Actual(t-1)`).
- **Moving-Average Baseline ($k=3$):** Uses `units.rolling(window=k, min_periods=k).mean().shift(1)` per SKU independently (`Forecast(t) = Mean(t-k, ..., t-1)`).
- **Forecast Horizon:** Both models execute **one-step-ahead ($h=1$) rolling-origin forecasts** matching the assignment formulas: at test date $t$, only actual observations strictly prior to $t$ (`<= t-1`) are used. Insufficient trailing history emits `NaN` (or raises `InsufficientHistoryError` when `strict_history=True`) rather than fabricating partial-window estimates.

### 4.3 Evaluation Metrics & Validation
- **MAE:** Average absolute error in units.
- **RMSE:** Root mean squared error in units (penalizes large errors such as promotion spikes more heavily).
- **MAPE:** Mean absolute percentage error (returns `NaN` safely without division-by-zero if any actual value equals `0`).
- **sMAPE:** Symmetric percentage error, well-defined even at zero demand.
- **Paired Comparison:** Any incomplete row (`NaN` forecast) is excluded from **both** models equally before scoring so `evaluated_samples` is strictly identical.
- **Validation Suite (`T01`–`T12`):** Verifies normal execution, empty/missing files, invalid dates, duplicate keys, nulls, invalid promotion values, non-numeric units, unsorted inputs, insufficient moving-average history, chronological leakage immunity, SKU isolation, zero-demand MAPE safety, and byte-identical reproducibility.

---

## 5. Actual Computed Results

Evaluated on **33 paired chronological holdout observations** (`11` per SKU):

| Model | MAE | RMSE | MAPE (%) | sMAPE (%) | Evaluated Samples |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Last-Value Baseline** | 4.6970 | 5.6702 | 14.1440 | 14.2944 | 33 |
| **Moving-Average Baseline (`k=3`)** | **3.7374** | **4.7666** | **11.2612** | **11.3376** | 33 |

**Key Finding:** The **Moving-Average Baseline (`k=3`)** outperforms the Last-Value Baseline across every computed metric (`MAE` lower by `0.9596` units; `RMSE` lower by `0.9036` units; `MAPE` lower by `2.8828` percentage points). Smoothing the preceding 3 days reduces sensitivity to single-day promotional spikes (`promotion=1` averages `31.09` units vs. `26.05` non-promo units) that otherwise cause Last-Value to overshoot on the following day.

---

## 6. Visualizations

| Demand Over Time | SKU-Wise Demand Trends |
| :---: | :---: |
| ![Demand Over Time](outputs/figures/demand_over_time.png) | ![SKU Demand Trends](outputs/figures/sku_demand_trends.png) |

| Actual vs. Predicted (Holdout) | Model Performance Comparison |
| :---: | :---: |
| ![Actual vs Predicted](outputs/figures/actual_vs_predicted.png) | ![Model Comparison](outputs/figures/model_comparison.png) |

---

## 7. Installation, Execution & Reproducibility

### Installation (Windows PowerShell)
```powershell
git clone https://github.com/leopears2008-cell/Task-3-Demand-Forecast-Error-Analysis.git
cd Task-3-Demand-Forecast-Error-Analysis

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run End-to-End Pipeline & Validation Suite

#### Task 2 Pipeline (Chronological Baselines)
```powershell
python -B src/main.py --with-validation
```
Optional flags: `--train-ratio 0.8` `--ma-window 3` `--input data/raw/practice-data.csv` `--output-dir outputs`.

#### Task 3 Pipeline (Forecast Error & Promotion Comparison)
```powershell
python -B src/task3_main.py
```
This reuses and verifies Task 2 holdout predictions (`outputs/forecasts/forecasts.csv`, with chronological reconstruction fallback if absent), generates all CSV deliverables under `output/`, generates all 7 charts under `visualizations/`, executes the `validation-template.csv` validation suite (`T01`–`T07`) into `validation/validation-results.csv`, and writes logs under `evidence/`.

### Run Automated Tests (`pytest`)
```powershell
pytest -v
```

### Execute Notebook End-to-End
```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/01_chronological_baseline.ipynb
```

---

## 8. Task 03: Forecast Error & Promotion Comparison

### 8.1 Task 3 Objective
Task 03 extends Task 01 (data engineering & validation) and Task 02 (chronological baselines) to:
1. Calculate **MAE** and **RMSE** overall and per SKU using `sklearn.metrics` verified against independent NumPy checks.
2. Compare **Last-Value Baseline** and **Moving-Average Baseline (`k=3`)** on identical chronological holdout observations.
3. Inspect forecast errors across **promotional (`promotion=1`)** and **non-promotional (`promotion=0`)** periods overall and per SKU.
4. Validate normal, missing/empty, and constraint-violation scenarios against `data/raw/validation-template.csv`.
5. Produce reproducible CSVs, PNG visualizations, execution evidence, and technical analysis reports.

### 8.2 Error Definitions & Chronological Methodology
- **Forecast Error:** `actual_units - predicted_units`
- **Absolute Error:** `|actual_units - predicted_units|`
- **Squared Error:** `(actual_units - predicted_units)^2`
- **MAE:** $\frac{1}{n}\sum_{t=1}^{n} |y_t - \hat{y}_t|$
- **RMSE:** $\sqrt{\frac{1}{n}\sum_{t=1}^{n} (y_t - \hat{y}_t)^2}$
- **Case A Provenance:** Reuses the 33 verified Task 2 holdout predictions (`outputs/forecasts/forecasts.csv`) after verifying exact `(sku, date)` alignment, actual/promotion parity, and numerical agreement with reconstructed leakage-free baselines (`80:20` per-SKU split, `k=3`, `.shift(1)`).

### 8.3 Actual Overall & SKU-Wise Results (`n = 33` Paired Observations)

**Overall (`output/model_comparison.csv`):**

| Model | MAE (Units) | RMSE (Units) | Obs Count | Mean Error (Bias) | Max Abs Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Last-Value Baseline** | 4.6970 | 5.6702 | 33 | +0.3333 | 14.0 |
| **Moving-Average Baseline (`k=3`)** | **3.7374** | **4.7666** | 33 | +0.7677 | 14.0 |

**Per-SKU (`output/error_comparison.csv`):**

| SKU | Last-Value MAE | Moving-Average MAE | Last-Value RMSE | Moving-Average RMSE | Obs Count |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SKU-01` | 4.8182 | **3.8182** | 6.3030 | **5.3992** | 11 |
| `SKU-02` | 4.8182 | **3.7273** | 5.2829 | **4.6374** | 11 |
| `SKU-03` | 4.4545 | **3.6667** | 5.3683 | **4.1839** | 11 |

### 8.4 Promotion vs. Non-Promotion Error Analysis (Observed Associations)

**Overall Promotion Breakdown (`output/overall_promotion_comparison.csv`):**

| Model | Promotion | MAE (Units) | RMSE (Units) | Obs Count |
| :--- | :---: | :---: | :---: | :---: |
| **Last-Value Baseline** | `0` (Non-Promo) | 3.7647 | 4.6400 | 17 |
| **Moving-Average Baseline (`k=3`)** | `0` (Non-Promo) | **3.2941** | **4.1032** | 17 |
| **Last-Value Baseline** | `1` (Promo) | 5.6875 | 6.5907 | 16 |
| **Moving-Average Baseline (`k=3`)** | `1` (Promo) | **4.2083** | **5.3826** | 16 |

**Per-SKU Promotion Breakdown (`output/promotion_error_comparison.csv`):**
- `SKU-01` (`promo=0`, $n=6$): LV `MAE=4.0000, RMSE=5.2599` | MA **`MAE=2.8333, RMSE=3.6993`**
- `SKU-01` (`promo=1`, $n=5$): LV `MAE=5.8000, RMSE=7.3621` | MA **`MAE=5.0000, RMSE=6.9073`**
- `SKU-02` (`promo=0`, $n=5$): LV `MAE=4.8000, RMSE=5.1769` | MA **`MAE=3.8000, RMSE=4.5583`**
- `SKU-02` (`promo=1`, $n=6$): LV `MAE=4.8333, RMSE=5.3697` | MA **`MAE=3.6667, RMSE=4.7022`**
- `SKU-03` (`promo=0`, $n=6$): LV **`MAE=2.6667, RMSE=3.3166`** | MA `MAE=3.3333, RMSE=4.0870`
- `SKU-03` (`promo=1`, $n=5$): LV `MAE=6.6000, RMSE=7.0852` | MA **`MAE=4.0667, RMSE=4.2973`**

Both models exhibit higher errors during promotional periods (`promotion=1`), an **observed association** consistent with univariate baselines lacking `promotion` features. Notably, Moving-Average is **not** a universal winner across all subgroups: on `SKU-03` during non-promotional days (`promotion=0`), Last-Value achieves lower MAE and RMSE.

### 8.5 Task 3 Visualizations

| Overall MAE Comparison | Overall RMSE Comparison |
| :---: | :---: |
| ![MAE Comparison](visualizations/mae_comparison.png) | ![RMSE Comparison](visualizations/rmse_comparison.png) |

| SKU-Wise Error Comparison | Promotion vs. Non-Promotion Comparison |
| :---: | :---: |
| ![SKU Comparison](visualizations/sku_comparison.png) | ![Promotion Comparison](visualizations/promotion_comparison.png) |

Additional charts: [`visualizations/promotion_mae_comparison.png`](visualizations/promotion_mae_comparison.png), [`visualizations/promotion_rmse_comparison.png`](visualizations/promotion_rmse_comparison.png), and [`visualizations/actual_vs_predicted.png`](visualizations/actual_vs_predicted.png).

### 8.6 Validation Results & Automated Tests
- **Task 3 Template Validation (`validation/validation-results.csv`):** **7 / 7 PASS** (`T01` Normal input, `T02` Missing/empty input, `T03` Constraint violation for invalid `promotion=2` and negative `units=-5`, `T04` Duplicate `(date, sku)`, `T05` Missing values without silent imputation, `T06` Chronological integrity & zero leakage, `T07` Empty promotion subgroup `NaN` preservation).
- **Pytest Suite (`tests/`):** **32 / 32 PASS** (`evidence/test_results.txt`), covering both the 20 Task 2 tests and 12 Task 3 tests (`test_metrics.py`, `test_forecasting.py`, `test_validation.py`).

### 8.7 Assumptions & Limitations Summary
- **Assumptions:** Raw inputs remain immutable; `sku` is preserved strictly as text; missing/invalid values fail fast without imputation; empty subgroups return `NaN` rather than `0.0`. See [`reports/assumptions.md`](reports/assumptions.md).
- **Limitations:** Small synthetic dataset (`160` total rows, `33` holdout rows, `5–6` rows per `SKU × promotion` segment), univariate baselines omit `promotion` predictors, and evaluation covers one-step-ahead ($h=1$) horizons only.

---

## 9. Documentation Index

- [`reports/analysis_report.md`](reports/analysis_report.md) — Complete Task 03 error comparison & promotion analysis report
- [`reports/assumptions.md`](reports/assumptions.md) — Task 03 forecasting, metric, missing-value, and promotion methodology assumptions
- [`reports/task2_report.md`](reports/task2_report.md) — Full Task 02 technical report
- [`docs/assumptions.md`](docs/assumptions.md) — Task 02 input contracts, splitting rules, and simulation scope
- [`docs/methodology.md`](docs/methodology.md) — Combined Task 02 & Task 03 workflow, splitting, baselines, and metric formulas
- [`docs/limitations.md`](docs/limitations.md) — Known scope & modeling limitations
- [`validation/validation-results.csv`](validation/validation-results.csv) — Task 03 T01–T07 validation matrix
- [`outputs/validation/validation_report.md`](outputs/validation/validation_report.md) — Task 02 T01–T12 validation matrix and evidence links
