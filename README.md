# Swynex Chronological Baseline — Simulated Demand Forecasting

**Swynex Technologies · ML Engineer Internship · Task 02: Build Chronological Baseline**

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
│   │   └── cleaned_data.csv              # Validated, sorted (sku, date) output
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
│   └── main.py                           # End-to-end CLI orchestrator
├── tests/
│   ├── test_data_validation.py           # Loading, schema, null, duplicate & domain tests
│   ├── test_chronological_split.py       # Strict train < test precedence & history tests
│   ├── test_baseline_models.py           # Exactness, window config, isolation & no-leakage
│   └── test_evaluation.py                # Paired alignment, zero-demand MAPE, reproducibility
├── outputs/
│   ├── forecasts/forecasts.csv           # Holdout predictions (33 rows)
│   ├── metrics/model_comparison.csv      # Overall paired model comparison
│   ├── metrics/per_sku_comparison.csv    # Per-SKU metric breakdown
│   ├── metrics/split_summary.csv         # Per-SKU train/test date boundaries
│   ├── figures/                          # demand_over_time, sku_demand_trends, actual_vs_predicted, model_comparison
│   └── validation/                       # validation_results.csv, validation_report.md, logs & synthetic fixtures
├── reports/task2_report.md               # Comprehensive technical summary report
├── docs/
│   ├── assumptions.md                    # Data contracts & modeling assumptions
│   ├── methodology.md                    # Workflow, splitting, baselines & metrics guide
│   └── limitations.md                    # Known scope & modeling limitations
├── requirements.txt
├── LICENSE
└── README.md
```

**Technologies:** Python 3.12+, `pandas`, `numpy`, `matplotlib`, `pytest`, `jupyter` / `nbconvert`.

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
git clone https://github.com/leopears2008-cell/swynex-chronological-baseline.git
cd swynex-chronological-baseline

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run End-to-End Pipeline & Validation Suite
```powershell
python -B src/main.py --with-validation
```
Optional flags: `--train-ratio 0.8` `--ma-window 3` `--input data/raw/practice-data.csv` `--output-dir outputs`.

### Run Automated Tests (`pytest`)
```powershell
pytest -v
```

### Execute Notebook End-to-End
```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/01_chronological_baseline.ipynb
```

---

## 8. Documentation Index

- [`docs/assumptions.md`](docs/assumptions.md) — Input contracts, splitting rules, and simulation scope
- [`docs/methodology.md`](docs/methodology.md) — Pipeline workflow, chronological splitting rationale, and metric formulas
- [`docs/limitations.md`](docs/limitations.md) — Univariate scope, small sample size, trend lag, and schema constraints
- [`reports/task2_report.md`](reports/task2_report.md) — Full Task 02 technical report
- [`outputs/validation/validation_report.md`](outputs/validation/validation_report.md) — Detailed T01–T12 validation matrix and evidence links
