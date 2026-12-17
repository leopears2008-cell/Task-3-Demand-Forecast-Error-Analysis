# Assumptions and Design Decisions

This document records all data-handling assumptions and engineering decisions for **Swynex Technologies ML Engineer Internship — Task 02: Build Chronological Baseline** (Simulated Demand Forecasting).

---

## 1. Input & Data Contract Assumptions

1. **Official Dataset Provenance:**
   - Primary input: `data/raw/practice-data.csv` (160 records, 4 columns: `date`, `sku`, `units`, `promotion`).
   - Schema guide: `data/raw/data-dictionary.csv`.
   - Validation template: `data/raw/validation-template.csv` (reused from Task 01).
   - Original raw files are never overwritten or modified in place.
2. **Text Identifier Preservation:** `sku` values (`SKU-01`, `SKU-02`, `SKU-03`) are loaded and preserved strictly as strings without leading/trailing whitespace.
3. **Strict Calendar Date Contract:** `date` values are parsed explicitly as ISO `YYYY-MM-DD` calendar dates (`pd.to_datetime(..., format="%Y-%m-%d", errors="raise")`). Invalid dates (e.g. `2026-02-30` or non-ISO formats) raise `InvalidDateError` rather than being coerced to `NaT`.
4. **Numeric & Domain Constraints:**
   - `units`: whole non-negative integers (`>= 0`). Fractional, negative, or non-numeric strings raise `InvalidDomainValueError`.
   - `promotion`: binary integer indicator in `{0, 1}`. Any other value raises `InvalidDomainValueError`.
5. **Unique `(sku, date)` Composite Key:** Duplicate `(sku, date)` entries raise `DuplicateKeyError` rather than being silently dropped or summed.
6. **No Silent Missing-Value Replacement:** Missing (`NaN`/null) values raise `MissingValuesError`. Missing calendar dates inside a SKU's range are audited and reported rather than fabricated or interpolated.

---

## 2. Chronological Splitting & Modeling Assumptions

1. **No Random Shuffling:** Time-series demand has temporal dependence and trend; random splitting leaks future trend levels into training.
2. **Per-SKU Independent 80:20 Split:** Each SKU is sorted ascending by `date` and split independently via `floor(0.8 * n)` training observations and `n - floor(0.8 * n)` holdout test observations:
   - `SKU-01` (54 rows): 43 train (`2026-01-01`–`2026-02-12`), 11 test (`2026-02-13`–`2026-02-23`).
   - `SKU-02` (53 rows): 42 train (`2026-01-01`–`2026-02-11`), 11 test (`2026-02-12`–`2026-02-22`).
   - `SKU-03` (53 rows): 42 train (`2026-01-01`–`2026-02-11`), 11 test (`2026-02-12`–`2026-02-22`).
   Notice that `SKU-02` and `SKU-03` end one day earlier than `SKU-01`; splitting per SKU preserves each product's exact 80:20 chronological proportion.
3. **One-Step-Ahead Rolling Origin:** Following the assignment definitions (`Forecast(t) = Actual(t-1)` and `Forecast(t) = Mean(Previous k observations)`), forecasts at each holdout date `t` use only actual demand strictly prior to `t` (`<= t-1`).
4. **Warm-Up & Insufficient History:**
   - Last-Value requires at least `1` prior observation (`len(train_sku) >= 1`).
   - Moving-Average with window `k` (default `k=3`) requires `k` prior observations (`min_periods=k`). When fewer than `k` prior observations exist and `strict_history=False`, `NaN` is emitted instead of fabricating from a partial window; with `strict_history=True`, `InsufficientHistoryError` is raised.
5. **Paired Model Evaluation:** Both baselines are scored on the exact same non-null holdout subset (`evaluated_samples`) so comparisons are strictly fair.
6. **Zero-Demand Safety in MAPE:** Standard MAPE divides by `actual_units`. If any evaluated actual is `0`, `MAPE` returns `NaN` without silently dropping zeros, while `MAE`, `RMSE`, and `sMAPE` remain well-defined.

---

## 3. Simulation Scope

This is a **fictional practice project** completed for the Swynex Technologies ML Engineer Internship. All demand and promotion records are simulated and do not represent a real business or production system.
