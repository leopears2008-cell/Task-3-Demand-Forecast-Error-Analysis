# Validation Report — Task 02: Build Chronological Baseline

**Total Test Cases Executed:** 12  
**Passed:** 12 / 12  
**Synthetic Fixtures Location:** `outputs/validation/synthetic_data/` (kept strictly separate from `data/raw/practice-data.csv`)

## Validation Matrix

| Test ID | Scenario | Expected Result | Observed Result | Status | Evidence |
| :--- | :--- | :--- | :--- | :---: | :--- |
| T01 | Normal case (official practice-data.csv) | Exit 0; 33 chronological holdout rows; both Last-Value and Moving-Average forecasts and metrics generated. | Exit 0; 33 forecasts and 2 model metric rows generated. | **PASS** | `outputs/validation/evidence/t01_normal_case.log` |
| T02 | Empty or missing input | Non-zero exit with EmptyDatasetError (empty CSV) and FileNotFoundError (missing file). | Empty exit=1 (EmptyDatasetError); Missing exit=1 (FileNotFoundError). | **PASS** | `outputs/validation/evidence/t02_empty_and_missing.log` |
| T03 | Invalid input (invalid calendar date 2026-02-30) | Non-zero exit with InvalidDateError; invalid date is never silently coerced. | Exit 1; PIPELINE ERROR [InvalidDateError]: Invalid calendar date encountered: day is out of range for month. You might want to try: | **PASS** | `outputs/validation/evidence/t03_invalid_date.log` |
| T04 | Duplicate (sku, date) records | DuplicateKeyError raised without silently deduplicating or averaging rows. | Exit 1; PIPELINE ERROR [DuplicateKeyError]: Duplicate (sku, date) combination(s) detected (2 conflicting rows). Sample keys: [{'sku': 'SKU-01', 'date': '2026-01-02'}]. | **PASS** | `outputs/validation/evidence/t04_duplicate_sku_date.log` |
| T05 | Missing values (NaN in units) | MissingValuesError raised; missing demand never silently imputed. | Exit 1; PIPELINE ERROR [MissingValuesError]: Missing (NaN/null) values detected in required columns: {'units': 1}. | **PASS** | `outputs/validation/evidence/t05_missing_values.log` |
| T06 | Invalid promotion value (promotion=2) | InvalidDomainValueError raised for non-binary promotion indicator. | Exit 1; PIPELINE ERROR [InvalidDomainValueError]: Column 'promotion' must contain binary values 0 or 1. Found: [2]. | **PASS** | `outputs/validation/evidence/t06_invalid_promotion.log` |
| T07 | Non-numeric units ('twenty') | InvalidDomainValueError raised for non-numeric units. | Exit 1; PIPELINE ERROR [InvalidDomainValueError]: Column 'units' must contain whole numeric integers. Invalid sample(s): ['twenty']. | **PASS** | `outputs/validation/evidence/t07_non_numeric_units.log` |
| T08 | Unsorted chronological input | Records sorted ascending by (sku, date) prior to 80:20 chronological split. | Sorted dates=['2026-01-01', '2026-01-02', '2026-01-03', '2026-01-04', '2026-01-05']; test=['2026-01-05']. | **PASS** | `outputs/validation/evidence/t08_unsorted_input.log` |
| T09 | Insufficient moving-average history (k=3, train=2) | First test forecast is NaN (not fabricated from partial window); second uses [10,14,18] -> 14.0. | Pred[0]=nan, Pred[1]=14.00. | **PASS** | `outputs/validation/evidence/t09_insufficient_ma_history.log` |
| T10 | Chronological leakage check | Train dates < test dates per SKU; future test perturbation leaves earlier forecasts identical. | Strict precedence=True; LV invariant=True; MA invariant=True. | **PASS** | `outputs/validation/evidence/t10_chronological_leakage.log` |
| T11 | SKU history isolation | Modifying SKU-02 demand history has zero effect on SKU-01 forecasts. | SKU-01 forecast frame identical=True. | **PASS** | `outputs/validation/evidence/t11_sku_isolation.log` |
| T12 | Zero-demand MAPE safety and deterministic reproducibility | MAPE=NaN when actual_units=0 (no ZeroDivisionError), sMAPE finite, repeated runs byte-identical. | MAPE NaN=True; sMAPE finite=True; reproducible=True. | **PASS** | `outputs/validation/evidence/t12_zero_mape_and_reproducibility.log` |

## Key Guarantees Verified

- Official input `data/raw/practice-data.csv` (160 rows) passes all schema, date, key, and domain checks.
- Empty, missing, invalid-date, missing-value, non-numeric-unit, invalid-promotion, and duplicate-key inputs fail fast without silent coercion.
- Chronological holdout enforces `max(train_date) < min(test_date)` per SKU with zero future-target leakage and complete SKU isolation.
- Zero-demand observations do not trigger division-by-zero failures in MAPE and are scored safely by MAE, RMSE, and sMAPE.
- Consecutive pipeline executions produce byte-identical `forecasts.csv` and `model_comparison.csv` outputs.
