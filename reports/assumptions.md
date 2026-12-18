# Task 03 Assumptions & Technical Decisions

**Organization:** Swynex Technologies — ML Engineer Internship  
**Task:** Task 03 — Compare Forecast Errors (Simulated Demand Forecasting)

---

## 1. Input Data & Preservation Policy
1. **Immutable Raw Sources:** `data/raw/practice-data.csv` (160 records, 4 columns), `data/raw/data-dictionary.csv`, and `data/raw/validation-template.csv` are never modified in place.
2. **Separate Working Dataset:** All sorting and verification produce `data/processed/working_dataset.csv` (preserving 1:1 record parity with `practice-data.csv` and `data/processed/cleaned_data.csv`).
3. **Identifier & Type Contracts:**
   - `sku` is explicitly loaded and preserved as text (`string` dtype), never coerced to numeric/categorical codes.
   - `date` is strictly parsed using ISO `YYYY-MM-DD` (`pd.to_datetime(..., format="%Y-%m-%d", errors="raise")`).
   - `units` must be non-negative whole integers (`>= 0`).
   - `promotion` must be binary integers in `{0, 1}`.
4. **Missing-Value & Anomaly Policy:** Missing values, invalid dates, negative units, invalid promotion flags, and duplicate `(sku, date)` keys are **never silently imputed, dropped, or coerced**. Validation raises explicit typed exceptions (`MissingValuesError`, `InvalidDateError`, `InvalidDomainValueError`, `DuplicateKeyError`, `EmptyDatasetError`, `FileNotFoundError`).

---

## 2. Forecasting & Chronological Split Assumptions
1. **Task 2 Reuse First (Case A) with Reconstruction Fallback (Case B):**
   - Verified Task 2 predictions in `outputs/forecasts/forecasts.csv` (`33` paired holdout rows) are reused after confirming exact schema, `(sku, date)` alignment, `actual_units`/`promotion` parity, and numerical parity (`atol=1e-6`) against reconstructed baselines.
   - If prior predictions are absent, Case B reconstructs both models chronologically from `working_dataset.csv`.
2. **Chronological 80:20 Split Per SKU:**
   - No random shuffling is permitted. Each SKU is sorted ascending by `date` and split with `floor(0.8 * n)` training observations and `n - floor(0.8 * n)` holdout observations (`SKU-01`: 43/11, `SKU-02`: 42/11, `SKU-03`: 42/11), guaranteeing `max(train_date) < min(test_date)`.
3. **Baseline Formulations (One-Step-Ahead $h=1$):**
   - **Last-Value Baseline:** $\hat{y}_{s,t} = y_{s,t-1}$ (`units.shift(1)` per SKU).
   - **Moving-Average Baseline ($k=3$):** $\hat{y}_{s,t} = \frac{1}{3}\sum_{i=1}^{3} y_{s,t-i}$ (`units.rolling(window=3, min_periods=3).mean().shift(1)` per SKU).
   - The `.shift(1)` ensures zero target leakage from date $t$ or any future date $> t$.

---

## 3. Error Definitions & Metric Verification
1. **Per-Observation Definitions:**
   - `forecast_error` $= y_t - \hat{y}_t$ (`actual_units - predicted_units`; positive values indicate under-prediction, negative values indicate over-prediction).
   - `absolute_error` $= |y_t - \hat{y}_t|$.
   - `squared_error` $= (y_t - \hat{y}_t)^2$.
2. **Aggregate Metrics:**
   - **MAE:** $\frac{1}{n}\sum_{t=1}^{n} |y_t - \hat{y}_t|$ computed with `sklearn.metrics.mean_absolute_error`.
   - **RMSE:** $\sqrt{\frac{1}{n}\sum_{t=1}^{n} (y_t - \hat{y}_t)^2}$ computed with `sklearn.metrics.root_mean_squared_error`.
   - **Independent Check:** Every `sklearn.metrics` call is cross-checked against an independent pure-NumPy computation within `1e-12` tolerance.
3. **Paired Evaluation Guarantee:** Rows missing predictions from either model are excluded from **both** models equally so `observation_count` is strictly comparable (`33` per model).

---

## 4. Promotion Analysis Methodology & Empty-Group Policy
1. **Segmentation:** Holdout rows are segmented into `promotion = 1` ($n=16$ overall) and `promotion = 0` ($n=17$ overall), both overall and per SKU (`5–6` observations per SKU × promotion cell).
2. **Associational Framing:** Differences in MAE/RMSE between `promotion = 1` and `promotion = 0` are reported strictly as **observed associations**, not causal effects.
3. **Empty / Insufficient Subgroups:** If any subgroup contains `0` observations (`observation_count == 0`), MAE and RMSE are recorded as `NaN` — **never** replaced with `0.0`.

---

## 5. Known Limitations
1. Small sample size (`160` total records, `33` holdout rows, `5–6` rows per SKU × promotion segment) increases metric variance.
2. Univariate baselines do not use `promotion` as a predictor, explaining larger errors on promotion days and immediate post-promotion rebounds.
3. Moving-Average (`k=3`) reacts slowly to rapid multi-day level shifts, as observed on `SKU-03` during `promotion=0`.
4. All data is synthetic and intended solely for internship evaluation.
