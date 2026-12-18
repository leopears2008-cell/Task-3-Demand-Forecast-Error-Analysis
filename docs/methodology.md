# Forecasting & Validation Methodology

## 1. Original-to-Output Workflow

```
data/raw/practice-data.csv
   │
   ▼  [src/data_loader.py]       Load CSV preserving `sku` as string, verify non-empty file
   ▼  [src/validation.py]        Validate schema, nulls, ISO dates, numeric domains, unique keys
   ▼  [src/preprocessing.py]     Stable mergesort by (sku asc, date asc) + 1:1 parity check + gap audit
   │
   ├──► data/processed/cleaned_data.csv
   │
   ▼  [src/baseline_models.py]   Per-SKU 80:20 chronological split -> Last-Value & Moving-Average (k=3)
   │
   ├──► outputs/forecasts/forecasts.csv
   │
   ▼  [src/evaluation.py]        Paired MAE, RMSE, MAPE, sMAPE on identical holdout samples
   │
   ├──► outputs/metrics/model_comparison.csv
   ├──► outputs/metrics/per_sku_comparison.csv
   └──► outputs/figures/*.png    4 Matplotlib visualizations (EDA, trends, actual vs predicted, comparison)
```

---

## 2. Why Chronological Splitting Is Required Over Random Splitting

In time-series demand forecasting, consecutive observations are temporally ordered and exhibit autocorrelation, trend, and event-driven spikes:
- **Random splitting** places future dates inside the training set and earlier dates inside the test set. A model or rolling statistic can exploit future level shifts and post-event averages to predict the past, yielding unrealistically optimistic error estimates that collapse in real forward deployment.
- **Chronological splitting** enforces `max(train_date) < min(test_date)` per SKU, simulating real forecasting where only historical demand up to the cutoff is available to predict future demand.

---

## 3. Baseline Model Formulations

### Model A: Last-Value Baseline (Naive Persistence)
$$\hat{y}_{s, t} = y_{s, t-1}$$
- Uses the single most recent observed unit demand for SKU $s$ strictly prior to date $t$.
- Serves as a minimal benchmark: any more complex forecasting method should outperform naive persistence to justify added complexity.

### Model B: Moving-Average Baseline (Configurable Window $k$, default $k=3$)
$$\hat{y}_{s, t} = \frac{1}{k} \sum_{i=1}^{k} y_{s, t-i}$$
- Implemented per SKU using trailing `rolling(window=k, min_periods=k).mean().shift(1)`.
- The `.shift(1)` guarantees that observation $y_{s, t}$ is never included in its own forecast, eliminating target leakage.
- Smooths transient single-day promotional spikes (`promotion=1`) at the cost of reacting more slowly to sustained trend shifts.

### One-Step-Ahead vs. Recursive Multi-Step Forecasting
Our implementation evaluates **one-step-ahead ($h=1$) rolling-origin forecasts** on the chronological holdout, matching the assignment equations `Forecast(t) = Actual(t-1)` and `Mean(Previous k observations)`. At each test date $t$, the forecast origin is $t-1$: actual demand $y_{s, t-1}$ is known, while $y_{s, t}$ and all future observations $> t$ are strictly hidden.

By contrast, a **frozen-origin recursive multi-step forecast** from $T_{\text{train}}$ would feed $\hat{y}_{s, T+1}$ back into the predictor to generate $\hat{y}_{s, T+2}, \dots, \hat{y}_{s, T+H}$ without observing intermediate actuals (which causes Last-Value to remain flat at $y_{s, T_{\text{train}}}$ and Moving-Average to converge rapidly to a constant level across the 11-day horizon).

---

## 4. Evaluation Metrics (Plain-English Guide)

- **MAE (Mean Absolute Error):** Average absolute difference $|y_t - \hat{y}_t|$ in demand units. Directly interpretable: an MAE of 3.0 means predictions are off by 3 units on average.
- **RMSE (Root Mean Squared Error):** Square root of the average squared error $\sqrt{\frac{1}{n}\sum (y_t - \hat{y}_t)^2}$. Because errors are squared before averaging, RMSE penalizes large errors (such as missed promotion spikes) more heavily than MAE.
- **MAPE (Mean Absolute Percentage Error):** Average percentage error $\frac{100}{n}\sum \frac{|y_t - \hat{y}_t|}{|y_t|}$. Intuitive scale-free percentage, but mathematically undefined (`NaN`) whenever any $y_t = 0$.
- **sMAPE (Symmetric MAPE):** $\frac{100}{n}\sum \frac{2|y_t - \hat{y}_t|}{|y_t| + |\hat{y}_t|}$ (with $0/0 \equiv 0$). Bounded between $0\%$ and $200\%$ and remains safely defined even when occasional zero-demand observations occur.

---

## 5. Task 03 Extension: Error Comparison & Promotion Analysis

Building directly on the validated Task 2 pipeline (`src/task3_main.py`):

1. **Working Dataset Preparation (`src/task3_validation/validator.py`):** Validates all raw columns, dtypes, ISO dates, string SKU identifiers, missing values, duplicates, negative units, invalid promotions, chronological monotonicity, and calendar coverage, writing `data/processed/working_dataset.csv` without modifying `data/raw/practice-data.csv`.
2. **Case A / Case B Forecast Resolution (`src/forecasting/baselines.py`):** Reuses verified Task 2 predictions (`outputs/forecasts/forecasts.csv`) when present and verified against reconstructed baselines (`CASE_A_REUSED_TASK2`), or reconstructs them chronologically (`CASE_B_RECONSTRUCTED`) when absent.
3. **Row-Level Error Table & Verified Scoring (`src/error_analysis/metrics.py`):** Computes `forecast_error = actual_units - predicted_units`, `absolute_error`, and `squared_error` across paired holdout observations (`output/forecast_predictions.csv`), then aggregates overall (`output/model_comparison.csv`) and per-SKU (`output/error_comparison.csv`) MAE and RMSE via `sklearn.metrics` with independent pure-NumPy cross-verification.
4. **Promotion Error Segmentation (`src/error_analysis/promotion_analysis.py`):** Compares MAE and RMSE across `promotion = 0` and `promotion = 1` overall (`output/overall_promotion_comparison.csv`) and per SKU (`output/promotion_error_comparison.csv`). Empty subgroups emit `NaN` rather than substituting `0.0`, and findings are framed strictly as observed associations.
