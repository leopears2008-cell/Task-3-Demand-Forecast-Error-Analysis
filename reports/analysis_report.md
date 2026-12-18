# Task 03 Error Comparison Report: Forecast Error & Promotion Analysis

**Organization:** Swynex Technologies — ML Engineer Internship  
**Task:** Task 03 — Compare Forecast Errors (Simulated Demand Forecasting)  
**Primary Input:** `data/raw/practice-data.csv` (160 records; SHA-256: `fb5b2c6c2d19513a49b207f7611e6cfbc0f859ab47ce639ff6cfd12553f608a9`)  
**Working Dataset:** `data/processed/working_dataset.csv` (160 records, verified 1:1 parity)  
**Forecast Source:** **Case A** — Verified reuse of Task 2 chronological holdout predictions (`outputs/forecasts/forecasts.csv`, 33 paired holdout observations across 3 SKUs, 100% parity confirmed against reconstructed baselines)

> *This report analyzes a simulated demand forecasting practice dataset (`practice-data.csv`) as part of the Swynex ML Engineer Internship. All findings reflect observed patterns on this synthetic dataset.*

---

## 1. Executive Summary

Both Task 2 chronological baselines (**Last-Value Baseline** and **Moving-Average Baseline**, $k=3$) were evaluated on the exact same **33 paired holdout observations** (`11` per SKU across `SKU-01`, `SKU-02`, and `SKU-03`) using `sklearn.metrics` paired with independent NumPy verification checks.

- **Overall Winner (MAE & RMSE):** **Moving-Average Baseline (`k=3`)** achieved lower error overall:
  - **MAE:** `3.7374` units vs. `4.6970` units (**Last-Value Baseline**) — a reduction of `0.9596` units (`20.43%`).
  - **RMSE:** `4.7666` units vs. `5.6702` units (**Last-Value Baseline**) — a reduction of `0.9036` units (`15.94%`).
- **SKU-Wise Comparison:** Moving-Average (`k=3`) achieved lower overall MAE and RMSE on all three SKUs (`SKU-01`, `SKU-02`, `SKU-03`), though `SKU-01` recorded the highest RMSE under both models (`6.3030` Last-Value; `5.3992` Moving-Average).
- **Promotion vs. Non-Promotion Segmentation:** Forecast errors were substantially higher during promotional observations (`promotion=1`, $n=16$) than non-promotional observations (`promotion=0`, $n=17$) for both models. However, model superiority was **not universal across every SKU × promotion subgroup**: on `SKU-03` during non-promotional periods (`promotion=0`, $n=6$), **Last-Value Baseline** outperformed Moving-Average (`MAE 2.6667` vs. `3.3333`; `RMSE 3.3166` vs. `4.0870`).

---

## 2. Data Verification & Chronological Holdout Integrity

Before error scoring, `data/raw/practice-data.csv` passed all validation checks without modifying the raw file:
- **Shape & Columns:** `160` rows × `4` columns (`date`, `sku`, `units`, `promotion`).
- **Types & Text Preservation:** `sku` preserved strictly as string (`SKU-01`, `SKU-02`, `SKU-03`); `date` parsed strictly as ISO `YYYY-MM-DD`; `units` verified as non-negative integers; `promotion` verified as binary `{0, 1}`.
- **Integrity:** `0` missing values, `0` duplicate `(sku, date)` keys, `0` negative demand values, `0` internal calendar gaps, and strict monotonic chronological sorting per SKU (`data/processed/working_dataset.csv`).
- **Holdout Split (80:20 per SKU):**
  - `SKU-01`: 43 train (`2026-01-01`–`2026-02-12`) / 11 test (`2026-02-13`–`2026-02-23`; 6 non-promo, 5 promo).
  - `SKU-02`: 42 train (`2026-01-01`–`2026-02-11`) / 11 test (`2026-02-12`–`2026-02-22`; 5 non-promo, 6 promo).
  - `SKU-03`: 42 train (`2026-01-01`–`2026-02-11`) / 11 test (`2026-02-12`–`2026-02-22`; 6 non-promo, 5 promo).

---

## 3. Overall Model Comparison (`output/model_comparison.csv`)

| Model | MAE (Units) | RMSE (Units) | Observation Count | Mean Error (Bias) | Max Absolute Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Last-Value Baseline** | 4.6970 | 5.6702 | 33 | +0.3333 | 14.0 |
| **Moving-Average Baseline (`k=3`)** | **3.7374** | **4.7666** | 33 | +0.7677 | 14.0 |

### Interpretation: MAE vs. RMSE & Large Error Influence
- Both models exhibit positive mean signed error (`Actual - Predicted`), indicating slight under-prediction on average (`+0.3333` for Last-Value; `+0.7677` for Moving-Average) due to the upward demand drift from January into late February and promotional demand spikes.
- For both models, **RMSE exceeds MAE by ~1.0 unit** (`5.6702` vs. `4.6970` for Last-Value; `4.7666` vs. `3.7374` for Moving-Average). Because RMSE squares errors before averaging (`squared_error = (actual - predicted)^2`), large single-day misses disproportionately inflate RMSE relative to MAE.
- Specifically, both models share a `14.0`-unit miss (`squared_error = 196.0`) on `SKU-01` on `2026-02-15` (`actual = 41`, `predicted = 27.0`, `promotion = 1`). However, on the following day (`2026-02-16`, `actual = 32`, `promotion = 0`), Last-Value copied the spike (`predicted = 41.0`, error `-9.0`, `squared_error = 81.0`), whereas Moving-Average absorbed only one-third of the spike (`predicted = 31.0`, error `+1.0`, `squared_error = 1.0`). Avoiding that post-spike rebound is the primary reason Moving-Average reduces both MAE and RMSE overall.

---

## 4. SKU-Wise Forecast Error Comparison (`output/error_comparison.csv`)

| SKU | Last-Value MAE | Moving-Average MAE | Better (MAE) | Last-Value RMSE | Moving-Average RMSE | Better (RMSE) | Obs Count |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SKU-01` | 4.8182 | **3.8182** | Moving-Average | 6.3030 | **5.3992** | Moving-Average | 11 |
| `SKU-02` | 4.8182 | **3.7273** | Moving-Average | 5.2829 | **4.6374** | Moving-Average | 11 |
| `SKU-03` | 4.4545 | **3.6667** | Moving-Average | 5.3683 | **4.1839** | Moving-Average | 11 |

### SKU-Wise Findings
1. **Consistent Per-SKU Advantage for Moving-Average:** Across all 3 SKUs, Moving-Average (`k=3`) improves both MAE (`-0.7878` to `-1.0909` units) and RMSE (`-0.6455` to `-1.1844` units).
2. **Highest Error Volatility on `SKU-01`:** `SKU-01` has the highest RMSE for both models (`6.3030` LV; `5.3992` MA), even though `SKU-01` and `SKU-02` share identical Last-Value MAE (`4.8182`). This illustrates why examining RMSE alongside MAE matters: `SKU-01` experienced three large misses under Last-Value (`14.0` on `02-15`, `9.0` on `02-16`, `8.0` on `02-23`), elevating its RMSE well above `SKU-02` (`5.2829`) despite identical average absolute error.
3. **Lowest Error on `SKU-03`:** Both models achieved their lowest MAE on `SKU-03` (`4.4545` LV; `3.6667` MA), and Moving-Average achieved its lowest RMSE (`4.1839`) on `SKU-03`.

---

## 5. Promotion vs. Non-Promotion Error Analysis

> *Important Note:* All findings below reflect **observed associations** between the `promotion` indicator and forecast error magnitudes within the holdout sample; they do **not** establish causal proof from univariate baselines alone.

### 5.1 Overall Promotion Breakdown (`output/overall_promotion_comparison.csv`)

| Model | Promotion | Segment | MAE (Units) | RMSE (Units) | Obs Count |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Last-Value Baseline** | `0` | Non-Promotion | 3.7647 | 4.6400 | 17 |
| **Moving-Average Baseline (`k=3`)** | `0` | Non-Promotion | **3.2941** | **4.1032** | 17 |
| **Last-Value Baseline** | `1` | Promotion | 5.6875 | 6.5907 | 16 |
| **Moving-Average Baseline (`k=3`)** | `1` | Promotion | **4.2083** | **5.3826** | 16 |

- **Observed Association with Promotions:** Across both models, errors are markedly higher during promotional observations (`promotion=1`) than non-promotional observations (`promotion=0`):
  - Last-Value MAE rises by `+1.9228` units (`+51.07%`) and RMSE rises by `+1.9507` units (`+42.04%`) on promotion days.
  - Moving-Average MAE rises by `+0.9142` units (`+27.75%`) and RMSE rises by `+1.2794` units (`+31.18%`) on promotion days.
- Neither baseline uses `promotion` as an input feature; both rely solely on lagged `units`, leaving them unable to anticipate when a promotion starts or ends. Moving-Average handles this transition better on average because it dampens single-day spikes rather than copying them wholesale to $t+1$.

### 5.2 Per-SKU Promotion Breakdown (`output/promotion_error_comparison.csv`)

| SKU | Promotion | Last-Value MAE | Moving-Average MAE | Last-Value RMSE | Moving-Average RMSE | Obs Count |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SKU-01` | `0` (Non-Promo) | 4.0000 | **2.8333** | 5.2599 | **3.6993** | 6 |
| `SKU-01` | `1` (Promo) | 5.8000 | **5.0000** | 7.3621 | **6.9073** | 5 |
| `SKU-02` | `0` (Non-Promo) | 4.8000 | **3.8000** | 5.1769 | **4.5583** | 5 |
| `SKU-02` | `1` (Promo) | 4.8333 | **3.6667** | 5.3697 | **4.7022** | 6 |
| `SKU-03` | `0` (Non-Promo) | **2.6667** | 3.3333 | **3.3166** | 4.0870 | 6 |
| `SKU-03` | `1` (Promo) | 6.6000 | **4.0667** | 7.0852 | **4.2973** | 5 |

### Key Subgroup Insights
1. **No Universal Winner Across All Subgroups:** While Moving-Average wins in 5 of the 6 `(SKU, promotion)` segments, **Last-Value Baseline** outperforms Moving-Average on **`SKU-03` non-promotional days (`promotion=0`)** (`MAE 2.6667` vs. `3.3333`; `RMSE 3.3166` vs. `4.0870`). When `SKU-03` transitioned rapidly between plateau levels (e.g., `35 -> 35` on `02-13`–`02-14`, dropping to `28` on `02-17`, and rising back to `37` on `02-22`), the 3-day trailing average reacted more slowly than single-lag persistence.
2. **Promotional Spike Impact on `SKU-01` and `SKU-03`:** The largest promotional errors appear on `SKU-01` (`RMSE 7.3621` LV; `6.9073` MA) and `SKU-03` (`Last-Value MAE 6.6000`, `RMSE 7.0852`, driven by `+9.0`-unit under-predictions on `02-18` and `02-21`).
3. **`SKU-02` Stability:** `SKU-02` shows relatively similar error magnitudes across `promotion=0` and `promotion=1` (`Last-Value MAE 4.8000` vs. `4.8333`; `Moving-Average MAE 3.8000` vs. `3.6667`), though Moving-Average still outperforms Last-Value in both segments.

---

## 6. Decisions, Recommendations & Limitations

1. **Baseline Selection:** Between the two univariate baselines, **Moving-Average (`k=3`)** is recommended as the stronger overall chronological benchmark (`MAE 3.7374`, `RMSE 4.7666`) because it consistently outperforms Last-Value across overall metrics, all three SKUs, and promotional periods.
2. **Next Modeling Step (Promotion-Aware Models):** Because forecast errors increase substantially during promotional observations (`promotion=1`) for both univariate baselines, future modeling tasks should incorporate `promotion` as an exogenous feature (e.g., seasonal/regression baseline or regularized time-series model with `promotion` and day-lag features) rather than relying solely on univariate lag smoothing.
3. **Key Limitations:**
   - Small holdout sample (`n = 33` rows total; `5–6` rows per `SKU × promotion` cell), which limits statistical power.
   - Univariate formulation ignores known `promotion` schedules.
   - One-step-ahead ($h=1$) rolling evaluation only; multi-step horizons would behave differently.
   - Synthetic internship dataset; findings are not calibrated for production retail operations.
