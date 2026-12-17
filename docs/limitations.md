# Known Limitations

1. **Univariate Baselines Ignore Promotion Covariates:**
   Both Last-Value and Moving-Average rely exclusively on historical `units`. Neither model incorporates the `promotion` indicator, even though promotional days (`promotion=1`) produce noticeable upward demand spikes. Consequently, both baselines systematically under-predict promotional peaks and slightly over-predict on the immediate post-promotion day.
2. **Small Simulated Sample Size:**
   The supplied `practice-data.csv` contains 160 records total (53–54 daily observations per SKU), yielding 33 paired holdout observations (11 per SKU). Error differences on small holdouts have higher variance than multi-year retail datasets.
3. **Lag Bias Under Upward Trend:**
   Because demand in `practice-data.csv` trends upward from January to late February, a trailing unweighted Moving Average (`k=3`) lags slightly behind the level shift compared to a trend-aware model (e.g., Holt's linear exponential smoothing).
4. **One-Step-Ahead Horizon Only:**
   Metrics evaluate next-day ($h=1$) accuracy at a rolling forecast origin. Multi-day replenishment horizons ($h=7$ or $h=14$) where intermediate actuals are unknown would exhibit larger error accumulation.
5. **Strict Daily Schema Assumptions:**
   Input validation requires daily ISO `YYYY-MM-DD` dates, unique `(sku, date)` keys, non-negative whole integer `units`, and binary `{0, 1}` `promotion` flags. Sub-daily timestamps, fractional demand weights, or multi-tier promo codes would require updating `src/validation.py`.
6. **Simulated Practice Context:**
   Results come from a synthetic internship practice dataset and are not calibrated for or deployed in a live production supply-chain environment.
