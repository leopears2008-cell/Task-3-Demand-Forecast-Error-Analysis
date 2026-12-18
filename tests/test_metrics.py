"""Tests for Task 3 MAE/RMSE metrics, SKU grouping, and promotion segmentation."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.error_analysis.metrics import (
    build_long_predictions_table,
    compute_mae_and_rmse_verified,
    compute_overall_model_comparison,
    compute_sku_error_comparison,
)
from src.error_analysis.promotion_analysis import analyze_promotion_errors


def test_mae_and_rmse_calculation_correctness() -> None:
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 17.0, 30.0, 44.0])
    # Errors: [-2, 3, 0, -4] -> abs=[2,3,0,4] -> MAE=2.25; sq=[4,9,0,16] -> RMSE=sqrt(7.25)
    res = compute_mae_and_rmse_verified(y_true, y_pred)
    assert res.observation_count == 4
    assert res.parity_verified is True
    assert np.isclose(res.mae, 2.25)
    assert np.isclose(res.rmse, np.sqrt(7.25))
    assert np.isclose(res.mae, res.independent_mae)
    assert np.isclose(res.rmse, res.independent_rmse)


def test_empty_metric_inputs_return_nan_never_zero() -> None:
    res = compute_mae_and_rmse_verified(np.array([]), np.array([]))
    assert res.observation_count == 0
    assert np.isnan(res.mae)
    assert np.isnan(res.rmse)


def test_paired_long_table_excludes_incomplete_rows_equally() -> None:
    forecasts_df = pd.DataFrame(
        [
            {
                "date": "2026-01-04",
                "sku": "SKU-01",
                "actual_units": 20,
                "last_value_forecast": 18.0,
                "moving_average_forecast": np.nan,
                "promotion": 0,
            },
            {
                "date": "2026-01-05",
                "sku": "SKU-01",
                "actual_units": 25,
                "last_value_forecast": 20.0,
                "moving_average_forecast": 22.0,
                "promotion": 1,
            },
        ]
    )
    long_df, excluded = build_long_predictions_table(forecasts_df)
    assert excluded == 1
    assert len(long_df) == 2  # 1 valid paired row x 2 models
    overall = compute_overall_model_comparison(long_df)
    assert overall["observation_count"].tolist() == [1, 1]


def test_sku_grouping_correctness() -> None:
    forecasts_df = pd.DataFrame(
        [
            {
                "date": "2026-02-01",
                "sku": "SKU-A",
                "actual_units": 10,
                "last_value_forecast": 8.0,
                "moving_average_forecast": 9.0,
                "promotion": 0,
            },
            {
                "date": "2026-02-02",
                "sku": "SKU-A",
                "actual_units": 14,
                "last_value_forecast": 10.0,
                "moving_average_forecast": 12.0,
                "promotion": 1,
            },
            {
                "date": "2026-02-01",
                "sku": "SKU-B",
                "actual_units": 30,
                "last_value_forecast": 25.0,
                "moving_average_forecast": 29.0,
                "promotion": 0,
            },
        ]
    )
    long_df, _ = build_long_predictions_table(forecasts_df)
    sku_df = compute_sku_error_comparison(long_df)
    assert len(sku_df) == 4
    lv_a = sku_df.loc[(sku_df["sku"] == "SKU-A") & (sku_df["model"] == "Last-Value Baseline")].iloc[0]
    assert lv_a["observation_count"] == 2
    assert np.isclose(lv_a["mae"], 3.0)
    assert np.isclose(lv_a["rmse"], np.sqrt((4.0 + 16.0) / 2.0))


def test_promotion_grouping_and_empty_subgroup_handling() -> None:
    forecasts_df = pd.DataFrame(
        [
            {
                "date": "2026-02-01",
                "sku": "SKU-A",
                "actual_units": 20,
                "last_value_forecast": 16.0,
                "moving_average_forecast": 18.0,
                "promotion": 1,
            },
            {
                "date": "2026-02-02",
                "sku": "SKU-A",
                "actual_units": 24,
                "last_value_forecast": 20.0,
                "moving_average_forecast": 22.0,
                "promotion": 1,
            },
        ]
    )
    long_df, _ = build_long_predictions_table(forecasts_df)
    promo_summary = analyze_promotion_errors(long_df)

    # SKU-A has promotion=1 only, so promotion=0 subgroups must be NaN with count=0
    non_promo = promo_summary.sku_promotion_df.loc[
        promo_summary.sku_promotion_df["promotion"] == 0
    ]
    assert len(non_promo) == 2
    assert (non_promo["observation_count"] == 0).all()
    assert non_promo["mae"].isna().all()
    assert non_promo["rmse"].isna().all()

    promo = promo_summary.sku_promotion_df.loc[
        (promo_summary.sku_promotion_df["promotion"] == 1)
        & (promo_summary.sku_promotion_df["model"] == "Last-Value Baseline")
    ].iloc[0]
    assert promo["observation_count"] == 2
    assert np.isclose(promo["mae"], 4.0)
    assert np.isclose(promo["rmse"], 4.0)
