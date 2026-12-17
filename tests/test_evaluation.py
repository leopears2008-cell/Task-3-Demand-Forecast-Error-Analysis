"""Tests for evaluation metrics, zero-demand MAPE safety, paired alignment, and reproducibility."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import EvaluationError, evaluate_models
from src.main import run_pipeline


PRACTICE_DATA = PROJECT_ROOT / "data" / "raw" / "practice-data.csv"


def test_metrics_computed_on_identical_observations() -> None:
    df = pd.DataFrame(
        [
            {
                "date": "2026-01-04",
                "sku": "SKU-01",
                "actual_units": 10,
                "last_value_forecast": 8.0,
                "moving_average_forecast": np.nan,  # Missing MA prediction must exclude row from BOTH
                "promotion": 0,
            },
            {
                "date": "2026-01-05",
                "sku": "SKU-01",
                "actual_units": 20,
                "last_value_forecast": 10.0,
                "moving_average_forecast": 15.0,
                "promotion": 0,
            },
        ]
    )
    res = evaluate_models(df)
    assert res.evaluated_samples == 1
    assert res.excluded_incomplete_samples == 1
    assert res.comparison_df["evaluated_samples"].tolist() == [1, 1]
    assert res.better_model_mae == "Moving-Average Baseline"


def test_zero_demand_mape_handled_safely_without_silent_removal() -> None:
    df = pd.DataFrame(
        [
            {
                "date": "2026-01-01",
                "sku": "SKU-Z",
                "actual_units": 0,
                "last_value_forecast": 4.0,
                "moving_average_forecast": 2.0,
                "promotion": 0,
            },
            {
                "date": "2026-01-02",
                "sku": "SKU-Z",
                "actual_units": 10,
                "last_value_forecast": 0.0,
                "moving_average_forecast": 5.0,
                "promotion": 0,
            },
        ]
    )
    res = evaluate_models(df)
    assert res.evaluated_samples == 2
    assert res.zero_actual_samples == 1
    assert res.comparison_df["MAPE"].isna().all()
    assert res.comparison_df["sMAPE"].notna().all()
    # Both actual=0 and actual=10 remain included in MAE/RMSE/sMAPE
    assert np.isclose(res.comparison_df.loc[0, "MAE"], 7.0)
    assert np.isclose(res.comparison_df.loc[1, "MAE"], 3.5)


def test_empty_forecasts_raises_evaluation_error() -> None:
    empty_df = pd.DataFrame(
        columns=[
            "date",
            "sku",
            "actual_units",
            "last_value_forecast",
            "moving_average_forecast",
        ]
    )
    with pytest.raises(EvaluationError):
        evaluate_models(empty_df)


def test_pipeline_end_to_end_reproducibility(tmp_path: Path) -> None:
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    run_pipeline(
        input_path=PRACTICE_DATA,
        output_dir=out_a,
        processed_path=out_a / "cleaned_data.csv",
    )
    run_pipeline(
        input_path=PRACTICE_DATA,
        output_dir=out_b,
        processed_path=out_b / "cleaned_data.csv",
    )

    assert (out_a / "cleaned_data.csv").read_text() == (out_b / "cleaned_data.csv").read_text()
    assert (out_a / "forecasts" / "forecasts.csv").read_text() == (
        out_b / "forecasts" / "forecasts.csv"
    ).read_text()
    assert (out_a / "metrics" / "model_comparison.csv").read_text() == (
        out_b / "metrics" / "model_comparison.csv"
    ).read_text()
