"""Tests for Task 3 Case A/B baseline loading, split integrity, and leakage prevention."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_models import chronological_split_per_sku, generate_baseline_forecasts
from src.forecasting.baselines import ForecastReuseError, load_or_reconstruct_forecasts
from src.task3_validation.validator import verify_and_prepare_working_dataset


PRACTICE_DATA = PROJECT_ROOT / "data" / "raw" / "practice-data.csv"
TASK2_FORECASTS = PROJECT_ROOT / "outputs" / "forecasts" / "forecasts.csv"


def test_case_a_reuses_task2_forecasts_with_exact_parity(tmp_path: Path) -> None:
    clean_df, _ = verify_and_prepare_working_dataset(
        PRACTICE_DATA, tmp_path / "working.csv"
    )
    bundle_a = load_or_reconstruct_forecasts(
        clean_df, existing_forecasts_path=TASK2_FORECASTS
    )
    bundle_b = load_or_reconstruct_forecasts(clean_df, existing_forecasts_path=None)

    assert bundle_a.source_mode == "CASE_A_REUSED_TASK2"
    assert bundle_b.source_mode == "CASE_B_RECONSTRUCTED"
    assert bundle_a.parity_verified is True
    assert len(bundle_a.forecasts_df) == 33
    assert bundle_a.forecasts_df[["date", "sku", "actual_units", "promotion"]].equals(
        bundle_b.forecasts_df[["date", "sku", "actual_units", "promotion"]]
    )
    assert np.allclose(
        bundle_a.forecasts_df["last_value_forecast"],
        bundle_b.forecasts_df["last_value_forecast"],
    )
    assert np.allclose(
        bundle_a.forecasts_df["moving_average_forecast"],
        bundle_b.forecasts_df["moving_average_forecast"],
    )


def test_corrupt_task2_forecasts_rejected(tmp_path: Path) -> None:
    clean_df, _ = verify_and_prepare_working_dataset(
        PRACTICE_DATA, tmp_path / "working.csv"
    )
    corrupt_fc = pd.read_csv(TASK2_FORECASTS, dtype={"sku": "string", "date": "string"})
    corrupt_fc.loc[0, "last_value_forecast"] = 9999.0
    corrupt_path = tmp_path / "corrupt_forecasts.csv"
    corrupt_fc.to_csv(corrupt_path, index=False)

    with pytest.raises(ForecastReuseError):
        load_or_reconstruct_forecasts(clean_df, existing_forecasts_path=corrupt_path)


def test_chronological_split_integrity_and_zero_leakage(tmp_path: Path) -> None:
    clean_df, _ = verify_and_prepare_working_dataset(
        PRACTICE_DATA, tmp_path / "working.csv"
    )
    split_res = chronological_split_per_sku(clean_df, train_ratio=0.8)

    for _, row in split_res.split_summary_df.iterrows():
        assert row["train_end_date"] < row["test_start_date"]

    base_fc = generate_baseline_forecasts(split_res.train_df, split_res.test_df, ma_window=3)
    pert_test = split_res.test_df.copy()
    last_dates = pert_test.groupby("sku")["date"].transform("max")
    pert_test.loc[pert_test["date"] == last_dates, "units"] = 12345
    pert_fc = generate_baseline_forecasts(split_res.train_df, pert_test, ma_window=3)

    earlier_mask = base_fc["date"] < base_fc.groupby("sku")["date"].transform("max")
    assert np.allclose(
        base_fc.loc[earlier_mask, "last_value_forecast"],
        pert_fc.loc[earlier_mask, "last_value_forecast"],
    )
    assert np.allclose(
        base_fc.loc[earlier_mask, "moving_average_forecast"],
        pert_fc.loc[earlier_mask, "moving_average_forecast"],
    )
