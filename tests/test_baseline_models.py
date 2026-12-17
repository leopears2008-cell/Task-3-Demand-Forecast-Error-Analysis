"""Tests for Last-Value and Moving-Average baselines, SKU isolation, and no leakage."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_models import (
    InsufficientHistoryError,
    chronological_split_per_sku,
    generate_baseline_forecasts,
    last_value_forecast,
    moving_average_forecast,
)
from src.data_loader import load_csv
from src.preprocessing import sort_time_series
from src.validation import validate_dataframe


PRACTICE_DATA = PROJECT_ROOT / "data" / "raw" / "practice-data.csv"


def test_last_value_and_moving_average_exact_calculations() -> None:
    train_df = pd.DataFrame(
        [
            {"date": "2026-01-01", "sku": "SKU-A", "units": 10, "promotion": 0},
            {"date": "2026-01-02", "sku": "SKU-A", "units": 20, "promotion": 0},
            {"date": "2026-01-03", "sku": "SKU-A", "units": 30, "promotion": 1},
        ]
    )
    test_df = pd.DataFrame(
        [
            {"date": "2026-01-04", "sku": "SKU-A", "units": 40, "promotion": 0},
            {"date": "2026-01-05", "sku": "SKU-A", "units": 50, "promotion": 1},
        ]
    )
    forecasts = generate_baseline_forecasts(train_df, test_df, ma_window=3)
    # 2026-01-04: Last-Value = 30, MA(3) = mean(10, 20, 30) = 20.0
    # 2026-01-05: Last-Value = 40, MA(3) = mean(20, 30, 40) = 30.0
    assert forecasts["last_value_forecast"].tolist() == [30.0, 40.0]
    assert forecasts["moving_average_forecast"].tolist() == [20.0, 30.0]


def test_configurable_moving_average_window() -> None:
    train_df = pd.DataFrame(
        [
            {"date": "2026-01-01", "sku": "SKU-A", "units": 10, "promotion": 0},
            {"date": "2026-01-02", "sku": "SKU-A", "units": 20, "promotion": 0},
            {"date": "2026-01-03", "sku": "SKU-A", "units": 30, "promotion": 0},
            {"date": "2026-01-04", "sku": "SKU-A", "units": 40, "promotion": 0},
        ]
    )
    test_df = pd.DataFrame(
        [{"date": "2026-01-05", "sku": "SKU-A", "units": 50, "promotion": 0}]
    )
    ma_2 = moving_average_forecast(train_df, test_df, window=2)
    ma_4 = moving_average_forecast(train_df, test_df, window=4)
    assert np.isclose(ma_2.iloc[0], 35.0)
    assert np.isclose(ma_4.iloc[0], 25.0)

    with pytest.raises(ValueError):
        moving_average_forecast(train_df, test_df, window=0)


def test_insufficient_moving_average_history_handling() -> None:
    train_df = pd.DataFrame(
        [
            {"date": "2026-01-01", "sku": "SKU-S", "units": 10, "promotion": 0},
            {"date": "2026-01-02", "sku": "SKU-S", "units": 14, "promotion": 0},
        ]
    )
    test_df = pd.DataFrame(
        [
            {"date": "2026-01-03", "sku": "SKU-S", "units": 18, "promotion": 0},
            {"date": "2026-01-04", "sku": "SKU-S", "units": 22, "promotion": 0},
        ]
    )
    ma_non_strict = moving_average_forecast(train_df, test_df, window=3, strict_history=False)
    assert pd.isna(ma_non_strict.iloc[0])
    assert np.isclose(ma_non_strict.iloc[1], 14.0)

    with pytest.raises(InsufficientHistoryError):
        moving_average_forecast(train_df, test_df, window=3, strict_history=True)


def test_no_future_target_leakage() -> None:
    raw = load_csv(PRACTICE_DATA)
    validated, _ = validate_dataframe(raw)
    clean = sort_time_series(validated)
    split_res = chronological_split_per_sku(clean, train_ratio=0.8)

    base_fc = generate_baseline_forecasts(split_res.train_df, split_res.test_df, ma_window=3)

    perturbed_test = split_res.test_df.copy()
    last_rows_idx = perturbed_test.groupby("sku").tail(1).index
    perturbed_test.loc[last_rows_idx, "units"] = 999999
    pert_fc = generate_baseline_forecasts(split_res.train_df, perturbed_test, ma_window=3)

    # All earlier test predictions must remain strictly invariant to future actual demand.
    earlier = ~perturbed_test.index.isin(last_rows_idx)
    assert np.allclose(
        base_fc.loc[earlier, "last_value_forecast"],
        pert_fc.loc[earlier, "last_value_forecast"],
    )
    assert np.allclose(
        base_fc.loc[earlier, "moving_average_forecast"],
        pert_fc.loc[earlier, "moving_average_forecast"],
    )


def test_sku_isolation() -> None:
    train_df = pd.DataFrame(
        [
            {"date": "2026-01-01", "sku": "SKU-01", "units": 10, "promotion": 0},
            {"date": "2026-01-02", "sku": "SKU-01", "units": 12, "promotion": 0},
            {"date": "2026-01-03", "sku": "SKU-01", "units": 14, "promotion": 0},
            {"date": "2026-01-01", "sku": "SKU-02", "units": 50, "promotion": 1},
            {"date": "2026-01-02", "sku": "SKU-02", "units": 60, "promotion": 1},
            {"date": "2026-01-03", "sku": "SKU-02", "units": 70, "promotion": 1},
        ]
    )
    test_df = pd.DataFrame(
        [
            {"date": "2026-01-04", "sku": "SKU-01", "units": 16, "promotion": 0},
            {"date": "2026-01-04", "sku": "SKU-02", "units": 80, "promotion": 0},
        ]
    )
    fc_orig = generate_baseline_forecasts(train_df, test_df, ma_window=3)

    train_mod = train_df.copy()
    train_mod.loc[train_mod["sku"] == "SKU-02", "units"] = 9999
    fc_mod = generate_baseline_forecasts(train_mod, test_df, ma_window=3)

    assert fc_orig.loc[fc_orig["sku"] == "SKU-01"].equals(
        fc_mod.loc[fc_mod["sku"] == "SKU-01"]
    )
    assert last_value_forecast(train_df, test_df).iloc[0] == 14.0
