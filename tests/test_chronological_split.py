"""Tests proving chronological per-SKU splitting prevents future leakage."""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_models import InsufficientHistoryError, chronological_split_per_sku
from src.data_loader import load_csv
from src.preprocessing import sort_time_series
from src.validation import validate_dataframe


PRACTICE_DATA = PROJECT_ROOT / "data" / "raw" / "practice-data.csv"


def test_training_dates_strictly_precede_test_dates_per_sku() -> None:
    raw = load_csv(PRACTICE_DATA)
    validated, _ = validate_dataframe(raw)
    clean = sort_time_series(validated)

    split_res = chronological_split_per_sku(clean, train_ratio=0.8)
    assert len(split_res.train_df) == 127
    assert len(split_res.test_df) == 33

    for sku in sorted(clean["sku"].unique()):
        train_dates = pd.to_datetime(
            split_res.train_df.loc[split_res.train_df["sku"] == sku, "date"]
        )
        test_dates = pd.to_datetime(
            split_res.test_df.loc[split_res.test_df["sku"] == sku, "date"]
        )
        assert train_dates.max() < test_dates.min()
        assert train_dates.is_monotonic_increasing
        assert test_dates.is_monotonic_increasing


def test_unsorted_input_still_produces_chronological_split() -> None:
    shuffled = pd.DataFrame(
        [
            {"date": "2026-01-05", "sku": "SKU-01", "units": 15, "promotion": 0},
            {"date": "2026-01-01", "sku": "SKU-01", "units": 10, "promotion": 0},
            {"date": "2026-01-04", "sku": "SKU-01", "units": 14, "promotion": 1},
            {"date": "2026-01-02", "sku": "SKU-01", "units": 11, "promotion": 0},
            {"date": "2026-01-03", "sku": "SKU-01", "units": 12, "promotion": 0},
        ]
    )
    split_res = chronological_split_per_sku(shuffled, train_ratio=0.8)
    assert split_res.train_df["date"].tolist() == [
        "2026-01-01",
        "2026-01-02",
        "2026-01-03",
        "2026-01-04",
    ]
    assert split_res.test_df["date"].tolist() == ["2026-01-05"]


def test_insufficient_history_raises_explicit_error() -> None:
    single_obs = pd.DataFrame(
        [{"date": "2026-01-01", "sku": "SKU-TINY", "units": 10, "promotion": 0}]
    )
    with pytest.raises(InsufficientHistoryError):
        chronological_split_per_sku(single_obs, train_ratio=0.8)
