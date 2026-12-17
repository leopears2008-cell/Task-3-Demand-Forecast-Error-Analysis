"""Tests for CSV loading, schema validation, and data-quality rejection rules."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import EmptyInputFileError, load_csv
from src.preprocessing import detect_daily_gaps, sort_time_series, verify_record_preservation
from src.validation import (
    DuplicateKeyError,
    EmptyDatasetError,
    InvalidDateError,
    InvalidDomainValueError,
    InvalidSkuError,
    MissingColumnsError,
    MissingValuesError,
    validate_dataframe,
)


PRACTICE_DATA = PROJECT_ROOT / "data" / "raw" / "practice-data.csv"


def test_load_official_practice_data_preserves_sku_as_string() -> None:
    df = load_csv(PRACTICE_DATA)
    assert len(df) == 160
    assert list(df.columns) == ["date", "sku", "units", "promotion"]
    assert pd.api.types.is_string_dtype(df["sku"])
    validated, report = validate_dataframe(df)
    assert report.row_count == 160
    assert report.distinct_skus == ("SKU-01", "SKU-02", "SKU-03")
    assert report.min_date == "2026-01-01"
    assert report.max_date == "2026-02-23"
    assert report.duplicate_key_count == 0
    assert detect_daily_gaps(validated).total_gaps == 0


def test_empty_and_missing_input_handling(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        load_csv(missing_path)

    zero_byte = tmp_path / "empty.csv"
    zero_byte.write_text("", encoding="utf-8")
    with pytest.raises(EmptyInputFileError):
        load_csv(zero_byte)

    header_only = tmp_path / "header_only.csv"
    header_only.write_text("date,sku,units,promotion\n", encoding="utf-8")
    empty_df = load_csv(header_only)
    with pytest.raises(EmptyDatasetError):
        validate_dataframe(empty_df)


def test_invalid_dates_rejected() -> None:
    bad_format = pd.DataFrame(
        [{"date": "2026/01/01", "sku": "SKU-01", "units": 10, "promotion": 0}]
    )
    with pytest.raises(InvalidDateError, match="ISO YYYY-MM-DD"):
        validate_dataframe(bad_format)

    bad_calendar = pd.DataFrame(
        [{"date": "2026-02-30", "sku": "SKU-01", "units": 10, "promotion": 0}]
    )
    with pytest.raises(InvalidDateError, match="Invalid calendar date"):
        validate_dataframe(bad_calendar)


def test_duplicate_sku_date_rejected() -> None:
    dup_df = pd.DataFrame(
        [
            {"date": "2026-01-01", "sku": "SKU-01", "units": 20, "promotion": 0},
            {"date": "2026-01-01", "sku": "SKU-01", "units": 25, "promotion": 1},
        ]
    )
    with pytest.raises(DuplicateKeyError):
        validate_dataframe(dup_df)


def test_missing_values_rejected_without_silent_imputation() -> None:
    null_df = pd.DataFrame(
        [{"date": "2026-01-01", "sku": "SKU-01", "units": np.nan, "promotion": 0}]
    )
    with pytest.raises(MissingValuesError):
        validate_dataframe(null_df)


def test_invalid_promotion_and_non_numeric_units_rejected() -> None:
    bad_promo = pd.DataFrame(
        [{"date": "2026-01-01", "sku": "SKU-01", "units": 10, "promotion": 2}]
    )
    with pytest.raises(InvalidDomainValueError, match="promotion"):
        validate_dataframe(bad_promo)

    non_numeric_units = pd.DataFrame(
        [{"date": "2026-01-01", "sku": "SKU-01", "units": "abc", "promotion": 0}]
    )
    with pytest.raises(InvalidDomainValueError, match="units"):
        validate_dataframe(non_numeric_units)

    negative_units = pd.DataFrame(
        [{"date": "2026-01-01", "sku": "SKU-01", "units": -3, "promotion": 0}]
    )
    with pytest.raises(InvalidDomainValueError, match="negative"):
        validate_dataframe(negative_units)


def test_missing_columns_and_blank_sku_rejected() -> None:
    with pytest.raises(MissingColumnsError):
        validate_dataframe(pd.DataFrame([{"date": "2026-01-01", "sku": "SKU-01"}]))

    with pytest.raises(InvalidSkuError):
        validate_dataframe(
            pd.DataFrame([{"date": "2026-01-01", "sku": "   ", "units": 5, "promotion": 0}])
        )


def test_unsorted_input_is_sorted_chronologically_and_preserved() -> None:
    unsorted = pd.DataFrame(
        [
            {"date": "2026-01-03", "sku": "SKU-02", "units": 15, "promotion": 1},
            {"date": "2026-01-02", "sku": "SKU-01", "units": 20, "promotion": 0},
            {"date": "2026-01-01", "sku": "SKU-02", "units": 12, "promotion": 0},
            {"date": "2026-01-01", "sku": "SKU-01", "units": 18, "promotion": 1},
        ]
    )
    validated, _ = validate_dataframe(unsorted)
    clean = sort_time_series(validated)
    assert verify_record_preservation(unsorted, clean) is True
    assert list(zip(clean["sku"], clean["date"])) == [
        ("SKU-01", "2026-01-01"),
        ("SKU-01", "2026-01-02"),
        ("SKU-02", "2026-01-01"),
        ("SKU-02", "2026-01-03"),
    ]
