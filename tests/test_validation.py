"""Tests for Task 3 data verification, constraint rejection, and validation suite."""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import EmptyInputFileError, load_csv
from src.task3_main import run_task3_pipeline
from src.task3_validation.validator import (
    run_task3_validation_suite,
    verify_and_prepare_working_dataset,
)
from src.validation import (
    DuplicateKeyError,
    EmptyDatasetError,
    InvalidDomainValueError,
    MissingValuesError,
    validate_dataframe,
)


PRACTICE_DATA = PROJECT_ROOT / "data" / "raw" / "practice-data.csv"
TEMPLATE_CSV = PROJECT_ROOT / "data" / "raw" / "validation-template.csv"
TASK2_FORECASTS = PROJECT_ROOT / "outputs" / "forecasts" / "forecasts.csv"


def test_normal_input_verification_preserves_raw_and_skus(tmp_path: Path) -> None:
    working_path = tmp_path / "working_dataset.csv"
    clean_df, summary = verify_and_prepare_working_dataset(PRACTICE_DATA, working_path)

    assert len(clean_df) == 160
    assert working_path.exists()
    assert summary.validation_report.duplicate_key_count == 0
    assert summary.total_calendar_gaps == 0
    assert summary.chronological_monotonic_per_sku is True
    assert summary.raw_preserved_parity is True
    assert summary.validation_report.distinct_skus == ("SKU-01", "SKU-02", "SKU-03")
    assert pd.api.types.is_string_dtype(clean_df["sku"])


def test_missing_and_empty_input_rejected(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "does_not_exist.csv")

    zero_byte = tmp_path / "empty.csv"
    zero_byte.write_text("", encoding="utf-8")
    with pytest.raises(EmptyInputFileError):
        load_csv(zero_byte)

    header_only = tmp_path / "header_only.csv"
    header_only.write_text("date,sku,units,promotion\n", encoding="utf-8")
    with pytest.raises(EmptyDatasetError):
        validate_dataframe(load_csv(header_only))


def test_constraint_violations_rejected(tmp_path: Path) -> None:
    bad_promo = pd.DataFrame(
        [{"date": "2026-01-01", "sku": "SKU-01", "units": 20, "promotion": 2}]
    )
    with pytest.raises(InvalidDomainValueError, match="promotion"):
        validate_dataframe(bad_promo)

    neg_units = pd.DataFrame(
        [{"date": "2026-01-01", "sku": "SKU-01", "units": -3, "promotion": 0}]
    )
    with pytest.raises(InvalidDomainValueError, match="negative"):
        validate_dataframe(neg_units)

    dup_keys = pd.DataFrame(
        [
            {"date": "2026-01-01", "sku": "SKU-01", "units": 10, "promotion": 0},
            {"date": "2026-01-01", "sku": "SKU-01", "units": 15, "promotion": 1},
        ]
    )
    with pytest.raises(DuplicateKeyError):
        validate_dataframe(dup_keys)

    null_units = pd.DataFrame(
        [{"date": "2026-01-01", "sku": "SKU-01", "units": None, "promotion": 0}]
    )
    with pytest.raises(MissingValuesError):
        validate_dataframe(null_units)


def test_task3_validation_suite_and_pipeline_reproducibility(tmp_path: Path) -> None:
    res_df = run_task3_validation_suite(
        input_path=PRACTICE_DATA,
        template_path=TEMPLATE_CSV,
        results_path=tmp_path / "validation-results.csv",
        evidence_dir=tmp_path / "evidence",
        existing_forecasts_path=TASK2_FORECASTS,
    )
    assert list(res_df.columns) == [
        "test_id",
        "test_case",
        "expected",
        "observed",
        "pass_fail",
        "evidence",
    ]
    assert set(["T01", "T02", "T03"]).issubset(set(res_df["test_id"]))
    assert (res_df["pass_fail"] == "PASS").all()

    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    for run_dir in (run_a, run_b):
        run_task3_pipeline(
            input_path=PRACTICE_DATA,
            working_path=run_dir / "working_dataset.csv",
            task2_forecasts_path=TASK2_FORECASTS,
            output_dir=run_dir / "output",
            viz_dir=run_dir / "visualizations",
            validation_dir=run_dir / "validation",
            evidence_dir=run_dir / "evidence",
            template_path=TEMPLATE_CSV,
            with_validation=True,
        )

    for fname in (
        "forecast_predictions.csv",
        "model_comparison.csv",
        "error_comparison.csv",
        "promotion_error_comparison.csv",
    ):
        assert (run_a / "output" / fname).read_text() == (run_b / "output" / fname).read_text()
    assert (run_a / "validation" / "validation-results.csv").read_text() == (
        run_b / "validation" / "validation-results.csv"
    ).read_text()
