"""Phase 2 data verification and Phase 6 validation suite for Task 3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

from src.baseline_models import chronological_split_per_sku, generate_baseline_forecasts
from src.data_loader import EmptyInputFileError, compute_sha256, load_csv, to_display_path
from src.error_analysis.metrics import (
    build_long_predictions_table,
    compute_mae_and_rmse_verified,
    compute_overall_model_comparison,
    compute_sku_error_comparison,
)
from src.error_analysis.promotion_analysis import analyze_promotion_errors
from src.preprocessing import (
    detect_daily_gaps,
    export_cleaned_data,
    sort_time_series,
    verify_record_preservation,
)
from src.validation import (
    DuplicateKeyError,
    EmptyDatasetError,
    InvalidDomainValueError,
    MissingValuesError,
    ValidationReport,
    validate_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class DataVerificationSummary:
    """Comprehensive Phase 2 data verification report."""

    input_path: str
    input_sha256: str
    working_dataset_path: str
    validation_report: ValidationReport
    sku_coverage: dict[str, dict[str, object]]
    overall_date_range: tuple[str, str]
    total_calendar_gaps: int
    chronological_monotonic_per_sku: bool
    dtypes_after_validation: dict[str, str]
    raw_preserved_parity: bool


def verify_and_prepare_working_dataset(
    input_path: Path,
    working_output_path: Path,
) -> tuple[pd.DataFrame, DataVerificationSummary]:
    """Load raw CSV, run all Phase 2 checks, and export a separate working dataset."""
    raw_df = load_csv(input_path)
    validated_df, report = validate_dataframe(raw_df)
    clean_df = sort_time_series(validated_df)
    parity_ok = verify_record_preservation(raw_df, clean_df)
    gap_result = detect_daily_gaps(clean_df)

    parsed_dt = pd.to_datetime(clean_df["date"], format="%Y-%m-%d")
    monotonic_ok = all(
        grp["_dt"].is_monotonic_increasing
        for _, grp in clean_df.assign(_dt=parsed_dt).groupby("sku", sort=False)
    )

    sku_coverage: dict[str, dict[str, object]] = {}
    for _, row in gap_result.sku_summary_df.iterrows():
        sku = str(row["sku"])
        sku_slice = clean_df.loc[clean_df["sku"] == sku]
        sku_coverage[sku] = {
            "records": int(row["observed_records"]),
            "start_date": str(row["observed_start_date"]),
            "end_date": str(row["observed_end_date"]),
            "expected_calendar_days": int(row["expected_calendar_days"]),
            "missing_date_count": int(row["missing_date_count"]),
            "promo_days": int(sku_slice["promotion"].sum()),
            "non_promo_days": int((sku_slice["promotion"] == 0).sum()),
        }

    export_cleaned_data(clean_df, working_output_path)

    summary = DataVerificationSummary(
        input_path=to_display_path(input_path),
        input_sha256=compute_sha256(input_path),
        working_dataset_path=to_display_path(working_output_path),
        validation_report=report,
        sku_coverage=sku_coverage,
        overall_date_range=(report.min_date, report.max_date),
        total_calendar_gaps=gap_result.total_gaps,
        chronological_monotonic_per_sku=monotonic_ok,
        dtypes_after_validation={col: str(dt) for col, dt in clean_df.dtypes.items()},
        raw_preserved_parity=parity_ok,
    )
    return clean_df, summary


def _write_evidence_log(evidence_dir: Path, filename: str, lines: list[str]) -> str:
    """Write a readable validation log file and return its project-relative path."""
    evidence_dir.mkdir(parents=True, exist_ok=True)
    log_path = evidence_dir / filename
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"evidence/{filename}"


def run_task3_validation_suite(
    input_path: Path | None = None,
    template_path: Path | None = None,
    results_path: Path | None = None,
    evidence_dir: Path | None = None,
    existing_forecasts_path: Path | None = None,
) -> pd.DataFrame:
    """Execute Task 3 validation cases using the official validation-template schema."""
    from src.forecasting.baselines import load_or_reconstruct_forecasts

    official_input = input_path or (PROJECT_ROOT / "data" / "raw" / "practice-data.csv")
    official_template = template_path or (PROJECT_ROOT / "data" / "raw" / "validation-template.csv")
    out_results_path = results_path or (PROJECT_ROOT / "validation" / "validation-results.csv")
    out_evidence_dir = evidence_dir or (PROJECT_ROOT / "evidence")
    task2_forecasts = existing_forecasts_path or (
        PROJECT_ROOT / "outputs" / "forecasts" / "forecasts.csv"
    )

    template_df = pd.read_csv(official_template, dtype=str)
    template_cols = list(template_df.columns)
    expected_cols = ["test_id", "test_case", "expected", "observed", "pass_fail", "evidence"]
    if template_cols != expected_cols:
        raise ValueError(
            f"Unexpected validation-template.csv columns: {template_cols} != {expected_cols}."
        )

    rows: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        # T01: Normal input
        working_t01 = tmp_path / "working_t01.csv"
        clean_df, data_summary = verify_and_prepare_working_dataset(official_input, working_t01)
        bundle = load_or_reconstruct_forecasts(
            clean_df,
            existing_forecasts_path=task2_forecasts if task2_forecasts.exists() else None,
        )
        long_df, excluded_rows = build_long_predictions_table(bundle.forecasts_df)
        overall_df = compute_overall_model_comparison(long_df)
        sku_df = compute_sku_error_comparison(long_df)
        promo_summary = analyze_promotion_errors(long_df)

        t01_pass = (
            data_summary.validation_report.row_count == 160
            and excluded_rows == 0
            and len(long_df) == 66
            and len(overall_df) == 2
            and len(sku_df) == 6
            and len(promo_summary.sku_promotion_df) == 12
            and overall_df["mae"].notna().all()
            and overall_df["rmse"].notna().all()
        )
        t01_ev = _write_evidence_log(
            out_evidence_dir,
            "t01_normal_input.log",
            [
                "TEST ID: T01 - Normal input",
                f"Input: {data_summary.input_path} (rows={data_summary.validation_report.row_count})",
                f"Forecast source mode: {bundle.source_mode} (parity_verified={bundle.parity_verified})",
                f"Paired holdout rows evaluated per model: {len(bundle.forecasts_df)}",
                f"Long prediction rows: {len(long_df)} (excluded_incomplete={excluded_rows})",
                "Overall model comparison:",
                overall_df.to_string(index=False),
                "SKU-wise comparison:",
                sku_df.to_string(index=False),
            ],
        )
        rows.append(
            {
                "test_id": "T01",
                "test_case": "Normal input",
                "expected": "Dataset loads successfully, forecasting runs or reuses verified predictions, and MAE/RMSE are calculated accurately.",
                "observed": (
                    f"Loaded {data_summary.validation_report.row_count} rows; "
                    f"mode={bundle.source_mode}; evaluated {len(bundle.forecasts_df)} paired rows; "
                    f"LV(MAE={overall_df.loc[0, 'mae']}, RMSE={overall_df.loc[0, 'rmse']}), "
                    f"MA(MAE={overall_df.loc[1, 'mae']}, RMSE={overall_df.loc[1, 'rmse']})."
                ),
                "pass_fail": "PASS" if t01_pass else "FAIL",
                "evidence": t01_ev,
            }
        )

        # T02: Missing or empty input
        missing_path = tmp_path / "missing_practice_data.csv"
        missing_err = ""
        try:
            load_csv(missing_path)
        except FileNotFoundError as exc:
            missing_err = f"{type(exc).__name__}: missing_practice_data.csv not found"

        empty_zero_path = tmp_path / "empty_zero_bytes.csv"
        empty_zero_path.write_text("", encoding="utf-8")
        empty_zero_err = ""
        try:
            load_csv(empty_zero_path)
        except EmptyInputFileError as exc:
            empty_zero_err = f"{type(exc).__name__}: empty_zero_bytes.csv is empty (0 bytes)"

        empty_header_path = tmp_path / "empty_header_only.csv"
        empty_header_path.write_text("date,sku,units,promotion\n", encoding="utf-8")
        empty_header_err = ""
        try:
            empty_df = load_csv(empty_header_path)
            validate_dataframe(empty_df)
        except EmptyDatasetError as exc:
            empty_header_err = f"{type(exc).__name__}: {exc}"

        t02_pass = bool(missing_err and empty_zero_err and empty_header_err)
        t02_ev = _write_evidence_log(
            out_evidence_dir,
            "t02_empty_missing_input.log",
            [
                "TEST ID: T02 - Missing or empty input",
                f"Missing file -> {missing_err}",
                f"0-byte file -> {empty_zero_err}",
                f"Header-only 0-row CSV -> {empty_header_err}",
            ],
        )
        rows.append(
            {
                "test_id": "T02",
                "test_case": "Missing or empty input",
                "expected": "Application raises controlled validation errors without generating fabricated results.",
                "observed": (
                    f"Missing -> {missing_err}; 0-byte -> {empty_zero_err}; "
                    f"0-row -> {empty_header_err}."
                ),
                "pass_fail": "PASS" if t02_pass else "FAIL",
                "evidence": t02_ev,
            }
        )

        # T03: Constraint violation (invalid promotion & negative demand units on separate test copies)
        invalid_promo_path = tmp_path / "constraint_invalid_promo.csv"
        pd.DataFrame(
            [
                {"date": "2026-01-01", "sku": "SKU-01", "units": 20, "promotion": 0},
                {"date": "2026-01-02", "sku": "SKU-01", "units": 25, "promotion": 2},
            ]
        ).to_csv(invalid_promo_path, index=False)
        promo_err = ""
        try:
            bad_promo_df = load_csv(invalid_promo_path)
            validate_dataframe(bad_promo_df)
        except InvalidDomainValueError as exc:
            promo_err = f"{type(exc).__name__}: {exc}"

        negative_units_path = tmp_path / "constraint_negative_units.csv"
        pd.DataFrame(
            [
                {"date": "2026-01-01", "sku": "SKU-01", "units": 20, "promotion": 0},
                {"date": "2026-01-02", "sku": "SKU-01", "units": -5, "promotion": 1},
            ]
        ).to_csv(negative_units_path, index=False)
        neg_err = ""
        try:
            bad_units_df = load_csv(negative_units_path)
            validate_dataframe(bad_units_df)
        except InvalidDomainValueError as exc:
            neg_err = f"{type(exc).__name__}: {exc}"

        t03_pass = bool(promo_err and neg_err)
        t03_ev = _write_evidence_log(
            out_evidence_dir,
            "t03_constraint_violation.log",
            [
                "TEST ID: T03 - Constraint violation",
                f"Invalid promotion (promotion=2) -> {promo_err}",
                f"Negative demand (units=-5) -> {neg_err}",
            ],
        )
        rows.append(
            {
                "test_id": "T03",
                "test_case": "Constraint violation",
                "expected": "Validation layer identifies and rejects invalid promotion values and negative demand values.",
                "observed": f"Invalid promotion -> {promo_err} | Negative units -> {neg_err}",
                "pass_fail": "PASS" if t03_pass else "FAIL",
                "evidence": t03_ev,
            }
        )

        # T04: Duplicate (date, sku) rejection
        dup_path = tmp_path / "duplicate_date_sku.csv"
        pd.DataFrame(
            [
                {"date": "2026-01-01", "sku": "SKU-01", "units": 20, "promotion": 0},
                {"date": "2026-01-01", "sku": "SKU-01", "units": 24, "promotion": 1},
            ]
        ).to_csv(dup_path, index=False)
        dup_err = ""
        try:
            validate_dataframe(load_csv(dup_path))
        except DuplicateKeyError as exc:
            dup_err = f"{type(exc).__name__}: {exc}"
        t04_pass = bool(dup_err)
        t04_ev = _write_evidence_log(
            out_evidence_dir,
            "t04_duplicate_date_sku.log",
            ["TEST ID: T04 - Duplicate (date, sku)", f"Rejection -> {dup_err}"],
        )
        rows.append(
            {
                "test_id": "T04",
                "test_case": "Duplicate date-SKU key rejection",
                "expected": "Duplicate (date, sku) pairs raise DuplicateKeyError without silent deduplication.",
                "observed": dup_err,
                "pass_fail": "PASS" if t04_pass else "FAIL",
                "evidence": t04_ev,
            }
        )

        # T05: Missing values rejection
        null_path = tmp_path / "missing_value.csv"
        pd.DataFrame(
            [
                {"date": "2026-01-01", "sku": "SKU-01", "units": np.nan, "promotion": 0},
                {"date": "2026-01-02", "sku": "SKU-01", "units": 22, "promotion": 0},
            ]
        ).to_csv(null_path, index=False)
        null_err = ""
        try:
            validate_dataframe(load_csv(null_path))
        except MissingValuesError as exc:
            null_err = f"{type(exc).__name__}: {exc}"
        t05_pass = bool(null_err)
        t05_ev = _write_evidence_log(
            out_evidence_dir,
            "t05_missing_values.log",
            ["TEST ID: T05 - Missing values", f"Rejection -> {null_err}"],
        )
        rows.append(
            {
                "test_id": "T05",
                "test_case": "Missing values without silent imputation",
                "expected": "Null demand values raise MissingValuesError rather than being silently replaced.",
                "observed": null_err,
                "pass_fail": "PASS" if t05_pass else "FAIL",
                "evidence": t05_ev,
            }
        )

        # T06: Chronological split & future leakage prevention
        split_res = chronological_split_per_sku(clean_df, train_ratio=0.8)
        strict_order = all(
            r["train_end_date"] < r["test_start_date"]
            for _, r in split_res.split_summary_df.iterrows()
        )
        base_fc = generate_baseline_forecasts(split_res.train_df, split_res.test_df, ma_window=3)
        pert_test = split_res.test_df.copy()
        last_date_per_sku = pert_test.groupby("sku")["date"].transform("max")
        pert_test.loc[pert_test["date"] == last_date_per_sku, "units"] = 9999
        pert_fc = generate_baseline_forecasts(split_res.train_df, pert_test, ma_window=3)
        earlier_mask = base_fc["date"] < base_fc.groupby("sku")["date"].transform("max")
        no_leakage = np.allclose(
            base_fc.loc[earlier_mask, ["last_value_forecast", "moving_average_forecast"]],
            pert_fc.loc[earlier_mask, ["last_value_forecast", "moving_average_forecast"]],
        )
        t06_pass = strict_order and no_leakage
        t06_ev = _write_evidence_log(
            out_evidence_dir,
            "t06_chronological_leakage.log",
            [
                "TEST ID: T06 - Chronological split & future leakage prevention",
                f"Train max date < Test min date for all SKUs: {strict_order}",
                f"Earlier predictions invariant under final-date perturbation: {no_leakage}",
            ],
        )
        rows.append(
            {
                "test_id": "T06",
                "test_case": "Chronological integrity and leakage check",
                "expected": "Train strictly precedes test per SKU and future targets never affect earlier forecasts.",
                "observed": f"strict_order={strict_order}; future_perturbation_invariant={no_leakage}.",
                "pass_fail": "PASS" if t06_pass else "FAIL",
                "evidence": t06_ev,
            }
        )

        # T07: Empty promotion subgroup handling (must emit NaN, never substitute 0.0)
        empty_check = compute_mae_and_rmse_verified(np.array([]), np.array([]))
        promo_only_fc = bundle.forecasts_df.head(3).copy()
        promo_only_fc["promotion"] = 1
        promo_only_long, _ = build_long_predictions_table(promo_only_fc)
        promo_only_res = analyze_promotion_errors(promo_only_long)
        zero_promo_rows = promo_only_res.overall_promotion_df.loc[
            promo_only_res.overall_promotion_df["promotion"] == 0
        ]
        nan_preserved = (
            np.isnan(empty_check.mae)
            and np.isnan(empty_check.rmse)
            and zero_promo_rows["mae"].isna().all()
            and zero_promo_rows["rmse"].isna().all()
            and (zero_promo_rows["observation_count"] == 0).all()
        )
        t07_ev = _write_evidence_log(
            out_evidence_dir,
            "t07_empty_group_handling.log",
            [
                "TEST ID: T07 - Empty subgroup handling",
                f"Empty array MAE={empty_check.mae}, RMSE={empty_check.rmse}, count={empty_check.observation_count}",
                "Overall promotion=0 rows when absent:",
                zero_promo_rows.to_string(index=False),
            ],
        )
        rows.append(
            {
                "test_id": "T07",
                "test_case": "Empty promotion group NaN preservation",
                "expected": "Unavailable subgroup metrics return NaN with count=0 and never substitute 0.0.",
                "observed": f"nan_preserved={nan_preserved}; empty_subgroups_detected={promo_only_res.empty_subgroups}.",
                "pass_fail": "PASS" if nan_preserved else "FAIL",
                "evidence": t07_ev,
            }
        )

    results_df = pd.DataFrame(rows, columns=expected_cols)
    out_results_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_results_path, index=False)
    return results_df
