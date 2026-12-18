"""End-to-end CLI pipeline for Swynex Task 03: Compare Forecast Errors."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.error_analysis.metrics import (
    build_long_predictions_table,
    compute_overall_model_comparison,
    compute_sku_error_comparison,
)
from src.error_analysis.promotion_analysis import (
    PromotionAnalysisSummary,
    analyze_promotion_errors,
)
from src.error_analysis.visualizations import (
    plot_actual_vs_predicted_per_sku,
    plot_overall_metric_comparison,
    plot_promotion_combined_comparison,
    plot_promotion_metric_comparison,
    plot_sku_error_comparison,
)
from src.forecasting.baselines import BaselineForecastBundle, load_or_reconstruct_forecasts
from src.task3_validation.validator import (
    DataVerificationSummary,
    run_task3_validation_suite,
    verify_and_prepare_working_dataset,
)


@dataclass(frozen=True)
class Task3ExecutionResult:
    """Outputs and diagnostics from a complete Task 3 error comparison run."""

    data_summary: DataVerificationSummary
    forecast_bundle: BaselineForecastBundle
    predictions_df: pd.DataFrame
    model_comparison_df: pd.DataFrame
    error_comparison_df: pd.DataFrame
    promotion_summary: PromotionAnalysisSummary
    validation_results_df: pd.DataFrame | None
    chart_paths: dict[str, Path]


def run_task3_pipeline(
    input_path: Path = PROJECT_ROOT / "data" / "raw" / "practice-data.csv",
    working_path: Path = PROJECT_ROOT / "data" / "processed" / "working_dataset.csv",
    task2_forecasts_path: Path | None = PROJECT_ROOT / "outputs" / "forecasts" / "forecasts.csv",
    output_dir: Path = PROJECT_ROOT / "output",
    viz_dir: Path = PROJECT_ROOT / "visualizations",
    validation_dir: Path = PROJECT_ROOT / "validation",
    evidence_dir: Path = PROJECT_ROOT / "evidence",
    template_path: Path = PROJECT_ROOT / "data" / "raw" / "validation-template.csv",
    train_ratio: float = 0.8,
    ma_window: int = 3,
    with_validation: bool = True,
) -> Task3ExecutionResult:
    """Execute complete Task 3 data verification, error analysis, charts, and validation."""
    clean_df, data_summary = verify_and_prepare_working_dataset(input_path, working_path)

    existing_fc = (
        task2_forecasts_path
        if (task2_forecasts_path is not None and task2_forecasts_path.exists())
        else None
    )
    forecast_bundle = load_or_reconstruct_forecasts(
        clean_df,
        existing_forecasts_path=existing_fc,
        train_ratio=train_ratio,
        ma_window=ma_window,
    )

    predictions_df, excluded_rows = build_long_predictions_table(forecast_bundle.forecasts_df)
    model_comparison_df = compute_overall_model_comparison(predictions_df)
    error_comparison_df = compute_sku_error_comparison(predictions_df)
    promotion_summary = analyze_promotion_errors(predictions_df)

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(output_dir / "forecast_predictions.csv", index=False)
    model_comparison_df.to_csv(output_dir / "model_comparison.csv", index=False)
    error_comparison_df.to_csv(output_dir / "error_comparison.csv", index=False)
    promotion_summary.sku_promotion_df.to_csv(
        output_dir / "promotion_error_comparison.csv", index=False
    )
    promotion_summary.overall_promotion_df.to_csv(
        output_dir / "overall_promotion_comparison.csv", index=False
    )

    viz_dir.mkdir(parents=True, exist_ok=True)
    chart_paths = {
        "mae_comparison": plot_overall_metric_comparison(
            model_comparison_df,
            metric_col="mae",
            title="Overall MAE Comparison by Forecasting Model",
            ylabel="Mean Absolute Error (Units)",
            output_path=viz_dir / "mae_comparison.png",
        ),
        "rmse_comparison": plot_overall_metric_comparison(
            model_comparison_df,
            metric_col="rmse",
            title="Overall RMSE Comparison by Forecasting Model",
            ylabel="Root Mean Squared Error (Units)",
            output_path=viz_dir / "rmse_comparison.png",
        ),
        "sku_comparison": plot_sku_error_comparison(
            error_comparison_df,
            output_path=viz_dir / "sku_comparison.png",
        ),
        "promotion_mae_comparison": plot_promotion_metric_comparison(
            promotion_summary.overall_promotion_df,
            promotion_summary.sku_promotion_df,
            metric_col="mae",
            title="Promotion vs. Non-Promotion MAE Comparison",
            ylabel="MAE (Demand Units)",
            output_path=viz_dir / "promotion_mae_comparison.png",
        ),
        "promotion_rmse_comparison": plot_promotion_metric_comparison(
            promotion_summary.overall_promotion_df,
            promotion_summary.sku_promotion_df,
            metric_col="rmse",
            title="Promotion vs. Non-Promotion RMSE Comparison",
            ylabel="RMSE (Demand Units)",
            output_path=viz_dir / "promotion_rmse_comparison.png",
        ),
        "promotion_comparison": plot_promotion_combined_comparison(
            promotion_summary.overall_promotion_df,
            output_path=viz_dir / "promotion_comparison.png",
        ),
        "actual_vs_predicted": plot_actual_vs_predicted_per_sku(
            forecast_bundle.forecasts_df,
            output_path=viz_dir / "actual_vs_predicted.png",
        ),
    }

    validation_results_df: pd.DataFrame | None = None
    if with_validation:
        validation_results_df = run_task3_validation_suite(
            input_path=input_path,
            template_path=template_path,
            results_path=validation_dir / "validation-results.csv",
            evidence_dir=evidence_dir,
            existing_forecasts_path=existing_fc,
        )

    evidence_dir.mkdir(parents=True, exist_ok=True)
    exec_lines = [
        "=== SWYNEX TASK 03: COMPARE FORECAST ERRORS — EXECUTION LOG ===",
        f"Timestamp (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"Input Dataset: {data_summary.input_path} (SHA-256: {data_summary.input_sha256})",
        f"Working Dataset: {data_summary.working_dataset_path}",
        f"Total Records: {data_summary.validation_report.row_count}",
        f"Columns: {list(data_summary.validation_report.column_names)}",
        f"Dtypes: {data_summary.dtypes_after_validation}",
        f"Missing Values: {data_summary.validation_report.missing_value_counts}",
        f"Duplicate (sku, date) Keys: {data_summary.validation_report.duplicate_key_count}",
        f"Internal Calendar Gaps: {data_summary.total_calendar_gaps}",
        f"Chronological Monotonic Per SKU: {data_summary.chronological_monotonic_per_sku}",
        f"Raw-to-Working Parity Verified: {data_summary.raw_preserved_parity}",
        f"Date Coverage: {data_summary.overall_date_range[0]} to {data_summary.overall_date_range[1]}",
        f"SKU Coverage: {data_summary.sku_coverage}",
        "",
        f"Forecast Mode: {forecast_bundle.source_mode}",
        f"Forecast Source Path: {forecast_bundle.forecast_source_path}",
        f"Task 2 Parity Verified: {forecast_bundle.parity_verified}",
        f"Chronological Split Ratio: {forecast_bundle.train_ratio}",
        f"Moving-Average Window (k): {forecast_bundle.ma_window}",
        f"Excluded Incomplete Holdout Rows: {excluded_rows}",
        "",
        "--- Split Summary ---",
        forecast_bundle.split_result.split_summary_df.to_string(index=False),
        "",
        "--- Overall Model Comparison (sklearn.metrics + independent math verified) ---",
        model_comparison_df.to_string(index=False),
        "",
        "--- SKU-Wise Error Comparison ---",
        error_comparison_df.to_string(index=False),
        "",
        "--- Overall Promotion Error Comparison ---",
        promotion_summary.overall_promotion_df.to_string(index=False),
        "",
        "--- SKU-Wise Promotion Error Comparison ---",
        promotion_summary.sku_promotion_df.to_string(index=False),
        "",
        f"Empty Promotion Subgroups: {promotion_summary.empty_subgroups}",
        f"Charts Generated: {[p.name for p in chart_paths.values()]}",
    ]
    if validation_results_df is not None:
        exec_lines.extend(
            [
                "",
                "--- Validation Results Summary ---",
                validation_results_df[["test_id", "test_case", "pass_fail", "evidence"]].to_string(
                    index=False
                ),
            ]
        )

    (evidence_dir / "execution_log.txt").write_text(
        "\n".join(exec_lines) + "\n", encoding="utf-8"
    )

    return Task3ExecutionResult(
        data_summary=data_summary,
        forecast_bundle=forecast_bundle,
        predictions_df=predictions_df,
        model_comparison_df=model_comparison_df,
        error_comparison_df=error_comparison_df,
        promotion_summary=promotion_summary,
        validation_results_df=validation_results_df,
        chart_paths=chart_paths,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Task 3 execution."""
    parser = argparse.ArgumentParser(
        description="Swynex Task 03: Compare Forecast Errors."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "practice-data.csv",
    )
    parser.add_argument(
        "--working-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "working_dataset.csv",
    )
    parser.add_argument(
        "--task2-forecasts",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "forecasts" / "forecasts.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "output",
    )
    parser.add_argument(
        "--viz-dir",
        type=Path,
        default=PROJECT_ROOT / "visualizations",
    )
    parser.add_argument(
        "--validation-dir",
        type=Path,
        default=PROJECT_ROOT / "validation",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=PROJECT_ROOT / "evidence",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip running the T01-T07 validation suite.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    try:
        res = run_task3_pipeline(
            input_path=args.input,
            working_path=args.working_path,
            task2_forecasts_path=args.task2_forecasts,
            output_dir=args.output_dir,
            viz_dir=args.viz_dir,
            validation_dir=args.validation_dir,
            evidence_dir=args.evidence_dir,
            with_validation=not args.skip_validation,
        )
    except Exception as exc:
        print(f"TASK 3 PIPELINE ERROR [{type(exc).__name__}]: {exc}", file=sys.stderr)
        return 1

    print(
        "Task 3 pipeline succeeded: "
        f"mode={res.forecast_bundle.source_mode}, "
        f"prediction_rows={len(res.predictions_df)}, "
        f"overall_models={len(res.model_comparison_df)}, "
        f"sku_rows={len(res.error_comparison_df)}, "
        f"promo_rows={len(res.promotion_summary.sku_promotion_df)}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
