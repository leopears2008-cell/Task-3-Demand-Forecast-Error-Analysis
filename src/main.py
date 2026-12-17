"""End-to-end CLI pipeline for Swynex Task 02: Chronological Demand Forecasting Baselines."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_models import (
    ChronologicalSplitResult,
    chronological_split_per_sku,
    generate_baseline_forecasts,
)
from src.data_loader import compute_sha256, load_csv
from src.evaluation import EvaluationResult, evaluate_models
from src.preprocessing import (
    compute_eda_summary,
    detect_daily_gaps,
    export_cleaned_data,
    sort_time_series,
    verify_record_preservation,
)
from src.validation import validate_dataframe
from src.visualization import (
    plot_actual_vs_predicted,
    plot_demand_over_time,
    plot_model_comparison,
    plot_sku_demand_trends,
)


def run_pipeline(
    input_path: Path,
    output_dir: Path,
    processed_path: Path,
    train_ratio: float = 0.8,
    ma_window: int = 3,
    run_validation: bool = False,
) -> tuple[ChronologicalSplitResult, EvaluationResult]:
    """Execute load, validation, sorting, EDA, split, baselines, evaluation, and charts."""
    raw_df = load_csv(input_path)
    validated_df, _ = validate_dataframe(raw_df)
    clean_df = sort_time_series(validated_df)
    verify_record_preservation(raw_df, clean_df)
    gap_result = detect_daily_gaps(clean_df)
    eda_summary = compute_eda_summary(clean_df)
    export_cleaned_data(clean_df, processed_path)

    split_result = chronological_split_per_sku(
        clean_df,
        train_ratio=train_ratio,
        min_train_obs=1,
        min_test_obs=1,
    )
    forecasts_df = generate_baseline_forecasts(
        split_result.train_df,
        split_result.test_df,
        ma_window=ma_window,
    )
    eval_result = evaluate_models(forecasts_df)

    forecasts_dir = output_dir / "forecasts"
    metrics_dir = output_dir / "metrics"
    figures_dir = output_dir / "figures"
    forecasts_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    forecasts_df.to_csv(forecasts_dir / "forecasts.csv", index=False)
    eval_result.comparison_df.to_csv(metrics_dir / "model_comparison.csv", index=False)
    eval_result.per_sku_df.to_csv(metrics_dir / "per_sku_comparison.csv", index=False)
    split_result.split_summary_df.to_csv(metrics_dir / "split_summary.csv", index=False)

    plot_demand_over_time(clean_df, figures_dir / "demand_over_time.png")
    plot_sku_demand_trends(
        clean_df, split_result.split_summary_df, figures_dir / "sku_demand_trends.png"
    )
    plot_actual_vs_predicted(forecasts_df, figures_dir / "actual_vs_predicted.png")
    plot_model_comparison(eval_result.comparison_df, figures_dir / "model_comparison.png")

    if run_validation:
        from src.validation import run_validation_suite

        run_validation_suite(
            input_path=input_path,
            validation_dir=output_dir / "validation",
        )

    _ = (gap_result, eda_summary, compute_sha256(input_path))
    return split_result, eval_result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Swynex Task 02: Chronological demand forecasting baselines."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "practice-data.csv",
        help="Input CSV file path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Output artifacts directory.",
    )
    parser.add_argument(
        "--processed-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv",
        help="Path for exported cleaned_data.csv.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Per-SKU chronological training fraction (default: 0.8).",
    )
    parser.add_argument(
        "--ma-window",
        type=int,
        default=3,
        help="Moving-average window size k (default: 3).",
    )
    parser.add_argument(
        "--with-validation",
        action="store_true",
        help="Also execute the full T01-T12 validation suite.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    try:
        split_result, eval_result = run_pipeline(
            input_path=args.input,
            output_dir=args.output_dir,
            processed_path=args.processed_path,
            train_ratio=args.train_ratio,
            ma_window=args.ma_window,
            run_validation=args.with_validation,
        )
    except Exception as exc:
        print(f"PIPELINE ERROR [{type(exc).__name__}]: {exc}", file=sys.stderr)
        return 1

    print(
        f"Pipeline succeeded: train={len(split_result.train_df)} rows, "
        f"test={len(split_result.test_df)} rows, "
        f"evaluated_samples={eval_result.evaluated_samples}, "
        f"better_model_mae={eval_result.better_model_mae}, "
        f"better_model_rmse={eval_result.better_model_rmse}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
