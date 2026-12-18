"""Task 3 error metrics, SKU/promotion analysis, and visualizations."""

from src.error_analysis.metrics import (
    ERROR_COMPARISON_COLUMNS,
    MODEL_COMPARISON_COLUMNS,
    MODEL_NAMES,
    PREDICTIONS_LONG_COLUMNS,
    MetricVerificationResult,
    build_long_predictions_table,
    compute_mae_and_rmse_verified,
    compute_overall_model_comparison,
    compute_sku_error_comparison,
)
from src.error_analysis.promotion_analysis import (
    OVERALL_PROMOTION_COLUMNS,
    PROMOTION_ERROR_COLUMNS,
    PromotionAnalysisSummary,
    analyze_promotion_errors,
)

__all__ = [
    "ERROR_COMPARISON_COLUMNS",
    "MODEL_COMPARISON_COLUMNS",
    "MODEL_NAMES",
    "OVERALL_PROMOTION_COLUMNS",
    "PREDICTIONS_LONG_COLUMNS",
    "PROMOTION_ERROR_COLUMNS",
    "MetricVerificationResult",
    "PromotionAnalysisSummary",
    "analyze_promotion_errors",
    "build_long_predictions_table",
    "compute_mae_and_rmse_verified",
    "compute_overall_model_comparison",
    "compute_sku_error_comparison",
]
