"""Promotion vs. non-promotion forecast error segmentation and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from src.error_analysis.metrics import MODEL_NAMES, compute_mae_and_rmse_verified


PROMOTION_ERROR_COLUMNS: tuple[str, ...] = (
    "model",
    "sku",
    "promotion",
    "mae",
    "rmse",
    "observation_count",
)

OVERALL_PROMOTION_COLUMNS: tuple[str, ...] = (
    "model",
    "promotion",
    "mae",
    "rmse",
    "observation_count",
)


@dataclass(frozen=True)
class PromotionAnalysisSummary:
    """Container holding per-SKU and overall promotion-segmented error tables."""

    sku_promotion_df: pd.DataFrame
    overall_promotion_df: pd.DataFrame
    empty_subgroups: int


def analyze_promotion_errors(predictions_df: pd.DataFrame) -> PromotionAnalysisSummary:
    """Compare MAE and RMSE across promotion (1) and non-promotion (0) periods.

    Explicitly emits ``NaN`` (never ``0.0``) when a ``(model, sku, promotion)``
    or ``(model, promotion)`` subgroup contains zero observations.
    """
    if len(predictions_df) == 0:
        raise ValueError("Predictions DataFrame is empty; cannot run promotion analysis.")

    skus = sorted(predictions_df["sku"].astype(str).unique().tolist())
    promo_flags = (0, 1)

    sku_rows: list[dict[str, object]] = []
    empty_count = 0

    for sku in skus:
        for promo in promo_flags:
            for _, model_label in MODEL_NAMES:
                grp = predictions_df.loc[
                    (predictions_df["sku"] == sku)
                    & (predictions_df["promotion"] == promo)
                    & (predictions_df["model"] == model_label)
                ]
                metrics = compute_mae_and_rmse_verified(
                    grp["actual_units"].to_numpy(dtype=float),
                    grp["predicted_units"].to_numpy(dtype=float),
                )
                if metrics.observation_count == 0:
                    empty_count += 1
                sku_rows.append(
                    {
                        "model": model_label,
                        "sku": sku,
                        "promotion": promo,
                        "mae": round(metrics.mae, 4) if metrics.observation_count > 0 else float("nan"),
                        "rmse": round(metrics.rmse, 4) if metrics.observation_count > 0 else float("nan"),
                        "observation_count": metrics.observation_count,
                    }
                )

    overall_rows: list[dict[str, object]] = []
    for promo in promo_flags:
        for _, model_label in MODEL_NAMES:
            grp = predictions_df.loc[
                (predictions_df["promotion"] == promo)
                & (predictions_df["model"] == model_label)
            ]
            metrics = compute_mae_and_rmse_verified(
                grp["actual_units"].to_numpy(dtype=float),
                grp["predicted_units"].to_numpy(dtype=float),
            )
            overall_rows.append(
                {
                    "model": model_label,
                    "promotion": promo,
                    "mae": round(metrics.mae, 4) if metrics.observation_count > 0 else float("nan"),
                    "rmse": round(metrics.rmse, 4) if metrics.observation_count > 0 else float("nan"),
                    "observation_count": metrics.observation_count,
                }
            )

    sku_promo_df = pd.DataFrame(sku_rows, columns=list(PROMOTION_ERROR_COLUMNS))
    overall_promo_df = pd.DataFrame(overall_rows, columns=list(OVERALL_PROMOTION_COLUMNS))

    return PromotionAnalysisSummary(
        sku_promotion_df=sku_promo_df,
        overall_promotion_df=overall_promo_df,
        empty_subgroups=empty_count,
    )
