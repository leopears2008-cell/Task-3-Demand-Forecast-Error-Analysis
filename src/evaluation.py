"""Forecast accuracy evaluation metrics and paired baseline model comparison."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


COMPARISON_COLUMNS: tuple[str, ...] = (
    "model",
    "MAE",
    "RMSE",
    "MAPE",
    "sMAPE",
    "evaluated_samples",
)


class EvaluationError(ValueError):
    """Raised when evaluation inputs are invalid or contain zero valid samples."""


@dataclass(frozen=True)
class EvaluationResult:
    """Structured evaluation outcome on identical valid holdout observations."""

    comparison_df: pd.DataFrame
    per_sku_df: pd.DataFrame
    evaluated_samples: int
    excluded_incomplete_samples: int
    zero_actual_samples: int
    better_model_mae: str
    better_model_rmse: str


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean(np.square(y_true - y_pred))))


def compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (%), or NaN when any actual value is zero."""
    if np.any(y_true == 0):
        return float("nan")
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)


def compute_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error (%), safe when actuals are zero."""
    numerator = 2.0 * np.abs(y_true - y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred)
    ratios = np.where(denominator == 0.0, 0.0, numerator / denominator)
    return float(np.mean(ratios) * 100.0)


def _score_pair(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> dict[str, object]:
    """Compute all required metrics for one model on a validated 1-D array pair."""
    return {
        "model": model_name,
        "MAE": round(compute_mae(y_true, y_pred), 4),
        "RMSE": round(compute_rmse(y_true, y_pred), 4),
        "MAPE": round(compute_mape(y_true, y_pred), 4)
        if not np.isnan(compute_mape(y_true, y_pred))
        else np.nan,
        "sMAPE": round(compute_smape(y_true, y_pred), 4),
        "evaluated_samples": int(len(y_true)),
    }


def evaluate_models(forecasts_df: pd.DataFrame) -> EvaluationResult:
    """Evaluate Last-Value and Moving-Average baselines on identical valid observations.

    Any row where either model prediction or ``actual_units`` is NaN (for example,
    insufficient warm-up history) is tracked explicitly in
    ``excluded_incomplete_samples`` and excluded from BOTH models equally so the
    comparison is strictly paired.
    """
    required = {
        "date",
        "sku",
        "actual_units",
        "last_value_forecast",
        "moving_average_forecast",
    }
    missing = required - set(forecasts_df.columns)
    if missing:
        raise EvaluationError(f"Forecasts DataFrame missing required columns: {sorted(missing)}")

    if len(forecasts_df) == 0:
        raise EvaluationError("Forecasts DataFrame is empty; cannot compute metrics.")

    valid_mask = (
        forecasts_df["actual_units"].notna()
        & forecasts_df["last_value_forecast"].notna()
        & forecasts_df["moving_average_forecast"].notna()
    )
    excluded_count = int((~valid_mask).sum())
    valid_df = forecasts_df.loc[valid_mask].copy()

    if len(valid_df) == 0:
        raise EvaluationError(
            "Zero valid holdout rows remain where both models have non-null predictions."
        )

    y_true = valid_df["actual_units"].to_numpy(dtype=float)
    y_lv = valid_df["last_value_forecast"].to_numpy(dtype=float)
    y_ma = valid_df["moving_average_forecast"].to_numpy(dtype=float)

    zero_actuals = int(np.sum(y_true == 0))

    comparison_rows = [
        _score_pair(y_true, y_lv, "Last-Value Baseline"),
        _score_pair(y_true, y_ma, "Moving-Average Baseline"),
    ]
    comparison_df = pd.DataFrame(comparison_rows, columns=list(COMPARISON_COLUMNS))

    # Per-SKU breakdown on identical observations
    per_sku_rows: list[dict[str, object]] = []
    for sku, grp in valid_df.groupby("sku", sort=True):
        yt = grp["actual_units"].to_numpy(dtype=float)
        ylv = grp["last_value_forecast"].to_numpy(dtype=float)
        yma = grp["moving_average_forecast"].to_numpy(dtype=float)
        for name, preds in [("Last-Value Baseline", ylv), ("Moving-Average Baseline", yma)]:
            row = _score_pair(yt, preds, name)
            row["sku"] = sku
            per_sku_rows.append(row)

    per_sku_df = pd.DataFrame(
        per_sku_rows,
        columns=["sku", *COMPARISON_COLUMNS],
    )

    better_mae = str(comparison_df.loc[comparison_df["MAE"].idxmin(), "model"])
    better_rmse = str(comparison_df.loc[comparison_df["RMSE"].idxmin(), "model"])

    return EvaluationResult(
        comparison_df=comparison_df,
        per_sku_df=per_sku_df,
        evaluated_samples=len(valid_df),
        excluded_incomplete_samples=excluded_count,
        zero_actual_samples=zero_actuals,
        better_model_mae=better_mae,
        better_model_rmse=better_rmse,
    )
