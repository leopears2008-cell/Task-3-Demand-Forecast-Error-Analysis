"""MAE and RMSE computation with sklearn.metrics and independent math verification."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


MODEL_NAMES: tuple[tuple[str, str], ...] = (
    ("last_value_forecast", "Last-Value Baseline"),
    ("moving_average_forecast", "Moving-Average Baseline"),
)

PREDICTIONS_LONG_COLUMNS: tuple[str, ...] = (
    "date",
    "sku",
    "actual_units",
    "model",
    "predicted_units",
    "forecast_error",
    "absolute_error",
    "squared_error",
    "promotion",
)

MODEL_COMPARISON_COLUMNS: tuple[str, ...] = (
    "model",
    "mae",
    "rmse",
    "observation_count",
    "mean_error",
    "max_absolute_error",
)

ERROR_COMPARISON_COLUMNS: tuple[str, ...] = (
    "model",
    "sku",
    "mae",
    "rmse",
    "observation_count",
)


@dataclass(frozen=True)
class MetricVerificationResult:
    """Verified MAE/RMSE result pairing sklearn.metrics with independent NumPy checks."""

    mae: float
    rmse: float
    independent_mae: float
    independent_rmse: float
    observation_count: int
    parity_verified: bool


def compute_mae_and_rmse_verified(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    tol: float = 1e-12,
) -> MetricVerificationResult:
    """Compute MAE and RMSE via sklearn.metrics and verify against independent formulas.

    Empty inputs return ``NaN`` for MAE and RMSE with ``observation_count=0``
    and never substitute ``0.0`` for unavailable metrics.
    """
    true_arr = np.asarray(y_true, dtype=float)
    pred_arr = np.asarray(y_pred, dtype=float)

    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"Shape mismatch between y_true {true_arr.shape} and y_pred {pred_arr.shape}."
        )

    if true_arr.size == 0:
        return MetricVerificationResult(
            mae=float("nan"),
            rmse=float("nan"),
            independent_mae=float("nan"),
            independent_rmse=float("nan"),
            observation_count=0,
            parity_verified=True,
        )

    if np.isnan(true_arr).any() or np.isnan(pred_arr).any():
        raise ValueError("Cannot score arrays containing NaN values.")

    sk_mae = float(mean_absolute_error(true_arr, pred_arr))
    sk_rmse = float(root_mean_squared_error(true_arr, pred_arr))

    errors = true_arr - pred_arr
    ind_mae = float(np.mean(np.abs(errors)))
    ind_rmse = float(np.sqrt(np.mean(errors ** 2)))

    if not (
        np.isclose(sk_mae, ind_mae, rtol=tol, atol=tol)
        and np.isclose(sk_rmse, ind_rmse, rtol=tol, atol=tol)
    ):
        raise AssertionError(
            f"Metric verification failed: sklearn=({sk_mae}, {sk_rmse}) vs "
            f"independent=({ind_mae}, {ind_rmse})."
        )

    return MetricVerificationResult(
        mae=sk_mae,
        rmse=sk_rmse,
        independent_mae=ind_mae,
        independent_rmse=ind_rmse,
        observation_count=int(true_arr.size),
        parity_verified=True,
    )


def build_long_predictions_table(forecasts_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Convert paired wide forecasts into row-level error observations for both models.

    Any row where either baseline forecast or ``actual_units`` is NaN is excluded
    from BOTH models equally so model comparisons use identical observations.
    """
    required = {
        "date",
        "sku",
        "actual_units",
        "last_value_forecast",
        "moving_average_forecast",
        "promotion",
    }
    missing = required - set(forecasts_df.columns)
    if missing:
        raise ValueError(f"Forecasts DataFrame missing required columns: {sorted(missing)}")

    if len(forecasts_df) == 0:
        raise ValueError("Forecasts DataFrame is empty; cannot compute forecast errors.")

    valid_mask = (
        forecasts_df["actual_units"].notna()
        & forecasts_df["last_value_forecast"].notna()
        & forecasts_df["moving_average_forecast"].notna()
    )
    excluded_count = int((~valid_mask).sum())
    valid_df = forecasts_df.loc[valid_mask].copy()
    if len(valid_df) == 0:
        raise ValueError("No valid paired forecast observations remain after filtering NaNs.")

    long_parts: list[pd.DataFrame] = []
    for col_name, model_label in MODEL_NAMES:
        actual = valid_df["actual_units"].to_numpy(dtype=float)
        predicted = valid_df[col_name].to_numpy(dtype=float)
        forecast_error = actual - predicted
        abs_error = np.abs(forecast_error)
        sq_error = forecast_error ** 2

        part = pd.DataFrame(
            {
                "date": valid_df["date"].astype(str).to_numpy(),
                "sku": valid_df["sku"].astype(str).to_numpy(),
                "actual_units": valid_df["actual_units"].astype("int64").to_numpy(),
                "model": model_label,
                "predicted_units": np.round(predicted, 6),
                "forecast_error": np.round(forecast_error, 6),
                "absolute_error": np.round(abs_error, 6),
                "squared_error": np.round(sq_error, 6),
                "promotion": valid_df["promotion"].astype("int64").to_numpy(),
            },
            columns=list(PREDICTIONS_LONG_COLUMNS),
        )
        long_parts.append(part)

    predictions_df = (
        pd.concat(long_parts, ignore_index=True)
        .sort_values(["model", "sku", "date"], kind="mergesort")
        .reset_index(drop=True)
    )
    return predictions_df, excluded_count


def compute_overall_model_comparison(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Compute overall MAE, RMSE, bias, and max error per model."""
    if len(predictions_df) == 0:
        raise ValueError("Predictions DataFrame is empty.")

    rows: list[dict[str, object]] = []
    for _, model_label in MODEL_NAMES:
        grp = predictions_df.loc[predictions_df["model"] == model_label]
        if len(grp) == 0:
            rows.append(
                {
                    "model": model_label,
                    "mae": float("nan"),
                    "rmse": float("nan"),
                    "observation_count": 0,
                    "mean_error": float("nan"),
                    "max_absolute_error": float("nan"),
                }
            )
            continue

        metrics = compute_mae_and_rmse_verified(
            grp["actual_units"].to_numpy(dtype=float),
            grp["predicted_units"].to_numpy(dtype=float),
        )
        rows.append(
            {
                "model": model_label,
                "mae": round(metrics.mae, 4),
                "rmse": round(metrics.rmse, 4),
                "observation_count": metrics.observation_count,
                "mean_error": round(float(grp["forecast_error"].mean()), 4),
                "max_absolute_error": round(float(grp["absolute_error"].max()), 4),
            }
        )

    return pd.DataFrame(rows, columns=list(MODEL_COMPARISON_COLUMNS))


def compute_sku_error_comparison(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Compute SKU-wise MAE, RMSE, and observation count per model."""
    if len(predictions_df) == 0:
        raise ValueError("Predictions DataFrame is empty.")

    skus = sorted(predictions_df["sku"].astype(str).unique().tolist())
    rows: list[dict[str, object]] = []

    for sku in skus:
        for _, model_label in MODEL_NAMES:
            grp = predictions_df.loc[
                (predictions_df["sku"] == sku) & (predictions_df["model"] == model_label)
            ]
            metrics = compute_mae_and_rmse_verified(
                grp["actual_units"].to_numpy(dtype=float),
                grp["predicted_units"].to_numpy(dtype=float),
            )
            rows.append(
                {
                    "model": model_label,
                    "sku": sku,
                    "mae": round(metrics.mae, 4) if metrics.observation_count > 0 else float("nan"),
                    "rmse": round(metrics.rmse, 4) if metrics.observation_count > 0 else float("nan"),
                    "observation_count": metrics.observation_count,
                }
            )

    return pd.DataFrame(rows, columns=list(ERROR_COMPARISON_COLUMNS))
