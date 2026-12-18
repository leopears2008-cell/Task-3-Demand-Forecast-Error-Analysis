"""Task 3 forecasting loader/reconstructor preserving Task 2 chronological baselines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from src.baseline_models import (
    FORECAST_COLUMNS,
    ChronologicalSplitResult,
    chronological_split_per_sku,
    generate_baseline_forecasts,
)
from src.data_loader import to_display_path


class ForecastReuseError(ValueError):
    """Raised when existing Task 2 forecast predictions fail integrity or alignment checks."""


@dataclass(frozen=True)
class BaselineForecastBundle:
    """Forecast dataset and provenance metadata for Task 3 error analysis."""

    forecasts_df: pd.DataFrame
    split_result: ChronologicalSplitResult
    source_mode: str
    forecast_source_path: str | None
    ma_window: int
    train_ratio: float
    parity_verified: bool


def _verify_existing_forecasts(
    existing_df: pd.DataFrame,
    reconstructed_df: pd.DataFrame,
) -> bool:
    """Verify existing Task 2 predictions align exactly with reconstructed baselines."""
    missing_cols = [c for c in FORECAST_COLUMNS if c not in existing_df.columns]
    if missing_cols:
        raise ForecastReuseError(
            f"Existing Task 2 forecast file is missing columns: {missing_cols}."
        )
    if len(existing_df) == 0:
        raise ForecastReuseError("Existing Task 2 forecast file is empty.")

    existing_sorted = (
        existing_df[list(FORECAST_COLUMNS)]
        .assign(
            date=lambda d: d["date"].astype(str),
            sku=lambda d: d["sku"].astype(str),
        )
        .sort_values(["sku", "date"], kind="mergesort")
        .reset_index(drop=True)
    )
    recon_sorted = (
        reconstructed_df[list(FORECAST_COLUMNS)]
        .assign(
            date=lambda d: d["date"].astype(str),
            sku=lambda d: d["sku"].astype(str),
        )
        .sort_values(["sku", "date"], kind="mergesort")
        .reset_index(drop=True)
    )

    if len(existing_sorted) != len(recon_sorted):
        raise ForecastReuseError(
            f"Row count mismatch between existing forecasts ({len(existing_sorted)}) "
            f"and chronological holdout ({len(recon_sorted)})."
        )

    if not existing_sorted[["date", "sku"]].equals(recon_sorted[["date", "sku"]]):
        raise ForecastReuseError(
            "Existing Task 2 forecasts do not match the chronological holdout (sku, date) keys."
        )

    if not existing_sorted["actual_units"].astype("int64").equals(
        recon_sorted["actual_units"].astype("int64")
    ):
        raise ForecastReuseError(
            "Existing Task 2 actual_units do not match validated input data."
        )

    if not existing_sorted["promotion"].astype("int64").equals(
        recon_sorted["promotion"].astype("int64")
    ):
        raise ForecastReuseError(
            "Existing Task 2 promotion indicators do not match validated input data."
        )

    lv_match = np.allclose(
        existing_sorted["last_value_forecast"].to_numpy(dtype=float),
        recon_sorted["last_value_forecast"].to_numpy(dtype=float),
        atol=1e-6,
        equal_nan=True,
    )
    ma_match = np.allclose(
        existing_sorted["moving_average_forecast"].to_numpy(dtype=float),
        recon_sorted["moving_average_forecast"].to_numpy(dtype=float),
        atol=1e-6,
        equal_nan=True,
    )
    if not (lv_match and ma_match):
        raise ForecastReuseError(
            "Existing Task 2 predictions diverge from leakage-free baseline reconstruction."
        )
    return True


def load_or_reconstruct_forecasts(
    clean_df: pd.DataFrame,
    existing_forecasts_path: Path | None = None,
    train_ratio: float = 0.8,
    ma_window: int = 3,
) -> BaselineForecastBundle:
    """Reuse verified Task 2 predictions (Case A) or reconstruct chronologically (Case B).

    Args:
        clean_df: Validated, chronologically sorted working DataFrame.
        existing_forecasts_path: Optional path to Task 2 ``forecasts.csv``.
        train_ratio: Per-SKU chronological split ratio (default ``0.8``).
        ma_window: Moving-average trailing window size ``k`` (default ``3``).

    Returns:
        ``BaselineForecastBundle`` with aligned predictions and provenance metadata.
    """
    split_result = chronological_split_per_sku(
        clean_df,
        train_ratio=train_ratio,
        min_train_obs=1,
        min_test_obs=1,
    )
    reconstructed_df = generate_baseline_forecasts(
        split_result.train_df,
        split_result.test_df,
        ma_window=ma_window,
    )

    if existing_forecasts_path is not None and existing_forecasts_path.exists():
        existing_df = pd.read_csv(
            existing_forecasts_path,
            dtype={"sku": "string", "date": "string"},
        )
        parity_ok = _verify_existing_forecasts(existing_df, reconstructed_df)
        aligned_df = (
            existing_df[list(FORECAST_COLUMNS)]
            .assign(
                date=lambda d: d["date"].astype(str),
                sku=lambda d: d["sku"].astype(str),
                actual_units=lambda d: d["actual_units"].astype("int64"),
                last_value_forecast=lambda d: d["last_value_forecast"].astype(float),
                moving_average_forecast=lambda d: d["moving_average_forecast"].astype(float),
                promotion=lambda d: d["promotion"].astype("int64"),
            )
            .sort_values(["sku", "date"], kind="mergesort")
            .reset_index(drop=True)
        )
        return BaselineForecastBundle(
            forecasts_df=aligned_df,
            split_result=split_result,
            source_mode="CASE_A_REUSED_TASK2",
            forecast_source_path=to_display_path(existing_forecasts_path),
            ma_window=ma_window,
            train_ratio=train_ratio,
            parity_verified=parity_ok,
        )

    return BaselineForecastBundle(
        forecasts_df=reconstructed_df,
        split_result=split_result,
        source_mode="CASE_B_RECONSTRUCTED",
        forecast_source_path=None,
        ma_window=ma_window,
        train_ratio=train_ratio,
        parity_verified=True,
    )
