"""Chronological holdout splitting and leakage-free forecasting baseline models."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd


FORECAST_COLUMNS: tuple[str, ...] = (
    "date",
    "sku",
    "actual_units",
    "last_value_forecast",
    "moving_average_forecast",
    "promotion",
)


class InsufficientHistoryError(ValueError):
    """Raised when a SKU lacks enough observations for chronological splitting or windowing."""


@dataclass(frozen=True)
class ChronologicalSplitResult:
    """Container holding leakage-free per-SKU chronological train and test partitions."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    split_summary_df: pd.DataFrame
    train_ratio: float


def _prepare_sorted_sku_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy sorted strictly by ``sku`` ascending then parsed ``date`` ascending."""
    if df is None or len(df) == 0:
        raise InsufficientHistoryError("Cannot split an empty dataset.")

    required = {"date", "sku", "units", "promotion"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for forecasting: {sorted(missing)}")

    working = df.copy()
    working["sku"] = working["sku"].astype(str)
    working["_parsed_date"] = pd.to_datetime(
        working["date"], format="%Y-%m-%d", errors="raise"
    )
    return working.sort_values(
        by=["sku", "_parsed_date"], ascending=[True, True], kind="mergesort"
    ).reset_index(drop=True)


def chronological_split_per_sku(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    min_train_obs: int = 1,
    min_test_obs: int = 1,
) -> ChronologicalSplitResult:
    """Split each SKU's chronologically sorted series into train and holdout test sets.

    Each SKU is partitioned independently without random shuffling so that
    training observations strictly precede test observations for every SKU.

    Args:
        df: Validated DataFrame containing ``date``, ``sku``, ``units``, ``promotion``.
        train_ratio: Fraction of each SKU's records assigned to training (0 < r < 1).
        min_train_obs: Minimum required training records per SKU.
        min_test_obs: Minimum required test records per SKU.

    Returns:
        ``ChronologicalSplitResult`` with ``train_df``, ``test_df``, and per-SKU summary.

    Raises:
        ValueError: If ``train_ratio`` is outside (0, 1).
        InsufficientHistoryError: If any SKU lacks enough observations to satisfy
            ``min_train_obs`` and ``min_test_obs``.
    """
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be strictly between 0 and 1; got {train_ratio}.")
    if min_train_obs < 1 or min_test_obs < 1:
        raise ValueError("min_train_obs and min_test_obs must both be >= 1.")

    sorted_df = _prepare_sorted_sku_frame(df)
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []

    for sku, sku_group in sorted_df.groupby("sku", sort=True):
        sku_sorted = sku_group.sort_values("_parsed_date", kind="mergesort").reset_index(drop=True)
        n_total = len(sku_sorted)
        n_train = math.floor(n_total * train_ratio)
        n_test = n_total - n_train

        if n_train < min_train_obs or n_test < min_test_obs:
            raise InsufficientHistoryError(
                f"SKU '{sku}' has {n_total} observations (train={n_train}, test={n_test}), "
                f"which is insufficient for min_train_obs={min_train_obs}, "
                f"min_test_obs={min_test_obs}."
            )

        train_sku = sku_sorted.iloc[:n_train].copy()
        test_sku = sku_sorted.iloc[n_train:].copy()

        max_train_dt = train_sku["_parsed_date"].max()
        min_test_dt = test_sku["_parsed_date"].min()
        if not (max_train_dt < min_test_dt):
            raise AssertionError(
                f"Chronological leakage detected for SKU '{sku}': "
                f"max train date {max_train_dt} is not before min test date {min_test_dt}."
            )

        summary_rows.append(
            {
                "sku": sku,
                "total_records": n_total,
                "train_records": n_train,
                "test_records": n_test,
                "train_start_date": train_sku["_parsed_date"].min().strftime("%Y-%m-%d"),
                "train_end_date": max_train_dt.strftime("%Y-%m-%d"),
                "test_start_date": min_test_dt.strftime("%Y-%m-%d"),
                "test_end_date": test_sku["_parsed_date"].max().strftime("%Y-%m-%d"),
            }
        )
        train_parts.append(train_sku.drop(columns=["_parsed_date"]))
        test_parts.append(test_sku.drop(columns=["_parsed_date"]))

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)

    return ChronologicalSplitResult(
        train_df=train_df,
        test_df=test_df,
        split_summary_df=summary_df,
        train_ratio=train_ratio,
    )


def _validate_train_test_causality(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort train/test per SKU and verify train strictly precedes test for every SKU."""
    if len(train_df) == 0 or len(test_df) == 0:
        raise InsufficientHistoryError("Both train_df and test_df must be non-empty.")

    train_sorted = _prepare_sorted_sku_frame(train_df)
    test_sorted = _prepare_sorted_sku_frame(test_df)

    train_skus = set(train_sorted["sku"].unique())
    test_skus = set(test_sorted["sku"].unique())
    missing_skus = test_skus - train_skus
    if missing_skus:
        raise InsufficientHistoryError(
            f"Test SKUs have no training history: {sorted(missing_skus)}"
        )

    for sku in sorted(test_skus):
        max_train = train_sorted.loc[train_sorted["sku"] == sku, "_parsed_date"].max()
        min_test = test_sorted.loc[test_sorted["sku"] == sku, "_parsed_date"].min()
        if not (max_train < min_test):
            raise ValueError(
                f"Chronological order violation for SKU '{sku}': "
                f"train max date ({max_train.strftime('%Y-%m-%d')}) must precede "
                f"test min date ({min_test.strftime('%Y-%m-%d')})."
            )

    return train_sorted, test_sorted


def last_value_forecast(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.Series:
    """Generate one-step-ahead Last-Value baseline forecasts: Forecast(t) = Actual(t-1).

    For each SKU independently, the first holdout forecast uses the final
    training observation, and each subsequent holdout forecast at date ``t``
    uses only the immediately preceding observation at ``t-1`` (strictly before ``t``).
    """
    train_sorted, test_sorted = _validate_train_test_causality(train_df, test_df)
    predictions: list[pd.Series] = []

    for sku, test_sku in test_sorted.groupby("sku", sort=True):
        train_sku = train_sorted.loc[train_sorted["sku"] == sku]
        if len(train_sku) < 1:
            raise InsufficientHistoryError(
                f"SKU '{sku}' requires at least 1 training observation for Last-Value baseline."
            )

        combined = pd.concat(
            [train_sku.assign(_is_test=False), test_sku.assign(_is_test=True)],
            ignore_index=True,
        ).sort_values("_parsed_date", kind="mergesort")

        # Shift by +1 within this SKU only: Forecast(t) = Actual(t-1).
        combined["_pred"] = combined["units"].astype(float).shift(1)
        sku_preds = combined.loc[combined["_is_test"], "_pred"]
        predictions.append(sku_preds)

    result = pd.concat(predictions).reset_index(drop=True)
    result.name = "last_value_forecast"
    return result


def moving_average_forecast(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    window: int = 3,
    strict_history: bool = False,
) -> pd.Series:
    """Generate one-step-ahead Moving-Average baseline forecasts: Mean(prev k obs).

    For each SKU independently, at forecast timestamp ``t``, computes the mean
    of the ``window`` observations strictly preceding ``t`` (``t-k`` through ``t-1``).
    If fewer than ``window`` prior observations exist, produces ``NaN`` (or raises
    ``InsufficientHistoryError`` when ``strict_history=True``).
    """
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValueError(f"Moving-average window k must be a positive integer; got {window!r}.")

    train_sorted, test_sorted = _validate_train_test_causality(train_df, test_df)
    predictions: list[pd.Series] = []

    for sku, test_sku in test_sorted.groupby("sku", sort=True):
        train_sku = train_sorted.loc[train_sorted["sku"] == sku]
        if strict_history and len(train_sku) < window:
            raise InsufficientHistoryError(
                f"SKU '{sku}' has only {len(train_sku)} training observations, "
                f"fewer than moving-average window k={window}."
            )

        combined = pd.concat(
            [train_sku.assign(_is_test=False), test_sku.assign(_is_test=True)],
            ignore_index=True,
        ).sort_values("_parsed_date", kind="mergesort")

        # Trailing rolling mean over [t-k, ..., t-1] via rolling(k).mean().shift(1).
        combined["_pred"] = (
            combined["units"]
            .astype(float)
            .rolling(window=window, min_periods=window)
            .mean()
            .shift(1)
        )
        sku_preds = combined.loc[combined["_is_test"], "_pred"]
        predictions.append(sku_preds)

    result = pd.concat(predictions).reset_index(drop=True)
    result.name = "moving_average_forecast"
    return result


def generate_baseline_forecasts(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ma_window: int = 3,
    strict_history: bool = False,
) -> pd.DataFrame:
    """Produce unified holdout forecast table for Last-Value and Moving-Average baselines."""
    _, test_sorted = _validate_train_test_causality(train_df, test_df)
    lv_preds = last_value_forecast(train_df, test_sorted)
    ma_preds = moving_average_forecast(
        train_df, test_sorted, window=ma_window, strict_history=strict_history
    )

    forecasts_df = pd.DataFrame(
        {
            "date": test_sorted["date"].astype(str).to_numpy(),
            "sku": test_sorted["sku"].astype(str).to_numpy(),
            "actual_units": test_sorted["units"].astype("int64").to_numpy(),
            "last_value_forecast": np.round(lv_preds.to_numpy(dtype=float), 6),
            "moving_average_forecast": np.round(ma_preds.to_numpy(dtype=float), 6),
            "promotion": test_sorted["promotion"].astype("int64").to_numpy(),
        },
        columns=list(FORECAST_COLUMNS),
    )
    return forecasts_df
