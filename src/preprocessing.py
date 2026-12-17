"""Chronological preprocessing, EDA statistics, gap auditing, and record parity checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import pandas as pd

from src.validation import REQUIRED_COLUMNS


GAP_REPORT_COLUMNS: tuple[str, ...] = (
    "sku",
    "missing_date",
    "previous_observed_date",
    "next_observed_date",
    "observed_start_date",
    "observed_end_date",
    "missing_days_in_gap",
    "status",
)

SKU_SUMMARY_COLUMNS: tuple[str, ...] = (
    "sku",
    "observed_records",
    "observed_start_date",
    "observed_end_date",
    "expected_calendar_days",
    "missing_date_count",
)


@dataclass(frozen=True)
class GapDetectionResult:
    """Structured result of independent per-SKU daily gap detection."""

    gaps_df: pd.DataFrame
    sku_summary_df: pd.DataFrame
    total_gaps: int

    def to_report_df(self) -> pd.DataFrame:
        """Build the CSV-ready gap report DataFrame."""
        if len(self.gaps_df) > 0:
            return self.gaps_df.copy()

        if len(self.sku_summary_df) == 0:
            return pd.DataFrame(
                [
                    {
                        "sku": "NONE",
                        "missing_date": "NONE",
                        "previous_observed_date": "",
                        "next_observed_date": "",
                        "observed_start_date": "",
                        "observed_end_date": "",
                        "missing_days_in_gap": 0,
                        "status": "EMPTY_INPUT",
                    }
                ],
                columns=list(GAP_REPORT_COLUMNS),
            )

        rows = [
            {
                "sku": row["sku"],
                "missing_date": "NONE",
                "previous_observed_date": "",
                "next_observed_date": "",
                "observed_start_date": row["observed_start_date"],
                "observed_end_date": row["observed_end_date"],
                "missing_days_in_gap": 0,
                "status": "NO_GAPS_DETECTED",
            }
            for _, row in self.sku_summary_df.iterrows()
        ]
        return pd.DataFrame(rows, columns=list(GAP_REPORT_COLUMNS))


def sort_time_series(validated_df: pd.DataFrame) -> pd.DataFrame:
    """Sort validated records chronologically by ``sku`` ascending, then ``date`` ascending.

    Preserves the original column names and exact ``units`` / ``promotion``
    values without imputing or fabricating any missing dates.
    """
    working = validated_df.copy()
    if "_parsed_date" not in working.columns:
        working["_parsed_date"] = pd.to_datetime(
            working["date"], format="%Y-%m-%d", errors="raise"
        )

    sorted_df = (
        working.sort_values(
            by=["sku", "_parsed_date"],
            ascending=[True, True],
            kind="mergesort",
        )
        .drop(columns=["_parsed_date"])
        .reset_index(drop=True)
    )

    ordered_cols = [c for c in REQUIRED_COLUMNS if c in sorted_df.columns] + [
        c for c in sorted_df.columns if c not in REQUIRED_COLUMNS
    ]
    return sorted_df[ordered_cols]


def verify_record_preservation(
    original_df: pd.DataFrame, sorted_df: pd.DataFrame
) -> bool:
    """Verify that chronological sorting preserved every input record without modification."""
    if len(original_df) != len(sorted_df):
        raise AssertionError(
            f"Record count mismatch: input={len(original_df)}, output={len(sorted_df)}."
        )

    cols = list(REQUIRED_COLUMNS)
    orig_norm = original_df[cols].copy()
    sort_norm = sorted_df[cols].copy()

    orig_norm["sku"] = orig_norm["sku"].astype(str)
    sort_norm["sku"] = sort_norm["sku"].astype(str)
    orig_norm["date"] = orig_norm["date"].astype(str)
    sort_norm["date"] = sort_norm["date"].astype(str)
    orig_norm["units"] = orig_norm["units"].astype("int64")
    sort_norm["units"] = sort_norm["units"].astype("int64")
    orig_norm["promotion"] = orig_norm["promotion"].astype("int64")
    sort_norm["promotion"] = sort_norm["promotion"].astype("int64")

    orig_sorted = orig_norm.sort_values(by=["sku", "date"]).reset_index(drop=True)
    sort_sorted = sort_norm.sort_values(by=["sku", "date"]).reset_index(drop=True)

    if not orig_sorted.equals(sort_sorted):
        raise AssertionError("Sorted output records do not exactly match original input records.")

    return True


def detect_daily_gaps(df: pd.DataFrame) -> GapDetectionResult:
    """Detect missing calendar dates independently for each SKU within its observed window."""
    if df is None or len(df) == 0:
        return GapDetectionResult(
            gaps_df=pd.DataFrame(columns=list(GAP_REPORT_COLUMNS)),
            sku_summary_df=pd.DataFrame(columns=list(SKU_SUMMARY_COLUMNS)),
            total_gaps=0,
        )

    working = df[["sku", "date"]].copy()
    working["sku"] = working["sku"].astype(str)
    working["_parsed_date"] = pd.to_datetime(
        working["date"], format="%Y-%m-%d", errors="raise"
    )

    gap_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for sku in sorted(working["sku"].unique().tolist()):
        sku_dates = (
            working.loc[working["sku"] == sku, "_parsed_date"]
            .drop_duplicates()
            .sort_values()
            .reset_index(drop=True)
        )
        observed_count = len(sku_dates)
        start_date = sku_dates.iloc[0]
        end_date = sku_dates.iloc[-1]
        expected_days = (end_date - start_date).days + 1

        sku_missing_count = 0
        for idx in range(1, observed_count):
            prev_date = sku_dates.iloc[idx - 1]
            next_date = sku_dates.iloc[idx]
            delta_days = (next_date - prev_date).days
            if delta_days > 1:
                gap_len = delta_days - 1
                sku_missing_count += gap_len
                for offset in range(1, delta_days):
                    missing_dt = prev_date + pd.Timedelta(days=offset)
                    gap_rows.append(
                        {
                            "sku": sku,
                            "missing_date": missing_dt.strftime("%Y-%m-%d"),
                            "previous_observed_date": prev_date.strftime("%Y-%m-%d"),
                            "next_observed_date": next_date.strftime("%Y-%m-%d"),
                            "observed_start_date": start_date.strftime("%Y-%m-%d"),
                            "observed_end_date": end_date.strftime("%Y-%m-%d"),
                            "missing_days_in_gap": gap_len,
                            "status": "MISSING_DATE",
                        }
                    )

        summary_rows.append(
            {
                "sku": sku,
                "observed_records": observed_count,
                "observed_start_date": start_date.strftime("%Y-%m-%d"),
                "observed_end_date": end_date.strftime("%Y-%m-%d"),
                "expected_calendar_days": expected_days,
                "missing_date_count": sku_missing_count,
            }
        )

    gaps_df = pd.DataFrame(gap_rows, columns=list(GAP_REPORT_COLUMNS))
    summary_df = pd.DataFrame(summary_rows, columns=list(SKU_SUMMARY_COLUMNS))
    return GapDetectionResult(
        gaps_df=gaps_df,
        sku_summary_df=summary_df,
        total_gaps=len(gaps_df),
    )


def compute_eda_summary(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Compute structured exploratory data analysis metrics on cleaned demand data."""
    gap_result = detect_daily_gaps(clean_df)
    parsed_dates = pd.to_datetime(clean_df["date"], format="%Y-%m-%d")

    sku_stats = (
        clean_df.groupby("sku", sort=True)
        .agg(
            records=("units", "count"),
            start_date=("date", "min"),
            end_date=("date", "max"),
            mean_units=("units", "mean"),
            std_units=("units", "std"),
            min_units=("units", "min"),
            median_units=("units", "median"),
            max_units=("units", "max"),
            promo_days=("promotion", "sum"),
            promo_rate=("promotion", "mean"),
        )
        .reset_index()
    )

    promo_demand = (
        clean_df.groupby("promotion", sort=True)["units"]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .reset_index()
    )

    is_monotonic_per_sku = all(
        grp["_dt"].is_monotonic_increasing
        for _, grp in clean_df.assign(_dt=parsed_dates).groupby("sku", sort=False)
    )

    return {
        "shape": clean_df.shape,
        "columns": list(clean_df.columns),
        "dtypes": {col: str(dtype) for col, dtype in clean_df.dtypes.items()},
        "missing_values": {col: int(clean_df[col].isna().sum()) for col in clean_df.columns},
        "duplicate_rows": int(clean_df.duplicated().sum()),
        "duplicate_sku_date_keys": int(clean_df.duplicated(subset=["sku", "date"]).sum()),
        "unique_sku_count": int(clean_df["sku"].nunique()),
        "skus": sorted(clean_df["sku"].astype(str).unique().tolist()),
        "min_date": parsed_dates.min().strftime("%Y-%m-%d"),
        "max_date": parsed_dates.max().strftime("%Y-%m-%d"),
        "records_per_sku": clean_df["sku"].value_counts().sort_index().to_dict(),
        "units_summary": clean_df["units"].describe().to_dict(),
        "promotion_counts": clean_df["promotion"].value_counts().sort_index().to_dict(),
        "chronologically_monotonic_per_sku": is_monotonic_per_sku,
        "total_calendar_gaps": gap_result.total_gaps,
        "gap_summary_df": gap_result.sku_summary_df,
        "sku_stats_df": sku_stats,
        "promo_demand_df": promo_demand,
    }


def export_cleaned_data(clean_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Write the validated, chronologically sorted dataset to CSV without index."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(path, index=False)
    return path
