"""Matplotlib visualizations for EDA, holdout forecasts, and baseline comparison."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update(
    {
        "figure.dpi": 140,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def plot_demand_over_time(clean_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot total daily demand and promotion activity across all SKUs over time."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    working = clean_df.copy()
    working["_dt"] = pd.to_datetime(working["date"], format="%Y-%m-%d")

    daily = (
        working.groupby("_dt", sort=True)
        .agg(
            total_units=("units", "sum"),
            promo_skus=("promotion", "sum"),
            active_skus=("sku", "count"),
        )
        .reset_index()
    )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax1.plot(
        daily["_dt"],
        daily["total_units"],
        color="#1f4e79",
        linewidth=2.2,
        marker="o",
        markersize=4,
        label="Total Daily Units (All Active SKUs)",
    )
    rolling_7d = daily["total_units"].rolling(7, min_periods=1).mean()
    ax1.plot(
        daily["_dt"],
        rolling_7d,
        color="#d95f02",
        linestyle="--",
        linewidth=1.8,
        label="7-Day Trailing Mean",
    )
    if daily["active_skus"].iloc[-1] < daily["active_skus"].max():
        last_dt = daily["_dt"].iloc[-1]
        last_val = daily["total_units"].iloc[-1]
        ax1.annotate(
            f"Only {int(daily['active_skus'].iloc[-1])} SKU active\non {last_dt.strftime('%Y-%m-%d')}",
            xy=(last_dt, last_val),
            xytext=(-115, 20),
            textcoords="offset points",
            fontsize=8.5,
            arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.0},
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff8e7", "edgecolor": "#cccccc"},
        )
    ax1.set_title(
        "Aggregate Daily Demand Over Time (Upward Trend with Promotion Spikes)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Total Units")
    ax1.legend(loc="upper left", frameon=True)

    ax2.bar(
        daily["_dt"],
        daily["promo_skus"],
        color="#2ca25f",
        alpha=0.8,
        width=0.7,
        label="SKUs on Promotion",
    )
    ax2.set_ylabel("Promo Count")
    ax2.set_xlabel("Date")
    ax2.set_yticks([0, 1, 2, 3])
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=30)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_sku_demand_trends(
    clean_df: pd.DataFrame,
    split_summary_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot SKU-wise demand trajectories with promotion highlights and train/test cutoffs."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    working = clean_df.copy()
    working["_dt"] = pd.to_datetime(working["date"], format="%Y-%m-%d")
    skus = sorted(working["sku"].unique().tolist())

    fig, axes = plt.subplots(len(skus), 1, figsize=(11, 3.0 * len(skus)), sharex=True)
    if len(skus) == 1:
        axes = [axes]

    split_map = split_summary_df.set_index("sku").to_dict(orient="index")
    colors = {"SKU-01": "#1b9e77", "SKU-02": "#7570b3", "SKU-03": "#e7298a"}

    for ax, sku in zip(axes, skus):
        grp = working.loc[working["sku"] == sku].sort_values("_dt")
        color = colors.get(sku, "#1f77b4")
        ax.plot(grp["_dt"], grp["units"], color=color, linewidth=1.8, label=f"{sku} Units")

        promo_pts = grp.loc[grp["promotion"] == 1]
        ax.scatter(
            promo_pts["_dt"],
            promo_pts["units"],
            color="#d95f02",
            s=36,
            zorder=4,
            label="Promotion Day (promotion=1)",
        )

        if sku in split_map:
            cutoff = pd.to_datetime(split_map[sku]["test_start_date"])
            ax.axvline(
                cutoff,
                color="#333333",
                linestyle="--",
                linewidth=1.3,
                label=f"Holdout Start ({split_map[sku]['test_start_date']})",
            )

        ax.set_ylabel("Units")
        ax.set_title(
            f"{sku}: Daily Demand Trajectory (n={len(grp)}, range {grp['date'].min()} to {grp['date'].max()})",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.legend(loc="upper left", ncol=3, fontsize=8.5, frameon=True)

    axes[-1].set_xlabel("Date")
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=7))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=30)

    fig.suptitle(
        "SKU-Wise Demand Trends and Chronological 80:20 Holdout Boundaries",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_actual_vs_predicted(forecasts_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot actual demand vs Last-Value and Moving-Average forecasts per SKU on holdout."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    working = forecasts_df.copy()
    working["_dt"] = pd.to_datetime(working["date"], format="%Y-%m-%d")
    skus = sorted(working["sku"].unique().tolist())

    fig, axes = plt.subplots(len(skus), 1, figsize=(10.5, 3.1 * len(skus)), sharex=False)
    if len(skus) == 1:
        axes = [axes]

    for ax, sku in zip(axes, skus):
        grp = working.loc[working["sku"] == sku].sort_values("_dt")
        ax.plot(
            grp["_dt"],
            grp["actual_units"],
            color="#111111",
            marker="o",
            linewidth=2.0,
            label="Actual Units",
        )
        ax.plot(
            grp["_dt"],
            grp["last_value_forecast"],
            color="#1f78b4",
            marker="s",
            linestyle="--",
            linewidth=1.6,
            label="Last-Value Forecast",
        )
        ax.plot(
            grp["_dt"],
            grp["moving_average_forecast"],
            color="#e66101",
            marker="^",
            linestyle="-.",
            linewidth=1.8,
            label="Moving-Average (k=3)",
        )
        y_min = min(
            grp["actual_units"].min(),
            grp["last_value_forecast"].min(),
            grp["moving_average_forecast"].min(),
        )
        y_max = max(
            grp["actual_units"].max(),
            grp["last_value_forecast"].max(),
            grp["moving_average_forecast"].max(),
        )
        pad = max(1.5, (y_max - y_min) * 0.18)
        ax.set_ylim(y_min - pad * 0.4, y_max + pad * 1.4)
        ax.set_title(f"{sku} Holdout: Actual vs. Baseline Forecasts (n={len(grp)})", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Units")
        ax.legend(loc="upper left", ncol=3, fontsize=8.5, frameon=True)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    axes[-1].set_xlabel("Holdout Date (2026)")
    fig.suptitle(
        "Chronological Holdout: Actual Demand vs. Baseline Forecasts",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_model_comparison(comparison_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot side-by-side MAE, RMSE, MAPE, and sMAPE comparison across baseline models."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_err, ax_pct) = plt.subplots(1, 2, figsize=(11, 4.6))

    models = comparison_df["model"].tolist()
    x = np.arange(len(models))
    width = 0.34

    mae_vals = comparison_df["MAE"].to_numpy(dtype=float)
    rmse_vals = comparison_df["RMSE"].to_numpy(dtype=float)

    bars1 = ax_err.bar(x - width / 2, mae_vals, width, label="MAE (units)", color="#2b8cbe")
    bars2 = ax_err.bar(x + width / 2, rmse_vals, width, label="RMSE (units)", color="#084081")
    ax_err.set_xticks(x)
    ax_err.set_xticklabels(models, rotation=10)
    ax_err.set_ylabel("Error (Demand Units)")
    ax_err.set_title("Scale-Dependent Errors (MAE & RMSE)", fontweight="bold")
    ax_err.legend(frameon=True)
    ax_err.set_ylim(0, max(rmse_vals) * 1.25)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax_err.annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    mape_vals = comparison_df["MAPE"].fillna(0.0).to_numpy(dtype=float)
    smape_vals = comparison_df["sMAPE"].to_numpy(dtype=float)

    bars3 = ax_pct.bar(x - width / 2, mape_vals, width, label="MAPE (%)", color="#fc8d59")
    bars4 = ax_pct.bar(x + width / 2, smape_vals, width, label="sMAPE (%)", color="#b30000")
    ax_pct.set_xticks(x)
    ax_pct.set_xticklabels(models, rotation=10)
    ax_pct.set_ylabel("Percentage Error (%)")
    ax_pct.set_title("Percentage Errors (MAPE & sMAPE)", fontweight="bold")
    ax_pct.legend(frameon=True)
    ax_pct.set_ylim(0, max(max(mape_vals), max(smape_vals)) * 1.25)

    for bar in list(bars3) + list(bars4):
        h = bar.get_height()
        ax_pct.annotate(
            f"{h:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    n_samples = int(comparison_df["evaluated_samples"].iloc[0])
    fig.suptitle(
        f"Baseline Model Performance Comparison (Chronological Holdout, n={n_samples} Paired Observations)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
