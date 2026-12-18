"""Matplotlib visualizations for Task 3 forecast error and promotion comparisons."""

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
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)

MODEL_COLORS: dict[str, str] = {
    "Last-Value Baseline": "#1f78b4",
    "Moving-Average Baseline": "#e66101",
}


def _annotate_bars(ax: plt.Axes, bars: object, fmt: str = "{:.2f}") -> None:
    """Place numeric value labels cleanly above bars."""
    for bar in bars:
        height = bar.get_height()
        if np.isnan(height):
            continue
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )


def plot_overall_metric_comparison(
    model_comparison_df: pd.DataFrame,
    metric_col: str,
    title: str,
    ylabel: str,
    output_path: str | Path,
) -> Path:
    """Generate bar chart comparing overall MAE or RMSE by forecasting model."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    models = model_comparison_df["model"].tolist()
    values = model_comparison_df[metric_col].to_numpy(dtype=float)
    colors = [MODEL_COLORS.get(m, "#2b8cbe") for m in models]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = np.arange(len(models))
    bars = ax.bar(x, values, width=0.48, color=colors, edgecolor="#222222", linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    max_val = float(np.nanmax(values)) if np.isfinite(values).any() else 1.0
    ax.set_ylim(0, max_val * 1.25)
    _annotate_bars(ax, bars, fmt="{:.4f}")

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_sku_error_comparison(
    error_comparison_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot SKU-wise MAE and RMSE grouped bar comparison across models."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    skus = sorted(error_comparison_df["sku"].unique().tolist())
    models = ["Last-Value Baseline", "Moving-Average Baseline"]
    x = np.arange(len(skus))
    width = 0.35

    fig, (ax_mae, ax_rmse) = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)

    for ax, metric, heading in [
        (ax_mae, "mae", "SKU-Wise MAE Comparison"),
        (ax_rmse, "rmse", "SKU-Wise RMSE Comparison"),
    ]:
        max_metric = 0.0
        for idx, model_name in enumerate(models):
            sub = error_comparison_df.loc[error_comparison_df["model"] == model_name].set_index("sku")
            vals = np.array([float(sub.loc[s, metric]) for s in skus])
            max_metric = max(max_metric, float(np.nanmax(vals)))
            offset = (idx - 0.5) * width
            bars = ax.bar(
                x + offset,
                vals,
                width,
                label=model_name,
                color=MODEL_COLORS[model_name],
                edgecolor="#222222",
                linewidth=0.5,
            )
            _annotate_bars(ax, bars, fmt="{:.2f}")

        ax.set_xticks(x)
        ax.set_xticklabels(skus)
        ax.set_xlabel("SKU")
        ax.set_ylabel("Error (Demand Units)")
        ax.set_title(heading, fontsize=11, fontweight="bold")
        ax.set_ylim(0, max(1.0, max_metric * 1.25))
        ax.legend(frameon=True, fontsize=9)

    fig.suptitle(
        "SKU-Wise Forecast Error Comparison (Chronological Holdout)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_promotion_metric_comparison(
    overall_promo_df: pd.DataFrame,
    sku_promo_df: pd.DataFrame,
    metric_col: str,
    title: str,
    ylabel: str,
    output_path: str | Path,
) -> Path:
    """Plot promotion vs. non-promotion MAE or RMSE (overall and per-SKU)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    models = ["Last-Value Baseline", "Moving-Average Baseline"]
    promo_labels = {0: "Non-Promotion (0)", 1: "Promotion (1)"}

    fig, (ax_all, ax_sku) = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw={"width_ratios": [1, 1.5]})

    # Left: Overall promo vs non-promo
    x_all = np.arange(len(models))
    width = 0.34
    max_all = 0.0
    for idx, promo_val in enumerate([0, 1]):
        vals = []
        for m in models:
            row = overall_promo_df.loc[
                (overall_promo_df["model"] == m) & (overall_promo_df["promotion"] == promo_val),
                metric_col,
            ]
            vals.append(float(row.iloc[0]) if len(row) else float("nan"))
        vals_arr = np.array(vals)
        if np.isfinite(vals_arr).any():
            max_all = max(max_all, float(np.nanmax(vals_arr)))
        bars = ax_all.bar(
            x_all + (idx - 0.5) * width,
            np.nan_to_num(vals_arr, nan=0.0),
            width,
            label=promo_labels[promo_val],
            color="#4daf4a" if promo_val == 0 else "#984ea3",
            edgecolor="#222222",
            linewidth=0.5,
        )
        _annotate_bars(ax_all, bars, fmt="{:.2f}")

    ax_all.set_xticks(x_all)
    ax_all.set_xticklabels(["Last-Value", "Moving-Avg"])
    ax_all.set_ylabel(ylabel)
    ax_all.set_title(f"Overall {metric_col.upper()}: Promo vs. Non-Promo", fontweight="bold")
    ax_all.set_ylim(0, max(1.0, max_all * 1.25))
    ax_all.legend(frameon=True, fontsize=8.5)

    # Right: Per-SKU promo vs non-promo grouped by (SKU, Model)
    skus = sorted(sku_promo_df["sku"].unique().tolist())
    groups = [(s, m) for s in skus for m in models]
    x_sku = np.arange(len(groups))
    max_sku = 0.0
    for idx, promo_val in enumerate([0, 1]):
        vals = []
        for s, m in groups:
            row = sku_promo_df.loc[
                (sku_promo_df["sku"] == s)
                & (sku_promo_df["model"] == m)
                & (sku_promo_df["promotion"] == promo_val),
                metric_col,
            ]
            vals.append(float(row.iloc[0]) if len(row) else float("nan"))
        vals_arr = np.array(vals)
        if np.isfinite(vals_arr).any():
            max_sku = max(max_sku, float(np.nanmax(vals_arr)))
        bars = ax_sku.bar(
            x_sku + (idx - 0.5) * width,
            np.nan_to_num(vals_arr, nan=0.0),
            width,
            label=promo_labels[promo_val],
            color="#4daf4a" if promo_val == 0 else "#984ea3",
            edgecolor="#222222",
            linewidth=0.5,
        )
        _annotate_bars(ax_sku, bars, fmt="{:.2f}")

    tick_labels = [
        f"{s}\n({'LV' if 'Last-Value' in m else 'MA'})" for s, m in groups
    ]
    ax_sku.set_xticks(x_sku)
    ax_sku.set_xticklabels(tick_labels, fontsize=8.5)
    ax_sku.set_ylabel(ylabel)
    ax_sku.set_title(f"Per-SKU {metric_col.upper()}: Promo vs. Non-Promo", fontweight="bold")
    ax_sku.set_ylim(0, max(1.0, max_sku * 1.25))
    ax_sku.legend(frameon=True, fontsize=8.5)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_promotion_combined_comparison(
    overall_promo_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot overall Promotion vs. Non-Promotion MAE and RMSE side by side."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    models = ["Last-Value Baseline", "Moving-Average Baseline"]
    x = np.arange(len(models))
    width = 0.34

    fig, (ax_mae, ax_rmse) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, metric_col, subtitle in [
        (ax_mae, "mae", "Promotion vs. Non-Promotion MAE"),
        (ax_rmse, "rmse", "Promotion vs. Non-Promotion RMSE"),
    ]:
        max_val = 0.0
        for idx, promo_val, label, color in [
            (0, 0, "Non-Promotion (promotion=0)", "#4daf4a"),
            (1, 1, "Promotion (promotion=1)", "#984ea3"),
        ]:
            vals = np.array(
                [
                    float(
                        overall_promo_df.loc[
                            (overall_promo_df["model"] == m)
                            & (overall_promo_df["promotion"] == promo_val),
                            metric_col,
                        ].iloc[0]
                    )
                    for m in models
                ]
            )
            if np.isfinite(vals).any():
                max_val = max(max_val, float(np.nanmax(vals)))
            bars = ax.bar(
                x + (idx - 0.5) * width,
                np.nan_to_num(vals, nan=0.0),
                width,
                label=label,
                color=color,
                edgecolor="#222222",
                linewidth=0.5,
            )
            _annotate_bars(ax, bars, fmt="{:.2f}")

        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=8)
        ax.set_ylabel("Error (Demand Units)")
        ax.set_title(subtitle, fontweight="bold")
        ax.set_ylim(0, max(1.0, max_val * 1.25))
        ax.legend(frameon=True, fontsize=8.5)

    fig.suptitle(
        "Forecast Error Comparison Across Promotion and Non-Promotion Periods",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_actual_vs_predicted_per_sku(
    forecasts_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot actual vs. Last-Value and Moving-Average demand per SKU with promo markers."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    working = forecasts_df.copy()
    working["_dt"] = pd.to_datetime(working["date"], format="%Y-%m-%d")
    skus = sorted(working["sku"].unique().tolist())

    fig, axes = plt.subplots(len(skus), 1, figsize=(11, 3.2 * len(skus)), sharex=False)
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
            color=MODEL_COLORS["Last-Value Baseline"],
            marker="s",
            linestyle="--",
            linewidth=1.6,
            label="Last-Value Forecast",
        )
        ax.plot(
            grp["_dt"],
            grp["moving_average_forecast"],
            color=MODEL_COLORS["Moving-Average Baseline"],
            marker="^",
            linestyle="-.",
            linewidth=1.8,
            label="Moving-Average Forecast (k=3)",
        )
        promo_pts = grp.loc[grp["promotion"] == 1]
        if len(promo_pts) > 0:
            ax.scatter(
                promo_pts["_dt"],
                promo_pts["actual_units"],
                color="#984ea3",
                s=85,
                facecolors="none",
                linewidths=1.8,
                zorder=5,
                label="Promotion Day (promotion=1)",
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
        pad = max(1.5, (y_max - y_min) * 0.2)
        ax.set_ylim(y_min - pad * 0.35, y_max + pad * 1.35)
        ax.set_title(
            f"{sku}: Actual vs. Predicted Demand (Holdout n={len(grp)})",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_ylabel("Units")
        ax.legend(loc="upper left", ncol=4, fontsize=8, frameon=True)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    axes[-1].set_xlabel("Holdout Date (2026)")
    fig.suptitle(
        "Actual vs. Predicted Demand by SKU (Chronological Holdout)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
