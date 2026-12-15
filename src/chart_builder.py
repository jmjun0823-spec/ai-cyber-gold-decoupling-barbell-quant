from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    "slate": "#5B6B82",
    "navy": "#1E293B",
    "blue": "#1D56E8",
    "emerald": "#049A6A",
    "orange": "#EA580C",
    "red": "#D92626",
    "amber": "#F59E0B",
    "crimson": "#E11D48",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.alpha": 0.65,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def build_all_charts(
    panel: pd.DataFrame,
    perf_df: pd.DataFrame,
    friction_df: pd.DataFrame,
    stats_dict: Dict[str, Any],
    output_dir: Path,
) -> None:
    _apply_style()
    output_dir.mkdir(parents=True, exist_ok=True)

    _chart_1_macro_and_cyber_premium(panel, stats_dict, output_dir)
    _chart_2_microstructure_and_h0_rejection(panel, stats_dict, output_dir)
    _chart_3_flows_and_friction_amortization(panel, friction_df, output_dir)
    _chart_4_barbell_portfolio_backtest(perf_df, output_dir)


def _chart_1_macro_and_cyber_premium(
    panel: pd.DataFrame, stats_dict: Dict[str, Any], output_dir: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=300)

    labels_1a = [
        "Macro R²\n(Normal Regime)",
        "Macro R²\n(Cyber Tail)",
        "Cyber Premium R²\n(Cyber Tail)",
    ]
    vals_1a = [
        stats_dict["r2_macro_norm"] * 100.0,
        stats_dict["r2_macro_tail"] * 100.0,
        stats_dict["r2_cyber_tail"] * 100.0,
    ]
    bars = ax1.bar(
        labels_1a,
        vals_1a,
        width=0.52,
        color=[PALETTE["slate"], PALETTE["red"], PALETTE["blue"]],
        edgecolor="#0F172A",
        linewidth=0.9,
    )
    ax1.set_ylim(0, max(vals_1a) * 1.25)
    ax1.set_ylabel("Explanatory Power R² (%)", fontweight="bold")
    ax1.set_title("Chart 1A: Macro Equation Breakdown vs Cyber Premium (2005-2026)", fontweight="bold")
    ax1.grid(axis="y")
    for b, v in zip(bars, vals_1a):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold")

    bins = [-10, 0.0, 1.0, 1.65, 2.5, 10]
    bin_labels = ["Calm\n(Z<0)", "Mild\n(0~1)", "Elevated\n(1~1.65)", "Cyber Tail\n(1.65~2.5)", "Extreme\n(Z>2.5)"]
    tmp = panel.copy()
    tmp["z_bin"] = pd.cut(tmp["cyber_stress_z"], bins=bins, labels=bin_labels)
    grouped = tmp.groupby("z_bin", observed=False)[["pi_cyber_pct", "delta_cyber_pct"]].mean()

    x = np.arange(len(bin_labels))
    w = 0.36
    b1 = ax2.bar(
        x - w / 2,
        grouped["pi_cyber_pct"],
        width=w,
        color=PALETTE["emerald"],
        edgecolor="#0F172A",
        label="System Trust Premium Π_cyber (%)",
    )
    b2 = ax2.bar(
        x + w / 2,
        grouped["delta_cyber_pct"],
        width=w,
        color=PALETTE["crimson"],
        edgecolor="#0F172A",
        label="Paper ETF Discount Δ_cyber (%)",
    )
    ax2.axhline(0, color="#0F172A", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(bin_labels)
    ax2.set_ylabel("Price Spread / Discount (%)", fontweight="bold")
    ax2.set_title("Chart 1B: Nonlinear Π_cyber & Δ_cyber Surge Above Threshold", fontweight="bold")
    ax2.set_ylim(grouped["delta_cyber_pct"].min() * 1.35, grouped["pi_cyber_pct"].max() * 1.25)
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", frameon=True)

    for b in b1:
        h = b.get_height()
        lbl = "0.00%" if abs(h) < 0.005 else f"+{h:.2f}%"
        ax2.text(
            b.get_x() + b.get_width() / 2 - 0.02,
            h + 0.18,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
    for b in b2:
        h = b.get_height()
        lbl = "0.00%" if abs(h) < 0.005 else f"{h:+.2f}%"
        if h <= 0.05:
            ax2.text(
                b.get_x() + b.get_width() / 2 + 0.02,
                min(h, 0.0) - 0.22,
                lbl,
                ha="center",
                va="top",
                fontsize=8.3,
                fontweight="bold",
            )
        else:
            ax2.text(
                b.get_x() + b.get_width() / 2 + 0.02,
                h + 0.18,
                lbl,
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_dir / "chart_1_macro_regime_and_cyber_premium_2005_2026.png")
    plt.close(fig)


def _chart_2_microstructure_and_h0_rejection(
    panel: pd.DataFrame, stats_dict: Dict[str, Any], output_dir: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=300)

    stages = [
        "Stage 1:\nLP Spread\n(x10 bp)",
        "Stage 1:\nAP Unfilled\nGap (%/10)",
        "Stage 2:\nETF NAV\nDiscount (%)",
        "Stage 3:\nPhysical\nPremium (%)",
    ]
    norm_vals = [
        stats_dict["lp_norm"] / 10.0,
        (100.0 - stats_dict["ap_norm"]) / 10.0,
        abs(stats_dict["delta_norm"]),
        stats_dict["phys_norm"],
    ]
    tail_vals = [
        stats_dict["lp_tail"] / 10.0,
        (100.0 - stats_dict["ap_tail"]) / 10.0,
        abs(stats_dict["delta_tail"]),
        stats_dict["phys_tail"],
    ]
    x = np.arange(len(stages))
    w = 0.36
    ax1.bar(x - w / 2, norm_vals, width=w, color=PALETTE["slate"], edgecolor="#0F172A", label="Normal Regime")
    b2 = ax1.bar(x + w / 2, tail_vals, width=w, color=PALETTE["orange"], edgecolor="#0F172A", label="AI Cyber Tail Regime")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages)
    ax1.set_ylabel("Stress Magnitude (Scaled Units)", fontweight="bold")
    ax1.set_title("Chart 2A: 3-Stage Microstructure Arbitrage Collapse", fontweight="bold")
    ax1.set_ylim(0, max(tail_vals) * 1.25)
    ax1.grid(axis="y")
    ax1.legend(loc="upper right")
    for b, v in zip(b2, tail_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontweight="bold")

    labels_2b = [
        "Paper-Physical\nCorr (Normal)",
        "Paper-Physical\nCorr (Cyber Tail)",
        "Avg Tail Daily\nPaper Ret (%)",
        "Avg Tail Daily\nPhysical Ret (%)",
    ]
    tail_mask = panel["is_cyber_tail"] == 1
    vals_2b = [
        stats_dict["corr_norm"],
        stats_dict["corr_tail"],
        float(panel.loc[tail_mask, "paper_etf_ret"].mean() * 100.0),
        float(panel.loc[tail_mask, "phys_gold_ret"].mean() * 100.0),
    ]
    bars2 = ax2.bar(
        labels_2b,
        vals_2b,
        width=0.52,
        color=[PALETTE["blue"], PALETTE["red"], PALETTE["crimson"], PALETTE["emerald"]],
        edgecolor="#0F172A",
        linewidth=0.9,
    )
    ax2.axhline(0, color="#0F172A", linewidth=1.0)
    ax2.set_ylabel("Correlation (r) / Daily Return (%)", fontweight="bold")
    ax2.set_title("Chart 2B: Coupling H0 Rejection & Bifurcated Pricing", fontweight="bold")
    ax2.set_ylim(min(vals_2b) * 1.35 - 0.1, max(vals_2b) * 1.28 + 0.1)
    ax2.grid(axis="y")
    for b, v in zip(bars2, vals_2b):
        va = "bottom" if v >= 0 else "top"
        off = 0.04 if v >= 0 else -0.04
        ax2.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_dir / "chart_2_microstructure_collapse_and_h0_rejection.png")
    plt.close(fig)


def _chart_3_flows_and_friction_amortization(
    panel: pd.DataFrame, friction_df: pd.DataFrame, output_dir: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=300)

    annual = panel.copy()
    annual["year"] = annual["date"].dt.year
    yr_grp = annual.groupby("year")[["cb_repatriation_idx", "allocated_pref_ratio"]].mean()
    ax1.plot(
        yr_grp.index,
        yr_grp["cb_repatriation_idx"] * 100,
        color=PALETTE["navy"],
        linewidth=2.4,
        marker="o",
        markersize=4,
        label="Central Bank Repatriation Index",
    )
    ax1.plot(
        yr_grp.index,
        yr_grp["allocated_pref_ratio"] * 100,
        color=PALETTE["emerald"],
        linewidth=2.4,
        marker="s",
        markersize=4,
        label="Institutional Allocated Account Pref (%)",
    )
    ax1.axvline(2020, color=PALETTE["red"], linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.text(2020.2, 42, "Post-2020 Geopolitical &\nAI Cyber Acceleration", color=PALETTE["red"], fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Year", fontweight="bold")
    ax1.set_ylabel("Structural Possession Index (%)", fontweight="bold")
    ax1.set_title("Chart 3A: Global Smart Money Shift (Custody -> Possession)", fontweight="bold")
    ax1.grid(True)
    ax1.legend(loc="upper left")

    hrs = friction_df["holding_years"].to_numpy()
    phys_c = friction_df["physical_amortized_cost_pct_yr"].to_numpy()
    krx_c = friction_df["krx_spot_amortized_cost_pct_yr"].to_numpy()

    ax2.plot(hrs, phys_c, color=PALETTE["orange"], linewidth=2.6, marker="o", label="Offline Physical Gold (15% Upfront Amortized)")
    ax2.plot(hrs, krx_c, color=PALETTE["blue"], linewidth=2.6, marker="s", label="KRX Gold Spot (VAT-Exempt On-Exchange)")
    ax2.fill_between(hrs, krx_c, phys_c, color=PALETTE["orange"], alpha=0.12)
    for x_v, y_v in zip(hrs, phys_c):
        ax2.text(x_v, y_v + 0.45, f"{y_v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xlabel("Holding Horizon (Years)", fontweight="bold")
    ax2.set_ylabel("Annualized Friction / Insurance Cost (%/yr)", fontweight="bold")
    ax2.set_title("Chart 3B: 15% Physical Friction Amortization vs KRX Spot", fontweight="bold")
    ax2.set_ylim(0, max(phys_c) * 1.18)
    ax2.grid(True)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_dir / "chart_3_custody_vs_possession_and_friction_amortization.png")
    plt.close(fig)


def _chart_4_barbell_portfolio_backtest(perf_df: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=300)

    df_plot = perf_df.iloc[::-1].reset_index(drop=True)
    colors = [
        PALETTE["emerald"],
        PALETTE["blue"],
        PALETTE["navy"],
        PALETTE["amber"],
        PALETTE["red"],
        PALETTE["slate"],
    ]
    y = np.arange(len(df_plot))
    sharpes = df_plot["sharpe_ratio"].to_numpy()
    bars = ax.barh(y, sharpes, height=0.56, color=colors, edgecolor="#0F172A", linewidth=0.9)

    ax.axvline(0.0, color="#0F172A", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["strategy"], fontweight="bold", fontsize=9.5)
    ax.set_xlabel("Annualized Sharpe Ratio (Risk-Adjusted Return, 2005-2026)", fontweight="bold")
    ax.set_title("Chart 4: Gold Asset Barbell Model vs Alternative Strategies Backtest (2005-2026)", fontweight="bold")
    ax.grid(axis="x")

    x_min = min(sharpes.min() - 0.25, -0.5)
    x_max = max(sharpes.max() + 0.72, 1.0)
    ax.set_xlim(x_min, x_max)

    for bar, row in zip(bars, df_plot.itertuples()):
        label = f"Sharpe {row.sharpe_ratio:+.3f} | CAGR {row.cagr_pct:+.2f}% | MDD {row.max_drawdown_pct:.2f}%"
        x_pos = max(bar.get_width(), 0.0) + 0.025
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2, label, va="center", ha="left", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_dir / "chart_4_barbell_portfolio_backtest_2005_2026.png")
    plt.close(fig)
