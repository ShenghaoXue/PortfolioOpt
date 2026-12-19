"""Render a comparison of aggregate metrics, without redistributing input returns."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from examples.industry_data import ROOT


def render(summary: pd.DataFrame, path: Path) -> None:
    """Compare annual growth, realized risk, drawdown and concentration by portfolio."""
    columns = [
        ("cagr", "Net CAGR", 0.15, "#097564"),
        ("annual_volatility", "Volatility", 0.30, "#2B6198"),
        ("max_drawdown", "Drawdown", 0.60, "#B85336"),
        ("mean_largest_weight", "Top weight", 1.00, "#685792"),
    ]
    ink, muted = "#172B41", "#576B80"
    table = summary.sort_values("annual_volatility")
    n = len(table)
    with mpl.rc_context({"font.family": "DejaVu Sans", "text.color": ink}):
        fig = Figure(figsize=(13.8, 9.4), facecolor="white")
        fig.text(
            0.04,
            0.952,
            "PORTFOLIOOPT     /     WALK-FORWARD STUDY",
            fontsize=10,
            weight="bold",
            color="#097564",
        )
        fig.text(
            0.96, 0.952, "JAN 2005 TO DEC 2025", fontsize=10, ha="right", weight="bold", color=muted
        )
        fig.text(
            0.04, 0.891, f"Risk and concentration across {n} portfolios", fontsize=24, weight="bold"
        )
        fig.text(
            0.04,
            0.85,
            "10 US industries   •   60-month estimation window   •   84 quarterly rebalances   •   2.5 bp per dollar traded",
            fontsize=12,
            color=muted,
        )
        rect = [0.04, 0.124, 0.92, 0.645]
        base = fig.add_axes(rect)
        base.set(xlim=(0, 1), ylim=(n - 0.5, -0.5))
        base.set_axis_off()
        for row, name in enumerate(table.index):
            if row % 2 == 0:
                base.axhspan(row - 0.5, row + 0.5, color="#F3F7FA", lw=0)
            base.text(0.009, row, name, va="center", fontsize=11.3)
        fig.text(0.048, 0.79, "Strategy", fontsize=11.5, weight="bold")
        for k, (key, name, limit, color) in enumerate(columns):
            left = 0.268 + k * 0.174
            track = fig.add_axes([left, rect[1], 0.110, rect[3]])
            track.set_axis_off()
            track.set_ylim(n - 0.5, -0.5)
            values = table[key].to_numpy()
            width = np.abs(values)
            ceiling = max(limit, float(width.max()))
            track.set_xlim(0, ceiling)
            track.barh(np.arange(n), np.full(n, ceiling), height=0.21, color="#DAE4EC")
            track.barh(np.arange(n), width, height=0.21, color=color)
            fig.text(left, 0.79, name, fontsize=11.5, weight="bold", color=color)
            for row, v in enumerate(values):
                track.text(1.51 * ceiling, row, f"{v:.1%}", ha="right", va="center", fontsize=10.8)
        fig.text(
            0.048,
            0.082,
            "Volatility is annualized. Drawdown is the worst decline from a monthly peak. Top weight averages each rebalance's largest allocation.",
            fontsize=10.2,
            color=muted,
        )
        fig.text(
            0.048,
            0.048,
            "Each column has its own scale. Calculations use the Kenneth R. French Data Library's value-weighted industry returns.",
            fontsize=10.2,
            color=muted,
        )
        fig.savefig(path, dpi=155, facecolor="white")


if __name__ == "__main__":
    directory = ROOT / "results"
    render(pd.read_csv(directory / "summary.csv", index_col=0), directory / "comparison.png")
