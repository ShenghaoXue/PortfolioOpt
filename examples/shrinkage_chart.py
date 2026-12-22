"""Plot paired simulation errors from python -m examples.shrinkage."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[1]

LABELS = {
    "sample": "Sample covariance",
    "diagonal": "Fixed diagonal (5%)",
    "oas": "OAS",
    "oas_extended": "Extended OAS",
    "lw_unknown_mean": "LW unknown mean",
    "lw_diagonal": "LW diagonal",
    "lw_constant_correlation": "LW constant correlation",
    "lw_constant_covariance": "LW constant covariance",
    "lw_single_factor": "LW single factor",
    "qis": "QIS",
}


def render(results: pd.DataFrame, path: Path) -> None:
    """Use a common scale to compare matched error differences across distributions."""
    ink, muted = "#172B41", "#52677B"
    highlights = {"lw_constant_correlation": "#097564", "qis": "#265EA6"}
    fig = Figure(figsize=(13, 7.1), facecolor="white")
    fig.text(
        0.04, 0.94, "PORTFOLIOOPT    /    COVARIANCE SHRINKAGE", color="#097564", weight="bold"
    )
    fig.text(
        0.96, 0.94, "48 ASSETS    /    36 OBSERVATIONS", ha="right", color=muted, weight="bold"
    )
    fig.text(
        0.04, 0.86, "Covariance error relative to Ledoit-Wolf", color=ink, weight="bold", size=23
    )
    fig.text(
        0.04,
        0.805,
        "Points left of zero have lower average error than the default. Each panel uses the same scale.",
        color=muted,
        size=12,
    )
    panels = ["Gaussian", "Rotated Gaussian", "Student-t"]
    for i, name in enumerate(panels):
        data = results[(results.observations == 36) & (results.distribution == name)]
        data = data.set_index("method").loc[list(LABELS)]
        ax = fig.add_axes([0.232 + 0.25 * i, 0.205, 0.225, 0.485])
        ax.set_title(name, pad=15, color=ink, size=13, weight="bold")
        ax.set(xlim=(-0.18, 0.28), ylim=(len(data) - 0.5, -0.5))
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.set_xticks([-0.1, 0, 0.1, 0.2], ["-0.10", "0", "+0.10", "+0.20"])
        ax.tick_params(axis="x", length=0, pad=7, colors=muted)
        ax.grid(axis="x", color="#DCE5EC", linewidth=0.7)
        ax.axvline(0, color=ink, linewidth=1.1)
        label_position = blended_transform_factory(fig.transFigure, ax.transData)
        for row, (method, record) in enumerate(data.iterrows()):
            color = highlights.get(method, muted)
            if row % 2 == 0:
                ax.axhspan(row - 0.5, row + 0.5, color="#F3F7FA", lw=0, zorder=0)
            if i == 0:
                ax.text(
                    0.04,
                    row,
                    LABELS[method],
                    transform=label_position,
                    va="center",
                    color=color,
                    size=11,
                    weight="bold" if method in highlights else "normal",
                )
            ax.errorbar(
                record.difference_vs_lw,
                row,
                xerr=1.96 * record.paired_mcse,
                fmt="o",
                color=color,
                markersize=7 if method in highlights else 5,
                capsize=3,
                linewidth=1.6,
            )
    fig.text(
        0.04,
        0.086,
        "Error is squared Frobenius distance divided by the squared norm of the true covariance.",
        color=ink,
        size=10.5,
    )
    fig.text(
        0.04,
        0.046,
        "Whiskers show ±1.96 paired Monte Carlo standard errors across 200 trials. Short intervals can fall inside the points.",
        color=muted,
        size=10.5,
    )
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    directory = ROOT / "results"
    render(pd.read_csv(directory / "shrinkage_simulation.csv"), directory / "shrinkage.png")
