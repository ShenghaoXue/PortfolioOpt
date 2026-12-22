"""Optional, non-interactive report graphics. No graphical backend required."""

from pathlib import Path
from textwrap import fill

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .experiment import BASELINE

_PALETTE = ("#126b78", "#cc642e", "#6655a3", "#3179b9", "#a73457", "#659132", "#b18b19", "#475566")
_INK = "#152c41"


def _axes(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9, colors="#415364", pad=7)
    ax.grid(axis="y", color="#dce3e6", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.margins(x=0)
    loc = AutoDateLocator(minticks=3, maxticks=8)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(ConciseDateFormatter(loc))


def _save(fig, path: Path, disclosure: str):
    fig.text(
        0.075,
        0.025 * 5.6 / fig.get_figheight(),
        fill(disclosure, width=145),
        ha="left",
        va="bottom",
        fontsize=8,
        color="#465e70",
        linespacing=1.35,
    )
    fig.savefig(path, dpi=150, facecolor="white")
    fig.clear()


def _title(fig, title, caption):
    h = fig.get_figheight()
    fig.text(0.075, 1 - 0.28 / h, title, color=_INK, fontsize=17, weight="bold", va="top")
    fig.text(0.075, 1 - 0.65 / h, caption, color="#455d6c", fontsize=10, va="top")


def _targets(result, classes):
    weights = result.target_weights
    if weights.empty:
        cash = result.cash.set_index("date").weight
        return cash.to_frame("Cash")
    table = weights.pivot(index="execution_date", columns="asset", values="weight").fillna(0.0)
    if table.shape[1] > 9 and classes:
        table = table.rename(columns=classes).T.groupby(level=0, sort=False).sum().T
    if table.shape[1] > 9:
        largest = table.mean().nlargest(8).index
        table = table[largest].assign(Other=table.drop(columns=largest).sum(axis=1))
    cash = weights.groupby("execution_date").cash_weight.first()
    if cash.max() > 1e-10:
        table["Cash"] = cash
    return table


def render(directory, index, paths, results, config, disclosure):
    period = f"{index[0]:%d %b %Y} to {index[-1]:%d %b %Y}   ·   {len(index):,} sessions"
    for i, (key, title, label) in enumerate(
        (
            ("nav", "Net wealth", "Opening wealth of 1"),
            ("drawdown", "Drawdown from peak wealth", "Includes opening wealth"),
        )
    ):
        fig = Figure(figsize=(11.5, 5.9))
        FigureCanvasAgg(fig)
        _title(fig, title, period + "   ·   " + label)
        ax = fig.add_axes([0.085, 0.24, 0.89, 0.50])
        _axes(ax)
        if i:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.axhline(1 - i, linewidth=1, color="#9dacb5")
        for j, (name, arrays) in enumerate(paths.items()):
            base = name == BASELINE
            ax.plot(
                index,
                arrays[i],
                label="Equal-weight benchmark" if base else name,
                color="#536371" if base else _PALETTE[j % len(_PALETTE)],
                linestyle="--" if base else "-",
                linewidth=1.9,
                marker="o" if len(index) == 1 else None,
            )
        ax.legend(
            frameon=False,
            ncols=min(len(paths), 4),
            fontsize=9,
            loc="lower left",
            bbox_to_anchor=(0, 1.01),
            borderaxespad=0,
        )
        _save(fig, directory / f"{key}.png", disclosure)

    count = len(paths)
    height = 1.82 + count * 2.48
    fig = Figure(figsize=(11.5, height))
    FigureCanvasAgg(fig)
    _title(
        fig, "Target allocation", period + "   ·   Shares of total wealth at each execution close"
    )
    for j, name in enumerate(paths):
        ax = fig.add_axes([0.085, 1 - (1.5 + j * 2.48 + 1.42) / height, 0.89, 1.42 / height])
        _axes(ax)
        table = _targets(results[name], config["asset_classes"])
        view = table.reindex(table.index.union(index)).sort_index().ffill().loc[index]
        if len(view) == 1:
            view = pd.concat([view, view.set_axis(view.index + pd.Timedelta(days=1))])
        colors = [
            "#b4c6ca" if k == "Cash" else _PALETTE[i % len(_PALETTE)]
            for i, k in enumerate(view.columns)
        ]
        ax.stackplot(view.index, view.to_numpy().T, labels=view.columns, colors=colors, step="post")
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0, 1.01, 0.25))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(
            "Equal-weight benchmark" if name == BASELINE else name,
            loc="left",
            fontsize=11,
            color=_INK,
            weight="bold",
            pad=9,
        )
        ax.legend(
            frameon=False,
            ncols=min(6, len(view.columns)),
            fontsize=8,
            loc="lower right",
            bbox_to_anchor=(1, 1.02),
            borderaxespad=0,
        )
    _save(fig, directory / "allocation.png", disclosure)
