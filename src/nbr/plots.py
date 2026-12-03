"""Report figures (matplotlib). Each model keeps the same color in every figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# fixed categorical order (validated palette); color follows the model, never its rank
MODEL_COLORS = {
    "global_pop": "#257de0", "personal_freq": "#f47230", "assoc_rules": "#00b894",
    "item_jaccard": "#f2a600", "item_cosine": "#ee7fac", "svd": "#008a17", "markov": "#6a4ce2",
}
EXTRA_COLORS = ["#ec4647", "#191919", "#666666"]   # hybrids / other methods
TEXT, GRID = "#191919", "#e5e5e5"


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=TEXT, labelsize=9)


def color_for(model: str, i: int) -> str:
    return MODEL_COLORS.get(model, EXTRA_COLORS[i % len(EXTRA_COLORS)])


def grouped_bars(summary: pd.DataFrame, metrics: list[str], titles: list[str], datasets: list[str],
                 out: Path, models: list[str] | None = None, suptitle: str | None = None):
    """One panel per metric; x = dataset, one bar per model."""
    models = models or list(dict.fromkeys(summary["model"]))
    extra = [m for m in models if m not in MODEL_COLORS]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6), sharey=False)
    axes = np.atleast_1d(axes)
    width = 0.8 / len(models)
    x = np.arange(len(datasets))
    for ax, metric, title in zip(axes, metrics, titles):
        for j, m in enumerate(models):
            vals = [summary.loc[(summary.dataset == d) & (summary.model == m), metric].mean()
                    for d in datasets]
            ax.bar(x - 0.4 + width * (j + 0.5), vals, width * 0.9, label=m,
                   color=color_for(m, extra.index(m) if m in extra else 0))
        ax.set_xticks(x, datasets)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        _style(ax)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=min(len(models), 8), frameon=False, fontsize=8)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def line_plot(x, ys: dict, xlabel: str, ylabel: str, title: str, out: Path):
    """Several series over one numeric x (e.g. hybrid balance alpha)."""
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for j, (name, y) in enumerate(ys.items()):
        color = MODEL_COLORS.get(name, list(MODEL_COLORS.values())[j % len(MODEL_COLORS)])
        ax.plot(x, y, linewidth=2, marker="o", markersize=8, label=name, color=color)
    ax.set_xlabel(xlabel, color=TEXT, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    _style(ax)
    if len(ys) > 1:
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out
