"""Rebuild the README figures with `python examples/portfolio_figures.py`."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figs"
INK, MUTED = "#16253A", "#495B70"
SLATE, TEAL = "#466483", "#147C73"
PAPER, GRID = "#FFFFFF", "#E0E7EE"


def cell(ax, x, y, color, fill):
    ax.add_patch(Circle((x, y), 0.155, facecolor=fill, edgecolor=color, linewidth=1.8))
    ax.add_patch(Circle((x + 0.035, y - 0.015), 0.052, color=color, alpha=0.76))


def draw_arrow(ax, start, end, color, weight):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=15, color=color,
            linewidth=weight, shrinkA=0, shrinkB=0,
        )
    )


def conditional_transport():
    """Illustrate a deterministic transport map and a conditional law."""
    fig, ax = plt.subplots(figsize=(9.5, 3.6), facecolor=PAPER)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 9.5), ylim=(0, 3.6), aspect="equal")
    ax.axis("off")

    ax.text(0.35, 3.32, "Predicting cellular responses", color=INK, fontsize=20, weight="bold")
    ax.text(0.35, 3.02, "Schematic of control-to-treated transport", color=MUTED, fontsize=12)

    for left, title, color, background, border in (
        (0.35, "Deterministic map", SLATE, "#F2F6FA", "#D9E4EE"),
        (4.85, "CellEOT conditional law", TEAL, "#EEF8F6", "#CFE6E0"),
    ):
        ax.add_patch(
            FancyBboxPatch(
                (left, 0.24), 4.3, 2.53, boxstyle="round,pad=0.02,rounding_size=0.15",
                linewidth=1.0, edgecolor=border, facecolor=background,
            )
        )
        ax.text(left + 0.24, 2.42, title, color=color, fontsize=15, weight="bold")
        cell(ax, left + 0.83, 1.33, SLATE, "#DCEAF5")
        ax.text(left + 0.83, 0.55, "Control cell", ha="center", color=INK, fontsize=12)

    cell(ax, 3.63, 1.33, SLATE, "#DCEAF5")
    draw_arrow(ax, (1.4, 1.33), (3.38, 1.33), SLATE, 2.3)
    ax.text(3.63, 0.55, "One predicted state", ha="center", color=INK, fontsize=12)
    for y, shade, weight in (
        (1.89, "#72A99C", 1.55),
        (1.33, TEAL, 2.95),
        (0.87, "#418F81", 2.05),
    ):
        cell(ax, 8.03, y, shade, "#D5EFE6")
        draw_arrow(ax, (5.9, 1.33), (7.78, y), shade, weight)
    ax.text(8.03, 0.55, "Possible treated states", ha="center", color=INK, fontsize=12)

    fig.savefig(FIGURES / "conditional_transport.png", dpi=160)
    plt.close(fig)


def statefate_scores(filename, method, relative_eps=None):
    """Read one StateFate held-out score per seed for a specific method."""
    scores = {}
    with (ROOT / filename).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["target"] != "developed" or row["split"] != "ood" or row["method"] != method:
                continue
            if relative_eps is not None and (
                float(row["eps_rel"]) != relative_eps or float(row["lam"]) != 0.0
            ):
                continue
            seed = int(row["seed"])
            if seed in scores:
                raise ValueError(f"Duplicate {method} score for seed {seed}")
            scores[seed] = float(row["fate_brier"])
    return scores


def statefate_brier():
    """Plot mean held-out clonal fate scores for the same three seeds."""
    scores = (
        statefate_scores("results/statefate.csv", "CellOT"),
        statefate_scores("results/statefate.csv", "Uniform"),
        statefate_scores("results/rel/statefate.csv", "WeakDual-sample", relative_eps=1.0),
    )
    if any(set(method_scores) != {0, 1, 2} for method_scores in scores):
        raise ValueError("Expected StateFate scores for seeds 0, 1, and 2 in each series")

    averages = [mean(method_scores.values()) for method_scores in scores]
    fig, ax = plt.subplots(figsize=(9.5, 3.55), facecolor=PAPER)
    fig.subplots_adjust(left=0.26, right=0.94, top=0.71, bottom=0.25)
    fig.text(0.04, 0.887, "Clonal fate on held-out progenitors", fontsize=20, color=INK, weight="bold")
    fig.text(0.04, 0.792, "StateFate · Multiclass Brier score · Lower is better",
             fontsize=12, color=MUTED)
    ax.barh([0, 1, 2], averages, height=0.51, color=["#7690AE", "#A4B4C5", TEAL], zorder=3)
    ax.set_yticks([0, 1, 2], ["CellOT", "Random sampling", "CellEOT"])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1.00"])
    ax.set(xlim=(0, 1.06), ylim=(2.65, -0.65))
    ax.tick_params(axis="y", colors=INK, labelsize=12, length=0, pad=10)
    ax.tick_params(axis="x", colors=MUTED, labelsize=10, length=0, pad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for y, value in enumerate(averages):
        ax.text(value + 0.018, y, f"{value:.2f}", va="center", color=INK,
                fontsize=13, weight="bold", zorder=4)
    fig.text(
        0.04, 0.065, "Three-seed means · Relative ε = 1 for CellEOT from an evaluation-set sweep",
        color=MUTED, fontsize=10,
    )
    fig.savefig(FIGURES / "statefate_brier.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    conditional_transport()
    statefate_brier()
