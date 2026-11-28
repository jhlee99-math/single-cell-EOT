"""Small plots and tables for experiment.py outputs. Several CSVs are read as one table.

    python plot.py table    results/lupus.csv results/sciplex3.csv --metrics mmd label_mmd
    python plot.py ratios   results/4i.csv                       # MMD / W1 relative to CellOT
    python plot.py ratios   results/lupus.csv results/sciplex3.csv --metrics label_mmd label_w1
    python plot.py sparsity results/4i.csv                       # accuracy vs concentration across lambda
    python plot.py sweep    results/statefate.csv results/statefate_eps.csv --metrics fate_brier mmd
    python plot.py scatter  results/4i_sec.abcl_seed0.npz --split test   # PCA of predictions

`table` and `ratios` show WeakDual at one (eps, lambda): --eps / --lam, default the smallest.
For runs made with `experiment.py --eps-rel`, add --rel: eps then means the relative value.

    python plot.py table results/rel/*.csv --rel --eps 0.3 --metrics eff_support mmd
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KEY = ["dataset", "target", "split"]
COLORS = {"Uniform": "0.65", "WeakDual-lift": "#2a9d8f", "WeakDual-sample": "#e76f51"}
REFS = {"CellOT": dict(color="k", ls="--"), "Uniform": dict(color="0.6", ls="-"), "Identity": dict(color="0.6", ls=":")}


def seed_means(df, eps=None, lam=None, metrics=()):
    """Mean over seeds per setting and method, keeping WeakDual at one (eps, lambda) only."""
    if missing := [m for m in metrics if m not in df]:
        raise SystemExit(f"columns {missing} are not in these CSVs (label_* / fate_* need a dataset that has them)")
    eps = df["eps"].dropna().min() if eps is None else eps
    lam = df["lam"].dropna().min() if lam is None else lam
    d = df[df.eps.isna() | ((df.eps == eps) & (df.lam == lam))]
    d = d.groupby(KEY + ["method"]).mean(numeric_only=True).reset_index()
    d["setting"] = d.dataset + ": " + d.target + " (" + d.split + ")"
    return d, eps, lam


def table(df, eps=None, lam=None, metrics=("mmd", "w1"), eps_name="eps"):
    """Markdown tables, one per metric: settings in rows, methods in columns."""
    d, eps, lam = seed_means(df, eps, lam, metrics)
    out = [f"WeakDual at {eps_name}={eps:g}, lambda={lam:g}; mean over seeds"]
    for m in metrics:
        t = d.pivot(index="setting", columns="method", values=m).dropna(how="all")
        out += ["", "| " + " | ".join([m, *t.columns]) + " |", "|---" * (t.shape[1] + 1) + "|"]
        out += ["| " + " | ".join([name, *(f"{v:.4g}" for v in row)]) + " |" for name, row in zip(t.index, t.to_numpy())]
    return "\n".join(out)


def ratios(df, eps=None, lam=None, metrics=("mmd", "w1"), eps_name="eps"):
    """Bars of method / CellOT (lower is better). Pooled MMD and W1 by default; pass
    label_mmd / label_w1 for the within-label versions (datasets with cell labels only)."""
    d, eps, lam = seed_means(df, eps, lam, metrics)
    tables = {m: d.pivot(index="setting", columns="method", values=m) for m in metrics}
    tables = {m: t[[c for c in COLORS if c in t]].div(t["CellOT"], axis=0).dropna(how="all") for m, t in tables.items()}
    rows = max(len(t) for t in tables.values())
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 0.5 * rows + 1.5), sharey=True, squeeze=False)
    for ax, (m, t) in zip(axes[0], tables.items()):
        t.plot.barh(ax=ax, width=0.8, color=[COLORS[c] for c in t.columns], legend=False)
        ax.axvline(1, color="k", ls="--", lw=1)
        ax.set(xlabel=f"{m} / CellOT (lower is better)", ylabel="")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)  # outside, never over bars
    fig.suptitle(f"WeakDual vs CellOT  ({eps_name}={eps:g}, lambda={lam:g})")
    return fig


def sparsity(df):
    """How the sparse penalty trades accuracy (MMD) against plan concentration (entropy)."""
    d = df[df.method == "WeakDual-sample"]
    quad = d[d.lam == 0].set_index(KEY + ["seed", "eps"])[["mmd", "entropy", "eff_support"]]
    d = d.merge(quad, left_on=list(quad.index.names), right_index=True, suffixes=("", "_quad"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = plt.get_cmap("tab20").colors
    for i, (name, g) in enumerate(d[d.lam > 0].groupby(KEY)):
        axes[0].scatter(g.mmd / g.mmd_quad, g.entropy / g.entropy_quad, s=18, color=colors[i % 20],
                        label=" / ".join(name))
    axes[0].axvline(1, color="k", ls="--", lw=1)
    axes[0].axhline(1, color="k", ls="--", lw=1)
    axes[0].set(xlabel="MMD ratio vs quadratic", ylabel="entropy ratio vs quadratic",
                title="lower-left = sharper plan at equal accuracy")
    trend = d.groupby("lam")[["mmd", "entropy", "eff_support"]].mean()
    (trend / trend.loc[0]).plot(ax=axes[1], marker="o")
    axes[1].set(xlabel="sparse penalty lambda", ylabel="mean ratio vs lambda=0", title="aggregate trend")
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0), ncol=4,
               fontsize=7, frameon=False)  # below the panels, never over points
    return fig


def sweep(df, lam=None, metrics=("mmd", "w1"), eps_name="eps"):
    """Metric against the entropic regularisation eps for WeakDual-sample (mean and sd over seeds).
    Methods without eps are horizontal lines. One row of panels per (dataset, target, split)."""
    if missing := [m for m in metrics if m not in df]:
        raise SystemExit(f"columns {missing} are not in these CSVs")
    lam = df["lam"].dropna().min() if lam is None else lam
    settings = list(df.groupby(KEY))
    fig, axes = plt.subplots(len(settings), len(metrics), figsize=(4.5 * len(metrics), 3.2 * len(settings)),
                             squeeze=False)
    for row, (name, d) in zip(axes, settings):
        for ax, m in zip(row, metrics):
            w = d[(d.method == "WeakDual-sample") & (d.lam == lam)].groupby("eps")[m].agg(["mean", "std"])
            ax.errorbar(w.index, w["mean"], w["std"].fillna(0), marker="o", capsize=2,
                        color=COLORS["WeakDual-sample"], label=f"WeakDual-sample (lambda={lam:g})")
            shown = list(w["mean"])
            for ref, style in REFS.items():
                if (v := d[d.method == ref][m]).notna().any():
                    ax.axhline(v.mean(), label=ref, lw=1.2, **style)
                    shown.append(v.mean())
            wide = bool(shown) and min(shown) > 0 and max(shown) > 10 * min(shown)  # log axis only when needed
            ax.set(xscale="log", yscale="log" if wide else "linear", xlabel=eps_name, ylabel=m, title=" / ".join(name))
    fig.tight_layout()
    entries = {}  # label -> handle, over all panels
    for ax in axes.flat:
        entries.update(zip(*ax.get_legend_handles_labels()[::-1]))
    fig.legend(entries.values(), entries.keys(), loc="upper center", bbox_to_anchor=(0.5, 0), ncol=4, frameon=False)
    return fig


def scatter(npz, split="test", eps=None, lam=None, max_points=3000):
    """2-D PCA (fit on measured treated cells) of measured vs predicted populations.

    WeakDual panels are limited to one (eps, lam); by default the first one saved."""
    z = np.load(npz)
    true = z[f"{split}/target"]
    preds = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(split + "/") and not k.endswith("/target")}
    grid = [k.split("_", 1)[1] for k in preds if "_eps" in k]
    tag = f"eps{eps:g}_lam{lam:g}" if eps is not None and lam is not None else (grid[0] if grid else None)
    preds = {k: v for k, v in preds.items() if "_eps" not in k or k.endswith("_" + tag)}
    mu = true.mean(0)
    _, _, vt = np.linalg.svd(true - mu, full_matrices=False)
    proj = lambda a: (a[np.random.default_rng(0).permutation(len(a))[:max_points]] - mu) @ vt[:2].T  # noqa: E731
    ncol = min(len(preds), 3)
    nrow = -(-len(preds) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow), squeeze=False, sharex=True, sharey=True)
    for ax in axes.flat[len(preds):]:
        ax.axis("off")
    for ax, (name, pred) in zip(axes.flat, preds.items()):
        ax.scatter(*proj(true).T, s=3, c="0.7", label="measured treated")
        ax.scatter(*proj(pred).T, s=3, c="#e76f51", alpha=0.6, label="predicted")
        ax.set(title=name, xticks=[], yticks=[], xlabel="PC1", ylabel="PC2")
    axes[0, 0].legend(markerscale=4, fontsize=8)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["table", "ratios", "sparsity", "sweep", "scatter"])
    p.add_argument("paths", nargs="+", help="results CSVs, or one predictions .npz for scatter")
    p.add_argument("--eps", type=float)
    p.add_argument("--rel", action="store_true", help="use the relative eps of --eps-rel runs as eps")
    p.add_argument("--lam", type=float)
    p.add_argument("--split", default="test", help="scatter only")
    p.add_argument("--metrics", nargs="+", default=["mmd", "w1"], help="table, ratios, sweep: e.g. label_mmd fate_brier")
    p.add_argument("--out", help="figure path (default: next to the first input file)")
    a = p.parse_args()
    if a.kind == "scatter":
        fig = scatter(a.paths[0], a.split, a.eps, a.lam)
    else:
        df = pd.concat([pd.read_csv(f) for f in a.paths], ignore_index=True)
        name = "eps"
        if a.rel:
            if "eps_rel" not in df:
                raise SystemExit("these CSVs hold no runs made with --eps-rel")
            df, name = df[df.eps_rel.notna() | df.eps.isna()].assign(eps=lambda d: d.eps_rel), "eps / cost scale"
        if a.kind == "table":
            return print(table(df, a.eps, a.lam, a.metrics, name))
        fig = {"ratios": lambda: ratios(df, a.eps, a.lam, a.metrics, name), "sparsity": lambda: sparsity(df),
               "sweep": lambda: sweep(df, a.lam, a.metrics, name)}[a.kind]()
    out = a.out or str(Path(a.paths[0]).with_suffix("")) + f"_{a.kind}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
