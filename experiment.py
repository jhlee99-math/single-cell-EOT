"""CellOT vs finite-support WeakDual EOT (+ atom-to-kernel lift) on any dataset spec.

    python experiment.py --dataset 4i --eps 0.05 0.1 --lam 0 0.1 0.3 --lift
    python experiment.py --dataset statefate --eps-rel 0.3 1 --lam 0     # eps in units of the cost scale
    python experiment.py --dataset lupus --lam 0.3 --cost group --seeds 0
    python experiment.py --dataset toy --iters 500          # no data needed

Methods (one CSV row per method x eval split):
  CellOT           deterministic map x -> grad g(x), ICNN dual potentials (Bunne et al.)
  WeakDual-mean    E[Y|x] = sum_j pi(y_j|x) y_j
  WeakDual-sample  Y ~ pi(.|x),  pi(y_j|x) ∝ exp((f(y_j) - c(x,y_j)) / eps)
  WeakDual-lift    Y = y_J + h * noise, J ~ pi(.|x); h calibrated on held-out train atoms
  Identity         prediction = the control cell itself (no-effect reference)
  Observed         half of the measured treated cells vs the other half (noise floor;
                   CellOT's "random" baseline)
  Uniform          training treated cells drawn at random, ignoring the control cell

Metrics:
  pooled           mmd, w1, mean_r2, mean_l2, std_l2, corr_l2: predicted vs measured population.
                   Uniform is near-optimal here, so these cannot show that cells go to the
                   right place.
  within label     label_mmd, label_w1: the same within each cell type (datasets with labels)
  clonal fate      fate_brier: predicted vs observed fates of each clone (lineage-traced data)
  plan             entropy, eff_support, disp_eff_support of pi(.|x), and cost_scale (WeakDual only)
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import datasets

GAMMAS = (2.0, 1.0, 0.5, 0.1, 0.01, 0.005)  # CellOT multi-scale RBF MMD
LIFT_GRID = {"tangent": [0.05, 0.1, 0.25, 0.5, 1.0], "isotropic": [0.003, 0.01, 0.03, 0.1, 0.3]}
FALLBACK = dict(batch_size=256, max_support=2048)  # used when a dataset spec sets no default


# ============================================================================ costs


def cost(x, y, lam=0.0, groups=None, delta=1e-3):
    """c(x,y) = 1/2||x-y||^2 + lam * sparse(x-y);  sparse = smoothed L1, or group L2 if groups."""
    if not lam:
        return 0.5 * torch.cdist(x, y).pow(2)
    d = x[:, None, :] - y[None, :, :]
    c = 0.5 * d.pow(2).sum(-1)
    if groups is None:
        return c + lam * (d.pow(2) + delta**2).sqrt().sum(-1)
    return c + lam * sum((d[..., groups == g].pow(2).sum(-1) + 1e-12).sqrt() for g in groups.unique())


@torch.no_grad()
def cost_scale(X, Y, lam=0.0, groups=None, k=10, n=1024, bs=128):
    """Unit for eps: the median, over training control cells, of the cost gap between the nearest
    and the k-th nearest atom. pi(.|x) only sees cost differences between atoms divided by eps,
    so the same eps in these units gives a similar plan sharpness on every dataset and cost:
    before the potential is learned, 0.3 spreads a cell over about 5 atoms and 1 over 40-160."""
    X = X[torch.linspace(0, len(X) - 1, min(n, len(X)), device=X.device).long()]  # fixed subsample, no random draw
    k = min(k, len(Y))
    near = torch.cat([cost(X[i : i + bs], Y, lam, groups).topk(k, largest=False).values for i in range(0, len(X), bs)])
    return float((near[:, -1] - near[:, 0]).median())


# ============================================================================ WeakDual


class WeakDual(nn.Module):
    """Finite-support weak-dual EOT: learns a target potential f over the treated atlas."""

    def __init__(self, dim, eps, lam=0.0, groups=None, potential="mlp", hidden=64, layers=2):
        super().__init__()
        self.eps, self.lam, self.groups = eps, lam, groups
        if potential == "mlp":
            mods, d = [], dim
            for _ in range(layers):
                mods += [nn.Linear(d, hidden), nn.ReLU()]
                d = hidden
            self.f = nn.Sequential(*mods, nn.Linear(d, 1))
        elif potential == "linear":
            self.f = nn.Linear(dim, 1)
        else:  # "zero": pi is the pure cost softmax
            self.f = lambda y: torch.zeros(len(y), 1, device=y.device)

    def logits(self, x, Y, fY=None):
        fY = self.f(Y).T if fY is None else fY
        return (fY - cost(x, Y, self.lam, self.groups)) / self.eps

    def loss(self, x, Y):
        """-J(f) = -( E_nu f  -  eps * E_mu log sum_j exp((f(y_j) - c(x,y_j)) / eps) )."""
        fY = self.f(Y).T
        return -(fY.mean() - self.eps * torch.logsumexp(self.logits(x, Y, fY), 1).mean())

    @torch.no_grad()
    def probs(self, X, Y, bs=256):
        return torch.cat([torch.softmax(self.logits(X[i : i + bs], Y), 1) for i in range(0, len(X), bs)])


def train_weakdual(X, Y, cfg, eps, lam, groups=None):
    model = WeakDual(X.shape[1], eps, lam, groups, cfg.potential, cfg.hidden, cfg.layers).to(X.device)
    params = list(model.parameters())
    if not params:
        return model
    opt = torch.optim.Adam(params, lr=cfg.lr)
    for _ in range(cfg.iters):
        xb = X[torch.randint(len(X), (cfg.batch_size,), device=X.device)]
        opt.zero_grad()
        model.loss(xb, Y).backward()
        nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
    return model


# ============================================================================ CellOT baseline


class ICNN(nn.Module):
    """Input-convex network (CellOT architecture)."""

    def __init__(self, dim, hidden=(64, 64, 64, 64)):
        super().__init__()
        units = list(hidden) + [1]
        self.W = nn.ModuleList(nn.Linear(i, o, bias=False) for i, o in zip(units[:-1], units[1:]))
        self.A = nn.ModuleList(nn.Linear(dim, o) for o in units)
        for layer in [*self.W, *self.A]:
            nn.init.uniform_(layer.weight, 0.0, 0.1)
        for layer in self.A:
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        z = F.leaky_relu(self.A[0](x), 0.2) ** 2
        for W, A in zip(self.W[:-1], self.A[1:-1]):
            z = F.leaky_relu(W(z) + A(x), 0.2)
        return self.W[-1](z) + self.A[-1](x)

    def transport(self, x):
        x = x.detach().requires_grad_(True)
        return torch.autograd.grad(self(x).sum(), x, create_graph=True)[0]


def train_cellot(X, Y, cfg, inner=10):
    f, g = ICNN(X.shape[1]).to(X.device), ICNN(X.shape[1]).to(X.device)
    opt_f = torch.optim.Adam(f.parameters(), lr=cfg.lr, betas=(0.5, 0.9))
    opt_g = torch.optim.Adam(g.parameters(), lr=cfg.lr, betas=(0.5, 0.9))
    bs = min(cfg.batch_size, len(X), len(Y))
    batch = lambda Z: Z[torch.randint(len(Z), (bs,), device=Z.device)]  # noqa: E731
    for _ in range(cfg.iters):
        y = batch(Y)
        for _ in range(inner):
            x = batch(X)
            tx = g.transport(x)
            loss_g = (f(tx) - (x * tx).sum(-1, keepdim=True)).mean()
            loss_g = loss_g + sum(F.relu(-W.weight).norm() for W in g.W)
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()
        tx = g.transport(batch(X)).detach()
        loss_f = (f(y) - f(tx)).mean()
        opt_f.zero_grad()
        loss_f.backward()
        opt_f.step()
        for W in f.W:
            W.weight.data.clamp_(min=0)
    return g


def predict_cellot(g, X, bs=512):
    return torch.cat([g.transport(X[i : i + bs]).detach() for i in range(0, len(X), bs)])


# ============================================================================ atom-to-kernel lift


def sample_atoms(P, n):
    return torch.multinomial(P, n, replacement=True)  # (N, n) atom indices


class QuantileLogit:
    """Bijection to an unbounded space so lifted samples of count data stay in range."""

    def __init__(self, Y, q=0.001):
        lo, hi = torch.quantile(Y, q, 0), torch.quantile(Y, 1 - q, 0)
        mid, w = (lo + hi) / 2, (hi - lo).clamp_min(1e-3)
        self.lo = (mid - w / 2).clamp_min(0)
        self.w = mid + w / 2 - self.lo

    def fwd(self, y):
        return torch.logit(((y - self.lo) / self.w).clamp(1e-4, 1 - 1e-4))

    def inv(self, z):
        return self.lo + torch.sigmoid(z) * self.w


class NoTransform:
    fwd = inv = staticmethod(lambda y: y)


def tangent_factors(Z, k=20):
    """Local PCA of the k nearest atoms of each atom, truncated at the participation-ratio
    dimension: returns L (M, k, D) with lifted sample z_j + h * xi @ L_j, xi ~ N(0, I_k)."""
    k = min(k, len(Z) - 1)
    nbr = torch.cdist(Z, Z).topk(k + 1, largest=False).indices[:, 1:]
    _, s, vt = torch.linalg.svd(Z[nbr] - Z[:, None], full_matrices=False)
    eig = s**2 / max(k - 1, 1)
    r = (eig.sum(1) ** 2 / (eig.pow(2).sum(1) + 1e-12)).round().clamp(min=1)
    keep = torch.arange(eig.shape[1], device=Z.device)[None] < r[:, None]
    return vt * (eig.sqrt() * keep)[..., None]


class KernelLift:
    """pi_h(dy|x) = sum_j pi(y_j|x) K_h(dy|y_j): keep the WeakDual atom weights, add local noise."""

    def __init__(self, Y, kind="tangent", nonnegative=False):
        self.tf = QuantileLogit(Y) if nonnegative else NoTransform()
        self.Z = self.tf.fwd(Y)
        self.L = tangent_factors(self.Z) if kind == "tangent" else None

    def sample(self, idx, h):
        if self.L is None:  # isotropic
            noise = torch.randn(*idx.shape, self.Z.shape[1], device=idx.device)
        else:
            xi = torch.randn(*idx.shape, self.L.shape[1], device=idx.device)
            noise = torch.einsum("nsk,nskd->nsd", xi, self.L[idx])
        return self.tf.inv(self.Z[idx] + h * noise)


def calibrate_lift(model, X, Y, kind, grid, n_samples, nonnegative, max_source=512):
    """Non-oracle bandwidth choice on train data only: lift from 80% of the support atoms,
    score against the held-out 20%. Keep h whose conditional-variance ratio to the finite
    plan is in [0.5, 2] and whose MMD to the held-out atoms is lowest."""
    perm = torch.randperm(len(Y), device=Y.device)
    fit, val = Y[perm[len(Y) // 5 :]], Y[perm[: len(Y) // 5]]
    X = X[torch.randperm(len(X), device=X.device)[:max_source]]
    P = model.probs(X, fit)
    teacher_var = (P @ fit.pow(2) - (P @ fit).pow(2)).clamp_min(0).mean()
    idx, kl = sample_atoms(P, n_samples), KernelLift(fit, kind, nonnegative)
    scores = []
    for h in grid:
        S = kl.sample(idx, h)
        ratio = float(S.var(1).mean() / teacher_var.clamp_min(1e-12))
        scores.append((not 0.5 <= ratio <= 2.0, mmd(S.flatten(0, 1), val), h))
    return min(scores)[2]


# ============================================================================ metrics


@torch.no_grad()
def mmd(a, b, gammas=GAMMAS, bs=4096):
    """Biased multi-scale RBF MMD^2 (same estimator as CellOT), computed in chunks."""

    def kmean(u, v):
        tot = torch.zeros(len(gammas), dtype=torch.float64, device=u.device)
        for i in range(0, len(u), bs):
            d2 = torch.cdist(u[i : i + bs], v).pow(2)
            tot += torch.stack([torch.exp(-g * d2).sum() for g in gammas]).double()
        return tot / (len(u) * len(v))

    return float((kmean(a, a) + kmean(b, b) - 2 * kmean(a, b)).mean())


def marginal_w1(a, b, nq=1000):
    """Mean over features of the 1-D Wasserstein-1 distance (quantile approximation)."""
    q = (np.arange(nq) + 0.5) / nq
    a, b = a.cpu().numpy(), b.cpu().numpy()
    return float(np.abs(np.quantile(a, q, 0) - np.quantile(b, q, 0)).mean())


def metrics(pred, true):
    """Population metrics. mean/std/corr follow CellOT's evaluate.py (l2-means, l2-stds,
    l2-pairwise_feat_corrs); mmd + marginal W1 are the headline numbers in the slides."""
    pm, tm = pred.mean(0), true.mean(0)
    r2 = torch.corrcoef(torch.stack([pm, tm]))[0, 1] ** 2
    corr = lambda a: torch.nan_to_num(torch.corrcoef(a.T)).triu(1)  # noqa: E731
    return dict(
        mmd=mmd(pred, true),
        w1=marginal_w1(pred, true),
        mean_r2=float(r2),
        mean_l2=float((pm - tm).norm()),
        std_l2=float((pred.std(0) - true.std(0)).norm()),
        corr_l2=float((corr(pred) - corr(true)).norm()),
    )


def label_metrics(pred, pred_labels, true, true_labels, min_cells=10):
    """MMD / marginal W1 within each label (cell type, cell line), averaged with weights
    proportional to the measured cells. Pooled metrics only compare populations; these are
    good only if each control cell is sent to the response of its own label."""
    total, weight = np.zeros(2), 0
    for lab in np.unique(true_labels):
        a = pred[torch.as_tensor(pred_labels == lab, device=pred.device)]
        b = true[torch.as_tensor(true_labels == lab, device=true.device)]
        if min(len(a), len(b)) >= min_cells:
            total += len(b) * np.array([mmd(a, b), marginal_w1(a, b)])
            weight += len(b)
    return dict(label_mmd=total[0] / weight, label_w1=total[1] / weight) if weight else {}


def fate_metrics(pred, atlas, atlas_types, observed, bs=1024):
    """Lineage-traced data: does pi(.|x) put a control cell on the fates of its own clone?
    Each predicted cell takes the cell type of its nearest training treated cell. The score is
    the squared distance between the type distribution predicted for a control cell and the
    type fractions of its clonal descendants (multi-class Brier score; 0 = perfect)."""
    classes, ids = np.unique(atlas_types, return_inverse=True)
    near = torch.cat([torch.cdist(pred[i : i + bs], atlas).argmin(1) for i in range(0, len(pred), bs)])
    types = F.one_hot(torch.as_tensor(ids, device=pred.device)[near], len(classes)).double()
    n = len(pred) // len(observed)  # predictions per control cell
    p = types.view(len(observed), n, -1).mean(1).cpu().numpy()
    known = ~np.isnan(observed).any(1)
    p, q = p[known], observed[known]
    sq = (p**2).sum(1)
    if n > 1:  # unbiased ||pi||^2 from n samples, so sampled predictions are not penalised for noise
        sq = (n * sq - 1) / (n - 1)
    return dict(fate_brier=float((sq + (q**2).sum(1) - 2 * (p * q).sum(1)).mean()), fate_cells=int(known.sum()))


def score(pred, true, labels=None, fates=None):
    """All metrics of one prediction set. labels = (label per predicted cell, label per measured
    cell); fates = (treated atlas, its cell types, observed clonal fates per source cell)."""
    out = metrics(pred, true)
    if labels is not None:
        out.update(label_metrics(pred, labels[0], true, labels[1]))
    if fates is not None:
        out.update(fate_metrics(pred, *fates))
    return out


def plan_diagnostics(P, X, Y):
    """Conditional entropy / effective support of pi(.|x) and sparsity of the mean displacement."""
    delta = P @ Y - X
    return dict(
        entropy=float(-(P * P.clamp_min(1e-12).log()).sum(1).mean()),
        eff_support=float((1 / P.pow(2).sum(1)).mean()),
        disp_eff_support=float((delta.abs().sum(1) ** 2 / delta.pow(2).sum(1).clamp_min(1e-12)).mean()),
    )


# ============================================================================ runner


def subsample(Z, n):
    return Z if not n or len(Z) <= n else Z[torch.randperm(len(Z), device=Z.device)[:n]]


def run_one(task, seed, cfg, device):
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    torch.manual_seed(seed)
    X, Y_all = t(task.source_train), t(task.target_train)
    Y = subsample(Y_all, cfg.max_support)  # finite WeakDual support = train treated cells only
    if cfg.cost == "group" and task.groups is None:
        raise ValueError(f"dataset {task.dataset} defines no feature groups for --cost group")
    groups = torch.as_tensor(task.groups, device=device) if cfg.cost == "group" else None
    evals = {s: (t(a), t(b)) for s, (a, b) in task.evals.items() if len(a) and len(b)}
    base = dict(dataset=task.dataset, target=task.target, seed=seed, support_n=len(Y))
    rows, preds = [], {f"{s}/target": b for s, (_, b) in evals.items()}

    def record(method, split, pred, scores=None, **extra):
        """pred: n rows per source cell of the split, in source order (labels and fates rely on it)."""
        if scores is None:
            labels, fates = task.eval_labels.get(split), task.eval_fates.get(split)
            if labels is not None:
                labels = (np.repeat(labels[0], len(pred) // len(labels[0])), labels[1])
            if fates is not None:
                fates = (Y_all, task.target_types, fates)
            scores = score(pred, evals[split][1], labels, fates)
        rows.append({**base, "split": split, "method": method, **extra, **scores})
        if cfg.save_preds:
            tag = "".join(f"_{k}{v:g}" for k, v in extra.items() if k in ("eps", "lam"))
            preds[f"{split}/{method}{tag}"] = pred

    own_rng = torch.Generator().manual_seed(seed)  # keeps Uniform out of the training random stream
    for s, (xs, ys) in evals.items():
        if "identity" in cfg.methods:
            record("Identity", s, xs)
        if "observed" in cfg.methods:
            perm = torch.randperm(len(ys), device=ys.device)
            a, b = perm[: len(ys) // 2], perm[len(ys) // 2 :]
            labels = task.eval_labels.get(s)
            if labels is not None:
                labels = (labels[1][a.cpu()], labels[1][b.cpu()])
            record("Observed", s, ys[a], score(ys[a], ys[b], labels))
        if "uniform" in cfg.methods:
            draw = torch.randint(len(Y), (len(xs) * cfg.n_samples,), generator=own_rng)
            record("Uniform", s, Y[draw.to(device)])

    if "cellot" in cfg.methods:
        t0 = time.time()
        g = train_cellot(X, Y_all, cfg)
        for s, (xs, _) in evals.items():
            record("CellOT", s, predict_cellot(g, xs), train_sec=time.time() - t0)

    if "weakdual" in cfg.methods:
        for eps, lam in itertools.product(cfg.eps_rel or cfg.eps, cfg.lam):
            scale = cost_scale(X, Y, lam, groups if lam else None)
            hp = dict(eps=eps, lam=lam, cost=cfg.cost if lam else "quad", cost_scale=scale)
            if cfg.eps_rel:  # eps given in units of the cost scale
                hp.update(eps=eps * scale, eps_rel=eps)
            eps, t0 = hp["eps"], time.time()
            model = train_weakdual(X, Y, cfg, eps, lam, groups if lam else None)
            hp["train_sec"] = time.time() - t0
            if cfg.lift:
                grid = cfg.lift_h or LIFT_GRID[cfg.lift_kind]
                h = calibrate_lift(model, X, Y, cfg.lift_kind, grid, cfg.n_samples, task.nonnegative)
                kl = KernelLift(Y, cfg.lift_kind, task.nonnegative)
            for s, (xs, _) in evals.items():
                P = model.probs(xs, Y)
                diag = plan_diagnostics(P, xs, Y)
                idx = sample_atoms(P, cfg.n_samples)
                record("WeakDual-mean", s, P @ Y, **hp, **diag)
                record("WeakDual-sample", s, Y[idx].flatten(0, 1), **hp, **diag)
                if cfg.lift:
                    S = kl.sample(idx, h).flatten(0, 1)
                    record("WeakDual-lift", s, S, **hp, **diag, h=h, lift_kind=cfg.lift_kind)
    return rows, preds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(datasets.SPECS))
    p.add_argument("--targets", nargs="+", help="default: the dataset's benchmark targets")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--methods", nargs="+", default=["cellot", "weakdual", "identity", "observed", "uniform"],
                   choices=["cellot", "weakdual", "identity", "observed", "uniform"])
    p.add_argument("--eps", nargs="+", type=float, default=[0.05])
    p.add_argument("--eps-rel", nargs="+", type=float,
                   help="replaces --eps: eps as multiples of the cost scale (see cost_scale), e.g. 0.3 1")
    p.add_argument("--lam", nargs="+", type=float, default=[0.0, 0.3], help="0 = quadratic cost")
    p.add_argument("--cost", default="l1", choices=["l1", "group"], help="sparse penalty used when lam > 0")
    p.add_argument("--potential", default="mlp", choices=["mlp", "linear", "zero"])
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--iters", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, help="default: per dataset")
    p.add_argument("--max-support", type=int, help="default: per dataset")
    p.add_argument("--n-samples", type=int, default=10, help="samples per source cell")
    p.add_argument("--lift", action="store_true", help="also evaluate the atom-to-kernel lift")
    p.add_argument("--lift-kind", default="tangent", choices=["tangent", "isotropic"])
    p.add_argument("--lift-h", nargs="+", type=float, help="bandwidth grid for calibration")
    p.add_argument("--out", help="CSV path (default: results/<dataset>.csv)")
    p.add_argument("--save-preds", action="store_true", help="also save predictions (.npz) for plot.py")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cfg = p.parse_args()

    out = Path(cfg.out or f"results/{cfg.dataset}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for target in cfg.targets or datasets.default_targets(cfg.dataset):
        for seed in cfg.seeds:
            task = datasets.load(cfg.dataset, target, seed)
            run_cfg = argparse.Namespace(**vars(cfg))
            for key, val in {**FALLBACK, **task.defaults}.items():
                if getattr(run_cfg, key) is None:
                    setattr(run_cfg, key, val)
            print(f"[{task.dataset} / {target} / seed {seed}] source={len(task.source_train)} "
                  f"target={len(task.target_train)} dim={task.source_train.shape[1]}", flush=True)
            new, preds = run_one(task, seed, run_cfg, cfg.device)
            rows += new
            pd.DataFrame(rows).to_csv(out, index=False)
            if cfg.save_preds:
                np.savez_compressed(
                    out.with_name(f"{out.stem}_{target}_seed{seed}.npz"),
                    **{k: v.cpu().numpy() for k, v in preds.items()},
                )
    df = pd.DataFrame(rows)
    eps = "eps_rel" if cfg.eps_rel else "eps"
    cols = ["target", "split", "method", eps, "lam", "mmd", "w1", "label_mmd", "label_w1", "fate_brier", "eff_support"]
    cols = [c for c in cols if c in df]
    print(df.groupby(cols[:5], dropna=False)[cols[5:]].mean().to_string(float_format="%.4g"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
