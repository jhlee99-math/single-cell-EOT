"""Dataset specifications.

Everything that differs between datasets lives here: file path, condition column,
control label, feature representation (features / PCA / module scores), split
protocol and per-dataset hyper-parameter defaults. Each spec turns raw data into a
`Task` with plain numpy matrices, so `experiment.py` never needs to know which
dataset it is running on.

Add a dataset: write `def my_data(target, seed) -> Task` and register it in SPECS.
Pass `labels=` (cell type, cell line, ...) to `_task` to also get within-label metrics,
and `fates=` (cell type, clone id) to score predictions against clonal descendants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets"
GENE_SETS = ROOT / "gene_sets"


@dataclass
class Task:
    dataset: str
    target: str
    source_train: np.ndarray  # control cells used for training
    target_train: np.ndarray  # treated cells: training target and finite WeakDual support
    evals: dict  # split name -> (source cells, measured treated cells)
    features: list
    eval_labels: dict = field(default_factory=dict)  # split -> (source labels, treated labels), e.g. cell type
    target_types: np.ndarray | None = None  # cell type of each training treated cell (fate evaluation)
    eval_fates: dict = field(default_factory=dict)  # split -> clonal fate fractions (source cells x types, NaN = unknown)
    nonnegative: bool = False  # count-like features: kernel lift runs in quantile-logit space
    groups: np.ndarray | None = None  # feature -> group id, enables the group-sparse cost
    defaults: dict = field(default_factory=dict)  # per-dataset hyper-parameter defaults


# --------------------------------------------------------------------------- helpers


def _read(path):
    import anndata

    return anndata.read_h5ad(path)


def _dense(X):
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)


def _label(obs, condition, source, target):
    """'source' / 'target' / None per cell."""
    cond = obs[condition].astype(str).to_numpy()
    out = np.full(len(cond), None, dtype=object)
    out[np.isin(cond, np.atleast_1d(source))] = "source"
    out[np.isin(cond, np.atleast_1d(target))] = "target"
    return out


def _split_train_test(groups, seed, test_size=0.2, eval_size=None):
    """CellOT split: train/test (optionally eval) drawn independently within each group."""
    from sklearn.model_selection import train_test_split

    split = np.full(len(groups), "train", dtype=object)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if eval_size is not None:
            idx, ev = train_test_split(idx, random_state=seed, test_size=eval_size)
            split[ev] = "eval"
        _, te = train_test_split(idx, random_state=seed, test_size=test_size)
        split[te] = "test"
    return split


def _holdout(split, values, holdout, seed):
    """CellOT 'toggle_ood': half of a held-out group is discarded, half becomes 'ood'."""
    from sklearn.model_selection import train_test_split

    idx = np.where(np.isin(np.asarray(values).astype(str), [str(holdout), f"{holdout}.0"]))[0]
    assert len(idx) > 1, f"holdout {holdout!r} not found"
    ignore, ood = train_test_split(idx, random_state=seed, test_size=0.5)
    split = split.copy()
    split[ignore], split[ood] = "ignore", "ood"
    return split


def clonal_fates(types, clone, is_target, classes):
    """Per cell: cell-type fractions among the treated cells of its clone. Rows are NaN for
    cells without a clone id or without treated clone-mates."""
    import pandas as pd

    onehot = pd.DataFrame((types[is_target][:, None] == classes[None, :]).astype(float))
    frac = onehot.groupby(np.asarray(clone, dtype=float)[is_target]).mean()  # NaN clone ids are dropped
    frac = frac.div(frac.sum(1), axis=0)  # clone-mates of a type absent from `classes` are ignored
    return frac.reindex(np.asarray(clone, dtype=float)).to_numpy()


def _task(name, target, X, transport, split, evals, features, labels=None, fates=None, **kw):
    """labels: optional per-cell annotation (cell type, cell line) kept for the eval cells.
    fates: optional (per-cell cell type, per-cell clone id), for lineage-traced data."""
    pick = lambda s, t, A=X: A[(split == s) & (transport == t)]  # noqa: E731
    if labels is not None:
        labels = np.asarray(labels).astype(str)
        kw["eval_labels"] = {s: (pick(s, "source", labels), pick(s, "target", labels)) for s in evals}
    if fates is not None:
        types = np.asarray(fates[0]).astype(str)
        kw["target_types"] = pick("train", "target", types)
        observed = clonal_fates(types, fates[1], transport == "target", np.unique(kw["target_types"]))
        kw["eval_fates"] = {s: pick(s, "source", observed) for s in evals}
    return Task(
        dataset=name,
        target=target,
        source_train=pick("train", "source"),
        target_train=pick("train", "target"),
        evals={s: (pick(s, "source"), pick(s, "target")) for s in evals},
        features=list(map(str, features)),
        **kw,
    )


def module_scores(X, genes, gene_sets, ref_mask, min_genes=2):
    """z-score genes on reference cells, then average within each gene set."""
    X = X.astype(np.float64)  # near-constant genes make float32 z-scores unstable
    mu = X[ref_mask].mean(0)
    sd = X[ref_mask].std(0, ddof=1)
    sd[~(sd > 0)] = 1.0
    Z = (X - mu) / sd
    col = {g: i for i, g in enumerate(genes)}
    names, scores = [], []
    for name, members in gene_sets.items():
        idx = [col[g] for g in members if g in col]
        if len(idx) >= min_genes:
            names.append(name)
            scores.append(Z[:, idx].mean(1))
    return np.stack(scores, 1).astype(np.float32), names


def group_ids(features, path):
    """Map each feature to a group id from a {group: [features]} yaml; unlisted -> 'other'."""
    groups = yaml.safe_load(Path(path).read_text())
    lookup = {f: g for g, members in groups.items() for f in members}
    names = sorted({lookup.get(f, "other") for f in features})
    return np.array([names.index(lookup.get(f, "other")) for f in features])


# --------------------------------------------------------------------------- datasets


def four_i(target="sec.abcl", seed=0):
    """4i melanoma imaging features (48-d). Low-dimensional sanity check."""
    ad = _read(DATA / "4i/8h.h5ad")
    ad = ad[:, (DATA / "4i/features.txt").read_text().split()]
    transport = _label(ad.obs, "drug", "control", target)
    ad = ad[transport != None]  # noqa: E711
    transport = transport[transport != None]  # noqa: E711
    split = _split_train_test(ad.obs["drug"].astype(str).to_numpy(), seed, 0.2)
    return _task(
        "4i", target, _dense(ad.X), transport, split, ["test"], ad.var_names,
        defaults=dict(batch_size=256, max_support=512),
    )


def lupus(target="stim", seed=0, holdout_patient="101"):
    """Kang lupus IFN-b PBMC in Hallmark module-score space; patient 101 held out (ood)."""
    ad = _read(DATA / "scrna-lupuspatients/kang-hvg.h5ad")
    transport = _label(ad.obs, "condition", "ctrl", target)
    keep = transport != None  # noqa: E711
    ad, transport = ad[keep], transport[keep]
    split = _split_train_test(ad.obs["condition"].astype(str).to_numpy(), seed, 0.2)
    split = _holdout(split, ad.obs["sample_id"].to_numpy(), holdout_patient, seed)
    gene_sets = yaml.safe_load((GENE_SETS / "hallmark_modules.yaml").read_text())
    X, names = module_scores(
        _dense(ad.X),
        ad.var["symbol"].astype(str).to_numpy(),
        gene_sets,
        ref_mask=(split == "train") & (transport == "source"),
    )
    return _task(
        "lupus_hallmark", target, X, transport, split, ["test", "ood"], names,
        labels=ad.obs["cell_type"].to_numpy(),
        groups=group_ids(names, GENE_SETS / "hallmark_module_groups.yaml"),
        defaults=dict(batch_size=64, max_support=512),
    )


def sciplex3(target="ym155", seed=0, pca=50, split_size=1000):
    """SciPlex3 drug response, first 50 PCs. Broad chemical-perturbation benchmark."""
    ad = _read(DATA / "scrna-sciplex3/hvg.h5ad")
    transport = _label(ad.obs, "drug", "control", target)
    keep = transport != None  # noqa: E711
    ad, transport = ad[keep], transport[keep]
    n_min = min((transport == "source").sum(), (transport == "target").sum())
    if n_min <= 2 * split_size:  # small treatment groups: shrink test/eval sets
        split_size = max(1, min(split_size, (int(n_min) - 1) // 3))
    groups = ad.obs["drug"].astype(str).to_numpy()
    split = _split_train_test(groups, seed, test_size=split_size, eval_size=split_size)
    X = np.asarray(ad.obsm["X_pca"][:, :pca], dtype=np.float32)
    return _task(
        "sciplex3", target, X, transport, split, ["test"], [f"PC{i + 1}" for i in range(pca)],
        labels=ad.obs["cell_type"].to_numpy(),  # cell line: A549 / K562 / MCF7
        defaults=dict(batch_size=256, max_support=2048),
    )


def statefate(target="developed", seed=0, pca=50, holdout="Lin-Kit+Sca1-"):
    """StateFate in vitro differentiation, 50 PCs; one progenitor population held out (ood)."""
    ad = _read(DATA / "scrna-statefate/invitro-hvg.h5ad")
    transport = _label(ad.obs, "condition", "control", target)
    keep = transport != None  # noqa: E711
    ad, transport = ad[keep], transport[keep]
    split = _split_train_test(ad.obs["condition"].astype(str).to_numpy(), seed, 0.2)
    split = _holdout(split, ad.obs["population"].to_numpy(), holdout, seed)
    X = np.asarray(ad.obsm["X_pca"][:, :pca], dtype=np.float32)
    return _task(
        "statefate", target, X, transport, split, ["test", "ood"], [f"PC{i + 1}" for i in range(pca)],
        fates=(ad.obs["annotation"].to_numpy(), ad.obs["clone_id"].to_numpy()),  # day 2 -> day 4/6 clones
        defaults=dict(batch_size=256, max_support=2048),
    )


UPR_SUPPORT = {"sgUFM1": ["sgUFL1", "sgDDRGK1"], "sgSEC61G": ["sgSRP68", "sgSRP72", "sgSRPR"]}


def upr(target="sgUFM1", seed=0):
    """UPR Perturb-seq (GSE146194, HVG1000 log-expression). Held-out perturbation:
    train on related perturbations of the same complex, evaluate on the unseen one."""
    ad = _read(DATA / "GSE146194/upr_exp1_5_singlet_good_hvg1000.h5ad")
    label = ad.obs["perturbation"].astype(str).to_numpy()
    transport = np.full(len(label), None, dtype=object)
    transport[np.isin(label, ["sgNegCtrl2", "sgNegCtrl3"])] = "source"
    transport[np.isin(label, UPR_SUPPORT[target])] = "target"
    transport[label == target] = "heldout"
    rng = np.random.default_rng(seed)
    split = np.where(rng.random(len(label)) < 0.2, "heldout", "train").astype(object)
    split[transport == "target"] = "train"
    split[transport == "heldout"] = "heldout"
    transport[transport == "heldout"] = "target"
    return _task(
        "upr", target, _dense(ad.X), transport, split, ["heldout"], ad.var_names,
        nonnegative=True, defaults=dict(batch_size=128, max_support=512),
    )


def toy(target="branch", seed=0, n=600, dim=10):
    """Synthetic sanity check: each control cell branches into one of two sparse responses."""
    rng = np.random.default_rng(seed)
    shift = np.zeros((2, dim), np.float32)
    shift[0, 0], shift[1, 1] = 2.0, -2.0
    src = rng.normal(size=(2 * n, dim)).astype(np.float32)
    tgt = rng.normal(size=(2 * n, dim)).astype(np.float32) + shift[rng.integers(0, 2, 2 * n)]
    X = np.concatenate([src, tgt])
    transport = np.array(["source"] * (2 * n) + ["target"] * (2 * n), dtype=object)
    split = _split_train_test(transport, seed, 0.25)
    return _task(
        "toy", target, X, transport, split, ["test"], [f"f{i}" for i in range(dim)],
        groups=np.arange(dim) // 2, defaults=dict(batch_size=128, max_support=512),
    )


SPECS = {
    "4i": (four_i, ["sec.abcl", "staurosporine", "crizotinib", "ulixertinib"]),
    "lupus": (lupus, ["stim"]),
    "sciplex3": (sciplex3, ["ym155", "quisinostat_2hcl", "panobinostat"]),
    "statefate": (statefate, ["developed"]),
    "upr": (upr, ["sgUFM1", "sgSEC61G"]),
    "toy": (toy, ["branch"]),
}


# --------------------------------------------------------------------------- raw -> h5ad


def build_upr(prefix="GSM4367979_exp1-5", n_hvg=1000, out=None):
    """GEO GSE146194 processed 10x files -> datasets/GSE146194/upr_exp1_5_singlet_good_hvg1000.h5ad.
    Keeps singlet cells with good guide coverage, normalize_total(1e4) + log1p,
    top genes by dispersion (var / mean). The other datasets ship as h5ad with CellOT."""
    import gzip

    import anndata
    import pandas as pd
    from scipy import io, sparse

    src = DATA / "GSE146194/extracted"
    feats = pd.read_csv(src / f"{prefix}.features.tsv.gz", sep="\t", header=None, names=["gene_id", "symbol", "type"])
    barcodes = pd.read_csv(src / f"{prefix}.barcodes.tsv.gz", header=None)[0].astype(str)
    ident = pd.read_csv(src / f"{prefix}.cell_identities.csv.gz")
    ident = ident.astype({"cell_barcode": str}).drop_duplicates("cell_barcode").set_index("cell_barcode")
    with gzip.open(src / f"{prefix}.matrix.mtx.gz") as fh:
        mat = io.mmread(fh).tocsr()
    is_gene = (feats["type"] == "Gene Expression").to_numpy()
    X = mat[is_gene].T.tocsr().astype(np.float32)
    obs = pd.DataFrame(index=pd.Index(barcodes.to_numpy(), name="barcode")).join(ident, how="left")
    obs["perturbation"] = obs["guide_identity"].astype("string").fillna("unassigned").astype(str)
    obs["good_coverage"] = obs["good_coverage"].fillna(False).astype(bool)
    obs["number_of_cells"] = obs["number_of_cells"].fillna(0).astype(int)
    keep = (obs["good_coverage"] & (obs["number_of_cells"] == 1)).to_numpy()
    X, obs = X[keep], obs[keep].copy()
    for c in obs.columns[obs.dtypes == object]:
        obs[c] = obs[c].astype(str)
    X = sparse.diags(1e4 / np.maximum(np.asarray(X.sum(1)).ravel(), 1e-12)) @ X
    X.data = np.log1p(X.data)
    mean = np.asarray(X.mean(0)).ravel()
    var = np.asarray(X.multiply(X).mean(0)).ravel() - mean**2
    hvg = np.argsort(var / np.maximum(mean, 1e-6))[::-1][:n_hvg]
    genes = feats[is_gene].iloc[hvg]
    adata = anndata.AnnData(X[:, hvg].tocsr(), obs=obs, var=pd.DataFrame({"gene_id": genes.gene_id.to_numpy()}, index=genes.symbol))
    adata.var_names_make_unique()
    path = out or DATA / "GSE146194/upr_exp1_5_singlet_good_hvg1000.h5ad"
    adata.write_h5ad(path, compression="gzip")
    print(f"wrote {path} {adata.shape}")


def load(name, target, seed=0) -> Task:
    return SPECS[name][0](target, seed)


def default_targets(name):
    return SPECS[name][1]


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["build-upr"]:
        build_upr()
    else:
        print("usage: python datasets.py build-upr")
