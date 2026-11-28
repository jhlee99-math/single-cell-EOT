# Reproduction

Run the commands from the repository root. The [method](method.md) explains the inputs and scores, and the [benchmarks](benchmarks.md) interpret the reported results.

## Run the synthetic example

```bash
python -m pip install -r requirements.txt
python experiment.py --dataset toy --iters 500
```

The runner generates two branches in ten features and evaluates the methods over three seeds. It writes `results/toy.csv`. The synthetic example requires no external data.

## Recreate tables and figures

The included [aggregate CSVs](../results/) suffice for plots and tables. These commands write generated figures into a separate output directory.

```bash
mkdir -p results/reproduced
python plot.py table results/lupus.csv results/sciplex3.csv \
  --eps 0.05 --lam 0.3 --metrics mmd label_mmd
python plot.py table results/lupus.csv results/rel/lupus.csv \
  --rel --eps 1 --metrics label_mmd eff_support
python plot.py ratios results/{4i,lupus,sciplex3,statefate,upr}.csv \
  --eps 0.05 --lam 0.3 --out results/reproduced/ratios_pooled.png
python plot.py ratios results/lupus.csv results/sciplex3.csv \
  --eps 0.05 --lam 0.3 --metrics label_mmd label_w1 --out results/reproduced/ratios_label.png
python plot.py sparsity results/{4i,lupus,sciplex3,statefate,upr}.csv \
  --out results/reproduced/sparsity.png
python plot.py sweep results/statefate.csv results/statefate_eps.csv \
  --metrics fate_brier mmd --out results/reproduced/fate_sweep.png
```

`--rel` makes `--eps` refer to the relative value when reading a cost-scaled run. Each CSV row identifies the dataset, target, seed, evaluation split, method and applicable hyperparameters. The `results/reference` directory holds the earlier aggregate comparison.

Regenerate the README schematic and three-seed StateFate comparison from the [figure script](../examples/portfolio_figures.py). It writes the two PNGs to `figs/`.

```bash
python examples/portfolio_figures.py
```

## Data and evaluation splits

To retrain, obtain the underlying data from [CellOT](https://github.com/bunnech/cellot) and the UPR GEO study. Place the resulting files in the following directory layout.

```text
datasets/4i/8h.h5ad
datasets/4i/features.txt
datasets/scrna-lupuspatients/kang-hvg.h5ad
datasets/scrna-sciplex3/hvg.h5ad
datasets/scrna-statefate/invitro-hvg.h5ad
datasets/GSE146194/upr_exp1_5_singlet_good_hvg1000.h5ad
```

SciPlex3 and StateFate need an `obsm["X_pca"]` array in their AnnData files.

| Dataset | Representation | Evaluation protocol | Labels for evaluation | Default targets |
|---|---|---|---|---|
| 4i | 48 imaging features | Stratified 80/20 train/test split by drug | None | `sec.abcl`, `staurosporine`, `crizotinib`, `ulixertinib` |
| Lupus | Hallmark module scores | Test split and patient 101 held-out split | Eight cell types | `stim` |
| SciPlex3 | 50 PCs | Train/test/eval split, report test | Three cell lines | `ym155`, `quisinostat_2hcl`, `panobinostat` |
| StateFate | 50 PCs | Test split and Lin-Kit+Sca1- held-out progenitor split | Clone identifiers and fate annotation | `developed` |
| UPR | 1,000 highly variable genes, nonnegative log-expression | Train on related perturbations and evaluate the held-out target | None | `sgUFM1`, `sgSEC61G` |
| Toy | Ten synthetic features | 75/25 train/test split | None | `branch` |

The held-out patient and progenitor protocols split the held-out group into equal evaluation and unused groups. The lupus representation standardizes expression on training control cells before averaging each Hallmark gene set.

For UPR, extract the processed GEO GSE146194 files into `datasets/GSE146194/extracted/` and run `python datasets.py build-upr`. It expects `GSM4367979_exp1-5` files with matrix, features, barcode and cell identity data. The builder keeps singlets with good guide coverage, normalizes library size, applies `log1p`, and selects high-variance genes by dispersion. The dataset specification uses `sgNegCtrl2` and `sgNegCtrl3` as controls and trains on related knockdowns before evaluating an unseen target.

## Rerun the benchmarks

Experiments default to three seeds and 5,000 iterations. The device defaults to CUDA when available and CPU otherwise. The commands below write new results under `results/reproduced/`, preserving the shipped aggregate CSVs.

```bash
python experiment.py --dataset 4i --eps 0.05 0.1 --lam 0 0.1 0.3 --lift \
  --out results/reproduced/4i.csv
python experiment.py --dataset lupus --eps 0.05 0.1 --lam 0 0.1 0.3 --lift \
  --out results/reproduced/lupus.csv
python experiment.py --dataset sciplex3 --eps 0.05 --lam 0 0.1 0.3 --lift \
  --out results/reproduced/sciplex3.csv
python experiment.py --dataset statefate --eps 0.05 --lam 0 0.1 0.3 --lift \
  --out results/reproduced/statefate.csv
python experiment.py --dataset upr --eps 0.05 --lam 0 0.3 --lift \
  --out results/reproduced/upr.csv
python experiment.py --dataset statefate --methods weakdual \
  --eps 0.5 1 2 5 10 20 --lam 0 --out results/reproduced/statefate_eps.csv
```

The cost-scaled sweeps use the same training budget without atom-to-kernel lift.

```bash
python experiment.py --dataset lupus --methods weakdual \
  --eps-rel 0.3 1 --lam 0 0.3 --out results/reproduced/rel/lupus.csv
python experiment.py --dataset 4i --methods weakdual \
  --eps-rel 0.3 1 --lam 0 0.3 --out results/reproduced/rel/4i.csv
python experiment.py --dataset sciplex3 --methods weakdual \
  --eps-rel 0.3 1 --lam 0 --out results/reproduced/rel/sciplex3.csv
python experiment.py --dataset statefate --methods weakdual \
  --eps-rel 0.1 0.3 1 3 --lam 0 --out results/reproduced/rel/statefate.csv
```

For a group-penalty ablation, use `--cost group` on lupus. For a cost-only comparison, use `--methods weakdual --potential zero`. Use distinct `--out` values to keep the results from each run.

Use `--save-preds` to save per-cell prediction arrays for the PCA scatter plot. This command reproduces the 4i scatter comparison on one seed.

```bash
python experiment.py --dataset 4i --targets sec.abcl --seeds 0 \
  --eps 0.05 --lam 0.3 --lift --save-preds --out results/reproduced/4i_scatter.csv
python plot.py scatter results/reproduced/4i_scatter_sec.abcl_seed0.npz \
  --split test --eps 0.05 --lam 0.3 --out results/reproduced/4i_scatter.png
```

## Repository layout

| Path | Role |
|---|---|
| [experiment.py](../experiment.py) | CellOT and WeakDual training, prediction references, scoring, CSV output |
| [datasets.py](../datasets.py) | Data paths, feature representations, experimental splits and defaults |
| [plot.py](../plot.py) | Tables, relative scores, regularization sweeps and PCA scatter plots |
| [gene_sets](../gene_sets/) | Hallmark signatures and feature groups for the lupus model |
| [figs](../figs/) | Benchmark summary figures |
| [results](../results/) | Aggregate outcomes and earlier comparison data |

### Relation to upstream CellOT

| CellOT component | Corresponding code |
|---|---|
| Input-convex networks, dual losses and training loop | `ICNN` and `train_cellot` |
| Identity and random-split references | `Identity` and `Observed` |
| Train/test, train/test/eval and OOD split helpers | `_split_train_test` and `_holdout` |
| MMD and feature mean, standard deviation and correlation metrics | `metrics`, which also reports marginal W1 |
| Dataset configuration | One loader per dataset in `datasets.py` |

The repository evaluates predictions in the model's own representation. The upstream project also includes autoencoder and scGen baselines, marker-gene and k-nearest-neighbor enrichment metrics, extra cross-species and GBM tasks, raw 4i preprocessing, and experiment checkpoint infrastructure. [CellOT](https://github.com/bunnech/cellot)

### Add a dataset

Write a loader with the signature `my_data(target, seed) -> Task` and register it with its default targets in `SPECS`. Provide `source_train`, `target_train` and `evals`. Supply `labels` or `fates` to `_task` for within-label or clonal evaluation. The `Task` fields include `nonnegative` for count-like features, `groups` for a group transport penalty, and `defaults` for runner settings.
