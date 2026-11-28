# CellEOT

**Entropic optimal transport for single-cell perturbations**

A perturbation can lead to several cellular outcomes. A deterministic transport model gives each control cell one predicted response. CellEOT learns a conditional distribution of possible responses for each cell.

<img src="figs/conditional_transport.png" width="760" alt="Schematic comparison. A deterministic map gives a control cell one response. CellEOT assigns probabilities to several possible responses.">

<sub>Method schematic. The illustration does not show experimental data.</sub>

## Research findings

**4–29% lower within-label MMD.** At relative regularization $r=0.3$, CellEOT improved on CellOT in all five labelled lupus and SciPlex3 evaluations.

**0.92 → 0.57 clonal-fate Brier score.** At $r=1$, CellEOT better recovered the fate distribution of held-out StateFate progenitors. Uniform sampling of training treated cells scored 0.90.

<img src="figs/statefate_brier.png" width="580" alt="Mean Brier scores for held-out progenitors. CellOT 0.92, uniform sampling 0.90, and CellEOT 0.57. Lower is better.">

<sub>Three-seed preliminary benchmarks. Relative regularization was swept on the evaluation sets, and CellOT was trained for 5,000 iterations. These runs use plan sampling without kernel lift. The fate result addresses population-level recovery.</sub>

**Pooled metrics can favor a marginal baseline.** At the original fixed regularization, uniform sampling beat CellOT and both sampled WeakDual variants on pooled MMD in 10 of 11 settings. Within-label and clonal-fate metrics expose errors that pooled scores can miss. [Full results and limitations](docs/benchmarks.md)

## How it works

1. Learn a potential on the finite set of training treated cells using the weak dual of entropic optimal transport.
2. For each control cell, use that potential and the transport cost to assign a probability to each treated cell.
3. Draw possible responses from the resulting distribution. An optional local Gaussian lift adds variation around sampled atoms.

The regularization strength is $\varepsilon = r\,s_{\mathrm{cost}}$. The scale $s_{\mathrm{cost}}$ is the median training cost gap between the nearest and tenth-nearest treated atoms. This sets regularization in units of the task's transport cost. [Mathematical model and algorithm](docs/method.md)

## Quick start

Run a synthetic branching task without downloading datasets.

```bash
python -m pip install -r requirements.txt
python experiment.py --dataset toy --iters 500
```

## Documentation

- [Method](docs/method.md) · Conditional transport, cost scaling, and kernel lift
- [Benchmarks](docs/benchmarks.md) · Full comparisons, metric definitions, and limitations
- [Reproduction](docs/reproduction.md) · Data requirements, commands, and figure generation
