# CellEOT

Predict a distribution of possible responses to a perturbation for each control cell.

Entropic optimal transport + cost-scaled regularization

<img src="figs/conditional_transport.png" width="760" alt="A deterministic map gives a control cell one predicted response. CellEOT gives it a distribution of possible responses.">

## Results

**StateFate clonal-fate Brier score** · Lower is better. CellEOT uses $r=1$, where $r$ measures $\varepsilon$ in units of the training cost scale.

| | CellOT | Uniform | CellEOT |
| --- | ---: | ---: | ---: |
| Prediction | One response per cell | Random treated cell | Response distribution per cell |
| Test | 0.75 | **0.46** | 0.49 |
| Held-out progenitors | 0.92 | 0.90 | **0.57** |

**4–29% lower within-label MMD** vs. CellOT across five Lupus and SciPlex3 settings at $r=0.3$. On **ym155**, leaving the input unchanged scored **0.039**, compared with **0.053** for CellEOT and **0.055** for CellOT.

At fixed $\varepsilon=0.05$, Uniform led on pooled MMD in **10 of 11** settings. The pooled score evaluates the treated population as a whole.

*Three seeds · $r$ swept on evaluation sets · CellOT trained for 5,000 steps (upstream default 100,000) · Brier scores measure recovery of the clonal fate mix.*

## How it works

Transport costs → probabilities over treated cells → sampled responses.

At fixed $\varepsilon=0.05$, the effective support was about **1–4 treated cells per input**. Scaling $\varepsilon$ by the training cost gap makes the spread easier to compare across datasets. At matched relative regularization, adding a sparsity penalty had little effect on displacement sparsity or accuracy on 4i and Lupus. [Method and cost scale](docs/method.md)

## Quick start

```bash
python -m pip install -r requirements.txt
python experiment.py --dataset toy --iters 500 --eps-rel 0.3 1
```

## Documentation

[Method](docs/method.md) · [Full benchmark tables and limitations](docs/benchmarks.md) · [Data and reproduction](docs/reproduction.md)

## Team

Course project for STAT 41561 Statistical Optimal Transport, University of Chicago (Spring 2026),
by Junho Lee, Antonia Baies, Taylor Kennedy, and Jiaming Zhang.
