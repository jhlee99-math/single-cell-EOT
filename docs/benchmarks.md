# Benchmarks

The benchmark compares how well models recover the treated population, how well they preserve response differences between known cell groups, and how closely their predicted fate mixtures match lineage observations. The three questions require different metrics. See [metric definitions](method.md#evaluation).

All reported values are means over three seeds. Each trained model receives 5,000 iterations. The original comparison uses absolute `eps=0.05` and, where a single WeakDual setting is shown, the featurewise penalty `lam=0.3`. The cost-scaled sweep uses a separate temperature grid and does not use kernel lift. The [reproduction guide](reproduction.md) gives the commands, data splits and outputs.

## Cost-scaled regularization

A fixed absolute temperature can make the plan nearly deterministic. Scaling $\varepsilon$ by the typical within-cell transport cost gap gives a broader distribution whose spread is easier to compare across datasets.

| Evaluation | Score | CellOT | Uniform | Absolute eps 0.05 | Relative eps 0.3 | Relative eps 1 |
|---|---|---:|---:|---:|---:|---:|
| Lupus test | Within-label MMD | 0.0159 | 0.0600 | 0.0124 | **0.0118** | 0.0127 |
| Lupus held-out patient | Within-label MMD | 0.0281 | 0.0660 | 0.0256 | 0.0219 | **0.0212** |
| SciPlex3 panobinostat | Within-label MMD | 0.0124 | 0.0390 | 0.0117 | 0.0089 | **0.0076** |
| SciPlex3 quisinostat | Within-label MMD | 0.0117 | 0.0417 | 0.0135 | **0.0100** | **0.0100** |
| SciPlex3 ym155 | Within-label MMD | 0.0546 | **0.0419** | 0.0638 | 0.0525 | 0.0423 |
| StateFate test | Clonal fate Brier | 0.75 | **0.46** | 0.84 | 0.61 | 0.49 |
| StateFate held-out progenitors | Clonal fate Brier | 0.92 | 0.90 | 0.80 | 0.63 | **0.57** |

Lower is better. The three entropic columns use WeakDual-sample with `lam=0`. At relative `eps=0.3`, within-label MMD falls by 4–29% versus CellOT and by 5–26% versus absolute `eps=0.05` across the five labeled evaluations. On ym155, Identity still scores best at 0.0392.

The effective plan support grows from roughly 1–4 atoms at absolute `eps=0.05` to 8–70 at relative `eps=0.3` and 72–364 at relative `eps=1`. At the upper value, within-label MMD is still roughly 3–5 times smaller than Uniform's on lupus, panobinostat and quisinostat. Pooled MMD improves over CellOT in 10 of 11 settings at relative `eps=1`.

The preferred value varies across settings. SciPlex3 and the held-out StateFate population perform well at relative `eps=1`. Lupus test within-label W1 is 16% worse at 1 than at absolute `eps=0.05`, and 0.3 gives the lowest test within-label MMD among the values shown. The relative range 0.3–1 translates to approximate absolute ranges of 0.14–2.2 for 4i, 0.2–0.7 for lupus, 2.4–8.5 for StateFate and 4–24 for SciPlex3. These values describe performance over an evaluation-set sweep.

## Clonal fate

The StateFate evaluation tracks lineage from day 2 control cells to day 4 or 6 descendants. The test and held-out progenitor splits have about 300 and 570 observed control-cell fates, respectively. Across seeds, the standard deviation of the Brier scores is roughly 0.02–0.05.

| Method or absolute eps | Effective support test | Effective support held-out | Brier test | Brier held-out |
|---|---:|---:|---:|---:|
| Uniform | | | **0.46** | 0.90 |
| Identity | | | 0.73 | 1.32 |
| CellOT | | | 0.75 | 0.92 |
| WeakDual-sample at 0.05 | 1.04 | 1.03 | 0.84 | 0.80 |
| WeakDual-sample at 0.5 | 1.5 | 1.4 | 0.79 | 0.74 |
| WeakDual-sample at 1 | 2.3 | 2.0 | 0.74 | 0.71 |
| WeakDual-sample at 2 | 7.0 | 5.0 | 0.66 | 0.63 |
| WeakDual-sample at 5 | 94 | 43 | 0.54 | **0.58** |
| WeakDual-sample at 10 | 487 | 186 | 0.48 | **0.58** |
| WeakDual-sample at 20 | 1153 | 517 | 0.47 | 0.66 |

![Four panels of StateFate clonal Brier and pooled MMD across absolute entropic regularization](../figs/fate_sweep.png)

- At absolute `eps=0.05`, the held-out effective support is 1.03 out of 2,048 atoms. The nearest-atom cost in PCA features is about 20–28. The absolute sweep produces an appreciably stochastic plan at approximately 2 and above. SciPlex3 also has a nearly deterministic plan at 0.05.
- On the ordinary test split, the training population average scores 0.46 and the deterministic predictions range from 0.73 to 0.84. The most diffuse sampled plan approaches the population baseline at 0.47.
- The held-out progenitor population has 19% undifferentiated descendants versus 66% in training. The original absolute sweep improves Brier to 0.58 at 5 and 10, compared with the 0.90 training-population baseline and 0.92 for CellOT. A constant fit to the true held-out proportions also scores about 0.58. The improved score supports recovery of the population's changed fate mix. Individual-cell fate discrimination remains unestablished.
- At absolute `eps=10`, pooled MMD on held-out progenitors improves to 0.017 from 0.029 at the default, versus 0.020 for CellOT. Meanwhile, the Brier score of the plan's conditional mean deteriorates from 0.81 at 0.5 to 1.17 at 20. A mean feature vector can lie between the states represented by the sampled fates.

## Pooled marginal baseline

Uniform samples from the treated training support independently of the control cell. It has lower pooled MMD than CellOT, WeakDual-sample and WeakDual-lift in 10 of 11 settings at the original benchmark defaults. Held-out StateFate is the exception. It also beats WeakDual-sample on pooled W1 in 10 of 11 settings.

| Dataset | Settings | MMD sample | MMD lift | MMD Uniform | W1 sample | W1 lift | W1 Uniform |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4i | 4 | 1.03 | 0.90 | 0.78 | 0.71 | 0.70 | 0.65 |
| Lupus | 2 | 0.78 | 0.69 | 0.60 | 0.49 | 0.53 | 0.46 |
| SciPlex3 | 3 | 0.95 | 0.79 | 0.52 | 0.79 | 0.77 | 0.60 |
| StateFate | 2 | 0.92 | 0.76 | 0.88 | 0.64 | 0.62 | 0.54 |
| Mean | 11 | 0.95 | 0.81 | 0.70 | 0.68 | 0.67 | 0.58 |

Each entry is the method score divided by CellOT's score, averaged over settings. Values below one indicate lower scores.

![Relative pooled MMD and marginal W1 by setting](../figs/ratios_pooled.png)

Pooled scores discard which control cell produced a prediction, so permuting assignments leaves them unchanged. Marginal resampling is therefore a strong baseline on these metrics. Within-label scores keep coarse source groups, and the lineage scores use per-cell clonal descendants. Those comparisons provide the evidence about response assignment.

Across the ten shared settings, the sample-to-CellOT ratios are 0.97 for MMD and 0.71 for W1, versus 1.00 and 0.73 in the earlier run. Lift-to-sample ratios are 0.85 and 0.98, versus 0.87 and 0.99. The [earlier aggregate comparison](../results/reference/earlier_benchmark.csv) gives the underlying reference values.

## Within-label results at fixed regularization

| Evaluation | CellOT | WeakDual-sample | WeakDual-lift | Uniform | Identity | Observed |
|---|---:|---:|---:|---:|---:|---:|
| Lupus test | 0.0159 | 0.0122 | **0.0108** | 0.0600 | 0.1064 | 0.0082 |
| Lupus held-out patient | 0.0281 | 0.0249 | **0.0223** | 0.0660 | 0.1354 | 0.0254 |
| SciPlex3 panobinostat | 0.0124 | 0.0117 | **0.0102** | 0.0390 | 0.0967 | 0.0107 |
| SciPlex3 quisinostat | **0.0117** | 0.0136 | 0.0118 | 0.0417 | 0.1371 | 0.0105 |
| SciPlex3 ym155 | 0.0546 | 0.0652 | 0.0601 | 0.0419 | **0.0392** | 0.0283 |

Numbers are within-label MMD. Observed is a reference obtained by splitting measured treated cells, so bolding marks the lowest prediction score.

![Relative within-label MMD and marginal W1 by setting](../figs/ratios_label.png)

At fixed regularization, adding the lift gives 21–32% lower within-label MMD than CellOT on lupus and 18% lower on panobinostat. WeakDual-sample improves by 11–23% on lupus. Without lift the panobinostat and quisinostat comparisons are within seed noise. Uniform's scores are roughly 2.3–3.8 times higher than CellOT's in the settings with a within-type response.

On ym155, the treated population has 68% K562 cells versus 22% in controls, while A549 decreases from 39% to 23% and MCF7 from 39% to 9%. Fitting the changed marginals with balanced transport can assign responses across cell lines. Identity scores best within label even as WeakDual's pooled score appears 22% better than CellOT's.

## Sparsity and temperature

These ratios compare featurewise penalty `lam=0.3` with `lam=0` at absolute `eps=0.05` and average over settings within each dataset.

| Dataset | MMD | Plan entropy | Effective plan support | Effective displacement support |
|---|---:|---:|---:|---:|
| 4i | 1.01 | 0.55 | 0.72 | 0.98 |
| Lupus | 1.06 | 0.53 | 0.71 | 0.95 |
| SciPlex3 | 1.02 | 0.90 | 1.00 | 0.99 |
| StateFate | 1.00 | 0.84 | 1.00 | 0.99 |
| UPR | 1.05 | 0.61 | 0.90 | 0.95 |

![Plan concentration and marginal MMD across featurewise penalties](../figs/sparsity.png)

The penalty increases the reference cost scale by a factor of 1.6–1.9. Holding absolute $\varepsilon$ fixed therefore lowers its effective temperature. On 4i and lupus, doubling absolute $\varepsilon$ while adding the penalty produces nearly the same effective support and MMD as the quadratic baseline. Effective displacement support changes by 0–6% in the original comparison. At matched relative $\varepsilon$ on those datasets, the ratios range from 0.78–1.32 for effective plan support, 0.93–1.12 for MMD and 0.96–1.00 for displacement support. Lupus within-label MMD improves by 3–5% with the penalty at matched relative $\varepsilon$, about one standard deviation over seeds. Overall the penalty chiefly changes concentration through temperature in these runs.

## UPR

| Evaluation | CellOT | Identity | Observed | Uniform | WeakDual-sample | WeakDual-lift |
|---|---:|---:|---:|---:|---:|---:|
| sgSEC61G | 0.0763 | 0.0044 | 0.0029 | 0.0033 | 0.0040 | 0.0036 |
| sgUFM1 | 0.0752 | 0.0020 | 0.0025 | 0.0021 | 0.0029 | 0.0026 |

These are pooled MMD scores for held-out perturbations. CellOT is 17–38 times worse than Identity under the benchmark budget in 1,000 dimensions. On sgUFM1, unperturbed controls score close to the observed reference. The effect is small on sgSEC61G, and WeakDual improves only slightly over Identity. The combination of a weak trained baseline and a small measurable response limits the comparison.

## Limitations

- The CellOT baseline uses 5,000 iterations, compared with 100,000 in the upstream default. The results describe this training budget.
- The clonal fate and relative regularization sweeps use evaluation data to compare values of $\varepsilon$. SciPlex3 has an unused validation split. The newest relative results are for sampled atoms without the kernel lift.
- StateFate estimates each observed fate distribution from a finite set of descendants. Scores use nearest-neighbor annotations in PCA space and three seeds.
- Observed compares two halves of the available treated cells. The biased MMD estimator can give a larger observed-to-observed score with smaller sample sizes. For 4i crizotinib, Observed scores 0.0074 while CellOT scores 0.0038.
- The composition shift on ym155 makes it a candidate for unbalanced transport. A follow-up could select relative regularization on validation data, train the baseline longer, and evaluate the kernel lift at the selected temperature.
