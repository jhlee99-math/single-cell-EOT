# Method

CellEOT estimates how a population of control cells responds to a perturbation. Measurements provide two unpaired populations of cells. A deterministic map assigns each control state one treated state. CellEOT assigns it a distribution over plausible treated states, so one input can have several distinct responses.

## Finite-support entropic transport

Let the training control cells be $x_1,\ldots,x_N$ and let $y_1,\ldots,y_M$ be the treated training cells used as support. The transport cost starts with squared Euclidean distance in the selected dataset representation and can include a featurewise or group penalty. The featurewise penalty uses a smoothed absolute value and the group penalty sums smooth Euclidean norms over predefined feature groups.

```math
c(x,y)=\tfrac12\lVert x-y\rVert_2^2+\lambda R(x-y).
```

CellEOT learns a scalar potential $f$ on the treated cells by maximizing the empirical entropic dual objective below. The code minimizes its negative. It evaluates the sum over the support at each training step and uses batches of training control cells.

```math
J(f)=
\frac{1}{M}\sum_{j=1}^{M}f(y_j)
-\frac{\varepsilon}{N}\sum_{i=1}^{N}
 \log\!\left(\sum_{j=1}^{M}
 \exp\!\left[\frac{f(y_j)-c(x_i,y_j)}{\varepsilon}\right]\right).
```

For a new control cell $x$, the learned potential and the cost determine a softmax over treated training-cell indices. The prediction associated with index $J$ is $y_J$.

```math
\pi_j(x)=\Pr(J=j\mid x)=
\frac{\exp\!\left([f(y_j)-c(x,y_j)]/\varepsilon\right)}
{\sum_{\ell=1}^{M}\exp\!\left([f(y_\ell)-c(x,y_\ell)]/\varepsilon\right)}.
```

The potential is an MLP by default. The linear and zero potential options give simpler comparisons. The zero potential leaves a cost-only softmax. When the training set exceeds the support limit, the runner samples atoms from it without replacement. The support, potential and cost scale use training data.

## Atom-to-kernel lift

A draw from the finite law is a measured training cell. The optional lift samples an atom as usual and then adds Gaussian noise based on the local geometry around that atom. It keeps the atom probabilities and replaces each point mass with a local kernel.

```math
\pi_h(dy\mid x)=\sum_{j=1}^{M}\pi_j(x)K_h(dy\mid y_j).
```

The default kernel uses the PCA directions of up to 20 nearest neighbors and truncates the local rank using a participation ratio. An isotropic kernel is also available. For nonnegative features, the code fits kernels in a quantile-logit transform and maps samples back to the bounded feature range.

Bandwidth selection uses a separate 80/20 split of the training support. On at most 512 training control cells, the runner prefers bandwidths with a conditional variance ratio between 0.5 and 2 relative to the finite plan. It breaks ties with pooled MMD against the held-out training atoms. If no bandwidth meets the variance criterion, it picks the available bandwidth with lowest MMD.

## Relative regularization

The effect of $\varepsilon$ depends on the sizes of the logit gaps. A value of $0.05$ yields almost deterministic assignments in the PCA datasets at these cost scales. The code computes a training-only reference scale from the nearest and tenth-nearest cost, taking the median gap over up to 1,024 training control cells. It uses the same features, support and penalties as the fitted model. If the support has fewer than ten atoms, it uses the farthest available rank up to ten.

```math
s=\mathrm{median}_{x\;\mathrm{in\ training}}
    \bigl[c_{(k)}(x)-c_{(1)}(x)\bigr],
\qquad k=\min(10,M),
\qquad \varepsilon=r\,s.
```

Use `--eps` for an absolute value or `--eps-rel` for the multiplier $r$. Each result row records the absolute `eps`, the `cost_scale`, and `eps_rel` for relative runs. In the evaluated datasets, fixed `eps=0.05` corresponds to a relative value of roughly 0.002–0.006 in PCA space or 0.02–0.10 for 4i and lupus. Relative values from 0.3 to 1 were useful in these evaluation sweeps. The [benchmarks](benchmarks.md#cost-scaled-regularization) describe the range and its limits.

## Prediction modes and reference methods

| Method | Predictions per control cell |
|---|---|
| CellOT | One deterministic transport-map output from the gradient of an input-convex network |
| WeakDual-mean | One conditional mean in the selected representation |
| WeakDual-sample | Ten independent draws from the finite treated support by default |
| WeakDual-lift | The sampled atoms with local kernel noise added |
| Identity | The original control state |
| Observed | A comparison between two random halves of the measured treated population |
| Uniform | Ten uniform draws with replacement from the treated training support by default, independent of the input |

CellOT follows the upstream input-convex network architecture and training losses and uses the full treated training set. Upstream split routines and several population metrics are retained. See the [upstream implementation](https://github.com/bunnech/cellot) and the [experiment runner](../experiment.py).

## Evaluation

- **Pooled metrics** compare all predicted treated cells with all measured treated cells in the split. `mmd` is the biased estimate of squared maximum mean discrepancy, averaged over multiple RBF scales. `w1` averages the one-dimensional Wasserstein-1 distance over features. The other population metrics summarize feature means, standard deviations and pairwise correlations.
- **Within-label metrics** (`label_mmd`, `label_w1`) compare predictions keyed by the control cell's label with measured treated cells of that label. Both groups need at least ten observations in a label. The final average weights each included label by its measured treated count. These scores assess how well each group is transported in aggregate.
- **Clonal fate Brier score** (`fate_brier`) compares the frequency of predicted fate classes for each StateFate control cell with the observed type proportions among its clonal descendants. A prediction inherits the annotation of its nearest treated training cell in PCA space. The code corrects the squared-probability term for finite sampling when a method yields multiple predictions. Cells without known descendant proportions are excluded, and their retained count is recorded as `fate_cells`. Clone barcodes are used for evaluation.
- **Plan diagnostics** average the entropy and inverse squared probability sum over control cells. The latter equals one for a point mass and $k$ for a uniform law over $k$ atoms. The effective displacement support is the squared ratio of the L1 norm to the L2 norm of the conditional mean displacement. It measures how many feature coordinates move appreciably.
