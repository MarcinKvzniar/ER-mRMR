# ER-mRMR

Effective rank as a set-level redundancy measure in mRMR feature selection.

mRMR scores redundancy only between pairs of features, so a feature that is a combination of several already-selected features can look new. ER-mRMR keeps the mutual-information (MI) relevance term of mRMR and replaces the pairwise penalty with the gain in effective rank of the whole selected subset.

## Method

For a set of features $S$, take the eigenvalues $\mu_k$ of its correlation matrix and scale them to sum to 1: $p_k = \mu_k / \sum_i \mu_i$. The **effective rank** says how many independent directions the set really has:

```math
\mathrm{erank}(S) = \exp\left(-\sum_k p_k \log p_k\right)
```

The **gain** says how much a candidate feature $j$ adds to the selected set $S$:

```math
g_j = \mathrm{erank}(S \cup \{j\}) - \mathrm{erank}(S)
```

It is about 1 for a feature that adds a new direction, and 0 or less for a combination of uncorrelated selected features.

The first selected feature is the one with the highest MI with the class. Each later step adds the candidate with the highest score, with ties broken by MI:

```math
\mathrm{score}_j = \bar{r}_j^{1-\lambda} \cdot \max(g_j, 0)^{\lambda}
```

Here $\bar{r}_j$ is the MI between feature $j$ and the class, divided by the largest such MI. The weight $\lambda$ sets the balance:

- $\lambda = 0$: plain MI ranking
- $\lambda = 0.5$: the default
- $\lambda = 1$: only the gain counts after the first feature

## Research questions

- **RQ1:** Does ER-mRMR avoid combination features better than pairwise methods (MIFS, mRMR, JMI, JMIM, FCQ)?
- **RQ2:** Does the MI term protect it from class-irrelevant correlated features, which fool sFS1, without losing on real data?
- **RQ3:** How much do the results depend on $\lambda$, and does a data-driven $\lambda$ help?
- **RQ4:** How fast is it compared with mRMR, RelaxMRMR and RFE?

<!-- ## Layout

```
src/fsbench/
  feature_selection/   er_mrmr.py, mi.py (mRMR, shared greedy loop), spectral.py (sFS1)
  data/                synthetic.py (14 controlled settings), uci.py (10 UCI datasets)
  metrics.py           informative-subspace coverage, subset redundancy
tests/
``` -->

<!-- Every selector has the signature `select(X, y, k) -> indices`, which returns the selected features in ranking order.

## Usage

```bash
uv sync
uv run pytest
```

```python
from fsbench.data.synthetic import make_synthetic
from fsbench.feature_selection import er_mrmr

X, y = make_synthetic(seed=0)
er_mrmr(X, y, k=10)
```

UCI datasets are downloaded from their OpenML mirrors on first use and cached in `data/`, which is not tracked by git. -->
