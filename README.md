# ER-mRMR

Effective rank as a set-level redundancy measure in mRMR feature selection.

mRMR scores redundancy only between pairs of features, so a feature that is a combination of several already-selected features can look new. ER-mRMR keeps the mutual-information (MI) relevance term of mRMR and replaces the pairwise penalty with the gain in effective rank of the whole selected subset.

## Method

For the selected subset $S$ with correlation matrix $R_S$ and eigenvalues $\mu_k$, let $p_k = \mu_k / \sum_i \mu_i$:

$$\operatorname{erank}(S) = \exp\Big(-\sum_k p_k \log p_k\Big), \qquad g_j(S) = \operatorname{erank}(S \cup \{j\}) - \operatorname{erank}(S)$$

The gain $g_j$ is about 1 for a feature that adds a new direction and at most 0 for a combination of selected features. The first feature is the one with the highest MI. Each later step adds

$$j^\ast = \arg\max_{j \in C}\; \bar r_j^{\,1-\lambda}\,\max\big(g_j(S), 0\big)^{\lambda}, \qquad \bar r_j = r_j / \max_i r_i,$$

where $r_j$ is the MI between feature $j$ and the class. Ties are broken by $\bar r_j$. With $\lambda = 0$ this is plain MI ranking, and with $\lambda = 1$ only the gain counts after the first feature. The default is $\lambda = 0.5$.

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
