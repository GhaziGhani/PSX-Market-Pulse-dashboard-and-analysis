"""Principal component analysis (PCA) of PSX daily returns, done by hand with numpy.

Steps (see ``run_pca``):

1. Align the assets' daily returns on common trading days -> matrix R (days x assets).
2. Centre each column (subtract its mean); optionally divide by its standard
   deviation so every asset counts equally -> X.
3. Covariance matrix C = X^T X / (n - 1). With standardising, C is the
   correlation matrix.
4. Eigen-decomposition C v_k = lambda_k v_k (``numpy.linalg.eigh``, since C is
   symmetric). Eigenvalues lambda_k are the variance each component captures;
   eigenvectors v_k (the "loadings") say how much each asset contributes.
5. Transform: scores S = X V project every day's returns onto the components.
   Each score column has variance lambda_k and the columns are uncorrelated.

PC1 is usually the "market factor": every asset loads on it with the same sign.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_OBSERVATIONS = 20


@dataclass
class PCAResult:
    assets: list[str]
    standardized: bool
    n_obs: int
    start: pd.Timestamp
    end: pd.Timestamp
    means: pd.Series            # per-asset mean daily return (%)
    scales: pd.Series           # per-asset std used to standardise (1.0 if not standardised)
    covariance: pd.DataFrame    # C (correlation matrix when standardised)
    eigenvalues: pd.Series      # lambda_k, largest first
    explained: pd.Series        # lambda_k / sum(lambda)
    loadings: pd.DataFrame      # eigenvectors: rows = assets, columns = PC1..PCk
    scores: pd.DataFrame        # transformed data: rows = dates, columns = PC1..PCk

    def components_for(self, share: float = 0.9) -> int:
        """Smallest number of components that explain at least ``share`` of the variance."""
        return int(np.searchsorted(self.explained.cumsum().to_numpy(), share - 1e-12) + 1)

    def reconstruct(self, k: int | None = None) -> pd.DataFrame:
        """Daily returns (%) rebuilt from the first ``k`` components (all if None)."""
        k = k or len(self.assets)
        v = self.loadings.iloc[:, :k].to_numpy()
        x = self.scores.iloc[:, :k].to_numpy() @ v.T
        r = x * self.scales.to_numpy() + self.means.to_numpy()
        return pd.DataFrame(r, index=self.scores.index, columns=self.assets)


def returns_matrix(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Daily % returns, one column per asset, on the trading days every asset shares."""
    closes = pd.concat(
        {sym: df.set_index("date")["close"].astype(float) for sym, df in frames.items() if len(df) >= 2},
        axis=1,
    ).sort_index()
    return (closes.pct_change(fill_method=None) * 100.0).dropna(how="any")


def run_pca(returns: pd.DataFrame, standardize: bool = True) -> PCAResult:
    """Eigen-decompose the covariance (or correlation) of ``returns`` and project onto it."""
    returns = returns.dropna(how="any")
    assets = [str(c) for c in returns.columns]
    n, p = returns.shape
    if p < 2:
        raise ValueError("PCA needs at least two assets.")
    if n < max(MIN_OBSERVATIONS, p + 1):
        raise ValueError(
            f"PCA needs at least {max(MIN_OBSERVATIONS, p + 1)} common trading days; only {n} available. "
            "Choose a longer window."
        )

    r = returns.to_numpy(dtype=float)
    means = r.mean(axis=0)
    x = r - means
    scales = x.std(axis=0, ddof=1) if standardize else np.ones(p)
    if np.any(scales == 0):
        flat = [a for a, s in zip(assets, scales) if s == 0]
        raise ValueError(f"No price movement in this window for: {', '.join(flat)}.")
    x = x / scales

    cov = (x.T @ x) / (n - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)          # ascending for symmetric matrices
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], 0.0, None)    # tiny negatives are rounding noise
    eigvecs = eigvecs[:, order]

    # Eigenvectors are only defined up to sign; make each one's loadings sum positive
    # so PC1 reads as "the market moving up" and results are stable between runs.
    signs = np.where(eigvecs.sum(axis=0) < 0, -1.0, 1.0)
    eigvecs = eigvecs * signs

    scores = x @ eigvecs
    pcs = [f"PC{i + 1}" for i in range(p)]
    total = eigvals.sum()
    return PCAResult(
        assets=assets,
        standardized=standardize,
        n_obs=n,
        start=returns.index.min(),
        end=returns.index.max(),
        means=pd.Series(means, index=assets),
        scales=pd.Series(scales, index=assets),
        covariance=pd.DataFrame(cov, index=assets, columns=assets),
        eigenvalues=pd.Series(eigvals, index=pcs),
        explained=pd.Series(eigvals / total if total > 0 else np.zeros(p), index=pcs),
        loadings=pd.DataFrame(eigvecs, index=assets, columns=pcs),
        scores=pd.DataFrame(scores, index=returns.index, columns=pcs),
    )


def pca_from_frames(frames: dict[str, pd.DataFrame], standardize: bool = True) -> PCAResult:
    return run_pca(returns_matrix(frames), standardize=standardize)
