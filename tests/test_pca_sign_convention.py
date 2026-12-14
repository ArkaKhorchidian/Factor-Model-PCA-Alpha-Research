"""PC1 must follow the documented sign convention (positive loading sum)."""

import numpy as np
import pandas as pd

from src.factors.pca_factors import extract_pca_factors, pca_loadings


def _market_panel(neg_beta_stock: bool, seed: int = 0):
    rng = np.random.default_rng(seed)
    T, N = 400, 20
    market = rng.normal(0, 0.01, T)
    beta = np.ones(N)
    if neg_beta_stock:
        beta[0] = -3.0  # e.g. an inverse ETF: largest |loading|, negative
    rets = np.outer(market, beta) + rng.normal(0, 0.005, (T, N))
    idx = pd.bdate_range("2020-01-01", periods=T)
    cols = [f"S{i}" for i in range(N)]
    return pd.DataFrame(rets, index=idx, columns=cols), pd.Series(market, index=idx)


def test_pc1_tracks_market_with_inverse_stock():
    rets, market = _market_panel(neg_beta_stock=True)
    pcs = extract_pca_factors(rets, n_components=3, window=252)
    corr = np.corrcoef(pcs["PC1"], market.loc[pcs.index])[0, 1]
    assert corr > 0.9


def test_pc1_tracks_market_plain():
    rets, market = _market_panel(neg_beta_stock=False)
    pcs = extract_pca_factors(rets, n_components=3, window=252)
    assert np.corrcoef(pcs["PC1"], market.loc[pcs.index])[0, 1] > 0.9


def test_loadings_pc1_predominantly_positive():
    rets, _ = _market_panel(neg_beta_stock=True)
    load = pca_loadings(rets, n_components=3)
    assert load.loc["PC1"].sum() > 0
    assert (load.loc["PC1"] > 0).sum() == 19
