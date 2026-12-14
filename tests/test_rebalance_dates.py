"""Portfolios must rebalance every period, even when it ends on a weekend."""

import numpy as np
import pandas as pd

from src.backtest.engine import quintile_backtest
from src.backtest.portfolio import build_portfolio_weights, rebalance_dates

# 2020: Feb 29, May 31 and Oct 31 fall on weekends.
IDX = pd.bdate_range("2020-01-01", "2020-12-31")


def _signal(seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(len(IDX), 20)), index=IDX,
                        columns=[f"S{i}" for i in range(20)])


def test_rebalance_dates_are_trading_days():
    d = rebalance_dates(IDX, "ME")
    assert len(d) == 12
    assert d.isin(IDX).all()
    assert pd.Timestamp("2020-02-28") in d
    assert pd.Timestamp("2020-05-29") in d
    assert pd.Timestamp("2020-10-30") in d


def test_build_portfolio_weights_rebalances_every_month():
    w = build_portfolio_weights(_signal())
    changed = w.index[w.diff().abs().sum(axis=1) > 0]
    assert len(set(changed.to_period("M"))) == 12


def test_quintile_backtest_rebalances_every_month():
    sig = _signal()
    rets = pd.DataFrame(0.0, index=IDX, columns=sig.columns)
    # Give only the stock ranked top on Feb 28 a return in March; it is in Q5
    # only if the portfolio was re-formed at the end of February.
    top = sig.loc["2020-02-28"].idxmax()
    rets.loc["2020-03-02":"2020-03-31", top] = 0.01
    cum = quintile_backtest(sig, rets, n_quintiles=5)
    assert cum.loc["2020-03-31", "Q5"] > 1.0
