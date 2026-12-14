"""Sortino must use the downside deviation, not the std of losing returns."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.metrics import sortino_ratio


def test_equal_sized_losses_give_finite_ratio():
    r = pd.Series([0.02, -0.01] * 126)
    sr = sortino_ratio(r)
    # mean 0.005, DD = sqrt(0.5 * 0.01^2)
    expected = 0.005 / np.sqrt(0.5 * 0.01**2) * np.sqrt(252)
    assert np.isfinite(sr)
    assert sr == pytest.approx(expected, rel=1e-12)


def test_rare_large_losses_are_penalised():
    # Two -5% days in 202: the downside is large and must lower the ratio
    # relative to the same mean with many tiny losses.
    rare_big = pd.Series(np.r_[[0.01] * 200, [-0.05] * 2])
    many_small = pd.Series(np.r_[[0.0105] * 101, [-0.0003] * 101])
    assert np.isfinite(sortino_ratio(rare_big))
    assert sortino_ratio(rare_big) < sortino_ratio(many_small)


def test_no_losses_is_nan():
    assert np.isnan(sortino_ratio(pd.Series([0.001] * 50)))
