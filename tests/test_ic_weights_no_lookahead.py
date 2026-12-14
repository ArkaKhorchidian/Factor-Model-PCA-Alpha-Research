"""IC-weighted composite on date t must not depend on returns after t."""

import numpy as np
import pandas as pd
import pytest

from src.factors.combine import ic_weighted_combination


@pytest.fixture
def panel():
    rng = np.random.default_rng(0)
    T, N = 120, 12
    idx = pd.bdate_range("2021-01-01", periods=T)
    cols = [f"S{i}" for i in range(N)]
    sig_a = pd.DataFrame(rng.normal(size=(T, N)), index=idx, columns=cols)
    sig_b = pd.DataFrame(rng.normal(size=(T, N)), index=idx, columns=cols)
    fwd = pd.DataFrame(rng.normal(0, 0.01, (T, N)), index=idx, columns=cols)
    return {"a": sig_a, "b": sig_b}, fwd


@pytest.mark.parametrize("cut", [80, 100])
def test_composite_ignores_future_returns(panel, cut):
    signals, fwd = panel
    base = ic_weighted_combination(signals, fwd, ic_lookback=100)

    # Replace every forward return from row `cut` on.  fwd row s is the return
    # realised after s, so nothing up to and including row `cut` is knowable.
    altered = fwd.copy()
    altered.iloc[cut:] = -signals["a"].iloc[cut:].to_numpy() * 0.05
    alt = ic_weighted_combination(signals, altered, ic_lookback=100)

    pd.testing.assert_frame_equal(base.iloc[: cut + 1], alt.iloc[: cut + 1])


def test_horizon_lags_weights(panel):
    signals, fwd = panel
    altered = fwd.copy()
    altered.iloc[95:] = -fwd.iloc[95:]
    base = ic_weighted_combination(signals, fwd, ic_lookback=100, horizon=5)
    alt = ic_weighted_combination(signals, altered, ic_lookback=100, horizon=5)
    # With 5-period forward returns, IC dated s is known at s+5.
    pd.testing.assert_frame_equal(base.iloc[: 95 + 5], alt.iloc[: 95 + 5])
