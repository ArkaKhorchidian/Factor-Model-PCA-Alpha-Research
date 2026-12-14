"""performance_metrics / run_backtest must accept any scalar risk-free rate."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import run_backtest
from src.backtest.metrics import performance_metrics

R = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, 300),
              index=pd.bdate_range("2021-01-01", periods=300))


@pytest.mark.parametrize("rf", [0, 0.0, np.float32(0.0), np.int64(0)])
def test_scalar_risk_free(rf):
    m = performance_metrics(R, risk_free=rf)
    ref = performance_metrics(R, risk_free=0.0)
    assert m["sortino_ratio"] == pytest.approx(ref["sortino_ratio"])


def test_run_backtest_with_integer_risk_free():
    rng = np.random.default_rng(1)
    cols = [f"S{i}" for i in range(10)]
    w = pd.DataFrame(rng.normal(size=(300, 10)) / 10, index=R.index, columns=cols)
    r = pd.DataFrame(rng.normal(0, 0.01, (300, 10)), index=R.index, columns=cols)
    out = run_backtest(w, r, risk_free=0)
    assert np.isfinite(out["net_metrics"]["sharpe_ratio"])
