"""FF loaders must handle the PeriodIndex that pandas-datareader returns."""

import numpy as np
import pandas as pd
import pytest

import src.data.ff_factors as ff
import src.data.loader as loader


def _fake_reader(freq):
    def reader(dataset, source, start, end):
        assert source == "famafrench"
        if freq == "D":
            idx = pd.period_range("2023-01-03", periods=4, freq="D")
        else:
            idx = pd.period_range("2023-01", periods=3, freq="M")
        cols = ["Mkt-RF", "SMB", "HML", "RF"]
        data = np.arange(len(idx) * len(cols), dtype=float).reshape(len(idx), -1)
        # pandas-datareader returns {0: table, ..., "DESCR": str}
        return {0: pd.DataFrame(data, index=idx, columns=cols), "DESCR": ""}
    return reader


def test_daily_ff3(monkeypatch):
    monkeypatch.setattr(ff.web, "DataReader", _fake_reader("D"))
    df = ff.load_ff3("2023-01-01", "2023-01-31", frequency="daily")
    assert isinstance(df.index, pd.DatetimeIndex)
    assert list(df.index) == list(pd.date_range("2023-01-03", periods=4, freq="D"))
    assert df.iloc[0, 0] == pytest.approx(0.0)
    assert df.iloc[1, 0] == pytest.approx(0.04)  # percent -> decimal


def test_monthly_ff3_stamped_at_month_end(monkeypatch):
    monkeypatch.setattr(ff.web, "DataReader", _fake_reader("M"))
    df = ff.load_ff3("2023-01-01", "2023-03-31", frequency="monthly")
    assert list(df.index) == [pd.Timestamp("2023-01-31"),
                              pd.Timestamp("2023-02-28"),
                              pd.Timestamp("2023-03-31")]


def test_risk_free_uses_famafrench(monkeypatch):
    import pandas_datareader.data as web

    monkeypatch.setattr(web, "DataReader", _fake_reader("D"))
    monkeypatch.setattr(loader, "fetch_prices",
                        lambda *a, **k: pytest.fail("fell back to ^IRX"))
    rf = loader.load_risk_free_rate("2023-01-01", "2023-01-31")
    assert isinstance(rf.index, pd.DatetimeIndex)
    assert rf.iloc[0] == pytest.approx(0.03)
