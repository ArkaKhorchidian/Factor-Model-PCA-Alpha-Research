"""fetch_prices' parquet cache must work with the declared dependencies."""

import numpy as np
import pandas as pd

import src.data.loader as loader


def _fake_download(tickers, start, end, auto_adjust, progress, threads):
    idx = pd.date_range(start, periods=4, freq="B")
    cols = pd.MultiIndex.from_product([["Adj Close", "Close"], tickers])
    return pd.DataFrame(100 + np.arange(4 * len(cols), dtype=float).reshape(4, -1),
                        index=idx, columns=cols)


def test_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "_CACHE_DIR", tmp_path)
    monkeypatch.setattr(loader.yf, "download", _fake_download)

    first = loader.fetch_prices(["AAA", "BBB"], "2021-01-04", "2021-01-08")
    assert any(tmp_path.glob("*.parquet"))

    monkeypatch.setattr(loader.yf, "download", lambda *a, **k: 1 / 0)
    second = loader.fetch_prices(["AAA", "BBB"], "2021-01-04", "2021-01-08")
    pd.testing.assert_frame_equal(first, second, check_freq=False)

    rets = loader.fetch_returns(["AAA", "BBB"], "2021-01-04", "2021-01-08")
    assert rets.shape == (3, 2)
