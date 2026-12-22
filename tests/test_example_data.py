import hashlib

import numpy as np
import pandas as pd
import pytest

from examples import etf_prices
from examples.etf_prices import ASSET_CLASSES, experiment, prepare_prices
from examples.quickstart import example_prices, study


def test_daily_adjusted_close_preparation_offline(tmp_path):
    x = example_prices().set_axis(list(ASSET_CLASSES), axis=1)
    x.index = x.index.tz_localize("America/New_York")
    x.iloc[20, 0] = np.nan
    raw = x.assign(Other=1.0)
    clean = prepare_prices(raw.iloc[::-1, ::-1])
    assert clean.index.is_monotonic_increasing and clean.index.tz is None
    assert list(clean.columns) == list(ASSET_CLASSES)
    np.testing.assert_allclose(clean, x)
    with pytest.raises(ValueError, match="no adjusted"):
        prepare_prices(raw.iloc[:0])
    with pytest.raises(ValueError, match="missing adjusted"):
        prepare_prices(raw.drop(columns=["IEF"]))
    with pytest.raises(ValueError, match="unique"):
        prepare_prices(pd.concat([raw, raw]))
    file = tmp_path / "prices.csv"
    clean.to_csv(file)
    with pytest.warns(UserWarning, match="missing market"):
        result = experiment(file).run(save=False)
    assert result.strategies["risk_budget"].status == "success"
    assert result.benchmark.status == "success"


def test_offline_price_example():
    run = study().run(save=False)
    assert run.performance.shape == (3, 6)
    assert run.manifest["input"]["type"] == "prices"
    assert run.benchmark.fills.fee.sum() > 0


def test_snapshot_integrity(monkeypatch):
    raw = b"Date,SPY,EFA,IEF\n2024-01-02,100,100,100\n"
    monkeypatch.setattr(etf_prices, "DIGEST", hashlib.sha256(raw).hexdigest())
    assert etf_prices.read_snapshot(raw).index[0] == pd.Timestamp("2024-01-02")
    with pytest.raises(ValueError, match="SHA-256"):
        etf_prices.read_snapshot(raw + b"more")
