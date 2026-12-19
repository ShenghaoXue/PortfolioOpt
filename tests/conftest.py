import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po


@pytest.fixture
def diagonal():
    labels = list("ABC")
    return po.Moments(
        pd.Series([0.05, 0.09, 0.12], index=labels),
        pd.DataFrame(np.diag([0.01, 0.04, 0.09]), index=labels, columns=labels),
        12,
    )


@pytest.fixture
def history():
    rng = np.random.default_rng(231)
    common = rng.normal(0, 0.01, (260, 1))
    shocks = rng.normal(0.0004, [0.01, 0.015, 0.022, 0.03], (260, 4))
    return pd.DataFrame(
        shocks + common,
        index=pd.bdate_range("2018-01-02", periods=len(shocks)),
        columns=["Growth", "Value", "Credit", "Gold"],
    )
