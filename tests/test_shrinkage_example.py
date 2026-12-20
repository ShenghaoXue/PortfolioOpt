import numpy as np
import pytest
from scipy.stats import multivariate_normal

from examples.shrinkage import METHODS, historical, simulate


def test_paired_simulation_and_rotated_spectrum():
    results = simulate(trials=3).sort_index()
    assert np.isfinite(results).all().all()
    assert set(results.loc["Gaussian", 120].index) == set(METHODS)
    assert set(results.loc["Gaussian", 36].index) == set(METHODS) - {"lis", "gis"}
    for method in ("sample", "ledoit_wolf", "oas", "oas_extended", "lw_unknown_mean", "qis"):
        np.testing.assert_allclose(
            results.loc[("Gaussian", 36, method)],
            results.loc[("Rotated Gaussian", 36, method)],
            atol=1e-14,
        )
    assert results.loc[("Student-t", 36, "ledoit_wolf"), "paired_mcse"] == 0
    with pytest.raises(ValueError, match="two trials"):
        simulate(trials=1)


def test_historical_score_uses_only_earned_periods(history):
    # Two trades. The last holding interval contains just one return.
    data = history.iloc[:65]
    report = historical(data)
    assert (report.months == 4).all()
    assert (report.decisions == 2).all()
    scores = []
    for start in (0, 3):
        window = data.iloc[start : start + 60]
        future = data.iloc[start + 61 : start + 64]
        log_pdf = multivariate_normal.logpdf(future, mean=window.mean(), cov=window.cov())
        scores.extend(np.atleast_1d(-log_pdf) - 0.5 * data.shape[1] * np.log(2 * np.pi))
    assert report.loc["sample", "log_loss"] == pytest.approx(np.mean(scores))
    assert report.loc["sample", "log_loss_vs_sample"] == 0
    assert np.isnan(report.loc["qis", "mean_intensity"])
    assert 0 <= report.loc["ledoit_wolf", "mean_intensity"] <= 1
