import numpy as np
import pytest

from examples.shrinkage import METHODS, simulate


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
