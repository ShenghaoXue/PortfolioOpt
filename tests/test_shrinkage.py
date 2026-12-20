"""Regression and structural tests for covariance shrinkage."""

import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po

LINEAR = (
    "oas_extended",
    "lw_diagonal",
    "lw_constant_correlation",
    "lw_constant_covariance",
    "lw_single_factor",
    "lw_unknown_mean",
)
INVERSE = ("qis", "lis", "gis")


@pytest.fixture
def panel():
    return (
        pd.DataFrame(
            [
                [-2, 7, 13],
                [1, -2, 1],
                [-2, 0, -12],
                [15, -10, -1],
                [15, 1, 15],
                [-9, 11, -13],
                [-15, 5, -9],
                [-4, 11, 1],
                [13, 14, 12],
                [9, -5, 10],
            ],
            columns=["Z", "A", "M"],
            dtype=float,
        )
        / 1000
    )


@pytest.mark.parametrize("rows", [3, 10])
def test_default_ledoit_wolf_from_outer_products(panel, rows):
    # Direct quadratic-loss calculation, independent of the sklearn implementation.
    data = panel.iloc[:rows]
    centered = (data - data.mean()).to_numpy()
    products = np.array([np.outer(x, x) for x in centered])
    sample = products.mean(axis=0)
    target = np.eye(3) * np.trace(sample) / 3
    error = np.sum((products - sample) ** 2) / rows**2
    alpha = min(1, error / np.sum((sample - target) ** 2))
    fitted = po.estimate(data, periods_per_year=1)
    assert fitted.covariance_method == "ledoit_wolf"
    assert fitted.shrinkage_intensity == pytest.approx(alpha, abs=1e-12)
    np.testing.assert_allclose(fitted.covariance, (1 - alpha) * sample + alpha * target)


# Upper triangles from Michael Wolf's covShrinkage R implementation at
# e3478ca1f32bdd8fb4c4d6bb7fc1ef4bdebb63c1 on 1000 * panel, default centering.
# The reference functions are covDiag, covCor, cov2Para, covMarket, qis, lis and gis.
@pytest.mark.parametrize(
    "method, expected",
    [
        (
            "lw_diagonal",
            [109.655555556, -24.106265329, 53.763739486, 59.955555556, 0.048341441, 111.788888889],
        ),
        (
            "lw_constant_correlation",
            [109.655555556, -20.915891291, 54.395646151, 59.955555556, 2.221698303, 111.788888889],
        ),
        (
            "lw_constant_covariance",
            [105.694474359, -21.527749468, 59.032933558, 68.410673513, 3.461482577, 107.294852128],
        ),
        (
            "lw_single_factor",
            [109.655555556, -24.131691960, 74.746396069, 59.955555556, 2.870257459, 111.788888889],
        ),
        (
            "qis",
            [101.317871616, -27.076764701, 50.794120948, 74.550072037, 6.193597616, 105.532056346],
        ),
        (
            "lis",
            [104.179975120, -27.616205799, 52.313745967, 76.153384163, 5.992149089, 108.347074185],
        ),
        (
            "gis",
            [109.557421056, -29.160032586, 54.969658323, 80.347884405, 6.498982474, 114.026800610],
        ),
    ],
)
def test_wolf_reference(panel, method, expected):
    cov = po.estimate(panel, method=method, periods_per_year=1).covariance.to_numpy()
    np.testing.assert_allclose(cov[np.triu_indices(3)] * 1e6, expected, atol=1e-9, rtol=0)


@pytest.mark.parametrize("method", LINEAR)
def test_fitted_intensity_reconstructs_target_blend(panel, method):
    m = po.estimate(panel, method=method, periods_per_year=1)
    alpha = m.shrinkage_intensity
    assert 0 < alpha < 1
    sample = panel.cov(ddof=0 if method == "oas_extended" else 1).to_numpy()
    variances = np.diag(sample)
    if method == "oas_extended":
        target = np.eye(3) * variances.mean()
    elif method == "lw_unknown_mean":
        # Oriol & Miot (2025), Lemmas 4-10, evaluated before simplifying.
        assert alpha == pytest.approx(0.4403018690962583, abs=1e-12)
        target = np.eye(3) * variances.mean()
    elif method == "lw_diagonal":
        target = np.diag(variances)
    elif method == "lw_constant_covariance":
        target = np.full_like(sample, sample[np.triu_indices(3, 1)].mean())
        np.fill_diagonal(target, variances.mean())
    elif method == "lw_constant_correlation":
        average = panel.corr().to_numpy()[np.triu_indices(3, 1)].mean()
        target = average * np.sqrt(np.outer(variances, variances))
        np.fill_diagonal(target, variances)
    else:
        market = panel.mean(axis=1)
        betas = panel.apply(lambda column: column.cov(market) / market.var())
        target = np.outer(betas, betas) * market.var()
        np.fill_diagonal(target, variances)
    np.testing.assert_allclose(m.covariance, (1 - alpha) * sample + alpha * target)


def test_extended_oas_matches_cumulant_fixed_point(panel):
    # Independently iterate Lewis (2026), Eqs. 10-11, using Eq. 19 for the cumulant.
    t, p = panel.shape
    x = (panel - panel.mean()).to_numpy()
    sample = x.T @ x / t
    target = np.eye(p) * sample.trace() / p
    fourth = sum(np.outer(row**2, row**2).sum() for row in x) / t
    cumulant = fourth - sample.trace() ** 2 - 2 * np.trace(sample @ sample)
    estimated = sample
    for _ in range(100):
        cross = np.trace(estimated @ sample)
        trace2 = estimated.trace() ** 2
        numerator = (1 - 2 / p) * cross + trace2 + (1 - 1 / p) * cumulant
        alpha = numerator / (numerator + t * (cross - trace2 / p))
        estimated = (1 - alpha) * sample + alpha * target
    fitted = po.estimate(panel, method="oas_extended", periods_per_year=1)
    assert fitted.shrinkage_intensity == pytest.approx(alpha, abs=1e-12)
    np.testing.assert_allclose(fitted.covariance, estimated, atol=1e-16)


@pytest.mark.parametrize("method", LINEAR + INVERSE)
def test_labels_annualization_and_equivariance(panel, method):
    original = panel.copy()
    fitted = po.estimate(panel, method=method, periods_per_year=12)
    pd.testing.assert_frame_equal(panel, original)
    assert fitted.covariance_method == method
    assert fitted.assets.equals(panel.columns)
    np.testing.assert_allclose(fitted.expected_returns, panel.mean() * 12, atol=1e-15)
    transformed = panel[["A", "M", "Z"]] * 3 + [0.02, -0.01, 0.01]
    other = po.estimate(transformed, method=method, periods_per_year=1)
    np.testing.assert_allclose(
        other.covariance.loc[panel.columns, panel.columns], fitted.covariance * 9 / 12
    )
    if method in INVERSE:
        assert fitted.shrinkage_intensity is None
    if method not in ("lis", "gis"):
        ddof = 0 if method == "oas_extended" else 1
        assert np.trace(fitted.covariance) == pytest.approx(np.trace(panel.cov(ddof=ddof)) * 12)
    assert np.linalg.eigvalsh(fitted.covariance).min() > 0
    assert po.mean_variance(fitted).weights.sum() == pytest.approx(1)


def test_qis_wide_reference_and_null_space(panel):
    wide = pd.DataFrame(panel.iloc[:4].to_numpy().T, columns=list("ABCD"))
    m = po.estimate(wide, method="qis", periods_per_year=1)
    cov = m.covariance.to_numpy()
    expected = [
        66.590930964,
        -3.778023876,
        23.362908043,
        1.867228432,
        84.756127285,
        7.230869887,
        -5.041068423,
        51.665605796,
        12.198030174,
        58.654002622,
    ]
    np.testing.assert_allclose(cov[np.triu_indices(4)] * 1e6, expected, atol=1e-9, rtol=0)
    null_space = np.linalg.eigh(wide.cov())[1][:, :2]
    projected = null_space.T @ cov @ null_space
    assert projected[0, 0] > 0
    np.testing.assert_allclose(projected, projected[0, 0] * np.eye(2), atol=1e-16)
    assert np.trace(cov) == pytest.approx(np.trace(wide.cov()))
    assert po.risk_parity(m).weights.sum() == pytest.approx(1)


@pytest.mark.parametrize("method", INVERSE)
def test_inverse_rank_limits_and_rotation(panel, method):
    if method != "qis":
        with pytest.raises(ValueError, match="more observations"):
            po.estimate(panel.iloc[:3], method=method)
    with pytest.raises(ValueError, match="rank"):
        po.estimate(panel.assign(duplicate=panel.Z), method=method)
    # At equality p = T - 1, the centered sample can still have full rank.
    x = panel.iloc[:4]
    rotation = np.linalg.qr(np.random.default_rng(30).normal(size=(3, 3)))[0]
    rotated = pd.DataFrame(x.to_numpy() @ rotation, columns=x.columns)
    a = po.estimate(x, method=method)
    b = po.estimate(rotated, method=method)
    np.testing.assert_allclose(
        b.covariance, rotation.T @ a.covariance.to_numpy() @ rotation, atol=1e-14
    )


def test_constant_assets_and_degenerate_targets(panel):
    for method in LINEAR:
        flat = po.estimate(panel * 0 + 0.1, method=method)
        np.testing.assert_array_equal(flat.covariance, 0)
        assert flat.shrinkage_intensity == 0
    for method in ("lw_constant_correlation", "lw_diagonal", "lw_single_factor"):
        with_cash = po.estimate(panel.assign(Cash=0.1), method=method)
        np.testing.assert_array_equal(with_cash.covariance.Cash, 0)
        np.testing.assert_allclose(
            with_cash.covariance.loc[panel.columns, panel.columns],
            po.estimate(panel, method=method).covariance,
        )
    pair = panel[["Z", "M"]]
    same = po.estimate(pair, method="lw_constant_correlation")
    assert same.shrinkage_intensity == 0
    np.testing.assert_allclose(same.covariance, pair.cov() * 252)
    with pytest.raises(ValueError, match="market"):
        po.estimate(pd.DataFrame({"long": panel.Z, "short": -panel.Z}), method="lw_single_factor")


def test_unknown_mean_minimum_window_and_clipping(panel):
    with pytest.raises(ValueError, match="at least 4"):
        po.estimate(panel.iloc[:3], method="lw_unknown_mean")
    low = pd.DataFrame([[0, 1, 2], [3, 2, 0], [3, 2, 0], [0, 0, 2]], columns=panel.columns)
    high = pd.DataFrame([[3, 0, 4], [2, 2, 2], [3, 2, 0], [4, 2, 3]], columns=panel.columns)
    for data, weight in [(low, 0), (high, 1)]:
        fitted = po.estimate(data, method="lw_unknown_mean", periods_per_year=1)
        assert fitted.shrinkage_intensity == weight
        target = data.cov() if weight == 0 else np.eye(3) * data.var().mean()
        np.testing.assert_allclose(fitted.covariance, target, atol=1e-14)


def test_method_metadata(panel):
    two = po.estimate(panel.iloc[:2])
    assert 0 <= two.shrinkage_intensity <= 1
    external = po.Moments(two.expected_returns, two.covariance)
    assert external.covariance_method is None and external.shrinkage_intensity is None
    for fields in [
        {"shrinkage_intensity": -0.2},
        {"covariance_method": "unknown"},
        {"covariance_method": "qis", "shrinkage_intensity": 0.1},
    ]:
        with pytest.raises(ValueError):
            po.Moments(two.expected_returns, two.covariance, **fields)
