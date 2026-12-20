"""Linear targets and nonlinear inverse shrinkage for centered return panels.

See docs/shrinkage.md for normalizations, loss functions and references.
"""

from typing import Literal

import numpy as np

LinearMethod = Literal[
    "oas_extended",
    "lw_unknown_mean",
    "lw_diagonal",
    "lw_constant_correlation",
    "lw_constant_covariance",
    "lw_single_factor",
]
InverseMethod = Literal["qis", "lis", "gis"]


def _oas_extended(x: np.ndarray, sample: np.ndarray) -> tuple[np.ndarray, float]:
    """Experimental OAS with a fourth-cumulant correction (Lewis, 2026, Eqs. 18-20)."""
    t, p = x.shape
    target = np.eye(p) * (sample.trace() / p)
    # Substituting the sample cumulant cancels both trace terms except
    # for the squared distance to the scaled identity.
    fourth = np.mean(np.sum(x**2, axis=1) ** 2)
    numerator = (1 - 1 / p) * fourth - np.sum((sample - target) ** 2)
    return target, numerator / (t + 1 - 2 / p)


def _unknown_mean(x: np.ndarray, sample: np.ndarray) -> tuple[np.ndarray, float]:
    """Scaled identity and covariance estimation error from Oriol & Miot (2025)."""
    t, p = x.shape
    if t < 4:
        raise ValueError("lw_unknown_mean requires at least 4 observations")
    target = np.eye(p) * (sample.trace() / p)
    # Lemmas 4-10 simplified in ordinary (unnormalized) Frobenius units.
    # Both b² and the distance to the target have the same factor of p.
    row_norms = np.sum(x**2, axis=1)
    error = (
        row_norms @ row_norms
        - (t - 2) * (t + 1) / t * np.sum(sample**2)
        - (t - 1) / t * sample.trace() ** 2
    ) / ((t - 2) * (t - 3))
    return target, error


def _constant_covariance(x: np.ndarray, sample: np.ndarray) -> tuple[np.ndarray, float]:
    """Project onto matrices with a common variance and a common covariance."""
    n, p = len(x) - 1, x.shape[1]
    pairs = p * (p - 1)
    target = np.full_like(sample, (sample.sum() - sample.trace()) / pairs)
    np.fill_diagonal(target, sample.trace() / p)

    # Squared distance of each outer product from its two-parameter projection.
    # Orthogonality accounts for the estimation error shared with the target.
    diagonal_sum = np.sum(x**2, axis=1)
    off_diagonal_sum = x.sum(axis=1) ** 2 - diagonal_sum
    residual = (1 - 1 / p) * diagonal_sum**2 - off_diagonal_sum**2 / pairs
    error = (residual.sum() / n - np.sum((sample - target) ** 2)) / n
    return target, error


def _constant_correlation(x: np.ndarray, sample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Constant-correlation target and off-diagonal correction (Ledoit & Wolf, 2004)."""
    std = np.sqrt(sample.diagonal())
    active = np.count_nonzero(std)
    if active <= 2:
        # At most one distinct correlation. The target is already the sample.
        return sample, np.zeros_like(sample)
    inv = np.divide(1, std, out=np.zeros_like(std), where=std > 0)
    corr = sample * np.outer(inv, inv)
    np.fill_diagonal(corr, 0)
    average = np.clip(corr.sum() / (active * (active - 1)), -1 / (active - 1), 1)
    target = average * np.outer(std, std)
    np.fill_diagonal(target, sample.diagonal())
    # The two variance derivatives contribute equally when summed over i != j.
    theta = (x**3).T @ x / (len(x) - 1) - sample.diagonal()[:, None] * sample
    return target, average * np.outer(inv, std) * theta


def _single_factor(x: np.ndarray, sample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Single-index target and off-diagonal correction (Ledoit & Wolf, 2003)."""
    n = len(x) - 1
    factor = x.mean(axis=1)
    scale = np.linalg.norm(factor) / np.sqrt(n)
    if scale <= np.finfo(float).eps * np.sqrt(sample.trace()):
        raise ValueError("lw_single_factor requires a nonconstant equal-weight market return")
    # A unit-variance market proxy keeps the factor loadings in return units.
    products = x * (factor / scale)[:, None]
    loadings = products.sum(axis=0) / n
    target = np.outer(loadings, loadings)
    # Account for estimating both loadings and the market variance.
    cross = (x**2).T @ products / n - loadings[:, None] * sample
    market = products.T @ products / n - sample
    correction = 2 * cross * loadings - market * target
    np.fill_diagonal(target, sample.diagonal())
    return target, correction


def linear_shrinkage(x: np.ndarray, method: LinearMethod) -> tuple[np.ndarray, float]:
    """Estimate a target-specific intensity, clipped to a convex combination."""
    n = len(x) if method == "oas_extended" else len(x) - 1
    sample = x.T @ x / n
    if method == "oas_extended":
        target, error = _oas_extended(x, sample)
    elif method == "lw_unknown_mean":
        target, error = _unknown_mean(x, sample)
    elif x.shape[1] == 1 or not sample.any():
        return sample, 0.0
    elif method == "lw_constant_covariance":
        target, error = _constant_covariance(x, sample)
    else:
        # These three targets copy the sample diagonal. Only off-diagonal
        # estimation noise contributes to (pi - rho) / n.
        squares = x**2
        noise = squares.T @ squares / n - sample**2
        if method == "lw_diagonal":
            target = np.diag(sample.diagonal())
        elif method == "lw_constant_correlation":
            target, correction = _constant_correlation(x, sample)
            noise -= correction
        else:
            target, correction = _single_factor(x, sample)
            noise -= correction
        np.fill_diagonal(noise, 0)
        error = noise.sum() / n

    distance = np.sum((sample - target) ** 2)
    if distance <= np.finfo(float).eps ** 2 * np.sum(sample**2):
        return sample, 0.0
    intensity = float(np.clip(error / distance, 0, 1))
    return (1 - intensity) * sample + intensity * target, intensity


def _stein_kernel(values: np.ndarray, bandwidth: float) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed Stein shrinker and conjugate, Ledoit & Wolf (2022), Eqs. 4.13-14."""
    # Divide each kernel term by the squared j-th inverse eigenvalue.
    # Form ratios on blocks to limit temporary storage for large universes.
    theta = np.empty_like(values)
    conjugate = np.empty_like(values)
    block_size = 256
    for start in range(0, len(values), block_size):
        block = slice(start, start + block_size)
        gap = 1 - values / values[block, None]
        kernel = 1 / (gap**2 + bandwidth**2)
        theta[block] = (gap * kernel).mean(axis=1)
        conjugate[block] = bandwidth * kernel.mean(axis=1)
    return theta, conjugate


def inverse_shrinkage(x: np.ndarray, method: InverseMethod) -> np.ndarray:
    """Ledoit & Wolf (2022) LIS, GIS and trace-preserving QIS."""
    n, p = len(x) - 1, x.shape[1]
    if p > n and method != "qis":
        raise ValueError(f"{method} requires more observations than assets. Use qis for wide data")
    if p == 1:
        return x.T @ x / n

    # The right singular vectors diagonalize the sample covariance. The thin
    # SVD avoids constructing a basis for the null space when p > n.
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    rank = min(p, n)
    if s[rank - 1] <= s[0] * max(x.shape) * np.finfo(float).eps:
        raise ValueError(f"{method} requires centered returns of rank {rank}")
    values = s[:rank] ** 2 / n
    basis = vt[:rank].T
    c = p / n
    bandwidth = (min(c, 1 / c) ** 2 / p) ** 0.35
    theta, conjugate = _stein_kernel(values, bandwidth)

    null = 0.0
    if p > n:
        # Section 5 assigns a common variance to all p - n unseen directions.
        null = 1 / ((c - 1) * np.mean(1 / values))
        adjusted = values / (theta**2 + conjugate**2)
    else:
        # Eq. 4.12 as a sum of squares. GIS uses QIS before trace rescaling.
        adjusted = values / ((1 - c + c * theta) ** 2 + (c * conjugate) ** 2)
        if method != "qis":
            inverse = np.maximum((1 - c + 2 * c * theta) / values, 1 / values[0])
            adjusted = 1 / inverse if method == "lis" else np.sqrt(adjusted / inverse)
    if method == "qis":
        scale = values.sum() / (adjusted.sum() + (p - rank) * null)
        adjusted *= scale
        null *= scale

    covariance = (basis * (adjusted - null)) @ basis.T
    if p > n:
        covariance.flat[:: p + 1] += null
    return covariance
