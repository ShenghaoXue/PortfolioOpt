"""Validation shared by the forecasts, optimizers and trading simulator."""

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
import pandas as pd

Vector = pd.Series | Mapping[str, float]

# Pandas 3.1 made exact round-trip decoding the default and deprecated the flag.
CSV_OPTIONS = (
    {"float_precision": "round_trip"}
    if tuple(int(n) for n in pd.__version__.split(".")[:2]) < (3, 1)
    else {}
)


class OptimizationError(RuntimeError):
    """No numerically reliable allocation was found."""

    def __init__(
        self, message: str, *, check: str = "allocation", solver_status: str | None = None
    ):
        super().__init__(message)
        self.check = check
        self.solver_status = solver_status


def scalar(value: float, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return float(value)


def positive(value: float, name: str) -> float:
    if scalar(value, name) <= 0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def integer(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def labels(index: pd.Index, name: str = "assets") -> None:
    if (
        index.empty
        or not index.is_unique
        or any(not isinstance(k, str) or not k.strip() for k in index)
    ):
        raise ValueError(f"{name} must be unique, nonempty string labels")


def numeric(data: pd.Series | pd.DataFrame, name: str) -> np.ndarray:
    types = [data.dtype] if isinstance(data, pd.Series) else data.dtypes
    if any(
        not pd.api.types.is_numeric_dtype(t)
        or pd.api.types.is_bool_dtype(t)
        or pd.api.types.is_complex_dtype(t)
        for t in types
    ):
        raise ValueError(f"{name} must contain real numeric values")
    result = data.to_numpy(dtype=float, na_value=np.nan, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains missing or infinite values")
    return result


def observations(data: pd.DataFrame, *, min_rows: int = 2) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame) or len(data) < min_rows:
        raise ValueError(f"expected a pandas DataFrame with at least {min_rows} rows")
    labels(data.columns)
    if not data.index.is_unique or not data.index.is_monotonic_increasing or data.index.hasnans:
        raise ValueError("observations must have a unique, increasing index with no missing labels")
    return pd.DataFrame(numeric(data, "observations"), index=data.index, columns=data.columns)


def align(values: Vector, assets: pd.Index, name: str, *, fill: float | None = None) -> np.ndarray:
    if isinstance(values, Mapping):
        values = pd.Series(dict(values))
    if not isinstance(values, pd.Series) or not values.index.is_unique:
        raise ValueError(f"{name} requires a Series or mapping with unique labels")
    if not values.index.isin(assets).all() or (fill is None and len(values) != len(assets)):
        raise ValueError(f"{name} labels do not match assets {list(assets)}")
    return numeric(values.reindex(assets, fill_value=fill), name)


def weights(values: Vector, assets: pd.Index, name: str) -> np.ndarray:
    w = align(values, assets, name)
    if not np.isclose(w.sum(), 1.0, atol=1e-7, rtol=0):
        raise ValueError(f"{name} must sum to one")
    if w.min() < 0:
        raise ValueError(f"{name} must be nonnegative")
    return w


def covariance_array(frame: pd.DataFrame, assets: pd.Index, name: str = "covariance") -> np.ndarray:
    if not isinstance(frame, pd.DataFrame) or any(
        not idx.is_unique or len(idx) != len(assets) or not idx.isin(assets).all()
        for idx in (frame.columns, frame.index)
    ):
        raise ValueError(f"{name} must be a square DataFrame with matching labels")
    matrix = numeric(frame.loc[assets, assets], name)
    tolerance = max(np.max(np.abs(matrix)), np.finfo(float).tiny) * 1e-10
    if np.max(np.abs(matrix - matrix.T)) > tolerance:
        raise ValueError(f"{name} must be symmetric")
    matrix = (matrix + matrix.T) / 2
    eigenvalues, vectors = np.linalg.eigh(matrix)
    if eigenvalues[0] < -tolerance:
        raise ValueError(f"{name} must be positive semidefinite")
    if eigenvalues[0] < 0:
        matrix = (vectors * eigenvalues.clip(min=0)) @ vectors.T
    return matrix


def risk_root(matrix: np.ndarray) -> np.ndarray:
    """Return R satisfying R.T @ R = matrix, including on a singular boundary."""
    values, vectors = np.linalg.eigh(matrix)
    return np.sqrt(values.clip(min=0))[:, None] * vectors.T
