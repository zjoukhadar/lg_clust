"""Geometry descriptors used by the ACML paper.

The paper uses two deterministic pointwise descriptors computed from exact
Euclidean nearest-neighbor distances:

* ``LogLID``: the logarithm of the Levina-Bickel maximum-likelihood estimate of
  local intrinsic dimensionality.
* ``LogRK``: the logarithm of the kth nearest-neighbor radius.

The descriptors are computed once from the observed feature matrix and then kept
fixed while clustering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.neighbors import NearestNeighbors

GeometryKind = Literal["loglid", "logrk", "joint"]


@dataclass(frozen=True)
class GeometryDescriptors:
    """Container for local-geometry descriptors.

    Attributes
    ----------
    values:
        Descriptor matrix used by clustering, shape ``(n_samples, n_descriptors)``.
        These values are z-scored by default.
    names:
        Column names in ``values``.
    raw_lid:
        Untransformed pointwise LID estimates.
    log_lid:
        ``log(raw_lid)`` before optional standardization.
    log_rk:
        Logarithm of the kth nearest-neighbor radius before optional standardization.
    distances:
        Exact nearest-neighbor distances excluding the query point itself.
    indices:
        Neighbor indices corresponding to ``distances``.
    k:
        Effective number of neighbors. This is ``min(requested_k, n_samples - 1)``.
    """

    values: np.ndarray
    names: tuple[str, ...]
    raw_lid: np.ndarray
    log_lid: np.ndarray
    log_rk: np.ndarray
    distances: np.ndarray
    indices: np.ndarray
    k: int


def _as_2d_float_array(x: np.ndarray, *, name: str = "X") -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array; got shape {arr.shape!r}.")
    if arr.shape[0] < 3:
        raise ValueError(f"{name} must contain at least 3 samples.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values. Preprocess before clustering.")
    return arr


def zscore(values: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Column-wise z-score with a safe fallback for constant columns."""

    arr = np.asarray(values, dtype=np.float64)
    mean = np.mean(arr, axis=0, keepdims=True)
    std = np.std(arr, axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return (arr - mean) / std


def compute_knn_distances(
    X: np.ndarray,
    *,
    k: int = 100,
    algorithm: str = "auto",
    n_jobs: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact Euclidean k-nearest-neighbor distances excluding self."""

    X = _as_2d_float_array(X)
    requested_k = int(k)
    if requested_k <= 0:
        raise ValueError(f"k must be positive; got {k!r}.")
    k_eff = min(requested_k, X.shape[0] - 1)
    nn = NearestNeighbors(
        n_neighbors=k_eff + 1,
        algorithm=algorithm,
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nn.fit(X)
    distances, indices = nn.kneighbors(X, return_distance=True)

    # The first neighbor is the query point for exact self-query on the fitted set.
    distances = distances[:, 1 : k_eff + 1]
    indices = indices[:, 1 : k_eff + 1]
    return distances.astype(np.float64, copy=False), indices.astype(np.int64, copy=False), k_eff


def estimate_lid_mle(distances: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Estimate pointwise local intrinsic dimensionality from kNN distances.

    Parameters
    ----------
    distances:
        Sorted neighbor distances excluding the query point itself, shape
        ``(n_samples, k)``.
    eps:
        Lower bound used to avoid division by zero and logarithms of zero.
    """

    r = np.asarray(distances, dtype=np.float64)
    if r.ndim != 2 or r.shape[1] < 2:
        raise ValueError("distances must have shape (n_samples, k) with k >= 2.")
    r = np.maximum(r, eps)
    rk = r[:, [-1]]
    ratios = np.maximum(rk / r, 1.0)
    denom = np.mean(np.log(ratios), axis=1)
    lid = 1.0 / np.maximum(denom, eps)
    return lid.astype(np.float64, copy=False)


def compute_geometry_descriptors(
    X: np.ndarray,
    *,
    k: int = 100,
    kind: GeometryKind = "joint",
    standardize: bool = True,
    n_jobs: int | None = None,
    eps: float = 1e-12,
) -> GeometryDescriptors:
    """Compute ``LogLID``, ``LogRK``, or their joint descriptor."""

    X = _as_2d_float_array(X)
    kind_norm = str(kind).strip().lower()
    if kind_norm not in {"loglid", "logrk", "joint"}:
        raise ValueError("kind must be one of {'loglid', 'logrk', 'joint'}.")

    distances, indices, k_eff = compute_knn_distances(X, k=k, n_jobs=n_jobs)
    raw_lid = estimate_lid_mle(distances, eps=eps)
    log_lid = np.log(np.maximum(raw_lid, eps))
    log_rk = np.log(np.maximum(distances[:, -1], eps))

    if kind_norm == "loglid":
        values = log_lid[:, None]
        names = ("LogLID",)
    elif kind_norm == "logrk":
        values = log_rk[:, None]
        names = ("LogRK",)
    else:
        values = np.column_stack([log_lid, log_rk])
        names = ("LogLID", "LogRK")

    if standardize:
        values = zscore(values, eps=eps)

    return GeometryDescriptors(
        values=values.astype(np.float64, copy=False),
        names=names,
        raw_lid=raw_lid,
        log_lid=log_lid,
        log_rk=log_rk,
        distances=distances,
        indices=indices,
        k=k_eff,
    )
