"""Evaluation utilities for paper experiments."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

from .descriptors import compute_geometry_descriptors
from .gmm import LGGMM
from .kmeans import LGKMeans


@dataclass(frozen=True)
class MethodResult:
    method: str
    ari: float
    seconds: float


def adjusted_rand(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Adjusted Rand Index as a float."""

    return float(adjusted_rand_score(np.asarray(y_true), np.asarray(y_pred)))


def run_core_methods(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_clusters: int,
    k_neighbors: int = 100,
    lambda_geo: float = 5.0,
    random_state: int = 0,
    include_spectral: bool = False,
) -> pd.DataFrame:
    """Run a compact set of baselines and local-geometry methods."""

    results: list[MethodResult] = []

    def timed(name: str, fn: Callable[[], np.ndarray]) -> None:
        start = perf_counter()
        labels = fn()
        elapsed = perf_counter() - start
        results.append(MethodResult(name, adjusted_rand(y, labels), elapsed))

    timed(
        "k-means",
        lambda: KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state).fit_predict(X),
    )
    timed(
        "EM-GMM",
        lambda: GaussianMixture(n_components=n_clusters, n_init=3, random_state=random_state)
        .fit(X)
        .predict(X),
    )
    timed(
        "Ward",
        lambda: AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(X),
    )
    if include_spectral and X.shape[0] <= 5000:
        timed(
            "Spectral",
            lambda: SpectralClustering(
                n_clusters=n_clusters,
                affinity="nearest_neighbors",
                n_neighbors=max(10, int(np.sqrt(X.shape[0]))),
                assign_labels="kmeans",
                random_state=random_state,
            ).fit_predict(X),
        )

    for descriptor in ("loglid", "logrk", "joint"):
        geometry = compute_geometry_descriptors(X, k=k_neighbors, kind=descriptor)
        label = {"loglid": "LogLID", "logrk": "LogRK", "joint": "Joint"}[descriptor]
        timed(
            f"LG-kM ({label})",
            lambda geometry=geometry: LGKMeans(
                n_clusters=n_clusters,
                descriptor=descriptor,  # type: ignore[arg-type]
                lambda_geo=lambda_geo,
                random_state=random_state,
                n_init=10,
            ).fit_predict(X, geometry=geometry),
        )
        timed(
            f"LG-GMM ({label}, init=LG-kM)",
            lambda geometry=geometry: LGGMM(
                n_components=n_clusters,
                descriptor=descriptor,  # type: ignore[arg-type]
                init="lgkm",
                lambda_geo=lambda_geo,
                random_state=random_state,
                max_iter=80,
                n_init=1,
            ).fit_predict(X, geometry=geometry),
        )

    return pd.DataFrame([r.__dict__ for r in results]).sort_values("ari", ascending=False)
