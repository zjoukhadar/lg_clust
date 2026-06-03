"""Local-geometry augmented k-means."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.cluster import KMeans

from .descriptors import GeometryDescriptors, compute_geometry_descriptors

DescriptorKind = Literal["loglid", "logrk", "joint"]


def make_augmented_features(X: np.ndarray, geometry: np.ndarray, *, lambda_geo: float) -> np.ndarray:
    """Concatenate features with scaled geometry coordinates."""

    X_arr = np.asarray(X, dtype=np.float64)
    G = np.asarray(geometry, dtype=np.float64)
    if X_arr.ndim != 2 or G.ndim != 2:
        raise ValueError("X and geometry must be 2D arrays.")
    if X_arr.shape[0] != G.shape[0]:
        raise ValueError("X and geometry must have the same number of rows.")
    lam = float(lambda_geo)
    if lam < 0:
        raise ValueError("lambda_geo must be nonnegative.")
    if lam == 0:
        return X_arr.copy()
    return np.column_stack([X_arr, np.sqrt(lam) * G])


@dataclass
class LGKMeans:
    """Geometry-augmented k-means.

    The objective is ordinary k-means on ``[x, sqrt(lambda_geo) g]``, where ``g``
    is a fixed local-geometry descriptor. The fitted labels are therefore hard
    assignments under the joint feature/geometry distortion.
    """

    n_clusters: int
    descriptor: DescriptorKind = "joint"
    k_neighbors: int = 100
    lambda_geo: float = 5.0
    n_init: int = 10
    max_iter: int = 300
    tol: float = 1e-4
    random_state: int | None = None

    def fit(self, X: np.ndarray, geometry: np.ndarray | GeometryDescriptors | None = None) -> "LGKMeans":
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D; got shape {X_arr.shape!r}.")

        if geometry is None:
            descriptors = compute_geometry_descriptors(
                X_arr,
                k=self.k_neighbors,
                kind=self.descriptor,
            )
            G = descriptors.values
        elif isinstance(geometry, GeometryDescriptors):
            descriptors = geometry
            G = geometry.values
        else:
            descriptors = None
            G = np.asarray(geometry, dtype=np.float64)

        Z = make_augmented_features(X_arr, G, lambda_geo=self.lambda_geo)
        model = KMeans(
            n_clusters=int(self.n_clusters),
            init="k-means++",
            n_init=int(self.n_init),
            max_iter=int(self.max_iter),
            tol=float(self.tol),
            random_state=self.random_state,
        )
        model.fit(Z)

        d_x = X_arr.shape[1]
        self.model_ = model
        self.labels_ = model.labels_.astype(np.int64, copy=False)
        self.inertia_ = float(model.inertia_)
        self.cluster_centers_ = model.cluster_centers_[:, :d_x]
        if Z.shape[1] > d_x and self.lambda_geo > 0:
            self.geometry_centers_ = model.cluster_centers_[:, d_x:] / np.sqrt(float(self.lambda_geo))
        else:
            self.geometry_centers_ = np.zeros((int(self.n_clusters), G.shape[1]), dtype=np.float64)
        self.geometry_ = descriptors
        self.geometry_values_ = G
        self.augmented_features_ = Z
        return self

    def fit_predict(self, X: np.ndarray, geometry: np.ndarray | GeometryDescriptors | None = None) -> np.ndarray:
        """Fit the model and return hard cluster labels."""

        return self.fit(X, geometry=geometry).labels_

    def predict(self, X: np.ndarray, geometry: np.ndarray) -> np.ndarray:
        """Assign rows to the nearest learned augmented-space center.

        Clustering in the paper is transductive. For new data, pass geometry
        descriptors computed using the same convention as the fitted data.
        """

        if not hasattr(self, "model_"):
            raise RuntimeError("Model is not fitted.")
        Z = make_augmented_features(X, geometry, lambda_geo=self.lambda_geo)
        return self.model_.predict(Z).astype(np.int64, copy=False)
