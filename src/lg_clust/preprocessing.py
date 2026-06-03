"""Preprocessing helpers matching the paper protocol."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class PreprocessedData:
    """Result of the shared unsupervised preprocessing pipeline."""

    X: np.ndarray
    inlier_mask: np.ndarray
    pca_components: int


def preprocess_features(
    X: np.ndarray,
    *,
    max_pca_dim: int = 100,
    remove_outliers: bool = False,
    outlier_quantile: float = 0.999,
    random_state: int | None = 0,
) -> PreprocessedData:
    """Impute, z-score, optionally project by PCA, and optionally filter outliers.

    This function does not use labels. When ``remove_outliers`` is enabled, the
    robust Mahalanobis filter is fit on the PCA coordinates and removes only
    points beyond a strict chi-square cutoff.
    """

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2D; got shape {X_arr.shape!r}.")

    X_imp = SimpleImputer(strategy="median").fit_transform(X_arr)
    X_std = StandardScaler().fit_transform(X_imp)
    n_components = min(int(max_pca_dim), X_std.shape[1], X_std.shape[0] - 1)
    if n_components < X_std.shape[1]:
        X_proc = PCA(n_components=n_components, random_state=random_state).fit_transform(X_std)
    else:
        X_proc = X_std
        n_components = X_proc.shape[1]

    mask = np.ones(X_proc.shape[0], dtype=bool)
    if remove_outliers and X_proc.shape[0] > X_proc.shape[1] + 5:
        robust = MinCovDet(random_state=random_state).fit(X_proc)
        md2 = robust.mahalanobis(X_proc)
        cutoff = chi2.ppf(float(outlier_quantile), df=X_proc.shape[1])
        mask = np.isfinite(md2) & (md2 <= cutoff)
        X_proc = X_proc[mask]

    return PreprocessedData(X=X_proc.astype(np.float64, copy=False), inlier_mask=mask, pca_components=n_components)
