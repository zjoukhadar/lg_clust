"""Local-geometry augmented Gaussian mixture model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans

from .descriptors import GeometryDescriptors, compute_geometry_descriptors
from .kmeans import LGKMeans

DescriptorKind = Literal["loglid", "logrk", "joint"]
InitMode = Literal["kmeans", "lgkm"]


def _make_spd(cov: np.ndarray, *, reg_covar: float) -> np.ndarray:
    cov = np.asarray(cov, dtype=np.float64)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    floor = max(float(reg_covar), 1e-12)
    eigvals = np.maximum(eigvals, floor)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def _log_gaussian_full(X: np.ndarray, means: np.ndarray, covariances: np.ndarray) -> np.ndarray:
    n, d = X.shape
    k = means.shape[0]
    out = np.empty((n, k), dtype=np.float64)
    const = -0.5 * d * np.log(2.0 * np.pi)
    for j in range(k):
        cov = _make_spd(covariances[j], reg_covar=1e-10)
        try:
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            cov = _make_spd(cov, reg_covar=1e-6)
            chol = np.linalg.cholesky(cov)
        diff = X - means[j]
        solved = np.linalg.solve(chol, diff.T)
        quad = np.sum(solved * solved, axis=0)
        log_det = 2.0 * np.sum(np.log(np.diag(chol)))
        out[:, j] = const - 0.5 * (quad + log_det)
    return out


def _weighted_gaussian_params(
    X: np.ndarray,
    responsibilities: np.ndarray,
    *,
    reg_covar: float,
    target_shrinkage: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, d = X.shape
    weights = responsibilities.sum(axis=0) + 10.0 * np.finfo(np.float64).eps
    means = (responsibilities.T @ X) / weights[:, None]
    covariances = np.empty((responsibilities.shape[1], d, d), dtype=np.float64)
    for j in range(responsibilities.shape[1]):
        centered = X - means[j]
        scatter = (centered * responsibilities[:, [j]]).T @ centered
        cov = scatter / weights[j]
        if target_shrinkage is not None and d >= 2:
            cov = _trace_shrink_covariance(scatter, n_eff=weights[j], target_ratio=target_shrinkage)
        covariances[j] = _make_spd(cov, reg_covar=reg_covar)
    return weights / float(n), means, covariances


def _trace_shrink_covariance(scatter: np.ndarray, *, n_eff: float, target_ratio: float) -> np.ndarray:
    ratio = float(np.clip(target_ratio, 1e-6, 1.0))
    scatter = 0.5 * (scatter + scatter.T)
    evals, evecs = np.linalg.eigh(scatter)
    evals = np.maximum(evals, 0.0)
    sigma = evals / max(float(n_eff), 1e-12)
    trace_unreg = float(np.sum(sigma))
    if ratio >= 1.0 or trace_unreg <= 0.0:
        return evecs @ np.diag(sigma) @ evecs.T

    target = ratio * trace_unreg

    def trace_at(lam: float) -> float:
        vals = (-n_eff + np.sqrt(n_eff * n_eff + 8.0 * lam * n_eff * sigma)) / (4.0 * lam)
        return float(np.sum(vals))

    lo, hi = 1e-12, 1.0
    while trace_at(hi) > target:
        hi *= 2.0
        if hi > 1e18:
            break
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if trace_at(mid) > target:
            lo = mid
        else:
            hi = mid
    lam = hi
    shrunk = (-n_eff + np.sqrt(n_eff * n_eff + 8.0 * lam * n_eff * sigma)) / (4.0 * lam)
    return evecs @ np.diag(np.maximum(shrunk, 1e-12)) @ evecs.T


@dataclass
class LGGMM:
    """Gaussian mixture model with an auxiliary local-geometry likelihood."""

    n_components: int
    descriptor: DescriptorKind = "joint"
    k_neighbors: int = 100
    alpha_start: float | None = None
    auto_alpha: bool = True
    alpha_max: float = 200.0
    target_shrinkage: float | None = 0.2
    init: InitMode = "lgkm"
    lambda_geo: float = 5.0
    n_init: int = 1
    max_iter: int = 100
    tol: float = 1e-4
    reg_covar: float = 1e-6
    random_state: int | None = None

    def fit(self, X: np.ndarray, geometry: np.ndarray | GeometryDescriptors | None = None) -> "LGGMM":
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

        if G.ndim != 2 or G.shape[0] != X_arr.shape[0]:
            raise ValueError("geometry must have shape (n_samples, n_geometry_features).")

        rng = np.random.default_rng(self.random_state)
        best: dict[str, np.ndarray | float | int | list[float]] | None = None
        best_lower = -np.inf
        n_init = max(1, int(self.n_init))
        for restart in range(n_init):
            seed = None if self.random_state is None else int(rng.integers(0, 2**31 - 1))
            state = self._fit_one(X_arr, G, random_state=seed, restart=restart)
            if float(state["lower_bound"]) > best_lower:
                best_lower = float(state["lower_bound"])
                best = state

        if best is None:
            raise RuntimeError("LGGMM failed to fit.")

        self.weights_ = best["weights"]  # type: ignore[assignment]
        self.means_ = best["means_x"]  # type: ignore[assignment]
        self.covariances_ = best["covs_x"]  # type: ignore[assignment]
        self.geometry_means_ = best["means_g"]  # type: ignore[assignment]
        self.geometry_covariances_ = best["covs_g"]  # type: ignore[assignment]
        self.responsibilities_ = best["responsibilities"]  # type: ignore[assignment]
        self.labels_ = np.asarray(best["labels"], dtype=np.int64)
        self.lower_bound_ = float(best["lower_bound"])
        self.n_iter_ = int(best["n_iter"])
        self.alpha_ = float(best["alpha"])
        self.alpha_history_ = list(best["alpha_history"])  # type: ignore[arg-type]
        self.geometry_ = descriptors
        self.geometry_values_ = G
        return self

    def _fit_one(self, X: np.ndarray, G: np.ndarray, *, random_state: int | None, restart: int) -> dict:
        n, d = X.shape
        k = int(self.n_components)
        labels = self._initial_labels(X, G, random_state=random_state)
        resp = np.zeros((n, k), dtype=np.float64)
        resp[np.arange(n), labels] = 1.0

        weights, means_x, covs_x = _weighted_gaussian_params(X, resp, reg_covar=self.reg_covar)
        _, means_g, covs_g = _weighted_gaussian_params(
            G,
            resp,
            reg_covar=self.reg_covar,
            target_shrinkage=self.target_shrinkage,
        )

        alpha = float(self.alpha_start if self.alpha_start is not None else d)
        alpha = float(np.clip(alpha, 1e-8, self.alpha_max))
        a0, b0 = self._alpha_priors(X, G, weights, means_x, covs_x, means_g, covs_g)

        previous_lower = -np.inf
        alpha_history: list[float] = [alpha]
        for iteration in range(int(self.max_iter)):
            log_resp, lower_bound, log_pg = self._e_step(
                X,
                G,
                weights,
                means_x,
                covs_x,
                means_g,
                covs_g,
                alpha=alpha,
            )
            resp = np.exp(log_resp)
            if self.auto_alpha:
                sbar = float(np.mean(np.sum(resp * log_pg, axis=1)))
                denom = max(b0 - sbar, 1e-12)
                alpha = float(np.clip((a0 - 1.0) / denom, 1e-8, self.alpha_max))
                alpha_history.append(alpha)

            weights, means_x, covs_x = _weighted_gaussian_params(
                X,
                resp,
                reg_covar=self.reg_covar,
            )
            _, means_g, covs_g = _weighted_gaussian_params(
                G,
                resp,
                reg_covar=self.reg_covar,
                target_shrinkage=self.target_shrinkage,
            )

            if abs(lower_bound - previous_lower) <= float(self.tol) * max(1.0, abs(previous_lower)):
                break
            previous_lower = lower_bound

        log_resp, lower_bound, _ = self._e_step(
            X,
            G,
            weights,
            means_x,
            covs_x,
            means_g,
            covs_g,
            alpha=alpha,
        )
        resp = np.exp(log_resp)
        return {
            "weights": weights,
            "means_x": means_x,
            "covs_x": covs_x,
            "means_g": means_g,
            "covs_g": covs_g,
            "responsibilities": resp,
            "labels": np.argmax(resp, axis=1),
            "lower_bound": float(lower_bound),
            "n_iter": iteration + 1,
            "alpha": float(alpha),
            "alpha_history": alpha_history,
        }

    def _initial_labels(self, X: np.ndarray, G: np.ndarray, *, random_state: int | None) -> np.ndarray:
        if self.init == "lgkm":
            return LGKMeans(
                n_clusters=int(self.n_components),
                descriptor=self.descriptor,
                k_neighbors=self.k_neighbors,
                lambda_geo=self.lambda_geo,
                n_init=1,
                random_state=random_state,
            ).fit_predict(X, geometry=G)
        return KMeans(
            n_clusters=int(self.n_components),
            init="k-means++",
            n_init=1,
            random_state=random_state,
        ).fit_predict(X)

    def _alpha_priors(
        self,
        X: np.ndarray,
        G: np.ndarray,
        weights: np.ndarray,
        means_x: np.ndarray,
        covs_x: np.ndarray,
        means_g: np.ndarray,
        covs_g: np.ndarray,
    ) -> tuple[float, float]:
        _, _, log_pg = self._e_step(X, G, weights, means_x, covs_x, means_g, covs_g, alpha=1.0)
        log_px = _log_gaussian_full(X, means_x, covs_x)
        log_scores = np.log(np.maximum(weights, 1e-300))[None, :] + log_px + log_pg
        resp = np.exp(log_scores - logsumexp(log_scores, axis=1, keepdims=True))
        sbar = float(np.mean(np.sum(resp * log_pg, axis=1)))
        b0 = abs(sbar) if sbar < 0 else sbar + 1.0
        alpha_star = float(self.alpha_start if self.alpha_start is not None else X.shape[1])
        a0 = 1.0 + alpha_star * (b0 - sbar)
        return max(a0, 1.0 + 1e-8), max(b0, 1e-8)

    @staticmethod
    def _e_step(
        X: np.ndarray,
        G: np.ndarray,
        weights: np.ndarray,
        means_x: np.ndarray,
        covs_x: np.ndarray,
        means_g: np.ndarray,
        covs_g: np.ndarray,
        *,
        alpha: float,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        log_px = _log_gaussian_full(X, means_x, covs_x)
        log_pg = _log_gaussian_full(G, means_g, covs_g)
        log_scores = np.log(np.maximum(weights, 1e-300))[None, :] + log_px + float(alpha) * log_pg
        norm = logsumexp(log_scores, axis=1, keepdims=True)
        log_resp = log_scores - norm
        return log_resp, float(np.mean(norm)), log_pg

    def predict_proba(self, X: np.ndarray, geometry: np.ndarray) -> np.ndarray:
        """Return soft responsibilities for supplied feature and geometry rows."""

        if not hasattr(self, "weights_"):
            raise RuntimeError("Model is not fitted.")
        log_resp, _, _ = self._e_step(
            np.asarray(X, dtype=np.float64),
            np.asarray(geometry, dtype=np.float64),
            self.weights_,
            self.means_,
            self.covariances_,
            self.geometry_means_,
            self.geometry_covariances_,
            alpha=self.alpha_,
        )
        return np.exp(log_resp)

    def predict(self, X: np.ndarray, geometry: np.ndarray) -> np.ndarray:
        """Return maximum-responsibility labels for supplied rows."""

        return np.argmax(self.predict_proba(X, geometry), axis=1).astype(np.int64, copy=False)

    def fit_predict(self, X: np.ndarray, geometry: np.ndarray | GeometryDescriptors | None = None) -> np.ndarray:
        """Fit the model and return maximum-responsibility labels."""

        return self.fit(X, geometry=geometry).labels_
