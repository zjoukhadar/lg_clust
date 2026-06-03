"""Synthetic benchmark datasets for local-geometry clustering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import numpy as np


@dataclass(frozen=True)
class SyntheticDataset:
    """Synthetic clustering dataset."""

    X: np.ndarray
    y: np.ndarray
    true_lid: np.ndarray
    name: str
    metadata: dict


@dataclass(frozen=True)
class ClusterSpec:
    n: int
    intrinsic_dim: int
    shape: str
    true_lid: int | None = None
    scale: float = 1.0


SyntheticName = Literal["Triplet4D", "Ladder20D", "Shapes32D", "IsoMix64D"]


def synthetic_suite_names() -> tuple[str, ...]:
    """Names of the ACML synthetic scenarios included in this package."""

    return ("Triplet4D", "Ladder20D", "Shapes32D", "IsoMix64D")


def generate_synthetic_dataset(
    name: SyntheticName | str,
    *,
    random_state: int = 0,
    n_per_cluster: int | None = None,
) -> SyntheticDataset:
    """Generate one ACML-style synthetic dataset."""

    name_norm = str(name)
    if name_norm == "Triplet4D":
        specs = [
            ClusterSpec(n_per_cluster or 2000, 1, "line"),
            ClusterSpec(n_per_cluster or 2000, 2, "disk"),
            ClusterSpec(n_per_cluster or 2000, 3, "ball"),
        ]
        return _generate(
            name_norm,
            specs,
            ambient_dim=4,
            random_state=random_state,
            center_mode="shared",
            covariance_match="logdet",
            noise_std=0.004,
            rotate="random",
        )
    if name_norm == "Ladder20D":
        specs = [
            ClusterSpec(n_per_cluster or 2500, 2, "hypercube"),
            ClusterSpec(n_per_cluster or 2500, 6, "hypercube"),
            ClusterSpec(n_per_cluster or 2500, 10, "hypercube"),
            ClusterSpec(n_per_cluster or 2500, 14, "hypercube"),
        ]
        return _generate(
            name_norm,
            specs,
            ambient_dim=20,
            random_state=random_state,
            center_mode="shared",
            covariance_match="trace",
            noise_std=0.002,
            rotate="random",
        )
    if name_norm == "Shapes32D":
        specs = [
            ClusterSpec(n_per_cluster or 2000, 2, "ring"),
            ClusterSpec(n_per_cluster or 2000, 2, "disk"),
            ClusterSpec(n_per_cluster or 2000, 1, "line"),
            ClusterSpec(n_per_cluster or 2000, 3, "gaussian"),
        ]
        return _generate(
            name_norm,
            specs,
            ambient_dim=32,
            random_state=random_state,
            center_mode="shared",
            covariance_match=None,
            noise_std=0.003,
            rotate="block2",
        )
    if name_norm == "IsoMix64D":
        specs = [
            ClusterSpec(n_per_cluster or 2500, 64, "circle_isomix", true_lid=10),
            ClusterSpec(n_per_cluster or 2500, 64, "disk_isomix", true_lid=22),
            ClusterSpec(n_per_cluster or 2500, 64, "annulus_isomix", true_lid=38),
            ClusterSpec(n_per_cluster or 2500, 64, "disk_isomix", true_lid=54),
        ]
        return _generate(
            name_norm,
            specs,
            ambient_dim=64,
            random_state=random_state,
            center_mode="shared",
            covariance_match=None,
            noise_std=0.002,
            rotate="block2",
        )
    raise ValueError(f"Unknown synthetic dataset {name!r}. Available: {synthetic_suite_names()}.")


def _generate(
    name: str,
    specs: Iterable[ClusterSpec],
    *,
    ambient_dim: int,
    random_state: int,
    center_mode: str,
    covariance_match: str | None,
    noise_std: float,
    rotate: str,
) -> SyntheticDataset:
    rng = np.random.default_rng(random_state)
    specs = tuple(specs)
    rotation = _rotation_matrix(rng, ambient_dim, mode=rotate)

    raw_blocks: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    true_lids: list[np.ndarray] = []
    covariances: list[np.ndarray] = []
    for cluster_id, spec in enumerate(specs):
        local = _sample_shape(rng, spec)
        block = np.zeros((spec.n, ambient_dim), dtype=np.float64)
        block[:, : spec.intrinsic_dim] = local * float(spec.scale)
        if ambient_dim > spec.intrinsic_dim and noise_std > 0:
            block[:, spec.intrinsic_dim :] = rng.normal(
                scale=noise_std,
                size=(spec.n, ambient_dim - spec.intrinsic_dim),
            )
        block = block @ rotation.T
        raw_blocks.append(block)
        labels.append(np.full(spec.n, cluster_id, dtype=np.int64))
        true_lids.append(np.full(spec.n, spec.true_lid or spec.intrinsic_dim, dtype=np.int64))
        covariances.append(np.cov(block, rowvar=False))

    if covariance_match is not None:
        raw_blocks = _match_covariances(raw_blocks, specs, mode=covariance_match, noise_floor=noise_std**2)

    if center_mode == "shared":
        centered = [block - block.mean(axis=0, keepdims=True) for block in raw_blocks]
    else:
        centered = raw_blocks

    X = np.vstack(centered)
    y = np.concatenate(labels)
    lid = np.concatenate(true_lids)
    perm = rng.permutation(X.shape[0])
    metadata = {
        "ambient_dim": ambient_dim,
        "n_clusters": len(specs),
        "intrinsic_dims": [spec.true_lid or spec.intrinsic_dim for spec in specs],
        "covariance_match": covariance_match or "none",
        "random_state": random_state,
    }
    return SyntheticDataset(X=X[perm], y=y[perm], true_lid=lid[perm], name=name, metadata=metadata)


def _sample_shape(rng: np.random.Generator, spec: ClusterSpec) -> np.ndarray:
    n, d = int(spec.n), int(spec.intrinsic_dim)
    if spec.shape == "gaussian":
        return rng.normal(size=(n, d))
    if spec.shape == "hypercube":
        return rng.uniform(-1.0, 1.0, size=(n, d))
    if spec.shape == "line":
        x = rng.uniform(-1.0, 1.0, size=(n, 1))
        return x if d == 1 else np.column_stack([x, np.zeros((n, d - 1))])
    if spec.shape == "disk":
        if d < 2:
            raise ValueError("disk requires intrinsic_dim >= 2.")
        radius = np.sqrt(rng.uniform(size=n))
        angle = rng.uniform(0.0, 2.0 * np.pi, size=n)
        xy = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
        return _pad(xy, d)
    if spec.shape == "ring":
        if d < 2:
            raise ValueError("ring requires intrinsic_dim >= 2.")
        radius = rng.normal(loc=1.0, scale=0.035, size=n)
        angle = rng.uniform(0.0, 2.0 * np.pi, size=n)
        xy = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
        return _pad(xy, d)
    if spec.shape == "ball":
        z = rng.normal(size=(n, d))
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        radii = rng.uniform(size=(n, 1)) ** (1.0 / d)
        return z * radii
    if spec.shape in {"circle_isomix", "disk_isomix", "annulus_isomix"}:
        return _sample_isomix(rng, spec)
    raise ValueError(f"Unknown synthetic shape {spec.shape!r}.")


def _sample_isomix(rng: np.random.Generator, spec: ClusterSpec) -> np.ndarray:
    n, d = int(spec.n), int(spec.intrinsic_dim)
    visible = "ring" if spec.shape == "circle_isomix" else "disk"
    if spec.shape == "annulus_isomix":
        visible = "ring"
    head = _sample_shape(rng, ClusterSpec(n=n, intrinsic_dim=2, shape=visible))
    tail_dim = max(1, int(spec.true_lid or d) - 2)
    tail_dim = min(tail_dim, max(1, d - 2))
    tail = np.zeros((n, d - 2), dtype=np.float64)
    n_subspaces = 8
    bases = [_orthonormal(rng, d - 2, tail_dim) for _ in range(n_subspaces)]
    offsets = rng.normal(size=(n_subspaces, d - 2))
    offsets /= np.maximum(np.linalg.norm(offsets, axis=1, keepdims=True), 1e-12)
    offsets *= 6.0
    choices = rng.integers(0, n_subspaces, size=n)
    for j, basis in enumerate(bases):
        mask = choices == j
        if np.any(mask):
            z = rng.normal(size=(int(mask.sum()), tail_dim))
            tail[mask] = z @ basis.T + offsets[j]
    tail = _whiten(tail)
    return np.column_stack([_whiten(head), tail])


def _pad(x: np.ndarray, d: int) -> np.ndarray:
    if x.shape[1] >= d:
        return x[:, :d]
    return np.column_stack([x, np.zeros((x.shape[0], d - x.shape[1]))])


def _whiten(x: np.ndarray) -> np.ndarray:
    x = x - np.mean(x, axis=0, keepdims=True)
    cov = np.cov(x, rowvar=False)
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 1e-10)
    return x @ evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T


def _orthonormal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(rows, cols)))
    return q[:, :cols]


def _rotation_matrix(rng: np.random.Generator, d: int, *, mode: str) -> np.ndarray:
    if mode == "block2" and d > 2:
        rotation = np.eye(d)
        rotation[2:, 2:] = _orthonormal(rng, d - 2, d - 2)
        return rotation
    return _orthonormal(rng, d, d)


def _sqrtm_psd(cov: np.ndarray, *, inverse: bool = False) -> np.ndarray:
    evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
    evals = np.maximum(evals, 1e-10)
    power = -0.5 if inverse else 0.5
    return evecs @ np.diag(evals**power) @ evecs.T


def _match_covariances(
    blocks: list[np.ndarray],
    specs: tuple[ClusterSpec, ...],
    *,
    mode: str,
    noise_floor: float,
) -> list[np.ndarray]:
    covs = [np.cov(block, rowvar=False) for block in blocks]
    d_ambient = blocks[0].shape[1]
    traces = [float(np.trace(cov)) for cov in covs]
    logdets = [float(np.sum(np.log(np.maximum(np.linalg.eigvalsh(cov), 1e-10)))) for cov in covs]
    trace_target = float(np.mean(traces))
    logdet_target = float(np.mean(logdets))
    out: list[np.ndarray] = []
    p = max(float(noise_floor), 1e-6)
    for block, cov, spec in zip(blocks, covs, specs, strict=True):
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evecs = evecs[:, order]
        dim = int(spec.true_lid or spec.intrinsic_dim)
        dim = min(max(1, dim), d_ambient)
        basis = evecs[:, :dim]
        pmat = basis @ basis.T
        pperp = np.eye(d_ambient) - pmat
        if mode == "trace":
            s = max((trace_target - (d_ambient - dim) * p) / dim, 1e-8)
        elif mode == "logdet":
            s = np.exp((logdet_target - (d_ambient - dim) * np.log(p)) / dim)
            s = max(float(s), 1e-8)
        else:
            raise ValueError("covariance_match must be 'trace', 'logdet', or None.")
        target = s * pmat + p * pperp
        target_sqrt = _sqrtm_psd(target)
        middle_inv = _sqrtm_psd(target_sqrt @ cov @ target_sqrt, inverse=True)
        transform = target_sqrt @ middle_inv @ target_sqrt
        out.append((block - block.mean(axis=0, keepdims=True)) @ transform)
    return out
