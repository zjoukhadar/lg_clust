"""Plot helpers for examples and paper-facing diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


def plot_pca_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    title: str,
    output: str | Path | None = None,
    max_points: int = 15000,
    random_state: int = 0,
) -> None:
    """Create a two-dimensional PCA scatter plot colored by labels."""

    X_arr = np.asarray(X, dtype=np.float64)
    y = np.asarray(labels)
    rng = np.random.default_rng(random_state)
    if X_arr.shape[0] > max_points:
        idx = rng.choice(X_arr.shape[0], size=max_points, replace=False)
        X_arr = X_arr[idx]
        y = y[idx]
    coords = PCA(n_components=2, random_state=random_state).fit_transform(X_arr)
    fig, ax = plt.subplots(figsize=(6.5, 5.0), constrained_layout=True)
    for value in np.unique(y):
        mask = y == value
        ax.scatter(coords[mask, 0], coords[mask, 1], s=8, alpha=0.55, label=str(value))
    ax.set_title(title)
    ax.set_xlabel("PCA-1")
    ax.set_ylabel("PCA-2")
    ax.legend(loc="best", frameon=False, fontsize=8)
    if output is None:
        plt.show()
    else:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=220)
    plt.close(fig)
