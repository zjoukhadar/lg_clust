import numpy as np
from sklearn.metrics import adjusted_rand_score

from lg_clust import LGGMM, LGKMeans, compute_geometry_descriptors, generate_synthetic_dataset


def test_lgkmeans_runs_on_synthetic_dataset():
    data = generate_synthetic_dataset("Triplet4D", random_state=1, n_per_cluster=80)
    geometry = compute_geometry_descriptors(data.X, k=20, kind="joint")
    model = LGKMeans(
        n_clusters=data.metadata["n_clusters"],
        lambda_geo=5.0,
        random_state=1,
        n_init=2,
    )
    labels = model.fit_predict(data.X, geometry=geometry)
    assert labels.shape == data.y.shape
    assert set(np.unique(labels)) == set(range(data.metadata["n_clusters"]))
    assert np.isfinite(adjusted_rand_score(data.y, labels))


def test_lggmm_runs_and_returns_probabilities():
    data = generate_synthetic_dataset("Shapes32D", random_state=2, n_per_cluster=60)
    geometry = compute_geometry_descriptors(data.X, k=15, kind="joint")
    model = LGGMM(
        n_components=data.metadata["n_clusters"],
        init="lgkm",
        random_state=2,
        max_iter=10,
        n_init=1,
    )
    labels = model.fit_predict(data.X, geometry=geometry)
    proba = model.predict_proba(data.X, geometry.values)
    assert labels.shape == data.y.shape
    assert proba.shape == (data.X.shape[0], data.metadata["n_clusters"])
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
