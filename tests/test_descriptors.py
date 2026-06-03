import numpy as np

from lg_clust import compute_geometry_descriptors, estimate_lid_mle


def test_lid_estimator_returns_positive_values():
    distances = np.array([[1.0, 2.0, 4.0], [0.5, 1.0, 2.0]])
    lid = estimate_lid_mle(distances)
    assert lid.shape == (2,)
    assert np.all(lid > 0)


def test_joint_descriptors_have_expected_shape():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 5))
    desc = compute_geometry_descriptors(X, k=10, kind="joint")
    assert desc.values.shape == (80, 2)
    assert desc.names == ("LogLID", "LogRK")
    assert desc.distances.shape == (80, 10)
    assert np.all(np.isfinite(desc.values))
