import numpy as np

from lg_clust import generate_synthetic_dataset, synthetic_suite_names


def test_all_synthetic_scenarios_generate():
    for name in synthetic_suite_names():
        data = generate_synthetic_dataset(name, random_state=0, n_per_cluster=30)
        assert data.X.ndim == 2
        assert data.y.shape[0] == data.X.shape[0]
        assert data.true_lid.shape[0] == data.X.shape[0]
        assert len(np.unique(data.y)) == data.metadata["n_clusters"]
