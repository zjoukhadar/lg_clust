"""Minimal example for LG-kM and LG-GMM."""

from __future__ import annotations

from sklearn.metrics import adjusted_rand_score

from lg_clust import LGGMM, LGKMeans, compute_geometry_descriptors, generate_synthetic_dataset


def main() -> int:
    data = generate_synthetic_dataset("Shapes32D", random_state=0, n_per_cluster=500)
    geometry = compute_geometry_descriptors(data.X, k=50, kind="joint")

    lgkm = LGKMeans(
        n_clusters=data.metadata["n_clusters"],
        lambda_geo=5.0,
        random_state=0,
    )
    labels_km = lgkm.fit_predict(data.X, geometry=geometry)

    lggmm = LGGMM(
        n_components=data.metadata["n_clusters"],
        init="lgkm",
        random_state=0,
        max_iter=50,
    )
    labels_gmm = lggmm.fit_predict(data.X, geometry=geometry)

    print(f"LG-kM ARI:  {adjusted_rand_score(data.y, labels_km):.3f}")
    print(f"LG-GMM ARI: {adjusted_rand_score(data.y, labels_gmm):.3f}")
    print(f"LG-GMM final alpha: {lggmm.alpha_:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
