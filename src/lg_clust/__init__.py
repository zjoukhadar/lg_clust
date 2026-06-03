"""Local-geometry descriptors for classical clustering."""

from .descriptors import GeometryDescriptors, compute_geometry_descriptors, estimate_lid_mle
from .gmm import LGGMM
from .kmeans import LGKMeans, make_augmented_features
from .synthetic import SyntheticDataset, generate_synthetic_dataset, synthetic_suite_names

__all__ = [
    "GeometryDescriptors",
    "LGGMM",
    "LGKMeans",
    "SyntheticDataset",
    "compute_geometry_descriptors",
    "estimate_lid_mle",
    "generate_synthetic_dataset",
    "make_augmented_features",
    "synthetic_suite_names",
]
