# LG-Clust

This repository provides an installable, tested implementation of
local-geometry descriptors for classical clustering, together with the
reproducibility assets for the ACML paper.

It includes:

- exact k-nearest-neighbor local-geometry descriptors:
  - `LogLID`, the log of the Levina-Bickel local intrinsic dimensionality estimate;
  - `LogRK`, the log kth-nearest-neighbor radius;
  - `Joint`, the two-dimensional descriptor `(LogLID, LogRK)`;
- `LGKMeans`, a hard-clustering objective equivalent to k-means on
  `[x, sqrt(lambda_geo) g]`;
- `LGGMM`, a soft EM-GMM extension with a separate geometry likelihood and
  power-likelihood coupling;
- ACML-style synthetic dataset generators;
- scripts, tests, and paper result artifacts.

## Installation

```bash
cd lg_clust
python -m pip install -e ".[dev]"
```

## Quickstart

```bash
python examples/quickstart.py
```

or run the installed entry point:

```bash
lg-clust-demo --output-dir outputs/demo
```

Minimal Python usage:

```python
from lg_clust import LGKMeans, compute_geometry_descriptors, generate_synthetic_dataset

data = generate_synthetic_dataset("Shapes32D", random_state=0, n_per_cluster=500)
geometry = compute_geometry_descriptors(data.X, k=50, kind="joint")

model = LGKMeans(n_clusters=data.metadata["n_clusters"], lambda_geo=5.0, random_state=0)
labels = model.fit_predict(data.X, geometry=geometry)
```

## Reproduce Synthetic Runs

The synthetic runner regenerates the four ACML synthetic scenarios and writes
CSV summaries:

```bash
python experiments/run_synthetic_suite.py \
  --n-per-cluster 1000 \
  --seeds 0 1 2 3 4 \
  --output-dir outputs/synthetic_suite
```

For a faster smoke run:

```bash
python experiments/run_synthetic_suite.py \
  --datasets Shapes32D Triplet4D \
  --n-per-cluster 200 \
  --seeds 0 \
  --output-dir outputs/smoke
```

## Paper Artifacts

`paper_artifacts/` contains the ACML tables, selected figures, and summary CSVs
used to document the reported results. The empirical datasets in the paper are
public or external benchmark datasets; see `docs/datasets.md` for the dataset
inventory and sourcing notes.

## Repository Scope

The repository is structured as a reusable Python package with documented APIs,
tests, examples, reproducibility scripts, and selected paper artifacts. It keeps
the implementation focused on the methods studied in the paper: local-geometry
descriptor construction, `LGKMeans`, `LGGMM`, and the benchmark support needed
to validate them.

## Development Checks

```bash
pytest
python examples/quickstart.py
```
