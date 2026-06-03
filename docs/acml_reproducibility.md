# ACML Reproducibility Notes

This project supports the ACML paper with a reusable implementation and a clear
experiment surface.

## What Is Included

- `src/lg_clust/descriptors.py`: exact kNN, `LogLID`, `LogRK`, and `Joint`
  descriptor construction.
- `src/lg_clust/kmeans.py`: `LGKMeans`, the hard-clustering objective used as
  the default pipeline.
- `src/lg_clust/gmm.py`: `LGGMM`, the soft probabilistic extension.
- `src/lg_clust/synthetic.py`: generators for `Triplet4D`, `Ladder20D`,
  `Shapes32D`, and `IsoMix64D`.
- `experiments/run_synthetic_suite.py`: reproducible synthetic-suite runner.
- `experiments/run_csv_dataset.py`: CSV-based runner for empirical datasets
  after the user has downloaded or prepared the data.

## Repository Scope

The repository is organized around the production API and reproducibility path:
descriptor computation, `LGKMeans`, `LGGMM`, synthetic benchmark generation,
tests, examples, and dataset-level experiment scripts. Infrastructure-specific
tracking state and cluster job scripts are outside this package because they are
not required to run or validate the methods.

## Protocol Summary

For each dataset, the paper uses a full-transductive clustering protocol:

1. Fit preprocessing on the full point set being clustered.
2. Compute exact full-dataset kNN descriptors with `k_neighbors=100`.
3. Fit clustering methods with the externally specified target number of
   clusters `K`.
4. Use reference labels only after fitting to compute ARI.

For `LGKMeans`, the default paper setting is `descriptor="joint"` and
`lambda_geo=5.0`. For `LGGMM`, the default uses `descriptor="joint"`,
`init="lgkm"`, and geometry-covariance trace shrinkage `target_shrinkage=0.2`.

## Replication Path

Run `experiments/run_synthetic_suite.py` to regenerate the synthetic-suite
checks. For empirical datasets, prepare a CSV with one label column and numeric
feature columns, then run `experiments/run_csv_dataset.py`. Minor numerical
differences can occur across dependency versions and hardware, especially for
random restarts and mixture-model optimization.
