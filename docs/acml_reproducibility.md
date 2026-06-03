# ACML Reproducibility Notes

This project supports the ACML paper with a compact implementation and clean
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
- `paper_artifacts/`: selected tables, figures, and CSV summaries from the
  ACML paper.

## What Is Not Included

The broader research workspace used experiment tracking, cluster-specific job
scripts, and many exploratory variants. Those are intentionally excluded from
this public project. The public implementation focuses on the methods and
benchmark support needed to understand and rerun the paper-facing experiments.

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

## Exact Reported Results

The exact reported tables are stored under `paper_artifacts/tables`. The
synthetic runner in this repository is intended for reproducible method checks;
minor numerical differences can occur across dependency versions and hardware.
