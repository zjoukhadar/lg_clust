#!/usr/bin/env python3
"""Run the ACML synthetic-suite experiments.

This script is intentionally lightweight. It regenerates the synthetic datasets,
runs the core baselines and local-geometry methods, and writes CSV summaries.
The paper tables in ``paper_artifacts`` contain the exact reported runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lg_clust.evaluation import run_core_methods
from lg_clust.synthetic import generate_synthetic_dataset, synthetic_suite_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(synthetic_suite_names()))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-per-cluster", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/synthetic_suite"))
    parser.add_argument("--include-spectral", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows: list[pd.DataFrame] = []
    for dataset_name in args.datasets:
        for seed in args.seeds:
            data = generate_synthetic_dataset(
                dataset_name,
                random_state=seed,
                n_per_cluster=args.n_per_cluster,
            )
            results = run_core_methods(
                data.X,
                data.y,
                n_clusters=int(data.metadata["n_clusters"]),
                k_neighbors=min(100, data.X.shape[0] - 1),
                random_state=seed,
                include_spectral=bool(args.include_spectral),
            )
            results.insert(0, "seed", seed)
            results.insert(0, "dataset", dataset_name)
            rows.append(results)

    all_results = pd.concat(rows, ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results.to_csv(args.output_dir / "synthetic_results.csv", index=False)
    summary = all_results.groupby(["dataset", "method"], as_index=False).agg(
        ari_mean=("ari", "mean"),
        ari_std=("ari", "std"),
        seconds_mean=("seconds", "mean"),
    )
    summary.to_csv(args.output_dir / "synthetic_summary.csv", index=False)
    print(summary.sort_values(["dataset", "ari_mean"], ascending=[True, False]).to_string(index=False))
    print(f"\nWrote {args.output_dir / 'synthetic_results.csv'}")
    print(f"Wrote {args.output_dir / 'synthetic_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
