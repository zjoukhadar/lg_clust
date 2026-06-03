"""Command-line entry points."""

from __future__ import annotations

import argparse
from pathlib import Path

from .evaluation import run_core_methods
from .plotting import plot_pca_clusters
from .synthetic import generate_synthetic_dataset, synthetic_suite_names


def demo_main() -> int:
    parser = argparse.ArgumentParser(description="Run a small LG-kM demo on Shapes32D.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--n-per-cluster", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = generate_synthetic_dataset(
        "Shapes32D",
        random_state=args.seed,
        n_per_cluster=args.n_per_cluster,
    )
    table = run_core_methods(
        data.X,
        data.y,
        n_clusters=data.metadata["n_clusters"],
        k_neighbors=min(100, data.X.shape[0] - 1),
        random_state=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "demo_results.csv", index=False)
    plot_pca_clusters(data.X, data.y, title="Shapes32D ground truth", output=args.output_dir / "ground_truth.png")
    print(table.to_string(index=False))
    print(f"\nWrote outputs to {args.output_dir}")
    return 0


def synthetic_main() -> int:
    parser = argparse.ArgumentParser(description="Run the ACML synthetic-suite methods.")
    parser.add_argument("--datasets", nargs="+", default=list(synthetic_suite_names()))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-per-cluster", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/synthetic_suite"))
    parser.add_argument("--include-spectral", action="store_true")
    args = parser.parse_args()

    rows = []
    for dataset_name in args.datasets:
        for seed in args.seeds:
            data = generate_synthetic_dataset(
                dataset_name,
                random_state=seed,
                n_per_cluster=args.n_per_cluster,
            )
            table = run_core_methods(
                data.X,
                data.y,
                n_clusters=data.metadata["n_clusters"],
                k_neighbors=min(100, data.X.shape[0] - 1),
                random_state=seed,
                include_spectral=args.include_spectral,
            )
            table.insert(0, "seed", seed)
            table.insert(0, "dataset", dataset_name)
            rows.append(table)

    out = __import__("pandas").concat(rows, ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_dir / "synthetic_results.csv", index=False)
    summary = out.groupby(["dataset", "method"], as_index=False).agg(
        ari_mean=("ari", "mean"),
        ari_std=("ari", "std"),
        seconds_mean=("seconds", "mean"),
    )
    summary.to_csv(args.output_dir / "synthetic_summary.csv", index=False)
    print(summary.sort_values(["dataset", "ari_mean"], ascending=[True, False]).to_string(index=False))
    print(f"\nWrote outputs to {args.output_dir}")
    return 0
