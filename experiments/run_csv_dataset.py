#!/usr/bin/env python3
"""Run LG-Clust methods on a labeled CSV dataset.

Labels are used only for final ARI evaluation. All preprocessing, descriptor
construction, and clustering are unsupervised.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lg_clust.evaluation import run_core_methods
from lg_clust.preprocessing import preprocess_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="Input CSV file.")
    parser.add_argument("--label-column", required=True, help="Column containing evaluation labels.")
    parser.add_argument(
        "--feature-columns",
        nargs="*",
        default=None,
        help="Feature columns. Defaults to all numeric columns except the label column.",
    )
    parser.add_argument("--clusters", type=int, default=None, help="Target K. Defaults to number of labels.")
    parser.add_argument("--k-neighbors", type=int, default=100, help="kNN size for LogLID/LogRK.")
    parser.add_argument("--lambda-geo", type=float, default=5.0, help="LG-kM geometry weight.")
    parser.add_argument("--max-pca-dim", type=int, default=100, help="Maximum PCA dimension.")
    parser.add_argument("--remove-outliers", action="store_true", help="Apply robust Mahalanobis filtering.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/csv_dataset"))
    parser.add_argument("--include-spectral", action="store_true")
    return parser.parse_args()


def _select_features(df: pd.DataFrame, label_column: str, feature_columns: list[str] | None) -> list[str]:
    if feature_columns:
        missing = [col for col in feature_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Feature columns not found: {missing}")
        return list(feature_columns)
    numeric = [
        col
        for col in df.select_dtypes(include=[np.number]).columns
        if col != label_column
    ]
    if not numeric:
        raise ValueError("No numeric feature columns found. Pass --feature-columns explicitly.")
    return numeric


def main() -> int:
    args = parse_args()
    df = pd.read_csv(args.csv)
    if args.label_column not in df.columns:
        raise ValueError(f"Label column {args.label_column!r} not found in {args.csv}.")

    feature_columns = _select_features(df, args.label_column, args.feature_columns)
    labels_raw = df[args.label_column].to_numpy()
    y, label_values = pd.factorize(labels_raw, sort=True)
    X_raw = df[feature_columns].to_numpy(dtype=np.float64)
    pre = preprocess_features(
        X_raw,
        max_pca_dim=args.max_pca_dim,
        remove_outliers=bool(args.remove_outliers),
        random_state=args.seed,
    )
    y_eval = y[pre.inlier_mask]
    n_clusters = int(args.clusters or len(label_values))

    results = run_core_methods(
        pre.X,
        y_eval,
        n_clusters=n_clusters,
        k_neighbors=min(int(args.k_neighbors), pre.X.shape[0] - 1),
        lambda_geo=float(args.lambda_geo),
        random_state=int(args.seed),
        include_spectral=bool(args.include_spectral),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "results.csv", index=False)
    manifest = pd.DataFrame(
        [
            {
                "csv": str(args.csv),
                "label_column": args.label_column,
                "n_rows_input": int(df.shape[0]),
                "n_rows_used": int(pre.X.shape[0]),
                "n_features_input": int(len(feature_columns)),
                "pca_components": int(pre.pca_components),
                "clusters": n_clusters,
                "k_neighbors": min(int(args.k_neighbors), pre.X.shape[0] - 1),
                "lambda_geo": float(args.lambda_geo),
                "remove_outliers": bool(args.remove_outliers),
            }
        ]
    )
    manifest.to_csv(args.output_dir / "manifest.csv", index=False)
    print(results.to_string(index=False))
    print(f"\nWrote {args.output_dir / 'results.csv'}")
    print(f"Wrote {args.output_dir / 'manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
