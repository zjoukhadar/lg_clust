# Paper Artifacts

This directory stores selected ACML result artifacts.

## Tables

- `tables/synthetic_main_ari.tex`: main synthetic-suite ARI table.
- `tables/empirical_main_ari.tex`: main empirical-suite ARI table.
- `tables/sanity_check_ari.tex`: sanity-check ARI table.
- `tables/runtime_summary.tex`: runtime summary table.

## Figures

- `figures/shapes32d_teaser.pdf`: overlap benchmark teaser.
- `figures/protein_sensitivity_joint.pdf`: Protein sensitivity heatmap for `LG-kM (Joint)`.
- `figures/protein_runtime.pdf`: Protein runtime comparison.
- `figures/shapes32d_ann_runtime.pdf`: large-N exact/ANN runtime stress check.
- `figures/oracle_regime_map.pdf`: oracle regime map for geometry-channel gains.

## Result CSVs

- `results/summary_by_dataset_method.csv`: aggregated method results.
- `results/best_by_dataset.csv`: best-method summary by dataset.
- `results/run_manifest.csv`: dataset/preset manifest for the reported runs.
- `results/ann_scaling_reference.csv`: ANN scaling reference used for runtime discussion.

The scripts in `experiments/` regenerate fresh synthetic checks. The artifacts
here document the exact reported paper outputs.
