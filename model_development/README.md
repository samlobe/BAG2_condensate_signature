# model_development

This directory contains the current IFN-partition manuscript workflow.

## Directory guide
- `data/raw`: small public raw inputs used by the workflow
- `data/processed`: derived cohort tables and curated model input tables
- `data/interim`: ignored scratch space for regenerated structural hierarchy outputs and filtered motif embeddings
- `models`: saved BAG2 classifier artifacts
- `results/current_ifn_partition`: manuscript-facing outputs organized into `figures/`, `metrics/`, `tables/`, `pymol/`, and `scripts/`
- `scripts`: reproducible command-line scripts for the current manuscript branch
- `docs`: reproduction instructions and release manifest

The intended public workflow is documented in `docs/reproduction.md`.
