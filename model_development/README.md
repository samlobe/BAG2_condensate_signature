# model_development

This directory contains the public manuscript workflow for the IFN BAG2 condensate analysis.

## Directory guide
- `data/raw`: raw input files distributed with the workflow or fetched from public sources
- `data/processed`: derived cohort tables and saved model input tables
- `data/interim`: ignored scratch space for regenerated hierarchy outputs and filtered motif embeddings
- `models`: saved BAG2 classifier artifacts
- `results/current_ifn_partition`: manuscript-facing outputs organized into `figures/`, `metrics/`, `tables/`, `pymol/`, and `scripts/`
- `scripts`: command-line analysis scripts
- `docs`: reproduction notes

## Typical use
- Run `make fastpath` from the repository root to regenerate the main manuscript summaries from saved intermediates.
- Follow `docs/reproduction.md` if you want to download FASTAs/structures and rerun the heavier workflow.

For a quick description of the individual command-line entrypoints, see `scripts/README.md`.
