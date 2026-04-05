# BAG2_condensate_signature

This repository contains the manuscript-facing code and curated intermediate artifacts for the IFN BAG2 condensate recruitment analysis.

The public scope of this repo is intentionally narrow:
- the current IFN-partition cohort definition
- full-protein ESM3-based classification of BAG2 condensate partitioning
- local motif scoring and acidic-signature analysis
- figure regeneration from curated plot-ready tables

Older exploratory branches (IDR-first analyses, legacy matched-negative branches, and ad hoc local outputs) are intentionally excluded from the public release branch.

## Companion repository
This project depends on the standalone structural toolkit:
- `structural-hierarchical-embed`

That repository is responsible for:
- residue/element/composite hierarchy construction
- full-protein sequence and sequence+structure embeddings
- filtered local motif embeddings

This BAG2 repo is responsible for:
- cohort construction from the derived IFN label table
- model training and evaluation
- ranking and motif scoring
- manuscript statistics and figure generation

## Reproducibility modes
### Fast path: reproduce the manuscript outputs from curated artifacts
Use the processed tables and saved model artifacts already included here to regenerate:
- model evaluation summaries
- ranked proteins
- acidic-signature statistics
- panel-ready plot data and figures

See:
- `model_development/docs/reproduction.md`
- `Makefile`

### Heavy path: rebuild from public inputs
Starting from the derived cohort table plus sequence/structure inputs, you can rebuild:
- full-protein sequence embeddings
- full-protein sequence+structure tables
- saved BAG2 model artifacts
- rankings
- filtered exposed 25-35 aa 3-element motif analysis

The heavy path intentionally embeds only filtered exposed motifs and does **not** require shipping all motif embeddings.

## Layout
- `model_development/data/processed`: derived cohort tables and curated intermediate model tables
- `model_development/data/raw`: small public raw inputs used by the workflow
- `model_development/models`: saved BAG2 logistic-regression artifacts
- `model_development/results/current_ifn_partition`: manuscript-facing tables, figures, PyMOL scripts, and metric summaries
- `model_development/scripts`: reproducible analysis scripts for the current manuscript branch
- `model_development/docs`: reproduction notes and release manifest

## Installation
Create a Python 3.11 environment and install the companion structural package first.

```bash
conda env create -f environment.yml
conda activate bag2-condensate-signature
pip install -e ../structural-hierarchical-embed
```

If you are installing from tagged public releases instead of sibling checkouts, install the released `structural-hierarchical-embed` package first and then use this repository normally.

## Quick start
```bash
make fastpath
```

That target regenerates the key manuscript-facing summaries and the acidic-motif figure from the curated artifacts already tracked in this repository.

## Data release guidance
This repo keeps lightweight manuscript-relevant tables in git. Larger optional artifacts should go to the BAG2 Zenodo data bundle, not the git history.

Recommended Zenodo bundle contents:
- derived cohort tables and audit summaries
- saved BAG2 model artifacts
- model evaluation summaries and split metrics
- ranked protein tables
- motif summary/statistics tables
- plot-ready TSVs and final manuscript PNGs

Not recommended for git or Zenodo unless specifically needed:
- bulk motif embedding dumps
- temporary AFDB downloads
- exploratory archives
