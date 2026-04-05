# Public release data manifest

## Included in git
- derived IFN cohort tables
- cohort audit summaries
- small public raw inputs
- full-protein embedding tables used for the manuscript branch
- saved BAG2 model artifacts
- manuscript-facing metric summaries, rankings, motif statistics, plot-ready TSVs, figures, and PyMOL scripts

## Intentionally excluded from git
- all temporary hierarchy runs
- all `batch_runs/`-style caches
- downloaded AlphaFoldDB structure directories
- full motif embedding dumps
- the original workbook used to derive the IFN cohort
- exploratory legacy branches not used in the submitted manuscript

## Recommended Zenodo BAG2 data bundle
- `model_development/data/processed/*ifn_partition*`
- `model_development/models/*ifn_partition*`
- `model_development/results/current_ifn_partition/figures/*`
- `model_development/results/current_ifn_partition/metrics/*`
- `model_development/results/current_ifn_partition/tables/*`
- `model_development/results/current_ifn_partition/pymol/*`

## Recommended separate structural toolkit release
The standalone `structural-hierarchical-embed` repository should receive its own tagged GitHub release and Zenodo DOI as a code-only release.
