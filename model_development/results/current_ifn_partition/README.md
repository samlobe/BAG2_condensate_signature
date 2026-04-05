# Current IFN-partition results

This folder contains the curated manuscript-facing outputs for the public BAG2 release.

## Subdirectories
- `figures/`: PNG figures used in the current manuscript branch
- `metrics/`: model evaluation summaries, split metrics, and OOF outputs
- `tables/`: ranked proteins, motif statistics, plot-ready TSVs, and other small result tables
- `pymol/`: PyMOL scripts and motif tables for structural illustrations
- `scripts/`: small helper scripts for regenerating manuscript figures from the curated plot data
- `exploratory/`: archived exploratory motif-class outputs that are not required for the manuscript fast path

## Most useful handoff files
- `figures/ifn_partition_all3elem_frac_negative_total_boxplot_top2pct_minmax_relabel.png`
- `tables/ifn_partition_all3elem_frac_negative_total_minimal.tsv`
- `tables/ifn_partition_all3elem_frac_negative_total_top2pct_plotdata_current.tsv`
- `tables/ifn_partition_all3elem_exposed_25_35_overall_stats.tsv`
- `tables/ifn_partition_esm3_seqstruct_keepall_fullfit_top10_positives.tsv`
- `metrics/lr_l1_l2_ifn_partition_fullprotein_esm3_models_20seeds_summary.tsv`

## Notes
- `ifn_partition` = the workbook-derived IFN partitioning cohort used in the manuscript
- `all3elem` = solvent-exposed 3-element motifs, 25-35 aa
- the current panel-G style figure uses the top 2% motif subset by BAG2 condensate score
