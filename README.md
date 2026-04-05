# BAG2_condensate_signature

Code and curated analysis artifacts for the BAG2 interferon manuscript.

This repository reproduces the protein language model analysis used to study protein partitioning into BAG2 condensates under IFN treatment. The public workflow centers on a full-protein ESM3 sequence+structure classifier and a downstream local-motif analysis showing enrichment of acidic residues in high-scoring structured motifs.

## What is in this repository
- derived IFN-partition cohort tables
- processed full-protein embedding tables used for the manuscript analyses
- trained BAG2 classifier artifacts
- model evaluation summaries and ranked-protein tables
- compact local-motif score tables and plot-ready figure inputs
- PyMOL scripts for representative motif renderings

## Repository layout
- `model_development/data/raw`: small raw inputs distributed with the workflow
- `model_development/data/processed`: derived cohort tables and saved model input tables
- `model_development/data/interim`: ignored scratch space for regenerated hierarchy outputs
- `model_development/models`: saved BAG2 classifier artifacts
- `model_development/results/current_ifn_partition`: manuscript-facing figures, tables, metrics, and PyMOL scripts
- `model_development/scripts`: analysis scripts for the current manuscript workflow
- `model_development/docs`: reproduction notes

## Installation
Create the BAG2 environment and install the companion structural package first. The structural toolkit is available here:
- https://github.com/samlobe/structural-hierarchical-embed

If you cloned both repositories side by side, you can install it with:

```bash
conda env create -f environment.yml
conda activate bag2-condensate-signature
pip install -e ../structural-hierarchical-embed
```

If you are working from released repositories rather than sibling checkouts, install `structural-hierarchical-embed` from its public repository before running this repository.

## Quick start
After activating the `bag2-condensate-signature` environment, regenerate the main manuscript summaries and panel-G style figure from the saved intermediates already included in this repository:

```bash
make fastpath
```

## Saved intermediates used by the fast path
The fast path does not recompute embeddings. It uses the following tracked artifacts:

### Cohort and processed model tables
- `model_development/data/processed/protein_label_expression_ifn_partition_merged.tsv`
- `model_development/data/processed/ifn_partition_expr_le1800.tsv`
- `model_development/data/processed/ifn_partition_fullprotein_esm3_sequence_batched_le1800.tsv`
- `model_development/data/processed/ifn_partition_fullprotein_esm3_seqstruct_keepall_le1800.tsv`

### Saved model artifacts
- `model_development/models/bag2_condensate_ifn_esm3.json`
- `model_development/models/bag2_condensate_ifn_esm3.npz`

### Compact motif and figure inputs
- `model_development/results/current_ifn_partition/tables/ifn_partition_all3elem_exposed_25_35_scored_compact.tsv`
- `model_development/results/current_ifn_partition/tables/ifn_partition_all3elem_frac_negative_total_top2pct_plotdata_current.tsv`
- `model_development/results/current_ifn_partition/tables/ifn_partition_all3elem_frac_negative_total_minimal.tsv`

## Downloading sequences and structures
The repository includes a canonical FASTA file used in the manuscript workflow. If you want to regenerate those raw inputs yourself, use the helper scripts below.

### Download canonical UniProt FASTAs
```bash
python model_development/scripts/fetch_uniprot_fasta_for_label_table.py \
  --labels model_development/data/processed/protein_label_expression_ifn_partition_merged.tsv \
  --out-fasta model_development/data/raw/uniprot_canonical_sequences.fasta \
  --status-out model_development/data/processed/uniprot_fasta_download_status.tsv
```

### Download AlphaFoldDB structures
```bash
python model_development/scripts/fetch_afdb_for_label_table.py \
  --labels model_development/data/processed/protein_label_expression_ifn_partition_merged.tsv \
  --download-dir model_development/data/raw/alphafolddb_ifn_partition_structures_le1800 \
  --status-out model_development/data/processed/ifn_partition_afdb_download_status.tsv
```

## Scoring a new protein or a new PDB
After activating the `bag2-condensate-signature` environment and installing `structural-hierarchical-embed`, you can score new inputs directly.

### Score a full protein from a PDB
This produces a whole-protein BAG2 condensate score from a single AlphaFold-style PDB.

```bash
python model_development/scripts/predict_bag2_esm3.py \
  --pdb path/to/AF-P12345-F1-model.pdb \
  --protein-id P12345
```

### Score a full protein from sequence only
```bash
python model_development/scripts/predict_bag2_esm3.py \
  --fasta path/to/P12345.fasta
```

### Score local motifs from a new PDB
First build the hierarchy and local embeddings with the structural toolkit:

```bash
shembed analyze-protein \
  --pdb path/to/AF-P12345-F1-model.pdb \
  --fasta path/to/P12345.fasta \
  --protein-id P12345 \
  --out model_development/data/interim/example_P12345
```

Then score the element and composite embeddings with the BAG2 model:

```bash
python model_development/scripts/score_hierarchical_embeddings_with_bag2_model.py \
  --run-dir model_development/data/interim/example_P12345 \
  --mode sequence_plus_structure \
  --out-prefix model_development/data/interim/example_P12345_bag2
```

This writes scored element and composite tables, including `predicted_probability` and `predicted_logit`, which you can sort to identify the highest-scoring motifs.

## Full reproduction
`model_development/docs/reproduction.md` contains both:
- a fast path using the saved intermediates in this repo
- a heavier rerun path starting from the published cohort table plus downloaded FASTAs and AlphaFoldDB structures

## Main manuscript outputs
Useful starting points:
- model summary: `model_development/results/current_ifn_partition/metrics/lr_l1_l2_ifn_partition_fullprotein_esm3_models_20seeds_summary.tsv`
- ranked proteins: `model_development/results/current_ifn_partition/tables/ifn_partition_esm3_seqstruct_keepall_fullfit_top10_positives.tsv`
- motif statistics: `model_development/results/current_ifn_partition/tables/ifn_partition_all3elem_exposed_25_35_overall_stats.tsv`
- panel G plot data: `model_development/results/current_ifn_partition/tables/ifn_partition_all3elem_frac_negative_total_top2pct_plotdata_current.tsv`
- panel G figure: `model_development/results/current_ifn_partition/figures/ifn_partition_all3elem_frac_negative_total_boxplot_top2pct_minmax_relabel.png`
