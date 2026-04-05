# Raw inputs shipped with the public BAG2 repo

This directory contains only small public raw inputs needed for the reproducible workflow.

Included here:
- `uniprot_canonical_sequences.fasta`
- `protein_intensities_proteomics.csv`

You can regenerate the UniProt FASTA file with:

```bash
python model_development/scripts/fetch_uniprot_fasta_for_label_table.py \
  --labels model_development/data/processed/protein_label_expression_ifn_partition_merged.tsv \
  --out-fasta model_development/data/raw/uniprot_canonical_sequences.fasta \
  --status-out model_development/data/processed/uniprot_fasta_download_status.tsv
```

You can regenerate the AlphaFoldDB structures with:

```bash
python model_development/scripts/fetch_afdb_for_label_table.py \
  --labels model_development/data/processed/protein_label_expression_ifn_partition_merged.tsv \
  --download-dir model_development/data/raw/alphafolddb_ifn_partition_structures_le1800 \
  --status-out model_development/data/processed/ifn_partition_afdb_download_status.tsv
```

Not shipped here:
- the original `BAG2_IFN_signature.xlsx` workbook
- downloaded AlphaFoldDB structure directories
- temporary per-run hierarchy outputs

The public analysis defaults to the derived cohort tables in `../processed/` rather than the original workbook.
