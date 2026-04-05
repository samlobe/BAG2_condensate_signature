# Scripts guide

This directory contains the command-line entrypoints used by the public BAG2 manuscript workflow.

## Core scripts used in the documented workflow
- `fetch_uniprot_fasta_for_label_table.py`: download canonical UniProt FASTA records for the released cohort table
- `fetch_afdb_for_label_table.py`: download AlphaFoldDB structures for the released cohort table
- `audit_ifn_partition_cohort.py`: summarize coverage of the released IFN-partition cohort
- `embed_fullprotein_esm3_sequence_batched.py`: generate full-protein sequence-only ESM3 embeddings
- `prepare_fullprotein_embedding_table.py`: merge full-protein seq+struct embeddings with the released cohort labels
- `evaluate_bag2_partition_models.py`: repeated-split evaluation of the protein-level models
- `train_bag2_esm3_models.py`: fit and save the released BAG2 classifier artifacts
- `make_bag2_l1l2_oof_rankings.py`: generate out-of-fold BAG2 scores and rankings
- `rank_with_bag2_artifact.py`: score a full table with a saved BAG2 artifact
- `build_structure_tables_batch.py`: build structure-only hierarchy tables from PDBs
- `collect_filtered_composite_candidates.py`: select exposed 25-35 aa 3-element motif candidates
- `embed_filtered_composites_seqstruct.py`: embed the filtered local motif candidates
- `analyze_ifn_partition_all3elem_negative_signature.py`: heavy-path recomputation of the omnibus acidic-motif analysis
- `summarize_ifn_partition_all3elem_signature_from_compact.py`: manuscript-facing summary from the saved compact motif table
- `predict_bag2_esm3.py`: score a new full protein from a PDB, sequence, or embedding row
- `score_hierarchical_embeddings_with_bag2_model.py`: score local element/composite embeddings from a hierarchy run

## How candidate signatures were chosen
We did not start with only acidic residues. Earlier exploratory analyses considered a broader panel of candidate features, including:
- each amino acid individually
- acidic, positive, charged, polar, hydrophobic, aromatic, and amide residue fractions
- exposed-only composition features
- net-charge summaries

The public manuscript workflow keeps the final omnibus analysis focused on acidic and charge-related features because those were the strongest and most stable signals after rebuilding the IFN-partition cohort.

## Optional helpers
The `optional/` subdirectory contains scripts that are useful for reconstruction or follow-up work but are not needed for the main public workflow described in the README.

## Internal helper
- `_motif_signature_utils.py`: shared utilities for the heavier motif-signature scripts
