SHELL := /bin/bash
PYTHON ?= python

FASTPATH_RESULTS := current_ifn_partition

.PHONY: fastpath metrics rankings motif-summary panel-g

fastpath: metrics rankings motif-summary panel-g

metrics:
	mkdir -p model_development/results/current_ifn_partition/metrics
	$(PYTHON) model_development/scripts/evaluate_bag2_partition_models.py \
		--expr-tsv model_development/data/processed/ifn_partition_expr_le1800.tsv \
		--seq-tsv model_development/data/processed/ifn_partition_fullprotein_esm3_sequence_batched_le1800.tsv \
		--seqstruct-tsv model_development/data/processed/ifn_partition_fullprotein_esm3_seqstruct_keepall_le1800.tsv \
		--out-prefix current_ifn_partition/metrics/lr_l1_l2_ifn_partition_fullprotein_esm3_models_20seeds
	$(PYTHON) model_development/scripts/make_bag2_l1l2_oof_rankings.py \
		--table model_development/data/processed/ifn_partition_fullprotein_esm3_seqstruct_keepall_le1800.tsv \
		--out-prefix current_ifn_partition/metrics/ifn_partition_esm3_seqstruct_keepall

rankings:
	mkdir -p model_development/results/current_ifn_partition/tables
	$(PYTHON) model_development/scripts/rank_with_bag2_artifact.py \
		--table model_development/data/processed/ifn_partition_fullprotein_esm3_seqstruct_keepall_le1800.tsv \
		--artifact model_development/models/bag2_ifn_partition_esm3_seqstruct_keepall_le1800_l1l2_fullfit \
		--out-prefix current_ifn_partition/tables/ifn_partition_esm3_seqstruct_keepall

motif-summary:
	mkdir -p model_development/results/current_ifn_partition/tables
	$(PYTHON) model_development/scripts/summarize_ifn_partition_all3elem_signature_from_compact.py \
		--input-tsv model_development/results/current_ifn_partition/tables/ifn_partition_all3elem_exposed_25_35_scored_compact.tsv \
		--out-prefix model_development/results/current_ifn_partition/tables/ifn_partition_all3elem_exposed_25_35

panel-g:
	mkdir -p model_development/results/current_ifn_partition/figures
	$(PYTHON) model_development/results/current_ifn_partition/scripts/replot_ifn_partition_frac_negative_boxplot.py
