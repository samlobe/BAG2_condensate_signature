#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description='Prepare a labeled full-protein embedding table for LR training.')
    p.add_argument('--labels_tsv', type=Path, default=Path('model_development/data/processed/protein_label_expression_ifn_partition_merged.tsv'))
    p.add_argument('--embeddings_tsv', type=Path, required=True)
    p.add_argument('--fasta', type=Path, default=Path('model_development/data/raw/uniprot_canonical_sequences.fasta'))
    p.add_argument('--length_cutoff', type=int, default=1800)
    p.add_argument('--out_tsv', type=Path, required=True)
    p.add_argument('--out_meta_json', type=Path, required=True)
    args = p.parse_args()

    labels = pd.read_csv(args.labels_tsv, sep='\t')
    emb = pd.read_csv(args.embeddings_tsv, sep='\t')

    if 'protein_id' not in labels.columns:
        raise ValueError('labels TSV must contain protein_id')
    if 'protein_id' not in emb.columns:
        raise ValueError('embeddings TSV must contain protein_id')

    seq_len = None
    for col in ('sequence_length', 'full_length', 'length'):
        if col in labels.columns:
            seq_len = col
            break

    if seq_len is None:
        fasta = args.fasta
        lengths = {}
        cur = None
        chunks = []
        with fasta.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if line.startswith('>'):
                    if cur is not None:
                        lengths[cur] = len(''.join(chunks))
                    cur = line[1:].split('|')[0].split()[0]
                    chunks = []
                else:
                    chunks.append(line)
        if cur is not None:
            lengths[cur] = len(''.join(chunks))
        labels['sequence_length'] = labels['protein_id'].map(lengths)
        seq_len = 'sequence_length'

    labels = labels.loc[labels[seq_len].le(args.length_cutoff)].copy()
    labels = labels[['protein_id', 'label', seq_len]].copy()

    feat_cols = [c for c in emb.columns if c.startswith('mean_dim_')]
    if not feat_cols:
        raise ValueError('No mean_dim_* columns found in embeddings TSV')

    renamer = {c: f"emb_{c.split('_')[-1]}" for c in feat_cols}
    emb_use = emb[['protein_id'] + feat_cols].copy().rename(columns=renamer)
    merged = labels.merge(emb_use, on='protein_id', how='inner')
    merged = merged.dropna(axis=0).copy()
    merged['label'] = merged['label'].astype(int)

    args.out_tsv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out_tsv, sep='\t', index=False)

    label_counts = merged['label'].value_counts().to_dict()
    meta = {
        'labels_tsv': str(args.labels_tsv),
        'embeddings_tsv': str(args.embeddings_tsv),
        'length_cutoff': int(args.length_cutoff),
        'n_rows': int(len(merged)),
        'n_pos': int(label_counts.get(1, 0)),
        'n_neg': int(label_counts.get(0, 0)),
        'embedding_dim': int(sum(c.startswith('emb_') for c in merged.columns)),
        'n_labels_after_cutoff': int(len(labels)),
        'n_embeddings_input': int(len(emb)),
        'n_merged_missing_from_embeddings': int(len(labels) - len(merged)),
    }
    args.out_meta_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_meta_json.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
