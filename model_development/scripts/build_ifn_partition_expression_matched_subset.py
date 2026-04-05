#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def main() -> None:
    p = argparse.ArgumentParser(description='Build a 1:1 expression-matched IFN partition subset using log10_U and log2fc_I_vs_U.')
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--membership-tsv', type=Path, required=True)
    p.add_argument('--seq-tsv', type=Path, required=True)
    p.add_argument('--seqstruct-tsv', type=Path, required=True)
    p.add_argument('--out-prefix', type=str, required=True)
    args = p.parse_args()

    root = args.root
    out_dir = root / 'model_development' / 'data' / 'processed'
    res_dir = root / 'model_development' / 'results'
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    membership = pd.read_csv(args.membership_tsv if args.membership_tsv.is_absolute() else root / args.membership_tsv, sep='\t')
    seq = pd.read_csv(args.seq_tsv if args.seq_tsv.is_absolute() else root / args.seq_tsv, sep='\t', usecols=['protein_id'])
    seqstruct = pd.read_csv(args.seqstruct_tsv if args.seqstruct_tsv.is_absolute() else root / args.seqstruct_tsv, sep='\t', usecols=['protein_id'])
    allowed = set(seq['protein_id'].astype(str)) & set(seqstruct['protein_id'].astype(str))

    d = membership.loc[
        membership['protein_id'].astype(str).isin(allowed)
        & membership['length_le_1800'].fillna(False)
        & membership['has_expression_features'].fillna(False),
        ['protein_id', 'label', 'log10_U', 'log2fc_I_vs_U', 'sequence_length', 'source_whole_cell_ifn', 'source_apex_bag2_ifn'],
    ].dropna().copy()
    d['protein_id'] = d['protein_id'].astype(str)

    pos = d.loc[d['label'] == 1].copy().reset_index(drop=True)
    neg = d.loc[d['label'] == 0].copy().reset_index(drop=True)
    if pos.empty or neg.empty:
        raise RuntimeError('Need both positive and negative proteins to perform matching')

    feat_cols = ['log10_U', 'log2fc_I_vs_U']
    mu = d[feat_cols].mean().to_numpy(dtype=float)
    sigma = d[feat_cols].std(ddof=0).replace(0, 1).to_numpy(dtype=float)
    pos_x = (pos[feat_cols].to_numpy(dtype=float) - mu) / sigma
    neg_x = (neg[feat_cols].to_numpy(dtype=float) - mu) / sigma

    cost = cdist(pos_x, neg_x, metric='euclidean')
    row_ind, col_ind = linear_sum_assignment(cost)
    matched_pos = pos.iloc[row_ind].copy().reset_index(drop=True)
    matched_neg = neg.iloc[col_ind].copy().reset_index(drop=True)
    matched_neg['matched_to_positive'] = matched_pos['protein_id'].to_numpy()
    matched_pos['matched_negative'] = matched_neg['protein_id'].to_numpy()
    pair_dist = cost[row_ind, col_ind]

    matched_pairs = pd.DataFrame({
        'positive_protein_id': matched_pos['protein_id'],
        'negative_protein_id': matched_neg['protein_id'],
        'positive_log10_U': matched_pos['log10_U'],
        'negative_log10_U': matched_neg['log10_U'],
        'positive_log2fc_I_vs_U': matched_pos['log2fc_I_vs_U'],
        'negative_log2fc_I_vs_U': matched_neg['log2fc_I_vs_U'],
        'match_distance_zscore_euclidean': pair_dist,
    }).sort_values('match_distance_zscore_euclidean')

    matched_ids = set(matched_pos['protein_id']) | set(matched_neg['protein_id'])
    matched_membership = d.loc[d['protein_id'].isin(matched_ids)].copy()

    expr_out = out_dir / f'{args.out_prefix}_expr.tsv'
    seq_out = out_dir / f'{args.out_prefix}_seq.tsv'
    seqstruct_out = out_dir / f'{args.out_prefix}_seqstruct.tsv'
    pairs_out = res_dir / f'{args.out_prefix}_pairs.tsv'
    summary_out_json = res_dir / f'{args.out_prefix}_summary.json'
    summary_out_tsv = res_dir / f'{args.out_prefix}_summary.tsv'

    matched_membership[['protein_id', 'label', 'log2fc_I_vs_U', 'log10_U']].to_csv(expr_out, sep='\t', index=False)

    full_seq = pd.read_csv(args.seq_tsv if args.seq_tsv.is_absolute() else root / args.seq_tsv, sep='\t')
    full_seqstruct = pd.read_csv(args.seqstruct_tsv if args.seqstruct_tsv.is_absolute() else root / args.seqstruct_tsv, sep='\t')
    full_seq.loc[full_seq['protein_id'].astype(str).isin(matched_ids)].to_csv(seq_out, sep='\t', index=False)
    full_seqstruct.loc[full_seqstruct['protein_id'].astype(str).isin(matched_ids)].to_csv(seqstruct_out, sep='\t', index=False)
    matched_pairs.to_csv(pairs_out, sep='\t', index=False)

    def summarize_frame(df: pd.DataFrame, prefix: str) -> dict[str, float]:
        out = {}
        for label, part in df.groupby('label'):
            key = 'pos' if int(label) == 1 else 'neg'
            out[f'{prefix}_{key}_n'] = int(len(part))
            out[f'{prefix}_{key}_log10_U_median'] = float(part['log10_U'].median())
            out[f'{prefix}_{key}_log2fc_median'] = float(part['log2fc_I_vs_U'].median())
        return out

    summary = {
        'n_initial_pos': int(len(pos)),
        'n_initial_neg': int(len(neg)),
        'n_matched_pos': int(len(matched_pos)),
        'n_matched_neg': int(len(matched_neg)),
        'match_distance_median': float(np.median(pair_dist)),
        'match_distance_p90': float(np.percentile(pair_dist, 90)),
        'match_distance_max': float(np.max(pair_dist)),
        'n_pairs_distance_le_0p5': int(np.sum(pair_dist <= 0.5)),
        'n_pairs_distance_le_1p0': int(np.sum(pair_dist <= 1.0)),
        'n_pairs_distance_le_1p5': int(np.sum(pair_dist <= 1.5)),
        **summarize_frame(d, 'before'),
        **summarize_frame(matched_membership, 'after'),
        'expr_out': str(expr_out.relative_to(root)),
        'seq_out': str(seq_out.relative_to(root)),
        'seqstruct_out': str(seqstruct_out.relative_to(root)),
        'pairs_out': str(pairs_out.relative_to(root)),
    }
    summary_out_json.write_text(json.dumps(summary, indent=2))
    pd.DataFrame([summary]).to_csv(summary_out_tsv, sep='\t', index=False)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
