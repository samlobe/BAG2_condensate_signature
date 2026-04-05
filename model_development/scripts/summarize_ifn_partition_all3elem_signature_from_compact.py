#!/usr/bin/env python3
from __future__ import annotations

"""Summarize the manuscript-facing acidic motif signature.

Earlier exploratory analyses considered a broader panel of candidate features, including each amino acid individually and grouped composition features such as acidic, positive, charged, polar, hydrophobic, aromatic, amide, exposed-only fractions, and net-charge summaries. The public manuscript workflow keeps the compact analysis focused on the four charge features retained in the final results because acidic residue content was the strongest and most stable signal across the rebuilt IFN-partition cohort.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

FEATURES = [
    'frac_negative_total',
    'frac_negative_exposed',
    'net_charge_total',
    'net_charge_exposed',
]


def summarize_split(df: pd.DataFrame, feature: str, label: str) -> dict[str, object]:
    q1 = df['predicted_probability'].quantile(0.25)
    q3 = df['predicted_probability'].quantile(0.75)
    low = df.loc[df['predicted_probability'] <= q1, feature].dropna().to_numpy(dtype=float)
    high = df.loc[df['predicted_probability'] >= q3, feature].dropna().to_numpy(dtype=float)
    p_value = mannwhitneyu(high, low, alternative='two-sided').pvalue
    return {
        'group': label,
        'feature': feature,
        'n_total': int(len(df)),
        'n_low': int(len(low)),
        'n_high': int(len(high)),
        'score_q25': float(q1),
        'score_q75': float(q3),
        'median_low': float(np.median(low)),
        'median_high': float(np.median(high)),
        'median_diff_high_minus_low': float(np.median(high) - np.median(low)),
        'p_value': float(p_value),
    }


def main() -> None:
    p = argparse.ArgumentParser(description='Regenerate omnibus acidic-signature summary tables from a compact scored-motif table.')
    p.add_argument('--input-tsv', type=Path, default=Path('model_development/results/current_ifn_partition/tables/ifn_partition_all3elem_exposed_25_35_scored_compact.tsv'))
    p.add_argument('--out-prefix', type=Path, default=Path('model_development/results/current_ifn_partition/tables/ifn_partition_all3elem_exposed_25_35'))
    args = p.parse_args()

    df = pd.read_csv(args.input_tsv, sep='\t')
    prefix = args.out_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)

    overall = pd.DataFrame([summarize_split(df, feature, 'ALL_3ELEM') for feature in FEATURES])
    overall.to_csv(prefix.parent / f'{prefix.name}_overall_stats.tsv', sep='\t', index=False)

    pattern_rows = []
    for pattern, sub in df.groupby('pattern'):
        if len(sub) < 40:
            continue
        for feature in FEATURES:
            pattern_rows.append(summarize_split(sub, feature, str(pattern)))
    by_pattern = pd.DataFrame(pattern_rows).sort_values(['feature', 'p_value', 'group'])
    by_pattern.to_csv(prefix.parent / f'{prefix.name}_by_pattern_stats.tsv', sep='\t', index=False)

    summary = {
        'n_total': int(len(df)),
        'n_proteins': int(df['protein_id'].nunique()),
        'pattern_counts': {k: int(v) for k, v in df['pattern'].value_counts().to_dict().items()},
    }
    (prefix.parent / f'{prefix.name}_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f'Wrote {prefix.parent / f"{prefix.name}_overall_stats.tsv"}')
    print(f'Wrote {prefix.parent / f"{prefix.name}_by_pattern_stats.tsv"}')


if __name__ == '__main__':
    main()
