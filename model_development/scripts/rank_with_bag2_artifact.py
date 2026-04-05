#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_artifact(base: Path) -> tuple[dict, dict[str, np.ndarray]]:
    base = Path(str(base).removesuffix('.json').removesuffix('.npz'))
    meta = json.loads(base.with_suffix('.json').read_text())
    arr = dict(np.load(base.with_suffix('.npz')))
    return meta, arr


def score_df(df: pd.DataFrame, meta: dict, arr: dict[str, np.ndarray]) -> pd.DataFrame:
    feat_cols = meta['feature_columns']
    x = df[feat_cols].to_numpy(dtype=np.float32)
    x = (x - arr['scaler_mean']) / arr['scaler_scale']
    x = x[:, arr['selected_idx'].astype(int)]
    logits = x @ arr['coef'] + arr['intercept'][0]
    probs = 1.0 / (1.0 + np.exp(-logits))
    out = df.copy()
    out['predicted_logit'] = logits.astype(np.float64)
    out['predicted_probability'] = probs.astype(np.float64)
    return out


def compact_rank_table(df: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        'protein_id',
        'protein_name',
        'label',
        'sequence_length',
        'log10_U',
        'log2fc_I_vs_U',
        'predicted_logit',
        'predicted_probability',
    ]
    keep = [col for col in preferred if col in df.columns]
    return df.loc[:, keep].copy()


def main() -> None:
    p = argparse.ArgumentParser(description='Score a labeled embedding table with a saved BAG2 artifact and rank proteins.')
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--table', type=Path, required=True)
    p.add_argument('--artifact', type=Path, required=True)
    p.add_argument('--out-prefix', type=str, required=True)
    args = p.parse_args()

    root = args.root
    table = args.table if args.table.is_absolute() else root / args.table
    artifact = args.artifact if args.artifact.is_absolute() else root / args.artifact
    out_dir = root / 'model_development/results'
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(table, sep='\t').dropna().copy()
    meta, arr = load_artifact(artifact)
    scored = score_df(df, meta, arr)
    ranked = compact_rank_table(scored.sort_values(['predicted_probability', 'predicted_logit'], ascending=False))

    prefix_path = out_dir / args.out_prefix
    prefix_path.parent.mkdir(parents=True, exist_ok=True)
    all_path = prefix_path.parent / f'{prefix_path.name}_fullfit_ranked_all.tsv'
    top_pos_path = prefix_path.parent / f'{prefix_path.name}_fullfit_top10_positives.tsv'

    ranked.to_csv(all_path, sep='\t', index=False)
    top_pos = ranked.loc[ranked['label'] == 1].copy().head(10)
    top_pos.insert(0, 'rank', np.arange(1, len(top_pos) + 1))
    top_pos.to_csv(top_pos_path, sep='\t', index=False)

    print(f'Wrote {all_path}')
    print(f'Wrote {top_pos_path}')


if __name__ == '__main__':
    main()
