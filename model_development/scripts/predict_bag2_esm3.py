#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]



def load_artifact(base: Path) -> tuple[dict, dict[str, np.ndarray]]:
    base = Path(str(base).removesuffix('.json').removesuffix('.npz'))
    meta = json.loads(base.with_suffix('.json').read_text())
    arr = dict(np.load(base.with_suffix('.npz')))
    return meta, arr


def extract_vector_from_df(df: pd.DataFrame) -> dict[str, float]:
    if len(df) != 1:
        raise ValueError(f'Expected exactly one embedding row, got {len(df)}')
    row = df.iloc[0]
    vec = {}
    for col in df.columns:
        if col.startswith('emb_'):
            vec[col] = float(row[col])
        elif col.startswith('mean_dim_'):
            vec[f"emb_{col.split('_')[-1]}"] = float(row[col])
    if not vec:
        raise ValueError('No emb_* or mean_dim_* columns found in embedding input')
    return vec


def score_vector(vec: dict[str, float], meta: dict, arr: dict[str, np.ndarray]) -> tuple[float, float]:
    feat_cols = meta['feature_columns']
    x = np.array([vec[c] for c in feat_cols], dtype=np.float32)
    x = (x - arr['scaler_mean']) / arr['scaler_scale']
    x = x[arr['selected_idx'].astype(int)]
    logit = float(np.dot(x, arr['coef']) + arr['intercept'][0])
    prob = 1.0 / (1.0 + np.exp(-logit))
    return prob, logit


def main() -> None:
    p = argparse.ArgumentParser(description='Predict BAG2 recruitment signal from ESM3 embeddings.')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--pdb', type=Path)
    g.add_argument('--fasta', type=Path)
    g.add_argument('-s', '--sequence', type=str)
    g.add_argument('--embedding-file', type=Path)
    p.add_argument('--artifact', type=Path, default=None, help='Artifact base path without .json/.npz, or with either suffix.')
    p.add_argument('--protein-id', type=str, default=None)
    p.add_argument('--embedding-row', type=int, default=0)
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()

    default_struct = ROOT / 'model_development' / 'models' / 'bag2_ifn_partition_esm3_seqstruct_keepall_le1800_l1l2_fullfit'
    default_seq = ROOT / 'model_development' / 'models' / 'bag2_ifn_partition_esm3_sequence_le1800_l1l2_fullfit'

    input_kind = None
    if args.pdb is not None:
        input_kind = 'sequence_plus_structure'
    elif args.fasta is not None or args.sequence is not None:
        input_kind = 'sequence_only'
    elif args.embedding_file is not None:
        input_kind = 'embedding_file'

    artifact_base = args.artifact
    if artifact_base is None:
        artifact_base = default_struct if input_kind in {'sequence_plus_structure', 'embedding_file'} else default_seq
    artifact_base = Path(str(artifact_base).removesuffix('.json').removesuffix('.npz'))
    meta, arr = load_artifact(artifact_base)

    if input_kind == 'sequence_plus_structure':
        from structural_hierarchical_embed.esm.client import ESM3Client
        from structural_hierarchical_embed.esm.embed import embed_pdb_full

        client = ESM3Client()
        protein_id = args.protein_id or args.pdb.stem.replace('AF-', '').replace('-F1-model', '')
        df = embed_pdb_full(client, args.pdb, protein_id, mode='sequence_plus_structure', include_low_plddt_coords=True)
        vec = extract_vector_from_df(df)
        source_desc = f'pdb:{args.pdb}'
    elif input_kind == 'sequence_only':
        from structural_hierarchical_embed.esm.client import ESM3Client
        from structural_hierarchical_embed.esm.embed import embed_sequence
        from structural_hierarchical_embed.io.fasta import read_single_fasta

        client = ESM3Client()
        if args.fasta is not None:
            header, sequence = read_single_fasta(args.fasta)
            protein_id = args.protein_id or header.split()[0]
            source_desc = f'fasta:{args.fasta}'
        else:
            sequence = args.sequence.strip().upper()
            protein_id = args.protein_id or 'input_sequence'
            source_desc = 'raw_sequence'
        df = embed_sequence(client, sequence, f'{protein_id}_query', protein_id, mode='sequence_only')
        vec = extract_vector_from_df(df)
    else:
        sep = '\t' if args.embedding_file.suffix.lower() in {'.tsv', '.txt'} else ','
        emb = pd.read_csv(args.embedding_file, sep=sep)
        emb = emb.iloc[[args.embedding_row]].copy()
        protein_id = args.protein_id or (emb.iloc[0]['protein_id'] if 'protein_id' in emb.columns else f'embedding_row_{args.embedding_row}')
        vec = extract_vector_from_df(emb)
        source_desc = f'embedding:{args.embedding_file}#{args.embedding_row}'

    prob, logit = score_vector(vec, meta, arr)
    result = {
        'protein_id': protein_id,
        'source': source_desc,
        'artifact': str(artifact_base),
        'artifact_input_kind': meta['input_kind'],
        'predicted_probability': prob,
        'predicted_logit': logit,
        'predicted_label_at_0p5': int(prob >= 0.5),
    }
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.out.suffix.lower() == '.json':
            args.out.write_text(json.dumps(result, indent=2))
        else:
            pd.DataFrame([result]).to_csv(args.out, sep='\t', index=False)


if __name__ == '__main__':
    main()
