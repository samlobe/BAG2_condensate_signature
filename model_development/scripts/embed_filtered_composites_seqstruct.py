#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from structural_hierarchical_embed.esm.client import ESM3Client
from structural_hierarchical_embed.esm.embed import embed_pdb_range


def main() -> None:
    p = argparse.ArgumentParser(description='Embed a filtered list of cropped-local seq+struct composites.')
    p.add_argument('--candidates-tsv', type=Path, required=True)
    p.add_argument('--pdb-dir', type=Path, required=True)
    p.add_argument('--out-tsv', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--exclude-low-plddt-coords', action='store_true')
    p.add_argument('--coord-plddt-threshold', type=float, default=70.0)
    args = p.parse_args()

    cand = pd.read_csv(args.candidates_tsv, sep='\t')
    if args.limit is not None:
        cand = cand.head(args.limit).copy()

    done = set()
    rows = []
    if args.resume and args.out_tsv.exists():
        prev = pd.read_csv(args.out_tsv, sep='\t')
        rows.append(prev)
        if 'object_id' in prev.columns:
            done = set(prev['object_id'].astype(str))

    client = ESM3Client()
    out_rows = []
    t0 = time.time()
    for idx, row in enumerate(cand.itertuples(index=False), start=1):
        object_id = f"{row.composite_id}_sequence_plus_structure_cropped"
        if object_id in done:
            continue
        pdb_path = args.pdb_dir / f"AF-{row.protein_id}-F1-model.pdb"
        start = time.time()
        emb = embed_pdb_range(
            client,
            pdb_path,
            str(row.protein_id),
            int(row.start_1based),
            int(row.end_1based),
            'sequence_plus_structure',
            object_kind='composite',
            object_id=object_id,
            include_low_plddt_coords=not args.exclude_low_plddt_coords,
            coord_plddt_threshold=args.coord_plddt_threshold,
        )
        emb['composite_id'] = row.composite_id
        emb['pattern'] = row.pattern
        emb['fraction_exposed'] = row.fraction_exposed
        emb['length_total'] = row.length_total
        emb['embed_seconds'] = time.time() - start
        out_rows.append(emb)
        if idx % 10 == 0:
            cur = pd.concat(rows + out_rows, ignore_index=True) if (rows or out_rows) else pd.DataFrame()
            cur.to_csv(args.out_tsv, sep='\t', index=False)
            elapsed = time.time() - t0
            print(json.dumps({'done': idx, 'requested': int(len(cand)), 'elapsed_sec': elapsed, 'avg_sec_per_item': elapsed / idx}, indent=2), flush=True)
    cur = pd.concat(rows + out_rows, ignore_index=True) if (rows or out_rows) else pd.DataFrame()
    cur.to_csv(args.out_tsv, sep='\t', index=False)
    elapsed = time.time() - t0
    print(json.dumps({'done': int(len(cand)), 'requested': int(len(cand)), 'elapsed_sec': elapsed, 'avg_sec_per_item': elapsed / max(len(cand),1)}, indent=2))


if __name__ == '__main__':
    main()
