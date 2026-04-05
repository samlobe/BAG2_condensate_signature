#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_candidates_from_run(run_dir: Path, *, n_elements: int, length_min: int, length_max: int, min_fraction_exposed: float) -> pd.DataFrame:
    comp_path = run_dir / 'composite_table.tsv'
    if not comp_path.exists():
        return pd.DataFrame()
    comp = pd.read_csv(comp_path, sep='\t')
    needed = [
        'composite_id', 'protein_id', 'pattern', 'n_elements', 'start_1based', 'end_1based',
        'length_total', 'fraction_exposed', 'adjacent_element_contact_fraction',
        'first_last_element_contact_fraction', 'sequence'
    ]
    for col in needed:
        if col not in comp.columns:
            comp[col] = pd.NA
    mask = (
        comp['n_elements'].eq(n_elements)
        & comp['length_total'].between(length_min, length_max)
        & comp['fraction_exposed'].gt(min_fraction_exposed)
    )
    return comp.loc[mask, needed].copy()


def main() -> None:
    p = argparse.ArgumentParser(description='Collect filtered composite candidates from structure-only hierarchy outputs.')
    p.add_argument('--run-root', type=Path, required=True, help='Directory containing one subdirectory per protein with composite_table.tsv files')
    p.add_argument('--out-tsv', type=Path, required=True)
    p.add_argument('--summary-json', type=Path, default=None)
    p.add_argument('--n-elements', type=int, default=3)
    p.add_argument('--length-min', type=int, default=25)
    p.add_argument('--length-max', type=int, default=35)
    p.add_argument('--min-fraction-exposed', type=float, default=0.4)
    p.add_argument('--patterns', nargs='*', default=None)
    args = p.parse_args()

    run_dirs = sorted([p for p in args.run_root.iterdir() if p.is_dir()])
    rows = []
    for run_dir in run_dirs:
        df = load_candidates_from_run(
            run_dir,
            n_elements=args.n_elements,
            length_min=args.length_min,
            length_max=args.length_max,
            min_fraction_exposed=args.min_fraction_exposed,
        )
        if df.empty:
            continue
        rows.append(df)

    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=[
            'composite_id', 'protein_id', 'pattern', 'n_elements', 'start_1based', 'end_1based',
            'length_total', 'fraction_exposed', 'adjacent_element_contact_fraction',
            'first_last_element_contact_fraction', 'sequence'
        ]
    )
    if args.patterns:
        out = out.loc[out['pattern'].isin(args.patterns)].copy()
    out = out.sort_values(['protein_id', 'start_1based', 'end_1based', 'composite_id']).reset_index(drop=True)
    args.out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_tsv, sep='\t', index=False)

    summary = {
        'n_candidates': int(len(out)),
        'n_proteins': int(out['protein_id'].nunique()) if not out.empty else 0,
        'patterns': {k: int(v) for k, v in out['pattern'].value_counts().to_dict().items()} if not out.empty else {},
        'n_elements': int(args.n_elements),
        'length_min': int(args.length_min),
        'length_max': int(args.length_max),
        'min_fraction_exposed': float(args.min_fraction_exposed),
    }
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f'Wrote {args.out_tsv}')


if __name__ == '__main__':
    main()
