#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from structural_hierarchical_embed.analysis.summaries import build_protein_summary
from structural_hierarchical_embed.constants import DEFAULT_CONTACT_DISTANCE_ANGSTROM
from structural_hierarchical_embed.io.outputs import ensure_out_dir, write_json, write_tsv
from structural_hierarchical_embed.io.pdb import infer_protein_id, validate_single_chain_pdb
from structural_hierarchical_embed.structure.composites import enumerate_composites
from structural_hierarchical_embed.structure.contacts import annotate_composite_contacts, summarize_element_contacts
from structural_hierarchical_embed.structure.elements import call_elements
from structural_hierarchical_embed.structure.residue_features import compute_residue_table
from structural_hierarchical_embed.structure.secondary_structure import apply_normalized_secstruct


def analyze_structure_only(
    pdb_path: Path,
    out_dir: Path,
    min_helix_len: int,
    min_beta_len: int,
    max_loop_len: int,
    max_composite_len: int,
    rsasa_buried_threshold: float,
    plddt_highconf_threshold: float,
    plddt_veryhigh_threshold: float,
) -> dict[str, int | str | float]:
    validate_single_chain_pdb(pdb_path)
    protein_id = infer_protein_id(pdb_path)

    residue_table = compute_residue_table(
        pdb_path,
        protein_id,
        rsasa_buried_threshold,
        plddt_highconf_threshold,
        plddt_veryhigh_threshold,
    )
    residue_table = apply_normalized_secstruct(residue_table, min_helix_len, min_beta_len)
    element_table = call_elements(residue_table)
    contact_table = summarize_element_contacts(pdb_path, residue_table, element_table, DEFAULT_CONTACT_DISTANCE_ANGSTROM)
    composite_table = enumerate_composites(element_table, max_loop_len, max_composite_len)
    composite_table = annotate_composite_contacts(composite_table, contact_table)

    protein_summary = build_protein_summary(
        protein_id,
        residue_table,
        element_table,
        composite_table,
        contact_table,
        embedding_tables={
            'full_sequence': pd.DataFrame(),
            'full_structure': pd.DataFrame(),
            'elements': pd.DataFrame(),
            'composites': pd.DataFrame(),
        },
    )
    run_metadata = {
        'protein_id': protein_id,
        'pdb_path': str(pdb_path),
        'mode': 'structure_only',
        'min_helix_len': min_helix_len,
        'min_beta_len': min_beta_len,
        'max_loop_len': max_loop_len,
        'max_composite_len': max_composite_len,
        'rsasa_buried_threshold': rsasa_buried_threshold,
        'plddt_highconf_threshold': plddt_highconf_threshold,
        'plddt_veryhigh_threshold': plddt_veryhigh_threshold,
    }

    out_dir = ensure_out_dir(out_dir)
    write_json(run_metadata, out_dir / 'run_config.json')
    write_json(protein_summary, out_dir / 'protein_summary.json')
    write_tsv(residue_table, out_dir / 'residue_table.tsv')
    write_tsv(element_table, out_dir / 'element_table.tsv')
    write_tsv(composite_table, out_dir / 'composite_table.tsv')
    write_tsv(contact_table, out_dir / 'contact_table.tsv')
    write_tsv(pd.DataFrame(), out_dir / 'embeddings_full_sequence.tsv')
    write_tsv(pd.DataFrame(), out_dir / 'embeddings_full_structure.tsv')
    write_tsv(pd.DataFrame(), out_dir / 'embeddings_elements.tsv')
    write_tsv(pd.DataFrame(), out_dir / 'embeddings_composites.tsv')

    return {
        'protein_id': protein_id,
        'n_residues': int(len(residue_table)),
        'n_elements': int(len(element_table)),
        'n_composites': int(len(composite_table)),
        'n_hch_exposed_gt0p4_25_35': int(((composite_table['pattern'] == 'HCH') & (composite_table['fraction_exposed'] > 0.4) & (composite_table['length_total'].between(25, 35))).sum()),
        'n_ece_exposed_gt0p4_25_35': int(((composite_table['pattern'] == 'ECE') & (composite_table['fraction_exposed'] > 0.4) & (composite_table['length_total'].between(25, 35))).sum()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description='Build structure-derived hierarchy tables without ESM embeddings.')
    p.add_argument('--pdb-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--min-helix-len', type=int, default=5)
    p.add_argument('--min-beta-len', type=int, default=3)
    p.add_argument('--max-loop-len', type=int, default=30)
    p.add_argument('--max-composite-len', type=int, default=120)
    p.add_argument('--rsasa-buried-threshold', type=float, default=0.2)
    p.add_argument('--plddt-highconf-threshold', type=float, default=70.0)
    p.add_argument('--plddt-veryhigh-threshold', type=float, default=90.0)
    args = p.parse_args()

    pdb_files = sorted(args.pdb_dir.glob('*.pdb'))
    if args.limit is not None:
        pdb_files = pdb_files[: args.limit]
    if not pdb_files:
        raise SystemExit(f'No PDB files found in {args.pdb_dir}')

    out_dir = ensure_out_dir(args.out)
    rows = []
    for idx, pdb_path in enumerate(pdb_files, start=1):
        protein_id = infer_protein_id(pdb_path)
        protein_out = out_dir / protein_id
        if args.resume and (protein_out / 'composite_table.tsv').exists() and (protein_out / 'residue_table.tsv').exists():
            comp = pd.read_csv(protein_out / 'composite_table.tsv', sep='\t')
            el = pd.read_csv(protein_out / 'element_table.tsv', sep='\t')
            res = pd.read_csv(protein_out / 'residue_table.tsv', sep='\t')
            rows.append({
                'protein_id': protein_id,
                'n_residues': int(len(res)),
                'n_elements': int(len(el)),
                'n_composites': int(len(comp)),
                'n_hch_exposed_gt0p4_25_35': int(((comp['pattern'] == 'HCH') & (comp['fraction_exposed'] > 0.4) & (comp['length_total'].between(25, 35))).sum()),
                'n_ece_exposed_gt0p4_25_35': int(((comp['pattern'] == 'ECE') & (comp['fraction_exposed'] > 0.4) & (comp['length_total'].between(25, 35))).sum()),
            })
            print(f'[{idx}/{len(pdb_files)}] resume {protein_id}', flush=True)
            continue
        print(f'[{idx}/{len(pdb_files)}] structure-only {pdb_path.name} ({protein_id})', flush=True)
        rows.append(analyze_structure_only(
            pdb_path,
            protein_out,
            args.min_helix_len,
            args.min_beta_len,
            args.max_loop_len,
            args.max_composite_len,
            args.rsasa_buried_threshold,
            args.plddt_highconf_threshold,
            args.plddt_veryhigh_threshold,
        ))
        if idx % 10 == 0:
            pd.DataFrame(rows).to_csv(out_dir / 'batch_protein_summary.tsv', sep='\t', index=False)
    pd.DataFrame(rows).to_csv(out_dir / 'batch_protein_summary.tsv', sep='\t', index=False)
    print(json.dumps({
        'n_proteins': len(rows),
        'n_hch_exposed_gt0p4_25_35': int(sum(r['n_hch_exposed_gt0p4_25_35'] for r in rows)),
        'n_ece_exposed_gt0p4_25_35': int(sum(r['n_ece_exposed_gt0p4_25_35'] for r in rows)),
    }, indent=2))


if __name__ == '__main__':
    main()
