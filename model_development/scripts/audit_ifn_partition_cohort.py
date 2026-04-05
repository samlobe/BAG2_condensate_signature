#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def read_fasta_lengths(path: Path) -> dict[str, int]:
    lengths: dict[str, int] = {}
    cur = None
    parts: list[str] = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None:
                    lengths[cur] = len("".join(parts))
                cur = line[1:].split("|")[0].split()[0]
                parts = []
            else:
                parts.append(line)
        if cur is not None:
            lengths[cur] = len("".join(parts))
    return lengths


def summarize_subset(df: pd.DataFrame, label: int) -> list[dict[str, object]]:
    g = df.loc[df["label"] == label].copy()
    label_name = "positive" if label == 1 else "negative"
    return [
        {"scope": "all", "label": label_name, "n": int(len(g))},
        {"scope": "expr_mapped", "label": label_name, "n": int(g["has_expression_features"].sum())},
        {"scope": "sequence_available", "label": label_name, "n": int(g["has_sequence"].sum())},
        {"scope": "length_le_1800", "label": label_name, "n": int(g["length_le_1800"].sum())},
        {"scope": "sequence_le_1800", "label": label_name, "n": int((g["has_sequence"] & g["length_le_1800"]).sum())},
        {"scope": "structure_local", "label": label_name, "n": int(g["has_local_structure"].sum())},
        {"scope": "structure_local_le_1800", "label": label_name, "n": int((g["has_local_structure"] & g["length_le_1800"]).sum())},
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Coverage audit for the IFN partition cohort.")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument(
        "--labels",
        type=Path,
        default=Path("model_development/data/processed/protein_label_expression_ifn_partition_merged.tsv"),
    )
    p.add_argument(
        "--fasta",
        type=Path,
        default=Path("model_development/data/raw/uniprot_canonical_sequences.fasta"),
    )
    p.add_argument(
        "--pdb-dir",
        type=Path,
        default=Path("model_development/data/raw/alphafolddb_ifn_partition_structures_le1800"),
    )
    p.add_argument(
        "--fallback-pdb-dir",
        type=Path,
        default=None,
    )
    p.add_argument(
        "--membership-out",
        type=Path,
        default=Path("model_development/data/processed/ifn_partition_cohort_membership.tsv"),
    )
    p.add_argument(
        "--audit-out",
        type=Path,
        default=Path("model_development/data/processed/ifn_partition_cohort_audit.tsv"),
    )
    p.add_argument(
        "--missing-structures-out",
        type=Path,
        default=Path("model_development/data/processed/ifn_partition_missing_afdb_le1800.tsv"),
    )
    p.add_argument(
        "--summary-json",
        type=Path,
        default=Path("model_development/data/processed/ifn_partition_cohort_audit_summary.json"),
    )
    args = p.parse_args()

    root = args.root
    labels_path = args.labels if args.labels.is_absolute() else root / args.labels
    fasta_path = args.fasta if args.fasta.is_absolute() else root / args.fasta
    pdb_dir = args.pdb_dir if args.pdb_dir.is_absolute() else root / args.pdb_dir
    fallback_pdb_dir = None
    if args.fallback_pdb_dir is not None:
        fallback_pdb_dir = args.fallback_pdb_dir if args.fallback_pdb_dir.is_absolute() else root / args.fallback_pdb_dir
    membership_out = args.membership_out if args.membership_out.is_absolute() else root / args.membership_out
    audit_out = args.audit_out if args.audit_out.is_absolute() else root / args.audit_out
    missing_out = args.missing_structures_out if args.missing_structures_out.is_absolute() else root / args.missing_structures_out
    summary_json = args.summary_json if args.summary_json.is_absolute() else root / args.summary_json

    labels = pd.read_csv(labels_path, sep="\t")
    labels["protein_id"] = labels["protein_id"].astype(str)

    lengths = read_fasta_lengths(fasta_path)
    local_struct_ids = {p.name.split("-")[1] for p in pdb_dir.glob("AF-*-F1-model.pdb")} if pdb_dir.exists() else set()
    fallback_struct_ids = (
        {p.name.split("-")[1] for p in fallback_pdb_dir.glob("AF-*-F1-model.pdb")}
        if fallback_pdb_dir is not None and fallback_pdb_dir.exists()
        else set()
    )

    labels["has_expression_features"] = labels[[c for c in ["log2fc_I_vs_U", "log10_U"] if c in labels.columns]].notna().all(axis=1)
    labels["sequence_length"] = labels["protein_id"].map(lengths)
    labels["has_sequence"] = labels["sequence_length"].notna()
    labels["length_le_1800"] = labels["sequence_length"].fillna(10**9).le(1800)
    labels["has_local_structure"] = labels["protein_id"].isin(local_struct_ids)
    labels["has_fallback_structure"] = labels["protein_id"].isin(fallback_struct_ids)
    labels["has_any_known_structure"] = labels["has_local_structure"] | labels["has_fallback_structure"]

    membership_out.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(membership_out, sep="\t", index=False)

    rows: list[dict[str, object]] = []
    for label in [1, 0]:
        rows.extend(summarize_subset(labels, label))
    for scope, mask in [
        ("cohort_all", labels.index == labels.index),
        ("cohort_expr_mapped", labels["has_expression_features"]),
        ("cohort_sequence_le_1800", labels["has_sequence"] & labels["length_le_1800"]),
        ("cohort_structure_local_le_1800", labels["has_local_structure"] & labels["length_le_1800"]),
        ("cohort_structure_any_le_1800", labels["has_any_known_structure"] & labels["length_le_1800"]),
    ]:
        sub = labels.loc[mask]
        rows.append(
            {
                "scope": scope,
                "label": "combined",
                "n": int(len(sub)),
                "n_pos": int((sub["label"] == 1).sum()),
                "n_neg": int((sub["label"] == 0).sum()),
            }
        )
    audit = pd.DataFrame(rows)
    audit.to_csv(audit_out, sep="\t", index=False)

    missing = labels.loc[
        labels["has_sequence"]
        & labels["length_le_1800"]
        & ~labels["has_any_known_structure"],
        ["protein_id", "label", "label_name", "source_whole_cell_ifn", "source_apex_bag2_ifn", "sequence_length"],
    ].sort_values(["label", "protein_id"], ascending=[False, True])
    missing.to_csv(missing_out, sep="\t", index=False)

    summary = {
        "labels_path": str(args.labels),
        "fasta_path": str(args.fasta),
        "pdb_dir": str(args.pdb_dir),
        "fallback_pdb_dir": str(args.fallback_pdb_dir) if args.fallback_pdb_dir is not None else "",
        "n_total": int(len(labels)),
        "n_pos": int((labels["label"] == 1).sum()),
        "n_neg": int((labels["label"] == 0).sum()),
        "n_expr_mapped": int(labels["has_expression_features"].sum()),
        "n_sequence_le_1800": int((labels["has_sequence"] & labels["length_le_1800"]).sum()),
        "n_local_structure_le_1800": int((labels["has_local_structure"] & labels["length_le_1800"]).sum()),
        "n_any_structure_le_1800": int((labels["has_any_known_structure"] & labels["length_le_1800"]).sum()),
        "n_missing_structure_le_1800": int(len(missing)),
    }
    summary_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {membership_out}")
    print(f"Wrote {audit_out}")
    print(f"Wrote {missing_out}")
    print(f"Wrote {summary_json}")


if __name__ == "__main__":
    main()
