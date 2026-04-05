#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

from structural_hierarchical_embed.analysis.single_protein import _collect_embeddings
from structural_hierarchical_embed.constants import DEFAULT_CONTACT_DISTANCE_ANGSTROM
from structural_hierarchical_embed.esm.client import ESM3Client
from structural_hierarchical_embed.io.outputs import ensure_out_dir, write_json, write_tsv
from structural_hierarchical_embed.io.pdb import validate_single_chain_pdb
from structural_hierarchical_embed.schemas import AnalyzeProteinConfig
from structural_hierarchical_embed.structure.composites import enumerate_composites
from structural_hierarchical_embed.structure.contacts import annotate_composite_contacts, summarize_element_contacts
from structural_hierarchical_embed.structure.elements import call_elements
from structural_hierarchical_embed.structure.residue_features import compute_residue_table
from structural_hierarchical_embed.structure.secondary_structure import apply_normalized_secstruct
from structural_hierarchical_embed.analysis.summaries import build_protein_summary


def load_artifact(base: Path) -> tuple[dict, dict[str, np.ndarray]]:
    base = Path(str(base).removesuffix(".json").removesuffix(".npz"))
    meta = json.loads(base.with_suffix(".json").read_text())
    arr = dict(np.load(base.with_suffix(".npz")))
    return meta, arr


def score_embedding_df(df: pd.DataFrame, meta: dict, arr: dict[str, np.ndarray]) -> pd.DataFrame:
    feat_cols = meta["feature_columns"]
    feat_df = df.copy()
    rename_map = {c: f"emb_{c.split('_')[-1]}" for c in feat_df.columns if c.startswith("mean_dim_")}
    if rename_map:
        feat_df = feat_df.rename(columns=rename_map)
    x = feat_df[feat_cols].to_numpy(dtype=np.float32)
    x = (x - arr["scaler_mean"]) / arr["scaler_scale"]
    x = x[:, arr["selected_idx"].astype(int)]
    logits = x @ arr["coef"] + arr["intercept"][0]
    probs = 1.0 / (1.0 + np.exp(-logits))
    out = df.copy()
    out["predicted_logit"] = logits.astype(np.float64)
    out["predicted_probability"] = probs.astype(np.float64)
    return out


def build_one_protein_hierarchy(client: ESM3Client, protein_id: str, pdb_path: Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    validate_single_chain_pdb(pdb_path)
    cfg = AnalyzeProteinConfig(
        pdb_path=pdb_path,
        protein_id=protein_id,
        out_dir=out_dir,
        embed_modes=("sequence_plus_structure",),
    )

    residue_table = compute_residue_table(
        cfg.pdb_path,
        protein_id,
        cfg.rsasa_buried_threshold,
        cfg.plddt_highconf_threshold,
        cfg.plddt_veryhigh_threshold,
    )
    residue_table = apply_normalized_secstruct(residue_table, cfg.min_helix_len, cfg.min_beta_len)
    element_table = call_elements(residue_table)
    contact_table = summarize_element_contacts(cfg.pdb_path, residue_table, element_table, DEFAULT_CONTACT_DISTANCE_ANGSTROM)
    composite_table = enumerate_composites(element_table, cfg.max_loop_len, cfg.max_composite_len)
    composite_table = annotate_composite_contacts(composite_table, contact_table)
    embedding_tables = _collect_embeddings(client, cfg, residue_table, element_table, composite_table)
    protein_summary = build_protein_summary(protein_id, residue_table, element_table, composite_table, contact_table, embedding_tables)

    out_dir = ensure_out_dir(out_dir)
    write_json(protein_summary, out_dir / "protein_summary.json")
    write_json(
        {
            "protein_id": protein_id,
            "pdb_path": str(pdb_path),
            "embed_modes": ["sequence_plus_structure"],
        },
        out_dir / "run_config.json",
    )
    write_tsv(residue_table, out_dir / "residue_table.tsv")
    write_tsv(element_table, out_dir / "element_table.tsv")
    write_tsv(composite_table, out_dir / "composite_table.tsv")
    write_tsv(contact_table, out_dir / "contact_table.tsv")
    write_tsv(pd.DataFrame(), out_dir / "embeddings_full_sequence.tsv")
    write_tsv(embedding_tables.get("full_structure", pd.DataFrame()), out_dir / "embeddings_full_structure.tsv")
    write_tsv(embedding_tables.get("elements", pd.DataFrame()), out_dir / "embeddings_elements.tsv")
    write_tsv(embedding_tables.get("composites", pd.DataFrame()), out_dir / "embeddings_composites.tsv")
    return {
        "residue_table": residue_table,
        "element_table": element_table,
        "composite_table": composite_table,
        "contact_table": contact_table,
        "embeddings_elements": embedding_tables.get("elements", pd.DataFrame()),
        "embeddings_composites": embedding_tables.get("composites", pd.DataFrame()),
    }


def join_scored_units(scored: pd.DataFrame, metadata: pd.DataFrame, unit_col: str) -> pd.DataFrame:
    scored = scored.copy()
    scored[unit_col] = scored["object_id"].str.extract(r"^(.*)_(?:sequence_only|sequence_plus_structure)_(?:cropped|contextual)$")[0]
    merged = scored.merge(metadata, on=unit_col, how="left", validate="many_to_one", suffixes=("_emb", ""))
    for base in ["protein_id", "start_1based", "end_1based"]:
        if base not in merged.columns and f"{base}_emb" in merged.columns:
            merged[base] = merged[f"{base}_emb"]
    return merged


def main() -> None:
    p = argparse.ArgumentParser(description="Build and score cropped-local seq+struct hierarchies for top BAG2-ranked proteins.")
    p.add_argument("--ranking-file", type=Path, default=ROOT / "model_development" / "results" / "current_ifn_partition" / "tables" / "ifn_partition_esm3_seqstruct_keepall_fullfit_top10_positives.tsv")
    p.add_argument("--pdb-dir", type=Path, default=ROOT / "model_development" / "data" / "raw" / "alphafolddb_ifn_partition_structures_le1800")
    p.add_argument("--run-root", type=Path, default=ROOT / "model_development" / "data" / "interim" / "shembed_runs" / "ranked_top_proteins")
    p.add_argument("--out-dir", type=Path, default=ROOT / "model_development" / "results" / "current_ifn_partition" / "tables")
    p.add_argument("--artifact", type=Path, default=ROOT / "model_development" / "models" / "bag2_ifn_partition_esm3_seqstruct_keepall_le1800_l1l2_fullfit")
    p.add_argument("--top-n", type=int, default=5)
    p.add_argument("--min-element-length", type=int, default=5)
    p.add_argument("--min-composite-length", type=int, default=10)
    p.add_argument(
        "--result-prefix",
        type=str,
        default="ifn_partition_seqstruct_cropped",
        help="Prefix used for per-protein output tables and the combined summary table.",
    )
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.run_root.mkdir(parents=True, exist_ok=True)
    ranking = pd.read_csv(args.ranking_file, sep="\t").head(args.top_n)
    protein_ids = ranking["protein_id"].astype(str).tolist()
    protein_names = dict(zip(ranking["protein_id"].astype(str), ranking.get("protein_name", ranking["protein_id"]).astype(str)))
    meta, arr = load_artifact(args.artifact)
    client = ESM3Client()

    summary_rows = []
    for idx, pid in enumerate(protein_ids, start=1):
        pdb_path = args.pdb_dir / f"AF-{pid}-F1-model.pdb"
        run_dir = args.run_root / pid
        print(f"[{idx}/{len(protein_ids)}] building/scoring hierarchy for {pid}", flush=True)
        tables = build_one_protein_hierarchy(client, pid, pdb_path, run_dir)

        el = tables["embeddings_elements"]
        co = tables["embeddings_composites"]
        el = el[(el["mode"] == "sequence_plus_structure") & (el["embedding_scope"] == "cropped_local")].copy()
        co = co[(co["mode"] == "sequence_plus_structure") & (co["embedding_scope"] == "cropped_local")].copy()
        scored_el = join_scored_units(score_embedding_df(el, meta, arr), tables["element_table"], "element_id")
        scored_co = join_scored_units(score_embedding_df(co, meta, arr), tables["composite_table"], "composite_id")

        scored_el.to_csv(args.out_dir / f"{pid}_{args.result_prefix}_elements.tsv", sep="\t", index=False)
        scored_co.to_csv(args.out_dir / f"{pid}_{args.result_prefix}_composites.tsv", sep="\t", index=False)

        top_el = (
            scored_el.loc[scored_el["length"] >= args.min_element_length]
            .sort_values(["predicted_probability", "predicted_logit"], ascending=False)
            .head(10)
        )
        top_co = (
            scored_co.loc[scored_co["length_total"] >= args.min_composite_length]
            .sort_values(["predicted_probability", "predicted_logit"], ascending=False)
            .head(10)
        )
        top_el.to_csv(args.out_dir / f"{pid}_{args.result_prefix}_top10_elements.tsv", sep="\t", index=False)
        top_co.to_csv(args.out_dir / f"{pid}_{args.result_prefix}_top10_composites.tsv", sep="\t", index=False)

        summary_rows.append(
            {
                "rank": idx,
                "protein_id": pid,
                "protein_name": protein_names[pid],
                "top_element_object_id": top_el.iloc[0]["object_id"] if not top_el.empty else "",
                "top_element_sequence": top_el.iloc[0]["sequence"] if not top_el.empty else "",
                "top_element_probability": float(top_el.iloc[0]["predicted_probability"]) if not top_el.empty else np.nan,
                "top_composite_object_id": top_co.iloc[0]["object_id"] if not top_co.empty else "",
                "top_composite_pattern": top_co.iloc[0]["pattern"] if not top_co.empty else "",
                "top_composite_sequence": top_co.iloc[0]["sequence"] if not top_co.empty else "",
                "top_composite_probability": float(top_co.iloc[0]["predicted_probability"]) if not top_co.empty else np.nan,
            }
        )

    pd.DataFrame(summary_rows).to_csv(
        args.out_dir / f"top{args.top_n}_{args.result_prefix}_hierarchy_summary.tsv",
        sep="\t",
        index=False,
    )


if __name__ == "__main__":
    main()
