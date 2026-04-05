#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def load_artifact(base: Path) -> tuple[dict, dict[str, np.ndarray]]:
    base = Path(str(base).removesuffix(".json").removesuffix(".npz"))
    meta = json.loads(base.with_suffix(".json").read_text())
    arr = dict(np.load(base.with_suffix(".npz")))
    return meta, arr


def score_embedding_df(df: pd.DataFrame, meta: dict, arr: dict[str, np.ndarray]) -> pd.DataFrame:
    feat_cols = meta["feature_columns"]
    feat_df = df.copy()
    rename_map = {}
    for c in feat_df.columns:
        if c.startswith("mean_dim_"):
            rename_map[c] = f"emb_{c.split('_')[-1]}"
    if rename_map:
        feat_df = feat_df.rename(columns=rename_map)
    missing = [c for c in feat_cols if c not in feat_df.columns]
    if missing:
        raise KeyError(f"Missing required embedding columns: {missing[:10]}")
    x = feat_df[feat_cols].to_numpy(dtype=np.float32)
    x = (x - arr["scaler_mean"]) / arr["scaler_scale"]
    x = x[:, arr["selected_idx"].astype(int)]
    logits = x @ arr["coef"] + arr["intercept"][0]
    probs = 1.0 / (1.0 + np.exp(-logits))
    out = df.copy()
    out["predicted_logit"] = logits.astype(np.float64)
    out["predicted_probability"] = probs.astype(np.float64)
    return out


def merge_and_order(
    embeddings: pd.DataFrame,
    metadata: pd.DataFrame,
    unit_col: str,
) -> pd.DataFrame:
    emb = embeddings.copy()
    emb[unit_col] = emb["object_id"].str.extract(r"^(.*)_(?:sequence_only|sequence_plus_structure)_(?:cropped|contextual)$")[0]
    merged = emb.merge(
        metadata,
        left_on=unit_col,
        right_on=unit_col,
        how="left",
        validate="many_to_one",
        suffixes=("_emb", ""),
    )
    for base in ["protein_id", "start_1based", "end_1based"]:
        if base not in merged.columns and f"{base}_emb" in merged.columns:
            merged[base] = merged[f"{base}_emb"]
    front = [
        "object_id",
        unit_col,
        "protein_id",
        "mode",
        "embedding_scope",
        "start_1based",
        "end_1based",
        "predicted_probability",
        "predicted_logit",
    ]
    extra = [c for c in metadata.columns if c not in front and c != unit_col]
    ordered = front + extra + [c for c in merged.columns if c not in front + extra]
    return merged[ordered]


def summarize_top(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    cols = [
        c
        for c in [
            "object_id",
            "protein_id",
            "mode",
            "embedding_scope",
            "pattern",
            "element_type_name",
            "start_1based",
            "end_1based",
            "length_total",
            "length",
            "sequence",
            "predicted_probability",
            "predicted_logit",
            "mean_rsasa",
            "fraction_buried",
            "fraction_exposed",
            "mean_plddt",
            "fraction_plddt_ge_90",
            "contact_density_within_composite",
            "adjacent_element_contact_fraction",
            "max_contact_fraction_to_any_other_element",
            "max_mean_contact_fraction_to_any_other_element",
            "member_element_ids",
        ]
        if c in df.columns
    ]
    return df.sort_values(["predicted_probability", "predicted_logit"], ascending=False)[cols].head(n)


def main() -> None:
    p = argparse.ArgumentParser(description="Score element/composite embeddings from the structural hierarchy toolkit with a saved BAG2 model.")
    p.add_argument("--run-dir", type=Path, required=True, help="Directory containing embeddings_elements.tsv, embeddings_composites.tsv, element_table.tsv, composite_table.tsv")
    p.add_argument(
        "--artifact",
        type=Path,
        default=ROOT / "model_development" / "models" / "bag2_ifn_partition_esm3_seqstruct_keepall_le1800_l1l2_fullfit",
        help="Artifact base path without .json/.npz, or with either suffix",
    )
    p.add_argument(
        "--mode",
        type=str,
        default="sequence_plus_structure",
        choices=["sequence_only", "sequence_plus_structure"],
        help="Embedding mode to score",
    )
    p.add_argument("--out-prefix", type=Path, required=True)
    args = p.parse_args()

    meta, arr = load_artifact(args.artifact)

    emb_el = pd.read_csv(args.run_dir / "embeddings_elements.tsv", sep="\t")
    emb_comp = pd.read_csv(args.run_dir / "embeddings_composites.tsv", sep="\t")
    tab_el = pd.read_csv(args.run_dir / "element_table.tsv", sep="\t")
    tab_comp = pd.read_csv(args.run_dir / "composite_table.tsv", sep="\t")

    emb_el = emb_el.loc[emb_el["mode"] == args.mode].copy()
    emb_comp = emb_comp.loc[emb_comp["mode"] == args.mode].copy()

    scored_el = score_embedding_df(emb_el, meta, arr)
    scored_comp = score_embedding_df(emb_comp, meta, arr)

    merged_el = merge_and_order(scored_el, tab_el, "element_id")
    merged_comp = merge_and_order(scored_comp, tab_comp, "composite_id")

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    merged_el.to_csv(args.out_prefix.parent / f"{args.out_prefix.name}_elements.tsv", sep="\t", index=False)
    merged_comp.to_csv(args.out_prefix.parent / f"{args.out_prefix.name}_composites.tsv", sep="\t", index=False)

    summary = {
        "artifact": str(Path(str(args.artifact).removesuffix('.json').removesuffix('.npz'))),
        "mode": args.mode,
        "n_element_rows_scored": int(len(merged_el)),
        "n_composite_rows_scored": int(len(merged_comp)),
        "top_elements_by_scope": {},
        "top_composites_by_scope": {},
    }
    for scope in sorted(merged_el["embedding_scope"].dropna().unique()):
        top = summarize_top(merged_el.loc[merged_el["embedding_scope"] == scope], n=10)
        top.to_csv(args.out_prefix.parent / f"{args.out_prefix.name}_top10_elements_{scope}.tsv", sep="\t", index=False)
        summary["top_elements_by_scope"][scope] = top.to_dict(orient="records")
    for scope in sorted(merged_comp["embedding_scope"].dropna().unique()):
        top = summarize_top(merged_comp.loc[merged_comp["embedding_scope"] == scope], n=10)
        top.to_csv(args.out_prefix.parent / f"{args.out_prefix.name}_top10_composites_{scope}.tsv", sep="\t", index=False)
        summary["top_composites_by_scope"][scope] = top.to_dict(orient="records")

    (args.out_prefix.parent / f"{args.out_prefix.name}_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
