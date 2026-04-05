#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from score_hierarchical_embeddings_with_bag2_model import load_artifact, score_embedding_df


ROOT = Path(__file__).resolve().parents[2]
OBJECT_ID_RE = re.compile(r"^(.*)_(?:sequence_only|sequence_plus_structure)_(?:cropped|contextual)$")
AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
HYDROPHOBIC = set("AVILFYWM")
AROMATIC = set("FYW")
POLAR = set("STNQ")
ST_SET = set("ST")
NQ_SET = set("NQ")
CHARGED_DEKR = set("DEKR")
CHARGED_DEKRH = set("DEKRH")
POSITIVE = set("KRH")
NEGATIVE = set("DE")
AMIDE = set("NQ")


def bh_qvalues(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = np.asarray(pvals, dtype=float)[order]
    q = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        prev = min(prev, val)
        q[i] = prev
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out.tolist()


def parse_composite_id(object_id: str) -> str:
    m = OBJECT_ID_RE.match(object_id)
    if not m:
        raise ValueError(f"Could not parse composite_id from object_id: {object_id}")
    return m.group(1)


def exposed_features(res_df: pd.DataFrame) -> dict[str, float]:
    exposed = res_df.loc[res_df["rsasa"] > 0.2, "aa_1"].astype(str).tolist()
    n = len(exposed)
    feats: dict[str, float] = {"n_exposed_residues": float(n)}
    if n == 0:
        for aa in AA_ORDER:
            feats[f"frac_{aa}_exposed"] = np.nan
        for name in [
            "hydrophobic",
            "aromatic",
            "polar",
            "ST",
            "NQ",
            "charged_DEKR",
            "charged_DEKRH",
            "charged",
            "positive",
            "negative",
            "amide",
        ]:
            feats[f"frac_{name}_exposed"] = np.nan
        return feats

    counts = {aa: exposed.count(aa) for aa in AA_ORDER}
    for aa in AA_ORDER:
        feats[f"frac_{aa}_exposed"] = counts[aa] / n

    def frac(group: set[str]) -> float:
        return sum(counts.get(aa, 0) for aa in group) / n

    feats["frac_hydrophobic_exposed"] = frac(HYDROPHOBIC)
    feats["frac_aromatic_exposed"] = frac(AROMATIC)
    feats["frac_polar_exposed"] = frac(POLAR)
    feats["frac_ST_exposed"] = frac(ST_SET)
    feats["frac_NQ_exposed"] = frac(NQ_SET)
    feats["frac_charged_DEKR_exposed"] = frac(CHARGED_DEKR)
    feats["frac_charged_DEKRH_exposed"] = frac(CHARGED_DEKRH)
    feats["frac_charged_exposed"] = feats["frac_charged_DEKRH_exposed"]
    feats["frac_positive_exposed"] = frac(POSITIVE)
    feats["frac_negative_exposed"] = frac(NEGATIVE)
    feats["frac_amide_exposed"] = frac(AMIDE)
    return feats


def motif_stats(df: pd.DataFrame, motif: str, feature_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    sub = df.loc[df["pattern"] == motif].copy()
    q1 = sub["predicted_probability"].quantile(0.25)
    q3 = sub["predicted_probability"].quantile(0.75)
    low = sub.loc[sub["predicted_probability"] <= q1].copy()
    high = sub.loc[sub["predicted_probability"] >= q3].copy()

    rows = []
    pvals = []
    tested_features = []
    for feat in feature_cols:
        xh = high[feat].dropna().to_numpy(dtype=float)
        xl = low[feat].dropna().to_numpy(dtype=float)
        if len(xh) == 0 or len(xl) == 0:
            continue
        stat = mannwhitneyu(xh, xl, alternative="two-sided")
        tested_features.append(feat)
        pvals.append(float(stat.pvalue))
        rows.append(
            {
                "pattern": motif,
                "feature": feat,
                "n_total": int(len(sub)),
                "n_low": int(len(xl)),
                "n_high": int(len(xh)),
                "score_q25": float(q1),
                "score_q75": float(q3),
                "median_low": float(np.nanmedian(xl)),
                "median_high": float(np.nanmedian(xh)),
                "median_diff_high_minus_low": float(np.nanmedian(xh) - np.nanmedian(xl)),
                "p_value": float(stat.pvalue),
            }
        )
    qvals = bh_qvalues(pvals)
    for row, qv in zip(rows, qvals):
        row["q_value_bh"] = float(qv)
    stats_df = pd.DataFrame(rows).sort_values(["q_value_bh", "p_value", "feature"]).reset_index(drop=True)

    summary = {
        "pattern": motif,
        "n_total": int(len(sub)),
        "n_low": int(len(low)),
        "n_high": int(len(high)),
        "score_q25": float(q1),
        "score_q75": float(q3),
    }
    return stats_df, summary


def collect_cached_rows(
    proteins: list[str],
    runs_dir: Path,
    artifact_meta: dict,
    artifact_arr: dict[str, np.ndarray],
    patterns: list[str] | None = None,
    n_elements: int | None = None,
    length_min: int = 25,
    length_max: int = 35,
    min_fraction_exposed: float = 0.4,
) -> pd.DataFrame:
    rows = []
    for pid in proteins:
        run_dir = runs_dir / pid
        if not run_dir.exists():
            continue
        comp = pd.read_csv(run_dir / "composite_table.tsv", sep="\t")
        mask = (comp["fraction_exposed"] > min_fraction_exposed) & (comp["length_total"].between(length_min, length_max))
        if patterns is not None:
            mask &= comp["pattern"].isin(patterns)
        if n_elements is not None:
            mask &= comp["n_elements"] == n_elements
        comp = comp.loc[mask].copy()
        if comp.empty:
            continue
        emb = pd.read_csv(run_dir / "embeddings_composites.tsv", sep="\t")
        emb = emb.loc[
            (emb["mode"] == "sequence_plus_structure")
            & (emb["embedding_scope"] == "cropped_local")
        ].copy()
        emb["composite_id"] = emb["object_id"].map(parse_composite_id)
        emb = emb.loc[emb["composite_id"].isin(set(comp["composite_id"]))].copy()
        if emb.empty:
            continue
        scored = score_embedding_df(emb, artifact_meta, artifact_arr)
        merged = scored.merge(comp, on="composite_id", how="inner", suffixes=("_emb", ""))
        residue = pd.read_csv(run_dir / "residue_table.tsv", sep="\t", usecols=["residue_idx_1based", "aa_1", "rsasa"])
        merged["source_group"] = "cached_runs"
        for rec in merged.to_dict(orient="records"):
            frag = residue.loc[
                residue["residue_idx_1based"].between(int(rec["start_1based"]), int(rec["end_1based"]))
            ].copy()
            rec.update(exposed_features(frag))
            rows.append(rec)
    return pd.DataFrame(rows)


def collect_missing_rows(
    missing_embeddings: Path,
    missing_structure_dir: Path,
    artifact_meta: dict,
    artifact_arr: dict[str, np.ndarray],
    patterns: list[str] | None = None,
    n_elements: int | None = None,
    length_min: int = 25,
    length_max: int = 35,
    min_fraction_exposed: float = 0.4,
) -> pd.DataFrame:
    emb = pd.read_csv(missing_embeddings, sep="\t")
    emb = emb.loc[
        (emb["mode"] == "sequence_plus_structure")
        & (emb["embedding_scope"] == "cropped_local")
    ].copy()
    emb["composite_id"] = emb["object_id"].map(parse_composite_id)
    scored = score_embedding_df(emb, artifact_meta, artifact_arr)

    rows = []
    for pid, group in scored.groupby("protein_id"):
        run_dir = missing_structure_dir / pid
        comp = pd.read_csv(run_dir / "composite_table.tsv", sep="\t")
        mask = (comp["fraction_exposed"] > min_fraction_exposed) & (comp["length_total"].between(length_min, length_max))
        if patterns is not None:
            mask &= comp["pattern"].isin(patterns)
        if n_elements is not None:
            mask &= comp["n_elements"] == n_elements
        comp = comp.loc[mask].copy()
        residue = pd.read_csv(run_dir / "residue_table.tsv", sep="\t", usecols=["residue_idx_1based", "aa_1", "rsasa"])
        merged = group.merge(comp, on="composite_id", how="inner", suffixes=("_emb", ""))
        merged["source_group"] = "missing_rebuilt"
        for rec in merged.to_dict(orient="records"):
            frag = residue.loc[
                residue["residue_idx_1based"].between(int(rec["start_1based"]), int(rec["end_1based"]))
            ].copy()
            rec.update(exposed_features(frag))
            rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Recompute motif-class composition signatures for the IFN-partition cohort.")
    p.add_argument(
        "--artifact",
        type=Path,
        default=ROOT / "model_development" / "models" / "bag2_ifn_partition_esm3_seqstruct_keepall_le1800_l1l2_fullfit",
    )
    p.add_argument(
        "--cohort-table",
        type=Path,
        default=ROOT / "model_development" / "data" / "processed" / "ifn_partition_fullprotein_esm3_seqstruct_keepall_le1800.tsv",
    )
    p.add_argument(
        "--cached-runs-dir",
        type=Path,
        default=ROOT / "model_development" / "data" / "interim" / "shembed_runs" / "cohort_cached_runs",
    )
    p.add_argument(
        "--missing-structure-dir",
        type=Path,
        default=ROOT / "model_development" / "data" / "interim" / "shembed_batch_runs" / "ifn_partition_missing_structure_only",
    )
    p.add_argument(
        "--missing-embeddings",
        type=Path,
        default=ROOT / "model_development" / "data" / "interim" / "ifn_partition_missing_hch_ece_exposed_25_35_embeddings.tsv",
    )
    p.add_argument(
        "--out-prefix",
        type=Path,
        default=ROOT / "model_development" / "results" / "current_ifn_partition" / "tables" / "ifn_partition_hch_ece_exposed_25_35",
    )
    args = p.parse_args()

    artifact_meta, artifact_arr = load_artifact(args.artifact)
    cohort = pd.read_csv(args.cohort_table, sep="\t", usecols=["protein_id"])
    proteins = sorted(cohort["protein_id"].unique())
    cached_proteins = [pid for pid in proteins if (args.cached_runs_dir / pid).exists()]

    cached_df = collect_cached_rows(cached_proteins, args.cached_runs_dir, artifact_meta, artifact_arr)
    missing_df = collect_missing_rows(args.missing_embeddings, args.missing_structure_dir, artifact_meta, artifact_arr)
    all_df = pd.concat([cached_df, missing_df], ignore_index=True)

    out_base = Path(str(args.out_prefix))
    out_base.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(out_base.parent / f"{out_base.name}_scored.tsv", sep="\t", index=False)

    feature_cols = [f"frac_{aa}_exposed" for aa in AA_ORDER] + [
        "frac_hydrophobic_exposed",
        "frac_aromatic_exposed",
        "frac_polar_exposed",
        "frac_ST_exposed",
        "frac_NQ_exposed",
        "frac_charged_DEKR_exposed",
        "frac_charged_DEKRH_exposed",
        "frac_charged_exposed",
        "frac_positive_exposed",
        "frac_negative_exposed",
        "frac_amide_exposed",
    ]

    summaries = []
    stats_frames = []
    for motif in ["HCH", "ECE"]:
        stats_df, summary = motif_stats(all_df, motif, feature_cols)
        stats_frames.append(stats_df)
        summaries.append(summary)
        stats_df.to_csv(out_base.parent / f"{out_base.name}_{motif.lower()}_stats.tsv", sep="\t", index=False)

    pd.DataFrame(summaries).to_csv(out_base.parent / f"{out_base.name}_summary.tsv", sep="\t", index=False)
    (out_base.parent / f"{out_base.name}_summary.json").write_text(json.dumps({"motifs": summaries}, indent=2))


if __name__ == "__main__":
    main()
